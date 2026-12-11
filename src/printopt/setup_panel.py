"""Side panel for setting up supports, loads, load cases and surfaces."""

from __future__ import annotations

import html
from functools import partial

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .geometry import Part
from .infill import infill_option
from .overlays import ROLE_COLORS
from .project import (
    AREA_MM,
    AREA_PERCENT,
    AREA_WALLS,
    BOLT_DIRECTIONS,
    CONSTANT_LOAD_FACTOR,
    FORCE_DIRECTIONS,
    LOAD_KINDS,
    SHOCK_FACTOR,
    SUPPORT_KINDS,
    UP_AXES,
    ZONE_KINDS,
    Load,
    LoadCase,
    Setup,
    Support,
    Zone,
    bolt_hold,
    can_add,
    describe_load,
    describe_support,
    describe_zone,
    direction_label,
    feature_list,
)

ADD_BUTTONS = [
    ("Supports", [
        ("fixed", "Fixed", "Holds these faces completely still, as if glued or clamped."),
        ("bolted", "Bolted hole", "Holds the part at these holes and under the bolt heads."),
        ("rests", "Rests against", "The part sits against a wall, shelf or table here. It presses on it but "
                                   "can't pull on it, so where it would pull away, it lifts off."),
    ]),
    ("Loads", [
        ("force", "Force", "A push or pull spread evenly over these faces."),
        ("bolt", "Bolt load", "A bolt pulling on this hole. It presses on the side it pulls toward."),
        ("torque", "Torque", "A twist around this hole's axis, or around a flat face's normal."),
    ]),
    ("Surfaces", [
        ("smooth", "Smooth", "Must come out smooth: no supports touch these faces, and they stay as they are."),
        ("keep_in", "Keep-in", "The optimizer can't remove material under these faces."),
        ("infill", "Infill area", "Prints the part near these faces with its own walls and infill, when it's "
                                  "printed with walls and infill: more where it needs it, or less where it doesn't."),
    ]),
]
MUTED = "#8a8f98"
WARNING = "#b45309"
GOOD = "#2e9e5b"


def _swatch(rgb) -> QIcon:
    pixmap = QPixmap(14, 14)
    pixmap.fill(QColor(*rgb))
    return QIcon(pixmap)


def _role(kind: str) -> str:
    return "load" if kind in LOAD_KINDS else kind


def _combo() -> QComboBox:
    """A combo box that doesn't widen the panel when its items are long (a long load case name, say)."""
    combo = QComboBox()
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(8)
    return combo


class SetupPanel(QWidget):
    changed = Signal()           # the user edited the setup
    showFeatures = Signal(list)  # select these features in the 3D view
    caseChanged = Signal(int)    # a different load case is now shown

    def __init__(self, parent=None):
        super().__init__(parent)
        self.part: Part | None = None
        self.setup = Setup()
        self.case_index = 0
        self.selection: list[int] = []
        self._building = False  # set while widgets are being filled in, so their signals are ignored
        self._total = None
        self._lever = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.selection_label = QLabel()
        self.selection_label.setWordWrap(True)
        layout.addWidget(self.selection_label)

        add_box = QGroupBox("Add from selection")
        grid = QGridLayout(add_box)
        self.add_buttons: dict[str, tuple[QPushButton, str]] = {}
        for row, (title, buttons) in enumerate(ADD_BUTTONS):
            grid.addWidget(QLabel(title), row, 0)
            for col, (kind, text, tip) in enumerate(buttons, start=1):
                button = QPushButton(text)
                button.setIcon(_swatch(ROLE_COLORS[_role(kind)]))
                button.clicked.connect(partial(self.add_item, kind))
                grid.addWidget(button, row, col)
                self.add_buttons[kind] = (button, tip)
        layout.addWidget(add_box)

        case_box = QGroupBox("Load case")
        case_layout = QVBoxLayout(case_box)
        row = QHBoxLayout()
        self.case_combo = _combo()
        self.case_combo.currentIndexChanged.connect(self._on_case_selected)
        row.addWidget(self.case_combo, 1)
        for text, tip, slot in (
            ("+", "Add a load case", self.add_case),
            ("Rename", "Rename this load case", self.rename_case),
            ("✕", "Delete this load case", self.delete_case),
        ):
            button = QToolButton()
            button.setText(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            row.addWidget(button)
        case_layout.addLayout(row)
        self.constant_check = QCheckBox(f"Constant load, always on (×{CONSTANT_LOAD_FACTOR:g})")
        self.constant_check.setToolTip("PLA slowly sags under a load that's always on, so it gets extra margin.")
        self.shock_check = QCheckBox(f"Shock: drops, knocks, sudden loads (×{SHOCK_FACTOR:g})")
        self.shock_check.setToolTip("A load that hits suddenly pushes about twice as hard as one set down gently.")
        for box in (self.constant_check, self.shock_check):
            box.toggled.connect(self._on_case_options)
            case_layout.addWidget(box)
        factors = QFormLayout()
        self.safety_spin = QDoubleSpinBox()
        self.safety_spin.setRange(1.0, 10.0)
        self.safety_spin.setSingleStep(0.1)
        self.safety_spin.setDecimals(1)
        self.safety_spin.setToolTip("How many times stronger than needed the part should be. 2 is a sensible default.")
        self.safety_spin.valueChanged.connect(self._on_safety)
        self.case_factor_label = QLabel()
        factors.addRow("Safety factor", self.safety_spin)
        factors.addRow("This case", self.case_factor_label)
        case_layout.addLayout(factors)
        layout.addWidget(case_box)

        list_box = QGroupBox("Setup")
        list_layout = QVBoxLayout(list_box)
        self.item_list = QListWidget()
        self.item_list.setMinimumHeight(120)
        self.item_list.currentItemChanged.connect(self._on_item_selected)
        delete_key = QShortcut(QKeySequence(QKeySequence.StandardKey.Delete), self.item_list)
        delete_key.setContext(Qt.ShortcutContext.WidgetShortcut)  # only while the list has focus, not while typing
        delete_key.activated.connect(self.delete_current)
        list_layout.addWidget(self.item_list)
        layout.addWidget(list_box, 1)

        self.editor_box = QGroupBox("Edit")
        self.editor_form = QFormLayout(self.editor_box)
        layout.addWidget(self.editor_box)

        model_box = QGroupBox("Model")
        model_form = QFormLayout(model_box)
        self.up_combo = QComboBox()
        self.up_combo.addItems(["Z is up", "Y is up"])
        self.up_combo.setToolTip("Which way is up in the CAD model. Sets what \"down\" means for loads.")
        self.up_combo.currentIndexChanged.connect(self._on_up_axis)
        model_form.addRow("Up direction", self.up_combo)
        layout.addWidget(model_box)

        self.problems_label = QLabel()
        self.problems_label.setWordWrap(True)
        self.problems_label.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.problems_label)

        self.set_project(None, Setup())

    # ------------------------------------------------------------ public

    def set_project(self, part: Part | None, setup: Setup) -> None:
        self.part, self.setup, self.case_index, self.selection = part, setup, 0, []
        self._building = True
        self.safety_spin.setValue(setup.safety_factor)
        self.up_combo.setCurrentIndex(UP_AXES.index(setup.up_axis))
        self._building = False
        self._refresh_cases()
        self._refresh_list()
        self._update_buttons()
        self._refresh_problems()
        for widget in (self.case_combo.parentWidget(), self.item_list.parentWidget(),
                       self.editor_box, self.up_combo.parentWidget()):
            widget.setEnabled(part is not None)

    def refresh(self, case_index: int | None = None) -> None:
        """Show the setup again after it changed elsewhere (undo, say), on load case
        `case_index` if it's given. The item picked in the list stays picked if it's still there."""
        index = self.case_index if case_index is None else case_index
        index = min(max(index, 0), len(self.setup.cases) - 1)
        key = self._current_key() if index == self.case_index else None
        self.case_index = index
        self._building = True
        self.safety_spin.setValue(self.setup.safety_factor)
        self.up_combo.setCurrentIndex(UP_AXES.index(self.setup.up_axis))
        self._building = False
        self._refresh_cases()
        self._refresh_list(select_key=key if key is not None and self._has(key) else None)
        self._update_buttons()
        self._refresh_problems()

    def _has(self, key: str) -> bool:
        """Whether the list has an item `key` ("load:2", say)."""
        category, index = key.split(":")
        items = {"support": self.setup.supports, "load": self.setup.cases[self.case_index].loads,
                 "zone": self.setup.zones}[category]
        return int(index) < len(items)

    def set_selection(self, features: list[int]) -> None:
        """Called when the selection in the 3D view changes."""
        self.selection = list(features)
        self._update_buttons()
        key = self._current_key()
        if key is not None and sorted(self._item(key)[1].features) != sorted(features):
            self._building = True
            self.item_list.setCurrentRow(-1)
            self._building = False
            self._build_editor(None)

    # ------------------------------------------------------------ adding and deleting

    def add_item(self, kind: str) -> None:
        if self.part is None or not can_add(kind, self.selection, self.part)[0]:
            return
        features = list(self.selection)
        if kind in SUPPORT_KINDS:
            self.setup.supports.append(Support(kind, features))
            key = f"support:{len(self.setup.supports) - 1}"
        elif kind in LOAD_KINDS:
            load = Load(kind, features)
            if kind == "torque":
                load.amount, load.unit = 1.0, "N·m"
            loads = self.setup.cases[self.case_index].loads
            loads.append(load)
            key = f"load:{len(loads) - 1}"
        else:
            self.setup.zones.append(Zone.area(features) if kind == "infill" else Zone(kind, features))
            key = f"zone:{len(self.setup.zones) - 1}"
        self._refresh_list(select_key=key)
        self._edited()

    def delete_current(self) -> None:
        key = self._current_key()
        if key is None:
            return
        category, index = key.split(":")
        index = int(index)
        if category == "support":
            del self.setup.supports[index]
        elif category == "load":
            del self.setup.cases[self.case_index].loads[index]
        else:
            del self.setup.zones[index]
        self._refresh_list()
        self._edited()

    # ------------------------------------------------------------ load cases

    def add_case(self) -> None:
        self.setup.cases.append(LoadCase(self.setup.new_case_name()))
        self._show_case(len(self.setup.cases) - 1)
        self._edited()

    def rename_case(self) -> None:
        case = self.setup.cases[self.case_index]
        name, ok = QInputDialog.getText(self, "Rename load case", "Name:", text=case.name)
        if ok and name.strip():
            case.name = name.strip()
            self._refresh_cases()
            self._refresh_list(select_key=self._current_key())
            self._edited()

    def delete_case(self) -> None:
        if len(self.setup.cases) == 1:
            QMessageBox.information(self, "Can't delete it", "A part needs at least one load case.")
            return
        case = self.setup.cases[self.case_index]
        if case.loads:
            answer = QMessageBox.question(
                self, "Delete load case",
                f"Delete “{case.name}” and its {len(case.loads)} load{'s' if len(case.loads) > 1 else ''}?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        del self.setup.cases[self.case_index]
        self._show_case(min(self.case_index, len(self.setup.cases) - 1))
        self._edited()

    def _show_case(self, index: int) -> None:
        self.case_index = index
        self._refresh_cases()
        self._refresh_list()
        self.caseChanged.emit(index)

    def _on_case_selected(self, index: int) -> None:
        if not self._building and index >= 0 and index != self.case_index:
            self._show_case(index)

    def _on_case_options(self) -> None:
        if self._building:
            return
        case = self.setup.cases[self.case_index]
        case.constant = self.constant_check.isChecked()
        case.shock = self.shock_check.isChecked()
        self._refresh_case_factor()
        self._edited()

    def _on_safety(self, value: float) -> None:
        if not self._building:
            self.setup.safety_factor = value
            self._refresh_case_factor()
            self._edited()

    def _on_up_axis(self, index: int) -> None:
        if not self._building and index >= 0:
            self.setup.up_axis = UP_AXES[index]
            self._refresh_list(select_key=self._current_key())
            self._edited()

    def _refresh_cases(self) -> None:
        self._building = True
        self.case_combo.clear()
        self.case_combo.addItems([c.name for c in self.setup.cases])
        self.case_combo.setCurrentIndex(self.case_index)
        case = self.setup.cases[self.case_index]
        self.constant_check.setChecked(case.constant)
        self.shock_check.setChecked(case.shock)
        self._building = False
        self._refresh_case_factor()

    def _refresh_case_factor(self) -> None:
        case = self.setup.cases[self.case_index]
        parts = [f"{self.setup.safety_factor:g}"]
        if case.constant:
            parts.append(f"{CONSTANT_LOAD_FACTOR:g} constant")
        if case.shock:
            parts.append(f"{SHOCK_FACTOR:g} shock")
        total = self.setup.case_safety_factor(case)
        self.case_factor_label.setText(f"{total:.1f}" + (f"  ({' × '.join(parts)})" if len(parts) > 1 else ""))

    # ------------------------------------------------------------ the list

    def _item(self, key: str):
        category, index = key.split(":")
        index = int(index)
        if category == "support":
            return category, self.setup.supports[index]
        if category == "load":
            return category, self.setup.cases[self.case_index].loads[index]
        return category, self.setup.zones[index]

    def _describe(self, key: str) -> str:
        category, item = self._item(key)
        if category == "support":
            return describe_support(item, self.part)
        if category == "load":
            return describe_load(item, self.part)
        return describe_zone(item, self.part)

    def _current_key(self) -> str | None:
        item = self.item_list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _refresh_list(self, select_key: str | None = None) -> None:
        self._building = True
        self.item_list.clear()
        keys = []
        if self.part is not None:
            keys += [(f"support:{i}", s.kind) for i, s in enumerate(self.setup.supports)]
            keys += [(f"load:{i}", "load") for i in range(len(self.setup.cases[self.case_index].loads))]
            keys += [(f"zone:{i}", z.kind) for i, z in enumerate(self.setup.zones)]
        for key, role in keys:
            item = QListWidgetItem(_swatch(ROLE_COLORS[role]), self._describe(key))
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setToolTip(item.text())
            self.item_list.addItem(item)
        if self.part is not None and not keys:
            hint = QListWidgetItem("Select faces in the 3D view, then use the buttons above.")
            hint.setFlags(Qt.ItemFlag.NoItemFlags)
            self.item_list.addItem(hint)
        row = next((i for i, (key, _) in enumerate(keys) if key == select_key), -1)
        self.item_list.setCurrentRow(row)
        self._building = False
        self._build_editor(select_key if row >= 0 else None)
        if row >= 0:
            self.showFeatures.emit(list(self._item(select_key)[1].features))

    def _on_item_selected(self, current, _previous) -> None:
        key = current.data(Qt.ItemDataRole.UserRole) if current is not None else None
        if self._building:
            return
        self._build_editor(key)
        if key is not None:
            self.showFeatures.emit(list(self._item(key)[1].features))

    def _update_current_label(self) -> None:
        item = self.item_list.currentItem()
        key = self._current_key()
        if item is not None and key is not None:
            item.setText(self._describe(key))
            item.setToolTip(item.text())

    # ------------------------------------------------------------ the editor

    def _build_editor(self, key: str | None) -> None:
        while self.editor_form.rowCount():
            self.editor_form.removeRow(0)
        self._total = self._lever = None
        form = self.editor_form
        if key is None or self.part is None:
            self.editor_box.setTitle("Edit")
            form.addRow(self._note("Pick an item in the list to change it." if self.part else "Open a part to start.", MUTED))
            return

        category, item = self._item(key)
        if category == "support":
            self.editor_box.setTitle(SUPPORT_KINDS[item.kind])
            if item.kind == "fixed":
                form.addRow(self._note("Can't move at all, as if glued or clamped."))
            elif item.kind == "rests":
                form.addRow(self._note("Held where the part presses on it, without sliding. Where it would pull "
                                       "away, it lifts off."))
            else:
                form.addRow(self._note(self._bolt_note(item)))
                form.addRow(self._check("Leave room for the bolt head and a hex key", item, "tool_access"))
        elif category == "load":
            self.editor_box.setTitle(LOAD_KINDS[item.kind])
            if item.kind == "torque":
                form.addRow("Amount", self._amount(item, {"N·m": "N·m", "kg": "kg on a lever"}))
                self._lever = self._spin(item, "lever_cm", 0.1, 1000, 1, " cm")
                form.addRow("Lever", self._lever)
                form.addRow(self._check("Twist the other way", item, "reverse"))
            else:
                form.addRow("Amount", self._amount(item, {"kg": "kg", "N": "N"}))
                directions = FORCE_DIRECTIONS if item.kind == "force" else BOLT_DIRECTIONS
                form.addRow("Direction", self._choice(item, "direction", directions,
                                                      lambda d: direction_label(d, item, self.part)))
                if item.kind == "bolt":
                    form.addRow(self._check("Leave room for the bolt head and a hex key", item, "tool_access"))
            self._total = QLabel()
            form.addRow("Total", self._total)
            self._refresh_total(item)
        else:
            self.editor_box.setTitle(ZONE_KINDS[item.kind])
            if item.kind == "smooth":
                form.addRow(self._note("No supports will touch these faces, and the optimizer leaves them as they are."))
            elif item.kind == "infill":
                form.addRow(self._note("The part within this far of these faces prints with its own walls and "
                                       "infill. More walls than the rest of the part make it a walled island "
                                       "inside it, as Bambu Studio prints it."))
                form.addRow("Depth", self._spin(item, "thickness", *AREA_MM, 0.5, " mm"))
                form.addRow("Walls", self._count(item, "walls", *AREA_WALLS, ""))
                form.addRow("Infill", self._count(item, "percent", *AREA_PERCENT, "%"))
                if infill_option(self.setup.infill).solid:
                    form.addRow(self._note("It prints solid now, so this changes nothing until you pick walls and "
                                           "infill on the Print tab.", WARNING))
            else:
                form.addRow("Thickness", self._spin(item, "thickness", 0.4, 50, 0.2, " mm"))
        form.addRow("Faces", self._note(feature_list(item.features, self.part, limit=6)))
        delete = QPushButton("Delete")
        delete.clicked.connect(self.delete_current)
        form.addRow(delete)

    def _bolt_note(self, support: Support) -> str:
        """How bolted holes hold the part, which depends on what it rests against."""
        holes = [self.part.features[i] for i in support.features]
        holds = [bolt_hold(self.part, self.setup, h) for h in holes if h.kind == "hole" and h.axial_range]
        if holds and all(h.clamped for h in holds):
            if all(h.heads for h in holds):
                return ("Clamps the part to the face it rests against: held under the bolt head. The hole "
                        "wall is free, since a bolt has some room in its hole.")
            return ("Clamps the part to the face it rests against. A blind hole (with a threaded insert, say) "
                    "is held at its wall.")
        if any(h.clamped for h in holds):
            return ("Holes on a face the part rests against clamp it there. The others are held rigidly, at the "
                    "hole wall and under the bolt heads at both ends.")
        return ("Held rigidly, at the hole wall and under the bolt heads at both ends. Mark the face the part "
                "sits against as “Rests against” to clamp it there instead.")

    def _note(self, text: str, color: str | None = None) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        if color:
            label.setStyleSheet(f"color: {color};")
        return label

    def _check(self, text: str, obj, attr: str) -> QCheckBox:
        box = QCheckBox(text)
        box.setChecked(getattr(obj, attr))
        box.toggled.connect(lambda value: self._set(obj, attr, value))
        return box

    def _spin(self, obj, attr: str, low: float, high: float, step: float, suffix: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setDecimals(2)
        spin.setSuffix(suffix)
        spin.setValue(getattr(obj, attr))
        spin.valueChanged.connect(lambda value: self._set(obj, attr, value))
        return spin

    def _count(self, obj, attr: str, low: int, high: int, suffix: str) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(low, high)
        spin.setSuffix(suffix)
        spin.setValue(getattr(obj, attr))
        spin.valueChanged.connect(lambda value: self._set(obj, attr, int(value)))
        return spin

    def _choice(self, obj, attr: str, values: list[str], label) -> QComboBox:
        combo = _combo()
        for value in values:
            combo.addItem(label(value), value)
        current = getattr(obj, attr)
        combo.setCurrentIndex(values.index(current) if current in values else 0)
        combo.currentIndexChanged.connect(lambda i: self._set(obj, attr, combo.itemData(i)))
        return combo

    def _amount(self, load: Load, units: dict[str, str]) -> QWidget:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        spin = QDoubleSpinBox()
        spin.setRange(0.0, 1e6)
        spin.setDecimals(2)
        spin.setValue(load.amount)
        spin.valueChanged.connect(lambda value: self._set(load, "amount", value))
        combo = QComboBox()
        for unit, name in units.items():
            combo.addItem(name, unit)
        keys = list(units)
        combo.setCurrentIndex(keys.index(load.unit) if load.unit in keys else 0)
        combo.currentIndexChanged.connect(lambda i: self._set(load, "unit", combo.itemData(i)))
        layout.addWidget(spin, 1)
        layout.addWidget(combo)
        return row

    def _set(self, obj, attr: str, value) -> None:
        setattr(obj, attr, value)
        if isinstance(obj, Load):
            self._refresh_total(obj)
        self._update_current_label()
        self._edited()

    def _refresh_total(self, load: Load) -> None:
        if self._total is None:
            return
        if load.kind == "torque":
            if self._lever is not None:
                self._lever.setEnabled(load.unit == "kg")
            self._total.setText(f"{load.newton_meters:.2f} N·m")
        else:
            faces = len(load.features)
            spread = f", spread over {faces} faces" if load.kind == "force" and faces > 1 else ""
            self._total.setText(f"{load.newtons:.1f} N{spread}")

    # ------------------------------------------------------------ status

    def _edited(self) -> None:
        self._refresh_problems()
        self.changed.emit()

    def _update_buttons(self) -> None:
        for kind, (button, tip) in self.add_buttons.items():
            ok, reason = can_add(kind, self.selection, self.part) if self.part else (False, "Open a part first.")
            button.setEnabled(ok)
            button.setToolTip(tip if ok else f"{tip}\n\n{reason}")
        if self.part is None:
            self.selection_label.setText("")
        elif self.selection:
            self.selection_label.setText(f"<b>Selected:</b> {html.escape(feature_list(self.selection, self.part))}")
        else:
            self.selection_label.setText(f"<span style='color:{MUTED}'>Nothing selected. Click faces in the 3D view.</span>")

    def _refresh_problems(self) -> None:
        if self.part is None:
            self.problems_label.setText("")
            return
        found = self.setup.problems(self.part)
        lines = [f"<span style='color:{WARNING}'>⚠ {html.escape(p)}</span>" for p in found]
        if not found:
            lines.append(f"<span style='color:{GOOD}'>✓ Setup complete.</span>")
        lines += [f"<span style='color:{MUTED}'>{html.escape(tip)}</span>" for tip in self.setup.tips(self.part)]
        self.problems_label.setText("<br>".join(lines))
