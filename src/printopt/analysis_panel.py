"""The Print tab: the print direction (and finding the best one), the walls and infill (and
comparing them), the stress analysis and its results, and exporting the part as it is for
printing."""

from __future__ import annotations

import html
import math
import threading

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .analysis import (
    UNSETTLED, AnalysisError, AnalysisResult, CaseCheck, InfillChoice, Stopped, compare_infill, run_analysis,
)
from .geometry import Part
from .infill import (
    BOTTOM_LAYERS,
    CUSTOM_PERCENT,
    CUSTOM_WALLS,
    OPTIONS,
    SPOT_START_RANGE,
    TESTED_FROM,
    TOP_LAYERS,
    InfillOption,
    custom_key,
    custom_option,
    infill_option,
    same_option,
)
from .orientation import (
    APART,
    SHOWN,
    SMOOTH_OUT,
    TOO_BIG,
    DirectionSearch,
    PrintDirection,
    describe_direction,
    find_directions,
)
from .project import AXES, CONSTANT_LOAD_FACTOR, DETAIL_LEVELS, OVERHANG_RANGE, SHOCK_FACTOR, Setup
from .setup_panel import MUTED, WARNING, _combo
from .strength import INFILL, MODE_NAMES

PRINT_SIDES = ["+Z", "-Z", "+Y", "-Y", "+X", "-X"]
GOOD = "#0aac23"      # status colors; the red matches "too weak" in the stress map
CRITICAL = "#dc3c3d"
DETAIL_TIPS = {
    "draft": "Quick: good for trying changes while setting up. Find best direction and Compare walls and infill "
             "always use Fine.",
    "fine": "About five times as many voxels: slower, and closer to the truth. It runs Draft first too, to see "
            "whether the numbers have settled (not with walls and infill: Draft's voxels are too big for the walls).",
}


def _status_icon(ok: bool) -> QIcon:
    """A small colored disc with a check mark (strong enough) or an exclamation mark."""
    scale, size = 2, 16
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(GOOD if ok else CRITICAL))
    painter.drawEllipse(QRectF(1, 1, size - 2, size - 2))
    pen = QPen(QColor("white"), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    if ok:
        path = QPainterPath(QPointF(4.6, 8.4))
        path.lineTo(7.0, 10.8)
        path.lineTo(11.4, 5.6)
        painter.drawPath(path)
    else:
        painter.drawLine(QPointF(8, 4.2), QPointF(8, 9.0))
        painter.drawPoint(QPointF(8, 11.8))
    painter.end()
    return QIcon(pixmap)


def times(value: float) -> str:
    """A load multiple, like 4.6×."""
    if not math.isfinite(value):
        return "any load"
    return f"{value:.0f}×" if value >= 10 else f"{value:.1f}×"


def factor(value: float) -> str:
    """A required safety factor, like 3× or 4.5×."""
    return f"{value:.3g}×"


def area_cm2(mm2: float) -> str:
    """An area for people, like 0.4 cm² or 24 cm²."""
    cm2 = mm2 / 100.0
    return f"{cm2:.1f} cm²" if cm2 < 10 else f"{cm2:.0f} cm²"


def more(share: float) -> str:
    """How much more, like 11% or 0.4%."""
    return f"{share:.0%}" if share >= 0.01 else f"{share:.1%}"


def direction_lines(d: PrintDirection, search: DirectionSearch, part: Part, model_up: str) -> tuple[str, str]:
    """Words for a print direction the search found: which way and what's on the bed, then
    how it does."""
    where = describe_direction(d.up, model_up)
    if search.stands(d):
        where += f": {part.features[d.bed_face].label} on the bed"
    else:
        where += ": on an edge or a corner, so it needs a brim and supports to stay up"
    supports = f"supports {area_cm2(d.supports)}" if d.supports >= 5.0 else "no supports"
    return where, f"holds {times(d.holds)}, needs {factor(d.required)} · {supports} · {d.height:.0f} mm tall"


def direction_title(d: PrintDirection, search: DirectionSearch) -> str:
    """What a direction is among the suggestions, when the strongest of all balances on an
    edge: "Strongest on a face", or "Strongest overall" and how much more it holds. Else ""."""
    on_face, overall = search.on_face, search.overall
    if overall is None or on_face is None:
        return ""
    if d is on_face:
        return "Strongest on a face"
    if d is overall:
        return f"Strongest overall: holds {more(overall.ratio / on_face.ratio - 1.0)} more"
    return ""


def print_time(seconds: float) -> str:
    """A print time, like 25 min or 2 h 05 min."""
    minutes = max(int(round(seconds / 60.0)), 1)
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d} min"


def infill_text(option: InfillOption) -> str:
    """An option as the Infill setting lists it, like "6 walls, 25% infill (like Bambu's Strength preset)"."""
    return f"{option.label} ({option.note})" if option.note else option.label


SPOTS_ITEM = "solid spots"  # the Infill setting's item for the infill picked with its solid spots
CUSTOM_ITEM = "custom"      # the Infill setting's "Custom…" item, before you've made your own
UNTESTED = (f"Below {TESTED_FROM:.0%} infill the strength is a guess: the published tests went down to "
            f"{TESTED_FROM:.0%}.")


def settle(widget: QWidget) -> None:
    """Lay out what holds `widget` once more, after Qt is done with what's pending. A form
    can keep its rows where its first look put them when a wrapping label and a list next to
    it show up or change height (the note under the suggestions was drawn over the list),
    until something else lays it out again."""
    def again():
        holder = widget.parentWidget()
        layout = holder.layout() if holder is not None else None
        if layout is not None:
            layout.invalidate()
            layout.activate()
    QTimer.singleShot(0, widget, again)


class WrappedList(QListWidget):
    """A list whose rows wrap at its width, made as tall as they are, so it never scrolls.
    (A plain list's size hints take rows as if they didn't wrap.)"""

    def __init__(self):
        super().__init__()
        self.setWordWrap(True)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def fit(self) -> None:
        """As tall as the rows, wrapped at the width it has now."""
        if self.count() == 0:
            return
        self.doItemsLayout()
        first = self.visualItemRect(self.item(0))
        last = self.visualItemRect(self.item(self.count() - 1))
        height = last.bottom() - first.top() + 1 + 2 * self.spacing() + 2 * self.frameWidth() + 2
        if height != self.minimumHeight() or height != self.maximumHeight():
            self.setFixedHeight(height)
            settle(self)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self.fit()  # the rows wrap differently


class AnalysisThread(QThread):
    """Runs the analysis in the background, so the window keeps working meanwhile. With
    `find`, it then looks for the best print directions (orientation.py), using `result`
    instead of analyzing when it's given one. With `compare`, it compares the walls and
    infill options instead (analysis.compare_infill), using the analyses in `known` and the
    solid spots of the `previous` comparison."""
    progressed = Signal(str, float)
    succeeded = Signal(object)  # AnalysisResult, when it analyzed
    found = Signal(object)      # DirectionSearch, when it was asked to find directions
    compared = Signal(object)   # InfillComparison, when it was asked to compare walls and infill
    failed = Signal(str)        # what went wrong; empty when it was stopped

    def __init__(self, part: Part, setup: Setup, parent=None, result: AnalysisResult | None = None,
                 find: bool = False, draft: AnalysisResult | None = None, compare: bool = False,
                 known: dict[str, AnalysisResult] | None = None, previous=None):
        super().__init__(parent)
        self.part, self.setup, self.result, self.find = part, setup, result, find
        self.draft = draft  # a Draft analysis of the setup, if there is one: at Fine it needn't be made again
        self.compare, self.known, self.previous = compare, known, previous
        self.stop_requested = threading.Event()

    def run(self):
        stop = self.stop_requested.is_set
        share = 0.8 if self.find and self.result is None else 0.0 if self.find else 1.0  # of the progress bar
        try:
            if self.compare:
                self.compared.emit(compare_infill(self.part, self.setup, self.known, should_stop=stop,
                                                  progress=self.progressed.emit, previous=self.previous))
                return
            result = self.result
            if result is None:
                result = run_analysis(self.part, self.setup, should_stop=stop, draft=self.draft,
                                      progress=lambda text, f: self.progressed.emit(text, share * f))
                self.succeeded.emit(result)
            if self.find:
                search = find_directions(self.part, self.setup, result, should_stop=stop,
                                         progress=lambda text, f: self.progressed.emit(text, share + (1 - share) * f))
                self.found.emit(search)
        except Stopped:
            self.failed.emit("")
        except AnalysisError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # a bug: report it rather than lose it in the background
            self.failed.emit(f"Something went wrong: {type(exc).__name__}: {exc}")


class AnalysisPanel(QWidget):
    changed = Signal()           # the print direction, overhang limit, detail or infill was edited
    analyzeRequested = Signal()
    findRequested = Signal()     # "Find best direction"
    compareRequested = Signal()  # "Compare walls and infill"
    stopRequested = Signal()
    exportRequested = Signal()   # "Export for printing…": the part as it is
    shownChanged = Signal()      # a different result row is selected: see shown()
    layersToggled = Signal(bool)  # "Layer lines" ticked or not

    def __init__(self, parent=None):
        super().__init__(parent)
        self.part: Part | None = None
        self.setup = Setup()
        self.selection: list[int] = []
        self._search: DirectionSearch | None = None
        self._infill_rows: list[tuple[InfillChoice, CaseCheck | None]] = []
        self._building = False
        self._blocked = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        print_box = QGroupBox("Printing")
        form = QFormLayout(print_box)
        self.side_combo = _combo()
        self.side_combo.setToolTip("Which side of the part faces up on the printer. The layers stack in this direction.")
        self.side_combo.currentIndexChanged.connect(self._on_side)
        form.addRow("Print with", self.side_combo)
        self.layers_check = QCheckBox("Layer lines")
        self.layers_check.setChecked(True)
        self.layers_check.setToolTip("Lines around the part where the layers meet, to see how they run this way. Real "
                                     "layers are 0.2 mm, too close to tell apart, so it draws every few.")
        self.layers_check.toggled.connect(self.layersToggled)
        form.addRow("", self.layers_check)
        self.lay_button = QPushButton("Lay selected face on the bed")
        self.lay_button.setToolTip("Print with the selected flat face down on the bed.")
        self.lay_button.clicked.connect(self.lay_selected_face)
        form.addRow(self.lay_button)
        self.find_button = QPushButton("Find best direction")
        self.find_button.setToolTip("Check about 200 print directions against the stresses and suggest the best few, "
                                    "printed solid. Always at Fine detail: it analyzes at Fine first, unless there are "
                                    "current Fine results. Then compare walls and infill for the direction you pick.")
        self.find_button.clicked.connect(self.findRequested)
        form.addRow(self.find_button)
        self.directions_list = WrappedList()
        self.directions_list.setToolTip("Click one to print that way.")
        self.directions_list.currentRowChanged.connect(self._on_direction)
        form.addRow(self.directions_list)
        self.directions_note = QLabel()
        self.directions_note.setWordWrap(True)
        self.directions_note.setTextFormat(Qt.TextFormat.RichText)
        form.addRow(self.directions_note)
        self.overhang_spin = QDoubleSpinBox()
        self.overhang_spin.setRange(*OVERHANG_RANGE)
        self.overhang_spin.setDecimals(0)
        self.overhang_spin.setSingleStep(5.0)
        self.overhang_spin.setSuffix("°")
        self.overhang_spin.setToolTip("How far past vertical a surface can lean before it needs supports. Bambu's "
                                      "PLA Basic sheet says up to 55°. Used when finding print directions.")
        self.overhang_spin.valueChanged.connect(self._on_overhang)
        form.addRow("Overhangs up to", self.overhang_spin)
        self.detail_combo = _combo()
        for key, text in DETAIL_LEVELS.items():
            self.detail_combo.addItem(text, key)
            self.detail_combo.setItemData(self.detail_combo.count() - 1, DETAIL_TIPS[key], Qt.ItemDataRole.ToolTipRole)
        self.detail_combo.currentIndexChanged.connect(self._on_detail)
        form.addRow("Detail", self.detail_combo)
        note = QLabel("Prints are weakest across the layers, so the print direction changes how strong the part is.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {MUTED};")
        form.addRow(note)
        layout.addWidget(print_box)

        infill_box = QGroupBox("Walls and infill")
        self.infill_box = infill_box
        form = QFormLayout(infill_box)
        self.infill_combo = _combo()
        self.infill_combo.setToolTip(
            f"How the part is filled: walls around each layer, {TOP_LAYERS} solid layers under the top and "
            f"{BOTTOM_LAYERS} over the bottom, and gyroid infill inside. Analyze, the colors and the export use it. "
            "Custom… makes your own.")
        self.infill_combo.currentIndexChanged.connect(self._on_infill)
        form.addRow("Infill", self.infill_combo)
        self.custom_row = QWidget()  # your own walls and infill, while it's picked
        row = QHBoxLayout(self.custom_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.walls_spin = QSpinBox()
        self.walls_spin.setRange(*CUSTOM_WALLS)
        self.walls_spin.setToolTip("How many walls go around each layer (Bambu Studio's wall loops).")
        self.percent_spin = QSpinBox()
        self.percent_spin.setRange(*CUSTOM_PERCENT)
        self.percent_spin.setSingleStep(5)
        self.percent_spin.setSuffix("%")
        self.percent_spin.setToolTip("How dense the gyroid infill inside the walls is (Bambu Studio's sparse "
                                     "infill density).")
        for text, spin in (("Walls", self.walls_spin), ("Infill", self.percent_spin)):
            spin.valueChanged.connect(self._on_custom)
            row.addWidget(QLabel(text))
            row.addWidget(spin, 1)
        form.addRow("", self.custom_row)
        self.custom_note = QLabel(UNTESTED)
        self.custom_note.setWordWrap(True)
        self.custom_note.setStyleSheet(f"color: {WARNING};")
        form.addRow(self.custom_note)
        self.spot_spin = QSpinBox()
        self.spot_spin.setRange(*SPOT_START_RANGE)
        self.spot_spin.setSingleStep(5)
        self.spot_spin.setSuffix("%")
        self.spot_spin.setToolTip(
            "The least infill a spot of denser infill gets, when Compare walls and infill looks for spots that make a "
            "light option hold. A spot that needs only a little more than the rest gets this; one that needs more "
            "goes up to 50%, then solid. Compare again after changing it.")
        self.spot_spin.valueChanged.connect(self._on_spot_start)
        form.addRow("Spots start at", self.spot_spin)
        self.compare_button = QPushButton("Compare walls and infill")
        self.compare_button.setToolTip("Analyze the part with each of these, printed in the direction above, and "
                                       "compare how strong and heavy each is and how long it takes to print. At Fine "
                                       "detail: about half a minute each for a part like the sample bracket.")
        self.compare_button.clicked.connect(self.compareRequested)
        form.addRow(self.compare_button)
        self.infill_list = WrappedList()
        self.infill_list.setToolTip("Click one to print with it.")
        self.infill_list.currentRowChanged.connect(self._on_infill_row)
        form.addRow(self.infill_list)
        self.infill_note = QLabel()
        self.infill_note.setWordWrap(True)
        self.infill_note.setTextFormat(Qt.TextFormat.RichText)
        form.addRow(self.infill_note)
        layout.addWidget(infill_box)

        run_row = QHBoxLayout()
        self.analyze_button = QPushButton("Analyze")
        self.analyze_button.clicked.connect(self.analyzeRequested)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stopRequested)
        run_row.addWidget(self.analyze_button, 1)
        run_row.addWidget(self.stop_button)
        layout.addLayout(run_row)
        self.export_button = QPushButton("Export for printing…")
        self.export_button.setToolTip("Save the part as it is as a 3MF file for Bambu Studio (or as STL), turned to "
                                      "the print direction above, flat on the bed and in the middle of the plate.")
        self.export_button.clicked.connect(self.exportRequested)
        layout.addWidget(self.export_button)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(8)
        layout.addWidget(self.progress)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.status_label)

        self.results_box = ResultsBox()
        self.results_box.shownChanged.connect(self.shownChanged)
        self.results_list, self.details_label = self.results_box.results_list, self.results_box.details_label
        layout.addWidget(self.results_box, 1)

        self.set_project(None, Setup())

    # ------------------------------------------------------------ public

    @property
    def layer_lines(self) -> bool:
        """Whether the 3D view shows where the layers meet."""
        return self.layers_check.isChecked()

    def set_project(self, part: Part | None, setup: Setup) -> None:
        self.part, self.setup, self.selection = part, setup, []
        self.results_box.setup = setup
        self.show_directions(None)
        self.show_infill(None)
        self.refresh()
        self.set_running(False)
        self.set_status("")
        self.show_checks(None)
        for widget in (self.side_combo.parentWidget(), self.infill_box, self.analyze_button, self.results_box):
            widget.setEnabled(part is not None)

    def refresh(self) -> None:
        """Show the setup's print direction, overhang limit, detail and infill (after they changed elsewhere)."""
        self._building = True
        model_up = self.setup.up_axis
        self.side_combo.clear()
        for side in PRINT_SIDES:
            text = f"{side.replace('-', '−')} up" + (" (as modeled)" if side == model_up else "")
            self.side_combo.addItem(text, side)
        up = self.setup.print_up_vector()
        match = next((i for i, side in enumerate(PRINT_SIDES) if np.allclose(AXES[side], up, atol=1e-6)), None)
        if match is None:
            self.side_combo.addItem("Tilted: a face on the bed" if self._face_down(up) else "Tilted", None)
            match = len(PRINT_SIDES)
        self.side_combo.setCurrentIndex(match)
        self.overhang_spin.setValue(self.setup.overhang_limit)
        self.detail_combo.setCurrentIndex(max(self.detail_combo.findData(self.setup.detail), 0))
        self.spot_spin.setValue(self.setup.spot_percent)
        self._show_infill_setting()
        self._building = False
        self._update_lay_button()
        self._select_direction()
        self._select_infill()

    def _show_infill_setting(self) -> None:
        """Set the Infill setting to the setup's: the options, then your own (or "Custom…" to
        make it), with boxes for its walls and infill while it's picked. With solid spots it
        gets an item of their own, right after the infill they're for, while the setup has them."""
        combo = self.infill_combo
        combo.clear()
        for option in OPTIONS.values():
            combo.addItem(infill_text(option), option.key)
        custom = custom_option(self.setup.custom_infill)
        combo.addItem(infill_text(custom) if custom is not None else "Custom…",
                      custom.key if custom is not None else CUSTOM_ITEM)
        combo.setItemData(combo.count() - 1, "Your own walls and infill, gyroid like the others.",
                          Qt.ItemDataRole.ToolTipRole)
        option = infill_option(self.setup.infill)
        at = max(combo.findData(option.key), 0)
        if self.setup.spots() is not None:
            at += 1
            combo.insertItem(at, f"{option.label}, {self.setup.spots().label}", SPOTS_ITEM)
        combo.setCurrentIndex(at)
        self.custom_row.setVisible(option.custom)
        self.custom_note.setVisible(option.custom and option.untested)
        if option.custom:
            self.walls_spin.setValue(option.walls)
            self.percent_spin.setValue(round(option.density * 100))

    def _face_down(self, up) -> bool:
        """Whether some flat face points straight down when printing with `up` up."""
        flats = [f.normal for f in (self.part.features if self.part else []) if f.kind == "flat" and f.normal is not None]
        return any(np.dot(n, up) < -1.0 + 1e-6 for n in flats)

    def set_selection(self, features: list[int]) -> None:
        self.selection = list(features)
        self._update_lay_button()

    def set_running(self, running: bool) -> None:
        for button in (self.analyze_button, self.find_button, self.compare_button):
            button.setEnabled(not running and not self._blocked and self.part is not None)
        self.export_button.setEnabled(not running and self.part is not None)
        self.stop_button.setEnabled(running)
        self.progress.setVisible(running)
        if running:
            self.progress.setValue(0)
            self.set_status("Starting…")

    def set_progress(self, text: str, fraction: float) -> None:
        self.progress.setValue(int(1000 * min(max(fraction, 0.0), 1.0)))
        self.set_status(html.escape(text) + "…" if fraction < 1 else html.escape(text))

    def set_status(self, text: str, color: str | None = None) -> None:
        """A line under the Analyze and Export buttons (rich text)."""
        self.status_label.setText(f"<span style='color:{color}'>{text}</span>" if color and text else text)
        self.status_label.setVisible(bool(text))

    def set_blocked(self, blocked: bool) -> None:
        """While the optimizer runs, the analysis waits."""
        self._blocked = blocked
        for button in (self.analyze_button, self.find_button, self.compare_button):
            button.setEnabled(not blocked and not self.stop_button.isEnabled() and self.part is not None)

    def show_checks(self, checks: list[CaseCheck] | None, envelope: CaseCheck | None = None,
                    result: AnalysisResult | None = None, message: str = "") -> None:
        """Fill the results list, or with no checks show `message` instead."""
        self.results_box.show_checks(checks, envelope, result, message)

    def shown(self) -> tuple[CaseCheck | None, int | None]:
        """The result shown in the 3D view, and its load case (None for all load cases)."""
        return self.results_box.shown()

    def show_directions(self, search: DirectionSearch | None, message: str = "") -> None:
        """List the suggested print directions, or with none show `message` (if any)."""
        if search is not None and search is self._search:
            self._select_direction()  # already listed
            return
        self._search = search
        suggestions = search.suggestions if search is not None else []
        self._building = True
        self.directions_list.clear()
        for d in suggestions:
            self.directions_list.addItem(QListWidgetItem(_status_icon(d.ratio >= 1.0), self._direction_text(d)))
        self._building = False
        self.directions_list.setVisible(bool(suggestions))
        self.directions_list.fit()
        if search is None:
            note = f"<span style='color:{MUTED}'>{html.escape(message)}</span>" if message else ""
        else:
            note = self._directions_note(search)
        self.directions_note.setText(note)
        self.directions_note.setVisible(bool(note))
        settle(self.directions_note)
        self._select_direction()

    def _direction_text(self, d: PrintDirection) -> str:
        """Two lines: the direction and what's on the bed, then how it does; with a line on
        top for the strongest on a face and the strongest overall (see direction_title)."""
        title = direction_title(d, self._search)
        where, how = direction_lines(d, self._search, self.part, self.setup.up_axis)
        return f"{title}\n{where}\n{how}" if title else f"{where}\n{how}"

    def _directions_note(self, search: DirectionSearch) -> str:
        """Under the suggestions: what was checked and left out, and how one gets picked."""
        checked = len(search.directions)
        out = []
        for reason, why in ((SMOOTH_OUT, "a smooth face would overhang"), (TOO_BIG, "it wouldn't fit the printer")):
            n = search.left_out(reason)
            if n:
                out.append(f"{n} because {why}")
        left_out = f" Left out: {', '.join(out)}." if out else ""
        if not search.suggestions:
            return (f"<span style='color:{WARNING}'>None of the {checked} directions checked work.{left_out} "
                    f"Try a bigger overhang limit, or fewer smooth faces.</span>")
        lines = [f"Checked {checked} directions, the strongest fine-tuned.{left_out}"]
        allowed = [d for d in search.directions if not d.ruled_out]
        best = max(d.ratio for d in allowed)
        if math.isfinite(best) and sum(d.ratio >= 0.99 * best for d in allowed) >= len(allowed) / 2:
            lines.append("Most directions are about as strong for this part, so supports, height and the base decided.")
        on_face, overall = search.on_face, search.overall
        if overall is not None and on_face is not None and search.choice is None:
            lines.append(f"Balanced on an edge or a corner it's only {more(overall.ratio / on_face.ratio - 1.0)} "
                         "stronger, too close to call.")
        balanced = any(not search.stands(d) and d is not overall for d in allowed)
        if len(search.suggestions) < SHOWN and len(allowed) > len(search.suggestions):
            others = (f"within {APART:g}° of these, no better on any count, or balanced on an edge or a corner"
                      if balanced else f"within {APART:g}° of these, or no better on any count")
            lines.append(f"The others are {others}.")
        if not infill_option(self.setup.infill).solid:
            lines.append("These are for printing it solid: with walls and infill it holds less.")
        if search.choice is not None:
            lines.append("When they're found, the first two show side by side in the 3D view to pick one. "
                         "Click a row to print that way.")
        else:
            lines.append("The first one is picked when they're found. Click another to print that way.")
        return f"<span style='color:{MUTED}'>{html.escape(' '.join(lines), quote=False)}</span>"

    def show_infill(self, rows: list[tuple[InfillChoice, CaseCheck | None]] | None, message: str = "",
                    spots_note: str = "") -> None:
        """List the compared walls and infill options, each with how it does in all its load
        cases together, or with none show `message` (if any). `spots_note` says why there are
        no solid spots among them, when they were looked for (see analysis.solid_spots)."""
        rows = rows or []
        self._infill_rows = rows
        holding = [choice.plan.grams for choice, worst in rows if worst is None or worst.ok]
        lightest = min(holding, default=None)
        self._building = True
        self.infill_list.clear()
        for choice, worst in rows:
            plan = choice.plan
            first = f"{choice.label} · {plan.grams:.0f} g · about {print_time(plan.seconds)}"
            if worst is None:
                second = "no load stresses it"
            else:
                second = f"holds {times(worst.holds)}, needs {factor(worst.required)}"
            best = lightest is not None and plan.grams == lightest
            item = QListWidgetItem(_status_icon(worst is None or worst.ok),
                                   f"{first}\n{second}{' · lightest that holds' if best else ''}")
            if best:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            self.infill_list.addItem(item)
        self._building = False
        self.infill_list.setVisible(bool(rows))
        if rows:
            self.infill_list.fit()
            note = (f"Gyroid infill, with {TOP_LAYERS} solid layers under the top and {BOTTOM_LAYERS} over the "
                    "bottom. Print times are rough, without heating up. Click one to print with it.")
            spotted = [choice.spots for choice, _worst in rows if choice.spots is not None]
            labels = sorted({spots.label for spots in spotted}, reverse=True)  # "solid where loaded" first
            if labels:
                levels = [f"{level:.0%}" if level < 1.0 else "solid"
                          for level in sorted({level for s in spotted if not s.solid for level in s.levels})]
                levels = " or ".join(levels) if len(levels) < 3 else f"{', '.join(levels[:-1])} or {levels[-1]}"
                named = " and ".join(f"“{label}”" for label in labels)
                named = named[0] + named[1].upper() + named[2:]
                how = {"solid where loaded": "solid", "denser where loaded": f"denser ({levels})"}
                note += (f" {named} print{'s' if len(labels) == 1 else ''} the infill "
                         f"{' or '.join(how[label] for label in labels)} only in spots around where it's loaded "
                         "most, shown in amber when it's picked. The 3MF gets them as modifiers.")
            if spots_note:
                note += " " + spots_note
            areas = len(self.setup.infill_areas())
            if areas:
                note += (" Your own infill area prints with its own walls and infill in all of them but Solid." if
                         areas == 1 else
                         " Your own infill areas print with their own walls and infill in all of them but Solid.")
            if any(choice.option.untested for choice, _worst in rows):
                note += " " + UNTESTED
            custom = custom_option(self.setup.custom_infill)
            if (custom is not None and same_option(custom) is None
                    and not any(choice.option.key == custom.key for choice, _worst in rows)):
                note += f" Compare again to add your own ({custom.label})."
            note = html.escape(note, quote=False)
            if lightest is None:
                note = f"<span style='color:{WARNING}'>None of these holds enough.</span> {note}"
            self.infill_note.setText(f"<span style='color:{MUTED}'>{note}</span>")
        else:
            self.infill_note.setText(f"<span style='color:{MUTED}'>{html.escape(message)}</span>" if message else "")
        self.infill_note.setVisible(bool(rows or message))
        settle(self.infill_note)
        self._select_infill()

    def _select_infill(self) -> None:
        """Highlight the compared option the infill is set to (with the same solid spots)."""
        option, spots = infill_option(self.setup.infill), self.setup.spots()
        row = next((i for i, (choice, _worst) in enumerate(self._infill_rows)
                    if choice.option.prints_like(option) and choice.spots == spots), -1)
        self._building = True
        self.infill_list.setCurrentRow(row)
        self._building = False

    def _on_infill_row(self, row: int) -> None:
        if self._building or not 0 <= row < len(self._infill_rows):
            return
        choice = self._infill_rows[row][0]
        self.setup.infill = choice.option.key
        if choice.option.custom:
            self.setup.custom_infill = choice.option.key  # an earlier one of yours, compared before
        self.setup.solid_spots = choice.spots
        self.refresh()
        self.changed.emit()

    def _on_infill(self, index: int) -> None:
        key = self.infill_combo.itemData(index)
        if self._building or index < 0 or key == SPOTS_ITEM:
            return
        if key == CUSTOM_ITEM:  # making your own: it starts out like the one picked
            base = infill_option(self.setup.infill)
            base = OPTIONS["standard"] if base.solid else base
            key = self.setup.custom_infill = custom_key(base.walls, round(base.density * 100))
        self._set_infill(key)

    def _on_custom(self, _value: int) -> None:
        if not self._building:
            self.setup.custom_infill = custom_key(self.walls_spin.value(), self.percent_spin.value())
            self._set_infill(self.setup.custom_infill)

    def _on_spot_start(self, value: int) -> None:
        if not self._building:
            self.setup.spot_percent = int(value)
            self.changed.emit()

    def _set_infill(self, key: str) -> None:
        self.setup.infill = key
        self.setup.solid_spots = None  # an infill picked on its own prints it all the same
        self._building = True
        self._show_infill_setting()
        self._building = False
        self._select_infill()
        if self._search is not None:
            self.directions_note.setText(self._directions_note(self._search))  # it tells whether they're for solid
        self.changed.emit()

    def _select_direction(self) -> None:
        """Highlight the suggestion the print direction is set to, if it's one of them."""
        suggestions = self._search.suggestions if self._search is not None else []
        up = self.setup.print_up_vector()
        row = next((i for i, d in enumerate(suggestions) if np.dot(d.up, up) > 1.0 - 1e-9), -1)
        self._building = True
        self.directions_list.setCurrentRow(row)
        self._building = False

    def _on_direction(self, row: int) -> None:
        if self._building or self._search is None or not 0 <= row < len(self._search.suggestions):
            return
        self.use_direction(self._search.suggestions[row].up)

    def use_direction(self, up) -> bool:
        """Print with `up` pointing up, as a click on a suggestion does (Find best direction
        picks the first this way). Returns whether that changed the print direction: only
        then is it an edit."""
        up = np.asarray(up, dtype=float)
        if np.allclose(up / np.linalg.norm(up), self.setup.print_up_vector(), atol=1e-9):
            return False
        self._set_print_up(up)
        self.refresh()
        self.changed.emit()
        return True

    def _on_overhang(self, value: float) -> None:
        if not self._building:
            self.setup.overhang_limit = float(value)
            self.changed.emit()

    # ------------------------------------------------------------ print direction

    def lay_selected_face(self) -> None:
        feature = self._selected_flat()
        if feature is None:
            return
        up = -np.asarray(feature.normal, dtype=float)
        self._set_print_up(up / np.linalg.norm(up))
        self.refresh()
        self.changed.emit()

    def _selected_flat(self):
        if self.part is None or len(self.selection) != 1:
            return None
        feature = self.part.features[self.selection[0]]
        return feature if feature.kind == "flat" and feature.normal is not None else None

    def _update_lay_button(self) -> None:
        self.lay_button.setEnabled(self._selected_flat() is not None)

    def _set_print_up(self, up) -> None:
        up = np.asarray(up, dtype=float)
        same = np.allclose(up, self.setup.up_vector(), atol=1e-9)
        self.setup.print_up = None if same else tuple(float(v) + 0.0 for v in up)  # + 0.0: no -0.0

    def _on_side(self, index: int) -> None:
        side = self.side_combo.itemData(index)
        if self._building or side is None:
            return
        self._set_print_up(AXES[side])
        if self.side_combo.count() > len(PRINT_SIDES):
            self.refresh()  # drop the "tilted" entry
        self._select_direction()
        self.changed.emit()

    def _on_detail(self, index: int) -> None:
        if not self._building and index >= 0:
            self.setup.detail = self.detail_combo.itemData(index)
            self.changed.emit()



class ResultsBox(QGroupBox):
    """How each load case does: a row per case (and one for all of them), with the details of
    the selected row underneath. The selected row is what the 3D view shows."""
    shownChanged = Signal()

    def __init__(self, title: str = "Results", parent=None):
        super().__init__(title, parent)
        self.setup = Setup()
        self._checks: list[CaseCheck] = []
        self._cases: list[int | None] = []  # load case of each row; None for all of them
        self._result: AnalysisResult | None = None
        self._footer: list[str] | None = None
        self._building = False
        layout = QVBoxLayout(self)
        self.results_list = QListWidget()
        self.results_list.setWordWrap(True)
        self.results_list.setMinimumHeight(80)
        self.results_list.currentRowChanged.connect(self._on_row)
        layout.addWidget(self.results_list)
        self.details_label = QLabel()
        self.details_label.setWordWrap(True)
        self.details_label.setTextFormat(Qt.TextFormat.RichText)
        self.details_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.details_label, 1)

    def show_checks(self, checks: list[CaseCheck] | None, envelope: CaseCheck | None = None,
                    result: AnalysisResult | None = None, message: str = "", footer: list[str] | None = None) -> None:
        """Fill the list, or with no checks show `message` instead. `footer` (rich text lines)
        goes under the details; by default it tells about the voxels and the solve."""
        previous = self._cases[self.results_list.currentRow()] if 0 <= self.results_list.currentRow() < len(self._cases) else None
        self._building = True
        self.results_list.clear()
        self._checks, self._cases, self._result, self._footer = [], [], result, footer
        if checks:
            if len(checks) > 1 and envelope is not None:
                self._checks.append(envelope)
                self._cases.append(None)
            self._checks += checks
            self._cases += list(range(len(checks)))
            for c in self._checks:
                verdict = f"holds {times(c.holds)}, needs {factor(c.required)}"
                self.results_list.addItem(QListWidgetItem(_status_icon(c.ok), f"{c.name}: {verdict}"))
            row = self._cases.index(previous) if previous in self._cases else 0
            self.results_list.setCurrentRow(row)
        self.results_list.setVisible(bool(checks))
        self._building = False
        if checks:
            self._show_details()
        else:
            self.details_label.setText(f"<span style='color:{MUTED}'>{html.escape(message)}</span>" if message else "")

    def shown(self) -> tuple[CaseCheck | None, int | None]:
        """The selected result, and its load case (None for all load cases)."""
        row = self.results_list.currentRow()
        if 0 <= row < len(self._checks):
            return self._checks[row], self._cases[row]
        return None, None

    def _on_row(self, _row: int) -> None:
        if not self._building:
            self._show_details()
            self.shownChanged.emit()

    def _show_details(self) -> None:
        c, case_index = self.shown()
        if c is None:
            self.details_label.setText("")
            return
        lines = []
        if c.weakest is None:
            lines.append("This load doesn't stress the part at all.")
        else:
            needs = f"Needs {factor(c.required)}"
            if case_index is not None and case_index < len(self.setup.cases):
                case = self.setup.cases[case_index]
                reasons = [f"safety factor {self.setup.safety_factor:g}"]
                if case.constant:
                    reasons.append(f"×{CONSTANT_LOAD_FACTOR:g} for a constant load")
                if case.shock:
                    reasons.append(f"×{SHOCK_FACTOR:g} for shock")
                needs += f" ({', '.join(reasons)})"
            if c.ok:
                lines.append(f"<b>Strong enough.</b> Breaks at about {times(c.holds)} the load. {needs}.")
            else:
                lines.append(f"<b>Too weak.</b> Breaks at about {times(c.holds)} the load. {needs}.")
            lines.append(f"Weakest spot: near {html.escape(c.near)} ({html.escape(c.mode)}).")
            if c.mode == MODE_NAMES[INFILL]:
                lines.append("That's inside, under the walls and solid layers, so the colors on the surface don't "
                             "show it.")
            if not c.ok:
                if c.mode.startswith("layers"):
                    lines.append("Another print direction may help: the layers give way here.")
                elif c.mode == MODE_NAMES[INFILL]:
                    lines.append("The infill gives way here: more walls or denser infill helps. Compare walls and "
                                 "infill to see which holds.")
                else:
                    lines.append("It's the plastic itself giving way here, so it needs more material.")
            if c.draft_holds is not None and math.isfinite(c.draft_holds) and math.isfinite(c.holds):
                lines.append(self._compared_with_draft(c))
        lines.append(f"Moves up to {c.max_move:.2f} mm under the load.")
        cases = self._result.cases if self._result is not None else []
        touching = cases[case_index].touching if case_index is not None and case_index < len(cases) else None
        if touching is not None:
            if touching >= 0.995:
                lines.append("It presses on all of the face it rests against.")
            elif touching <= 0.0:
                lines.append("It lifts off all of the face it rests against: the other supports hold it.")
            else:
                share = f"{touching * 100:.0f}%" if touching >= 0.01 else "under 1%"
                lines.append(f"It presses on {share} of the face it rests against. The rest lifts off.")
        if self._footer is not None:
            lines += self._footer
        elif self._result is not None:
            model = self._result.model
            option = infill_option(self._result.infill)
            spots = f", {self._result.spots}" if self._result.spots else ""
            areas = self._result.areas
            if areas:
                spots += ", with your own infill area" if areas == 1 else f", with your {areas} own infill areas"
            filled = "" if option.solid else f"Printed with {option.label} (gyroid){spots}. "
            if option.untested:
                filled += UNTESTED + " "
            lines.append(f"<span style='color:{MUTED}'>{filled}{model.n_elements:,} voxels of {model.h:g} mm, "
                         f"solved in {self._result.seconds:.1f} s. The color map shows how much of the "
                         f"allowed strength each spot uses.</span>")
            lines += [f"<span style='color:{WARNING}'>{html.escape(n)}</span>" for n in self._result.notes]
        self.details_label.setText("<br>".join(lines))

    @staticmethod
    def _compared_with_draft(c: CaseCheck) -> str:
        """At Fine: whether the number has settled since Draft (see analysis.UNSETTLED)."""
        draft = times(c.draft_holds)
        if c.unsettled:
            return (f"<span style='color:{WARNING}'>Draft read {draft}. A drop like that usually means a sharp or "
                    "tight corner at the weakest spot, too small for the voxels to follow, so the real number could "
                    "be lower still. A bigger fillet there helps.</span>")
        if c.holds <= (1.0 + UNSETTLED) * c.draft_holds:
            text = f"Draft read {draft}, about the same, so the voxels are small enough here."
        else:
            text = f"Draft read {draft}. Fine is the more exact of the two."
        return f"<span style='color:{MUTED}'>{text}</span>"
