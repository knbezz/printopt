"""Main window."""

from __future__ import annotations

import copy
import html
import math
import sys
import threading
from dataclasses import fields, replace
from functools import partial
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QEventLoop, QLocale, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QImage, QKeyEvent, QKeySequence, QPainter
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QFileDialog,
    QGroupBox,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .analysis import (
    AnalysisResult, InfillComparison, check, compare_signature, held_points, solve_signature, worst_of,
)
from .analysis_panel import AnalysisPanel, AnalysisThread, direction_lines, direction_title, factor, times
from .body_dialog import pick_body
from .choice import DirectionChoice
from .formats import CLOSED_SUFFIXES, PART_FILTERS, PART_SUFFIXES, load_part, part_of, patterns, read_bodies
from .geometry import Part, part_from_shape
from .history import SetupHistory
from .infill import BOTTOM_LAYERS, LAYER_HEIGHT, SOLID, TOP_LAYERS, InfillOption, infill_option
from .materials import PLA_BASIC
from .optimize import OptimizationResult, optimize_signature, result_record
from .optimize_panel import OptimizePanel, OptimizeThread, duration
from .orientation import DirectionSearch, PrintDirection, printing_measures, search_signature, stands_on_a_face
from .output import ShapeError, infill_areas, part_as_is, plate_turn, write_print_file
from .overlays import evened_colors, feature_colors, held_areas, roles_of, symbols
from .project import FILE_SUFFIX, Setup, read_project, save_project, saved_optimization, setup_from_project
from .samples import SAMPLES
from .setup_panel import MUTED, WARNING, SetupPanel
from .strength import ALONG, INFILL, MODE_NAMES
from .viewer import BASE, EDGE_COLOR, PartView

BUILD_VOLUME_MM = 256  # Bambu Lab P1S: 256 x 256 x 256 mm
PROJECT_DIR = Path(__file__).resolve().parents[2]
PARTS_FILTER = f"Parts ({patterns(PART_SUFFIXES)})"
PROJECT_FILTER = f"printopt projects (*{FILE_SUFFIX})"
PRINT_FILTERS = {".3mf": "3MF for Bambu Studio (*.3mf)", ".stl": "STL (*.stl)"}
# For the label in the 3D view: shorter, and saying when the spot is inside, under the colors.
SPOT_MODES = {MODE_NAMES[ALONG]: "plastic breaking", MODE_NAMES[INFILL]: "infill breaking inside"}
ANALYSES_KEPT = 8  # recent analyses kept, so going back to a setup (an infill, say) shows its results at once


def spot_label(shown) -> str:
    """What the weakest spot's label in the 3D view says about a case (a CaseCheck): how much of
    the allowed strength it uses there and how it would break, like "Weakest spot: 36% used
    (layers sliding)"."""
    how = SPOT_MODES.get(shown.mode, shown.mode)
    return f"{'Weakest spot' if shown.ok else 'Too weak here'}: {shown.peak_use:.0f}% used ({how})"


def short_spot_label(shown) -> str:
    """The same, short, for a small view: like "36% used"."""
    return f"{shown.peak_use:.0f}% used" if shown.ok else f"Too weak: {shown.peak_use:.0f}% used"


def slicer_notes(option: InfillOption, stl: bool, smooth: bool, spots=(), areas: int = 0) -> list[str]:
    """What an exported file tells Bambu Studio: the walls and infill the strength check
    assumes, with solid or denser spots (modifiers set to their infill: `spots` has each one's,
    0 to 1), your own infill `areas` (modifiers with their own walls and infill) and, with
    `smooth` faces, support blockers on them (see output.write_3mf). An `stl` carries none of
    these, so then they say what to set in Bambu Studio."""
    spots = list(spots)
    if stl:
        if option.solid:
            notes = ["An STL carries no print settings, so set the infill to 100% in Bambu Studio: the strength "
                     "check assumes solid plastic."]
        else:
            notes = [f"An STL carries no print settings, so in Bambu Studio set {option.walls} wall loops and "
                     f"{option.density:.0%} sparse infill with the gyroid pattern, keeping {TOP_LAYERS} top and "
                     f"{BOTTOM_LAYERS} bottom shell layers at {LAYER_HEIGHT:g} mm: the strength check assumes that."]
        left_out = [("the solid spots" if all(s >= 1.0 for s in spots) else "the denser spots") + " it needs to hold"
                    ] if spots else []
        left_out += ["your own infill areas"] if areas else []
        if left_out:
            notes.append(f"Nor {' or '.join(left_out)}: export a 3MF to keep them.")
        if smooth:
            notes.append("Nor support blockers: if it needs supports, paint the smooth faces with Bambu Studio's "
                         "support blocker first.")
        return notes
    settings = ("100% infill" if option.solid else
                f"{option.walls} wall loops, {option.density:.0%} gyroid infill, {TOP_LAYERS} top and {BOTTOM_LAYERS} "
                f"bottom shell layers and {LAYER_HEIGHT:g} mm layers")
    if spots and all(s >= 1.0 for s in spots):
        settings += (", and a solid spot (a modifier set to 100% infill where it's loaded most)" if len(spots) == 1 else
                     f", and {len(spots)} solid spots (modifiers set to 100% infill where it's loaded most)")
    elif spots:
        levels = " or ".join(f"{level:.0%}" for level in sorted(set(spots)))
        settings += (f", and a denser spot (a modifier set to {levels} infill where it's loaded most)"
                     if len(spots) == 1 else
                     f", and {len(spots)} denser spots (modifiers set to {levels} infill where it's loaded most)")
    if areas:
        settings += (", and your own infill area (a modifier with its own walls and infill)" if areas == 1 else
                     f", and your {areas} own infill areas (modifiers with their own walls and infill)")
    notes = [f"The part comes with {settings} set for Bambu Studio, as the strength check assumes. Open the file "
             "as a project: Bambu Studio says it loads only the geometry, but the part keeps them."]
    if smooth:
        notes.append("The smooth faces are painted with Bambu Studio's support blocker, so no supports go under them.")
    return notes


class MainWindow(QMainWindow):
    analysisFinished = Signal()
    optimizationFinished = Signal()

    def __init__(self):
        super().__init__()
        self.part: Part | None = None
        self.setup = Setup()
        self.history = SetupHistory(self.setup)  # for undo and redo
        self.project_path: Path | None = None
        self.dirty = False
        self.result: AnalysisResult | None = None
        self.analyses: dict[str, AnalysisResult] = {}  # recent analyses by signature, oldest first
        self._plate_turns: dict[tuple, np.ndarray] = {}  # the view's axes on the plate, by print direction
        self.optimization: OptimizationResult | None = None
        self.directions: DirectionSearch | None = None  # the latest suggested print directions
        self._choosing: DirectionSearch | None = None  # its two strongest, to pick from side by side (see _show_choice)
        self.comparison: InfillComparison | None = None  # the latest walls and infill compared
        self._compared_checks: tuple | None = None  # (comparison, what the checks depend on, rows): see _infill_rows
        self._thread: AnalysisThread | None = None
        self._opt_thread: OptimizeThread | None = None
        self._preview = None  # the shape so far, while the optimizer runs
        samples = PROJECT_DIR / "samples"
        self._last_dir = samples if samples.is_dir() else Path.home()
        self.interactive = True  # automated runs never stop to ask which part of a file to open

        self.view = PartView(self)
        self.choice = DirectionChoice()  # in the view's place while picking a print direction
        self.view_stack = QStackedWidget()
        self.view_stack.addWidget(self.view)
        self.view_stack.addWidget(self.choice)
        self.setup_panel = SetupPanel()
        self.analysis_panel = AnalysisPanel()
        self.optimize_panel = OptimizePanel()
        splitter = QSplitter()
        side = self._build_side()
        splitter.addWidget(side)
        splitter.addWidget(self.view_stack)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([side.minimumSizeHint().width(), 1040])
        self.setCentralWidget(splitter)
        self._build_menus()

        self.view.selectionChanged.connect(self._on_view_selection)
        self.view.hoverChanged.connect(self._show_hover)
        self.view.valueHovered.connect(self._show_value)
        self.setup_panel.changed.connect(self._on_setup_changed)
        self.setup_panel.showFeatures.connect(self.view.set_selection)
        self.setup_panel.caseChanged.connect(lambda _index: self._update_overlays())
        self.analysis_panel.changed.connect(self._on_analysis_changed)
        self.analysis_panel.analyzeRequested.connect(self.start_analysis)
        self.analysis_panel.findRequested.connect(self.find_directions)
        self.analysis_panel.compareRequested.connect(self.compare_infill)
        self.analysis_panel.stopRequested.connect(self.stop_analysis)
        self.analysis_panel.exportRequested.connect(self.export_part)
        self.analysis_panel.shownChanged.connect(self._update_overlays)
        self.analysis_panel.layersToggled.connect(lambda _on: self._update_overlays())
        self.optimize_panel.changed.connect(self._on_analysis_changed)
        self.optimize_panel.optimizeRequested.connect(self.start_optimize)
        self.optimize_panel.stopRequested.connect(self.stop_optimize)
        self.optimize_panel.shownChanged.connect(self._update_overlays)
        self.optimize_panel.ghostToggled.connect(lambda _on: self._update_overlays())
        self.optimize_panel.exportRequested.connect(self.export_shape)
        self.view.designHovered.connect(self._show_design_value)
        self.choice.picked.connect(self._direction_picked)
        self.choice.kept.connect(self._keep_direction)
        self.statusBar().showMessage("Open a part to start: File → Open (Ctrl+O), or drop its file on the window.")
        self.setAcceptDrops(True)
        QApplication.instance().installEventFilter(self)  # Ctrl+Z in number boxes: see eventFilter
        self._update_title()
        self._update_edit_actions()

    # ------------------------------------------------------------ layout

    def _build_side(self) -> QWidget:
        side = QWidget()  # no fixed minimum width: its layout keeps it wide enough for the panels
        layout = QVBoxLayout(side)
        open_button = QPushButton("Open part or project…")
        open_button.clicked.connect(self.open_dialog)
        layout.addWidget(open_button)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._scrolling(self.setup_panel), "Setup")
        self.analysis_tab = self._scrolling(self.analysis_panel)  # the Print tab: the layers-only job
        self.tabs.addTab(self.analysis_tab, "Print")
        self.optimize_tab = self._scrolling(self.optimize_panel)
        self.tabs.addTab(self.optimize_tab, "Optimize")
        self.tabs.addTab(self._scrolling(self._build_part_tab()), "Part")
        self.tabs.currentChanged.connect(lambda _index: self._update_overlays())
        layout.addWidget(self.tabs, 1)

        hint = QLabel("Click a face to select it. Ctrl+click adds more. Click empty space to clear. "
                      "As in Fusion: middle-drag to pan, Shift+middle-drag to orbit, scroll to zoom, "
                      "and the cube in the corner turns to a view.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #8a8f98;")  # readable on both light and dark themes
        layout.addWidget(hint)
        return side

    def _scrolling(self, widget: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidget(widget)
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        # Scroll up and down only, and stay wide enough that nothing gets cut off at the side.
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setMinimumWidth(widget.minimumSizeHint().width() + area.verticalScrollBar().sizeHint().width())
        return area

    def _build_part_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        part_box = QGroupBox("Part")
        part_layout = QVBoxLayout(part_box)
        self.part_label = QLabel("No part loaded.")
        self.part_label.setWordWrap(True)
        self.part_label.setTextFormat(Qt.TextFormat.RichText)
        part_layout.addWidget(self.part_label)
        layout.addWidget(part_box)

        selection_box = QGroupBox("Selected")
        selection_layout = QVBoxLayout(selection_box)
        self.selection_list = QListWidget()
        self.selection_list.currentRowChanged.connect(self._show_details)
        self.details_label = QLabel("")
        self.details_label.setWordWrap(True)
        clear_button = QPushButton("Clear selection")
        clear_button.clicked.connect(lambda: self.view.set_selection([]))
        selection_layout.addWidget(self.selection_list)
        selection_layout.addWidget(self.details_label)
        selection_layout.addWidget(clear_button)
        layout.addWidget(selection_box, 1)
        return tab

    def _build_menus(self):
        file_menu = self.menuBar().addMenu("&File")
        self._add_action(file_menu, "&Open part or project…", self.open_dialog, QKeySequence.StandardKey.Open)
        samples_menu = file_menu.addMenu("Open &sample")
        for name in SAMPLES:
            self._add_action(samples_menu, name.capitalize(), partial(self.open_sample, name))
        file_menu.addSeparator()
        self._add_action(file_menu, "&Save project", self.save, QKeySequence.StandardKey.Save)
        self._add_action(file_menu, "Save project &as…", self.save_as, QKeySequence.StandardKey.SaveAs)
        file_menu.addSeparator()
        self._add_action(file_menu, "&Quit", self.close, QKeySequence.StandardKey.Quit)

        edit_menu = self.menuBar().addMenu("&Edit")
        self.undo_action = self._add_action(edit_menu, "&Undo", self.undo, QKeySequence.StandardKey.Undo)
        self.redo_action = self._add_action(edit_menu, "&Redo", self.redo, QKeySequence.StandardKey.Redo)

        view_menu = self.menuBar().addMenu("&View")
        for text, key, slot in (
            ("Fit all", "F", self.view.fit),
            ("Isometric", "1", self.view.view_iso),
            ("Top", "2", self.view.view_top),
            ("Front", "3", self.view.view_front),
            ("Right", "4", self.view.view_right),
        ):
            self._add_action(view_menu, text, slot, key)

    def _add_action(self, menu, text, slot, shortcut=None) -> QAction:
        action = QAction(text, self)
        if isinstance(shortcut, QKeySequence.StandardKey):
            action.setShortcuts(shortcut)  # all of them: Redo is Ctrl+Y and Ctrl+Shift+Z on Windows
        elif shortcut is not None:
            action.setShortcut(QKeySequence(shortcut))
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    # ------------------------------------------------------------ opening

    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open part or project", str(self._last_dir),
            f"Parts and projects ({patterns(PART_SUFFIXES)} *{FILE_SUFFIX});;" + ";;".join(PART_FILTERS)
            + f";;{PROJECT_FILTER};;All files (*)",
        )
        if path:
            self._last_dir = Path(path).parent
            self.open_file(path)

    def open_file(self, path: str | Path):
        """Open a project, or a part file: when the file holds several parts, ask which one."""
        path = Path(path)
        if path.suffix.lower() == FILE_SUFFIX:
            self.open_project(path)
            return
        if not self._maybe_save():
            return
        bodies = self._load_part(partial(read_bodies, path), path.name)
        if not bodies:
            return
        chosen = None
        if len(bodies) > 1 and self.interactive:
            chosen = pick_body(self, path.name, bodies)
            if chosen is None:
                self.statusBar().clearMessage()
                return
        part = self._load_part(partial(part_of, bodies, chosen), chosen.name if chosen else path.name)
        if part is not None:
            self._apply(part, Setup(), None)

    def open_sample(self, name: str):
        sample_file = PROJECT_DIR / "samples" / f"{name}.step"
        if sample_file.is_file():
            self.open_file(sample_file)
        elif self._maybe_save():
            part = self._load_part(lambda: part_from_shape(SAMPLES[name](), name=name), name)
            if part is not None:
                self._apply(part, Setup(), None)

    def open_project(self, path: Path):
        if not self._maybe_save():
            return
        try:
            project = read_project(path)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.critical(self, "Couldn't open the project", str(exc))
            return
        if project.part_path is None:
            QMessageBox.information(
                self, "Find the part",
                f"The part file for this project wasn't found:\n{project.data['part'].get('file')}\n\nPlease point to it.",
            )
            located, _ = QFileDialog.getOpenFileName(self, "Find the part", str(path.parent),
                                                     f"{PARTS_FILTER};;All files (*)")
            if not located:
                return
            project.part_path = Path(located)
        part = self._load_part(partial(load_part, project.part_path, project.data["part"].get("body")),
                               project.part_path.name)
        if part is None:
            return
        setup, warnings = setup_from_project(project, part)
        record = saved_optimization(project)
        if record is None and "optimization" in project.data:
            warnings.append("The optimized shape saved with it was made for the part as it was, so it was left out.")
        self._apply(part, setup, path)
        if warnings:
            QMessageBox.warning(self, "Project opened with changes", "\n\n".join(warnings))
            self._set_dirty(True)
        if record is not None:
            self.start_restore(record)

    def _load_part(self, make_part, title: str):
        """make_part() with a wait cursor; a problem shows in a message and gives None."""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.statusBar().showMessage(f"Loading {title}…")
        QApplication.processEvents()
        try:
            return self._in_background(make_part)
        except Exception as exc:  # show any load problem to the user instead of crashing
            self.statusBar().clearMessage()
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Couldn't open the part", str(exc))
            return None
        finally:
            if QApplication.overrideCursor() is not None:
                QApplication.restoreOverrideCursor()

    def _in_background(self, work):
        """work() on a thread of its own, so the window keeps drawing while a big file opens
        (clicks and keys wait). Its result, or what it raised. Without the window on screen
        (as in tests), just work()."""
        if not self.isVisible():
            return work()
        done = {}

        def run():
            try:
                done["result"] = work()
            except BaseException as exc:  # noqa: BLE001 - raised again below, on this thread
                done["error"] = exc

        thread = threading.Thread(target=run, name="printopt-load", daemon=True)
        loop = QEventLoop()
        timer = QTimer()
        timer.timeout.connect(lambda: None if thread.is_alive() else loop.quit())
        thread.start()
        timer.start(30)
        loop.exec(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        timer.stop()
        if "error" in done:
            raise done["error"]
        return done["result"]

    def _apply(self, part: Part, setup: Setup, project_path: Path | None):
        self.stop_analysis(wait=True)
        self.stop_optimize(wait=True)
        self.result = self.optimization = self.directions = self.comparison = self._compared_checks = None
        self._choosing = None
        self.analyses = {}
        self.part, self.setup, self.project_path = part, setup, project_path
        self._plate_turns = {}
        self.view.set_axes(self._view_axes(), animate=False)
        self.view.show_part(part)
        self.setup_panel.set_project(part, setup)
        self.analysis_panel.set_project(part, setup)
        self.optimize_panel.set_project(part, setup)
        self.part_label.setText(self._describe_part(part))
        self._on_view_selection([])
        self._refresh_results()
        self.history.reset(setup)
        self._update_edit_actions()
        self._set_dirty(False)
        self.statusBar().showMessage(f"Loaded {(project_path or part.source or Path(part.name)).name}.", 4000)

    def _describe_part(self, part: Part) -> str:
        sx, sy, sz = part.size
        grams = part.volume / 1000 * PLA_BASIC.density
        lines = [
            f"<b>{html.escape(part.name)}</b>",
            f"Size: {sx:.1f} × {sy:.1f} × {sz:.1f} mm",
            f"Volume: {part.volume / 1000:.2f} cm³",
            f"Weight in {PLA_BASIC.name}: {grams:.1f} g if printed solid",
            f"Holes: {len(part.features_of_kind('hole'))} · Faces: {len(part.faces)}",
        ]
        if part.from_mesh:
            lines.append(f"<span style='color:{MUTED}'>Read from a mesh: its faces were worked out from the triangles.</span>")
        if max(sx, sy, sz) > BUILD_VOLUME_MM:
            lines.append(f"<span style='color:#b45309'>Bigger than the P1S build volume ({BUILD_VOLUME_MM} mm).</span>")
        lines += [f"<span style='color:#b45309'>{html.escape(n)}</span>" for n in part.notes]
        return "<br>".join(lines)

    # ------------------------------------------------------------ saving

    def save(self) -> bool:
        if self.part is None:
            return False
        if self.project_path is None:
            return self.save_as()
        return self._write(self.project_path)

    def save_as(self) -> bool:
        if self.part is None:
            return False
        if self.project_path is not None:
            suggestion = self.project_path
        elif self.part.source is not None and self.part.body:  # one part of a file holding several
            suggestion = Path(self.part.source).parent / f"{self.part.name}{FILE_SUFFIX}"
        elif self.part.source is not None:
            suggestion = Path(self.part.source).with_suffix(FILE_SUFFIX)
        else:
            suggestion = self._last_dir / f"{self.part.name}{FILE_SUFFIX}"
        path, _ = QFileDialog.getSaveFileName(self, "Save project", str(suggestion), PROJECT_FILTER)
        if not path:
            return False
        path = Path(path)
        if path.suffix.lower() != FILE_SUFFIX:
            path = path.with_suffix(FILE_SUFFIX)
        return self._write(path)

    def _write(self, path: Path) -> bool:
        try:
            if self.part.source is None:
                # A sample made in code: save its shape next to the project so the project can point to it.
                from build123d import export_step

                step_path = path.with_suffix(".step")
                export_step(self.part.shape, str(step_path))
                self.part.source = step_path
            record = result_record(self.optimization) if self._optimization_current() else None
            save_project(path, self.part, self.setup, record)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Couldn't save the project", str(exc))
            return False
        self.project_path = path
        self._set_dirty(False)
        self.statusBar().showMessage(f"Saved {path.name}.", 4000)
        return True

    def _maybe_save(self) -> bool:
        """Before replacing or closing the project: offer to save changes. False means cancel."""
        if not self.dirty or self.part is None:
            return True
        answer = QMessageBox.question(
            self, "Save changes?", "The project has unsaved changes. Save them first?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Save:
            return self.save()
        return answer == QMessageBox.StandardButton.Discard

    def _set_dirty(self, dirty: bool):
        self.dirty = dirty
        self._update_title()

    def _update_title(self):
        if self.part is None:
            self.setWindowTitle("printopt")
            return
        name = self.project_path.name if self.project_path else self.part.name
        self.setWindowTitle(f"{name}{'*' if self.dirty else ''} – printopt")

    # ------------------------------------------------------------ setup and selection

    def _on_setup_changed(self):
        self._edited()
        self.analysis_panel.refresh()  # "as modeled" follows the model's up direction
        self.optimize_panel.refresh()
        self._set_dirty(True)
        self._refresh_results()

    def _on_analysis_changed(self):
        """The print direction, overhang limit, detail, infill or optimizer goal was edited."""
        self._edited()
        self.optimize_panel.refresh()
        self._set_dirty(True)
        self._refresh_results()

    # ------------------------------------------------------------ undo and redo

    def _edited(self) -> None:
        """Keep the setup from before an edit, for undo (see history.py). An edit picks for
        you, so the side-by-side choice of print directions goes."""
        self.history.record(self.setup)
        self._choosing = None
        self._update_edit_actions()

    def undo(self):
        self._go_to(self.history.undo(self.setup), "Undid")

    def redo(self):
        self._go_to(self.history.redo(self.setup), "Redid")

    def _go_to(self, step, done: str) -> None:
        """Show the setup that undo or redo went to: everything shows it again, and the
        results that were made for it (see _refresh_results)."""
        if step is not None and self.part is not None:
            setup, paths, label = step
            self._choosing = None
            for f in fields(Setup):  # in place: the panels share this setup
                setattr(self.setup, f.name, getattr(setup, f.name))
            cases = {path[1] for path in paths if len(path) > 1 and path[0] == "cases"}
            self.setup_panel.refresh(next(iter(cases)) if len(cases) == 1 else None)  # the case it changed
            self.analysis_panel.refresh()
            self.optimize_panel.refresh()
            self._set_dirty(True)
            self._refresh_results()
            self.statusBar().showMessage(f"{done} {label}.", 4000)
        self._update_edit_actions()

    def _update_edit_actions(self) -> None:
        """Edit → Undo and Redo say what they'd undo or redo: "Undo print direction"."""
        for action, verb, label in ((self.undo_action, "Undo", self.history.undo_label),
                                    (self.redo_action, "Redo", self.history.redo_label)):
            action.setText(f"&{verb} {label}" if label else f"&{verb}")
            action.setEnabled(label is not None and self.part is not None)

    def eventFilter(self, watched, event) -> bool:
        """Ctrl+Z and Ctrl+Y undo and redo the setup even in a number box. A number box
        changes the setup as you type, so the setup's undo covers what its own would."""
        if (event.type() == QEvent.Type.ShortcutOverride and isinstance(event, QKeyEvent)
                and (event.matches(QKeySequence.StandardKey.Undo) or event.matches(QKeySequence.StandardKey.Redo))
                and isinstance(watched, QAbstractSpinBox) and watched.window() is self):
            event.ignore()  # not for the box: the Edit menu's shortcut gets it
            return True
        return super().eventFilter(watched, event)

    def _infill_areas(self) -> list:
        """Your own infill areas' shapes (output.infill_areas), to show: none if one can't be
        made (Analyze says why)."""
        try:
            return infill_areas(self.part, self.setup)
        except ShapeError:
            return []

    def _analysis_showing(self) -> bool:
        return self.tabs.currentWidget() is self.analysis_tab

    def _optimize_showing(self) -> bool:
        return self.tabs.currentWidget() is self.optimize_tab

    def _view_axes(self):
        """Which way is up in the 3D view (see PartView.set_axes). On the Print and Optimize
        tabs, where the plate shows, the printer's: the part sits on the plate as it'll print,
        turned as in the 3MF. Elsewhere the model's own up axis, which loads like "down" go by."""
        if self.part is None or not (self._analysis_showing() or self._optimize_showing()):
            return self.setup.up_axis
        return self._plate_axes(self.setup.print_up_vector())

    def _plate_axes(self, up) -> np.ndarray:
        """The view's axes with the part on the plate printed with `up` up (see _view_axes)."""
        key = tuple(np.round(np.asarray(up, dtype=float) / np.linalg.norm(up), 9))
        if key not in self._plate_turns:  # (finding the turn to fit the plate takes a moment)
            self._plate_turns[key] = plate_turn(self.part.mesh.points, np.asarray(key)).T
        return self._plate_turns[key]

    def _update_overlays(self):
        """Draw what the current tab is about: the setup, the analysis results or the optimizer's shape."""
        if self.part is None:
            return
        self._show_choice()
        self.view.set_axes(self._view_axes())
        case = self.setup_panel.case_index
        layers = self._analysis_showing() and self.analysis_panel.layer_lines  # only where the print direction is set
        self.view.set_layer_lines(self.setup.print_up_vector() if layers else None)
        if self._analysis_showing():  # where the infill is set
            self.view.set_spots(self.setup.spots(), self._infill_areas())
        else:
            self.view.set_spots(None)
        if self._optimize_showing():
            self._show_optimization()
            return
        self.view.hide_design()
        if not self._analysis_showing():
            self.view.hide_results()
            self.view.set_bed(None)
            self.view.set_feature_colors(feature_colors(self.part, self.setup, case, BASE))
            self.view.set_symbols(symbols(self.part, self.setup, case))
            return
        self.view.set_bed(self.setup.print_up_vector())
        shown, shown_case = self.analysis_panel.shown()
        if shown is None:
            self.view.hide_results()
            self.view.set_feature_colors(feature_colors(self.part, self.setup, case, BASE))
            self.view.set_symbols(symbols(self.part, self.setup, case))
            return
        self._draw_results(self.view, self.result, shown)
        self._dark_arrows(shown_case)

    def _draw_results(self, view: PartView, result: AnalysisResult, shown, short: bool = False) -> None:
        """Color the part in `view` by how much of its strength `shown` (a CaseCheck of
        `result`) uses, and mark the weakest spot (`short`: with a short label)."""
        points = view.results_points()
        held = held_points(self.part, self.setup, points, view.results_point_features())
        # Values everywhere, held areas too: those get an exact gray cover (held_areas), which
        # looks cleaner than coloring the map's triangles gray.
        values = result.values_at(shown.use, points, np.zeros(len(points), dtype=bool))
        spot, label = None, ""
        if shown.weakest is not None:
            spot = points[np.argmin(np.linalg.norm(points - shown.weakest, axis=1))]  # on the surface
            label = short_spot_label(shown) if short else spot_label(shown)
        arrow = (shown.pull, shown.pulls) if spot is not None and shown.pull is not None else None
        view.show_results(values, spot, label, held_areas(self.part, self.setup), held, arrow)

    # ------------------------------------------------------------ picking a print direction side by side

    def _choice_due(self) -> bool:
        """Whether the side-by-side choice shows: the latest suggestions' two strongest are
        waiting to be picked from, and the Print tab is showing."""
        search = self._choosing
        return (search is not None and search is self.directions and self._analysis_showing()
                and search.signature == search_signature(self.setup) and search.choice is not None)

    def _show_choice(self) -> None:
        """Show the side-by-side choice in the 3D view's place while it's due (see
        _choice_due), each on the plate as it'll print and colored by strength used like the
        Print tab, printed solid as the search assumes; else the 3D view."""
        if not self._choice_due():
            self.view_stack.setCurrentWidget(self.view)
            return
        search = self._choosing
        pair = search.choice
        new = self.choice.search is not search
        if new:
            titles = [direction_title(d, search) for d in pair]
            details = ["\n".join(direction_lines(d, search, self.part, self.setup.up_axis)) for d in pair]
            self.choice.set_choice(self.part, search, list(pair), titles, details,
                                   [self._plate_axes(d.up) for d in pair])
            solid = replace(self.setup, detail="fine", infill=SOLID)
            result = self.analyses.get(solve_signature(solid))  # the one the search used
            for view, d in zip(self.choice.views, pair):
                view.set_bed(d.up)
                if result is None:
                    view.hide_results()
                    continue
                trial = replace(solid, print_up=tuple(float(v) for v in d.up))
                self._draw_results(view, result, worst_of(check(result, self.part, trial)), short=True)
        layers = self.analysis_panel.layer_lines
        for view, d in zip(self.choice.views, pair):
            view.set_layer_lines(d.up if layers else None)
        self.view_stack.setCurrentWidget(self.choice)
        if new:
            self.choice.home()  # now that the views have their size

    def _direction_picked(self, d: PrintDirection) -> None:
        """A pick in the side-by-side choice: print that way (a step to undo). The 3D view
        goes on from where the picked side was looking."""
        picked = self.choice.view_for(d)
        if self._choosing is None or picked is None:
            return
        self._choosing = None
        self.view_stack.setCurrentWidget(self.view)
        self.view.set_axes(picked.base_axes, animate=False)
        self.view.look_like(picked.camera())
        if not self.analysis_panel.use_direction(d.up):
            self._update_overlays()  # printing that way already: only back to the one view

    def _keep_direction(self) -> None:
        """Neither: the print direction stays as it is."""
        self._choosing = None
        self._update_overlays()
        self.statusBar().showMessage("Kept the print direction as it was.", 4000)

    def _dark_arrows(self, case: int | None) -> None:
        """The loads of a case over a color map: dark, so they don't read as the red of "too weak"."""
        arrows = symbols(self.part, self.setup, case) if case is not None else []
        self.view.set_symbols([(mesh, EDGE_COLOR) for mesh, _color in arrows])

    def _show_optimization(self):
        """The Optimize tab: the shape as it forms, then the result colored by how much of the
        allowed strength each spot uses. Before that, the part with its setup."""
        self.view.set_bed(self.setup.print_up_vector())
        ghost = self.optimize_panel.ghost
        if self._opt_thread is not None and self._preview is not None:
            self.view.show_design(self._preview, ghost=ghost)
            self._dark_arrows(self.setup_panel.case_index)
            return
        if self._optimization_current():
            result = self.optimization
            shown, shown_case = self.optimize_panel.shown()
            values, spot, label = None, None, ""
            if shown is not None:
                points = np.asarray(result.surface.points)
                values = result.analysis.values_at(shown.use, points, result.surface_held)
                if shown.weakest is not None and len(points):
                    spot = points[np.argmin(np.linalg.norm(points - shown.weakest, axis=1))]
                    label = spot_label(shown)
                if result.surface_blur is not None:
                    values = evened_colors(result.surface_blur, values, points, spot, result.analysis.model.h)
            self.view.show_design(result.surface, values, spot, label, ghost, sharp=True)
            self._dark_arrows(shown_case)
            return
        case = self.setup_panel.case_index
        self.view.hide_design()
        self.view.hide_results()
        self.view.set_feature_colors(feature_colors(self.part, self.setup, case, BASE))
        self.view.set_symbols(symbols(self.part, self.setup, case))

    def _optimization_current(self) -> bool:
        return self.optimization is not None and self.optimization.signature == optimize_signature(self.setup)

    # ------------------------------------------------------------ analysis

    def start_analysis(self):
        self._start_thread(draft=self._draft_for(self.setup))

    def find_directions(self):
        """Suggest print directions (in the background), and print the best way once they're
        found (_directions_found; undo turns it back). Always at Fine detail, since Draft
        can miss the stress peaks at small fillets and sharp corners: it analyzes at Fine
        first unless the results are current at Fine already. Then the Detail setting shows
        Fine too, so the results match the suggestions (see _switch_to_fine). It's for a
        solid print, whatever the infill: see orientation.py."""
        fine = replace(self.setup, detail="fine", infill=SOLID)
        self._start_thread(self.analyses.get(solve_signature(fine)), find=True, setup=fine,
                           draft=self._draft_for(fine))

    def compare_infill(self):
        """Compare the walls and infill options in the print direction (in the background),
        at Fine, reusing any of those analyses already made. Then the Detail setting shows
        Fine too, so picking one shows its results at once (see _switch_to_fine). Comparing again
        (with your own walls and infill added, say) reuses the solid spots found before."""
        self._start_thread(compare=True, setup=replace(self.setup, detail="fine"), previous=self.comparison)

    def _draft_for(self, setup: Setup) -> AnalysisResult | None:
        """A Draft analysis of `setup` to compare a Fine one with, so it needn't be made again.
        Only for a solid print: see analysis.run_analysis."""
        if setup.detail != "fine" or not infill_option(setup.infill).solid:
            return None
        return self.analyses.get(solve_signature(replace(setup, detail="draft")))

    def _remember(self, result: AnalysisResult) -> None:
        """Keep an analysis (and its Draft) for going back to its setup, dropping the oldest."""
        for r in (result.draft, result):
            if r is not None:
                self.analyses.pop(r.signature, None)
                self.analyses[r.signature] = r
        while len(self.analyses) > ANALYSES_KEPT:
            del self.analyses[next(iter(self.analyses))]

    def _switch_to_fine(self, setup: Setup) -> None:
        """Print directions are found, and walls and infill compared, at Fine: show Fine in the
        Detail setting too, so the results match. Not if the setup changed meanwhile."""
        def solid_fine(s: Setup) -> str:  # the print direction and infill change nothing here
            return solve_signature(replace(s, detail="fine", infill=SOLID))
        if self.setup.detail == "fine" or solid_fine(setup) != solid_fine(self.setup):
            return
        self.setup.detail = "fine"
        self._edited()
        self.analysis_panel.refresh()
        self.optimize_panel.refresh()
        self._set_dirty(True)

    def _start_thread(self, result: AnalysisResult | None = None, find: bool = False, setup: Setup | None = None,
                      draft: AnalysisResult | None = None, compare: bool = False,
                      previous: InfillComparison | None = None):
        if self.part is None or self._thread is not None or self._opt_thread is not None:
            return  # one heavy job at a time
        thread = AnalysisThread(self.part, copy.deepcopy(setup or self.setup), self, result=result, find=find,
                                draft=draft, compare=compare, known=dict(self.analyses) if compare else None,
                                previous=previous)
        thread.progressed.connect(self.analysis_panel.set_progress)
        thread.succeeded.connect(self._analysis_succeeded)
        thread.found.connect(self._directions_found)
        thread.compared.connect(self._infill_compared)
        thread.failed.connect(self._analysis_failed)
        thread.finished.connect(self._analysis_finished)
        self._thread = thread
        self.analysis_panel.set_running(True)
        self.optimize_panel.set_blocked(True)
        thread.start()

    def stop_analysis(self, wait: bool = False):
        thread = self._thread
        if thread is None:
            return
        thread.stop_requested.set()
        if wait:
            # Its messages still on the way are ignored: they come from a thread that's no longer current.
            thread.wait()
            self._thread = None
            self.analysis_panel.set_running(False)
            self.analysis_panel.set_status("")
            self.optimize_panel.set_blocked(False)

    def _analysis_succeeded(self, result: AnalysisResult):
        thread = self.sender()
        if thread is not self._thread:
            return
        self._remember(result)
        if thread.find:
            self._switch_to_fine(thread.setup)
        if not thread.find or infill_option(self.setup.infill).solid:
            self.result = result  # (the search's is for a solid print: with walls and infill, it's only kept)
        self.analysis_panel.set_status("")
        self._refresh_results()
        if self.result is result and result.signature != solve_signature(self.setup):
            self.analysis_panel.set_status("The setup changed while it ran.")

    def _directions_found(self, search: DirectionSearch):
        thread = self.sender()
        if thread is not self._thread:
            return
        self._switch_to_fine(thread.setup)
        self.directions = search
        self.analysis_panel.set_status("")
        current = search.signature == search_signature(self.setup)
        if current and search.choice is not None:
            # The strongest of all balances on an edge: it's up to you, side by side (see _show_choice).
            self._choosing = search
            self._refresh_results()
        # Otherwise the best one is picked, as a click on it would: a step to undo, and the
        # results, the list and the view follow (see _on_analysis_changed). Not if it's out of
        # date already.
        elif not (current and search.suggestions and self.analysis_panel.use_direction(search.suggestions[0].up)):
            self._refresh_results()
        if not current:
            self.analysis_panel.set_status("The setup changed while it ran.")

    def _infill_compared(self, comparison: InfillComparison):
        thread = self.sender()
        if thread is not self._thread:
            return
        for choice in comparison.choices:
            self._remember(choice.result)
        self._switch_to_fine(thread.setup)
        self.comparison = comparison
        self.analysis_panel.set_status("")
        self._refresh_results()
        if comparison.signature != compare_signature(self.setup):
            self.analysis_panel.set_status("The setup changed while it ran.")

    def _analysis_failed(self, message: str):
        if self.sender() is not self._thread:
            return
        if message:
            self.analysis_panel.set_status(html.escape(message), "#dc3c3d")
        else:
            self.analysis_panel.set_status("Stopped.")

    def _analysis_finished(self):
        thread = self.sender()
        if thread is self._thread:
            self._thread = None
            self.analysis_panel.set_running(False)
            self.optimize_panel.set_blocked(False)
            self.analysisFinished.emit()
        thread.deleteLater()

    # ------------------------------------------------------------ optimizing

    def start_optimize(self):
        self._start_opt_thread()

    def start_restore(self, record: dict):
        """Make the optimized shape saved with the project again, in the background: it's
        finished and checked as at the end of optimizing (seconds to a minute)."""
        if self._start_opt_thread(record):
            self.optimize_panel.set_status("Loading the optimized shape saved with the project…")

    def _start_opt_thread(self, record: dict | None = None) -> bool:
        if self.part is None or self._opt_thread is not None or self._thread is not None:
            return False  # one heavy job at a time
        thread = OptimizeThread(self.part, copy.deepcopy(self.setup), self, record=record)
        thread.progressed.connect(self.optimize_panel.set_progress)
        thread.previewed.connect(self._optimize_previewed)
        thread.succeeded.connect(self._optimize_succeeded)
        thread.failed.connect(self._optimize_failed)
        thread.finished.connect(self._optimize_finished)
        self._opt_thread, self._preview = thread, None
        self.optimize_panel.set_running(True)
        self.analysis_panel.set_blocked(True)
        thread.start()
        return True

    def stop_optimize(self, wait: bool = False):
        """The Stop button: finish now with the shape so far (it still gets checked). With
        `wait` (opening another part, closing): drop it and wait until it has stopped."""
        thread = self._opt_thread
        if thread is None:
            return
        if not wait:
            thread.stop_requested.set()
            self.optimize_panel.set_status("Stopping: checking the shape so far…")
            return
        thread.abort_requested.set()
        thread.wait()  # its messages still on the way are ignored: the thread is no longer current
        self._opt_thread = self._preview = None
        self.optimize_panel.set_running(False)
        self.optimize_panel.set_status("")
        self.analysis_panel.set_blocked(False)

    def _optimize_previewed(self, surface):
        if self.sender() is not self._opt_thread:
            return
        self._preview = surface
        if self._optimize_showing():
            self.view.show_design(surface, ghost=self.optimize_panel.ghost)

    def _optimize_succeeded(self, result: OptimizationResult):
        thread = self.sender()
        if thread is not self._opt_thread:
            return
        self.optimization, self._preview = result, None
        if thread.restoring:
            self.optimize_panel.set_status("")
        elif result.stopped:
            self.optimize_panel.set_status("Stopped early.")
        else:
            self.optimize_panel.set_status(f"Done in {duration(result.seconds)}.")
        self._refresh_results()
        if result.signature != optimize_signature(self.setup):
            self.optimize_panel.set_status("The setup changed while it ran.")
        elif not thread.restoring:
            self._set_dirty(True)  # the project file doesn't have the new shape yet

    def _optimize_failed(self, message: str):
        if self.sender() is not self._opt_thread:
            return
        self._preview = None
        if message:
            self.optimize_panel.set_status(html.escape(message), "#dc3c3d")
        else:
            self.optimize_panel.set_status("Stopped.")
        self._update_overlays()

    def _optimize_finished(self):
        thread = self.sender()
        if thread is self._opt_thread:
            self._opt_thread = self._preview = None
            self.optimize_panel.set_running(False)
            self.analysis_panel.set_blocked(False)
            self.optimizationFinished.emit()
        thread.deleteLater()

    def export_shape(self, path: str | Path | None = None):
        """Save the optimized shape for the slicer: 3MF (or STL), in its print direction and
        on the plate. Asks where, unless given a `path` (for automated runs)."""
        result = self.optimization
        if self.part is None or result is None or result.shape is None or not self._optimization_current():
            return
        path = self._print_path(path, f"{self.part.name} optimized")
        if path is None:
            return
        try:
            warnings = write_print_file(path, result.shape, self.setup.print_up_vector(), self.part.name,
                                        infill_option(SOLID), self.setup.smooth_faces(self.part))
        except OSError as exc:
            QMessageBox.critical(self, "Couldn't export the shape", str(exc))
            return
        self._report_export(self.optimize_panel, path, warnings)

    def export_part(self, path: str | Path | None = None):
        """Save the part as it is for the slicer (from the Print tab): 3MF (or STL), turned to
        the print direction and on the plate. Asks where, unless given a `path`."""
        if self.part is None:
            return
        path = self._print_path(path, self.part.name)
        if path is None:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)  # meshing it finely takes a moment
        problem = None
        infill, spots, areas = infill_option(self.setup.infill), self.setup.spots(), []
        try:
            areas = infill_areas(self.part, self.setup)
            warnings = write_print_file(path, part_as_is(self.part), self.setup.print_up_vector(), self.part.name,
                                        infill, self.setup.smooth_faces(self.part), spots, areas)
        except (OSError, ShapeError) as exc:
            problem = str(exc)
        finally:
            QApplication.restoreOverrideCursor()
        if problem is not None:
            QMessageBox.critical(self, "Couldn't export the part", problem)
            return
        notes = []
        if self.result is None or self.result.signature != solve_signature(self.setup):
            notes.append("Not checked with this setup yet: Analyze to see whether it holds printed this way.")
        else:
            worst = worst_of(check(self.result, self.part, self.setup))
            if worst is not None and not worst.ok:
                warnings.append(f"Too weak printed this way: it holds {times(worst.holds)} its load and needs "
                                f"{factor(worst.required)}.")
            if self.setup.detail != "fine":
                notes.append("Checked at Draft only, which can miss the stress peaks at small fillets and sharp "
                             "corners. Find best direction, or Analyze at Fine, for the final check.")
            elif worst is not None and worst.unsettled:
                notes.append(f"It holds {times(worst.holds)} at Fine but {times(worst.draft_holds)} at Draft, so its "
                             "weakest spot is too small for the voxels: the real number could be lower still.")
        self._report_export(self.analysis_panel, path, warnings, notes, infill,
                            [piece.level for piece in spots.pieces()] if spots is not None else [], len(areas))

    def _print_path(self, path: str | Path | None, name: str) -> Path | None:
        """Where to export a file for printing: `path`, or else asks (suggesting `name`.3mf)."""
        chosen = ""
        if path is None:
            folder = (self.project_path.parent if self.project_path
                      else Path(self.part.source).parent if self.part.source else self._last_dir)
            path, chosen = QFileDialog.getSaveFileName(self, "Export for printing", str(folder / f"{name}.3mf"),
                                                       ";;".join(PRINT_FILTERS.values()))
            if not path:
                return None
        path = Path(path)
        if path.suffix.lower() not in PRINT_FILTERS:
            path = path.with_name(path.name + (".stl" if chosen == PRINT_FILTERS[".stl"] else ".3mf"))
        return path

    def _report_export(self, panel, path: Path, warnings: list[str], notes: list[str] = (),
                       infill: InfillOption | None = None, spots=(), areas: int = 0) -> None:
        """Tell what was exported on the tab that exported it, with any warnings and notes, and
        what the file tells Bambu Studio (the optimizer's shapes are printed solid), with
        spots (each one's infill) and your own infill areas (see slicer_notes)."""
        stl = path.suffix.lower() == ".stl"
        smooth = bool(self.setup.smooth_faces(self.part))
        if not stands_on_a_face(self.part, self.setup.print_up_vector()):
            warnings = [*warnings, "It balances on an edge or a corner printed this way: turn on supports and a "
                                   "brim in Bambu Studio, or it can fall over."]
        if smooth and not stl and printing_measures(self.part, self.setup, self.setup.print_up_vector(),
                                                    bridge=0.0)[0]["smooth_out"]:
            warnings = [*warnings, "A smooth face overhangs printed this way, and the file blocks supports under "
                                   "it, so it may sag. Find best direction suggests ways it doesn't overhang."]
        notes = [*notes, *slicer_notes(infill or infill_option(SOLID), stl, smooth, spots, areas)]
        text = f"Exported {html.escape(path.name)}."
        text += "".join(f"<br><span style='color:{WARNING}'>{html.escape(w)}</span>" for w in warnings)
        text += "".join(f"<br><span style='color:{MUTED}'>{html.escape(n)}</span>" for n in notes)
        panel.set_status(text)
        self.statusBar().showMessage(f"Exported {path}.", 6000)

    def _refresh_results(self):
        """Check the latest results against the setup as it is now. That's quick, so a new
        safety factor or print direction shows at once; other changes need a new analysis.
        An optimized shape is made for one setup, so any change makes it out of date."""
        if self.part is None:
            return
        self.result = self.analyses.get(solve_signature(self.setup), self.result)  # back to a setup analyzed before
        if self.result is None:
            self.analysis_panel.show_checks(None, message="Analyze to see how strong the part is.")
        elif self.result.signature != solve_signature(self.setup):
            self.analysis_panel.show_checks(None, message="The setup changed since the last analysis. "
                                                          "Analyze again to see the new results.")
        else:
            checks = check(self.result, self.part, self.setup)
            self.analysis_panel.show_checks(checks, worst_of(checks), self.result)
        if self.directions is None:
            self.analysis_panel.show_directions(None)
        elif self.directions.signature != search_signature(self.setup):
            self.analysis_panel.show_directions(None, "The setup changed since these directions were found. "
                                                      "Find them again for new suggestions.")
        else:
            self.analysis_panel.show_directions(self.directions)
        if self.comparison is None:
            self.analysis_panel.show_infill(None)
        elif self.comparison.signature != compare_signature(self.setup):
            self.analysis_panel.show_infill(None, "The setup or print direction changed since these were compared. "
                                                  "Compare them again for new numbers.")
        else:
            note, start = self.comparison.note, self.comparison.spots_start()
            if start is not None and start != self.setup.spot_percent:
                note = f"{note} Compare again to look for spots that start at {self.setup.spot_percent}%.".strip()
            self.analysis_panel.show_infill(self._infill_rows(), spots_note=note)
        if self.optimization is None:
            self.optimize_panel.show_result(None, message="Optimize to find a lighter or stronger shape "
                                                          "for this setup.")
        elif not self._optimization_current():
            self.optimize_panel.show_result(None, message="The setup or goal changed since the last "
                                                          "optimization. Optimize again to see the new shape.")
        else:
            checks = check(self.optimization.analysis, self.part, self.setup)
            self.optimize_panel.show_result(self.optimization, checks, worst_of(checks))
        self._update_overlays()

    def _infill_rows(self) -> list:
        """Each compared option with how it does in all load cases together. Checking takes a
        moment, so they're only checked again when the safety factors change."""
        needs = (self.setup.safety_factor, [(c.name, c.constant, c.shock) for c in self.setup.cases])
        kept = self._compared_checks
        if kept is None or kept[0] is not self.comparison or kept[1] != needs:
            rows = [(choice, worst_of(check(choice.result, self.part,
                                            replace(self.setup, detail="fine", infill=choice.option.key,
                                                    solid_spots=choice.spots))))
                    for choice in self.comparison.choices]
            self._compared_checks = kept = (self.comparison, needs, rows)
        return kept[2]

    def _on_view_selection(self, features: list[int]):
        self.setup_panel.set_selection(features)
        self.analysis_panel.set_selection(features)
        self.selection_list.clear()
        if not self.part:
            return
        for index in features:
            self.selection_list.addItem(self.part.features[index].label)
        if features:
            self.selection_list.setCurrentRow(len(features) - 1)
        else:
            self.details_label.setText("Nothing selected.")

    def _show_details(self, row: int):
        if self.part is None or row < 0 or row >= len(self.view.selected):
            self.details_label.setText("")
            return
        feature = self.part.features[self.view.selected[row]]
        self.details_label.setText("\n".join(feature.details()))

    def _show_hover(self, index: int):
        if index < 0 or self.part is None:
            self.statusBar().clearMessage()
            return
        if self.view.showing_results:
            return  # _show_value follows with the value under the mouse
        feature = self.part.features[index]
        roles = roles_of(index, self.part, self.setup, self.setup_panel.case_index)
        used = f"  ·  {', '.join(roles)}" if roles else ""
        self.statusBar().showMessage(f"{feature.label} · {feature.details()[0]}{used}")

    def _show_value(self, value: float):
        if self.part is None or self.view.hover < 0:
            return
        label = self.part.features[self.view.hover].label
        if math.isnan(value):
            text = "held by a support, so not checked here"
        else:
            shown, _case = self.analysis_panel.shown()
            text = self._use_text(value, shown)
        self.statusBar().showMessage(f"{label} · {text}")

    def _show_design_value(self, value: float):
        """The mouse over the optimized shape: -1 when it's off the shape."""
        if value < 0:
            self.statusBar().clearMessage()
        elif math.isnan(value):
            self.statusBar().showMessage("Held by a support, so not checked here")
        else:
            self.statusBar().showMessage(self._use_text(value, self.optimize_panel.shown()[0]).capitalize())

    @staticmethod
    def _use_text(value: float, shown) -> str:
        holds = shown.required * 100 / value if shown is not None and value > 0 else math.inf
        return f"{value:.0f}% of the allowed strength used (breaks at about {times(holds)} the load)"

    # ------------------------------------------------------------ drag and drop, closing

    # Dropping one of these opens it; a closed format (a Fusion .f3d, say) says what to export instead.
    DROPPABLE = (*PART_SUFFIXES, *CLOSED_SUFFIXES, FILE_SUFFIX)

    def dragEnterEvent(self, event):
        if any(Path(u.toLocalFile()).suffix.lower() in self.DROPPABLE for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if path.suffix.lower() in self.DROPPABLE:
                self.open_file(path)
                break

    def closeEvent(self, event):
        if not self._maybe_save():
            event.ignore()
            return
        self.stop_analysis(wait=True)
        self.stop_optimize(wait=True)
        self.view.close()
        self.choice.close_views()
        super().closeEvent(event)

    def save_screenshot(self, path: str | Path):
        """Save the whole window, 3D views included, as an image (used for testing)."""
        pixmap = self.grab()
        painter = QPainter(pixmap)
        for view in (self.view, *self.choice.views):
            if not view.isVisible():
                continue
            view.plotter.render()
            image = np.ascontiguousarray(view.plotter.screenshot(return_img=True)[..., :3])
            height, width = image.shape[:2]
            qimage = QImage(image.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()
            painter.drawImage(QRect(view.plotter.mapTo(self, QPoint(0, 0)), view.plotter.size()), qimage)
        painter.end()
        pixmap.save(str(path))


def create_app() -> QApplication:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("printopt")
    # Numbers use a dot everywhere (spin boxes too), to match the labels and the project files.
    QLocale.setDefault(QLocale.c())
    return app


def keep_out_of_the_way(window: QWidget) -> None:
    """For automated screenshots: open on a second monitor if there is one, and never take
    the focus from whatever the user is doing (a game, say). Call before show()."""
    window.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
    window.setWindowFlag(Qt.WindowType.WindowDoesNotAcceptFocus, True)
    app = QApplication.instance()
    others = [screen for screen in app.screens() if screen is not app.primaryScreen()]
    if others:
        window.move(others[0].availableGeometry().topLeft())


def run(path: str | None = None, screenshot: str | None = None, select: list[int] | None = None,
        sample: str | None = None, case: int | None = None, analyze: bool = False, optimize: bool = False,
        export: str | None = None, find: bool = False, compare: bool = False) -> int:
    app = create_app()
    window = MainWindow()
    window.resize(1440, 920)
    automated = bool(screenshot or export)
    window.interactive = not automated
    if automated:
        keep_out_of_the_way(window)
    window.show()
    if path:
        window.open_file(path)
    elif sample:
        window.open_sample(sample)
    if case and window.part and 0 <= case < len(window.setup.cases):
        window.setup_panel.case_combo.setCurrentIndex(case)
    if select and window.part:
        window.view.set_selection([i for i in select if 0 <= i < len(window.part.features)])
    if (analyze or find or compare) and window.part:
        window.tabs.setCurrentWidget(window.analysis_tab)
        if find:
            window.find_directions()
        elif compare:
            window.compare_infill()
        else:
            window.start_analysis()
    elif optimize and window.part:
        window.tabs.setCurrentWidget(window.optimize_tab)
        window.start_optimize()
    if automated:
        def finish():
            if screenshot:
                window.save_screenshot(screenshot)
            window.dirty = False  # never ask to save during an automated run
            window.close()

        def snap():
            if export and optimize:
                window.export_shape(export)
            elif export:
                window.export_part(export)
            if export:
                QTimer.singleShot(300, finish)  # once the export's message has room on screen
            else:
                finish()
        if window._thread is not None:
            window.analysisFinished.connect(lambda: QTimer.singleShot(800, snap))
        elif window._opt_thread is not None:
            window.optimizationFinished.connect(lambda: QTimer.singleShot(800, snap))
        else:
            QTimer.singleShot(2500, snap)
    return app.exec()
