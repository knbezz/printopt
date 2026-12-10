"""Side panel for the optimizer: the goal, running it with a live preview, and the result."""

from __future__ import annotations

import html
import threading
import time

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .analysis import AnalysisError, CaseCheck, Stopped
from .analysis_panel import ResultsBox
from .geometry import Part
from .materials import PLA_BASIC
from .optimize import OptimizationResult, optimize, restore_result
from .overlays import design_surface, finished_surface, surface_blur
from .orientation import describe_direction
from .project import DETAIL_LEVELS, GOALS, Setup
from .setup_panel import MUTED, WARNING

GOAL_TIPS = {
    "lightest": "Use as little plastic as possible while every load case keeps its safety factor.",
    "strongest": "Keep the share of plastic you choose, and make the part as strong as it can be with it.",
}
PREVIEW_EVERY = 0.3  # seconds between preview pictures at most


def grams(volume_mm3: float) -> float:
    return volume_mm3 / 1000.0 * PLA_BASIC.density


def duration(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60} min {seconds % 60} s" if seconds >= 60 else f"{seconds} s"


class OptimizeThread(QThread):
    """Runs the optimizer in the background, with a picture of the shape as it forms. With a
    `record` (see optimize.result_record), it makes a saved result again instead."""
    progressed = Signal(str, float)
    previewed = Signal(object)   # pv.PolyData: the shape so far
    succeeded = Signal(object)   # OptimizationResult, with .surface filled in
    failed = Signal(str)         # what went wrong; empty when it was aborted

    def __init__(self, part: Part, setup: Setup, parent=None, stages=None, record: dict | None = None):
        super().__init__(parent)
        self.part, self.setup, self.stages, self.record = part, setup, stages, record
        self.stop_requested = threading.Event()   # finish now with the shape so far
        self.abort_requested = threading.Event()  # drop it altogether
        self._last_preview = 0.0

    @property
    def restoring(self) -> bool:
        return self.record is not None

    def _preview(self, model, rho) -> None:
        now = time.monotonic()
        if now - self._last_preview >= PREVIEW_EVERY:
            self._last_preview = now
            self.previewed.emit(design_surface(model, rho, smooth=False))

    def run(self):
        try:
            if self.restoring:
                result = restore_result(
                    self.part, self.setup, self.record, progress=self.progressed.emit,
                    should_stop=lambda: self.stop_requested.is_set() or self.abort_requested.is_set())
            else:
                result = optimize(self.part, self.setup, progress=self.progressed.emit, preview=self._preview,
                                  should_stop=self.stop_requested.is_set, should_abort=self.abort_requested.is_set,
                                  stages=self.stages)
            result.surface, result.surface_held = finished_surface(
                result.shape.points, result.shape.triangles, self.part, self.setup, 0.5 * result.analysis.model.h)
            result.surface_blur = surface_blur(result.surface)
        except Stopped:
            self.failed.emit("")
        except AnalysisError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # a bug: report it rather than lose it in the background
            self.failed.emit(f"Something went wrong: {type(exc).__name__}: {exc}")
        else:
            self.succeeded.emit(result)


class OptimizePanel(QWidget):
    changed = Signal()            # the goal was edited
    optimizeRequested = Signal()
    stopRequested = Signal()
    shownChanged = Signal()       # another load case is selected: see shown()
    ghostToggled = Signal(bool)
    exportRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.part: Part | None = None
        self.setup = Setup()
        self._building = False
        self._blocked = False
        self._has_shape = False       # a finished shape is shown, ready to export

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.experimental_label = QLabel(
            f"<b style='color:{WARNING}'>Experimental.</b> <span style='color:{MUTED}'>Optimized shapes "
            "haven't been tested on real prints yet.</span>")
        self.experimental_label.setWordWrap(True)
        self.experimental_label.setTextFormat(Qt.TextFormat.RichText)
        # Only as tall as its text: spare height goes to the boxes below.
        self.experimental_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout.addWidget(self.experimental_label)

        goal_box = QGroupBox("Goal")
        goal_layout = QVBoxLayout(goal_box)
        self.goal_group = QButtonGroup(self)
        self.goal_buttons: dict[str, QRadioButton] = {}
        for key, text in GOALS.items():
            button = QRadioButton(text)
            button.setToolTip(GOAL_TIPS[key])
            self.goal_group.addButton(button)
            self.goal_buttons[key] = button
            goal_layout.addWidget(button)
            if key == "strongest":
                keep_row = QHBoxLayout()
                keep_row.setContentsMargins(22, 0, 0, 0)
                keep_row.addWidget(QLabel("Keep"))
                self.keep_spin = QDoubleSpinBox()
                self.keep_spin.setRange(5.0, 100.0)
                self.keep_spin.setDecimals(0)
                self.keep_spin.setSingleStep(5.0)
                self.keep_spin.setSuffix(" %")
                self.keep_spin.setToolTip("How much of the part's plastic to keep.")
                self.keep_spin.valueChanged.connect(self._on_keep)
                keep_row.addWidget(self.keep_spin)
                self.keep_grams = QLabel()
                self.keep_grams.setStyleSheet(f"color: {MUTED};")
                keep_row.addWidget(self.keep_grams, 1)
                goal_layout.addLayout(keep_row)
        self.goal_group.buttonToggled.connect(self._on_goal)
        self.goal_tip = QLabel()
        self.goal_tip.setWordWrap(True)
        self.goal_tip.setStyleSheet(f"color: {MUTED};")
        goal_layout.addWidget(self.goal_tip)
        self.print_label = QLabel()
        self.print_label.setWordWrap(True)
        self.print_label.setStyleSheet(f"color: {MUTED};")
        goal_layout.addWidget(self.print_label)
        layout.addWidget(goal_box)

        run_row = QHBoxLayout()
        self.optimize_button = QPushButton("Optimize")
        self.optimize_button.clicked.connect(self.optimizeRequested)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setToolTip("Finish now and keep the shape so far.")
        self.stop_button.clicked.connect(self.stopRequested)
        run_row.addWidget(self.optimize_button, 1)
        run_row.addWidget(self.stop_button)
        layout.addLayout(run_row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(8)
        layout.addWidget(self.progress)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.status_label)

        self.shape_box = QGroupBox("Shape")
        shape_layout = QVBoxLayout(self.shape_box)
        self.summary_label = QLabel()
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextFormat(Qt.TextFormat.RichText)
        shape_layout.addWidget(self.summary_label)
        self.export_button = QPushButton("Export for printing…")
        self.export_button.setToolTip("Save the shape as a 3MF file for Bambu Studio (or as STL), turned to its "
                                      "print direction, flat on the bed and in the middle of the plate.")
        self.export_button.clicked.connect(self.exportRequested)
        shape_layout.addWidget(self.export_button)
        self.ghost_check = QCheckBox("Show the original part")
        self.ghost_check.setChecked(True)
        self.ghost_check.toggled.connect(self.ghostToggled)
        shape_layout.addWidget(self.ghost_check)
        layout.addWidget(self.shape_box)

        self.results_box = ResultsBox("Strength check")
        self.results_box.shownChanged.connect(self.shownChanged)
        layout.addWidget(self.results_box, 1)
        layout.addStretch()  # takes the spare height while there's no result to show

        self.set_project(None, Setup())

    # ------------------------------------------------------------ public

    def set_project(self, part: Part | None, setup: Setup) -> None:
        self.part, self.setup = part, setup
        self.results_box.setup = setup
        self.refresh()
        self.set_running(False)
        self.set_status("")
        self.show_result(None)
        for widget in (self.goal_buttons["lightest"].parentWidget(), self.optimize_button):
            widget.setEnabled(part is not None)

    def refresh(self) -> None:
        """Show the setup's goal, and its print direction and detail (set on the Print tab)."""
        self._building = True
        goal = self.setup.goal if self.setup.goal in GOALS else "lightest"
        self.goal_buttons[goal].setChecked(True)
        self.keep_spin.setValue(self.setup.keep_percent)
        self._building = False
        self._update_goal_widgets()
        printed = describe_direction(self.setup.print_up_vector(), self.setup.up_axis)
        detail = DETAIL_LEVELS.get(self.setup.detail, self.setup.detail)
        self.print_label.setText(f"Printed {printed}, {detail} detail: change these on the Print tab. "
                                 "It only takes plastic away, and keeps 2 mm under loaded and held faces, "
                                 "around bolt holes and on the bed.")

    def set_running(self, running: bool) -> None:
        self.optimize_button.setEnabled(not running and not self._blocked and self.part is not None)
        self.stop_button.setEnabled(running)
        self.export_button.setEnabled(not running and self._has_shape)
        self.progress.setVisible(running)
        for button in self.goal_buttons.values():
            button.setEnabled(not running)
        self._update_goal_widgets(running)
        if running:
            self.progress.setValue(0)
            self.set_status("Starting…")

    def set_blocked(self, blocked: bool) -> None:
        """While the analysis runs, the optimizer waits."""
        self._blocked = blocked
        self.optimize_button.setEnabled(not blocked and not self.stop_button.isEnabled() and self.part is not None)

    def set_progress(self, text: str, fraction: float) -> None:
        self.progress.setValue(int(1000 * min(max(fraction, 0.0), 1.0)))
        self.set_status(html.escape(text) + "…" if fraction < 1 else html.escape(text))

    def set_status(self, text: str, color: str | None = None) -> None:
        """A line under the Optimize button (rich text)."""
        self.status_label.setText(f"<span style='color:{color}'>{text}</span>" if color and text else text)
        self.status_label.setVisible(bool(text))

    def show_result(self, result: OptimizationResult | None, checks: list[CaseCheck] | None = None,
                    envelope: CaseCheck | None = None, message: str = "") -> None:
        """Show an optimized shape's numbers and strength check, or `message` without one."""
        self.ghost_check.setVisible(result is not None)
        self._has_shape = result is not None and result.shape is not None
        self.export_button.setVisible(self._has_shape)
        self.export_button.setEnabled(self._has_shape and not self.stop_button.isEnabled())
        if result is None:
            self.summary_label.setText(f"<span style='color:{MUTED}'>{html.escape(message)}</span>" if message else "")
            self.results_box.show_checks(None)
            self.results_box.setVisible(False)
            return
        weight, original = grams(result.volume), grams(result.original_volume)
        lines = [f"<b>Keeps {result.share * 100:.0f}% of the plastic</b>: {weight:.1f} g instead of {original:.1f} g."]
        if result.goal == "strongest":
            lines[0] += f" You asked for {result.keep_percent:.0f}%."
        if result.stopped:
            lines.append(f"<span style='color:{WARNING}'>Stopped early: this is the shape so far.</span>")
        lines.append(f"<span style='color:{MUTED}'>Weights are for printing it solid (100% infill), "
                     f"as the strength check assumes.</span>")
        self.summary_label.setText("<br>".join(lines))
        model = result.analysis.model
        footer = [f"<span style='color:{MUTED}'>Optimized in {duration(result.seconds)} ({result.steps} steps), "
                  f"checked on {model.n_elements:,} voxels of {model.h:g} mm. The colors show how much of the "
                  f"allowed strength each spot uses.</span>"]
        footer += [f"<span style='color:{WARNING}'>{html.escape(n)}</span>" for n in result.notes]
        self.results_box.setVisible(True)
        self.results_box.show_checks(checks, envelope, result.analysis, footer=footer)

    def shown(self) -> tuple[CaseCheck | None, int | None]:
        """The load case the shape is colored by (None for all of them)."""
        return self.results_box.shown()

    @property
    def ghost(self) -> bool:
        return self.ghost_check.isChecked()

    # ------------------------------------------------------------ editing

    def _on_goal(self, button, checked: bool) -> None:
        if self._building or not checked:
            return
        self.setup.goal = next(key for key, b in self.goal_buttons.items() if b is button)
        self._update_goal_widgets()
        self.changed.emit()

    def _on_keep(self, value: float) -> None:
        self._update_goal_widgets()
        if not self._building:
            self.setup.keep_percent = float(value)
            self.changed.emit()

    def _update_goal_widgets(self, running: bool | None = None) -> None:
        running = self.stop_button.isEnabled() if running is None else running
        strongest = self.goal_buttons["strongest"].isChecked()
        self.keep_spin.setEnabled(strongest and not running)
        self.goal_tip.setText(GOAL_TIPS["strongest" if strongest else "lightest"])
        if self.part is not None:
            self.keep_grams.setText(f"≈ {grams(self.part.volume * self.keep_spin.value() / 100):.1f} g "
                                    f"of {grams(self.part.volume):.1f} g")
        else:
            self.keep_grams.setText("")

