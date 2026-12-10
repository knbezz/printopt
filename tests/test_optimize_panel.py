"""Smoke tests for the Optimize panel and its background thread. Qt runs offscreen, so no
window shows up."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from printopt import samples
from printopt.analysis import check, worst_of
from printopt.geometry import part_from_shape
from printopt.optimize import OptimizationResult, result_record
from printopt.optimize_panel import OptimizePanel, OptimizeThread, duration, grams
from printopt.project import Load, LoadCase, Setup, Support

QUICK = [(3_000, (1.0, 4.0), 8)]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def bracket():
    return part_from_shape(samples.bracket(), name="bracket")


def holes(part):
    return {f.label: f.index for f in part.features if f.kind == "hole"}


def make_setup(part, **settings):
    h = holes(part)
    return Setup(supports=[Support("bolted", [h["Hole Ø5.5 mm #1"], h["Hole Ø5.5 mm #2"]])],
                 cases=[LoadCase("Weight", [Load("bolt", [h["Hole Ø6.5 mm"]], amount=3, unit="kg")])], **settings)


@pytest.fixture
def panel(app, bracket):
    panel = OptimizePanel()
    panel.set_project(bracket, make_setup(bracket))
    panel.edits = []
    panel.changed.connect(lambda: panel.edits.append(1))
    return panel


def run(app, thread):
    got, failed, previews = [], [], []
    thread.succeeded.connect(got.append)
    thread.failed.connect(failed.append)
    thread.previewed.connect(previews.append)
    thread.start()
    assert thread.wait(180_000)
    app.processEvents()  # hand over the messages it sent
    return got, failed, previews


def test_the_goal_switch(panel, bracket):
    assert panel.goal_buttons["lightest"].isChecked() and not panel.keep_spin.isEnabled()
    panel.goal_buttons["strongest"].setChecked(True)
    assert panel.setup.goal == "strongest" and panel.edits == [1]
    assert panel.keep_spin.isEnabled() and "share of plastic" in panel.goal_tip.text()
    panel.keep_spin.setValue(55)
    assert panel.setup.keep_percent == 55.0 and len(panel.edits) == 2
    assert panel.keep_grams.text() == f"≈ {grams(bracket.volume * 0.55):.1f} g of {grams(bracket.volume):.1f} g"
    panel.goal_buttons["lightest"].setChecked(True)
    assert panel.setup.goal == "lightest" and not panel.keep_spin.isEnabled()


def test_it_shows_the_setup_it_starts_from(app, bracket):
    panel = OptimizePanel()
    panel.set_project(bracket, make_setup(bracket, goal="strongest", keep_percent=30.0, print_up=(1.0, 0.0, 0.0),
                                          detail="fine"))
    assert panel.goal_buttons["strongest"].isChecked() and panel.keep_spin.value() == 30
    assert "Printed +X up, Fine detail" in panel.print_label.text()
    assert not panel.ghost_check.isVisibleTo(panel)


def test_it_says_it_is_experimental_and_where_the_direction_is_set(app, bracket):
    panel = OptimizePanel()
    panel.set_project(bracket, make_setup(bracket, print_up=(0.0, 0.5, float(np.sqrt(0.75)))))
    assert "Experimental" in panel.experimental_label.text()
    assert ("Printed +Z up, tilted 30° toward +Y, Draft detail: change these on the Print tab"
            in panel.print_label.text())


def test_running_and_blocking(panel):
    assert panel.optimize_button.isEnabled() and not panel.stop_button.isEnabled()
    panel.set_running(True)
    assert not panel.optimize_button.isEnabled() and panel.stop_button.isEnabled()
    assert not panel.goal_buttons["strongest"].isEnabled()
    panel.set_running(False)
    panel.set_blocked(True)  # the analysis is running
    assert not panel.optimize_button.isEnabled()
    panel.set_blocked(False)
    assert panel.optimize_button.isEnabled()


def test_the_optimizer_runs_in_the_background_and_shows_its_result(app, bracket, panel):
    setup = make_setup(bracket)
    got, failed, previews = run(app, OptimizeThread(bracket, setup, stages=QUICK))
    assert not failed and isinstance(got[0], OptimizationResult)
    result = got[0]
    assert result.surface.n_points > 0 and previews and previews[-1].n_points > 0
    lo, hi = np.asarray(result.surface.bounds).reshape(3, 2).T
    assert np.all(lo >= bracket.bbox_min - 1.0) and np.all(hi <= bracket.bbox_max + 1.0)
    held = result.surface_held  # the bolted holes and the rings under their bolt heads
    assert held.shape == (result.surface.n_points,) and 0.0 < held.mean() < 0.3

    checks = check(result.analysis, bracket, setup)
    panel.show_result(result, checks, worst_of(checks))
    assert f"Keeps {result.share * 100:.0f}% of the plastic" in panel.summary_label.text()
    assert panel.ghost_check.isVisibleTo(panel)
    assert panel.results_box.results_list.count() == 1 and panel.shown() == (checks[0], 0)
    assert "Optimized in" in panel.results_box.details_label.text()
    panel.show_result(None, message="Optimize again")
    assert "Optimize again" in panel.summary_label.text() and panel.shown() == (None, None)


def test_export_and_a_saved_result_made_again(app, bracket, panel):
    setup = make_setup(bracket)
    got, failed, _ = run(app, OptimizeThread(bracket, setup, stages=QUICK))
    assert not failed
    result = got[0]
    assert not panel.export_button.isVisibleTo(panel)
    checks = check(result.analysis, bracket, setup)
    panel.show_result(result, checks, worst_of(checks))
    assert panel.export_button.isVisibleTo(panel) and panel.export_button.isEnabled()
    asked = []
    panel.exportRequested.connect(lambda: asked.append(1))
    panel.export_button.click()
    assert asked == [1]
    panel.set_running(True)
    assert not panel.export_button.isEnabled()
    panel.set_running(False)
    assert panel.export_button.isEnabled()

    thread = OptimizeThread(bracket, setup, record=result_record(result))
    assert thread.restoring
    again, failed, previews = run(app, thread)
    assert not failed and not previews
    assert again[0].volume == pytest.approx(result.volume) and again[0].surface.n_points == result.surface.n_points
    panel.show_result(None, message="Optimize again")
    assert not panel.export_button.isVisibleTo(panel)


def test_aborting_and_errors_in_the_background(app, bracket):
    aborted = OptimizeThread(bracket, make_setup(bracket), stages=QUICK)
    aborted.abort_requested.set()
    got, failed, _ = run(app, aborted)
    assert failed == [""] and not got

    got, failed, _ = run(app, OptimizeThread(bracket, Setup(), stages=QUICK))
    assert "support" in failed[-1]


def test_durations():
    assert duration(48.4) == "48 s"
    assert duration(168) == "2 min 48 s"
