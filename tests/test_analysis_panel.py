"""Smoke tests for the analysis panel and its background thread. Qt runs offscreen, so no
window shows up."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from printopt import analysis, samples
from printopt.analysis import AnalysisResult, CaseCheck, CaseResult, InfillChoice, InfillComparison, worst_of
from printopt.analysis_panel import (
    CUSTOM_ITEM, PRINT_SIDES, SPOTS_ITEM, UNTESTED, AnalysisPanel, AnalysisThread, WrappedList, print_time,
)
from printopt.geometry import part_from_shape
from printopt.infill import OPTIONS, PrintPlan, SolidSpots, custom_option
from printopt.orientation import SMOOTH_OUT, DirectionSearch, PrintDirection
from printopt.project import Load, LoadCase, Setup, Support
from printopt.strength import INFILL, MODE_NAMES
from printopt.voxels import VoxelModel


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def bracket():
    return part_from_shape(samples.bracket(), name="bracket")


@pytest.fixture
def panel(app, bracket):
    panel = AnalysisPanel()
    panel.set_project(bracket, Setup())
    panel.edits = []
    panel.changed.connect(lambda: panel.edits.append(1))
    return panel


def flat(part, normal):
    return next(f.index for f in part.features if f.kind == "flat" and np.allclose(f.normal, normal))


def holes(part):
    return {f.label: f.index for f in part.features if f.kind == "hole"}


def fake_check(name, holds, required=2.0):
    return CaseCheck(name, required, holds, np.zeros(1), np.zeros(3), "layers pulled apart", "Flat face", 0.5)


def test_print_direction_starts_as_modeled(panel):
    assert panel.side_combo.currentText() == "+Z up (as modeled)"
    panel.side_combo.setCurrentIndex(PRINT_SIDES.index("+X"))
    assert panel.setup.print_up == (1.0, 0.0, 0.0) and panel.edits == [1]
    panel.side_combo.setCurrentIndex(PRINT_SIDES.index("+Z"))
    assert panel.setup.print_up is None  # back to as modeled


def test_lay_a_flat_face_on_the_bed(panel, bracket):
    assert not panel.lay_button.isEnabled()
    panel.set_selection([holes(bracket)["Hole Ø6.5 mm"]])
    assert not panel.lay_button.isEnabled()  # only a flat face can lie on the bed
    panel.set_selection([flat(bracket, [0, -1, 0])])
    assert panel.lay_button.isEnabled()
    panel.lay_button.click()
    assert panel.setup.print_up == pytest.approx((0.0, 1.0, 0.0))
    assert panel.side_combo.currentText() == "+Y up" and panel.edits == [1]


def test_a_tilted_print_direction_shows_as_such(panel):
    panel.setup.print_up = (0.0, 0.6, 0.8)
    panel.refresh()
    assert panel.side_combo.currentText().startswith("Tilted")
    panel.side_combo.setCurrentIndex(PRINT_SIDES.index("-Z"))
    assert panel.setup.print_up == (0.0, 0.0, -1.0)
    assert panel.side_combo.count() == len(PRINT_SIDES)  # the tilted entry is gone


def test_detail_level(panel):
    panel.detail_combo.setCurrentIndex(panel.detail_combo.findData("fine"))
    assert panel.setup.detail == "fine" and panel.edits == [1]


def test_export_button(panel):
    asked = []
    panel.exportRequested.connect(lambda: asked.append(1))
    assert panel.export_button.isEnabled()
    panel.export_button.click()
    assert asked == [1]
    panel.set_running(True)  # not while it analyzes
    assert not panel.export_button.isEnabled()
    panel.set_running(False)
    panel.set_project(None, Setup())  # nothing to export
    assert not panel.export_button.isEnabled()


def test_results_list(panel):
    checks = [fake_check("Weight", 4.6, 3.0), fake_check("Knock", 1.5, 4.0)]
    envelope = fake_check("All load cases", 1.5, 4.0)
    panel.show_checks(checks, envelope)
    rows = [panel.results_list.item(i).text() for i in range(panel.results_list.count())]
    assert rows == ["All load cases: holds 1.5×, needs 4×", "Weight: holds 4.6×, needs 3×",
                    "Knock: holds 1.5×, needs 4×"]
    assert panel.shown() == (envelope, None)
    panel.results_list.setCurrentRow(2)
    assert panel.shown() == (checks[1], 1)
    assert "Too weak" in panel.details_label.text()

    panel.show_checks(checks[:1], envelope)  # one case: no "all load cases" row
    assert panel.results_list.count() == 1 and panel.shown() == (checks[0], 0)
    assert "Strong enough" in panel.details_label.text()

    panel.show_checks(None, message="Analyze again")
    assert panel.shown() == (None, None) and "Analyze again" in panel.details_label.text()


def test_details_tell_how_much_of_the_mount_it_presses_on(panel):
    model = VoxelModel.from_mask(np.ones((1, 1, 1), dtype=bool), np.zeros(3), 1.0)
    cases = [CaseResult(name, np.zeros((1, 6)), np.zeros((8, 3)), 1, touching)
             for name, touching in (("Weight", 1.0), ("Knock", 0.03), ("Pull", 0.0))]
    result = AnalysisResult(model, cases, np.zeros(8, dtype=bool), np.ones(1, dtype=bool), "", 1.0)
    panel.show_checks([fake_check("Weight", 26.5, 3.0), fake_check("Knock", 10.7, 4.0), fake_check("Pull", 6.9, 2.0)],
                      fake_check("All load cases", 10.7, 4.0), result)
    assert "presses on" not in panel.details_label.text()  # all load cases together
    panel.results_list.setCurrentRow(1)
    assert "It presses on all of the face it rests against." in panel.details_label.text()
    panel.results_list.setCurrentRow(2)
    assert "It presses on 3% of the face it rests against. The rest lifts off." in panel.details_label.text()
    panel.results_list.setCurrentRow(3)
    assert "It lifts off all of the face it rests against: the other supports hold it." in panel.details_label.text()


def test_details_compare_fine_with_draft(panel):
    checks = [fake_check("Weight", 9.5, 3.0), fake_check("Knock", 6.0, 4.0), fake_check("Lift", 12.0, 3.0)]
    for c, draft in zip(checks, (10.0, 8.0, 9.0)):
        c.draft_holds = draft
    panel.show_checks(checks, worst_of(checks))

    def details(row):
        panel.results_list.setCurrentRow(row)
        return panel.details_label.text()

    assert "Draft read 10×, about the same" in details(1)
    assert "Draft read 8.0×. A drop like that" in details(2)  # 25% lower at Fine
    assert "Draft read 8.0×. A drop like that" in details(0)  # all load cases: the knock governs
    assert "Draft read 9.0×. Fine is the more exact of the two." in details(3)
    panel.show_checks([fake_check("Weight", 9.5, 3.0)])  # checked at Draft only
    assert "Draft read" not in panel.details_label.text()


def test_the_analysis_runs_in_the_background(app, bracket):
    h = holes(bracket)
    setup = Setup(supports=[Support("bolted", [h["Hole Ø5.5 mm #1"], h["Hole Ø5.5 mm #2"]])],
                  cases=[LoadCase("Weight", [Load("bolt", [h["Hole Ø6.5 mm"]], amount=3, unit="kg")])])
    got, failed, progress = [], [], []

    def run(thread):
        thread.succeeded.connect(got.append)
        thread.failed.connect(failed.append)
        thread.progressed.connect(lambda text, fraction: progress.append(fraction))
        thread.start()
        assert thread.wait(120_000)
        app.processEvents()  # hand over the messages it sent

    run(AnalysisThread(bracket, setup))
    assert isinstance(got[0], AnalysisResult) and not failed and progress[-1] == 1.0

    stopped = AnalysisThread(bracket, setup)
    stopped.stop_requested.set()
    run(stopped)
    assert failed == [""]  # stopped, nothing went wrong

    run(AnalysisThread(bracket, Setup()))
    assert "support" in failed[-1]


def fake_search(part):
    """Two suggestions, and one direction left out."""
    upright = PrintDirection(np.array([0.0, 0.0, 1.0]), 4.6, 3.0, "Weight", 20.0, 45.0, 2350.0, flat(part, [0, 0, -1]))
    tilted = PrintDirection(np.array([0.0, 0.5, np.sqrt(0.75)]), 2.5, 3.0, "Weight", 700.0, 60.0, 0.0, None)
    hanging = PrintDirection(np.array([1.0, 0.0, 0.0]), 5.0, 3.0, "Weight", 0.0, 50.0, 500.0, None, SMOOTH_OUT)
    return DirectionSearch([upright, tilted], [upright, tilted, hanging], "signature", standing=100.0)


def test_suggested_print_directions(panel, bracket):
    assert panel.directions_list.isHidden() and panel.directions_note.isHidden()
    panel.show_directions(fake_search(bracket))
    rows = [panel.directions_list.item(i).text() for i in range(panel.directions_list.count())]
    bottom = bracket.features[flat(bracket, [0, 0, -1])].label
    assert rows == [
        f"+Z up (as modeled): {bottom} on the bed\nholds 4.6×, needs 3× · supports 0.2 cm² · 45 mm tall",
        "+Z up, tilted 30° toward +Y: on an edge or a corner, so it needs a brim and supports to stay up\n"
        "holds 2.5×, needs 3× · supports 7.0 cm² · 60 mm tall",
    ]
    note = panel.directions_note.text()
    assert "Checked 3 directions" in note and "1 because a smooth face would overhang" in note
    assert "The first one is picked when they're found. Click another" in note
    assert not panel.directions_list.isHidden() and panel.directions_list.currentRow() == 0  # printing that way
    assert panel.edits == []  # showing them changes nothing

    panel.directions_list.setCurrentRow(1)  # a click on the second
    assert panel.setup.print_up == pytest.approx((0.0, 0.5, np.sqrt(0.75)))
    assert panel.side_combo.currentText() == "Tilted" and panel.edits == [1]
    panel.side_combo.setCurrentIndex(PRINT_SIDES.index("+X"))
    assert panel.directions_list.currentRow() == -1  # none of them
    panel.side_combo.setCurrentIndex(PRINT_SIDES.index("+Z"))
    assert panel.directions_list.currentRow() == 0 and panel.setup.print_up is None

    panel.show_directions(None, "The setup changed.")
    assert panel.directions_list.isHidden() and "The setup changed." in panel.directions_note.text()


def test_using_a_direction_is_an_edit_only_when_it_turns_the_part(panel):
    assert not panel.use_direction([0.0, 0.0, 2.0])  # printed that way already: as modeled
    assert panel.setup.print_up is None and panel.edits == []
    assert panel.use_direction([0.0, 1.0, 0.0])
    assert panel.setup.print_up == (0.0, 1.0, 0.0) and panel.side_combo.currentText() == "+Y up"
    assert panel.edits == [1]
    assert not panel.use_direction([0.0, 1.0, 0.0]) and panel.edits == [1]


def test_the_strongest_on_a_face_and_the_strongest_overall(panel, bracket):
    upright = PrintDirection(np.array([0.0, 0.0, 1.0]), 4.6, 3.0, "Weight", 0.0, 45.0, 2350.0, flat(bracket, [0, 0, -1]))
    tilted = PrintDirection(np.array([0.0, 0.5, np.sqrt(0.75)]), 5.4, 3.0, "Weight", 700.0, 60.0, 0.0, None)
    panel.show_directions(DirectionSearch([upright, tilted], [upright, tilted], "signature", standing=100.0))
    rows = [panel.directions_list.item(i).text() for i in range(panel.directions_list.count())]
    bottom = bracket.features[flat(bracket, [0, 0, -1])].label
    assert rows == [
        f"Strongest on a face\n+Z up (as modeled): {bottom} on the bed\nholds 4.6×, needs 3× · no supports · 45 mm tall",
        "Strongest overall: holds 17% more\n+Z up, tilted 30° toward +Y: on an edge or a corner, so it needs a brim "
        "and supports to stay up\nholds 5.4×, needs 3× · supports 7.0 cm² · 60 mm tall",
    ]
    note = panel.directions_note.text()
    assert "the first two show side by side in the 3D view to pick one" in note and "too close" not in note
    assert panel.edits == []  # showing them picks nothing

    close = PrintDirection(np.array([0.0, 0.5, np.sqrt(0.75)]), 4.64, 3.0, "Weight", 700.0, 60.0, 0.0, None)
    panel.show_directions(DirectionSearch([upright, close], [upright, close], "signature", standing=100.0))
    note = panel.directions_note.text()
    assert "only 0.9% stronger, too close to call" in note and "The first one is picked" in note


def test_a_list_is_as_tall_as_its_rows_wrapped(panel):
    rows = WrappedList()
    rows.resize(160, 40)
    rows.show()
    rows.addItem("A row long enough to wrap onto a few lines in a list this narrow, and then some more")
    rows.addItem("Short")
    rows.fit()
    QApplication.processEvents()  # (the list lays out its rows again later)
    assert rows.verticalScrollBar().maximum() == 0  # all of it shows: it doesn't scroll
    narrow = rows.height()
    rows.resize(600, narrow)  # wider, so fewer lines
    QApplication.processEvents()
    assert rows.height() < narrow and rows.verticalScrollBar().maximum() == 0
    rows.close()


def test_layer_lines_can_be_turned_off(panel):
    toggled = []
    panel.layersToggled.connect(toggled.append)
    assert panel.layer_lines and panel.layers_check.isEnabled()  # on unless turned off
    panel.layers_check.setChecked(False)
    assert not panel.layer_lines and toggled == [False]
    assert panel.edits == []  # only what the 3D view shows: nothing to save


def test_overhang_limit(panel):
    assert panel.overhang_spin.value() == 45.0
    panel.overhang_spin.setValue(50.0)
    assert panel.setup.overhang_limit == 50.0 and panel.edits == [1]
    panel.setup.overhang_limit = 35.0
    panel.refresh()
    assert panel.overhang_spin.value() == 35.0 and panel.edits == [1]  # showing it isn't an edit


def test_finding_print_directions_runs_in_the_background(app, bracket):
    h = holes(bracket)
    setup = Setup(supports=[Support("bolted", [h["Hole Ø5.5 mm #1"], h["Hole Ø5.5 mm #2"]])],
                  cases=[LoadCase("Weight", [Load("bolt", [h["Hole Ø6.5 mm"]], amount=3, unit="kg")])])
    analyzed, found, failed, progress = [], [], [], []

    def run(thread):
        thread.succeeded.connect(analyzed.append)
        thread.found.connect(found.append)
        thread.failed.connect(failed.append)
        thread.progressed.connect(lambda text, fraction: progress.append(fraction))
        thread.start()
        assert thread.wait(120_000)
        app.processEvents()  # hand over the messages it sent

    run(AnalysisThread(bracket, setup, find=True))  # no results yet: it analyzes first
    assert len(analyzed) == 1 and len(found) == 1 and not failed
    assert isinstance(found[0], DirectionSearch) and found[0].suggestions and progress[-1] == 1.0

    progress.clear()
    run(AnalysisThread(bracket, setup, result=analyzed[0], find=True))  # uses the results it's given
    assert len(analyzed) == 1 and len(found) == 2 and not failed and progress[-1] == 1.0


# ------------------------------------------------------------------ walls and infill

def fake_rows(holds=(3.3, 3.4, 7.1, 11.0), required=4.0):
    """The four options as compared, with these load multiples."""
    rows = []
    for (key, grams, minutes), held in zip((("standard", 11.2, 21), ("walls4", 14.5, 22), ("strength", 18.7, 23),
                                            ("solid", 24.5, 31)), holds):
        option = OPTIONS[key]
        choice = InfillChoice(option, None, PrintPlan(option, grams, minutes * 60.0, 0.5, None))
        rows.append((choice, fake_check("All load cases", held, required)))
    return rows


def test_infill_setting(panel):
    assert panel.infill_combo.currentData() == "solid" and panel.setup.infill == "solid"
    panel.infill_combo.setCurrentIndex(panel.infill_combo.findData("walls4"))
    assert panel.setup.infill == "walls4" and panel.edits == [1]
    assert panel.infill_combo.currentText() == "4 walls, 15% infill"
    panel.setup.infill = "strength"
    panel.refresh()
    assert panel.infill_combo.currentText() == "6 walls, 25% infill (like Bambu's Strength preset)"
    assert panel.edits == [1]  # showing it isn't an edit


def test_compared_walls_and_infill(panel):
    assert panel.infill_list.isHidden()
    panel.show_infill(fake_rows())
    texts = [panel.infill_list.item(i).text() for i in range(panel.infill_list.count())]
    assert texts[0] == "2 walls, 15% infill · 11 g · about 21 min\nholds 3.3×, needs 4×"
    assert texts[3].startswith("Solid (100% infill) · 24 g · about 31 min")
    assert [t.endswith(" · lightest that holds") for t in texts] == [False, False, True, False]
    assert [panel.infill_list.item(i).font().bold() for i in range(4)] == [False, False, True, False]
    assert panel.infill_list.currentRow() == 3  # what it's set to: solid
    assert "Click one" in panel.infill_note.text() and not panel.infill_list.isHidden()
    panel.infill_list.setCurrentRow(0)
    assert panel.setup.infill == "standard" and panel.edits == [1]
    assert panel.infill_combo.currentData() == "standard"


SPOTS = SolidSpots(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float),
                   np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]))


def spotted_rows():
    """fake_rows, with 2 walls and 15% infill holding with solid spots after it."""
    rows = fake_rows()
    option = OPTIONS["standard"]
    choice = InfillChoice(option, None, PrintPlan(option, 12.6, 23 * 60.0, 0.6, None), SPOTS)
    rows.insert(1, (choice, fake_check("All load cases", 4.2, 4.0)))
    return rows


def test_solid_where_loaded(panel):
    panel.show_infill(spotted_rows())
    texts = [panel.infill_list.item(i).text() for i in range(panel.infill_list.count())]
    assert texts[1] == ("2 walls, 15% infill, solid where loaded · 13 g · about 23 min\n"
                        "holds 4.2×, needs 4× · lightest that holds")
    assert "amber" in panel.infill_note.text() and "modifiers" in panel.infill_note.text()
    combo = panel.infill_combo
    panel.infill_list.setCurrentRow(1)
    assert panel.setup.infill == "standard" and panel.setup.solid_spots is SPOTS and panel.edits == [1]
    assert combo.currentText() == "2 walls, 15% infill, solid where loaded" and combo.currentIndex() == 1
    assert combo.count() == len(OPTIONS) + 2  # and Custom…
    panel.infill_list.setCurrentRow(0)  # the same infill, all of it
    assert panel.setup.infill == "standard" and panel.setup.solid_spots is None
    assert combo.count() == len(OPTIONS) + 1 and combo.currentData() == "standard"
    panel.infill_list.setCurrentRow(1)
    combo.setCurrentIndex(combo.findData("walls4"))  # another infill, picked on its own
    assert panel.setup.infill == "walls4" and panel.setup.solid_spots is None
    assert combo.findData(SPOTS_ITEM) == -1 and combo.currentData() == "walls4" and panel.infill_list.currentRow() == 2
    panel.infill_list.setCurrentRow(1)
    panel._on_infill(combo.findData(SPOTS_ITEM))  # picking what it is already changes nothing
    assert panel.setup.solid_spots is SPOTS and panel.edits == [1] * 5


def test_denser_where_loaded(panel):
    half = SolidSpots(SPOTS.points, SPOTS.triangles, np.full(4, 0.5))
    rows = spotted_rows()
    option = OPTIONS["walls4"]
    choice = InfillChoice(option, None, PrintPlan(option, 13.6, 24 * 60.0, 0.6, None), half)
    rows.insert(3, (choice, fake_check("All load cases", 4.1, 4.0)))
    panel.show_infill(rows, spots_note="Solid spots don't pay off here.")
    texts = [panel.infill_list.item(i).text() for i in range(panel.infill_list.count())]
    assert texts[3].startswith("4 walls, 15% infill, denser where loaded · 14 g")
    note = panel.infill_note.text()
    assert ("“Solid where loaded” and “denser where loaded” print the infill solid or denser (50%) only in spots"
            ) in note and "Solid spots don't pay off here." in note
    panel.infill_list.setCurrentRow(3)
    assert panel.setup.infill == "walls4" and panel.setup.solid_spots is half
    assert panel.infill_combo.currentText() == "4 walls, 15% infill, denser where loaded"


def test_solid_spots_are_only_for_walls_and_infill(panel):
    panel.setup.solid_spots = SPOTS  # left over from before the infill was set to solid
    panel.refresh()
    assert panel.infill_combo.findData(SPOTS_ITEM) == -1 and panel.infill_combo.currentData() == "solid"


def test_your_own_walls_and_infill(panel):
    combo = panel.infill_combo
    assert combo.itemText(combo.count() - 1) == "Custom…" and panel.custom_row.isHidden()
    combo.setCurrentIndex(combo.findData("walls4"))
    combo.setCurrentIndex(combo.count() - 1)  # Custom…: it starts out like the one picked
    assert panel.setup.infill == panel.setup.custom_infill == "custom:4:15"
    assert combo.currentText() == "4 walls, 15% infill (custom)" and not panel.custom_row.isHidden()
    assert (panel.walls_spin.value(), panel.percent_spin.value()) == (4, 15)
    panel.walls_spin.setValue(3)
    panel.percent_spin.setValue(20)
    assert panel.setup.infill == panel.setup.custom_infill == "custom:3:20" and panel.edits == [1] * 4
    assert combo.currentText() == "3 walls, 20% infill (custom)" and combo.count() == len(OPTIONS) + 1
    assert panel.custom_note.isHidden()
    panel.percent_spin.setValue(10)  # lighter than the published tests went
    assert not panel.custom_note.isHidden() and "a guess" in panel.custom_note.text()
    combo.setCurrentIndex(combo.findData("standard"))  # yours stays in the list
    assert panel.setup.infill == "standard" and panel.setup.custom_infill == "custom:3:10"
    assert panel.custom_row.isHidden() and panel.custom_note.isHidden()
    assert combo.itemText(combo.count() - 1) == "3 walls, 10% infill (custom)"
    combo.setCurrentIndex(combo.count() - 1)
    assert panel.setup.infill == "custom:3:10" and panel.walls_spin.value() == 3 and panel.edits == [1] * 7


def test_your_own_starts_out_like_bambus_default_when_its_solid(panel):
    assert panel.setup.infill == "solid"
    panel.infill_combo.setCurrentIndex(panel.infill_combo.findData(CUSTOM_ITEM))
    assert panel.setup.infill == panel.setup.custom_infill == "custom:2:15"


def test_solid_spots_go_when_you_change_your_own(panel):
    panel.setup.infill = panel.setup.custom_infill = "custom:3:20"
    panel.setup.solid_spots = SPOTS
    panel.refresh()
    assert panel.infill_combo.currentText() == "3 walls, 20% infill, solid where loaded"
    assert not panel.custom_row.isHidden()
    panel.walls_spin.setValue(4)
    assert panel.setup.solid_spots is None and panel.infill_combo.findData(SPOTS_ITEM) == -1


def test_where_spots_start_is_a_setting(panel):
    assert panel.spot_spin.value() == 30 and panel.spot_spin.minimum() == 10 and panel.spot_spin.maximum() == 100
    panel.spot_spin.setValue(20)
    assert panel.setup.spot_percent == 20 and panel.edits == [1]
    panel.setup.spot_percent = 45  # changed elsewhere (undo, say)
    panel.refresh()
    assert panel.spot_spin.value() == 45 and panel.edits == [1]


def own_rows(key="custom:3:20", grams=12.9):
    """fake_rows, with your own compared too, holding."""
    rows = fake_rows()
    option = custom_option(key)
    choice = InfillChoice(option, None, PrintPlan(option, grams, 22 * 60.0, 0.55, None))
    rows.insert(1, (choice, fake_check("All load cases", 4.1, 4.0)))
    return rows


def test_your_own_in_the_comparison(panel):
    panel.setup.custom_infill = "custom:3:20"
    panel.refresh()
    panel.show_infill(fake_rows())  # compared before you made it
    assert "Compare again to add your own (3 walls, 20% infill)." in panel.infill_note.text()
    panel.show_infill(own_rows())
    assert "Compare again" not in panel.infill_note.text()
    assert panel.infill_list.item(1).text() == ("3 walls, 20% infill · 13 g · about 22 min\n"
                                                "holds 4.1×, needs 4× · lightest that holds")
    panel.infill_list.setCurrentRow(1)
    assert panel.setup.infill == "custom:3:20" and panel.infill_combo.currentText() == "3 walls, 20% infill (custom)"
    # One of yours from before, still in the comparison, is yours again when it's picked.
    panel.setup.infill, panel.setup.custom_infill = "standard", "custom:5:30"
    panel.refresh()
    panel.show_infill(own_rows())
    assert "Compare again to add your own (5 walls, 30% infill)." in panel.infill_note.text()
    panel.infill_list.setCurrentRow(1)
    assert panel.setup.infill == panel.setup.custom_infill == "custom:3:20" and not panel.custom_row.isHidden()


def test_your_own_like_one_of_the_options_shows_as_it(panel):
    panel.setup.infill = panel.setup.custom_infill = "custom:2:15"
    panel.refresh()
    panel.show_infill(fake_rows())
    assert panel.infill_list.currentRow() == 0 and "Compare again" not in panel.infill_note.text()


def test_the_note_says_when_the_infill_is_lighter_than_was_tested(panel):
    panel.show_infill(own_rows("custom:2:10", 10.5))
    assert UNTESTED in panel.infill_note.text()
    panel.show_infill(fake_rows())
    assert UNTESTED not in panel.infill_note.text()
    model = VoxelModel.from_mask(np.ones((1, 1, 1), dtype=bool), np.zeros(3), 1.0)
    result = AnalysisResult(model, [CaseResult("Weight", np.zeros((1, 6)), np.zeros((8, 3)), 1, None)],
                            np.zeros(8, dtype=bool), np.ones(1, dtype=bool), "", 1.0, infill="custom:2:10")
    panel.show_checks([fake_check("Weight", 4.6, 3.0)], fake_check("Weight", 4.6, 3.0), result)
    assert "Printed with 2 walls, 10% infill (gyroid). " + UNTESTED in panel.details_label.text()


def test_the_note_says_when_solid_spots_dont_pay_off(panel):
    panel.show_infill(fake_rows(), spots_note="Solid spots don't pay off here.")
    assert "Solid spots don't pay off here." in panel.infill_note.text()
    # The notes are each for an option it found no spots for, so they show next to those it found.
    panel.show_infill(spotted_rows(), spots_note="Solid spots don't pay off here.")
    assert "pay off" in panel.infill_note.text() and "amber" in panel.infill_note.text()


def test_when_none_holds_the_note_says_so(panel):
    panel.show_infill(fake_rows(holds=(1.0, 1.1, 1.5, 2.0)))
    assert "None of these holds enough" in panel.infill_note.text()
    assert not any(panel.infill_list.item(i).font().bold() for i in range(4))


def test_an_out_of_date_comparison_says_so(panel):
    panel.show_infill(fake_rows())
    panel.show_infill(None, "The setup changed.")
    assert panel.infill_list.isHidden() and "The setup changed." in panel.infill_note.text()


def test_print_times():
    assert print_time(20) == "1 min" and print_time(21 * 60 + 10) == "21 min" and print_time(125 * 60) == "2 h 05 min"


def test_suggested_directions_say_theyre_for_a_solid_print(panel, bracket):
    panel.show_directions(fake_search(bracket))
    assert "for printing it solid" not in panel.directions_note.text()
    panel.infill_combo.setCurrentIndex(panel.infill_combo.findData("standard"))
    assert "for printing it solid" in panel.directions_note.text()


def test_details_tell_when_the_infill_gives_way(panel):
    c = CaseCheck("Knock", 4.0, 3.3, np.zeros(1), np.zeros(3), MODE_NAMES[INFILL], "Flat face (-Z)", 0.6)
    panel.show_checks([c], c)
    text = panel.details_label.text()
    assert "more walls or denser infill" in text and "inside" in text


def test_the_export_notes_say_what_bambu_studio_gets():
    from printopt.app import slicer_notes

    notes = slicer_notes(OPTIONS["standard"], stl=False, smooth=True)
    assert notes[0].startswith("The part comes with 2 wall loops, 15% gyroid infill, 5 top and 3 bottom shell layers "
                               "and 0.2 mm layers set for Bambu Studio")
    assert "as a project" in notes[0] and len(notes) == 2 and "support blocker" in notes[1]
    (note,) = slicer_notes(OPTIONS["solid"], stl=False, smooth=False)
    assert note.startswith("The part comes with 100% infill set")
    (note,) = slicer_notes(OPTIONS["standard"], stl=False, smooth=False, spots=[1.0, 1.0])
    assert ("and 0.2 mm layers, and 2 solid spots (modifiers set to 100% infill where it's loaded most) set for "
            "Bambu Studio") in note
    assert "and a solid spot (a modifier set" in slicer_notes(OPTIONS["standard"], stl=False, smooth=False, spots=[1])[0]
    (note,) = slicer_notes(OPTIONS["standard"], stl=False, smooth=False, spots=[0.5, 1.0, 0.5], areas=2)
    assert ("and 0.2 mm layers, and 3 denser spots (modifiers set to 50% or 100% infill where it's loaded most), and "
            "your 2 own infill areas (modifiers with their own walls and infill) set for Bambu Studio") in note
    (note,) = slicer_notes(OPTIONS["standard"], stl=False, smooth=False, spots=[0.3], areas=1)
    assert ("a denser spot (a modifier set to 30% infill where it's loaded most), and your own infill area (a "
            "modifier with its own walls and infill) set") in note


def test_with_an_stl_the_notes_say_what_to_set_in_bambu_studio():
    from printopt.app import slicer_notes

    notes = slicer_notes(OPTIONS["standard"], stl=True, smooth=True)
    assert notes[0].startswith("An STL carries no print settings, so in Bambu Studio set 2 wall loops and 15% sparse "
                               "infill with the gyroid pattern")
    assert len(notes) == 2 and "paint the smooth faces" in notes[1]
    (note,) = slicer_notes(OPTIONS["solid"], stl=True, smooth=False)
    assert "set the infill to 100%" in note
    notes = slicer_notes(OPTIONS["standard"], stl=True, smooth=False, spots=[1.0, 1.0])
    assert len(notes) == 2 and "solid spots" in notes[1] and "export a 3MF" in notes[1]
    notes = slicer_notes(OPTIONS["standard"], stl=True, smooth=False, spots=[0.5], areas=1)
    assert notes[1] == "Nor the denser spots it needs to hold or your own infill areas: export a 3MF to keep them."


def test_comparing_runs_in_the_background(app, bracket, monkeypatch):
    monkeypatch.setitem(analysis.DETAIL_VOXELS, "draft", 4_000)  # few voxels, so it's quick
    monkeypatch.setitem(analysis.DETAIL_VOXELS, "fine", 15_000)
    h = holes(bracket)
    setup = Setup(supports=[Support("bolted", [h["Hole Ø5.5 mm #1"], h["Hole Ø5.5 mm #2"]])],
                  cases=[LoadCase("Weight", [Load("bolt", [h["Hole Ø6.5 mm"]], amount=3, unit="kg")])])
    compared, failed, progress = [], [], []
    thread = AnalysisThread(bracket, setup, compare=True, known={})
    thread.compared.connect(compared.append)
    thread.failed.connect(failed.append)
    thread.progressed.connect(lambda text, fraction: progress.append(fraction))
    thread.start()
    assert thread.wait(120_000)
    app.processEvents()  # hand over the messages it sent
    assert len(compared) == 1 and not failed and progress[-1] == 1.0
    assert isinstance(compared[0], InfillComparison)
    assert [c.option.key for c in compared[0].choices if c.spots is None] == list(OPTIONS)
