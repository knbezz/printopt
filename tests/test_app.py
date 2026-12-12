"""The main window's wiring, on the sample project: what happens when print directions are
found. Qt runs offscreen, so no window shows up."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from printopt.app import PROJECT_DIR, MainWindow
from printopt.infill import SOLID
from printopt.orientation import DirectionSearch, PrintDirection, search_signature
from printopt.output import plate_turn
from printopt.viewcube import Hit


class FakeSearch(QObject):
    """Stands in for the thread that finds print directions: the window only takes what its
    own thread found."""
    found = Signal(object)

    def __init__(self, setup):
        super().__init__()
        self.setup = setup


@pytest.fixture
def window():
    QApplication.instance() or QApplication([])
    window = MainWindow()
    window.open_file(PROJECT_DIR / "samples" / "bracket.printopt")
    yield window
    window._set_dirty(False)  # no "save changes?" on closing
    window.close()


def find(window, *ups, signature=None) -> DirectionSearch:
    """Let the window find `ups` as the suggested print directions, best first, as the
    search does: at Fine, for a solid print."""
    setup = replace(window.setup, detail="fine", infill=SOLID)
    directions = [PrintDirection(np.asarray(up, dtype=float), 5.0, 4.0, "Knock", 0.0, 40.0, 500.0, None)
                  for up in ups]
    search = DirectionSearch(directions, directions, signature or search_signature(setup), standing=100.0)
    thread = FakeSearch(setup)
    thread.found.connect(window._directions_found)
    window._thread = thread
    thread.found.emit(search)
    window._thread = None  # done
    return search


def test_the_part_turns_to_the_best_direction_found(window):
    panel = window.analysis_panel
    find(window, (0, 1, 0), (0, 0, 1))
    assert window.setup.print_up == (0.0, 1.0, 0.0) and window.setup.detail == "fine"
    assert panel.side_combo.currentText() == "+Y up" and panel.directions_list.currentRow() == 0
    assert window.undo_action.text() == "&Undo print direction"  # a step of its own

    window.undo()  # back as it was
    assert window.setup.print_up is None and panel.directions_list.currentRow() == 1
    assert window.undo_action.text() == "&Undo detail"


def test_already_printing_the_best_way_is_no_edit(window):
    find(window, (0, 0, 1), (0, 1, 0))
    assert window.setup.print_up is None and window.analysis_panel.directions_list.currentRow() == 0
    assert window.undo_action.text() == "&Undo detail"  # only the switch to Fine


def test_directions_found_for_an_older_setup_leave_the_part_as_it_is(window):
    search = find(window, (0, 1, 0), signature="an older setup")
    assert window.directions is search and window.setup.print_up is None
    assert window.analysis_panel.status_label.text() == "The setup changed while it ran."


def test_the_print_tab_shows_the_part_on_the_plate(window):
    view, panel = window.view, window.analysis_panel
    panel.use_direction((0, 1, 0))  # on its side
    assert np.allclose(view.axes, np.eye(3))  # the Setup tab shows it as modeled
    before = view._camera()

    window.tabs.setCurrentWidget(window.analysis_tab)
    on_plate = plate_turn(window.part.mesh.points, (0, 1, 0)).T
    assert np.allclose(view.axes, on_plate) and np.allclose(view.cube.axes, on_plate)
    after = view._camera()  # sees the plate as it saw the model's axes: the part turned instead
    assert np.allclose(on_plate.T @ after.direction, before.direction) and np.allclose(on_plate.T @ after.up, before.up)
    view.cube_clicked(Hit("region", (0, 0, 1)))  # the ViewCube's TOP
    assert np.allclose(view._camera().direction, (0, -1, 0))  # looks straight down at the plate

    window.tabs.setCurrentWidget(window.optimize_tab)
    assert np.allclose(view.axes, on_plate)
    window.tabs.setCurrentIndex(0)
    assert np.allclose(view.axes, np.eye(3))


def choose(window) -> tuple[PrintDirection, PrintDirection]:
    """Let the window find the strongest way standing on a face, and a stronger one that
    balances on an edge, as the search does."""
    setup = replace(window.setup, detail="fine", infill=SOLID)
    side = next(f.index for f in window.part.features if f.kind == "flat" and np.allclose(f.normal, (0, -1, 0)))
    on_face = PrintDirection(np.array([0.0, 1.0, 0.0]), 14.5, 4.0, "Knock", 0.0, 40.0, 500.0, side)
    tilted = np.array([0.0, np.cos(np.radians(23.4)), np.sin(np.radians(23.4))])
    overall = PrintDirection(tilted, 17.0, 4.0, "Knock", 1200.0, 52.0, 0.0, None)
    search = DirectionSearch([on_face, overall], [on_face, overall], search_signature(setup), standing=100.0)
    thread = FakeSearch(setup)
    thread.found.connect(window._directions_found)
    window._thread = thread
    thread.found.emit(search)
    window._thread = None
    return on_face, overall


def test_the_two_strongest_to_pick_from_side_by_side(window):
    window.tabs.setCurrentWidget(window.analysis_tab)
    on_face, overall = choose(window)
    choice = window.choice
    assert window.view_stack.currentWidget() is choice  # in the 3D view's place
    assert window.setup.print_up is None and window.undo_action.text() == "&Undo detail"  # nothing picked yet
    assert [title.text() for title in choice.titles] == ["Strongest on a face", "Strongest overall: holds 17% more"]
    assert "on an edge or a corner" in choice.details[1].text() and "supports 12 cm²" in choice.details[1].text()
    for view, d in zip(choice.views, (on_face, overall)):  # each on the plate as it'll print
        assert np.allclose(view.axes, plate_turn(window.part.mesh.points, d.up).T)

    choice.views[0].cube_clicked(Hit("region", (0, 0, 1)))  # TOP on one...
    assert np.allclose(choice.views[0].camera().direction, -on_face.up)
    assert np.allclose(choice.views[1].camera().direction, -overall.up)  # ...looks down at both plates

    choice.buttons[1].click()  # "Print this way" under the strongest overall
    assert window.view_stack.currentWidget() is window.view
    assert np.allclose(window.setup.print_up_vector(), overall.up)
    assert window.undo_action.text() == "&Undo print direction"
    assert np.allclose(window.view.camera().direction, -overall.up)  # going on from where it was looking
    window.undo()
    assert window.setup.print_up is None and window.view_stack.currentWidget() is window.view


def test_keeping_the_print_direction_as_it_is(window):
    window.tabs.setCurrentWidget(window.analysis_tab)
    choose(window)
    window.choice.keep_button.click()
    assert window.view_stack.currentWidget() is window.view and window.setup.print_up is None
    assert window.undo_action.text() == "&Undo detail"


def test_exporting_balanced_on_an_edge_says_to_add_supports_and_a_brim(window, tmp_path):
    panel = window.analysis_panel
    window.tabs.setCurrentWidget(window.analysis_tab)
    window.export_part(tmp_path / "upright.3mf")
    assert "balances" not in panel.status_label.text()
    panel.use_direction((0.0, -np.sin(np.radians(30)), np.cos(np.radians(30))))
    window.export_part(tmp_path / "tilted.3mf")
    assert "It balances on an edge or a corner printed this way: turn on supports and a brim" in (
        panel.status_label.text())


def test_the_choice_waits_for_the_print_tab_and_goes_with_an_edit(window):
    choose(window)  # found while the Setup tab shows
    assert window.view_stack.currentWidget() is window.view
    window.tabs.setCurrentWidget(window.analysis_tab)
    assert window.view_stack.currentWidget() is window.choice
    window.analysis_panel.directions_list.setCurrentRow(0)  # a click in the list picks too
    assert window.setup.print_up == (0.0, 1.0, 0.0) and window.view_stack.currentWidget() is window.view
    window.tabs.setCurrentIndex(0)
    window.tabs.setCurrentWidget(window.analysis_tab)
    assert window.view_stack.currentWidget() is window.view  # picked: it doesn't come back
