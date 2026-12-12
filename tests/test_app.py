"""The main window's wiring, on the sample project: what happens when print directions are
found. Qt runs offscreen, so no window shows up."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

from dataclasses import replace

import numpy as np
import pytest
from build123d import Box, Pos
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from printopt.app import PROJECT_DIR, MainWindow
from printopt.body_dialog import BodyDialog
from printopt.formats import read_bodies
from printopt.geometry import part_from_shape, print_mesh
from printopt.infill import SOLID
from printopt.orientation import DirectionSearch, PrintDirection, search_signature
from printopt.output import plate_turn, write_stl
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


# ------------------------------------------------------------------ opening a file with several parts

@pytest.fixture
def empty_window():
    QApplication.instance() or QApplication([])
    window = MainWindow()
    yield window
    window._set_dirty(False)
    window.close()


def boxes_file(folder):
    """An STL file holding two boxes apart: two parts to pick from."""
    meshes = [print_mesh(part_from_shape(box, name="box")) for box in (Box(20, 20, 10), Pos(50, 0, 0) * Box(10, 10, 10))]
    points = np.vstack([m.points for m in meshes])
    triangles = np.vstack([meshes[0].triangles, meshes[1].triangles + len(meshes[0].points)])
    path = folder / "boxes.stl"
    write_stl(path, points, triangles, "boxes")
    return path


def test_opening_a_file_with_several_parts_asks_which_one(empty_window, tmp_path, monkeypatch):
    asked = []

    def pick(parent, file_name, bodies):
        asked.append((file_name, [b.name for b in bodies]))
        return bodies[1]

    monkeypatch.setattr("printopt.app.pick_body", pick)
    empty_window.open_file(boxes_file(tmp_path))
    assert asked == [("boxes.stl", ["Body 1", "Body 2"])]
    part = empty_window.part
    assert part.name == "boxes body 2" and part.notes == [] and part.volume == pytest.approx(1000)
    assert "Read from a mesh" in empty_window.part_label.text()


def test_cancelling_the_pick_opens_nothing(empty_window, tmp_path, monkeypatch):
    monkeypatch.setattr("printopt.app.pick_body", lambda *args: None)
    empty_window.open_file(boxes_file(tmp_path))
    assert empty_window.part is None


def test_an_automated_run_opens_the_largest_part_without_asking(empty_window, tmp_path, monkeypatch):
    monkeypatch.setattr("printopt.app.pick_body", lambda *args: pytest.fail("it asked"))
    empty_window.interactive = False
    empty_window.open_file(boxes_file(tmp_path))
    assert empty_window.part.volume == pytest.approx(4000)
    assert empty_window.part.notes == ["The file has 1 more body. Only the largest one was loaded."]


def test_a_project_reopens_the_part_of_the_file_it_was_made_for(empty_window, tmp_path, monkeypatch):
    monkeypatch.setattr("printopt.app.pick_body", lambda parent, name, bodies: bodies[1])
    empty_window.open_file(boxes_file(tmp_path))
    assert empty_window._write(tmp_path / "small box.printopt")
    monkeypatch.setattr("printopt.app.pick_body", lambda *args: pytest.fail("it asked"))
    other = MainWindow()
    try:
        other.open_file(tmp_path / "small box.printopt")
        assert other.part.name == "boxes body 2" and other.part.volume == pytest.approx(1000)
        assert other.part.notes == []
    finally:
        other._set_dirty(False)
        other.close()


def test_the_pick_lists_each_part_with_its_size(empty_window, tmp_path):
    bodies = read_bodies(boxes_file(tmp_path))
    dialog = BodyDialog("boxes.stl", bodies, empty_window)
    assert [dialog.list.item(i).text() for i in range(2)] == [
        "Body 1   ·   20.0 × 20.0 × 10.0 mm", "Body 2   ·   10.0 × 10.0 × 10.0 mm"]
    assert dialog.chosen() is bodies[0]
    dialog.list.setCurrentRow(1)
    assert dialog.chosen() is bodies[1]


def test_a_file_opens_on_a_thread_of_its_own_while_the_window_is_on_screen(empty_window, tmp_path, monkeypatch):
    threads = []
    real = read_bodies

    def reading(path):
        import threading
        threads.append(threading.current_thread().name)
        return real(path)

    monkeypatch.setattr("printopt.app.read_bodies", reading)
    problems = []
    monkeypatch.setattr("printopt.app.QMessageBox.critical", lambda parent, title, text: problems.append(text))
    empty_window.interactive = False
    empty_window.show()  # offscreen: nothing shows up
    empty_window.open_file(boxes_file(tmp_path))
    assert threads == ["printopt-load"] and problems == []
    assert empty_window.part.volume == pytest.approx(4000)

    broken = tmp_path / "broken.stl"
    broken.write_text("solid broken\n  facet normal 0 0 1\n")
    empty_window.open_file(broken)
    assert problems and "couldn't be read" in problems[0]
    assert empty_window.part.volume == pytest.approx(4000)  # still the boxes


def test_your_own_home_on_the_viewcube(window):
    view = window.view
    view.cube_clicked(Hit("region", (0, 0, 1)))  # TOP
    view.set_home_here()
    view.cube_clicked(Hit("region", (1, 0, 0)))  # RIGHT
    view.view_iso()  # the house, or the menu's Home
    assert np.allclose(view.camera().direction, (0, 0, -1))
    view.reset_home()
    view.view_iso()
    assert np.allclose(view.camera().direction, -np.array([1, -1, 1]) / np.sqrt(3))


def test_your_own_front_on_the_viewcube(window):
    view = window.view
    view.cube_clicked(Hit("region", (1, 0, 0)))  # looking from the right
    before = view.camera()
    view.set_front_here()
    assert np.allclose(view.camera().direction, before.direction)  # the view doesn't move...
    assert np.allclose(view.cube.axes @ (0, -1, 0), (1, 0, 0))  # ...the cube's FRONT turns to it
    assert np.allclose(view.cube.axes @ (0, 0, 1), (0, 0, 1))  # and TOP stays the top
    view.cube_clicked(Hit("region", (0, -1, 0)))  # FRONT
    assert np.allclose(view.camera().direction, (-1, 0, 0))
    view.cube_clicked(Hit("compass", name="E"))  # the compass goes by it too
    assert np.allclose(view.camera().direction, (0, -1, 0))
    view.cube_clicked(Hit("region", (0, 0, 1)))  # straight down: no side to be the front
    assert not view.can_set_front()
    view.reset_front()
    assert np.allclose(view.cube.axes, np.eye(3))


def test_the_compass_looks_from_its_letters(window):
    view = window.view
    view.cube_clicked(Hit("compass", name="N"))  # N is the back
    assert np.allclose(view.camera().direction, (0, -1, 0))
    view.cube_clicked(Hit("compass", name="E"))
    assert np.allclose(view.camera().direction, (-1, 0, 0))
    before = view.camera()
    view.cube_clicked(Hit("compass"))  # on the ring between letters: only dragging does anything
    assert np.allclose(view.camera().direction, before.direction)


def test_your_own_home_and_front_go_with_another_part(window):
    view = window.view
    view.cube_clicked(Hit("region", (1, 0, 0)))
    view.set_home_here()
    view.set_front_here()
    window._set_dirty(False)
    window.open_file(PROJECT_DIR / "samples" / "bracket.printopt")  # the part again, read anew
    assert view._home is None and np.allclose(view.cube.axes, np.eye(3))
