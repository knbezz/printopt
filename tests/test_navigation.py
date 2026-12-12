"""Moving around the 3D view as in Fusion (navigation.py), and the ViewCube's shapes
(viewcube.py). Camera math only: no window."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from printopt import navigation as nav
from printopt.viewcube import compass_letter, compass_letters, compass_mesh, cube_mesh, label_meshes

FRONT_VIEW = nav.camera((0, -100, 0), (0, 0, 0), (0, 0, 1))


def screen(cam: nav.Camera, point) -> np.ndarray:
    """Where `point` shows, as (right, up) per unit of depth: the same means the same spot."""
    v = np.asarray(point, dtype=float) - cam.position
    depth = v @ cam.direction
    return np.array([v @ cam.right, v @ cam.up]) / depth


def test_standard_views_look_from_where_they_did():
    # As the View menu had them: front is -Y with Z up and +Z with Y up, as in Fusion.
    old = {
        "+Z": {"iso": ((1, -1, 1), (0, 0, 1)), "top": ((0, 0, 1), (0, 1, 0)),
               "front": ((0, -1, 0), (0, 0, 1)), "right": ((1, 0, 0), (0, 0, 1))},
        "+Y": {"iso": ((1, 1, 1), (0, 1, 0)), "top": ((0, 1, 0), (0, 0, -1)),
               "front": ((0, 0, 1), (0, 1, 0)), "right": ((1, 0, 0), (0, 1, 0))},
    }
    for axis, views in old.items():
        for name, (direction, up) in views.items():
            d, u = nav.standard_view(name, axis)
            assert np.allclose(d, np.asarray(direction) / np.linalg.norm(direction))
            assert u @ np.asarray(up, dtype=float) > 0.5 and abs(u @ d) < 1e-12  # up the same way, leveled


def test_straight_down_has_the_back_at_the_top_and_from_below_the_front():
    assert np.allclose(nav.view_up((0, 0, 1), "+Z"), (0, 1, 0))
    assert np.allclose(nav.view_up((0, 0, -1), "+Z"), (0, -1, 0))
    assert np.allclose(nav.view_up((0, 1, 0), "+Y"), (0, 0, -1))
    assert np.allclose(nav.view_up((0, 1, 1), "+Z"), np.array([0, -1, 1]) / np.sqrt(2))


def test_orbiting_turns_the_part_like_a_hand_would():
    # Dragging right turns the part to the right: the camera goes round to its left side.
    turned = nav.orbit(FRONT_VIEW, (0, 0, 0), "+Z", dx=90 / nav.ORBIT_DEG_PER_PX, dy=0)
    assert np.allclose(turned.position, (-100, 0, 0), atol=1e-9) and np.allclose(turned.up, (0, 0, 1))
    # Dragging up tips the part's front up: the camera goes below.
    tipped = nav.orbit(FRONT_VIEW, (0, 0, 0), "+Z", dx=0, dy=30 / nav.ORBIT_DEG_PER_PX)
    assert tipped.position[2] < 0 and abs(tipped.right[2]) < 1e-12


def test_orbiting_stops_at_straight_down_and_keeps_the_horizon_level():
    over = nav.orbit(FRONT_VIEW, (0, 0, 0), "+Z", dx=0, dy=-1000)
    assert np.allclose(over.position, (0, 0, 100), atol=1e-9)  # straight down, not past it
    assert np.allclose(over.up, (0, 1, 0), atol=1e-9)
    cam = nav.camera((60, -70, 40), (5, 3, 2), (0.3, 0.2, 1))  # rolled a little
    for dx, dy in ((40, 0), (13, -22), (-70, 35)):
        cam = nav.orbit(cam, (5, 3, 2), "+Z", dx, dy)
        assert abs(cam.right[2]) < 1e-9 and cam.up[2] > 0  # level and upright
    y_up = nav.orbit(nav.camera((0, 0, 100), (0, 0, 0), (0, 1, 0)), (0, 0, 0), "+Y", dx=25, dy=10)
    assert abs(y_up.right[1]) < 1e-9 and y_up.up[1] > 0


def test_orbiting_turns_around_the_point_grabbed():
    pivot = np.array([12.0, 4.0, -3.0])
    before = screen(FRONT_VIEW, pivot)
    cam = FRONT_VIEW
    for dx, dy in ((30, 10), (-12, 25), (40, -60)):
        cam = nav.orbit(cam, pivot, "+Z", dx, dy)
        assert np.allclose(screen(cam, pivot), before, atol=1e-9)  # it stays put on the screen
        assert np.linalg.norm(cam.position - pivot) == pytest.approx(np.linalg.norm(FRONT_VIEW.position - pivot))


def test_zoom_keeps_the_point_under_the_cursor_where_it_is():
    anchor = np.array([20.0, 10.0, 15.0])
    closer = nav.zoom(FRONT_VIEW, anchor, nav.ZOOM_STEP)
    assert np.allclose(screen(closer, anchor), screen(FRONT_VIEW, anchor))
    assert np.linalg.norm(closer.position - anchor) == pytest.approx(nav.ZOOM_STEP * np.linalg.norm(FRONT_VIEW.position - anchor))
    assert np.allclose(closer.direction, FRONT_VIEW.direction)
    # Zooming out stops at the farthest it may go.
    far = nav.zoom(FRONT_VIEW, anchor, 10.0, farthest=300.0)
    assert np.linalg.norm(far.position - anchor) == pytest.approx(300.0)
    assert nav.zoom(far, anchor, 1.25, farthest=300.0).position == pytest.approx(far.position)
    # Orthographic: the view shrinks around the point, which stays at the same share of it.
    flat = nav.camera((0, -100, 0), (0, 0, 0), (0, 0, 1), parallel_scale=50.0)
    smaller = nav.zoom(flat, anchor, 0.5, parallel=True)
    assert smaller.parallel_scale == pytest.approx(25.0)
    share = lambda c: np.array([(anchor - c.focal) @ c.right, (anchor - c.focal) @ c.up]) / c.parallel_scale  # noqa: E731
    assert np.allclose(share(smaller), share(flat))


def test_the_viewcubes_arrows_step_to_the_next_face_and_turn_the_view():
    up_one, up_up = nav.step(FRONT_VIEW, "up")
    assert np.allclose(up_one, (0, 0, 1)) and np.allclose(up_up, (0, 1, 0))  # the top, back at the top
    assert np.allclose(nav.step(FRONT_VIEW, "right")[0], (1, 0, 0))
    assert np.allclose(nav.step(FRONT_VIEW, "left")[0], (-1, 0, 0))
    assert np.allclose(nav.step(FRONT_VIEW, "down")[0], (0, 0, -1))
    back, up = nav.roll(FRONT_VIEW, clockwise=True)
    assert np.allclose(back, (0, -1, 0)) and np.allclose(up, (-1, 0, 0))  # the part's top went right
    assert np.allclose(nav.roll(FRONT_VIEW, clockwise=False)[1], (1, 0, 0))


def test_facing_a_face_straight_on():
    assert nav.facing(FRONT_VIEW, "+Z") == (0, -1, 0)
    assert nav.facing(nav.camera((0, 0, 100), (0, 0, 0), (0, 0, -1)), "+Y") == (0, -1, 0)  # +Z is the front
    assert nav.facing(nav.camera((10, -100, 0), (0, 0, 0), (0, 0, 1)), "+Z") is None


def test_the_viewcube_has_26_spots_each_looking_from_its_own_side():
    spots = nav.regions()
    assert len(spots) == len(set(spots)) == 26
    assert [sum(map(abs, s)) for s in spots] == [1] * 6 + [2] * 12 + [3] * 8
    for axis in ("+Z", "+Y"):
        for spot in spots:
            direction, up = nav.region_view(spot, axis)
            assert np.allclose(direction, nav.frame(axis) @ np.asarray(spot) / np.linalg.norm(spot))
            assert abs(direction @ up) < 1e-12 and np.linalg.norm(up) == pytest.approx(1.0)
    assert np.allclose(nav.frame("+Y") @ nav.TOP, (0, 1, 0)) and np.allclose(nav.frame("+Y") @ nav.FRONT, (0, 0, 1))
    assert np.linalg.det(nav.frame("+Y")) == pytest.approx(1.0)  # turned, not mirrored


def test_the_axes_can_be_any_turn():
    # Like the part's on the printer: its up is the printer's, and TOP looks down at the plate.
    turn = Rotation.from_euler("xyz", [30, -50, 110], degrees=True).as_matrix()
    assert np.allclose(nav.frame(turn), turn)
    up = turn @ nav.TOP
    direction, screen_up = nav.region_view((0, 0, 1), turn)
    assert np.allclose(direction, up) and np.allclose(screen_up, -(turn @ nav.FRONT))  # the back at the top
    assert nav.facing(nav.camera(50 * up, (0, 0, 0), screen_up), turn) == (0, 0, 1)
    cam = nav.camera(turn @ np.array([60, -70, 40]), (0, 0, 0), up)
    for dx, dy in ((40, 0), (13, -22), (-70, 35)):
        cam = nav.orbit(cam, (0, 0, 0), turn, dx, dy)
        assert abs(cam.right @ up) < 1e-9 and cam.up @ up > 0  # level with the axes, and upright
    iso, iso_up = nav.standard_view("iso", turn)
    assert np.allclose(turn.T @ iso, np.array([1, -1, 1]) / np.sqrt(3)) and iso_up @ up > 0


def test_a_camera_carried_to_new_axes_sees_them_as_it_saw_the_old():
    start, end = nav.frame("+Z"), Rotation.from_euler("zx", [35, -90], degrees=True).as_matrix()
    center = np.array([20.0, 0.0, 15.0])
    cam = nav.camera((120, -80, 90), (25, 5, 10), (0, 0, 1), parallel_scale=40.0)
    moved = nav.carried(cam, start, end, center)
    for before, after in ((cam.position - center, moved.position - center), (cam.focal - center, moved.focal - center),
                          (cam.up, moved.up)):
        assert np.allclose(start.T @ before, end.T @ after)
    assert moved.parallel_scale == cam.parallel_scale
    back = nav.carried(moved, end, start, center)
    assert np.allclose(back.position, cam.position) and np.allclose(back.up, cam.up)


def test_axes_blend_as_a_camera_carried_along_turns():
    start, end = nav.frame("+Z"), nav.frame("+Y")
    assert np.allclose(nav.blend_axes(start, end, 0), start) and np.allclose(nav.blend_axes(start, end, 1), end)
    assert np.allclose(nav.blend_axes(start, end, 0.5) @ nav.TOP, np.array([0, 1, 1]) / np.sqrt(2))
    # Part way, the camera sees the axes part way as it saw them: the plate stays put on the screen.
    cam = nav.camera((100, -100, 80), (0, 0, 0), nav.view_up((100, -100, 80), "+Z"))  # as VTK keeps it, square
    target = nav.carried(cam, start, end, (0, 0, 0))
    for t in (0.3, 0.7):
        between, axes = nav.blend(cam, target, t), nav.blend_axes(start, end, t)
        assert np.allclose(axes.T @ (between.position - between.focal), start.T @ (cam.position - cam.focal))
        assert np.allclose(axes.T @ between.up, start.T @ cam.up)


def test_turning_to_a_view_blends_evenly():
    end = nav.camera((0, 0, 50), (2, 0, 0), (0, 1, 0))
    assert np.allclose(nav.blend(FRONT_VIEW, end, 0).position, FRONT_VIEW.position)
    assert np.allclose(nav.blend(FRONT_VIEW, end, 1).position, end.position)
    halfway = nav.blend(FRONT_VIEW, end, 0.5)
    assert halfway.distance == pytest.approx(np.sqrt(100 * end.distance))  # zooms at an even pace
    assert np.allclose(halfway.focal, (1, 0, 0))
    assert nav.ease(0) == 0 and nav.ease(1) == 1 and nav.ease(0.5) == 0.5


def test_the_cubes_spots_cover_it():
    mesh = cube_mesh()
    region = np.asarray(mesh.cell_data["region"])
    counts = np.bincount(region, minlength=26)
    assert mesh.n_cells == 54
    assert list(counts) == [1] * 6 + [2] * 12 + [3] * 8  # a face, the two halves of an edge, a corner's three
    # Each square faces out, and lies on the side of its spot.
    normals = mesh.compute_normals(cell_normals=True, point_normals=False, auto_orient_normals=False).cell_data["Normals"]
    centers = mesh.cell_centers().points
    for normal, center, r in zip(normals, centers, region):
        assert normal @ center > 0
        assert np.asarray(nav.regions()[r]) @ center > 0.9


def test_labels_sit_on_their_faces():
    labels = label_meshes()
    points = np.asarray(labels.points)
    assert np.abs(points).max() <= 1.003
    on_face = np.isclose(np.abs(points), 1.002).any(axis=1)
    assert on_face.all()


def test_the_arrows_only_show_looking_straight_at_a_face():
    from vtkmodules.vtkRenderingCore import vtkRenderer, vtkRenderWindow

    from printopt.viewcube import ViewCube

    window, view = vtkRenderWindow(), vtkRenderer()  # never drawn: no screen needed
    window.SetOffScreenRendering(True)
    window.SetSize(800, 600)
    window.AddRenderer(view)
    cube = ViewCube(window, view, layer=1)

    def shown(kind):
        return {bool(actor.GetVisibility()) for hit, actors, _box, _always in cube.controls if hit.kind == kind
                for actor in actors}

    assert shown("home") == {True} and shown("step") == shown("roll") == {False}  # from the start
    camera = view.GetActiveCamera()
    camera.SetPosition(0, -100, 0)
    camera.SetFocalPoint(0, 0, 0)
    camera.SetViewUp(0, 0, 1)
    cube.sync()
    assert cube.facing == (0, -1, 0) and shown("step") == shown("roll") == {True}


def test_the_compass_ring_lies_around_the_cubes_foot():
    ring = compass_mesh()
    assert np.allclose(np.asarray(ring.points)[:, 2], -1.0)
    radius = np.hypot(*np.asarray(ring.points)[:, :2].T)
    assert radius.min() > 1.2 and radius.max() < 1.8  # clear of the cube, inside the square
    letters = compass_letters()
    assert np.asarray(letters.points)[:, 2].min() > -1.0  # a hair above the ring


def test_clicking_the_compass_at_a_letter_names_it():
    assert compass_letter((0.0, 1.5, -1.0)) == "N"  # the back
    assert compass_letter((1.5, 0.3, -1.0)) == "E"
    assert compass_letter((0.0, -1.5, -1.0)) == "S"
    assert compass_letter((-1.5, -0.2, -1.0)) == "W"
    assert compass_letter((1.06, 1.06, -1.0)) == ""  # between them: only for dragging
