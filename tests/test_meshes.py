"""Parts read from meshes: cleaning the triangles up and working out the faces. The sample
parts are meshed as a CAD program exports them, then read back."""

import math

import numpy as np
import pytest
from build123d import Box, Pos

from printopt import samples
from printopt.analysis import check, run_analysis
from printopt.geometry import part_from_shape, print_mesh
from printopt.meshes import clean_bodies, mesh_part, unit_notes
from printopt.project import Load, LoadCase, Setup, Support

COARSE = (0.1, math.radians(20))  # like a quick export: an M5 hole gets 18 sides
FINE = (0.01, 0.1)                # 60 sides


@pytest.fixture(scope="module")
def bracket_step():
    return part_from_shape(samples.bracket(), name="bracket")


@pytest.fixture(scope="module")
def clevis_step():
    return part_from_shape(samples.clevis(), name="clevis")


def corners(part, linear=COARSE[0], angular=COARSE[1]) -> np.ndarray:
    """The part's triangles as loose corners, as an STL file lists them."""
    mesh = print_mesh(part, linear, angular)
    return mesh.points[mesh.triangles]


def box_corners(box) -> np.ndarray:
    return corners(part_from_shape(box, name="box"))


def from_mesh(c, name="part"):
    body, = clean_bodies(c)
    return mesh_part(body, name)


def kinds(part) -> dict[str, int]:
    found = {}
    for f in part.features:
        found[f.kind] = found.get(f.kind, 0) + 1
    return found


@pytest.mark.parametrize("linear, angular", [COARSE, FINE])
def test_a_meshed_bracket_has_the_holes_flats_and_fillet_of_its_step_file(bracket_step, linear, angular):
    part = from_mesh(corners(bracket_step, linear, angular))
    assert kinds(part) == kinds(bracket_step)  # 8 flat faces, 3 holes, 1 fillet
    holes = part.features_of_kind("hole")
    assert sorted(h.diameter for h in holes) == pytest.approx([5.5, 5.5, 6.5], abs=1e-3)
    assert all(h.depth == pytest.approx(5.0, abs=1e-3) for h in holes)
    fillet, = part.features_of_kind("fillet")
    assert fillet.diameter / 2 == pytest.approx(4.0, abs=1e-3)
    assert part.volume == pytest.approx(bracket_step.volume, rel=1e-3)
    assert part.from_mesh and part.shape is None
    assert sorted(f.label for f in part.features) == sorted(f.label for f in bracket_step.features)


def test_a_hole_through_both_arms_of_a_meshed_clevis_is_one_feature(clevis_step):
    part = from_mesh(corners(clevis_step))
    holes = {round(h.diameter, 3): h for h in part.features_of_kind("hole")}
    assert set(holes) == {6.5, 8.0}
    assert len(holes[8.0].faces) == 2  # one face in each arm, selected together
    assert np.allclose(np.abs(holes[8.0].axis_dir), [1, 0, 0], atol=1e-6)
    assert holes[8.0].depth == pytest.approx(36.0, abs=1e-3)


def test_flat_faces_of_a_mesh_point_outward(bracket_step):
    part = from_mesh(corners(bracket_step))
    bottom = min(part.features_of_kind("flat"), key=lambda f: part.faces[f.faces[0]].center[2])
    assert np.allclose(bottom.normal, [0, 0, -1], atol=1e-9)


def test_every_triangle_has_a_face_and_borders_are_drawn(bracket_step):
    part = from_mesh(corners(bracket_step))
    assert set(np.unique(part.mesh.face_of_triangle)) == set(range(len(part.faces)))
    assert len(part.feature_of_triangle()) == len(part.mesh.triangles)
    assert part.edges and all(len(line) >= 2 for line in part.edges)


def test_each_face_has_its_own_corners_so_shading_stops_at_its_edges(bracket_step):
    part = from_mesh(corners(bracket_step))
    corner, face = part.mesh.triangles.ravel(), np.repeat(part.mesh.face_of_triangle, 3)
    assert len(np.unique(np.c_[corner, face], axis=0)) == len(np.unique(corner))  # no corner in two faces


def test_a_mesh_part_is_printed_as_its_own_triangles(bracket_step):
    part = from_mesh(corners(bracket_step))
    assert print_mesh(part) is part.mesh


def test_triangles_facing_the_wrong_way_are_turned(bracket_step):
    c = corners(bracket_step).copy()
    c[::7] = c[::7][:, [0, 2, 1]]
    body, = clean_bodies(c)
    assert body.volume == pytest.approx(bracket_step.volume, rel=1e-3)
    assert any(n.startswith("Turned") for n in body.notes)
    assert len(mesh_part(body, "bracket").features_of_kind("hole")) == 3


def test_a_mesh_inside_out_is_turned_right(bracket_step):
    body, = clean_bodies(corners(bracket_step)[:, [0, 2, 1]])
    assert body.volume == pytest.approx(bracket_step.volume, rel=1e-3)
    assert any("faced inward" in n for n in body.notes)


def test_corners_a_hair_apart_are_joined(bracket_step):
    c = corners(bracket_step)
    nudged = c + np.random.default_rng(1).uniform(-1e-7, 1e-7, c.shape)  # rounding in the file
    body, = clean_bodies(nudged)
    assert body.problem is None
    assert body.volume == pytest.approx(bracket_step.volume, rel=1e-3)


def test_a_small_hole_in_the_surface_is_closed(bracket_step):
    c = corners(bracket_step)
    body, = clean_bodies(np.delete(c, 3, axis=0))
    assert body.problem is None
    assert body.volume == pytest.approx(bracket_step.volume, rel=1e-3)
    assert "Closed 1 small hole in the surface." in body.notes
    assert len(mesh_part(body, "bracket").features_of_kind("hole")) == 3


def test_an_open_surface_isnt_a_solid():
    c = box_corners(Box(20, 20, 10))
    normals = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    body, = clean_bodies(c[normals[:, 2] < 0.5 * np.linalg.norm(normals, axis=1)])  # the top left off
    assert body.problem and "open" in body.problem
    with pytest.raises(ValueError, match="open"):
        mesh_part(body, "box")


def test_a_small_piece_that_isnt_closed_is_left_out(bracket_step):
    tiny = box_corners(Pos(100, 0, 0) * Box(2, 2, 2))
    normals = np.cross(tiny[:, 1] - tiny[:, 0], tiny[:, 2] - tiny[:, 0])
    tiny = tiny[normals[:, 2] < 0.5 * np.linalg.norm(normals, axis=1)]  # its top left off
    body, = clean_bodies(np.vstack([corners(bracket_step), tiny]))
    assert body.problem is None
    assert body.volume == pytest.approx(bracket_step.volume, rel=1e-3)
    assert "Left out 1 small piece that isn't closed." in body.notes


def test_repeated_triangles_are_kept_once(bracket_step):
    c = corners(bracket_step)
    body, = clean_bodies(np.vstack([c, c[:10]]))
    assert body.volume == pytest.approx(bracket_step.volume, rel=1e-3)
    assert body.notes == []


def test_separate_pieces_are_bodies_of_their_own_largest_first():
    small = box_corners(Pos(50, 0, 0) * Box(10, 10, 10))
    big = box_corners(Box(20, 20, 10))
    bodies = clean_bodies(np.vstack([small, big]))
    assert [b.volume for b in bodies] == pytest.approx([4000, 1000])


def test_overlapping_pieces_are_joined_into_one():
    a = box_corners(Box(20, 20, 10))
    b = box_corners(Pos(10, 0, 0) * Box(20, 20, 10))  # half of it inside the first
    body, = clean_bodies(np.vstack([a, b]))
    assert body.volume == pytest.approx(30 * 20 * 10, rel=1e-9)
    assert "Joined 2 overlapping pieces into one." in body.notes
    part = mesh_part(body, "joined")
    assert len(part.features_of_kind("flat")) == 6


def test_a_piece_inside_another_is_a_hollow():
    body, = clean_bodies(np.vstack([box_corners(Box(30, 30, 30)), box_corners(Box(10, 10, 10))]))
    assert body.volume == pytest.approx(27000 - 1000, rel=1e-9)
    part = mesh_part(body, "hollow")
    assert part.volume == pytest.approx(26000, rel=1e-9)
    inner = [f for f in part.features_of_kind("flat") if abs(part.faces[f.faces[0]].center).max() < 6]
    assert len(inner) == 6
    for f in inner:  # the hollow's faces point into it, away from the plastic
        assert f.normal @ part.faces[f.faces[0]].center < 0


def test_loose_triangles_are_left_out(bracket_step):
    stray = np.array([[[100, 0, 0], [101, 0, 0], [100, 1, 0]]], dtype=float)
    body, = clean_bodies(np.vstack([corners(bracket_step), stray]))
    assert "Left out 1 loose triangle." in body.notes


def test_a_file_without_units_too_small_or_too_big_gets_a_note():
    assert "inches" in unit_notes(np.array([0.06, 0.04, 0.045]))[0]
    assert unit_notes(np.array([60.0, 40.0, 45.0])) == []
    assert unit_notes(np.array([60000.0, 40.0, 45.0]))


def test_a_meshed_bracket_holds_about_as_much_as_its_step_file(bracket_step):
    mesh = from_mesh(corners(bracket_step))

    def holds(part):
        holes = {f.label: f.index for f in part.features if f.kind == "hole"}
        setup = Setup(supports=[Support("bolted", [holes["Hole Ø5.5 mm #1"], holes["Hole Ø5.5 mm #2"]])],
                      cases=[LoadCase("Weight", [Load("bolt", [holes["Hole Ø6.5 mm"]], amount=3, unit="kg")])])
        return check(run_analysis(part, setup), part, setup)[0].holds

    assert holds(mesh) == pytest.approx(holds(bracket_step), rel=0.03)
