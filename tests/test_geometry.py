import math

import numpy as np
import pytest

from printopt import samples
from printopt.geometry import load_step, part_from_shape


@pytest.fixture(scope="module")
def bracket():
    return part_from_shape(samples.bracket(), name="bracket")


@pytest.fixture(scope="module")
def clevis():
    return part_from_shape(samples.clevis(), name="clevis")


def test_bracket_volume(bracket):
    # base + upright - their overlap + corner fillet - two M5 holes - one M6 hole
    expected = (60 * 40 * 5 + 5 * 40 * 45 - 5 * 40 * 5 + 4**2 * (1 - math.pi / 4) * 40
                - 2 * math.pi * 2.75**2 * 5 - math.pi * 3.25**2 * 5)
    assert bracket.volume == pytest.approx(expected, rel=1e-5)


def test_bracket_size(bracket):
    assert np.allclose(bracket.size, [60, 40, 45], atol=1e-3)


def test_bracket_holes(bracket):
    holes = bracket.features_of_kind("hole")
    assert sorted(h.diameter for h in holes) == pytest.approx([5.5, 5.5, 6.5])
    for hole in holes:
        assert hole.depth == pytest.approx(5.0, abs=1e-6)  # both plates are 5 mm thick


def test_fillet_is_not_mistaken_for_a_hole(bracket):
    fillets = bracket.features_of_kind("fillet")
    assert len(fillets) == 1
    assert fillets[0].diameter / 2 == pytest.approx(4.0)


def test_hole_through_two_arms_is_one_feature(clevis):
    holes = {round(h.diameter, 3): h for h in clevis.features_of_kind("hole")}
    assert set(holes) == {8.0, 6.5}
    pin_hole = holes[8.0]
    assert len(pin_hole.faces) == 2  # one face in each arm, selected together
    assert np.allclose(np.abs(pin_hole.axis_dir), [1, 0, 0])


def test_flat_faces_point_outward(bracket):
    flats = bracket.features_of_kind("flat")
    bottom = min(flats, key=lambda f: bracket.faces[f.faces[0]].center[2])
    assert np.allclose(bottom.normal, [0, 0, -1])


def test_display_mesh_covers_every_face(bracket):
    mesh = bracket.mesh
    assert mesh.triangles.max() < len(mesh.points)
    assert set(np.unique(mesh.face_of_triangle)) == set(range(len(bracket.faces)))
    assert len(bracket.feature_of_triangle()) == len(mesh.triangles)


def test_seams_are_not_drawn_as_edges(bracket):
    # A cylinder's seam is a straight line on the hole wall, parallel to its axis.
    # It shouldn't be drawn, so a hole looks like one smooth surface.
    assert len(bracket.edges) > 0
    holes = bracket.features_of_kind("hole")
    for line in bracket.edges:
        direction = line[-1] - line[0]
        length = np.linalg.norm(direction)
        if length < 1e-6:
            continue  # closed curves like the circles at the ends of a hole
        direction /= length
        for hole in holes:
            if abs(abs(direction @ hole.axis_dir) - 1) > 1e-6:
                continue
            offset = line[0] - hole.axis_point
            radial = offset - (offset @ hole.axis_dir) * hole.axis_dir
            assert abs(np.linalg.norm(radial) - hole.diameter / 2) > 1e-6, "a seam is drawn along a hole"


def test_duplicate_labels_are_numbered(bracket):
    labels = [f.label for f in bracket.features]
    assert len(labels) == len(set(labels))
    assert "Hole Ø5.5 mm #1" in labels and "Hole Ø5.5 mm #2" in labels


def test_step_round_trip(tmp_path):
    paths = samples.write_samples(tmp_path)
    part = load_step(paths[0])
    assert part.name == "bracket"
    assert len(part.features_of_kind("hole")) == 3
