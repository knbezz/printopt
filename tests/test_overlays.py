from types import SimpleNamespace

import numpy as np
import pytest
from build123d import Box

from printopt import samples
from printopt.geometry import part_from_shape
from printopt.overlays import (
    LAYER_HEIGHT, ROLE_COLORS, SEAM_NUDGE, feature_colors, layer_lines, layer_note, layer_spacing, roles_of, symbols,
)
from printopt.project import Load, LoadCase, Setup, Support, Zone

BASE = (200, 200, 200)


@pytest.fixture(scope="module")
def bracket():
    return part_from_shape(samples.bracket(), name="bracket")


def find(part, predicate):
    return next(f.index for f in part.features if predicate(f))


def test_support_color_wins_over_smooth(bracket):
    hole = find(bracket, lambda f: f.kind == "hole")
    setup = Setup(supports=[Support("bolted", [hole])], zones=[Zone("smooth", [hole])])
    colors = feature_colors(bracket, setup, 0, BASE)
    assert tuple(colors[hole]) == ROLE_COLORS["bolted"]
    other = find(bracket, lambda f: f.kind == "flat")
    assert tuple(colors[other]) == BASE


def test_only_the_shown_case_is_colored(bracket):
    flat = find(bracket, lambda f: f.kind == "flat")
    setup = Setup(cases=[LoadCase("a"), LoadCase("b", [Load("force", [flat])])])
    assert tuple(feature_colors(bracket, setup, 0, BASE)[flat]) == BASE
    assert tuple(feature_colors(bracket, setup, 1, BASE)[flat]) == ROLE_COLORS["load"]


def test_symbol_counts(bracket):
    flats = [f.index for f in bracket.features if f.kind == "flat"][:2]
    hole = find(bracket, lambda f: f.kind == "hole")
    case = LoadCase("a", [
        Load("force", flats),                    # one arrow per face
        Load("bolt", [hole], direction="+X"),    # one arrow
        Load("torque", [hole], unit="N·m"),      # an arc and an arrowhead
    ])
    assert len(symbols(bracket, Setup(cases=[case]), 0)) == 2 + 1 + 2


def test_pushing_arrow_ends_at_the_face(bracket):
    # 5 kg pushing down on the top of the base: the arrow sits above the face and ends on it.
    top = find(bracket, lambda f: f.kind == "flat" and np.allclose(f.normal, [0, 0, 1]) and f.center[2] < 6)
    setup = Setup(cases=[LoadCase("a", [Load("force", [top], direction="down")])])
    (arrow, _), = symbols(bracket, setup, 0)
    zmin, zmax = arrow.bounds[4], arrow.bounds[5]
    assert zmin == pytest.approx(5.0, abs=0.5)  # lifted a little so it doesn't sink into the face
    assert zmax > 10


def test_roles_for_status_bar(bracket):
    hole = find(bracket, lambda f: f.kind == "hole")
    setup = Setup(supports=[Support("bolted", [hole])], zones=[Zone("smooth", [hole])])
    assert roles_of(hole, bracket, setup, 0) == ["Bolted hole", "Smooth"]


def pieces(lines):
    """The straight pieces of layer lines, as (n, 2, 3) end points."""
    return np.asarray(lines.points).reshape(-1, 2, 3)


def test_layer_lines_go_around_the_part_at_each_seam():
    cube = part_from_shape(Box(10, 10, 10), name="cube")
    lines = layer_lines(cube, [0, 0, 1], 1.0)
    heights = np.unique(np.round(lines.points[:, 2] + 5.0, 9))  # from the bed, which is at -5
    # Under each seam (1 to 9 mm up), but not at the top: that's a face, not a seam.
    assert np.allclose(heights, np.arange(1, 10) - SEAM_NUDGE)
    ends = pieces(lines)
    assert np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1).sum() == pytest.approx(9 * 40)  # around all four sides
    on_triangles = np.asarray(cube.mesh.triangles)[lines.cell_data["triangle"]]
    assert len(on_triangles) == lines.n_cells


def test_layer_lines_follow_any_print_direction():
    cube = part_from_shape(Box(10, 10, 10), name="cube")
    up = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)  # standing on a corner, 17.3 mm tall
    lines = layer_lines(cube, up, 2.0)
    heights = lines.points @ up + 5.0 * np.sqrt(3)
    seams = (heights + SEAM_NUDGE) / 2.0
    assert np.allclose(seams, np.round(seams), atol=1e-9)  # every one 2 mm apart, level
    assert set(np.round(seams).astype(int)) == set(range(1, 9))
    assert np.allclose(np.abs(lines.points).max(axis=1), 5.0)  # on the cube's faces


def test_a_part_too_low_for_a_seam_has_no_layer_lines():
    assert layer_lines(part_from_shape(Box(10, 10, 0.3), name="sheet"), [0, 0, 1], LAYER_HEIGHT) is None
    lines = layer_lines(part_from_shape(Box(10, 10, 0.4), name="sheet"), [0, 0, 1], LAYER_HEIGHT)
    assert np.allclose(lines.points[:, 2], -0.2 + LAYER_HEIGHT - SEAM_NUDGE)  # one seam, between two layers


def test_layer_lines_are_every_few_layers(bracket):
    assert layer_spacing(bracket) == 1.0  # 60 mm long: 60 lines at most
    sizes = {5: 0.2, 12: 0.2, 13: 0.4, 24: 0.4, 25: 1.0, 61: 2.0, 120: 2.0, 121: 5.0, 256: 5.0}
    for longest, spacing in sizes.items():
        assert layer_spacing(SimpleNamespace(size=np.array([longest, 1.0, 1.0]))) == spacing
    assert layer_note(1.0) == "Layer lines every 1 mm (every 5th layer)"
    assert layer_note(0.4) == "Layer lines every 0.4 mm (every 2nd layer)"
    assert layer_note(0.2) == "Layer lines every 0.2 mm (every layer)"


def test_the_bracket_has_a_layer_line_every_millimeter(bracket):
    for up, tall in (([0, 0, 1], 45), ([0, 1, 0], 40), ([1, 0, 0], 60)):
        lines = layer_lines(bracket, up, 1.0)
        assert len(np.unique(np.round(lines.points @ np.asarray(up, dtype=float), 6))) == tall - 1
