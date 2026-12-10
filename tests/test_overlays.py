from types import SimpleNamespace

import numpy as np
import pytest
import pyvista as pv
from build123d import Box
from scipy.spatial import cKDTree

from printopt import samples
from printopt.analysis import WASHER, voxel_model
from printopt.geometry import part_from_shape
from printopt.overlays import (
    LAYER_HEIGHT, ROLE_COLORS, SEAM_NUDGE, design_surface, evened_colors, feature_colors, layer_lines, layer_note,
    layer_spacing, roles_of, split_held, surface_blur, symbols,
)
from printopt.project import Load, LoadCase, Setup, Support, Zone

BASE = (200, 200, 200)


@pytest.fixture(scope="module")
def bracket():
    return part_from_shape(samples.bracket(), name="bracket")


def find(part, predicate):
    return next(f.index for f in part.features if predicate(f))


def test_support_color_wins_over_keep_in(bracket):
    hole = find(bracket, lambda f: f.kind == "hole")
    setup = Setup(supports=[Support("bolted", [hole])], zones=[Zone("keep_in", [hole])])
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


def test_held_rings_on_an_optimized_shape_are_round(bracket):
    # An optimized shape's surface comes from voxels, so its triangles don't line up with the
    # rings under the bolt heads: the gray has to be cut along the rings themselves.
    holes = [f for f in bracket.features if f.kind == "hole" and abs(f.axis_dir[2]) > 0.99]
    setup = Setup(supports=[Support("bolted", [hole.index for hole in holes])])
    model, _held, _notes = voxel_model(bracket, setup, 0.75)
    surface = design_surface(model, np.ones(model.n_elements))
    cut, held = split_held(surface, bracket, setup, 0.5 * model.h)
    assert cut.area == pytest.approx(surface.area, rel=1e-6)  # nothing lost or doubled
    assert 0.0 < held.mean() < 0.2
    # Where the two sides meet, the cut leaves a point on each.
    on_held = cut.points[held]
    seam = on_held[cKDTree(cut.points[~held]).query(on_held)[0] < 1e-6]
    for hole in holes:
        relative = seam - hole.axis_point
        axial = relative @ hole.axis_dir
        radial = np.linalg.norm(relative - np.outer(axial, hole.axis_dir), axis=1)
        for end in hole.axial_range:
            ring = radial[(np.abs(axial - end) < 0.6) & (radial > 0.7 * hole.diameter) & (radial < 1.6 * hole.diameter)]
            assert len(ring) > 40
            assert np.abs(ring - WASHER * hole.diameter).max() < 0.15  # marking whole triangles: ~0.6


def test_colors_on_a_finished_shape_are_evened_out():
    plane = pv.Plane(i_size=20, j_size=20, i_resolution=40, j_resolution=40)  # squares, 0.5 mm
    points = np.asarray(plane.points)
    blur = surface_blur(plane)
    assert blur.shape == (plane.n_points, plane.n_points) and np.allclose(blur.sum(axis=1), 1.0)

    steps = np.where(points[:, 0] > 0, 60.0, 20.0)  # a stair step across the middle
    steps[np.abs(points[:, 1]) < 1.0] = np.nan      # and a held strip across it
    even = evened_colors(blur, steps, points)
    known = ~np.isnan(steps)
    assert np.array_equal(np.isnan(even), ~known)
    assert np.all((even[known] > 20.0 - 1e-9) & (even[known] < 60.0 + 1e-9))
    far = known & (np.abs(points[:, 0]) > 2.25)  # four rounds reach 2 mm
    assert np.abs(even[far] - steps[far]).max() < 1e-9  # untouched, and the held strip didn't leak in
    edge = known & (np.abs(points[:, 0]) < 0.3)
    assert np.all((even[edge] > 25.0) & (even[edge] < 55.0))

    def at(x, y):
        return int(np.argmin(np.linalg.norm(points - [x, y, 0.0], axis=1)))

    peaks = np.full(plane.n_points, 50.0)
    peaks[at(5, 5)], peaks[at(-5, -5)] = 90.0, 120.0
    even = evened_colors(blur, peaks, points)
    assert even[at(5, 5)] < 60.0       # a lone peak is evened out...
    assert even[at(-5, -5)] == 120.0   # ...but one that's too weak stays red
    even = evened_colors(blur, peaks, points, spot=points[at(5, 5)], reach=0.5)
    assert even[at(5, 5)] == 90.0      # at the weakest spot it shows the number on its label
    assert even[at(-5, 5)] == 50.0


# ------------------------------------------------------------ layer lines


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
