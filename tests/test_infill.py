"""Walls and infill: what's printed solid, the weight and print time, and how the analysis
and the comparison use them."""

import json
import math
from dataclasses import replace

import manifold3d
import numpy as np
import pytest
from build123d import Box

from printopt import analysis, samples
from printopt.analysis import (
    check, compare_infill, compare_signature, print_pixel, run_analysis, solve_signature, worst_of,
)
from printopt.geometry import part_from_shape
from printopt.infill import (
    BOTTOM_LAYERS, INFILL_EXPONENT, LAYER_HEIGHT, MIN_LAYER_TIME, OPTIONS, SOLID, TOP_LAYERS, InfillArea,
    SolidSpots, infill_stiffness, spot_levels,
    custom_key, custom_option, infill_option, known_infill, layer_crossings, plan_prints, same_option, wall_thickness,
)
from printopt.materials import PLA_BASIC
from printopt.optimize import optimize_signature
from printopt.orientation import search_signature
from printopt.output import part_solid, solid_of
from printopt.project import Load, LoadCase, Setup, Support
from printopt.strength import INFILL, MODE_NAMES
from printopt.voxels import voxelize


@pytest.fixture(scope="module")
def box():
    return part_from_shape(Box(20, 20, 10), name="box")


@pytest.fixture(scope="module")
def bracket():
    return part_from_shape(samples.bracket(), name="bracket")


def flat(part, normal):
    return next(f.index for f in part.features if f.kind == "flat" and np.allclose(f.normal, normal))


def beam_setup(beam):
    """Held at one end, 2 kg hanging off the other."""
    return Setup(supports=[Support("fixed", [flat(beam, [-1, 0, 0])])],
                 cases=[LoadCase("Weight", [Load("force", [flat(beam, [1, 0, 0])], amount=2, unit="kg")])])


def bracket_setup(part):
    holes = {f.label: f.index for f in part.features if f.kind == "hole"}
    return Setup(supports=[Support("bolted", [holes["Hole Ø5.5 mm #1"], holes["Hole Ø5.5 mm #2"]])],
                 cases=[LoadCase("Weight", [Load("bolt", [holes["Hole Ø6.5 mm"]], amount=3, unit="kg")])])


# ------------------------------------------------------------------ the options

def test_walls_reach_in_as_far_as_the_slicer_lays_them():
    # The outer wall is 0.42 mm wide, each inner one 0.45 mm, overlapping a little.
    assert OPTIONS["standard"].wall_thickness == pytest.approx(0.827, abs=0.001)
    assert OPTIONS["walls4"].wall_thickness == pytest.approx(1.641, abs=0.001)
    assert OPTIONS["strength"].wall_thickness == pytest.approx(2.455, abs=0.001)


def test_options():
    assert [o.key for o in OPTIONS.values()] == ["standard", "walls4", "strength", SOLID]  # lightest first
    assert OPTIONS["standard"].label == "2 walls, 15% infill"
    assert OPTIONS[SOLID].label == "Solid (100% infill)" and OPTIONS[SOLID].solid
    assert OPTIONS["standard"].infill_scale == pytest.approx(0.15 ** INFILL_EXPONENT)
    assert OPTIONS[SOLID].infill_scale == 1.0
    assert infill_option("walls4") is OPTIONS["walls4"]
    assert infill_option("gyroid") is OPTIONS[SOLID] and infill_option(None) is OPTIONS[SOLID]


def test_your_own_walls_and_infill():
    own = custom_option("custom:3:20")
    assert own.walls == 3 and own.density == 0.2 and own.label == "3 walls, 20% infill" and own.custom
    assert own.key == custom_key(3, 20) and infill_option("custom:3:20") == own and known_infill("custom:3:20")
    assert own.infill_scale == pytest.approx(0.2 ** INFILL_EXPONENT) and not own.solid
    assert custom_option("custom:10:95").walls == 10 and custom_option("custom:1:10").density == 0.1
    for key in ("custom:0:20", "custom:11:20", "custom:3:9", "custom:3:96", "custom:3:100", "custom:-3:20",
                "custom:3", "custom: 3:20", "standard", None, 3):
        assert custom_option(key) is None
    assert infill_option("custom:3:5") is OPTIONS[SOLID] and not known_infill("custom:3:5")
    assert not any(o.custom for o in OPTIONS.values())


def test_lighter_infill_than_was_tested_is_a_guess():
    assert custom_option("custom:2:10").untested and custom_option("custom:2:14").untested
    assert not custom_option("custom:2:15").untested and not OPTIONS["standard"].untested
    assert not OPTIONS[SOLID].untested


def test_your_own_can_print_like_one_of_the_options():
    assert same_option(custom_option("custom:2:15")) is OPTIONS["standard"]
    assert same_option(custom_option("custom:6:25")) is OPTIONS["strength"]
    assert same_option(custom_option("custom:3:15")) is None and same_option(custom_option("custom:2:25")) is None
    assert OPTIONS[SOLID].prints_like(OPTIONS[SOLID]) and not OPTIONS[SOLID].prints_like(OPTIONS["standard"])


def test_infill_is_as_weak_as_published_tests_found():
    # Sherrill and Bishay (2026): 15% gyroid alone, printed from PLA Basic on a P1S, was 143 MPa
    # stiff and 2.48 MPa strong. The model is a little on the safe side of both.
    share = OPTIONS["standard"].infill_scale
    assert share * PLA_BASIC.modulus == pytest.approx(143, rel=0.1)
    assert share * PLA_BASIC.printed_along < 2.48


# ------------------------------------------------------------------ what's solid

def test_a_box_is_solid_at_its_walls_top_and_bottom(box):
    plans = plan_prints(box, [0, 0, 1], OPTIONS.values(), 0.1)
    standard = plans[0]
    wall = OPTIONS["standard"].wall_thickness
    core = (20 - 2 * wall) ** 2 * (10 - (TOP_LAYERS + BOTTOM_LAYERS) * LAYER_HEIGHT)
    assert standard.solid_share == pytest.approx(1 - core / 4000, abs=0.01)
    plastic = standard.solid_share + (1 - standard.solid_share) * 0.15
    assert standard.grams == pytest.approx(4000 * plastic * PLA_BASIC.density / 1000)
    assert standard.voxel_share is None  # not asked for
    assert plans[-1].solid_share == 1.0 and plans[-1].grams == pytest.approx(4.0 * PLA_BASIC.density)
    grams = [p.grams for p in plans]
    assert grams == sorted(grams)  # the options are lightest first


def test_on_its_side_the_walls_and_solid_layers_swap(box):
    # Printed lying on a 20 x 10 side: the layers stack along x, so the solid layers are at
    # the ends in x and the walls run around the 20 x 10 outline.
    standard = plan_prints(box, [1, 0, 0], [OPTIONS["standard"]], 0.1)[0]
    wall = OPTIONS["standard"].wall_thickness
    core = (20 - (TOP_LAYERS + BOTTOM_LAYERS) * LAYER_HEIGHT) * (20 - 2 * wall) * (10 - 2 * wall)
    assert standard.solid_share == pytest.approx(1 - core / 4000, abs=0.01)


def test_your_own_prints_between_the_options_like_it(box):
    standard, own, walls4 = plan_prints(box, [0, 0, 1], [OPTIONS["standard"], custom_option("custom:3:15"),
                                                          OPTIONS["walls4"]], 0.1)
    assert standard.solid_share < own.solid_share < walls4.solid_share
    assert standard.grams < own.grams < walls4.grams
    denser = plan_prints(box, [0, 0, 1], [custom_option("custom:2:40")], 0.1)[0]
    assert denser.solid_share == pytest.approx(standard.solid_share)  # the same walls, more infill
    assert denser.grams > standard.grams


def test_tilted_prints_have_walls_too(box):
    plans = plan_prints(box, [1, 1, 1], OPTIONS.values(), 0.1)
    shares = [p.solid_share for p in plans]
    assert 0.2 < shares[0] < shares[1] < shares[2] < shares[3] == 1.0


def test_each_voxel_knows_how_much_of_it_is_solid(box):
    model = voxelize(box.mesh.points, box.mesh.triangles, 1.0)
    standard, solid = plan_prints(box, [0, 0, 1], [OPTIONS["standard"], OPTIONS[SOLID]], 0.1, model)
    centers = model.element_centers()
    middle = (np.abs(centers[:, 0]) < 1) & (np.abs(centers[:, 1]) < 1)
    z = centers[:, 2]
    assert np.allclose(standard.voxel_share[middle & (z < -4)], BOTTOM_LAYERS * LAYER_HEIGHT)  # 0.6 mm of 1
    assert np.allclose(standard.voxel_share[middle & (z > 4)], 1.0)  # the top 1 mm
    assert np.allclose(standard.voxel_share[middle & (np.abs(z) < 3)], 0.0)  # infill
    side = (centers[:, 0] < -9) & (np.abs(centers[:, 1]) < 5) & (np.abs(z) < 3)
    assert np.allclose(standard.voxel_share[side], 0.8)  # the walls reach 0.83 mm in: 8 of the 10 squares
    assert np.allclose(solid.voxel_share, 1.0)
    shares = np.average(standard.voxel_share, weights=model.fill)
    assert shares == pytest.approx(standard.solid_share, abs=0.01)


def spot_box(lo, hi) -> SolidSpots:
    """Solid spots that are one box from corner `lo` to `hi`."""
    mesh = manifold3d.Manifold.cube(tuple(np.subtract(hi, lo))).translate(tuple(lo)).to_mesh64()
    return SolidSpots(np.asarray(mesh.vert_properties)[:, :3].copy(),
                      np.asarray(mesh.tri_verts).astype(np.int64).reshape(-1, 3))


def test_solid_spots_print_the_infill_solid_there(box):
    model = voxelize(box.mesh.points, box.mesh.triangles, 1.0)
    spots = spot_box((-3, -3, -2), (3, 3, 2))  # all in the infill, 144 mm³
    option = OPTIONS["standard"]
    plain = plan_prints(box, [0, 0, 1], [option, OPTIONS[SOLID]], 0.1, model)
    spotted = plan_prints(box, [0, 0, 1], [option, OPTIONS[SOLID]], 0.1, model, spots=spots)
    assert spotted[0].solid_share == pytest.approx(plain[0].solid_share + 144 / 4000, abs=0.002)
    assert spotted[0].grams == pytest.approx(plain[0].grams + 144 * 0.85 * PLA_BASIC.density / 1000, rel=0.01)
    centers = model.element_centers()
    inside = np.all(np.abs(centers) < [3, 3, 2], axis=1)
    assert np.allclose(spotted[0].voxel_share[inside], 1.0)
    assert np.allclose(spotted[0].voxel_share[~inside], plain[0].voxel_share[~inside])
    # Printed solid anyway, the spots change nothing.
    assert spotted[1].grams == pytest.approx(plain[1].grams) and spotted[1].seconds == pytest.approx(plain[1].seconds)


def test_spots_with_less_infill_are_lighter_and_softer(box):
    model = voxelize(box.mesh.points, box.mesh.triangles, 1.0)
    solid = spot_box((-3, -3, -2), (3, 3, 2))  # all in the infill, 144 mm³
    half = SolidSpots(solid.points, solid.triangles, np.full(len(solid.triangles), 0.5))
    option = OPTIONS["standard"]
    plain, spotted, halved = (plan_prints(box, [0, 0, 1], [option], 0.1, model, spots=s)[0] for s in (None, solid, half))
    assert halved.grams == pytest.approx(plain.grams + 144 * 0.35 * PLA_BASIC.density / 1000, rel=0.01)
    assert halved.solid_share == pytest.approx(plain.solid_share)  # infill, only denser
    inside = np.all(np.abs(model.element_centers()) < [3, 3, 2], axis=1)
    assert np.allclose(halved.voxel_share[inside], 0.0) and np.allclose(spotted.voxel_stiffness[inside], 1.0)
    assert np.allclose(halved.voxel_stiffness[inside], 0.5 ** INFILL_EXPONENT)
    assert np.allclose(plain.voxel_stiffness[inside], 0.15 ** INFILL_EXPONENT)


def area_box(lo, hi, walls, percent) -> InfillArea:
    box = spot_box(lo, hi)
    return InfillArea(box.points, box.triangles, walls, percent / 100)


def test_your_own_area_has_its_own_infill(box):
    model = voxelize(box.mesh.points, box.mesh.triangles, 1.0)
    option = OPTIONS["standard"]
    plain = plan_prints(box, [0, 0, 1], [option], 0.1, model)[0]
    same_walls = plan_prints(box, [0, 0, 1], [option, OPTIONS[SOLID]], 0.1, model,
                             areas=[area_box((-3, -3, -2), (3, 3, 2), 2, 40)])
    denser = same_walls[0]
    assert denser.solid_share == pytest.approx(plain.solid_share)  # the same walls: none inside
    assert denser.grams == pytest.approx(plain.grams + 144 * 0.25 * PLA_BASIC.density / 1000, rel=0.01)
    inside = np.all(np.abs(model.element_centers()) < [3, 3, 2], axis=1)
    assert np.allclose(denser.voxel_stiffness[inside], 0.4 ** INFILL_EXPONENT)
    assert np.allclose(denser.voxel_areas[inside], 1.0) and np.allclose(denser.voxel_areas[~inside], 0.0)
    assert same_walls[1].grams == pytest.approx(4.0 * PLA_BASIC.density)  # printed solid, all the same


def test_your_own_area_with_more_walls_is_walled_all_round(box):
    model = voxelize(box.mesh.points, box.mesh.triangles, 1.0)
    option = OPTIONS["standard"]
    plain = plan_prints(box, [0, 0, 1], [option], 0.1, model)[0]
    walled = plan_prints(box, [0, 0, 1], [option], 0.1, model, areas=[area_box((-3, -3, -2), (3, 3, 2), 4, 15)])[0]
    # Bambu Studio walls the area's edge with its 4 walls (1.64 mm), and the infill around it
    # gets the part's 2 walls (0.83 mm) along the edge too: a ring in each layer.
    ring = 6 * 6 - (6 - 2 * wall_thickness(4)) ** 2 + (6 + 2 * wall_thickness(2)) ** 2 - 6 * 6
    assert walled.solid_share == pytest.approx(plain.solid_share + ring * 4 / 4000, abs=0.003)
    centers = model.element_centers()
    middle = np.all(np.abs(centers) < [1, 1, 1.5], axis=1)
    edge = (np.abs(centers[:, 0] - 2.5) < 0.1) & (np.abs(centers[:, 1]) < 1) & (np.abs(centers[:, 2]) < 1.5)
    assert np.allclose(walled.voxel_share[middle], 0.0) and np.allclose(walled.voxel_share[edge], 1.0)
    # More walls in an area that reaches the outside make the outside walls thicker there.
    side = plan_prints(box, [0, 0, 1], [option], 0.1, model, areas=[area_box((-10, -3, -2), (-6, 3, 2), 6, 15)])[0]
    near = (np.abs(centers[:, 0] + 8.5) < 0.1) & (np.abs(centers[:, 1]) < 1) & (np.abs(centers[:, 2]) < 1.5)
    assert np.allclose(plain.voxel_share[near], 0.0) and np.allclose(side.voxel_share[near], 1.0)


def test_your_own_area_wins_over_the_spots(box):
    spots = spot_box((-3, -3, -2), (3, 3, 2))
    option = OPTIONS["standard"]
    spotted = plan_prints(box, [0, 0, 1], [option], 0.1, spots=spots)[0]
    both = plan_prints(box, [0, 0, 1], [option], 0.1, spots=spots, areas=[area_box((-3, -3, -2), (3, 3, 2), 2, 40)])[0]
    only_area = plan_prints(box, [0, 0, 1], [option], 0.1, areas=[area_box((-3, -3, -2), (3, 3, 2), 2, 40)])[0]
    assert both.grams == pytest.approx(only_area.grams) and both.grams < spotted.grams


def test_solid_spots_take_longer_to_print():
    # Wide, so its layers take longer than the shortest a layer may (MIN_LAYER_TIME).
    plate = part_from_shape(Box(60, 60, 6), name="plate")
    spots = spot_box((-15, -15, -1), (15, 15, 1))
    options = [OPTIONS["standard"], OPTIONS[SOLID]]
    plain, spotted = (plan_prints(plate, [0, 0, 1], options, 0.2, spots=s) for s in (None, spots))
    assert plain[0].seconds < spotted[0].seconds < plain[1].seconds  # solid infill takes longer, but not that long
    assert spotted[1].seconds == pytest.approx(plain[1].seconds)
    # Spots with less infill take less longer.
    half = SolidSpots(spots.points, spots.triangles, np.full(len(spots.triangles), 0.5))
    halved = plan_prints(plate, [0, 0, 1], options[:1], 0.2, spots=half)[0]
    assert plain[0].seconds < halved.seconds < spotted[0].seconds


def test_solid_spots_are_sliced_in_the_print_direction(box):
    spots = spot_box((-3, -3, -2), (3, 3, 2))
    plain, spotted = (plan_prints(box, [1, 1, 1], [OPTIONS["standard"]], 0.1, spots=s)[0] for s in (None, spots))
    assert spotted.solid_share == pytest.approx(plain.solid_share + 144 / 4000, abs=0.004)


def test_solid_spots_know_their_shape():
    spots = spot_box((0, 0, 0), (2, 3, 4))
    assert spots.volume == pytest.approx(24.0)
    again = SolidSpots(spots.points.copy(), spots.triangles.copy())
    assert again == spots and hash(again) == hash(spots) and again.digest == spots.digest
    assert spot_box((0, 0, 0), (2, 3, 5)) != spots and spots != None  # noqa: E711 (its own __eq__)
    # Kept in a project file, packed.
    record = json.loads(json.dumps(spots.record()))
    assert SolidSpots.from_record(record) == spots
    assert SolidSpots.from_record({"points": "nonsense", "triangles": ""}) is None
    assert SolidSpots.from_record({}) is None
    # Blobs apart are pieces of their own, biggest first.
    two = spot_box((0, 0, 0), (1, 1, 1)), spot_box((5, 0, 0), (7, 2, 2))
    both = SolidSpots(np.vstack([two[0].points, two[1].points]),
                      np.vstack([two[0].triangles, two[1].triangles + len(two[0].points)]))
    pieces = both.pieces()
    assert [piece.volume for piece in pieces] == pytest.approx([8.0, 1.0])
    assert all(len(piece.points) == 8 for piece in pieces)
    assert SolidSpots.joined(pieces) == SolidSpots.joined(pieces[::-1][::-1]) and SolidSpots.joined([]) is None
    assert SolidSpots.joined(pieces).volume == pytest.approx(9.0)


def test_spots_can_print_less_than_solid():
    light, dense = spot_box((0, 0, 0), (1, 1, 1)), spot_box((5, 0, 0), (7, 2, 2))
    graded = SolidSpots.joined([SolidSpots(light.points, light.triangles, np.full(12, 0.5)), dense])
    assert graded.levels == [0.5, 1.0] and not graded.solid and dense.solid
    assert graded.label == "denser where loaded" and dense.label == "solid where loaded"
    assert graded.at(0.5).volume == pytest.approx(1.0) and graded.at(1.0).volume == pytest.approx(8.0)
    assert graded.at(0.3) is None and graded.at(1.0).solid
    # Lightest first in the 3MF, so the densest wins where they overlap.
    assert [p.level for p in graded.pieces()] == [0.5, 1.0]
    assert [p.volume for p in graded.pieces()] == pytest.approx([1.0, 8.0])
    # Their infill is part of what they are, and of what a project file keeps.
    assert graded != SolidSpots.joined([light, dense]) and graded.digest != SolidSpots.joined([light, dense]).digest
    record = json.loads(json.dumps(graded.record()))
    assert SolidSpots.from_record(record) == graded and "density" not in dense.record()
    assert SolidSpots.from_record({**record, "density": dense.record()["points"]}) is None  # not one per triangle


# ------------------------------------------------------------------ print time

def test_print_times(box):
    upright = plan_prints(box, [0, 0, 1], OPTIONS.values(), 0.1)
    lying = plan_prints(box, [1, 0, 0], OPTIONS.values(), 0.1)
    for a, b in zip(upright, lying):
        assert 0 < a.seconds < b.seconds  # twice the layers
        assert b.seconds >= 100 * MIN_LAYER_TIME  # each layer gets time to cool
    assert upright[-1].seconds > upright[0].seconds  # solid takes longer
    assert 3 * 60 < upright[0].seconds < 10 * 60  # a 20 x 20 x 10 mm box: minutes, not seconds or hours


def test_stopping(box):
    with pytest.raises(analysis.Stopped):
        plan_prints(box, [0, 0, 1], [OPTIONS["standard"]], 0.1, should_stop=lambda: True)


def test_layer_crossings(box):
    points, triangles = np.asarray(box.mesh.points), np.asarray(box.mesh.triangles)
    levels = np.array([-4.9, 0.1, 4.9])
    ends, owners, level = layer_crossings(points, triangles, points[:, 2], levels)
    lengths = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    assert np.allclose(np.bincount(level, weights=lengths), 80.0)  # around the 20 x 20 outline at each level
    assert np.allclose(ends[..., 2], levels[level][:, None])
    assert set(owners) <= set(range(len(triangles)))


# ------------------------------------------------------------------ analysis

def test_signatures():
    setup = Setup()
    walls = replace(setup, infill="standard")
    assert "infill" not in json.loads(solve_signature(setup))  # as before there was a choice
    assert solve_signature(walls) != solve_signature(setup)
    # The walls follow the layers, so with walls and infill the print direction counts too.
    assert solve_signature(replace(setup, print_up=(1.0, 0.0, 0.0))) == solve_signature(setup)
    assert solve_signature(replace(walls, print_up=(1.0, 0.0, 0.0))) != solve_signature(walls)
    # The search for print directions and the optimizer assume a solid print.
    assert search_signature(walls) == search_signature(setup)
    assert optimize_signature(walls) == optimize_signature(setup)
    # A comparison is made for a print direction, whatever the infill and detail.
    assert compare_signature(walls) == compare_signature(replace(setup, detail="fine"))
    assert compare_signature(replace(setup, print_up=(1.0, 0.0, 0.0))) != compare_signature(setup)
    # Solid spots count with walls and infill, and only then.
    spots = spot_box((0, 0, 0), (1, 1, 1))
    spotted = replace(walls, solid_spots=spots)
    assert spotted.spots() is spots and replace(setup, solid_spots=spots).spots() is None
    assert solve_signature(spotted) != solve_signature(walls)
    assert solve_signature(replace(walls, solid_spots=spot_box((0, 0, 0), (1, 1, 1)))) == solve_signature(spotted)
    assert solve_signature(replace(setup, solid_spots=spots)) == solve_signature(setup)
    assert search_signature(spotted) == search_signature(setup) and optimize_signature(spotted) == optimize_signature(setup)
    assert compare_signature(spotted) == compare_signature(walls)


def test_print_pixel_is_a_quarter_of_a_fine_voxel(bracket):
    assert print_pixel(bracket) == pytest.approx(analysis.voxel_size_for(bracket.volume, 300_000) / 4)


@pytest.fixture(scope="module")
def walls(bracket):
    """The bracket at Draft, printed with 2 walls and 15% infill."""
    return run_analysis(bracket, replace(bracket_setup(bracket), infill="standard"))


def test_walls_and_infill_hold_less_than_solid(bracket, walls):
    setup = bracket_setup(bracket)
    solid = run_analysis(bracket, setup)
    assert solid.shell is None and solid.infill == SOLID
    assert walls.infill == "standard" and walls.signature == solve_signature(replace(setup, infill="standard"))
    assert walls.draft is None  # Draft's voxels are too big for the walls, so there's no Draft first
    assert 0.2 < np.average(walls.shell, weights=walls.model.fill) < 0.8
    held_solid = worst_of(check(solid, bracket, setup)).holds
    held_walls = worst_of(check(walls, bracket, replace(setup, infill="standard"))).holds
    assert held_walls < held_solid
    stretch = [np.abs(r.displacement).max() for r in (solid.cases[0], walls.cases[0])]
    assert stretch[1] > stretch[0]  # softer


def test_where_its_mostly_infill_the_infill_breaks(bracket, walls):
    setup = replace(bracket_setup(bracket), infill="standard")
    mostly_infill = replace(walls, shell=np.zeros_like(walls.shell))
    assert worst_of(check(mostly_infill, bracket, setup)).mode == MODE_NAMES[INFILL]
    mostly_walls = replace(walls, shell=np.ones_like(walls.shell))
    assert worst_of(check(mostly_walls, bracket, setup)).mode != MODE_NAMES[INFILL]


def test_comparing_walls_and_infill(monkeypatch):
    monkeypatch.setitem(analysis.DETAIL_VOXELS, "draft", 4_000)  # few voxels, so it's quick
    monkeypatch.setitem(analysis.DETAIL_VOXELS, "fine", 20_000)
    beam = part_from_shape(Box(40, 8, 8), name="beam")
    setup = beam_setup(beam)
    progress = []
    comparison = compare_infill(beam, setup, progress=lambda text, f: progress.append(f))
    plain = [c for c in comparison.choices if c.spots is None]  # (and solid spots, if they're worth it)
    assert [c.option.key for c in plain] == list(OPTIONS)
    assert comparison.signature == compare_signature(setup)
    assert progress[-1] == 1.0 and progress == sorted(progress)
    held = []
    for choice in plain:
        assert choice.result.infill == choice.option.key
        fine = replace(setup, detail="fine", infill=choice.option.key)
        assert choice.result.signature == solve_signature(fine)
        held.append(worst_of(check(choice.result, beam, fine)).holds)
    assert held[0] < held[-1]  # 2 walls and 15% infill hold less than solid
    assert held[0] <= 1.01 * held[1] <= 1.02 * held[2] <= 1.03 * held[3]  # more plastic, more strength
    grams = [c.plan.grams for c in plain]
    assert grams == sorted(grams) and grams[-1] == pytest.approx(beam.volume * PLA_BASIC.density / 1000)
    assert comparison.choices[-1].result.draft is not None  # solid: Draft first, as Analyze at Fine does it

    # Analyses already made aren't made again.
    known = {c.result.signature: c.result for c in comparison.choices}
    again = compare_infill(beam, setup, known, previous=comparison)
    assert len(again.choices) == len(comparison.choices)
    assert all(a.result is b.result for a, b in zip(again.choices, comparison.choices))
    assert [a.plan.grams for a in again.choices] == pytest.approx([c.plan.grams for c in comparison.choices])

    # Your own is compared too, in order of weight, and it's the only one analyzed.
    mine = compare_infill(beam, replace(setup, custom_infill="custom:3:20"), known, previous=comparison)
    keys = [c.option.key for c in mine.choices if c.spots is None]
    assert sorted(keys) == sorted([*OPTIONS, "custom:3:20"])
    assert [c.plan.grams for c in mine.choices] == sorted(c.plan.grams for c in mine.choices)
    own = next(c for c in mine.choices if c.option.custom)
    assert own.result.infill == "custom:3:20" and own.result.signature not in known
    assert all(c.result is known[c.result.signature] for c in mine.choices if c is not own)
    # One that prints like one of the options isn't compared twice.
    twin = compare_infill(beam, replace(setup, custom_infill="custom:2:15"), known, previous=comparison)
    assert [c.option.key for c in twin.choices if c.spots is None] == list(OPTIONS)


COARSE = {"draft": 4_000, "fine": 20_000}  # few voxels, so analyzing the bracket is quick


@pytest.fixture
def coarse(monkeypatch):
    for detail, count in COARSE.items():
        monkeypatch.setitem(analysis.DETAIL_VOXELS, detail, count)


@pytest.fixture(scope="module")
def light(bracket):
    """The bracket at Fine (with few voxels) with 2 walls and 15% infill, a little too weak
    for its safety factor, and that analysis."""
    with pytest.MonkeyPatch.context() as patch:
        for detail, count in COARSE.items():
            patch.setitem(analysis.DETAIL_VOXELS, detail, count)
        setup = replace(bracket_setup(bracket), detail="fine", infill="standard")
        result = run_analysis(bracket, setup)
    holds = worst_of(check(result, bracket, setup)).holds
    return replace(setup, safety_factor=round(1.25 * holds, 2)), result


def test_solid_spots_make_a_light_print_hold(bracket, light, coarse):
    setup, first = light
    worst = worst_of(check(first, bracket, setup))
    assert not worst.ok
    plain = plan_prints(bracket, setup.print_up_vector(), [OPTIONS["standard"]], print_pixel(bracket))[0]
    choice, note = analysis.solid_spots(bracket, setup, first)
    assert note == "" and choice is not None
    # Here 50% infill in the spots is enough (30% isn't), so they aren't printed solid.
    assert choice.option.key == "standard" and choice.label == "2 walls, 15% infill, denser where loaded"
    assert set(choice.spots.levels) <= {0.3, 0.5, 1.0} and not choice.spots.solid
    spotted = replace(setup, solid_spots=choice.spots)
    assert choice.result.signature == solve_signature(spotted) and choice.result.spots
    assert worst_of(check(choice.result, bracket, spotted)).ok
    assert plain.grams < choice.plan.grams < plain.grams * 1.5
    # The spots are inside the part, and the voxel where it was weakest prints solid.
    spots = solid_of(choice.spots.points, choice.spots.triangles, merge=False)
    assert (spots ^ part_solid(bracket)).volume() == pytest.approx(choice.spots.volume, rel=1e-3)
    assert choice.spots.volume < 0.3 * bracket.volume
    weakest = np.argmin(np.linalg.norm(first.model.element_centers() - worst.weakest, axis=1))
    assert choice.plan.voxel_stiffness[weakest] >= infill_stiffness(min(choice.spots.levels)) - 1e-9
    # Analyses already made aren't made again.
    again, _ = analysis.solid_spots(bracket, setup, first, known={choice.result.signature: choice.result})
    assert again.spots == choice.spots and again.result is choice.result


def test_spots_start_at_the_infill_you_set(bracket, light, coarse):
    setup, first = light
    # Set to 100%, they're all solid; a spot needing only a little more gets the most anyway.
    choice, note = analysis.solid_spots(bracket, replace(setup, spot_percent=100), first)
    assert note == "" and choice.spots.solid and choice.label == "2 walls, 15% infill, solid where loaded"
    lower, _ = analysis.solid_spots(bracket, setup, first)
    assert lower.plan.grams < choice.plan.grams  # 50% was enough there


def test_spot_levels():
    assert spot_levels(0.3, 0.15) == [0.3, 0.5, 1.0]
    assert spot_levels(0.2, 0.15) == [0.2, 0.5, 1.0]
    assert spot_levels(0.6, 0.15) == [0.6, 1.0]
    assert spot_levels(1.0, 0.15) == [1.0]
    assert spot_levels(0.15, 0.25) == [0.5, 1.0]  # never as light as the rest: from the next step up
    assert spot_levels(0.3, 1.0) == []


def test_solid_spots_that_dont_pay_off_say_so(bracket, light, coarse):
    setup, first = light
    plain = plan_prints(bracket, setup.print_up_vector(), [OPTIONS["standard"]], print_pixel(bracket))[0]
    rival = analysis.InfillChoice(OPTIONS["walls4"], first, replace(plain, option=OPTIONS["walls4"]))
    choice, note = analysis.solid_spots(bracket, setup, first, rival=rival)  # as heavy as without spots
    assert choice is None and note.startswith("Solid spots don't pay off here") and "4 walls, 15% infill." in note


def test_when_solid_spots_cant_make_it_hold_it_says_so(bracket, light, coarse):
    setup, first = light
    impossible = replace(setup, safety_factor=1000.0)
    choice, note = analysis.solid_spots(bracket, impossible, first)
    assert choice is None and note.startswith("Even with solid spots, 2 walls, 15% infill doesn't hold")


def test_comparing_adds_solid_spots_when_they_make_the_lightest_hold(bracket, light, coarse, monkeypatch):
    setup, first = light
    comparison = compare_infill(bracket, setup, {first.signature: first})
    keys = [(c.option.key, c.spots is not None) for c in comparison.choices]
    # Spots are looked for every option lighter than the lightest that holds.
    plain = [c for c in comparison.choices if c.spots is None]
    rival = next(c for c in plain if worst_of(check(c.result, bracket, replace(setup, infill=c.option.key))).ok)
    assert set(comparison.spots_for) == {c.option.key for c in plain if c.plan.grams < rival.plan.grams} >= {"standard"}
    spotted_keys = [key for key, spots in keys if spots]
    assert keys[0] == ("standard", False) and "standard" in spotted_keys
    assert len(keys) == len(OPTIONS) + len(spotted_keys) and len(set(spotted_keys)) == len(spotted_keys)
    assert set(comparison.spot_notes) == set(comparison.spots_for) - set(spotted_keys)
    assert comparison.note == " ".join(comparison.spot_notes.values())
    assert [c.plan.grams for c in comparison.choices] == sorted(c.plan.grams for c in comparison.choices)
    basis = json.loads(comparison.spots_for["standard"])
    assert basis["option"] == "standard" and basis["rival"] == rival.option.key and basis["start"] == 30
    assert comparison.spots_start() == 30
    assert basis["factors"] == [setup.case_safety_factor(c) for c in setup.cases]
    spotted = next(c for c in comparison.choices if c.spots is not None and c.option.key == "standard")
    assert worst_of(check(spotted.result, bracket, replace(setup, solid_spots=spotted.spots))).ok
    assert all(c.plan.grams < rival.plan.grams for c in comparison.choices if c.spots is not None)
    # Set up to print with them, the walls and infill to compare are those without.
    known = {c.result.signature: c.result for c in comparison.choices}
    again = compare_infill(bracket, replace(setup, solid_spots=spotted.spots), known)
    assert [a.result is c.result for a, c in zip(again.choices, comparison.choices)] == [True] * len(keys)

    # Comparing again reuses the spots, when they'd be looked for the same way...
    monkeypatch.setattr(analysis, "solid_spots", lambda *args, **kwargs: (None, "Looked again."))
    reused = compare_infill(bracket, setup, known, previous=comparison)
    assert [a is c for a, c in zip(reused.choices, comparison.choices) if c.spots is not None] == [True] * len(spotted_keys)
    assert reused.spots_for == comparison.spots_for and reused.note == comparison.note
    # ...but not for another setup, or another option, rival or safety factor.
    elsewhere = {key: "another" for key in comparison.spots_for}
    for other in (replace(comparison, signature="another"), replace(comparison, spots_for=elsewhere)):
        looked = compare_infill(bracket, setup, known, previous=other).spot_notes
        assert looked == {key: "Looked again." for key in comparison.spots_for}
    # Nor with spots starting at another infill.
    looked = compare_infill(bracket, replace(setup, spot_percent=50), known, previous=comparison)
    assert looked.spot_notes == {key: "Looked again." for key in comparison.spots_for}


def test_comparing_needs_a_complete_setup(bracket):
    with pytest.raises(analysis.AnalysisError):
        compare_infill(bracket, Setup())
    assert math.isfinite(print_pixel(bracket))
