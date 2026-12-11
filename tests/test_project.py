import json
from dataclasses import replace

import manifold3d
import numpy as np
import pytest
from build123d import Align, Box, Cylinder, Pos, Rot

from printopt import samples
from printopt.geometry import load_step, part_from_shape
from printopt.infill import SolidSpots
from printopt.project import (
    G, Load, LoadCase, Setup, Support, Zone, bolt_hold, can_add, describe_zone, load_direction, read_project,
    save_project, saved_optimization, setup_from_project, torque_axis,
)


@pytest.fixture(scope="module")
def bracket_file(tmp_path_factory):
    folder = tmp_path_factory.mktemp("parts")
    return samples.write_samples(folder)[0]


@pytest.fixture(scope="module")
def bracket(bracket_file):
    return load_step(bracket_file)


def feature(part, label):
    return next(f.index for f in part.features if f.label == label)


def holes(part):
    return {f.label: f.index for f in part.features if f.kind == "hole"}


# ------------------------------------------------------------------ units and factors

def test_kg_become_newtons():
    assert Load("force", [0], amount=5, unit="kg").newtons == pytest.approx(5 * G)
    assert Load("force", [0], amount=12, unit="N").newtons == 12


def test_torque_from_kg_on_a_lever():
    # 1 kg hanging on a 10 cm lever is about 1 N·m
    assert Load("torque", [0], amount=1, unit="kg", lever_cm=10).newton_meters == pytest.approx(0.980665)
    assert Load("torque", [0], amount=2.5, unit="N·m").newton_meters == 2.5


def test_case_safety_factor():
    setup = Setup(safety_factor=2.0)
    assert setup.case_safety_factor(LoadCase("a")) == 2.0
    assert setup.case_safety_factor(LoadCase("b", constant=True)) == pytest.approx(3.0)
    assert setup.case_safety_factor(LoadCase("c", shock=True)) == pytest.approx(4.0)
    assert setup.case_safety_factor(LoadCase("d", constant=True, shock=True)) == pytest.approx(6.0)


# ------------------------------------------------------------------ rules

def test_what_can_be_added(bracket):
    hole = holes(bracket)["Hole Ø6.5 mm"]
    both_m5 = [holes(bracket)["Hole Ø5.5 mm #1"], holes(bracket)["Hole Ø5.5 mm #2"]]
    flat = next(f.index for f in bracket.features if f.kind == "flat")
    fillet = next(f.index for f in bracket.features if f.kind == "fillet")

    assert can_add("fixed", [], bracket)[0] is False
    assert can_add("fixed", [flat, hole], bracket)[0]
    assert can_add("bolted", both_m5, bracket)[0]
    assert can_add("bolted", [flat], bracket)[0] is False
    assert can_add("bolt", [hole], bracket)[0]
    assert can_add("bolt", both_m5, bracket)[0] is False
    assert can_add("torque", [hole], bracket)[0]
    assert can_add("torque", [flat], bracket)[0]
    assert can_add("torque", [fillet], bracket)[0] is False
    assert can_add("smooth", [fillet, flat], bracket)[0]


def test_problems(bracket):
    setup = Setup()
    found = setup.problems(bracket)
    assert any("No supports" in p for p in found)
    assert any("no loads" in p for p in found)

    hole = holes(bracket)["Hole Ø6.5 mm"]
    setup.supports.append(Support("bolted", [hole]))
    setup.cases[0].loads.append(Load("bolt", [hole]))
    found = setup.problems(bracket)
    assert found == ["Hole Ø6.5 mm is both held and loaded, so that load does nothing."]


def flat_facing(part, normal, z=None):
    return next(f.index for f in part.features if f.kind == "flat" and np.allclose(f.normal, normal)
                and (z is None or abs(f.center[2] - z) < 1e-6))


def test_smooth_faces_are_the_cad_faces_of_the_features_marked_smooth(bracket):
    hole, outside = holes(bracket)["Hole Ø6.5 mm"], flat_facing(bracket, [-1, 0, 0])
    setup = Setup(zones=[Zone("smooth", [hole]), Zone("keep_in", [outside]), Zone("smooth", [outside, hole])])
    assert setup.smooth_faces(bracket) == sorted(bracket.features[hole].faces + bracket.features[outside].faces)
    assert Setup(zones=[Zone("keep_in", [outside])]).smooth_faces(bracket) == []


def test_tips_suggest_resting_the_part_on_its_mount(bracket):
    h = holes(bracket)
    setup = Setup(supports=[Support("bolted", [h["Hole Ø5.5 mm #1"], h["Hole Ø5.5 mm #2"]])])
    assert "“Rests against”" in setup.tips(bracket)[0]
    setup.supports.append(Support("rests", [flat_facing(bracket, [-1, 0, 0])]))  # the back, not under the bolts
    assert setup.tips(bracket) == ["Tip: Hole Ø5.5 mm #1, Hole Ø5.5 mm #2 aren't on a face the part rests "
                                   "against, so they're held rigidly at both ends."]
    setup.supports[1].features = [flat_facing(bracket, [0, 0, -1])]  # under the base, where the bolts go
    assert setup.tips(bracket) == []


def test_bolts_clamp_the_part_to_the_face_it_rests_against(bracket):
    hole = bracket.features[holes(bracket)["Hole Ø5.5 mm #1"]]  # through the base, z = 0 to 5
    setup = Setup(supports=[Support("bolted", [hole.index])])
    rigid = bolt_hold(bracket, setup, hole)
    assert rigid.heads == list(hole.axial_range) and rigid.wall and not rigid.clamped
    setup.supports.append(Support("rests", [flat_facing(bracket, [0, 0, -1])]))
    clamped = bolt_hold(bracket, setup, hole)
    assert clamped.clamped and not clamped.wall and len(clamped.heads) == 1
    assert (hole.axis_point + clamped.heads[0] * hole.axis_dir)[2] == pytest.approx(5.0)  # the head is on top


def test_a_blind_hole_bolted_from_the_face_it_rests_against_grips_its_wall():
    body = Box(30, 30, 10, align=(Align.MIN, Align.MIN, Align.MIN)) - Pos(15, 15, 0) * Cylinder(2.5, 12)  # 6 mm deep
    part = part_from_shape(body, name="insert")
    hole = next(f for f in part.features if f.kind == "hole")
    setup = Setup(supports=[Support("bolted", [hole.index]), Support("rests", [flat_facing(part, [0, 0, -1], z=0.0)])])
    hold = bolt_hold(part, setup, hole)
    assert hold.clamped and hold.wall and hold.heads == []  # nothing for a bolt head to press on inside


def test_directions(bracket):
    hole = holes(bracket)["Hole Ø6.5 mm"]  # axis along X
    setup = Setup(up_axis="+Z")
    assert np.allclose(load_direction(Load("force", [hole], direction="down"), bracket, setup), [0, 0, -1])
    assert np.allclose(load_direction(Load("force", [hole], direction="down"), bracket, Setup(up_axis="+Y")), [0, -1, 0])
    assert np.allclose(load_direction(Load("bolt", [hole], direction="-axis"), bracket, setup), [-1, 0, 0])
    assert load_direction(Load("force", [hole], direction="into"), bracket, setup) is None
    assert np.allclose(torque_axis(Load("torque", [hole]), bracket), [1, 0, 0])
    assert np.allclose(torque_axis(Load("torque", [hole], reverse=True), bracket), [-1, 0, 0])


def test_hole_center_is_on_the_axis_halfway(bracket):
    hole = bracket.features[holes(bracket)["Hole Ø6.5 mm"]]
    assert np.allclose(hole.center, [2.5, 0, 32], atol=1e-6)  # upright is x = 0..5, hole at z = 32
    assert np.allclose(hole.end_center(), [5, 0, 32], atol=1e-6)


# ------------------------------------------------------------------ project files

def make_setup(part):
    h = holes(part)
    outside = next(f.index for f in part.features if f.kind == "flat" and np.allclose(f.normal, [-1, 0, 0]))
    setup = Setup(safety_factor=2.5, up_axis="+Z")
    setup.supports.append(Support("bolted", [h["Hole Ø5.5 mm #1"], h["Hole Ø5.5 mm #2"]], tool_access=False))
    setup.cases = [
        LoadCase("Weight", [Load("bolt", [h["Hole Ø6.5 mm"]], amount=3, unit="kg", direction="down")], constant=True),
        LoadCase("Knock", [Load("force", [outside], amount=20, unit="N", direction="into")], shock=True),
    ]
    setup.zones.append(Zone("smooth", [outside]))
    setup.zones.append(Zone("keep_in", [h["Hole Ø6.5 mm"]], thickness=3.0))
    return setup


def labels(part, ids):
    return [part.features[i].label for i in ids]


def test_project_round_trip(bracket, tmp_path):
    setup = make_setup(bracket)
    setup.supports.append(Support("rests", [flat_facing(bracket, [0, 0, -1])]))
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, setup)

    project = read_project(path)
    assert project.part_path == bracket.source.resolve()
    reopened, warnings = setup_from_project(project, load_step(project.part_path))
    assert warnings == []
    assert reopened.safety_factor == 2.5
    assert reopened.supports[0].tool_access is False
    assert [s.kind for s in reopened.supports] == ["bolted", "rests"]
    for before, after in zip(setup.supports, reopened.supports):
        assert labels(bracket, after.features) == labels(bracket, before.features)
    assert [c.name for c in reopened.cases] == ["Weight", "Knock"]
    assert reopened.cases[0].constant and reopened.cases[1].shock
    load = reopened.cases[0].loads[0]
    assert (load.kind, load.amount, load.unit, load.direction) == ("bolt", 3, "kg", "down")
    assert reopened.zones[1].thickness == 3.0


def test_the_optimized_shape_is_kept_until_the_part_changes(bracket_file, tmp_path):
    step = tmp_path / "bracket.step"
    step.write_bytes(bracket_file.read_bytes())
    part = load_step(step)
    record = {"voxel_size": 2.0, "voxels": 3, "solid": "eJxjAAAAAQAB", "notes": ["Ünïcode note"]}
    path = tmp_path / "bracket.printopt"
    save_project(path, part, make_setup(part), record)
    assert saved_optimization(read_project(path)) == record
    save_project(path, part, make_setup(part))
    assert saved_optimization(read_project(path)) is None
    save_project(path, part, make_setup(part), record)
    with open(step, "ab") as f:
        f.write(b"\n")  # the part file changes: the shape was made for the old one
    assert saved_optimization(read_project(path)) is None


def test_print_direction_and_detail_are_saved(bracket, tmp_path):
    setup = make_setup(bracket)
    assert setup.print_up is None and np.allclose(setup.print_up_vector(), [0, 0, 1])  # as modeled
    setup.print_up, setup.detail = (0.0, 0.6, 0.8), "fine"
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, setup)
    reopened, _ = setup_from_project(read_project(path), bracket)
    assert reopened.print_up == pytest.approx((0.0, 0.6, 0.8))
    assert reopened.detail == "fine"
    assert np.allclose(reopened.print_up_vector(), [0, 0.6, 0.8])


@pytest.mark.parametrize("print_up, detail", [
    (["a", "b", "c"], "huge"), ([0, 0, 0], None), ([1, 2], 3), ("up", "fine "), ([float("nan"), 0, 1], ["fine"]),
])
def test_odd_print_settings_fall_back(bracket, tmp_path, print_up, detail):
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, make_setup(bracket))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["settings"]["print_up"], data["settings"]["detail"] = print_up, detail
    path.write_text(json.dumps(data), encoding="utf-8")
    reopened, _ = setup_from_project(read_project(path), bracket)
    assert reopened.print_up is None and reopened.detail == "draft"


def test_the_overhang_limit_is_saved(bracket, tmp_path):
    setup = make_setup(bracket)
    assert setup.overhang_limit == 45.0
    setup.overhang_limit = 52.0
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, setup)
    reopened, _ = setup_from_project(read_project(path), bracket)
    assert reopened.overhang_limit == 52.0


@pytest.mark.parametrize("overhang", ["50", True, 80, 10, None, float("nan"), [50], "missing"])
def test_odd_overhang_limits_fall_back(bracket, tmp_path, overhang):
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, make_setup(bracket))
    data = json.loads(path.read_text(encoding="utf-8"))
    if overhang == "missing":  # a project from before there was one
        del data["settings"]["overhang_limit"]
    else:
        data["settings"]["overhang_limit"] = overhang
    path.write_text(json.dumps(data), encoding="utf-8")
    reopened, _ = setup_from_project(read_project(path), bracket)
    assert reopened.overhang_limit == 45.0


def test_the_infill_is_saved(bracket, tmp_path):
    setup = make_setup(bracket)
    assert setup.infill == "solid"
    setup.infill = "walls4"
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, setup)
    reopened, _ = setup_from_project(read_project(path), bracket)
    assert reopened.infill == "walls4"


def solid_spots():
    mesh = manifold3d.Manifold.cube((4, 4, 4)).translate((10, 5, 2)).to_mesh64()
    return SolidSpots(np.asarray(mesh.vert_properties)[:, :3].copy(),
                      np.asarray(mesh.tri_verts).astype(np.int64).reshape(-1, 3))


def test_solid_spots_are_saved_with_walls_and_infill(bracket, tmp_path):
    setup = make_setup(bracket)
    assert setup.solid_spots is None
    setup.infill, setup.solid_spots = "standard", solid_spots()
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, setup)
    reopened, warnings = setup_from_project(read_project(path), bracket)
    assert warnings == [] and reopened.infill == "standard" and reopened.solid_spots == setup.solid_spots
    assert np.allclose(reopened.solid_spots.points, setup.solid_spots.points)
    # Printed solid, there are none to save.
    setup.infill = "solid"
    save_project(path, bracket, setup)
    assert json.loads(path.read_text(encoding="utf-8"))["settings"]["solid_spots"] is None
    assert setup_from_project(read_project(path), bracket)[0].solid_spots is None


def test_your_own_infill_areas_are_saved(bracket, tmp_path):
    setup = make_setup(bracket)
    hole = holes(bracket)["Hole Ø6.5 mm"]
    area = Zone.area([hole])
    assert (area.kind, area.thickness, area.walls, area.percent) == ("infill", 5.0, 4, 40)
    area.thickness, area.walls, area.percent = 3.0, 6, 70
    setup.zones.append(area)
    assert describe_zone(area, bracket) == "Infill area 3 mm deep, 6 walls, 70%: Hole Ø6.5 mm"
    assert setup.infill_areas() == []  # printed solid, they change nothing
    setup.infill = "standard"
    assert setup.infill_areas() == [area]
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, setup)
    reopened, warnings = setup_from_project(read_project(path), bracket)
    assert warnings == [] and reopened.zones[-1] == area
    # Odd numbers fall back to the defaults, and a kind this version doesn't know is left out.
    data = json.loads(path.read_text(encoding="utf-8"))
    data["zones"][-1].update(thickness=500, walls="six", percent=0)
    data["zones"].append({"kind": "glitter", "features": data["zones"][0]["features"]})
    path.write_text(json.dumps(data), encoding="utf-8")
    reopened, warnings = setup_from_project(read_project(path), bracket)
    assert reopened.zones[-1] == Zone.area([hole]) and len(reopened.zones) == len(setup.zones)
    assert warnings == ["A surface of a kind this version doesn't know (“glitter”) was left out."]


@pytest.mark.parametrize("spots", ["missing", None, "spots", {"points": "AAAA", "triangles": "AAAA"}])
def test_odd_solid_spots_are_left_out(bracket, tmp_path, spots):
    setup = make_setup(bracket)
    setup.infill, setup.solid_spots = "standard", solid_spots()
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, setup)
    data = json.loads(path.read_text(encoding="utf-8"))
    if spots == "missing":  # a project from before there were any
        del data["settings"]["solid_spots"]
    else:
        data["settings"]["solid_spots"] = spots
    path.write_text(json.dumps(data), encoding="utf-8")
    reopened, warnings = setup_from_project(read_project(path), bracket)
    assert reopened.solid_spots is None and reopened.infill == "standard"
    assert len(warnings) == (1 if isinstance(spots, dict) else 0)  # couldn't read what's there


@pytest.mark.parametrize("saved, kept", [(15, 15), (100, 100), (5, 30), (101, 30), ("15", 30), (None, 30),
                                         ("missing", 30)])
def test_where_spots_start_is_saved(bracket, tmp_path, saved, kept):
    setup = make_setup(bracket)
    assert setup.spot_percent == 30
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, replace(setup, spot_percent=20))
    assert setup_from_project(read_project(path), bracket)[0].spot_percent == 20
    data = json.loads(path.read_text(encoding="utf-8"))
    if saved == "missing":  # a project from before there was one
        del data["settings"]["spot_percent"]
    else:
        data["settings"]["spot_percent"] = saved
    path.write_text(json.dumps(data), encoding="utf-8")
    assert setup_from_project(read_project(path), bracket)[0].spot_percent == kept


def test_your_own_walls_and_infill_are_saved(bracket, tmp_path):
    setup = make_setup(bracket)
    assert setup.custom_infill is None
    setup.infill = setup.custom_infill = "custom:3:20"
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, setup)
    reopened, warnings = setup_from_project(read_project(path), bracket)
    assert warnings == [] and reopened.infill == reopened.custom_infill == "custom:3:20"
    setup.infill = "walls4"  # yours stays while another is picked
    save_project(path, bracket, setup)
    reopened, _ = setup_from_project(read_project(path), bracket)
    assert reopened.infill == "walls4" and reopened.custom_infill == "custom:3:20"


@pytest.mark.parametrize("custom, infill, kept", [
    ("missing", "custom:4:30", "custom:4:30"),  # printed with yours, so it's yours
    ("custom:4:30", "custom:2:10", "custom:2:10"),  # the one picked wins
    ("custom:0:20", "standard", None),  # out of range
    ("custom:3:99", "standard", None),
    (["custom:3:20"], "standard", None),
    ("custom:03:020", "standard", "custom:3:20"),  # written another way
])
def test_odd_own_infills_are_left_out(bracket, tmp_path, custom, infill, kept):
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, make_setup(bracket))
    data = json.loads(path.read_text(encoding="utf-8"))
    if custom == "missing":  # a project from before there was one
        del data["settings"]["custom_infill"]
    else:
        data["settings"]["custom_infill"] = custom
    data["settings"]["infill"] = infill
    path.write_text(json.dumps(data), encoding="utf-8")
    reopened, _ = setup_from_project(read_project(path), bracket)
    assert reopened.custom_infill == kept and reopened.infill == (infill if infill == "standard" else kept)


@pytest.mark.parametrize("infill", ["gyroid", 15, None, ["standard"], "Standard", "missing", "custom:3:5",
                                    "custom:3", "custom:3:20:1"])
def test_odd_infills_fall_back_to_solid(bracket, tmp_path, infill):
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, make_setup(bracket))
    data = json.loads(path.read_text(encoding="utf-8"))
    if infill == "missing":  # a project from before there was one
        del data["settings"]["infill"]
    else:
        data["settings"]["infill"] = infill
    path.write_text(json.dumps(data), encoding="utf-8")
    reopened, _ = setup_from_project(read_project(path), bracket)
    assert reopened.infill == "solid"


def test_the_optimizer_goal_is_saved(bracket, tmp_path):
    setup = make_setup(bracket)
    assert (setup.goal, setup.keep_percent) == ("lightest", 40.0)
    setup.goal, setup.keep_percent = "strongest", 55.0
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, setup)
    reopened, _ = setup_from_project(read_project(path), bracket)
    assert (reopened.goal, reopened.keep_percent) == ("strongest", 55.0)


@pytest.mark.parametrize("goal, keep", [("best", 0), (None, 150), (["lightest"], True), (3, "40"), ("", float("nan"))])
def test_odd_optimizer_goals_fall_back(bracket, tmp_path, goal, keep):
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, make_setup(bracket))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["settings"]["goal"], data["settings"]["keep_percent"] = goal, keep
    path.write_text(json.dumps(data), encoding="utf-8")
    reopened, _ = setup_from_project(read_project(path), bracket)
    assert (reopened.goal, reopened.keep_percent) == ("lightest", 40.0)


def test_project_survives_a_re_export_with_new_face_order(bracket, tmp_path):
    """Adding a hole in Fusion changes every face number. The project should still fit."""
    setup = make_setup(bracket)
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, setup)

    changed = part_from_shape(samples.bracket() - Pos(20, 0, 0) * Cylinder(2, 30), name="bracket")
    reopened, warnings = setup_from_project(read_project(path), changed)
    assert not any("Couldn't find" in w for w in warnings)
    assert labels(changed, reopened.supports[0].features) == ["Hole Ø5.5 mm #1", "Hole Ø5.5 mm #2"]
    m6 = reopened.cases[0].loads[0].features[0]
    assert changed.features[m6].diameter == pytest.approx(6.5)


def test_project_reports_features_that_are_gone(bracket, tmp_path):
    setup = make_setup(bracket)
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, setup)

    # Move the M6 hole up by 5 mm: the load on it can't be matched any more.
    body = samples.bracket() + Pos(2.5, 0, 32) * Rot(0, 90, 0) * Cylinder(3.25, 5)  # fill the old hole
    moved = part_from_shape(body - Pos(0, 0, 37) * Rot(0, 90, 0) * Cylinder(3.25, 30), name="bracket")
    reopened, warnings = setup_from_project(read_project(path), moved)
    assert any("Couldn't find" in w and "Hole Ø6.5 mm" in w for w in warnings)
    assert reopened.cases[0].loads == []  # its only face is gone, so the load is dropped
    assert any("removed" in w for w in warnings)


def test_project_file_is_readable_json(bracket, tmp_path):
    path = tmp_path / "bracket.printopt"
    save_project(path, bracket, make_setup(bracket))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format"] == "printopt-project"
    assert data["part"]["file"] == "../" + bracket.source.parent.name + "/bracket.step" or data["part"]["file"].endswith("bracket.step")
