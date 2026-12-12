from dataclasses import replace

import numpy as np
import pytest

from printopt import samples
from printopt.analysis import (
    CONTACT_MOVE, DETAIL_VOXELS, DRAFT_SHARE, WASHER, AnalysisError, CaseCheck, Reuse, Stopped, _held_nodes,
    _support_nodes, analyze_model, check, held_points, holds_in_directions, load_forces, run_analysis,
    solve_signature, surface_samples, worst_of,
)
from printopt.geometry import part_from_shape
from printopt.project import G, Load, LoadCase, Setup, Support
from printopt.voxels import voxelize


@pytest.fixture(scope="module")
def bracket():
    return part_from_shape(samples.bracket(), name="bracket")


@pytest.fixture(scope="module")
def model(bracket):
    return voxelize(bracket.mesh.points, bracket.mesh.triangles, 0.75)


def holes(part):
    return {f.label: f.index for f in part.features if f.kind == "hole"}


def flat(part, normal, **at):
    """The flat face with this outward normal (and centre coordinates, if given)."""
    for f in part.features:
        if f.kind == "flat" and np.allclose(f.normal, normal) and all(
                abs(f.center["xyz".index(k)] - v) < 1e-6 for k, v in at.items()):
            return f.index
    raise LookupError(normal)


def make_setup(part):
    h = holes(part)
    inner = flat(part, [1, 0, 0], x=5.0)  # inside face of the upright
    return Setup(
        supports=[Support("bolted", [h["Hole Ø5.5 mm #1"], h["Hole Ø5.5 mm #2"]])],
        cases=[
            LoadCase("Hanging weight", [Load("bolt", [h["Hole Ø6.5 mm"]], amount=3, unit="kg")], constant=True),
            LoadCase("Knock", [Load("force", [inner], amount=2, unit="kg", direction="into")], shock=True),
        ],
    )


def resting_setup(part):
    """make_setup, with the underside of the base resting on what it's bolted to."""
    setup = make_setup(part)
    setup.supports.append(Support("rests", [flat(part, [0, 0, -1])]))
    return setup


@pytest.fixture(scope="module")
def result(bracket):
    return run_analysis(bracket, make_setup(bracket))


@pytest.fixture(scope="module")
def resting(bracket):
    return run_analysis(bracket, resting_setup(bracket))


def moment(model, forces, center, axis):
    return float((np.cross(model.node_points() - center, forces) @ axis).sum())


# ------------------------------------------------------------------ loads

def test_forces_add_up_to_the_load(bracket, model):
    setup = Setup()
    top = flat(bracket, [0, 0, 1], z=5.0)
    down = load_forces(bracket, setup, model, Load("force", [top], amount=2, unit="kg"))
    assert np.allclose(down.sum(axis=0), [0, 0, -2 * G])
    inner = flat(bracket, [1, 0, 0], x=5.0)
    into = load_forces(bracket, setup, model, Load("force", [inner], amount=10, unit="N", direction="into"))
    assert np.allclose(into.sum(axis=0), [-10, 0, 0])


def test_samples_cover_the_face(bracket):
    top = flat(bracket, [0, 0, 1], z=5.0)
    s = surface_samples(bracket, [top], 0.5)
    assert s.areas.sum() == pytest.approx(bracket.features[top].area, rel=1e-3)  # display mesh vs exact
    assert np.allclose(s.normals, [0, 0, 1])


def test_a_bolt_pulled_sideways_presses_on_that_side_of_its_hole(bracket, model):
    m6 = bracket.features[holes(bracket)["Hole Ø6.5 mm"]]
    forces = load_forces(bracket, Setup(), model, Load("bolt", [m6.index], amount=30, unit="N"))
    assert np.allclose(forces.sum(axis=0), [0, 0, -30])
    loaded = model.node_points()[np.linalg.norm(forces, axis=1) > 1e-9]
    assert np.all(loaded[:, 2] < m6.center[2] + model.h)  # the lower half of the hole


def test_a_bolt_pulled_along_its_hole_presses_on_the_ring_at_the_far_end(bracket, model):
    m6 = bracket.features[holes(bracket)["Hole Ø6.5 mm"]]  # runs along x, from x = 0 to 5
    forces = load_forces(bracket, Setup(), model, Load("bolt", [m6.index], amount=30, unit="N", direction="axis"))
    assert np.allclose(forces.sum(axis=0), 30 * m6.axis_dir)
    loaded = model.node_points()[np.linalg.norm(forces, axis=1) > 1e-9]
    assert np.all(np.abs(loaded[:, 0] - 0.0) <= model.h)
    radius = np.linalg.norm(loaded[:, 1:] - m6.center[1:], axis=1)
    assert np.all(radius <= WASHER * m6.diameter + model.h)


@pytest.mark.parametrize("where", ["hole", "flat"])
def test_a_torque_twists_by_the_right_amount(bracket, model, where):
    if where == "hole":
        feature = bracket.features[holes(bracket)["Hole Ø6.5 mm"]]
        center, axis = feature.axis_point, feature.axis_dir
    else:
        feature = bracket.features[flat(bracket, [0, 0, 1], z=45.0)]  # top of the upright
        center, axis = feature.center, feature.normal
    load = Load("torque", [feature.index], amount=2.0, unit="N·m")
    forces = load_forces(bracket, Setup(), model, load)
    assert np.linalg.norm(forces.sum(axis=0)) < 1e-6 * np.abs(forces).sum()
    assert moment(model, forces, center, axis) == pytest.approx(2000.0)
    load.reverse = True
    assert moment(model, load_forces(bracket, Setup(), model, load), center, axis) == pytest.approx(-2000.0)


# ------------------------------------------------------------------ supports

def test_bolted_holes_hold_the_wall_and_the_washer_rings(bracket, model):
    h = holes(bracket)
    setup = Setup(supports=[Support("bolted", [h["Hole Ø5.5 mm #1"]])])
    held = model.node_points()[_held_nodes(bracket, setup, model)]
    hole = bracket.features[h["Hole Ø5.5 mm #1"]]
    radius = np.linalg.norm(held[:, :2] - hole.center[:2], axis=1)
    assert np.all(radius <= WASHER * hole.diameter + model.h)
    assert np.any(held[:, 2] < 0.5 * model.h) and np.any(held[:, 2] > 5.0 - 0.5 * model.h)  # both ends
    assert np.any((radius < hole.diameter / 2 + model.h) & (np.abs(held[:, 2] - 2.5) < 1.0))  # the wall


def test_a_fixed_face_holds_only_that_face(bracket, model):
    bottom = flat(bracket, [0, 0, -1])
    held = model.node_points()[_held_nodes(bracket, Setup(supports=[Support("fixed", [bottom])]), model)]
    assert len(held) > 100
    assert np.all(held[:, 2] <= 1.1 * model.h)


def test_bolts_clamp_the_base_to_what_it_rests_on(bracket, model):
    always, resting = _support_nodes(bracket, resting_setup(bracket), model)
    p = model.node_points()
    held = p[always]
    h = holes(bracket)
    centers = np.array([bracket.features[h[k]].center[:2] for k in ("Hole Ø5.5 mm #1", "Hole Ø5.5 mm #2")])
    radius = np.linalg.norm(held[:, None, :2] - centers[None], axis=2).min(axis=1)
    assert len(held) and np.all(held[:, 2] > 5.0 - model.h)  # only under the bolt heads, on top: not the walls
    assert np.all(radius <= WASHER * 5.5 + model.h)
    assert len(resting.nodes) > 1000 and np.all(p[resting.nodes, 2] <= 1.1 * model.h)
    assert np.allclose(resting.normals, [0, 0, -1])
    assert np.array_equal(_held_nodes(bracket, resting_setup(bracket), model), always | np.isin(np.arange(len(p)), resting.nodes))


def test_drawn_supports_show_the_bolt_heads_when_clamped(bracket):
    h = holes(bracket)
    hole = bracket.features[h["Hole Ø5.5 mm #1"]]
    top, bottom = flat(bracket, [0, 0, 1], z=5.0), flat(bracket, [0, 0, -1])
    setup = Setup(supports=[Support("bolted", [hole.index]), Support("rests", [bottom])])
    s = surface_samples(bracket, [top, bottom, hole.index], 0.3)
    held = held_points(bracket, setup, s.points, s.features)
    on_top = s.features == top
    radius = np.linalg.norm(s.points[:, :2] - hole.center[:2], axis=1)
    assert not held[s.features == hole.index].any()  # a bolt has some room in its hole
    assert held[s.features == bottom].all()
    assert np.array_equal(held[on_top], radius[on_top] <= WASHER * hole.diameter)


# ------------------------------------------------------------------ the whole analysis

def test_results_are_plausible(bracket, result):
    assert [c.name for c in result.cases] == ["Hanging weight", "Knock"]
    assert result.model.n_elements > 30_000
    checks = check(result, bracket, make_setup(bracket))
    for c in checks:
        assert np.isfinite(c.holds) and 2.0 < c.holds < 30.0
        assert 0.1 < c.max_move < 3.0
        assert c.near
        assert c.pull is not None and np.linalg.norm(c.pull) == pytest.approx(1.0)  # for the arrow
    assert np.isnan(checks[0].use).any() and np.nanmax(checks[0].use) == pytest.approx(checks[0].peak_use)


def test_printing_it_lying_on_its_back_pulls_the_layers_apart(bracket, result):
    setup = make_setup(bracket)
    upright = check(result, bracket, setup)[0]
    setup.print_up = (1.0, 0.0, 0.0)
    on_back = check(result, bracket, setup)[0]
    # About 20% weaker: as printed, layers pull apart at 88% of the along-layer strength,
    # and the spot it breaks at is loaded harder across the layers this way.
    assert on_back.holds < 0.85 * upright.holds
    assert on_back.mode == "layers pulled apart"


def test_many_print_directions_at_once_match_the_check(bracket, result):
    setup = make_setup(bracket)
    ups = np.array([[0, 0, 1], [1, 0, 0], [0, -1, 0], [0.3, -0.5, 0.8], [-1, 1, 1]], dtype=float)
    holds = holds_in_directions(result, ups)
    assert holds.shape == (5, 2)
    for k, up in enumerate(ups):
        setup.print_up = tuple(up / np.linalg.norm(up))
        assert holds[k] == pytest.approx([c.holds for c in check(result, bracket, setup)], rel=1e-9)


def test_checking_many_directions_can_be_stopped(result):
    with pytest.raises(Stopped):
        holds_in_directions(result, np.eye(3), should_stop=lambda: True)


def test_safety_factors_change_the_check_but_not_the_solve(bracket, result):
    setup = make_setup(bracket)
    before = check(result, bracket, setup)[0]
    setup.safety_factor = 3.0
    setup.print_up = (0.0, 1.0, 0.0)
    assert solve_signature(setup) == result.signature
    after = check(result, bracket, setup)[0]
    assert after.required == pytest.approx(4.5)
    assert after.holds == pytest.approx(before.holds)
    setup.cases[0].loads[0].amount = 4
    assert solve_signature(setup) != result.signature


def test_all_cases_together_takes_the_worst_spot_of_each(bracket, result):
    checks = check(result, bracket, make_setup(bracket))
    both = worst_of(checks)
    assert np.allclose(both.use, np.fmax(checks[0].use, checks[1].use), equal_nan=True)
    assert both.holds / both.required == pytest.approx(min(c.holds / c.required for c in checks))


def test_fine_compares_its_numbers_with_draft(bracket, result, monkeypatch):
    monkeypatch.setitem(DETAIL_VOXELS, "fine", DETAIL_VOXELS["draft"])  # the usual Draft voxels, so it's quick,
    monkeypatch.setitem(DETAIL_VOXELS, "draft", 15_000)                   # against bigger ones
    setup = make_setup(bracket)
    setup.detail = "fine"
    seen = []
    fine = run_analysis(bracket, setup, progress=lambda text, f: seen.append((text, f)))
    draft = fine.draft
    assert draft.signature == solve_signature(replace(setup, detail="draft")) and draft.model.h > fine.model.h
    first = [f for text, f in seen if text.startswith("Draft first:")]
    rest = [f for text, f in seen if not text.startswith("Draft first:")]
    assert seen[0][0].startswith("Draft first:") and max(first) <= DRAFT_SHARE <= min(rest) and rest[-1] == 1.0

    checks = check(fine, bracket, setup)
    at_draft = check(draft, bracket, replace(setup, detail="draft"))
    assert [c.draft_holds for c in checks] == pytest.approx([c.holds for c in at_draft])
    governing = min(checks, key=lambda c: c.holds / c.required)
    assert worst_of(checks).draft_holds == governing.draft_holds

    # Given that Draft analysis, it doesn't make it again. At Draft there's nothing to compare with.
    seen.clear()
    assert run_analysis(bracket, setup, draft=draft, progress=lambda text, f: seen.append(text)).draft is draft
    assert not any(text.startswith("Draft") for text in seen)
    assert result.draft is None and check(result, bracket, make_setup(bracket))[0].draft_holds is None


def test_a_number_that_drops_at_fine_hasnt_settled():
    def case(fine, draft):
        return CaseCheck("Load", 2.0, fine, np.zeros(1), np.zeros(3), "material breaking", "Flat face", 0.1, draft)

    assert not case(9.5, 10.0).unsettled   # 5% lower: about the same
    assert case(8.5, 10.0).unsettled       # 15% lower: the voxels can't follow the weakest spot
    assert not case(12.0, 10.0).unsettled  # higher at Fine
    assert not case(8.5, None).unsettled   # checked at Draft only
    assert not case(8.5, float("inf")).unsettled
    assert worst_of([case(8.5, 10.0), case(20.0, 21.0)]).unsettled


def test_the_color_map_shows_the_weakest_spot_as_reported(bracket, result):
    setup = make_setup(bracket)
    setup.print_up = (1.0, 0.0, 0.0)  # the weaker way, see above,
    setup.safety_factor = 2.5         # with more margin asked for: too weak
    worst = check(result, bracket, setup)[0]
    surface = surface_samples(bracket, range(len(bracket.features)), 0.4)
    shown = result.values_at(worst.use, surface.points, held_points(bracket, setup, surface.points, surface.features))
    assert worst.peak_use > 100
    assert np.nanmax(shown) <= worst.peak_use + 1e-9
    assert np.nanmax(shown) == pytest.approx(worst.peak_use, rel=0.05)  # the red spot the label points at
    assert 0.0 < np.isnan(shown).mean() < 0.2  # gray only where it's held


def test_the_color_map_has_no_light_rim_around_supports(bracket, result):
    # Next to a bolt head the voxels aren't checked. Reading those spots off the voxels deeper
    # inside, where bending stress is lower, drew a light rim around the washer rings.
    shown = worst_of(check(result, bracket, make_setup(bracket)))
    theta = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    for index in [holes(bracket)["Hole Ø5.5 mm #1"], holes(bracket)["Hole Ø5.5 mm #2"]]:
        hole = bracket.features[index]

        def on_top(radius):  # a circle around the hole on the top of the base
            return np.c_[hole.center[0] + radius * np.cos(theta), hole.center[1] + radius * np.sin(theta),
                         np.full_like(theta, 5.0)]

        def values(radius):
            return result.values_at(shown.use, on_top(radius), np.zeros(len(theta), dtype=bool))

        ring = WASHER * hole.diameter
        dip = values(ring + 0.05) - values(ring + 0.45)
        assert np.percentile(dip, 5) > -8.0  # it was about -30


def test_drawn_supports_follow_the_washer_rings(bracket):
    h = holes(bracket)
    hole = bracket.features[h["Hole Ø5.5 mm #1"]]
    top = flat(bracket, [0, 0, 1], z=5.0)  # top of the base
    setup = Setup(supports=[Support("bolted", [hole.index])])
    s = surface_samples(bracket, [top, hole.index], 0.3)
    held = held_points(bracket, setup, s.points, s.features)
    on_top = s.features == top
    radius = np.linalg.norm(s.points[:, :2] - hole.center[:2], axis=1)
    assert held[s.features == hole.index].all()
    assert np.array_equal(held[on_top], radius[on_top] <= WASHER * hole.diameter)


def test_a_face_it_rests_against_only_pushes(bracket, resting):
    corners = _support_nodes(bracket, resting_setup(bracket), resting.model)[1]
    hanging, knock = resting.cases
    for case in resting.cases:
        u = case.displacement
        into = np.einsum("ij,ij->i", u[corners.nodes], corners.normals)
        assert into.max() <= CONTACT_MOVE * np.abs(u).max()  # it never sinks into what it rests on
    # Knocked backward, it tips onto its heel and the bolts hold the rest of the base down.
    u = knock.displacement
    lifted = np.einsum("ij,ij->i", u[corners.nodes], corners.normals) < -0.01 * np.abs(u).max()
    assert lifted.mean() > 0.5 and 0.0 < knock.touching < 0.2
    heel = resting.model.node_points()[corners.nodes, 0] < 0.1  # the back edge of the base
    assert not lifted[heel].any()  # it tips on it
    assert hanging.touching > knock.touching


def test_resting_on_its_mount_makes_the_print_direction_matter(bracket, result, resting):
    setup = resting_setup(bracket)
    upright = check(resting, bracket, setup)
    # Pressed onto the mount, instead of hanging off the bolts.
    assert upright[0].holds > 3 * check(result, bracket, make_setup(bracket))[0].holds
    setup.print_up = (0.0, 1.0, 0.0)  # on its side
    on_side = check(resting, bracket, setup)
    # The knock bends the upright, which works across its layers when printed upright.
    assert upright[1].mode.startswith("layers")
    assert on_side[1].holds > 1.2 * upright[1].holds


def test_analyzing_again_from_a_stiffer_part_comes_out_the_same(bracket, resting):
    # Walls and infill: stiff low down, soft above, so it bends and presses differently.
    setup = replace(resting_setup(bracket), infill="standard")
    shell = np.where(resting.model.element_centers()[:, 2] < 4.0, 1.0, 0.3)
    fresh = analyze_model(bracket, setup, resting.model, resting.held, shell=shell)
    reuse = Reuse(last=resting)
    again = analyze_model(bracket, setup, resting.model, resting.held, shell=shell, reuse=reuse)
    assert reuse.model is resting.model and reuse.solver is not None and reuse.last is again
    assert again.cases[1].steps < 0.6 * fresh.cases[1].steps  # it starts where the solid part pressed
    first, second = check(fresh, bracket, setup), check(again, bracket, setup)
    for a, b in zip(first, second):
        assert b.holds == pytest.approx(a.holds, rel=0.01)
    # And back to solid, with the same solver given new numbers.
    solid = analyze_model(bracket, resting_setup(bracket), resting.model, resting.held, reuse=reuse)
    for a, b in zip(check(resting, bracket, resting_setup(bracket)), check(solid, bracket, resting_setup(bracket))):
        assert b.holds == pytest.approx(a.holds, rel=0.01)


def test_lifting_off_everything_it_rests_against_is_an_error(bracket):
    lift = Load("force", [flat(bracket, [0, 0, 1], z=5.0)], amount=1, unit="kg", direction="+Z")
    setup = Setup(supports=[Support("rests", [flat(bracket, [0, 0, -1])])], cases=[LoadCase("Lift", [lift])])
    with pytest.raises(AnalysisError, match="nothing holds the part against the load"):
        run_analysis(bracket, setup)


def test_it_needs_supports_and_loads(bracket):
    setup = make_setup(bracket)
    with pytest.raises(AnalysisError, match="support"):
        run_analysis(bracket, Setup(cases=setup.cases))
    with pytest.raises(AnalysisError, match="load"):
        run_analysis(bracket, Setup(supports=setup.supports))


def test_it_can_be_stopped(bracket):
    with pytest.raises(Stopped):
        run_analysis(bracket, make_setup(bracket), should_stop=lambda: True)
