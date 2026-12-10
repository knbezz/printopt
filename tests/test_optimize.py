import json

import numpy as np
import pytest

from printopt import optimize as op
from printopt import samples
from printopt.analysis import AnalysisError, Stopped, check
from printopt.geometry import part_from_shape
from printopt.materials import PLA_BASIC
from printopt.project import Load, LoadCase, Setup, Support, Zone
from printopt.voxels import VoxelModel, voxelize

QUICK = [(3_000, (1.0, 4.0), 12)]  # a small, short run


@pytest.fixture(scope="module")
def bracket():
    return part_from_shape(samples.bracket(), name="bracket")


def holes(part):
    return {f.label: f.index for f in part.features if f.kind == "hole"}


def flat(part, normal, **at):
    for f in part.features:
        if f.kind == "flat" and np.allclose(f.normal, normal) and all(
                abs(f.center["xyz".index(k)] - v) < 1e-6 for k, v in at.items()):
            return f.index
    raise LookupError(normal)


def make_setup(part, **settings):
    h = holes(part)
    return Setup(
        supports=[Support("bolted", [h["Hole Ø5.5 mm #1"], h["Hole Ø5.5 mm #2"]])],
        cases=[
            LoadCase("Hanging weight", [Load("bolt", [h["Hole Ø6.5 mm"]], amount=3, unit="kg")], constant=True),
            LoadCase("Knock", [Load("force", [flat(part, [1, 0, 0], x=5.0)], amount=2, unit="kg", direction="into")],
                     shock=True),
        ],
        **settings,
    )


def box_model(nx, ny, nz, h=1.0):
    return VoxelModel.from_mask(np.ones((nx, ny, nz), dtype=bool), (0.0, 0.0, 0.0), h)


# ------------------------------------------------------------------ filter and projection

def test_the_filter_averages_and_its_backward_is_its_transpose():
    solid = np.ones((9, 7, 5), dtype=bool)
    solid[4:, 3:, :] = False  # an L shape, so edges and corners matter
    model = VoxelModel.from_mask(solid, (0.0, 0.0, 0.0), 1.0)
    filt = op.DensityFilter(model, 2.5)
    assert np.allclose(filt.forward(np.ones(model.n_elements)), 1.0)
    rng = np.random.default_rng(1)
    x, y = rng.random(model.n_elements), rng.random(model.n_elements)
    assert filt.forward(x) @ y == pytest.approx(x @ filt.backward(y), rel=1e-10)
    smooth = filt.forward(x)
    assert smooth.std() < x.std() / 2  # neighbours got averaged


def test_projection_pushes_toward_solid_or_empty_with_the_right_slope():
    x = np.linspace(0.0, 1.0, 21)
    for beta in (1.0, 8.0):
        rho, slope = op.project(x, beta)
        assert rho[0] == pytest.approx(0.0, abs=1e-12) and rho[-1] == pytest.approx(1.0)
        d = 1e-6
        numeric = (op.project(x + d, beta)[0] - op.project(x - d, beta)[0]) / (2 * d)
        assert np.allclose(slope, numeric, rtol=1e-6, atol=1e-8)
    assert op.project(np.array([0.3]), 16.0)[0][0] < 0.01


# ------------------------------------------------------------------ strength slopes

def test_strength_slopes_match_finite_differences(monkeypatch):
    """The slopes of the smooth peak (from one adjoint solve per load case) agree with
    nudging each voxel's density and solving again."""
    monkeypatch.setattr(op, "SOLVE_TOL", 1e-13)
    model = box_model(8, 3, 3)
    held = model.nodes[:, 0] == 0
    tip = np.nonzero((model.nodes[:, 0] == 8) & (model.nodes[:, 2] == 3))[0]
    down, sideways = np.zeros(3 * model.n_nodes), np.zeros(3 * model.n_nodes)
    down[3 * tip + 2] = -20.0 / len(tip)
    sideways[3 * tip + 1] = 15.0 / len(tip)
    checked = np.ones(model.n_elements, dtype=bool)
    checked[:3] = False
    none = np.zeros(model.n_elements, dtype=bool)
    problem = op.Problem(model, held, [down, sideways], np.array([2.0, 3.0]), checked, none, none)
    up = np.array([0.3, 0.2, 0.93])
    strength = op.StrengthCheck(problem, PLA_BASIC, up / np.linalg.norm(up))

    rho = np.random.default_rng(2).uniform(0.4, 1.0, model.n_elements)
    ev = strength(rho)
    assert ev.peak == pytest.approx(max(ev.case_peaks))
    assert ev.peak <= ev.pnorm <= ev.peak * (2 * model.n_elements * 2) ** (1 / op.P_NORM)
    d = 1e-6
    for i in (0, 5, 20, 40, 71):
        plus, minus = rho.copy(), rho.copy()
        plus[i] += d
        minus[i] -= d
        numeric = (strength(plus).pnorm - strength(minus).pnorm) / (2 * d)
        assert ev.slope[i] == pytest.approx(numeric, rel=1e-4, abs=1e-6 * abs(ev.pnorm))


# ------------------------------------------------------------------ design rules and the final shape

def test_design_rules_keep_the_faces_that_matter(bracket):
    setup = make_setup(bracket)
    setup.zones.append(Zone("keep_in", [holes(bracket)["Hole Ø6.5 mm"]], thickness=4.0))
    model = voxelize(bracket.mesh.points, bracket.mesh.triangles, 1.0)
    keep_in, keep_out = op.design_rules(bracket, setup, model)
    centers = model.element_centers()
    assert not keep_out.any()
    assert 0.1 < keep_in.mean() < 0.7  # plenty left to optimize
    for label in ("Hole Ø5.5 mm #1", "Hole Ø5.5 mm #2", "Hole Ø6.5 mm"):
        hole = bracket.features[holes(bracket)[label]]
        rel = centers - hole.axis_point
        t = rel @ hole.axis_dir
        radial = np.linalg.norm(rel - t[:, None] * hole.axis_dir, axis=1)
        start, end = hole.axial_range
        around = (radial < 1.4 * hole.diameter) & (t > start) & (t < end)
        assert keep_in[around].all(), label
    bed = op.bed_faces(bracket, setup)
    assert bed and all(np.allclose(bracket.features[i].normal, [0, 0, -1]) for i in bed)
    assert keep_in[centers[:, 2] < bracket.bbox_min[2] + 1.0].all()


def test_bed_faces_follow_the_print_direction(bracket):
    lying = make_setup(bracket, print_up=(1.0, 0.0, 0.0))  # on the upright's outer face
    faces = op.bed_faces(bracket, lying)
    assert faces and all(np.allclose(bracket.features[i].normal, [-1, 0, 0]) for i in faces)


def test_the_final_shape_has_no_thin_struts_or_narrow_gaps_or_loose_bits():
    model = box_model(30, 11, 11, h=0.5)
    i, j, k = model.elements.T
    held = model.nodes[:, 0] == 0
    none = np.zeros(model.n_elements, dtype=bool)
    problem = op.Problem(model, held, [], np.zeros(0), ~none, none, none)
    rho = np.zeros(model.n_elements)
    rho[i < 4] = 1.0                                    # a block on the support
    rho[(j == 8) & (k == 8) & (i < 12)] = 1.0           # a strut one voxel (0.5 mm) thick
    bar = (j >= 1) & (j <= 3) & (k >= 1) & (k <= 3)
    rho[bar & (i < 12)] = 1.0                           # a bar 1.5 mm thick: thick enough
    rho[(i >= 12) & (i < 16)] = 1.0                     # a block at their ends
    rho[(i >= 17) & (i < 20)] = 1.0                     # another, half a millimetre away
    loose = (i == 28) & (j < 2) & (k < 2)
    rho[loose] = 0.9
    solid = op.final_shape(problem, rho)
    assert solid[(rho >= 0.5) & ~loose].all()
    middle = solid & (i == 8)
    assert middle[(j >= 6) & (k >= 6)].sum() * model.h ** 2 >= MIN_STRUT_AREA  # the strut got thicker
    assert middle[(j <= 5) & (k <= 5)].sum() == 9  # the bar didn't
    assert solid[i == 16].sum() >= 11 * 11 - 4  # the gap got filled out to the surface (bar the corners)
    assert not solid[loose].any()
    assert not solid[i == 22].any()


MIN_STRUT_AREA = 1.5 ** 2  # mm^2: as close to 1.6 mm square as 0.5 mm voxels get


def test_a_coarse_design_carries_over_to_finer_voxels(bracket):
    coarse = voxelize(bracket.mesh.points, bracket.mesh.triangles, 2.0)
    fine = voxelize(bracket.mesh.points, bracket.mesh.triangles, 1.0)
    assert np.allclose(op._transfer(coarse, np.full(coarse.n_elements, 0.7), fine), 0.7)
    x = coarse.element_centers()[:, 2] / bracket.size[2]  # rises with height
    moved = op._transfer(coarse, x, fine)
    assert np.corrcoef(moved, fine.element_centers()[:, 2])[0, 1] > 0.98


# ------------------------------------------------------------------ whole runs

def worst_use(result, part, setup):
    return max(c.peak_use for c in check(result.analysis, part, setup) if c.weakest is not None)


def test_lightest_that_holds(bracket):
    setup = make_setup(bracket)
    result = op.optimize(bracket, setup, stages=QUICK)
    assert result.goal == "lightest" and not result.stopped
    assert 0.3 < result.share < 0.95
    assert result.solid.sum() < result.model.n_elements
    keep_in, _ = op.design_rules(bracket, setup, result.model)
    assert result.solid[keep_in].all()
    assert len(np.unique(result.analysis.model.components())) == 1
    use = worst_use(result, bracket, setup)
    assert use <= 100.0 or result.notes
    assert result.signature == op.optimize_signature(setup)


def voxel_share(result):
    """Share of the plastic the optimized voxels keep, before smoothing."""
    fill = result.model.fill
    return float(fill @ result.solid) / float(fill.sum())


def test_strongest_for_a_weight(bracket):
    setup = make_setup(bracket, goal="strongest", keep_percent=50.0)
    result = op.optimize(bracket, setup, stages=QUICK)
    assert result.goal == "strongest" and result.keep_percent == 50.0
    # The voxels keep about the share asked for. On this quick run's coarse voxels, smoothing
    # can cut a thin link and drop a piece from the finished shape (a note says so).
    assert voxel_share(result) == pytest.approx(0.5, abs=0.1)
    heavier = op.optimize(bracket, make_setup(bracket, goal="strongest", keep_percent=80.0), stages=QUICK)
    assert heavier.share > result.share
    assert worst_use(heavier, bracket, setup) < worst_use(result, bracket, setup)


def test_the_signature_follows_the_goal(bracket):
    setup = make_setup(bracket)
    base = op.optimize_signature(setup)
    setup.keep_percent = 70.0
    assert op.optimize_signature(setup) == base  # only matters for "strongest"
    setup.goal = "strongest"
    strongest = op.optimize_signature(setup)
    assert strongest != base
    setup.keep_percent = 60.0
    assert op.optimize_signature(setup) != strongest
    setup.print_up = (0.0, 1.0, 0.0)
    assert op.optimize_signature(setup) != base


def test_stopping_keeps_the_shape_so_far(bracket):
    steps = []

    def progress(text, fraction):
        if text.startswith("Step"):
            steps.append(text)

    result = op.optimize(bracket, make_setup(bracket), progress=progress, should_stop=lambda: len(steps) >= 3,
                         stages=QUICK)
    assert result.stopped and result.steps == 3
    assert result.solid.any() and len(result.analysis.cases) == 2


def test_aborting_drops_it(bracket):
    with pytest.raises(Stopped):
        op.optimize(bracket, make_setup(bracket), should_abort=lambda: True, stages=QUICK)


def test_it_says_when_even_the_solid_part_is_too_weak(bracket):
    setup = make_setup(bracket)
    setup.cases[0].loads[0].amount = 300  # kg
    with pytest.raises(AnalysisError, match="too weak"):
        op.optimize(bracket, setup, stages=QUICK)


def test_it_says_when_the_weight_is_below_what_must_stay(bracket):
    with pytest.raises(AnalysisError, match="must stay solid"):
        op.optimize(bracket, make_setup(bracket, goal="strongest", keep_percent=3.0), stages=QUICK)


# ------------------------------------------------------------------ the finished shape, saved and restored

@pytest.fixture(scope="module")
def quick_result(bracket):
    setup = make_setup(bracket)
    return setup, op.optimize(bracket, setup, stages=QUICK)


def test_the_result_is_the_finished_shape(quick_result):
    _, result = quick_result
    shape = result.shape
    assert shape is not None and result.volume == shape.volume
    assert shape.carved.any() and not shape.carved.all()  # new surfaces where it was carved, CAD faces elsewhere
    assert result.volume == pytest.approx(result.model.fill[result.solid].sum() * result.model.h ** 3, rel=0.1)
    assert result.analysis.model.volume == pytest.approx(result.volume, rel=0.03)  # it checked the finished shape


def test_a_result_comes_back_the_same_from_its_record(bracket, quick_result):
    setup, result = quick_result
    record = json.loads(json.dumps(op.result_record(result)))  # as a project file keeps it
    again = op.restore_result(bracket, setup, record)
    assert np.array_equal(again.solid, result.solid) and np.array_equal(again.shape.points, result.shape.points)
    assert (again.goal, again.notes, again.steps, again.signature) == (result.goal, result.notes, result.steps,
                                                                       result.signature)
    assert [c.holds for c in check(again.analysis, bracket, setup)] == pytest.approx(
        [c.holds for c in check(result.analysis, bracket, setup)], rel=1e-6)


def test_a_record_that_no_longer_fits_is_turned_down(bracket, quick_result):
    setup, result = quick_result
    record = op.result_record(result)
    with pytest.raises(AnalysisError, match="different settings"):
        op.restore_result(bracket, make_setup(bracket, safety_factor=3.0), record)
    with pytest.raises(AnalysisError, match="doesn't fit"):
        op.restore_result(bracket, setup, dict(record, voxels=record["voxels"] + 1))
    with pytest.raises(AnalysisError, match="couldn't be read"):
        op.restore_result(bracket, setup, dict(record, solid="not base64!"))
