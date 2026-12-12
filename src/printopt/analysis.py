"""Stress analysis of a part with its setup. Units: mm, N, MPa.

1. The part becomes voxels (voxels.py).
2. Supports hold the voxel corners on their faces still. Each load is spread over the
   voxel corners at its faces.
3. Each load case is solved (fem.py). A face the part rests against holds it only where it
   presses, so those cases are solved a few times over until that settles (_solve_resting).
4. The stresses are checked against the plastic's strength along and across the layers,
   for the print direction (strength.py). This step is quick, so trying another print
   direction or safety factor doesn't need a new solve.

At Fine detail it's all done at Draft first too, so the check can tell whether the numbers
have settled (see UNSETTLED).

Printed with walls and infill instead of solid (infill.py), each voxel is as stiff as its
share of walls and solid layers and of the softer infill, so the walls carry more of the
load. The walls follow the layers, so then the print direction changes the solve too.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

from .fem import ElasticSolver, SolveError, Stopped
from .geometry import Feature, Part
from .infill import (
    OPTIONS,
    SOLID,
    InfillOption,
    PrintPlan,
    SolidSpots,
    custom_option,
    infill_option,
    plan_prints,
    same_option,
    spot_levels,
)
from .materials import PLA_BASIC, Material
from .project import LoadCase, Load, Setup, bolt_hold, load_direction, torque_axis
from .strength import INFILL, MODE_NAMES, failure_index, failure_indexes, index_bounds, pull_direction
from .voxels import VoxelModel, corner_weights, voxel_size_for, voxelize

__all__ = ["AnalysisError", "AnalysisResult", "CaseCheck", "CaseResult", "InfillChoice", "InfillComparison",
           "Reuse", "Stopped", "analyze_model", "check", "check_ready", "checked_voxels", "compare_infill",
           "compare_signature", "compared_options", "held_model", "held_points", "holds_in_directions",
           "load_forces", "print_pixel", "run_analysis", "solid_spots", "solve_signature", "voxel_model", "worst_of"]

DETAIL_VOXELS = {"draft": 60_000, "fine": 300_000}  # about this many voxels
# At Fine a load case that reads this share lower than at Draft hasn't settled: its weakest
# spot is too small for the voxels to follow (usually a sharp or tight corner), so the real
# number could be lower still. On the sample parts Fine reads at most 6% lower than Draft.
UNSETTLED = 0.1
DRAFT_SHARE = 0.15  # of the progress bar, for the Draft run that comes before Fine
# A bolt head or washer covers a ring around the hole out to this share of the hole's
# diameter (an M5 bolt's 5.5 mm hole gets a 10 mm washer).
WASHER = 0.9
# The model's supports are perfectly rigid, which makes the stress right at their edges
# climb without limit as the voxels get smaller. Voxels this close to a support (mm) are
# left out of the strength check, so draft and fine results agree.
SUPPORT_MARGIN = 1.0
# The strength check skips voxel corners with less plastic than this around them (in whole
# voxels): a surface that just clips a voxel leaves a sliver whose stress isn't reliable.
NODE_FILL = 0.5
TOLERANCE = 1e-6  # how exactly the equations are solved (relative leftover)
# Finding where a face the part rests against presses (_solve_resting): at most
# CONTACT_ROUNDS rounds, each solved to CONTACT_TOL (the last solve to TOLERANCE). Each
# round lets go of the corners the face pulls on (by more than CONTACT_SLACK of its
# hardest push) and holds again those that move into what the part rests against (by more
# than CONTACT_MOVE of the part's biggest movement: smaller ones come and go with the
# corners around them, and chasing them can go round in circles). It's settled once the
# face pulls with under CONTACT_PULL of what it pushes with in all: on the sample bracket,
# the strength check doesn't change after that.
CONTACT_ROUNDS = 12
CONTACT_TOL = 1e-2
CONTACT_SLACK = 1e-3
CONTACT_MOVE = 1e-2
CONTACT_PULL = 0.02


class AnalysisError(Exception):
    """Something stops the analysis; the message says what to fix."""


@dataclass
class CaseResult:
    name: str
    stress: np.ndarray        # (ne, 6) at the voxel centres, MPa, in fem.VOIGT order
    displacement: np.ndarray  # (nn, 3) mm
    steps: int                # solver steps it took
    touching: float | None = None  # share of the faces it rests against that it presses on (None: no such faces)
    # For each corner on the faces it rests against (as _split_held gives them): whether it was
    # held at the end. Another analysis of the same voxels starts from it (see Reuse).
    pressing: np.ndarray | None = field(default=None, repr=False)


@dataclass
class AnalysisResult:
    model: VoxelModel
    cases: list[CaseResult]
    held: np.ndarray          # (nn,) nodes held still by supports
    checked: np.ndarray       # (ne,) False for voxels next to a support (see SUPPORT_MARGIN)
    signature: str            # the setup it was made for, see solve_signature
    seconds: float
    notes: list[str] = field(default_factory=list)
    margin: float = SUPPORT_MARGIN  # voxels this close to a held corner weren't checked, mm
    draft: AnalysisResult | None = field(default=None, repr=False)  # at Fine: the same setup at Draft
    infill: str = SOLID       # how it's filled: a key of infill.OPTIONS, or your own (infill.custom_key)
    shell: np.ndarray | None = field(default=None, repr=False)  # (ne,) each voxel's share of walls and solid layers; None: solid
    spots: str = ""           # with walls and infill: how its spots print ("solid where loaded"), "" if none (infill.SolidSpots)
    areas: int = 0            # with walls and infill: how many infill areas of your own it has (infill.InfillArea)
    _labels: tuple | None = field(default=None, repr=False)
    _held_tree: cKDTree | None = field(default=None, repr=False)
    _outer: np.ndarray | None = field(default=None, repr=False)
    _known: tuple | None = field(default=None, repr=False)

    def values_at(self, nodal: np.ndarray, points, held: np.ndarray | None = None) -> np.ndarray:
        """Values given at the nodes (like CaseCheck.use) read off at points on the part's
        surface, for drawing.

        A point blends the corners of its voxel that are on the outside: the inner corners
        also average in voxels deeper inside, where bending stress is lower, and would hide
        the peak that the weakest spot reports. Points a support holds get NaN: `held` says
        which (see held_points), or else those within a voxel of a held corner. Points
        between those and the checked voxels take the nearest value on the outside, so the
        map has no holes (and no light rim around supports, which the inner corners gave)."""
        model = self.model
        points = np.atleast_2d(np.asarray(points, dtype=float))
        if self._outer is None:
            self._outer = model.boundary_nodes()
            self._held_tree = cKDTree(model.node_points()[self.held])
        index, local = model.locate(points)
        corners = model.connectivity[index]
        values = nodal[corners]
        pick = ~np.isnan(values) & self._outer[corners]
        weights = np.where(pick, corner_weights(local), 0.0)
        total = weights.sum(axis=1)
        out = np.full(len(points), np.nan)
        np.divide(np.einsum("mc,mc->m", weights, np.where(pick, values, 0.0)), total, out=out, where=total > 1e-9)

        if held is None:
            distance, _ = self._held_tree.query(points, distance_upper_bound=model.h)
            held = np.isfinite(distance)
        on_support = np.asarray(held, dtype=bool)
        out[on_support] = np.nan
        gaps = np.isnan(out) & ~on_support
        if gaps.any():
            known = ~np.isnan(nodal)
            if (known & self._outer).any():
                known &= self._outer
            key = hash(known.tobytes())  # the same for every load case of this result
            if self._known is None or self._known[0] != key:
                nodes = np.nonzero(known)[0]
                self._known = (key, nodes, cKDTree(model.node_points()[nodes]) if len(nodes) else None)
            _, nodes, tree = self._known
            if tree is not None:
                _, nearest = tree.query(points[gaps])
                out[gaps] = nodal[nodes[nearest]]
        return out

    def nearest_feature(self, part: Part, point) -> str:
        """Label of the part's feature closest to a point."""
        if self._labels is None:
            samples = surface_samples(part, range(len(part.features)), max(self.model.h, float(np.linalg.norm(part.size)) / 300))
            self._labels = (cKDTree(samples.points), samples.features)
        tree, features = self._labels
        _, i = tree.query(point)
        return part.features[int(features[i])].label


@dataclass
class CaseCheck:
    """How a load case does, for one print direction."""
    name: str
    required: float           # safety factor the case needs
    holds: float              # it breaks at this many times the load
    use: np.ndarray           # (nn,) percent of the allowed strength used; NaN where supports hold it
    weakest: np.ndarray | None  # (3,) the spot that's closest to breaking
    mode: str                 # how it would break there
    near: str                 # the feature closest to that spot
    max_move: float           # largest displacement, mm
    draft_holds: float | None = None  # at Fine: what it holds at Draft (see UNSETTLED)
    pull: np.ndarray | None = None  # (3,) which way the stress pulls hardest at the weakest spot (strength.pull_direction)
    pulls: bool = True              # False: it mostly pushes there, along `pull`

    @property
    def ok(self) -> bool:
        return self.holds >= self.required

    @property
    def unsettled(self) -> bool:
        """Whether it reads clearly lower at Fine than at Draft (see UNSETTLED)."""
        return (self.draft_holds is not None and bool(np.isfinite(self.draft_holds))
                and self.holds < (1.0 - UNSETTLED) * self.draft_holds)

    @property
    def peak_use(self) -> float:
        """Percent of the allowed strength used at the weakest spot."""
        return 100.0 * self.required / self.holds if self.holds > 0 else float("inf")


def solve_signature(setup: Setup) -> str:
    """Everything the stresses depend on. Results made for a different signature are out of
    date. Safety factors aren't in it: they only change the check. Nor is the print
    direction for a solid print; with walls and infill it is, since the walls follow the layers."""
    data = {
        "up": setup.up_axis,
        "detail": setup.detail,
        "supports": [[s.kind, sorted(s.features)] for s in setup.supports],
        "cases": [[[load.kind, sorted(load.features), load.amount, load.unit, load.direction,
                    load.lever_cm, load.reverse] for load in case.loads] for case in setup.cases],
    }
    option = infill_option(setup.infill)
    if not option.solid:
        data["infill"] = option.key
        data["print_up"] = [round(float(v), 6) for v in setup.print_up_vector()]
        if setup.spots() is not None:
            data["solid_spots"] = setup.spots().digest
        if setup.infill_areas():
            data["areas"] = _area_signature(setup)
    return json.dumps(data)


def _area_signature(setup: Setup) -> list:
    """What the analysis takes from your own infill areas (all of them, printed solid or not)."""
    return [[sorted(z.features), round(float(z.thickness), 4), z.walls, z.percent]
            for z in setup.zones if z.kind == "infill"]


def infill_areas(part: Part, setup: Setup) -> list:
    """The setup's infill areas as shapes (output.infill_areas), or AnalysisError if one can't be made."""
    if not setup.infill_areas():
        return []
    from .output import ShapeError, infill_areas  # here, so the analysis doesn't load the meshing code otherwise
    try:
        return infill_areas(part, setup)
    except ShapeError as exc:
        raise AnalysisError(str(exc)) from exc


def print_pixel(part: Part) -> float:
    """The size of the squares the layers are cut into to find the walls (infill.plan_prints):
    a quarter of a Fine voxel, whatever the detail, so Draft and Fine find the same walls."""
    return voxel_size_for(part.volume, DETAIL_VOXELS["fine"]) / 4.0


# ---------------------------------------------------------------- running it

def run_analysis(part: Part, setup: Setup, material: Material = PLA_BASIC,
                 progress=None, should_stop=None, draft: AnalysisResult | None = None) -> AnalysisResult:
    """Solve every load case. `progress(text, fraction)` reports how far it is;
    `should_stop()` returning True stops it with Stopped.

    At Fine it analyzes at Draft first, or takes `draft` if that's a Draft analysis of this
    setup, so check() can tell whether the numbers have settled (see UNSETTLED). Not with
    walls and infill: Draft's voxels are too big for the walls, so it says nothing about Fine's.

    With walls and infill (setup.infill), each voxel is as stiff as its share of walls and
    solid layers, for the print direction, and of the softer infill, as dense as the option's,
    the solid spots' or your own infill areas' (infill.plan_prints)."""
    start = time.perf_counter()
    report = progress or (lambda text, fraction: None)
    stop = should_stop or (lambda: False)

    check_ready(setup)
    option = infill_option(setup.infill)
    share = 0.0  # of the progress bar, for Draft first
    if setup.detail == "fine" and option.solid:
        coarse = replace(setup, detail="draft")
        if draft is None or draft.signature != solve_signature(coarse):
            share = DRAFT_SHARE
            draft = run_analysis(part, coarse, material, lambda text, f: report(f"Draft first: {text}", share * f),
                                 should_stop)
    else:
        draft = None

    def onward(text, fraction):  # the rest of the progress bar
        report(text, share + (1.0 - share) * fraction)

    h = voxel_size_for(part.volume, DETAIL_VOXELS.get(setup.detail, DETAIL_VOXELS["draft"]))
    onward(f"Making voxels ({h:g} mm)", 0.01)
    model, held, notes = voxel_model(part, setup, h)
    if stop():
        raise Stopped()
    plan = None
    if not option.solid:
        onward(f"Finding the walls and infill ({option.label})", 0.03)
        plan = plan_prints(part, setup.print_up_vector(), [option], print_pixel(part), model, material.density,
                           stop, spots=setup.spots(), areas=infill_areas(part, setup))[0]
    result = analyze_model(part, setup, model, held, notes, material, onward, should_stop, start,
                           shell=None if plan is None else plan.voxel_share,
                           stiffness=None if plan is None else plan.voxel_stiffness)
    result.draft = draft
    return result


def check_ready(setup: Setup) -> None:
    """Raise AnalysisError if the setup can't be analysed yet."""
    if not setup.supports:
        raise AnalysisError("Add a support first: a fixed face, a bolted hole or a face it rests against.")
    if not any(case.loads for case in setup.cases):
        raise AnalysisError("Add a load first.")


def voxel_model(part: Part, setup: Setup, h: float) -> tuple[VoxelModel, np.ndarray, list[str]]:
    """The part as voxels of size h, and the nodes its supports hold (see held_model)."""
    return held_model(part, setup, voxelize(part.mesh.points, part.mesh.triangles, h))


def held_model(part: Part, setup: Setup, model: VoxelModel) -> tuple[VoxelModel, np.ndarray, list[str]]:
    """The nodes the supports hold. Bits not connected to any support would float away, so
    they're left out of the model (with a note)."""
    notes: list[str] = []
    held = _held_nodes(part, setup, model)
    if not held.any():
        raise AnalysisError("The supports didn't land on the voxels. Try Fine detail.")
    pieces = model.components()
    keep = np.isin(pieces, np.unique(pieces[held[model.connectivity].any(axis=1)]))
    if not keep.all():
        share = 1.0 - model.fill[keep].sum() / model.fill.sum()
        notes.append(f"{_percent(share)} of the part isn't connected to any support, so it was left out.")
        model = model.subset(keep)
        held = _held_nodes(part, setup, model)
    return model, held, notes


def checked_voxels(model: VoxelModel, held: np.ndarray) -> tuple[np.ndarray, float]:
    """Which voxels the strength check counts (not those right next to a support, see
    SUPPORT_MARGIN), and how far from a held corner that starts, mm."""
    reach = max(SUPPORT_MARGIN, 0.87 * model.h)  # at least the voxels touching a held corner
    distance, _ = cKDTree(model.node_points()[held]).query(model.element_centers(), distance_upper_bound=reach)
    return ~np.isfinite(distance), reach


@dataclass
class Reuse:
    """What one analysis leaves for the next of the same voxels and supports with other
    stiffness (other walls and infill, solid spots), when analyze_model is given it: its
    solver, which then only gets new numbers instead of being built again, and the analysis
    itself, whose load cases the next starts from: where it pressed on the faces it rests
    against, and how it moved. That's most of the time saved, since finding where it presses
    takes several solves from scratch, and hardly any from a part that's only a bit stiffer
    or softer. It still has to settle the same way, so the numbers come out the same."""
    model: VoxelModel | None = None  # the voxels the solver is for
    solver: ElasticSolver | None = None
    last: AnalysisResult | None = None


def analyze_model(part: Part, setup: Setup, model: VoxelModel, held: np.ndarray, notes=(),
                  material: Material = PLA_BASIC, progress=None, should_stop=None,
                  start: float | None = None, shell: np.ndarray | None = None,
                  reuse: Reuse | None = None, stiffness: np.ndarray | None = None) -> AnalysisResult:
    """Solve every load case on these voxels (see run_analysis). Solid, unless given `shell`:
    each voxel's share of walls and solid layers when printed with setup.infill, and
    `stiffness`, each voxel's stiffness as a share of solid's (infill.PrintPlan.voxel_stiffness;
    without it, the rest is the option's infill). With `reuse`, it uses and leaves what it
    holds (see Reuse)."""
    start = time.perf_counter() if start is None else start
    report = progress or (lambda text, fraction: None)
    stop = should_stop or (lambda: False)
    notes = list(notes)
    checked, reach = checked_voxels(model, held)
    always, resting = _split_held(part, setup, model, held)
    option = infill_option(setup.infill) if shell is not None else OPTIONS[SOLID]
    if option.solid:
        scale = None
    elif stiffness is not None:
        scale = model.fill * stiffness
    else:
        scale = model.fill * (shell + (1.0 - shell) * option.infill_scale)

    report(f"Setting up the solver ({model.n_elements:,} voxels)", 0.05)
    reuse = reuse if reuse is not None else Reuse()
    try:
        if reuse.solver is not None and reuse.model is model:
            reuse.solver.update_scale(model.fill if scale is None else scale, held)
        else:
            reuse.model, reuse.solver = model, None
            reuse.solver = ElasticSolver(model, material.modulus, material.poisson, held, scale=scale,
                                         should_stop=stop)
    except SolveError as exc:
        raise AnalysisError(str(exc)) from exc
    solver = reuse.solver
    before = reuse.last.cases if reuse.last is not None and reuse.last.model is model else []

    results = []
    count = len(setup.cases)
    size = float(np.linalg.norm(part.size))
    for i, case in enumerate(setup.cases):
        if stop():
            raise Stopped()
        forces, lost = _case_forces(part, setup, model, case, always)
        if lost > 0.05:
            notes.append(f"In “{case.name}”, {_percent(lost)} of the load lands right on a support and does nothing.")
        base, span = 0.12 + 0.88 * i / count, 0.88 / count
        label = f"Solving “{case.name}”" + (f" ({i + 1} of {count})" if count > 1 else "")
        report(label, base)

        def progress_in_case(share, base=base, span=span, label=label):
            if stop():
                raise Stopped()
            report(label, base + span * share)

        touching = pressing = None
        try:
            if len(resting.nodes):
                like = next((c for c in before if c.name == case.name), None)
                u, steps, pressing, touching, _ = _solve_resting(solver, forces.ravel(), held, resting,
                                                                 progress_in_case, like)
            else:
                u, steps = solver.solve(forces.ravel(), tol=TOLERANCE,
                                        callback=_reporter(progress_in_case, 0.0, 1.0, TOLERANCE))
        except _LiftsOff as exc:
            raise AnalysisError(f"In “{case.name}” nothing holds the part against the load. Add a bolted hole or a "
                                "fixed face, or check which way the load goes.") from exc
        except SolveError as exc:
            raise AnalysisError(str(exc)) from exc
        displacement = u.reshape(-1, 3)
        if np.abs(displacement).max(initial=0.0) > 0.2 * size:
            raise AnalysisError(f"In “{case.name}” the part bends more than a fifth of its size. Either the "
                                "supports don't hold it still, or the load is far too big for it.")
        results.append(CaseResult(case.name, solver.stresses(u), displacement, steps, touching, pressing))
    report("Done", 1.0)
    signature = solve_signature(setup if not option.solid else replace(setup, infill=SOLID))
    reuse.last = AnalysisResult(model, results, held, checked, signature, time.perf_counter() - start,
                                notes=notes, margin=reach, infill=option.key, shell=None if option.solid else shell,
                                spots="" if option.solid or setup.spots() is None else setup.spots().label,
                                areas=0 if option.solid else len(setup.infill_areas()))
    return reuse.last


def _percent(share: float) -> str:
    return f"{share * 100:.0f}%" if share >= 0.01 else "Under 1%"


def _reporter(progress, low: float, high: float, tol: float):
    """A solver callback that moves `progress(share)` from low to high as the leftover
    drops toward tol."""
    def step(_k, residual):
        done = np.clip(np.log(max(residual, 1e-300)) / np.log(tol), 0.0, 1.0)
        progress(low + (high - low) * float(done))
    return step


class _LiftsOff(Exception):
    """The part lifts off what it rests against, and nothing else holds it still."""


def _solve_resting(solver: ElasticSolver, f: np.ndarray, held: np.ndarray, resting: Resting,
                   progress, like: CaseResult | None = None) -> tuple[np.ndarray, int, np.ndarray, float, bool]:
    """Solve one load case with the faces the part rests against holding it only where it
    presses on them. Where it presses it doesn't slide either: friction and the bolts' clamp
    usually see to that.

    It starts with those faces held all over, lets go of the corners they'd have to pull,
    and holds again any that would move into what the part rests against, until that
    settles (see CONTACT_PULL). Doubling the load doesn't change where it presses, so
    "holds N times the load" still works. Given `like`, the same case solved on the same
    voxels with other stiffness, it starts from where that pressed instead, and from its
    displacements; if that doesn't hold the part still, it starts over as usual. Returns the
    displacements, the solver steps, which resting corners are held in the end, the share
    of them it presses on, and whether it settled within CONTACT_ROUNDS."""
    if like is not None and like.pressing is not None and len(like.pressing) == len(resting.nodes):
        try:
            return _find_contact(solver, f, held, resting, progress, like.pressing, like.displacement.ravel())
        except (SolveError, _LiftsOff):
            pass
    return _find_contact(solver, f, held, resting, progress)


def _find_contact(solver: ElasticSolver, f: np.ndarray, held: np.ndarray, resting: Resting, progress,
                  touching: np.ndarray | None = None, u: np.ndarray | None = None):
    """_solve_resting from these corners held (all of them if None) and displacements."""
    nodes = resting.nodes
    warm = touching is not None
    touching = np.ones(len(nodes), dtype=bool) if touching is None else touching.copy()
    seen: set[bytes] = set()
    total, settled = 0, False
    for round_ in range(CONTACT_ROUNDS):
        fixed = held.copy()
        fixed[nodes[~touching]] = False
        low, high = 0.8 * (1.0 - 0.5 ** round_), 0.8 * (1.0 - 0.5 ** (round_ + 1))
        try:
            solver.update_fixed(fixed)
            if round_ == 0 and u is not None:
                u = solver.best_multiple(u, f)  # it was solved for a stiffer or softer part
            u, steps = solver.solve(f, tol=CONTACT_TOL, x0=u, callback=_reporter(progress, low, high, CONTACT_TOL))
        except SolveError as exc:
            if round_ == 0 and not warm:
                raise  # it isn't held even with the faces held all over
            raise _LiftsOff() from exc
        total += steps
        seen.add(touching.tobytes())
        pressing, pulling = _pressing(solver, u, f, resting, touching)
        if np.array_equal(pressing, touching) or (pulling <= CONTACT_PULL and not (pressing & ~touching).any()):
            settled = True
            break
        if pressing.tobytes() in seen or round_ == CONTACT_ROUNDS - 1:
            break  # going round in circles, or out of rounds: keep what was solved
        touching = pressing
    u, steps = solver.solve(f, tol=TOLERANCE, x0=u, callback=_reporter(progress, 0.8, 1.0, TOLERANCE))
    pushed = touching & (_pull(solver, u, f, resting) < 0)  # not those still held with a slight pull
    return u, total + steps, touching, float(pushed.mean()), settled


def _pull(solver: ElasticSolver, u: np.ndarray, f: np.ndarray, resting: Resting) -> np.ndarray:
    """How hard the face pulls each resting corner toward itself, N (negative: it pushes)."""
    return np.einsum("ij,ij->i", solver.reactions(u, f).reshape(-1, 3)[resting.nodes], resting.normals)


def _pressing(solver: ElasticSolver, u: np.ndarray, f: np.ndarray, resting: Resting,
              touching: np.ndarray) -> tuple[np.ndarray, float]:
    """Which resting corners press after a solve (the held ones the face pushes on rather
    than pulls, and the let-go ones that would move into what the part rests against), and
    how hard the face pulls in all, as a share of how hard it pushes."""
    pull = np.where(touching, _pull(solver, u, f, resting), 0.0)
    into = np.einsum("ij,ij->i", u.reshape(-1, 3)[resting.nodes], resting.normals)
    pulls = pull > CONTACT_SLACK * np.abs(pull).max(initial=0.0)
    moves_in = into > CONTACT_MOVE * np.abs(u).max(initial=0.0)
    pushing, pulling = -pull[pull < 0].sum(), pull[pull > 0].sum()
    share = pulling / pushing if pushing > 0 else (np.inf if pulling > 0 else 0.0)
    return np.where(touching, ~pulls, moves_in), float(share)


# ---------------------------------------------------------------- checking strength

def check(result: AnalysisResult, part: Part, setup: Setup, material: Material = PLA_BASIC) -> list[CaseCheck]:
    """How each load case does when printed with setup.print_up_vector() pointing up.

    The stress check uses voxel centres, averaged onto the corners so single stair-step
    voxels don't stand out. Each voxel counts as much as it's full, and corners with less
    than NODE_FILL of plastic around them are skipped: where a surface just clips a voxel,
    that sliver's stress isn't reliable. Voxels next to a support are left out (see
    SUPPORT_MARGIN).

    With walls and infill the check is the same: the stresses are a solid voxel's under the
    same stretch, and the infill is as much weaker as it's softer (infill.INFILL_EXPONENT), so
    it breaks at the same stretch as the walls. The weakest spot only says "infill breaking"
    where it's mostly infill.
    """
    up = setup.print_up_vector()
    model = result.model
    corners = model.connectivity.ravel()
    weight = np.where(result.checked, model.fill, 0.0)
    plastic = np.bincount(corners, weights=np.repeat(weight, 8), minlength=model.n_nodes)
    points = model.node_points()
    checks = []
    for i, case_result in enumerate(result.cases):
        case = setup.cases[i] if i < len(setup.cases) else LoadCase(case_result.name)
        required = setup.case_safety_factor(case)
        index, mode = failure_index(case_result.stress, up, material)
        total = np.bincount(corners, weights=np.repeat(weight * index, 8), minlength=model.n_nodes)
        nodal = np.full(model.n_nodes, np.nan)
        np.divide(total, plastic, out=nodal, where=plastic >= NODE_FILL)
        moves = float(np.linalg.norm(case_result.displacement, axis=1).max(initial=0.0))
        if not np.isfinite(nodal).any() or np.nanmax(nodal) <= 0:
            checks.append(CaseCheck(case.name, required, float("inf"), np.where(np.isfinite(nodal), 0.0, np.nan),
                                    None, "", "", moves))
            continue
        worst = int(np.nanargmax(nodal))
        around = np.nonzero((model.connectivity == worst).any(axis=1) & result.checked)[0]
        top = around[np.argmax(index[around] * model.fill[around])]
        how = INFILL if result.shell is not None and result.shell[top] < 0.5 else int(mode[top])
        pull, pulls = pull_direction(case_result.stress[top])
        checks.append(CaseCheck(
            name=case.name, required=required, holds=float(1.0 / nodal[worst]),
            use=100.0 * required * nodal, weakest=points[worst], mode=MODE_NAMES[how],
            near=result.nearest_feature(part, points[worst]), max_move=moves, pull=pull, pulls=pulls,
        ))
    if result.draft is not None:  # at Fine: how much the numbers moved since Draft
        for c, holds in zip(checks, holds_in_directions(result.draft, [up], material)[0]):
            c.draft_holds = float(holds)
    return checks


def holds_in_directions(result: AnalysisResult, ups, material: Material = PLA_BASIC,
                        should_stop=None, progress=None) -> np.ndarray:
    """How many times its load each case holds (CaseCheck.holds, as check() finds it) for
    many print directions at once: (k, cases) for directions `ups` (k, 3). Only the
    numbers, without the weakest spot or the color map, so a few hundred directions take
    seconds. `progress(fraction)` reports how far it is; `should_stop()` stops it.

    It only works out the failure index around the corners that could be the weakest in some
    direction (see strength.index_bounds): one is the weakest at most as far as its voxels
    could go any way, and some corner gets as far as its voxels' check along the layers in
    every direction. Usually that's a small part of the part, so it's many times quicker,
    and the numbers come out the same."""
    stop = should_stop or (lambda: False)
    report = progress or (lambda fraction: None)
    ups = np.atleast_2d(np.asarray(ups, dtype=float))
    model = result.model
    weight = np.where(result.checked, model.fill, 0.0)
    elements = np.repeat(np.arange(model.n_elements), 8)
    spread = sparse.csr_matrix((np.repeat(weight, 8), (model.connectivity.ravel(), elements)),
                               shape=(model.n_nodes, model.n_elements))
    plastic = np.asarray(spread.sum(axis=1)).ravel()
    counted = plastic >= NODE_FILL  # the corners check() looks at
    spread, plastic = spread[counted], plastic[counted]
    holds = np.full((len(ups), len(result.cases)), np.inf)
    if not counted.any():
        return holds
    narrowed = []  # for each case: the corners worth checking, and the voxels around them
    for case in result.cases:
        floor, ceiling = index_bounds(case.stress, material)
        lowest_peak = (spread @ floor / plastic).max()
        could = (spread @ ceiling / plastic) >= lowest_peak * (1.0 - 1e-9)  # a hair under: rounding
        if not could.any():  # (only if the stresses aren't numbers)
            could[:] = True
        rows = spread[could]
        needed = np.unique(rows.indices)
        narrowed.append((case.stress[needed], rows[:, needed], plastic[could]))
    chunks = [max(1, int(2e6 // max(len(stress), 1))) for stress, _rows, _plastic in narrowed]  # keeps memory low
    steps = sum(len(range(0, len(ups), chunk)) for chunk in chunks)
    done = 0
    for c, ((stress, rows, near), chunk) in enumerate(zip(narrowed, chunks)):
        for start in range(0, len(ups), chunk):
            if stop():
                raise Stopped()
            index = failure_indexes(stress, ups[start:start + chunk], material)
            peak = (rows @ index / near[:, None]).max(axis=0)
            with np.errstate(divide="ignore"):
                holds[start:start + chunk, c] = np.where(peak > 0, 1.0 / peak, np.inf)
            done += 1
            report(done / steps)
    return holds


def worst_of(checks: list[CaseCheck]) -> CaseCheck | None:
    """All load cases together: at each spot, the most any case uses of its allowed strength."""
    if not checks:
        return None
    governing = min(checks, key=lambda c: c.holds / c.required)
    use = checks[0].use.copy()
    for c in checks[1:]:
        use = np.fmax(use, c.use)
    return CaseCheck("All load cases", governing.required, governing.holds, use, governing.weakest,
                     governing.mode, governing.near, max(c.max_move for c in checks), governing.draft_holds,
                     governing.pull, governing.pulls)


# ---------------------------------------------------------------- comparing walls and infill

SPOTS_FROM = 0.75   # of compare_infill's progress bar: where looking for solid spots starts
SPOT_MARGIN = 2.5   # mm: a solid spot reaches this far past the voxels that are too weak (so it's 5 mm across or more)
SPOT_ROUNDS = 6     # most times the spots are made denser or bigger and the part analyzed again


@dataclass
class InfillChoice:
    """One way to fill the part, analyzed in the print direction (see compare_infill)."""
    option: InfillOption
    result: AnalysisResult
    plan: PrintPlan  # its weight: the choices go lightest first
    spots: SolidSpots | None = None  # denser where it's loaded most (see solid_spots)

    @property
    def label(self) -> str:
        return f"{self.option.label}, {self.spots.label}" if self.spots is not None else self.option.label


@dataclass
class InfillComparison:
    choices: list[InfillChoice]  # lightest first: infill.OPTIONS, your own and any solid spots
    signature: str               # the setup it was made for, see compare_signature
    note: str = ""               # how the searches for solid spots went, when they didn't add a choice
    # What each search for solid spots went by, by the option it was for (see spots_basis):
    # comparing again (with your own walls and infill added, say) reuses them if it's the same.
    spots_for: dict[str, str] = field(default_factory=dict)
    spot_notes: dict[str, str] = field(default_factory=dict)  # each search's note, by option

    def spots_start(self) -> int | None:
        """The infill (%) the searches for spots started at (Setup.spot_percent); None if there were none."""
        return next((json.loads(basis)["start"] for basis in self.spots_for.values()), None)


def compare_signature(setup: Setup) -> str:
    """Everything a comparison of walls and infill depends on, besides the part: the setup (at
    Fine), your own infill areas and the print direction. The safety factors only change the check."""
    return json.dumps({
        "solve": solve_signature(replace(setup, detail="fine", infill=SOLID)),
        "areas": _area_signature(setup),
        "print_up": [round(float(v), 6) for v in setup.print_up_vector()],
    })


def compared_options(setup: Setup) -> list[InfillOption]:
    """What Compare walls and infill compares: infill.OPTIONS, and your own if you've made one
    that prints differently from those."""
    options = list(OPTIONS.values())
    custom = custom_option(setup.custom_infill)
    if custom is not None and same_option(custom) is None:
        options.append(custom)
    return options


def compare_infill(part: Part, setup: Setup, known: dict[str, AnalysisResult] | None = None,
                   material: Material = PLA_BASIC, progress=None, should_stop=None,
                   previous: InfillComparison | None = None) -> InfillComparison:
    """Analyze the part at Fine with each of compared_options, printed in the setup's print
    direction (with your own infill areas), and work out each one's weight. If
    some option holds, then for each lighter one that doesn't, it also looks for solid spots
    that make it hold for less plastic than the lightest that holds (see solid_spots).
    Analyses in `known` (by their signature) are used instead of analyzing again, and so are
    the solid spots of a `previous` comparison of the same setup, if they'd be looked for the
    same way. `progress(text, fraction)` reports how far it is; `should_stop()` returning True
    stops it with Stopped."""
    report = progress or (lambda text, fraction: None)
    stop = should_stop or (lambda: False)
    known = known or {}
    check_ready(setup)
    signature = compare_signature(setup)
    fine = replace(setup, detail="fine", solid_spots=None)
    options = compared_options(setup)
    setups = {o.key: replace(fine, infill=o.key) for o in options}
    results = {key: known.get(solve_signature(s)) for key, s in setups.items()}
    done, end = 0.0, SPOTS_FROM  # of the progress bar: the options take it up to `end`, solid spots the rest
    if results[SOLID] is None:  # as Analyze at Fine makes it, Draft first and all
        draft = known.get(solve_signature(replace(setups[SOLID], detail="draft")))
        results[SOLID] = run_analysis(part, setups[SOLID], material,
                                      lambda text, f: report(f"Solid: {text}", 0.3 * end * f), should_stop, draft)
        done = 0.3 * end
    others = [o for o in options if results[o.key] is None]
    model = held = None
    notes: list[str] = []
    reuse = Reuse()
    if others:
        h = voxel_size_for(part.volume, DETAIL_VOXELS["fine"])
        solid = results[SOLID]
        if solid.model.h == h:  # its voxels, and the others start from it
            model, held, notes, reuse.last = solid.model, solid.held, _voxel_notes(solid, setup), solid
        else:
            report(f"Making voxels ({h:g} mm)", done)
            model, held, notes = voxel_model(part, fine, h)
    report("Finding the walls and infill", done + 0.02 * end)
    areas = infill_areas(part, replace(fine, infill="standard"))  # the same for every option with walls and infill
    plans = plan_prints(part, fine.print_up_vector(), options, print_pixel(part), model, material.density, stop,
                        areas=areas)
    done += 0.05 * end
    span = (end - done) / max(len(others), 1)
    for n, option in enumerate(others):
        base = done + n * span
        plan = plans[options.index(option)]
        results[option.key] = analyze_model(
            part, setups[option.key], model, held, notes, material,
            lambda text, f, base=base, label=option.label: report(f"{label}: {text}", base + span * f),
            should_stop, shell=plan.voxel_share, reuse=reuse, stiffness=plan.voxel_stiffness)
    choices = sorted((InfillChoice(o, results[o.key], plans[i]) for i, o in enumerate(options)),
                     key=lambda c: c.plan.grams)

    holding = [c for c in choices if all(k.ok for k in check(c.result, part, setups[c.option.key], material))]
    spots_for: dict[str, str] = {}
    spot_notes: dict[str, str] = {}
    if holding:
        rival = holding[0]
        weak = [c for c in choices if c.plan.grams < rival.plan.grams and c not in holding]
        for n, choice in enumerate(weak):
            key = choice.option.key
            spots_for[key] = spots_basis(setup, choice, rival)
            if previous is not None and previous.signature == signature and previous.spots_for.get(key) == spots_for[key]:
                spotted = next((c for c in previous.choices if c.spots is not None and c.option.key == key), None)
                note = previous.spot_notes.get(key, "")
            else:
                low, high = end + (1 - end) * n / len(weak), end + (1 - end) * (n + 1) / len(weak)
                spotted, note = solid_spots(
                    part, setups[key], choice.result, material, known, rival,
                    lambda text, f, low=low, high=high, label=choice.option.label:
                        report(f"Solid spots for {label}: {text}", low + (high - low) * f),
                    should_stop, reuse)
            if spotted is not None:
                choices = sorted([*choices, spotted], key=lambda c: c.plan.grams)
            elif note:
                spot_notes[key] = note
    report("Done", 1.0)
    return InfillComparison(choices, signature, " ".join(spot_notes.values()), spots_for, spot_notes)


def spots_basis(setup: Setup, choice: InfillChoice, rival: InfillChoice) -> str:
    """What looking for solid spots goes by, besides what compare_signature has: the option
    they're for, the rival they have to be lighter than, the infill spots start at, and how
    much each load case needs to hold (the safety factors)."""
    return json.dumps({"option": choice.option.key, "rival": rival.option.key, "start": setup.spot_percent,
                       "factors": [round(setup.case_safety_factor(case), 6) for case in setup.cases]})


# ---------------------------------------------------------------- solid spots

def solid_spots(part: Part, setup: Setup, first: AnalysisResult, material: Material = PLA_BASIC,
                known: dict[str, AnalysisResult] | None = None, rival: InfillChoice | None = None,
                progress=None, should_stop=None, reuse: Reuse | None = None) -> tuple[InfillChoice | None, str]:
    """Spots to print denser so the part holds printed with setup.infill, which it doesn't
    alone (`first` is its analysis at Fine, without spots). Returns that as a choice, and a
    note for the user when there's none.

    The voxels at the corners using more than their allowed strength (in any load case) get a
    blob reaching SPOT_MARGIN past them, at the lightest infill a spot may have (the setup's
    spot_percent, see infill.spot_levels), and the part is analyzed again with it. Denser infill stiffens the spot,
    so less of the load stretches it (the infill breaks at the same stretch as solid plastic,
    see check). That's repeated until it holds, for at most SPOT_ROUNDS rounds: voxels still
    too weak outside the spots get spots of their own, and a spot with voxels still too weak
    in it gets the next level of infill, or once it's solid, grows by SPOT_MARGIN. Your own
    infill areas win over spots, so voxels in them get none. It gives up once the spots make
    it as heavy as `rival`, a heavier option that holds without spots, or once there's
    nothing more to make denser or bigger. Each round starts from the one before (see Reuse);
    `reuse` can bring a solver for these voxels."""
    from .output import ShapeError, part_solid, spot_blobs  # here, so the analysis doesn't load the meshing code

    report = progress or (lambda text, fraction: None)
    stop = should_stop or (lambda: False)
    known = known or {}
    option = infill_option(setup.infill)
    levels = spot_levels(setup.spot_percent / 100.0, option.density)
    if not levels:
        return None, f"Solid spots can't help {option.label}: its infill is solid already."
    model, held = first.model, first.held
    notes = _voxel_notes(first, setup)
    reuse = reuse if reuse is not None else Reuse()
    up, pixel = setup.print_up_vector(), print_pixel(part)
    areas = infill_areas(part, setup)
    free = np.ones(model.n_elements, dtype=bool)  # not in your own areas, so a spot changes them
    if areas:
        free = plan_prints(part, up, [option], pixel, model, material.density, stop, areas=areas)[0].voxel_areas < 0.5
    try:
        shape = part_solid(part)
    except ShapeError as exc:
        return None, f"Solid spots can't be made for this part: {exc}"
    level = np.zeros(model.n_elements, dtype=np.int64)  # each voxel's spot: 0 for none, k for levels[k - 1]
    current, result, plan = replace(setup, solid_spots=None), first, None
    for round_ in range(SPOT_ROUNDS + 1):
        checks = check(result, part, current, material)
        if all(c.ok for c in checks):
            return (None, "") if plan is None else (InfillChoice(option, result, plan, current.solid_spots), "")
        if round_ == SPOT_ROUNDS:
            break
        if stop():
            raise Stopped()
        base, span = round_ / SPOT_ROUNDS, 1.0 / SPOT_ROUNDS
        report(f"Round {round_ + 1}: making the spots", base)
        over = np.zeros(model.n_nodes, dtype=bool)
        for c in checks:
            over |= np.nan_to_num(c.use, nan=0.0) > 100.0
        weak = over[model.connectivity].any(axis=1)
        if not (weak & free).any() and (weak & ~free).any():
            return None, (f"Solid spots can't make {option.label} hold: it's too weak inside your own infill area, "
                          "which they leave as it is. Give the area more walls or infill.")
        denser = _denser_spots(model, level, weak & free, len(levels), free)
        if np.array_equal(denser, level):
            break  # nothing more to make denser or bigger
        level = denser
        try:
            spots = SolidSpots.joined(spot_blobs(model, level == k, SPOT_MARGIN, shape, levels[k - 1])
                                      for k in range(1, len(levels) + 1) if (level == k).any())
        except ShapeError as exc:
            return None, f"Solid spots couldn't be made: {exc}"
        current = replace(setup, solid_spots=spots)
        plan = plan_prints(part, up, [option], pixel, model, material.density, stop, spots=spots, areas=areas)[0]
        if rival is not None and plan.grams >= rival.plan.grams:
            return None, (f"Solid spots don't pay off here: to make {option.label} hold, the spots would make it "
                          f"weigh more than {rival.label}.")
        reuse.last = result  # where this round starts from
        result = known.get(solve_signature(current)) or analyze_model(
            part, current, model, held, notes, material,
            lambda text, f, base=base: report(f"Round {round_ + 1}: {text}", base + span * f),
            should_stop, shell=plan.voxel_share, reuse=reuse, stiffness=plan.voxel_stiffness)
    worst = worst_of(checks)
    return None, (f"Even with solid spots, {option.label} doesn't hold: with the most it tried, it holds "
                  f"{worst.holds:.1f}×, and needs {worst.required:g}×.")


def _denser_spots(model: VoxelModel, level: np.ndarray, weak: np.ndarray, top: int, free: np.ndarray) -> np.ndarray:
    """The spots' levels for the next round of solid_spots (see there), from this round's
    `level` and the voxels still too `weak`. Spots are the voxels touching each other (at a
    face, an edge or a corner); spots only grow into `free` voxels."""
    level = level.copy()
    was = level > 0
    level[weak & ~was] = 1
    grid = np.zeros(model.shape, dtype=bool)
    grid[tuple(model.elements[level > 0].T)] = True
    labels, _ = ndimage.label(grid, structure=np.ones((3, 3, 3), dtype=bool))
    spot = labels[tuple(model.elements.T)]
    for label in np.unique(spot[weak & was]):
        members = spot == label
        highest = int(level[members].max())
        if highest < top:
            level[members] = highest + 1
        else:  # solid already: bigger
            level[_near(model, members, SPOT_MARGIN) & free & (level < top)] = top
    return level


def _voxel_notes(result: AnalysisResult, setup: Setup) -> list[str]:
    """The notes that came with an analysis' voxels, for analyzing them again: analyze_model
    adds those about each load case again."""
    cases = tuple(f"In “{case.name}”" for case in setup.cases)
    return [n for n in result.notes if not n.startswith(cases)]


def _near(model: VoxelModel, marked: np.ndarray, reach: float) -> np.ndarray:
    """The voxels within `reach` mm of the marked ones (voxel centre to centre)."""
    grid = np.zeros(model.shape, dtype=bool)
    grid[tuple(model.elements[marked].T)] = True
    distance = ndimage.distance_transform_edt(~grid, sampling=model.h)
    return distance[tuple(model.elements.T)] <= reach


# ---------------------------------------------------------------- supports

@dataclass
class Resting:
    """Voxel corners on the faces the part rests against: held only where it presses on them."""
    nodes: np.ndarray    # (k,) node indices
    normals: np.ndarray  # (k, 3) outward, pointing into what the part rests against

    @staticmethod
    def none() -> Resting:
        return Resting(np.zeros(0, dtype=np.int64), np.zeros((0, 3)))


def _held_nodes(part: Part, setup: Setup, model: VoxelModel) -> np.ndarray:
    """Nodes held still: surface corners on the support faces, and for bolted holes the
    rings under the bolt heads (see project.bolt_hold). Corners on faces the part rests
    against count too: the analysis lets go of them where they'd pull (_solve_resting),
    while the optimizer treats them as fixed."""
    held, resting = _support_nodes(part, setup, model)
    held[resting.nodes] = True
    return held


def _support_nodes(part: Part, setup: Setup, model: VoxelModel) -> tuple[np.ndarray, Resting]:
    """The nodes the supports always hold, and the corners on faces the part rests against
    that aren't held anyway."""
    h = model.h
    boundary = np.nonzero(model.boundary_nodes())[0]
    surface = model.node_points()[boundary]

    def on_faces(features) -> tuple[np.ndarray, np.ndarray]:
        """Surface corners within about a voxel of these faces (that's how close they are to
        the real face), and the outward normal there."""
        samples = surface_samples(part, features, h / 2)
        if not len(samples.points):
            return np.zeros(0, dtype=np.int64), np.zeros((0, 3))
        distance, nearest = cKDTree(samples.points).query(surface, distance_upper_bound=1.1 * h)
        near = np.isfinite(distance)
        return boundary[near], samples.normals[nearest[near]]

    held = np.zeros(model.n_nodes, dtype=bool)
    resting_faces: set[int] = set()
    for support in setup.supports:
        if support.kind == "rests":
            resting_faces.update(support.features)
        elif support.kind == "bolted":
            for index in support.features:
                hole = part.features[index]
                hold = bolt_hold(part, setup, hole) if hole.kind == "hole" and hole.axial_range else None
                if hold is None or hold.wall:
                    held[on_faces([index])[0]] = True
                for end in hold.heads if hold is not None else ():
                    held[boundary[_ring(hole, surface, h, end)]] = True
        else:
            held[on_faces(support.features)[0]] = True
    if not resting_faces:
        return held, Resting.none()
    nodes, normals = on_faces(sorted(resting_faces))
    loose = ~held[nodes]
    return held, Resting(nodes[loose], normals[loose])


def _split_held(part: Part, setup: Setup, model: VoxelModel, held: np.ndarray) -> tuple[np.ndarray, Resting]:
    """The held nodes (from _held_nodes) split into those always held and the corners on
    faces the part rests against."""
    if not any(s.kind == "rests" for s in setup.supports):
        return held, Resting.none()
    always, resting = _support_nodes(part, setup, model)
    keep = held[resting.nodes]
    return always & held, Resting(resting.nodes[keep], resting.normals[keep])


def held_points(part: Part, setup: Setup, points: np.ndarray, features: np.ndarray) -> np.ndarray:
    """Which points on the part's surface the supports hold, for drawing: the support faces
    and, for bolted holes, the exact rings under the bolt heads and washers (see
    project.bolt_hold). `features` gives each point's feature."""
    points = np.asarray(points, dtype=float)
    features = np.asarray(features)
    held = np.zeros(len(points), dtype=bool)
    tolerance = 1e-4 * float(np.linalg.norm(part.size))
    for support in setup.supports:
        if support.kind != "bolted":
            held |= np.isin(features, support.features)
            continue
        for index in support.features:
            hole = part.features[index]
            hold = bolt_hold(part, setup, hole) if hole.kind == "hole" and hole.axial_range else None
            if hold is None or hold.wall:
                held |= features == index
            if hold is not None and hold.heads:
                rel = points - hole.axis_point
                t = rel @ hole.axis_dir
                radial = np.linalg.norm(rel - t[:, None] * hole.axis_dir, axis=1)
                at_end = np.zeros(len(points), dtype=bool)
                for end in hold.heads:
                    at_end |= np.abs(t - end) <= tolerance
                held |= at_end & (radial <= WASHER * hole.diameter)
    return held


def _ring(hole: Feature, points: np.ndarray, h: float, end: float | None = None) -> np.ndarray:
    """Which points lie on the ring a bolt head or washer covers, at one end of the hole
    (`end`, a position along its axis) or at both."""
    rel = points - hole.axis_point
    t = rel @ hole.axis_dir
    radial = np.linalg.norm(rel - t[:, None] * hole.axis_dir, axis=1)
    at_end = np.zeros(len(points), dtype=bool)
    for e in (hole.axial_range if end is None else (end,)):
        at_end |= np.abs(t - e) <= 0.9 * h
    r = hole.diameter / 2
    return at_end & (radial >= r - 0.5 * h) & (radial <= WASHER * hole.diameter + 0.5 * h)


# ---------------------------------------------------------------- loads

def _case_forces(part, setup, model, case: LoadCase, held) -> tuple[np.ndarray, float]:
    forces = np.zeros((model.n_nodes, 3))
    for load in case.loads:
        forces += load_forces(part, setup, model, load)
    total = np.abs(forces).sum()
    lost = float(np.abs(forces[held]).sum() / total) if total > 0 else 0.0
    forces[held] = 0.0  # a support takes these directly
    return forces, lost


def load_forces(part: Part, setup: Setup, model: VoxelModel, load: Load) -> np.ndarray:
    """(nn, 3) forces on the voxel corners for one load, N."""
    h = model.h
    if not load.features:
        return np.zeros((model.n_nodes, 3))
    if load.kind == "force":
        s = surface_samples(part, load.features, h / 2)
        if not len(s.points):
            return np.zeros((model.n_nodes, 3))
        direction = load_direction(load, part, setup)
        if direction is None:  # into or out of each face, following its curve
            directions = -s.normals if load.direction == "into" else s.normals
        else:
            directions = np.broadcast_to(direction, s.normals.shape)
        return _spread(model, s.points, load.newtons * (s.areas / s.areas.sum())[:, None] * directions)
    feature = part.features[load.features[0]]
    if load.kind == "bolt":
        return _bolt_forces(part, setup, model, load, feature)
    if load.kind == "torque":
        return _torque_forces(part, model, load, feature)
    return np.zeros((model.n_nodes, 3))


def _bolt_forces(part, setup, model, load: Load, hole: Feature) -> np.ndarray:
    """A bolt pulling on a hole. Sideways, the bolt presses on the hole wall on the side it
    pulls toward (more in the middle of that side, tapering off). Along the hole, the bolt
    head presses on the ring around the hole at the end facing away from the pull."""
    h = model.h
    a = hole.axis_dir
    direction = load_direction(load, part, setup)
    total = load.newtons
    along = total * float(direction @ a)
    sideways = total * (direction - float(direction @ a) * a)
    forces = np.zeros((model.n_nodes, 3))
    s = surface_samples(part, [hole.index], h / 2)
    side = float(np.linalg.norm(sideways))
    if side > 1e-9 * total and len(s.points):
        rel = s.points - hole.axis_point
        radial = rel - (rel @ a)[:, None] * a
        outward = radial / np.maximum(np.linalg.norm(radial, axis=1), 1e-12)[:, None]
        cos = np.clip(outward @ (sideways / side), 0.0, None)
        k = side / max(float((cos * cos * s.areas).sum()), 1e-300)
        forces += _spread(model, s.points, (k * cos * s.areas)[:, None] * outward)
    if abs(along) > 1e-9 * total:
        end = hole.axial_range[0] if along > 0 else hole.axial_range[1]
        boundary = np.nonzero(model.boundary_nodes())[0]
        ring = boundary[_ring(hole, model.node_points()[boundary], h, end)]
        if len(ring):
            forces[ring] += along * a / len(ring)
        elif len(s.points):  # no ring to press on (a blind hole): the wall carries it
            forces += _spread(model, s.points, along * (s.areas / s.areas.sum())[:, None] * a)
    return forces


def _torque_forces(part, model, load: Load, feature: Feature) -> np.ndarray:
    """A twist. On a hole or pin: an even sideways push around the wall. On a flat face: a
    push that grows with distance from the middle, like the end of a twisted shaft."""
    axis = torque_axis(load, part)
    torque = load.newton_meters * 1000.0  # N·mm
    s = surface_samples(part, [feature.index], model.h / 2)
    if not len(s.points):
        return np.zeros((model.n_nodes, 3))
    round_ = feature.kind in ("hole", "pin")
    center = feature.axis_point if round_ else (s.points * s.areas[:, None]).sum(axis=0) / s.areas.sum()
    rel = s.points - center
    arm = rel - (rel @ axis)[:, None] * axis
    if round_:
        arm = arm / np.maximum(np.linalg.norm(arm, axis=1), 1e-12)[:, None]
    forces = _spread(model, s.points, np.cross(axis, arm) * s.areas[:, None])
    moment = float((np.cross(model.node_points() - center, forces) @ axis).sum())
    return forces * (torque / moment) if abs(moment) > 1e-12 else forces


def _spread(model: VoxelModel, points: np.ndarray, forces: np.ndarray) -> np.ndarray:
    """Point forces shared out over the corners of the voxel each point is in (or nearest)."""
    out = np.zeros((model.n_nodes, 3))
    if len(points) == 0:
        return out
    index, local = model.locate(points)
    weights = corner_weights(local)
    nodes = model.connectivity[index].ravel()
    for c in range(3):
        out[:, c] = np.bincount(nodes, weights=(weights * forces[:, c:c + 1]).ravel(), minlength=model.n_nodes)
    return out


# ---------------------------------------------------------------- points on faces

@dataclass
class SurfaceSamples:
    points: np.ndarray    # (m, 3)
    areas: np.ndarray     # (m,) area each point stands for, mm^2
    normals: np.ndarray   # (m, 3) outward
    features: np.ndarray  # (m,) feature of each point


def surface_samples(part: Part, features, spacing: float) -> SurfaceSamples:
    """Points spread evenly over the faces of some features, about `spacing` apart."""
    features = list(features)
    face_feature = {f: index for index in features for f in part.features[index].faces}
    mesh = part.mesh
    mask = np.isin(mesh.face_of_triangle, list(face_feature))
    tri = mesh.points[mesh.triangles[mask]]
    owner = np.array([face_feature[f] for f in mesh.face_of_triangle[mask]], dtype=np.int64)
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    cross = np.cross(e1, e2)
    double_area = np.linalg.norm(cross, axis=1)
    ok = double_area > 1e-12
    tri, e1, e2, cross, double_area, owner = tri[ok], e1[ok], e2[ok], cross[ok], double_area[ok], owner[ok]
    normals = cross / double_area[:, None] if len(tri) else np.zeros((0, 3))
    longest = np.max([np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1),
                      np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)], axis=0) if len(tri) else np.zeros(0)
    splits = np.clip(np.ceil(longest / spacing), 1, 200).astype(np.int64)
    points, areas, out_normals, out_features = [], [], [], []
    for n in np.unique(splits):
        sel = splits == n
        s, t = _subdivision(int(n))
        p = tri[sel, 0][:, None, :] + s[None, :, None] * e1[sel][:, None, :] + t[None, :, None] * e2[sel][:, None, :]
        points.append(p.reshape(-1, 3))
        areas.append(np.repeat(double_area[sel] / 2.0 / n ** 2, n ** 2))
        out_normals.append(np.repeat(normals[sel], n ** 2, axis=0))
        out_features.append(np.repeat(owner[sel], n ** 2))
    if not points:
        return SurfaceSamples(np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)), np.zeros(0, dtype=np.int64))
    return SurfaceSamples(np.vstack(points), np.concatenate(areas), np.vstack(out_normals), np.concatenate(out_features))


@lru_cache(maxsize=64)
def _subdivision(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Centres of the n x n small triangles a triangle splits into, as (s, t) with
    point = A + s (B - A) + t (C - A)."""
    s, t = [], []
    for i in range(n):
        for j in range(n - i):
            s.append((i + 1 / 3) / n)
            t.append((j + 1 / 3) / n)
            if i + j <= n - 2:
                s.append((i + 2 / 3) / n)
                t.append((j + 2 / 3) / n)
    s, t = np.array(s), np.array(t)
    s.flags.writeable = t.flags.writeable = False
    return s, t
