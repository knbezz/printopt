"""Topology optimization: carve away the plastic a part doesn't need, minding the layer lines.
Units: mm, N, MPa.

How it works:
1. Every voxel of the part gets a density from 0 (empty) to 1 (solid). Keep-in voxels stay
   solid (see design_rules). The optimizer only carves: it never adds plastic.
2. Densities are averaged over about a strut's width (the filter) and pushed toward 0 or 1
   (the projection, sharper as the run goes on), so the shape comes out crisp and printable.
3. A voxel's stiffness grows with density cubed ("SIMP"), so half-dense plastic is a bad
   deal and the optimizer ends up choosing solid or empty.
4. Each step solves every load case and checks the strength the same way as the analysis:
   along the layers, and across them (pulled apart or sliding). The peak over all voxels and
   load cases is approximated smoothly (a P-norm) so it has slopes, and rescaled each step to
   match the true peak.
5. One extra solve per load case (the adjoint) gives the slopes for all voxels at once, and
   MMA takes the step: the lowest peak for a budget of plastic.
6. Strongest for a weight: the budget is the chosen share of the plastic. Lightest that
   holds: the budget shrinks while the weakest spot uses less than 100% of the allowed
   strength and grows while it uses more, until it settles at 100%.
7. It runs on coarse voxels first, then finer ones, starting from the coarse result.
8. At the end every voxel becomes solid or empty, struts thinner than MIN_STRUT get thickened
   and gaps under MIN_GAP get filled. Then the shape is made smooth and trimmed by the part
   (see output.py), and that finished shape, the one that gets printed, is made into voxels
   again for the analysis's full strength check.
"""

from __future__ import annotations

import base64
import json
import time
import zlib
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import fft, ndimage
from scipy.spatial import cKDTree

from .analysis import (
    AnalysisError, AnalysisResult, Stopped, _case_forces, analyze_model, check, check_ready, checked_voxels,
    held_model, solve_signature, surface_samples, voxel_model,
)
from .fem import ElasticSolver, SolveError
from .geometry import Feature, Part
from .infill import SOLID
from .materials import PLA_BASIC, Material
from .mma import MMA
from .output import FinishedShape, ShapeError, finished_shape, part_solid, thin_spots
from .project import DEFAULT_KEEP_IN_MM, GOALS, Setup
from .strength import failure_measures
from .voxels import VoxelModel, voxel_size_for, voxelize

__all__ = ["GOALS", "OptimizationResult", "Problem", "build_problem", "design_rules", "finish", "optimize",
           "optimize_signature", "result_record", "restore_result"]

MIN_STRUT = 1.6     # mm: 4 lines of a 0.4 mm nozzle
MIN_GAP = 1.0       # mm: closer than this, neighbouring struts fuse when printed
PENALTY = 3.0       # stiffness grows with density^3
STRESS_POWER = 0.5  # stress counts as density^0.5 times the solid stress, so empty voxels don't
EMPTY = 1e-6        # stiffness left in an empty voxel, so the equations stay solvable
P_NORM = 10.0       # how closely the smooth peak follows the true one
SOLVE_TOL = 1e-4    # each step's solves needn't be exact: the next step corrects them
REPAIRS = 2         # extra rounds when "lightest" comes out too weak at the final check
THIN_SLACK = 0.9    # the finished shape gets a warning for struts and gaps under this share of the sizes above
BUDGET_STEP = 0.05  # lightest: the plastic budget changes by at most this share a step
# Per stage: about this many voxels, the projection's sharpness steps, and most optimizer steps.
STAGES = {
    "draft": [(8_000, (1.0, 2.0, 4.0), 60), (60_000, (4.0, 8.0, 16.0), 30)],
    "fine": [(8_000, (1.0, 2.0, 4.0), 60), (60_000, (4.0, 8.0), 20), (300_000, (8.0, 16.0), 20)],
}


# ---------------------------------------------------------------- the problem at one voxel size

@dataclass
class Problem:
    model: VoxelModel
    held: np.ndarray            # (nn,) nodes the supports hold
    forces: list[np.ndarray]    # (3 nn,) for each load case
    required: np.ndarray        # (cases,) safety factor each load case needs
    checked: np.ndarray         # (ne,) voxels the strength check counts (not right at a support)
    keep_in: np.ndarray         # (ne,) must stay solid
    keep_out: np.ndarray        # (ne,) must stay empty

    @property
    def active(self) -> np.ndarray:
        """Voxels the optimizer may change."""
        return ~(self.keep_in | self.keep_out)


def build_problem(part: Part, setup: Setup, h: float) -> tuple[Problem, list[str]]:
    """Everything the optimizer needs at voxel size h, and notes for the user."""
    model, held, notes = voxel_model(part, setup, h)
    forces = [_case_forces(part, setup, model, case, held)[0].ravel() for case in setup.cases]
    checked, _ = checked_voxels(model, held)
    keep_in, keep_out = design_rules(part, setup, model)
    required = np.array([setup.case_safety_factor(c) for c in setup.cases], dtype=float)
    return Problem(model, held, forces, required, checked, keep_in, keep_out), notes


def design_rules(part: Part, setup: Setup, model: VoxelModel) -> tuple[np.ndarray, np.ndarray]:
    """Which voxels must stay solid (keep-in) and which must stay empty (keep-out).

    Kept solid: a skin (2 mm) under every loaded or supported face, a ring as wide as the
    bolt around bolt holes, smooth faces and manual keep-in faces (their own thickness), and
    the face on the print bed, so the part still sits flat.

    Nothing is kept empty yet: the optimizer only carves, so the space above the bolts stays
    as open as the part was. Keep-out matters once room-to-grow blocks can be added."""
    centers = model.element_centers()
    h = model.h
    keep = np.zeros(model.n_elements, dtype=bool)

    def skin(features, thickness: float) -> None:
        features = sorted(set(features))
        if not features or thickness <= 0:
            return
        samples = surface_samples(part, features, h / 2)
        if len(samples.points):
            distance, _ = cKDTree(samples.points).query(centers, distance_upper_bound=thickness)
            keep[np.isfinite(distance)] = True

    used = {f for s in setup.supports for f in s.features}
    used |= {f for case in setup.cases for load in case.loads for f in load.features}
    skin(used, DEFAULT_KEEP_IN_MM)
    for zone in setup.zones:
        if zone.kind != "infill":  # an infill area only changes how it's printed
            skin(zone.features, zone.thickness if zone.kind == "keep_in" else DEFAULT_KEEP_IN_MM)
    for hole in _bolt_holes(part, setup):
        rel = centers - hole.axis_point
        t = rel @ hole.axis_dir
        radial = np.linalg.norm(rel - t[:, None] * hole.axis_dir, axis=1)
        start, end = hole.axial_range
        keep |= (t >= start - h / 2) & (t <= end + h / 2) & (radial <= 1.5 * hole.diameter)
    skin(bed_faces(part, setup), DEFAULT_KEEP_IN_MM)
    return keep, np.zeros(model.n_elements, dtype=bool)


def _bolt_holes(part: Part, setup: Setup) -> list[Feature]:
    ids = {f for s in setup.supports if s.kind == "bolted" for f in s.features}
    ids |= {load.features[0] for case in setup.cases for load in case.loads if load.kind == "bolt" and load.features}
    holes = [part.features[i] for i in sorted(ids)]
    return [f for f in holes if f.kind == "hole" and f.axial_range is not None and f.diameter]


def bed_faces(part: Part, setup: Setup) -> list[int]:
    """Flat faces that lie on the print bed for the setup's print direction."""
    up = setup.print_up_vector()
    lowest = float((part.mesh.points @ up).min())
    tolerance = 1e-3 * float(np.linalg.norm(part.size)) + 1e-6
    return [f.index for f in part.features
            if f.kind == "flat" and f.normal is not None and float(f.normal @ up) < -0.999
            and abs(float(f.center @ up) - lowest) <= tolerance]


# ---------------------------------------------------------------- filter and projection

class DensityFilter:
    """Each voxel's density becomes a weighted average of the voxels within `radius` (mm),
    the weights falling off linearly with distance. That stops checkerboard patterns and
    features much thinner than the radius, whatever the voxel size. Done with FFTs on the
    full grid, so a big radius costs no more than a small one."""

    def __init__(self, model: VoxelModel, radius: float):
        r = max(radius / model.h, 1.0)
        n = int(np.floor(r))
        offsets = np.arange(-n, n + 1)
        dx, dy, dz = np.meshgrid(offsets, offsets, offsets, indexing="ij")
        kernel = np.maximum(r - np.sqrt(dx ** 2 + dy ** 2 + dz ** 2), 0.0)
        self._index = tuple(model.elements.T)
        self._shifted = tuple(model.elements.T + n)
        self._shape = tuple(fft.next_fast_len(int(s) + 2 * n, real=True) for s in model.shape)
        padded = np.zeros(self._shape)
        padded[: 2 * n + 1, : 2 * n + 1, : 2 * n + 1] = kernel
        self._kernel = fft.rfftn(padded, workers=-1)
        self._weight = self._convolve(np.ones(model.n_elements))

    def _convolve(self, values: np.ndarray) -> np.ndarray:
        dense = np.zeros(self._shape)
        dense[self._index] = values
        out = fft.irfftn(fft.rfftn(dense, workers=-1) * self._kernel, self._shape, workers=-1)
        return out[self._shifted]

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self._convolve(x) / self._weight

    def backward(self, slope: np.ndarray) -> np.ndarray:
        """Slopes with respect to the filtered values, turned into slopes for the inputs."""
        return self._convolve(slope / self._weight)


def project(x: np.ndarray, beta: float, eta: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Push values toward 0 or 1 around eta (a smooth step, steeper with beta), and its slope."""
    a, b = np.tanh(beta * eta), np.tanh(beta * (1.0 - eta))
    t = np.tanh(beta * (x - eta))
    return (a + t) / (a + b), beta * (1.0 - t * t) / (a + b)


# ---------------------------------------------------------------- strength and its slopes

@dataclass
class Evaluation:
    peak: float              # highest share of the allowed strength used (1 = 100%)
    pnorm: float             # smooth stand-in for the peak
    slope: np.ndarray        # (ne,) how pnorm changes with each voxel's density
    case_peaks: list[float]


class StrengthCheck:
    """Solves the load cases for a set of densities and measures how close the part comes
    to breaking, with the slopes."""

    def __init__(self, problem: Problem, material: Material, up, should_stop=None):
        self.problem, self.material = problem, material
        self.up = np.asarray(up, dtype=float)
        self.stop = should_stop or (lambda: False)
        try:
            self.solver = ElasticSolver(problem.model, material.modulus, material.poisson, problem.held,
                                        should_stop=self.stop)
        except SolveError as exc:
            raise AnalysisError(str(exc)) from exc
        self.dofs = self.solver.fine.dofs
        self._u: list = [None] * len(problem.forces)
        self._adjoint: list = [None] * len(problem.forces)

    def _solve(self, f: np.ndarray, start) -> np.ndarray:
        def step(_k, _residual):
            if self.stop():
                raise Stopped()
        try:
            u, _ = self.solver.solve(f, tol=SOLVE_TOL, x0=start, callback=step)
        except SolveError as exc:
            raise AnalysisError(str(exc)) from exc
        return u

    def __call__(self, rho: np.ndarray) -> Evaluation:
        p = self.problem
        fill = p.model.fill
        safe = np.maximum(rho, 1e-9)
        self.solver.update_scale(fill * (EMPTY + (1.0 - EMPTY) * rho ** PENALTY))
        relax = np.where(p.checked, safe ** STRESS_POWER, 0.0)
        S, K0 = self.solver.stress_matrix, self.solver.element_matrix
        cases = []
        for c, f in enumerate(p.forces):
            u = self._solve(f, self._u[c])
            self._u[c] = u
            along, layers, d_along, d_layers = failure_measures(u[self.dofs] @ S.T, self.up, self.material)
            k = p.required[c] * relax
            cases.append((u, k * along, k * layers, d_along, d_layers, k))
        peaks = [max(float(a.max(initial=0.0)), float(b.max(initial=0.0))) for _, a, b, *_ in cases]
        peak = max(peaks, default=0.0)
        slope = np.zeros(p.model.n_elements)
        if peak <= 0.0:
            return Evaluation(0.0, 0.0, slope, peaks)
        total = sum(float(np.sum((a / peak) ** P_NORM) + np.sum((b / peak) ** P_NORM)) for _, a, b, *_ in cases)
        pnorm = peak * total ** (1.0 / P_NORM)
        stiffening = fill * (1.0 - EMPTY) * PENALTY * safe ** (PENALTY - 1.0)
        for c, (u, a, b, d_along, d_layers, k) in enumerate(cases):
            wa, wb = (a / pnorm) ** (P_NORM - 1.0), (b / pnorm) ** (P_NORM - 1.0)
            # Directly: a voxel's measured stress grows with density^STRESS_POWER.
            slope += STRESS_POWER * (wa * a + wb * b) / safe
            # Through the displacements: one adjoint solve, K lam = d pnorm / d u.
            r = k[:, None] * (wa[:, None] * d_along + wb[:, None] * d_layers)
            rhs = np.bincount(self.dofs.ravel(), weights=(r @ S).ravel(), minlength=len(u))
            lam = self._solve(rhs, self._adjoint[c])
            self._adjoint[c] = lam
            slope -= stiffening * np.einsum("ij,ij->i", lam[self.dofs], u[self.dofs] @ K0)
        return Evaluation(peak, pnorm, slope, peaks)


# ---------------------------------------------------------------- running it

@dataclass
class OptimizationResult:
    goal: str
    keep_percent: float | None  # strongest for a weight: the share asked for, %
    model: VoxelModel           # every voxel of the part, at the last stage's size
    density: np.ndarray         # (ne,) final densities
    solid: np.ndarray           # (ne,) the final shape, as voxels
    analysis: AnalysisResult    # the final strength check, on the finished shape
    volume: float               # of the finished shape, mm^3
    original_volume: float      # of the part, mm^3
    signature: str              # the setup it was made for, see optimize_signature
    seconds: float
    steps: int
    stopped: bool = False       # stopped early: the shape so far
    notes: list[str] = field(default_factory=list)
    shape: FinishedShape | None = None  # smooth and trimmed by the part: what gets printed
    surface: object = None      # for drawing (pv.PolyData); the app fills it in
    surface_held: np.ndarray | None = None  # which of its points the supports hold, for drawing
    surface_blur: object = None  # evens out the colors on it (see overlays.surface_blur)

    @property
    def share(self) -> float:
        """Share of the part's plastic the shape keeps."""
        return self.volume / self.original_volume if self.original_volume > 0 else 0.0


def optimize_signature(setup: Setup) -> str:
    """Everything an optimized shape depends on. Results made for a different signature are
    out of date. The walls and infill aren't: the optimizer designs a solid shape."""
    return json.dumps({
        "solve": solve_signature(replace(setup, infill=SOLID)),
        "up": [round(float(v), 6) for v in setup.print_up_vector()],
        "factors": [setup.case_safety_factor(c) for c in setup.cases],
        "goal": setup.goal,
        "keep": setup.keep_percent if setup.goal == "strongest" else None,
    })


class _Run:
    """What carries over from stage to stage."""

    def __init__(self, setup: Setup, material: Material, report, preview, should_stop, should_abort, total_steps):
        self.goal = setup.goal if setup.goal in GOALS else "lightest"
        self.target = setup.keep_percent / 100.0
        self.material, self.up = material, setup.print_up_vector()
        self.report, self.preview = report, preview
        self.should_stop, self.should_abort = should_stop, should_abort
        self.total = max(total_steps, 1)
        self.limit = 1.0        # lightest: the peak to aim for (lowered by repairs)
        self.budget = None      # lightest: the share of plastic it may use for now
        self.kappa = None       # true peak / P-norm, kept up to date
        self.done = 0
        self.stopped = False
        self.first_peak = None  # peak of the starting design

    def stage(self, problem: Problem, x: np.ndarray, betas, max_steps: int, radius: float, move: float = 0.2):
        """Optimize at one voxel size from design x, taking steps of at most `move`.
        Returns the design, its filtered values (smooth, for carrying over to finer voxels)
        and its densities."""
        model = problem.model
        active = problem.active
        x = x.copy()
        x[problem.keep_in], x[problem.keep_out] = 1.0, 0.0
        filt = DensityFilter(model, radius)
        check_strength = StrengthCheck(problem, self.material, self.up,
                                       lambda: self.should_stop() or self.should_abort())
        mma = MMA(int(active.sum()), move=move)
        fill = model.fill
        total = float(fill.sum())
        floor = float(fill @ problem.keep_in) / total + 0.01  # what has to stay, and a little
        steps_per_beta = max(1, max_steps // len(betas))

        def densities(beta):
            filtered = filt.forward(x)
            rho, slope = project(filtered, beta)
            rho[problem.keep_in], rho[problem.keep_out] = 1.0, 0.0
            slope[~active] = 0.0
            return filtered, rho, slope

        for beta in betas:
            history = []
            for k in range(steps_per_beta):
                if self.should_abort():
                    raise Stopped()
                filtered, rho, slope = densities(beta)
                if self.should_stop():
                    self.stopped = True
                    return x, filtered, rho
                try:
                    ev = check_strength(rho)
                except Stopped:
                    if self.should_abort():
                        raise
                    self.stopped = True
                    return x, filtered, rho
                if self.first_peak is None:
                    self.first_peak = ev.peak
                    if self.goal == "lightest" and ev.peak > 1.1:
                        raise AnalysisError(
                            f"Even the solid part is too weak printed this way: its weakest spot uses about "
                            f"{ev.peak * 100:.0f}% of the allowed strength. Try another print direction on the "
                            f"Print tab, or a lower safety factor.")
                volume = float(fill @ rho) / total
                self.done += 1
                self.report(f"Step {self.done}: {volume * 100:.0f}% of the plastic, "
                            f"weakest spot {ev.peak * 100:.0f}% used", 0.9 * min(self.done / self.total, 1.0))
                self.preview(model, rho)
                if ev.pnorm <= 0.0 or not active.any():
                    return x, filtered, rho
                ratio = ev.peak / ev.pnorm
                self.kappa = ratio if self.kappa is None else 0.5 * self.kappa + 0.5 * ratio
                peak, d_peak = self.kappa * ev.pnorm, self.kappa * ev.slope

                def chain(d):  # slopes with respect to the densities -> to the design variables
                    return filt.backward(d * slope)[active]

                # Both goals make the weakest spot as strong as it can be with a budget of
                # plastic. For "lightest" the budget moves: down while the part is stronger than
                # it needs to be, up while it's too weak, a few percent a step at most. (Asking
                # for the least plastic under a strength limit directly is less steady: stress
                # is so local that the steps cut too much elsewhere and the part breaks down.)
                if self.goal == "lightest":
                    budget = volume if self.budget is None else self.budget
                    budget *= float(np.clip((ev.peak / self.limit) ** 0.5, 1.0 - BUDGET_STEP, 1.0 + BUDGET_STEP))
                    self.budget = target = float(np.clip(budget, floor, 1.0))
                else:
                    target = self.target
                d_volume = fill / total
                f0, df0 = 10.0 * peak, 10.0 * chain(d_peak)
                g, dg = 10.0 * (volume / target - 1.0), 10.0 * chain(d_volume) / target
                new = mma.step(x[active], f0, df0, g, dg)
                change = float(np.abs(new - x[active]).max(initial=0.0))
                x[active] = new
                # Settled: the design hardly moves, or the budget (lightest) or the peak
                # (strongest) has stopped changing while the limit holds. Then on to a sharper
                # projection.
                history.append(target if self.goal == "lightest" else peak)
                settled = len(history) >= 4 and abs(history[-1] - history[-4]) <= 0.003 * abs(history[-1])
                if self.goal == "lightest":
                    holds = abs(ev.peak / self.limit - 1.0) <= 0.05
                else:
                    holds = g <= 0.2
                if k >= 4 and (change < 0.01 or (settled and holds)):
                    break
        filtered, rho, _ = densities(betas[-1])
        return x, filtered, rho


def _transfer(src: VoxelModel, values: np.ndarray, dst: VoxelModel) -> np.ndarray:
    """Values on one voxel grid, read off at another's voxel centres (same origin)."""
    dense = np.zeros(src.shape)
    dense[tuple(src.elements.T)] = values
    inside = src.mask()
    if not inside.all():  # outside the part: copy the nearest inside value, so edges don't fade
        _, nearest = ndimage.distance_transform_edt(~inside, return_indices=True)
        dense = dense[tuple(nearest)]
    coords = ((dst.element_centers() - src.origin) / src.h - 0.5).T
    return np.clip(ndimage.map_coordinates(dense, coords, order=1, mode="nearest"), 0.0, 1.0)


def _ball(radius: float) -> np.ndarray:
    """The voxels within `radius` voxels of the middle one."""
    n = int(np.floor(radius))
    r = np.arange(-n, n + 1)
    x, y, z = np.meshgrid(r, r, r, indexing="ij")
    return x ** 2 + y ** 2 + z ** 2 <= radius ** 2


def final_shape(problem: Problem, rho: np.ndarray) -> np.ndarray:
    """Solid or empty for every voxel: densities from 0.5 up are solid. Then, inside the
    part only: struts thinner than MIN_STRUT get thickened, gaps narrower than MIN_GAP get
    filled, and bits that no support holds are dropped. Voxels bigger than about half these
    sizes can't show them, so then there's nothing to do."""
    model = problem.model
    h = model.h
    solid = ((rho >= 0.5) | problem.keep_in) & ~problem.keep_out
    strut = int(round((MIN_STRUT / h - 1) / 2))           # grow thin struts by this many voxels a side
    gap = int(np.ceil((np.ceil(MIN_GAP / h - 1e-9) - 1) / 2))  # gaps up to twice this many voxels get filled
    pad = strut + gap + 2
    dense = np.zeros(np.array(model.shape) + 2 * pad, dtype=bool)
    index = tuple(model.elements.T + pad)
    dense[index] = solid
    domain = np.zeros_like(dense)
    domain[index] = True
    if strut:
        # What an opening (shrink, then grow back) takes away is thinner than the ball. Bumps
        # right on a thick body are just its stair steps; the rest are thin struts and walls.
        ball = _ball(strut + 0.5)
        thick = ndimage.binary_opening(dense, structure=ball)
        thin = dense & ~thick & ~ndimage.binary_dilation(thick, structure=_ball(1))
        dense |= ndimage.binary_dilation(thin, structure=ball) & domain
    if gap:
        # A closing (grow, then shrink back) fills narrow gaps between solid bits. The ball
        # reaches diagonally too, so gaps get filled all the way out to the surface.
        dense = ndimage.binary_closing(dense, structure=_ball(gap + 0.5)) & domain
    solid = dense[index] & ~problem.keep_out
    # Keep only the pieces a support holds (pieces touching at an edge or corner don't count).
    dense[:] = False
    dense[index] = solid
    labels = ndimage.label(dense)[0][index]
    held_elements = problem.held[model.connectivity].any(axis=1) & solid
    keep_labels = np.unique(labels[held_elements])
    return solid & np.isin(labels, keep_labels[keep_labels > 0])


def optimize(part: Part, setup: Setup, material: Material = PLA_BASIC, progress=None, preview=None,
             should_stop=None, should_abort=None, stages=None) -> OptimizationResult:
    """Optimize the part for the setup's goal, print direction and load cases.

    `progress(text, fraction)` reports how far it is, `preview(model, densities)` shows the
    shape as it forms. `should_stop()` ends it early, keeping the shape so far (it still gets
    checked); `should_abort()` drops everything with Stopped. `stages` overrides STAGES."""
    start = time.perf_counter()
    report = progress or (lambda text, fraction: None)
    show = preview or (lambda model, rho: None)
    stop = should_stop or (lambda: False)
    abort = should_abort or (lambda: False)
    check_ready(setup)
    plan = stages or STAGES.get(setup.detail, STAGES["draft"])
    sizes = []
    for target, betas, steps in plan:
        h = voxel_size_for(part.volume, target)
        if sizes and h >= sizes[-1][0]:
            continue  # the part is small: this stage would be no finer than the last
        sizes.append((h, betas, steps))
    run = _Run(setup, material, report, show, stop, abort, sum(s for _, _, s in sizes))

    notes: list[str] = []
    problem = x = filtered = rho = None
    for h, betas, steps in sizes:
        report(f"Making voxels ({h:g} mm)", 0.9 * min(run.done / run.total, 1.0))
        previous = problem
        problem, stage_notes = build_problem(part, setup, h)
        if previous is None:
            notes += stage_notes
            fill = problem.model.fill
            keep_share = float(fill @ problem.keep_in) / float(fill.sum())
            if run.goal == "strongest" and run.target <= keep_share + 0.02:
                raise AnalysisError(
                    f"The areas that must stay solid already take {keep_share * 100:.0f}% of the plastic. "
                    f"Choose to keep more than that.")
            if run.goal == "strongest":
                free = float(fill @ problem.active)
                share = (run.target * float(fill.sum()) - float(fill @ problem.keep_in)) / max(free, 1e-12)
                x = np.full(problem.model.n_elements, float(np.clip(share, 0.05, 1.0)))
            else:
                x = np.ones(problem.model.n_elements)
            move = 0.2
        else:
            # Start from the smoothed design: the raw design values can be rough where the
            # coarser filter hid it, and finer voxels would show that as thin bits.
            x = _transfer(previous.model, filtered, problem.model)
            move = 0.1
        x, filtered, rho = run.stage(problem, x, betas, steps, max(MIN_STRUT, 2.0 * h), move)
        if run.stopped:
            break

    # The finished shape and its check; "lightest" gets repair rounds if it came out too weak.
    original = part_solid(part)
    for attempt in range(REPAIRS + 1):
        solid = final_shape(problem, rho)
        report("Making the final shape", 0.92)
        shape, model, held, check_notes = finish(part, setup, problem.model, solid, problem.held, original)
        report("Checking the final shape", 0.93)
        analysis = analyze_model(part, setup, model, held, check_notes, material,
                                 progress=lambda text, f: report(text, 0.93 + 0.07 * f), should_stop=abort)
        checks = check(analysis, part, setup)
        worst = max((c.peak_use for c in checks if c.weakest is not None), default=0.0) / 100.0
        if run.goal != "lightest" or run.stopped or worst <= 1.0 or attempt == REPAIRS:
            break
        run.limit *= 0.97 / worst
        report("Strengthening the weakest spots", 0.9)
        x, filtered, repaired = run.stage(problem, x, sizes[-1][1][-1:], 15, max(MIN_STRUT, 2.0 * problem.model.h),
                                          0.05)
        if run.stopped:
            break  # keep the shape that was checked
        rho = repaired
    if worst > 1.0 and run.goal == "lightest" and not run.stopped:
        notes.append("It couldn't quite reach the safety factor everywhere: see the results. Fine detail may help.")
    return OptimizationResult(
        goal=run.goal, keep_percent=setup.keep_percent if run.goal == "strongest" else None,
        model=problem.model, density=rho, solid=solid, analysis=analysis, volume=shape.volume,
        original_volume=part.volume, signature=optimize_signature(setup), seconds=time.perf_counter() - start,
        steps=run.done, stopped=run.stopped, notes=notes + analysis.notes + thin_notes(part, analysis, shape),
        shape=shape,
    )


def finish(part: Part, setup: Setup, model: VoxelModel, solid: np.ndarray, held_nodes: np.ndarray,
           original=None) -> tuple[FinishedShape, VoxelModel, np.ndarray, list[str]]:
    """The voxel shape `solid` (on `model`, whose supports hold `held_nodes`) made smooth and
    trimmed by the part (see output.finished_shape), and that finished shape as voxels again
    on the same grid, with the nodes its supports hold: ready for its strength check."""
    anchors = model.element_centers()[held_nodes[model.connectivity].any(axis=1) & solid & (model.fill >= 0.5)]
    try:
        shape = finished_shape(part, model, solid, original, anchors)
    except ShapeError as exc:
        raise AnalysisError(str(exc)) from exc
    h = model.h
    below = np.maximum(model.origin - shape.points.min(axis=0), 0.0)  # finer CAD triangles can reach a hair further
    origin = model.origin - h * np.ceil(below / h - 1e-9)
    checked, held, notes = held_model(part, setup, voxelize(shape.points, shape.triangles, h, origin=origin))
    return shape, checked, held, shape.notes + notes


def thin_notes(part: Part, analysis: AnalysisResult, shape: FinishedShape) -> list[str]:
    """Warnings about spots of the finished shape too thin to print well, or gaps so narrow
    they may close up (see output.thin_spots)."""
    thin, narrow = thin_spots(shape, THIN_SLACK * MIN_STRUT, THIN_SLACK * MIN_GAP)
    notes = []
    if thin:
        notes.append(f"{_how_many(len(thin), 'spot')} came out thinner than {MIN_STRUT:g} mm (down to "
                     f"{min(s.size for s in thin):.1f} mm), near {_places(part, analysis, thin)}. "
                     f"{'It' if len(thin) == 1 else 'They'} may print weak.")
    if narrow:
        notes.append(f"{_how_many(len(narrow), 'gap')} came out narrower than {MIN_GAP:g} mm, near "
                     f"{_places(part, analysis, narrow)}. {'It' if len(narrow) == 1 else 'They'} may close up "
                     f"when printed.")
    return notes


def _how_many(count: int, thing: str) -> str:
    return f"A {thing}" if count == 1 else f"{count} {thing}s"


def _places(part: Part, analysis: AnalysisResult, spots) -> str:
    names = list(dict.fromkeys(analysis.nearest_feature(part, spot.point) for spot in spots))
    if len(names) > 2:
        return f"{names[0]}, {names[1]} and elsewhere"
    return " and ".join(names)


# ---------------------------------------------------------------- saving a result

def result_record(result: OptimizationResult) -> dict:
    """What a project file keeps of a result: the voxel shape, one bit per voxel (packed and
    compressed), and what restore_result needs to make the rest again."""
    bits = np.packbits(np.asarray(result.solid, dtype=bool))
    return {
        "voxel_size": float(result.model.h),
        "voxels": int(result.model.n_elements),
        "solid": base64.b64encode(zlib.compress(bits.tobytes(), 9)).decode("ascii"),
        "goal": result.goal,
        "keep_percent": result.keep_percent,
        "signature": result.signature,
        "seconds": round(float(result.seconds), 1),
        "steps": int(result.steps),
        "stopped": bool(result.stopped),
        "notes": list(result.notes),
    }


def restore_result(part: Part, setup: Setup, record: dict, material: Material = PLA_BASIC, progress=None,
                   should_stop=None) -> OptimizationResult:
    """A result saved with result_record, made again: the voxel shape goes back on the same
    voxels, then it's finished and checked as at the end of optimize, so it comes out the
    same. Raises AnalysisError if the record doesn't fit the part and setup any more."""
    report = progress or (lambda text, fraction: None)
    if record.get("signature") != optimize_signature(setup):
        raise AnalysisError("The saved optimized shape was made for different settings.")
    try:
        h = float(record["voxel_size"])
        count = int(record["voxels"])
        bits = np.frombuffer(zlib.decompress(base64.b64decode(record["solid"])), dtype=np.uint8)
    except (KeyError, TypeError, ValueError, zlib.error) as exc:
        raise AnalysisError("The saved optimized shape couldn't be read.") from exc
    report(f"Making voxels ({h:g} mm)", 0.0)
    model, held_nodes, _ = voxel_model(part, setup, h)
    if model.n_elements != count or len(bits) * 8 < count:
        raise AnalysisError("The saved optimized shape doesn't fit the part any more.")
    solid = np.unpackbits(bits, count=count).astype(bool)
    report("Making the final shape", 0.05)
    shape, checked, held, notes = finish(part, setup, model, solid, held_nodes)
    analysis = analyze_model(part, setup, checked, held, notes, material,
                             progress=lambda text, f: report(text, 0.1 + 0.9 * f), should_stop=should_stop)
    return OptimizationResult(
        goal=record.get("goal", setup.goal), keep_percent=record.get("keep_percent"), model=model,
        density=solid.astype(float), solid=solid, analysis=analysis, volume=shape.volume,
        original_volume=part.volume, signature=record["signature"], seconds=float(record.get("seconds", 0.0)),
        steps=int(record.get("steps", 0)), stopped=bool(record.get("stopped", False)),
        notes=[str(note) for note in record.get("notes", [])], shape=shape,
    )
