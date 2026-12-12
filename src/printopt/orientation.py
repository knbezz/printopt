"""Finding good print directions: which way up the part should go on the printer.

Prints are weakest across the layers, so the print direction changes how strong a part is.
Once an analysis has the stresses, checking another direction is quick (see
analysis.holds_in_directions), so the search checks many: every flat face lying on the
bed, the six sides, and about 200 directions spread evenly around. Then it fine-tunes the
strongest few, a quarter of a degree at the finest (see _fine_tuned), so a tilted direction
is found as it is, not just the nearest of the 200.

Directions are left out where a smooth face would overhang (lean past the setup's overhang
limit), or where the part doesn't fit the printer even turned on the plate. Of the rest, two
come first: the strongest standing on a face, and the strongest of all, when that's stronger
still. That one balances on an edge or a corner, so it needs a brim and supports to stay
up, and whether that's worth it is yours to choose (see DirectionSearch.choice). After them
come others about as strong that print more easily: within TIE of the strongest, the least
surface needing supports, then the lowest, then the most flat on the bed (see _ranked).
Short bridges, like the top of a hole lying sideways, don't need supports (see _bridged).
The suggestions differ by at least APART degrees, so they aren't five takes on the same one.

The search assumes the part is printed solid: one analysis covers every direction only
then, since walls and infill follow the layers. Walls and infill get compared afterwards, in
the direction picked (analysis.compare_infill).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .analysis import AnalysisResult, Stopped, _subdivision, holds_in_directions, solve_signature
from .fem import numba  # Numba, with its cache kept outside the project folder
from .geometry import Part
from .infill import SOLID
from .materials import PLA_BASIC, Material
from .output import plate_spin, print_rotation
from .project import AXES, LoadCase, Setup
from .voxels import inside_grid, voxel_size_for

__all__ = ["DirectionSearch", "PrintDirection", "candidate_directions", "describe_direction",
           "find_directions", "printing_measures", "search_signature", "stands_on_a_face"]

SPREAD = 200      # directions spread evenly around, besides the flat faces and the six sides
SAME = 5.0        # degrees: directions closer than this count as one
APART = 20.0      # degrees: suggestions differ by at least this much
SHOWN = 5         # how many suggestions
TIE = 0.9         # holding this share of the strongest one's load or more counts as just as strong
SAME_STRENGTH = 1e-3  # strengths closer than this (a share) are the same: a symmetric part's mirror twins
# The strongest of all is offered side by side with the strongest standing on a face (see
# DirectionSearch.choice) when it holds at least this much more; with less, the numbers can't
# tell them apart, so it's only listed.
WORTH_CHOOSING = 0.02
# Fine-tuning (see _fine_tuned): this many of the strongest directions, each moved to the
# strongest of eight around it, this many degrees away and then finer, at most TUNE_MOVES
# times at each step.
TUNE_SEEDS = 3
TUNE_STEPS = (8.0, 4.0, 2.0, 1.0, 0.5, 0.25)
TUNE_MOVES = 6
# Among those, what counts as the same: supports within 1 cm² or 2% of the part's surface
# (whichever is more), and heights within 25% (plus 1 mm).
SUPPORT_SLACK = (100.0, 0.02)
HEIGHT_SLACK = 0.25
# Standing on a face: at least 1 cm² flat on the bed (or a quarter of the most any direction
# has, for small parts). Less is balancing on an edge or a corner.
STANDING = (100.0, 0.25)
SMOOTH_SLACK = 0.01  # a smooth face may overhang over this share of its area (the rims of curved faces)
ON_BED = 0.05     # mm: surface this close to the lowest point is on the bed
FACING_DOWN = 0.999  # surface facing down within about 2.5° of straight down can lie flat on the bed
# The walls around overhangs (see _bridged) are looked for on a grid of voxels: about this
# many at most, and no smaller than this (mm). Points about two voxels apart are tested.
WALL_GRID = (2_000_000, 0.3)
# A gap in the ceiling over an overhang only counts as running into a wall (see _spans) if
# what it meets leans over by at most this share of what the overhang limit allows (sideways
# per height): near the limit it can't be told from the far side of a hole on the voxels.
CLEAR_WALL = 0.7
SMOOTH_OUT = "a smooth face would overhang"
TOO_BIG = "too big for the printer"


@dataclass(eq=False)  # compared as objects: `up` is an array
class PrintDirection:
    up: np.ndarray        # (3,) the way that points up on the printer, in the model
    holds: float          # the load case closest to breaking breaks at this many times its load...
    required: float       # ...and needs to hold this many times it
    case: str             # that load case
    supports: float       # mm²: surface leaning past the overhang limit, which needs supports
    height: float         # mm, on the printer
    base: float           # mm²: lying flat on the bed
    bed_face: int | None  # the feature with the most of that
    ruled_out: str = ""   # why it's left out (SMOOTH_OUT, TOO_BIG), or ""

    @property
    def ratio(self) -> float:
        """How many times what it needs it holds: under 1 is too weak."""
        return self.holds / self.required


@dataclass
class DirectionSearch:
    suggestions: list[PrintDirection]  # best first
    directions: list[PrintDirection]   # every direction checked, those left out too
    signature: str                     # the setup it was made for, see search_signature
    standing: float                    # mm²: this much flat on the bed counts as standing on a face

    def left_out(self, reason: str) -> int:
        return sum(d.ruled_out == reason for d in self.directions)

    def stands(self, d: PrintDirection) -> bool:
        """Whether the part stands on a face that way, rather than on an edge or a corner."""
        return _stands(d, self.standing)

    @cached_property
    def _two(self) -> tuple[PrintDirection | None, PrintDirection | None]:
        return _picks(self.directions, self.standing)

    @property
    def on_face(self) -> PrintDirection | None:
        """The strongest direction standing on a face (None if none does)."""
        return self._two[0]

    @property
    def overall(self) -> PrintDirection | None:
        """The strongest direction of all, when that's stronger than any standing on a face:
        it balances on an edge or a corner, so it needs a brim and supports to stay up. None
        when standing on a face is as strong as it gets."""
        return self._two[1]

    @property
    def choice(self) -> tuple[PrintDirection, PrintDirection] | None:
        """The two to pick from side by side: the strongest standing on a face, and the
        strongest of all, when that holds at least WORTH_CHOOSING more. Otherwise None: the
        first suggestion is the way to print."""
        on_face, overall = self._two
        if on_face is None or overall is None or not math.isfinite(on_face.ratio):
            return None
        return (on_face, overall) if overall.ratio >= on_face.ratio * (1.0 + WORTH_CHOOSING) else None


def _stands(d: PrintDirection, standing: float) -> bool:
    """Whether the part stands on a face, with at least `standing` mm² flat on the bed."""
    return d.base >= standing and d.bed_face is not None


def search_signature(setup: Setup) -> str:
    """Everything the suggestions depend on, besides the part. A different print direction
    doesn't change them, and nor do walls and infill: the search assumes a solid print."""
    return json.dumps({
        "solve": solve_signature(replace(setup, infill=SOLID)),
        "factors": [setup.case_safety_factor(c) for c in setup.cases],
        "smooth": sorted({f for z in setup.zones if z.kind == "smooth" for f in z.features}),
        "overhang": setup.overhang_limit,
    })


def find_directions(part: Part, setup: Setup, result: AnalysisResult, material: Material = PLA_BASIC,
                    progress=None, should_stop=None) -> DirectionSearch:
    """Check every candidate direction against an analysis of the part (made for this setup),
    fine-tune the strongest, and pick the best few. `progress(text, fraction)` reports how
    far it is; `should_stop()` returning True stops it with Stopped."""
    report = progress or (lambda text, fraction: None)
    stop = should_stop or (lambda: False)
    cases = [setup.cases[i] if i < len(setup.cases) else LoadCase(c.name) for i, c in enumerate(result.cases)]
    required = np.array([setup.case_safety_factor(c) for c in cases])

    def strength(ups, progress=None):
        """How many times their loads the cases hold printing each way (k, cases), and how
        many times what it needs the weakest holds (k,)."""
        holds = holds_in_directions(result, ups, material, stop, progress)
        if not len(required):
            return holds, np.full(len(holds), np.inf)
        return holds, (holds / required).min(axis=1)

    ups = candidate_directions(part)
    text = f"Checking {len(ups)} print directions"
    report(text, 0.0)
    holds, ratios = strength(ups, lambda f: report(text, 0.3 * f))
    surface = _Surface(part, setup)
    allowed = np.array([surface.allowed(up) for up in ups], dtype=bool)
    report("Fine-tuning the strongest", 0.3)
    tuned, tuned_holds = _fine_tuned(ups[allowed], ratios[allowed], strength, surface.allowed, stop,
                                     lambda f: report("Fine-tuning the strongest", 0.3 + 0.3 * f))
    if len(tuned):
        ups, holds = np.vstack([ups, tuned]), np.vstack([holds, tuned_holds])
    text = f"Checking supports for {len(ups)} print directions"
    measures = printing_measures(part, setup, ups, stop, material.max_bridge_mm,
                                 lambda f: report(text, 0.6 + 0.4 * f))

    directions = []
    for k, up in enumerate(ups):
        worst = int(np.argmin(holds[k] / required)) if len(required) else 0
        m = measures[k]
        directions.append(PrintDirection(
            up=up, holds=float(holds[k, worst]) if len(required) else float("inf"),
            required=float(required[worst]) if len(required) else 1.0,
            case=cases[worst].name if cases else "", supports=m["supports"], height=m["height"],
            base=m["base"], bed_face=m["bed_face"],
            ruled_out=TOO_BIG if not m["fits"] else SMOOTH_OUT if m["smooth_out"] else "",
        ))
    standing = min(STANDING[0], STANDING[1] * max(d.base for d in directions))
    return DirectionSearch(_ranked(directions, part, standing), directions, search_signature(setup), standing)


def candidate_directions(part: Part, spread: int = SPREAD) -> np.ndarray:
    """Directions worth trying as up, (k, 3) unit vectors: each flat face down on the bed,
    the six sides, and `spread` more spread evenly around. One within SAME degrees of an
    earlier one is dropped, so a flat face wins over a nearby even one."""
    faces = [-np.asarray(f.normal, dtype=float) for f in part.features if f.kind == "flat" and f.normal is not None]
    sides = [np.asarray(v, dtype=float) for v in AXES.values()]
    i = np.arange(spread) + 0.5  # a Fibonacci sphere: evenly spread, no clumps at the poles
    z = 1.0 - 2.0 * i / spread
    r = np.sqrt(1.0 - z * z)
    turn = np.pi * (1.0 + 5.0 ** 0.5) * i
    even = np.column_stack([r * np.cos(turn), r * np.sin(turn), z])
    same = np.cos(np.radians(SAME))
    kept: list[np.ndarray] = []
    for d in [*faces, *sides, *even]:
        d = d / np.linalg.norm(d)
        if not kept or (np.asarray(kept) @ d).max() < same:
            kept.append(d)
    return np.asarray(kept)


def printing_measures(part: Part, setup: Setup, ups, should_stop=None,
                      bridge: float = PLA_BASIC.max_bridge_mm, progress=None) -> list[dict]:
    """How the part prints in each direction: surface needing supports (mm²), height (mm),
    area flat on the bed (mm²) and the feature with the most of it, whether it fits the
    printer (turned on the plate if need be), and whether a smooth face would overhang.

    Surface leaning past the setup's overhang limit needs supports, unless it's a bridge up
    to `bridge` mm long (see _bridged; 0 counts them all). A smooth face mustn't overhang at
    all, bridges included, since a bridge's underside comes out rough. `progress(fraction)`
    reports how far it is."""
    stop = should_stop or (lambda: False)
    report = progress or (lambda fraction: None)
    surface = _Surface(part, setup)
    bridges = (_Bridges(part, surface.corners, surface.normals, surface.areas, setup.overhang_limit, bridge)
               if bridge > 0 else None)

    out = []
    ups = np.atleast_2d(np.asarray(ups, dtype=float))
    for k, up in enumerate(ups):
        if k % 16 == 0:
            if stop():
                raise Stopped()
            report(k / len(ups))
        up = up / np.linalg.norm(up)
        heights, low, on_bed, overhang = surface.layout(up)
        areas = surface.areas
        supports = float(areas[overhang].sum())
        if bridges is not None and supports > 0.0:
            supports = bridges.unbridged(overhang, up, low)
        base = float(areas[on_bed].sum())
        bed_face = None
        if on_bed.any():
            bed_face = int(np.argmax(np.bincount(surface.features[on_bed], weights=areas[on_bed])))
        out.append({
            "supports": supports,
            "height": float(heights.max() - low),
            "base": base,
            "bed_face": bed_face,
            "fits": surface.fits(up),
            "smooth_out": surface.smooth_out(overhang),
        })
    report(1.0)
    return out


def stands_on_a_face(part: Part, up) -> bool:
    """Whether the part stands on a face printed with `up` up, rather than balancing on an
    edge or a corner (which needs a brim and supports to stay up), as the search tells them
    apart (see STANDING)."""
    faces = [-np.asarray(f.normal, dtype=float) for f in part.features if f.kind == "flat" and f.normal is not None]
    measures = printing_measures(part, Setup(), [*faces, np.asarray(up, dtype=float)], bridge=0.0)
    standing = min(STANDING[0], STANDING[1] * max(m["base"] for m in measures))
    return measures[-1]["base"] >= standing and measures[-1]["bed_face"] is not None


class _Surface:
    """A part's surface, ready to check print directions on: its triangles (corners, normals,
    areas and features), which of them are smooth, and its outside for fitting the printer."""

    def __init__(self, part: Part, setup: Setup):
        points, triangles = part.mesh.points, part.mesh.triangles
        corners = points[triangles]
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        double = np.linalg.norm(cross, axis=1)
        real = double > 1e-12
        self.corners, self.normals, self.areas = corners[real], cross[real] / double[real, None], 0.5 * double[real]
        self.features = part.feature_of_triangle()[real]
        smooth_ids = sorted({f for z in setup.zones if z.kind == "smooth" for f in z.features})
        self.smooth = np.isin(self.features, smooth_ids)
        self.smooth_area = self.areas[self.smooth].sum()
        self.lean = np.sin(np.radians(setup.overhang_limit))
        try:
            self.hull = points[ConvexHull(points).vertices]  # only the outside matters for fitting
        except QhullError:
            self.hull = points

    def layout(self, up: np.ndarray):
        """Printing with `up` (a unit vector) up: the heights of the triangles' corners (t, 3),
        the lowest, and which triangles lie on the bed and which hang over."""
        heights = self.corners @ up
        low = heights.min()
        facing = self.normals @ up
        on_bed = (heights.max(axis=1) - low < ON_BED) & (facing < -FACING_DOWN)
        overhang = (facing < -self.lean) & ~on_bed
        return heights, low, on_bed, overhang

    def smooth_out(self, overhang: np.ndarray) -> bool:
        """Whether a smooth face hangs over: more than SMOOTH_SLACK of their area."""
        return bool(self.smooth_area > 0
                    and self.areas[overhang & self.smooth].sum() > SMOOTH_SLACK * self.smooth_area)

    def fits(self, up: np.ndarray) -> bool:
        """Whether it fits the printer printed with `up` up, turned on the plate if need be."""
        return plate_spin(self.hull @ print_rotation(up).T) is not None

    def allowed(self, up) -> bool:
        """Whether printing with `up` up isn't left out: no smooth face hangs over, and it fits."""
        up = np.asarray(up, dtype=float)
        up = up / np.linalg.norm(up)
        return not self.smooth_out(self.layout(up)[3]) and self.fits(up)


def _fine_tuned(ups: np.ndarray, ratios: np.ndarray, strength, allowed, should_stop=None,
                progress=None) -> tuple[np.ndarray, np.ndarray]:
    """The strongest few of `ups` (directions that are allowed, holding `ratios` times what they
    need), at most TUNE_SEEDS and at least APART apart, each moved to the strongest direction
    near it: to the strongest of eight around it, TUNE_STEPS[0] degrees away, as long as that's
    stronger and `allowed(up)`, then the same a step finer, and so on. It finds the top of a
    hill, not a needle between the directions tried: strength changes smoothly as the part
    tilts. `strength(ups)` gives how many times their loads the cases hold in directions `ups`
    (k, cases) and the ratios (k,). Returns the directions moved to (m, 3) and how they hold
    (m, cases); none for one that's stronger than everything around it already."""
    stop = should_stop or (lambda: False)
    report = progress or (lambda fraction: None)
    ups, ratios = np.atleast_2d(np.asarray(ups, dtype=float)).reshape(-1, 3), np.asarray(ratios, dtype=float)
    apart = np.cos(np.radians(APART))
    seeds: list[int] = []
    for i in np.argsort(-ratios, kind="stable"):
        if not np.isfinite(ratios[i]):
            continue  # no load: nothing to tune
        if all(np.dot(ups[i], ups[j]) < apart for j in seeds):
            seeds.append(int(i))
        if len(seeds) == TUNE_SEEDS:
            break
    current = [ups[i] / np.linalg.norm(ups[i]) for i in seeds]
    value = [float(ratios[i]) for i in seeds]
    held = [None] * len(seeds)
    for s, step in enumerate(TUNE_STEPS):
        report(s / len(TUNE_STEPS))
        moving = list(range(len(seeds)))
        for _move in range(TUNE_MOVES):
            if stop():
                raise Stopped()
            tries, owners = [], []
            for i in moving:
                for v in _around(current[i], step):
                    if allowed(v):
                        tries.append(v)
                        owners.append(i)
            if not tries:
                break
            holds, tried = strength(np.array(tries))
            owners = np.array(owners)
            moved = []
            for i in moving:
                mine = np.nonzero(owners == i)[0]
                if not len(mine):
                    continue
                k = int(mine[np.argmax(tried[mine])])
                if tried[k] > value[i] * (1.0 + 1e-9):
                    current[i], value[i], held[i] = tries[k], float(tried[k]), holds[k]
                    moved.append(i)
            moving = moved
            if not moving:
                break
    report(1.0)
    kept = [i for i in range(len(seeds)) if held[i] is not None]
    if not kept:
        return np.zeros((0, 3)), np.zeros((0, 0))
    return np.array([current[i] for i in kept]), np.array([held[i] for i in kept])


def _around(up: np.ndarray, degrees: float) -> list[np.ndarray]:
    """Eight directions `degrees` away from `up` (a unit vector), 45° apart around it."""
    axis = np.zeros(3)
    axis[int(np.argmin(np.abs(up)))] = 1.0
    first = axis - np.dot(axis, up) * up
    first /= np.linalg.norm(first)
    second = np.cross(up, first)
    a = math.radians(degrees)
    out = []
    for k in range(8):
        turn = math.radians(45.0 * k)
        v = math.cos(a) * up + math.sin(a) * (math.cos(turn) * first + math.sin(turn) * second)
        out.append(v / np.linalg.norm(v))
    return out


class _Bridges:
    """Finds the bridges among a part's overhangs (see _bridged): a grid of voxels to look for
    walls in, and points spread over the part's triangles to test."""

    def __init__(self, part: Part, corners, normals, areas, overhang_limit: float, bridge: float):
        points = part.mesh.points
        box = float(np.prod(np.maximum(points.max(axis=0) - points.min(axis=0), 1e-3)))
        self.h = voxel_size_for(box, WALL_GRID[0], WALL_GRID[1])
        self.solid, self.origin = inside_grid(points, part.mesh.triangles, self.h)
        self.points, self.normals, self.areas, self.triangle = _spread(corners, normals, areas, 2.0 * self.h)
        self.bridge = float(bridge)
        self.lean = math.tan(math.radians(overhang_limit))

    def unbridged(self, overhang: np.ndarray, up: np.ndarray, low: float) -> float:
        """How much of the overhanging triangles isn't bridges (mm²), printing with `up` up
        and the bed at height `low`."""
        pick = overhang[self.triangle]
        if not pick.any():
            return 0.0
        bridged = _bridged(self.solid, self.origin, self.h, self.points[pick], self.normals[pick],
                           np.ascontiguousarray(up, dtype=float), _across(up), float(low), self.bridge, self.lean)
        return float(self.areas[pick][~bridged].sum())


def _spread(corners, normals, areas, spacing: float):
    """Points spread over triangles about `spacing` apart, each standing for an equal share of
    its triangle: the points, their normals and areas, and the triangle of each."""
    splits = np.clip(np.ceil(np.sqrt(2.0 * areas) / spacing), 1, 50).astype(np.int64)
    points, point_normals, point_areas, owners = [], [], [], []
    for n in np.unique(splits):
        sel = np.nonzero(splits == n)[0]
        s, t = _subdivision(int(n))
        first = corners[sel, 0]
        p = (first[:, None] + s[None, :, None] * (corners[sel, 1] - first)[:, None]
             + t[None, :, None] * (corners[sel, 2] - first)[:, None])
        points.append(p.reshape(-1, 3))
        point_normals.append(np.repeat(normals[sel], len(s), axis=0))
        point_areas.append(np.repeat(areas[sel] / len(s), len(s)))
        owners.append(np.repeat(sel, len(s)))
    return np.vstack(points), np.vstack(point_normals), np.concatenate(point_areas), np.concatenate(owners)


def _across(up: np.ndarray) -> np.ndarray:
    """Four level directions when printing with `up` up, 45° apart, starting along the model's
    axis most across `up` (so a part's own straight walls are met square on)."""
    axis = np.zeros(3)
    axis[int(np.argmin(np.abs(up)))] = 1.0
    first = axis - np.dot(axis, up) * up
    first /= np.linalg.norm(first)
    second = np.cross(up, first)
    return np.array([first, second, (first + second) / math.sqrt(2.0), (first - second) / math.sqrt(2.0)])


@numba.njit(parallel=True, cache=True)
def _bridged(solid, origin, h, points, normals, up, lines, low, bridge, lean):
    """Which overhanging points are on a bridge, which the printer spans in mid-air without
    supports: the top of a hole lying sideways, the roof of a slot, the underside of an arch.

    From just under each point it looks level along four `lines` (45° apart) for walls on both
    sides, closer together than `bridge` mm. The walls have to stand on something: solid below
    them (leaning over no more than the overhang limit allows, `lean` being its tangent) or the
    bed. Otherwise the overhang is meeting itself, like a shelf tilted down away from its wall.
    Under the top of a hole the sides lean over too, so it looks lower and lower, down to a
    quarter of `bridge` below. Then the ceiling has to reach across from wall to wall (see
    _spans). It doesn't for ledges reaching toward each other, or for a ceiling sloping up to
    a wall, which grows out from its low side layer by layer.

    `solid` is a grid of voxels of size `h` starting at `origin`, True inside the part; `low`
    is the height of the bed."""
    out = np.zeros(points.shape[0], dtype=np.bool_)
    for p in numba.prange(points.shape[0]):
        out[p] = _on_bridge(solid, origin, h, points[p], normals[p], up, lines, low, bridge, lean)
    return out


@numba.njit(cache=True)
def _on_bridge(solid, origin, h, point, normal, up, lines, low, bridge, lean):
    """Whether one overhanging point is on a bridge (see _bridged)."""
    top = point[0] * up[0] + point[1] * up[1] + point[2] * up[2]
    sx, sy, sz = point[0] + h * normal[0], point[1] + h * normal[1], point[2] + h * normal[2]  # just under it
    if _solid_at(solid, origin, h, sx, sy, sz):
        return True  # the gap under it is too small for the voxels
    for line in range(lines.shape[0]):
        dx, dy, dz = lines[line, 0], lines[line, 1], lines[line, 2]
        d = 0.0
        while d <= 0.25 * bridge:
            x, y, z = sx - d * up[0], sy - d * up[1], sz - d * up[2]
            if x * up[0] + y * up[1] + z * up[2] < low or (d > 0.0 and _solid_at(solid, origin, h, x, y, z)):
                break  # down to the bed, or to something under it
            a = _run(solid, origin, h, x, y, z, dx, dy, dz, bridge, True)
            if a < 0.0:
                break  # open on one side
            b = _run(solid, origin, h, x, y, z, -dx, -dy, -dz, bridge - a, True)
            if b < 0.0:
                break  # open on the other side, or the walls are too far apart
            if (_held_up(solid, origin, h, x + a * dx, y + a * dy, z + a * dz, dx, dy, dz, up, low, lean)
                    and _held_up(solid, origin, h, x - b * dx, y - b * dy, z - b * dz, -dx, -dy, -dz, up, low, lean)):
                if _spans(solid, origin, h, x, y, z, dx, dy, dz, a, b, up, top, low, lean):
                    return True
                break
            d += h
    return False


@numba.njit(cache=True)
def _held_up(solid, origin, h, x, y, z, dx, dy, dz, up, low, lean):
    """Whether a wall met at (x, y, z), going along (dx, dy, dz), stands on something: solid
    below it, straight down or leaning into the wall no more than the overhang limit allows,
    or the bed."""
    drop = 2.0 * h
    bx, by, bz = x - drop * up[0], y - drop * up[1], z - drop * up[2]
    if bx * up[0] + by * up[1] + bz * up[2] < low or _solid_at(solid, origin, h, bx, by, bz):
        return True
    reach = drop * lean
    return _solid_at(solid, origin, h, bx + reach * dx, by + reach * dy, bz + reach * dz)


@numba.njit(cache=True)
def _spans(solid, origin, h, x, y, z, dx, dy, dz, a, b, up, top, low, lean):
    """Whether the ceiling over (x, y, z) reaches from wall to wall, `a` mm along (dx, dy, dz)
    and `b` back, as a bridge's does. Just above the overhang (at height `top`) it may have a
    gap with ceiling on both sides leaning over it, which closes higher up, as over a hole.
    A gap that runs into a wall means the overhang grows out from one side, like a ceiling
    sloping up to a wall, and one that doesn't close means ledges reaching toward each other."""
    rise = top - (x * up[0] + y * up[1] + z * up[2])
    lift = 1.5 * h
    while lift <= 0.5 * (a + b) + 2.0 * h:
        cx, cy, cz = x + (rise + lift) * up[0], y + (rise + lift) * up[1], z + (rise + lift) * up[2]
        if not _solid_at(solid, origin, h, cx, cy, cz):
            return False  # the ceiling ends before it closes
        closed = True
        for side in range(2):
            sign = 1.0 if side == 0 else -1.0
            sx, sy, sz = sign * dx, sign * dy, sign * dz
            reach = a if side == 0 else b
            gap = _run(solid, origin, h, cx, cy, cz, sx, sy, sz, reach, False)
            if gap < 0.0:
                continue  # solid all the way to the wall
            closed = False
            past = _run(solid, origin, h, cx + gap * sx, cy + gap * sy, cz + gap * sz, sx, sy, sz, reach - gap + h, True)
            if past < 0.0:
                return False  # open all the way to the wall
            ex, ey, ez = cx + (gap + past) * sx, cy + (gap + past) * sy, cz + (gap + past) * sz
            if _held_up(solid, origin, h, ex, ey, ez, sx, sy, sz, up, low, CLEAR_WALL * lean):
                return False  # the gap runs into a wall
        if closed:
            return True
        lift += h
    return False


@numba.njit(cache=True)
def _solid_at(solid, origin, h, x, y, z):
    """Whether a point is in a solid voxel (outside the grid is empty)."""
    i = int(math.floor((x - origin[0]) / h))
    j = int(math.floor((y - origin[1]) / h))
    k = int(math.floor((z - origin[2]) / h))
    return (i >= 0 and j >= 0 and k >= 0 and i < solid.shape[0] and j < solid.shape[1]
            and k < solid.shape[2] and solid[i, j, k])


@numba.njit(cache=True)
def _run(solid, origin, h, x, y, z, dx, dy, dz, limit, until_solid):
    """How far it is from (x, y, z) along (dx, dy, dz) to the first solid voxel (or with
    `until_solid` False, the first empty one), in steps of half a voxel up to `limit` mm;
    -1 if there's none."""
    step = 0.5 * h
    entered = False
    t = step
    while t <= limit:
        i = int(math.floor((x + t * dx - origin[0]) / h))
        j = int(math.floor((y + t * dy - origin[1]) / h))
        k = int(math.floor((z + t * dz - origin[2]) / h))
        if i >= 0 and j >= 0 and k >= 0 and i < solid.shape[0] and j < solid.shape[1] and k < solid.shape[2]:
            entered = True
            if solid[i, j, k] == until_solid:
                return t
        elif not until_solid:
            return t  # outside the grid is empty
        elif entered:
            return -1.0  # it left the grid, so there's nothing solid further on
        t += step
    return -1.0


def _easiest(pool: list[PrintDirection], support_slack: float = SUPPORT_SLACK[0]) -> PrintDirection:
    """The easiest of `pool` to print: the least supports (within `support_slack` mm²), then
    the lowest (within HEIGHT_SLACK), then the most flat on the bed."""
    least = min(d.supports for d in pool)
    pool = [d for d in pool if d.supports <= least + support_slack]
    lowest = min(d.height for d in pool)
    pool = [d for d in pool if d.height <= lowest * (1.0 + HEIGHT_SLACK) + 1.0]
    return max(pool, key=lambda d: (d.base, d.ratio))


def _strongest(pool: list[PrintDirection]) -> PrintDirection | None:
    """The strongest of `pool`. Of those as strong (within SAME_STRENGTH, like a symmetric
    part's mirror twins), the easiest to print (see _easiest)."""
    if not pool:
        return None
    best = max(d.ratio for d in pool)
    return _easiest([d for d in pool if d.ratio >= best * (1.0 - SAME_STRENGTH)])


def _picks(directions: list[PrintDirection], standing: float) -> tuple[PrintDirection | None, PrintDirection | None]:
    """Of the directions not left out: the strongest standing on a face (at least `standing`
    mm² flat on the bed), and the strongest of all if that's stronger still, else None."""
    allowed = [d for d in directions if not d.ruled_out]
    on_face = _strongest([d for d in allowed if _stands(d, standing)])
    overall = _strongest(allowed)
    if on_face is not None and overall is not None and overall.ratio <= on_face.ratio * (1.0 + SAME_STRENGTH):
        overall = None  # standing on a face is as strong as it gets
    return on_face, overall


def _ranked(directions: list[PrintDirection], part: Part, standing: float) -> list[PrintDirection]:
    """Up to SHOWN of the best directions not left out. First the strongest standing on a
    face, and the strongest of all if that's stronger still (see _picks). Balanced on an edge
    or a corner (less than `standing` mm² flat on the bed), a direction only comes as that,
    unless nothing stands on a face: it needs a brim and supports to stay up.

    Then others about as strong that print more easily: those within TIE of the strongest
    count as just as strong, and among them the best is picked again and again: the least
    supports (within SUPPORT_SLACK), then the lowest (within HEIGHT_SLACK), then the most
    flat on the bed. Then the rest, strongest first. They're all at least APART degrees
    apart, never two that print the same (a symmetric part's mirror twins), and none that an
    earlier one beats on every count."""
    allowed = [d for d in directions if not d.ruled_out]
    if not allowed:
        return []
    picked = [d for d in _picks(directions, standing) if d is not None]
    pool = [d for d in allowed if _stands(d, standing)] or allowed
    best = max(d.ratio for d in pool)
    corners = part.mesh.points[part.mesh.triangles]
    area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum()
    support_slack = max(SUPPORT_SLACK[0], SUPPORT_SLACK[1] * float(area))
    apart = np.cos(np.radians(APART))

    def taken(d: PrintDirection, picked: list[PrintDirection]) -> bool:
        return any(np.dot(d.up, p.up) >= apart or _twins(d, p) for p in picked)

    def worth_showing(d: PrintDirection, picked: list[PrintDirection]) -> bool:
        return not taken(d, picked) and not any(_beats(p, d) for p in picked)

    rest = [d for d in pool if not taken(d, picked)]
    ties = [d for d in rest if d.ratio >= TIE * best]
    while ties and len(picked) < SHOWN:
        d = _easiest(ties, support_slack)
        ties = [p for p in ties if p is not d]
        if worth_showing(d, picked):
            picked.append(d)
            ties = [p for p in ties if not taken(p, picked)]
    for d in sorted((d for d in rest if d.ratio < TIE * best), key=lambda d: -d.ratio):
        if len(picked) == SHOWN:
            break
        if worth_showing(d, picked):
            picked.append(d)
    return picked


def _beats(a: PrintDirection, b: PrintDirection) -> bool:
    """Whether `a` is at least as good as `b` on every count, so `b` isn't worth suggesting."""
    return (a.ratio >= b.ratio * (1.0 - 1e-3) and a.supports <= b.supports + 1.0
            and a.height <= b.height + 0.1 and a.base >= b.base - 1.0)


def _twins(a: PrintDirection, b: PrintDirection) -> bool:
    """Whether two directions print the same: as strong, as much support, as tall, as much
    on the bed. On a symmetric part, the mirror image of a direction is its twin."""
    return (math.isclose(a.ratio, b.ratio, rel_tol=1e-3)
            and abs(a.supports - b.supports) <= max(10.0, 0.02 * b.supports)
            and abs(a.height - b.height) <= 0.5
            and abs(a.base - b.base) <= max(10.0, 0.02 * b.base))


def describe_direction(up, model_up: str | None = None) -> str:
    """Words for a print direction: "+Z up", or "+Z up, tilted 30° toward −X". `model_up`
    (like "+Z") adds "(as modeled)" when it's the model's own up."""
    up = np.asarray(up, dtype=float)
    up = up / np.linalg.norm(up)
    axis = int(np.argmax(np.abs(up)))
    name = f"{'+' if up[axis] > 0 else '−'}{'XYZ'[axis]}"
    tilt = float(np.degrees(np.arccos(min(abs(up[axis]), 1.0))))
    if tilt < 0.5:
        modeled = model_up is not None and np.allclose(AXES[model_up], np.round(up))
        return f"{name} up" + (" (as modeled)" if modeled else "")
    first, second = sorted((i for i in range(3) if i != axis), key=lambda i: -abs(up[i]))
    toward = f"{'+' if up[first] > 0 else '−'}{'XYZ'[first]}"
    if abs(up[second]) > np.tan(np.radians(22.5)) * abs(up[first]):  # leans between two sides
        toward += f" and {'+' if up[second] > 0 else '−'}{'XYZ'[second]}"
    return f"{name} up, tilted {tilt:.0f}° toward {toward}"
