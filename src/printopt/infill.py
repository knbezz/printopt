"""Walls and infill: how Bambu Studio builds a print, and what that means for its strength,
weight and print time. Lengths in mm, weights in g, times in s.

A print is a skin of solid plastic around a light infill. Walls run around the outline of
each layer, a few solid layers close it off at the top and bottom, and the infill fills the
rest at its density. So what's solid and what's infill depends on the print direction: the
walls follow each layer's outline, and the solid layers stack up along the print direction.

The infill is gyroid, a wavy 3D pattern that's about as strong every way. The analysis treats
it as a light, soft foam: at density d it's d^1.5 as stiff and as strong as solid plastic
(INFILL_EXPONENT). The walls and solid layers are solid plastic.

Besides the options here (OPTIONS) there's your own: any number of walls and infill in a
range, gyroid too (custom_option). Its key says what it is, like "custom:3:20".

`plan_prints` cuts the part into its real layers, each a grid of small squares (pixels), and
sorts the squares into walls, solid layers and infill. From that come each voxel's share of
solid plastic (for the analysis), the weight and a rough print time.

Solid spots (SolidSpots) print the infill solid in a few places only, where the part is loaded
most: Bambu Studio modifiers set to 100% infill. They change only the infill, so the walls
and solid layers stay as they are; inside a spot the infill squares are solid too.

The print settings are Bambu Studio's for the P1S with its 0.4 mm nozzle (the "0.20mm
Standard @BBL X1C" profile, which it uses for the P1S too) and PLA Basic.
"""

from __future__ import annotations

import base64
import hashlib
import math
import re
import zlib
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .geometry import Part
from .materials import PLA_BASIC
from .voxels import VoxelModel
from .voxels import _crossings as _ray_crossings

LAYER_HEIGHT = 0.2   # mm: Bambu Studio's standard layers on the P1S, which the material numbers are for
OUTER_WALL = 0.42    # line widths, mm
INNER_WALL = 0.45
SOLID_LINE = 0.42    # in the solid layers
SPARSE_LINE = 0.45   # in the infill
SQUISH = LAYER_HEIGHT * (1.0 - math.pi / 4.0)  # side by side, lines overlap this much (their sides are round)
TOP_LAYERS = 5       # solid layers under a face that looks up (1 mm)...
BOTTOM_LAYERS = 3    # ...and over one that looks down (0.6 mm)
# Gyroid infill at density d is about d^1.5 as stiff and as strong as solid plastic. Sherrill and
# Bishay (Polymers 2026) pulled bars of 15% gyroid alone, without walls or solid layers, printed
# from PLA Basic on a P1S: 143 MPa stiff and 2.48 MPa strong, 6% and 7% of solid PLA Basic as
# printed (2340 and 34 MPa). 0.15^1.5 is 5.8%, a little on the safe side. No test of gyroid
# pulled across its layers was found: it's assumed to scale the same way there.
INFILL_EXPONENT = 1.5

# For the print time: the speed (mm/s) and acceleration (mm/s²) of each kind of line, from the
# same profile; the first layer's speeds for walls and for the rest, and its acceleration.
SPEEDS = {"outer": (200.0, 5000.0), "inner": (300.0, 10000.0), "top": (200.0, 2000.0),
          "solid": (250.0, 10000.0), "sparse": (270.0, 10000.0)}
FIRST_LAYER = (50.0, 105.0, 500.0)
MAX_FLOW = 21.0       # mm³/s: PLA Basic melts no faster than this, so faster lines are slowed to it
MIN_LAYER_TIME = 4.0  # s: a quicker layer is slowed down, to give it time to cool
# Two rough guesses, not from the profile: the time each layer spends moving up, travelling and
# retracting, and how much slower than its set speed gyroid prints (the printer slows on its curves).
LAYER_CHANGE = 0.8
GYROID_SLOWER = 1.3

SOLID = "solid"


@dataclass(frozen=True)
class InfillOption:
    """One way to fill a part: how many walls, and how dense the infill inside them is."""
    key: str
    walls: int
    density: float   # of the infill, 0 to 1; 1 is solid
    note: str = ""   # what it is in Bambu Studio, if it's one of its presets

    @property
    def solid(self) -> bool:
        return self.density >= 1.0

    @property
    def label(self) -> str:
        return "Solid (100% infill)" if self.solid else f"{self.walls} walls, {self.density:.0%} infill"

    @property
    def wall_thickness(self) -> float:
        """How far in from the outline the walls reach: the outer wall, then the inner ones,
        each overlapping the one before by SQUISH. Two walls: 0.83 mm."""
        return OUTER_WALL + (self.walls - 1) * (INNER_WALL - SQUISH)

    @property
    def infill_scale(self) -> float:
        """How stiff and strong the infill is, as a share of solid plastic."""
        return 1.0 if self.solid else self.density ** INFILL_EXPONENT

    @property
    def custom(self) -> bool:
        """Whether it's your own (see custom_option), not one of OPTIONS."""
        return self.key not in OPTIONS

    @property
    def untested(self) -> bool:
        """Whether its infill is lighter than the published tests went (TESTED_FROM), so how
        strong it is is a guess."""
        return not self.solid and round(self.density * 100) < round(TESTED_FROM * 100)

    def prints_like(self, other: InfillOption) -> bool:
        """Whether the two print the same, whatever they're called."""
        if self.solid or other.solid:
            return self.solid and other.solid
        return self.walls == other.walls and round(self.density * 100) == round(other.density * 100)


# Lightest first. Bambu's Strength preset is 6 walls and 25% grid infill; here it's gyroid.
OPTIONS = {o.key: o for o in (
    InfillOption("standard", 2, 0.15, "Bambu Studio's default"),
    InfillOption("walls4", 4, 0.15),
    InfillOption("strength", 6, 0.25, "like Bambu's Strength preset"),
    InfillOption(SOLID, 2, 1.0),
)}

# Your own walls and infill (custom_option): how many walls and how much infill it can have.
# Gyroid only, with the same solid layers as the others: other patterns are stronger one way
# than another, and the check can't tell.
CUSTOM_WALLS = (1, 10)
CUSTOM_PERCENT = (10, 95)
CUSTOM_NOTE = "custom"
# The published tests behind INFILL_EXPONENT went down to 15% infill: below that it's a guess.
TESTED_FROM = 0.15
_CUSTOM_KEY = re.compile(r"custom:(\d{1,3}):(\d{1,3})")


def custom_key(walls: int, percent: int) -> str:
    """The key of your own walls and infill, like "custom:3:20" for 3 walls and 20% infill."""
    return f"custom:{int(walls)}:{int(percent)}"


def custom_option(key) -> InfillOption | None:
    """Your own walls and infill, from its key (see custom_key). None for anything else, and
    for numbers out of range."""
    match = _CUSTOM_KEY.fullmatch(key) if isinstance(key, str) else None
    if match is None:
        return None
    walls, percent = int(match[1]), int(match[2])
    if not (CUSTOM_WALLS[0] <= walls <= CUSTOM_WALLS[1] and CUSTOM_PERCENT[0] <= percent <= CUSTOM_PERCENT[1]):
        return None
    return InfillOption(custom_key(walls, percent), walls, percent / 100.0, CUSTOM_NOTE)


def infill_option(key: str | None) -> InfillOption:
    """The option with this key: one of OPTIONS, or your own (custom_option). Solid for
    anything unknown."""
    if isinstance(key, str):
        option = OPTIONS.get(key) or custom_option(key)
        if option is not None:
            return option
    return OPTIONS[SOLID]


def known_infill(key) -> bool:
    """Whether `key` is one of OPTIONS or your own (custom_option)."""
    return isinstance(key, str) and (key in OPTIONS or custom_option(key) is not None)


def same_option(option: InfillOption) -> InfillOption | None:
    """The one of OPTIONS that prints the same as `option` (your own, say), if there is one."""
    return next((o for o in OPTIONS.values() if o.prints_like(option)), None)


@dataclass(frozen=True, eq=False)
class SolidSpots:
    """Spots where the infill prints solid, around where the part is loaded most (found by
    analysis.solid_spots), so a light print holds without printing all of it heavier. In the
    3MF they're Bambu Studio modifiers set to 100% infill.

    One closed triangle mesh, counter-clockwise seen from outside, in the part's own position
    (as modeled): smooth blobs inside the part. Two are the same if their shapes are."""
    points: np.ndarray     # (n, 3), mm
    triangles: np.ndarray  # (m, 3)

    @cached_property
    def digest(self) -> str:
        """A short fingerprint of the shape, for telling setups apart (analysis.solve_signature)."""
        h = hashlib.sha256(np.round(np.asarray(self.points, dtype=np.float64), 4).astype("<f8").tobytes())
        h.update(np.asarray(self.triangles).astype("<i8").tobytes())
        return h.hexdigest()[:16]

    def __eq__(self, other) -> bool:
        return isinstance(other, SolidSpots) and other.digest == self.digest

    def __hash__(self) -> int:
        return hash(self.digest)

    def __copy__(self) -> SolidSpots:
        return self  # it's never changed, so copies of a setup (for undo, say) can share it

    def __deepcopy__(self, memo) -> SolidSpots:
        return self

    @property
    def volume(self) -> float:
        """mm³"""
        corners = np.asarray(self.points, dtype=np.float64)[np.asarray(self.triangles, dtype=np.int64)]
        return float(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6.0)

    def pieces(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Each blob on its own, as (points, triangles), biggest first."""
        points = np.asarray(self.points, dtype=np.float64)
        triangles = np.asarray(self.triangles, dtype=np.int64)
        if not len(triangles):
            return []
        n = len(points)
        edges = coo_matrix((np.ones(2 * len(triangles)), (np.repeat(triangles[:, 0], 2), triangles[:, 1:].ravel())),
                           shape=(n, n))
        _, blob = connected_components(edges, directed=False)
        pieces = []
        for label in np.unique(blob[triangles[:, 0]]):
            mine = triangles[blob[triangles[:, 0]] == label]
            used, local = np.unique(mine, return_inverse=True)
            pieces.append((points[used], local.reshape(-1, 3)))
        return sorted(pieces, key=lambda piece: -SolidSpots(*piece).volume)

    def record(self) -> dict:
        """What a project file keeps: the mesh, packed and compressed."""
        return {"points": _pack(np.asarray(self.points, dtype="<f8")),
                "triangles": _pack(np.asarray(self.triangles, dtype="<i4"))}

    @classmethod
    def from_record(cls, record) -> SolidSpots | None:
        """Spots saved with record(); None if they can't be read."""
        try:
            points = np.frombuffer(_unpack(record["points"]), dtype="<f8").reshape(-1, 3)
            triangles = np.frombuffer(_unpack(record["triangles"]), dtype="<i4").reshape(-1, 3).astype(np.int64)
        except (KeyError, TypeError, ValueError, zlib.error):
            return None
        if not len(triangles) or triangles.min() < 0 or triangles.max() >= len(points) or not np.isfinite(points).all():
            return None
        return cls(points.astype(np.float64), triangles)


def _pack(values: np.ndarray) -> str:
    return base64.b64encode(zlib.compress(values.tobytes(), 9)).decode("ascii")


def _unpack(text: str) -> bytes:
    return zlib.decompress(base64.b64decode(text, validate=True))


@dataclass
class PrintPlan:
    """How a part prints with one option, in one print direction (see plan_prints)."""
    option: InfillOption
    grams: float
    seconds: float                  # rough, see _layer_seconds
    solid_share: float              # share of the part printed solid: walls and solid layers
    voxel_share: np.ndarray | None  # (ne,) each voxel's share of that, when planned on voxels


def plan_prints(part: Part, up, options, pixel: float, model: VoxelModel | None = None,
                density: float = PLA_BASIC.density, should_stop=None,
                spots: SolidSpots | None = None) -> list[PrintPlan]:
    """How each of `options` prints with `up` pointing up: its weight, a rough print time and
    how much of it is solid. With a voxel `model`, also each voxel's share of solid plastic.

    Each layer is sampled at its middle height on a grid of `pixel` mm squares (about a quarter
    of a voxel). The walls are the squares closer to the layer's outline than the walls reach;
    the solid layers are the squares with open space less than TOP_LAYERS above them or
    BOTTOM_LAYERS below, the way a slicer finds them. With `spots`, the squares inside them
    are solid too (solid infill, as Bambu Studio prints a modifier at 100%). `should_stop()`
    returning True stops it with fem.Stopped."""
    stop = should_stop or (lambda: False)
    options = list(options)
    up = np.asarray(up, dtype=float)
    up = up / np.linalg.norm(up)
    frame = _frame(up)
    points = np.asarray(part.mesh.points, dtype=float)
    triangles = np.asarray(part.mesh.triangles, dtype=np.int64)
    local = points @ frame.T  # across, across, up
    low, high = local.min(axis=0), local.max(axis=0)
    origin = np.array([low[0] - pixel, low[1] - pixel, low[2]])  # a square of room all round
    nu, nv = (np.ceil((high[:2] - origin[:2]) / pixel).astype(np.int64) + 1).tolist()
    n_layers = max(int(np.ceil((high[2] - low[2]) / LAYER_HEIGHT - 1e-6)), 1)
    levels = low[2] + (np.arange(n_layers) + 0.5) * LAYER_HEIGHT
    layers = _Layers(local, triangles, origin, pixel, nu, nv, n_layers)
    spot_layers = None
    if spots is not None and len(spots.triangles):
        spot_layers = _Layers(np.asarray(spots.points, dtype=float) @ frame.T, np.asarray(spots.triangles, dtype=np.int64),
                              origin, pixel, nu, nv, n_layers)
    ends, _, level = layer_crossings(points, triangles, local[:, 2], levels)
    outline = np.bincount(level, weights=np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1), minlength=n_layers)
    across_u = origin[0] + (np.arange(nu) + 0.5) * pixel
    across_v = origin[1] + (np.arange(nv) + 0.5) * pixel
    tally = _VoxelTally(model, len(options)) if model is not None else None
    area = pixel * pixel
    inside_count = 0
    solid_count = np.zeros(len(options))
    seconds = np.zeros(len(options))

    for k in range(n_layers):
        if stop():
            from .fem import Stopped  # here, so the setup code doesn't load the solver
            raise Stopped()
        mask = layers.get(k)
        rows = np.flatnonzero(mask.any(axis=1))
        if len(rows):
            cols = np.flatnonzero(mask.any(axis=0))
            r0, c0 = int(rows[0]) - 1, int(cols[0]) - 1  # the grid's border squares are all outside
            window = (slice(r0, int(rows[-1]) + 2), slice(c0, int(cols[-1]) + 2))
            inside = mask[window]

            def all_of(others, window=window, inside=inside):
                together = np.ones_like(inside)
                for other in others:
                    together &= other[window] if other is not None else False
                return together

            above = [layers.get(k + t) for t in range(1, TOP_LAYERS + 1)]
            skin = inside & ~(all_of(above) & all_of(layers.get(k - t) for t in range(1, BOTTOM_LAYERS + 1)))
            exposed = inside & ~all_of(above[:1])  # nothing on top: the top surface
            depth = ndimage.distance_transform_edt(inside, sampling=pixel) - pixel / 2  # in from the outline
            inside_count += int(inside.sum())
            if tally is not None:
                ii, jj = np.nonzero(inside)
                squares = (np.outer(across_u[ii + r0], frame[0]) + np.outer(across_v[jj + c0], frame[1])
                           + levels[k] * frame[2])
                tally.layer(squares)
            in_spot = spot_layers.get(k)[window] & inside if spot_layers is not None else None
            for i, option in enumerate(options):
                wall = inside & (depth < option.wall_thickness)
                solid = inside if option.solid else wall | skin
                rest = inside & ~wall & ~skin  # the infill
                filled = 0.0  # mm² of it printed solid in the spots
                if in_spot is not None and not option.solid:
                    solid = solid | in_spot
                    filled = float((rest & in_spot).sum()) * area
                solid_count[i] += int(solid.sum())
                if tally is not None:
                    tally.add(i, solid[ii, jj])
                seconds[i] += _layer_seconds(
                    option, float(outline[k]), wall.sum() * area, (exposed & ~wall).sum() * area,
                    (skin & ~wall & ~exposed).sum() * area + filled, rest.sum() * area - filled, first=k == 0)
        layers.forget(k + 1 - BOTTOM_LAYERS)
        if spot_layers is not None:
            spot_layers.forget(k + 1)

    shares = tally.shares() if tally is not None else [None] * len(options)
    plans = []
    for i, option in enumerate(options):
        solid_share = solid_count[i] / inside_count if inside_count else 1.0
        plastic = solid_share + (1.0 - solid_share) * min(option.density, 1.0)
        plans.append(PrintPlan(option, part.volume * plastic * density / 1000.0, float(seconds[i]),
                               float(solid_share), shares[i]))
    return plans


def layer_crossings(points, triangles, heights, levels) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the triangles cross the rising `levels` of `heights`: the ends of one straight
    piece per triangle and level it crosses, (n, 2, 3), the triangle of each and the level of
    each (an index into `levels`)."""
    h = heights[triangles]
    first = np.searchsorted(levels, h.min(axis=1), side="left")  # each crosses lowest <= level < highest
    count = np.maximum(np.searchsorted(levels, h.max(axis=1), side="left") - first, 0)
    owner = np.repeat(np.arange(len(triangles)), count)
    which = first[owner] + np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)
    level = levels[which]
    h = h[owner]
    corners = points[triangles[owner]]
    start, end = np.array([0, 1, 2]), np.array([1, 2, 0])  # the three edges
    above = h > level[:, None]
    crossed = above[:, start] != above[:, end]  # two of the three edges, for every piece
    rise = np.where(crossed, h[:, end] - h[:, start], 1.0)
    t = np.where(crossed, (level[:, None] - h[:, start]) / rise, 0.0)
    spots = corners[:, start] + t[..., None] * (corners[:, end] - corners[:, start])
    return spots[crossed].reshape(-1, 2, 3), owner, which


def _frame(up: np.ndarray) -> np.ndarray:
    """(3, 3): rows are two level directions and `up`, square to each other. The first runs
    along the model's axis most across `up`, so for the six sides the squares line up with
    the voxels."""
    axis = np.zeros(3)
    axis[int(np.argmin(np.abs(up)))] = 1.0
    first = axis - np.dot(axis, up) * up
    first /= np.linalg.norm(first)
    return np.array([first, np.cross(up, first), up])


class _Layers:
    """The part's layers, bottom up: which squares of each are inside the part, from rays
    straight up through the middle of each square, at each layer's middle height."""

    def __init__(self, local, triangles, origin, pixel, nu, nv, n_layers):
        i, j, depth = _ray_crossings(local, triangles, origin, pixel, nu, nv, 2)
        ray = i * nv + j
        size = nu * nv
        good = np.bincount(ray, minlength=size) % 2 == 0  # an odd count: the ray grazed an edge
        use = good[ray]
        # A crossing at depth d flips inside and outside for every layer whose middle is above it.
        slot = np.clip(np.ceil(depth[use] / LAYER_HEIGHT - 0.5), 0, n_layers).astype(np.int64)
        order = np.argsort(slot, kind="stable")
        self._rays = ray[use][order]
        self._starts = np.searchsorted(slot[order], np.arange(n_layers + 1))
        self._bad = np.flatnonzero(~good)
        self._stand_in = np.clip(np.where(self._bad % nv > 0, self._bad - 1, self._bad + 1), 0, size - 1)
        self._state = np.zeros(size, dtype=np.uint8)
        self._shape = (nu, nv)
        self.n = n_layers
        self._next = 0
        self._kept: dict[int, np.ndarray] = {}

    def get(self, k: int) -> np.ndarray | None:
        """Layer k's squares, True inside the part; None for layers below or above it."""
        if not 0 <= k < self.n:
            return None
        while self._next <= k:
            flips = self._rays[self._starts[self._next]:self._starts[self._next + 1]]
            np.bitwise_xor.at(self._state, flips, 1)
            mask = self._state.astype(bool)
            mask[self._bad] = mask[self._stand_in]  # a grazing ray takes its neighbour's answer
            self._kept[self._next] = mask.reshape(self._shape)
            self._next += 1
        return self._kept[k]

    def forget(self, below: int) -> None:
        """Layers under `below` won't be asked for again."""
        for k in [k for k in self._kept if k < below]:
            del self._kept[k]


class _VoxelTally:
    """Counts the layer squares that land in each voxel, and how many of those each option
    prints solid."""
    FLUSH = 4_000_000  # squares to collect before counting them up

    def __init__(self, model: VoxelModel, n_options: int):
        self.model = model
        self.lookup = model._element_lookup()
        self.count = np.zeros(model.n_elements)
        self.solid = np.zeros((n_options, model.n_elements))
        self._elements: list[np.ndarray] = []
        self._solid: list[list[np.ndarray]] = [[] for _ in range(n_options)]
        self._keep = np.zeros(0, dtype=bool)
        self._pending = 0

    def layer(self, spots: np.ndarray) -> None:
        """The squares of a layer that are inside the part, as points in the model."""
        g = np.floor((spots - self.model.origin) / self.model.h).astype(np.int64)
        within = np.all((g >= 0) & (g < np.array(self.model.shape)), axis=1)
        element = np.full(len(spots), -1, dtype=np.int64)
        element[within] = self.lookup[tuple(g[within].T)]
        self._keep = element >= 0  # squares in voxels that were left out (or a hair outside them) don't count
        self._elements.append(element[self._keep])
        self._pending += int(self._keep.sum())

    def add(self, option: int, solid: np.ndarray) -> None:
        """Which of the last layer's squares (in the order given to `layer`) are solid with an option."""
        self._solid[option].append(solid[self._keep])
        if option == len(self._solid) - 1 and self._pending >= self.FLUSH:
            self._flush()

    def shares(self) -> list[np.ndarray]:
        """Each voxel's share of solid plastic, for each option. A voxel no square landed in is
        a sliver at the surface: it's counted solid, as the walls are."""
        self._flush()
        with np.errstate(invalid="ignore", divide="ignore"):
            return [np.where(self.count > 0, solid / self.count, 1.0) for solid in self.solid]

    def _flush(self) -> None:
        if not self._elements:
            return
        elements = np.concatenate(self._elements)
        n = self.model.n_elements
        self.count += np.bincount(elements, minlength=n)
        for i, pieces in enumerate(self._solid):
            if pieces:
                self.solid[i] += np.bincount(elements, weights=np.concatenate(pieces).astype(float), minlength=n)
        self._elements = []
        self._solid = [[] for _ in self._solid]
        self._pending = 0


def _layer_seconds(option: InfillOption, outline: float, wall: float, top: float, skin: float, rest: float,
                   first: bool = False) -> float:
    """A rough time for one layer, from the areas (mm²) of its walls, its top surface, its other
    solid layers and the rest (the infill, or solid infill when it's printed solid), and the
    length of its outline: each kind of line at its own speed, slowed by starting and
    stopping (each wall a loop of the outline, the other lines across the layer)."""
    outer = min(outline, wall / (OUTER_WALL - SQUISH))
    inner = max(wall - outer * (OUTER_WALL - SQUISH), 0.0) / (INNER_WALL - SQUISH)
    top_lines = top / (SOLID_LINE - SQUISH)
    solid_lines = (skin + (rest if option.solid else 0.0)) / (SOLID_LINE - SQUISH)
    sparse_lines = 0.0 if option.solid else rest * option.density / (SPARSE_LINE - SQUISH)
    loop = max(outline, 1.0)
    chord = float(np.clip(math.pi * (top + skin + rest) / outline, 1.0, 200.0)) if outline > 0 else 10.0  # average line
    if first:
        walls_speed, rest_speed, accel = FIRST_LAYER
        t = (_lines(outer + inner, loop, walls_speed, accel)
             + _lines(top_lines + solid_lines + sparse_lines, chord, rest_speed, accel))
    else:
        t = (_lines(outer, loop, *_speed("outer", OUTER_WALL)) + _lines(inner, loop, *_speed("inner", INNER_WALL))
             + _lines(top_lines, chord, *_speed("top", SOLID_LINE))
             + _lines(solid_lines, chord, *_speed("solid", SOLID_LINE))
             + GYROID_SLOWER * _lines(sparse_lines, chord, *_speed("sparse", SPARSE_LINE)))
    return max(t + LAYER_CHANGE, MIN_LAYER_TIME)


def _speed(kind: str, width: float) -> tuple[float, float]:
    """The speed and acceleration of a kind of line, slowed to what the filament can melt."""
    speed, accel = SPEEDS[kind]
    return min(speed, MAX_FLOW / ((width - SQUISH) * LAYER_HEIGHT)), accel


def _lines(length: float, line: float, speed: float, accel: float) -> float:
    """Time to print `length` mm as lines `line` mm long, each starting and ending at a stop."""
    if length <= 0:
        return 0.0
    if line >= speed * speed / accel:
        each = line / speed + speed / accel
    else:  # too short to get up to speed
        each = 2.0 * math.sqrt(line / accel)
    return length / line * each
