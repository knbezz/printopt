"""Colors and 3D symbols that show the setup on the part, and the lines where its layers meet."""

from __future__ import annotations

import numpy as np
import pyvista as pv

from .geometry import Part
from .infill import LAYER_HEIGHT, layer_crossings
from .project import (
    LOAD_KINDS, SUPPORT_KINDS, ZONE_KINDS, Setup, bolt_hold, describe_load, load_direction, torque_axis,
)

ROLE_COLORS = {
    "fixed": (46, 160, 90),
    "bolted": (20, 160, 165),
    "rests": (70, 120, 205),
    "load": (222, 84, 72),
    "smooth": (150, 105, 220),
    "infill": (208, 74, 160),
}
SYMBOL_COLOR = "#c8231b"
ARROW_LENGTH = 0.22  # of the part's diagonal
LAYER_STEPS = (1, 2, 5, 10, 25, 50, 100, 250)  # layers from one line to the next: 0.2, 0.4, 1, 2, 5 mm...
MOST_LAYER_LINES = 60  # along the part's longest side
SEAM_NUDGE = 0.01    # mm each layer line is drawn under its seam, see layer_lines


def feature_colors(part: Part, setup: Setup, case_index: int, base) -> np.ndarray:
    """One RGB color per feature. When a face has several roles, supports win over loads,
    and loads over infill areas and smooth faces."""
    colors = np.tile(np.asarray(base, dtype=np.uint8), (len(part.features), 1))

    def paint(ids, role):
        if ids:
            colors[list(ids)] = ROLE_COLORS[role]

    for kind in ("smooth", "infill"):
        for zone in setup.zones:
            if zone.kind == kind:
                paint(zone.features, kind)
    if 0 <= case_index < len(setup.cases):
        for load in setup.cases[case_index].loads:
            paint(load.features, "load")
    for support in setup.supports:
        paint(support.features, support.kind)
    return colors


def roles_of(feature: int, part: Part, setup: Setup, case_index: int) -> list[str]:
    """Short descriptions of what a feature is used for, for the status bar."""
    roles = [SUPPORT_KINDS[s.kind] for s in setup.supports if feature in s.features]
    if 0 <= case_index < len(setup.cases):
        roles += [describe_load(load, part).split(":")[0] for load in setup.cases[case_index].loads
                  if feature in load.features]
    roles += [ZONE_KINDS[z.kind] for z in setup.zones if feature in z.features]
    return roles


def symbols(part: Part, setup: Setup, case_index: int) -> list[tuple[pv.PolyData, str]]:
    """Arrows for forces and bolt loads, and curved arrows for torques, in one load case."""
    if not 0 <= case_index < len(setup.cases):
        return []
    size = float(np.linalg.norm(part.size))
    length = ARROW_LENGTH * size
    out = []
    for load in setup.cases[case_index].loads:
        if load.kind not in LOAD_KINDS or not load.features:
            continue
        if load.kind == "force":
            direction = load_direction(load, part, setup)
            for index in load.features:
                feature = part.features[index]
                normal = feature.mean_normal if feature.mean_normal is not None else np.zeros(3)
                if direction is None:  # into or out of each face
                    if np.linalg.norm(normal) < 0.5:
                        continue
                    d = -normal if load.direction == "into" else normal
                else:
                    d = direction
                out.append((_surface_arrow(feature.center, d, normal, length), SYMBOL_COLOR))
        elif load.kind == "bolt":
            hole = part.features[load.features[0]]
            out.append((_arrow(hole.end_center(), load_direction(load, part, setup), length), SYMBOL_COLOR))
        elif load.kind == "torque":
            out.extend((mesh, SYMBOL_COLOR) for mesh in _torque_symbol(part, load, size))
    return out


def _arrow(start, direction, length) -> pv.PolyData:
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    return pv.Arrow(start=start, direction=d, scale=length, tip_length=0.28, tip_radius=0.09, shaft_radius=0.03)


def _surface_arrow(point, direction, normal, length) -> pv.PolyData:
    """A force on a surface: an arrow pushing in ends at the surface, one pulling away starts there."""
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    has_normal = np.linalg.norm(normal) > 0.5
    pushes = float(np.dot(d, normal)) < -1e-6 if has_normal else True
    lift = normal * 0.02 * length if has_normal else 0.0  # keep it from hiding in the surface
    start = (point - d * length if pushes else point) + lift
    return _arrow(start, d, length)


def _torque_symbol(part: Part, load, size: float) -> list[pv.PolyData]:
    """A three-quarter circle with an arrowhead, turning the way the torque twists."""
    feature = part.features[load.features[0]]
    axis = torque_axis(load, part)
    if feature.kind in ("hole", "pin"):
        center = feature.end_center() + feature.axis_dir * 0.02 * size
        radius = max(0.9 * feature.diameter, 0.06 * size)
    else:
        center = feature.center + feature.mean_normal * 0.02 * size
        radius = 0.1 * size
    u = np.cross(axis, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(axis, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)  # u, v, axis are right-handed, so going from u to v turns positively
    theta = np.linspace(0.0, 1.5 * np.pi, 60)
    points = center + radius * (np.outer(np.cos(theta), u) + np.outer(np.sin(theta), v))
    arc = pv.Spline(points, 60).tube(radius=0.012 * size)
    tangent = -np.sin(theta[-1]) * u + np.cos(theta[-1]) * v
    head_length = 0.06 * size
    head = pv.Cone(center=points[-1] + tangent * head_length / 2, direction=tangent,
                   height=head_length, radius=0.028 * size, resolution=24)
    return [arc, head]


def held_areas(part: Part, setup: Setup) -> pv.PolyData | None:
    """The surfaces the supports hold, drawn over the stress map: the support faces and, for
    bolted holes, the rings under the bolt heads and washers (exact circles, see
    project.bolt_hold)."""
    from .analysis import WASHER  # here, so drawing the setup doesn't need the analysis code

    ids: set[int] = set()
    rings = []
    for support in setup.supports:
        if support.kind != "bolted":
            ids.update(support.features)
            continue
        for index in support.features:
            hole = part.features[index]
            hold = bolt_hold(part, setup, hole) if hole.kind == "hole" and hole.axial_range else None
            if hold is None or hold.wall:
                ids.add(index)
            rings += [(hole, end) for end in (hold.heads if hold is not None else ())]
    pieces = []
    triangles = part.mesh.triangles[np.isin(part.feature_of_triangle(), sorted(ids))]
    if len(triangles):
        faces = np.hstack([np.full((len(triangles), 1), 3), triangles]).ravel()
        pieces.append(pv.PolyData(part.mesh.points, faces).clean())
    for hole, end in rings:
        center = hole.axis_point + end * hole.axis_dir
        pieces.append(pv.Disc(center=center, inner=hole.diameter / 2, outer=WASHER * hole.diameter,
                              normal=hole.axis_dir, r_res=1, c_res=96).triangulate())
    return pv.merge(pieces) if pieces else None


def layer_spacing(part: Part) -> float:
    """How far apart the layer lines are drawn (mm). Real layers are too close together to tell
    apart on screen, so it's every few: a round number, with at most MOST_LAYER_LINES along the
    part's longest side. It's the same whichever way the part is printed, so the print
    directions compare."""
    longest = float(np.max(part.size))
    steps = [n for n in LAYER_STEPS if longest / (n * LAYER_HEIGHT) <= MOST_LAYER_LINES + 1e-6]
    return round((steps[0] if steps else LAYER_STEPS[-1]) * LAYER_HEIGHT, 6)


def layer_note(spacing: float) -> str:
    """What the 3D view says about the layer lines, like "Layer lines every 1 mm (every 5th layer)"."""
    n = round(spacing / LAYER_HEIGHT)
    every = "every layer" if n == 1 else f"every {_ordinal(n)} layer"
    return f"Layer lines every {spacing:g} mm ({every})"


def _ordinal(n: int) -> str:
    if n % 100 in (11, 12, 13):
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def layer_lines(part: Part, up, spacing: float) -> pv.PolyData | None:
    """Lines around the part where its layers meet, every `spacing` mm up from the bed, when
    printed with `up` up; None when it's too low for any. Each is drawn a hair under its seam,
    so a flat face lying right at a seam isn't cut along its own plane. The cell data
    "triangle" says which of the part's triangles each piece of line lies on."""
    up = np.asarray(up, dtype=float)
    up = up / np.linalg.norm(up)
    points = np.asarray(part.mesh.points, dtype=float)
    triangles = np.asarray(part.mesh.triangles, dtype=np.int64)
    heights = points @ up
    low, high = float(heights.min()), float(heights.max())
    seams = low + spacing * np.arange(1, int((high - low) / spacing) + 1)
    levels = seams[seams < high - LAYER_HEIGHT / 2] - SEAM_NUDGE  # not the top: that's a face, not a seam
    if not len(levels) or not len(triangles):
        return None
    ends, owners, _ = layer_crossings(points, triangles, heights, levels)
    if not len(ends):
        return None
    pairs = np.arange(2 * len(ends)).reshape(-1, 2)
    lines = pv.PolyData(ends.reshape(-1, 3), lines=np.hstack([np.full((len(pairs), 1), 2), pairs]).ravel())
    lines.cell_data["triangle"] = owners
    return lines
