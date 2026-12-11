"""Colors and 3D symbols that show the setup on the part, and the lines where its layers meet."""

from __future__ import annotations

import numpy as np
import pyvista as pv
from scipy import sparse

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
    "keep_in": (190, 150, 70),
    "infill": (208, 74, 160),
}
SYMBOL_COLOR = "#c8231b"
ARROW_LENGTH = 0.22  # of the part's diagonal
COLOR_BLUR = 4       # rounds of averaging the stress colors on a finished shape (about a voxel wide)
LAYER_STEPS = (1, 2, 5, 10, 25, 50, 100, 250)  # layers from one line to the next: 0.2, 0.4, 1, 2, 5 mm...
MOST_LAYER_LINES = 60  # along the part's longest side
SEAM_NUDGE = 0.01    # mm each layer line is drawn under its seam, see layer_lines


def feature_colors(part: Part, setup: Setup, case_index: int, base) -> np.ndarray:
    """One RGB color per feature. When a face has several roles, supports win over loads,
    and loads over infill areas, smooth and keep-in."""
    colors = np.tile(np.asarray(base, dtype=np.uint8), (len(part.features), 1))

    def paint(ids, role):
        if ids:
            colors[list(ids)] = ROLE_COLORS[role]

    for kind in ("keep_in", "smooth", "infill"):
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


def design_surface(model, values, smooth: bool = True) -> pv.PolyData:
    """The surface of a shape on a voxel grid (a voxels.VoxelModel): where the voxels'
    `values` (0 to 1, times how full each voxel is) cross one half. Smoothing takes off the
    voxels' stair steps without shrinking the shape."""
    dense = np.zeros(np.array(model.shape) + 2)  # a layer of empty voxels all round closes the surface
    dense[tuple(model.elements.T + 1)] = np.clip(values, 0.0, 1.0) * model.fill
    grid = pv.ImageData(dimensions=dense.shape, spacing=(model.h,) * 3, origin=model.origin - 0.5 * model.h)
    grid.point_data["v"] = dense.ravel(order="F")
    surface = grid.contour([0.5], scalars="v", method="flying_edges")
    surface.point_data.clear()
    if smooth and surface.n_points:
        surface = surface.smooth_taubin(n_iter=30, pass_band=0.05)
    return surface


def split_held(surface: pv.PolyData, part: Part, setup: Setup,
               tolerance: float) -> tuple[pv.PolyData, np.ndarray]:
    """A surface (an optimized shape, say) cut along the edges of what the supports hold (see
    held_areas), and which of its points are on the held side: those lying on a held area to
    within `tolerance` mm. Since the cut follows the edges themselves rather than the
    surface's triangles, the rings under bolt heads come out round when drawn gray."""
    areas = held_areas(part, setup)
    none = np.zeros(surface.n_points, dtype=bool)
    if areas is None or surface.n_points == 0:
        return surface, none
    points = np.asarray(surface.points)
    near = np.abs(np.asarray(surface.compute_implicit_distance(areas)["implicit_distance"]))
    candidates = np.nonzero(near <= tolerance)[0]
    if len(candidates) == 0:
        return surface, none
    edges = areas.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False,
                                        non_manifold_edges=False)
    to_edge = np.full(len(candidates), 10.0 * tolerance)
    if edges.n_cells:
        _, closest = edges.find_closest_cell(points[candidates], return_closest_point=True)
        to_edge = np.minimum(np.linalg.norm(points[candidates] - closest, axis=1), to_edge)
    # A point is on a held area when its nearest spot there lies inside it rather than on its
    # edge. Counting the distance to the edge as negative there makes a signed distance that
    # crosses zero right at the edge, so cutting where it does follows the edge closely.
    side = near.copy()
    inside = near[candidates] < to_edge - 1e-6
    side[candidates[inside]] = -to_edge[inside]
    marked = surface.copy()
    marked.point_data["side"] = side
    free = marked.clip_scalar(scalars="side", value=0.0, invert=False)  # keeps what's above the value
    held = marked.clip_scalar(scalars="side", value=0.0, invert=True)   # keeps what's below
    cut = pv.merge([free, held], merge_points=False)  # keeps the order: free points, then held
    cut.point_data.clear()
    return cut, np.r_[np.zeros(free.n_points, dtype=bool), np.ones(held.n_points, dtype=bool)]


def finished_surface(points: np.ndarray, triangles: np.ndarray, part: Part, setup: Setup,
                     tolerance: float) -> tuple[pv.PolyData, np.ndarray]:
    """A finished shape (see output.FinishedShape) for drawing with the stress colors: faces
    kept from the CAD part can be big triangles, so they're cut smaller first and the colors
    can change across them (as on the Print tab). Then split_held."""
    faces = np.hstack([np.full((len(triangles), 1), 3), triangles]).ravel()
    surface = pv.PolyData(np.asarray(points, dtype=float), faces)
    surface = surface.subdivide_adaptive(max_edge_len=float(np.linalg.norm(part.size)) / 100)
    return split_held(surface, part, setup, tolerance)


def surface_blur(surface: pv.PolyData) -> sparse.csr_matrix:
    """A matrix that evens out values over a surface: each point gets the average of itself
    and its neighbours (see evened_colors)."""
    triangles = surface.triangulate().faces.reshape(-1, 4)[:, 1:]  # same points, polygons split
    edges = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    n = surface.n_points
    links = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    links = ((links + links.T) > 0).astype(float) + sparse.identity(n, format="csr")
    return (sparse.diags(1.0 / np.asarray(links.sum(axis=1)).ravel()) @ links).tocsr()


def evened_colors(blur: sparse.csr_matrix, values: np.ndarray, points: np.ndarray, spot=None,
                  reach: float = 0.0, rounds: int = COLOR_BLUR) -> np.ndarray:
    """The stress colors on a finished shape (`values`, one per point) averaged with their
    neighbours `rounds` times using `blur` (see surface_blur). This takes out the stair
    steps of the voxels that its smooth surface cuts across. NaN (held) stays NaN and
    isn't averaged in.

    Averaging also lowers narrow peaks, so some points keep their own value where it's
    higher: those within `reach` of the weakest `spot` (fading out by twice that), so the
    spot shows the number its label gives, and those over 100%, so a spot that's too weak
    stays red."""
    values = np.asarray(values, dtype=float)
    known = np.isfinite(values)
    own = np.where(known, values, 0.0)
    mask = known.astype(float)
    norm = blur @ mask
    x = own
    for _ in range(rounds):
        x = np.divide(blur @ (x * mask), norm, out=np.zeros_like(x), where=norm > 1e-12)
    keep = (own > 100.0).astype(float)
    if spot is not None and reach > 0:
        distance = np.linalg.norm(np.asarray(points, dtype=float) - np.asarray(spot, dtype=float), axis=1)
        keep = np.maximum(keep, np.clip(2.0 - distance / reach, 0.0, 1.0))
    x += keep * np.maximum(own - x, 0.0)
    return np.where(known, x, np.nan)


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
