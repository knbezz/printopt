"""Parts from triangle meshes. Lengths in mm.

STL, 3MF, OBJ, PLY and AMF files hold only triangles, no CAD faces, so this works them out:

1. Cleaning (clean_bodies): corners at the same spot are joined, triangles that collapse or
   repeat are dropped, and each piece's triangles are turned to face out. Small holes in the
   surface are closed; a big opening means it's a surface, not a solid. Then the pieces: one
   inside another is a hollow in it, pieces that overlap are joined into one (manifold3d),
   and every piece left is a body of its own.
2. Faces (mesh_part), so a click selects a whole hole or flat as with a STEP file:
   - holes, pins and rounded edges: strips of triangles side by side along one axis, with
     all their corners on one circle (CAD programs put the corners on the true surface, so
     the size comes out right);
   - flat faces: triangles in one plane, bordered by sharp edges or much bigger than the
     facets beside them;
   - the rest: areas of triangles between sharp edges.
   Then the same rules as for a STEP file (geometry._group_features): the pieces of one hole
   are one feature, and a cylinder going less than three quarters round is a fillet.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .geometry import _FULL_TURN, FaceInfo, Part, TriMesh, _canonical, _coaxial_groups, _group_features

COPLANAR = math.radians(0.5)   # triangles turned less than this from each other lie in one plane
STRIP = math.radians(46.0)     # the strips of a hole or pin turn at most this much from each other (8 sides)
SHARP = math.radians(20.0)     # an edge turning more than this is a border between faces
# How far from the axis a hole's edges and its triangles' sides may turn. CAD programs mesh a
# hole with its sides exactly along the axis; a sculpted or scanned shape only roughly.
PARALLEL = math.radians(0.1)
BIGGER = 4.0         # a flat face with smooth borders is at least this much bigger than the facets beside it
# A rounded edge (less than a full turn) goes at least this far round, and holes, pins and
# rounded edges are at least this big. Smaller ones are details of a sculpted shape, or a
# curved surface's own facets, not edges anyone rounded.
MIN_SWEEP = math.radians(20.0)
MIN_RADIUS = 0.25
ROUND_LENGTH = 1.0   # a rounded edge runs along its axis at least as far as round (shorter: a facet of a curved surface)
MANY_FACES = 1500    # more faces than this: it was sculpted or scanned, not made in CAD
HOLE_LIMIT = 0.05    # holes taking more than this share of the surface aren't closed: it isn't a solid
SMALL_OPEN = 0.02    # open pieces with less than this share of the file's surface are left out (a solid is left)
LOOSE = 4            # pieces of fewer triangles than this are loose bits, left out
SAMPLES = 16         # corners of a piece tested to tell whether it's inside another
MAX_PIECES = 200     # past this many pieces, they aren't compared with each other
MAX_BODIES = 100     # bodies listed from one file at most


@dataclass
class MeshBody:
    """One solid body of a mesh: its triangles face out, and it's closed unless `problem` says why not."""
    points: np.ndarray
    triangles: np.ndarray
    volume: float
    notes: list[str] = field(default_factory=list)
    problem: str | None = None

    @property
    def size(self) -> np.ndarray:
        return np.ptp(self.points, axis=0) if len(self.points) else np.zeros(3)


# ---------------------------------------------------------------- cleaning

def clean_bodies(corners: np.ndarray) -> list[MeshBody]:
    """The solid bodies in loose triangles ((m, 3, 3) corners in mm, as a file lists them),
    largest first."""
    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 3, 3)
    corners = corners[np.isfinite(corners).all(axis=(1, 2))]
    if not len(corners):
        raise ValueError("The file has no triangles in it.")
    points, triangles = _joined(corners)
    triangles = _tidied(triangles)
    if not len(triangles):
        raise ValueError("The file's triangles all collapse to lines or points.")
    piece = _pieces(triangles, len(points))
    sizes = np.bincount(piece)
    loose = sizes[piece] < LOOSE
    loose_count = int(loose.sum())
    if loose.all():
        raise ValueError("The file has only a few loose triangles, no solid.")
    triangles, piece = triangles[~loose], np.unique(piece[~loose], return_inverse=True)[1].reshape(-1)
    triangles, flipped = _turned(triangles, len(points), piece)
    c = points[triangles]
    piece_surface = np.bincount(piece, weights=np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1) / 2)

    # Close each piece's small holes and turn it to face out.
    points_list = [points]
    total = len(points)
    shells = []
    for k in range(piece.max() + 1):
        own = np.nonzero(piece == k)[0]
        tris, was_flipped = triangles[own], flipped[own]
        new_points, fill, holes, problem = _closed(np.vstack(points_list) if len(points_list) > 1 else points,
                                                   tris, total)
        if len(new_points):
            points_list.append(new_points)
            total += len(new_points)
        all_points = np.vstack(points_list) if len(points_list) > 1 else points
        if len(fill):
            tris = np.vstack([tris, fill])
            was_flipped = np.r_[was_flipped, np.zeros(len(fill), dtype=bool)]
        volume = _volume(all_points, tris)
        if volume < 0:
            tris, was_flipped, volume = tris[:, [0, 2, 1]], ~was_flipped, -volume
        shells.append(_Shell(tris, volume, holes, int(was_flipped[:len(own)].sum()), len(own), problem,
                             surface=float(piece_surface[k])))
    points = np.vstack(points_list) if len(points_list) > 1 else points
    # Small open bits (a detail that wasn't closed off) are left out, as long as a solid is left.
    small = [s.problem is not None and s.surface < SMALL_OPEN * piece_surface.sum() for s in shells]
    open_left_out = sum(small) if not all(s.problem is not None for s in shells) else 0
    if open_left_out:
        shells = [s for s, left_out in zip(shells, small) if not left_out]

    bodies = [_body(points, shells, group) for group in _grouped(points, shells)]
    bodies.sort(key=lambda b: (b.problem is not None, -b.volume))  # those that can't be opened last
    if loose_count and bodies:
        bodies[0].notes.append(f"Left out {_count(loose_count, 'loose triangle')}.")
    if open_left_out and bodies:
        bodies[0].notes.append(f"Left out {_count(open_left_out, 'small piece')} that "
                               f"{'isn' if open_left_out == 1 else 'aren'}'t closed.")
    return bodies[:MAX_BODIES]


@dataclass
class _Shell:
    triangles: np.ndarray
    volume: float
    holes: int        # small holes closed
    flipped: int      # triangles turned to face out
    count: int        # triangles as the file had them
    problem: str | None
    void: bool = False
    surface: float = 0.0


def _joined(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points and triangles from loose triangle corners: corners at the same spot (to within
    a hair, for rounding in the file) are one point."""
    points, inverse = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
    triangles = inverse.reshape(-1, 3)
    size = float(np.ptp(points, axis=0).max())
    pairs = cKDTree(points).query_pairs(max(1e-6 * size, 1e-9), output_type="ndarray")
    if len(pairs):
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points),) * 2)
        _, group = connected_components(graph, directed=False)
        _, first, inverse = np.unique(group, return_index=True, return_inverse=True)
        points, triangles = points[first], inverse.reshape(-1)[triangles]
    return points, triangles


def _tidied(triangles: np.ndarray) -> np.ndarray:
    """Without triangles that collapse, or that repeat: the same triangle twice facing the same
    way is kept once; facing opposite ways it's an inside wall, and both go."""
    a, b, c = triangles.T
    triangles = triangles[(a != b) & (b != c) & (c != a)]
    key = np.sort(triangles, axis=1)
    _, first, inverse, counts = np.unique(key, axis=0, return_index=True, return_inverse=True, return_counts=True)
    if counts.max(initial=0) <= 1:
        return triangles
    facing = np.bincount(inverse.reshape(-1), weights=_parity(triangles))
    keep = np.zeros(len(triangles), dtype=bool)
    keep[first[np.abs(facing) == counts]] = True
    return triangles[keep]


def _parity(triangles: np.ndarray) -> np.ndarray:
    """+1 for a triangle whose corners run in increasing order (turned), -1 the other way."""
    a, b, c = triangles.T
    low = np.minimum(np.minimum(a, b), c)
    second = np.where(a == low, b, np.where(b == low, c, a))
    third = np.where(a == low, c, np.where(b == low, a, b))
    return np.where(second < third, 1.0, -1.0)


def _edge_table(triangles: np.ndarray, n_points: int):
    """The triangles' edges: `half` (3m, 2) each triangle's three edges in its own direction
    (edge h belongs to triangle h // 3), `order` sorting them so the same edge's are together,
    and where each edge starts in that order and how many triangles share it."""
    half = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    key = np.minimum(half[:, 0], half[:, 1]) * np.int64(n_points) + np.maximum(half[:, 0], half[:, 1])
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    starts = np.r_[0, np.nonzero(np.diff(sorted_key))[0] + 1]
    counts = np.diff(np.r_[starts, len(key)])
    return half, order, starts, counts


def _pieces(triangles: np.ndarray, n_points: int) -> np.ndarray:
    """Which separate piece each triangle is in (triangles sharing an edge are in one)."""
    half, order, starts, counts = _edge_table(triangles, n_points)
    key_of = np.repeat(np.arange(len(starts)), counts)
    same = key_of[1:] == key_of[:-1]
    t1, t2 = order[:-1][same] // 3, order[1:][same] // 3
    return _components(len(triangles), t1, t2)


def _components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def _turned(triangles: np.ndarray, n_points: int, piece: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The triangles turned to face the same way as their neighbours, and which were turned.
    Two triangles sharing an edge face the same way when they run along it in opposite directions."""
    half, order, starts, counts = _edge_table(triangles, n_points)
    two = counts == 2
    h1, h2 = order[starts[two]], order[starts[two] + 1]
    t1, t2 = h1 // 3, h2 // 3
    agree = half[h1, 0] != half[h2, 0]
    n = len(triangles)
    # Each triangle twice, as it is and turned; a neighbour that agrees links the same versions.
    rows = np.r_[t1, t1 + n]
    cols = np.r_[np.where(agree, t2, t2 + n), np.where(agree, t2 + n, t2)]
    label = _components(2 * n, rows, cols)
    region = _components(n, t1, t2)
    _, seed = np.unique(region, return_index=True)
    flip = label[:n] != label[seed[region]]
    triangles = triangles.copy()
    triangles[flip] = triangles[flip][:, [0, 2, 1]]
    return triangles, flip


def _volume(points: np.ndarray, triangles: np.ndarray) -> float:
    """Signed volume inside a closed surface (positive when its triangles face out)."""
    p = points[triangles] - points[triangles].reshape(-1, 3).mean(axis=0)
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0)


def _closed(points: np.ndarray, triangles: np.ndarray, first_new: int):
    """Close a piece's small holes. Returns new points (numbered from `first_new`), the
    triangles that close the holes, how many holes were closed, and why it can't be closed
    (or None)."""
    half, order, starts, counts = _edge_table(triangles, len(points))
    one = counts == 1
    if not one.any():
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), 0, None
    edges = half[order[starts[one]]]
    loops, broken = _loops(edges)
    corners = points[triangles]
    surface = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum()
    if broken:
        return (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), 0,
                "Its surface has gaps that couldn't be closed, so it isn't a solid. "
                "Repair it with Fix model in Bambu Studio, or export it again.")
    new_points, fill = [], []
    for loop in loops:
        ring = loop[::-1]  # the closing triangles run the other way round
        p = points[ring]
        area = 0.5 * float(np.linalg.norm(_newell(p)))
        if area > HOLE_LIMIT * surface:
            return (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), 0,
                    f"It's open: there's a hole of about {area:.0f} mm² in its surface, so it isn't a solid. "
                    "Close it in your CAD program, or with Fix model in Bambu Studio.")
        tris = _triangulated(p)
        if tris is not None:
            fill.append(np.asarray(ring)[tris])
        else:  # a fan around the middle of the hole
            middle = first_new + len(new_points)
            new_points.append(p.mean(axis=0))
            ring_next = np.roll(ring, -1)
            fill.append(np.c_[np.full(len(ring), middle), ring, ring_next])
    fill = np.vstack(fill).astype(np.int64) if fill else np.zeros((0, 3), dtype=np.int64)
    return np.array(new_points).reshape(-1, 3), fill, len(loops), None


def _loops(edges: np.ndarray) -> tuple[list[list[int]], bool]:
    """The holes' borders: loops of points following the open edges (each as its triangle runs
    along it). Also whether some open edges don't make a loop."""
    following = defaultdict(list)
    for a, b in edges.tolist():
        following[a].append(b)
    loops = []
    while following:
        start = next(iter(following))
        loop, at = [start], start
        while True:
            onward = following.get(at)
            if not onward:
                return loops, True
            nxt = onward.pop()
            if not onward:
                del following[at]
            if nxt == start:
                break
            loop.append(nxt)
            at = nxt
            if len(loop) > len(edges):
                return loops, True
        if len(loop) >= 3:
            loops.append(loop)
    return loops, False


def _newell(p: np.ndarray) -> np.ndarray:
    """Twice the area of a polygon as a vector, square to it (Newell's method)."""
    return np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)


def _triangulated(p: np.ndarray) -> np.ndarray | None:
    """Triangles (indices into p) filling a polygon whose corners run counter-clockwise seen
    from the side its triangles should face, or None if it can't be laid flat to do so."""
    if len(p) == 3:
        return np.array([[0, 1, 2]])
    normal = _newell(p)
    length = float(np.linalg.norm(normal))
    if length < 1e-12 * max(float(np.ptp(p, axis=0).max()) ** 2, 1e-12):
        return None
    normal /= length
    u = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    flat = np.c_[(p - p.mean(axis=0)) @ u, (p - p.mean(axis=0)) @ v]
    try:
        import manifold3d
        tris = np.asarray(manifold3d.triangulate([flat]), dtype=np.int64).reshape(-1, 3)
    except Exception:  # noqa: BLE001 - any failure falls back to a fan
        return None
    return tris if len(tris) == len(p) - 2 else None


def _grouped(points: np.ndarray, shells: list[_Shell]) -> list[list[int]]:
    """Which shells make up each body: a shell inside another is a hollow in it (turned to
    face into the hollow), shells that overlap are one body, and the rest are bodies of their own."""
    n = len(shells)
    lo = np.array([points[s.triangles].reshape(-1, 3).min(axis=0) for s in shells])
    hi = np.array([points[s.triangles].reshape(-1, 3).max(axis=0) for s in shells])
    if n == 1 or n > MAX_PIECES:
        return [[k] for k in range(n)]
    order = sorted(range(n), key=lambda k: -shells[k].volume)
    margin = 1e-6 * float(np.ptp(points, axis=0).max())
    samples = [_samples(points, s.triangles) for s in shells]
    inside_of: dict[int, list[int]] = defaultdict(list)
    overlapping = []
    for i_pos, i in enumerate(order):
        for j in order[i_pos + 1:]:  # j is smaller than i
            if np.any(lo[j] > hi[i] + margin) or np.any(hi[j] < lo[i] - margin):
                continue
            hits = _inside_mesh(samples[j], points, shells[i].triangles)
            if np.all(lo[j] >= lo[i] - margin) and np.all(hi[j] <= hi[i] + margin) and hits.all():
                inside_of[j].append(i)
            elif hits.any() or _inside_mesh(samples[i], points, shells[j].triangles).any():
                overlapping.append((i, j))
    depth = {k: len(inside_of[k]) for k in range(n)}
    parent = {k: min(inside_of[k], key=lambda i: shells[i].volume) for k in range(n) if inside_of[k]}
    for k in range(n):
        shells[k].void = depth[k] % 2 == 1
    # Shells that overlap at the same depth, inside the same shell (or none), are one body.
    joined = list(range(n))

    def root(k):
        while joined[k] != k:
            joined[k] = joined[joined[k]]
            k = joined[k]
        return k

    for i, j in overlapping:
        if not shells[i].void and not shells[j].void and depth[i] == depth[j] and parent.get(i) == parent.get(j):
            joined[root(j)] = root(i)
    groups: dict[int, list[int]] = defaultdict(list)
    for k in order:
        if not shells[k].void:
            groups[root(k)].append(k)
    for k in order:
        if shells[k].void:
            groups[root(parent[k])].append(k)
    return list(groups.values())


def _samples(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """A few corners of a shell, spread over it."""
    used = np.unique(triangles)
    pick = used[np.linspace(0, len(used) - 1, min(SAMPLES, len(used))).astype(np.int64)]
    return points[pick]


def _inside_mesh(query: np.ndarray, points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Which query points are inside a closed surface: rays along x, y and z, counting the
    surface crossings (odd is inside), and the majority of the three answers."""
    corners = points[triangles]
    scale = float(np.ptp(corners.reshape(-1, 3), axis=0).max()) or 1.0
    low, high = corners.min(axis=1), corners.max(axis=1)
    votes = np.zeros(len(query), dtype=np.int64)
    for axis in range(3):
        u, v = [a for a in range(3) if a != axis]
        au, bu, cu = corners[:, 0, u], corners[:, 1, u], corners[:, 2, u]
        av, bv, cv = corners[:, 0, v], corners[:, 1, v], corners[:, 2, v]
        area = (bu - au) * (cv - av) - (cu - au) * (bv - av)
        flat = np.abs(area) <= 1e-30
        for k, q in enumerate(query):
            # Moved a hair off the point, so the ray doesn't run exactly through an edge.
            x, y = q[u] + 1.234567e-7 * scale, q[v] + 2.345678e-7 * scale
            near = (low[:, u] <= x) & (high[:, u] >= x) & (low[:, v] <= y) & (high[:, v] >= y) & ~flat
            t = np.nonzero(near)[0]
            if not len(t):
                continue
            wa = ((bu[t] - x) * (cv[t] - y) - (cu[t] - x) * (bv[t] - y)) / area[t]
            wb = ((cu[t] - x) * (av[t] - y) - (au[t] - x) * (cv[t] - y)) / area[t]
            wc = 1.0 - wa - wb
            hit = (wa >= 0) & (wb >= 0) & (wc >= 0)
            depth = wa * corners[t, 0, axis] + wb * corners[t, 1, axis] + wc * corners[t, 2, axis]
            votes[k] += int(np.count_nonzero(hit & (depth > q[axis])) % 2)
    return votes >= 2


def _body(points: np.ndarray, shells: list[_Shell], group: list[int]) -> MeshBody:
    """One body from its shells: the outer ones joined if there are several, the hollows in them."""
    notes = []
    problems = [shells[k].problem for k in group if shells[k].problem]
    holes = sum(shells[k].holes for k in group)
    flipped = sum(shells[k].flipped for k in group)
    count = sum(shells[k].count for k in group)
    if holes:
        notes.append(f"Closed {_count(holes, 'small hole')} in the surface.")
    if flipped and flipped == count:
        notes.append("Its triangles faced inward: they were turned to face out.")
    elif flipped:
        notes.append(f"Turned {_count(flipped, 'triangle')} that faced the wrong way.")
    outer = [k for k in group if not shells[k].void]
    hollows = [k for k in group if shells[k].void]
    if problems:
        tris = np.vstack([shells[k].triangles for k in group])
        p, t = _compact(points, tris)
        return MeshBody(p, t, sum(shells[k].volume for k in outer), notes, problems[0])
    if len(outer) > 1:
        try:
            p, t, volume = _union(points, [shells[k].triangles for k in outer],
                                  [shells[k].triangles for k in hollows])
        except Exception:  # noqa: BLE001 - manifold3d refused the pieces
            tris = np.vstack([shells[k].triangles for k in group])
            p, t = _compact(points, tris)
            return MeshBody(p, t, sum(shells[k].volume for k in outer), notes,
                            "Its pieces overlap and couldn't be joined into one solid. "
                            "Join them in your CAD program or in Bambu Studio first.")
        notes.append(f"Joined {len(outer)} overlapping pieces into one.")
        return MeshBody(p, t, volume, notes)
    tris = [shells[outer[0]].triangles] + [shells[k].triangles[:, [0, 2, 1]] for k in hollows]
    p, t = _compact(points, np.vstack(tris))
    volume = shells[outer[0]].volume - sum(shells[k].volume for k in hollows)
    return MeshBody(p, t, volume, notes)


def _compact(points: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used, inverse = np.unique(triangles, return_inverse=True)
    return points[used], inverse.reshape(-1, 3).astype(np.int64)


def _union(points: np.ndarray, outer: list[np.ndarray], hollows: list[np.ndarray]):
    """Overlapping shells joined into one solid with manifold3d, less the hollows in them."""
    import manifold3d

    def solid(triangles):
        p, t = _compact(points, triangles)
        return manifold3d.Manifold(manifold3d.Mesh64(vert_properties=np.ascontiguousarray(p),
                                                     tri_verts=np.ascontiguousarray(t, dtype=np.uint64)))

    result = manifold3d.Manifold.batch_boolean([solid(t) for t in outer], manifold3d.OpType.Add)
    if hollows:
        result = manifold3d.Manifold.batch_boolean([result] + [solid(t) for t in hollows], manifold3d.OpType.Subtract)
    mesh = result.to_mesh64()
    p = np.asarray(mesh.vert_properties)[:, :3].astype(np.float64)
    t = np.asarray(mesh.tri_verts).astype(np.int64).reshape(-1, 3)
    return p, t, float(result.volume())


def _count(n: int, thing: str) -> str:
    return f"{n} {thing}{'' if n == 1 else 's'}"


def unit_notes(size: np.ndarray) -> list[str]:
    """For files without units: a note when millimeters look wrong for its size."""
    biggest = float(np.max(size)) if len(size) else 0.0
    if 0 < biggest < 1.0:
        return [f"It's only {biggest:.3g} mm across. The file has no units, so millimeters were assumed: "
                "was it saved in meters or inches?"]
    if biggest > 5000:
        return [f"It's {biggest / 1000:.1f} m across. The file has no units, so millimeters were assumed: "
                "was it saved in another unit?"]
    return []


# ---------------------------------------------------------------- faces

def mesh_part(body: MeshBody, name: str, source=None, key: str | None = None, notes=()) -> Part:
    """A Part from a clean body: its faces and features worked out from the triangles."""
    if body.problem:
        raise ValueError(body.problem)
    points, triangles = body.points, body.triangles
    faces, face_of_triangle = find_faces(points, triangles)
    # Each face gets its own copies of the corners on its border, as a STEP part's mesh has
    # them, so the 3D view shades each face on its own instead of blending across sharp edges.
    keys = np.unique(face_of_triangle[:, None] * len(points) + triangles, return_inverse=True)
    mesh = TriMesh(points[keys[0] % len(points)], keys[1].reshape(-1, 3).astype(np.int64), face_of_triangle)
    features = _group_features(faces, mesh, *mesh_tolerances(float(np.ptp(points, axis=0).max())))
    feature_of_face = np.array([f.feature for f in faces], dtype=np.int64)
    edges = _border_lines(points, triangles, feature_of_face[face_of_triangle])
    notes = [*body.notes, *notes]
    if len(features) > MANY_FACES:
        notes.append(f"It's made of {len(features)} small faces: it looks sculpted or scanned rather than made in "
                     "CAD, so a click may pick only a small piece of a surface.")
    return Part(name=name, source=source, shape=None, faces=faces, features=features, mesh=mesh, edges=edges,
                volume=body.volume, bbox_min=points.min(axis=0), bbox_max=points.max(axis=0),
                notes=notes, body=key, from_mesh=True)


def mesh_tolerances(size: float) -> tuple[float, float]:
    """How close the pieces of one hole are in a mesh: radii and axes within this many mm, axes
    turned at most this much (1 - cosine). A mesh's corners are only stored to so many digits."""
    return max(0.02, 2e-4 * size), 1.0 - math.cos(math.radians(0.5))


def find_faces(points: np.ndarray, triangles: np.ndarray) -> tuple[list[FaceInfo], np.ndarray]:
    """The faces of a closed mesh whose triangles face out, and the face of each triangle."""
    m = len(triangles)
    corners = points[triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    twice = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(twice, 1e-300)[:, None]
    areas = twice / 2
    centroids = corners.mean(axis=1)
    size = float(np.ptp(points, axis=0).max()) or 1.0

    half, order, starts, counts = _edge_table(triangles, len(points))
    two = counts == 2
    h1, h2 = order[starts[two]], order[starts[two] + 1]
    t1, t2 = h1 // 3, h2 // 3
    ea, eb = half[h1, 0], half[h1, 1]
    angle = np.arccos(np.clip(np.einsum("ij,ij->i", normals[t1], normals[t2]), -1.0, 1.0))
    vec = points[eb] - points[ea]
    length = np.linalg.norm(vec, axis=1)
    direction = vec / np.maximum(length, 1e-300)[:, None]

    patch = _flat_patches(corners, normals, areas, t1, t2, angle, size)
    n_patch = int(patch.max()) + 1
    patch_area = np.bincount(patch, weights=areas, minlength=n_patch)
    patch_normal = np.stack([np.bincount(patch, weights=areas * normals[:, i], minlength=n_patch) for i in range(3)], 1)
    patch_normal /= np.maximum(np.linalg.norm(patch_normal, axis=1), 1e-300)[:, None]
    by_patch = np.argsort(patch, kind="stable")
    patch_start = np.searchsorted(patch[by_patch], np.arange(n_patch + 1))

    def patch_triangles(p: int) -> np.ndarray:
        return by_patch[patch_start[p]:patch_start[p + 1]]

    face_of = np.full(m, -1, dtype=np.int64)
    faces: list[FaceInfo] = []

    def add(kind: str, tris: np.ndarray, **extra) -> None:
        a = areas[tris]
        total = float(a.sum())
        center = (centroids[tris] * a[:, None]).sum(axis=0) / max(total, 1e-300)
        face_of[tris] = len(faces)
        faces.append(FaceInfo(index=len(faces), kind=kind, area=total, center=center, **extra))

    # Holes, pins and rounded edges: the pieces of a hole go round together, and a rounded edge
    # has to be round enough, big enough and long enough to be one.
    found = []
    middle = (points[ea] + points[eb]) / 2
    for region, fit in _cylinders(points, triangles, patch, patch_normal, patch_triangles,
                                  t1, t2, angle, direction, length, middle, size):
        tris = np.concatenate([patch_triangles(p) for p in region])
        details = _cylinder_details(fit, points, triangles, tris, normals, areas, centroids)
        if details["radius"] >= MIN_RADIUS:  # smaller holes can't be printed anyway
            found.append((region, tris, details))
    infos = [FaceInfo(index=i, kind="cylinder", area=0.0, center=np.zeros(3), **details)
             for i, (_, _, details) in enumerate(found)]
    in_cylinder = np.zeros(n_patch, dtype=bool)
    for group in _coaxial_groups(infos, *mesh_tolerances(size)):
        first = infos[group[0]]
        sweep = sum(infos[i].sweep for i in group)
        if sweep < _FULL_TURN:
            along = points[np.unique(np.concatenate([triangles[found[i][1]].ravel() for i in group]))] @ first.axis_dir
            if sweep < MIN_SWEEP or float(np.ptp(along)) < ROUND_LENGTH * first.radius * sweep:
                continue
        for i in group:
            region, tris, details = found[i]
            in_cylinder[region] = True
            add("cylinder", tris, **details)

    # Flat faces: bordered by sharp edges for at least half their length, or much bigger than
    # the facets beside them across smooth edges (a flat face with rounded edges all round).
    between = patch[t1] != patch[t2]
    sharp = between & (angle >= SHARP)
    smooth = between & (angle < SHARP)
    perimeter = (np.bincount(patch[t1][between], weights=length[between], minlength=n_patch)
                 + np.bincount(patch[t2][between], weights=length[between], minlength=n_patch))
    sharp_length = (np.bincount(patch[t1][sharp], weights=length[sharp], minlength=n_patch)
                    + np.bincount(patch[t2][sharp], weights=length[sharp], minlength=n_patch))
    beside = np.zeros(n_patch)
    np.maximum.at(beside, patch[t1][smooth], patch_area[patch[t2][smooth]])
    np.maximum.at(beside, patch[t2][smooth], patch_area[patch[t1][smooth]])
    several = np.bincount(patch, minlength=n_patch) >= 2  # one big triangle among small ones isn't a face
    flat = ((sharp_length >= 0.5 * perimeter) | (several & (patch_area >= BIGGER * beside))) & ~in_cylinder
    for p in np.nonzero(flat)[0]:
        add("plane", patch_triangles(p), normal=patch_normal[p].copy())

    # The rest: areas of triangles between sharp edges.
    rest = face_of < 0
    if rest.any():
        link = rest[t1] & rest[t2] & (angle < SHARP)
        group = _components(m, t1[link], t2[link])
        idx = np.nonzero(rest)[0]
        labels, inverse = np.unique(group[idx], return_inverse=True)
        sort = np.argsort(inverse, kind="stable")
        bounds = np.searchsorted(inverse[sort], np.arange(len(labels) + 1))
        for k in range(len(labels)):
            add("other", idx[sort[bounds[k]:bounds[k + 1]]])
    return faces, face_of


def _flat_patches(corners, normals, areas, t1, t2, angle, size) -> np.ndarray:
    """Which flat patch each triangle is in: neighbours in one plane are one patch. A patch
    that bends away from a plane (a gentle curve meshed finely) is split into its triangles."""
    m = len(normals)
    link = angle < COPLANAR
    patch = _components(m, t1[link], t2[link])
    n = int(patch.max()) + 1
    weight = np.bincount(patch, weights=areas, minlength=n)
    normal = np.stack([np.bincount(patch, weights=areas * normals[:, i], minlength=n) for i in range(3)], 1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
    middle = np.stack([np.bincount(patch, weights=areas * corners[:, :, i].mean(axis=1), minlength=n) for i in range(3)], 1)
    middle /= np.maximum(weight, 1e-300)[:, None]
    off = np.abs(np.einsum("tkj,tj->tk", corners - middle[patch][:, None, :], normal[patch])).max(axis=1)
    worst = np.zeros(n)
    np.maximum.at(worst, patch, off)
    bent = worst[patch] > max(2e-3, 2e-5 * size)
    if bent.any():
        patch = patch.copy()
        patch[bent] = n + np.arange(int(bent.sum()))
        patch = np.unique(patch, return_inverse=True)[1].reshape(-1)
    return patch


def _cylinders(points, triangles, patch, patch_normal, patch_triangles, t1, t2, angle, direction, length, middle,
               size):
    """Holes, pins and rounded edges: regions of flat strips side by side, each strip square to
    one axis, joined along edges running along it, with all their corners on one circle.
    Returns each region's patches and its circle (axis, center point, radius)."""
    strip = (patch[t1] != patch[t2]) & (angle >= COPLANAR) & (angle <= STRIP)
    idx = np.nonzero(strip)[0]
    if not len(idx):
        return []
    p1, p2 = patch[t1[idx]], patch[t2[idx]]
    dirs = direction[idx] * np.where(direction[idx][np.arange(len(idx)), np.abs(direction[idx]).argmax(axis=1)] < 0,
                                     -1.0, 1.0)[:, None]
    lens = length[idx]
    beside: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for k, (a, b) in enumerate(zip(p1.tolist(), p2.tolist())):
        beside[a].append((b, k))
        beside[b].append((a, k))
    cos_parallel, sin_parallel = math.cos(PARALLEL), math.sin(PARALLEL)
    corners = np.unique(np.repeat(patch.astype(np.int64), 3) * len(points) + triangles.ravel())
    corner_start = np.searchsorted(corners // len(points), np.arange(int(patch.max()) + 2))
    corners %= len(points)

    def vertices(p: int) -> np.ndarray:
        return corners[corner_start[p]:corner_start[p + 1]]

    taken = np.zeros(int(patch.max()) + 1, dtype=bool)
    found = []
    for seed, k in _seeds(p1, p2, dirs, lens, middle[idx], angle[idx], cos_parallel):
        if taken[seed]:
            continue
        axis = dirs[k]
        if abs(patch_normal[seed] @ axis) > sin_parallel:
            continue
        grown = _grown(seed, axis, beside, dirs, patch_normal, vertices, points, taken,
                       cos_parallel, sin_parallel, size)
        if grown is not None:
            taken[grown[0]] = True
            found.append(grown)
    return found


def _seeds(p1, p2, dirs, lens, middle, angle, cos_parallel) -> list[tuple[int, int]]:
    """Where cylinders may start: patches with two strip edges (between patches p1 and p2)
    running side by side, the longest first, leaving out those too small to make a hole of
    MIN_RADIUS. Each as (patch, edge)."""
    patches = np.r_[p1, p2]
    edges = np.r_[np.arange(len(p1)), np.arange(len(p1))]
    order = np.lexsort((edges, patches))
    patches, edges = patches[order], edges[order]
    pairs = []
    for offset in range(1, 16):  # each pair of a patch's edges (of its first 16)
        i = np.nonzero(patches[offset:] == patches[:-offset])[0]
        if not len(i):
            break
        a, b = edges[i], edges[i + offset]
        pairs.append((patches[i], np.abs(np.einsum("ij,ij->i", dirs[a], dirs[b])), np.maximum(lens[a], lens[b]), a, b))
    if not pairs:
        return []
    patch, dot, length, edge, other = (np.concatenate(column) for column in zip(*pairs))
    best = np.lexsort((-dot, patch))  # each patch's most nearly parallel pair first
    best = best[np.r_[True, patch[best][1:] != patch[best][:-1]]]
    best = best[dot[best] > cos_parallel]
    # The radius of the round the strip is part of, from its width and how much it turns.
    a, b = edge[best], other[best]
    gap = middle[b] - middle[a]
    gap -= np.einsum("ij,ij->i", gap, dirs[a])[:, None] * dirs[a]
    radius = np.linalg.norm(gap, axis=1) / (2 * np.sin(angle[a] / 2))
    best = best[radius >= 0.5 * MIN_RADIUS]
    best = best[np.argsort(-length[best], kind="stable")]
    return list(zip(patch[best].tolist(), edge[best].tolist()))


def _grown(seed, axis, beside, dirs, patch_normal, vertices, points, taken, cos_parallel, sin_parallel, size):
    """Grow a cylinder from a seed strip. Returns its patches and circle, or None if it doesn't
    make one (too few strips, or corners off any circle)."""
    u = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    basis = np.stack([u, v], axis=1)

    region, member, rejected = [seed], {seed}, set()
    flat = [points[vertices(seed)] @ basis]
    circle = None
    queue = deque([seed])
    while queue:
        p = queue.popleft()
        for q, k in beside[p]:
            if q in member or q in rejected or taken[q]:
                continue
            if abs(dirs[k] @ axis) < cos_parallel or abs(patch_normal[q] @ axis) > sin_parallel:
                rejected.add(q)
                continue
            xy = points[vertices(q)] @ basis
            if circle is not None:
                if np.abs(np.linalg.norm(xy - circle[:2], axis=1) - circle[2]).max() > _tolerance(circle[2]):
                    rejected.add(q)
                    continue
            else:
                trial = _circle(np.vstack(flat + [xy]))
                if trial is not None and trial[4] >= 4:
                    if trial[3] > _tolerance(trial[2]):
                        rejected.add(q)
                        continue
                    circle = trial
            member.add(q)
            region.append(q)
            flat.append(xy)
            queue.append(q)
            if circle is not None and len(region) in (8, 16, 32, 64, 128, 256):
                refit = _circle(np.vstack(flat))
                if refit is not None:
                    circle = refit
    if len(region) < 3 or circle is None:
        return None
    final = _circle(np.vstack(flat))
    if final is None or final[3] > _tolerance(final[2]) or final[2] > 5 * size:
        return None
    return region, (axis, basis, final)


def _tolerance(radius: float) -> float:
    """How far a corner may be off the circle of a hole or pin."""
    return max(5e-3, 2e-3 * radius)


def _circle(xy: np.ndarray):
    """The circle through points (least squares): center x, y, radius, the farthest any point
    is off it, and how many distinct points there were. None if they're in a line."""
    keys = np.round(xy * 1e5).astype(np.int64)  # the same point to 0.01 µm
    _, first = np.unique((keys[:, 0] << 32) + (keys[:, 1] & 0xFFFFFFFF), return_index=True)
    distinct = xy[first]
    if len(distinct) < 3:
        return None
    mean = distinct.mean(axis=0)
    d = distinct - mean
    a = np.c_[d, np.ones(len(d))]
    b = -(d ** 2).sum(axis=1)
    try:
        sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx * cx + cy * cy - sol[2]
    if not np.isfinite(r2) or r2 <= 0:
        return None
    r = math.sqrt(r2)
    center = np.array([cx, cy]) + mean
    off = float(np.abs(np.linalg.norm(xy - center, axis=1) - r).max())
    return np.array([center[0], center[1], r, off, len(distinct)])


def _cylinder_details(fit, points, triangles, tris, normals, areas, centroids) -> dict:
    """FaceInfo details of a hole, pin or rounded edge from its circle."""
    axis, basis, circle = fit
    # The axis from the triangles themselves: the direction they're all square to.
    n = normals[tris]
    scatter = (n * areas[tris][:, None]).T @ n
    refined = np.linalg.eigh(scatter)[1][:, 0]
    if abs(refined @ axis) > math.cos(PARALLEL):
        axis = refined * np.sign(refined @ axis)
    axis = _canonical(axis / np.linalg.norm(axis))
    cx, cy, radius = circle[0], circle[1], circle[2]
    point = basis[:, 0] * cx + basis[:, 1] * cy
    offset = centroids[tris] - point
    radial = offset - np.outer(offset @ axis, axis)
    concave = bool((np.einsum("ij,ij->i", n, radial) * areas[tris]).sum() < 0)
    xy = points[np.unique(triangles[tris])] @ basis - np.array([cx, cy])
    turn = np.unique(np.round(np.arctan2(xy[:, 1], xy[:, 0]), 9))
    gaps = np.diff(np.r_[turn, turn[0] + 2 * math.pi])
    widest = float(gaps.max())
    sweep = 2 * math.pi if widest <= 1.5 * float(np.median(gaps)) + 1e-9 else 2 * math.pi - widest
    return {"radius": float(radius), "axis_point": point, "axis_dir": axis, "concave": concave, "sweep": sweep}


def _border_lines(points: np.ndarray, triangles: np.ndarray, feature_of_triangle: np.ndarray) -> list[np.ndarray]:
    """Polylines along the edges between different features, for drawing."""
    half, order, starts, counts = _edge_table(triangles, len(points))
    two = counts == 2
    h1, h2 = order[starts[two]], order[starts[two] + 1]
    border = feature_of_triangle[h1 // 3] != feature_of_triangle[h2 // 3]
    segments = np.vstack([half[h1[border]], half[order[starts[~two]]]])
    if not len(segments):
        return []
    at: dict[int, list[int]] = defaultdict(list)
    for s, (a, b) in enumerate(segments.tolist()):
        at[a].append(s)
        at[b].append(s)
    used = np.zeros(len(segments), dtype=bool)
    lines = []
    for s in range(len(segments)):
        if used[s]:
            continue
        used[s] = True
        chain = deque(segments[s].tolist())
        for forward in (True, False):
            end = chain[-1] if forward else chain[0]
            while len(at[end]) == 2:
                onward = [k for k in at[end] if not used[k]]
                if not onward:
                    break
                k = onward[0]
                used[k] = True
                a, b = segments[k]
                end = int(b if a == end else a)
                if forward:
                    chain.append(end)
                else:
                    chain.appendleft(end)
        lines.append(points[list(chain)])
    return lines
