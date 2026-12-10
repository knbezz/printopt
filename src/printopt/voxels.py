"""Turn a part into a grid of small cubes (voxels) for the stress analysis. Lengths in mm.

The solid voxels are the elements. Their corners are the nodes, shared with neighbouring
voxels. Only solid voxels are stored, so empty space around the part costs nothing.

Voxels on the surface are often only partly inside the part. Each element knows how full
it is (`fill`, 0 to 1, measured with rays), and the solver makes it that much less stiff.
Otherwise a 5 mm plate could come out 5.5 mm thick and look stronger than it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

# Corners of a voxel as (x, y, z) offsets, in the usual order for an 8-node brick element.
CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=np.int64,
)

# Rays are moved this far (in voxels) off the voxel centres, so they don't run exactly
# through a triangle edge, where counting surface crossings could go wrong.
_JITTER = (0.000123457, 0.000234567)

# Voxel sizes to pick from (mm). Round sizes line up with faces at round positions.
_NICE_SIZES = (0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 0.8, 1.0, 1.2, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)

# How full a voxel is gets measured with this many x this many vertical rays through it.
_RAYS_PER_SIDE = 4
# Voxels less full than this are left out.
_MIN_FILL = 0.02


@dataclass
class VoxelModel:
    h: float                     # voxel size, mm
    origin: np.ndarray           # (3,) corner of the grid
    shape: tuple[int, int, int]  # grid size in voxels along x, y, z
    elements: np.ndarray         # (ne, 3) grid position of each solid voxel
    nodes: np.ndarray            # (nn, 3) grid position of each corner in use
    connectivity: np.ndarray     # (ne, 8) node numbers of each voxel's corners, in CORNERS order
    fill: np.ndarray             # (ne,) how full each voxel is, 0..1
    _lookup: np.ndarray | None = field(default=None, repr=False)
    _tree: cKDTree | None = field(default=None, repr=False)

    @classmethod
    def from_mask(cls, solid: np.ndarray, origin, h: float, fill: np.ndarray | None = None) -> VoxelModel:
        """A model from a grid of booleans; `fill` (same shape) says how full each voxel is."""
        solid = np.asarray(solid, dtype=bool)
        nx, ny, nz = solid.shape
        elements = np.argwhere(solid).astype(np.int64)
        corners = elements[:, None, :] + CORNERS[None]
        key = (corners[..., 0] * (ny + 1) + corners[..., 1]) * (nz + 1) + corners[..., 2]
        used, inverse = np.unique(key.ravel(), return_inverse=True)
        nodes = np.stack(np.unravel_index(used, (nx + 1, ny + 1, nz + 1)), axis=1).astype(np.int64)
        element_fill = np.ones(len(elements)) if fill is None else np.asarray(fill, dtype=float)[tuple(elements.T)]
        return cls(float(h), np.asarray(origin, dtype=float), (nx, ny, nz), elements, nodes,
                   inverse.reshape(-1, 8), element_fill)

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def volume(self) -> float:
        return float(self.fill.sum()) * self.h ** 3

    def element_centers(self) -> np.ndarray:
        return self.origin + (self.elements + 0.5) * self.h

    def node_points(self) -> np.ndarray:
        return self.origin + self.nodes * self.h

    def mask(self) -> np.ndarray:
        solid = np.zeros(self.shape, dtype=bool)
        solid[tuple(self.elements.T)] = True
        return solid

    def subset(self, keep: np.ndarray) -> VoxelModel:
        """A model with only the elements where `keep` is True."""
        solid = np.zeros(self.shape, dtype=bool)
        solid[tuple(self.elements[keep].T)] = True
        model = VoxelModel.from_mask(solid, self.origin, self.h)
        model.fill = self.fill[keep]  # from_mask keeps the elements in the same order
        return model

    def dofs(self) -> np.ndarray:
        """(ne, 24) equation numbers of each voxel: x, y and z movement of each corner."""
        return (3 * self.connectivity[:, :, None] + np.arange(3)).reshape(-1, 24)

    def boundary_nodes(self) -> np.ndarray:
        """True for nodes on the outside surface (shared by fewer than 8 solid voxels)."""
        return np.bincount(self.connectivity.ravel(), minlength=self.n_nodes) < 8

    def components(self) -> np.ndarray:
        """Number of the connected piece each element belongs to. Voxels touching only at an
        edge or a corner would hinge there, so only shared faces count as connected."""
        labels, _ = ndimage.label(self.mask())
        return labels[tuple(self.elements.T)]

    def locate(self, points) -> tuple[np.ndarray, np.ndarray]:
        """The solid voxel holding each point (or the nearest one if the point is outside),
        and the point's position inside it, from 0 to 1 along each axis."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        g = (points - self.origin) / self.h
        ijk = np.floor(g).astype(np.int64)
        inside = np.all((ijk >= 0) & (ijk < np.array(self.shape)), axis=1)
        index = np.full(len(points), -1, dtype=np.int64)
        lookup = self._element_lookup()
        index[inside] = lookup[tuple(ijk[inside].T)]
        missing = index < 0
        if missing.any():
            if self._tree is None:
                self._tree = cKDTree(self.element_centers())
            _, index[missing] = self._tree.query(points[missing])
        local = np.clip(g - self.elements[index], 0.0, 1.0)
        return index, local

    def interpolate(self, nodal_values: np.ndarray, points, min_weight: float = 0.5) -> np.ndarray:
        """Values given at the nodes, read off at any points (blended across each voxel).

        Single values may be NaN at some nodes ("no value here"). A point then blends only
        the corners that have a value, and is NaN itself when those carry less than
        `min_weight` of the weight. At 0.5 a patch of NaN keeps its size."""
        index, local = self.locate(points)
        weights = corner_weights(local)
        values = nodal_values[self.connectivity[index]]  # (m, 8) or (m, 8, k)
        if values.ndim == 3:
            return np.einsum("mc,mck->mk", weights, values)
        known = ~np.isnan(values)
        if known.all():
            return np.einsum("mc,mc->m", weights, values)
        weights = np.where(known, weights, 0.0)
        total = weights.sum(axis=1)
        blended = np.einsum("mc,mc->m", weights, np.where(known, values, 0.0))
        out = np.full(len(total), np.nan)
        np.divide(blended, total, out=out, where=total >= max(min_weight, 1e-12))
        return out

    def _element_lookup(self) -> np.ndarray:
        if self._lookup is None:
            lookup = np.full(self.shape, -1, dtype=np.int64)
            lookup[tuple(self.elements.T)] = np.arange(self.n_elements)
            self._lookup = lookup
        return self._lookup


def corner_weights(local: np.ndarray) -> np.ndarray:
    """(m, 8) share of each corner for points at `local` (0..1) positions in their voxels."""
    corner = CORNERS[None, :, :]
    local = np.asarray(local, dtype=float)[:, None, :]
    return np.prod(np.where(corner == 1, local, 1.0 - local), axis=2)


def voxel_size_for(volume: float, target_elements: int, smallest: float = 0.25) -> float:
    """A round voxel size that splits `volume` (mm^3) into about `target_elements` voxels."""
    ideal = max((volume / target_elements) ** (1 / 3), smallest)
    return min(_NICE_SIZES, key=lambda size: abs(np.log(size / ideal)))


def voxelize(points: np.ndarray, triangles: np.ndarray, h: float, measure_fill: bool = True,
             origin=None) -> VoxelModel:
    """Voxels of size `h` covering a closed triangle mesh.

    The grid starts at the mesh's lowest corner (or at `origin`, which must not be above
    it), so flat faces at round distances from it line up with voxel sides. With
    `measure_fill`, vertical rays measure how much of each voxel is inside; otherwise a
    voxel is in when its centre is.
    """
    points = np.asarray(points, dtype=float)
    triangles = np.asarray(triangles)
    hi = points.max(axis=0)
    lo = points.min(axis=0) if origin is None else np.asarray(origin, dtype=float)
    n = np.maximum(np.ceil((hi - lo) / h - 1e-6).astype(np.int64), 1)
    center = _inside(points, triangles, lo, h, n)
    if not measure_fill:
        return VoxelModel.from_mask(center, lo, h)
    fill = _fill(points, triangles, lo, h, n, _RAYS_PER_SIDE)
    fill = np.clip(np.where(np.isnan(fill), center, fill), 0.0, 1.0)
    return VoxelModel.from_mask(fill > _MIN_FILL, lo, h, fill)


def inside_grid(points: np.ndarray, triangles: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Which voxels of size `h` have their centre inside a closed triangle mesh: a grid of
    booleans covering the mesh from its lowest corner, and that corner. Lighter than voxelize
    when only inside or outside matters."""
    points = np.asarray(points, dtype=float)
    lo = points.min(axis=0)
    n = np.maximum(np.ceil((points.max(axis=0) - lo) / h - 1e-6).astype(np.int64), 1)
    return _inside(points, np.asarray(triangles), lo, h, n), lo


def _inside(points, triangles, origin, h, n) -> np.ndarray:
    """Which voxel centres of a grid are inside the mesh.

    Rays are cast along x, y and z through the centres, counting surface crossings (an odd
    count means inside). Each centre takes the majority of the three answers, which covers
    for the rare ray that grazes an edge.
    """
    votes = np.zeros(tuple(n), dtype=np.uint8)
    for axis in range(3):
        u, v = [a for a in range(3) if a != axis]
        i, j, depth = _crossings(points, triangles, origin, h, n[u], n[v], axis)
        # A crossing at depth d flips inside/outside for every centre at or beyond d.
        slot = np.clip(np.ceil(depth / h - 0.5), 0, n[axis]).astype(np.int64)
        crossings = np.zeros((n[u], n[v], n[axis] + 1), dtype=np.uint8)
        np.add.at(crossings, (i, j, slot), 1)
        inside = np.bitwise_xor.accumulate(crossings & 1, axis=2)[..., : n[axis]]
        votes += np.transpose(inside, np.argsort([u, v, axis]))
    return votes >= 2


def _fill(points, triangles, origin, h, n, rays) -> np.ndarray:
    """How much of each voxel is inside the mesh, from rays x rays vertical rays per voxel
    column. Along a ray the inside length is exact. A ray with an odd number of crossings
    grazed an edge and is skipped; columns with no good ray come out as NaN."""
    nu, nv, nz = n[0] * rays, n[1] * rays, n[2]
    i, j, depth = _crossings(points, triangles, origin, h / rays, nu, nv, 2)
    ray = i * nv + j
    order = np.lexsort((depth, ray))
    ray, i, j = ray[order], i[order], j[order]
    t = np.clip(depth[order] / h, 0.0, nz)  # in voxels from the bottom of the grid
    good_ray = np.bincount(ray, minlength=nu * nv) % 2 == 0
    rank = np.arange(len(ray)) - np.searchsorted(ray, ray)  # 0, 1, 2... along each ray
    sign = np.where(rank % 2 == 0, 1.0, -1.0)               # going in, coming out
    use = good_ray[ray]
    # Each crossing adds (or takes away) the part of its voxel above it, and every voxel above.
    k0 = np.minimum(np.floor(t), nz - 1).astype(np.int64)
    ci, cj = i // rays, j // rays
    partial = np.zeros((n[0], n[1], nz), dtype=np.float32)
    step = np.zeros((n[0], n[1], nz + 1), dtype=np.float32)
    np.add.at(partial, (ci[use], cj[use], k0[use]), (sign * (k0 + 1 - t))[use])
    np.add.at(step, (ci[use], cj[use], k0[use] + 1), sign[use])
    inside_length = partial + np.cumsum(step, axis=2)[..., :nz]
    good = good_ray.reshape(n[0], rays, n[1], rays).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(good[..., None] > 0, inside_length / good[..., None], np.nan)


def _crossings(points, triangles, origin, spacing, n_u, n_v, axis):
    """Where rays along `axis` cross the mesh. The rays run through the centres of a grid of
    squares of size `spacing` across the other two axes, starting at `origin`.

    Returns each crossing's ray (index across u and across v) and its depth along the
    axis, in mm from the origin.
    """
    u, v = [a for a in range(3) if a != axis]
    g = (points - origin) / spacing - 0.5  # in ray units: ray k sits at k
    tri = g[triangles]
    au, bu, cu = tri[:, 0, u], tri[:, 1, u], tri[:, 2, u]
    av, bv, cv = tri[:, 0, v], tri[:, 1, v], tri[:, 2, v]
    along = points[triangles][:, :, axis] - origin[axis]
    area = (bu - au) * (cv - av) - (cu - au) * (bv - av)  # twice the area seen along the rays

    ju, jv = _JITTER
    i0 = np.maximum(np.ceil(np.minimum(np.minimum(au, bu), cu) - ju), 0).astype(np.int64)
    i1 = np.minimum(np.floor(np.maximum(np.maximum(au, bu), cu) - ju), n_u - 1).astype(np.int64)
    j0 = np.maximum(np.ceil(np.minimum(np.minimum(av, bv), cv) - jv), 0).astype(np.int64)
    j1 = np.minimum(np.floor(np.maximum(np.maximum(av, bv), cv) - jv), n_v - 1).astype(np.int64)
    ni, nj = i1 - i0 + 1, j1 - j0 + 1
    use = np.nonzero((ni > 0) & (nj > 0) & (np.abs(area) > 1e-12))[0]
    counts = ni[use] * nj[use]
    total = int(counts.sum())
    if not total:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    # Every (triangle, ray) pair whose bounding boxes overlap.
    t = np.repeat(use, counts)
    k = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    i = i0[t] + k // nj[t]
    j = j0[t] + k % nj[t]
    x, y = i + ju, j + jv
    wa = ((bu[t] - x) * (cv[t] - y) - (cu[t] - x) * (bv[t] - y)) / area[t]
    wb = ((cu[t] - x) * (av[t] - y) - (au[t] - x) * (cv[t] - y)) / area[t]
    wc = 1.0 - wa - wb
    hit = (wa >= 0) & (wb >= 0) & (wc >= 0)
    depth = wa * along[t, 0] + wb * along[t, 1] + wc * along[t, 2]
    return i[hit], j[hit], depth[hit]
