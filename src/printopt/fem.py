"""Linear elastic stress solve on a voxel model. Units: mm, N, MPa (N/mm^2).

Every voxel is the same cube, so one 24 x 24 stiffness matrix serves them all, and the big
system of equations is never built ("matrix-free"). It's solved with conjugate gradients,
sped up by multigrid: the same problem on coarser and coarser grids removes the smooth
part of the error, which conjugate gradients alone would take thousands of steps on.

The voxels are 8-node bricks with Wilson's extra bending modes, so they don't come out too
stiff when a wall is only 2 or 3 voxels thick.

The optimizer solves the same voxels over and over with new stiffnesses: `update_scale`
redoes only the numbers, not the bookkeeping of which voxels and corners exist (and so does
comparing walls and infill). Likewise `update_fixed` for new held corners, which the
analysis needs for faces the part rests against. The inner loop runs as compiled code on
all CPU cores (Numba).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .voxels import CORNERS, VoxelModel


def _numba_cache_dir() -> str:
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) / "printopt" if base else Path.home() / ".cache" / "printopt"
    return str(root / "numba-cache")


# Numba keeps its compiled code between runs here, outside the project folder (OneDrive).
# It has to be set before Numba is imported.
os.environ.setdefault("NUMBA_CACHE_DIR", _numba_cache_dir())
import numba  # noqa: E402

# Order of the six stress components. Shear strains are engineering strains (2 x tensor).
VOIGT = ("xx", "yy", "zz", "yz", "xz", "xy")

_CHUNK = 4096  # elements per batch when building coarse levels, to keep memory use down
_BLOCK = 256   # elements per task in the compiled loops
# Two threads (an analysis and an optimization, say) mustn't run the compiled loops at the
# same moment: the grids share scratch space, and on some PCs Numba's thread pool can't do it.
_KERNEL_LOCK = threading.Lock()


class Stopped(Exception):
    """The solve was stopped from outside."""


class SolveError(Exception):
    """The equations couldn't be solved, usually because the part isn't held still."""


# ---------------------------------------------------------------- the element

def elasticity_matrix(E: float, nu: float) -> np.ndarray:
    """6 x 6 stress-strain matrix of an isotropic material."""
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[[0, 1, 2], [0, 1, 2]] += 2 * mu
    D[[3, 4, 5], [3, 4, 5]] = mu
    return D


def _b_matrix(gradients: np.ndarray) -> np.ndarray:
    """Strains from displacements: (6, 3n) for n shape functions with these x, y, z slopes."""
    n = len(gradients)
    B = np.zeros((6, 3 * n))
    gx, gy, gz = gradients[:, 0], gradients[:, 1], gradients[:, 2]
    c = 3 * np.arange(n)
    B[0, c], B[1, c + 1], B[2, c + 2] = gx, gy, gz
    B[3, c + 1], B[3, c + 2] = gz, gy
    B[4, c], B[4, c + 2] = gz, gx
    B[5, c], B[5, c + 1] = gy, gx
    return B


def _shape_gradients(xi: float, eta: float, zeta: float, h: float) -> np.ndarray:
    """x, y, z slopes of the 8 corner shape functions of a cube of size h, at a point
    given in the cube's own -1..1 coordinates."""
    s = 2.0 * CORNERS - 1.0
    g = np.empty((8, 3))
    g[:, 0] = s[:, 0] * (1 + s[:, 1] * eta) * (1 + s[:, 2] * zeta)
    g[:, 1] = s[:, 1] * (1 + s[:, 0] * xi) * (1 + s[:, 2] * zeta)
    g[:, 2] = s[:, 2] * (1 + s[:, 0] * xi) * (1 + s[:, 1] * eta)
    return g / 8.0 * (2.0 / h)


def brick_matrices(h: float, E: float, nu: float) -> tuple[np.ndarray, np.ndarray]:
    """Stiffness matrix (24 x 24) of a cube voxel, and the matrix (6 x 24) giving the stress
    at its centre from its corner displacements.

    Wilson's incompatible modes (1 - xi^2 and so on) are added inside the element and
    condensed out, which fixes the too-stiff bending of plain 8-node bricks.
    """
    D = elasticity_matrix(E, nu)
    g = 1.0 / np.sqrt(3.0)
    weight = (h / 2.0) ** 3  # Gauss weight 1 x volume scale of the cube
    Kuu = np.zeros((24, 24))
    Kua = np.zeros((24, 9))
    Kaa = np.zeros((9, 9))
    for xi in (-g, g):
        for eta in (-g, g):
            for zeta in (-g, g):
                B = _b_matrix(_shape_gradients(xi, eta, zeta, h))
                # Slopes of the three bubble modes; each one only varies along its own axis.
                Ba = _b_matrix(np.diag([-2 * xi, -2 * eta, -2 * zeta]) * (2.0 / h))
                Kuu += B.T @ D @ B * weight
                Kua += B.T @ D @ Ba * weight
                Kaa += Ba.T @ D @ Ba * weight
    K = Kuu - Kua @ np.linalg.solve(Kaa, Kua.T)
    K = (K + K.T) / 2
    # At the centre the bubble modes have no slope, so plain B gives the stress there.
    stress = D @ _b_matrix(_shape_gradients(0.0, 0.0, 0.0, h))
    return K, stress


def _child_interpolation() -> np.ndarray:
    """(8, 24, 24): for each of the 8 smaller voxels inside a voxel twice the size, how its
    corner displacements follow from the big voxel's corners (trilinear)."""
    T = np.zeros((8, 24, 24))
    for c in range(8):
        offset = np.array([c & 1, (c >> 1) & 1, (c >> 2) & 1])
        s = (offset[None, :] + CORNERS) / 2.0  # small voxel's corners, in big-voxel units
        w = np.prod(np.where(CORNERS[None, :, :] == 1, s[:, None, :], 1.0 - s[:, None, :]), axis=2)
        T[c] = np.kron(w, np.eye(3))
    return T


_T = _child_interpolation()


# ---------------------------------------------------------------- compiled loops

@numba.njit(parallel=True, cache=True, fastmath=True)
def _products_shared(x, dofs, K, scale, out):  # pragma: no cover - compiled
    """out[e] = scale[e] * K @ x[dofs[e]] for every element. K is symmetric, so its rows
    serve as columns, read in memory order."""
    ne = dofs.shape[0]
    for block in numba.prange((ne + _BLOCK - 1) // _BLOCK):
        xe = np.empty(24)
        acc = np.empty(24)
        for e in range(block * _BLOCK, min((block + 1) * _BLOCK, ne)):
            for j in range(24):
                xe[j] = x[dofs[e, j]]
                acc[j] = 0.0
            for j in range(24):
                xj = xe[j]
                for i in range(24):
                    acc[i] += K[j, i] * xj
            s = scale[e]
            for i in range(24):
                out[e, i] = s * acc[i]


@numba.njit(parallel=True, cache=True, fastmath=True)
def _products_each(x, dofs, K, out):  # pragma: no cover - compiled
    """Like _products_shared, with a (symmetric) matrix per element."""
    ne = dofs.shape[0]
    for block in numba.prange((ne + _BLOCK - 1) // _BLOCK):
        xe = np.empty(24)
        acc = np.empty(24)
        for e in range(block * _BLOCK, min((block + 1) * _BLOCK, ne)):
            for j in range(24):
                xe[j] = x[dofs[e, j]]
                acc[j] = 0.0
            for j in range(24):
                xj = xe[j]
                for i in range(24):
                    acc[i] += K[e, j, i] * xj
            for i in range(24):
                out[e, i] = acc[i]


@numba.njit(parallel=True, cache=True)
def _sum_at_nodes(ye, node_elements, node_slots, y):  # pragma: no cover - compiled
    """Add up each node's share of the element results (a node has at most 8 voxels).
    Going node by node, no two threads ever write to the same place."""
    for n in numba.prange(node_elements.shape[0]):
        a0 = 0.0
        a1 = 0.0
        a2 = 0.0
        for k in range(8):
            e = node_elements[n, k]
            if e < 0:
                break
            s = node_slots[n, k]
            a0 += ye[e, s]
            a1 += ye[e, s + 1]
            a2 += ye[e, s + 2]
        y[3 * n] = a0
        y[3 * n + 1] = a1
        y[3 * n + 2] = a2


@numba.njit(parallel=True, cache=True)
def _csr_times(indptr, indices, data, x, y):  # pragma: no cover - compiled
    """y = A @ x for a sparse matrix in CSR form, rows in parallel."""
    for r in numba.prange(len(indptr) - 1):
        acc = 0.0
        for k in range(indptr[r], indptr[r + 1]):
            acc += data[k] * x[indices[k]]
        y[r] = acc


@numba.njit(parallel=True, cache=True)
def _galerkin_shared(scale, children, A, special, B, out):  # pragma: no cover - compiled
    """Coarse element matrices from 8 children that share one matrix: out[c] is the sum of
    scale[child] times that child position's matrix A (or B, for children with a held corner)."""
    for ce in numba.prange(children.shape[0]):
        for i in range(24):
            for j in range(24):
                out[ce, i, j] = 0.0
        for c in range(8):
            e = children[ce, c]
            if e < 0:
                continue
            s = scale[e]
            k = special[e]
            if k < 0:
                for i in range(24):
                    for j in range(24):
                        out[ce, i, j] += s * A[c, i, j]
            else:
                for i in range(24):
                    for j in range(24):
                        out[ce, i, j] += s * B[k, i, j]


def _node_incidence(connectivity: np.ndarray, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """For each node: the voxels it's a corner of (-1 when fewer than 8), and where its three
    values sit in each of those voxels' 24."""
    corner_node = connectivity.ravel()
    order = np.argsort(corner_node, kind="stable")
    nodes = corner_node[order]
    rank = np.arange(len(order)) - np.searchsorted(nodes, nodes)
    elements = np.full((n_nodes, 8), -1, dtype=np.int64)
    slots = np.zeros((n_nodes, 8), dtype=np.int64)
    elements[nodes, rank] = order // 8
    slots[nodes, rank] = 3 * (order % 8)
    return elements, slots


class _Sparse:
    """A sparse matrix and its transpose, multiplied on all cores."""

    def __init__(self, A: sp.spmatrix):
        self.A = A.tocsr()
        self._forward = (self.A.indptr.astype(np.int64), self.A.indices.astype(np.int64), self.A.data)
        T = self.A.T.tocsr()
        self._backward = (T.indptr.astype(np.int64), T.indices.astype(np.int64), T.data)

    def times(self, x: np.ndarray) -> np.ndarray:
        y = np.empty(self.A.shape[0])
        with _KERNEL_LOCK:
            _csr_times(*self._forward, np.ascontiguousarray(x, dtype=float), y)
        return y

    def transpose_times(self, x: np.ndarray) -> np.ndarray:
        y = np.empty(self.A.shape[1])
        with _KERNEL_LOCK:
            _csr_times(*self._backward, np.ascontiguousarray(x, dtype=float), y)
        return y


# ---------------------------------------------------------------- grid levels

class _Level:
    """One grid of the multigrid hierarchy: its elements and its stiffness matrix, which is
    applied element by element instead of being stored."""

    def __init__(self, elements, connectivity, nodes, K, scale, fixed):
        self.elements = elements          # (ne, 3) grid positions at this level
        self.connectivity = connectivity  # (ne, 8)
        self.nodes = nodes                # (nn, 3) grid positions at this level
        self.ndof = 3 * len(nodes)
        self.dofs = np.ascontiguousarray((3 * connectivity[:, :, None] + np.arange(3)).reshape(-1, 24))
        self.set_fixed(fixed)
        self.omega = 0.6
        self.P: _Sparse | None = None     # interpolation from the next coarser level
        self._incidence = _node_incidence(connectivity, len(nodes))
        self._buffer = np.empty((len(elements), 24))  # scratch, used under _KERNEL_LOCK
        self.set_values(K, scale)

    def set_fixed(self, fixed: np.ndarray) -> None:
        """Which displacements are held at 0, (ndof,). set_values must follow."""
        self.fixed = fixed
        self.free = ~fixed
        self._held = np.nonzero(fixed)[0]

    def set_values(self, K, scale) -> None:
        """The stiffness: K is (24, 24) shared by every element, times `scale` (ne,), or
        (ne, 24, 24) with scale None."""
        self.K = np.ascontiguousarray(K, dtype=float)
        self.scale = None if scale is None else np.ascontiguousarray(scale, dtype=float)
        diagonal = self.diagonal()
        self.inv_diag = np.where(self.free & (diagonal > 0), 1.0 / np.where(diagonal > 0, diagonal, 1.0), 0.0)

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    def element_matrices(self, index: np.ndarray) -> np.ndarray:
        if self.K.ndim == 2:
            return self.scale[index, None, None] * self.K[None]
        return self.K[index]

    def diagonal(self) -> np.ndarray:
        if self.K.ndim == 2:
            d = np.outer(self.scale, np.diag(self.K))
        else:
            d = np.einsum("eii->ei", self.K)
        return np.bincount(self.dofs.ravel(), weights=d.ravel(), minlength=self.ndof)

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Stiffness matrix times x, with held displacements kept at zero."""
        x = np.array(x, dtype=float)
        x[self._held] = 0.0
        y = self.product(x)
        y[self._held] = 0.0
        return y

    def product(self, x: np.ndarray) -> np.ndarray:
        """The whole stiffness matrix times x, held rows and columns included."""
        x = np.ascontiguousarray(x, dtype=float)
        y = np.empty(self.ndof)
        with _KERNEL_LOCK:
            if self.K.ndim == 2:
                _products_shared(x, self.dofs, self.K, self.scale, self._buffer)
            else:
                _products_each(x, self.dofs, self.K, self._buffer)
            _sum_at_nodes(self._buffer, self._incidence[0], self._incidence[1], y)
        return y

    def assemble(self) -> sp.csr_matrix:
        """The stiffness matrix as a sparse table (only done for small grids)."""
        values = self.element_matrices(np.arange(self.n_elements))
        rows = np.repeat(self.dofs, 24, axis=1)
        cols = np.tile(self.dofs, (1, 24))
        return sp.coo_matrix((values.ravel(), (rows.ravel(), cols.ravel())),
                             shape=(self.ndof, self.ndof)).tocsr()

    def largest_eigenvalue(self, steps: int = 15) -> float:
        """Rough largest eigenvalue of diag(K)^-1 K, by power iteration."""
        rng = np.random.default_rng(1)
        x = rng.standard_normal(self.ndof) * self.free
        value = 1.0
        for _ in range(steps):
            y = self.inv_diag * self.apply(x)
            norm = np.linalg.norm(y)
            if norm == 0:
                break
            value = norm / np.linalg.norm(x)
            x = y / norm
        return value


def _galerkin_products(Ke: np.ndarray, T: np.ndarray) -> np.ndarray:
    """T' Ke T for a batch of element matrices (m, 24, 24)."""
    m = len(Ke)
    KT = (Ke.reshape(-1, 24) @ T).reshape(m, 24, 24)
    return (KT.transpose(0, 2, 1).reshape(-1, 24) @ T).reshape(m, 24, 24).transpose(0, 2, 1)


class _Coarsening:
    """How one grid maps to the next coarser one (voxels twice the size): which coarse voxel
    each fine voxel sits in, and the interpolation between their corners. That depends only
    on which voxels exist, so the optimizer works it out once and only redoes the numbers.

    The coarse element matrices are the fine ones seen through the interpolation (the
    Galerkin product), so the coarse grid feels exactly as stiff as the fine one, holes and all.
    """

    def __init__(self, fine: _Level):
        parent = fine.elements // 2
        self.child = (fine.elements % 2) @ np.array([1, 2, 4])
        pdims = parent.max(axis=0) + 1
        pkey = (parent[:, 0] * pdims[1] + parent[:, 1]) * pdims[2] + parent[:, 2]
        ukeys, coarse_of = np.unique(pkey, return_inverse=True)
        self.coarse_of = coarse_of.ravel()
        self.elements = np.stack(np.unravel_index(ukeys, tuple(pdims)), axis=1).astype(np.int64)
        self.children = np.full((len(self.elements), 8), -1, dtype=np.int64)
        self.children[self.coarse_of, self.child] = np.arange(fine.n_elements)

        ndims = pdims + 1
        corners = self.elements[:, None, :] + CORNERS[None]
        nkey = (corners[..., 0] * ndims[1] + corners[..., 1]) * ndims[2] + corners[..., 2]
        used, inverse = np.unique(nkey.ravel(), return_inverse=True)
        self.connectivity = inverse.reshape(-1, 8)
        self.nodes = np.stack(np.unravel_index(used, tuple(ndims)), axis=1).astype(np.int64)

        # Interpolation weights from coarse nodes to fine nodes: a fine node at an even position
        # sits on a coarse node; an odd position is halfway between two.
        base, odd = fine.nodes // 2, fine.nodes % 2
        rows, cols, vals = [], [], []
        for b in range(8):
            bits = np.array([b & 1, (b >> 1) & 1, (b >> 2) & 1])
            weight = np.prod(np.where(odd == 1, 0.5, np.where(bits == 0, 1.0, 0.0)), axis=1)
            keep = weight > 0
            q = base[keep] + bits * odd[keep]
            key = (q[:, 0] * ndims[1] + q[:, 1]) * ndims[2] + q[:, 2]
            pos = np.searchsorted(used, key)
            assert np.all(used[np.minimum(pos, len(used) - 1)] == key), "coarse node missing"
            rows.append(np.nonzero(keep)[0])
            cols.append(pos)
            vals.append(weight[keep])
        W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(len(fine.nodes), len(self.nodes)))
        self.P = sp.kron(W, sp.eye(3), format="csr")
        self._shared = None  # for a fine grid with one shared matrix, see galerkin

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    def galerkin(self, fine: _Level) -> np.ndarray:
        """(nc, 24, 24) coarse element matrices for the fine grid's current stiffness. Held
        fine corners are left out, so they stay held."""
        K = np.zeros((self.n_elements, 24, 24))
        if fine.K.ndim == 2:
            if self._shared is None:
                # Every fine voxel's matrix is a multiple of one matrix, so each coarse matrix is
                # a weighted sum of 8 fixed ones. Voxels with a held corner get their own.
                A = np.stack([_T[c].T @ fine.K @ _T[c] for c in range(8)])
                held = np.nonzero(fine.fixed[fine.dofs].any(axis=1))[0]
                special = np.full(fine.n_elements, -1, dtype=np.int64)
                special[held] = np.arange(len(held))
                B = np.zeros((len(held), 24, 24))
                for c in range(8):
                    members = np.nonzero(self.child[held] == c)[0]
                    for start in range(0, len(members), _CHUNK):
                        idx = members[start:start + _CHUNK]
                        free = fine.free[fine.dofs[held[idx]]]
                        Ke = fine.K[None] * (free[:, :, None] & free[:, None, :])
                        B[idx] = _galerkin_products(Ke, _T[c])
                self._shared = (A, special, B)
            A, special, B = self._shared
            with _KERNEL_LOCK:
                _galerkin_shared(fine.scale, self.children, A, special, B, K)
            return K
        for c in range(8):
            members = np.nonzero(self.child == c)[0]
            for start in range(0, len(members), _CHUNK):
                idx = members[start:start + _CHUNK]
                free = fine.free[fine.dofs[idx]]
                Ke = fine.K[idx] * (free[:, :, None] & free[:, None, :])
                K[self.coarse_of[idx]] += _galerkin_products(Ke, _T[c])  # one child per position
        return K

    def coarse_level(self, fine: _Level) -> _Level:
        """The coarse grid for the fine grid's current stiffness."""
        K = self.galerkin(fine)
        coarse = _Level(self.elements, self.connectivity, self.nodes, K, None, self._held_below(K))
        self._connect(fine, coarse)
        return coarse

    def update(self, fine: _Level, coarse: _Level, changed: np.ndarray) -> np.ndarray:
        """Redo the coarse grid after held nodes changed at the corners of the fine grid's
        voxels `changed` (or their stiffness changed). Only the coarse voxels those sit in
        are worked out again. Returns the coarse voxels that changed, for the next grid."""
        self._shared = None  # its matrices for voxels with a held corner are out of date
        parents = np.unique(self.coarse_of[changed])
        K = coarse.K
        K[parents] = self._galerkin_of(fine, parents)
        before = coarse.free
        coarse.set_fixed(self._held_below(K))
        coarse.set_values(K, None)
        self._connect(fine, coarse)
        moved = (before != coarse.free)[coarse.dofs].any(axis=1)
        moved[parents] = True
        return np.nonzero(moved)[0]

    def _galerkin_of(self, fine: _Level, parents: np.ndarray) -> np.ndarray:
        """Like galerkin, for some coarse voxels only."""
        out = np.zeros((len(parents), 24, 24))
        for c in range(8):
            kids = self.children[parents, c]
            rows = np.nonzero(kids >= 0)[0]
            for start in range(0, len(rows), _CHUNK):
                at = rows[start:start + _CHUNK]
                idx = kids[at]
                free = fine.free[fine.dofs[idx]]
                Ke = fine.element_matrices(idx) * (free[:, :, None] & free[:, None, :])
                out[at] += _galerkin_products(Ke, _T[c])
        return out

    def _held_below(self, K: np.ndarray) -> np.ndarray:
        """Coarse equations with only held fine nodes below them, which stay held."""
        dofs = (3 * self.connectivity[:, :, None] + np.arange(3)).reshape(-1, 24)
        diagonal = np.bincount(dofs.ravel(), weights=np.einsum("eii->ei", K).ravel(), minlength=3 * len(self.nodes))
        return diagonal <= 1e-12 * max(float(diagonal.max(initial=0.0)), 1e-300)

    def _connect(self, fine: _Level, coarse: _Level) -> None:
        fine.P = _Sparse(sp.diags(fine.free.astype(float)) @ self.P @ sp.diags(coarse.free.astype(float)))


# ---------------------------------------------------------------- the solver

class ElasticSolver:
    """Solves K u = f on a voxel model with some nodes held still.

    `fixed` is (nn,) to hold whole nodes, or (nn, 3) to hold single directions. Build the
    solver once per model and supports; then `solve` each load case.
    """

    def __init__(self, model: VoxelModel, E: float, nu: float, fixed: np.ndarray,
                 scale: np.ndarray | None = None, max_coarse_dofs: int = 6000,
                 smoothing: int = 2, should_stop=None):
        K, self.stress_matrix = brick_matrices(model.h, E, nu)
        self.element_matrix = K  # (24, 24) of a full voxel
        scale = model.fill.copy() if scale is None else np.array(scale, dtype=float)
        fixed = np.asarray(fixed, dtype=bool)
        fixed = fixed.ravel() if fixed.ndim == 2 else np.repeat(fixed, 3)
        self.levels = [_Level(model.elements, model.connectivity, model.nodes, K, scale, fixed)]
        self._links: list[_Coarsening] = []
        self.smoothing = smoothing
        while int(self.levels[-1].free.sum()) > max_coarse_dofs and len(self.levels) < 12:
            if should_stop is not None and should_stop():
                raise Stopped()
            link = _Coarsening(self.levels[-1])
            if link.n_elements >= self.levels[-1].n_elements:
                break
            self.levels.append(link.coarse_level(self.levels[-1]))
            self._links.append(link)
        for level in self.levels[:-1]:
            # Damped Jacobi smoothing; 4 / (3 lambda_max) damps the rough error well. The
            # optimizer's stiffness changes hardly move lambda_max, so it's worked out once.
            level.omega = 4.0 / (3.0 * 1.1 * level.largest_eigenvalue())

        self._finish_coarsest()

    @property
    def fine(self) -> _Level:
        return self.levels[0]

    def _finish_coarsest(self) -> None:
        self._coarse_free = np.nonzero(self.levels[-1].free)[0]
        if len(self._coarse_free) == 0:
            raise SolveError("Everything is held still, so there's nothing to solve.")
        self._factor_coarsest()
        # A part that can still move or spin gives a (nearly) zero pivot: around 1e-15 of the
        # largest, against 1e-5 or more for even a slender part that's held.
        pivots = np.abs(self._lu.U.diagonal())
        if pivots.min() < 1e-11 * pivots.max():
            raise SolveError("The supports don't hold the part still: it could still move or turn.")

    def update_fixed(self, fixed: np.ndarray) -> None:
        """Hold a different set of nodes (same voxels, same stiffness), given like `fixed`
        when building. The grids' bookkeeping stays, so it's much quicker than a new solver:
        the analysis uses it to let go of a face the part rests against where it pulls away.
        The smoothing keeps its damping, which hardly depends on which nodes are held."""
        fixed = np.asarray(fixed, dtype=bool)
        fixed = fixed.ravel() if fixed.ndim == 2 else np.repeat(fixed, 3)
        fine = self.fine
        if np.array_equal(fixed, fine.fixed):
            return
        before = fine.free
        fine.set_fixed(fixed.copy())
        fine.set_values(fine.K, fine.scale)
        changed = np.nonzero((before != fine.free)[fine.dofs].any(axis=1))[0]
        for link, finer, coarser in zip(self._links, self.levels[:-1], self.levels[1:]):
            changed = link.update(finer, coarser, changed)
        self._finish_coarsest()

    def reactions(self, u: np.ndarray, f: np.ndarray) -> np.ndarray:
        """The forces the supports put on the part (one per equation, zero where nothing is
        held), for displacements u solved for loads f."""
        fine = self.fine
        return np.where(fine.fixed, fine.product(u) - f, 0.0)

    def best_multiple(self, x: np.ndarray, f: np.ndarray) -> np.ndarray:
        """x (with the held displacements at zero) times the number that brings it closest
        to the solution for loads f, as the stiffness measures it: a good start for solve
        when x was solved for a stiffer or softer version of the part."""
        fine = self.fine
        x = np.where(fine.free, x, 0.0)
        energy = float(x @ fine.apply(x))
        return x * (float(np.where(fine.free, f, 0.0) @ x) / energy) if energy > 0 else x

    def update_scale(self, scale: np.ndarray, fixed: np.ndarray | None = None) -> None:
        """New stiffness multipliers for the voxels (same voxels), and with `fixed` (given
        like when building) a different set of held nodes too. Only the coarse grids' numbers
        are redone, which is much quicker than a new solver. As in update_fixed, the smoothing
        keeps its damping: that hardly depends on the stiffness or on which nodes are held."""
        fine = self.fine
        if fixed is not None:
            fixed = np.asarray(fixed, dtype=bool)
            fixed = fixed.ravel() if fixed.ndim == 2 else np.repeat(fixed, 3)
            if np.array_equal(fixed, fine.fixed):
                fixed = None
            else:
                fine.set_fixed(fixed.copy())
                for link in self._links:
                    link._shared = None  # its matrices for voxels with a held corner are out of date
        fine.set_values(fine.K, np.array(scale, dtype=float))
        for link, finer, coarser in zip(self._links, self.levels[:-1], self.levels[1:]):
            K = link.galerkin(finer)
            if fixed is not None:
                coarser.set_fixed(link._held_below(K))
            coarser.set_values(K, None)
            if fixed is not None:
                link._connect(finer, coarser)
        if fixed is None:
            self._factor_coarsest()
        else:
            self._finish_coarsest()

    def _factor_coarsest(self) -> None:
        last = self.levels[-1]
        A = last.assemble()[self._coarse_free][:, self._coarse_free]
        try:
            # This ordering suits a symmetric matrix: less fill-in, about 2.5 times quicker.
            self._lu = splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A")
        except RuntimeError as exc:
            raise SolveError("The supports don't hold the part still.") from exc

    def solve(self, f: np.ndarray, tol: float = 1e-6, max_steps: int = 500, x0=None, callback=None):
        """Displacements (one per equation) for loads f. Returns (u, steps).

        `callback(step, residual)` is called every step; it can raise Stopped.
        """
        L = self.fine
        b = np.where(L.free, f, 0.0)
        b_norm = float(np.linalg.norm(b))
        x = np.zeros(L.ndof) if x0 is None else np.where(L.free, x0, 0.0)
        if b_norm == 0.0:
            return x, 0
        r = b - L.apply(x)
        z = self._vcycle(0, r)
        p = z.copy()
        rz = float(r @ z)
        for step in range(1, max_steps + 1):
            Ap = L.apply(p)
            pAp = float(p @ Ap)
            if pAp <= 0:
                raise SolveError("The supports don't hold the part still.")
            alpha = rz / pAp
            x += alpha * p
            r -= alpha * Ap
            residual = float(np.linalg.norm(r)) / b_norm
            if callback is not None:
                callback(step, residual)
            if residual < tol:
                return x, step
            z = self._vcycle(0, r)
            rz_new = float(r @ z)
            p = z + (rz_new / rz) * p
            rz = rz_new
        raise SolveError(f"The solver didn't settle in {max_steps} steps.")

    def stresses(self, u: np.ndarray) -> np.ndarray:
        """(ne, 6) stress at each voxel centre, MPa, in VOIGT order."""
        return u[self.fine.dofs] @ self.stress_matrix.T

    def _vcycle(self, index: int, r: np.ndarray) -> np.ndarray:
        L = self.levels[index]
        if index == len(self.levels) - 1:
            x = np.zeros(L.ndof)
            x[self._coarse_free] = self._lu.solve(r[self._coarse_free])
            return x
        w = L.omega * L.inv_diag
        x = w * r
        for _ in range(self.smoothing - 1):
            x += w * (r - L.apply(x))
        x += L.P.times(self._vcycle(index + 1, L.P.transpose_times(r - L.apply(x))))
        for _ in range(self.smoothing):
            x += w * (r - L.apply(x))
        return x
