"""How close printed plastic is to breaking, with the layer lines taken into account.

Along the layers a print behaves like ordinary plastic, checked with the von Mises stress.
Across the layers it's weaker, and the layers can fail two ways: pulled apart (tension
straight across them) or sliding over each other (shear along them). The two combine:
a spot that is both pulled and sheared breaks sooner than either alone suggests.

The failure index is stress divided by strength: 1 means it breaks at this load, 0.5 means
it holds twice the load.
"""

from __future__ import annotations

import numpy as np

from .materials import Material

ALONG, APART, SLIDING, INFILL = 0, 1, 2, 3
MODE_NAMES = {
    ALONG: "material breaking along the layers",
    APART: "layers pulled apart",
    SLIDING: "layers sliding",
    INFILL: "infill breaking",  # set by the analysis where it's mostly infill (see analysis.check)
}


# The arrow at the weakest spot shows a push only when the push is this much stronger than any
# pull: in plain shear the two are equal, and the pull is what the layers feel.
PUSH_WINS = 1.25


def pull_direction(stress) -> tuple[np.ndarray, bool]:
    """Which way a stress (6, in fem.VOIGT order) pulls hardest: the direction of its largest
    principal stress as a unit vector, and True. Where it mostly pushes (its most squeezed
    direction is PUSH_WINS times stronger than any pull), that direction and False. The
    vector's sign doesn't matter (a pull goes both ways); its largest part is made positive."""
    xx, yy, zz, yz, xz, xy = np.asarray(stress, dtype=float)
    values, vectors = np.linalg.eigh(np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]))
    pulls = not (values[0] < 0 and -values[0] > PUSH_WINS * max(values[-1], 0.0))
    d = vectors[:, -1] if pulls else vectors[:, 0]
    return (d if d[np.argmax(np.abs(d))] > 0 else -d), pulls


def failure_index(stress: np.ndarray, up, material: Material) -> tuple[np.ndarray, np.ndarray]:
    """For stresses (n, 6, in fem.VOIGT order) in a part printed with `up` pointing up:
    the failure index of each, and which way it would fail (ALONG, APART or SLIDING)."""
    s = np.atleast_2d(np.asarray(stress, dtype=float))
    up = np.asarray(up, dtype=float)
    up = up / np.linalg.norm(up)
    sxx, syy, szz, syz, sxz, sxy = s.T
    von_mises = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                        + 3.0 * (syz ** 2 + sxz ** 2 + sxy ** 2))
    # The stress pushing on a layer surface: straight through it, and along it.
    ux, uy, uz = up
    traction = np.stack([sxx * ux + sxy * uy + sxz * uz,
                         sxy * ux + syy * uy + syz * uz,
                         sxz * ux + syz * uy + szz * uz], axis=1)
    normal = traction @ up
    shear = np.linalg.norm(traction - normal[:, None] * up, axis=1)

    along = von_mises / material.strength_along
    apart = np.maximum(normal, 0.0) / material.strength_apart  # pushing layers together is fine
    sliding = shear / material.strength_sliding
    layers = np.hypot(apart, sliding)
    index = np.maximum(along, layers)
    mode = np.where(along >= layers, ALONG, np.where(apart >= sliding, APART, SLIDING))
    return index, mode


def failure_indexes(stress: np.ndarray, ups, material: Material) -> np.ndarray:
    """failure_index for many print directions at once: (n, k) for stresses (n, 6) and
    directions `ups` (k, 3). Much quicker than k calls: the stress across the layers is
    u.S.u, and the whole stress on a layer surface has length squared u.S².u, so both come
    from one small matrix product each."""
    s = np.atleast_2d(np.asarray(stress, dtype=float))
    ups = np.atleast_2d(np.asarray(ups, dtype=float))
    ups = ups / np.linalg.norm(ups, axis=1, keepdims=True)
    sxx, syy, szz, syz, sxz, sxy = s.T
    von_mises = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                        + 3.0 * (syz ** 2 + sxz ** 2 + sxy ** 2))
    ux, uy, uz = ups.T
    quadratic = np.stack([ux * ux, uy * uy, uz * uz, 2 * uy * uz, 2 * ux * uz, 2 * ux * uy])  # (6, k)
    squared = np.stack([sxx * sxx + sxy * sxy + sxz * sxz,  # S² in the same order as the stresses
                        sxy * sxy + syy * syy + syz * syz,
                        sxz * sxz + syz * syz + szz * szz,
                        sxy * sxz + syy * syz + syz * szz,
                        sxx * sxz + sxy * syz + sxz * szz,
                        sxx * sxy + sxy * syy + sxz * syz], axis=1)
    normal = s @ quadratic
    shear = np.sqrt(np.maximum(squared @ quadratic - normal ** 2, 0.0))
    apart = np.maximum(normal, 0.0) / material.strength_apart
    sliding = shear / material.strength_sliding
    return np.maximum((von_mises / material.strength_along)[:, None], np.hypot(apart, sliding))


def index_bounds(stress: np.ndarray, material: Material) -> tuple[np.ndarray, np.ndarray]:
    """For stresses (n, 6): what the failure index (failure_index) can't go under, whatever
    the print direction, and what it can't go over. Along the layers it's the same every way,
    so it can't go under that. Across them, no surface is pulled harder than the largest
    principal stress, nor sheared harder than half the spread of the principal stresses, so
    it can't go over the two of those together."""
    s = np.atleast_2d(np.asarray(stress, dtype=float))
    sxx, syy, szz, syz, sxz, sxy = s.T
    von_mises = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                        + 3.0 * (syz ** 2 + sxz ** 2 + sxy ** 2))
    tensor = np.stack([np.stack([sxx, sxy, sxz], axis=1),
                       np.stack([sxy, syy, syz], axis=1),
                       np.stack([sxz, syz, szz], axis=1)], axis=1)
    principal = np.linalg.eigvalsh(tensor)  # smallest first
    pulled = np.maximum(principal[:, 2], 0.0) / material.strength_apart
    sheared = 0.5 * (principal[:, 2] - principal[:, 0]) / material.strength_sliding
    along = von_mises / material.strength_along
    return along, np.maximum(along, np.hypot(pulled, sheared))


# For the optimizer: both checks are the square root of a quadratic form in the six stresses,
# index = sqrt(s' Q s), which makes their slopes simple: Q s / index.
_VON_MISES = np.zeros((6, 6))
_VON_MISES[:3, :3] = -0.5
_VON_MISES[[0, 1, 2], [0, 1, 2]] = 1.0
_VON_MISES[[3, 4, 5], [3, 4, 5]] = 3.0


def _traction_matrix(up: np.ndarray) -> np.ndarray:
    """(3, 6): the stress pushing on a surface facing `up`, from the six stresses."""
    nx, ny, nz = up
    return np.array([[nx, 0, 0, 0, nz, ny],
                     [0, ny, 0, nz, 0, nx],
                     [0, 0, nz, ny, nx, 0]], dtype=float)


def failure_measures(stress: np.ndarray, up, material: Material):
    """The two failure indexes separately, with their slopes, for the optimizer.

    Returns (along, layers, d_along, d_layers): (n,) indexes as in failure_index (which takes
    the larger of the two) and (n, 6) slopes with respect to the six stresses."""
    s = np.atleast_2d(np.asarray(stress, dtype=float))
    up = np.asarray(up, dtype=float)
    up = up / np.linalg.norm(up)
    N = _traction_matrix(up)
    a = N.T @ up                    # stress straight across the layers = a . s
    Qv = _VON_MISES / material.strength_along ** 2
    Qs = (N.T @ N - np.outer(a, a)) / material.strength_sliding ** 2  # sliding along the layers
    Qa = np.outer(a, a) / material.strength_apart ** 2                 # pulling them apart

    qv = s @ Qv
    along = np.sqrt(np.maximum(np.einsum("ij,ij->i", qv, s), 0.0))
    pulled = (s @ a) > 0.0          # pushing layers together doesn't count
    ql = s @ Qs + np.where(pulled[:, None], s @ Qa, 0.0)
    layers = np.sqrt(np.maximum(np.einsum("ij,ij->i", ql, s), 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        d_along = np.where(along[:, None] > 0, qv / along[:, None], 0.0)
        d_layers = np.where(layers[:, None] > 0, ql / layers[:, None], 0.0)
    return along, layers, d_along, d_layers
