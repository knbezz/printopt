import numpy as np
import pytest
import scipy.sparse.linalg as spla

from printopt.fem import ElasticSolver, SolveError, Stopped, brick_matrices
from printopt.voxels import VoxelModel

E, NU = 2680.0, 0.35


def block(n, h=1.0):
    return VoxelModel.from_mask(np.ones(tuple(n), dtype=bool), np.zeros(3), h)


def end_load(model, x, total):
    """Nodal forces for an even push spread over the end face at x (corner and edge nodes
    carry a quarter and a half of an inside node's share)."""
    p = model.node_points()
    end = np.nonzero(np.isclose(p[:, 0], x))[0]
    jk = model.nodes[end][:, 1:]
    top = model.nodes[:, 1:].max(axis=0)
    w = np.ones(len(end))
    for axis in range(2):
        w[(jk[:, axis] == 0) | (jk[:, axis] == top[axis])] *= 0.5
    f = np.zeros((model.n_nodes, 3))
    f[end] = np.outer(w / w.sum(), total)
    return f


def test_element_moves_freely_only_as_a_rigid_body():
    K, _ = brick_matrices(1.0, E, NU)
    eigenvalues = np.linalg.eigvalsh(K)
    assert np.allclose(K, K.T)
    assert np.sum(np.abs(eigenvalues) < 1e-8 * eigenvalues.max()) == 6
    assert eigenvalues[6] > 0


def test_pulling_a_bar_gives_even_stress():
    model = block((20, 4, 4))
    p = model.node_points()
    fixed = np.zeros((model.n_nodes, 3), dtype=bool)
    start = np.isclose(p[:, 0], 0.0)
    fixed[start, 0] = True                               # the end can still shrink sideways
    fixed[start & np.isclose(p[:, 1], 0) & np.isclose(p[:, 2], 0)] = True
    fixed[start & np.isclose(p[:, 1], 4) & np.isclose(p[:, 2], 0), 2] = True
    fixed[start & np.isclose(p[:, 1], 0) & np.isclose(p[:, 2], 4), 1] = True
    f = end_load(model, 20.0, [160.0, 0, 0])             # 10 MPa on 4 x 4 mm
    solver = ElasticSolver(model, E, NU, fixed)
    u, _ = solver.solve(f.ravel(), tol=1e-10)
    stress = solver.stresses(u)
    assert np.allclose(stress[:, 0], 10.0, atol=1e-6)
    assert np.allclose(stress[:, 1:], 0.0, atol=1e-6)
    stretch = u.reshape(-1, 3)[np.isclose(p[:, 0], 20.0), 0]
    assert np.allclose(stretch, 10.0 / E * 20.0)


@pytest.mark.parametrize("h", [2.0, 1.0])
def test_cantilever_matches_beam_theory(h):
    L, b, t, load = 60.0, 6.0, 6.0, 10.0
    model = block(np.round(np.array([L, b, t]) / h).astype(int), h)
    p = model.node_points()
    f = end_load(model, L, [0, 0, -load])
    solver = ElasticSolver(model, E, NU, np.isclose(p[:, 0], 0.0))
    u, steps = solver.solve(f.ravel())
    I = b * t ** 3 / 12
    G = E / (2 * (1 + NU))
    theory = load * L ** 3 / (3 * E * I) + load * L / (5 / 6 * G * b * t)  # bending + shear
    tip = -u.reshape(-1, 3)[np.isclose(p[:, 0], L), 2].mean()
    assert tip == pytest.approx(theory, rel=0.03)  # even with only 3 voxels through the beam
    c = model.element_centers()
    top = (np.abs(c[:, 0] - 30.0) < 0.51 * h) & np.isclose(c[:, 2], t - h / 2)
    bending = load * (L - c[top, 0]) * (t / 2 - h / 2) / I
    assert solver.stresses(u)[top, 0] == pytest.approx(bending, rel=0.01)


def test_multigrid_matches_a_direct_solve():
    rng = np.random.default_rng(3)
    solid = np.ones((24, 16, 10), dtype=bool)
    solid[6:18, 4:12, 3:] = False  # a pocket
    solid[:4, :4, :] = False       # a notch
    model = VoxelModel.from_mask(solid, np.zeros(3), 1.0)
    model.fill = rng.uniform(0.3, 1.0, model.n_elements)
    p = model.node_points()
    f = np.zeros((model.n_nodes, 3))
    top = np.isclose(p[:, 2], 10.0)
    f[top] = rng.standard_normal((top.sum(), 3))
    solver = ElasticSolver(model, E, NU, p[:, 2] < 1e-9, max_coarse_dofs=300)
    assert len(solver.levels) >= 3
    u, steps = solver.solve(f.ravel(), tol=1e-10)
    assert steps < 60
    A = solver.fine.assemble()
    free = solver.fine.free
    direct = np.zeros_like(u)
    direct[free] = spla.spsolve(A[free][:, free].tocsc(), f.ravel()[free])
    assert np.linalg.norm(u - direct) < 1e-8 * np.linalg.norm(direct)


def test_holding_other_nodes_matches_a_new_solver():
    solid = np.ones((20, 12, 8), dtype=bool)
    solid[8:14, 3:9, 4:] = False  # a pocket
    model = VoxelModel.from_mask(solid, np.zeros(3), 1.0)
    p = model.node_points()
    f = np.zeros((model.n_nodes, 3))
    f[np.isclose(p[:, 2], 8.0)] = [0.3, -0.2, -1.0]
    bottom = np.isclose(p[:, 2], 0.0)
    half = bottom & (p[:, 0] < 9.5)
    solver = ElasticSolver(model, E, NU, bottom, max_coarse_dofs=300)
    first, _ = solver.solve(f.ravel(), tol=1e-10)
    for fixed in (half, bottom):  # let go of half the bottom, then hold it all again
        solver.update_fixed(fixed)
        u, _ = solver.solve(f.ravel(), tol=1e-10)
        fresh, _ = ElasticSolver(model, E, NU, fixed, max_coarse_dofs=300).solve(f.ravel(), tol=1e-10)
        assert np.linalg.norm(u - fresh) < 1e-8 * np.linalg.norm(fresh)
    assert np.linalg.norm(u - first) < 1e-8 * np.linalg.norm(first)


def test_new_stiffness_and_held_nodes_match_a_new_solver():
    solid = np.ones((20, 12, 8), dtype=bool)
    solid[8:14, 3:9, 4:] = False  # a pocket
    model = VoxelModel.from_mask(solid, np.zeros(3), 1.0)
    p = model.node_points()
    f = np.zeros((model.n_nodes, 3))
    f[np.isclose(p[:, 2], 8.0)] = [0.3, -0.2, -1.0]
    bottom = np.isclose(p[:, 2], 0.0)
    half = bottom & (p[:, 0] < 9.5)
    soft = np.where(model.element_centers()[:, 0] < 6.0, 0.1, 1.0)  # like infill with walls
    solver = ElasticSolver(model, E, NU, half, max_coarse_dofs=300)
    solver.solve(f.ravel(), tol=1e-10)
    for scale, fixed in ((soft, bottom), (model.fill, half), (soft, half)):
        solver.update_scale(scale, fixed)
        u, _ = solver.solve(f.ravel(), tol=1e-10)
        fresh, _ = ElasticSolver(model, E, NU, fixed, scale=scale, max_coarse_dofs=300).solve(f.ravel(), tol=1e-10)
        assert np.linalg.norm(u - fresh) < 1e-8 * np.linalg.norm(fresh)


def test_letting_go_of_everything_cant_be_solved():
    model = block((6, 4, 4))
    p = model.node_points()
    solver = ElasticSolver(model, E, NU, np.isclose(p[:, 0], 0.0))
    with pytest.raises(SolveError):
        solver.update_fixed(np.zeros(model.n_nodes, dtype=bool))


def test_support_forces_balance_the_loads():
    L = 20.0
    model = block((20, 4, 4))
    p = model.node_points()
    f = end_load(model, L, [0, 0, -10.0])
    solver = ElasticSolver(model, E, NU, np.isclose(p[:, 0], 0.0))
    u, _ = solver.solve(f.ravel(), tol=1e-10)
    r = solver.reactions(u, f.ravel()).reshape(-1, 3)
    assert np.all(r[~np.isclose(p[:, 0], 0.0)] == 0.0)
    assert np.allclose(r.sum(axis=0), [0, 0, 10.0], atol=1e-6)
    moment = np.cross(p, r + f).sum(axis=0)  # the supports also take the load's turning
    assert np.allclose(moment, 0.0, atol=1e-5)


def test_a_part_that_isnt_held_cant_be_solved():
    model = block((4, 4, 4))
    with pytest.raises(SolveError):
        ElasticSolver(model, E, NU, np.zeros(model.n_nodes, dtype=bool))


def test_a_solve_can_be_stopped():
    model = block((16, 8, 8))
    p = model.node_points()
    solver = ElasticSolver(model, E, NU, np.isclose(p[:, 0], 0.0), max_coarse_dofs=200)

    def stop(step, residual):
        raise Stopped()

    with pytest.raises(Stopped):
        solver.solve(end_load(model, 16.0, [0, 0, -1.0]).ravel(), callback=stop)
