import numpy as np
import pytest

from printopt.mma import MMA


def run(mma, x, objective, constraint, steps=150):
    for _ in range(steps):
        f0, df0 = objective(x)
        g, dg = constraint(x)
        new = mma.step(x, f0, df0, g, dg)
        if np.abs(new - x).max() < 1e-7:
            return new
        x = new
    return x


def test_finds_the_closest_point_under_a_budget():
    # Minimize sum (x - a)^2 with sum(x) <= 2: the answer is a shifted down evenly, clipped.
    a = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    x = run(MMA(5), np.full(5, 0.5),
            lambda x: (float(np.sum((x - a) ** 2)), 2 * (x - a)),
            lambda x: (float(x.sum() - 2.0), np.ones(5)))
    # Shifting all five down by 0.14 would take the last below 0, so it stops at 0 and the
    # other four shift by 0.15.
    expected = [0.75, 0.65, 0.55, 0.05, 0.0]
    # Plain MMA circles an optimum inside the bounds at about 1% (its asymptotes stay at least
    # 0.01 away), which is plenty for densities that end up at 0 or 1.
    assert x == pytest.approx(expected, abs=0.01)
    assert x.sum() <= 2.0 + 0.01


def test_a_constraint_that_isnt_in_the_way_is_ignored():
    a = np.array([0.3, 0.6, 0.2])
    x = run(MMA(3), np.full(3, 0.5),
            lambda x: (float(np.sum((x - a) ** 2)), 2 * (x - a)),
            lambda x: (float(x.sum() - 5.0), np.ones(3)))
    assert x == pytest.approx(a, abs=0.01)


def test_curved_constraint():
    # Maximize sum(x) inside the unit ball: every x_i = 1 / sqrt(n).
    n = 4
    x = run(MMA(n), np.full(n, 0.1),
            lambda x: (-float(x.sum()), -np.ones(n)),
            lambda x: (float(x @ x - 1.0), 2 * x), steps=300)
    assert x == pytest.approx(np.full(n, 0.5), abs=1e-3)


def test_steps_stay_inside_the_bounds_and_move_limit():
    mma = MMA(3, move=0.1)
    x = np.array([0.0, 0.5, 1.0])
    new = mma.step(x, 0.0, np.array([1.0, -1.0, 1.0]), -1.0, np.zeros(3))
    assert np.all(new >= 0.0) and np.all(new <= 1.0)
    assert np.abs(new - x).max() <= 0.1 + 1e-12
