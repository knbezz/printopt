import numpy as np
import pytest

from printopt.materials import PLA_BASIC
from printopt.strength import (ALONG, APART, SLIDING, failure_index, failure_indexes, failure_measures, index_bounds,
                               pull_direction)

M = PLA_BASIC


def stress(**parts):
    order = ["xx", "yy", "zz", "yz", "xz", "xy"]
    return np.array([[parts.get(k, 0.0) for k in order]])


def test_strengths_are_for_parts_as_printed():
    # From the independent P1S test (see materials.py), not the sheet's annealed bars.
    assert M.strength_along == 34 and M.strength_apart == 30 and M.modulus == 2340
    assert M.strength_sliding == pytest.approx(30 / np.sqrt(3))
    assert M.strength_apart < M.strength_along < M.tensile_xy  # weaker across, and under the sheet


def test_pulling_across_the_layers_is_weaker_than_along():
    pull_up = stress(zz=10.0)
    index, mode = failure_index(pull_up, [0, 0, 1], M)   # printed standing up: pulls layers apart
    assert mode[0] == APART and index[0] == pytest.approx(10.0 / M.strength_apart)
    index, mode = failure_index(pull_up, [1, 0, 0], M)   # printed lying down: pulls along them
    assert mode[0] == ALONG and index[0] == pytest.approx(10.0 / M.strength_along)


def test_only_the_layer_direction_matters_not_its_sign():
    s = stress(zz=7.0, xz=3.0)
    assert np.allclose(failure_index(s, [0, 0, 1], M)[0], failure_index(s, [0, 0, -1], M)[0])


def test_shear_along_the_layers_makes_them_slide():
    index, mode = failure_index(stress(xz=5.0), [0, 0, 1], M)
    assert mode[0] == SLIDING and index[0] == pytest.approx(5.0 / M.strength_sliding)
    # The same shear doesn't touch layers lying in the xz plane: only the plain check is left.
    index, mode = failure_index(stress(xz=5.0), [0, 1, 0], M)
    assert mode[0] == ALONG and index[0] == pytest.approx(np.sqrt(3) * 5.0 / M.strength_along)


def test_pushing_layers_together_is_fine():
    index, mode = failure_index(stress(zz=-30.0), [0, 0, 1], M)
    assert mode[0] == ALONG and index[0] == pytest.approx(30.0 / M.strength_along)


def test_pull_and_slide_add_up():
    pull, slide = 0.6 * M.strength_apart, 0.6 * M.strength_sliding
    index, _ = failure_index(stress(zz=pull, xz=slide), [0, 0, 1], M)
    assert index[0] == pytest.approx(np.hypot(0.6, 0.6))


def test_tilted_layers():
    # Pulling along x on a part printed with up tilted 45 degrees in the xz plane: the
    # layers feel half the stress straight across them and half sliding along them.
    up = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)
    index, _ = failure_index(stress(xx=10.0), up, M)
    expected = max(10.0 / M.strength_along, np.hypot(5.0 / M.strength_apart, 5.0 / M.strength_sliding))
    assert index[0] == pytest.approx(expected)


@pytest.mark.parametrize("up", [[0, 0, 1], [1, 0, 0], [0.3, -0.5, 0.8]])
def test_the_optimizer_sees_the_same_checks_with_the_right_slopes(up):
    rng = np.random.default_rng(4)
    s = rng.normal(0.0, 10.0, (50, 6))
    along, layers, d_along, d_layers = failure_measures(s, up, M)
    index, _ = failure_index(s, up, M)
    assert np.maximum(along, layers) == pytest.approx(index)
    step = 1e-6
    for k in range(6):
        nudged = s.copy()
        nudged[:, k] += step
        a2, l2, _, _ = failure_measures(nudged, up, M)
        assert (a2 - along) / step == pytest.approx(d_along[:, k], abs=1e-4)
        assert (l2 - layers) / step == pytest.approx(d_layers[:, k], abs=1e-4)


def test_what_the_index_cant_go_under_or_over_whatever_the_print_direction():
    rng = np.random.default_rng(11)
    s = rng.normal(0.0, 10.0, (60, 6))
    s[0] = [20.0, 0, 0, 0, 0, 0]  # plain pulling: some direction reaches the ceiling, pulled and sheared at 45°
    index = failure_indexes(s, rng.normal(size=(400, 3)), M)
    floor, ceiling = index_bounds(s, M)
    assert (index >= floor[:, None] * (1 - 1e-12)).all() and (index <= ceiling[:, None] * (1 + 1e-12)).all()
    assert floor[0] == pytest.approx(20.0 / M.strength_along)
    assert ceiling[0] == pytest.approx(np.hypot(20.0 / M.strength_apart, 10.0 / M.strength_sliding))
    assert index[0].max() > 0.8 * ceiling[0]


def test_many_print_directions_at_once_match_one_at_a_time():
    rng = np.random.default_rng(7)
    s = rng.normal(0.0, 10.0, (40, 6))
    ups = rng.normal(size=(9, 3)) * rng.uniform(0.5, 3.0, (9, 1))  # any length will do
    ups[0] = [0.0, 0.0, 1.0]
    together = failure_indexes(s, ups, M)
    assert together.shape == (40, 9)
    for k, up in enumerate(ups):
        alone, _ = failure_index(s, up, M)
        assert together[:, k] == pytest.approx(alone, rel=1e-9)


# ------------------------------------------------------------------ the arrow at the weakest spot

def test_the_pull_goes_the_way_its_stretched():
    d, pulls = pull_direction([10.0, 0, 0, 0, 0, 0])
    assert pulls and np.allclose(d, [1, 0, 0])
    d, pulls = pull_direction([0, 0, -10.0, 0, 0, 0])  # squeezed: a push
    assert not pulls and np.allclose(d, [0, 0, 1])
    d, pulls = pull_direction([2.0, 0, -10.0, 0, 0, 0])  # squeezed much harder than pulled
    assert not pulls and np.allclose(d, [0, 0, 1])
    d, pulls = pull_direction([9.0, 0, -10.0, 0, 0, 0])  # about as much: the pull
    assert pulls and np.allclose(d, [1, 0, 0])


def test_plain_shear_pulls_at_45_degrees():
    d, pulls = pull_direction([0, 0, 0, 0, 0, 5.0])  # xy shear
    assert pulls and np.allclose(d, np.array([1, 1, 0]) / np.sqrt(2))
