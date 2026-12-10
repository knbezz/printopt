import numpy as np
import pytest
from build123d import Box

from printopt import samples
from printopt.geometry import part_from_shape
from printopt.voxels import VoxelModel, voxel_size_for, voxelize


@pytest.fixture(scope="module")
def bracket():
    return part_from_shape(samples.bracket(), name="bracket")


def test_a_box_fills_its_voxels_exactly():
    part = part_from_shape(Box(10, 6, 4), name="box")
    model = voxelize(part.mesh.points, part.mesh.triangles, 1.0)
    assert model.n_elements == 240
    assert np.all(model.fill == 1.0)
    assert model.volume == pytest.approx(240.0)


def test_partly_filled_voxels_keep_the_volume_right(bracket):
    for h in (0.75, 0.4):
        model = voxelize(bracket.mesh.points, bracket.mesh.triangles, h)
        assert model.volume == pytest.approx(bracket.volume, rel=0.01)
        assert model.components().max() == 1


def test_a_plate_off_the_grid_keeps_its_thickness():
    # 0.75 mm voxels don't fit 20 or 5 mm evenly, so the last layer on three sides is partly full.
    part = part_from_shape(Box(20, 20, 5), name="plate")
    model = voxelize(part.mesh.points, part.mesh.triangles, 0.75)
    assert model.volume == pytest.approx(2000.0, rel=0.01)
    i, j, k = model.elements.T
    assert (i.max(), j.max(), k.max()) == (26, 26, 6)
    # Heights are measured exactly: the top layer (4.5 to 5 mm of 4.5 to 5.25) is 2/3 full.
    assert np.allclose(model.fill[(k == 6) & (i < 26) & (j < 26)], 2 / 3)


def test_voxel_sizes_are_round_numbers():
    assert voxel_size_for(19734, 60_000) == 0.75
    assert voxel_size_for(19734, 300_000) == 0.4
    assert voxel_size_for(1.0, 60_000) == 0.25  # never smaller than a quarter millimetre


def test_interpolation_reproduces_a_linear_field():
    model = VoxelModel.from_mask(np.ones((4, 3, 2), dtype=bool), np.array([1.0, 2.0, 3.0]), 0.5)
    p = model.node_points()
    field = p @ np.array([1.0, 2.0, 3.0]) + 4.0
    rng = np.random.default_rng(0)
    points = model.origin + rng.uniform(0, 1, (50, 3)) * np.array([2.0, 1.5, 1.0])
    assert np.allclose(model.interpolate(field, points), points @ np.array([1.0, 2.0, 3.0]) + 4.0)


def test_interpolation_skips_corners_without_a_value():
    model = VoxelModel.from_mask(np.ones((2, 1, 1), dtype=bool), np.zeros(3), 1.0)
    x = model.node_points()[:, 0]
    field = np.where(x == 2, np.nan, 1.0 + x)  # 1 at x = 0, 2 at x = 1, no value at x = 2
    assert model.interpolate(field, [[0.5, 0.5, 0.5]])[0] == pytest.approx(1.5)
    near, far = model.interpolate(field, [[1.2, 0.5, 0.5], [1.8, 0.5, 0.5]])
    assert near == pytest.approx(2.0) and np.isnan(far)  # far is mostly in the part without values
    assert model.interpolate(field, [[1.8, 0.5, 0.5]], min_weight=1e-6)[0] == pytest.approx(2.0)


def test_points_outside_snap_to_the_nearest_voxel():
    model = VoxelModel.from_mask(np.ones((2, 2, 2), dtype=bool), np.zeros(3), 1.0)
    index, local = model.locate([[5.0, 0.5, 0.5]])
    assert np.all(model.elements[index[0]] == [1, 0, 0])
    assert np.allclose(local[0], [1.0, 0.5, 0.5])


def test_pieces_touching_at_an_edge_are_separate():
    solid = np.zeros((4, 4, 1), dtype=bool)
    solid[0, 0, 0] = solid[1, 1, 0] = True  # share only an edge
    solid[3, 2:, 0] = True
    model = VoxelModel.from_mask(solid, np.zeros(3), 1.0)
    assert len(set(model.components())) == 3
