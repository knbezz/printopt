"""What the 3D view draws over the part: the colors of the layer lines and the label at the
weakest spot. No window: only the functions that work these out."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

import numpy as np
import pytest
import pyvista as pv

from printopt.analysis import CaseCheck
from printopt.app import spot_label
from printopt.strength import ALONG, APART, INFILL, MODE_NAMES, SLIDING
from printopt.viewer import NOT_CHECKED, STRESS_ARROW, TOO_WEAK, USE_STEPS, line_shades, map_colors, stress_arrow


def test_map_colors_match_the_stress_map():
    colors = map_colors([0.0, 100.0, 150.0, np.nan, 30.0], held=[False, False, False, False, True])
    assert np.allclose(colors[0], pv.Color(USE_STEPS[0]).int_rgb, atol=1)
    assert np.allclose(colors[1], pv.Color(USE_STEPS[-1]).int_rgb, atol=1)
    assert np.allclose(colors[2], pv.Color(TOO_WEAK).int_rgb)
    assert np.allclose(colors[3:], pv.Color(NOT_CHECKED).int_rgb)  # not checked, or held by a support


def test_layer_lines_stand_out_from_any_color_under_them():
    # They're see-through: black darkens light colors, white lightens dark ones.
    under = [pv.Color(c).int_rgb for c in (USE_STEPS[0], "#cdd3dd", USE_STEPS[-1], TOO_WEAK, "#1757ac")]
    shades = line_shades(under).tolist()
    assert shades == [[0, 0, 0], [0, 0, 0], [255, 255, 255], [255, 255, 255], [255, 255, 255]]


def check(holds, mode):
    return CaseCheck("Knock", 4.0, holds, np.array([25.0]), np.zeros(3), mode, "Inside fillet", 0.3)


def test_the_weakest_spot_says_how_it_would_break():
    assert spot_label(check(11.0, MODE_NAMES[SLIDING])).endswith("(layers sliding)")
    assert spot_label(check(11.0, MODE_NAMES[APART])).endswith("(layers pulled apart)")
    assert spot_label(check(11.0, MODE_NAMES[ALONG])).endswith("(plastic breaking)")
    assert spot_label(check(3.3, MODE_NAMES[INFILL])).endswith("(infill breaking inside)")  # under the colors
    assert spot_label(check(11.0, MODE_NAMES[ALONG])).startswith("Weakest spot: ")
    assert spot_label(check(0.3, MODE_NAMES[SLIDING])).startswith("Too weak here: ")


def test_the_double_arrow_points_out_for_a_pull_and_in_for_a_push():
    def tips(pulls):  # how far from the middle the wide parts (the heads) are, along the arrow
        mesh = stress_arrow(np.zeros(3), [0, 0, 1], pulls, 100.0)
        p = np.asarray(mesh.points)
        assert np.ptp(p[:, 2]) == pytest.approx(STRESS_ARROW * 100.0, rel=0.01)
        wide = np.hypot(p[:, 0], p[:, 1]) > 0.06 * STRESS_ARROW * 100.0 / 2
        return np.abs(p[wide, 2]).mean() / (STRESS_ARROW * 100.0 / 2)

    assert tips(True) > 0.6 and tips(False) < 0.4


def test_the_double_arrow_sits_a_little_off_the_surface():
    mesh = stress_arrow(np.zeros(3), [1, 0, 0], True, 100.0, normal=np.array([0, 0, 1.0]))
    assert np.asarray(mesh.points)[:, 2].mean() == pytest.approx(1.2, abs=0.05)
