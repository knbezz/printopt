"""What the 3D view draws over the part: the colors of the layer lines and the label at the
weakest spot. No window: only the functions that work these out."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

import numpy as np
import pyvista as pv

from printopt.analysis import CaseCheck
from printopt.app import spot_label
from printopt.strength import ALONG, APART, INFILL, MODE_NAMES, SLIDING
from printopt.viewer import NOT_CHECKED, TOO_WEAK, USE_STEPS, line_shades, map_colors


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
