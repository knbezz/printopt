"""The 3D view: shows the part, highlights the feature under the mouse and selects on click.
It also draws the stress results as a color map, with the print bed under the part and lines
where the layers meet.

Moving around works as in Fusion (navigation.py): middle-drag pans, Shift+middle-drag
orbits upright around the point grabbed, Ctrl+Shift+middle-drag and the scroll wheel zoom
toward the cursor, and a middle double-click fits the part. The ViewCube in the top-right
corner (viewcube.py) turns to a view when clicked and orbits when dragged.

What's up, front and right (the view's axes) are the model's own, or on the Print tab the
printer's: the plate stays level on the screen and the part is turned onto it (set_axes)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyside6")  # make pyvistaqt use the same Qt as the app

import math
import time

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from pyvistaqt import QtInteractor
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QActionGroup, QCursor
from PySide6.QtWidgets import QMenu, QVBoxLayout, QWidget
from scipy.spatial import cKDTree
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleUser
from vtkmodules.vtkRenderingCore import vtkCellPicker, vtkMapper, vtkRenderer

from . import navigation as nav
from .geometry import Part
from .infill import InfillArea, SolidSpots
from .overlays import layer_lines, layer_note, layer_spacing
from .viewcube import COMPASS_SIDES, Hit, ViewCube

BASE = np.array([206, 211, 221], dtype=np.uint8)
HOVER = np.array([255, 190, 80], dtype=np.uint8)
SELECTED = np.array([52, 130, 246], dtype=np.uint8)
SELECTED_HOVER = np.array([120, 175, 255], dtype=np.uint8)
EDGE_COLOR = "#30343b"
CLICK_SLOP = 4  # pixels the mouse may move between press and release and still count as a click

# The stress map. One hue from light (little of the allowed strength used) to dark (all of
# it), so more always looks like more; red where the part is too weak; gray where a support
# holds it (not checked there). Checked for color blindness, see NOTES.md.
USE_STEPS = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
USE_COLORS = LinearSegmentedColormap.from_list("strength_used", USE_STEPS, N=256)
TOO_WEAK = "#dc3c3d"
NOT_CHECKED = "#8f8f8f"
USE_TITLE = "Strength used"
INK = "#191919"
INK_SECONDARY = "#666666"
BED_COLOR = "#8d96a5"
GHOST_COLOR = "#8d96a5"  # the original part, faintly behind an optimized shape
# Solid spots (infill.SolidSpots) are inside the part, so they're drawn over it, see-through:
# amber, which stands out from the blues of the stress map and the gray part; fainter where
# they're less dense. Your own infill areas likewise, in their faces' color (overlays.ROLE_COLORS).
SPOTS_COLOR = "#f0a020"
SPOTS_OPACITY = 0.5
LESS_DENSE_OPACITY = 0.3
AREA_COLOR = "#d04aa0"
AREA_OPACITY = 0.3
# Layer lines are see-through, black over light colors and white over dark ones (by luminance,
# 0-1), so they darken or lighten whatever is under them, in light or shadow.
LIGHT_SURFACE = 0.3
LINE_OPACITY = 0.45
LAYER_LINE_WIDTH = 1.0

# The window's layers: the view, the solid spots over it (set_spots), the ViewCube over all.
SPOTS_LAYER, CUBE_LAYER = 1, 2
ANIMATION_MS = 280      # turning to a view (the ViewCube, the View menu, fitting)
PIVOT_COLOR = "#22a35a"  # the dot orbiting turns around, as in Fusion
FARTHEST = 20.0         # zooming out stops this many times the part's size away


STRESS_ARROW = 0.16  # the double arrow at the weakest spot, end to end, of the part's diagonal
LABEL_LIFT = 0.12    # with the arrow, the weakest spot's label floats this far off the surface (of the diagonal)


def stress_arrow(point, direction, pulls: bool, size: float, normal=None) -> pv.PolyData:
    """A double arrow centred on `point` along `direction`, STRESS_ARROW of `size` long: heads
    out where the stress pulls, in where it pushes. Lifted a little off the surface along
    `normal`, so it doesn't sink into the part."""
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    half = STRESS_ARROW * size / 2.0
    centre = np.asarray(point, dtype=float) + (0.012 * size * np.asarray(normal) if normal is not None else 0.0)
    style = dict(scale=half, tip_length=0.38, tip_radius=0.13, shaft_radius=0.045)
    if pulls:
        ends = [pv.Arrow(start=centre, direction=d, **style), pv.Arrow(start=centre, direction=-d, **style)]
    else:
        ends = [pv.Arrow(start=centre + d * half, direction=-d, **style),
                pv.Arrow(start=centre - d * half, direction=d, **style)]
    return ends[0].merge(ends[1])


def map_colors(values, held=None) -> np.ndarray:
    """The stress map's colors (N x 3, 0-255) for `values`, percent of the allowed strength
    used; gray where it's NaN or `held`."""
    values = np.asarray(values, dtype=float)
    colors = USE_COLORS(np.clip(np.nan_to_num(values) / 100.0, 0.0, 1.0))[:, :3] * 255.0
    colors[values > 100.0] = pv.Color(TOO_WEAK).int_rgb
    gray = np.isnan(values) if held is None else np.isnan(values) | np.asarray(held, dtype=bool)
    colors[gray] = pv.Color(NOT_CHECKED).int_rgb
    return colors


def line_shades(under) -> np.ndarray:
    """Colors (N x 3, 0-255) for the see-through layer lines over surface colors `under`: black
    over light colors and white over dark ones, so they show on both (see LIGHT_SURFACE)."""
    c = np.asarray(under, dtype=float) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    light = linear @ np.array([0.2126, 0.7152, 0.0722]) > LIGHT_SURFACE
    return np.where(light[:, None], np.zeros(3), np.full(3, 255.0)).astype(np.uint8)


class PartView(QWidget):
    selectionChanged = Signal(list)  # feature indices
    hoverChanged = Signal(int)       # feature index, -1 when nothing is under the mouse
    valueHovered = Signal(float)     # stress map value under the mouse; NaN where it isn't checked
    designHovered = Signal(float)    # the same on an optimized shape; -1 when the mouse is off it
    cameraMoved = Signal()           # the camera moved, whatever moved it (see camera())

    def __init__(self, parent=None):
        super().__init__(parent)
        self.plotter = QtInteractor(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plotter)

        self.plotter.set_background("#f5f6f8", top="#d9dee7")
        self.plotter.add_axes()
        vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()  # draw edges on top of faces
        # The camera is moved here, as in Fusion (see the mouse section), not by VTK's own style.
        self.plotter.iren.style = vtkInteractorStyleUser()
        window = self.plotter.render_window
        window.SetNumberOfLayers(CUBE_LAYER + 1)
        self.cube = ViewCube(window, self.plotter.renderer, CUBE_LAYER)
        window.AddObserver("StartEvent", lambda *_: self.cube.sync(self.plotter.devicePixelRatioF()))

        self.part: Part | None = None
        self.selected: list[int] = []
        self.hover = -1
        self.axes = np.eye(3)         # which way is up, front and right: see set_axes
        self.base_axes = np.eye(3)    # the same, before your own front (set_front_here)
        self._front = np.eye(3)       # your own front: a turn around the up axis, see set_front_here
        self._home = None             # your own home view (set_home_here): direction and up, canonical
        self.legend = True            # the colors' legend at the side, with results or a colored shape
        self._bed_up = None           # the print direction the bed is shown for, see set_bed
        self._surface = None          # the dataset VTK draws, so colors can be changed in place
        self._part_actor = None
        self._feature_of_cell = None  # feature index of every triangle
        self._feature_colors = None   # base color of every feature, from the setup
        self._symbol_names: list[str] = []
        self._map = None              # the finer surface the stress map is drawn on
        self._map_actor = None
        self.showing_results = False
        self._held = None             # which map points a support holds
        self._pick_features = None    # feature index of every triangle of what's picked from
        self._design = None           # the optimized shape VTK draws, while it shows
        self.showing_design = False
        self._map_tree = None         # for finding the stress map's values under the layer lines
        self._layers = None           # the layer lines VTK draws, while they show
        self._layers_up = None        # the print direction they're drawn for
        self._layer_triangles = None  # the part's triangle under each of their points
        self._spots_renderer = None   # draws the solid spots over everything else, see set_spots
        self._spots = None  # what set_spots shows

        self._picker = vtkCellPicker()
        self._picker.SetTolerance(0.0005)
        self._picker.PickFromListOn()

        self._press_pos = None
        self._buttons_down = 0
        self._drag = None             # a middle-drag under way: what it does and where it started
        self._cube_press = None       # a left press on the ViewCube: where, and on what
        self._cube_last = None
        self._cube_dragged = False
        self._point_picker = vtkCellPicker()  # the point on whatever's shown under the mouse
        self._point_picker.SetTolerance(0.0005)
        self._animation = None        # (from, to, when it started) while turning to a view
        self._animation_timer = QTimer(self)
        self._animation_timer.setInterval(15)
        self._animation_timer.timeout.connect(self._animate)
        self._hover_pos = None
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(15)
        self._hover_timer.timeout.connect(self._update_hover)

        self._disable_vtk_keys()
        iren = self.plotter.iren.interactor
        for event, handler in (
            ("LeftButtonPressEvent", self._on_left_press),
            ("LeftButtonReleaseEvent", self._on_left_release),
            ("MiddleButtonPressEvent", self._on_middle_press),
            ("MiddleButtonReleaseEvent", self._on_middle_release),
            ("RightButtonPressEvent", self._on_right_press),
            ("RightButtonReleaseEvent", self._on_right_release),
            ("MouseWheelForwardEvent", self._on_wheel),
            ("MouseWheelBackwardEvent", self._on_wheel),
            ("MouseMoveEvent", self._on_move),
            ("LeaveEvent", self._on_leave),
        ):
            iren.AddObserver(event, handler, 10.0)

    # ------------------------------------------------------------ showing a part

    def show_part(self, part: Part) -> None:
        if part is not self.part:  # your own home and front were for the part before
            self._home, self._front = None, np.eye(3)
            self.axes = self.base_axes.copy()
            self.cube.set_axes(self.axes)
        self.hide_results()
        self.hide_design()
        self.set_spots(None)
        self._clear_layer_lines()
        self.plotter.remove_actor("ghost", render=False)
        self.set_bed(None)
        if self._map_actor is not None:
            self.plotter.remove_actor(self._map_actor, render=False)  # its scalar bar goes with it
        self._map = self._map_actor = self._map_tree = None
        self.part = part
        surface = self._part_surface()
        surface.cell_data["colors"] = np.tile(BASE, (surface.n_cells, 1))
        actor = self.plotter.add_mesh(
            surface, scalars="colors", rgb=True, smooth_shading=True, show_scalar_bar=False,
            ambient=0.28, diffuse=0.75, specular=0.15, name="part",
        )
        self._part_actor = actor
        self._surface = actor.mapper.dataset
        self._feature_of_cell = np.asarray(self._surface.cell_data["feature"])
        self._pick_features = self._feature_of_cell

        if part.edges:
            points = np.vstack(part.edges)
            lines, start = [], 0
            for polyline in part.edges:
                n = len(polyline)
                lines.append(np.r_[n, np.arange(start, start + n)])
                start += n
            self.plotter.add_mesh(pv.PolyData(points, lines=np.concatenate(lines)), color=EDGE_COLOR,
                                  line_width=1.6, lighting=False, pickable=False, name="edges")
        else:
            self.plotter.remove_actor("edges")

        self._picker.InitializePickList()
        self._picker.AddPickList(actor)
        self.selected, self.hover = [], -1
        self._feature_colors = None
        self.set_symbols([])
        self._set_view("iso", animate=False)

    def _part_surface(self) -> pv.PolyData:
        mesh = self.part.mesh
        cells = np.hstack([np.full((len(mesh.triangles), 1), 3), mesh.triangles]).ravel()
        surface = pv.PolyData(mesh.points, cells)
        surface.cell_data["feature"] = self.part.feature_of_triangle()
        surface.compute_normals(cell_normals=False, point_normals=True, split_vertices=False,
                                consistent_normals=False, auto_orient_normals=False, inplace=True)
        return surface

    # ------------------------------------------------------------ results

    def results_points(self) -> np.ndarray:
        """Points the stress map needs values for, in show_results."""
        self._ensure_map()
        return np.asarray(self._map.points)

    def results_point_features(self) -> np.ndarray:
        """The feature each of results_points() lies on."""
        self._ensure_map()
        features = np.zeros(self._map.n_points, dtype=np.int64)
        for k in range(3):
            features[self._map_triangles[:, k]] = self._map.cell_data["feature"]
        return features

    def _ensure_map(self) -> None:
        """The stress map: the part's surface cut into small triangles, so the colors can change
        across a face (a big flat face is only two triangles in the part's own mesh)."""
        if self._map_actor is not None:
            return
        size = float(np.linalg.norm(self.part.size))
        surface = self._part_surface().subdivide_adaptive(max_edge_len=size / 100)
        surface.point_data["use"] = np.full(surface.n_points, np.nan)
        self._map_actor = self.plotter.add_mesh(
            surface, scalars="use", cmap=USE_COLORS, clim=(0.0, 100.0), above_color=TOO_WEAK,
            nan_color=NOT_CHECKED, smooth_shading=True, ambient=0.5, diffuse=0.55, specular=0.0,
            name="results", reset_camera=False, render=False, show_scalar_bar=True,
            scalar_bar_args=dict(
                title=USE_TITLE, n_labels=6, fmt="%.0f%%", vertical=True, position_x=0.885,
                position_y=0.3, width=0.045, height=0.42, title_font_size=15, label_font_size=13,
                font_family="arial", color=INK_SECONDARY, above_label="Too weak", nan_annotation=True,
            ),
        )
        self._map = self._map_actor.mapper.dataset  # what VTK draws, to change the values in place
        self._map_triangles = self._map.faces.reshape(-1, 4)[:, 1:]
        bar = self.plotter.scalar_bars[USE_TITLE]
        bar.SetNanAnnotation("Held")
        bar.GetTitleTextProperty().SetColor(pv.Color(INK).float_rgb)
        bar.GetTitleTextProperty().BoldOff()
        bar.SetTextPad(6)
        bar.SetVerticalTitleSeparation(8)
        self._map_actor.SetVisibility(False)
        bar.SetVisibility(False)

    def show_results(self, values: np.ndarray, weakest=None, label: str = "",
                     held_areas: pv.PolyData | None = None, held: np.ndarray | None = None,
                     arrow=None) -> None:
        """Color the part by `values` (percent of the allowed strength used, one per
        results_points()) and mark the weakest spot. `held_areas` are drawn in gray on top,
        exactly; `held` says which of results_points() they cover, for the hover readout.
        `arrow` (a direction and whether it pulls, see strength.pull_direction) draws a double
        arrow at the weakest spot: which way the stress pulls there, against the layer lines."""
        if self.part is None:
            return
        self.hide_design()
        self._ensure_map()
        values = np.asarray(values, dtype=float)
        if values.shape != (self._map.n_points,):
            raise ValueError("show_results needs one value for each of results_points()")
        self._map.point_data["use"][:] = values
        self._map.GetPointData().GetArray("use").Modified()
        self._held = None if held is None else np.asarray(held, dtype=bool)
        self.plotter.remove_actor("held", render=False)
        if held_areas is not None:
            actor = self.plotter.add_mesh(held_areas, color=NOT_CHECKED, smooth_shading=True, ambient=0.5,
                                          diffuse=0.55, specular=0.0, pickable=False, name="held",
                                          reset_camera=False, render=False)
            # It lies right on the part's surface: drawn a hair closer to the camera, it wins.
            actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2.0, -2.0)

        self.showing_results = True
        self._map_actor.SetVisibility(True)
        self.plotter.scalar_bars[USE_TITLE].SetVisibility(self.legend)
        self._part_actor.SetVisibility(False)
        self._picker.InitializePickList()
        self._picker.AddPickList(self._map_actor)
        self._pick_features = np.asarray(self._map.cell_data["feature"])
        self._set_marker(weakest, label, arrow)
        self._update_outline()
        self._shade_layer_lines()
        self.plotter.render()

    def hide_results(self) -> None:
        if not self.showing_results:
            return
        self.showing_results = False
        self._map_actor.SetVisibility(False)
        self.plotter.scalar_bars[USE_TITLE].SetVisibility(False)
        self._part_actor.SetVisibility(True)
        self._picker.InitializePickList()
        self._picker.AddPickList(self._part_actor)
        self._pick_features = self._feature_of_cell
        self.plotter.remove_actor("held", render=False)
        self._set_marker(None)
        self._update_outline()
        self._shade_layer_lines()
        self.plotter.render()

    # ------------------------------------------------------------ optimized shapes

    def show_design(self, surface: pv.PolyData, values: np.ndarray | None = None, weakest=None,
                    label: str = "", ghost: bool = True, sharp: bool = False) -> None:
        """Show a shape from the optimizer in place of the part: plain while it forms, or
        colored like the stress map by `values` (one per surface point), with the weakest
        spot marked. With `ghost`, the original part shows through faintly. With `sharp`,
        edges sharper than 30 degrees stay sharp (a finished shape keeps the part's edges)
        instead of being shaded round."""
        if self.part is None:
            return
        self.hide_results()
        self._clear_layer_lines()  # they're on the part, not on this shape
        self._ensure_map()  # its scalar bar is shared
        colored = values is not None
        if colored:
            surface.point_data["use"] = np.asarray(values, dtype=float)
            style = dict(scalars="use", cmap=USE_COLORS, clim=(0.0, 100.0), above_color=TOO_WEAK,
                         nan_color=NOT_CHECKED, ambient=0.5, diffuse=0.55, specular=0.0)
        else:
            style = dict(color=BASE / 255.0, ambient=0.28, diffuse=0.75, specular=0.15)
        actor = self.plotter.add_mesh(surface, smooth_shading=True, split_sharp_edges=sharp, show_scalar_bar=False,
                                      name="design", reset_camera=False, render=False, **style)
        self._design = actor.mapper.dataset if colored else None
        if self.plotter.renderer.actors.get("ghost") is None:
            self.plotter.add_mesh(self._part_surface(), color=GHOST_COLOR, opacity=0.13, smooth_shading=True,
                                  lighting=True, pickable=False, name="ghost", reset_camera=False, render=False)
        self.plotter.renderer.actors["ghost"].SetVisibility(ghost)
        self.plotter.scalar_bars[USE_TITLE].SetVisibility(colored and self.legend)
        self._part_actor.SetVisibility(False)
        self._set_actor_visible("edges", False)
        self._picker.InitializePickList()
        self._picker.AddPickList(actor)
        self._pick_features = None
        self.showing_design = True
        self._set_hover(-1)
        self._set_marker(weakest, label)
        self.plotter.render()

    def hide_design(self) -> None:
        if not self.showing_design:
            return
        self.showing_design = False
        self._design = None
        self.plotter.remove_actor("design", render=False)
        self._set_actor_visible("ghost", False)
        self.plotter.scalar_bars[USE_TITLE].SetVisibility(False)
        self._part_actor.SetVisibility(True)
        self._set_actor_visible("edges", True)
        self._picker.InitializePickList()
        self._picker.AddPickList(self._part_actor)
        self._pick_features = self._feature_of_cell
        self._set_marker(None)
        self.plotter.render()

    def _set_actor_visible(self, name: str, visible: bool) -> None:
        actor = self.plotter.renderer.actors.get(name)
        if actor is not None:
            actor.SetVisibility(visible)

    def _design_value_at(self, x: int, y: int) -> float:
        """Value on the optimized shape under a window pixel (NaN where it isn't checked), or
        -1 off the shape."""
        if self._design is None or not self._picker.Pick(x, y, 0, self.plotter.renderer):
            return -1.0
        cell = self._picker.GetCellId()
        if cell < 0:
            return -1.0
        corners = self._design.get_cell(cell).point_ids
        spot = np.asarray(self._picker.GetPickPosition())
        nearest = corners[int(np.argmin(np.linalg.norm(self._design.points[corners] - spot, axis=1)))]
        return float(self._design.point_data["use"][nearest])

    def _set_marker(self, point, label: str = "", arrow=None) -> None:
        self.plotter.remove_actor(["weakest-points", "weakest-labels", "weakest-dot", "stress-arrow"], render=False)
        if point is None:
            return
        point = np.asarray(point, dtype=float)
        at = point
        if arrow is not None and self.part is not None:
            size = float(np.linalg.norm(self.part.size))
            normal = self._map_normal(point)
            actor = self.plotter.add_mesh(stress_arrow(point, arrow[0], arrow[1], size, normal), color=INK,
                                          pickable=False, smooth_shading=True, name="stress-arrow",
                                          reset_camera=False, render=False)
            # Drawn over the part, so a hollow (an inside fillet) doesn't swallow it.
            actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(0.0, -66000.0)
            self.plotter.add_points(point[None], color=INK, point_size=11, render_points_as_spheres=True,
                                    pickable=False, name="weakest-dot", reset_camera=False, render=False)
            if normal is not None:
                at = point + normal * LABEL_LIFT * size  # off the surface, clear of the arrow
        self.plotter.add_point_labels(
            at[None], [label], name="weakest", font_size=13, bold=False,
            text_color=INK, point_color=INK, point_size=11, render_points_as_spheres=True,
            show_points=at is point, shape="rounded_rect", shape_color="white", shape_opacity=0.92, margin=5,
            always_visible=True, reset_camera=False, render=False,
        )

    def _map_normal(self, point) -> np.ndarray | None:
        """The stress map's outward normal at its corner nearest `point` (its triangles wind
        outward, like the part's surface)."""
        if self._map is None:
            return None
        points = np.asarray(self._map.points)
        nearest = int(np.argmin(np.linalg.norm(points - np.asarray(point, dtype=float), axis=1)))
        triangles = self._map_triangles[(self._map_triangles == nearest).any(axis=1)]
        if not len(triangles):
            return None
        a, b, c = (points[triangles[:, k]] for k in range(3))
        n = np.cross(b - a, c - a).sum(axis=0)
        length = np.linalg.norm(n)
        if length == 0:
            return None
        return n / length

    def _update_outline(self) -> None:
        """While the stress map is showing, selected faces get an outline instead of a color."""
        self.plotter.remove_actor(["outline-dark", "outline-light"], render=False)
        if not self.showing_results or not self.selected or self.part is None:
            return
        triangles = self.part.mesh.triangles[np.isin(self._feature_of_cell, self.selected)]
        edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
        edges, count = np.unique(edges, axis=0, return_counts=True)
        border = edges[count == 1]  # edges of only one selected triangle: the outline
        lines = pv.PolyData(self.part.mesh.points, lines=np.hstack([np.full((len(border), 1), 2), border]).ravel())
        for name, color, width in (("outline-dark", INK, 7), ("outline-light", "white", 3)):
            self.plotter.add_mesh(lines, color=color, line_width=width, lighting=False, pickable=False,
                                  name=name, reset_camera=False, render=False)

    def set_bed(self, up) -> None:
        """Show the print bed under the part when printed with `up` pointing up (None hides it).
        While the view turns to new axes, the bed turns with it (see _animate)."""
        self._bed_up = None if up is None or self.part is None else np.asarray(up, dtype=float) / np.linalg.norm(up)
        if self._bed_up is not None and self._animation is not None and self._animation[3] is not None:
            return  # the turn draws it, see _animate
        self._draw_bed(self._bed_up)
        self.plotter.render()

    def _draw_bed(self, up, axes=None) -> None:
        """The bed under the part for printing with `up` (a unit vector) pointing up, or none.
        Its edges run along the view's axes when those are the printer's (or along `axes`,
        while the view turns), as a real plate's do, so it doesn't twist as it turns."""
        self.plotter.remove_actor(["bed", "bed-edge"], render=False)
        if up is None or self.part is None:
            return
        size = float(np.linalg.norm(self.part.size))
        center = (self.part.bbox_min + self.part.bbox_max) / 2
        lowest = float((self.part.mesh.points @ up).min())
        center = center - (center @ up - lowest + 0.003 * size) * up
        turn = (self.axes if axes is None else axes) @ self._front.T  # the printer's front, not your own
        right = turn @ nav.RIGHT
        if not np.allclose(turn @ nav.TOP, up, atol=1e-6):  # not the printer's axes: any way round
            right = np.cross(up, np.eye(3)[int(np.argmin(np.abs(up)))])
            right /= np.linalg.norm(right)
        back = np.cross(up, right)
        half = 0.575 * size
        corners = center + half * np.array([-right - back, right - back, right + back, -right + back])
        plate = pv.PolyData(corners, faces=[4, 0, 1, 2, 3])  # facing up
        # Seen from below, the bed would be in front of the part and wash out its colors, so
        # only its top side is drawn.
        self.plotter.add_mesh(plate, color=BED_COLOR, opacity=0.3, lighting=False, pickable=False,
                              culling="back", name="bed", reset_camera=False, render=False)
        self.plotter.add_mesh(plate.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                                          manifold_edges=False, non_manifold_edges=False),
                              color=BED_COLOR, line_width=1.5, lighting=False, pickable=False,
                              name="bed-edge", reset_camera=False, render=False)

    def set_spots(self, spots: SolidSpots | None, areas: list[InfillArea] = ()) -> None:
        """Show solid spots and your own infill areas through the part, like an x-ray (None and
        none hide them). They're drawn on a layer of their own over everything else, with the
        same camera, so the part doesn't hide them; only their sides facing the camera, so
        they look even."""
        key = (spots, tuple((id(a.points), a.walls, a.density) for a in areas))
        if self._spots is not None and key[0] == self._spots[0] and key[1] == self._spots[1]:
            return
        self._spots = key
        renderer = self._spots_renderer
        if renderer is None:
            if spots is None and not areas:
                return
            renderer = self._spots_renderer = vtkRenderer()
            renderer.SetLayer(SPOTS_LAYER)  # over the rest, which it keeps (only its own depth starts over)
            renderer.SetInteractive(False)  # the mouse works the main view
            self.plotter.render_window.AddRenderer(renderer)
        renderer.SetActiveCamera(self.plotter.renderer.GetActiveCamera())
        renderer.RemoveAllViewProps()
        shown = [(a, AREA_COLOR, AREA_OPACITY) for a in areas]
        if spots is not None:
            shown += [(spots.at(level), SPOTS_COLOR, SPOTS_OPACITY if level >= 1.0 else LESS_DENSE_OPACITY)
                      for level in spots.levels]
        for item, color, opacity in shown:
            faces = np.hstack([np.full((len(item.triangles), 1), 3), item.triangles]).ravel()
            mesh = pv.PolyData(np.asarray(item.points, dtype=float), faces).compute_normals(
                cell_normals=False, split_vertices=False, auto_orient_normals=False)
            actor = pv.Actor(mapper=pv.DataSetMapper(mesh))
            actor.mapper.scalar_visibility = False
            actor.prop.color = color
            actor.prop.opacity = opacity
            actor.prop.backface_culling = True
            actor.SetPickable(False)
            renderer.AddActor(actor)
        self.plotter.render()

    def set_layer_lines(self, up) -> None:
        """Lines around the part where its layers meet when printed with `up` pointing up,
        every few layers (see overlays.layer_spacing), with a note saying how far apart they
        are. None hides them."""
        key = None
        if up is not None and self.part is not None:
            up = np.asarray(up, dtype=float)
            key = tuple(np.round(up / np.linalg.norm(up), 9))
        if key == self._layers_up:
            return
        self._clear_layer_lines()
        self._layers_up = key
        lines = None
        if key is not None:
            spacing = layer_spacing(self.part)
            lines = layer_lines(self.part, key, spacing)
        if lines is not None:
            triangles = np.repeat(np.asarray(lines.cell_data["triangle"]), 2)  # each piece has its own two points
            lines.point_data["shade"] = np.zeros((lines.n_points, 3), dtype=np.uint8)
            actor = self.plotter.add_mesh(lines, scalars="shade", rgb=True, line_width=LAYER_LINE_WIDTH,
                                          opacity=LINE_OPACITY, lighting=False, pickable=False, name="layers",
                                          reset_camera=False, render=False)
            # They lie right on the surface: drawn a hair closer to the camera, they show over
            # it and over the held areas.
            actor.mapper.SetRelativeCoincidentTopologyLineOffsetParameters(-2.0, -2.0)
            self._layers, self._layer_triangles = actor.mapper.dataset, triangles
            note = self.plotter.add_text(layer_note(spacing), position=(0.988, 0.018), viewport=True,
                                         font_size=6.5, color=INK_SECONDARY, name="layer-note", render=False)
            note.GetTextProperty().SetJustificationToRight()  # in the bottom right corner, 13 px
            self._shade_layer_lines()
        self.plotter.render()

    def _clear_layer_lines(self) -> None:
        self.plotter.remove_actor(["layers", "layer-note"], render=False)
        self._layers = self._layers_up = self._layer_triangles = None

    def _shade_layer_lines(self) -> None:
        """Color the layer lines after the surface under them (see line_shades)."""
        if self._layers is None:
            return
        if self.showing_results:
            if self._map_tree is None:
                self._map_tree = cKDTree(np.asarray(self._map.points))
            _, nearest = self._map_tree.query(np.asarray(self._layers.points))
            held = None if self._held is None else self._held[nearest]
            under = map_colors(np.asarray(self._map.point_data["use"])[nearest], held)
        else:
            under = np.asarray(self._surface.cell_data["colors"])[self._layer_triangles]
        self._layers.point_data["shade"][:] = line_shades(under)
        self._layers.GetPointData().GetArray("shade").Modified()

    def set_feature_colors(self, colors: np.ndarray | None) -> None:
        """Base color for every feature (an N x 3 array of 0-255), or None for plain gray."""
        self._feature_colors = None if colors is None else np.asarray(colors, dtype=np.uint8)
        self._recolor()

    def set_symbols(self, items: list[tuple[pv.PolyData, str]]) -> None:
        """Replace the arrows and other symbols drawn over the part."""
        for name in self._symbol_names:
            self.plotter.remove_actor(name, render=False)
        self._symbol_names = []
        for i, (mesh, color) in enumerate(items):
            name = f"symbol{i}"
            self.plotter.add_mesh(mesh, color=color, pickable=False, smooth_shading=True,
                                  name=name, render=False)
            self._symbol_names.append(name)
        self.plotter.render()

    def set_axes(self, axes, animate: bool = True) -> None:
        """Which way is up, front and right in the view (see navigation.frame): the model's up
        axis ("+Z" or "+Y"), or a turn, like the part's on the printer (output.plate_turn).
        Orbiting, the ViewCube and the View menu go by them. The camera is carried over to
        them, so what was level on the screen stays level and the part seems to turn instead:
        it tips onto the plate, which stays put while it turns (see _animate). Your own front
        (set_front_here) stays on top of them."""
        self.base_axes = nav.frame(axes)
        turn = self.base_axes @ self._front
        if np.allclose(turn, self.axes, atol=1e-9):
            return
        start, self.axes = self.axes, turn
        self.cube.set_axes(turn)
        if self.part is None:
            self.plotter.render()
            return
        going = self._animation[1] if self._animation is not None else self._camera()  # where it was heading
        target = nav.carried(going, start, turn, self._center())
        if animate:
            self._animate_to(target, axes=(start, turn))
        else:
            self._stop_animation()
            self._apply_camera(target)

    # ------------------------------------------------------------ selection

    def set_selection(self, features: list[int]) -> None:
        self.selected = list(features)
        self._update_outline()
        self._recolor()
        self.selectionChanged.emit(list(self.selected))

    def click_feature(self, feature: int, add: bool = False) -> None:
        """What a click does: select only this feature, or with `add` (Ctrl) toggle it."""
        if feature < 0:
            if not add:
                self.set_selection([])
            return
        if add:
            if feature in self.selected:
                self.set_selection([f for f in self.selected if f != feature])
            else:
                self.set_selection(self.selected + [feature])
        else:
            self.set_selection([] if self.selected == [feature] else [feature])

    def feature_at(self, x: int, y: int) -> int:
        """Feature under the given window pixel, or -1."""
        if self._surface is None or self._pick_features is None or not self._picker.Pick(x, y, 0, self.plotter.renderer):
            return -1
        cell = self._picker.GetCellId()
        return int(self._pick_features[cell]) if cell >= 0 else -1

    def _value_at_pick(self) -> float:
        """Stress map value at the spot the last pick hit (its nearest corner)."""
        corners = self._map_triangles[self._picker.GetCellId()]
        spot = np.asarray(self._picker.GetPickPosition())
        nearest = corners[np.argmin(np.linalg.norm(self._map.points[corners] - spot, axis=1))]
        if self._held is not None and self._held[nearest]:
            return float("nan")
        return float(self._map.point_data["use"][nearest])

    def _set_hover(self, feature: int) -> None:
        if feature != self.hover:
            self.hover = feature
            self._recolor()
            self.hoverChanged.emit(feature)

    def _recolor(self) -> None:
        if self._surface is None:
            return
        feat = self._feature_of_cell
        if self._feature_colors is not None and len(self._feature_colors) > feat.max(initial=0):
            colors = self._feature_colors[feat]
        else:
            colors = np.tile(BASE, (len(feat), 1))
        if self.selected:
            colors[np.isin(feat, self.selected)] = SELECTED
        if self.hover >= 0:
            colors[feat == self.hover] = SELECTED_HOVER if self.hover in self.selected else HOVER
        self._surface.cell_data["colors"][:] = colors
        self._surface.GetCellData().GetArray("colors").Modified()
        if not self.showing_results:
            self._shade_layer_lines()
        self.plotter.render()

    # ------------------------------------------------------------ mouse

    def _on_left_press(self, obj, _event):
        self._buttons_down += 1
        pos = obj.GetEventPosition()
        if self.cube.contains(*pos):
            self._cube_press, self._cube_last, self._cube_dragged = (pos, self.cube.hit(*pos)), pos, False
            return
        self._press_pos = pos

    def _on_left_release(self, obj, _event):
        self._buttons_down = max(0, self._buttons_down - 1)
        if self._cube_press is not None:
            hit = self._cube_press[1]
            self._cube_press = None
            if not self._cube_dragged and hit is not None and hit == self.cube.hit(*obj.GetEventPosition()):
                self.cube_clicked(hit)
            return
        if self._press_pos is None:
            return
        (x0, y0), (x, y) = self._press_pos, obj.GetEventPosition()
        self._press_pos = None
        if abs(x - x0) > CLICK_SLOP or abs(y - y0) > CLICK_SLOP or self.showing_design:
            return  # a drag, not a click; or an optimized shape, which has no faces to pick
        self.click_feature(self.feature_at(x, y), add=bool(obj.GetControlKey()))

    def _on_middle_press(self, obj, _event):
        self._buttons_down += 1
        self._stop_animation()
        if obj.GetRepeatCount():  # a double click fits the part, as in Fusion
            self._drag = None
            self.fit()
            return
        self._drag = {"mode": None, "last": obj.GetEventPosition()}
        self._hover_pos = None
        self._hover_timer.stop()
        self.cube.set_hover(None)
        self._set_hover(-1)  # nothing lights up while the view moves
        self._drag_mode(obj)

    def _on_middle_release(self, _obj, _event):
        self._buttons_down = max(0, self._buttons_down - 1)
        if self._drag is not None:
            self._drag = None
            self.plotter.remove_actor("pivot", render=False)
            self.plotter.render()

    def _on_right_press(self, _obj, _event):
        self._buttons_down += 1

    def _on_right_release(self, obj, _event):
        self._buttons_down = max(0, self._buttons_down - 1)
        if self.cube.contains(*obj.GetEventPosition()):
            self._cube_menu()

    def _drag_mode(self, obj) -> None:
        """What a middle-drag does, as in Fusion: pan; with Shift orbit; with Ctrl+Shift zoom.
        Pressing or letting go of a key mid-drag switches, from where the mouse is then."""
        shift, ctrl = bool(obj.GetShiftKey()), bool(obj.GetControlKey())
        mode = "zoom" if shift and ctrl else "orbit" if shift else "pan"
        drag = self._drag
        if mode == drag["mode"]:
            return
        drag["mode"] = mode
        point = self._point_under(*drag["last"])
        if mode == "orbit":
            drag["pivot"] = point if point is not None else self._center()
            self.plotter.add_mesh(pv.PolyData(drag["pivot"][None, :]), color=PIVOT_COLOR, point_size=9,
                                  render_points_as_spheres=True, lighting=False, pickable=False, name="pivot",
                                  reset_camera=False, render=False)
        else:
            self.plotter.remove_actor("pivot", render=False)
            drag["anchor"] = point if point is not None else self._camera().focal
            drag["depth"] = self._display_depth(drag["anchor"])
        self.plotter.render()

    def _on_wheel(self, obj, event):
        """Zoom toward the point under the cursor, one step a notch."""
        self._stop_animation()
        x, y = obj.GetEventPosition()
        cam = self._camera()
        anchor = self._point_under(x, y)
        if anchor is None:
            anchor = self._world_at(x, y, self._display_depth(cam.focal))
        factor = nav.ZOOM_STEP if event == "MouseWheelForwardEvent" else 1.0 / nav.ZOOM_STEP
        self._apply_camera(self._zoomed(cam, anchor, factor))

    def _zoomed(self, cam: nav.Camera, anchor, factor: float) -> nav.Camera:
        farthest = None
        if self.part is not None:
            farthest = FARTHEST * float(np.linalg.norm(self.part.bbox_max - self.part.bbox_min))
        return nav.zoom(cam, anchor, factor, parallel=self._orthographic(), farthest=farthest)

    def _on_move(self, obj, _event):
        x, y = obj.GetEventPosition()
        ratio = self.plotter.devicePixelRatioF()
        if self._cube_press is not None:  # dragging the ViewCube orbits around the part's middle
            x0, y0 = self._cube_press[0]
            if not self._cube_dragged and (abs(x - x0) > CLICK_SLOP or abs(y - y0) > CLICK_SLOP):
                self._cube_dragged = True
                self._stop_animation()
                self.cube.set_hover(None)
            if self._cube_dragged:
                lx, ly = self._cube_last
                level = self._cube_press[1] is not None and self._cube_press[1].kind == "compass"
                self._apply_camera(nav.orbit(self._camera(), self._center(), self.axes,  # the compass: around up only
                                             (x - lx) / ratio, 0.0 if level else (y - ly) / ratio))
            self._cube_last = (x, y)
            return
        if self._drag is not None:
            self._drag_mode(obj)
            drag = self._drag
            lx, ly = drag["last"]
            drag["last"] = (x, y)
            cam = self._camera()
            if drag["mode"] == "orbit":
                cam = nav.orbit(cam, drag["pivot"], self.axes, (x - lx) / ratio, (y - ly) / ratio)
            elif drag["mode"] == "zoom":
                cam = self._zoomed(cam, drag["anchor"], 2.0 ** (-(y - ly) / ratio / nav.ZOOM_DRAG_PX))
            else:  # pan: the point grabbed stays under the mouse
                depth = drag["depth"]
                cam = cam.moved(self._world_at(lx, ly, depth) - self._world_at(x, y, depth))
            self._apply_camera(cam)
            return
        if self._buttons_down:
            return  # a left drag does nothing: a click selects
        if self.cube.contains(x, y):  # the ViewCube lights up what a click would do
            self._hover_pos = None
            hit = self.cube.hit(x, y)
            changed = self.cube.set_hover(hit)
            self.plotter.setCursor(Qt.CursorShape.PointingHandCursor if hit else Qt.CursorShape.ArrowCursor)
            if self.hover >= 0:
                self._set_hover(-1)  # renders
            elif changed:
                self.plotter.render()
            return
        if self.cube.hover is not None:
            self.cube.set_hover(None)
            self.plotter.setCursor(Qt.CursorShape.ArrowCursor)
            self.plotter.render()
        if self._surface is None:
            return
        self._hover_pos = (x, y)
        if not self._hover_timer.isActive():
            self._hover_timer.start()

    def _update_hover(self):
        if self._hover_pos is None:
            return
        if self.showing_design:
            if self._design is not None:
                self.designHovered.emit(self._design_value_at(*self._hover_pos))
            return
        feature = self.feature_at(*self._hover_pos)
        self._set_hover(feature)
        if feature >= 0 and self.showing_results:
            self.valueHovered.emit(self._value_at_pick())

    def _on_leave(self, _obj, _event):
        self._hover_pos = None
        if self.cube.set_hover(None):
            self.plotter.setCursor(Qt.CursorShape.ArrowCursor)
            self.plotter.render()
        self._set_hover(-1)
        if self._design is not None:
            self.designHovered.emit(-1.0)

    def _disable_vtk_keys(self):
        """VTK's built-in letter keys (q quits, 3 toggles stereo, w wireframe...) would surprise people."""
        try:
            self.plotter.iren.clear_key_event_callbacks()
        except AttributeError:
            pass
        self.plotter.iren.interactor.RemoveObservers("CharEvent")

    # ------------------------------------------------------------ the ViewCube

    def cube_clicked(self, hit: Hit) -> None:
        """Do what a click on the ViewCube does: turn to look from a face, edge or corner, go
        home, step to the next face over, or turn the view a quarter on the screen."""
        cam = self._camera()
        if hit.kind == "home":
            self.view_iso()
        elif hit.kind == "region":
            self._turn_to(*nav.region_view(hit.region, self.axes))
        elif hit.kind == "step":
            self._turn_to(*nav.step(cam, hit.name))
        elif hit.kind == "roll":
            _back, up = nav.roll(cam, hit.name == "clockwise")
            self._animate_to(nav.Camera(cam.position, cam.focal, up, cam.parallel_scale))
        elif hit.kind == "compass" and hit.name:
            direction = self.axes @ np.asarray(COMPASS_SIDES[hit.name], dtype=float)
            self._turn_to(direction, nav.view_up(direction, self.axes))

    def _cube_menu(self) -> None:
        """The ViewCube's right-click menu, as in Fusion: home, fit, your own home and front,
        and how it's drawn."""
        menu = QMenu(self)
        menu.addAction("Home", self.view_iso)
        menu.addAction("Fit all", self.fit)
        menu.addSeparator()
        menu.addAction("Set current view as Home", self.set_home_here)
        menu.addAction("Reset Home", self.reset_home).setEnabled(self._home is not None)
        menu.addAction("Set current view as Front", self.set_front_here).setEnabled(self.can_set_front())
        menu.addAction("Reset Front", self.reset_front).setEnabled(not np.allclose(self._front, np.eye(3)))
        menu.addSeparator()
        group = QActionGroup(menu)
        for text, orthographic in (("Perspective", False), ("Orthographic", True)):
            action = menu.addAction(text, lambda on=orthographic: self.set_orthographic(on))
            action.setCheckable(True)
            action.setChecked(self._orthographic() == orthographic)
            group.addAction(action)
        menu.exec(QCursor.pos())

    # ------------------------------------------------------------ camera

    def camera(self) -> nav.Camera:
        """Where the camera is and which way it looks."""
        return self._camera()

    def set_camera(self, cam: nav.Camera) -> None:
        """Put the camera there at once (stopping any turn under way)."""
        self._stop_animation()
        self._apply_camera(cam)

    def center(self) -> np.ndarray:
        """The middle of the part, which orbiting and the ViewCube turn around."""
        return self._center()

    def _camera(self) -> nav.Camera:
        c = self.plotter.renderer.GetActiveCamera()
        return nav.camera(c.GetPosition(), c.GetFocalPoint(), c.GetViewUp(), c.GetParallelScale())

    def _apply_camera(self, cam: nav.Camera, render: bool = True) -> None:
        c = self.plotter.renderer.GetActiveCamera()
        c.SetFocalPoint(*cam.focal)
        c.SetPosition(*cam.position)
        c.SetViewUp(*cam.up)
        c.SetParallelScale(cam.parallel_scale)
        c.OrthogonalizeViewUp()
        self.plotter.renderer.ResetCameraClippingRange()
        if render:
            self.plotter.render()
        self.cameraMoved.emit()

    def _orthographic(self) -> bool:
        return bool(self.plotter.renderer.GetActiveCamera().GetParallelProjection())

    def set_orthographic(self, on: bool) -> None:
        """Draw in perspective (as Fusion does by default) or orthographic, keeping the part
        about the same size on screen."""
        c = self.plotter.renderer.GetActiveCamera()
        if self._orthographic() == on:
            return
        self._stop_animation()
        cam = self._camera()
        half = math.tan(math.radians(c.GetViewAngle() / 2.0))
        if on:
            c.SetParallelScale(cam.distance * half)
        else:
            c.SetPosition(*(cam.focal - cam.direction * (c.GetParallelScale() / half)))
        c.SetParallelProjection(on)
        self.plotter.renderer.ResetCameraClippingRange()
        self.plotter.render()

    def _center(self) -> np.ndarray:
        if self.part is not None:
            return (np.asarray(self.part.bbox_min, dtype=float) + np.asarray(self.part.bbox_max, dtype=float)) / 2
        return self._camera().focal

    def _point_under(self, x: float, y: float) -> np.ndarray | None:
        """The point on whatever's shown (the part, the results, an optimized shape) under the
        window's pixel (x, y), or None over empty space."""
        picker = self._point_picker
        if picker.Pick(x, y, 0.0, self.plotter.renderer) and picker.GetCellId() >= 0:
            return np.array(picker.GetPickPosition())
        return None

    def _display_depth(self, point) -> float:
        renderer = self.plotter.renderer
        renderer.SetWorldPoint(*point, 1.0)
        renderer.WorldToDisplay()
        return renderer.GetDisplayPoint()[2]

    def _world_at(self, x: float, y: float, depth: float) -> np.ndarray:
        renderer = self.plotter.renderer
        renderer.SetDisplayPoint(x, y, depth)
        renderer.DisplayToWorld()
        w = renderer.GetWorldPoint()
        return np.array(w[:3]) / w[3]

    def _fitted(self, direction, up) -> nav.Camera:
        """The camera looking from `direction` (from the part toward the camera) with `up` up,
        fitting everything shown in the window. The camera itself doesn't move."""
        c = self.plotter.renderer.GetActiveCamera()
        saved = self._camera()
        focus = self._center()
        c.SetFocalPoint(*focus)
        c.SetPosition(*(focus + np.asarray(direction, dtype=float)))
        c.SetViewUp(*up)
        self.plotter.renderer.ResetCamera()
        fitted = self._camera()
        self._apply_camera(saved, render=False)
        return fitted

    def _turn_to(self, direction, up) -> None:
        self._animate_to(self._fitted(direction, up))

    def _animate_to(self, target: nav.Camera, axes=None) -> None:
        """Turn to `target` smoothly, as the ViewCube does in Fusion. `axes` (from, to) when
        it's a turn to new axes (see set_axes): the bed turns along, so it stays put."""
        self._stop_animation()
        if not self.isVisible():
            self._apply_camera(target, render=False)
            if axes is not None:
                self._draw_bed(self._bed_up)
            self.plotter.render()
            return
        self._animation = (self._camera(), target, time.monotonic(), axes)
        self._animation_timer.start()

    def _animate(self) -> None:
        if self._animation is None:
            self._animation_timer.stop()
            return
        start, target, began, axes = self._animation
        t = (time.monotonic() - began) * 1000.0 / ANIMATION_MS
        if t >= 1.0:
            self._stop_animation()  # ends where it was going
            if axes is None:
                self._apply_camera(target)
            return
        share = nav.ease(t)
        if axes is not None and self._bed_up is not None:
            # The bed turns as the camera does (blend and blend_axes turn alike), so it stays
            # put on the screen while the part tips onto it.
            between = nav.blend_axes(*axes, share)
            self._draw_bed(between @ nav.TOP, between)
        self._apply_camera(nav.blend(start, target, share))

    def _stop_animation(self) -> None:
        """Stop turning. A turn to new axes is finished at once instead: the view has to end
        up level with them (and the bed under the part)."""
        animation, self._animation = self._animation, None
        self._animation_timer.stop()
        if animation is not None and animation[3] is not None:
            self._apply_camera(animation[1], render=False)
            self._draw_bed(self._bed_up)
            self.plotter.render()

    def fit(self):
        """Fit everything shown in the window, looking from the same side."""
        cam = self._camera()
        self._animate_to(self._fitted(-cam.direction, cam.up))

    def _set_view(self, name: str, animate: bool = True):
        if name == "iso" and self._home is not None:  # your own home
            target = self._fitted(self.axes @ self._home[0], self.axes @ self._home[1])
        else:
            target = self._fitted(*nav.standard_view(name, self.axes))
        if animate:
            self._animate_to(target)
        else:
            self._stop_animation()
            self._apply_camera(target)

    def view_iso(self):
        self._set_view("iso")

    # ------------------------------------------------------------ your own home and front

    def set_home_here(self) -> None:
        """Home (the house, the menu's Home) looks from where the view looks now, fitted, as in
        Fusion. It's kept against the view's axes, so on the plate it's the same view of the
        plate, and it lasts until another part is shown."""
        cam = self._camera()
        self._home = (self.axes.T @ -cam.direction, self.axes.T @ cam.up)

    def reset_home(self) -> None:
        """Home is the isometric view again."""
        self._home = None

    def can_set_front(self) -> bool:
        """Whether the view looks from the side enough to be the front: not straight down or up."""
        d = -self._camera().direction
        return abs(float(d @ (self.base_axes @ nav.TOP))) < 0.98

    def set_front_here(self) -> None:
        """The side the view looks from now becomes the front, as in Fusion: the ViewCube's
        FRONT turns to it (around the up axis, so TOP stays the top), and its views, the
        compass and orbiting go by that. The view itself doesn't move. It lasts until another
        part is shown."""
        if not self.can_set_front():
            return
        local = self.base_axes.T @ -self._camera().direction
        angle = math.atan2(local[0], -local[1])  # turns FRONT (0, -1, 0) to the view's side
        c, s = math.cos(angle), math.sin(angle)
        self._use_front(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]))

    def reset_front(self) -> None:
        """The model's own front again."""
        self._use_front(np.eye(3))

    def _use_front(self, front: np.ndarray) -> None:
        self._stop_animation()
        if self._home is not None:  # home stays the same view of the part
            world = (self.axes @ self._home[0], self.axes @ self._home[1])
        self._front = front
        self.axes = self.base_axes @ front
        if self._home is not None:
            self._home = (self.axes.T @ world[0], self.axes.T @ world[1])
        self.cube.set_axes(self.axes)
        if self._bed_up is not None:
            self._draw_bed(self._bed_up)
        self.plotter.render()

    def home(self) -> None:
        """Go straight to the iso view, without turning, as when a part is shown."""
        self._set_view("iso", animate=False)

    def look_like(self, cam: nav.Camera) -> None:
        """Look from where `cam` looks, fitting everything shown in this view, at once."""
        self._stop_animation()
        self._apply_camera(self._fitted(-cam.direction, cam.up))

    def view_top(self):
        self._set_view("top")

    def view_front(self):
        self._set_view("front")

    def view_right(self):
        self._set_view("right")

    def close(self):
        self.plotter.close()
        return super().close()
