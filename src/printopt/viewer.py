"""The 3D view: shows the part, highlights the feature under the mouse and selects on click.
It also draws the stress results as a color map, with the print bed under the part and lines
where the layers meet."""

from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyside6")  # make pyvistaqt use the same Qt as the app

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from pyvistaqt import QtInteractor
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget
from scipy.spatial import cKDTree
from vtkmodules.vtkRenderingCore import vtkCellPicker, vtkMapper, vtkRenderer

from .geometry import Part
from .infill import SolidSpots
from .overlays import layer_lines, layer_note, layer_spacing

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
# amber, which stands out from the blues of the stress map and the gray part.
SPOTS_COLOR = "#f0a020"
SPOTS_OPACITY = 0.5
# Layer lines are see-through, black over light colors and white over dark ones (by luminance,
# 0-1), so they darken or lighten whatever is under them, in light or shadow.
LIGHT_SURFACE = 0.3
LINE_OPACITY = 0.45
LAYER_LINE_WIDTH = 1.0

# Camera directions (from the part toward the camera) and the screen's up, for each model up axis.
# Front is -Y with Z up and +Z with Y up, as in Fusion.
VIEWS = {
    "+Z": {"iso": ((1, -1, 1), (0, 0, 1)), "top": ((0, 0, 1), (0, 1, 0)),
           "front": ((0, -1, 0), (0, 0, 1)), "right": ((1, 0, 0), (0, 0, 1))},
    "+Y": {"iso": ((1, 1, 1), (0, 1, 0)), "top": ((0, 1, 0), (0, 0, -1)),
           "front": ((0, 0, 1), (0, 1, 0)), "right": ((1, 0, 0), (0, 1, 0))},
}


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

    def __init__(self, parent=None):
        super().__init__(parent)
        self.plotter = QtInteractor(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plotter)

        self.plotter.set_background("#f5f6f8", top="#d9dee7")
        self.plotter.add_axes()
        vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()  # draw edges on top of faces

        self.part: Part | None = None
        self.selected: list[int] = []
        self.hover = -1
        self.up_axis = "+Z"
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
        self._spots: SolidSpots | None = None

        self._picker = vtkCellPicker()
        self._picker.SetTolerance(0.0005)
        self._picker.PickFromListOn()

        self._press_pos = None
        self._buttons_down = 0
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
            ("MiddleButtonPressEvent", self._on_other_press),
            ("MiddleButtonReleaseEvent", self._on_other_release),
            ("RightButtonPressEvent", self._on_other_press),
            ("RightButtonReleaseEvent", self._on_other_release),
            ("MouseMoveEvent", self._on_move),
            ("LeaveEvent", self._on_leave),
        ):
            # Observers on the interactor (not the camera style) run before the style,
            # so rotating, panning and zooming keep working.
            iren.AddObserver(event, handler, 10.0)

    # ------------------------------------------------------------ showing a part

    def show_part(self, part: Part) -> None:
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
        self.view_iso()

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
                     held_areas: pv.PolyData | None = None, held: np.ndarray | None = None) -> None:
        """Color the part by `values` (percent of the allowed strength used, one per
        results_points()) and mark the weakest spot. `held_areas` are drawn in gray on top,
        exactly; `held` says which of results_points() they cover, for the hover readout."""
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
        self.plotter.scalar_bars[USE_TITLE].SetVisibility(True)
        self._part_actor.SetVisibility(False)
        self._picker.InitializePickList()
        self._picker.AddPickList(self._map_actor)
        self._pick_features = np.asarray(self._map.cell_data["feature"])
        self._set_marker(weakest, label)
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
        self.plotter.scalar_bars[USE_TITLE].SetVisibility(colored)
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

    def _set_marker(self, point, label: str = "") -> None:
        self.plotter.remove_actor(["weakest-points", "weakest-labels"], render=False)
        if point is None:
            return
        self.plotter.add_point_labels(
            np.asarray(point, dtype=float)[None], [label], name="weakest", font_size=13, bold=False,
            text_color=INK, point_color=INK, point_size=11, render_points_as_spheres=True,
            shape="rounded_rect", shape_color="white", shape_opacity=0.92, margin=5,
            always_visible=True, reset_camera=False, render=False,
        )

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
        """Show the print bed under the part when printed with `up` pointing up (None hides it)."""
        self.plotter.remove_actor(["bed", "bed-edge"], render=False)
        if up is not None and self.part is not None:
            up = np.asarray(up, dtype=float) / np.linalg.norm(up)
            size = float(np.linalg.norm(self.part.size))
            center = (self.part.bbox_min + self.part.bbox_max) / 2
            lowest = float((self.part.mesh.points @ up).min())
            center = center - (center @ up - lowest + 0.003 * size) * up
            plate = pv.Plane(center=center, direction=up, i_size=1.15 * size, j_size=1.15 * size)
            # Seen from below, the bed would be in front of the part and wash out its colors,
            # so only its top side is drawn.
            self.plotter.add_mesh(plate, color=BED_COLOR, opacity=0.3, lighting=False, pickable=False,
                                  culling="back", name="bed", reset_camera=False, render=False)
            self.plotter.add_mesh(plate.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                                              manifold_edges=False, non_manifold_edges=False),
                                  color=BED_COLOR, line_width=1.5, lighting=False, pickable=False,
                                  name="bed-edge", reset_camera=False, render=False)
        self.plotter.render()

    def set_spots(self, spots: SolidSpots | None) -> None:
        """Show solid spots through the part, like an x-ray (None hides them). They're drawn
        on a layer of their own over everything else, with the same camera, so the part
        doesn't hide them; only their sides facing the camera, so they look even."""
        if spots == self._spots:
            return
        self._spots = spots
        renderer = self._spots_renderer
        if renderer is None:
            if spots is None:
                return
            window = self.plotter.render_window
            layer = window.GetNumberOfLayers()
            window.SetNumberOfLayers(layer + 1)
            renderer = self._spots_renderer = vtkRenderer()
            renderer.SetLayer(layer)  # over the rest, which it keeps (only its own depth starts over)
            renderer.SetInteractive(False)  # the mouse works the main view
            window.AddRenderer(renderer)
        renderer.SetActiveCamera(self.plotter.renderer.GetActiveCamera())
        renderer.RemoveAllViewProps()
        if spots is not None:
            faces = np.hstack([np.full((len(spots.triangles), 1), 3), spots.triangles]).ravel()
            mesh = pv.PolyData(np.asarray(spots.points, dtype=float), faces).compute_normals(
                cell_normals=False, split_vertices=False, auto_orient_normals=False)
            actor = pv.Actor(mapper=pv.DataSetMapper(mesh))
            actor.mapper.scalar_visibility = False
            actor.prop.color = SPOTS_COLOR
            actor.prop.opacity = SPOTS_OPACITY
            actor.prop.backface_culling = True
            actor.SetPickable(False)
            renderer.AddActor(actor)
        self.plotter.render()

    @property
    def showing_spots(self) -> bool:
        return self._spots is not None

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

    def set_up_axis(self, up_axis: str) -> None:
        if up_axis != self.up_axis:
            self.up_axis = up_axis
            if self.part is not None:
                self.view_iso()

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
        self._press_pos = obj.GetEventPosition()

    def _on_left_release(self, obj, _event):
        self._buttons_down = max(0, self._buttons_down - 1)
        if self._press_pos is None:
            return
        (x0, y0), (x, y) = self._press_pos, obj.GetEventPosition()
        self._press_pos = None
        if abs(x - x0) > CLICK_SLOP or abs(y - y0) > CLICK_SLOP or self.showing_design:
            return  # a drag to rotate, not a click; or an optimized shape, which has no faces to pick
        self.click_feature(self.feature_at(x, y), add=bool(obj.GetControlKey()))

    def _on_other_press(self, _obj, _event):
        self._buttons_down += 1

    def _on_other_release(self, _obj, _event):
        self._buttons_down = max(0, self._buttons_down - 1)

    def _on_move(self, obj, _event):
        if self._buttons_down or self._surface is None:
            return
        self._hover_pos = obj.GetEventPosition()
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

    # ------------------------------------------------------------ camera

    def fit(self):
        self.plotter.reset_camera()
        self.plotter.render()

    def _set_view(self, name: str):
        direction, up = VIEWS[self.up_axis][name]
        if self.part is not None:
            focus = (self.part.bbox_min + self.part.bbox_max) / 2
        else:
            focus = np.zeros(3)
        self.plotter.camera_position = [tuple(focus + np.asarray(direction, dtype=float)), tuple(focus), up]
        self.fit()

    def view_iso(self):
        self._set_view("iso")

    def view_top(self):
        self._set_view("top")

    def view_front(self):
        self._set_view("front")

    def view_right(self):
        self._set_view("right")

    def close(self):
        self.plotter.close()
        return super().close()
