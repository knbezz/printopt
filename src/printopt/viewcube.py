"""The ViewCube in the top-right corner of the 3D view, as in Fusion: a cube labeled TOP,
FRONT, RIGHT and so on that turns with the view. Clicking one of its 26 spots (a face, an
edge or a corner) turns the view to look from there; dragging it orbits; the house above it
goes home (the isometric view). Looking straight at a face, triangles around it step to the
next face over and two curved arrows turn the view a quarter on the screen. A compass ring
lies around its foot: dragging it turns the view around the up axis, and clicking N, E, S or
W looks from that side (N is the back).

This file draws it and says what's under the mouse (`hit`); the view (viewer.py) does the
moving, with navigation.py. It's drawn by a renderer of its own, in a square of the window,
on a layer over everything else, with a camera that looks the same way as the view's.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import (
    vtkActor2D,
    vtkCellPicker,
    vtkCoordinate,
    vtkPolyDataMapper2D,
    vtkRenderer,
)

from . import navigation as nav

SIZE = 132          # the square it's drawn in, pixels at the screen's own scale
MARGIN = 6          # from the window's top and right edges
SCALE = 2.4         # half the square's height, in cube halves: room around it for the arrows
BAND = 0.32         # how far in from a face's edge the edge and corner spots reach (of a half)

FACE = "#eef0f3"
FACE_HOVER = "#93bff0"
LABEL = "#3b4250"
OUTLINE = "#8a8f98"
CONTROL = "#9aa0a8"
CONTROL_HOVER = "#2f7de1"

LABEL_HEIGHT = 0.42  # of a half, for the tallest label; all use the same size
LABEL_WIDTH = 1.42   # for the widest (BOTTOM)


@dataclass(frozen=True)
class Hit:
    """What's under the mouse on the ViewCube: a spot of the cube (`region`, a canonical
    direction like (1, -1, 1) for the front-right-top corner), "home", an arrow ("up",
    "down", "left", "right"), a curved arrow ("clockwise", "counterclockwise"), or the
    compass ring (`name` "N", "E", "S" or "W" on a letter, "" elsewhere on it)."""
    kind: str                                 # "region", "home", "step", "roll" or "compass"
    region: tuple[int, int, int] | None = None
    name: str = ""


def cube_mesh() -> pv.PolyData:
    """The cube, 2 wide around the origin in canonical directions, each face cut into a 3 x 3
    grid: the middle is the face's spot, the strips along its edges belong to the edges' spots
    and the squares at its corners to the corners'. Cell data "region" is the index into
    navigation.regions() of each square's spot."""
    spots = {v: i for i, v in enumerate(nav.regions())}
    cuts = [-1.0, -1.0 + BAND, 1.0 - BAND, 1.0]
    points, cells, region = [], [], []
    for axis in range(3):
        a, b = [i for i in range(3) if i != axis]
        for side in (-1.0, 1.0):
            for i in range(3):
                for j in range(3):
                    spot = [0, 0, 0]
                    spot[axis] = int(side)
                    spot[a] = (-1, 0, 1)[i]
                    spot[b] = (-1, 0, 1)[j]
                    corners = []
                    for ui, vi in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = np.zeros(3)
                        p[axis] = side
                        p[a] = cuts[i + ui]
                        p[b] = cuts[j + vi]
                        corners.append(p)
                    # Counter-clockwise seen from outside, so the lighting sees the outside.
                    if np.dot(np.cross(corners[1] - corners[0], corners[2] - corners[0]), spot_axis(axis, side)) < 0:
                        corners.reverse()
                    start = len(points)
                    points.extend(corners)
                    cells.append([4, start, start + 1, start + 2, start + 3])
                    region.append(spots[tuple(spot)])
    mesh = pv.PolyData(np.array(points), np.array(cells).ravel())
    mesh.cell_data["region"] = np.array(region)
    return mesh


def spot_axis(axis: int, side: float) -> np.ndarray:
    v = np.zeros(3)
    v[axis] = side
    return v


def label_meshes() -> pv.PolyData:
    """The faces' names, flat on the faces (a hair out), reading upright from outside: on the
    sides with the top up, on the top with the back up and on the bottom with the front up,
    the way the views show them (navigation.view_up)."""
    texts = {face: pv.Text3D(name, depth=0.0) for face, name in nav.FACE_NAMES.items()}
    widest = max(t.bounds[1] - t.bounds[0] for t in texts.values())
    tallest = max(t.bounds[3] - t.bounds[2] for t in texts.values())
    size = min(LABEL_HEIGHT / tallest, LABEL_WIDTH / widest)
    meshes = []
    for face, text in texts.items():
        n = np.array(face, dtype=float)
        up = nav.view_up(n, "+Z")
        right = np.cross(up, n)
        center = np.array(text.center)
        points = (np.asarray(text.points) - center) * size
        placed = text.copy()
        placed.points = n * 1.002 + points[:, :1] * right + points[:, 1:2] * up
        meshes.append(placed)
    return pv.merge(meshes)


# The compass: a flat ring around the cube's foot, with the letters on it (N at the back).
COMPASS_INNER, COMPASS_OUTER = 1.3, 1.75
COMPASS = "#c8cdd5"
COMPASS_SIDES = {"N": (0, 1, 0), "E": (1, 0, 0), "S": (0, -1, 0), "W": (-1, 0, 0)}
LETTER_REACH = 25.0  # degrees around a letter that click it


def compass_mesh() -> pv.PolyData:
    """The compass ring, flat at the cube's foot in canonical directions."""
    return pv.Disc(center=(0.0, 0.0, -1.0), inner=COMPASS_INNER, outer=COMPASS_OUTER, normal=(0.0, 0.0, 1.0),
                   r_res=1, c_res=72)


def compass_letters() -> pv.PolyData:
    """N, E, S and W on the ring, a hair above it, reading upright from above with the back up."""
    meshes = []
    middle = (COMPASS_INNER + COMPASS_OUTER) / 2
    for letter, side in COMPASS_SIDES.items():
        text = pv.Text3D(letter, depth=0.0)
        size = 0.3 / (text.bounds[3] - text.bounds[2])
        points = (np.asarray(text.points) - np.array(text.center)) * size
        placed = text.copy()
        placed.points = np.array(side, dtype=float) * middle + np.column_stack(
            [points[:, 0], points[:, 1], np.full(len(points), -0.99)])
        meshes.append(placed)
    return pv.merge(meshes)


def compass_letter(point) -> str:
    """The letter at a point on the ring (canonical directions), or \"\" between them."""
    angle = np.degrees(np.arctan2(point[1], point[0]))
    for letter, side in COMPASS_SIDES.items():
        off = (angle - np.degrees(np.arctan2(side[1], side[0])) + 180.0) % 360.0 - 180.0
        if abs(off) <= LETTER_REACH:
            return letter
    return ""


def _polygon(points) -> pv.PolyData:
    points = np.column_stack([np.asarray(points, dtype=float), np.zeros(len(points))])
    return pv.PolyData(points, np.r_[len(points), np.arange(len(points))])


def _polyline(points) -> pv.PolyData:
    points = np.column_stack([np.asarray(points, dtype=float), np.zeros(len(points))])
    return pv.PolyData(points, lines=np.r_[len(points), np.arange(len(points))])


def _triangle(tip, toward, width=0.1, depth=0.06) -> pv.PolyData:
    tip, toward = np.asarray(tip, dtype=float), np.asarray(toward, dtype=float)
    side = np.array([-toward[1], toward[0]])
    base = tip - toward * depth
    return _polygon([tip, base + side * width / 2, base - side * width / 2])


def _house(center, size=0.12) -> pv.PolyData:
    c, s = np.asarray(center, dtype=float), size / 2
    return _polygon(c + np.array([[-0.75, -1], [0.75, -1], [0.75, 0.15], [1.05, 0.15], [0, 1],
                                  [-1.05, 0.15], [-0.75, 0.15]]) * s)


def _arc(start_deg, end_deg, radius=0.41, head=0.05, thickness=0.022) -> list[pv.PolyData]:
    """A curved arrow around the middle of the square, with its head at `end_deg`: a thin
    band (thin lines come out dashed) and a triangle."""
    angles = np.radians(np.linspace(start_deg, end_deg, 32))
    ring = np.column_stack([np.cos(angles), np.sin(angles)])
    outer = 0.5 + (radius + thickness / 2) * ring[:-1]
    inner = 0.5 + (radius - thickness / 2) * ring[:-1]
    points = 0.5 + radius * ring
    tip = points[-1]
    toward = tip - points[-2]
    toward /= np.linalg.norm(toward)
    n = len(outer)
    points = np.column_stack([np.vstack([outer, inner]), np.zeros(2 * n)])
    quads = [[4, i, i + 1, n + i + 1, n + i] for i in range(n - 1)]  # each one convex
    return [pv.PolyData(points, np.array(quads).ravel()),
            _triangle(tip + toward * head * 0.6, toward, width=head * 1.6, depth=head * 1.2)]


# Where the controls go in the square (0-1 across and up).
HOME_AT = (0.11, 0.89)
STEP_TIPS = {"up": ((0.5, 0.86), (0, 1)), "down": ((0.5, 0.14), (0, -1)),
             "left": ((0.14, 0.5), (-1, 0)), "right": ((0.86, 0.5), (1, 0))}
ROLL_ARCS = {"counterclockwise": (42.0, 68.0), "clockwise": (38.0, 12.0)}


class ViewCube:
    """The cube and its controls, drawn in the top-right corner of `render_window` on layer
    `layer`, following the camera of `renderer` (the view's)."""

    def __init__(self, render_window, renderer, layer: int):
        self.window = render_window
        self.main = renderer
        self.axes = np.eye(3)  # see set_axes
        self.renderer = vtkRenderer()
        self.renderer.SetLayer(layer)
        self.renderer.SetInteractive(False)
        self.renderer.InteractiveOff()
        camera = self.renderer.GetActiveCamera()
        camera.ParallelProjectionOn()
        camera.SetParallelScale(SCALE)
        render_window.AddRenderer(self.renderer)
        self.pixel_ratio = 1.0
        self._square = (0, 0, 1)  # left, bottom and size in the window's pixels
        self.hover: Hit | None = None
        self.facing: tuple[int, int, int] | None = None

        self.mesh = cube_mesh()
        self._region = np.asarray(self.mesh.cell_data["region"])
        self.mesh.cell_data["colors"] = np.tile(pv.Color(FACE).int_rgb, (self.mesh.n_cells, 1)).astype(np.uint8)
        self.cube = pv.Actor(mapper=pv.DataSetMapper(self.mesh))
        self.cube.mapper.SetColorModeToDirectScalars()
        self.cube.mapper.SetScalarModeToUseCellFieldData()
        self.cube.mapper.SelectColorArray("colors")
        self.cube.mapper.ScalarVisibilityOn()
        prop = self.cube.prop
        prop.ambient, prop.diffuse, prop.specular = 0.78, 0.3, 0.0  # light from every side, like Fusion's
        self.renderer.AddActor(self.cube)

        self.labels = pv.Actor(mapper=pv.DataSetMapper(label_meshes()))
        self.labels.prop.color = LABEL
        self.labels.prop.lighting = False
        self.labels.SetPickable(False)
        self.renderer.AddActor(self.labels)

        outline = pv.Box(bounds=(-1, 1, -1, 1, -1, 1)).extract_feature_edges(
            boundary_edges=False, non_manifold_edges=False, manifold_edges=False, feature_angle=30)
        self.outline = pv.Actor(mapper=pv.DataSetMapper(outline))
        self.outline.prop.color = OUTLINE
        self.outline.prop.line_width = 1.2
        self.outline.prop.lighting = False
        self.outline.SetPickable(False)
        self.renderer.AddActor(self.outline)

        self.compass = pv.Actor(mapper=pv.DataSetMapper(compass_mesh()))
        self.compass.prop.color = COMPASS
        self.compass.prop.ambient, self.compass.prop.diffuse, self.compass.prop.specular = 0.78, 0.3, 0.0
        self.renderer.AddActor(self.compass)
        self.letters = pv.Actor(mapper=pv.DataSetMapper(compass_letters()))
        self.letters.prop.color = LABEL
        self.letters.prop.lighting = False
        self.letters.SetPickable(False)
        self.renderer.AddActor(self.letters)

        self.picker = vtkCellPicker()
        self.picker.SetTolerance(0.0)
        self.picker.PickFromListOn()
        self.picker.AddPickList(self.cube)
        self.picker.AddPickList(self.compass)

        # The controls: (what they do, their shapes, whether they show only looking at a face).
        self.controls: list[tuple[Hit, list[vtkActor2D], tuple[float, float, float, float], bool]] = []
        self._add_control(Hit("home"), [_house(HOME_AT)], always=True)
        for name, (tip, toward) in STEP_TIPS.items():
            self._add_control(Hit("step", name=name), [_triangle(tip, toward)])
        for name, (start, end) in ROLL_ARCS.items():
            self._add_control(Hit("roll", name=name), _arc(start, end))
        self._show_controls()  # the arrows only show looking straight at a face
        self.set_axes("+Z")

    def _add_control(self, hit: Hit, shapes: list[pv.PolyData], always: bool = False) -> None:
        actors = []
        for shape in shapes:
            coordinate = vtkCoordinate()
            coordinate.SetCoordinateSystemToNormalizedViewport()
            mapper = vtkPolyDataMapper2D()
            mapper.SetInputData(shape)
            mapper.SetTransformCoordinate(coordinate)
            actor = vtkActor2D()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(pv.Color(CONTROL).float_rgb)
            actor.GetProperty().SetLineWidth(2.0)
            self.renderer.AddViewProp(actor)
            actors.append(actor)
        points = np.vstack([np.asarray(s.points)[:, :2] for s in shapes])
        pad = 0.035
        box = (*(points.min(axis=0) - pad), *(points.max(axis=0) + pad))
        self.controls.append((hit, actors, box, always))

    # ------------------------------------------------------------ following the view

    def set_axes(self, axes) -> None:
        """Label the cube for the view's axes (see navigation.frame): its TOP is the model's
        top, or the printer's when the part is shown on the plate."""
        self.axes = nav.frame(axes)
        matrix = np.eye(4)
        matrix[:3, :3] = self.axes
        for actor in (self.cube, self.labels, self.outline, self.compass, self.letters):
            actor.user_matrix = matrix

    def sync(self, pixel_ratio: float = 1.0) -> None:
        """Place the square in the window's top-right corner and turn the cube like the view.
        Called before each render."""
        self.pixel_ratio = pixel_ratio
        width, height = self.window.GetSize()
        if width <= 0 or height <= 0:
            return
        size = max(min(round(SIZE * pixel_ratio), width, height), 1)
        margin = round(MARGIN * pixel_ratio)
        left, bottom = max(width - margin - size, 0), max(height - margin - size, 0)
        self._square = (left, bottom, size)
        self.renderer.SetViewport(left / width, bottom / height, min((left + size) / width, 1.0),
                                  min((bottom + size) / height, 1.0))
        view = self.main.GetActiveCamera()
        cam = nav.camera(view.GetPosition(), view.GetFocalPoint(), view.GetViewUp())
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(0.0, 0.0, 0.0)
        camera.SetPosition(*(-cam.direction * 10.0))
        camera.SetViewUp(*cam.up)
        camera.SetClippingRange(5.0, 15.0)
        facing = nav.facing(cam, self.axes)
        if facing != self.facing:
            self.facing = facing
            self._show_controls()

    def _show_controls(self) -> None:
        for hit, actors, _box, always in self.controls:
            shown = always or self.facing is not None
            color = CONTROL_HOVER if hit == self.hover else CONTROL
            for actor in actors:
                actor.SetVisibility(shown)
                actor.GetProperty().SetColor(pv.Color(color).float_rgb)

    # ------------------------------------------------------------ the mouse

    def contains(self, x: float, y: float) -> bool:
        """Whether the window's pixel (x, y) (y up) is in the cube's square."""
        left, bottom, size = self._square
        return left <= x < left + size and bottom <= y < bottom + size

    def hit(self, x: float, y: float) -> Hit | None:
        """What's at the window's pixel (x, y), if it's something to click."""
        if not self.contains(x, y):
            return None
        left, bottom, size = self._square
        u, v = (x - left) / size, (y - bottom) / size
        for hit, actors, (u0, v0, u1, v1), always in self.controls:
            if (always or self.facing is not None) and u0 <= u <= u1 and v0 <= v <= v1:
                return hit
        if self.picker.Pick(x, y, 0.0, self.renderer) and self.picker.GetCellId() >= 0:
            if self.picker.GetActor() is self.compass:
                point = self.axes.T @ np.array(self.picker.GetPickPosition())  # back to canonical
                return Hit("compass", name=compass_letter(point))
            return Hit("region", nav.regions()[int(self._region[self.picker.GetCellId()])])
        return None

    def set_hover(self, hit: Hit | None) -> bool:
        """Light up what's under the mouse. Returns whether that changed anything."""
        if hit == self.hover:
            return False
        self.hover = hit
        colors = np.tile(pv.Color(FACE).int_rgb, (self.mesh.n_cells, 1)).astype(np.uint8)
        if hit is not None and hit.kind == "region":
            index = nav.regions().index(hit.region)
            colors[self._region == index] = pv.Color(FACE_HOVER).int_rgb
        self.mesh.cell_data["colors"][:] = colors
        self.mesh.GetCellData().GetArray("colors").Modified()
        self.compass.prop.color = FACE_HOVER if hit is not None and hit.kind == "compass" else COMPASS
        self._show_controls()
        return True
