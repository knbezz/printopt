"""Moving around the 3D view the way Fusion does it, as plain camera math (no Qt or VTK), so
it can be tested on its own. The view (viewer.py) and the ViewCube (viewcube.py) use it.

A camera here is where it is (`position`), the point it looks at (`focal`) and which way is
up on the screen (`up`), all in the model's millimeters.

- Orbit is upright, like Fusion's constrained orbit: turning left and right goes around the
  model's up axis, tilting stops at straight down and straight up, and the horizon stays
  level. It turns around a pivot: the point on the part where the drag started.
- Zoom moves toward the point under the cursor, which stays where it is on the screen.
- The ViewCube's 26 spots (6 faces, 12 edges, 8 corners) each look at the part from one
  direction. Its labels follow the model's up axis ("Z is up" or "Y is up"), with the front
  at -Y (Z up) or +Z (Y up), as in Fusion.
- What's up, front and right (the view's axes, see frame) can also be any turn: with the
  part on the printer, up is the printer's and TOP looks down at the plate. The view turns
  with its axes (carried), so what was level on the screen stays level.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

# The model as Fusion shows it with Z up: right is +X, front is -Y, top is +Z. These are the
# "canonical" directions; frame() turns them into the view's.
RIGHT, FRONT, TOP = np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])
FACE_NAMES = {(0, 0, 1): "TOP", (0, 0, -1): "BOTTOM", (0, -1, 0): "FRONT", (0, 1, 0): "BACK",
              (1, 0, 0): "RIGHT", (-1, 0, 0): "LEFT"}
# The standard views (View menu), as canonical directions from the part toward the camera.
STANDARD = {"iso": (1, -1, 1), "top": (0, 0, 1), "front": (0, -1, 0), "right": (1, 0, 0)}

ORBIT_DEG_PER_PX = 0.35   # orbiting: degrees per pixel dragged (at the screen's own scale)
ZOOM_STEP = 0.8           # one notch of the scroll wheel brings the camera this much closer
ZOOM_DRAG_PX = 200.0      # Ctrl+Shift+middle-drag: this many pixels zoom in or out by 2x
LEVEL_EPS = 1e-6          # looking this close to straight up or down counts as straight


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def frame(axes) -> np.ndarray:
    """The turn (3 x 3) from canonical directions (Z up, front -Y) to the view's. `axes` is
    the model's up axis, "+Z" (no turn) or "+Y" (the top at +Y and the front at +Z), or a
    turn given as it is: the part's on the printer, say, whose top is the printer's up and
    front the printer's front (see output.plate_turn)."""
    if isinstance(axes, str):
        if axes == "+Y":
            return np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
        return np.eye(3)
    return np.asarray(axes, dtype=float)


def world_up(axes) -> np.ndarray:
    return frame(axes) @ TOP


def view_up(direction, axes) -> np.ndarray:
    """The screen's up for looking at the part from `direction` (from the part toward the
    camera): the axes' up, leveled. Straight down the top is seen with the back at the top
    of the screen, and from below with the front there, as in Fusion."""
    d = _unit(direction)
    turn = frame(axes)
    up = turn @ TOP
    along = float(d @ up)
    if abs(along) > 1.0 - LEVEL_EPS:
        front = turn @ FRONT
        return -front if along > 0 else front
    return _unit(up - along * d)


def standard_view(name: str, axes) -> tuple[np.ndarray, np.ndarray]:
    """(direction from the part toward the camera, the screen's up) for one of STANDARD."""
    direction = _unit(frame(axes) @ np.asarray(STANDARD[name], dtype=float))
    return direction, view_up(direction, axes)


@dataclass(frozen=True)
class Camera:
    position: np.ndarray
    focal: np.ndarray
    up: np.ndarray
    parallel_scale: float = 1.0  # half the view's height in mm, for an orthographic view

    @property
    def direction(self) -> np.ndarray:
        """From the camera toward what it looks at."""
        return _unit(self.focal - self.position)

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.focal - self.position))

    @property
    def right(self) -> np.ndarray:
        return _unit(np.cross(self.direction, self.up))

    def moved(self, by) -> Camera:
        by = np.asarray(by, dtype=float)
        return Camera(self.position + by, self.focal + by, self.up, self.parallel_scale)


def camera(position, focal, up, parallel_scale: float = 1.0) -> Camera:
    return Camera(np.asarray(position, dtype=float), np.asarray(focal, dtype=float),
                  _unit(up), float(parallel_scale))


def orbit(cam: Camera, pivot, axes, dx: float, dy: float, degrees_per_px=ORBIT_DEG_PER_PX) -> Camera:
    """Orbit upright around `pivot` for a drag of (dx, dy) pixels (y up the screen), as if
    turning the part by hand: dragging right turns it to the right, dragging up tips its
    front up. Turning goes around the axes' up; tilting stops at straight down and straight
    up; the horizon is kept level, so the screen's up is always the axes' up."""
    pivot = np.asarray(pivot, dtype=float)
    up_world = world_up(axes)
    yaw = np.radians(-dx * degrees_per_px)
    turn = Rotation.from_rotvec(up_world * yaw)
    position = pivot + turn.apply(cam.position - pivot)
    focal = pivot + turn.apply(cam.focal - pivot)
    up = turn.apply(cam.up)

    # Tilt over the camera's right, within straight down and straight up.
    d = _unit(focal - position)
    right = _unit(np.cross(d, up))
    elevation = np.arcsin(np.clip(-d @ up_world, -1.0, 1.0))  # of the camera, seen from the part
    rise = np.clip(np.radians(-dy * degrees_per_px), -np.pi / 2 - elevation, np.pi / 2 - elevation)
    tilt = Rotation.from_rotvec(-right * rise)
    position = pivot + tilt.apply(position - pivot)
    focal = pivot + tilt.apply(focal - pivot)
    up = tilt.apply(up)

    d = _unit(focal - position)
    along = float(d @ up_world)
    if abs(along) < 1.0 - LEVEL_EPS:
        up = up_world - along * d
    return Camera(position, focal, _unit(up), cam.parallel_scale)


def zoom(cam: Camera, anchor, factor: float, parallel: bool = False, farthest: float | None = None) -> Camera:
    """Zoom by `factor` (under 1 comes closer) toward `anchor`, a point that stays where it is
    on the screen. In perspective the camera moves toward it; in an orthographic view the
    view gets smaller around it. Zooming out stops at `farthest`: the camera's distance from
    the anchor, or in an orthographic view the view's half height."""
    anchor = np.asarray(anchor, dtype=float)
    reach = cam.parallel_scale if parallel else float(np.linalg.norm(cam.position - anchor))
    if farthest is not None and factor > 1.0:
        factor = min(factor, max(farthest / max(reach, 1e-12), 1.0))
    if parallel:
        d = cam.direction
        offset = anchor - cam.focal
        offset = offset - (offset @ d) * d  # across the view only
        return Camera(cam.position + (1.0 - factor) * offset, cam.focal + (1.0 - factor) * offset,
                      cam.up, cam.parallel_scale * factor)
    return Camera(anchor + (cam.position - anchor) * factor, anchor + (cam.focal - anchor) * factor,
                  cam.up, cam.parallel_scale)


def step(cam: Camera, toward: str) -> tuple[np.ndarray, np.ndarray]:
    """For the ViewCube's arrows while looking straight at a face: the view of the next face
    over, toward "up", "down", "left" or "right" on the screen, as (direction from the part
    toward the camera, the screen's up). Up shows the face that was at the top of the screen."""
    back = -cam.direction
    up, right = cam.up, cam.right
    axis, sign = {"up": (right, -1.0), "down": (right, 1.0), "left": (up, -1.0), "right": (up, 1.0)}[toward]
    turn = Rotation.from_rotvec(axis * sign * np.pi / 2)
    return _snap(turn.apply(back)), _snap(turn.apply(up))


def roll(cam: Camera, clockwise: bool) -> tuple[np.ndarray, np.ndarray]:
    """For the ViewCube's curved arrows: the same view, the part turned a quarter on the
    screen (clockwise: its top goes to the right)."""
    back = -cam.direction
    turn = Rotation.from_rotvec(back * (1.0 if clockwise else -1.0) * np.pi / 2)
    return _snap(back), _snap(turn.apply(cam.up))


def _snap(v) -> np.ndarray:
    """Round a direction that's within a hair of an axis onto it, so face views stay exact."""
    v = _unit(v)
    i = int(np.argmax(np.abs(v)))
    if abs(v[i]) > 1.0 - 1e-6:
        out = np.zeros(3)
        out[i] = np.sign(v[i])
        return out
    return v


def facing(cam: Camera, axes, tolerance_deg: float = 0.5) -> tuple[int, int, int] | None:
    """The canonical face looked at straight on (like (0, -1, 0) for the front), if any."""
    back = np.linalg.inv(frame(axes)) @ -cam.direction
    i = int(np.argmax(np.abs(back)))
    if abs(back[i]) < np.cos(np.radians(tolerance_deg)):
        return None
    face = [0, 0, 0]
    face[i] = int(np.sign(back[i]))
    return tuple(face)


def regions() -> list[tuple[int, int, int]]:
    """The ViewCube's 26 spots as canonical directions: faces (one nonzero), then edges
    (two), then corners (three)."""
    spots = [v for v in itertools.product((-1, 0, 1), repeat=3) if any(v)]
    return sorted(spots, key=lambda v: (sum(map(abs, v)), [-c for c in v]))


def region_view(region, axes) -> tuple[np.ndarray, np.ndarray]:
    """(direction from the part toward the camera, the screen's up) for a ViewCube spot."""
    direction = _unit(frame(axes) @ np.asarray(region, dtype=float))
    return direction, view_up(direction, axes)


def carried(cam: Camera, start, end, center) -> Camera:
    """The camera that sees axes `end` as `cam` sees axes `start`, turned around `center`:
    what was level on the screen stays level, so the part seems to turn instead (onto the
    plate, when the axes become the printer's)."""
    change = frame(end) @ frame(start).T
    center = np.asarray(center, dtype=float)
    return Camera(center + change @ (cam.position - center), center + change @ (cam.focal - center),
                  _unit(change @ cam.up), cam.parallel_scale)


def blend_axes(start, end, t: float) -> np.ndarray:
    """The axes (a turn, see frame) a share `t` (0 to 1) of the way from `start` to `end`,
    turning evenly, as blend() turns a camera carried from one to the other."""
    turns = Rotation.from_matrix(np.stack([frame(start), frame(end)]))
    return Slerp([0.0, 1.0], turns)(float(np.clip(t, 0.0, 1.0))).as_matrix()


def blend(start: Camera, end: Camera, t: float) -> Camera:
    """The camera a share `t` (0 to 1) of the way from `start` to `end`: turning evenly,
    sliding the point it looks at and zooming at an even pace, for animating view changes."""
    t = float(np.clip(t, 0.0, 1.0))

    def basis(cam: Camera) -> Rotation:
        back = -cam.direction
        up = _unit(cam.up - (cam.up @ back) * back)
        return Rotation.from_matrix(np.column_stack([np.cross(up, back), up, back]))

    turn = Slerp([0.0, 1.0], Rotation.concatenate([basis(start), basis(end)]))(t)
    matrix = turn.as_matrix()
    up, back = matrix[:, 1], matrix[:, 2]
    focal = start.focal + (end.focal - start.focal) * t
    distance = start.distance * (end.distance / start.distance) ** t
    scale = start.parallel_scale * (end.parallel_scale / start.parallel_scale) ** t
    return Camera(focal + back * distance, focal, up, scale)


def ease(t: float) -> float:
    """Slow in, slow out."""
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)
