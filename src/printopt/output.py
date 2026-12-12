"""The part ready for the slicer, and the files for it. Lengths in mm.

1. The part is meshed finely from its CAD faces (part_as_is), closed (manifold3d checks it).
2. It's written as 3MF or STL, turned to its print direction and placed on the print bed.
   The 3MF also carries Bambu Studio's own extras: the walls and infill to print it with,
   solid spots and your own infill areas as modifiers, and support blockers painted on the
   faces that must come out smooth.

Every triangle remembers which of the part's CAD faces it lies on (manifold3d keeps a face
id with each triangle), so the smooth faces can be found again.
"""

from __future__ import annotations

import io
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import manifold3d
import numpy as np
import pyvista as pv
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree

from .geometry import Part, print_mesh
from .infill import BOTTOM_LAYERS, LAYER_HEIGHT, TOP_LAYERS, InfillArea, InfillOption, SolidSpots
from .voxels import VoxelModel

PLATE = 256.0     # mm: the Bambu Lab P1S plate is 256 x 256, and it prints 256 high
SPINS = np.radians(np.arange(0.0, 90.0, 0.5))  # turns on the plate tried when a part doesn't fit straight
SPOT_SIMPLIFY = 0.05  # mm: a solid spot's surface may move this much when it's redone with fewer triangles
# An infill area's shape is drawn on a grid a quarter of its depth apart, within these (mm),
# and with at most AREA_POINTS points.
AREA_GRID = (0.25, 1.0)
AREA_POINTS = 3_000_000


class ShapeError(Exception):
    """A shape (a spot, an infill area) couldn't be made; the message says why."""


@dataclass
class FinishedShape:
    points: np.ndarray        # (n, 3) in the part's own position
    triangles: np.ndarray     # (m, 3), counter-clockwise seen from outside
    volume: float             # mm^3
    solid: object = field(default=None, repr=False)  # the same as a manifold3d.Manifold
    # (m,) the CAD face each triangle lies on (an index into Part.faces). None when not known.
    faces: np.ndarray | None = field(default=None, repr=False)

    def manifold(self) -> manifold3d.Manifold:
        if self.solid is None:
            self.solid = solid_of(self.points, self.triangles, merge=False)
        return self.solid


# ---------------------------------------------------------------- making it

def weld(points: np.ndarray, triangles: np.ndarray, tolerance: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge points that coincide (to within `tolerance`), as along the borders of CAD faces
    that were meshed one by one, and drop triangles that collapse. Returns the points, the
    triangles left and which of the given triangles those are (a mask)."""
    points = np.asarray(points, dtype=np.float64)
    if tolerance > 0:
        pairs = cKDTree(points).query_pairs(tolerance, output_type="ndarray")
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points),) * 2)
        _, group = connected_components(graph, directed=False)
        _, first, inverse = np.unique(group, return_index=True, return_inverse=True)
    else:
        _, first, inverse = np.unique(points, axis=0, return_index=True, return_inverse=True)
    triangles = inverse.ravel()[np.asarray(triangles)]
    keep = (triangles[:, 0] != triangles[:, 1]) & (triangles[:, 1] != triangles[:, 2]) & (triangles[:, 2] != triangles[:, 0])
    return points[first], triangles[keep], keep


def solid_of(points: np.ndarray, triangles: np.ndarray, merge: bool = True,
             faces: np.ndarray | None = None) -> manifold3d.Manifold:
    """A closed triangle mesh as a manifold3d solid. With `merge`, coinciding points are
    merged first (see weld): exact matches, or failing that, within a hair. `faces` numbers
    each triangle's CAD face: the solid keeps the number with the triangle (manifold3d's
    face id), through booleans too, and to_mesh64 gives it back (see faces_of)."""
    attempts = [0.0, 1e-6 * (1.0 + float(np.ptp(points, axis=0).max()))] if merge else [None]
    problem = None
    for tolerance in attempts:
        if tolerance is None:
            p, t, f = points, triangles, faces
        else:
            p, t, keep = weld(points, triangles, tolerance)
            f = None if faces is None else np.asarray(faces)[keep]
        mesh = manifold3d.Mesh64(vert_properties=np.ascontiguousarray(p, dtype=np.float64),
                                 tri_verts=np.ascontiguousarray(t, dtype=np.uint64),
                                 face_id=None if f is None else np.ascontiguousarray(f, dtype=np.uint64))
        try:
            solid = manifold3d.Manifold(mesh)
        except manifold3d.ManifoldError as exc:
            problem = exc
            continue
        if solid.volume() < 0:  # inside out
            return solid_of(p, np.asarray(t)[:, [0, 2, 1]], merge=False, faces=f)
        return solid
    raise ShapeError(f"The surface isn't closed, so it can't be made solid ({problem}).")


def faces_of(mesh) -> np.ndarray | None:
    """The CAD face of each triangle of a manifold3d mesh (from to_mesh64) made from the
    part (see solid_of), or None if no face numbers were given."""
    faces = np.asarray(mesh.face_id).astype(np.int64)
    return faces if len(faces) == np.asarray(mesh.tri_verts).size // 3 else None


def part_solid(part: Part) -> manifold3d.Manifold:
    """The original part as a solid, finely meshed (see geometry.print_mesh). Its triangles
    know their CAD faces."""
    mesh = print_mesh(part)
    return solid_of(mesh.points, mesh.triangles, faces=mesh.face_of_triangle)


def part_as_is(part: Part, solid: manifold3d.Manifold | None = None) -> FinishedShape:
    """The part unchanged, ready to export: its CAD faces finely meshed.
    `solid` is part_solid(part), if known."""
    solid = part_solid(part) if solid is None else solid
    mesh = solid.to_mesh64()
    points = np.asarray(mesh.vert_properties)[:, :3].copy()
    triangles = np.asarray(mesh.tri_verts).astype(np.int64).reshape(-1, 3)
    return FinishedShape(points, triangles, float(solid.volume()), solid=solid,
                         faces=faces_of(mesh))


def spot_blobs(model: VoxelModel, core: np.ndarray, margin: float, part_shape=None, density: float = 1.0) -> SolidSpots:
    """Solid spots (infill.SolidSpots) printing with infill `density`: smooth blobs reaching
    `margin` mm out from the voxels marked in `core` (one value per voxel of `model`), where
    the distance to the nearest of their centres is `margin`, so they're round all over. Blobs
    closer than twice `margin` merge. With `part_shape` (part_solid(part)) they're trimmed with
    the part, so they're only where they make a difference, inside it."""
    core = np.asarray(core, dtype=bool)
    if not core.any():
        raise ShapeError("There are no voxels to make solid spots around.")
    h = model.h
    pad = int(np.ceil(margin / h)) + 2  # room for the blobs, and a little more so they close
    cells = model.elements[core]
    low = cells.min(axis=0) - pad
    grid = np.zeros(cells.max(axis=0) + pad + 1 - low, dtype=bool)
    grid[tuple((cells - low).T)] = True
    image = pv.ImageData(dimensions=grid.shape, spacing=(h,) * 3, origin=model.origin + (low + 0.5) * h)
    image.point_data["d"] = ndimage.distance_transform_edt(~grid, sampling=h).ravel(order="F")
    surface = image.contour([margin], scalars="d", method="flying_edges")
    blobs = solid_of(np.asarray(surface.points), surface.faces.reshape(-1, 4)[:, 1:], merge=False)
    blobs = blobs.simplify(SPOT_SIMPLIFY)
    if part_shape is not None:
        blobs = blobs ^ part_shape  # after simplifying, so where they meet the part's faces they're on them exactly
    mesh = blobs.to_mesh64()
    triangles = np.asarray(mesh.tri_verts).astype(np.int64).reshape(-1, 3)
    if not len(triangles):
        raise ShapeError("The solid spots came out empty.")
    return SolidSpots(np.asarray(mesh.vert_properties)[:, :3].copy(), triangles,
                      None if density >= 1.0 else np.full(len(triangles), float(density)))


def area_shape(part: Part, features, depth: float) -> tuple[np.ndarray, np.ndarray]:
    """The part within `depth` mm of these features' faces, as a closed mesh (points,
    triangles) in the part's own position: an infill area's shape (project.Zone "infill").
    Its surface is where the distance to the faces is `depth`, drawn like spot_blobs, and it's
    trimmed with the part, so where it meets the part's faces it's on them exactly. Kept with
    the part, since it's asked for again each time the part is analyzed or exported."""
    key = (tuple(sorted(int(f) for f in features)), round(float(depth), 4))
    kept = part.__dict__.setdefault("_area_shapes", {})
    if key in kept:
        return kept[key]
    from .analysis import surface_samples  # here: the analysis loads this module only when it needs to

    step = float(np.clip(depth / 4.0, *AREA_GRID))
    samples = surface_samples(part, key[0], step / 2.0).points
    if not len(samples):
        raise ShapeError("Its faces aren't on the part any more.")
    reach = depth + 2.0 * step  # room for the surface to close
    low, high = samples.min(axis=0) - reach, samples.max(axis=0) + reach
    step = max(step, float(np.prod(high - low) / AREA_POINTS) ** (1.0 / 3.0))
    dims = np.ceil((high - low) / step).astype(np.int64) + 1
    axes = [low[i] + step * np.arange(dims[i]) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3, order="F")
    distance, _ = cKDTree(samples).query(grid, distance_upper_bound=reach)
    image = pv.ImageData(dimensions=tuple(int(d) for d in dims), spacing=(step,) * 3, origin=low)
    image.point_data["d"] = np.where(np.isfinite(distance), distance, reach)
    surface = image.contour([depth], scalars="d", method="flying_edges")
    if not surface.n_cells:
        raise ShapeError("It came out empty.")
    near = solid_of(np.asarray(surface.points), surface.faces.reshape(-1, 4)[:, 1:], merge=False)
    shape = near.simplify(SPOT_SIMPLIFY) ^ part_solid(part)
    mesh = shape.to_mesh64()
    triangles = np.asarray(mesh.tri_verts).astype(np.int64).reshape(-1, 3)
    if not len(triangles):
        raise ShapeError("It came out empty.")
    kept[key] = np.asarray(mesh.vert_properties)[:, :3].copy(), triangles
    return kept[key]


def infill_areas(part: Part, setup) -> list[InfillArea]:
    """The setup's infill areas (project.Setup.infill_areas) as shapes with their walls and
    infill, for the analysis and the 3MF. Raises ShapeError, saying which, if one can't be made."""
    areas = []
    for zone in setup.infill_areas():
        try:
            points, triangles = area_shape(part, zone.features, zone.thickness)
        except ShapeError as exc:
            names = ", ".join(part.features[i].label for i in zone.features if 0 <= i < len(part.features))
            raise ShapeError(f"The infill area on {names} couldn't be made: {exc}") from exc
        areas.append(InfillArea(points, triangles, zone.walls, zone.percent / 100.0))
    return areas


# ---------------------------------------------------------------- the file for the slicer

def print_rotation(up) -> np.ndarray:
    """The rotation that turns the direction `up` (in the model) to +Z, the printer's up."""
    up = np.asarray(up, dtype=float)
    up = up / np.linalg.norm(up)
    c = float(up[2])
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])  # upside down: half a turn about x
    axis = np.cross(up, [0.0, 0.0, 1.0])
    s = float(np.linalg.norm(axis))
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]) / s
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def plate_spin(points: np.ndarray) -> float | None:
    """How far to turn points (already turned to their print direction) about the vertical
    so they fit the plate, radians: 0 when they fit as they are, else the smallest turn
    that makes them fit (a long part can lie corner to corner). None when nothing does."""
    points = np.asarray(points, dtype=float)
    if np.ptp(points[:, 2]) > PLATE + 1e-6:
        return None
    xy = points[:, :2]
    try:
        xy = xy[ConvexHull(xy).vertices]  # only the outline matters
    except QhullError:  # all in a line, say
        pass
    c, s = np.cos(SPINS), np.sin(SPINS)
    width = np.ptp(xy[:, :1] * c - xy[:, 1:] * s, axis=0)
    depth = np.ptp(xy[:, :1] * s + xy[:, 1:] * c, axis=0)
    fits = (width <= PLATE + 1e-6) & (depth <= PLATE + 1e-6)
    return float(SPINS[np.argmax(fits)]) if fits.any() else None


def placed_on_plate(points: np.ndarray, up) -> np.ndarray:
    """The points turned so `up` is up, the lowest at z = 0 and the middle over the middle
    of the plate. If they only fit the plate turned about the vertical, they're turned
    (see plate_spin)."""
    return _placement(points, up)[0]


def plate_turn(points: np.ndarray, up) -> np.ndarray:
    """The turn (3 x 3) that sits points on the plate for the print direction `up`: `up` to
    +Z, then about the vertical if that's what it takes to fit (see plate_spin). The 3D view
    shows the part turned this way on the Print tab, as it comes out in the 3MF."""
    turn = print_rotation(up)
    spin = plate_spin(np.asarray(points, dtype=float) @ turn.T)
    if spin:
        c, s = np.cos(spin), np.sin(spin)
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ turn
    return turn


def _placement(points: np.ndarray, up) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The points placed on the plate (see placed_on_plate), and the turn (3 x 3) and shift
    that did it, for placing other things with them: points @ turn.T + shift."""
    turn = plate_turn(points, up)
    turned = np.asarray(points, dtype=float) @ turn.T
    lo, hi = turned.min(axis=0), turned.max(axis=0)
    shift = -np.array([(lo[0] + hi[0]) / 2 - PLATE / 2, (lo[1] + hi[1]) / 2 - PLATE / 2, lo[2]])
    return turned + shift, turn, shift


def fits_plate(points: np.ndarray) -> bool:
    """Whether placed points fit the printer (with a hair to spare for rounding)."""
    size = np.ptp(points, axis=0)
    return bool(np.all(size <= PLATE + 1e-6))


def write_print_file(path: str | Path, shape: FinishedShape, up, name: str, infill: InfillOption | None = None,
                     no_supports=(), spots: SolidSpots | None = None, areas=()) -> list[str]:
    """Write the shape for the slicer: 3MF, or binary STL if `path` ends in .stl. It's turned
    to the print direction `up`, flat on the bed and in the middle of the plate. Returns
    warnings for the user (it's still written).

    A 3MF also carries the walls and infill to print it with, `infill`, as Bambu Studio's
    settings for the part (see bambu_settings), support blockers painted on the CAD faces in
    `no_supports` (indices into Part.faces), the solid `spots` as modifiers set to their
    infill, and your own infill `areas` (infill.InfillArea) as modifiers set to their walls
    and infill, placed with the part (see modifier_settings). An STL can carry none of these."""
    path = Path(path)
    points, turn, shift = _placement(shape.points, up)
    warnings = []
    if not fits_plate(points):
        size = np.ptp(points, axis=0)
        warnings.append(f"It's {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm in its print direction: bigger "
                        f"than the {PLATE:.0f} mm the printer takes.")
    temporary = path.with_name(path.name + ".part")
    if path.suffix.lower() == ".stl":
        write_stl(temporary, points, shape.triangles, name)
    else:
        no_supports = list(no_supports)
        blocked = np.isin(shape.faces, no_supports) if no_supports and shape.faces is not None else None
        modifiers = [(piece.points @ turn.T + shift, piece.triangles, *modifier_settings(n, piece.level))
                     for n, piece in enumerate(spots.pieces() if spots else [], start=1)]
        modifiers += [(area.points @ turn.T + shift, area.triangles, *modifier_settings(n, area.density, area.walls))
                      for n, area in enumerate(areas, start=1)]
        write_3mf(temporary, points, shape.triangles, name, None if infill is None else bambu_settings(infill), blocked,
                  modifiers)
    os.replace(temporary, path)  # all or nothing: a failed write leaves no broken file behind
    return warnings


def bambu_settings(option: InfillOption) -> dict[str, str]:
    """Bambu Studio's settings for printing with `option`, named and written as its own 3MF
    files have them: what the strength check assumes (see infill.py). Solid is 100% infill,
    with the rectilinear pattern ("zig-zag"), which Bambu Studio switches to itself at 100%:
    it says gyroid doesn't support it."""
    if option.solid:
        return {"sparse_infill_density": "100%", "sparse_infill_pattern": "zig-zag"}
    return {
        "layer_height": f"{LAYER_HEIGHT:g}",
        "wall_loops": str(option.walls),
        "sparse_infill_density": f"{option.density * 100:g}%",
        "sparse_infill_pattern": "gyroid",
        "top_shell_layers": str(TOP_LAYERS),
        "bottom_shell_layers": str(BOTTOM_LAYERS),
    }


def modifier_settings(n: int, density: float, walls: int | None = None) -> tuple[str, dict[str, str]]:
    """The name and Bambu Studio's settings of a modifier: solid spot `n` (see SPOT_NAME), or
    with `walls`, your own infill area `n`. Its infill is gyroid like the part's, or at 100%
    the pattern Bambu Studio takes for solid (see bambu_settings), given either way: where
    modifiers overlap, the one listed last wins, but only for the settings it gives."""
    percent = f"{round(density * 100):d}%"
    settings = {"sparse_infill_density": percent, "sparse_infill_pattern": "zig-zag" if density >= 1.0 else "gyroid"}
    if walls is not None:
        return f"{AREA_NAME} {n} ({walls} walls, {percent} infill)", {"wall_loops": str(walls), **settings}
    return (f"{SPOT_NAME} {n}" if density >= 1.0 else f"{SPOT_NAME} {n} ({percent} infill)"), settings


_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"""

_RELATIONSHIPS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""

CORE_NAMESPACE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
MODEL_SETTINGS = "Metadata/model_settings.config"  # Bambu Studio's settings for each object and part
SUPPORT_BLOCKER = "8"  # Bambu Studio's paint code for a whole triangle (not split) in state 2, the support blocker
SPOT_NAME = "Solid spot"  # the modifiers are "Solid spot 1", "Solid spot 2 (50% infill)" and so on
AREA_NAME = "Infill area"  # your own: "Infill area 1 (4 walls, 40% infill)"


def write_3mf(path: str | Path, points: np.ndarray, triangles: np.ndarray, name: str,
              settings: dict[str, str] | None = None, blocked: np.ndarray | None = None,
              modifiers=()) -> None:
    """A 3MF file (a zip of XML files) with one object, as is: Bambu Studio opens it with the
    part where it was placed. Three of Bambu Studio's own extras, which other programs ignore:

    - `settings` (Bambu Studio's names and values, like wall_loops "2") go on the object in
      Metadata/model_settings.config, as Bambu Studio's own projects have them. They show on
      the part in its object list and win over the process preset, for this part only.
    - The `blocked` triangles (a mask) are painted with the support blocker (the triangle's
      paint_supports attribute, as Bambu Studio's support painting saves it).
    - `modifiers`, closed meshes as (points, triangles, name, settings) placed like `points`,
      become modifier parts of the object with those settings (see modifier_settings), in
      that order. The object is then made of components, the part and each modifier a mesh
      object of its own, and the modifiers are of type "other", as Bambu Studio saves them,
      so a program that doesn't know Bambu Studio's extras doesn't print them.

    The file says it's made by printopt, not Bambu Studio, and carries no print presets, so
    the user's own printer, filament and process presets stay as they are. Bambu Studio
    reads the extras when it opens the file as a project, though it then says it loads
    only the geometry; importing the file as geometry only drops the settings (and turns the
    modifiers into plain ones) but keeps the painting (checked in Bambu Studio 2.05's source:
    Plater::priv::load_files and bbs_3mf.cpp)."""
    modifiers = list(modifiers)
    objects = (f'  <object id="1" type="model" name={quoteattr(name)}>\n'
               + _mesh_xml(points, triangles, blocked) + '  </object>\n')
    top = 1  # the object the build prints
    if modifiers:
        for i, (spot, spot_triangles, spot_name, _settings) in enumerate(modifiers, start=1):
            objects += (f'  <object id="{i + 1}" type="other" name={quoteattr(spot_name)}>\n'
                        + _mesh_xml(spot, spot_triangles) + '  </object>\n')
        top = len(modifiers) + 2
        objects += (f'  <object id="{top}" type="model" name={quoteattr(name)}>\n   <components>\n'
                    + "".join(f'    <component objectid="{i}"/>\n' for i in range(1, top))
                    + '   </components>\n  </object>\n')
    model = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<model unit="millimeter" xml:lang="en-US" xmlns="{CORE_NAMESPACE}">\n'
        f' <metadata name="Title">{escape(name)}</metadata>\n'
        ' <metadata name="Application">printopt</metadata>\n'
        ' <resources>\n'
        + objects +
        ' </resources>\n'
        ' <build>\n'
        f'  <item objectid="{top}"/>\n'
        ' </build>\n'
        '</model>\n'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", _CONTENT_TYPES)
        archive.writestr("_rels/.rels", _RELATIONSHIPS)
        archive.writestr("3D/3dmodel.model", model)
        if settings or modifiers:
            archive.writestr(MODEL_SETTINGS, _model_settings(name, settings or {}, top,
                                                             [(m[2], m[3]) for m in modifiers]))


def _mesh_xml(points: np.ndarray, triangles: np.ndarray, blocked: np.ndarray | None = None) -> str:
    """An object's <mesh>, with the `blocked` triangles painted with the support blocker."""
    vertices, faces = io.StringIO(), io.StringIO()
    np.savetxt(vertices, points, fmt='    <vertex x="%.6f" y="%.6f" z="%.6f"/>')
    if blocked is None or not np.any(blocked):
        np.savetxt(faces, triangles, fmt='    <triangle v1="%d" v2="%d" v3="%d"/>')
    else:
        ends = np.where(blocked, f' paint_supports="{SUPPORT_BLOCKER}"/>\n', '/>\n')
        faces.write("".join(f'    <triangle v1="{a}" v2="{b}" v3="{c}"{end}'
                            for (a, b, c), end in zip(np.asarray(triangles).tolist(), ends.tolist())))
    return ('   <mesh>\n'
            '   <vertices>\n' + vertices.getvalue() + '   </vertices>\n'
            '   <triangles>\n' + faces.getvalue() + '   </triangles>\n'
            '   </mesh>\n')


def _model_settings(name: str, settings: dict[str, str], top: int = 1, modifiers=()) -> str:
    """Bambu Studio's model_settings.config for the one object (`top`, as in 3dmodel.model),
    with `settings` on the object. Its parts are the mesh objects: 1 is the part, and the
    next are the `modifiers`, each (name, settings)."""
    def metadata(values: dict[str, str], indent: str) -> str:
        return "".join(f'{indent}<metadata key={quoteattr(key)} value={quoteattr(value)}/>\n'
                       for key, value in values.items())

    parts = "".join(f'    <part id="{i + 1}" subtype="modifier_part">\n'
                    + metadata({"name": part_name, **part_settings}, "      ") + '    </part>\n'
                    for i, (part_name, part_settings) in enumerate(modifiers, start=1))
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<config>\n'
        f'  <object id="{top}">\n'
        + metadata({"name": name, **settings}, "    ") +
        '    <part id="1" subtype="normal_part">\n'
        + metadata({"name": name}, "      ") +
        '    </part>\n'
        + parts +
        '  </object>\n'
        '</config>\n'
    )


def write_stl(path: str | Path, points: np.ndarray, triangles: np.ndarray, name: str) -> None:
    """A binary STL file: every triangle on its own, with its normal."""
    corners = np.asarray(points, dtype=np.float64)[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    records = np.zeros(len(triangles), dtype=[("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("extra", "<u2")])
    records["normal"] = normals
    records["corners"] = corners
    header = f"printopt: {name}".encode("ascii", "replace")[:80].ljust(80, b" ")  # not "solid ...", which means text STL
    with open(path, "wb") as f:
        f.write(header)
        f.write(np.uint32(len(triangles)).tobytes())
        f.write(records.tobytes())
