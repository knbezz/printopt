"""Load a part and work out its faces and features. All lengths are in mm.

A *face* is one CAD face. A *feature* is what the user clicks on: usually one face,
but a hole split into several faces (or one going through both arms of a clevis)
is a single feature, so one click selects the whole hole.

This reads STEP files; formats.py opens the other files, and meshes.py works out the
faces of a part read from a mesh (STL, 3MF and the like), which has no CAD faces.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import OCP.GeomAbs as ga
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.GCPnts import GCPnts_TangentialDeflection
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt, gp_Vec

try:  # OpenCascade 8
    from OCP.collections import (
        IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as _EdgeFaceMap,
        IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as _ShapeMap,
    )
except ImportError:  # OpenCascade 7
    from OCP.TopTools import (
        TopTools_IndexedDataMapOfShapeListOfShape as _EdgeFaceMap,
        TopTools_IndexedMapOfShape as _ShapeMap,
    )

_as_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face
_as_edge = getattr(TopoDS, "Edge_s", None) or TopoDS.Edge

# A group of coaxial cylinder faces covering at least this angle counts as a full
# hole or pin; less than that is a fillet or a rounded edge.
_FULL_TURN = 1.5 * math.pi

_SURFACE_KINDS = {
    ga.GeomAbs_Plane: "plane",
    ga.GeomAbs_Cylinder: "cylinder",
    ga.GeomAbs_Cone: "cone",
    ga.GeomAbs_Sphere: "sphere",
    ga.GeomAbs_Torus: "torus",
}


@dataclass
class FaceInfo:
    index: int
    kind: str                         # plane, cylinder, cone, sphere, torus, other
    area: float                       # mm^2
    center: np.ndarray                # centre of the face's area
    normal: np.ndarray | None = None  # outward normal, planes only
    radius: float | None = None       # cylinders only
    axis_point: np.ndarray | None = None
    axis_dir: np.ndarray | None = None
    concave: bool | None = None       # cylinders: True when material is outside it (a hole)
    sweep: float = 0.0                # cylinders: angle the face covers, radians
    feature: int = -1


@dataclass
class Feature:
    index: int
    kind: str                         # hole, pin, flat, fillet, round, curved
    faces: list[int]
    label: str
    area: float = 0.0
    diameter: float | None = None
    depth: float | None = None
    axis_dir: np.ndarray | None = None
    axis_point: np.ndarray | None = None
    normal: np.ndarray | None = None
    center: np.ndarray | None = None       # a point on the feature; holes and pins: on the axis, halfway along
    mean_normal: np.ndarray | None = None  # average outward direction of the surface (zero for a full hole)
    axial_range: tuple[float, float] | None = None  # holes and pins: start and end along the axis from axis_point

    def end_center(self) -> np.ndarray:
        """Holes and pins: the point on the axis at the +axis end."""
        return self.axis_point + self.axial_range[1] * self.axis_dir

    def details(self) -> list[str]:
        """Short lines describing the feature, for the side panel."""
        lines = []
        if self.kind in ("hole", "pin"):
            lines.append(f"Diameter {_mm(self.diameter)} mm")
            if self.depth:
                lines.append(f"Length {_mm(self.depth)} mm")
            lines.append(f"Axis {_direction_name(self.axis_dir)}")
        elif self.kind in ("fillet", "round"):
            lines.append(f"Radius {_mm(self.diameter / 2)} mm")
        elif self.kind == "flat":
            lines.append(f"Faces {_direction_name(self.normal)}")
        lines.append(f"Area {self.area:.0f} mm²")
        if len(self.faces) > 1:
            lines.append(f"Made of {len(self.faces)} faces")
        return lines


@dataclass
class TriMesh:
    points: np.ndarray            # (N, 3)
    triangles: np.ndarray         # (M, 3) indices into points
    face_of_triangle: np.ndarray  # (M,) CAD face index of each triangle


@dataclass
class Part:
    name: str
    source: Path | None
    shape: object                 # build123d Solid, or None for a part read from a mesh
    faces: list[FaceInfo]
    features: list[Feature]
    mesh: TriMesh
    edges: list[np.ndarray]       # polylines along the face borders, for drawing
    volume: float                 # mm^3
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    other_bodies: int = 0         # extra bodies in the file that were not loaded
    notes: list[str] = field(default_factory=list)
    body: str | None = None       # which body of the file it is, when the file holds several
    from_mesh: bool = False       # read from a mesh: its faces were worked out from the triangles

    @property
    def size(self) -> np.ndarray:
        return self.bbox_max - self.bbox_min

    def feature_of_triangle(self) -> np.ndarray:
        face_feature = np.array([f.feature for f in self.faces], dtype=np.int64)
        return face_feature[self.mesh.face_of_triangle]

    def features_of_kind(self, kind: str) -> list[Feature]:
        return [f for f in self.features if f.kind == kind]


# ---------------------------------------------------------------- loading

def load_part(path: str | Path, body: str | None = None) -> Part:
    """A part from any file printopt opens (see formats.load_part)."""
    from .formats import load_part as load

    return load(path, body)


def load_step(path: str | Path) -> Part:
    from build123d import import_step

    path = Path(path)
    shape = import_step(str(path))
    return part_from_shape(shape, name=path.stem, source=path)


def part_from_shape(shape, name: str = "part", source: Path | None = None) -> Part:
    """Build a Part from a build123d shape (a Solid, or a Compound holding solids)."""
    solids = list(shape.solids())
    if not solids:
        raise ValueError("No solid bodies found. Export the part from Fusion as a solid body, not a surface.")
    volumes = [_volume(s.wrapped) for s in solids]
    main = solids[int(np.argmax(volumes))]
    occ = main.wrapped

    face_map = _ShapeMap()
    TopExp.MapShapes_s(occ, TopAbs_FACE, face_map)
    occ_faces = [_as_face(face_map.FindKey(i)) for i in range(1, face_map.Extent() + 1)]
    faces = [_describe_face(i, f) for i, f in enumerate(occ_faces)]

    bb = main.bounding_box()
    lin_tol = float(np.clip(bb.diagonal / 1500, 0.005, 0.5))
    ang_tol = 0.3
    BRepMesh_IncrementalMesh(occ, lin_tol, False, ang_tol, True)
    mesh = _triangulate(occ_faces)

    features = _group_features(faces, mesh)
    edges = _border_polylines(occ, face_map, faces, lin_tol, ang_tol)

    part = Part(
        name=name,
        source=source,
        shape=main,
        faces=faces,
        features=features,
        mesh=mesh,
        edges=edges,
        volume=volumes[int(np.argmax(volumes))],
        bbox_min=mesh.points.min(axis=0),
        bbox_max=mesh.points.max(axis=0),
        other_bodies=len(solids) - 1,
    )
    if part.other_bodies:
        part.notes.append(
            f"The file has {part.other_bodies} more bod{'y' if part.other_bodies == 1 else 'ies'}. "
            "Only the largest one was loaded."
        )
    return part


# ---------------------------------------------------------------- faces

def _describe_face(index: int, face) -> FaceInfo:
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    c = props.CentreOfMass()

    surface = BRepAdaptor_Surface(face, True)
    kind = _SURFACE_KINDS.get(surface.GetType(), "other")

    # A point on the face's surface and the outward normal there (face orientation included).
    umin, umax, vmin, vmax = BRepTools.UVBounds_s(face)
    pnt, vec = gp_Pnt(), gp_Vec()
    BRepGProp_Face(face).Normal((umin + umax) / 2, (vmin + vmax) / 2, pnt, vec)
    point = _xyz(pnt)
    normal = _unit(np.array([vec.X(), vec.Y(), vec.Z()]))

    info = FaceInfo(index=index, kind=kind, area=props.Mass(), center=_xyz(c))
    if kind == "plane":
        info.normal = normal
    elif kind == "cylinder":
        cyl = surface.Cylinder()
        axis = cyl.Axis()
        a = _xyz(axis.Location())
        d = _canonical(_unit(np.array([axis.Direction().X(), axis.Direction().Y(), axis.Direction().Z()])))
        radial = (point - a) - np.dot(point - a, d) * d
        info.radius = cyl.Radius()
        info.axis_point = a
        info.axis_dir = d
        info.concave = bool(np.dot(normal, radial) < 0)
        info.sweep = abs(umax - umin)  # u is the angle around a cylinder
    return info


def _group_features(faces: list[FaceInfo], mesh: TriMesh, tol: float = 1e-3, axis_tol: float = 1e-6) -> list[Feature]:
    """Merge coaxial cylinder faces of the same radius into one feature; every other face is its own.
    Same means radii and axes within `tol` mm, and axes turned at most `axis_tol` (1 - cosine)."""
    groups = _coaxial_groups(faces, tol, axis_tol)
    tri = mesh.points[mesh.triangles]
    tri_cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # length = 2 x triangle area
    tri_centroid = tri.mean(axis=1)
    by_face = np.argsort(mesh.face_of_triangle, kind="stable")
    bounds = np.searchsorted(mesh.face_of_triangle[by_face], np.arange(len(faces) + 1))

    def triangles_of(group: list[int]) -> np.ndarray:
        """The group's triangles, in order."""
        if len(group) == 1:
            return by_face[bounds[group[0]]:bounds[group[0] + 1]]
        return np.sort(np.concatenate([by_face[bounds[i]:bounds[i + 1]] for i in group]))

    features = []
    for fid, group in enumerate(groups):
        members = [faces[i] for i in group]
        for m in members:
            m.feature = fid
        first = members[0]
        area = sum(m.area for m in members)
        tris = triangles_of(group)
        center, mean_normal = _surface_center_and_normal(tris, tri_cross, tri_centroid)
        if first.kind == "cylinder":
            full = sum(m.sweep for m in members) >= _FULL_TURN
            dia = 2 * first.radius
            if full:
                kind = "hole" if first.concave else "pin"
                t0, t1 = _axial_range(mesh, tris, first.axis_point, first.axis_dir)
                depth, axial_range = t1 - t0, (t0, t1)
                center = first.axis_point + (t0 + t1) / 2 * first.axis_dir
                label = f"{'Hole' if kind == 'hole' else 'Pin'} Ø{_mm(dia)} mm"
            else:
                kind = "fillet" if first.concave else "round"
                depth, axial_range = None, None
                label = f"{'Inside fillet' if kind == 'fillet' else 'Rounded edge'} R{_mm(first.radius)} mm"
            features.append(Feature(fid, kind, group, label, area, diameter=dia, depth=depth,
                                    axis_dir=first.axis_dir, axis_point=first.axis_point,
                                    center=center, mean_normal=mean_normal, axial_range=axial_range))
        elif first.kind == "plane":
            facing = _direction_name(first.normal)
            label = "Flat face" + (f" ({facing})" if facing.startswith(("+", "-")) else "")
            features.append(Feature(fid, "flat", group, label, area, normal=first.normal,
                                    center=center, mean_normal=first.normal))
        else:
            label = {"cone": "Cone face", "sphere": "Sphere face", "torus": "Torus face"}.get(first.kind, "Curved face")
            features.append(Feature(fid, "curved", group, label, area, center=center, mean_normal=mean_normal))

    # Number features that would otherwise share a label, e.g. "Hole Ø5.5 mm #1" and "#2".
    counts: dict[str, int] = {}
    for f in features:
        counts[f.label] = counts.get(f.label, 0) + 1
    seen: dict[str, int] = {}
    for f in features:
        if counts[f.label] > 1:
            seen[f.label] = seen.get(f.label, 0) + 1
            f.label = f"{f.label} #{seen[f.label]}"
    return features


def _coaxial_groups(faces: list[FaceInfo], tol: float = 1e-3, axis_tol: float = 1e-6) -> list[list[int]]:
    """The faces' indices in groups: coaxial cylinder faces of the same radius together (see
    _same_cylinder), every other face on its own."""
    groups: list[list[int]] = []
    # Cylinder groups by their first face's radius (in steps of tol), to compare a face only
    # with the groups that could match: those one step either side.
    by_radius: dict[tuple[bool, int], list[int]] = defaultdict(list)
    for f in faces:
        if f.kind != "cylinder":
            groups.append([f.index])
            continue
        step = math.floor(f.radius / tol)
        near = sorted(g for s in (step - 1, step, step + 1) for g in by_radius.get((f.concave, s), ()))
        for g in near:
            if _same_cylinder(f, faces[groups[g][0]], tol, axis_tol):
                groups[g].append(f.index)
                break
        else:
            by_radius[(f.concave, step)].append(len(groups))
            groups.append([f.index])
    return groups


def _same_cylinder(a: FaceInfo, b: FaceInfo, tol: float = 1e-3, axis_tol: float = 1e-6) -> bool:
    if a.concave != b.concave or abs(a.radius - b.radius) > tol:
        return False
    if abs(abs(float(np.dot(a.axis_dir, b.axis_dir))) - 1.0) > axis_tol:
        return False
    offset = a.axis_point - b.axis_point
    off_axis = offset - np.dot(offset, b.axis_dir) * b.axis_dir
    return float(np.linalg.norm(off_axis)) < tol


def _axial_range(mesh: TriMesh, triangles: np.ndarray, a: np.ndarray, d: np.ndarray) -> tuple[float, float]:
    """How far along the axis these triangles start and end, from a."""
    tris = mesh.triangles[triangles]
    if len(tris) == 0:
        return 0.0, 0.0
    t = (mesh.points[np.unique(tris)] - a) @ d
    return float(t.min()), float(t.max())


def _surface_center_and_normal(triangles: np.ndarray, tri_cross, tri_centroid):
    """A point on these triangles near their middle, and their average outward direction."""
    cross, centroids = tri_cross[triangles], tri_centroid[triangles]
    weights = np.linalg.norm(cross, axis=1)
    middle = (centroids * weights[:, None]).sum(axis=0) / max(weights.sum(), 1e-12)
    # The area-weighted middle can fall in a hole or off a curved surface; use the nearest spot on it.
    on_surface = centroids[np.argmin(np.linalg.norm(centroids - middle, axis=1))]
    total = cross.sum(axis=0)
    norm = float(np.linalg.norm(total))
    mean_normal = total / norm if norm > 1e-6 * weights.sum() else np.zeros(3)
    return on_surface, mean_normal


# ---------------------------------------------------------------- meshing for display

def _triangulate(occ_faces) -> TriMesh:
    points, triangles, owners = [], [], []
    offset = 0
    for index, face in enumerate(occ_faces):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            continue
        trsf = loc.Transformation()
        n, m = tri.NbNodes(), tri.NbTriangles()
        pts = np.empty((n, 3))
        for k in range(n):
            p = tri.Node(k + 1).Transformed(trsf)
            pts[k] = (p.X(), p.Y(), p.Z())
        tr = np.empty((m, 3), dtype=np.int64)
        for k in range(m):
            t = tri.Triangle(k + 1)
            tr[k] = (t.Value(1), t.Value(2), t.Value(3))
        tr -= 1
        if face.Orientation() == TopAbs_REVERSED:
            tr = tr[:, [0, 2, 1]]
        points.append(pts)
        triangles.append(tr + offset)
        owners.append(np.full(m, index, dtype=np.int64))
        offset += n
    if not points:
        raise ValueError("The part could not be meshed for display.")
    return TriMesh(np.vstack(points), np.vstack(triangles), np.concatenate(owners))


def print_mesh(part: Part, linear: float = 0.01, angular: float = 0.1) -> TriMesh:
    """The part's surface in finer triangles than the display mesh, for files that get
    printed: off the true surface by at most `linear` mm, and at most `angular` radians
    around a curve per triangle (a 5.5 mm hole gets about 60 sides instead of 21). Each
    face has its own points, so the ones along face borders still need merging. Each
    triangle knows its CAD face, numbered as in part.faces (a copy of the shape lists its
    faces in the same order). A part read from a mesh is printed as its own triangles."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy

    if part.shape is None:
        return part.mesh

    occ = BRepBuilderAPI_Copy(part.shape.wrapped).Shape()  # meshing writes into the shape: leave the part's alone
    BRepMesh_IncrementalMesh(occ, linear, False, angular, True)
    face_map = _ShapeMap()
    TopExp.MapShapes_s(occ, TopAbs_FACE, face_map)
    return _triangulate([_as_face(face_map.FindKey(i)) for i in range(1, face_map.Extent() + 1)])


def _border_polylines(occ, face_map, faces: list[FaceInfo], lin_tol: float, ang_tol: float) -> list[np.ndarray]:
    """Polylines along edges between different features. Seams and the joins inside a
    split hole are left out, so a hole looks like one smooth surface."""
    edge_map = _EdgeFaceMap()
    TopExp.MapShapesAndAncestors_s(occ, TopAbs_EDGE, TopAbs_FACE, edge_map)
    lines = []
    for i in range(1, edge_map.Extent() + 1):
        edge = _as_edge(edge_map.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        owners = {face_map.FindIndex(s) - 1 for s in edge_map.FindFromIndex(i)}
        if len({faces[o].feature for o in owners if o >= 0}) <= 1:
            continue
        sampler = GCPnts_TangentialDeflection(BRepAdaptor_Curve(edge), ang_tol, lin_tol)
        if sampler.NbPoints() < 2:
            continue
        lines.append(np.array([_xyz(sampler.Value(k)) for k in range(1, sampler.NbPoints() + 1)]))
    return lines


# ---------------------------------------------------------------- small helpers

def _volume(occ_shape) -> float:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(occ_shape, props)
    return abs(props.Mass())


def _xyz(p) -> np.ndarray:
    return np.array([p.X(), p.Y(), p.Z()], dtype=float)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _canonical(d: np.ndarray) -> np.ndarray:
    """Flip a direction so its first clearly non-zero component is positive."""
    for c in d:
        if abs(c) > 1e-9:
            return d if c > 0 else -d
    return d


def _direction_name(d: np.ndarray | None) -> str:
    if d is None:
        return "unknown"
    for axis, name in enumerate("XYZ"):
        if abs(abs(d[axis]) - 1.0) < 1e-6:
            sign = "+" if d[axis] > 0 else "-"
            return f"{sign}{name}"
    return f"({d[0]:.2f}, {d[1]:.2f}, {d[2]:.2f})"


def _mm(x: float | None) -> str:
    if x is None:
        return "?"
    return f"{x:.2f}".rstrip("0").rstrip(".")


# Public names for other modules.
direction_name = _direction_name
format_number = _mm
