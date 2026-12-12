"""Opening part files. Lengths in mm.

- STEP and IGES keep the part's real CAD faces (read with OpenCascade).
- STL, 3MF, OBJ, PLY and AMF hold triangles only, and meshes.py works out the faces. 3MF
  files from Bambu Studio work too, projects and sliced files: only the parts themselves are
  read, not their modifiers, negative parts or support blockers.
- A zip file opens the part files in it.

A file can hold several bodies (and a zip several files): read_bodies lists them, largest
first, to pick from. STL, OBJ and PLY files have no units, so millimeters are assumed.
Fusion's own .f3d files and other CAD programs' own formats are closed and can't be read.
"""

from __future__ import annotations

import contextlib
import html
import io
import re
import struct
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Callable
from xml.etree import ElementTree

import numpy as np

from .geometry import Part, part_from_shape
from .meshes import MeshBody, clean_bodies, mesh_part, unit_notes

CAD_SUFFIXES = (".step", ".stp", ".iges", ".igs")
MESH_SUFFIXES = (".stl", ".3mf", ".obj", ".ply", ".amf")
PART_SUFFIXES = CAD_SUFFIXES + MESH_SUFFIXES + (".zip",)
# Files from programs whose own formats can't be read, and what they are.
CLOSED_SUFFIXES = {
    ".f3d": "Fusion's own .f3d files", ".f3z": "Fusion's own .f3z files", ".smt": "Fusion's .smt files",
    ".sldprt": "SolidWorks files", ".sldasm": "SolidWorks files",
    ".ipt": "Inventor files", ".iam": "Inventor files",
    ".catpart": "CATIA files", ".catproduct": "CATIA files",
    ".prt": "Creo and NX files", ".x_t": "Parasolid files", ".x_b": "Parasolid files",
    ".sat": "ACIS files", ".sab": "ACIS files",
    ".skp": "SketchUp files", ".blend": "Blender files", ".fbx": "FBX files",
}
GCODE_SUFFIXES = (".gcode", ".bgcode")
KINDS = "STEP, IGES, STL, 3MF, OBJ, PLY, AMF or zip"
MAX_BYTES = 2_000_000_000  # files (all the part files in a zip together) bigger than this aren't read

_UNITS = {"micron": 0.001, "millimeter": 1.0, "centimeter": 10.0, "inch": 25.4,
          "foot": 304.8, "feet": 304.8, "meter": 1000.0}


def patterns(suffixes) -> str:
    """File name patterns for a file dialog, like "*.stl *.3mf"."""
    return " ".join(f"*{s}" for s in suffixes)


PART_FILTERS = (f"CAD files ({patterns(CAD_SUFFIXES)})", f"Meshes ({patterns(MESH_SUFFIXES)})", "Zip files (*.zip)")


@dataclass
class Body:
    """One body in a file, to pick from."""
    name: str                  # as listed
    key: str                   # finds it in the file again (saved in projects); "" for a file's only body
    volume: float              # mm^3
    size: np.ndarray           # its bounding box, mm
    make: Callable[[], Part] = field(repr=False)
    problem: str | None = None  # why it can't be opened, if it can't

    def part(self) -> Part:
        return self.make()


def read_bodies(path: str | Path) -> list[Body]:
    """The bodies in a part file (or the part files in a zip), largest first, and last those
    that can't be opened (a surface that isn't closed, say)."""
    path = Path(path)
    suffix = path.suffix.lower()
    check_suffix(path.name)
    if not path.is_file():
        raise ValueError(f"{path.name} wasn't found.")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError(f"{path.name} is too big to open.")
    bodies = _zip_bodies(path) if suffix == ".zip" else _bodies_in(path.name, path, None, path, "")
    bodies.sort(key=lambda b: (b.problem is not None, -b.volume))
    return bodies


def load_part(path: str | Path, body: str | None = None) -> Part:
    """A part from a file: the body with this key (or name), or else the largest."""
    path = Path(path)
    bodies = read_bodies(path)
    if not body:
        return part_of(bodies)
    chosen = next((b for b in bodies if b.key == body), None) or next((b for b in bodies if b.name == body), None)
    if chosen is not None:
        return chosen.part()
    part = bodies[0].part()
    part.notes.append(f"“{body}” wasn't found in {path.name} any more, so its largest body was loaded.")
    return part


def part_of(bodies: list[Body], chosen: Body | None = None) -> Part:
    """The chosen body's part, or else the largest one's, saying the file has more."""
    if chosen is not None:
        return chosen.part()
    part = bodies[0].part()
    if len(bodies) > 1:
        others = len(bodies) - 1
        part.other_bodies = others
        which = "the largest solid one" if any(b.problem for b in bodies) else "the largest one"
        part.notes.append(f"The file has {others} more bod{'y' if others == 1 else 'ies'}. Only {which} was loaded.")
    return part


def check_suffix(name: str) -> None:
    """Raise a ValueError saying why a file can't be opened, if its kind can't."""
    suffix = Path(name).suffix.lower()
    if suffix in PART_SUFFIXES:
        return
    if suffix in CLOSED_SUFFIXES:
        raise ValueError(f"{CLOSED_SUFFIXES[suffix]} can't be read: the format is closed. "
                         "Export the part as STEP (or STL or 3MF) and open that.")
    if suffix in GCODE_SUFFIXES:
        raise ValueError("G-code is the printer's instructions, not a part. Open the 3MF or STL it was sliced from.")
    raise ValueError(f"Can't open {name}: printopt opens {KINDS} files.")


# ---------------------------------------------------------------- bodies

@dataclass
class _Entry:
    own: str                   # its name in the file ("" if it has none)
    volume: float
    size: np.ndarray
    make: Callable[[str, str], Part]  # (part name, key) -> Part
    problem: str | None = None


def _bodies_in(file_name: str, path: Path | None, data: bytes | None, source: Path, prefix: str) -> list[Body]:
    """The bodies in one file, read from `path` or from `data`. Keys start with `prefix`."""
    suffix = Path(file_name).suffix.lower()
    stem = Path(file_name).stem
    if stem.lower().endswith(".gcode"):  # Bambu Studio's sliced files: name.gcode.3mf
        stem = stem[:-6]
    if suffix in CAD_SUFFIXES:
        entries = _cad_entries(suffix, path, data, source)
    else:
        entries = _mesh_entries(suffix, path.read_bytes() if data is None else data, source)
    if not entries:
        raise ValueError(f"No solid bodies found in {file_name}.")
    entries.sort(key=lambda e: -e.volume)
    if len(entries) == 1:
        e = entries[0]
        return [Body(e.own or stem, prefix, e.volume, e.size, partial(e.make, stem, prefix), e.problem)]
    bodies, unnamed, used = [], 0, Counter()
    for e in entries:
        if e.own:
            name = part_name = e.own
        else:
            unnamed += 1
            name = f"Body {unnamed}"
            part_name = f"{stem} {name.lower()}"
        used[name] += 1
        if used[name] > 1:
            name, part_name = f"{name} #{used[name]}", f"{part_name} #{used[name]}"
        key = prefix + name
        bodies.append(Body(name, key, e.volume, e.size, partial(e.make, part_name, key), e.problem))
    return bodies


def _zip_bodies(path: Path) -> list[Body]:
    """The bodies in the part files in a zip, listed as "file: body"."""
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise ValueError(f"{path.name} isn't a zip file that can be read.") from None
    with archive:
        infos = [i for i in archive.infolist() if not i.is_dir() and _part_in_zip(i.filename)]
        if not infos:
            closed = sorted({CLOSED_SUFFIXES[s] for s in (Path(n).suffix.lower() for n in archive.namelist())
                             if s in CLOSED_SUFFIXES})
            if closed:
                raise ValueError(f"{path.name} holds only {' and '.join(closed)}, which can't be read: the format is "
                                 "closed. Export the part as STEP (or STL or 3MF) and open that.")
            raise ValueError(f"{path.name} has no part files in it ({KINDS.replace(' or zip', '')}).")
        if sum(i.file_size for i in infos) > MAX_BYTES:
            raise ValueError(f"The part files in {path.name} are too big to open.")
        bodies, problems = [], []
        for info in infos:
            name = Path(info.filename).name
            try:
                inner = _bodies_in(name, None, archive.read(info), path, f"{info.filename}|")
            except (ValueError, zipfile.BadZipFile) as exc:
                problems.append(f"{name}: {exc}")
                continue
            for body in inner:
                body.name = name if len(inner) == 1 else f"{name}: {body.name}"
            bodies += inner
    if not bodies:
        raise ValueError(f"None of the part files in {path.name} could be opened. {problems[0]}")
    return bodies


def _part_in_zip(name: str) -> bool:
    base = name.rsplit("/", 1)[-1]
    return (Path(name).suffix.lower() in CAD_SUFFIXES + MESH_SUFFIXES and not name.startswith("__MACOSX/")
            and not base.startswith("."))


# ---------------------------------------------------------------- STEP and IGES

def _cad_entries(suffix: str, path: Path | None, data: bytes | None, source: Path) -> list[_Entry]:
    with _on_disk(path, data, suffix) as file:
        shape = _read_step(file) if suffix in (".step", ".stp") else _read_iges(file)
    entries = []
    for own, solid in _named_solids(shape):
        box = solid.bounding_box()
        entries.append(_Entry(own, float(solid.volume), np.array([box.size.X, box.size.Y, box.size.Z]),
                              partial(_cad_part, solid, source)))
    if not entries:
        raise ValueError("No solid bodies found. Export the part from your CAD program as a solid body, not a surface.")
    return entries


def _cad_part(solid, source: Path, name: str, key: str) -> Part:
    part = part_from_shape(solid, name=name, source=source)
    part.body = key or None
    return part


@contextlib.contextmanager
def _on_disk(path: Path | None, data: bytes | None, suffix: str):
    """The file's path, written to a temporary file first if it's only in memory (from a zip)."""
    if path is not None:
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="printopt-") as folder:
        file = Path(folder) / f"part{suffix}"
        file.write_bytes(data)
        yield file


def _read_step(file: Path):
    from build123d import import_step

    return import_step(str(file))


def _read_iges(file: Path):
    """An IGES file as a build123d shape. Loose surfaces are sewn together into solids."""
    from build123d import Compound
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.IFSelect import IFSelect_ReturnStatus
    from OCP.IGESControl import IGESControl_Reader
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.TopAbs import TopAbs_SHELL, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Compound
    from OCP.BRep import BRep_Builder

    reader = IGESControl_Reader()
    if reader.ReadFile(str(file)) != IFSelect_ReturnStatus.IFSelect_RetDone:
        raise ValueError("The IGES file couldn't be read.")
    reader.TransferRoots()
    shape = reader.OneShape()
    if TopExp_Explorer(shape, TopAbs_SOLID).More():
        return Compound(shape)
    sewing = BRepBuilderAPI_Sewing(1e-3)
    sewing.Add(shape)
    sewing.Perform()
    sewn = sewing.SewedShape()
    compound = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(compound)
    shells = TopExp_Explorer(sewn, TopAbs_SHELL)
    while shells.More():
        as_shell = getattr(TopoDS, "Shell_s", None) or TopoDS.Shell
        maker = BRepBuilderAPI_MakeSolid(as_shell(shells.Current()))
        if maker.IsDone():
            fix = ShapeFix_Solid(maker.Solid())
            fix.Perform()
            builder.Add(compound, fix.Solid())
        shells.Next()
    return Compound(compound)


def _named_solids(shape) -> list[tuple[str, object]]:
    """The solids in a shape with their names from the file (build123d keeps a STEP file's
    names on the children of what it reads); "" where there's none."""
    from build123d import Solid

    found: list[tuple[str, object]] = []

    def walk(node, inherited: str, top: bool) -> None:
        own = getattr(node, "label", "") or ""
        label = own or inherited
        children = list(getattr(node, "children", ()) or ())
        if children:
            for child in children:
                walk(child, "" if top else label, False)
        elif isinstance(node, Solid):
            found.append(("" if top else label, node))
        else:
            for solid in node.solids():
                found.append(("" if top else label, solid))

    walk(shape, "", True)
    solids = list(shape.solids())
    if len(found) != len(solids):  # names couldn't be matched up: go without them
        found = [("", s) for s in solids]
    return [(name, s) for name, s in found if s.volume > 1e-9]


# ---------------------------------------------------------------- meshes

def _mesh_entries(suffix: str, data: bytes, source: Path) -> list[_Entry]:
    if suffix == ".stl":
        soups, notes, units = [("", _read_stl(data))], [], False
    elif suffix == ".obj":
        soups, notes, units = _read_obj(data), [], False
    elif suffix == ".ply":
        soups, notes, units = [("", _read_ply(data))], [], False
    elif suffix == ".amf":
        soups, notes, units = _read_amf(data), [], True
    else:
        soups, notes = _read_3mf(data)
        units = True
    entries, problem = [], None
    for name, corners in soups:
        try:
            bodies = clean_bodies(corners)
        except ValueError as exc:
            problem = exc
            continue
        for k, body in enumerate(bodies, start=1):
            own = name if len(bodies) == 1 else (f"{name}, piece {k}" if name else "")
            extra = list(notes) + ([] if units else unit_notes(body.size))
            entries.append(_Entry(own, body.volume, body.size, partial(_mesh_part, body, source, extra), body.problem))
    if not entries and problem is not None:
        raise problem
    return entries


def _mesh_part(body: MeshBody, source: Path, notes: list[str], name: str, key: str) -> Part:
    return mesh_part(body, name, source=source, key=key or None, notes=notes)


_STL_RECORD = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("extra", "<u2")])


def _read_stl(data: bytes) -> np.ndarray:
    """An STL file's triangles (binary or text) as (m, 3, 3) corners."""
    if len(data) >= 84:
        count = int.from_bytes(data[80:84], "little")
        exact = 84 + 50 * count == len(data)
        if exact or (count and 84 + 50 * count <= len(data) and not data[:5].lower() == b"solid"):
            return np.frombuffer(data, dtype=_STL_RECORD, count=count, offset=84)["corners"].astype(np.float64)
    found = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data, re.IGNORECASE)
    if not found or len(found) % 3:
        raise ValueError("The STL file couldn't be read.")
    return _floats(found).reshape(-1, 3, 3)


def _floats(rows) -> np.ndarray:
    try:
        return np.array(rows, dtype="S").astype(np.float64)
    except ValueError:
        raise ValueError("The file has numbers that couldn't be read.") from None


def _read_obj(data: bytes) -> list[tuple[str, np.ndarray]]:
    """An OBJ file's objects ("o" lines), each as (name, corners)."""
    vertices: list[list[bytes]] = []
    objects: list[tuple[str, list[tuple[int, int, int]]]] = []
    name, faces = "", []
    for line in data.splitlines():
        words = line.split()
        if not words:
            continue
        tag = words[0]
        if tag == b"v":
            if len(words) < 4:
                raise ValueError("The OBJ file has a corner without three coordinates.")
            vertices.append(words[1:4])
        elif tag == b"f":
            refs = []
            for word in words[1:]:
                i = int(word.split(b"/")[0])
                refs.append(i - 1 if i > 0 else len(vertices) + i)
            faces += [(refs[0], refs[k], refs[k + 1]) for k in range(1, len(refs) - 1)]
        elif tag == b"o":
            if faces:
                objects.append((name, faces))
            name, faces = b" ".join(words[1:]).decode("utf-8", "replace"), []
    if faces:
        objects.append((name, faces))
    if not vertices or not objects:
        raise ValueError("The OBJ file has no faces in it.")
    points = _floats(vertices)
    soups = []
    for name, faces in objects:
        t = np.array(faces, dtype=np.int64)
        if t.min() < 0 or t.max() >= len(points):
            raise ValueError("The OBJ file's faces use corners it doesn't have.")
        soups.append((name, points[t]))
    return [("", soups[0][1])] if len(soups) == 1 else soups


_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
              "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
              "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def _read_ply(data: bytes) -> np.ndarray:
    """A PLY file's faces (text or binary) as triangle corners."""
    end = data.find(b"end_header")
    if not data.startswith(b"ply") or end < 0:
        raise ValueError("The PLY file couldn't be read.")
    start = data.index(b"\n", end) + 1
    fmt, elements = None, []
    for line in data[:end].decode("ascii", "replace").splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "format":
            fmt = words[1]
        elif words[0] == "element":
            elements.append((words[1], int(words[2]), []))
        elif words[0] == "property" and elements:
            if words[1] == "list":
                elements[-1][2].append((words[4], words[2], words[3]))
            else:
                elements[-1][2].append((words[2], None, words[1]))
    try:
        if fmt == "ascii":
            points, faces = _ply_text(data[start:], elements)
        elif fmt in ("binary_little_endian", "binary_big_endian"):
            points, faces = _ply_binary(data, start, elements, "<" if fmt == "binary_little_endian" else ">")
        else:
            raise ValueError
    except (ValueError, KeyError, IndexError, struct.error):
        raise ValueError("The PLY file couldn't be read.") from None
    if points is None or not faces:
        raise ValueError("The PLY file has no faces in it.")
    t = np.array([(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)], dtype=np.int64)
    if t.min() < 0 or t.max() >= len(points):
        raise ValueError("The PLY file's faces use corners it doesn't have.")
    return points[t]


def _ply_text(text: bytes, elements):
    lines = text.splitlines()
    at, points, faces = 0, None, []
    for name, count, props in elements:
        rows = lines[at:at + count]
        at += count
        if name == "vertex":
            names = [p[0] for p in props]
            pick = [names.index(c) for c in ("x", "y", "z")]
            points = _floats([[row.split()[i] for i in pick] for row in rows])
        elif name == "face":
            for row in rows:
                values, pos = row.split(), 0
                for prop, count_type, _ in props:
                    if count_type is None:
                        pos += 1
                        continue
                    n = int(values[pos])
                    if prop in ("vertex_indices", "vertex_index"):
                        faces.append([int(v) for v in values[pos + 1:pos + 1 + n]])
                    pos += 1 + n
    return points, faces


def _ply_binary(data: bytes, offset: int, elements, endian: str):
    points, faces = None, []
    for name, count, props in elements:
        if all(p[1] is None for p in props):
            dtype = np.dtype([(p[0], endian + _PLY_TYPES[p[2]]) for p in props])
            block = np.frombuffer(data, dtype=dtype, count=count, offset=offset)
            offset += count * dtype.itemsize
            if name == "vertex":
                points = np.stack([block[c].astype(np.float64) for c in ("x", "y", "z")], axis=1)
            continue
        # Most files hold only triangles: read them all at once, if every list has three.
        fields = []
        for prop, count_type, item_type in props:
            if count_type is None:
                fields.append((prop, endian + _PLY_TYPES[item_type]))
            else:
                fields += [(prop + " count", endian + _PLY_TYPES[count_type]), (prop, endian + _PLY_TYPES[item_type], (3,))]
        dtype = np.dtype(fields)
        lists = [p[0] for p in props if p[1] is not None]
        if offset + count * dtype.itemsize <= len(data):
            block = np.frombuffer(data, dtype=dtype, count=count, offset=offset)
            if all((block[p + " count"] == 3).all() for p in lists):
                offset += count * dtype.itemsize
                if name == "face":
                    index = next(p for p in lists if p in ("vertex_indices", "vertex_index"))
                    faces = block[index].astype(np.int64).tolist()
                continue
        rows = []
        for _ in range(count):  # one by one
            row = None
            for prop, count_type, item_type in props:
                if count_type is None:
                    offset += np.dtype(_PLY_TYPES[item_type]).itemsize
                    continue
                n_type = np.dtype(endian + _PLY_TYPES[count_type])
                n = int(np.frombuffer(data, n_type, 1, offset)[0])
                offset += n_type.itemsize
                i_type = np.dtype(endian + _PLY_TYPES[item_type])
                values = np.frombuffer(data, i_type, n, offset)
                offset += n * i_type.itemsize
                if prop in ("vertex_indices", "vertex_index"):
                    row = values.astype(np.int64).tolist()
            rows.append(row)
        if name == "face":
            faces = [r for r in rows if r]
    return points, faces


def _xml(data: bytes) -> ElementTree.Element:
    """Parsed XML. Files with entities or a DOCTYPE are refused: part files never need them,
    and they can be made to blow up when expanded."""
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise ValueError("The file has XML that printopt doesn't read (a DOCTYPE).")
    try:
        return ElementTree.fromstring(data)
    except ElementTree.ParseError:
        raise ValueError("The file's XML couldn't be read.") from None


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _read_amf(data: bytes) -> list[tuple[str, np.ndarray]]:
    """An AMF file's objects (it may be zipped), each as (name, corners)."""
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = [n for n in archive.namelist() if not n.endswith("/")]
            data = archive.read(next((n for n in names if n.lower().endswith(".amf")), names[0]))
    root = _xml(data)
    scale = _UNITS.get((root.get("unit") or "millimeter").lower(), 1.0)
    soups = []
    for obj in root:
        if _local(obj.tag) != "object":
            continue
        name = next(((m.text or "").strip() for m in obj if _local(m.tag) == "metadata" and m.get("type") == "name"), "")
        points, triangles = [], []
        for element in obj.iter():
            tag = _local(element.tag)
            if tag == "coordinates":
                values = {_local(c.tag): c.text for c in element}
                points.append([float(values[c]) for c in "xyz"])
            elif tag == "triangle":
                values = {_local(c.tag): c.text for c in element}
                triangles.append([int(values[c]) for c in ("v1", "v2", "v3")])
        if points and triangles:
            p, t = np.array(points) * scale, np.array(triangles, dtype=np.int64)
            if t.min() < 0 or t.max() >= len(p):
                raise ValueError("The AMF file's triangles use corners it doesn't have.")
            soups.append((name or f"Object {obj.get('id')}", p[t]))
    if not soups:
        raise ValueError("The AMF file has no objects in it.")
    return [("", soups[0][1])] if len(soups) == 1 else soups


# ---------------------------------------------------------------- 3MF

_ATTR = re.compile(rb'([\w:.-]+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')')
_OBJECT_BLOCK = re.compile(rb"<(?:[\w.-]+:)?object\b([^>]*)>(.*?)</(?:[\w.-]+:)?object\s*>", re.S)
_VERTEX_TAG = re.compile(rb"<(?:[\w.-]+:)?vertex\b([^>]*)>")
_TRIANGLE_TAG = re.compile(rb"<(?:[\w.-]+:)?triangle\b([^>]*)>")
_VERTEX = re.compile(rb'<(?:[\w.-]+:)?vertex\s+x\s*=\s*"([^"]*)"\s+y\s*=\s*"([^"]*)"\s+z\s*=\s*"([^"]*)"')
_TRIANGLE = re.compile(rb'<(?:[\w.-]+:)?triangle\s+v1\s*=\s*"(\d+)"\s+v2\s*=\s*"(\d+)"\s+v3\s*=\s*"(\d+)"')
_COMPONENT = re.compile(rb"<(?:[\w.-]+:)?component\b([^>]*)>")
_ITEM = re.compile(rb"<(?:[\w.-]+:)?item\b([^>]*)>")
_BUILD = re.compile(rb"<(?:[\w.-]+:)?build\b[^>]*>(.*?)</(?:[\w.-]+:)?build\s*>", re.S)
_MODEL = re.compile(rb"<(?:[\w.-]+:)?model\b([^>]*)>")
_PART_KINDS = {"modifier_part": "modifier", "negative_part": "negative part", "support_blocker": "support blocker",
               "support_enforcer": "support enforcer", "other": "modifier"}


def _attrs(text: bytes) -> dict[str, str]:
    """XML attributes, without their namespace prefixes."""
    return {name.decode().rsplit(":", 1)[-1]: html.unescape((a or b).decode("utf-8", "replace"))
            for name, a, b in _ATTR.findall(text)}


@dataclass
class _Object:
    kind: str
    name: str
    mesh: tuple[np.ndarray, np.ndarray] | None = None
    components: list[tuple[str, str | None, np.ndarray]] = field(default_factory=list)  # (object id, path, transform)


@dataclass
class _Model:
    scale: float
    objects: dict[str, _Object]
    items: list[tuple[str, str | None, np.ndarray]]


def _read_3mf(data: bytes) -> tuple[list[tuple[str, np.ndarray]], list[str]]:
    """The parts a 3MF file prints (its build items), each as (name, corners), and notes."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ValueError("The 3MF file couldn't be read: it isn't a zip file.") from None
    with archive:
        names = set(archive.namelist())
        if sum(i.file_size for i in archive.infolist()) > MAX_BYTES:
            raise ValueError("The 3MF file is too big to open.")
        root_path = _root_model(archive, names)
        models: dict[str, _Model] = {}

        def model(path: str) -> _Model:
            path = path.lstrip("/")
            if path not in models:
                if path not in names:
                    raise ValueError(f"The 3MF file is missing {path}.")
                models[path] = _parse_model(archive.read(path))
            return models[path]

        object_names, subtypes = _bambu_settings(archive, names)
        root = model(root_path)
        items = root.items or [(oid, None, np.eye(4)) for oid, obj in root.objects.items() if obj.kind == "model"]
        soups, left_out, used = [], Counter(), Counter()
        for oid, path, transform in items:
            where = (path or root_path).lstrip("/")
            obj = model(where).objects.get(oid)
            if obj is None or obj.kind not in ("model", "solidsupport"):
                continue
            pieces = _resolved(model, where, oid, transform, oid, subtypes, left_out, 0)
            if not pieces:
                continue
            name = object_names.get(oid) or obj.name or f"Object {oid}"
            used[name] += 1
            if used[name] > 1:
                name = f"{name} #{used[name]}"
            soups.append((name, np.vstack(pieces) * root.scale))
    if not soups:
        raise ValueError("The 3MF file has no parts in it.")
    notes = []
    if left_out:
        kinds = [f"{n} {kind}{'' if n == 1 else 's'}" for kind, n in left_out.items()]
        notes.append(f"Left out {' and '.join(kinds)} that came with it: only the part itself is read.")
    if len(soups) == 1:
        soups = [("", soups[0][1])]
    return soups, notes


def _root_model(archive: zipfile.ZipFile, names: set[str]) -> str:
    """The 3MF file's main model, as its relationships say (usually 3D/3dmodel.model)."""
    if "_rels/.rels" in names:
        for tag in re.findall(rb"<(?:[\w.-]+:)?Relationship\b([^>]*)>", archive.read("_rels/.rels")):
            attrs = _attrs(tag)
            if attrs.get("Type", "").endswith("/3dmodel") and attrs.get("Target"):
                return attrs["Target"].lstrip("/")
    return "3D/3dmodel.model"


def _bambu_settings(archive: zipfile.ZipFile, names: set[str]) -> tuple[dict[str, str], dict[tuple[str, str], str]]:
    """Object names and each part's kind (normal_part, modifier_part...) from Bambu Studio's
    model_settings.config, if the file has one."""
    if "Metadata/model_settings.config" not in names:
        return {}, {}
    try:
        config = _xml(archive.read("Metadata/model_settings.config"))
    except ValueError:
        return {}, {}
    object_names, subtypes = {}, {}
    for obj in config.iter("object"):
        oid = obj.get("id")
        for meta in obj.findall("metadata"):
            if meta.get("key") == "name" and meta.get("value"):
                object_names[oid] = meta.get("value")
        for part in obj.findall("part"):
            subtypes[(oid, part.get("id"))] = part.get("subtype") or "normal_part"
    return object_names, subtypes


def _resolved(model, path: str, oid: str, transform: np.ndarray, top: str, subtypes, left_out: Counter,
              depth: int) -> list[np.ndarray]:
    """The triangle corners of an object, its components' included, placed by `transform`."""
    if depth > 16:
        raise ValueError("The 3MF file's objects are made of each other in a loop.")
    obj = model(path).objects.get(oid)
    if obj is None:
        return []
    if obj.mesh is not None:
        points, triangles = obj.mesh
        placed = points @ transform[:3, :3].T + transform[:3, 3]
        return [placed[triangles]]
    pieces = []
    for child_id, child_path, child_transform in obj.components:
        where = (child_path or path).lstrip("/")
        child = model(where).objects.get(child_id)
        if child is None:
            continue
        subtype = subtypes.get((top, child_id), "normal_part") if depth == 0 else "normal_part"
        if subtype != "normal_part":
            left_out[_PART_KINDS.get(subtype, "modifier")] += 1
            continue
        if child.kind not in ("model", "solidsupport"):
            left_out[_PART_KINDS.get(child.kind, "modifier")] += 1
            continue
        pieces += _resolved(model, where, child_id, transform @ child_transform, top, subtypes, left_out, depth + 1)
    return pieces


def _parse_model(xml: bytes) -> _Model:
    """A 3MF model file: its objects (meshes or components) and build items."""
    if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
        raise ValueError("The 3MF file has XML that printopt doesn't read (a DOCTYPE).")
    head = _MODEL.search(xml)
    unit = _attrs(head.group(1)).get("unit", "millimeter") if head else "millimeter"
    objects = {}
    for match in _OBJECT_BLOCK.finditer(xml):
        attrs = _attrs(match.group(1))
        content = match.group(2)
        obj = _Object(attrs.get("type", "model"), attrs.get("name", ""))
        if b"vertex" in content:
            obj.mesh = _mesh_of(content)
        for tag in _COMPONENT.findall(content):
            a = _attrs(tag)
            if "objectid" in a:
                obj.components.append((a["objectid"], a.get("path"), _transform(a.get("transform"))))
        objects[attrs.get("id", "")] = obj
    items = []
    build = _BUILD.search(xml)
    if build:
        for tag in _ITEM.findall(build.group(1)):
            a = _attrs(tag)
            if "objectid" in a and a.get("printable", "1") != "0":
                items.append((a["objectid"], a.get("path"), _transform(a.get("transform"))))
    return _Model(_UNITS.get(unit.lower(), 1.0), objects, items)


def _mesh_of(content: bytes) -> tuple[np.ndarray, np.ndarray]:
    """An object's points and triangles. Quick when the attributes come in the usual order."""
    vertices = _VERTEX.findall(content)
    if len(vertices) != len(_VERTEX_TAG.findall(content)):
        vertices = [(a.get("x"), a.get("y"), a.get("z")) for a in map(_attrs, _VERTEX_TAG.findall(content))]
        vertices = [[v.encode() for v in row] for row in vertices]
    triangles = _TRIANGLE.findall(content)
    if len(triangles) != len(_TRIANGLE_TAG.findall(content)):
        triangles = [(a.get("v1"), a.get("v2"), a.get("v3")) for a in map(_attrs, _TRIANGLE_TAG.findall(content))]
    if not vertices or not triangles:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    points = _floats(vertices).reshape(-1, 3)
    try:
        t = np.array(triangles, dtype="S").astype(np.int64).reshape(-1, 3)
    except (ValueError, TypeError):
        raise ValueError("The 3MF file has triangles that couldn't be read.") from None
    if t.min() < 0 or t.max() >= len(points):
        raise ValueError("The 3MF file's triangles use corners it doesn't have.")
    return points, t


def _transform(text: str | None) -> np.ndarray:
    """A 3MF transform ("m00 m01 m02 m10 ... m32", for points as rows) as a 4 x 4 matrix for
    points as columns."""
    matrix = np.eye(4)
    if text:
        values = [float(v) for v in text.split()]
        if len(values) == 12:
            matrix[:3, :3] = np.array(values[:9]).reshape(3, 3).T
            matrix[:3, 3] = values[9:]
    return matrix
