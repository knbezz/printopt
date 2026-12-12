"""Opening part files: every format, files with several parts, zips and projects that point
into them."""

import math
import re
import zipfile

import numpy as np
import pytest
from build123d import Box, Compound, Pos, export_step

from printopt import samples
from printopt.formats import check_suffix, load_part, read_bodies
from printopt.geometry import part_from_shape, print_mesh
from printopt.output import write_3mf, write_stl
from printopt.project import Setup, Support, read_project, save_project, setup_from_project

MESHING = (0.1, math.radians(20))


@pytest.fixture(scope="module")
def bracket():
    return part_from_shape(samples.bracket(), name="bracket")


@pytest.fixture(scope="module")
def clevis():
    return part_from_shape(samples.clevis(), name="clevis")


@pytest.fixture(scope="module")
def bracket_mesh(bracket):
    return print_mesh(bracket, *MESHING)


@pytest.fixture(scope="module")
def clevis_mesh(clevis):
    return print_mesh(clevis, *MESHING)


def box_mesh(box):
    return print_mesh(part_from_shape(box, name="box"), *MESHING)


def like_bracket(part, bracket):
    """It has the bracket's holes, fillet and volume."""
    assert sorted(h.diameter for h in part.features_of_kind("hole")) == pytest.approx([5.5, 5.5, 6.5], abs=1e-3)
    assert len(part.features_of_kind("fillet")) == 1
    assert len(part.features_of_kind("flat")) == 8
    assert part.volume == pytest.approx(bracket.volume, rel=2e-3)


# ------------------------------------------------------------------ meshes

def test_binary_and_text_stl(tmp_path, bracket, bracket_mesh):
    binary = tmp_path / "bracket.stl"
    write_stl(binary, bracket_mesh.points, bracket_mesh.triangles, "bracket")
    text = tmp_path / "bracket text.stl"
    lines = ["solid bracket"]
    for tri in bracket_mesh.points[bracket_mesh.triangles]:
        lines += ["  facet normal 0 0 0", "    outer loop"]
        lines += [f"      vertex {x:.9g} {y:.9g} {z:.9g}" for x, y, z in tri]
        lines += ["    endloop", "  endfacet"]
    text.write_text("\n".join(lines + ["endsolid bracket"]))
    for path in (binary, text):
        part = load_part(path)
        like_bracket(part, bracket)
        assert part.name == path.stem and part.source == path and part.from_mesh
        assert part.notes == []


def test_printopts_own_3mf_opens_without_its_spots(tmp_path, bracket, bracket_mesh):
    spot = box_mesh(Pos(30, 20, 2.5) * Box(4, 4, 4))
    path = tmp_path / "bracket.3mf"
    write_3mf(path, bracket_mesh.points, bracket_mesh.triangles, "bracket",
              modifiers=[(spot.points, spot.triangles, "Spot 1", {"sparse_infill_density": "50%"})])
    bodies = read_bodies(path)
    assert len(bodies) == 1
    part = bodies[0].part()
    like_bracket(part, bracket)
    assert part.notes == ["Left out 1 modifier that came with it: only the part itself is read."]


def project_3mf(path, objects, unit="millimeter"):
    """A 3MF file laid out as Bambu Studio saves projects: each object is made of parts
    (components) whose meshes are in files of their own under 3D/Objects, and
    model_settings.config names the objects and says which parts are modifiers.
    `objects`: (name, [(mesh, subtype, transform)], placement) for each."""
    def mesh_xml(mesh):
        vertices = "".join(f'<vertex x="{x:.9g}" y="{y:.9g}" z="{z:.9g}"/>' for x, y, z in mesh.points)
        triangles = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in mesh.triangles)
        return f"<mesh><vertices>{vertices}</vertices><triangles>{triangles}</triangles></mesh>"

    head = ('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="{unit}" xmlns="http://schemas.microsoft.com/'
            '3dmanufacturing/core/2015/02" xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06">')
    files, top_objects, items, config = {}, [], [], ['<?xml version="1.0" encoding="UTF-8"?>\n<config>']
    next_id = 1
    for k, (name, parts, placement) in enumerate(objects, start=1):
        inner, components, config_parts = [], [], []
        for mesh, subtype, transform in parts:
            kind = "model" if subtype == "normal_part" else "other"
            inner.append(f'<object id="{next_id}" type="{kind}">{mesh_xml(mesh)}</object>')
            components.append(f'<component p:path="/3D/Objects/object_{k}.model" objectid="{next_id}" transform="{transform}"/>')
            config_parts.append(f'<part id="{next_id}" subtype="{subtype}"><metadata key="name" value="p"/></part>')
            next_id += 1
        files[f"3D/Objects/object_{k}.model"] = head.format(unit=unit) + "<resources>" + "".join(inner) + "</resources><build/></model>"
        top_objects.append(f'<object id="{next_id}" type="model"><components>{"".join(components)}</components></object>')
        items.append(f'<item objectid="{next_id}" transform="{placement}" printable="1"/>')
        config.append(f'<object id="{next_id}"><metadata key="name" value="{name}"/>{"".join(config_parts)}</object>')
        next_id += 1
    files["3D/3dmodel.model"] = (head.format(unit=unit) + "<resources>" + "".join(top_objects) + "</resources><build>"
                                 + "".join(items) + "</build></model>")
    files["Metadata/model_settings.config"] = "".join(config) + "</config>"
    files["_rels/.rels"] = ('<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/'
                            'package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://'
                            'schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return path


SAME = "1 0 0 0 1 0 0 0 1 0 0 0"
TURNED = "0 1 0 -1 0 0 0 0 1 0 0 0"  # a quarter turn about z


def test_a_bambu_studio_project_with_a_plate_of_parts(tmp_path, bracket, bracket_mesh, clevis_mesh):
    spot = box_mesh(Box(4, 4, 4))
    path = project_3mf(tmp_path / "plate.3mf", [
        ("Clevis", [(clevis_mesh, "normal_part", SAME)], "1 0 0 0 1 0 0 0 1 80 128 10"),
        ("Bracket", [(bracket_mesh, "normal_part", TURNED), (spot, "modifier_part", SAME)], "1 0 0 0 1 0 0 0 1 128 128 2.5"),
    ])
    bodies = read_bodies(path)
    assert [b.name for b in bodies] == ["Bracket", "Clevis"]  # largest first
    part = bodies[0].part()
    like_bracket(part, bracket)
    assert part.name == "Bracket" and part.body == "Bracket"
    assert part.size == pytest.approx(bracket.size[[1, 0, 2]], abs=1e-6)  # turned a quarter
    assert "Left out 1 modifier" in part.notes[0]
    assert bodies[1].part().name == "Clevis"


def test_3mf_units_are_turned_into_mm(tmp_path):
    path = project_3mf(tmp_path / "inch.3mf", [("Box", [(box_mesh(Box(1, 2, 3)), "normal_part", SAME)], SAME)],
                       unit="inch")
    part = load_part(path)
    assert part.size == pytest.approx([25.4, 50.8, 76.2])
    assert part.notes == []  # it said what its units are


def test_a_3mf_with_xml_entities_is_refused(tmp_path, bracket_mesh):
    path = tmp_path / "bracket.3mf"
    write_3mf(path, bracket_mesh.points, bracket_mesh.triangles, "bracket")
    with zipfile.ZipFile(path) as archive:
        files = {n: archive.read(n) for n in archive.namelist()}
    files["3D/3dmodel.model"] = files["3D/3dmodel.model"].replace(
        b"<model", b'<!DOCTYPE model [<!ENTITY a "aaaa">]>\n<model', 1)
    bad = tmp_path / "bad.3mf"
    with zipfile.ZipFile(bad, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="DOCTYPE"):
        read_bodies(bad)


def write_obj(path, objects):
    """An OBJ file with an "o" object for each (name, mesh), faces counted from the end."""
    lines, count = [], 0
    for name, mesh in objects:
        lines.append(f"o {name}")
        lines += [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in mesh.points]
        n = len(mesh.points)
        lines += [f"f {a - n}/1 {b - n}/1 {c - n}/1" for a, b, c in mesh.triangles]
        count += n
    path.write_text("\n".join(lines) + "\n")
    return path


def test_obj_objects_are_parts_to_pick_from(tmp_path, bracket, bracket_mesh):
    small = box_mesh(Pos(100, 0, 0) * Box(10, 10, 10))
    path = write_obj(tmp_path / "two.obj", [("Little box", small), ("My bracket", bracket_mesh)])
    bodies = read_bodies(path)
    assert [b.name for b in bodies] == ["My bracket", "Little box"]
    like_bracket(bodies[0].part(), bracket)
    assert bodies[1].part().notes == []


def test_obj_faces_with_four_corners(tmp_path):
    path = tmp_path / "cube.obj"
    path.write_text("v 0 0 0\nv 10 0 0\nv 10 10 0\nv 0 10 0\nv 0 0 10\nv 10 0 10\nv 10 10 10\nv 0 10 10\n"
                    "f 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n")
    part = load_part(path)
    assert part.volume == pytest.approx(1000)
    assert len(part.features_of_kind("flat")) == 6


@pytest.mark.parametrize("binary", [False, True])
def test_ply(tmp_path, bracket, bracket_mesh, binary):
    points, triangles = bracket_mesh.points, bracket_mesh.triangles
    head = (f"ply\nformat {'binary_little_endian' if binary else 'ascii'} 1.0\ncomment made by a test\n"
            f"element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n"
            f"element face {len(triangles)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
    if binary:
        faces = np.zeros(len(triangles), dtype=[("n", "u1"), ("v", "<i4", (3,))])
        faces["n"], faces["v"] = 3, triangles
        body = points.astype("<f4").tobytes() + faces.tobytes()
    else:
        body = ("\n".join(f"{x:.9g} {y:.9g} {z:.9g}" for x, y, z in points) + "\n"
                + "\n".join(f"3 {a} {b} {c}" for a, b, c in triangles) + "\n").encode()
    path = tmp_path / "bracket.ply"
    path.write_bytes(head + body)
    like_bracket(load_part(path), bracket)


def amf(mesh, unit="millimeter", name="Bracket") -> bytes:
    vertices = "".join(f"<vertex><coordinates><x>{x:.9g}</x><y>{y:.9g}</y><z>{z:.9g}</z></coordinates></vertex>"
                       for x, y, z in mesh.points)
    triangles = "".join(f"<triangle><v1>{a}</v1><v2>{b}</v2><v3>{c}</v3></triangle>" for a, b, c in mesh.triangles)
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n<amf unit="{unit}"><object id="0"><metadata type="name">{name}'
            f"</metadata><mesh><vertices>{vertices}</vertices><volume>{triangles}</volume></mesh></object></amf>").encode()


def test_amf_plain_and_zipped(tmp_path, bracket, bracket_mesh):
    plain = tmp_path / "bracket.amf"
    plain.write_bytes(amf(bracket_mesh))
    zipped = tmp_path / "zipped.amf"
    with zipfile.ZipFile(zipped, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("zipped.amf", amf(bracket_mesh))
    for path in (plain, zipped):
        like_bracket(load_part(path), bracket)


# ------------------------------------------------------------------ CAD files

def test_iges_keeps_the_cad_faces(tmp_path, bracket):
    from OCP.IGESControl import IGESControl_Writer

    path = tmp_path / "bracket.igs"
    writer = IGESControl_Writer("MM", 1)  # 1: solids, not loose surfaces
    writer.AddShape(samples.bracket().wrapped)
    writer.ComputeModel()
    assert writer.Write(str(path))
    part = load_part(path)
    assert not part.from_mesh and part.shape is not None
    like_bracket(part, bracket)
    assert len(part.faces) == len(bracket.faces)


def test_a_step_file_with_several_bodies(tmp_path, bracket, clevis):
    shaped = samples.bracket()
    shaped.label = "Bracket"
    other = Pos(100, 0, 0) * samples.clevis()
    other.label = "Clevis"
    path = tmp_path / "assembly.step"
    export_step(Compound(children=[other, shaped]), str(path))

    bodies = read_bodies(path)
    assert [(b.name, b.key) for b in bodies] == [("Bracket", "Bracket"), ("Clevis", "Clevis")]
    assert bodies[1].volume == pytest.approx(clevis.volume, rel=1e-6)

    largest = load_part(path)
    assert largest.name == "Bracket" and largest.other_bodies == 1
    assert largest.notes == ["The file has 1 more body. Only the largest one was loaded."]
    picked = load_part(path, "Clevis")
    assert picked.name == "Clevis" and picked.body == "Clevis" and picked.notes == []
    assert picked.volume == pytest.approx(clevis.volume, rel=1e-6)
    gone = load_part(path, "Hinge")
    assert gone.name == "Bracket" and "“Hinge” wasn't found" in gone.notes[0]


def test_bodies_without_names_are_numbered(tmp_path):
    path = tmp_path / "blocks.step"
    export_step(Compound([Box(10, 10, 10), Pos(30, 0, 0) * Box(20, 10, 10)]), str(path))
    bodies = read_bodies(path)
    assert [b.name for b in bodies] == ["Body 1", "Body 2"]
    assert bodies[0].part().name == "blocks body 1"
    assert bodies[0].volume == pytest.approx(2000)


def test_separate_pieces_in_one_stl_are_parts_to_pick_from(tmp_path):
    a, b = box_mesh(Box(20, 20, 10)), box_mesh(Pos(50, 0, 0) * Box(10, 10, 10))
    path = tmp_path / "boxes.stl"
    write_stl(path, np.vstack([b.points, a.points]), np.vstack([b.triangles, a.triangles + len(b.points)]), "boxes")
    bodies = read_bodies(path)
    assert [b.name for b in bodies] == ["Body 1", "Body 2"]
    assert [b.volume for b in bodies] == pytest.approx([4000, 1000])
    part = load_part(path)
    assert part.name == "boxes body 1" and part.notes == ["The file has 1 more body. Only the largest one was loaded."]


def test_a_piece_that_isnt_a_solid_comes_last(tmp_path):
    big = box_mesh(Box(40, 40, 20))
    c = big.points[big.triangles]
    normals = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    open_box = big.triangles[normals[:, 2] < 0.5 * np.linalg.norm(normals, axis=1)]  # its top left off
    small = box_mesh(Pos(60, 0, 0) * Box(10, 10, 10))
    path = tmp_path / "mixed.stl"
    write_stl(path, np.vstack([big.points, small.points]), np.vstack([open_box, small.triangles + len(big.points)]),
              "mixed")
    bodies = read_bodies(path)
    assert bodies[0].problem is None and "open" in bodies[1].problem
    part = load_part(path)
    assert part.volume == pytest.approx(1000)
    assert part.notes == ["The file has 1 more body. Only the largest solid one was loaded."]
    with pytest.raises(ValueError, match="open"):
        bodies[1].part()


# ------------------------------------------------------------------ zips and files that can't be read

def test_the_part_files_in_a_zip(tmp_path, bracket, bracket_mesh, clevis):
    stl = tmp_path / "bracket.stl"
    write_stl(stl, bracket_mesh.points, bracket_mesh.triangles, "bracket")
    step = samples.write_samples(tmp_path / "steps")[1]  # the clevis
    path = tmp_path / "parts.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(stl, "files/bracket.stl")
        archive.write(step, "files/clevis.step")
        archive.writestr("__MACOSX/files/._bracket.stl", b"junk")
        archive.writestr("files/readme.txt", "Print with 4 walls")
    bodies = read_bodies(path)
    assert [(b.name, b.key) for b in bodies] == [("bracket.stl", "files/bracket.stl|"), ("clevis.step", "files/clevis.step|")]
    part = load_part(path, "files/clevis.step|")
    assert part.name == "clevis" and part.source == path and part.shape is not None
    assert part.volume == pytest.approx(clevis.volume, rel=1e-6)
    like_bracket(load_part(path, "files/bracket.stl|"), bracket)


def test_a_zip_without_parts(tmp_path):
    path = tmp_path / "notes.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("readme.txt", "nothing here")
    with pytest.raises(ValueError, match="no part files"):
        read_bodies(path)


def test_a_zip_of_solidworks_files_says_to_export_step(tmp_path):
    path = tmp_path / "servo.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("servo/servo.SLDPRT", b"not readable")
        archive.writestr("servo/render.png", b"picture")
    with pytest.raises(ValueError, match="holds only SolidWorks files, which can't be read.*STEP"):
        read_bodies(path)


@pytest.mark.parametrize("name, says", [
    ("bracket.f3d", "Fusion's own .f3d files can't be read"),
    ("bracket.SLDPRT", "SolidWorks files can't be read"),
    ("plate.gcode", "Open the 3MF or STL it was sliced from"),
    ("photo.jpg", "printopt opens STEP, IGES, STL, 3MF, OBJ, PLY, AMF or zip files"),
])
def test_files_that_cant_be_opened_say_why(name, says):
    for call in (check_suffix, read_bodies):
        with pytest.raises(ValueError, match=re.escape(says)):
            call(name)


def test_a_broken_stl_says_so(tmp_path):
    path = tmp_path / "broken.stl"
    path.write_text("solid broken\n  facet normal 0 0 1\n    outer loop\n      vertex 0 0 0\n")
    with pytest.raises(ValueError, match="couldn't be read"):
        read_bodies(path)


# ------------------------------------------------------------------ projects

def test_a_project_remembers_which_part_of_the_file_it_is(tmp_path, bracket_mesh, clevis_mesh):
    path = project_3mf(tmp_path / "plate.3mf", [
        ("Clevis", [(clevis_mesh, "normal_part", SAME)], SAME),
        ("Bracket", [(bracket_mesh, "normal_part", SAME)], "1 0 0 0 1 0 0 0 1 100 0 0"),
    ])
    part = load_part(path, "Clevis")
    holes = {f.label: f.index for f in part.features if f.kind == "hole"}
    setup = Setup(supports=[Support("bolted", [holes["Hole Ø6.5 mm"]])])
    project_path = tmp_path / "clevis.printopt"
    save_project(project_path, part, setup)

    project = read_project(project_path)
    assert project.data["part"]["body"] == "Clevis"
    reopened = load_part(project.part_path, project.data["part"]["body"])
    assert reopened.name == "Clevis"
    again, warnings = setup_from_project(project, reopened)
    assert warnings == []
    assert [reopened.features[i].label for i in again.supports[0].features] == ["Hole Ø6.5 mm"]
