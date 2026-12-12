"""The finished shape: smoothing, trimming with the part, the thin-spot check, and the
files for the slicer."""

import itertools
import xml.etree.ElementTree as ET
import zipfile

import manifold3d
import numpy as np
import pytest
from build123d import Box

from printopt import samples
from printopt.geometry import part_from_shape, print_mesh
from printopt.infill import OPTIONS, InfillArea, SolidSpots
from printopt.output import (
    CORE_NAMESPACE, MODEL_SETTINGS, PLATE, FinishedShape, ShapeError, area_shape, bambu_settings, finished_shape,
    fits_plate, infill_areas, part_as_is, part_solid, placed_on_plate, plate_spin, plate_turn, print_rotation,
    solid_of,
    spot_blobs, thin_spots, write_print_file,
)
from printopt.project import Setup, Zone
from printopt.voxels import voxelize

NS = {"m": CORE_NAMESPACE}


@pytest.fixture(scope="module")
def bracket():
    return part_from_shape(samples.bracket(), name="bracket")


@pytest.fixture(scope="module")
def block():
    return part_from_shape(Box(40, 20, 10), name="block")  # x -20..20, y -10..10, z -5..5


@pytest.fixture(scope="module")
def whole_bracket(bracket):
    """The bracket with nothing carved away."""
    model = voxelize(bracket.mesh.points, bracket.mesh.triangles, 1.0)
    return finished_shape(bracket, model, np.ones(model.n_elements, dtype=bool))


def area(points, triangles):
    corners = points[triangles]
    return 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum()


def face_areas(points, triangles, faces, count):
    """mm² of triangles on each CAD face."""
    corners = points[triangles]
    areas = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    return np.bincount(faces, weights=areas, minlength=count)


def flat(part, normal):
    """The flat feature facing `normal`."""
    return next(f for f in part.features if f.kind == "flat" and np.allclose(f.normal, normal))


# ------------------------------------------------------------------ making it

def test_the_part_becomes_a_closed_solid_with_its_volume(bracket):
    solid = part_solid(bracket)
    assert solid.status() == manifold3d.Error.NoError and solid.genus() == 3  # three bolt holes
    assert solid.volume() == pytest.approx(bracket.volume, rel=1e-4)
    assert len(print_mesh(bracket).triangles) > 2 * len(bracket.mesh.triangles)  # finer than the display mesh


def test_every_triangle_knows_its_cad_face(bracket, whole_bracket):
    areas = [face.area for face in bracket.faces]
    mesh = print_mesh(bracket)
    assert face_areas(mesh.points, mesh.triangles, mesh.face_of_triangle, len(areas)) == pytest.approx(areas, rel=1e-3)
    for shape in part_as_is(bracket), whole_bracket:  # through merging the faces' points, and trimming
        assert len(shape.faces) == len(shape.triangles) and shape.faces.min() >= 0
        assert face_areas(shape.points, shape.triangles, shape.faces, len(areas)) == pytest.approx(areas, rel=1e-3)


def test_with_nothing_carved_it_is_the_part_itself(bracket, whole_bracket):
    assert whole_bracket.volume == pytest.approx(bracket.volume, rel=1e-4)
    assert not whole_bracket.carved.any() and whole_bracket.notes == []


def test_a_carved_dish_is_smooth_and_the_other_faces_stay_exact(block):
    model = voxelize(block.mesh.points, block.mesh.triangles, 1.0)
    dish = np.linalg.norm(model.element_centers() - [0.0, 0.0, 5.0], axis=1) < 4.5
    shape = finished_shape(block, model, ~dish)
    assert 8000 - shape.volume == pytest.approx(dish.sum(), rel=0.2)  # smoothing rounds a small pit in a bit
    assert shape.carved.any()
    carved = shape.points[np.unique(shape.triangles[shape.carved])]
    assert np.all(np.linalg.norm(carved - [0.0, 0.0, 5.0], axis=1) < 6.0)  # new surface only at the dish
    kept = shape.triangles[~shape.carved]
    corners = shape.points[kept]
    bottom = kept[np.all(np.abs(corners[:, :, 2] + 5.0) < 1e-9, axis=1)]
    assert area(shape.points, bottom) == pytest.approx(800.0, rel=1e-9)  # the bed face, exactly as it was
    top = kept[np.all(np.abs(corners[:, :, 2] - 5.0) < 1e-9, axis=1)]
    rim = np.sqrt((800.0 - area(shape.points, top)) / np.pi)
    assert rim == pytest.approx(4.5, abs=0.75)  # the top face, with a round hole where the dish is
    assert solid_of(shape.points, shape.triangles, merge=False).volume() == pytest.approx(shape.volume)
    # The triangles left of each CAD face still know it; the dish's are on none.
    assert np.array_equal(shape.faces < 0, shape.carved)
    assert np.array_equal(np.sort(shape.triangles[shape.faces == flat(block, [0, 0, 1]).faces[0]], axis=None),
                          np.sort(top, axis=None))
    assert np.array_equal(np.sort(shape.triangles[shape.faces == flat(block, [0, 0, -1]).faces[0]], axis=None),
                          np.sort(bottom, axis=None))


def test_bits_that_come_loose_are_left_out(block):
    model = voxelize(block.mesh.points, block.mesh.triangles, 1.0)
    x = model.element_centers()[:, 0]
    shape = finished_shape(block, model, np.abs(x) > 4.0, anchors=model.element_centers()[x < -10.0])
    assert shape.volume == pytest.approx(16 * 20 * 10, rel=0.03)  # only the held piece, x from -20 to -4
    assert len(shape.notes) == 1 and "loose" in shape.notes[0]
    assert shape.points[:, 0].max() < 0.0
    assert np.array_equal(shape.faces < 0, shape.carved)  # the faces are still known after leaving bits out


# ------------------------------------------------------------------ checking it

def carved_shape(*cuts: manifold3d.Manifold, lip: float | None = None) -> FinishedShape:
    """A 40 x 20 x 10 mm block (from the origin) with `cuts` taken out, and with `lip`, the
    plastic under a plane that meets the top face at x = 40 at that angle (degrees) cut away
    too, leaving a lip that comes to an edge of that angle. The cut surfaces count as carved."""
    cuts = [cut.as_original() for cut in cuts]
    result = manifold3d.Manifold.cube((40, 20, 10)).as_original()
    for cut in cuts:
        result = result - cut
    if lip is not None:
        a = np.radians(lip)
        normal, offset = np.array([-np.sin(a), 0.0, np.cos(a)]), 10 * np.cos(a) - 40 * np.sin(a)
        result = result.trim_by_plane(tuple(normal), offset)
    mesh = result.refine_to_length(0.3).to_mesh64()
    points = np.asarray(mesh.vert_properties)[:, :3].copy()
    triangles = np.asarray(mesh.tri_verts).astype(np.int64).reshape(-1, 3)
    carved = np.zeros(len(triangles), dtype=bool)
    runs, ids = np.asarray(mesh.run_index) // 3, np.asarray(mesh.run_original_id)
    for start, end, source in zip(runs[:-1], runs[1:], ids):
        carved[start:end] = source in [cut.original_id() for cut in cuts]
    if lip is not None:
        carved |= np.all(np.abs(points[triangles] @ normal - offset) < 1e-6, axis=1)
    return FinishedShape(points, triangles, carved, result.volume())


def box(size, at):
    return manifold3d.Manifold.cube(size).translate(at)


def test_thin_walls_and_narrow_gaps_are_found():
    shape = carved_shape(box((16, 16, 10), (1, 2, 2)),     # a pocket leaving a 1 mm wall at x = 0
                         box((0.6, 12, 10), (30, 4, 2)))   # a 0.6 mm slit: one gap, though it has two sides
    thin, narrow = thin_spots(shape, 1.6, 1.0)
    assert len(thin) == 1 and thin[0].size == pytest.approx(1.0, abs=0.02) and thin[0].point[0] < 1.5
    assert thin[0].area > 50.0  # most of the pocket's side
    assert len(narrow) == 1 and narrow[0].size == pytest.approx(0.6, abs=0.02)
    assert narrow[0].point[0] == pytest.approx(30.3, abs=0.4)


def test_thick_walls_and_ordinary_edges_are_fine():
    thin, narrow = thin_spots(carved_shape(box((14, 14, 10), (3, 3, 3))), 1.6, 1.0)  # 3 mm walls all round
    assert thin == [] and narrow == []
    thin, narrow = thin_spots(carved_shape(lip=60.0), 1.6, 1.0)  # its tip is thin, but that's just an edge
    assert thin == [] and narrow == []


def test_a_razor_edge_counts_as_thin():
    thin, _ = thin_spots(carved_shape(lip=10.0), 1.6, 1.0)
    assert len(thin) == 1 and thin[0].size < 0.5 and thin[0].point[0] > 30.0


# ------------------------------------------------------------------ the file for the slicer

@pytest.mark.parametrize("up", [(0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (1, 2, 3)])
def test_the_print_direction_is_turned_up(up):
    r = print_rotation(up)
    assert np.allclose(r @ r.T, np.eye(3)) and np.linalg.det(r) == pytest.approx(1.0)
    assert np.allclose(r @ (np.asarray(up) / np.linalg.norm(up)), [0.0, 0.0, 1.0])


def test_it_sits_in_the_middle_of_the_plate(bracket):
    points = placed_on_plate(bracket.mesh.points, (0, 0, 1))
    lo, hi = points.min(axis=0), points.max(axis=0)
    assert lo[2] == pytest.approx(0.0, abs=1e-9)
    assert (lo[:2] + hi[:2]) / 2 == pytest.approx([PLATE / 2, PLATE / 2])
    on_its_back = placed_on_plate(bracket.mesh.points, (-1, 0, 0))
    assert np.ptp(on_its_back[:, 2]) == pytest.approx(bracket.size[0])


def test_3mf_file(tmp_path, bracket, whole_bracket):
    path = tmp_path / "bracket.3mf"
    assert write_print_file(path, whole_bracket, (0, 0, 1), "bracket <v2> & co") == []
    assert [p.name for p in tmp_path.iterdir()] == ["bracket.3mf"]
    with zipfile.ZipFile(path) as archive:
        assert sorted(archive.namelist()) == ["3D/3dmodel.model", "[Content_Types].xml", "_rels/.rels"]
        root = ET.fromstring(archive.read("3D/3dmodel.model"))
        relations = ET.fromstring(archive.read("_rels/.rels"))
    assert relations[0].get("Target") == "/3D/3dmodel.model"
    ns = {"m": CORE_NAMESPACE}
    assert root.get("unit") == "millimeter"
    item = root.find("m:resources/m:object", ns)
    assert item.get("name") == "bracket <v2> & co" and item.get("type") == "model"
    assert root.find("m:build/m:item", ns).get("objectid") == item.get("id")
    points = np.array([[float(v.get(a)) for a in "xyz"] for v in item.iterfind(".//m:vertex", ns)])
    triangles = np.array([[int(t.get(a)) for a in ("v1", "v2", "v3")] for t in item.iterfind(".//m:triangle", ns)])
    assert np.array_equal(triangles, whole_bracket.triangles)
    assert np.allclose(points, placed_on_plate(whole_bracket.points, (0, 0, 1)), atol=1e-6)
    assert solid_of(points, triangles, merge=False).volume() == pytest.approx(bracket.volume, rel=1e-4)


def test_stl_file(tmp_path, bracket, whole_bracket):
    path = tmp_path / "bracket.stl"
    assert write_print_file(path, whole_bracket, (0, 0, 1), "bracket") == []
    data = path.read_bytes()
    assert not data.startswith(b"solid")  # that would mean a text STL
    count = int(np.frombuffer(data[80:84], dtype="<u4")[0])
    assert count == len(whole_bracket.triangles) and len(data) == 84 + 50 * count
    records = np.frombuffer(data[84:], dtype=[("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("extra", "<u2")])
    placed = placed_on_plate(whole_bracket.points, (0, 0, 1))
    assert np.allclose(records["corners"], placed[whole_bracket.triangles], atol=1e-4)
    corners = records["corners"].astype(float)
    outward = np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6
    assert outward == pytest.approx(bracket.volume, rel=1e-4)  # counter-clockwise seen from outside
    facing = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert np.all(np.einsum("ij,ij->i", facing, records["normal"]) > 0)


def test_the_part_as_it_is(tmp_path, bracket):
    shape = part_as_is(bracket)
    assert not shape.carved.any() and shape.volume == pytest.approx(bracket.volume, rel=1e-4)
    path = tmp_path / "bracket.3mf"
    assert write_print_file(path, shape, (0, 1, 0), "bracket") == []  # lying on its side
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("3D/3dmodel.model"))
    points = np.array([[float(v.get(a)) for a in "xyz"] for v in root.iterfind(".//m:vertex", {"m": CORE_NAMESPACE})])
    lo, hi = points.min(axis=0), points.max(axis=0)
    assert lo[2] == pytest.approx(0.0, abs=1e-6) and hi[2] == pytest.approx(bracket.size[1], abs=0.01)
    assert (lo[:2] + hi[:2]) / 2 == pytest.approx([PLATE / 2, PLATE / 2])


def read_3mf(path):
    """The file names in a 3MF, its model, and Bambu Studio's settings for it (None if none)."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        model = ET.fromstring(archive.read("3D/3dmodel.model"))
        settings = ET.fromstring(archive.read(MODEL_SETTINGS)) if MODEL_SETTINGS in names else None
    return names, model, settings


def test_the_3mf_tells_bambu_studio_the_walls_and_infill(tmp_path, bracket):
    path = tmp_path / "bracket.3mf"
    assert write_print_file(path, part_as_is(bracket), (0, 0, 1), "bracket <v2> & co", OPTIONS["standard"]) == []
    names, model, config = read_3mf(path)
    assert sorted(names) == ["3D/3dmodel.model", MODEL_SETTINGS, "[Content_Types].xml", "_rels/.rels"]
    assert model.find("m:metadata[@name='Application']", NS).text == "printopt"  # not passed off as Bambu Studio's
    item = model.find("m:resources/m:object", NS)
    (entry,) = config.findall("object")
    assert entry.get("id") == item.get("id")
    assert {m.get("key"): m.get("value") for m in entry.findall("metadata")} == {
        "name": "bracket <v2> & co", "layer_height": "0.2", "wall_loops": "2", "sparse_infill_density": "15%",
        "sparse_infill_pattern": "gyroid", "top_shell_layers": "5", "bottom_shell_layers": "3"}
    (part,) = entry.findall("part")  # the object's mesh, as its one part
    assert part.get("id") == item.get("id") and part.get("subtype") == "normal_part"


@pytest.mark.parametrize("key, walls, density", [("standard", "2", "15%"), ("walls4", "4", "15%"),
                                                 ("strength", "6", "25%")])
def test_bambu_settings_for_walls_and_infill(key, walls, density):
    settings = bambu_settings(OPTIONS[key])
    assert (settings["wall_loops"], settings["sparse_infill_density"]) == (walls, density)
    assert settings["sparse_infill_pattern"] == "gyroid" and settings["layer_height"] == "0.2"


def test_solid_is_100_percent_infill_in_a_pattern_bambu_studio_takes_for_it():
    assert bambu_settings(OPTIONS["solid"]) == {"sparse_infill_density": "100%", "sparse_infill_pattern": "zig-zag"}


def test_smooth_faces_are_painted_with_the_support_blocker(tmp_path, bracket, whole_bracket):
    outside = flat(bracket, [-1, 0, 0])  # the bracket's outside face
    for shape in part_as_is(bracket), whole_bracket:
        path = tmp_path / "bracket.3mf"
        assert write_print_file(path, shape, (0, 0, 1), "bracket", no_supports=outside.faces) == []
        names, model, config = read_3mf(path)
        assert config is None  # no settings asked for
        paint = np.array([t.get("paint_supports") for t in model.iterfind(".//m:triangle", NS)])
        assert set(paint) == {None, "8"}  # "8": the whole triangle painted with the blocker
        painted = paint == "8"
        assert np.array_equal(painted, np.isin(shape.faces, outside.faces))
        assert area(shape.points, shape.triangles[painted]) == pytest.approx(outside.area, rel=1e-4)


def test_an_stl_carries_neither(tmp_path, bracket, whole_bracket):
    path = tmp_path / "bracket.stl"
    assert write_print_file(path, whole_bracket, (0, 0, 1), "bracket", OPTIONS["standard"],
                            flat(bracket, [-1, 0, 0]).faces) == []
    data = path.read_bytes()
    count = int(np.frombuffer(data[80:84], dtype="<u4")[0])
    assert count == len(whole_bracket.triangles) and len(data) == 84 + 50 * count


def test_a_shape_that_doesnt_know_its_faces_gets_no_paint(tmp_path):
    path = tmp_path / "bar.3mf"
    assert write_print_file(path, bar_shape(30, 20, 10), (0, 0, 1), "bar", OPTIONS["solid"], [0, 1, 2]) == []
    _, model, config = read_3mf(path)
    assert all(t.get("paint_supports") is None for t in model.iterfind(".//m:triangle", NS))
    assert config.find("object/metadata[@key='sparse_infill_density']").get("value") == "100%"


def bar_shape(x, y, z) -> FinishedShape:
    mesh = manifold3d.Manifold.cube((x, y, z)).to_mesh64()
    triangles = np.asarray(mesh.tri_verts).astype(np.int64).reshape(-1, 3)
    return FinishedShape(np.asarray(mesh.vert_properties)[:, :3], triangles, np.zeros(len(triangles), bool), x * y * z)


def box_corners(x, y, z):
    return np.array(list(itertools.product([0, x], [0, y], [0, z])), dtype=float)


def spots_of(*boxes) -> SolidSpots:
    """Solid spots that are boxes, each (size, corner)."""
    mesh = manifold3d.Manifold.batch_boolean([box(size, at) for size, at in boxes], manifold3d.OpType.Add).to_mesh64()
    return SolidSpots(np.asarray(mesh.vert_properties)[:, :3].copy(),
                      np.asarray(mesh.tri_verts).astype(np.int64).reshape(-1, 3))


def mesh_of(item):
    """An object's mesh in a 3MF, as points and triangles."""
    points = np.array([[float(v.get(a)) for a in "xyz"] for v in item.iterfind(".//m:vertex", NS)])
    triangles = np.array([[int(t.get(a)) for a in ("v1", "v2", "v3")] for t in item.iterfind(".//m:triangle", NS)])
    return points, triangles


@pytest.mark.parametrize("up", [(0, 0, 1), (1, 0, 0), (1, 2, 3)])
def test_solid_spots_are_modifiers_set_to_100_percent_infill(tmp_path, up):
    bar = bar_shape(40, 20, 10)
    spots = spots_of(((5, 5, 5), (30, 10, 2)), ((6, 6, 4), (2, 2, 3)))  # 125 and 144 mm³
    path = tmp_path / "bar.3mf"
    assert write_print_file(path, bar, up, "bar", OPTIONS["standard"], spots=spots) == []
    _, model, config = read_3mf(path)
    objects = model.findall("m:resources/m:object", NS)
    # The part and each spot are meshes of their own, and one object is made of them all. The
    # spots are of type "other", which only Bambu Studio's own extras say what to do with.
    assert [(o.get("id"), o.get("type"), o.get("name")) for o in objects] == [
        ("1", "model", "bar"), ("2", "other", "Solid spot 1"), ("3", "other", "Solid spot 2"), ("4", "model", "bar")]
    assert [c.get("objectid") for c in objects[3].findall("m:components/m:component", NS)] == ["1", "2", "3"]
    assert objects[3].find("m:mesh", NS) is None
    assert [i.get("objectid") for i in model.findall("m:build/m:item", NS)] == ["4"]  # only that one is printed
    # The part is placed as without spots, and the spots go with it.
    points, triangles = mesh_of(objects[0])
    assert np.array_equal(triangles, bar.triangles)
    assert np.allclose(points, placed_on_plate(bar.points, up), atol=1e-6)
    pieces = [mesh_of(o) for o in objects[1:3]]
    assert [solid_of(p, t, merge=False).volume() for p, t in pieces] == pytest.approx([144.0, 125.0], rel=1e-6)
    together = placed_on_plate(np.vstack([bar.points, spots.points]), up)  # inside it, they change nothing
    assert np.allclose(np.vstack([p for p, _ in pieces]), together[len(bar.points):][
        np.concatenate([np.flatnonzero(spots.points[:, 0] < 20), np.flatnonzero(spots.points[:, 0] >= 20)])],
        atol=1e-5)
    # Bambu Studio's settings: the walls and infill on the object, and 100% infill on the spots.
    (entry,) = config.findall("object")
    assert entry.get("id") == "4"
    assert {m.get("key"): m.get("value") for m in entry.findall("metadata")}["sparse_infill_density"] == "15%"
    parts = entry.findall("part")
    assert [(p.get("id"), p.get("subtype")) for p in parts] == [
        ("1", "normal_part"), ("2", "modifier_part"), ("3", "modifier_part")]
    for n, part in enumerate(parts[1:], start=1):
        assert {m.get("key"): m.get("value") for m in part.findall("metadata")} == {
            "name": f"Solid spot {n}", "sparse_infill_density": "100%", "sparse_infill_pattern": "zig-zag"}


def test_denser_spots_and_your_own_areas_are_modifiers_with_their_own_settings(tmp_path):
    bar = bar_shape(40, 20, 10)
    solid = spots_of(((5, 5, 5), (30, 10, 2)))
    half = spots_of(((6, 6, 4), (2, 2, 3)))
    half = SolidSpots(half.points, half.triangles, np.full(len(half.triangles), 0.5))
    area = spots_of(((10, 10, 6), (15, 5, 2)))
    path = tmp_path / "bar.3mf"
    assert write_print_file(path, bar, (0, 0, 1), "bar", OPTIONS["standard"], spots=SolidSpots.joined([solid, half]),
                            areas=[InfillArea(area.points, area.triangles, 4, 0.4)]) == []
    _, model, config = read_3mf(path)
    # The spots, lightest first (where modifiers overlap, the last wins), then your own areas,
    # which win over the spots.
    names = [o.get("name") for o in model.findall("m:resources/m:object", NS)]
    assert names == ["bar", "Solid spot 1 (50% infill)", "Solid spot 2", "Infill area 1 (4 walls, 40% infill)", "bar"]
    parts = config.find("object").findall("part")
    settings = [{m.get("key"): m.get("value") for m in p.findall("metadata")} for p in parts[1:]]
    assert settings == [
        {"name": "Solid spot 1 (50% infill)", "sparse_infill_density": "50%", "sparse_infill_pattern": "gyroid"},
        {"name": "Solid spot 2", "sparse_infill_density": "100%", "sparse_infill_pattern": "zig-zag"},
        {"name": "Infill area 1 (4 walls, 40% infill)", "wall_loops": "4", "sparse_infill_density": "40%",
         "sparse_infill_pattern": "gyroid"}]
    pieces = [mesh_of(o) for o in model.findall("m:resources/m:object", NS)[1:4]]
    assert [solid_of(p, t, merge=False).volume() for p, t in pieces] == pytest.approx([144.0, 125.0, 600.0], rel=1e-6)


def test_your_own_infill_area_is_the_part_near_its_faces(bracket):
    hole = next(f.index for f in bracket.features if f.label == "Hole Ø6.5 mm")
    points, triangles = area_shape(bracket, [hole], 3.0)
    shape = solid_of(points, triangles, merge=False)
    # A ring around the hole, 3 mm thick, through the part: inside it, and as big as that.
    assert (shape ^ part_solid(bracket)).volume() == pytest.approx(shape.volume(), rel=1e-3)
    assert 0.5 * np.pi * (6.25 ** 2 - 3.25 ** 2) * 5 < shape.volume() < 2 * np.pi * (6.25 ** 2 - 3.25 ** 2) * 10
    assert area_shape(bracket, [hole], 3.0)[0] is points  # kept with the part
    deeper = solid_of(*area_shape(bracket, [hole], 5.0), merge=False)
    assert deeper.volume() > shape.volume()
    # The setup's areas, with their walls and infill; none when it prints solid.
    zone = Zone.area([hole])
    zone.walls, zone.percent = 5, 60
    setup = Setup(zones=[zone], infill="standard")
    (area,) = infill_areas(bracket, setup)
    assert (area.walls, area.density) == (5, 0.6) and area.volume == pytest.approx(
        solid_of(*area_shape(bracket, [hole], zone.thickness), merge=False).volume())
    assert infill_areas(bracket, Setup(zones=[zone])) == []
    with pytest.raises(ShapeError):
        area_shape(bracket, [], 3.0)


def test_an_stl_leaves_the_solid_spots_out(tmp_path):
    bar = bar_shape(40, 20, 10)
    path = tmp_path / "bar.stl"
    assert write_print_file(path, bar, (0, 0, 1), "bar", OPTIONS["standard"], spots=spots_of(((5, 5, 5), (2, 2, 2)))) == []
    assert int(np.frombuffer(path.read_bytes()[80:84], dtype="<u4")[0]) == len(bar.triangles)


def test_solid_spots_are_round_blobs_around_the_weak_voxels():
    bar = bar_shape(40, 20, 10)
    model = voxelize(bar.points, bar.triangles, 1.0)
    centers = model.element_centers()
    ball = 4 / 3 * np.pi * 2.5 ** 3

    def at(*points):
        marked = np.zeros(model.n_elements, dtype=bool)
        for p in points:
            marked[np.argmin(np.linalg.norm(centers - p, axis=1))] = True
        return marked

    middle = centers[at((10.5, 10.5, 5.5))][0]
    one = spot_blobs(model, at(middle), 2.5)
    assert len(one.pieces()) == 1
    assert one.volume == pytest.approx(ball, rel=0.1)  # a ball 2.5 mm around the voxel's middle
    assert np.allclose(one.points.mean(axis=0), middle, atol=0.2)
    assert solid_of(one.points, one.triangles, merge=False).volume() == pytest.approx(one.volume)  # closed
    # Voxels further apart than twice the reach make blobs of their own; closer, they merge.
    assert len(spot_blobs(model, at(middle, middle + [10, 0, 0]), 2.5).pieces()) == 2
    assert len(spot_blobs(model, at(middle, middle + [4, 0, 0]), 2.5).pieces()) == 1
    # Trimmed with the part, they stay inside it.
    corner = spot_blobs(model, at((0, 0, 0)), 2.5, bar.manifold())
    assert corner.points.min() > -1e-6
    assert 0.1 * ball < corner.volume < 0.4 * ball
    with pytest.raises(ShapeError):
        spot_blobs(model, np.zeros(model.n_elements, dtype=bool), 2.5)


def test_turning_a_part_on_the_plate_to_fit():
    assert plate_spin(box_corners(200, 100, 50)) == 0.0  # fits as it is
    assert 0.0 < plate_spin(box_corners(300, 10, 10)) < np.pi / 2  # fits corner to corner
    assert plate_spin(box_corners(10, 10, 300)) is None  # too tall
    assert plate_spin(box_corners(400, 10, 10)) is None  # too long even corner to corner


def test_the_turn_onto_the_plate(bracket):
    from printopt import navigation as nav

    # As modeled it's no turn at all, for "Z is up" and "Y is up" alike: the 3D view shows the
    # part the same on the Print tab as on the Setup tab.
    assert np.allclose(plate_turn(bracket.mesh.points, (0, 0, 1)).T, nav.frame("+Z"))
    assert np.allclose(plate_turn(bracket.mesh.points, (0, 1, 0)).T, nav.frame("+Y"))
    # Turned to fit, it's the turn placed_on_plate makes.
    long = bar_shape(300, 20, 10)
    turn = plate_turn(long.points, (0, 0, 1))
    assert not np.allclose(turn, np.eye(3)) and np.allclose(turn @ (0, 0, 1), (0, 0, 1))
    placed = placed_on_plate(long.points, (0, 0, 1))
    assert np.allclose(placed - placed[0], (long.points - long.points[0]) @ turn.T)


def test_a_long_part_lies_corner_to_corner(tmp_path):
    long = bar_shape(300, 20, 10)
    points = placed_on_plate(long.points, (0, 0, 1))
    assert fits_plate(points)
    size = np.ptp(points, axis=0)
    assert size[2] == pytest.approx(10.0) and size[0] > 200 and size[1] > 150  # turned, not straight
    lo, hi = points.min(axis=0), points.max(axis=0)
    assert lo[2] == pytest.approx(0.0, abs=1e-9) and (lo[:2] + hi[:2]) / 2 == pytest.approx([PLATE / 2, PLATE / 2])
    t = long.triangles
    assert np.linalg.norm(points[t[:, 1]] - points[t[:, 0]], axis=1) == pytest.approx(
        np.linalg.norm(long.points[t[:, 1]] - long.points[t[:, 0]], axis=1))  # only turned, not stretched
    assert solid_of(points, t, merge=False).volume() == pytest.approx(60000.0)  # nor mirrored
    assert write_print_file(tmp_path / "long.3mf", long, (0, 0, 1), "long") == []


def test_a_part_too_big_for_the_printer_is_still_written_with_a_warning(tmp_path):
    big = bar_shape(400, 20, 10)
    warnings = write_print_file(tmp_path / "big.3mf", big, (0, 0, 1), "big")
    assert len(warnings) == 1 and "400 x 20 x 10 mm" in warnings[0] and "256" in warnings[0]
    assert (tmp_path / "big.3mf").is_file()
