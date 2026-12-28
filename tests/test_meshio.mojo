# Mesh files against geometry-central: tests/data/meshio/reference.txt is
# written by tests/data/meshio/reference.cpp (`pixi run -e ref ref-data`),
# which writes the test files in tests/data/meshio/files/, then reads them,
# the CC0 meshes in tests/meshes/, and geometry-central's test/assets/ with
# geometry-central's SimplePolygonMesh and read_manifold_surface_mesh, and
# records hashes of what it read. The files in geometry-central's checkout
# are not copied here (most carry no license): they are read from
# $GEOMETRY_CENTRAL_PATH (default ../../c++/geometry-central) and skipped
# with a note if it is not there. The other tests port geometry-central's
# test/src/stl_reader_test.cpp and SimplePolygonSuite, and check round
# trips and errors.

from std.collections import Dict
from std.memory import bitcast
from std.os import getenv, makedirs
from std.os.path import exists
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from mogeometry import (
    ManifoldSurfaceMesh,
    MeshFileType,
    Quantity,
    RepeatedEdges,
    SimplePolygonMesh,
    Vector2,
    Vector3,
    VertexData,
    VertexPositionGeometry,
    make_manifold_surface_mesh_and_geometry,
    make_parameterized_manifold_surface_mesh_and_geometry,
    make_parameterized_surface_mesh_and_geometry,
    pack_to_param,
    read_manifold_surface_mesh,
    read_parameterized_manifold_surface_mesh,
    union_meshes,
    write_surface_mesh,
)
from mogeometry.errors import GeometryError
from mogeometry.utilities import write_float

comptime REFERENCE = "tests/data/meshio/reference.txt"
comptime FILES = "tests/data/meshio/files/"
comptime TMP = "build/test_meshio"


# ===----------------------------------------------------------------------=== #
# Hashing, as the driver does: FNV-1a over 64-bit words
# ===----------------------------------------------------------------------=== #


struct Hash:
    var h: UInt64

    def __init__(out self):
        self.h = 14695981039346656037

    def word(mut self, w: Int):
        self.h ^= UInt64(w)
        self.h *= 1099511628211

    def real(mut self, x: Float64):
        self.h ^= bitcast[.uint64](x)
        self.h *= 1099511628211

    def value(self) -> Int:
        return Int(bitcast[.int64](self.h))


def hash_polygons(polys: List[List[Int]]) -> Int:
    var h = Hash()
    for ref f in polys:
        h.word(len(f))
        for i in f:
            h.word(i)
    return h.value()


def hash_coords(ps: List[Vector3]) -> Int:
    var h = Hash()
    for p in ps:
        h.real(p.x)
        h.real(p.y)
        h.real(p.z)
    return h.value()


def hash_params(uv: List[List[Vector2]]) -> Int:
    var h = Hash()
    for ref f in uv:
        h.word(len(f))
        for c in f:
            h.real(c.x)
            h.real(c.y)
    return h.value()


# ===----------------------------------------------------------------------=== #
# The reference data
# ===----------------------------------------------------------------------=== #


def make_tmp() raises:
    if not exists(TMP):
        makedirs(TMP)


def gc_path() -> String:
    return getenv("GEOMETRY_CENTRAL_PATH", "../../c++/geometry-central")


def resolve(path: String) -> Optional[String]:
    """Returns the file's path, or None for a geometry-central asset that
    is not there."""
    if path.startswith("gc:"):
        var full = String(gc_path(), "/", path[byte=3:])
        if not exists(full):
            return None
        return full
    return path


def file_type(word: String) raises GeometryError -> MeshFileType:
    if word == "-":
        return MeshFileType.DETECT
    return MeshFileType.from_name(word)


def reference_lines(kind: String) raises -> List[List[String]]:
    var out = List[List[String]]()
    with open(REFERENCE, "r") as f:
        for line in f.read().splitlines():
            var words = List(line.split())
            if len(words) > 0 and words[0] == kind:
                var w = List[String]()
                for x in words:
                    w.append(String(x))
                out.append(w^)
    if len(out) == 0:
        raise Error(t"no {kind} lines in {REFERENCE}")
    return out^


def check_simple(
    what: String, m: SimplePolygonMesh, w: List[String], at: Int
) raises:
    """Checks that `w[at:]` is `F V P HPOLY HCOORD HPARAM` for `m`."""
    var got: List[Int] = [
        m.n_faces(),
        m.n_vertices(),
        len(m.param_coordinates),
        hash_polygons(m.polygons),
        hash_coords(m.vertex_coordinates),
        hash_params(m.param_coordinates),
    ]
    var names: List[String] = [
        "faces",
        "vertices",
        "uv lists",
        "polygons",
        "coordinates",
        "uv",
    ]
    for k in range(6):
        if got[k] != atol(w[at + k]):
            raise Error(
                t"{what}: {names[k]} differ from geometry-central's ({got[k]}"
                t" vs {w[at + k]})"
            )


def note_skipped(path: String):
    print("  skipped (not found under GEOMETRY_CENTRAL_PATH):", path)


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #


def test_read_matches_geometry_central() raises:
    """SimplePolygonMesh(file) reads what geometry-central reads: the same
    faces, the same doubles, the same texture coordinates, or an error
    where it throws."""
    var checked = 0
    for w in reference_lines("simple"):
        guard case .some(path) = resolve(w[1]) else:
            note_skipped(w[1])
            continue
        var what = String("simple ", w[1])
        if w[3] == "threw":
            with assert_raises[GeometryError]():
                _ = SimplePolygonMesh(path, file_type(w[2]))
            continue
        var m = SimplePolygonMesh(path, file_type(w[2]))
        check_simple(what, m, w, 3)
        checked += 1
    assert_true(checked >= 17)


def test_manifold_read_matches_geometry_central() raises:
    """`read_parameterized_manifold_surface_mesh` builds geometry-central's
    mesh: the same vertices (unused ones dropped, STL duplicates merged),
    faces, positions, and corner texture coordinates; it raises where
    geometry-central throws (nonmanifold, nonorientable)."""
    var checked = 0
    var threw = 0
    for w in reference_lines("manifold"):
        guard case .some(path) = resolve(w[1]) else:
            note_skipped(w[1])
            continue
        var what = String("manifold ", w[1])
        if w[3] == "threw":
            with assert_raises(
                check=lambda (e: GeometryError): e.kind == .connectivity
            ):
                _ = read_parameterized_manifold_surface_mesh(
                    path, file_type(w[2])
                )
            threw += 1
            continue
        var r = read_parameterized_manifold_surface_mesh(path, file_type(w[2]))
        ref mesh = r.geometry.mesh()
        var positions = List[Vector3]()
        for v in mesh.vertices():
            positions.append(r.geometry.vertex_positions()[v])
        var hp = Hash()
        for c in mesh.corners():
            hp.word(c.index())
            hp.real(r.param[c].x)
            hp.real(r.param[c].y)
        var got: List[Int] = [
            mesh.n_vertices(),
            mesh.n_faces(),
            hash_polygons(mesh.get_face_vertex_list()),
            hash_coords(positions),
            hp.value(),
        ]
        var names: List[String] = [
            "vertices",
            "faces",
            "faces",
            "positions",
            "uv",
        ]
        for k in range(5):
            if got[k] != atol(w[3 + k]):
                raise Error(
                    t"{what}: {names[k]} differ from geometry-central's"
                )
        # the plain reader agrees
        var plain = read_manifold_surface_mesh(path, file_type(w[2]))
        assert_equal(
            plain.mesh().get_face_vertex_list(), mesh.get_face_vertex_list()
        )
        checked += 1
    assert_true(checked >= 12)
    assert_true(threw >= 1)


def test_clean_ups_match_geometry_central() raises:
    """`merge_identical_vertices`, `strip_unused_vertices`, the face strips,
    triangulate, and consistently_orient_faces give geometry-central's
    results."""
    var checked = 0
    for w in reference_lines("op"):
        guard case .some(path) = resolve(w[1]) else:
            note_skipped(w[1])
            continue
        var m = SimplePolygonMesh(path)
        var op = w[2]
        var extra = 0
        match op:
            case "merge_identical_vertices":
                m.merge_identical_vertices()
            case "strip_unused_vertices":
                var h = Hash()
                for i in m.strip_unused_vertices():
                    h.word(i)
                extra = h.value()
            case "strip_faces_with_duplicate_vertices":
                m.strip_faces_with_duplicate_vertices()
            case "strip_invalid_faces":
                m.strip_invalid_faces()
            case "strip_duplicate_faces":
                m.strip_duplicate_faces()
            case "triangulate":
                m.triangulate()
            case "consistently_orient_faces":
                m.consistently_orient_faces(outward_orient=False)
            case _:
                raise Error(t"unknown op {op}")
        check_simple(String(op, " on ", w[1]), m, w, 3)
        assert_equal(extra, atol(w[9]), String(t"{op} on {w[1]}: index map"))
        checked += 1
    assert_true(checked >= 14)


def test_union_matches_geometry_central() raises:
    """`union_meshes` matches geometry-central's `union_meshes`, dropping
    texture coordinates unless every mesh has them."""
    for w in reference_lines("union"):
        var meshes = List[SimplePolygonMesh]()
        meshes.append(SimplePolygonMesh(w[1]))
        meshes.append(SimplePolygonMesh(w[2]))
        check_simple(
            String("union ", w[1], " ", w[2]), union_meshes(meshes), w, 3
        )


# ===----------------------------------------------------------------------=== #
# geometry-central's tests
# ===----------------------------------------------------------------------=== #


def test_stl_box() raises:
    """From stl_reader_test.cpp: an STL box reads as 8 vertices and 12 faces,
    ASCII or binary (here our own box files; geometry-central's are
    checked by the reference data when its checkout is there)."""
    for name in ["box_ascii.stl", "box_binary.stl"]:
        var r = read_manifold_surface_mesh(String(FILES, name))
        assert_equal(r.mesh().n_vertices(), 8)
        assert_equal(r.mesh().n_faces(), 12)
        assert_false(r.mesh().has_boundary())
    var t = read_manifold_surface_mesh(
        String(FILES, "box_stl_no_extension"), MeshFileType.STL
    )
    assert_equal(t.mesh().n_vertices(), 8)


def test_every_file_has_faces_and_vertices() raises:
    """SimplePolygonSuite.BasicTest: every test mesh reads with faces and
    vertices."""
    for w in reference_lines("simple"):
        guard case .some(path) = resolve(w[1]) else:
            continue
        if w[3] == "threw":
            continue
        var m = SimplePolygonMesh(path, file_type(w[2]))
        assert_true(m.n_faces() > 0)
        assert_true(m.n_vertices() > 0)


# ===----------------------------------------------------------------------=== #
# Round trips
# ===----------------------------------------------------------------------=== #


def assert_same(
    a: SimplePolygonMesh, b: SimplePolygonMesh, what: String
) raises:
    assert_equal(a.polygons, b.polygons, what)
    assert_equal(
        hash_coords(a.vertex_coordinates),
        hash_coords(b.vertex_coordinates),
        what,
    )
    assert_equal(
        hash_params(a.param_coordinates), hash_params(b.param_coordinates), what
    )


def test_obj_round_trip() raises:
    """Every test file, written as OBJ and read back, is the same to the
    bit (the tricky doubles included: 3e16 + 4, 1e23, -0.0, 1e-308...)."""
    make_tmp()
    for w in reference_lines("simple"):
        guard case .some(path) = resolve(w[1]) else:
            continue
        if w[3] == "threw":
            continue
        var m = SimplePolygonMesh(path, file_type(w[2]))
        var out = String(TMP, "/round_trip.obj")
        m.write_mesh(out)
        assert_same(m, SimplePolygonMesh(out), w[1])
        # and through a String
        var text = String()
        m.write_mesh_to(text, MeshFileType.OBJ)
        assert_same(
            m,
            SimplePolygonMesh.from_bytes(
                List[Byte](text.as_bytes()), MeshFileType.OBJ
            ),
            w[1],
        )


def test_write_float_reads_back() raises:
    var xs: List[Float64] = [
        0.1,
        1.0 / 3.0,
        -0.0,
        3.0e16 + 4.0,
        1.0e23,
        2.2250738585072014e-308,
        5e-324,
        1.7976931348623157e308,
        -9007199254740993.0,
        123456789.123456789,
    ]
    for x in xs:
        var s = String()
        write_float(s, x)
        assert_equal(bitcast[.int64](atof(s)), bitcast[.int64](x), s)


def test_write_surface_mesh_round_trip() raises:
    """A mesh written with write_surface_mesh, positions and texture
    coordinates, reads back as the same mesh."""
    make_tmp()
    var r = read_parameterized_manifold_surface_mesh(
        String(FILES, "grid_uv_gc.obj")
    )
    var out = String(TMP, "/grid_uv.obj")
    write_surface_mesh(r.geometry, r.param, out)
    var back = read_parameterized_manifold_surface_mesh(out)
    ref mesh = r.geometry.mesh()
    assert_equal(
        back.geometry.mesh().get_face_vertex_list(), mesh.get_face_vertex_list()
    )
    for v in mesh.vertices():
        assert_true(
            back.geometry.vertex_positions()[v]
            == r.geometry.vertex_positions()[v]
        )
    for c in mesh.corners():
        assert_true(back.param[c] == r.param[c])
    # without texture coordinates
    write_surface_mesh(r.geometry, out)
    var plain = SimplePolygonMesh(out)
    assert_false(plain.has_parameterization())
    assert_equal(plain.polygons, mesh.get_face_vertex_list())


def test_factories() raises:
    """The factories: positions by vertex index, texture coordinates by face
    corner from the face's first halfedge."""
    var faces: List[List[Int]] = [[0, 1, 2], [0, 2, 3]]
    var ps: List[Vector3] = [
        Vector3(0, 0, 0),
        Vector3(1, 0, 0),
        Vector3(1, 1, 0),
        Vector3(0, 1, 0),
    ]
    var uv: List[List[Vector2]] = [
        [Vector2(0, 0), Vector2(1, 0), Vector2(1, 1)],
        [Vector2(5, 5), Vector2(6, 6), Vector2(7, 7)],
    ]
    var r = make_parameterized_manifold_surface_mesh_and_geometry(faces, ps, uv)
    ref mesh = r.geometry.mesh()
    for f in mesh.faces():
        var j = 0
        for c in mesh.adjacent_corners(f):
            assert_equal(mesh.vertex(c).index(), faces[f.index()][j])
            assert_true(r.param[c] == uv[f.index()][j])
            j += 1
    for v in mesh.vertices():
        assert_true(r.geometry.vertex_positions()[v] == ps[v.index()])
    # extra positions are ignored; too few, or mismatched uv, raise
    ps.append(Vector3(9, 9, 9))
    var m = make_manifold_surface_mesh_and_geometry(faces, ps)
    assert_equal(len(m.vertex_positions()), 4)
    _ = ps.pop()
    _ = ps.pop()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = make_manifold_surface_mesh_and_geometry(faces, ps)
    ps.append(Vector3(0, 1, 0))
    _ = uv.pop()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = make_parameterized_manifold_surface_mesh_and_geometry(faces, ps, uv)
    uv.append([Vector2(5, 5), Vector2(6, 6)])
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = make_parameterized_manifold_surface_mesh_and_geometry(faces, ps, uv)


def test_pack_to_param() raises:
    var r = read_manifold_surface_mesh(String(FILES, "tet_gc.obj"))
    ref mesh = r.mesh()
    var x = VertexData[Float64](mesh, 0.0)
    var y = VertexData[Float64](mesh, 0.0)
    for v in mesh.vertices():
        x[v] = Float64(v.index())
        y[v] = Float64(10 * v.index())
    var one = pack_to_param(mesh, x)
    var two = pack_to_param(mesh, x, y)
    for c in mesh.corners():
        var i = Float64(mesh.vertex(c).index())
        assert_true(one[c] == Vector2(i, 0))
        assert_true(two[c] == Vector2(i, 10 * i))


# ===----------------------------------------------------------------------=== #
# Readers: what geometry-central does not do, and errors
# ===----------------------------------------------------------------------=== #


def obj(text: String) raises GeometryError -> SimplePolygonMesh:
    return SimplePolygonMesh.from_bytes(
        List[Byte](text.as_bytes()), MeshFileType.OBJ
    )


def off(text: String) raises GeometryError -> SimplePolygonMesh:
    return SimplePolygonMesh.from_bytes(
        List[Byte](text.as_bytes()), MeshFileType.OFF
    )


def ply(text: String) raises GeometryError -> SimplePolygonMesh:
    return SimplePolygonMesh.from_bytes(
        List[Byte](text.as_bytes()), MeshFileType.PLY
    )


def test_obj_relative_indices() raises:
    var m = obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\nv 1 1 0\nf -3/ -1 2\n")
    var want: List[List[Int]] = [[0, 1, 2], [1, 3, 1]]
    assert_equal(m.polygons, want)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = obj("v 0 0 0\nf -2 1 1\n")


def test_obj_texture_coordinates() raises:
    # on some corners only: dropped
    var m = obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/1 2 3\n")
    assert_false(m.has_parameterization())
    # a vt with only u: v is 0
    var u = obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0.5\nf 1/1 2/1 3/1\n")
    assert_true(u.param_coordinates[0][0] == Vector2(0.5, 0))
    # relative vt
    var r = obj(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/-3 2/-2 3/-1\n"
    )
    assert_true(r.param_coordinates[0][2] == Vector2(0, 1))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/1 2/2 3/1\n")


def test_obj_errors() raises:
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = obj("v 0 0 0\nf 0 1 1\n")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = obj("v 0 0 0\nf 1 x 1\n")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = obj("v 0 0 0\nf 1/1/1/1 1 1\n")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = obj("v 0 0 zero\n")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = obj("v 0 0\n")


def test_off_variants() raises:
    var tri = "3 0 1 2\n"
    var a = off("OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n" + tri)
    # the counts on the header line
    var b = off("OFF 3 1 0\n0 0 0\n1 0 0\n0 1 0\n" + tri)
    assert_same(a, b, "OFF counts on the header line")
    # CRLF, comments, blank lines
    var c = off(
        "OFF\r\n# c\r\n\r\n3 1 0\r\n0 0 0\r\n1 0 0\r\n0 1 0\r\n3 0 1 2\r\n"
    )
    assert_same(a, c, "OFF with CRLF")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = off("COFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n" + tri)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = off("OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = off("OFF\n300000 1 0\n0 0 0\n")


def test_ply_errors() raises:
    var head = "ply\nformat ascii 1.0\nelement vertex 3\n"
    var xyz = "property float x\nproperty float y\nproperty float z\n"
    var faces = (
        "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
    )
    var body = "0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"
    var good = ply(head + xyz + faces + body)
    var want: List[List[Int]] = [[0, 1, 2]]
    assert_equal(good.polygons, want)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = ply(
            head
            + "property float x\nproperty float y\n"
            + faces
            + "0 0\n1 0\n0 1\n3 0 1 2\n"
        )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = ply(
            head
            + xyz
            + "element face 1\nproperty list uchar float"
            " vertex_indices\nend_header\n"
            + body
        )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = ply(
            head
            + xyz
            + "element face 1\nproperty list uchar int corners\nend_header\n"
            + body
        )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = ply(
            "ply\nformat binary_middle_endian 1.0\nelement vertex 3\n"
            + xyz
            + faces
        )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = ply("PLY\nend_header\n")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = ply(head + xyz + faces + "0 0 0\n1 0 0\n0 1 0\n3 0 1\n")
    # binary, cut short
    var data = List[Byte]()
    var header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 3\n" + xyz + faces
    )
    data.extend(Span(header.as_bytes()))
    for _ in range(20):
        data.append(0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = SimplePolygonMesh.from_bytes(data^, MeshFileType.PLY)


def test_stl_errors() raises:
    var data = List[Byte](length=84, fill=0)
    data[80] = 2  # two triangles, none there
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = SimplePolygonMesh.from_bytes(data^, MeshFileType.STL)
    var text = (
        "solid x\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0"
        " 0\nendloop\nendfacet\nendsolid\n"
    )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = SimplePolygonMesh.from_bytes(
            List[Byte](text.as_bytes()), MeshFileType.STL
        )
    var bad = "solid x\nfacet normal 0 0 1\nouter lop\n"
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = SimplePolygonMesh.from_bytes(
            List[Byte](bad.as_bytes()), MeshFileType.STL
        )


def test_file_types() raises:
    assert_true(MeshFileType.from_extension("a/b.OBJ") == MeshFileType.OBJ)
    assert_true(MeshFileType.from_extension("x.Ply") == MeshFileType.PLY)
    assert_true(MeshFileType.from_name("stl") == MeshFileType.STL)
    assert_true(MeshFileType.from_name("OFF") == MeshFileType.OFF)
    assert_equal(String(MeshFileType.OBJ), "obj")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = SimplePolygonMesh("mesh")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = SimplePolygonMesh("mesh.vtk")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .file):
        _ = SimplePolygonMesh("no/such/mesh.obj")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = SimplePolygonMesh.from_bytes(List[Byte](), MeshFileType.DETECT)
    var m = SimplePolygonMesh(String(FILES, "tet_gc.obj"))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        m.write_mesh(String(TMP, "/tet.ply"))
    var s = String()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        m.write_mesh_to(s, MeshFileType.OFF)


def test_reader_leaves_mesh_unchanged_on_error() raises:
    var m = SimplePolygonMesh(String(FILES, "tet_gc.obj"))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        m.read_mesh_from_bytes(
            List[Byte]("v 0 0 x\n".as_bytes()), MeshFileType.OBJ
        )
    assert_equal(m.n_vertices(), 4)
    assert_equal(m.n_faces(), 4)
    assert_true(
        m.read_mesh_from_file(String(t"{FILES}grid.off")) == MeshFileType.OFF
    )
    assert_equal(m.n_vertices(), 12)


# ===----------------------------------------------------------------------=== #
# Clean-ups: what geometry-central does differently, and errors
# ===----------------------------------------------------------------------=== #


def test_strip_unused_vertices_errors() raises:
    var m = obj("v 0 0 0\nv 1 0 0\nf 1 2 3\n")
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = m.strip_unused_vertices()
    assert_equal(m.n_vertices(), 2)


def test_strip_duplicate_faces_keeps_first() raises:
    # the same vertex set twice, in opposite orientations: the first stays
    var m = obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 3 2\nf 1 2 3\n")
    m.strip_duplicate_faces()
    var want: List[List[Int]] = [[0, 2, 1]]
    assert_equal(m.polygons, want)


def test_strip_repeated_faces_keeps_order() raises:
    # repeats in any rotation or orientation go, the first of each stays,
    # and the rest keep their order (with their texture coordinates)
    var m = obj(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nvt 0 0\nvt 1 0\nvt 0 1\n"
        "f 2/1 4/2 3/3\nf 1/1 2/2 3/3\nf 3/1 2/2 1/3\nf 1/1 2/2 4/3 3/3\n"
        "f 3/1 4/2 2/3\nf 2/1 1/2 3/3\nf 4/1 3/2 1/3 2/3\n"
    )
    m.strip_repeated_faces()
    var want: List[List[Int]] = [[1, 3, 2], [0, 1, 2], [0, 1, 3, 2]]
    assert_equal(m.polygons, want)
    assert_equal(len(m.param_coordinates), 3)
    assert_true(m.param_coordinates[1][1] == Vector2(1, 0))
    # vertices as a multiset; indices out of range and empty faces too
    var n = SimplePolygonMesh(
        [
            [0, 0, 1],
            [0, 1, 1],
            [1, 0, 0],
            [5, 6, 7],
            [7, 6, 5],
            [],
            [],
            [-1, 2],
        ],
        [Vector3(0.0, 0.0, 0.0), Vector3(1.0, 0.0, 0.0)],
    )
    n.strip_repeated_faces()
    var want_n: List[List[Int]] = [[0, 0, 1], [0, 1, 1], [5, 6, 7], [], [-1, 2]]
    assert_equal(n.polygons, want_n)
    # faces of eight or more vertices are compared sorted
    var big = SimplePolygonMesh(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [7, 6, 5, 4, 3, 2, 1, 0],
            [0, 1, 2, 3, 4, 5, 6, 6],
        ],
        List[Vector3](length=8, fill=Vector3(0.0, 0.0, 0.0)),
    )
    big.strip_repeated_faces()
    assert_equal(len(big.polygons), 2)


def test_triangulate_splits_texture_coordinates() raises:
    var m = obj(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf"
        " 1/1 2/2 3/3 4/4\n"
    )
    m.triangulate()
    var want: List[List[Int]] = [[0, 1, 2], [0, 2, 3]]
    assert_equal(m.polygons, want)
    assert_equal(len(m.param_coordinates), 2)
    assert_true(m.param_coordinates[1][2] == Vector2(0, 1))
    var bad = obj("v 0 0 0\nv 1 0 0\nf 1 2\n")
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        bad.triangulate()


def test_triangulate_nonconvex_faces() raises:
    """An L-shaped prism whose L faces start beside the reflex corner (so
    their fans would overlap), turned inside out, is oriented outward and
    triangulated into a closed surface of the prism's area and volume, its
    texture coordinates following the corners."""
    var l: List[Vector2] = [
        Vector2(2, 1),
        Vector2(1, 1),
        Vector2(1, 2),
        Vector2(0, 2),
        Vector2(0, 0),
        Vector2(2, 0),
    ]
    var text = String()
    for z in range(2):
        for p in l:
            text += String("v ", p.x, " ", p.y, " ", z, "\n")
            text += String("vt ", p.x, " ", p.y, "\n")

    def corner(i: Int) -> String:
        return String(" ", i + 1, "/", i + 1)

    text += "f" + corner(0)
    for i in range(5, 0, -1):
        text += corner(i)
    text += "\nf"
    for i in range(6):
        text += corner(6 + i)
    text += "\n"
    for i in range(6):
        var j = (i + 1) % 6
        text += String(
            "f", corner(i), corner(j), corner(6 + j), corner(6 + i), "\n"
        )
    var m = obj(text)
    for i in range(len(m.polygons)):
        m.polygons[i].reverse()
        m.param_coordinates[i].reverse()
    m.consistently_orient_faces()
    m.triangulate()
    assert_equal(len(m.polygons), 2 * 4 + 6 * 2)
    var area = 0.0
    var six_volumes = 0.0
    for f in range(len(m.polygons)):
        ref t = m.polygons[f]
        var a = m.vertex_coordinates[t[0]]
        var b = m.vertex_coordinates[t[1]]
        var c = m.vertex_coordinates[t[2]]
        area += 0.5 * (b - a).cross(c - a).norm()
        six_volumes += a.dot(b.cross(c))
        for k in range(3):
            var p = m.vertex_coordinates[t[k]]
            assert_true(m.param_coordinates[f][k] == Vector2(p.x, p.y))
    assert_equal(area, 2.0 * 3.0 + 8.0)
    assert_equal(six_volumes, 6.0 * 3.0)
    var mesh = ManifoldSurfaceMesh(m.polygons)
    assert_equal(mesh.n_boundary_loops(), 0)
    assert_equal(mesh.euler_characteristic(), 2)


def test_consistently_orient_faces_makes_a_mesh() raises:
    # the misoriented strips become a manifold, oriented mesh once the
    # nonmanifold fan is dropped
    var m = SimplePolygonMesh(String(FILES, "misoriented.obj"))
    m.consistently_orient_faces()
    var kept = List[List[Int]]()
    for i in range(6):
        kept.append(m.polygons[i].copy())
    var mesh = ManifoldSurfaceMesh(kept)
    assert_equal(mesh.n_faces(), 6)


# ===----------------------------------------------------------------------=== #
# Edges between the same vertices
# ===----------------------------------------------------------------------=== #


def _cube(
    mut faces: List[List[Int]],
    mut positions: List[Vector3],
    offset: Vector3,
    shared: Dict[Int, Int],
    triangles: Bool,
) raises:
    """Appends a unit cube at `offset`, outward, its corner `x + 2y + 4z`
    the vertex `shared[i]` if given."""
    var idx = List[Int]()
    for i in range(8):
        if i in shared:
            idx.append(shared[i])
        else:
            idx.append(len(positions))
            positions.append(
                offset
                + Vector3(
                    Float64(i & 1), Float64((i >> 1) & 1), Float64(i >> 2)
                )
            )
    var quads: List[List[Int]] = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ]
    for q in quads:
        if triangles:
            faces.append([idx[q[0]], idx[q[1]], idx[q[2]]])
            faces.append([idx[q[0]], idx[q[2]], idx[q[3]]])
        else:
            faces.append([idx[q[0]], idx[q[1]], idx[q[2]], idx[q[3]]])


def _cubes_sharing_an_edge(triangles: Bool) raises -> VertexPositionGeometry:
    """Returns two cube-shaped cavities (faces inward) sharing the edge
    (1, 1, 0) -- (1, 1, 1) (vertices 3 and 7), repaired: the repair joins
    them there (two solid cubes it would pull apart), so one surface has two
    edges between 3 and 7."""
    var faces = List[List[Int]]()
    var positions = List[Vector3]()
    _cube(faces, positions, Vector3(0, 0, 0), Dict[Int, Int](), triangles)
    var shared = Dict[Int, Int]()
    shared[0] = 3
    shared[4] = 7
    _cube(faces, positions, Vector3(1, 1, 0), shared, triangles)
    for i in range(len(faces)):
        faces[i].reverse()
    var soup = make_parameterized_surface_mesh_and_geometry(
        faces, positions, List[List[Vector2]]()
    )
    soup.repair()
    return soup.to_manifold_geometry()


def _repeated_edges(mesh: ManifoldSurfaceMesh) -> Int:
    """Returns the number of edges after the first between two vertices."""
    var seen = Dict[Int, Bool]()
    var n = 0
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        var a = mesh.vertex(h).index()
        var b = mesh.tip_vertex(h).index()
        var key = min(a, b) * mesh.n_vertices() + max(a, b)
        if key in seen:
            n += 1
        seen[key] = True
    return n


def _area(mut geom: VertexPositionGeometry) raises -> Float64:
    geom.require[Quantity.FACE_AREAS]()
    var sum = 0.0
    for f in geom.mesh().faces():
        sum += geom.face_areas()[f]
    return sum


def test_write_repeated_edges_kept() raises:
    """By default the faces are written as they are: the file lists four
    halfedges between 3 and 7, which a manifold reader rejects."""
    make_tmp()
    var geom = _cubes_sharing_an_edge(triangles=True)
    ref mesh = geom.mesh()
    assert_equal(_repeated_edges(mesh), 1)
    assert_equal(mesh.n_connected_components(), 1)
    var out = String(TMP, "/cubes_keep.obj")
    write_surface_mesh(geom, out)
    assert_equal(SimplePolygonMesh(out).polygons, mesh.get_face_vertex_list())
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = read_manifold_surface_mesh(out)


def test_write_repeated_edges_split() raises:
    """With `RepeatedEdges.SPLIT` the second edge between 3 and 7 is split
    at its midpoint, its two triangles in two: the file reads back without
    repair as the same surface."""
    make_tmp()
    var geom = _cubes_sharing_an_edge(triangles=True)
    ref mesh = geom.mesh()
    var out = String(TMP, "/cubes_split.obj")
    write_surface_mesh(geom, out, repeated_edges=RepeatedEdges.SPLIT)
    var back = read_manifold_surface_mesh(out)
    ref m = back.mesh()
    m.validate_connectivity()
    assert_equal(m.n_vertices(), mesh.n_vertices() + 1)
    assert_equal(m.n_edges(), mesh.n_edges() + 3)
    assert_equal(m.n_faces(), mesh.n_faces() + 2)
    assert_equal(m.euler_characteristic(), mesh.euler_characteristic())
    assert_equal(m.n_connected_components(), 1)
    assert_equal(m.n_boundary_loops(), 0)
    assert_equal(_repeated_edges(m), 0)
    # the old vertices kept, the new one at the midpoint
    for v in mesh.vertices():
        assert_true(
            back.vertex_positions()[m.vertex(v.index())]
            == geom.vertex_positions()[v]
        )
    var mid = back.vertex_positions()[m.vertex(mesh.n_vertices())]
    assert_true(mid == Vector3(1.0, 1.0, 0.5))
    # faces away from the split edge kept as they were
    var before = mesh.get_face_vertex_list()
    var after = m.get_face_vertex_list()
    var changed = 0
    for i in range(len(before)):
        if before[i] != after[i]:
            changed += 1
    assert_equal(changed, 2)
    assert_equal(_area(back), _area(geom))
    # written again, it is unchanged
    write_surface_mesh(back, out, repeated_edges=RepeatedEdges.SPLIT)
    assert_equal(SimplePolygonMesh(out).polygons, after)


def test_write_repeated_edges_split_texture_coordinates() raises:
    """A new corner's texture coordinates are the mean of its side's ends':
    with coordinates the vertices' (x, y), every corner's are its vertex's
    after the split too."""
    make_tmp()
    var geom = _cubes_sharing_an_edge(triangles=True)
    ref mesh = geom.mesh()
    var x = VertexData[Float64](mesh, 0.0)
    var y = VertexData[Float64](mesh, 0.0)
    for v in mesh.vertices():
        x[v] = geom.vertex_positions()[v].x
        y[v] = geom.vertex_positions()[v].y
    var out = String(TMP, "/cubes_split_uv.obj")
    write_surface_mesh(
        geom,
        pack_to_param(mesh, x, y),
        out,
        repeated_edges=RepeatedEdges.SPLIT,
    )
    var back = read_parameterized_manifold_surface_mesh(out)
    ref m = back.geometry.mesh()
    assert_equal(m.n_faces(), mesh.n_faces() + 2)
    for c in m.corners():
        var p = back.geometry.vertex_positions()[m.vertex(c)]
        assert_true(back.param[c] == Vector2(p.x, p.y))


def test_write_repeated_edges_split_polygons() raises:
    """On quads the new vertex becomes a corner of the two faces at the
    split edge (pentagons, with a straight angle there)."""
    make_tmp()
    var geom = _cubes_sharing_an_edge(triangles=False)
    ref mesh = geom.mesh()
    assert_equal(_repeated_edges(mesh), 1)
    var out = String(TMP, "/quad_cubes_split.obj")
    write_surface_mesh(geom, out, repeated_edges=RepeatedEdges.SPLIT)
    var back = read_manifold_surface_mesh(out)
    ref m = back.mesh()
    assert_equal(m.n_vertices(), mesh.n_vertices() + 1)
    assert_equal(m.n_edges(), mesh.n_edges() + 1)
    assert_equal(m.n_faces(), mesh.n_faces())
    assert_equal(m.euler_characteristic(), mesh.euler_characteristic())
    assert_equal(_repeated_edges(m), 0)
    var pentagons = 0
    for f in m.faces():
        if m.degree(f) == 5:
            pentagons += 1
    assert_equal(pentagons, 2)
    assert_equal(_area(back), _area(geom))


def test_repaired_mesh_reads_back_repaired() raises:
    """A repaired mesh written as it is (two edges between vertices 3 and
    7 in the cavities) reads back with `repair=True` glued the same way,
    whatever the input's face order and orientations: the repair pairs the
    faces at an edge by angle."""
    make_tmp()
    var out = String(TMP, "/repaired.obj")
    var seed: UInt64 = 2026
    for inward in [False, True]:
        for _ in range(20):
            var faces = List[List[Int]]()
            var positions = List[Vector3]()
            _cube(faces, positions, Vector3(0, 0, 0), Dict[Int, Int](), True)
            var shared = Dict[Int, Int]()
            shared[0] = 3
            shared[4] = 7
            _cube(faces, positions, Vector3(1, 1, 0), shared, True)
            for i in range(len(faces) - 1, 0, -1):
                seed = seed * 6364136223846793005 + 1442695040888963407
                var j = Int((seed >> 33) % UInt64(i + 1))
                faces.swap_elements(i, j)
            for i in range(len(faces)):
                seed = seed * 6364136223846793005 + 1442695040888963407
                if inward != ((seed >> 40) & 7 == 0):
                    faces[i].reverse()
            var soup = make_parameterized_surface_mesh_and_geometry(
                faces, positions, List[List[Vector2]]()
            )
            soup.repair()
            var geom = soup.to_manifold_geometry()
            write_surface_mesh(geom, out)
            var back = read_manifold_surface_mesh(out, repair=True)
            ref m = geom.mesh()
            ref b = back.mesh()
            assert_equal(b.get_face_vertex_list(), m.get_face_vertex_list())
            for h in m.halfedges():
                var t = m.twin(h)
                var u = b.twin(b.halfedge(h.index()))
                assert_equal(b.is_interior(u), m.is_interior(t))
                if m.is_interior(t):
                    assert_equal(b.face(u).index(), m.face(t).index())


def test_write_without_repeated_edges_split() raises:
    """`RepeatedEdges.SPLIT` changes nothing on a mesh without repeated
    edges."""
    make_tmp()
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var out = String(TMP, "/bob_split.obj")
    write_surface_mesh(geom, out, repeated_edges=RepeatedEdges.SPLIT)
    var soup = SimplePolygonMesh(out)
    assert_equal(soup.polygons, geom.mesh().get_face_vertex_list())
    assert_equal(len(soup.vertex_coordinates), geom.mesh().n_vertices())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
