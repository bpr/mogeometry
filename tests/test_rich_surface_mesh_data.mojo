# RichSurfaceMeshData and PlyData against geometry-central:
# tests/data/rich_surface_mesh_data/reference.txt is written by
# tests/data/rich_surface_mesh_data/reference.cpp (`pixi run -e ref
# ref-data`), which writes the PLY files in files/ with geometry-central's
# RichSurfaceMeshData (meshes after collapses, splits, and insertions; data
# of every type on every kind of element; every encoding) and records what
# its getters read back. The port must read those files to the same values,
# rebuild the same meshes, and write the same bytes. The other tests check
# the PLY layer (happly's type rules, lists, comments, errors) and the
# port's fixes by exact answers.

from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from mogeometry import (
    BoundaryLoop,
    Corner,
    Edge,
    EdgeData,
    EdgeLengthGeometry,
    ElementKind,
    Face,
    Halfedge,
    ManifoldSurfaceMesh,
    MeshData,
    PlyData,
    PlyFormat,
    Quantity,
    RichSurfaceMeshData,
    SurfaceMesh,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    read_manifold_mesh_and_data,
    read_mesh_and_data,
)
from mogeometry.errors import GeometryError
from mogeometry.utilities import ElementMesh, MeshElement
from mogeometry.utilities.scan import read_file_bytes

comptime REFERENCE = "tests/data/rich_surface_mesh_data/reference.txt"
comptime HAPPLY_COMMENT = (
    "comment Written with hapPLY (https://github.com/nmwsharp/happly)\n"
)


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


struct Get(Copyable, Movable):
    """A getter geometry-central ran on a file it read back."""

    var element: String
    var name: String
    var type: String
    var ok: Bool
    var values: List[Int]
    """Integers, or the bits of the double."""

    def __init__(out self, element: String, name: String, type: String):
        self.element = element
        self.name = name
        self.type = type
        self.ok = False
        self.values = List[Int]()


struct FileRecord(Copyable, Movable):
    """A file geometry-central wrote, and what it read back from it."""

    var path: String
    var format: String
    var read_ok: Bool
    var valid: Bool
    var gets: List[Get]
    var has_colors: Bool
    var colors_ok: Bool
    var colors: List[Int]

    def __init__(out self, path: String, format: String):
        self.path = path
        self.format = format
        self.read_ok = False
        self.valid = False
        self.gets = List[Get]()
        self.has_colors = False
        self.colors_ok = False
        self.colors = List[Int]()


struct Case(Copyable, Movable):
    """A mesh, its mutations, and the files written from it."""

    var name: String
    var general: Bool
    var faces: List[List[Int]]
    var mutations: List[List[String]]
    var compressed: Bool
    var files: List[FileRecord]

    def __init__(out self, name: String, general: Bool):
        self.name = name
        self.general = general
        self.faces = List[List[Int]]()
        self.mutations = List[List[String]]()
        self.compressed = True
        self.files = List[FileRecord]()

    def has_geometry(self) -> Bool:
        return self.name != "grown" and not self.general

    def colors(self) -> Int:
        """0 none, 1 uchar, 2 float (as the driver writes them)."""
        if self.name == "grid":
            return 1
        if self.name == "collapsed":
            return 2
        return 0


def _u64_bits(s: String) raises -> Int:
    """Parses an unsigned 64-bit decimal into the Int with its bits."""
    var x: UInt64 = 0
    for b in s.as_bytes():
        x = x * 10 + UInt64(Int(b) - ord("0"))
    return Int(bitcast[.int64](x))


def _cases() raises -> List[Case]:
    var text = String(from_utf8=Span(read_file_bytes(REFERENCE)))
    var out = List[Case]()
    for line in text.splitlines():
        var w = List(line.split())
        if len(w) == 0:
            continue
        var key = String(w[0])
        if key == "case":
            out.append(Case(String(w[1]), w[2] == "general"))
            continue
        ref c = out[len(out) - 1]
        match key:
            case "face":
                var f = List[Int]()
                for k in range(2, len(w)):
                    f.append(atol(w[k]))
                c.faces.append(f^)
            case "collapse" | "split" | "insert":
                var m = List[String]()
                for x in w:
                    m.append(String(x))
                c.mutations.append(m^)
            case "compressed":
                c.compressed = w[1] == "1"
            case "file":
                c.files.append(FileRecord(String(w[1]), String(w[2])))
            case "read":
                c.files[len(c.files) - 1].read_ok = w[1] == "ok"
            case "valid":
                c.files[len(c.files) - 1].valid = w[1] == "1"
            case "get":
                var g = Get(String(w[1]), String(w[2]), String(w[3]))
                g.ok = w[4] == "ok"
                if g.ok:
                    var is_float = g.type == "double" or g.type == "float"
                    for k in range(6, len(w)):
                        g.values.append(
                            _u64_bits(String(w[k])) if is_float else atol(w[k])
                        )
                c.files[len(c.files) - 1].gets.append(g^)
            case "colors":
                ref f = c.files[len(c.files) - 1]
                f.has_colors = True
                f.colors_ok = w[1] == "ok"
                if f.colors_ok:
                    for k in range(3, len(w)):
                        f.colors.append(_u64_bits(String(w[k])))
            case _:
                pass
    if len(out) == 0:
        raise Error(t"no cases in {REFERENCE}")
    return out^


def _mesh(c: Case) raises -> ManifoldSurfaceMesh:
    """The case's mesh after its mutations, checking their outcomes."""
    var mesh = ManifoldSurfaceMesh(c.faces)
    for ref m in c.mutations:
        var at = String(c.name, ": ", m[0], " ", m[1])
        match m[0]:
            case "collapse":
                var v = mesh.collapse_edge_triangular(mesh.edge(atol(m[1])))
                assert_equal(v.is_valid(), m[2] == "ok", at)
            case "split":
                var h = mesh.split_edge_triangular(mesh.edge(atol(m[1])))
                assert_equal(mesh.vertex(h).index(), atol(m[2]), at)
            case _:
                var v = mesh.insert_vertex(mesh.face(atol(m[1])))
                assert_equal(v.index(), atol(m[2]), at)
    assert_equal(mesh.is_compressed(), c.compressed, c.name)
    return mesh^


def _format(name: String) -> PlyFormat:
    if name == "ascii":
        return PlyFormat.ASCII
    if name == "binary":
        return PlyFormat.BINARY
    return PlyFormat.BINARY_BIG_ENDIAN


# ===----------------------------------------------------------------------=== #
# Getting values by element and type name
# ===----------------------------------------------------------------------=== #


def _values[
    E: MeshElement, dtype: DType
](
    data: RichSurfaceMeshData, mesh: Some[ElementMesh], name: String
) raises GeometryError -> List[Int]:
    """A getter's values in element order, as the reference records them."""
    var got = data.get_element_property[E, dtype](mesh, name)
    var out = List[Int]()
    for i in range(len(got)):
        if mesh.has_element(E.KIND, i):
            comptime if dtype.is_floating_point():
                out.append(Int(bitcast[.int64](Float64(got[i]))))
            else:
                out.append(Int(got[i]))
    return out^


def _get_kind[
    E: MeshElement
](
    data: RichSurfaceMeshData,
    mesh: Some[ElementMesh],
    name: String,
    type: String,
) raises GeometryError -> List[Int]:
    if type == "double":
        return _values[E, DType.float64](data, mesh, name)
    if type == "float":
        return _values[E, DType.float32](data, mesh, name)
    if type == "int":
        return _values[E, DType.int32](data, mesh, name)
    if type == "short":
        return _values[E, DType.int16](data, mesh, name)
    if type == "char":
        return _values[E, DType.int8](data, mesh, name)
    if type == "uint":
        return _values[E, DType.uint32](data, mesh, name)
    if type == "ushort":
        return _values[E, DType.uint16](data, mesh, name)
    if type == "uchar":
        return _values[E, DType.uint8](data, mesh, name)
    raise GeometryError(.value, t"unknown type {type}")


def _get(
    data: RichSurfaceMeshData, mesh: Some[ElementMesh], g: Get
) raises GeometryError -> List[Int]:
    if g.element == "vertex":
        return _get_kind[Vertex](data, mesh, g.name, g.type)
    if g.element == "halfedge":
        return _get_kind[Halfedge](data, mesh, g.name, g.type)
    if g.element == "corner":
        return _get_kind[Corner](data, mesh, g.name, g.type)
    if g.element == "edge":
        return _get_kind[Edge](data, mesh, g.name, g.type)
    if g.element == "face":
        return _get_kind[Face](data, mesh, g.name, g.type)
    return _get_kind[BoundaryLoop](data, mesh, g.name, g.type)


def _check_gets(
    data: RichSurfaceMeshData, mesh: Some[ElementMesh], f: FileRecord
) raises:
    for ref g in f.gets:
        var at = String(f.path, ": get ", g.element, " ", g.name, " ", g.type)
        if not g.ok:
            with assert_raises[GeometryError]():
                _ = _get(data, mesh, g)
            continue
        var got = _get(data, mesh, g)
        assert_equal(len(got), len(g.values), at)
        for i in range(len(got)):
            assert_equal(got[i], g.values[i], String(t"{at} [{i}]"))


# ===----------------------------------------------------------------------=== #
# The port's data, as the driver builds it
# ===----------------------------------------------------------------------=== #


def _add_properties(
    mut data: RichSurfaceMeshData, mesh: Some[ElementMesh], manifold: Bool
) raises:
    """`addProperties` of the driver."""
    var v_float = MeshData[Vertex, Float32](mesh, 0)
    var v_char = MeshData[Vertex, Int8](mesh, 0)
    for i in range(len(v_float)):
        v_float[i] = Float32(i) / 8.0
        v_char[i] = Int8(i % 200 - 100)
    data.add_vertex_property(mesh, "v_float", v_float)
    data.add_vertex_property(mesh, "v_char", v_char)
    var he_int = MeshData[Halfedge, Int32](mesh, 0)
    for i in range(len(he_int)):
        he_int[i] = Int32(i * 3 - 50)
    data.add_halfedge_property(mesh, "he_int", he_int)
    var c_double = MeshData[Corner, Float64](mesh, 0)
    for i in range(len(c_double)):
        c_double[i] = Float64(i) * 0.5 + 0.25
    data.add_corner_property(mesh, "c_double", c_double)
    var e_uchar = MeshData[Edge, UInt8](mesh, 0)
    for i in range(len(e_uchar)):
        e_uchar[i] = UInt8(i % 256)
    data.add_edge_property(mesh, "e_uchar", e_uchar)
    var f_short = MeshData[Face, Int16](mesh, 0)
    var f_ushort = MeshData[Face, UInt16](mesh, 0)
    for i in range(len(f_short)):
        f_short[i] = Int16(-i)
        f_ushort[i] = UInt16(i * 2)
    data.add_face_property(mesh, "f_short", f_short)
    data.add_face_property(mesh, "f_ushort", f_ushort)
    if manifold:
        var bl_uint = MeshData[BoundaryLoop, UInt32](mesh, 0)
        for i in range(len(bl_uint)):
            bl_uint[i] = UInt32(4000000000 - i)
        data.add_boundary_loop_property(mesh, "bl_uint", bl_uint)


def _add_colors(
    mut data: RichSurfaceMeshData, mesh: Some[ElementMesh], as_float: Bool
) raises:
    """`addColors` of the driver."""
    if as_float:
        var r = MeshData[Vertex, Float32](mesh, 0)
        var g = MeshData[Vertex, Float32](mesh, 0)
        var b = MeshData[Vertex, Float32](mesh, 0)
        for i in range(len(r)):
            r[i] = Float32(i % 5) / 4.0
            g[i] = 0.5
            b[i] = Float32(i % 3) / 2.0
        data.add_vertex_property(mesh, "red", r)
        data.add_vertex_property(mesh, "green", g)
        data.add_vertex_property(mesh, "blue", b)
    else:
        var r = MeshData[Vertex, UInt8](mesh, 0)
        var g = MeshData[Vertex, UInt8](mesh, 0)
        var b = MeshData[Vertex, UInt8](mesh, 0)
        for i in range(len(r)):
            r[i] = UInt8(i * 7 % 256)
            g[i] = 255
            b[i] = UInt8(i % 256)
        data.add_vertex_property(mesh, "red", r)
        data.add_vertex_property(mesh, "green", g)
        data.add_vertex_property(mesh, "blue", b)


def _port_data(
    c: Case, mesh: ManifoldSurfaceMesh, reference: PlyData
) raises -> RichSurfaceMeshData:
    """The port's data for a manifold case, added in the driver's order;
    positions and edge lengths are taken from geometry-central's file."""
    var data = RichSurfaceMeshData(mesh)
    data.add_mesh_connectivity(mesh)
    if c.has_geometry():
        ref v = reference.element("vertex")
        var x = v.get_property[.float64]("x")
        var y = v.get_property[.float64]("y")
        var z = v.get_property[.float64]("z")
        var positions = VertexData[Vector3](mesh, Vector3.zero())
        var k = 0
        for vert in mesh.vertices():
            positions[vert] = Vector3(x[k], y[k], z[k])
            k += 1
        var geom = VertexPositionGeometry(mesh.copy(), positions^)
        data.add_geometry(geom)
        var raw = reference.element("edge").get_property[.float64](
            "intrinsic_edge_lengths"
        )
        var lengths = EdgeData[Float64](mesh, 0.0)
        k = 0
        for e in mesh.edges():
            lengths[e] = raw[k]
            k += 1
        var intrinsic = EdgeLengthGeometry(mesh.copy(), lengths^)
        data.add_intrinsic_geometry(intrinsic)
    _add_properties(data, mesh, True)
    if c.colors() > 0:
        _add_colors(data, mesh, c.colors() == 2)
    return data^


def _without_happly_comment(bytes: List[Byte]) -> List[Byte]:
    """geometry-central's file without the comment happly adds."""
    var text = String(from_utf8_lossy=Span(bytes))
    guard case .some(at) = text.find(HAPPLY_COMMENT) else:
        return bytes.copy()
    var out = List[Byte](capacity=len(bytes))
    var skip = HAPPLY_COMMENT.byte_length()
    for i in range(len(bytes)):
        if i < at or i >= at + skip:
            out.append(bytes[i])
    return out^


def _assert_same_ply(
    got: PlyData, want: PlyData, at: String, skip: String = ""
) raises:
    """The same elements, properties, types, and values (a property named
    `skip` is compared by the caller)."""
    assert_equal(len(got.elements), len(want.elements), at)
    for i in range(len(got.elements)):
        ref g = got.elements[i]
        ref w = want.elements[i]
        var ate = String(at, ": element ", w.name)
        assert_equal(g.name, w.name, ate)
        assert_equal(g.count, w.count, ate)
        assert_equal(len(g.properties), len(w.properties), ate)
        for k in range(len(g.properties)):
            ref gp = g.properties[k]
            ref wp = w.properties[k]
            var atp = String(ate, " property ", wp.name)
            assert_equal(gp.name, wp.name, atp)
            assert_equal(gp.type, wp.type, atp)
            assert_equal(gp.is_list, wp.is_list, atp)
            assert_equal(len(gp.starts), len(wp.starts), atp)
            for j in range(len(gp.starts)):
                assert_equal(gp.starts[j], wp.starts[j], atp)
            if wp.name == skip:
                continue
            assert_equal(len(gp.values), len(wp.values), atp)
            for j in range(len(gp.values)):
                assert_equal(gp.values[j], wp.values[j], String(t"{atp} [{j}]"))


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #


def test_reads_geometry_centrals_files() raises:
    var n = 0
    for ref c in _cases():
        for ref f in c.files:
            assert_true(f.read_ok, f.path)
            if not f.valid:
                # geometry-central read its own file back broken; the port
                # refuses it
                with assert_raises(
                    check=lambda (e: GeometryError): e.kind == .connectivity
                ):
                    _ = read_manifold_mesh_and_data(f.path)
                continue
            if c.general:
                var back = read_mesh_and_data(f.path)
                _check_gets(back.data, back.mesh, f)
                with assert_raises(
                    check=lambda (e: GeometryError): e.kind == .format
                ):
                    _ = read_manifold_mesh_and_data(f.path)
            else:
                var back = read_manifold_mesh_and_data(f.path)
                _check_gets(back.data, back.mesh, f)
                if f.has_colors:
                    var colors = back.data.get_vertex_colors(back.mesh)
                    var k = 0
                    for v in back.mesh.vertices():
                        for j in range(3):
                            assert_equal(
                                Int(bitcast[.int64](colors[v][j])),
                                f.colors[k],
                                f.path,
                            )
                            k += 1
                with assert_raises(
                    check=lambda (e: GeometryError): e.kind == .format
                ):
                    _ = read_mesh_and_data(f.path)
            n += 1
    assert_equal(n, 11)


def test_reads_the_same_mesh() raises:
    # the mesh read from geometry-central's file is the port's after the
    # same mutations, array for array (so every element is the same)
    for ref c in _cases():
        if c.general:
            continue
        var mesh = _mesh(c)
        var mine = RichSurfaceMeshData(mesh)
        mine.add_mesh_connectivity(mesh)
        for ref f in c.files:
            var theirs = PlyData.read(f.path)
            for name in [
                "gc_internal_vertex",
                "gc_internal_halfedge",
                "gc_internal_edge",
                "gc_internal_face",
                "gc_internal_bl",
            ]:
                ref g = mine.ply.element(name)
                ref w = theirs.element(name)
                assert_equal(g.count, w.count, String(t"{f.path} {name}"))
                for ref wp in w.properties:
                    ref gp = g.property(wp.name)
                    var at = String(f.path, " ", wp.name)
                    for i in range(len(wp.values)):
                        var want = wp.values[i]
                        if (
                            c.name == "grown"
                            and wp.name == "gc_internal_heFaceArr"
                        ):
                            # geometry-central's boundary halfedges keep the
                            # face index of their loop in the grown arrays
                            var gap = (
                                mesh.n_faces_capacity() - mesh.face_index_size()
                            )
                            if gp.values[i] >= Float64(mesh.face_index_size()):
                                want -= Float64(gap)
                        assert_equal(gp.values[i], want, String(t"{at} [{i}]"))
            if f.valid:
                var back = read_manifold_mesh_and_data(f.path)
                assert_equal(back.mesh.n_vertices(), mesh.n_vertices())
                assert_equal(back.mesh.n_halfedges(), mesh.n_halfedges())
                # compressed exactly when nothing is deleted (geometry-central's
                # array constructor's rule), whatever the arrays' capacity
                assert_equal(
                    back.mesh.is_compressed(),
                    back.mesh.n_halfedges() == back.mesh.halfedge_index_size()
                    and back.mesh.n_vertices() == back.mesh.vertex_index_size(),
                )
                for v in mesh.vertices():
                    assert_true(
                        back.mesh.has_element(ElementKind.VERTEX, v.index())
                    )


def test_writes_geometry_centrals_bytes() raises:
    var binary = 0
    for ref c in _cases():
        if c.general:
            continue
        var mesh = _mesh(c)
        for ref f in c.files:
            var reference = PlyData.read(f.path)
            var data = _port_data(c, mesh, reference)
            data.output_format = _format(f.format)
            var bytes = data.to_bytes()
            if c.name == "grown":
                _assert_same_ply(
                    PlyData(bytes.copy()),
                    reference,
                    f.path,
                    "gc_internal_heFaceArr",
                )
            elif f.format == "ascii":
                # floats are written in fewer digits; the values are equal
                _assert_same_ply(PlyData(bytes.copy()), reference, f.path)
            else:
                var want = _without_happly_comment(read_file_bytes(f.path))
                assert_equal(len(bytes), len(want), f.path)
                for i in range(len(bytes)):
                    assert_equal(
                        bytes[i], want[i], String(t"{f.path} byte {i}")
                    )
                binary += 1
            # and the port reads its own file back to the same mesh and data
            var back = read_manifold_mesh_and_data(bytes^)
            if c.name != "grown":
                _check_gets(back.data, back.mesh, f)
            assert_equal(back.mesh.n_faces(), mesh.n_faces())
            assert_equal(back.mesh.n_boundary_loops(), mesh.n_boundary_loops())
            back.mesh.validate_connectivity()
    assert_equal(binary, 6)


def test_general_mesh() raises:
    for ref c in _cases():
        if not c.general:
            continue
        var mesh = SurfaceMesh(c.faces)
        for ref f in c.files:
            var reference = PlyData.read(f.path)
            var data = RichSurfaceMeshData(mesh)
            data.add_mesh_connectivity(mesh)
            _add_properties(data, mesh, False)
            data.output_format = _format(f.format)
            var bytes = data.to_bytes()
            if f.format == "ascii":
                _assert_same_ply(PlyData(bytes.copy()), reference, f.path)
            else:
                var want = _without_happly_comment(read_file_bytes(f.path))
                assert_equal(len(bytes), len(want), f.path)
                for i in range(len(bytes)):
                    assert_equal(
                        bytes[i], want[i], String(t"{f.path} byte {i}")
                    )
            var back = read_mesh_and_data(bytes^)
            _check_gets(back.data, back.mesh, f)
            assert_equal(back.mesh.n_edges(), mesh.n_edges())
            assert_equal(
                back.mesh.get_face_vertex_list(), mesh.get_face_vertex_list()
            )


# ===----------------------------------------------------------------------=== #
# Exact answers: the mesh data
# ===----------------------------------------------------------------------=== #


def _check_has_element(mesh: ManifoldSurfaceMesh) raises:
    """has_element agrees with the iterators, kind by kind."""

    def check(mesh: ManifoldSurfaceMesh, kind: Int, indices: List[Int]) raises:
        var k = 0
        for i in range(mesh.element_capacity(kind)):
            if mesh.has_element(kind, i):
                assert_equal(i, indices[k])
                k += 1
        assert_equal(k, len(indices))

    var vs = List[Int]()
    for v in mesh.vertices():
        vs.append(v.index())
    check(mesh, ElementKind.VERTEX, vs)
    var hs = List[Int]()
    for h in mesh.halfedges():
        hs.append(h.index())
    check(mesh, ElementKind.HALFEDGE, hs)
    var cs = List[Int]()
    for c in mesh.corners():
        cs.append(c.index())
    check(mesh, ElementKind.CORNER, cs)
    var es = List[Int]()
    for e in mesh.edges():
        es.append(e.index())
    check(mesh, ElementKind.EDGE, es)
    var fs = List[Int]()
    for f in mesh.faces():
        fs.append(f.index())
    check(mesh, ElementKind.FACE, fs)
    var bs = List[Int]()
    for b in mesh.boundary_loops():
        bs.append(b.index())
    check(mesh, ElementKind.BOUNDARY_LOOP, bs)


def test_has_element_follows_the_iterators() raises:
    for ref c in _cases():
        if not c.general:
            _check_has_element(_mesh(c))


def test_grown_mesh_round_trips() raises:
    # geometry-central's own file of this mesh reads back broken; the
    # port's reads back as the mesh, with its boundary loop's data
    var c = Case("grown", False)
    for ref k in _cases():
        if k.name == "grown":
            c = k.copy()
    var mesh = _mesh(c)
    assert_true(mesh.n_faces_capacity() > mesh.face_index_size())
    var data = RichSurfaceMeshData(mesh)
    data.add_mesh_connectivity(mesh)
    var loops = MeshData[BoundaryLoop, Int32](mesh, 0)
    for b in mesh.boundary_loops():
        loops[b] = 77
    data.add_boundary_loop_property(mesh, "tag", loops)
    var back = read_manifold_mesh_and_data(data.to_bytes())
    back.mesh.validate_connectivity()
    assert_equal(back.mesh.n_boundary_loops(), 1)
    assert_equal(back.mesh.get_face_vertex_list(), mesh.get_face_vertex_list())
    var tag = back.data.get_boundary_loop_property[.int32](back.mesh, "tag")
    for b in back.mesh.boundary_loops():
        assert_equal(tag[b], 77)
        # the loop is the same cycle of vertices
        var want = List[Int]()
        for h in mesh.adjacent_halfedges(mesh.boundary_loop(b.index())):
            want.append(mesh.vertex(h).index())
        var got = List[Int]()
        for h in back.mesh.adjacent_halfedges(b):
            got.append(back.mesh.vertex(h).index())
        assert_equal(got, want)


def test_wrong_mesh_raises() raises:
    var a = ManifoldSurfaceMesh([[0, 1, 2], [0, 2, 3]])
    var b = ManifoldSurfaceMesh([[0, 1, 2], [0, 2, 3], [0, 3, 4]])
    var data = RichSurfaceMeshData(a)
    var values = VertexData[Float64](b, 1.0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        data.add_vertex_property(b, "u", values)
    data.add_mesh_connectivity(a)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .state):
        data.add_mesh_connectivity(a)
    # compressed since: the indices may have moved
    var c = ManifoldSurfaceMesh([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]])
    var on_c = RichSurfaceMeshData(c)
    _ = c.collapse_edge_triangular(c.edge(0))
    c.compress()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        _ = on_c.get_vertex_property[.float64](c, "x")


def test_errors() raises:
    var mesh = ManifoldSurfaceMesh([[0, 1, 2], [0, 2, 3]])
    var data = RichSurfaceMeshData(mesh)
    data.add_vertex_property(mesh, "u", VertexData[Float64](mesh, 1.5))
    # a property of another length (the element was made for 4 vertices)
    data.ply.element("vertex").count = 5
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = data.to_bytes()
    data.ply.element("vertex").count = 4
    with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
        _ = data.get_vertex_property[.float64](mesh, "w")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
        _ = data.get_face_property[.float64](mesh, "u")
    # a file without connectivity
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = read_manifold_mesh_and_data(data.to_bytes())
    # Int data is written as int, and must fit
    var big = VertexData[Int](mesh, 7)
    data.add_vertex_property(mesh, "i", big)
    assert_equal(data.ply.element("vertex").property("i").type_name(), "int")
    big[mesh.vertex(2)] = 1 << 40
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        data.add_vertex_property(mesh, "i", big)
    # colors that are neither uchar nor float
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = data.get_vertex_colors(mesh)


def test_corrupt_arrays_raise() raises:
    var mesh = ManifoldSurfaceMesh([[0, 1, 2], [0, 2, 3], [0, 3, 1]])
    var data = RichSurfaceMeshData(mesh)
    data.add_mesh_connectivity(mesh)
    # an index out of range
    var bad = data.ply.copy()
    bad.element("gc_internal_halfedge").property(
        "gc_internal_heNextArr"
    ).values[3] = 1000.0
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = read_manifold_mesh_and_data(bad.to_bytes(PlyFormat.BINARY))
    # in range, but not a mesh
    var swapped = data.ply.copy()
    ref next = (
        swapped.element("gc_internal_halfedge")
        .property("gc_internal_heNextArr")
        .values
    )
    var t = next[0]
    next[0] = next[1]
    next[1] = t
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = read_manifold_mesh_and_data(swapped.to_bytes(PlyFormat.BINARY))
    # the general reader's arrays have no deleted elements
    var book = SurfaceMesh([[0, 1, 2], [1, 0, 3], [0, 1, 4]])
    var general = RichSurfaceMeshData(book)
    general.add_mesh_connectivity(book)
    general.ply.element("gc_internal_face").property(
        "gc_internal_fHalfedgeArr"
    ).values[1] = Float64(0xFFFFFFFF)
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = read_mesh_and_data(general.to_bytes())


def test_geometries_round_trip() raises:
    var mesh = ManifoldSurfaceMesh([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])
    var positions = VertexData[Vector3](mesh, Vector3.zero())
    positions[mesh.vertex(0)] = Vector3(0.1, 0.2, 0.3)
    positions[mesh.vertex(1)] = Vector3(1.0, 0.0, -0.5)
    positions[mesh.vertex(2)] = Vector3(0.0, 1.0, 1e-7)
    positions[mesh.vertex(3)] = Vector3(-3.0, 2.0, 1.0)
    var geom = VertexPositionGeometry(mesh.copy(), positions^)
    var data = RichSurfaceMeshData(mesh)
    data.add_mesh_connectivity(mesh)
    data.add_geometry(geom)
    data.add_intrinsic_geometry(geom)
    for format in [
        PlyFormat.ASCII,
        PlyFormat.BINARY,
        PlyFormat.BINARY_BIG_ENDIAN,
    ]:
        data.output_format = format
        var back = read_manifold_mesh_and_data(data.to_bytes())
        var g2 = back.data.get_geometry(back.mesh.copy())
        for v in mesh.vertices():
            assert_equal(
                g2.vertex_positions()[g2.mesh().vertex(v.index())],
                geom.vertex_positions()[v],
            )
        var lengths = back.data.get_intrinsic_geometry(back.mesh.copy())
        geom.require[Quantity.EDGE_LENGTHS]()
        for e in mesh.edges():
            assert_equal(
                lengths.edge_lengths_mut()[lengths.mesh().edge(e.index())],
                geom.edge_lengths()[e],
            )


# ===----------------------------------------------------------------------=== #
# Exact answers: PLY data
# ===----------------------------------------------------------------------=== #


def test_ply_type_rules() raises:
    var d = PlyData()
    d.add_element("e", 2)
    ref e = d.element("e")
    e.add_property[.int16]("s", [Int16(-3), Int16(4)])
    e.add_property[.uint32]("u", [UInt32(0), UInt32(0xFFFFFFFF)])
    e.add_property[.float32]("f", [Float32(0.1), Float32(2)])
    # the same kind, no narrower: taken
    assert_equal(e.get_property[.int32]("s")[0], -3)
    assert_equal(e.get_property[.int]("s")[1], 4)
    assert_equal(e.get_property[.uint64]("u")[1], 0xFFFFFFFF)
    assert_equal(e.get_property[.float64]("f")[0], Float64(Float32(0.1)))
    # narrower, other sign, other kind: refused
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = e.get_property[.int8]("s")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = e.get_property[.int32]("u")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = e.get_property[.float64]("s")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = e.get_property[.int32]("f")
    # a 64-bit value must fit in 32 bits
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        e.add_property[.int64]("w", [Int64(1) << 31, Int64(0)])
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        e.add_property[.uint64]("w", [UInt64(1) << 32, UInt64(0)])
    e.add_property[.int64]("w", [-(Int64(1) << 31), Int64(5)])
    assert_equal(e.property("w").type_name(), "int")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        e.add_property[.uint8]("x", [UInt8(1)])
    # replacing keeps one property of the name, last
    e.add_property[.uint8]("s", [UInt8(1), UInt8(2)])
    assert_equal(e.property_names(), ["u", "f", "w", "s"])


def test_ply_lists() raises:
    var d = PlyData()
    d.add_element("face", 3)
    var long = List[Int]()
    for i in range(300):
        long.append(i)
    var faces: List[List[Int]] = [[0, 1, 2], List[Int](), long^]
    d.add_face_indices(faces)
    d.element("face").add_list_property[.uint32](
        "u", [[UInt32(0xFFFFFFFF)], List[UInt32](), [UInt32(1), UInt32(2)]]
    )
    for format in [
        PlyFormat.ASCII,
        PlyFormat.BINARY,
        PlyFormat.BINARY_BIG_ENDIAN,
    ]:
        var bytes = d.to_bytes(format)
        # a list longer than 255 gets a uint count (happly throws)
        var text = String(from_utf8_lossy=Span(bytes))
        assert_true("property list uint int vertex_indices" in text)
        assert_true("property list uchar uint u" in text)
        var back = PlyData(bytes^)
        assert_equal(back.get_face_indices(), faces)
        var u = back.element("face").get_list_property_any_sign[.int32]("u")
        assert_equal(Int(u[0][0]), -1)  # converted as C converts
        assert_equal(len(u[1]), 0)
        with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
            _ = back.element("face").get_list_property[.int32]("u")
        with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
            _ = back.element("face").get_property[.int32]("u")


def test_ply_header() raises:
    var d = PlyData()
    d.comments.append("made by a test")
    d.obj_info.append("units: m")
    d.add_element("empty", 2)
    d.add_vertex_positions([Vector3(1.5, -2.0, 0.1), Vector3(3.0, 4.0, 5.0)])
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        d.add_element("empty", 1)
    for format in [
        PlyFormat.ASCII,
        PlyFormat.BINARY,
        PlyFormat.BINARY_BIG_ENDIAN,
    ]:
        var back = PlyData(d.to_bytes(format))
        assert_equal(back.comments, ["made by a test"])
        assert_equal(back.obj_info, ["units: m"])
        assert_equal(back.element_names(), ["empty", "vertex"])
        assert_equal(back.element("empty").count, 2)
        assert_equal(back.get_vertex_positions()[0], Vector3(1.5, -2.0, 0.1))
        assert_equal(back.get_vertex_positions()[1], Vector3(3.0, 4.0, 5.0))


def test_ply_float_text() raises:
    # floats are written in the fewest digits that read back as the float
    var d = PlyData()
    d.add_element("e", 3)
    d.element("e").add_property[.float32](
        "f", [Float32(0.1), Float32(1e-30), Float32(16777217)]
    )
    d.element("e").add_property[.float64]("d", [0.1, 1e-300, 2.0 / 3.0])
    var bytes = d.to_bytes(PlyFormat.ASCII)
    var text = String(from_utf8_lossy=Span(bytes))
    assert_true("\n0.1 0.1\n" in text, text)
    var back = PlyData(bytes^)
    var f = back.element("e").get_property[.float32]("f")
    assert_equal(f[0], Float32(0.1))
    assert_equal(f[1], Float32(1e-30))
    assert_equal(f[2], Float32(16777217))
    var x = back.element("e").get_property[.float64]("d")
    assert_equal(x[2], 2.0 / 3.0)


def test_ply_malformed() raises:
    var text = (
        "ply\nformat ascii 1.0\nelement e 2\nproperty uchar"
        " c\nend_header\n3\n300\n"
    )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = PlyData(List[Byte](text.as_bytes()))
    var short = (
        "ply\nformat binary_little_endian 1.0\nelement e 2\nproperty int"
        " c\nend_header\n\x01\x00\x00\x00\x02"
    )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = PlyData(List[Byte](short.as_bytes()))
    var neg = (
        "ply\nformat ascii 1.0\nelement e 1\nproperty list uchar int"
        " c\nend_header\n-1\n"
    )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = PlyData(List[Byte](neg.as_bytes()))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = PlyData(List[Byte]("off\n".as_bytes()))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
