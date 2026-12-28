# ManifoldSurfaceMesh, its element handles and navigators, and MeshData,
# against geometry-central: tests/data/surface/reference.txt is written by
# tests/data/surface/reference.cpp (`pixi run -e ref ref-data`), which
# builds geometry-central's ManifoldSurfaceMesh from the same face lists
# and records its connectivity and element queries. The other tests port
# geometry-central's test/src/halfedge_mesh_test.cpp (those that apply to
# a manifold mesh without geometry).

from std.collections import Dict, Set
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from mogeometry import (
    BoundaryLoop,
    BoundaryLoopData,
    Corner,
    DisjointSets,
    Edge,
    EdgeData,
    Face,
    FaceData,
    FaceSide,
    Halfedge,
    INVALID_IND,
    MESH_CHECKS,
    ManifoldSurfaceMesh,
    MarkedDisjointSets,
    Quaternion,
    Vector2,
    Vector3,
    Vertex,
    VertexData,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/surface/reference.txt"


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


struct MeshRecord(Copyable, Movable):
    """One mesh of the reference data: its faces and geometry-central's
    arrays (or, for an invalid input, whether geometry-central threw)."""

    var name: String
    var valid: Bool
    var threw: Bool
    var faces: List[List[Int]]
    var arrays: Dict[String, List[Int]]

    def __init__(out self, name: String, valid: Bool, threw: Bool):
        self.name = name
        self.valid = valid
        self.threw = threw
        self.faces = List[List[Int]]()
        self.arrays = Dict[String, List[Int]]()

    def array(self, name: String) raises -> List[Int]:
        return self.arrays[name].copy()


def _records() raises -> List[MeshRecord]:
    var out = List[MeshRecord]()
    with open(REFERENCE, "r") as f:
        var lines = List(f.read().split("\n"))
        var i = 0
        while i < len(lines):
            var words = List(lines[i].split())
            i += 1
            if len(words) == 0:
                continue
            if words[0] != "mesh" and words[0] != "invalid":
                raise Error(t"unexpected line: {lines[i - 1]}")
            var valid = words[0] == "mesh"
            var threw = (not valid) and atol(words[2]) == 1
            var rec = MeshRecord(String(words[1]), valid, threw)
            var faces_words = List(lines[i].split())
            i += 1
            var n_faces = atol(faces_words[1])
            for _ in range(n_faces):
                var w = List(lines[i].split())
                i += 1
                var face = List[Int]()
                for k in range(1, len(w)):
                    face.append(atol(w[k]))
                rec.faces.append(face^)
            while True:
                var w = List(lines[i].split())
                i += 1
                if w[0] == "end":
                    break
                var xs = List[Int]()
                for k in range(2, len(w)):
                    xs.append(atol(w[k]))
                if len(xs) != atol(w[1]):
                    raise Error(t"bad array length: {w[0]}")
                rec.arrays[String(w[0])] = xs^
            out.append(rec^)
    return out^


def _meshes() raises -> List[MeshRecord]:
    var out = List[MeshRecord]()
    for r in _records():
        if r.valid:
            out.append(r.copy())
    if len(out) == 0:
        raise Error(t"no meshes in {REFERENCE}")
    return out^


def _mesh(name: String) raises -> ManifoldSurfaceMesh:
    for r in _meshes():
        if r.name == name:
            return ManifoldSurfaceMesh(r.faces)
    raise Error(t"no reference mesh named {name}")


def _expect(rec: MeshRecord, array: String, i: Int, got: Int, want: Int) raises:
    if got != want:
        raise Error(
            t"{rec.name}: {array}[{i}] is {got}, geometry-central's is {want}"
        )


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #


def test_connectivity_matches_geometry_central() raises:
    for rec in _meshes():
        var mesh = ManifoldSurfaceMesh(rec.faces)
        var counts = rec.array("counts")
        assert_equal(mesh.n_vertices(), counts[0], rec.name)
        assert_equal(mesh.n_edges(), counts[1], rec.name)
        assert_equal(mesh.n_faces(), counts[2], rec.name)
        assert_equal(mesh.n_halfedges(), counts[3], rec.name)
        assert_equal(mesh.n_interior_halfedges(), counts[4], rec.name)
        assert_equal(mesh.n_boundary_loops(), counts[5], rec.name)

        var he_next = rec.array("he_next")
        var he_vertex = rec.array("he_vertex")
        var he_face = rec.array("he_face")
        var he_edge = rec.array("he_edge")
        var he_interior = rec.array("he_interior")
        for i in range(mesh.n_halfedges()):
            var h = mesh.halfedge(i)
            _expect(rec, "he_next", i, mesh.next(h).index(), he_next[i])
            _expect(rec, "he_vertex", i, mesh.vertex(h).index(), he_vertex[i])
            _expect(rec, "he_face", i, mesh.face(h).index(), he_face[i])
            _expect(rec, "he_edge", i, mesh.edge(h).index(), he_edge[i])
            _expect(
                rec,
                "he_interior",
                i,
                Int(mesh.is_interior(h)),
                he_interior[i],
            )

        var v_halfedge = rec.array("v_halfedge")
        var v_degree = rec.array("v_degree")
        var v_face_degree = rec.array("v_face_degree")
        var v_boundary = rec.array("v_boundary")
        for i in range(mesh.n_vertices()):
            var v = mesh.vertex(i)
            _expect(
                rec, "v_halfedge", i, mesh.halfedge(v).index(), v_halfedge[i]
            )
            _expect(rec, "v_degree", i, mesh.degree(v), v_degree[i])
            _expect(
                rec, "v_face_degree", i, mesh.face_degree(v), v_face_degree[i]
            )
            _expect(
                rec, "v_boundary", i, Int(mesh.is_boundary(v)), v_boundary[i]
            )

        var f_halfedge = rec.array("f_halfedge")
        var f_degree = rec.array("f_degree")
        for i in range(mesh.n_faces()):
            var f = mesh.face(i)
            _expect(
                rec, "f_halfedge", i, mesh.halfedge(f).index(), f_halfedge[i]
            )
            _expect(rec, "f_degree", i, mesh.degree(f), f_degree[i])

        var e_halfedge = rec.array("e_halfedge")
        var e_boundary = rec.array("e_boundary")
        for i in range(mesh.n_edges()):
            var e = mesh.edge(i)
            _expect(
                rec, "e_halfedge", i, mesh.halfedge(e).index(), e_halfedge[i]
            )
            _expect(
                rec, "e_boundary", i, Int(mesh.is_boundary(e)), e_boundary[i]
            )

        var bl_halfedge = rec.array("bl_halfedge")
        var bl_face = rec.array("bl_face")
        var bl_degree = rec.array("bl_degree")
        for i in range(mesh.n_boundary_loops()):
            var b = mesh.boundary_loop(i)
            _expect(
                rec, "bl_halfedge", i, mesh.halfedge(b).index(), bl_halfedge[i]
            )
            _expect(rec, "bl_face", i, mesh.as_face(b).index(), bl_face[i])
            _expect(rec, "bl_degree", i, mesh.degree(b), bl_degree[i])

        var props = rec.array("properties")
        assert_equal(mesh.euler_characteristic(), props[0], rec.name)
        assert_equal(mesh.genus(), props[1], rec.name)
        assert_equal(mesh.n_connected_components(), props[2], rec.name)
        assert_equal(Int(mesh.is_triangular()), props[3], rec.name)
        assert_equal(Int(mesh.has_boundary()), props[4], rec.name)
        assert_equal(mesh.n_interior_vertices(), props[5], rec.name)


def test_validate_connectivity() raises:
    # ValidateClosedMeshTest, ValidateBoundaryMeshTest
    for rec in _meshes():
        ManifoldSurfaceMesh(rec.faces).validate_connectivity()


def test_invalid_input_raises() raises:
    var n = 0
    for rec in _records():
        if rec.valid:
            continue
        assert_true(rec.threw, String(t"geometry-central accepted {rec.name}"))
        with assert_raises(
            check=lambda (e: GeometryError): e.kind == .connectivity
        ):
            _ = ManifoldSurfaceMesh(rec.faces)
        n += 1
    assert_equal(n, 8)


def test_degenerate_input_raises() raises:
    var empty = List[List[Int]]()
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = ManifoldSurfaceMesh(empty)
    var negative: List[List[Int]] = [[0, -1, 2]]
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = ManifoldSurfaceMesh(negative)


# ===----------------------------------------------------------------------=== #
# geometry-central's halfedge_mesh_test.cpp
# ===----------------------------------------------------------------------=== #


def test_iterate_elements() raises:
    # IterateVerticesTest ... IterateBoundaryLoopsTest
    for rec in _meshes():
        var mesh = ManifoldSurfaceMesh(rec.faces)
        var vs = Set[Vertex]()
        for v in mesh.vertices():
            vs.add(v)
        assert_equal(len(vs), mesh.n_vertices(), rec.name)
        var hs = Set[Halfedge]()
        for h in mesh.halfedges():
            hs.add(h)
        assert_equal(len(hs), mesh.n_halfedges(), rec.name)
        var interior = Set[Halfedge]()
        for h in mesh.interior_halfedges():
            assert_true(mesh.is_interior(h))
            interior.add(h)
        assert_equal(len(interior), mesh.n_interior_halfedges(), rec.name)
        var exterior = Set[Halfedge]()
        for h in mesh.exterior_halfedges():
            assert_false(mesh.is_interior(h))
            exterior.add(h)
        assert_equal(len(exterior), mesh.n_exterior_halfedges(), rec.name)
        var cs = Set[Corner]()
        for c in mesh.corners():
            cs.add(c)
        assert_equal(len(cs), mesh.n_corners(), rec.name)
        var es = Set[Edge]()
        for e in mesh.edges():
            es.add(e)
        assert_equal(len(es), mesh.n_edges(), rec.name)
        var fs = Set[Face]()
        for f in mesh.faces():
            fs.add(f)
        assert_equal(len(fs), mesh.n_faces(), rec.name)
        var bs = Set[BoundaryLoop]()
        for b in mesh.boundary_loops():
            bs.add(b)
        assert_equal(len(bs), mesh.n_boundary_loops(), rec.name)


def test_index_count() raises:
    # IndexCountTest: every index is below the index size, and the largest
    # reaches it (corners may fall one short)
    for rec in _meshes():
        var mesh = ManifoldSurfaceMesh(rec.faces)
        var top = -1
        for v in mesh.vertices():
            assert_true(v.index() < mesh.vertex_index_size())
            top = max(top, v.index())
        assert_equal(top + 1, mesh.vertex_index_size(), rec.name)
        top = -1
        for h in mesh.halfedges():
            assert_true(h.index() < mesh.halfedge_index_size())
            top = max(top, h.index())
        assert_equal(top + 1, mesh.halfedge_index_size(), rec.name)
        top = -1
        for c in mesh.corners():
            assert_true(c.index() < mesh.corner_index_size())
            top = max(top, c.index())
        assert_true(top + 2 >= mesh.corner_index_size(), rec.name)
        top = -1
        for e in mesh.edges():
            assert_true(e.index() < mesh.edge_index_size())
            top = max(top, e.index())
        assert_equal(top + 1, mesh.edge_index_size(), rec.name)
        top = -1
        for f in mesh.faces():
            assert_true(f.index() < mesh.face_index_size())
            top = max(top, f.index())
        assert_equal(top + 1, mesh.face_index_size(), rec.name)


def test_whole_mesh_queries() raises:
    # HasBoundaryTest, IsTriangularTest, EulerCharacteristicTest, GenusTest,
    # ConnectedComponentsTest, on the meshes of the test that are here
    var tet = _mesh("tet")
    assert_false(tet.has_boundary())
    assert_true(tet.is_triangular())
    assert_equal(tet.euler_characteristic(), 2)
    assert_equal(tet.genus(), 0)
    assert_equal(tet.n_connected_components(), 1)
    var dodecahedron = _mesh("dodecahedron")
    assert_false(dodecahedron.is_triangular())
    assert_equal(dodecahedron.euler_characteristic(), 2)
    assert_equal(dodecahedron.genus(), 0)
    var bob = _mesh("bob_small")
    assert_true(bob.is_triangular())
    assert_equal(bob.euler_characteristic(), 0)
    assert_equal(bob.genus(), 1)
    assert_equal(bob.n_connected_components(), 1)
    assert_true(_mesh("grid_triangles").has_boundary())
    assert_equal(_mesh("shelf").n_connected_components(), 5)
    assert_true(tet.is_manifold())
    assert_true(tet.is_edge_manifold())
    assert_true(tet.is_oriented())


def test_print_element() raises:
    # PrintElementTest, PrintElementStringTest
    var mesh = _mesh("grid_quads")
    assert_equal(String(mesh.halfedge(0)), "he_0")
    assert_equal(String(mesh.corner(0)), "c_0")
    assert_equal(String(mesh.vertex(0)), "v_0")
    assert_equal(String(mesh.edge(3)), "e_3")
    assert_equal(String(mesh.face(0)), "f_0")
    assert_equal(String(mesh.boundary_loop(0)), "bl_0")
    assert_equal(String(Vertex()), "v_-1")


def test_prev_navigators() raises:
    # PrevTest
    for rec in _meshes():
        var mesh = ManifoldSurfaceMesh(rec.faces)
        for h in mesh.halfedges():
            var n = mesh.next(h)
            assert_true(mesh.prev_orbit_face(n) == h, rec.name)
            assert_true(mesh.prev_orbit_vertex(n) == h, rec.name)


def test_vertex_navigators() raises:
    # VertexAdjacentNavigator, VertexCornerNavigatorInterior,
    # VertexEdgeNavigator, VertexFaceNavigator; also incoming halfedges and
    # neighbors
    for rec in _meshes():
        var mesh = ManifoldSurfaceMesh(rec.faces)
        var outgoing_total = 0
        var edge_count = EdgeData[Int](mesh, 0)
        var face_count = FaceData[Int](mesh, 0)
        for v in mesh.vertices():
            for h in mesh.outgoing_halfedges(v):
                assert_true(mesh.vertex(h) == v)
                outgoing_total += 1
            var n_in = 0
            for h in mesh.incoming_halfedges(v):
                assert_true(mesh.tip_vertex(h) == v)
                n_in += 1
            assert_equal(n_in, mesh.degree(v), rec.name)
            var n_adj = 0
            for w in mesh.adjacent_vertices(v):
                assert_true(mesh.connecting_edge(v, w).is_valid())
                n_adj += 1
            assert_equal(n_adj, mesh.degree(v), rec.name)
            for c in mesh.adjacent_corners(v):
                assert_false(mesh.is_boundary_loop(mesh.face(c)))
                assert_true(mesh.vertex(c) == v)
            var seen_edges = Set[Edge]()
            for e in mesh.adjacent_edges(v):
                assert_false(e in seen_edges, rec.name)
                seen_edges.add(e)
                edge_count[e] += 1
            var seen_faces = Set[Face]()
            for f in mesh.adjacent_faces(v):
                assert_false(f in seen_faces, rec.name)
                seen_faces.add(f)
                face_count[f] += 1
        assert_equal(outgoing_total, mesh.n_halfedges(), rec.name)
        for e in mesh.edges():
            assert_equal(edge_count[e], 2, rec.name)
        for f in mesh.faces():
            assert_equal(face_count[f], mesh.degree(f), rec.name)


def test_face_navigators() raises:
    # FaceFaceNavigator; also the halfedge, vertex, corner, and edge walks
    for rec in _meshes():
        var mesh = ManifoldSurfaceMesh(rec.faces)
        var face_count = FaceData[Int](mesh, 0)
        for f in mesh.faces():
            var seen = Set[Face]()
            for g in mesh.adjacent_faces(f):
                assert_false(g in seen, rec.name)
                seen.add(g)
                face_count[g] += 1
            var k = 0
            var vertices = List[Vertex]()
            for v in mesh.adjacent_vertices(f):
                vertices.append(v)
            for h in mesh.adjacent_halfedges(f):
                assert_true(mesh.face(h) == f)
                assert_true(mesh.vertex(h) == vertices[k])
                k += 1
            assert_equal(k, mesh.degree(f))
            for c in mesh.adjacent_corners(f):
                assert_true(mesh.face(c) == f)
            for e in mesh.adjacent_edges(f):
                var touches = False
                for g in mesh.adjacent_faces(e):
                    touches = touches or g == f
                assert_true(touches)
        for f in mesh.faces():
            var expected = 0
            for e in mesh.adjacent_edges(f):
                expected += mesh.degree(e) - 1
            assert_equal(face_count[f], expected, rec.name)


def test_face_vertices_are_the_input() raises:
    # get_face_vertex_list gives back the faces the mesh was built from
    for rec in _meshes():
        var mesh = ManifoldSurfaceMesh(rec.faces)
        var faces = mesh.get_face_vertex_list()
        assert_equal(len(faces), len(rec.faces))
        for i in range(len(faces)):
            assert_true(faces[i] == rec.faces[i], rec.name)


def test_edge_navigators() raises:
    # EdgeVertexNavigator, EdgeDiamondNavigator
    for rec in _meshes():
        var mesh = ManifoldSurfaceMesh(rec.faces)
        for e in mesh.edges():
            var ends = mesh.adjacent_vertices(e)
            assert_true(ends.first != ends.second)
            assert_true(ends.first == mesh.first_vertex(e))
            assert_true(ends.second == mesh.second_vertex(e))
            assert_true(mesh.other_vertex(e, ends.first) == ends.second)
            assert_true(mesh.other_vertex(e, ends.second) == ends.first)
            assert_true(mesh.connecting_edge(ends.first, ends.second) == e)
            var n = 0
            for h in mesh.adjacent_halfedges(e):
                assert_true(mesh.edge(h) == e)
                n += 1
            assert_equal(n, 2)
            assert_equal(mesh.degree(e), 1 if mesh.is_boundary(e) else 2)
    for name in ["tet", "bob_small", "torus", "bipyramid"]:
        var mesh = _mesh(name)
        for e in mesh.edges():
            var h = mesh.halfedge(e)
            var used = Set[Halfedge]()
            used.add(h)
            used.add(mesh.twin(h))
            var d = mesh.diamond_boundary(e)
            for k in range(4):
                assert_false(d[k] in used)
                used.add(d[k])
                assert_true(
                    mesh.face(d[k]) == mesh.face(h)
                    or mesh.face(d[k]) == mesh.face(mesh.twin(h))
                )
    var grid = _mesh("grid_triangles")
    for e in grid.edges():
        if grid.is_boundary(e):
            with assert_raises(
                check=lambda (e: GeometryError): e.kind == .unsupported
            ):
                _ = grid.diamond_boundary(e)
            break
    var quads = _mesh("grid_quads")
    for e in quads.edges():
        if not quads.is_boundary(e):
            with assert_raises(
                check=lambda (e: GeometryError): e.kind == .unsupported
            ):
                _ = quads.diamond_boundary(e)
            break
    var far = _mesh("tet")
    assert_false(far.connecting_edge(far.vertex(0), far.vertex(0)).is_valid())
    var fan = _mesh("fan")
    assert_false(fan.connecting_edge(fan.vertex(1), fan.vertex(10)).is_valid())


def test_boundary_loops() raises:
    for rec in _meshes():
        var mesh = ManifoldSurfaceMesh(rec.faces)
        var exterior = 0
        for b in mesh.boundary_loops():
            var f = mesh.as_face(b)
            assert_true(mesh.is_boundary_loop(f))
            assert_true(mesh.as_boundary_loop(f) == b)
            var k = 0
            for h in mesh.adjacent_halfedges(b):
                assert_false(mesh.is_interior(h))
                assert_true(mesh.face(h) == f)
                k += 1
            var vs = 0
            for v in mesh.adjacent_vertices(b):
                assert_true(mesh.is_boundary(v))
                vs += 1
            var es = 0
            for e in mesh.adjacent_edges(b):
                assert_true(mesh.is_boundary(e))
                es += 1
            assert_equal(k, mesh.degree(b))
            assert_equal(vs, k)
            assert_equal(es, k)
            exterior += k
        assert_equal(exterior, mesh.n_exterior_halfedges(), rec.name)
        for f in mesh.faces():
            assert_false(mesh.is_boundary_loop(f))
        for v in mesh.vertices():
            if mesh.is_boundary(v):
                # the interior halfedge along the boundary
                assert_true(mesh.is_interior(mesh.halfedge(v)))
                assert_false(mesh.is_interior(mesh.twin(mesh.halfedge(v))))
                assert_equal(mesh.face_degree(v), mesh.degree(v) - 1)
            else:
                assert_equal(mesh.face_degree(v), mesh.degree(v))


def test_halfedge_queries() raises:
    var mesh = _mesh("perforated")
    for h in mesh.halfedges():
        var t = mesh.twin(h)
        assert_true(mesh.twin(t) == h)
        assert_true(mesh.sibling(h) == t)
        assert_true(mesh.edge(t) == mesh.edge(h))
        assert_true(mesh.tip_vertex(h) == mesh.tail_vertex(t))
        assert_true(mesh.orientation(h) != mesh.orientation(t))
        assert_true(mesh.orientation(h) == (mesh.halfedge(mesh.edge(h)) == h))
        assert_true(mesh.next_outgoing_neighbor(h) == mesh.next(mesh.twin(h)))
        assert_true(mesh.next_incoming_neighbor(h) == mesh.twin(mesh.next(h)))
        assert_false(mesh.is_dead(h))
        assert_true(mesh.halfedge(mesh.corner(h)) == h)
    for v in mesh.vertices():
        assert_false(mesh.is_dead(v))
        assert_true(mesh.vertex(mesh.corner(v)) == v)
        assert_true(mesh.is_manifold(v))
    for e in mesh.edges():
        assert_false(mesh.is_dead(e))
        assert_true(mesh.is_manifold(e) and mesh.is_oriented(e))
    for f in mesh.faces():
        assert_false(mesh.is_dead(f))
        assert_false(mesh.is_triangle(f))
    for b in mesh.boundary_loops():
        assert_false(mesh.is_dead(b))
    assert_true(mesh.is_compressed())


def test_index_queries() raises:
    var mesh = _mesh("annulus")
    var vi = mesh.get_vertex_indices()
    for v in mesh.vertices():
        assert_equal(vi[v], v.index())
    var hi = mesh.get_halfedge_indices()
    for h in mesh.halfedges():
        assert_equal(hi[h], h.index())
    var ci = mesh.get_corner_indices()
    var k = 0
    for c in mesh.corners():
        assert_equal(ci[c], k)
        k += 1
    var ei = mesh.get_edge_indices()
    for e in mesh.edges():
        assert_equal(ei[e], e.index())
    var fi = mesh.get_face_indices()
    for f in mesh.faces():
        assert_equal(fi[f], f.index())
    var bi = mesh.get_boundary_loop_indices()
    for b in mesh.boundary_loops():
        assert_equal(bi[b], b.index())
    var interior = mesh.get_interior_vertex_indices()
    var boundary = mesh.get_vertex_boundary_status()
    var n = 0
    for v in mesh.vertices():
        if boundary[v]:
            assert_equal(interior[v], INVALID_IND)
        else:
            assert_equal(interior[v], n)
            n += 1
    assert_equal(n, mesh.n_interior_vertices())


# ===----------------------------------------------------------------------=== #
# Containers
# ===----------------------------------------------------------------------=== #


def test_container_access() raises:
    # ContainerAccessTest (with a loop over raw() for `raw() += raw()`)
    var mesh = _mesh("bob_small")
    var a = VertexData[Float64](mesh, 0.0)
    var b = VertexData[Float64](mesh, 0.0)
    for v in mesh.vertices():
        a[v] = 3.0
        b[v] = 2.0
    for i in range(len(a)):
        a.raw()[i] += b.raw()[i]
    for v in mesh.vertices():
        assert_equal(a[v], 5.0)
    assert_equal(len(a), mesh.n_vertices())
    assert_equal(a[4], 5.0)
    a.fill(1.5)
    assert_equal(a[mesh.vertex(7)], 1.5)
    assert_equal(a.default(), 0.0)
    a.set_default(9.0)
    assert_equal(a.default(), 9.0)


def test_container_sizes() raises:
    var mesh = _mesh("perforated")
    assert_equal(len(VertexData[Int](mesh, 0)), mesh.n_vertices())
    assert_equal(len(EdgeData[Int](mesh, 0)), mesh.n_edges())
    assert_equal(len(FaceData[Int](mesh, 0)), mesh.n_faces())
    assert_equal(len(BoundaryLoopData[Int](mesh, 0)), mesh.n_boundary_loops())
    var values = List[Float64]()
    for i in range(mesh.n_faces()):
        values.append(Float64(i))
    var data = FaceData[Float64](mesh, values^, 0.0)
    for f in mesh.faces():
        assert_equal(data[f], Float64(f.index()))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = FaceData[Float64](mesh, List[Float64](), 0.0)


def test_container_sync() raises:
    var mesh = _mesh("torus")
    var data = VertexData[Int](mesh, 7)
    data.sync(mesh)
    assert_equal(len(data), mesh.n_vertices())
    var copy = mesh.copy()
    data.sync(copy)
    var other = _mesh("annulus")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        data.sync(other)


# ===----------------------------------------------------------------------=== #
# Container arithmetic
# ===----------------------------------------------------------------------=== #
# geometry-central's ContainerArithmetic* tests, on bob_small (they use spot;
# the operators don't look at the mesh). Their "different type" cases
# (double with float) need a conversion here, so they are left out.


def _all_equal[
    T: Copyable & Deinitable & Equatable & Writable
](mesh: ManifoldSurfaceMesh, data: VertexData[T], want: T) raises:
    for v in mesh.vertices():
        assert_equal(data[v], want)


def test_container_arithmetic_plus() raises:
    var mesh = _mesh("bob_small")
    var a = VertexData[Float64](mesh, 1.0)
    var b = VertexData[Float64](mesh, 2.0)
    _all_equal(mesh, a + b, 3.0)
    a += b
    _all_equal(mesh, a, 3.0)
    var c = VertexData[Float64](mesh, 1.0)
    var x = 2.0
    c = c + x
    c = x + c
    c += x
    c = c + 3.0
    c = 3.0 + c
    c += 3.0
    _all_equal(mesh, c, 16.0)
    _all_equal(mesh, +c, 16.0)


def test_container_arithmetic_minus() raises:
    var mesh = _mesh("bob_small")
    var a = VertexData[Float64](mesh, 1.0)
    var b = VertexData[Float64](mesh, 2.0)
    _all_equal(mesh, a - b, -1.0)
    a -= b
    _all_equal(mesh, a, -1.0)
    var c = VertexData[Float64](mesh, 1.0)
    c = c - 2.0  # -1
    c = 2.0 - c  # 3
    c -= 2.0  # 1
    c = c - 3.0  # -2
    c = 3.0 - c  # 5
    c -= 3.0  # 2
    _all_equal(mesh, c, 2.0)


def test_container_arithmetic_mult() raises:
    var mesh = _mesh("bob_small")
    _all_equal(
        mesh,
        VertexData[Float64](mesh, 3.0) * VertexData[Float64](mesh, 2.0),
        6.0,
    )
    # "very different type": numbers times vectors
    var a = VertexData[Float64](mesh, 2.0)
    var b = VertexData[Vector3](mesh, Vector3(1.0, 2.0, 3.0))
    _all_equal(mesh, a * b, Vector3(2.0, 4.0, 6.0))
    _all_equal(mesh, b * a, Vector3(2.0, 4.0, 6.0))
    var c = VertexData[Float64](mesh, 2.0)
    c *= VertexData[Float64](mesh, 3.0)
    _all_equal(mesh, c, 6.0)
    var d = VertexData[Float64](mesh, 1.0)
    d = d * 2.0  # 2
    d = 2.0 * d  # 4
    d *= 2.0  # 8
    d = d * 3.0  # 24
    d = 3.0 * d  # 72
    d *= 3.0  # 216
    _all_equal(mesh, d, 216.0)


def test_container_arithmetic_div() raises:
    var mesh = _mesh("bob_small")
    var a = VertexData[Float64](mesh, 3.0)
    var b = VertexData[Float64](mesh, 2.0)
    _all_equal(mesh, a / b, 1.5)
    a /= b
    _all_equal(mesh, a, 1.5)
    var c = VertexData[Float64](mesh, 1.0)
    c = c / 1.0
    c = 1.0 / c
    c /= 1.0
    _all_equal(mesh, c, 1.0)
    var d = VertexData[Float64](mesh, 3.0)
    d = 6.0 / d  # 2
    d = d / 4.0  # 0.5
    _all_equal(mesh, d, 0.5)


def test_container_arithmetic_mod() raises:
    var mesh = _mesh("bob_small")
    var a = VertexData[Int](mesh, 3)
    var b = VertexData[Int](mesh, 2)
    _all_equal(mesh, a % b, 1)
    a %= b
    _all_equal(mesh, a, 1)
    var c = VertexData[Int](mesh, 9)
    _all_equal(mesh, c % 7, 2)
    _all_equal(mesh, 7 % c, 7)
    c %= 7
    _all_equal(mesh, c, 2)
    _all_equal(mesh, VertexData[Int](mesh, -7) // 2, -4)  # floors
    _all_equal(mesh, VertexData[Float64](mesh, 7.5) % 2.0, 1.5)


def test_container_arithmetic_unary() raises:
    var mesh = _mesh("bob_small")
    var a = VertexData[Float64](mesh, 3.0)
    _all_equal(mesh, +a, 3.0)
    _all_equal(mesh, -a, -3.0)
    _all_equal(mesh, ~VertexData[Bool](mesh, False), True)  # `!A`
    _all_equal(mesh, ~VertexData[Int](mesh, 5), -6)
    _all_equal(
        mesh,
        -VertexData[Vector3](mesh, Vector3(1.0, -2.0, 0.5)),
        Vector3(-1.0, 2.0, -0.5),
    )


def test_container_arithmetic_bitwise() raises:
    var mesh = _mesh("bob_small")
    var t = VertexData[Bool](mesh, True)
    var f = VertexData[Bool](mesh, False)
    _all_equal(mesh, t & f, False)
    _all_equal(mesh, t | f, True)
    _all_equal(mesh, t ^ t, False)
    _all_equal(mesh, False | t, True)
    var m = VertexData[Bool](mesh, True)
    m &= f
    _all_equal(mesh, m, False)
    m |= True
    _all_equal(mesh, m, True)
    m ^= t
    _all_equal(mesh, m, False)
    var i = VertexData[Int](mesh, 12)
    _all_equal(mesh, i & 10, 8)
    _all_equal(mesh, i | 3, 15)
    _all_equal(mesh, i ^ 4, 8)
    _all_equal(mesh, i << 2, 48)
    _all_equal(mesh, i >> 2, 3)
    _all_equal(mesh, 1 << VertexData[Int](mesh, 4), 16)
    i <<= 1
    i >>= 3
    _all_equal(mesh, i, 3)


def test_container_arithmetic_per_element() raises:
    # Values that differ by element, so a shifted or reversed loop fails.
    var mesh = _mesh("bob_small")
    var a = VertexData[Float64](mesh, 0.0)
    var b = VertexData[Float64](mesh, 0.0)
    var p = VertexData[Vector3](mesh, Vector3(0.0, 0.0, 0.0))
    for v in mesh.vertices():
        var k = Float64(v.index())
        a[v] = k
        b[v] = 2.0 * k + 1.0
        p[v] = Vector3(k, 1.0, -k)
    var s = a + b
    var q = b / (a + 1.0)
    var r = a * p
    var u = p / b
    var w = (p - p * 2.0) + p
    for v in mesh.vertices():
        var k = Float64(v.index())
        assert_equal(s[v], 3.0 * k + 1.0)
        assert_equal(q[v], (2.0 * k + 1.0) / (k + 1.0))
        assert_equal(r[v], Vector3(k * k, k, -k * k))
        assert_equal(u[v], Vector3(k, 1.0, -k) / (2.0 * k + 1.0))
        assert_equal(w[v], Vector3(0.0, 0.0, 0.0))
    p /= b
    p *= 2.0
    p /= 2.0
    p *= b
    for v in mesh.vertices():
        var k = Float64(v.index())
        var want = Vector3(k, 1.0, -k) / (2.0 * k + 1.0) * (2.0 * k + 1.0)
        assert_equal(p[v], want)


def test_container_arithmetic_vector_types() raises:
    var mesh = _mesh("tet")
    var z = VertexData[Vector2](mesh, Vector2(1.0, 2.0))
    _all_equal(mesh, z * z, Vector2(-3.0, 4.0))  # complex product
    _all_equal(mesh, (z * z) / z, Vector2(1.0, 2.0))
    _all_equal(mesh, 0.5 * z - z, Vector2(-0.5, -1.0))
    var i = Quaternion(0.0, 1.0, 0.0, 0.0)
    var j = Quaternion(0.0, 0.0, 1.0, 0.0)
    var q = FaceData[Quaternion](mesh, i)
    _all_faces_equal(mesh, q * j, Quaternion(0.0, 0.0, 0.0, 1.0))
    _all_faces_equal(mesh, j * q, Quaternion(0.0, 0.0, 0.0, -1.0))
    _all_faces_equal(mesh, q * 2.0 + q, 3.0 * i)


def _all_faces_equal[
    T: Copyable & Deinitable & Equatable & Writable
](mesh: ManifoldSurfaceMesh, data: FaceData[T], want: T) raises:
    for f in mesh.faces():
        assert_equal(data[f], want)


def test_container_arithmetic_defaults_and_mutation() raises:
    # geometry-central's TODO: a mesh with deleted elements. The operators
    # run over every index, dead ones included, and the results sync like
    # any container.
    var mesh = _mesh("grid_triangles")
    var a = VertexData[Float64](mesh, 1.0)
    var b = VertexData[Float64](mesh, 2.0)
    for v in mesh.vertices():
        a[v] = Float64(v.index())
    var interior = Edge()
    for e in mesh.edges():
        if not mesh.is_boundary(e):
            interior = e
            break
    _ = mesh.collapse_edge_triangular(interior)
    assert_false(mesh.is_compressed())
    a.sync(mesh)
    b.sync(mesh)
    var c = a * b
    assert_equal(len(c), len(a))
    assert_equal(c.default(), a.default())
    assert_equal((3.0 - b).default(), b.default())
    var want = Dict[Int, Float64]()
    for v in mesh.vertices():
        assert_equal(c[v], 2.0 * Float64(v.index()))
        want[v.index()] = c[v]
    var old = List[Int]()
    for v in mesh.vertices():
        old.append(v.index())
    mesh.compress()
    c.sync(mesh)
    var k = 0
    for v in mesh.vertices():
        assert_equal(c[v], want[old[k]])
        k += 1
    # a new vertex gets the result's default (the left operand's)
    _ = mesh.insert_vertex(mesh.face(0))
    c.sync(mesh)
    assert_equal(c[mesh.vertex(mesh.n_vertices() - 1)], 1.0)


# ===----------------------------------------------------------------------=== #
# Handles and mesh tags
# ===----------------------------------------------------------------------=== #


def test_handles() raises:
    var mesh = _mesh("tet")
    var v = mesh.vertex(2)
    assert_true(v == Vertex(2))
    assert_true(v.is_valid())
    assert_false(Vertex().is_valid())
    assert_equal(Vertex().index(), INVALID_IND)
    assert_true(Vertex(1) < Vertex(2))
    assert_true(Vertex(3) >= v)
    assert_equal(hash(v), hash(Vertex(2)))
    if MESH_CHECKS:
        assert_equal(v.tag(), mesh.mesh_tag())
        assert_equal(Vertex(2).tag(), 0)
    else:
        assert_equal(v.tag(), 0)


def test_owns() raises:
    var tet = _mesh("tet")
    var torus = _mesh("torus")
    assert_true(tet.owns(tet.vertex(3)))
    assert_true(tet.owns(Vertex(3)))  # untagged
    assert_false(tet.owns(Vertex(4)))  # out of range
    assert_false(tet.owns(Vertex()))
    var far = torus.vertex(3)
    if MESH_CHECKS:
        assert_true(tet.mesh_tag() != torus.mesh_tag())
        assert_false(tet.owns(far))
        assert_false(tet.owns(torus.halfedge(0)))
    else:
        assert_true(tet.owns(far))
    # a copy has the same elements, and the same tag
    var copy = tet.copy()
    assert_equal(copy.mesh_tag(), tet.mesh_tag())
    assert_true(copy.owns(tet.vertex(3)))
    assert_true(copy.next(tet.halfedge(5)) == tet.next(tet.halfedge(5)))


def test_mesh_ids_differ() raises:
    var tags = Set[Int]()
    for rec in _meshes():
        tags.add(ManifoldSurfaceMesh(rec.faces).mesh_tag())
    assert_equal(len(tags), len(_meshes()))


# ===----------------------------------------------------------------------=== #
# Disjoint sets
# ===----------------------------------------------------------------------=== #


def test_disjoint_sets() raises:
    var sets = DisjointSets(9)
    sets.merge(0, 1)
    sets.merge(2, 3)
    sets.merge(1, 3)
    sets.merge(5, 9)
    assert_equal(sets.find(0), sets.find(2))
    assert_equal(sets.find(5), sets.find(9))
    assert_true(sets.find(4) != sets.find(0))
    assert_true(sets.find(5) != sets.find(0))
    assert_equal(sets.find(4), 4)
    var marked = MarkedDisjointSets(5)
    marked.mark(1)
    assert_true(marked.is_marked(1))
    assert_false(marked.is_marked(2))
    marked.merge(2, 1)
    assert_true(marked.is_marked(2))
    marked.unmark(1)
    assert_false(marked.is_marked(2))
    assert_false(marked.is_marked(4))


def _twin_list(faces: List[List[Int]]) -> List[List[FaceSide]]:
    """The gluing a face list implies: each side to the side with its ends
    reversed, or none."""
    var out = List[List[FaceSide]]()
    for f in range(len(faces)):
        var row = List[FaceSide]()
        var d = len(faces[f])
        for k in range(d):
            var a = faces[f][k]
            var b = faces[f][(k + 1) % d]
            var t = FaceSide()
            for g in range(len(faces)):
                var e = len(faces[g])
                for m in range(e):
                    if faces[g][m] == b and faces[g][(m + 1) % e] == a:
                        t = FaceSide(g, m)
            row.append(t)
        out.append(row^)
    return out^


def test_twin_list_constructor() raises:
    """`ManifoldSurfaceMesh(polygons, twins)` with the gluing a face list
    implies builds the face-list constructor's mesh, array for array
    (boundary included); it can glue two faces along several edges between
    the same vertices (a pillow: two triangles glued on all three sides, a
    sphere); bad gluing raises."""
    var faces: List[List[Int]] = [
        [0, 1, 4],
        [1, 2, 5, 4],
        [2, 3, 5],
        [4, 5, 7, 6],
        [0, 4, 6],
    ]
    var a = ManifoldSurfaceMesh(faces)
    var b = ManifoldSurfaceMesh(faces, _twin_list(faces))
    assert_equal(a.n_halfedges(), b.n_halfedges())
    assert_equal(a.n_boundary_loops(), b.n_boundary_loops())
    for i in range(a.n_halfedges()):
        var ha = a.halfedge(i)
        var hb = b.halfedge(i)
        assert_equal(a.next(ha).index(), b.next(hb).index())
        assert_equal(a.vertex(ha).index(), b.vertex(hb).index())
        assert_equal(a.face(ha).index(), b.face(hb).index())
    for v in range(a.n_vertices()):
        assert_equal(
            a.halfedge(a.vertex(v)).index(), b.halfedge(b.vertex(v)).index()
        )

    var pillow: List[List[Int]] = [[0, 1, 2], [1, 0, 2]]
    var glue: List[List[FaceSide]] = [
        [FaceSide(1, 0), FaceSide(1, 2), FaceSide(1, 1)],
        [FaceSide(0, 0), FaceSide(0, 2), FaceSide(0, 1)],
    ]
    var p = ManifoldSurfaceMesh(pillow, glue)
    assert_equal(p.n_edges(), 3)
    assert_equal(p.n_boundary_loops(), 0)
    assert_equal(p.euler_characteristic(), 2)
    p.validate_connectivity()
    # two faces glued twice between the same two vertices (a digon pair)
    var lens: List[List[Int]] = [[0, 1, 2], [1, 0, 3], [0, 1, 3], [1, 0, 2]]
    var lens_glue: List[List[FaceSide]] = [
        [FaceSide(1, 0), FaceSide(3, 2), FaceSide(3, 1)],
        [FaceSide(0, 0), FaceSide(2, 2), FaceSide(2, 1)],
        [FaceSide(3, 0), FaceSide(1, 2), FaceSide(1, 1)],
        [FaceSide(2, 0), FaceSide(0, 2), FaceSide(0, 1)],
    ]
    var l = ManifoldSurfaceMesh(lens, lens_glue)
    assert_equal(l.n_edges(), 6)
    assert_equal(l.euler_characteristic(), 2)
    l.validate_connectivity()

    var bad = glue.copy()
    bad[0][0] = FaceSide(1, 1)
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = ManifoldSurfaceMesh(pillow, bad)
    var bad_ends: List[List[FaceSide]] = [
        [FaceSide(1, 1), FaceSide(), FaceSide()],
        [FaceSide(), FaceSide(0, 0), FaceSide()],
    ]
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = ManifoldSurfaceMesh(pillow, bad_ends)
    var short: List[List[FaceSide]] = [[FaceSide()]]
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = ManifoldSurfaceMesh(pillow, short)


def _grid_triangles(n: Int) -> List[List[Int]]:
    """An `n` by `n` grid of squares, each split into two triangles."""
    var faces = List[List[Int]]()
    for i in range(n):
        for j in range(n):
            var a = i * (n + 1) + j
            var b = a + 1
            var c = a + n + 1
            var d = c + 1
            faces.append([a, b, d])
            faces.append([a, d, c])
    return faces^


def _torus_triangles(n: Int) -> List[List[Int]]:
    """An `n` by `n` grid of squares on a torus, each split into two
    triangles."""
    var faces = List[List[Int]]()
    for i in range(n):
        for j in range(n):
            var a = i * n + j
            var b = i * n + (j + 1) % n
            var c = ((i + 1) % n) * n + j
            var d = ((i + 1) % n) * n + (j + 1) % n
            faces.append([a, b, d])
            faces.append([a, d, c])
    return faces^


def _twin_list_fast(faces: List[List[Int]]) -> List[List[FaceSide]]:
    """`_twin_list` by a dictionary, for large meshes."""
    var side = Dict[Int, FaceSide]()
    var n_vertices = 0
    for f in faces:
        for v in f:
            n_vertices = max(n_vertices, v + 1)
    for f in range(len(faces)):
        var d = len(faces[f])
        for k in range(d):
            side[faces[f][k] * n_vertices + faces[f][(k + 1) % d]] = FaceSide(
                f, k
            )
    var out = List[List[FaceSide]]()
    for f in range(len(faces)):
        var row = List[FaceSide]()
        var d = len(faces[f])
        for k in range(d):
            var key = faces[f][(k + 1) % d] * n_vertices + faces[f][k]
            row.append(side.get(key, FaceSide()))
        out.append(row^)
    return out^


def test_twin_list_constructor_large() raises:
    """On a mesh large enough for the constructors' parallel loops, the
    twin-list constructor still builds the face-list constructor's mesh
    array for array, and errors far into the input raise the serial
    check's message."""
    var faces = _grid_triangles(160)  # 51,200 faces
    var twins = _twin_list_fast(faces)
    var a = ManifoldSurfaceMesh(faces)
    var b = ManifoldSurfaceMesh(faces, twins)
    assert_equal(a.n_halfedges(), b.n_halfedges())
    assert_equal(a.n_boundary_loops(), b.n_boundary_loops())
    for i in range(a.n_halfedges()):
        var ha = a.halfedge(i)
        var hb = b.halfedge(i)
        assert_equal(a.next(ha).index(), b.next(hb).index())
        assert_equal(a.vertex(ha).index(), b.vertex(hb).index())
        assert_equal(a.face(ha).index(), b.face(hb).index())
    for v in range(a.n_vertices()):
        assert_equal(
            a.halfedge(a.vertex(v)).index(), b.halfedge(b.vertex(v)).index()
        )
    for f in range(a.n_faces()):
        assert_equal(
            a.halfedge(a.face(f)).index(), b.halfedge(b.face(f)).index()
        )
    b.validate_connectivity()

    var late = len(faces) * 3 // 4
    var bad = twins.copy()
    bad[late][1] = bad[late][0]
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = ManifoldSurfaceMesh(faces, bad)
    var negative = faces.copy()
    negative[late][2] = -7
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = ManifoldSurfaceMesh(negative, twins)
    # two tori sharing one vertex: an hourglass
    var torus = _torus_triangles(120)
    var pinched = torus.copy()
    var shift = 120 * 120 - 1  # the second torus's vertex 0 is the last
    for f in torus:
        var t = List[Int]()
        for v in f:
            t.append(v + shift)
        pinched.append(t^)
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = ManifoldSurfaceMesh(pinched)
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = ManifoldSurfaceMesh(pinched, _twin_list_fast(pinched))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
