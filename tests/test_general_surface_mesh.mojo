# The general SurfaceMesh, its navigation, mutations, and repairs, against
# geometry-central: tests/data/general_surface_mesh/reference.txt is written
# by tests/data/general_surface_mesh/reference.cpp
# (`pixi run -e ref ref-data general_surface_mesh`), which runs scripts of
# mutations and repairs on geometry-central's SurfaceMesh and records its
# connectivity and element queries after each step. The other tests check
# exact answers: what each repair does to small meshes, the round trip of a
# manifold mesh, positions and texture coordinates carried through a repair,
# and reading a defective file with `repair=True`.

from std.collections import Dict
from std.math import cos, pi, sin, sqrt
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from mogeometry import (
    Corner,
    Edge,
    Face,
    Halfedge,
    MESH_CHECKS,
    ManifoldSurfaceMesh,
    MeshFileType,
    Quantity,
    SurfaceMesh,
    Vector2,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    make_parameterized_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
    read_surface_mesh,
)
from mogeometry.errors import GeometryError
from mogeometry.utilities.element import ElementHandle

comptime REFERENCE = "tests/data/general_surface_mesh/reference.txt"


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


struct Op(Copyable, Movable):
    """One step of a script: its words and the arrays recorded after it."""

    var words: List[String]
    var arrays: Dict[String, List[Int]]

    def __init__(out self, var words: List[String]):
        self.words = words^
        self.arrays = Dict[String, List[Int]]()

    def name(self) -> String:
        return self.words[1]

    def arg(self, i: Int) raises -> Int:
        return atol(self.words[2 + i])


struct Case(Copyable, Movable):
    """One script: a mesh's faces and the steps run on it."""

    var name: String
    var faces: List[List[Int]]
    var ops: List[Op]

    def __init__(out self, name: String):
        self.name = name
        self.faces = List[List[Int]]()
        self.ops = List[Op]()


def _cases() raises -> List[Case]:
    var out = List[Case]()
    with open(REFERENCE, "r") as f:
        var lines = List(f.read().split("\n"))
        var i = 0
        while i < len(lines):
            var words = List(lines[i].split())
            i += 1
            if len(words) == 0:
                continue
            if words[0] != "case":
                raise Error(t"unexpected line: {lines[i - 1]}")
            var c = Case(String(words[1]))
            var n_faces = atol(List(lines[i].split())[1])
            i += 1
            for _ in range(n_faces):
                var w = List(lines[i].split())
                i += 1
                var face = List[Int]()
                for k in range(1, len(w)):
                    face.append(atol(w[k]))
                c.faces.append(face^)
            while True:
                var w = List(lines[i].split())
                i += 1
                if w[0] == "end":
                    break
                if w[0] == "op":
                    var ws = List[String]()
                    for x in w:
                        ws.append(String(x))
                    c.ops.append(Op(ws^))
                    continue
                var xs = List[Int]()
                for k in range(2, len(w)):
                    xs.append(atol(w[k]))
                if len(xs) != atol(w[1]):
                    raise Error(t"bad array length: {w[0]}")
                c.ops[len(c.ops) - 1].arrays[String(w[0])] = xs^
            out.append(c^)
    if len(out) == 0:
        raise Error(t"no cases in {REFERENCE}")
    return out^


# ===----------------------------------------------------------------------=== #
# The port's state, as the driver records it
# ===----------------------------------------------------------------------=== #


def _append[
    kind: Int, //
](mut out: List[Int], var items: List[ElementHandle[kind]]):
    out.append(len(items))
    for x in items:
        out.append(x.index())


def _state(mesh: SurfaceMesh) raises -> Dict[String, List[Int]]:
    mesh.validate_connectivity()
    var a = Dict[String, List[Int]]()
    a["counts"] = [
        mesh.n_vertices(),
        mesh.n_edges(),
        mesh.n_faces(),
        mesh.n_halfedges(),
    ]
    a["flags"] = [
        Int(mesh.is_manifold()),
        Int(mesh.is_edge_manifold()),
        Int(mesh.is_oriented()),
        Int(mesh.has_boundary()),
        Int(mesh.is_triangular()),
        mesh.n_interior_vertices(),
    ]
    var he_next = List[Int]()
    var he_vertex = List[Int]()
    var he_face = List[Int]()
    var he_sibling = List[Int]()
    var he_edge = List[Int]()
    var he_orient = List[Int]()
    var he_out_next = List[Int]()
    var he_in_next = List[Int]()
    for h in mesh.halfedges():
        he_next.append(mesh.next(h).index())
        he_vertex.append(mesh.vertex(h).index())
        he_face.append(mesh.face(h).index())
        he_sibling.append(mesh.sibling(h).index())
        he_edge.append(mesh.edge(h).index())
        he_orient.append(Int(mesh.orientation(h)))
        he_out_next.append(mesh.next_outgoing_neighbor(h).index())
        he_in_next.append(mesh.next_incoming_neighbor(h).index())
    a["he_next"] = he_next^
    a["he_vertex"] = he_vertex^
    a["he_face"] = he_face^
    a["he_sibling"] = he_sibling^
    a["he_edge"] = he_edge^
    a["he_orient"] = he_orient^
    a["he_out_next"] = he_out_next^
    a["he_in_next"] = he_in_next^

    var v_halfedge = List[Int]()
    var v_degree = List[Int]()
    var v_face_degree = List[Int]()
    var v_boundary = List[Int]()
    var v_manifold = List[Int]()
    var v_adj_vertices = List[Int]()
    var v_adj_edges = List[Int]()
    var v_adj_faces = List[Int]()
    var v_adj_corners = List[Int]()
    var v_outgoing = List[Int]()
    var v_incoming = List[Int]()
    for v in mesh.vertices():
        v_halfedge.append(mesh.halfedge(v).index())
        v_degree.append(mesh.degree(v))
        v_face_degree.append(mesh.face_degree(v))
        v_boundary.append(Int(mesh.is_boundary(v)))
        v_manifold.append(Int(mesh.is_manifold(v)))
        var vs = List[Vertex]()
        for w in mesh.adjacent_vertices(v):
            vs.append(w)
        _append(v_adj_vertices, vs^)
        var es = List[Edge]()
        for e in mesh.adjacent_edges(v):
            es.append(e)
        _append(v_adj_edges, es^)
        var fs = List[Face]()
        for f in mesh.adjacent_faces(v):
            fs.append(f)
        _append(v_adj_faces, fs^)
        var cs = List[Corner]()
        for c in mesh.adjacent_corners(v):
            cs.append(c)
        _append(v_adj_corners, cs^)
        var outs = List[Halfedge]()
        for h in mesh.outgoing_halfedges(v):
            outs.append(h)
        _append(v_outgoing, outs^)
        var ins = List[Halfedge]()
        for h in mesh.incoming_halfedges(v):
            ins.append(h)
        _append(v_incoming, ins^)
    a["v_halfedge"] = v_halfedge^
    a["v_degree"] = v_degree^
    a["v_face_degree"] = v_face_degree^
    a["v_boundary"] = v_boundary^
    a["v_manifold"] = v_manifold^
    a["v_adj_vertices"] = v_adj_vertices^
    a["v_adj_edges"] = v_adj_edges^
    a["v_adj_faces"] = v_adj_faces^
    a["v_adj_corners"] = v_adj_corners^
    a["v_outgoing"] = v_outgoing^
    a["v_incoming"] = v_incoming^

    var e_halfedge = List[Int]()
    var e_degree = List[Int]()
    var e_boundary = List[Int]()
    var e_manifold = List[Int]()
    var e_oriented = List[Int]()
    var e_adj_faces = List[Int]()
    for e in mesh.edges():
        e_halfedge.append(mesh.halfedge(e).index())
        e_degree.append(mesh.degree(e))
        e_boundary.append(Int(mesh.is_boundary(e)))
        e_manifold.append(Int(mesh.is_manifold(e)))
        e_oriented.append(Int(mesh.is_oriented(e)))
        var fs = List[Face]()
        for f in mesh.adjacent_faces(e):
            fs.append(f)
        _append(e_adj_faces, fs^)
    a["e_halfedge"] = e_halfedge^
    a["e_degree"] = e_degree^
    a["e_boundary"] = e_boundary^
    a["e_manifold"] = e_manifold^
    a["e_oriented"] = e_oriented^
    a["e_adj_faces"] = e_adj_faces^

    var f_halfedge = List[Int]()
    var f_degree = List[Int]()
    var f_adj_faces = List[Int]()
    for f in mesh.faces():
        f_halfedge.append(mesh.halfedge(f).index())
        f_degree.append(mesh.degree(f))
        var fs = List[Face]()
        for g in mesh.adjacent_faces(f):
            fs.append(g)
        _append(f_adj_faces, fs^)
    a["f_halfedge"] = f_halfedge^
    a["f_degree"] = f_degree^
    a["f_adj_faces"] = f_adj_faces^
    return a^


def _manifold_state(
    mesh: ManifoldSurfaceMesh,
) raises -> Dict[String, List[Int]]:
    mesh.validate_connectivity()
    var a = Dict[String, List[Int]]()
    a["m_counts"] = [
        mesh.n_vertices(),
        mesh.n_edges(),
        mesh.n_faces(),
        mesh.n_halfedges(),
        mesh.n_boundary_loops(),
    ]
    var he_next = List[Int]()
    var he_vertex = List[Int]()
    var he_face = List[Int]()
    for h in mesh.halfedges():
        he_next.append(mesh.next(h).index())
        he_vertex.append(mesh.vertex(h).index())
        he_face.append(mesh.face(h).index())
    a["m_he_next"] = he_next^
    a["m_he_vertex"] = he_vertex^
    a["m_he_face"] = he_face^
    var v_halfedge = List[Int]()
    for v in mesh.vertices():
        v_halfedge.append(mesh.halfedge(v).index())
    var f_halfedge = List[Int]()
    for f in mesh.faces():
        f_halfedge.append(mesh.halfedge(f).index())
    a["m_v_halfedge"] = v_halfedge^
    a["m_f_halfedge"] = f_halfedge^
    return a^


def _compare(
    name: String, op: Op, got: Dict[String, List[Int]], skip: String = ""
) raises:
    """Compares every array the driver recorded after `op` (but `parents`
    and `skip`) with the port's."""
    for entry in op.arrays.items():
        if entry.key == "parents" or entry.key == skip:
            continue
        if entry.key not in got:
            raise Error(t"the test computes no array {entry.key}")
        ref mine = got[entry.key]
        ref want = entry.value
        if len(mine) != len(want):
            raise Error(
                t"{name} after {op.name()}: {entry.key} has {len(mine)}"
                t" entries, geometry-central's {len(want)}"
            )
        for i in range(len(want)):
            if mine[i] != want[i]:
                raise Error(
                    t"{name} after {op.name()}: {entry.key}[{i}] is {mine[i]},"
                    t" geometry-central's is {want[i]}"
                )


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #


def test_reference_scripts() raises:
    var n_ops = 0
    for ref c in _cases():
        var mesh = SurfaceMesh(c.faces)
        for ref op in c.ops:
            var name = op.name()
            if c.name.endswith("_gc"):
                # geometry-central's own edge pairing, which the port does
                # not reproduce: only the build is compared, and the record
                # that its result cannot be made a manifold mesh (the
                # twisted strip, which the port's pairing keeps orientable:
                # its case without the suffix)
                if name == "build":
                    _compare(c.name, op, _state(mesh))
                elif name == "to_manifold":
                    assert_equal(op.arg(0), 1, c.name)
                continue
            match name:
                case "build":
                    pass
                case "flip":
                    var r = mesh.flip(mesh.edge(op.arg(0)), op.arg(1) == 1)
                    assert_equal(
                        Int(r), op.arg(2), String(t"{c.name}: flip result")
                    )
                case "invert":
                    mesh.invert_orientation(mesh.face(op.arg(0)))
                case "duplicate":
                    var g = mesh.duplicate_face(mesh.face(op.arg(0)))
                    assert_equal(
                        g.index(), op.arg(1), String(t"{c.name}: new face")
                    )
                case "separate_to_new_edge":
                    var e = mesh.separate_to_new_edge(
                        mesh.halfedge(op.arg(0)), mesh.halfedge(op.arg(1))
                    )
                    assert_equal(
                        e.index(), op.arg(2), String(t"{c.name}: new edge")
                    )
                case "separate_edges":
                    mesh.separate_nonmanifold_edges()
                case "orient":
                    mesh.greedily_orient_faces()
                case "separate_vertices":
                    var parents = mesh.separate_nonmanifold_vertices()
                    ref want = op.arrays["parents"]
                    assert_equal(len(want), mesh.n_vertices(), c.name)
                    for v in mesh.vertices():
                        assert_equal(
                            parents[v].index(),
                            want[v.index()],
                            String(t"{c.name}: parent"),
                        )
                case "to_manifold":
                    if op.arg(0) == 1:
                        with assert_raises(
                            check=lambda (e: GeometryError): e.kind
                            == .unsupported
                        ):
                            _ = mesh.to_manifold_mesh()
                    else:
                        _compare(
                            c.name, op, _manifold_state(mesh.to_manifold_mesh())
                        )
                    n_ops += 1
                    continue
                case _:
                    raise Error(t"unknown op {name}")
            _compare(c.name, op, _state(mesh))
            n_ops += 1
    print("  steps compared:", n_ops)


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _grid(n: Int, m: Int) -> List[List[Int]]:
    var f = List[List[Int]]()
    for i in range(n - 1):
        for j in range(m - 1):
            var a = i * m + j
            f.append([a, a + 1, a + m + 1])
            f.append([a, a + m + 1, a + m])
    return f^


def _torus(n: Int, m: Int) -> List[List[Int]]:
    var f = List[List[Int]]()
    for i in range(n):
        for j in range(m):
            var a = i * m + j
            var b = i * m + (j + 1) % m
            var c = ((i + 1) % n) * m + (j + 1) % m
            var d = ((i + 1) % n) * m + j
            f.append([a, b, c])
            f.append([a, c, d])
    return f^


def _reversed(face: List[Int]) -> List[Int]:
    var out = List[Int]()
    for k in range(len(face) - 1, -1, -1):
        out.append(face[k])
    return out^


def test_book_keeps_oriented_pages_together() raises:
    # three pages at edge 0 -- 1: faces 0 and 1 agree, face 2 agrees with
    # neither page it could join without a flip of face 0 or 1
    var faces: List[List[Int]] = [[0, 1, 2], [1, 0, 3], [0, 1, 4]]
    var mesh = SurfaceMesh(faces)
    assert_false(mesh.is_edge_manifold())
    assert_equal(mesh.degree(mesh.edge(0)), 3)
    assert_equal(mesh.n_connected_components(), 1)
    mesh.separate_nonmanifold_edges()
    assert_true(mesh.is_edge_manifold())
    assert_true(mesh.is_oriented())
    assert_equal(mesh.n_edges(), 8)
    var parents = mesh.separate_nonmanifold_vertices()
    assert_true(mesh.is_manifold())
    # faces 0 and 1 still share their edge; face 2 is apart, on copies of
    # vertices 0 and 1
    var f = mesh.get_face_vertex_list()
    assert_equal(f[0], [0, 1, 2])
    assert_equal(f[1], [1, 0, 3])
    assert_equal(f[2], [5, 6, 4])
    assert_equal(parents[mesh.vertex(5)].index(), 0)
    assert_equal(parents[mesh.vertex(6)].index(), 1)
    assert_equal(mesh.n_connected_components(), 2)
    var m = mesh.to_manifold_mesh()
    assert_equal(m.n_boundary_loops(), 2)
    assert_equal(m.euler_characteristic(), 4)  # two disks


def test_bowtie() raises:
    var faces: List[List[Int]] = [[0, 1, 2], [0, 3, 4]]
    var mesh = SurfaceMesh(faces)
    assert_true(mesh.is_edge_manifold())
    assert_true(mesh.is_oriented())
    assert_false(mesh.is_manifold())
    assert_false(mesh.is_manifold(mesh.vertex(0)))
    assert_true(mesh.is_manifold(mesh.vertex(1)))
    assert_equal(mesh.degree(mesh.vertex(0)), 4)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = mesh.to_manifold_mesh()
    var parents = mesh.separate_nonmanifold_vertices()
    assert_equal(mesh.n_vertices(), 6)
    for i in range(5):
        assert_equal(parents[mesh.vertex(i)].index(), i)
    assert_equal(parents[mesh.vertex(5)].index(), 0)
    assert_true(mesh.is_manifold())
    assert_equal(mesh.get_face_vertex_list()[1], [5, 3, 4])
    assert_equal(mesh.to_manifold_mesh().n_connected_components(), 2)


def test_connected_components() raises:
    # geometry-central counts 3 for a lone triangle (see the module doc
    # string)
    var one: List[List[Int]] = [[0, 1, 2]]
    assert_equal(SurfaceMesh(one).n_connected_components(), 1)
    var two: List[List[Int]] = [[0, 1, 2], [3, 4, 5]]
    assert_equal(SurfaceMesh(two).n_connected_components(), 2)
    var flipped = _grid(4, 4)
    flipped[3] = _reversed(flipped[3])
    assert_equal(SurfaceMesh(flipped).n_connected_components(), 1)


def test_duplicate_face_counts_its_corners() raises:
    var mesh = SurfaceMesh(_grid(3, 3))
    var g = mesh.duplicate_face(mesh.face(2))
    mesh.validate_connectivity()
    assert_equal(g.index(), 8)
    assert_equal(mesh.n_halfedges(), 27)
    assert_equal(mesh.n_interior_halfedges(), 27)
    assert_equal(mesh.n_corners(), 27)
    assert_equal(mesh.n_exterior_halfedges(), 0)
    # the copy follows its face around each edge, pointing the same way
    for h in mesh.adjacent_halfedges(g):
        var e = mesh.edge(h)
        assert_false(mesh.is_oriented(e))
    mesh.invert_orientation(g)
    mesh.validate_connectivity()
    # face 2 was [1, 2, 5]; inverted, it starts at its halfedge's new tail
    assert_equal(mesh.get_face_vertex_list()[8], [2, 1, 5])


def test_manifold_round_trip() raises:
    # a manifold, oriented face list gives the same mesh either way
    var meshes = List[List[List[Int]]]()
    meshes.append(_grid(5, 6))
    meshes.append(_torus(6, 5))
    var mixed: List[List[Int]] = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 6]]
    meshes.append(mixed^)
    for ref faces in meshes:
        var general = SurfaceMesh(faces)
        assert_true(general.is_manifold())
        assert_true(general.is_oriented())
        var a = general.to_manifold_mesh()
        var b = ManifoldSurfaceMesh(faces)
        assert_equal(a.n_halfedges(), b.n_halfedges())
        assert_equal(a.n_boundary_loops(), b.n_boundary_loops())
        for i in range(b.n_halfedges()):
            var ha = a.halfedge(i)
            var hb = b.halfedge(i)
            assert_equal(a.next(ha).index(), b.next(hb).index())
            assert_equal(a.vertex(ha).index(), b.vertex(hb).index())
            assert_equal(a.face(ha).index(), b.face(hb).index())
        for i in range(b.n_faces()):
            assert_equal(
                a.halfedge(a.face(i)).index(), b.halfedge(b.face(i)).index()
            )
        # and the general mesh's queries agree with the manifold mesh's
        assert_equal(general.n_edges(), b.n_edges())
        for v in b.vertices():
            var w = general.vertex(v.index())
            assert_equal(general.degree(w), b.degree(v))
            assert_equal(general.face_degree(w), b.face_degree(v))
            assert_equal(general.is_boundary(w), b.is_boundary(v))
        assert_equal(general.n_interior_vertices(), b.n_interior_vertices())
        assert_equal(general.n_connected_components(), 1)


def test_flip_matches_manifold_mesh() raises:
    var faces = _torus(5, 4)
    var general = SurfaceMesh(faces)
    var manifold = ManifoldSurfaceMesh(faces)
    for i in range(0, general.n_edges(), 3):
        assert_equal(
            general.flip(general.edge(i)), manifold.flip(manifold.edge(i))
        )
    general.validate_connectivity()
    var a = general.get_face_vertex_list()
    var b = manifold.get_face_vertex_list()
    for i in range(len(b)):
        assert_equal(a[i], b[i])


def test_flip_between_disagreeing_faces() raises:
    # the second triangle points the other way: the flip still joins the
    # opposite vertices, each new face keeping its halfedge's orientation
    var faces: List[List[Int]] = [[0, 1, 2], [0, 1, 3]]
    var mesh = SurfaceMesh(faces)
    var e = mesh.connecting_edge(mesh.vertex(0), mesh.vertex(1))
    assert_false(mesh.is_oriented(e))
    assert_true(mesh.flip(e))
    mesh.validate_connectivity()
    var f = mesh.connecting_edge(mesh.vertex(2), mesh.vertex(3))
    assert_true(f.is_valid())
    assert_equal(mesh.connecting_edge(mesh.vertex(0), mesh.vertex(1)), Edge())
    assert_equal(mesh.n_edges(), 5)


def test_mobius_band_is_not_orientable() raises:
    var f = List[List[Int]]()
    var n = 8
    for i in range(n):
        var a = 2 * i
        var b = 2 * i + 1
        var c = 2 * (i + 1) if i + 1 < n else 1
        var d = 2 * (i + 1) + 1 if i + 1 < n else 0
        f.append([a, c, d])
        f.append([a, d, b])
    var mesh = SurfaceMesh(f)
    assert_true(mesh.is_manifold())
    mesh.greedily_orient_faces()
    assert_true(mesh.is_manifold())
    assert_false(mesh.is_oriented())
    var unoriented = 0
    for e in mesh.edges():
        if not mesh.is_oriented(e):
            unoriented += 1
    assert_equal(unoriented, 1)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = mesh.to_manifold_mesh()
    # cut open at the seam, it is a disk: the seam's ends (both on the
    # boundary) each split in two
    var n_edges = mesh.n_edges()
    assert_equal(mesh.separate_unoriented_edges(), 1)
    assert_equal(mesh.n_edges(), n_edges + 1)
    assert_true(mesh.is_oriented())
    _ = mesh.separate_nonmanifold_vertices()
    var disk = mesh.to_manifold_mesh()
    assert_equal(disk.n_vertices(), 2 * n + 2)
    assert_equal(disk.n_boundary_loops(), 1)
    assert_equal(disk.n_connected_components(), 1)
    assert_equal(disk.euler_characteristic(), 2)  # loops count as faces
    assert_equal(mesh.separate_unoriented_edges(), 0)


def test_repair_cuts_a_repeated_face_apart() raises:
    # a face listed twice stays glued to its copy along its boundary edge,
    # pointing the same way; repair cuts them apart there (along its
    # interior edges, the sheet keeps one of the two)
    var faces = _grid(3, 3)
    faces.append(faces[0].copy())
    var positions = List[Vector3]()
    for i in range(9):
        positions.append(Vector3(Float64(i % 3), Float64(i // 3), 0.0))
    var empty = List[List[Vector2]]()
    var soup = make_parameterized_surface_mesh_and_geometry(
        faces, positions, empty
    )
    soup.repair()
    var geom = soup.to_manifold_geometry()
    ref m = geom.mesh()
    m.validate_connectivity()
    assert_equal(m.n_faces(), 9)
    # copies of vertices sit where their originals do
    for v in m.vertices():
        var p = geom.vertex_positions()[v]
        assert_equal(p.z, 0.0)
        assert_true(p.x == 0.0 or p.x == 1.0 or p.x == 2.0)


def test_orient_scrambled_torus() raises:
    var faces = _torus(6, 7)
    for i in range(1, len(faces), 3):
        faces[i] = _reversed(faces[i])
    var mesh = SurfaceMesh(faces)
    assert_false(mesh.is_oriented())
    mesh.greedily_orient_faces()
    assert_true(mesh.is_oriented())
    # face 0 keeps its orientation, so every face is back as it was
    var fixed = mesh.get_face_vertex_list()
    var want = _torus(6, 7)
    for i in range(len(want)):
        var got = fixed[i].copy()
        var k = 0
        while got[0] != want[i][0]:
            got = [got[1], got[2], got[0]]
            k += 1
            assert_true(k < 3)
        assert_equal(got, want[i])


def test_repair_carries_positions_and_texture_coordinates() raises:
    # a bow tie at vertex 0, a fan with face 1 flipped, and texture
    # coordinates that are each corner's vertex's (x, y)
    var faces: List[List[Int]] = [
        [0, 1, 2],
        [0, 3, 2],
        [0, 3, 4],
        [0, 5, 6],
        [0, 6, 7],
    ]
    var positions: List[Vector3] = [
        Vector3(0.0, 0.0, 0.0),
        Vector3(1.0, 0.0, 0.0),
        Vector3(1.0, 1.0, 0.0),
        Vector3(0.0, 1.0, 0.0),
        Vector3(-1.0, 1.0, 0.0),
        Vector3(-1.0, -1.0, 0.0),
        Vector3(0.0, -1.0, 0.5),
        Vector3(1.0, -1.0, 0.5),
    ]
    var uv = List[List[Vector2]]()
    for face in faces:
        var row = List[Vector2]()
        for v in face:
            row.append(Vector2(positions[v].x, positions[v].y))
        uv.append(row^)
    var soup = make_parameterized_surface_mesh_and_geometry(
        faces, positions, uv
    )
    assert_false(soup.mesh.is_oriented())
    assert_false(soup.mesh.is_manifold())
    soup.repair()
    assert_true(soup.mesh.is_oriented())
    assert_true(soup.mesh.is_manifold())
    assert_equal(soup.mesh.n_vertices(), 9)
    var p = soup.to_parameterized_manifold_mesh()
    ref m = p.geometry.mesh()
    assert_equal(m.n_vertices(), 9)
    assert_equal(m.n_connected_components(), 2)
    var pos = p.geometry.vertex_positions().copy()
    # the copy of vertex 0 sits where it does
    assert_equal(pos[m.vertex(8)].x, 0.0)
    assert_equal(pos[m.vertex(8)].y, 0.0)
    for c in m.corners():
        var x = pos[m.vertex(c)]
        assert_equal(p.param[c].x, x.x)
        assert_equal(p.param[c].y, x.y)


def test_mesh_data_follows_new_vertices() raises:
    var faces: List[List[Int]] = [[0, 1, 2], [0, 3, 4]]
    var mesh = SurfaceMesh(faces)
    var data = VertexData[Int](mesh, -1)
    for v in mesh.vertices():
        data[v] = 10 * v.index()
    var parents = mesh.separate_nonmanifold_vertices()
    data.sync(mesh)
    assert_equal(len(data), 6)
    assert_equal(data[mesh.vertex(4)], 40)
    assert_equal(data[mesh.vertex(5)], -1)
    assert_equal(parents[mesh.vertex(5)].index(), 0)


def test_read_with_repair() raises:
    # an OBJ with a non-manifold edge (three triangles at 0 -- 1), a face
    # listed twice (once reversed), a face listing a vertex twice, and a
    # flipped face
    var obj = String(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 -1 0\nv 0 0 1\nv 1 1 0\n",
        "f 1 2 3\nf 2 1 4\nf 1 2 5\nf 3 2 1\nf 2 6 3\nf 1 1 4\n",
    )
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = read_manifold_surface_mesh(
            List[Byte](obj.as_bytes()), MeshFileType.OBJ
        )
    var general = read_surface_mesh(
        List[Byte](obj.as_bytes()), MeshFileType.OBJ
    )
    assert_equal(general.mesh.n_faces(), 6)
    assert_false(general.mesh.is_edge_manifold())
    var geom = read_manifold_surface_mesh(
        List[Byte](obj.as_bytes()), MeshFileType.OBJ, repair=True
    )
    ref m = geom.mesh()
    # the repeat and the degenerate face are dropped
    assert_equal(m.n_faces(), 4)
    m.validate_connectivity()
    # positions follow the vertices, copies included
    var seen_origin = 0
    for v in m.vertices():
        var p = geom.vertex_positions()[v]
        if p.x == 0.0 and p.y == 0.0 and p.z == 0.0:
            seen_origin += 1
    assert_equal(seen_origin, 2)


# ===----------------------------------------------------------------------=== #
# Pairing faces by angle around an edge
# ===----------------------------------------------------------------------=== #


struct _Soup(Copyable, Movable):
    var faces: List[List[Int]]
    var positions: List[Vector3]

    def __init__(out self):
        self.faces = List[List[Int]]()
        self.positions = List[Vector3]()

    def add_cube(
        mut self, offset: Vector3, shared: Dict[Int, Int], inward: Bool
    ):
        """Adds a unit cube at `offset` (outward unless `inward`), its corner
        `x + 2y + 4z` the vertex `shared[i]` if given."""
        var idx = List[Int]()
        for i in range(8):
            if case .some(s) = shared.get(i):
                idx.append(s)
            else:
                idx.append(len(self.positions))
                self.positions.append(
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
            var t1: List[Int] = [idx[q[0]], idx[q[1]], idx[q[2]]]
            var t2: List[Int] = [idx[q[0]], idx[q[2]], idx[q[3]]]
            if inward:
                t1.reverse()
                t2.reverse()
            self.faces.append(t1^)
            self.faces.append(t2^)

    def repaired(self) raises -> VertexPositionGeometry:
        var soup = make_parameterized_surface_mesh_and_geometry(
            self.faces, self.positions, List[List[Vector2]]()
        )
        soup.repair()
        return soup.to_manifold_geometry()


def _cubes_at_an_edge(n: Int, inward: Bool) -> _Soup:
    """Returns `n` (2 or 3) unit cubes sharing the edge (1, 1, 0) --
    (1, 1, 1), vertices 3 and 7: the first at the origin, the second
    diagonally across the edge, the third beside the first."""
    var out = _Soup()
    out.add_cube(Vector3(0, 0, 0), Dict[Int, Int](), inward)
    var across = Dict[Int, Int]()
    across[0] = 3
    across[4] = 7
    out.add_cube(Vector3(1, 1, 0), across, inward)
    if n > 2:
        var beside = Dict[Int, Int]()
        beside[1] = 3
        beside[5] = 7
        out.add_cube(Vector3(0, 1, 0), beside, inward)
    return out^


def _prisms_at_an_edge(n: Int, inward: Bool) -> _Soup:
    """Returns `n` triangular prisms around the edge (0, 0, 0) --
    (0, 0, 1), vertices 0 and 1, each filling 60 degrees of the circle,
    `360 / n` degrees apart, triangulated (outward unless `inward`)."""
    var out = _Soup()
    out.positions = [Vector3(0, 0, 0), Vector3(0, 0, 1)]
    for k in range(n):
        var alpha = 2.0 * pi * Float64(k) / Float64(n)
        var beta = alpha + pi / 3.0
        var a = len(out.positions)
        out.positions.append(Vector3(cos(alpha), sin(alpha), 0.0))
        out.positions.append(Vector3(cos(alpha), sin(alpha), 1.0))
        out.positions.append(Vector3(cos(beta), sin(beta), 0.0))
        out.positions.append(Vector3(cos(beta), sin(beta), 1.0))
        var a0 = a
        var a1 = a + 1
        var b0 = a + 2
        var b1 = a + 3
        var tris: List[List[Int]] = [
            [0, b0, a0],
            [1, a1, b1],
            [0, a0, a1],
            [0, a1, 1],
            [0, 1, b1],
            [0, b1, b0],
            [a0, b0, b1],
            [a0, b1, a1],
        ]
        for ref t in tris:
            if inward:
                t.reverse()
            out.faces.append(t.copy())
    return out^


def _crossing_planes() -> _Soup:
    """Returns two squares crossing along the edge (0, 0, 0) -- (0, 0, 1),
    vertices 0 and 1, each oriented consistently."""
    var out = _Soup()
    out.positions = [
        Vector3(0, 0, 0),
        Vector3(0, 0, 1),
        Vector3(-1, 0, 0),
        Vector3(-1, 0, 1),
        Vector3(1, 0, 0),
        Vector3(1, 0, 1),
        Vector3(0, -1, 0),
        Vector3(0, -1, 1),
        Vector3(0, 1, 0),
        Vector3(0, 1, 1),
    ]
    # in the plane y = 0, then in x = 0
    out.faces = [
        [2, 0, 1],
        [2, 1, 3],
        [0, 4, 5],
        [0, 5, 1],
        [6, 0, 1],
        [6, 1, 7],
        [0, 8, 9],
        [0, 9, 1],
    ]
    return out^


def _double_edges(m: ManifoldSurfaceMesh) -> Int:
    var seen = Dict[Int, Bool]()
    var n = 0
    for e in m.edges():
        var h = m.halfedge(e)
        var a = m.vertex(h).index()
        var b = m.tip_vertex(h).index()
        var key = min(a, b) * m.n_vertices() + max(a, b)
        if key in seen:
            n += 1
        seen[key] = True
    return n


def _point(p: Vector3) -> String:
    return String(p.x, ",", p.y, ",", p.z)


def _gluing(geom: VertexPositionGeometry, original: List[Int]) -> List[String]:
    """Returns the repaired mesh's gluing, independent of its numbering: for
    each halfedge, its face's input index (`original[f]`), its ends'
    positions, and the input index of the face across it (or -1)."""
    ref m = geom.mesh()
    ref pos = geom.vertex_positions()
    var out = List[String]()
    for h in m.halfedges():
        if not m.is_interior(h):
            continue
        var t = m.twin(h)
        var across = original[m.face(t).index()] if m.is_interior(t) else -1
        out.append(
            String(
                original[m.face(h).index()],
                " ",
                _point(pos[m.vertex(h)]),
                " ",
                _point(pos[m.tip_vertex(h)]),
                " ",
                across,
            )
        )
    sort(out)
    return out^


def test_repair_pulls_touching_solids_apart() raises:
    # closed surfaces touching along an edge come apart
    var geom = _cubes_at_an_edge(2, inward=False).repaired()
    ref m = geom.mesh()
    assert_equal(m.n_connected_components(), 2)
    assert_equal(m.n_vertices(), 16)
    assert_equal(m.n_boundary_loops(), 0)
    assert_equal(_double_edges(m), 0)
    assert_equal(m.euler_characteristic(), 4)
    for n in [3, 4]:
        var prisms = _prisms_at_an_edge(n, inward=False).repaired()
        ref p = prisms.mesh()
        assert_equal(p.n_connected_components(), n)
        assert_equal(p.n_vertices(), 6 * n)
        assert_equal(_double_edges(p), 0)
        assert_equal(p.euler_characteristic(), 2 * n)


def test_repair_joins_touching_cavities_of_prisms() raises:
    # n cavities around an edge are joined into one surface, which passes
    # the edge n times
    for n in [3, 4]:
        var soup = _prisms_at_an_edge(n, inward=True)
        var geom = soup.repaired()
        ref m = geom.mesh()
        assert_equal(m.n_connected_components(), 1)
        assert_equal(m.n_vertices(), 2 + 4 * n)
        assert_equal(_double_edges(m), n - 1)
        assert_equal(m.get_face_vertex_list(), soup.faces)


def test_repair_joins_touching_cavities() raises:
    # two cavities touching along an edge are joined into one surface, with
    # two edges between the edge's ends
    var geom = _cubes_at_an_edge(2, inward=True).repaired()
    ref m = geom.mesh()
    assert_equal(m.n_connected_components(), 1)
    assert_equal(m.n_vertices(), 14)
    assert_equal(_double_edges(m), 1)
    assert_equal(m.euler_characteristic(), 2)
    # every face kept its orientation (inward)
    var soup = _cubes_at_an_edge(2, inward=True)
    assert_equal(m.get_face_vertex_list(), soup.faces)


def test_repair_crossing_planes() raises:
    # each face is glued to the perpendicular one it faces away from: two
    # L-shaped sheets, apart
    var soup = _crossing_planes()
    var geom = soup.repaired()
    geom.require[Quantity.FACE_NORMALS]()
    ref m = geom.mesh()
    assert_equal(m.n_connected_components(), 2)
    assert_equal(m.n_vertices(), 12)
    assert_equal(m.get_face_vertex_list()[0:2], soup.faces[0:2])
    for e in m.edges():
        if m.is_boundary(e):
            continue
        var h = m.halfedge(e)
        var a = geom.vertex_positions()[m.vertex(h)]
        var b = geom.vertex_positions()[m.tip_vertex(h)]
        if a.x != 0.0 or a.y != 0.0 or b.x != 0.0 or b.y != 0.0:
            continue
        # on the crossing: two perpendicular faces, around the quadrant
        # x < 0 < y (their normals point out of it) or x > 0 > y (into it)
        var f = m.face(h)
        var g = m.face(m.twin(h))
        assert_equal(geom.face_normals()[f].dot(geom.face_normals()[g]), 0.0)
        var cf = geom.vertex_positions()[m.tip_vertex(m.next(h))]
        var cg = geom.vertex_positions()[m.tip_vertex(m.next(m.twin(h)))]
        var corner = cf + cg
        assert_equal(corner.x + corner.y, 0.0)
        assert_equal(abs(corner.x), 1.0)
        var into = geom.face_normals()[f].dot(cg) > 0.0
        assert_equal(into, corner.x > 0.0)


def test_repair_book_by_angle() raises:
    # three pages at 0, 120, and 240 degrees around edge 0 -- 1: the two
    # facing away from each other (1 and 2, around 180 degrees) stay glued
    var faces: List[List[Int]] = [[0, 1, 2], [1, 0, 3], [0, 1, 4]]
    var s = sqrt(3.0) / 2.0
    var positions: List[Vector3] = [
        Vector3(0, 0, 0),
        Vector3(0, 0, 1),
        Vector3(1, 0, 0),
        Vector3(-0.5, s, 0),
        Vector3(-0.5, -s, 0),
    ]
    var soup = make_parameterized_surface_mesh_and_geometry(
        faces, positions, List[List[Vector2]]()
    )
    soup.repair()
    var geom = soup.to_manifold_geometry()
    ref m = geom.mesh()
    assert_equal(m.n_connected_components(), 2)
    assert_equal(m.n_vertices(), 7)
    for h in m.adjacent_halfedges(m.face(0)):
        assert_false(m.is_interior(m.twin(h)))
    var glued = 0
    for h in m.adjacent_halfedges(m.face(1)):
        var t = m.twin(h)
        if m.is_interior(t) and m.face(t).index() == 2:
            glued += 1
    assert_equal(glued, 1)


def test_repair_is_independent_of_face_order() raises:
    # shuffled faces give the same gluing and orientations; a minority of
    # faces inverted in each sheet is turned back (not in the crossing
    # planes, whose half squares are sheets of two faces: a tie)
    var soups = List[_Soup]()
    soups.append(_cubes_at_an_edge(2, inward=False))
    soups.append(_cubes_at_an_edge(2, inward=True))
    soups.append(_prisms_at_an_edge(3, inward=False))
    soups.append(_prisms_at_an_edge(4, inward=True))
    soups.append(_crossing_planes())
    var mixed = _cubes_at_an_edge(2, inward=False)
    for i in range(12, 24):
        mixed.faces[i].reverse()
    soups.append(mixed^)
    var seed: UInt64 = 12345
    for ref soup in soups:
        var identity = List[Int]()
        for i in range(len(soup.faces)):
            identity.append(i)
        var want = _gluing(soup.repaired(), identity)
        for _ in range(20):
            var order = identity.copy()
            for i in range(len(order) - 1, 0, -1):
                seed = seed * 6364136223846793005 + 1442695040888963407
                var j = Int((seed >> 33) % UInt64(i + 1))
                order.swap_elements(i, j)
            var shuffled = _Soup()
            shuffled.positions = soup.positions.copy()
            for i in range(len(order)):
                var face = soup.faces[order[i]].copy()
                # every fifth face of the input inverted (a minority)
                if order[i] % 5 == 2 and len(soup.faces) > 8:
                    face.reverse()
                shuffled.faces.append(face^)
            assert_equal(_gluing(shuffled.repaired(), order), want)


def test_errors() raises:
    var short: List[List[Int]] = [[0, 1]]
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = SurfaceMesh(short)
    var unused: List[List[Int]] = [[0, 1, 3]]
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = SurfaceMesh(unused)
    var negative: List[List[Int]] = [[0, -1, 2]]
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = SurfaceMesh(negative)
    var book: List[List[Int]] = [[0, 1, 2], [1, 0, 3], [0, 1, 4]]
    var mesh = SurfaceMesh(book)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = mesh.separate_nonmanifold_vertices()
    var e = mesh.edge(0)
    var h = mesh.halfedge(e)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = mesh.separate_to_new_edge(h, h)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = mesh.separate_to_new_edge(h, mesh.next(h))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = mesh.diamond_boundary(e)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = mesh.diamond_boundary(mesh.edge(mesh.next(h)))
    assert_false(mesh.flip(e))
    # a separation on an edge of two halfedges changes nothing
    var grid = SurfaceMesh(_grid(3, 3))
    var g = grid.edge(1)
    var tick = grid.modification_tick()
    var hg = grid.halfedge(g)
    assert_equal(grid.separate_to_new_edge(hg, grid.sibling(hg)), g)
    assert_equal(grid.modification_tick(), tick)


def test_handles_carry_the_mesh() raises:
    var faces = _grid(3, 3)
    var general = SurfaceMesh(faces)
    var manifold = ManifoldSurfaceMesh(faces)
    assert_true(general.owns(general.vertex(0)))
    assert_true(general.owns(Vertex(3)))
    assert_false(general.owns(Vertex(9)))
    comptime if MESH_CHECKS:
        # the two kinds of mesh from the same faces have different tags
        assert_false(general.owns(manifold.vertex(0)))
        assert_false(manifold.owns(general.vertex(0)))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
