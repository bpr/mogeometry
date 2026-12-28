# ===----------------------------------------------------------------------=== #
# mogeometry: tests of cutting a mesh along edges against geometry-central
# (tests/data/surgery/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import cos, sin
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_true,
)

from mogeometry import (
    Edge,
    EdgeData,
    Halfedge,
    ManifoldSurfaceMesh,
    Quantity,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    cut_along_edges,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)

comptime REFERENCE = "tests/data/surgery/reference.txt"
comptime PI = 3.141592653589793


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


struct Cut(Copyable, Movable):
    var edges: List[Int]
    var faces: List[List[Int]]
    var mesh_edges: List[Int]
    var loops: Int
    var parents: List[Int]

    def __init__(out self):
        self.edges = List[Int]()
        self.faces = List[List[Int]]()
        self.mesh_edges = List[Int]()
        self.loops = 0
        self.parents = List[Int]()


struct MeshCase(Copyable, Movable):
    var name: String
    var file: String
    var faces: List[List[Int]]
    var cuts: List[Cut]

    def __init__(out self, name: String):
        self.name = name
        self.file = String()
        self.faces = List[List[Int]]()
        self.cuts = List[Cut]()


def _ints(line: StringSpan, first: Int) raises -> List[Int]:
    var words = List(line.split(" "))
    var out = List[Int]()
    for k in range(first, len(words)):
        out.append(atol(words[k]))
    return out^


def _cases() raises -> List[MeshCase]:
    var out = List[MeshCase]()
    var text: String
    with open(REFERENCE, "r") as f:
        text = f.read()
    var lines = text.splitlines()
    var i = 0
    while i < len(lines):
        var w = List(lines[i].split(" "))
        i += 1
        if w[0] != "mesh":
            raise Error(t"unexpected line: {w[0]}")
        var c = MeshCase(String(w[1]))
        while True:
            var x = List(lines[i].split(" "))
            i += 1
            match x[0]:
                case "end":
                    break
                case "file":
                    c.file = String(x[1])
                case "faces":
                    for _ in range(atol(x[1])):
                        c.faces.append(_ints(lines[i], 1))
                        i += 1
                case "cut":
                    var cut = Cut()
                    cut.edges = _ints(lines[i - 1], 2)
                    while True:
                        var y = List(lines[i].split(" "))
                        i += 1
                        match y[0]:
                            case "done":
                                break
                            case "faces":
                                for _ in range(atol(y[1])):
                                    cut.faces.append(_ints(lines[i], 1))
                                    i += 1
                            case "edges":
                                cut.mesh_edges = _ints(lines[i - 1], 2)
                            case "loops":
                                cut.loops = atol(y[1])
                            case "parents":
                                cut.parents = _ints(lines[i - 1], 2)
                            case _:
                                raise Error(t"unexpected line: {y[0]}")
                    c.cuts.append(cut^)
                case _:
                    raise Error(t"unexpected line: {x[0]}")
        out.append(c^)
    return out^


def _mesh(c: MeshCase) raises -> ManifoldSurfaceMesh:
    if c.file:
        return read_manifold_surface_mesh(c.file).into_mesh()
    return ManifoldSurfaceMesh(c.faces)


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


def _edges(mesh: ManifoldSurfaceMesh) -> List[Int]:
    var out = List[Int]()
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        out.append(mesh.tail_vertex(h).index())
        out.append(mesh.tip_vertex(h).index())
    return out^


def _torus(n: Int, m: Int) raises -> VertexPositionGeometry:
    """A torus, `n` by `m` vertices (vertex `i m + j`)."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(m):
            var a = i * m + j
            var b = ((i + 1) % n) * m + j
            var c = ((i + 1) % n) * m + (j + 1) % m
            var d = i * m + (j + 1) % m
            faces.append([a, b, c])
            faces.append([a, c, d])
            var u = 2 * PI * Float64(i) / Float64(n)
            var v = 2 * PI * Float64(j) / Float64(m)
            ps.append(
                Vector3(
                    (1 + 0.4 * cos(v)) * cos(u),
                    (1 + 0.4 * cos(v)) * sin(u),
                    0.4 * sin(v),
                )
            )
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def _grid(n: Int) raises -> ManifoldSurfaceMesh:
    """A triangulated grid, `n` by `n` vertices (vertex `i n + j`)."""
    var faces = List[List[Int]]()
    for i in range(n - 1):
        for j in range(n - 1):
            var a = i * n + j
            faces.append([a, a + n, a + n + 1])
            faces.append([a, a + n + 1, a + 1])
    return ManifoldSurfaceMesh(faces)


def _cut_of(mesh: ManifoldSurfaceMesh, path: List[Int]) -> EdgeData[Bool]:
    """The edges joining consecutive vertices of a path."""
    var cut = EdgeData[Bool](mesh, False)
    for k in range(len(path) - 1):
        cut[mesh.connecting_edge(Vertex(path[k]), Vertex(path[k + 1]))] = True
    return cut^


def _check(
    mesh: ManifoldSurfaceMesh, cut: EdgeData[Bool], loops: Int, components: Int
) raises:
    """Cuts and checks the result: the faces kept, every cut edge on the
    boundary, each interior halfedge's parent in the same face and corner,
    the copies of a vertex all from it, the input's boundary halfedges
    their own parents, the new exterior halfedges none."""
    var r = cut_along_edges(mesh, cut)
    ref out = r.mesh
    out.validate_connectivity()
    assert_equal(out.n_faces(), mesh.n_faces())
    assert_equal(out.n_boundary_loops(), loops)
    assert_equal(out.n_connected_components(), components)
    for e in mesh.edges():
        if cut[e]:
            assert_true(out.is_boundary(e))
    var kept = 0
    for h in out.halfedges():
        var p = r.parent_halfedges[h]
        if out.is_interior(h):
            assert_true(mesh.is_interior(p))
            assert_equal(out.face(h).index(), mesh.face(p).index())
            assert_equal(r.parent_halfedges[out.next(h)], mesh.next(p))
        elif p != Halfedge():
            assert_false(mesh.is_interior(p))
            assert_equal(p, h)
            kept += 1
    assert_equal(kept, mesh.n_exterior_halfedges())
    for v in out.vertices():
        var origin = Vertex()
        for h in out.outgoing_halfedges(v):
            if not out.is_interior(h):
                continue
            var w = mesh.tail_vertex(r.parent_halfedges[h])
            if origin == Vertex():
                origin = w
            assert_equal(w, origin)


# ===----------------------------------------------------------------------=== #
# Tests
# ===----------------------------------------------------------------------=== #


def test_matches_geometry_central() raises:
    var n = 0
    for c in _cases():
        var mesh = _mesh(c)
        for k in range(len(c.cuts)):
            ref ref_cut = c.cuts[k]
            var label = String(c.name, " cut ", k)
            var cut = EdgeData[Bool](mesh, False)
            for e in ref_cut.edges:
                cut[Edge(e)] = True
            var r = cut_along_edges(mesh, cut)
            assert_equal(r.mesh.get_face_vertex_list(), ref_cut.faces, label)
            assert_equal(_edges(r.mesh), ref_cut.mesh_edges, label)
            assert_equal(r.mesh.n_boundary_loops(), ref_cut.loops, label)
            var parents = List[Int]()
            for h in r.mesh.halfedges():
                parents.append(
                    r.parent_halfedges[h].index() if r.mesh.is_interior(
                        h
                    ) else -1
                )
            assert_equal(parents, ref_cut.parents, label)
            n += 1
    assert_equal(n, 12)


def test_cut_graph_opens_a_torus() raises:
    # A meridian and a longitude meeting at vertex 0 open the torus to a
    # disk; positions carried over by the parents keep the area
    var geom = _torus(10, 8)
    ref mesh = geom.mesh()
    var path = List[Int]()
    for j in range(9):
        path.append(j % 8)
    var cut = _cut_of(mesh, path)
    for i in range(10):
        cut[
            mesh.connecting_edge(Vertex(i * 8), Vertex(((i + 1) % 10) * 8))
        ] = True
    _check(mesh, cut, 1, 1)
    var r = cut_along_edges(mesh, cut)
    assert_equal(r.mesh.euler_characteristic(), 2)  # a disk (loops as faces)
    assert_equal(r.mesh.n_vertices(), mesh.n_vertices() + 8 + 10 + 1)
    geom.require[Quantity.VERTEX_POSITIONS]()
    var ps = VertexData[Vector3](r.mesh, Vector3.zero())
    for h in r.mesh.interior_halfedges():
        ps[r.mesh.tail_vertex(h)] = geom.vertex_positions()[
            mesh.tail_vertex(r.parent_halfedges[h])
        ]
    var cut_geom = VertexPositionGeometry(r.mesh.copy(), ps^)
    var a = 0.0
    var b = 0.0
    for f in mesh.faces():
        a += geom.face_area(f)
        b += cut_geom.face_area(f)
    assert_almost_equal(a, b, atol=1e-13, rtol=0)


def test_forest() raises:
    # Two stars apart are both cut (geometry-central cuts only the first)
    var geom = _torus(10, 8)
    ref mesh = geom.mesh()
    var cut = EdgeData[Bool](mesh, False)
    for center in [0, 44]:
        for e in mesh.adjacent_edges(Vertex(center)):
            cut[e] = True
    _check(mesh, cut, 2, 1)


def test_cuts_reaching_the_boundary() raises:
    var grid = _grid(6)
    # a notch from the boundary inward: still one loop
    _check(grid, _cut_of(grid, [2, 8, 14]), 1, 1)
    # a chord across: two pieces
    _check(grid, _cut_of(grid, [2, 8, 14, 20, 26, 32]), 2, 2)
    # a slit inside, and a chord: three loops in two pieces
    var cut = _cut_of(grid, [2, 8, 14, 20, 26, 32])
    cut[grid.connecting_edge(Vertex(15), Vertex(16))] = True
    cut[grid.connecting_edge(Vertex(16), Vertex(22))] = True
    _check(grid, cut, 3, 2)
    # boundary edges need no cut
    var edge_cut = EdgeData[Bool](grid, False)
    for e in grid.edges():
        if grid.is_boundary(e):
            edge_cut[e] = True
    var r = cut_along_edges(grid, edge_cut)
    assert_equal(r.mesh.get_face_vertex_list(), grid.get_face_vertex_list())
    assert_equal(r.mesh.n_vertices(), grid.n_vertices())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
