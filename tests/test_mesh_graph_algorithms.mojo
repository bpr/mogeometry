# ===----------------------------------------------------------------------=== #
# mogeometry: tests of the mesh graph algorithms against geometry-central
# (tests/data/mesh_graph_algorithms/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import inf, sqrt
from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_equal,
    assert_raises,
    assert_true,
)

from mogeometry import (
    EdgeData,
    Halfedge,
    ManifoldSurfaceMesh,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    make_manifold_surface_mesh_and_geometry,
    minimal_spanning_tree,
    read_manifold_surface_mesh,
    shortest_edge_path,
    spanning_tree_between_vertices,
    vertex_dijkstra_distance_within_radius,
)
from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.utilities.disjoint_sets import DisjointSets

comptime REFERENCE = "tests/data/mesh_graph_algorithms/reference.txt"
comptime EPS = 2.220446049250313e-16


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    """Returns the double whose bit pattern is the decimal integer `word`."""
    return bitcast[.float64](Int64(atol(word)))


@fieldwise_init
struct Path(Copyable, Movable):
    """Holds a path query and geometry-central's halfedges."""

    var start: Int
    var end: Int
    var halfedges: List[Int]


@fieldwise_init
struct Ball(Copyable, Movable):
    """Holds a ball query and geometry-central's distances."""

    var start: Int
    var radius: Float64
    var vertices: List[Int]
    var distances: List[Float64]


struct MeshCase(Copyable, Movable):
    """Holds one mesh of the reference data and its queries."""

    var name: String
    var file: String
    var faces: List[List[Int]]
    var positions: List[Vector3]
    var paths: List[Path]
    var balls: List[Ball]

    def __init__(out self, name: String):
        self.name = name
        self.file = String()
        self.faces = List[List[Int]]()
        self.positions = List[Vector3]()
        self.paths = List[Path]()
        self.balls = List[Ball]()


def _cases() raises -> List[MeshCase]:
    """Returns the meshes and queries of the reference data."""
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
                        var y = List(lines[i].split(" "))
                        i += 1
                        var face = List[Int]()
                        for k in range(1, len(y)):
                            face.append(atol(y[k]))
                        c.faces.append(face^)
                case "positions":
                    for k in range(atol(x[1]) // 3):
                        c.positions.append(
                            Vector3(
                                _bits(x[2 + 3 * k]),
                                _bits(x[3 + 3 * k]),
                                _bits(x[4 + 3 * k]),
                            )
                        )
                case "path":
                    var hs = List[Int]()
                    for k in range(atol(x[3])):
                        hs.append(atol(x[4 + k]))
                    c.paths.append(Path(atol(x[1]), atol(x[2]), hs^))
                case "ball":
                    var vs = List[Int]()
                    var ds = List[Float64]()
                    for k in range(atol(x[3])):
                        vs.append(atol(x[4 + 2 * k]))
                        ds.append(_bits(x[5 + 2 * k]))
                    c.balls.append(Ball(atol(x[1]), _bits(x[2]), vs^, ds^))
                case _:
                    raise Error(t"unexpected line: {x[0]}")
        out.append(c^)
    return out^


def _geometry(c: MeshCase) raises -> VertexPositionGeometry:
    """Returns the case's mesh and geometry."""
    if c.file:
        return read_manifold_surface_mesh(c.file)
    return make_manifold_surface_mesh_and_geometry(c.faces, c.positions)


def _lengths(mut geom: VertexPositionGeometry) raises -> EdgeData[Float64]:
    """Returns a copy of the geometry's edge lengths."""
    geom.require[Quantity.EDGE_LENGTHS]()
    var out = geom.edge_lengths().copy()
    geom.unrequire[Quantity.EDGE_LENGTHS]()
    return out^


def _path_length(
    mesh: ManifoldSurfaceMesh, lengths: EdgeData[Float64], path: List[Int]
) -> Float64:
    """Returns the length of a path given by halfedge indices."""
    var total = 0.0
    for h in path:
        total += lengths[mesh.edge(mesh.halfedge(h))]
    return total


def _check_path(
    mesh: ManifoldSurfaceMesh,
    path: List[Halfedge],
    start: Vertex,
    end: Vertex,
    what: String,
) raises:
    """Checks that consecutive halfedges join, from `start` to `end`."""
    assert_true(mesh.vertex(path[0]) == start, what)
    for k in range(len(path) - 1):
        assert_true(mesh.tip_vertex(path[k]) == mesh.vertex(path[k + 1]), what)
    assert_true(mesh.tip_vertex(path[len(path) - 1]) == end, what)


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #

comptime TOLERANCE = 16.0
"""Distances, in roundoffs of the largest: sums of edge lengths in the
same order, whose last bits differ (fused multiply-adds in the lengths)."""


def test_matches_geometry_central() raises:
    """Checks every path, halfedge for halfedge (a different path only
    where it is as long, a tie broken differently by the lengths' last
    bits), and every ball's vertices and distances."""
    var n_paths = 0
    var n_ties = 0
    var worst = 0.0
    for c in _cases():
        var geom = _geometry(c)
        var lengths = _lengths(geom)
        ref mesh = geom.mesh()
        for p in c.paths:
            var what = String(c.name, " ", p.start, " -> ", p.end)
            var start = mesh.vertex(p.start)
            var end = mesh.vertex(p.end)
            var got = shortest_edge_path(geom, start, end)
            n_paths += 1
            if len(p.halfedges) == 0:
                assert_equal(len(got), 0, what)
                continue
            _check_path(mesh, got, start, end, what)
            var same = len(got) == len(p.halfedges)
            if same:
                for k in range(len(got)):
                    same = same and got[k].index() == p.halfedges[k]
            if not same:
                var mine = List[Int]()
                for h in got:
                    mine.append(h.index())
                var a = _path_length(mesh, lengths, mine)
                var b = _path_length(mesh, lengths, p.halfedges)
                assert_true(
                    abs(a - b) <= TOLERANCE * EPS * b,
                    String(t"{what}: {a} vs {b}"),
                )
                n_ties += 1
        for b in c.balls:
            var what = String(c.name, " ball ", b.start, " r=", b.radius)
            var near = vertex_dijkstra_distance_within_radius(
                geom, mesh.vertex(b.start), b.radius
            )
            var scale = 0.0
            for d in b.distances:
                scale = max(scale, d)
            var tol = TOLERANCE * EPS * max(scale, 1e-300)
            var count = 0
            for k in range(len(b.vertices)):
                guard case .some(d) = near.get(mesh.vertex(b.vertices[k])) else:
                    assert_true(b.distances[k] >= b.radius - tol, what)
                    continue
                count += 1
                var diff = abs(d - b.distances[k])
                worst = max(worst, diff / (EPS * max(scale, 1e-300)))
                assert_true(diff <= tol, what)
            for entry in near.items():
                if entry.value < b.radius - tol:
                    var found = False
                    for v in b.vertices:
                        found = found or v == entry.key.index()
                    assert_true(found, String(t"{what}: {entry.key}"))
    print(
        "  ",
        n_paths,
        "paths,",
        n_ties,
        "ties broken differently; distances within",
        worst,
        "roundoffs",
    )


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _grid(n: Int) raises -> VertexPositionGeometry:
    """Returns an `n x n` grid of unit squares, every square cut along the
    diagonal from `(i, j)` to `(i + 1, j + 1)`; vertex `i * n + j` is at
    `(i, j)`."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(n):
            ps.append(Vector3(Float64(i), Float64(j), 0.0))
    for i in range(n - 1):
        for j in range(n - 1):
            var a = i * n + j
            faces.append([a, a + n, a + n + 1])
            faces.append([a, a + n + 1, a + 1])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def test_distances_on_a_grid() raises:
    """Checks, on a grid whose diagonals all run the same way, that the
    distance along edges from a corner to `(i, j)` is
    `min(i, j) sqrt 2 + |i - j|`, within a radius and along paths."""
    var n = 9
    var geom = _grid(n)
    ref mesh = geom.mesh()
    var lengths = _lengths(geom)
    var corner = mesh.vertex(0)
    var radius = 6.5
    var near = vertex_dijkstra_distance_within_radius(geom, corner, radius)
    var count = 0
    for v in mesh.vertices():
        var i = v.index() // n
        var j = v.index() % n
        var want = Float64(min(i, j)) * sqrt(2.0) + Float64(abs(i - j))
        if want > radius:
            assert_true(v not in near, String(v))
            continue
        count += 1
        assert_true(abs(near[v] - want) <= 1e-14, String(t"{v}: {near[v]}"))
        if v != corner:
            var path = shortest_edge_path(geom, corner, v)
            _check_path(mesh, path, corner, v, String(v))
            var total = 0.0
            for h in path:
                total += lengths[mesh.edge(h)]
            assert_true(abs(total - want) <= 1e-14, String(t"{v}: {total}"))
    assert_equal(len(near), count)


def _total(
    mesh: ManifoldSurfaceMesh, lengths: EdgeData[Float64], tree: EdgeData[Bool]
) -> Float64:
    """Returns the total length of the tree's edges."""
    var total = 0.0
    for e in mesh.edges():
        if tree[e]:
            total += lengths[e]
    return total


def _prim_weight(
    mesh: ManifoldSurfaceMesh, lengths: EdgeData[Float64]
) -> Float64:
    """Returns the weight of a minimal spanning forest, by Prim's
    algorithm in its simple quadratic form, one component at a time."""
    var n = mesh.n_vertices()
    var best = List[Float64](length=n, fill=inf[.float64]())
    var done = List[Bool](length=n, fill=False)
    var total = 0.0
    for _ in range(n):
        var pick = -1
        for i in range(n):
            if not done[i] and (pick < 0 or best[i] < best[pick]):
                pick = i
        if best[pick] < inf[.float64]():
            total += best[pick]
        done[pick] = True
        for e in mesh.adjacent_edges(mesh.vertex(pick)):
            var h = mesh.halfedge(e)
            var w = mesh.tip_vertex(h).index()
            if w == pick:
                w = mesh.vertex(h).index()
            if not done[w] and lengths[e] < best[w]:
                best[w] = lengths[e]
    return total


def _check_forest(
    mesh: ManifoldSurfaceMesh, tree: EdgeData[Bool], what: String
) raises -> Int:
    """Checks that the edges hold no cycle; returns how many there are."""
    var sets = DisjointSets(mesh.n_vertices())
    var count = 0
    for e in mesh.edges():
        if tree[e]:
            var h = mesh.halfedge(e)
            var a = mesh.vertex(h).index()
            var b = mesh.tip_vertex(h).index()
            assert_true(sets.find(a) != sets.find(b), String(t"{what}: cycle"))
            sets.merge(a, b)
            count += 1
    return count


def test_minimal_spanning_tree() raises:
    """Checks that the tree spans every vertex with one edge fewer than
    the vertices, holds no cycle, and weighs as little as Prim's."""
    for name in ["tests/meshes/bob_small.ply", "tests/meshes/spot.ply"]:
        var geom = read_manifold_surface_mesh(name)
        var lengths = _lengths(geom)
        var tree = minimal_spanning_tree(geom)
        ref mesh = geom.mesh()
        var count = _check_forest(mesh, tree, name)
        assert_equal(count, mesh.n_vertices() - 1, name)
        var a = _total(mesh, lengths, tree)
        var b = _prim_weight(mesh, lengths)
        assert_true(abs(a - b) <= 1e-12 * b, String(t"{name}: {a} {b}"))


def _two_components() raises -> VertexPositionGeometry:
    """Returns two separate grids side by side."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    var n = 4
    for g in range(2):
        var base = len(ps)
        for i in range(n):
            for j in range(n):
                ps.append(
                    Vector3(Float64(i) + 10.0 * Float64(g), Float64(j), 0.0)
                )
        for i in range(n - 1):
            for j in range(n - 1):
                var a = base + i * n + j
                faces.append([a, a + n, a + n + 1])
                faces.append([a, a + n + 1, a + 1])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def test_spanning_tree_between_vertices() raises:
    """Checks that the pruned tree joins the required vertices, lies in the
    minimal spanning tree, has only required vertices as leaves, and gives
    no edges for no vertices, one vertex, or a component without them."""
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    ref mesh = geom.mesh()
    var required: List[Vertex] = [
        mesh.vertex(3),
        mesh.vertex(77),
        mesh.vertex(140),
        mesh.vertex(201),
    ]
    var full = minimal_spanning_tree(geom)
    var tree = spanning_tree_between_vertices(geom, required)
    _ = _check_forest(mesh, tree, "bob")
    var sets = DisjointSets(mesh.n_vertices())
    var degree = VertexData[Int](mesh, 0)
    for e in mesh.edges():
        if tree[e]:
            assert_true(full[e], "outside the minimal tree")
            var h = mesh.halfedge(e)
            sets.merge(mesh.vertex(h).index(), mesh.tip_vertex(h).index())
            degree[mesh.vertex(h)] += 1
            degree[mesh.tip_vertex(h)] += 1
    for v in required:
        assert_true(sets.find(v.index()) == sets.find(required[0].index()))
    for v in mesh.vertices():
        if degree[v] == 1:
            var is_required = False
            for r in required:
                is_required = is_required or r == v
            assert_true(is_required, String(t"{v} is a leaf"))
    for count_of in [0, 1]:
        var some = List[Vertex]()
        if count_of == 1:
            some.append(mesh.vertex(5))
        var none = spanning_tree_between_vertices(geom, some)
        assert_equal(_check_forest(mesh, none, "few"), 0)
    # two components, vertices in only the first
    var two = _two_components()
    ref m2 = two.mesh()
    var t2 = spanning_tree_between_vertices(two, [m2.vertex(0), m2.vertex(15)])
    for e in m2.edges():
        if t2[e]:
            assert_true(m2.vertex(m2.halfedge(e)).index() < 16, "second grid")
    assert_true(_check_forest(m2, t2, "two") >= 3)


def test_components_and_edge_cases() raises:
    """Checks that a path to another component and from a vertex to itself
    are empty, a ball stays in its component, a minimal spanning tree of
    two components spans each, and that the edge lengths are released."""
    var geom = _two_components()
    ref mesh = geom.mesh()
    assert_equal(
        len(shortest_edge_path(geom, mesh.vertex(0), mesh.vertex(20))), 0
    )
    assert_equal(
        len(shortest_edge_path(geom, mesh.vertex(3), mesh.vertex(3))), 0
    )
    var near = vertex_dijkstra_distance_within_radius(geom, mesh.vertex(0), 1e9)
    assert_equal(len(near), 16)
    var tree = minimal_spanning_tree(geom)
    assert_equal(_check_forest(mesh, tree, "two"), mesh.n_vertices() - 2)
    # a negative radius keeps the start alone
    var alone = vertex_dijkstra_distance_within_radius(
        geom, mesh.vertex(0), -1.0
    )
    assert_equal(len(alone), 1)
    assert_true(not geom.is_required[Quantity.EDGE_LENGTHS]())


def test_rejects_vertices_off_the_mesh() raises:
    """A vertex out of range, or deleted, raises, also as both ends of a
    path."""
    var geom = _grid(7)
    # a collapse leaves the dead endpoint's handle without a dense index
    var he = geom.mesh().halfedge(Vertex(24))
    var a = geom.mesh().tail_vertex(he)
    var b = geom.mesh().tip_vertex(he)
    _ = geom.mesh_mut().collapse_edge_triangular(geom.mesh().edge(he))
    var dead = a if geom.mesh().is_dead(a) else b
    assert_true(geom.mesh().is_dead(dead))
    geom.refresh()
    var v = geom.mesh().vertex(0)
    for bad in [dead, Vertex(-1), Vertex(1_000_000)]:
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = shortest_edge_path(geom, bad, v)
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = shortest_edge_path(geom, v, bad)
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = shortest_edge_path(geom, bad, bad)
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = vertex_dijkstra_distance_within_radius(geom, bad, 2.0)
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = spanning_tree_between_vertices(geom, [v, bad])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
