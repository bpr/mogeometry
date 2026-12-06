# ===----------------------------------------------------------------------=== #
# mogeometry: tests of convex embedding (Alexandrov's theorem, Bobenko and
# Izmestiev's method), against geometry-central's results
# (tests/data/embed_convex/, from a corrected copy of its code) and exact
# answers.
# ===----------------------------------------------------------------------=== #

from std.math import sqrt
from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_true,
)

from mogeometry import (
    ConvexEmbedder,
    CornerData,
    EdgeData,
    EdgeLengthGeometry,
    EmbedConvexOptions,
    ManifoldSurfaceMesh,
    Vector2,
    Vector3,
    Vertex,
    VertexPositionGeometry,
    embed_convex,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
    texture_lengths,
)

comptime REFERENCE = "tests/data/embed_convex/reference.txt"
comptime EPS = 2.220446049250313e-16

comptime TOLERANCE = 8388608
"""Radii and positions, of the mesh's mean edge length (observed 3261082,
7e-10, on the flat ellipsoid; under 15000 on the others). Newton's method
stops at a residual of 1e-4, so the radii are an iterate, not a root, and
each step is a solve with the Jacobian, ill-conditioned on the flat
ellipsoid: the codes' rounding differences grow by its condition."""


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSlice) raises -> Float64:
    return bitcast[DType.float64](Int64(atol(word)))


struct Lines(Movable):
    var lines: List[String]
    var i: Int

    def __init__(out self, path: String) raises:
        var text: String
        with open(path, "r") as f:
            text = f.read()
        self.lines = List[String]()
        for line in text.splitlines():
            self.lines.append(String(line))
        self.i = 0

    def next(mut self) -> List[String]:
        var words = List[String]()
        for w in self.lines[self.i].split(" "):
            words.append(String(w))
        self.i += 1
        return words^

    def peek(self) -> String:
        return String(self.lines[self.i].split(" ")[0])


def _faces(mut lines: Lines, n: Int) raises -> List[List[Int]]:
    var faces = List[List[Int]]()
    for _ in range(n):
        var x = lines.next()
        faces.append([atol(x[1]), atol(x[2]), atol(x[3])])
    return faces^


def test_matches_geometry_central() raises:
    var lines = Lines(REFERENCE)
    var worst = 0.0
    var n_queries = 0
    while lines.i < len(lines.lines):
        var w = lines.next()
        assert_equal(w[0], "mesh")
        var name = w[1]
        w = lines.next()
        var faces = _faces(lines, atol(w[1]))
        var mesh = ManifoldSurfaceMesh(faces)
        w = lines.next()
        var lengths = EdgeData[Float64](mesh, 0.0)
        var mean = 0.0
        for i in range(atol(w[1])):
            lengths[mesh.edge(i)] = _bits(w[2 + i])
            mean += lengths[mesh.edge(i)]
        mean /= Float64(mesh.n_edges())
        while True:
            w = lines.next()
            if w[0] == "end":
                break
            var label = String(name, " ", w[1])
            var scale = _bits(w[2])
            var options = EmbedConvexOptions()
            options.embedding_tolerance = _bits(w[3])
            var scaled = EdgeData[Float64](mesh, 0.0)
            for e in mesh.edges():
                scaled[e] = scale * lengths[e]
            var geom = EdgeLengthGeometry(
                ManifoldSurfaceMesh(copy=mesh), scaled^
            )
            var embedder = ConvexEmbedder(geom, options)
            var x = lines.next()
            assert_equal(x[0], "success", label)
            if lines.peek() == "init_failed":
                _ = lines.next()
                assert_false(embedder.init(), label)
                assert_equal(lines.next()[0], "done", label)
                n_queries += 1
                continue
            assert_true(embedder.init(), label)
            var success = embedder.embed()
            assert_equal(success, x[1] == "1", String(label, ": success"))
            embedder.refresh_vertex_coordinates()
            ref m = embedder.tri.mesh()
            x = lines.next()
            assert_equal(x[0], "result", label)
            assert_equal(m.n_faces(), atol(x[1]), label)
            var expected_faces = _faces(lines, atol(x[1]))
            var k = 0
            for f in m.faces():
                var h = m.halfedge(f)
                assert_equal(
                    [
                        m.vertex(h).index(),
                        m.vertex(m.next(h)).index(),
                        m.vertex(m.next(m.next(h))).index(),
                    ],
                    expected_faces[k],
                    String(label, ": face ", k),
                )
                k += 1
            var size = scale * mean
            x = lines.next()
            assert_equal(x[0], "r", label)
            for v in m.vertices():
                var d = abs(embedder.r[v] - _bits(x[2 + v.index()])) / (
                    size * EPS
                )
                worst = max(worst, d)
                assert_true(d <= TOLERANCE, String(label, ": r ", d))
            x = lines.next()
            assert_equal(x[0], "x", label)
            for v in m.vertices():
                var i = 2 + 3 * v.index()
                var p = Vector3(_bits(x[i]), _bits(x[i + 1]), _bits(x[i + 2]))
                var d = (embedder.embedding[v] - p).norm() / (size * EPS)
                worst = max(worst, d)
                assert_true(d <= TOLERANCE, String(label, ": x ", d))
            assert_equal(lines.next()[0], "done", label)
            n_queries += 1
    print("worst:", worst, "roundoffs over", n_queries, "queries")
    assert_equal(n_queries, 12)


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _icosahedron(
    sx: Float64, sy: Float64, sz: Float64
) raises -> VertexPositionGeometry:
    """An icosahedron stretched along the axes (a convex polyhedron)."""
    var t = (1.0 + sqrt(5.0)) / 2.0
    var ps: List[Vector3] = [
        Vector3(-1, t, 0),
        Vector3(1, t, 0),
        Vector3(-1, -t, 0),
        Vector3(1, -t, 0),
        Vector3(0, -1, t),
        Vector3(0, 1, t),
        Vector3(0, -1, -t),
        Vector3(0, 1, -t),
        Vector3(t, 0, -1),
        Vector3(t, 0, 1),
        Vector3(-t, 0, -1),
        Vector3(-t, 0, 1),
    ]
    for i in range(len(ps)):
        ps[i] = Vector3(sx * ps[i].x, sy * ps[i].y, sz * ps[i].z)
    var fs: List[List[Int]] = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ]
    return make_manifold_surface_mesh_and_geometry(fs, ps)


def _congruence_error(
    a: VertexPositionGeometry, b: VertexPositionGeometry
) -> Float64:
    """Returns the largest difference between the two meshes' distances
    between any two vertices (zero for congruent ones)."""
    var worst = 0.0
    var n = a.mesh().n_vertices()
    for i in range(n):
        for j in range(i + 1, n):
            var da = (
                a.vertex_positions()[Vertex(i)]
                - a.vertex_positions()[Vertex(j)]
            ).norm()
            var db = (
                b.vertex_positions()[Vertex(i)]
                - b.vertex_positions()[Vertex(j)]
            ).norm()
            worst = max(worst, abs(da - db))
    return worst


def test_a_convex_polyhedron_comes_back() raises:
    # Alexandrov: the metric of a convex polyhedron is the surface of only
    # that polyhedron (up to a rigid motion)
    for scale in [1.0, 1e-3, 1e3]:
        var geom = _icosahedron(scale, 0.8 * scale, 0.6 * scale)
        var r = embed_convex(geom)
        assert_true(r.success, r.message)
        var e = _congruence_error(geom, r.geometry.value())
        # geometry-central fails at 1e-3 (its margins are absolute)
        assert_true(e < 1e-6 * scale, String("scale ", scale, ": ", e))


def test_texture_coordinates() raises:
    # texture coordinates laid out face by face: the same lengths, the same
    # polyhedron
    var geom = _icosahedron(1.0, 0.7, 0.5)
    ref mesh = geom.mesh()
    var uv = CornerData[Vector2](mesh, Vector2.zero())
    for f in mesh.faces():
        var h = mesh.halfedge(f)
        var a = geom.vertex_positions()[mesh.vertex(h)]
        var b = geom.vertex_positions()[mesh.vertex(mesh.next(h))]
        var c = geom.vertex_positions()[mesh.vertex(mesh.next(mesh.next(h)))]
        var ex = (b - a).unit()
        var ey = ((c - a) - (c - a).dot(ex) * ex).unit()
        uv[mesh.corner(h)] = Vector2(0, 0)
        uv[mesh.corner(mesh.next(h))] = Vector2((b - a).dot(ex), 0)
        uv[mesh.corner(mesh.next(mesh.next(h)))] = Vector2(
            (c - a).dot(ex), (c - a).dot(ey)
        )
    var lengths = texture_lengths(mesh, uv)
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        var d = (
            geom.vertex_positions()[mesh.tip_vertex(h)]
            - geom.vertex_positions()[mesh.vertex(h)]
        ).norm()
        assert_true(abs(lengths[e] - d) < 1e-14)
    var r = embed_convex(mesh, uv)
    assert_true(r.success, r.message)
    assert_true(_congruence_error(geom, r.geometry.value()) < 1e-6)


def test_flips_keep_the_triangulation_consistent() raises:
    # a flattened ellipsoid's triangulation is far from Delaunay: the flips
    # go through the triangulation, so an edge it reports as an input edge
    # is one (geometry-central's simple IDT flips left all 88 reported so)
    var geom = _icosahedron(1.0, 0.4, 0.25)
    var embedder = ConvexEmbedder(geom)
    assert_true(embedder.init())
    ref m = embedder.tri.mesh()
    ref input = geom.mesh()
    var flipped = 0
    for e in m.edges():
        var h = m.halfedge(e)
        var g = input.halfedge(input.edge(e.index()))
        var a = m.vertex(h).index()
        var b = m.tip_vertex(h).index()
        var c = input.vertex(g).index()
        var d = input.tip_vertex(g).index()
        var same = (a == c and b == d) or (a == d and b == c)
        if not same:
            flipped += 1
            assert_false(embedder.tri.check_edge_original(e))
    assert_true(flipped > 0)


def test_what_cannot_be_embedded() raises:
    # a boundary, a torus, a vertex of negative curvature
    var cap = make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2], [0, 2, 3], [0, 3, 1]],
        [
            Vector3(0, 0, 1),
            Vector3(1, 0, 0),
            Vector3(0, 1, 0),
            Vector3(-1, -1, 0),
        ],
    )
    var r = embed_convex(cap)
    assert_false(r.success)
    assert_false(Bool(r.geometry))
    assert_true("boundary" in r.message, r.message)
    var bob = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    r = embed_convex(bob)
    assert_false(r.success)
    assert_true("spherical" in r.message, r.message)
    var spot = read_manifold_surface_mesh("tests/meshes/spot.ply")
    r = embed_convex(spot)
    assert_false(r.success)
    assert_true("angle sums" in r.message, r.message)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
