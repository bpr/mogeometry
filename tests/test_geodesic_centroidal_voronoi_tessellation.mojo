# ===----------------------------------------------------------------------=== #
# mogeometry: tests of the geodesic centroidal Voronoi tessellation, against
# geometry-central's results (tests/data/geodesic_centroidal_voronoi_
# tessellation/, from a corrected copy of its code) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import sqrt
from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
)

from mogeometry import (
    Edge,
    EdgeData,
    EdgeLengthGeometry,
    Face,
    ManifoldSurfaceMesh,
    SurfacePoint,
    SurfacePointType,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    VoronoiOptions,
    compute_geodesic_centroidal_voronoi_tessellation,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = (
    "tests/data/geodesic_centroidal_voronoi_tessellation/reference.txt"
)
comptime EPS = 2.220446049250313e-16

comptime POINT_TOLERANCE = 65536
"""Barycentric coordinates of the sites, of 1 (observed 6515: each
iteration's step is a mean of vector heat log maps, compared within 1024
roundoffs in the vector heat tests, then a trace; the steps compound)."""
comptime SHARE_TOLERANCE = 4096
"""Each cell's share at a vertex, of 1 (observed 485)."""


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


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
        return String(List(self.lines[self.i].split(" "))[0])


def _point(words: List[String], mut k: Int) raises -> SurfacePoint:
    """Reads a point from `words[k]` on, advancing `k`."""
    var kind = words[k]
    var index = atol(words[k + 1])
    if kind == "v":
        k += 2
        return SurfacePoint(Vertex(index))
    if kind == "e":
        var t = _bits(words[k + 2])
        k += 3
        return SurfacePoint(Edge(index), t)
    var b = Vector3(
        _bits(words[k + 2]), _bits(words[k + 3]), _bits(words[k + 4])
    )
    k += 5
    return SurfacePoint(Face(index), b)


comptime SNAP = 1e-9
"""A barycentric coordinate this small puts a point on the face's edge
(where rounding decides which face either code reports)."""


def _snapped(mesh: ManifoldSurfaceMesh, p: SurfacePoint) -> SurfacePoint:
    """Returns a point on an edge or at a vertex if it lies within `SNAP`
    of one, else the point."""
    if p.type == SurfacePointType.FACE:
        var h = mesh.halfedge(p.face)
        var hs = [h, mesh.next(h), mesh.next(mesh.next(h))]
        var b = p.face_coords
        for k in range(3):
            if abs(b[k]) < SNAP:
                var a = b[(k + 1) % 3]
                var c = b[(k + 2) % 3]
                return _snapped(
                    mesh,
                    SurfacePoint.along_halfedge(
                        mesh, hs[(k + 1) % 3], c / (a + c)
                    ),
                )
        return p
    if p.type == SurfacePointType.EDGE:
        var h = mesh.halfedge(p.edge)
        if p.t_edge < SNAP:
            return SurfacePoint(mesh.vertex(h))
        if p.t_edge > 1 - SNAP:
            return SurfacePoint(mesh.tip_vertex(h))
    return p


def _point_difference(
    mesh: ManifoldSurfaceMesh,
    actual_in: SurfacePoint,
    expected_in: SurfacePoint,
    label: String,
) raises -> Float64:
    """Returns the largest difference of two points' coordinates, compared
    as they are if in the same element, else as points on an edge or at a
    vertex if both are within `SNAP` of one."""
    var actual = actual_in
    var expected = expected_in
    var same = actual.type == expected.type and (
        (
            actual.type == SurfacePointType.VERTEX
            and actual.vertex.index() == expected.vertex.index()
        )
        or (
            actual.type == SurfacePointType.EDGE
            and actual.edge.index() == expected.edge.index()
        )
        or (
            actual.type == SurfacePointType.FACE
            and actual.face.index() == expected.face.index()
        )
    )
    if not same:
        actual = _snapped(mesh, actual)
        expected = _snapped(mesh, expected)
    var message = String(label, ": ", actual_in, " vs ", expected_in)
    assert_equal(actual.type, expected.type, message)
    if expected.type == SurfacePointType.VERTEX:
        assert_equal(actual.vertex.index(), expected.vertex.index(), message)
        return 0.0
    if expected.type == SurfacePointType.EDGE:
        assert_equal(actual.edge.index(), expected.edge.index(), message)
        return abs(actual.t_edge - expected.t_edge)
    assert_equal(actual.face.index(), expected.face.index(), message)
    var d = 0.0
    for c in range(3):
        d = max(d, abs(actual.face_coords[c] - expected.face_coords[c]))
    return d


def _mesh_and_lengths(mut lines: Lines) raises -> EdgeLengthGeometry:
    var w = lines.next()
    assert_equal(w[0], "faces")
    var faces = List[List[Int]]()
    for _ in range(atol(w[1])):
        var x = lines.next()
        faces.append([atol(x[1]), atol(x[2]), atol(x[3])])
    var mesh = ManifoldSurfaceMesh(faces)
    w = lines.next()
    assert_equal(w[0], "lengths")
    var lengths = EdgeData[Float64](mesh, 0.0)
    for i in range(atol(w[1])):
        lengths[mesh.edge(i)] = _bits(w[2 + i])
    return EdgeLengthGeometry(mesh^, lengths^)


def _points(w: List[String]) raises -> List[SurfacePoint]:
    var out = List[SurfacePoint]()
    var k = 2
    for _ in range(atol(w[1])):
        out.append(_point(w, k))
    return out^


# ===----------------------------------------------------------------------=== #
# Tests
# ===----------------------------------------------------------------------=== #


def test_matches_geometry_central() raises:
    var lines = Lines(REFERENCE)
    var worst_point = 0.0
    var worst_share = 0.0
    var n_queries = 0
    while lines.i < len(lines.lines):
        var w = lines.next()
        assert_equal(w[0], "mesh")
        var name = w[1]
        var input = _mesh_and_lengths(lines)
        while True:
            w = lines.next()
            if w[0] == "end":
                break
            assert_equal(w[0], "query")
            var label = String(name, " ", w[1])
            var options = VoronoiOptions()
            options.iterations = atol(w[2])
            options.step_size = _bits(w[3])
            options.n_sub_iterations = atol(w[4])
            options.use_delaunay = w[5] == "1"
            options.compute_distributions = w[6] == "1"
            var x = lines.next()
            assert_equal(x[0], "init", label)
            options.initial_sites = _points(x)
            var result = compute_geodesic_centroidal_voronoi_tessellation(
                input, options
            )
            x = lines.next()
            assert_equal(x[0], "sites", label)
            var expected = _points(x)
            assert_equal(len(result.site_locations), len(expected), label)
            for i in range(len(expected)):
                var d = _point_difference(
                    input.mesh(),
                    result.site_locations[i],
                    expected[i],
                    String(label, " site ", i),
                )
                worst_point = max(worst_point, d / EPS)
                assert_true(
                    d / EPS <= POINT_TOLERANCE,
                    String(t"{label} site {i}: {d / EPS} roundoffs"),
                )
            assert_equal(
                result.has_distributions, options.compute_distributions, label
            )
            for i in range(len(result.site_distributions)):
                x = lines.next()
                assert_equal(x[0], "dist", label)
                assert_equal(atol(x[1]), i, label)
                for v in input.mesh().vertices():
                    var d = abs(
                        result.site_distributions[i][v]
                        - _bits(x[3 + v.index()])
                    )
                    worst_share = max(worst_share, d / EPS)
                    assert_true(
                        d / EPS <= SHARE_TOLERANCE,
                        String(t"{label} share {i}: {d / EPS}"),
                    )
            assert_equal(lines.next()[0], "done", label)
            n_queries += 1
    print(
        "worst: sites",
        worst_point,
        "shares",
        worst_share,
        "roundoffs over",
        n_queries,
        "queries",
    )
    assert_equal(n_queries, 12)


def _scaled(
    geom: VertexPositionGeometry, s: Float64
) raises -> VertexPositionGeometry:
    var p = VertexData[Vector3](geom.mesh(), Vector3.zero())
    for v in geom.mesh().vertices():
        p[v] = s * geom.vertex_positions()[v]
    return VertexPositionGeometry(geom.mesh().copy(), p^)


def _sites_on(mesh: ManifoldSurfaceMesh) -> List[SurfacePoint]:
    var out = List[SurfacePoint]()
    for k in range(6):
        out.append(SurfacePoint(Face(k * 83), Vector3(0.2, 0.3, 0.5)))
    return out^


def test_scale_invariance() raises:
    # geometry-central divides each step by the cell's weight twice, so its
    # sites depend on the mesh's size; the port's do not (exactly, for a
    # power of two)
    var bob = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var options = VoronoiOptions()
    options.iterations = 6
    options.initial_sites = _sites_on(bob.mesh())
    var base = compute_geodesic_centroidal_voronoi_tessellation(bob, options)
    for s in [2.0, 0.125, 10.0]:
        var g = _scaled(bob, s)
        var r = compute_geodesic_centroidal_voronoi_tessellation(g, options)
        for i in range(len(base.site_locations)):
            var d = _point_difference(
                bob.mesh(),
                r.site_locations[i],
                base.site_locations[i],
                String("scale ", s),
            )
            if s == 2.0 or s == 0.125:
                assert_equal(d, 0.0, String(t"scale {s} site {i}"))
            else:
                assert_true(d < 1e-9, String(t"scale {s}: {d}"))


def _flat_torus(n: Int, h: Float64) raises -> EdgeLengthGeometry:
    """An `n x n` periodic grid of squares of side `h`, each cut into two
    right triangles along the same diagonal, by its edge lengths."""
    var faces = List[List[Int]]()
    for i in range(n):
        for j in range(n):
            var a = i * n + j
            var b = ((i + 1) % n) * n + j
            var c = ((i + 1) % n) * n + (j + 1) % n
            var d = i * n + (j + 1) % n
            faces.append([a, b, c])
            faces.append([a, c, d])
    var mesh = ManifoldSurfaceMesh(faces)
    var lengths = EdgeData[Float64](mesh, 0.0)
    for e in mesh.edges():
        var h0 = mesh.halfedge(e)
        var u = mesh.vertex(h0).index()
        var w = mesh.tip_vertex(h0).index()
        var di = (w // n - u // n + n) % n
        var dj = (w % n - u % n + n) % n
        var diagonal = (di == 1 and dj == 1) or (di == n - 1 and dj == n - 1)
        lengths[e] = h * sqrt(2.0) if diagonal else h
    return EdgeLengthGeometry(mesh^, lengths^)


def test_lattice_is_nearly_fixed_on_a_flat_torus() raises:
    # four sites on a square lattice of a flat torus: each cell is a square
    # centered on its site, so the sites barely move. (Not exactly: the
    # vector heat log map is not odd under the mesh's half turns, in
    # geometry-central's code too: from a vertex, 0.1191 and 0.1183 at its
    # two neighbors along a grid line.)
    var n = 12
    var h = 0.25
    var geom = _flat_torus(n, h)
    var options = VoronoiOptions()
    options.use_delaunay = False
    options.iterations = 3
    for i in [0, 6]:
        for j in [0, 6]:
            options.initial_sites.append(SurfacePoint(Vertex(i * n + j)))
    var r = compute_geodesic_centroidal_voronoi_tessellation(geom, options)
    ref mesh = geom.mesh()
    for k in range(4):
        var v = options.initial_sites[k].vertex
        var p = r.site_locations[k].in_some_face(mesh)
        # the point's offset from v in the grid frame, through its face
        var he = mesh.halfedge(p.face)
        var offset_i = 0.0
        var offset_j = 0.0
        var corners: List[Vertex] = [
            mesh.vertex(he),
            mesh.vertex(mesh.next(he)),
            mesh.vertex(mesh.next(mesh.next(he))),
        ]
        for c in range(3):
            var u = corners[c].index()
            var di = (u // n - v.index() // n + n) % n
            var dj = (u % n - v.index() % n + n) % n
            if di > n // 2:
                di -= n
            if dj > n // 2:
                dj -= n
            offset_i += p.face_coords[c] * Float64(di) * h
            offset_j += p.face_coords[c] * Float64(dj) * h
        var drift = sqrt(offset_i * offset_i + offset_j * offset_j)
        assert_true(drift < 0.02, String(t"site {k} drifted {drift}"))


def _symmetric_square(n: Int) raises -> VertexPositionGeometry:
    """An `n x n` grid of the unit square (n odd), diagonals alternating so
    that it is symmetric under a half turn about its center vertex."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(n):
            ps.append(
                Vector3(
                    Float64(i) / Float64(n - 1),
                    Float64(j) / Float64(n - 1),
                    0.0,
                )
            )
    for i in range(n - 1):
        for j in range(n - 1):
            var a = i * n + j
            var b = a + 1
            var c = a + n + 1
            var d = a + n
            if (i + j) % 2 == 0:
                faces.append([a, b, c])
                faces.append([a, c, d])
            else:
                faces.append([a, b, d])
                faces.append([b, c, d])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def test_single_site_on_a_square() raises:
    # one site's cell is the whole square: from the center it stays (by
    # symmetry); from off center it moves toward the center
    var n = 11
    var geom = _symmetric_square(n)
    var center = Vertex((n // 2) * n + n // 2)
    var options = VoronoiOptions()
    options.use_delaunay = False
    options.iterations = 2
    options.initial_sites = [SurfacePoint(center)]
    var r = compute_geodesic_centroidal_voronoi_tessellation(geom, options)
    var p = r.site_locations[0].interpolate(
        geom.mesh(), geom.vertex_positions()
    )
    assert_true((p - Vector3(0.5, 0.5, 0)).norm() < 1e-12, String(p))
    options.initial_sites = [SurfacePoint(Vertex(2 * n + 3))]
    options.iterations = 4
    r = compute_geodesic_centroidal_voronoi_tessellation(geom, options)
    p = r.site_locations[0].interpolate(geom.mesh(), geom.vertex_positions())
    var start = geom.vertex_positions()[Vertex(2 * n + 3)]
    var c = Vector3(0.5, 0.5, 0)
    assert_true((p - c).norm() < 0.25 * (start - c).norm(), String(p))


def test_shares_sum_to_one() raises:
    var bob = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var options = VoronoiOptions()
    options.n_sites = 5
    options.iterations = 2
    options.compute_distributions = True
    var r = compute_geodesic_centroidal_voronoi_tessellation(bob, options)
    assert_true(r.has_distributions)
    assert_equal(len(r.site_distributions), 5)
    for v in bob.mesh().vertices():
        var s = 0.0
        for d in r.site_distributions:
            assert_true(d[v] >= -1e-12)
            s += d[v]
        assert_almost_equal(s, 1.0, atol=1e-12, rtol=0)


def test_default_sites() raises:
    # without initial sites: n_sites of them, the same each run, distinct
    var bob = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var options = VoronoiOptions()
    options.n_sites = 7
    options.iterations = 1
    var a = compute_geodesic_centroidal_voronoi_tessellation(bob, options)
    var b = compute_geodesic_centroidal_voronoi_tessellation(bob, options)
    assert_equal(len(a.site_locations), 7)
    for i in range(7):
        assert_equal(
            _point_difference(
                bob.mesh(), a.site_locations[i], b.site_locations[i], "rerun"
            ),
            0.0,
        )
        var pi = a.site_locations[i].interpolate(
            bob.mesh(), bob.vertex_positions()
        )
        for j in range(i):
            var pj = a.site_locations[j].interpolate(
                bob.mesh(), bob.vertex_positions()
            )
            assert_true((pi - pj).norm() > 0.05)


def test_errors() raises:
    var bob = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var options = VoronoiOptions()
    options.n_sites = 0
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = compute_geodesic_centroidal_voronoi_tessellation(bob, options)


def test_rejects_sites_off_the_mesh() raises:
    """An initial site out of range raises, with and without the intrinsic
    Delaunay triangulation."""
    var bob = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var options = VoronoiOptions()
    options.initial_sites = [
        SurfacePoint(Vertex(0)),
        SurfacePoint(Face(1_000_000), Vector3(0.2, 0.3, 0.5)),
    ]
    for use_delaunay in [False, True]:
        options.use_delaunay = use_delaunay
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = compute_geodesic_centroidal_voronoi_tessellation(bob, options)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
