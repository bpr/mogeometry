# ===----------------------------------------------------------------------=== #
# mogeometry: tests of flip geodesics (FlipEdgeNetwork), against
# geometry-central's results (tests/data/flip_geodesics/, from a corrected
# copy of its code), its GoogleTest cases, and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import cos, inf, sin
from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from mogeometry import (
    Edge,
    EdgeData,
    EdgeLengthGeometry,
    Face,
    FlipEdgeNetwork,
    Halfedge,
    ManifoldSurfaceMesh,
    Quantity,
    SurfacePoint,
    SurfacePointType,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    compute_face_areas,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
    shortest_edge_path,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/flip_geodesics/reference.txt"
comptime EPS = 2.220446049250313e-16
comptime PI = 3.141592653589793

# Tolerances, in roundoffs (eps times the scale named); the observed worst
# cases are printed by test_matches_geometry_central.
comptime ANGLE_TOLERANCE = 4096
"""The smallest bend angles, of 2 pi (observed 234, straight bends at
vertices splitting path edges after refinement; 1163 with Mojo
1.4.0.dev2026122705 for AVX2, which fuses other multiply-adds; 25 without
fused ones, as in the reference)."""
comptime LENGTH_TOLERANCE = 4096
"""Path and edge lengths, of the mesh's mean edge length (a path's total of
its length; observed 440)."""
comptime POINT_TOLERANCE = 4194304
"""Barycentric coordinates of the traced polylines, of 1 (observed
1045645, 2.3e-10, on spot's path from vertex 0 across 40 faces; 90255 on
bob; 3137908 with that nightly for AVX2). Each segment of a geodesic is a
long trace across the input, an initial-value problem whose error grows
with its length and where it crosses edges at shallow angles or passes
near vertices (the tracer's own tests: 6e-11 after 15 edges)."""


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


struct Worst(Movable):
    """The worst difference seen per family, in roundoffs."""

    var angle: Float64
    var length: Float64
    var point: Float64

    def __init__(out self):
        self.angle = 0
        self.length = 0
        self.point = 0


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


def _check_point(
    mesh: ManifoldSurfaceMesh,
    actual_in: SurfacePoint,
    expected_in: SurfacePoint,
    mut worst: Worst,
    label: String,
) raises:
    """Compares two points of `mesh`: as they are if in the same element,
    else as points on an edge or at a vertex if both are within `SNAP` of
    one."""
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
    var d = 0.0
    match expected.type:
        case .VERTEX:
            assert_equal(
                actual.vertex.index(), expected.vertex.index(), message
            )
        case .EDGE:
            assert_equal(actual.edge.index(), expected.edge.index(), message)
            d = abs(actual.t_edge - expected.t_edge)
        case _:
            assert_equal(actual.face.index(), expected.face.index(), message)
            for c in range(3):
                d = max(d, abs(actual.face_coords[c] - expected.face_coords[c]))
    var r = d / EPS
    worst.point = max(worst.point, r)
    if r > POINT_TOLERANCE:
        raise Error(t"{message}: off by {r} roundoffs")


def _check_angle(
    actual: Float64, expected: Float64, mut worst: Worst, label: String
) raises:
    if expected == inf[.float64]():
        assert_equal(actual, expected, label)
        return
    var r = abs(actual - expected) / (2 * PI * EPS)
    worst.angle = max(worst.angle, r)
    if r > ANGLE_TOLERANCE:
        raise Error(t"{label}: {actual} vs {expected}, {r} roundoffs")


def _check_length(
    actual: Float64,
    expected: Float64,
    scale: Float64,
    mut worst: Worst,
    label: String,
) raises:
    var r = abs(actual - expected) / (scale * EPS)
    worst.length = max(worst.length, r)
    if r > LENGTH_TOLERANCE:
        raise Error(t"{label}: {actual} vs {expected}, {r} roundoffs")


def _mesh_and_lengths(
    mut lines: Lines,
) raises -> EdgeLengthGeometry:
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


def _mean_length(geom: EdgeLengthGeometry) -> Float64:
    var s = 0.0
    for e in geom.mesh().edges():
        s += geom.edge_lengths()[e]
    return s / Float64(geom.mesh().n_edges())


def _ints(w: List[String], start: Int) raises -> List[Int]:
    """Reads `N P...` from `w[start]` on."""
    var out = List[Int]()
    for k in range(atol(w[start])):
        out.append(atol(w[start + 1 + k]))
    return out^


def _vertices(ints: List[Int]) -> List[Vertex]:
    var out = List[Vertex]()
    for i in ints:
        out.append(Vertex(i))
    return out^


# ===----------------------------------------------------------------------=== #
# Replaying the queries
# ===----------------------------------------------------------------------=== #


def _check_input(net: FlipEdgeNetwork, mut lines: Lines, label: String) raises:
    var w = lines.next()
    assert_equal(w[0], "input", label)
    assert_equal(len(net.paths()), atol(w[1]), label)
    for p in range(atol(w[1])):
        var x = lines.next()
        assert_equal(net.paths()[p].is_closed, x[1] == "1", label)
        var hes = net.paths()[p].get_halfedge_list()
        assert_equal(len(hes), atol(x[2]), String(t"{label}: input size"))
        for k in range(len(hes)):
            assert_equal(
                hes[k].index(), atol(x[3 + k]), String(t"{label}: input")
            )


def _check_result(
    mut net: FlipEdgeNetwork,
    mut lines: Lines,
    scale: Float64,
    mut worst: Worst,
    label: String,
) raises:
    assert_equal(lines.next()[0], "result", label)
    var w = lines.next()
    assert_equal(w[0], "length", label)
    var expected_length = _bits(w[1])
    _check_length(
        net.length(),
        expected_length,
        max(scale, expected_length),
        worst,
        String(label, ": length"),
    )
    w = lines.next()
    _check_angle(
        net.min_angle(), _bits(w[1]), worst, String(label, ": min angle")
    )
    w = lines.next()
    _check_angle(
        net.min_angle_isotopy(), _bits(w[1]), worst, String(label, ": isotopy")
    )
    w = lines.next()
    assert_equal(w[0], "counts", label)
    assert_equal(net.n_flips(), atol(w[1]), String(t"{label}: flips"))
    assert_equal(net.n_shorten_iters(), atol(w[2]), String(t"{label}: iters"))
    assert_equal(
        net.tri.mesh().n_vertices(), atol(w[3]), String(t"{label}: nV")
    )
    w = lines.next()
    assert_equal(w[0], "paths", label)
    assert_equal(len(net.paths()), atol(w[1]), label)
    for p in range(atol(w[1])):
        var x = lines.next()
        assert_equal(net.paths()[p].is_closed, x[1] == "1", label)
        var hes = net.paths()[p].get_halfedge_list()
        assert_equal(len(hes), atol(x[2]), String(t"{label}: path size"))
        for k in range(len(hes)):
            var y = lines.next()
            var h = hes[k]
            var l = String(label, ": path ", p, " segment ", k)
            assert_equal(net.tri.mesh().vertex(h).index(), atol(y[1]), l)
            assert_equal(net.tri.mesh().tip_vertex(h).index(), atol(y[2]), l)
            _check_length(
                net.tri.edge_lengths()[net.tri.mesh().edge(h)],
                _bits(y[3]),
                scale,
                worst,
                l,
            )
    if lines.peek() != "polyline":
        return
    w = lines.next()
    assert_equal(net.get_path_polyline_was_perfect(), w[2] == "1", label)
    var polylines = net.get_path_polyline()
    assert_equal(len(polylines), atol(w[1]), label)
    for p in range(len(polylines)):
        var x = lines.next()
        var l = String(label, ": polyline ", p)
        assert_equal(len(polylines[p]), atol(x[1]), String(t"{l} size"))
        var k = 2
        for i in range(len(polylines[p])):
            _check_point(
                net.tri.input_mesh(),
                polylines[p][i],
                _point(x, k),
                worst,
                String(l, " point ", i),
            )


def _replay(
    mut input: EdgeLengthGeometry,
    w: List[String],
    mut lines: Lines,
    scale: Float64,
    mut worst: Worst,
    label: String,
) raises:
    var kind = w[1]
    match kind:
        case "dijkstra":
            var o = FlipEdgeNetwork.construct_from_dijkstra_path(
                input, Vertex(atol(w[2])), Vertex(atol(w[3]))
            )
            var net = o.take()
            _check_input(net, lines, label)
            net.iterative_shorten()
            _check_result(net, lines, scale, worst, label)
        case "piecewise":
            var o = FlipEdgeNetwork.construct_from_piecewise_dijkstra_path(
                input, _vertices(_ints(w, 4)), w[3] == "1", w[2] == "1"
            )
            if lines.peek() == "null":
                assert_false(Bool(o), label)
                _ = lines.next()
                return
            var net = o.take()
            _check_input(net, lines, label)
            net.iterative_shorten()
            _check_result(net, lines, scale, worst, label)
        case "edge_set":
            var pts = _ints(w, 2)
            var in_path = EdgeData[Bool](input.mesh(), False)
            for k in range(1, len(pts)):
                for h in shortest_edge_path(
                    input, Vertex(pts[0]), Vertex(pts[k])
                ):
                    in_path[input.mesh().edge(h)] = True
            var net = FlipEdgeNetwork.construct_from_edge_set(
                input, in_path, VertexData[Bool](input.mesh(), False)
            )
            _check_input(net, lines, label)
            net.iterative_shorten()
            _check_result(net, lines, scale, worst, label)
        case "limit":
            var o = FlipEdgeNetwork.construct_from_dijkstra_path(
                input, Vertex(atol(w[2])), Vertex(atol(w[3]))
            )
            var net = o.take()
            _check_input(net, lines, label)
            net.iterative_shorten(atol(w[4]), _bits(w[5]))
            _check_result(net, lines, scale, worst, label)
        case "delaunay" | "refine":
            var o = FlipEdgeNetwork.construct_from_dijkstra_path(
                input, Vertex(atol(w[2])), Vertex(atol(w[3]))
            )
            var net = o.take()
            _check_input(net, lines, label)
            net.iterative_shorten()
            if kind == "delaunay":
                net.make_delaunay()
            else:
                net.delaunay_refine(inf[.float64](), atol(w[4]))
            _check_result(net, lines, scale, worst, label)
            net.iterative_shorten()
            _check_result(net, lines, scale, worst, String(label, " again"))
        case "bezier":
            var o = FlipEdgeNetwork.construct_from_piecewise_dijkstra_path(
                input, _vertices(_ints(w, 3)), False, True
            )
            var net = o.take()
            _check_input(net, lines, label)
            net.bezier_subdivide(atol(w[2]))
            _check_result(net, lines, scale, worst, label)
        case "rewind":
            var o = FlipEdgeNetwork.construct_from_dijkstra_path(
                input, Vertex(atol(w[2])), Vertex(atol(w[3]))
            )
            var net = o.take()
            net.set_support_rewinding(True)
            _check_input(net, lines, label)
            net.iterative_shorten()
            net.rewind()
            var x = lines.next()
            assert_equal(x[0], "original", label)
            assert_equal(net.intrinsic_tri_is_original(), x[1] == "1", label)
            net.reinitialize_path(
                [
                    shortest_edge_path(
                        input, Vertex(atol(w[4])), Vertex(atol(w[5]))
                    )
                ]
            )
            net.iterative_shorten()
            _check_result(net, lines, scale, worst, label)
        case _:
            raise Error(t"unknown query {kind}")


def test_matches_geometry_central() raises:
    var lines = Lines(REFERENCE)
    var worst = Worst()
    var n_queries = 0
    while lines.i < len(lines.lines):
        var w = lines.next()
        assert_equal(w[0], "mesh")
        var name = w[1]
        var input = _mesh_and_lengths(lines)
        var scale = _mean_length(input)
        while True:
            w = lines.next()
            if w[0] == "end":
                break
            assert_equal(w[0], "query")
            var label = String(name, " ", " ".join(w[1:]))
            _replay(input, w, lines, scale, worst, label)
            assert_equal(lines.next()[0], "done", label)
            n_queries += 1
    print(
        "worst: angles",
        worst.angle,
        "lengths",
        worst.length,
        "points",
        worst.point,
        "roundoffs over",
        n_queries,
        "queries",
    )
    assert_equal(n_queries, 65)


# ===----------------------------------------------------------------------=== #
# geometry-central's GoogleTest cases (on bob_small and spot: its fox and
# cat head carry no license)
# ===----------------------------------------------------------------------=== #


def test_construct_and_shorten() raises:
    for name in ["bob_small", "spot"]:
        var geom = read_manifold_surface_mesh(
            String("tests/meshes/", name, ".ply")
        )
        var n = geom.mesh().n_vertices()
        # ConstructFromDijkstra, ShortenedPathIsStraight,
        # ShorteningDoesNotIncreaseLength
        var o = FlipEdgeNetwork.construct_from_dijkstra_path(
            geom, Vertex(0), Vertex(n // 2)
        )
        assert_true(Bool(o))
        var net = o.take()
        assert_equal(len(net.paths()), 1)
        assert_true(net.paths()[0].size() > 0)
        var before = net.length()
        net.iterative_shorten()
        assert_true(net.min_angle() >= PI - net.eps_angle())
        assert_true(net.length() <= before + 1e-6)
        net.validate()
        # ConstructFromPiecewiseDijkstra, ConstructClosedLoop
        var waypoints: List[Vertex] = [
            Vertex(0),
            Vertex(n // 3),
            Vertex(2 * n // 3),
        ]
        var open = FlipEdgeNetwork.construct_from_piecewise_dijkstra_path(
            geom, waypoints, False
        )
        guard case .some(ref open_net) = open else:
            raise Error("no path through the waypoints")
        assert_true(open_net.paths()[0].size() > 0)
        var closed = FlipEdgeNetwork.construct_from_piecewise_dijkstra_path(
            geom, waypoints, True
        )
        guard case .some(ref closed_net) = closed else:
            raise Error("no loop through the waypoints")
        assert_equal(len(closed_net.paths()), 1)
        assert_true(closed_net.paths()[0].is_closed)


def _overlap_mesh() raises -> VertexPositionGeometry:
    return make_manifold_surface_mesh_and_geometry(
        [[0, 1, 6], [1, 3, 4], [2, 1, 4], [2, 4, 5], [1, 2, 6]],
        [
            Vector3(0, 0, 0),
            Vector3(0, 3, 0),
            Vector3(0, 3, 1),
            Vector3(0, 5, 0),
            Vector3(0, 5, 5),
            Vector3(0, 3, 2),
            Vector3(0, 5, 0),
        ],
    )


def test_piecewise_dijkstra_overlap_removal() raises:
    # PiecewiseDijkstraSingleDetour, ...MultipleOverlapAtStart, ...AtEnd
    var geom = _overlap_mesh()
    var cases: List[List[Int]] = [[0, 2, 3], [1, 5, 3], [0, 2, 5, 1]]
    var sizes: List[Int] = [2, 1, 1]
    for k in range(3):
        var o = FlipEdgeNetwork.construct_from_piecewise_dijkstra_path(
            geom, _vertices(cases[k]), False
        )
        var net = o.take()
        assert_equal(len(net.paths()), 1)
        assert_equal(len(net.paths()[0].get_halfedge_list()), sizes[k])


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _flat_grid(n: Int) raises -> VertexPositionGeometry:
    """An `n` by `n` grid of the square `[0, 2]^2` in the plane, jittered
    inside (so no midpoint lands near a vertex)."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(n):
            var x = 2.0 * Float64(i) / Float64(n - 1)
            var y = 2.0 * Float64(j) / Float64(n - 1)
            if 0 < i < n - 1:
                x += (
                    0.6
                    * sin(7.1 * Float64(i) + 3.3 * Float64(j))
                    / Float64(n - 1)
                )
            if 0 < j < n - 1:
                y += (
                    0.6
                    * cos(5.3 * Float64(i) + 2.9 * Float64(j))
                    / Float64(n - 1)
                )
            ps.append(Vector3(x, y, 0.0))
    for i in range(n - 1):
        for j in range(n - 1):
            var a = i * n + j
            faces.append([a, a + n, a + n + 1])
            faces.append([a, a + n + 1, a + 1])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def _position(
    net: FlipEdgeNetwork, v: Vertex, geom: VertexPositionGeometry
) -> Vector3:
    return net.tri.vertex_locations()[v].interpolate(
        net.tri.input_mesh(), geom.vertex_positions()
    )


def _segment_distance(p: Vector3, a: Vector3, b: Vector3) -> Float64:
    var d = b - a
    var t = max(0.0, min(1.0, (p - a).dot(d) / d.dot(d)))
    return (p - (a + t * d)).norm()


def test_flat_paths_are_straight() raises:
    # in the plane (a convex domain) the geodesic is the segment: its length
    # the distance, its polyline on the segment
    var geom = _flat_grid(9)
    var n = geom.mesh().n_vertices()
    for pair in [(0, n - 1), (3, n - 5), (9 * 2 + 1, 9 * 7 + 6)]:
        var a = Vertex(pair[0])
        var b = Vertex(pair[1])
        var o = FlipEdgeNetwork.construct_from_dijkstra_path(geom, a, b)
        var net = o.take()
        net.iterative_shorten()
        var pa = geom.vertex_positions()[a]
        var pb = geom.vertex_positions()[b]
        assert_almost_equal(net.length(), (pb - pa).norm(), atol=1e-13, rtol=0)
        assert_equal(len(net.paths()[0].get_halfedge_list()), 1)
        var line = net.path_to_3d(
            net.get_path_polyline(), geom.vertex_positions()
        )
        assert_true(len(line[0]) > 2)
        for q in line[0]:
            assert_true(_segment_distance(q, pa, pb) < 1e-14)


def _he(mesh: ManifoldSurfaceMesh, a: Int, b: Int) raises -> Halfedge:
    for h in mesh.halfedges():
        if mesh.vertex(h).index() == a and mesh.tip_vertex(h).index() == b:
            return h
    raise Error("no halfedge")


def _bipyramid() raises -> VertexPositionGeometry:
    """A hexagonal bipyramid whose apexes have angle sums near 4.5."""
    var ps = List[Vector3]()
    for i in range(6):
        ps.append(
            Vector3(cos(Float64(i) * PI / 3), sin(Float64(i) * PI / 3), 0.0)
        )
    ps.append(Vector3(0, 0, 0.93))
    ps.append(Vector3(0, 0, -0.93))
    var faces = List[List[Int]]()
    for i in range(6):
        faces.append([i, (i + 1) % 6, 6])
        faces.append([(i + 1) % 6, i, 7])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def test_blocked_bend_straightens_on_its_clear_side() raises:
    # a path 0 -> apex -> 2 bends by 86 degrees around vertex 1's side,
    # where another path ends at the apex; its other side (172 degrees) is
    # clear. geometry-central never straightens it (length 4.0968); the port
    # goes around the clear side (4.0899).
    var geom = _bipyramid()
    ref m = geom.mesh()
    var net = FlipEdgeNetwork(
        geom, [[_he(m, 0, 6), _he(m, 6, 2)], [_he(m, 1, 6)]]
    )
    assert_almost_equal(net.min_angle(), 1.499412, atol=1e-6, rtol=0)
    net.iterative_shorten()
    net.validate()
    assert_almost_equal(net.length(), 4.089884, atol=1e-6, rtol=0)
    assert_equal(net.min_angle(), inf[.float64]())
    var a = net.paths()[0].get_halfedge_list()
    assert_equal(len(a), 1)
    assert_equal(net.tri.mesh().vertex(a[0]).index(), 0)
    assert_equal(net.tri.mesh().tip_vertex(a[0]).index(), 2)
    var b = net.paths()[1].get_halfedge_list()
    assert_equal(net.tri.mesh().vertex(b[0]).index(), 1)
    assert_equal(net.tri.mesh().tip_vertex(b[0]).index(), 6)


def test_closed_loops() raises:
    # a loop around the equator of the bipyramid shrinks onto one apex's
    # side; its first bend is queued (geometry-central skips it)
    var geom = _bipyramid()
    ref m = geom.mesh()
    var loop = List[Halfedge]()
    for i in range(6):
        loop.append(_he(m, i, (i + 1) % 6))
    var net = FlipEdgeNetwork(geom, [loop^])
    assert_true(net.paths()[0].is_closed)
    var before = net.length()
    net.iterative_shorten()
    net.validate()
    assert_true(net.length() < before)
    assert_true(net.paths()[0].is_closed)
    # loops on bob are straightened
    var bob = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var n = bob.mesh().n_vertices()
    var o = FlipEdgeNetwork.construct_from_piecewise_dijkstra_path(
        bob, [Vertex(0), Vertex(n // 3), Vertex(2 * n // 3)], True
    )
    var net2 = o.take()
    net2.iterative_shorten()
    assert_true(net2.min_angle() >= PI - net2.eps_angle())


def test_make_delaunay_lets_shortening_continue() raises:
    # geometry-central leaves the path edges marked after makeDelaunay(), so
    # a path shortened afterward stops at 0.963 with a bend of 164 degrees
    var geom = read_manifold_surface_mesh("tests/meshes/spot.ply")
    var n = geom.mesh().n_vertices()
    var o = FlipEdgeNetwork.construct_from_dijkstra_path(
        geom, Vertex(0), Vertex(n // 2)
    )
    var net = o.take()
    net.make_delaunay()
    net.iterative_shorten()
    assert_true(net.min_angle() >= PI - net.eps_angle())
    assert_almost_equal(net.length(), 0.955005597449, atol=1e-11, rtol=0)


def test_refinement_keeps_the_path() raises:
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var n = geom.mesh().n_vertices()
    var o = FlipEdgeNetwork.construct_from_dijkstra_path(
        geom, Vertex(5), Vertex(n // 2)
    )
    var net = o.take()
    net.iterative_shorten()
    var length = net.length()
    var before = net.path_to_3d(
        net.get_path_polyline(), geom.vertex_positions()
    )
    net.delaunay_refine()
    net.validate()
    assert_true(net.tri.mesh().n_vertices() > n)
    assert_almost_equal(net.length(), length, atol=1e-13, rtol=0)
    assert_true(net.min_angle() >= PI - net.eps_angle())
    assert_true(net.tri.min_angle_degrees() > 25 - 1e-9)
    # the refined path is the same curve: each of its points on the old
    # polyline
    var after = net.path_to_3d(net.get_path_polyline(), geom.vertex_positions())
    for q in after[0]:
        var d = inf[.float64]()
        for k in range(len(before[0]) - 1):
            d = min(d, _segment_distance(q, before[0][k], before[0][k + 1]))
        assert_true(d < 1e-12, String(t"off the path by {d}"))


def test_rewind() raises:
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var n = geom.mesh().n_vertices()
    var o = FlipEdgeNetwork.construct_from_dijkstra_path(
        geom, Vertex(0), Vertex(n // 2)
    )
    var net = o.take()
    net.set_support_rewinding(True)
    net.iterative_shorten()
    assert_false(net.intrinsic_tri_is_original())
    var shortened = net.length()
    net.rewind()
    assert_true(net.intrinsic_tri_is_original())
    assert_equal(len(net.paths()), 0)
    # the same path again gives the same result
    net.reinitialize_path([shortest_edge_path(geom, Vertex(0), Vertex(n // 2))])
    net.iterative_shorten()
    assert_equal(net.length(), shortened)


def test_required_quantities_follow_shortening() raises:
    # shortening and rewinding recompute a quantity required on the
    # triangulation once, at the end: it is current afterwards
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var n = geom.mesh().n_vertices()
    var o = FlipEdgeNetwork.construct_from_dijkstra_path(
        geom, Vertex(0), Vertex(n // 2)
    )
    var net = o.take()
    net.set_support_rewinding(True)
    net.tri.require[Quantity.FACE_AREAS]()
    for step in range(2):
        if step == 0:
            net.iterative_shorten()
            assert_true(net.n_flips() > 0)
        else:
            net.rewind()
        var expected = compute_face_areas(
            net.tri.mesh(), net.tri.edge_lengths()
        )
        for f in net.tri.mesh().faces():
            assert_equal(net.tri.face_areas()[f], expected[f])


def _bezier(points: List[Vector3], t: Float64) -> Vector3:
    var p = points.copy()
    while len(p) > 1:
        var q = List[Vector3]()
        for k in range(len(p) - 1):
            q.append((1 - t) * p[k] + t * p[k + 1])
        p = q^
    return p[0]


def test_bezier_in_the_plane() raises:
    # in the plane, geodesic de Casteljau subdivision is de Casteljau's: the
    # marked vertices are the control polygons of the halves, every third
    # one on the cubic Bezier curve at k / 2^rounds
    var geom = _flat_grid(13)
    var ids: List[Int] = [13 * 1 + 2, 13 * 10 + 1, 13 * 11 + 10, 13 * 3 + 11]
    var controls = List[Vector3]()
    for i in ids:
        controls.append(geom.vertex_positions()[Vertex(i)])
    for rounds in range(1, 4):
        var o = FlipEdgeNetwork.construct_from_piecewise_dijkstra_path(
            geom, _vertices(ids), False, True
        )
        var net = o.take()
        net.bezier_subdivide(rounds)
        net.validate()
        var marked = List[Vector3]()
        var hes = net.paths()[0].get_halfedge_list()
        marked.append(_position(net, net.tri.mesh().vertex(hes[0]), geom))
        for h in hes:
            var v = net.tri.mesh().tip_vertex(h)
            if net.is_marked_vertex()[v]:
                marked.append(_position(net, v, geom))
        var pieces = 1 << rounds
        assert_equal(len(marked), 3 * pieces + 1)
        for k in range(pieces + 1):
            var expected = _bezier(controls, Float64(k) / Float64(pieces))
            assert_true(
                (marked[3 * k] - expected).norm() < 1e-12,
                String(
                    t"round {rounds} point {k}: {marked[3 * k]} vs {expected}"
                ),
            )


def test_edge_set_network() raises:
    # three paths from a center vertex, meeting there: each straightens to
    # its own segment, the center staying put
    var geom = _flat_grid(9)
    var center = Vertex(9 * 4 + 4)
    var ends: List[Vertex] = [Vertex(0), Vertex(8), Vertex(9 * 8 + 3)]
    var in_path = EdgeData[Bool](geom.mesh(), False)
    for e in ends:
        for h in shortest_edge_path(geom, center, e):
            in_path[geom.mesh().edge(h)] = True
    var net = FlipEdgeNetwork.construct_from_edge_set(
        geom, in_path, VertexData[Bool](geom.mesh(), False)
    )
    assert_equal(len(net.paths()), 3)
    net.iterative_shorten()
    net.validate()
    var total = 0.0
    var pc = geom.vertex_positions()[center]
    for e in ends:
        total += (geom.vertex_positions()[e] - pc).norm()
    assert_almost_equal(net.length(), total, atol=1e-13, rtol=0)
    assert_true(net.is_marked_vertex()[center])


def test_errors() raises:
    var geom = _overlap_mesh()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .state):
        _ = FlipEdgeNetwork(geom, [List[Halfedge]()])
    # a closed piecewise path whose pieces cancel out: no network
    # (geometry-central builds an empty path and crashes)
    var o = FlipEdgeNetwork.construct_from_piecewise_dijkstra_path(
        geom, [Vertex(0), Vertex(1)], True
    )
    assert_false(Bool(o))
    var same = FlipEdgeNetwork.construct_from_dijkstra_path(
        geom, Vertex(0), Vertex(0)
    )
    assert_false(Bool(same))
    var bob = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var p = FlipEdgeNetwork.construct_from_dijkstra_path(
        bob, Vertex(0), Vertex(9)
    )
    var net = p.take()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .state):
        net.rewind()  # rewinding was not enabled


def test_rejects_halfedges_off_the_mesh() raises:
    """A path halfedge out of range raises, and so do marked vertices of
    another mesh."""
    var geom = _flat_grid(7)
    var he = geom.mesh().halfedge(Vertex(24))
    for bad in [Halfedge(-1), Halfedge(1_000_000)]:
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = FlipEdgeNetwork(geom, [[bad]])
        var net = FlipEdgeNetwork(geom, [[he]])
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            net.add_path([bad])
        net.set_support_rewinding(True)
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            net.reinitialize_path([[bad]])
    var other = _flat_grid(5)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = FlipEdgeNetwork(geom, [[he]], VertexData[Bool](other.mesh(), False))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
