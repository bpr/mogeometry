# ===----------------------------------------------------------------------=== #
# mogeometry: tests of the signpost intrinsic triangulation against
# geometry-central (tests/data/signpost_intrinsic_triangulation/) and exact
# answers.
# ===----------------------------------------------------------------------=== #

from std.math import cos, sin, sqrt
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
    CSIntersectionType,
    Edge,
    EdgeData,
    EdgeLengthGeometry,
    Face,
    Halfedge,
    ManifoldSurfaceMesh,
    Quantity,
    SignpostIntrinsicTriangulation,
    SurfacePoint,
    SurfacePointType,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    compute_edge_cotan_weights,
    compute_face_areas,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/signpost_intrinsic_triangulation/reference.txt"
comptime EPS = 2.220446049250313e-16
comptime PI = 3.141592653589793

# Tolerances, in roundoffs (eps times the scale named); the observed worst
# cases are printed by test_matches_geometry_central. Most queries agree
# within a few roundoffs; refinement compounds rounding over a hundred
# dependent insertions and flips. (The driver lays faces out by the law of
# cosines, as the port does: geometry-central's sqrt(l^2 - h^2) put bob's
# face 5, of 90.1 degrees, 393 roundoffs off in angle and 1953 in length.)
comptime ANGLE_TOLERANCE = 64
"""Signposts and minimum angles, of 2 pi (observed 11)."""
comptime LENGTH_TOLERANCE = 2048
"""Edge lengths, of the mesh's mean edge length (observed 576)."""
comptime POINT_TOLERANCE = 16384
"""Barycentric coordinates of vertex locations, traces, and equivalent
points, of 1 (observed 8147, the cap's refinement)."""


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
    assert_equal(
        actual.type,
        expected.type,
        String(t"{label}: {actual_in} vs {expected_in}"),
    )
    var d = 0.0
    match expected.type:
        case .VERTEX:
            assert_equal(actual.vertex.index(), expected.vertex.index(), label)
        case .EDGE:
            assert_equal(
                actual.edge.index(),
                expected.edge.index(),
                String(t"{label}: {actual_in} vs {expected_in}"),
            )
            d = abs(actual.t_edge - expected.t_edge)
        case _:
            assert_equal(
                actual.face.index(),
                expected.face.index(),
                String(t"{label}: {actual_in} vs {expected_in}"),
            )
            for c in range(3):
                d = max(d, abs(actual.face_coords[c] - expected.face_coords[c]))
    var r = d / EPS
    worst.point = max(worst.point, r)
    if r > POINT_TOLERANCE:
        raise Error(
            t"{label}: point off by {r} roundoffs: {actual} vs {expected}"
        )


def _check_path(
    mesh: ManifoldSurfaceMesh,
    actual: List[SurfacePoint],
    mut lines: Lines,
    mut worst: Worst,
    label: String,
) raises:
    var w = lines.next()
    assert_equal(w[0], "path", label)
    var n = atol(w[1])
    assert_equal(len(actual), n, String(t"{label}: path length"))
    var k = 2
    for i in range(n):
        _check_point(
            mesh, actual[i], _point(w, k), worst, String(label, " point ", i)
        )


def _check_state(
    tri: SignpostIntrinsicTriangulation,
    mut lines: Lines,
    scale: Float64,
    mut worst: Worst,
    label: String,
) raises:
    ref mesh = tri.mesh()
    var w = lines.next()
    assert_equal(w[0], "state", label)
    assert_equal(mesh.n_vertices(), atol(w[1]), String(t"{label}: vertices"))
    assert_equal(mesh.n_edges(), atol(w[2]), String(t"{label}: edges"))
    assert_equal(mesh.n_faces(), atol(w[3]), String(t"{label}: faces"))
    var n_halfedges = atol(w[4])
    ref lengths = tri.edge_lengths()
    for _ in range(mesh.n_vertices()):
        var x = lines.next()
        var v = mesh.vertex(atol(x[1]))
        assert_false(mesh.is_dead(v), label)
        var k = 2
        _check_point(
            tri.input_mesh(),
            tri.vertex_locations()[v],
            _point(x, k),
            worst,
            String(label, " vertex ", v.index()),
        )
    for _ in range(mesh.n_edges()):
        var x = lines.next()
        var e = mesh.edge(atol(x[1]))
        var el = String(label, " edge ", e.index())
        assert_false(mesh.is_dead(e), el)
        var h = mesh.halfedge(e)
        assert_equal(mesh.vertex(h).index(), atol(x[2]), el)
        assert_equal(mesh.tip_vertex(h).index(), atol(x[3]), el)
        var r = abs(lengths[e] - _bits(x[4])) / (EPS * scale)
        worst.length = max(worst.length, r)
        if r > LENGTH_TOLERANCE:
            raise Error(t"{el}: length off by {r} roundoffs")
        assert_equal(tri.check_edge_original(e), atol(x[5]) == 1, el)
    for _ in range(mesh.n_faces()):
        var x = lines.next()
        var f = mesh.face(atol(x[1]))
        var fl = String(label, " face ", f.index())
        assert_false(mesh.is_dead(f), fl)
        var h = mesh.halfedge(f)
        assert_equal(mesh.vertex(h).index(), atol(x[2]), fl)
        assert_equal(mesh.vertex(mesh.next(h)).index(), atol(x[3]), fl)
        assert_equal(
            mesh.vertex(mesh.next(mesh.next(h))).index(), atol(x[4]), fl
        )
    for _ in range(n_halfedges):
        var x = lines.next()
        var h = mesh.halfedge(atol(x[1]))
        var d = abs(tri.signpost_angles()[h] - _bits(x[2]))
        # an interior vertex's angles wrap around at its angle sum
        if not mesh.is_boundary(mesh.vertex(h)):
            d = min(d, abs(d - tri.vertex_angle_sums()[mesh.vertex(h)]))
        var r = d / (EPS * 2 * PI)
        worst.angle = max(worst.angle, r)
        if r > ANGLE_TOLERANCE:
            raise Error(t"{label} halfedge {h.index()}: signpost off by {r}")


def _check_summary(
    tri: SignpostIntrinsicTriangulation,
    mut lines: Lines,
    mut worst: Worst,
    label: String,
) raises:
    var w = lines.next()
    assert_equal(w[0], "min_angle", label)
    var r = abs(tri.min_angle_degrees() - _bits(w[1])) / (EPS * 360)
    worst.angle = max(worst.angle, r)
    assert_true(r <= ANGLE_TOLERANCE, String(t"{label}: min angle"))
    w = lines.next()
    assert_equal(
        tri.is_delaunay(), atol(w[1]) == 1, String(t"{label}: delaunay")
    )


def _check_intrinsic_traces(
    mut tri: SignpostIntrinsicTriangulation,
    mut lines: Lines,
    mut worst: Worst,
    label: String,
) raises:
    var w = lines.next()
    assert_equal(w[0], "intrinsic_traces", label)
    var edges = List[Edge]()
    for e in tri.mesh().edges():
        edges.append(e)
    assert_equal(len(edges), atol(w[1]), label)
    for e in edges:
        var path = tri.trace_intrinsic_halfedge_along_input(
            tri.mesh().halfedge(e)
        )
        _check_path(
            tri.input_mesh(),
            path,
            lines,
            worst,
            String(label, " trace of edge ", e.index()),
        )


def _check_subdivision(
    mut tri: SignpostIntrinsicTriangulation,
    mut lines: Lines,
    mut worst: Worst,
    label: String,
) raises:
    ref cs = tri.common_subdivision()
    var w = lines.next()
    if w[0] == "counts":
        var c = cs.element_counts()
        assert_equal(c[0], atol(w[1]), String(t"{label}: subdivision vertices"))
        assert_equal(c[1], atol(w[2]), String(t"{label}: subdivision edges"))
        assert_equal(c[2], atol(w[3]), String(t"{label}: subdivision faces"))
        return
    assert_equal(w[0], "cs", label)
    var n = atol(w[1])
    assert_equal(len(cs.points), n, String(t"{label}: subdivision points"))
    for i in range(n):
        var x = lines.next()
        var pl = String(label, " subdivision point ", i)
        ref p = cs.points[i]
        assert_equal(
            p.intersection_type, CSIntersectionType(UInt8(atol(x[1]))), pl
        )
        var k = 2
        _check_point(cs.mesh_a, p.pos_a, _point(x, k), worst, pl)
        _check_point(cs.mesh_b, p.pos_b, _point(x, k), worst, pl)
        assert_equal(p.orientation, atol(x[k]) == 1, pl)
    while lines.peek() == "a" or lines.peek() == "b":
        var x = lines.next()
        var ids = List[Int]()
        for j in range(atol(x[2])):
            ids.append(atol(x[3 + j]))
        if x[0] == "a":
            assert_equal(
                cs.points_along_a[cs.mesh_a.edge(atol(x[1]))],
                ids,
                String(t"{label}: points along input edge {x[1]}"),
            )
        else:
            assert_equal(
                cs.points_along_b[cs.mesh_b.edge(atol(x[1]))],
                ids,
                String(t"{label}: points along edge {x[1]}"),
            )
    w = lines.next()
    assert_equal(w[0], "counts", label)
    var c = cs.element_counts()
    assert_equal(c[0], atol(w[1]), label)
    assert_equal(c[1], atol(w[2]), label)
    assert_equal(c[2], atol(w[3]), label)
    if lines.peek() != "csmesh":
        return
    w = lines.next()
    cs.construct_mesh()
    ref m = cs.mesh()
    assert_equal(
        m.n_vertices(), atol(w[1]), String(t"{label}: subdivision mesh")
    )
    assert_equal(m.n_faces(), atol(w[2]), String(t"{label}: subdivision mesh"))
    for v in m.vertices():
        var x = lines.next()
        assert_equal(v.index(), atol(x[1]), label)
        assert_equal(cs.source_points[v.index()], atol(x[2]), label)
    for f in m.faces():
        var x = lines.next()
        var h = m.halfedge(f)
        var fl = String(label, " subdivision face ", f.index())
        assert_equal(m.vertex(h).index(), atol(x[1]), fl)
        assert_equal(m.vertex(m.next(h)).index(), atol(x[2]), fl)
        assert_equal(m.vertex(m.next(m.next(h))).index(), atol(x[3]), fl)
        assert_equal(cs.source_face_a[f.index()].index(), atol(x[4]), fl)
        assert_equal(cs.source_face_b[f.index()].index(), atol(x[5]), fl)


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


# ===----------------------------------------------------------------------=== #
# Replaying the queries
# ===----------------------------------------------------------------------=== #


def _query_delaunay(
    mut input: EdgeLengthGeometry,
    mut lines: Lines,
    scale: Float64,
    mut worst: Worst,
    label: String,
) raises:
    var tri = SignpostIntrinsicTriangulation(input)
    _ = tri.flip_to_delaunay()
    _check_state(tri, lines, scale, worst, label)
    _check_summary(tri, lines, worst, label)
    _check_intrinsic_traces(tri, lines, worst, label)
    var w = lines.next()
    assert_equal(w[0], "input_traces", label)
    var n = atol(w[1])
    for i in range(n):
        var path = tri.trace_input_halfedge_along_intrinsic(
            input.mesh().halfedge(input.mesh().edge(i))
        )
        _check_path(
            tri.mesh(), path, lines, worst, String(label, " input edge ", i)
        )
    w = lines.next()
    assert_equal(w[0], "equivalent", label)
    n = atol(w[1])
    for i in range(n):
        var x = lines.next()
        var k = 1
        var p = _point(x, k)
        var q = _point(x, k)
        var r = _point(x, k)
        var pl = String(label, " equivalent point ", i)
        var on_intrinsic = tri.equivalent_point_on_intrinsic(p)
        _check_point(tri.mesh(), on_intrinsic, q, worst, pl)
        var back = tri.equivalent_point_on_input(q)
        _check_point(tri.input_mesh(), back, r, worst, pl)
    _check_subdivision(tri, lines, worst, label)


def _query_insert(
    mut input: EdgeLengthGeometry,
    mut lines: Lines,
    scale: Float64,
    mut worst: Worst,
    label: String,
) raises:
    var tri = SignpostIntrinsicTriangulation(input)
    while lines.peek() == "op":
        var w = lines.next()
        var ol = String(label, " op ", w[1])
        match w[1]:
            case "barycenter":
                var v = tri.insert_barycenter(tri.mesh().face(atol(w[2])))
                assert_equal(v.index(), atol(w[3]), ol)
            case "face":
                var b = Vector3(_bits(w[3]), _bits(w[4]), _bits(w[5]))
                var v = tri.insert_vertex(
                    SurfacePoint(tri.mesh().face(atol(w[2])), b)
                )
                assert_equal(v.index(), atol(w[6]), ol)
            case "split":
                var e = tri.mesh().edge(atol(w[2]))
                var h = tri.split_edge(tri.mesh().halfedge(e), _bits(w[3]))
                assert_equal(h.index(), atol(w[4]), ol)
            case "circumcenter":
                var v = tri.insert_circumcenter(tri.mesh().face(atol(w[2])))
                assert_equal(v.index(), atol(w[3]), ol)
            case "edge":
                var v = tri.insert_vertex(
                    SurfacePoint(tri.mesh().edge(atol(w[2])), _bits(w[3]))
                )
                assert_equal(v.index(), atol(w[4]), ol)
            case "delaunay":
                _ = tri.flip_to_delaunay()
            case "remove":
                var f = tri.remove_inserted_vertex(
                    tri.mesh().vertex(atol(w[2]))
                )
                var expected = atol(w[3])
                if expected < 0:
                    assert_true(f == Face(), ol)
                else:
                    assert_equal(f.index(), expected, ol)
            case _:
                raise Error(t"unknown op {w[1]}")
    _check_state(tri, lines, scale, worst, label)
    _check_summary(tri, lines, worst, label)
    _check_intrinsic_traces(tri, lines, worst, label)
    _check_subdivision(tri, lines, worst, label)


def _query_refine(
    mut input: EdgeLengthGeometry,
    mut lines: Lines,
    scale: Float64,
    mut worst: Worst,
    label: String,
) raises:
    var w = lines.next()
    assert_equal(w[0], "params", label)
    var angle = _bits(w[1])
    var radius = _bits(w[2])
    var max_insertions = atol(w[3])
    var tri = SignpostIntrinsicTriangulation(input)
    if lines.peek() == "marked_input":
        w = lines.next()
        var marked = EdgeData[Bool](tri.mesh(), False)
        for k in range(1, len(w)):
            marked[tri.mesh().edge(atol(w[k]))] = True
        tri.set_marked_edges(marked)
    _ = tri.delaunay_refine(angle, radius, max_insertions)
    _check_state(tri, lines, scale, worst, label)
    _check_summary(tri, lines, worst, label)
    w = lines.next()
    assert_equal(w[0], "parents", label)
    var k = 1
    for f in tri.mesh().faces():
        var p = tri.get_parent_face(f)
        var expected = atol(w[k])
        k += 1
        if expected < 0:
            assert_true(p == Face(), String(t"{label} parent of {f.index()}"))
        else:
            assert_equal(
                p.index(), expected, String(t"{label} parent of {f.index()}")
            )
    if lines.peek() == "marked":
        w = lines.next()
        var marked = tri.marked_edges()
        var got = List[Int]()
        for e in tri.mesh().edges():
            if marked[e]:
                got.append(e.index())
        var expected = List[Int]()
        for k2 in range(1, len(w)):
            expected.append(atol(w[k2]))
        assert_equal(got, expected, String(t"{label}: marked edges"))


# ===----------------------------------------------------------------------=== #
# Helpers for the exact-answer tests
# ===----------------------------------------------------------------------=== #


def _jittered_grid(n: Int, z_wave: Float64) raises -> VertexPositionGeometry:
    """An `n` by `n` grid of the unit square, jittered inside, lifted by
    `z_wave * sin(3x) cos(2y)` (flat if 0)."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(n):
            var x = Float64(i) / Float64(n - 1)
            var y = Float64(j) / Float64(n - 1)
            if 0 < i < n - 1:
                x += (
                    0.3
                    * sin(7.1 * Float64(i) + 3.3 * Float64(j))
                    / Float64(n - 1)
                )
            if 0 < j < n - 1:
                y += (
                    0.3
                    * cos(5.3 * Float64(i) + 2.9 * Float64(j))
                    / Float64(n - 1)
                )
            ps.append(Vector3(x, y, z_wave * sin(3 * x) * cos(2 * y)))
    for i in range(n - 1):
        for j in range(n - 1):
            var a = i * n + j
            faces.append([a, a + n, a + n + 1])
            faces.append([a, a + n + 1, a + 1])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def _positions_on(
    mut tri: SignpostIntrinsicTriangulation, geom: VertexPositionGeometry
) raises -> VertexData[Vector3]:
    return tri.sample_from_input(geom.vertex_positions())


# ===----------------------------------------------------------------------=== #
# Tests
# ===----------------------------------------------------------------------=== #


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
            var label = String(name, " ", w[1])
            match w[1]:
                case "init":
                    var tri = SignpostIntrinsicTriangulation(input)
                    _check_state(tri, lines, scale, worst, label)
                case "delaunay":
                    _query_delaunay(input, lines, scale, worst, label)
                case "insert":
                    _query_insert(input, lines, scale, worst, label)
                case _:
                    _query_refine(input, lines, scale, worst, label)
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
    assert_equal(n_queries, 27)


def _segment_distance(p: Vector3, a: Vector3, b: Vector3) -> Float64:
    var ab = b - a
    var t = (p - a).dot(ab) / ab.norm2()
    t = min(1.0, max(0.0, t))
    return (p - (a + ab * t)).norm()


def test_flat_mesh_stays_flat() raises:
    # On a flat mesh every intrinsic edge is a straight segment: its length
    # is the distance between its ends' positions, and its trace runs along
    # that segment, through refinement, marked edges, and the boundary
    var geom = _jittered_grid(9, 0.0)
    var tri = SignpostIntrinsicTriangulation(geom)
    var marked = EdgeData[Bool](tri.mesh(), False)
    for k in range(8):
        marked[
            tri.mesh().connecting_edge(
                Vertex(k * 9 + k), Vertex((k + 1) * 9 + k + 1)
            )
        ] = True
    tri.set_marked_edges(marked)
    var n = tri.delaunay_refine(30.0, 0.08)
    assert_true(n > 50)
    assert_true(tri.is_delaunay())
    # (small angles stay beside the corners where the diagonal meets the
    # boundary: faces at a vertex between fixed edges less than 60 degrees
    # apart are not refined)
    var pos = tri.sample_from_input(geom.vertex_positions())
    ref mesh = tri.mesh()
    var worst = 0.0
    var edges = List[Edge]()
    for e in mesh.edges():
        edges.append(e)
    for e in edges:
        var h = tri.mesh().halfedge(e)
        var a = pos[tri.mesh().vertex(h)]
        var b = pos[tri.mesh().tip_vertex(h)]
        worst = max(worst, abs((b - a).norm() - tri.edge_lengths()[e]))
        var path = tri.trace_intrinsic_halfedge_along_input(h)
        for p in path:
            worst = max(
                worst,
                _segment_distance(
                    p.interpolate(geom.mesh(), geom.vertex_positions()), a, b
                ),
            )
    assert_true(worst < 1e-13, String(t"flat mesh off by {worst}"))


def test_vertices_on_input_edges_lie_on_them() raises:
    # A vertex inserted on an edge along an input edge is located on that
    # input edge exactly (geometry-central traces to it, landing in either
    # face, up to 1e-9 off)
    var geom = _jittered_grid(6, 0.3)
    var tri = SignpostIntrinsicTriangulation(geom)
    var e = tri.mesh().connecting_edge(Vertex(14), Vertex(21))
    var h = tri.mesh().halfedge(e)
    var tail = tri.mesh().vertex(h).index()
    var front = tri.split_edge(h, 0.3)
    var v = tri.mesh().vertex(front)
    var p = tri.vertex_locations()[v]
    assert_equal(p.type, SurfacePointType.EDGE)
    assert_equal(p.edge.index(), e.index())
    var input_h = geom.mesh().halfedge(geom.mesh().edge(e.index()))
    var t = (
        p.t_edge if geom.mesh().vertex(input_h).index()
        == tail else 1 - p.t_edge
    )
    assert_almost_equal(t, 0.3, atol=1e-16, rtol=0)
    # split a half again: still on the input edge
    var w = tri.mesh().vertex(tri.split_edge(front, 0.5))
    var q = tri.vertex_locations()[w]
    assert_equal(q.type, SurfacePointType.EDGE)
    assert_equal(q.edge.index(), e.index())
    # the signposts at the new vertex: along the input edge at 0 and pi
    var on_edge = 0
    for oh in tri.mesh().outgoing_halfedges(w):
        var a = tri.signpost_angles()[oh]
        if abs(a) < 1e-15 or abs(a - PI) < 1e-14:
            on_edge += 1
    assert_equal(on_edge, 2)
    # traced, a half ends at its tip
    ref pos = geom.vertex_positions()
    var outs = List[Halfedge]()
    for oh in tri.mesh().outgoing_halfedges(w):
        outs.append(oh)
    for oh in outs:
        var path = tri.trace_intrinsic_halfedge_along_input(oh, trim_end=False)
        var end = path[len(path) - 1].interpolate(geom.mesh(), pos)
        var tip = tri.vertex_locations()[tri.mesh().tip_vertex(oh)].interpolate(
            geom.mesh(), pos
        )
        assert_true((end - tip).norm() < 1e-12)
    # the input edge comes back as the chain of vertices along it
    for ih in [input_h, geom.mesh().twin(input_h)]:
        var chain = tri.trace_input_halfedge_along_intrinsic(ih)
        assert_equal(len(chain), 4)
        for k in range(4):
            assert_equal(chain[k].type, SurfacePointType.VERTEX)
        assert_equal(chain[0].vertex.index(), geom.mesh().vertex(ih).index())
        assert_equal(
            chain[3].vertex.index(), geom.mesh().tip_vertex(ih).index()
        )
        for k in range(3):
            assert_true(
                tri.mesh().connecting_edge(chain[k].vertex, chain[k + 1].vertex)
                != Edge()
            )


def test_equivalent_points_round_trip() raises:
    # geometry-central's SignpostEquivalentPoint, on bob and spot: a point
    # mapped to the triangulation and back returns (it asks 1e-5)
    for name in ["tests/meshes/bob_small.ply", "tests/meshes/spot.ply"]:
        var geom = read_manifold_surface_mesh(name)
        var tri = SignpostIntrinsicTriangulation(geom)
        _ = tri.flip_to_delaunay()
        ref mesh = geom.mesh()
        ref pos = geom.vertex_positions()
        var points = List[SurfacePoint]()
        var k = 0
        for f in mesh.faces():
            k += 1
            if k % 5 != 0:
                continue
            var r1 = 0.5 + 0.45 * sin(1.7 * Float64(k))
            var r2 = 0.5 + 0.45 * cos(2.3 * Float64(k))
            points.append(
                SurfacePoint(
                    f, Vector3(1 - sqrt(r1), sqrt(r1) * (1 - r2), sqrt(r1) * r2)
                )
            )
        var n_inside = len(points)
        points.append(SurfacePoint(mesh.vertex(12)))
        points.append(SurfacePoint(mesh.edge(55), 0.4))
        points.append(SurfacePoint(mesh.edge(55), 0.0))
        points.append(SurfacePoint(mesh.edge(11), 1.0))
        var worst_inside = 0.0
        var worst = 0.0
        for i in range(len(points)):
            var p = points[i]
            var back = tri.equivalent_point_on_input(
                tri.equivalent_point_on_intrinsic(p)
            )
            var d = (
                back.interpolate(mesh, pos) - p.interpolate(mesh, pos)
            ).norm()
            if i < n_inside:
                worst_inside = max(worst_inside, d)
            worst = max(worst, d)
        # points inside faces return to rounding; a point at a vertex comes
        # back along an intrinsic edge into the vertex, the tracer's worst
        # case (4e-9 on bob)
        assert_true(
            worst_inside < 1e-13,
            String(t"{name} round trip off by {worst_inside}"),
        )
        assert_true(worst < 1e-7, String(t"{name} round trip off by {worst}"))


def test_delaunay_refinement_on_spot() raises:
    # geometry-central's SignpostFlip, SignpostTrace, and SignpostRefine
    var geom = read_manifold_surface_mesh("tests/meshes/spot.ply")
    var tri = SignpostIntrinsicTriangulation(geom)
    assert_false(tri.is_delaunay())
    _ = tri.flip_to_delaunay()
    assert_true(tri.is_delaunay())
    var paths = tri.trace_all_intrinsic_edges_along_input()
    for e in tri.mesh().edges():
        assert_true(len(paths[e]) >= 2)
    # the intrinsic Delaunay Laplacian has no positive off-diagonal entry
    tri.require[Quantity.EDGE_COTAN_WEIGHTS]()
    for e in tri.mesh().edges():
        assert_true(tri.edge_cotan_weights()[e] >= -1e-6)
    _ = tri.delaunay_refine()
    assert_true(tri.is_delaunay())
    assert_true(tri.mesh().n_vertices() > geom.mesh().n_vertices())
    assert_true(tri.min_angle_degrees() >= 25.0)
    tri.require[Quantity.COTAN_LAPLACIAN]()
    assert_equal(tri.cotan_laplacian().nrows, tri.mesh().n_vertices())


def _assert_cotan_weights_current(
    mut tri: SignpostIntrinsicTriangulation,
) raises:
    # the required weights are readable, and those of the current lengths
    var areas = compute_face_areas(tri.mesh(), tri.edge_lengths())
    var expected = compute_edge_cotan_weights(
        tri.mesh(), tri.edge_lengths(), areas
    )
    for e in tri.mesh().edges():
        assert_equal(tri.edge_cotan_weights()[e], expected[e])


def test_required_quantities_follow_batches() raises:
    # flip_to_delaunay() and delaunay_refine() recompute a required quantity
    # once, at the end, not after each mutation (which made refinement
    # quadratic); it must still be current afterwards
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var tri = SignpostIntrinsicTriangulation(geom)
    tri.require[Quantity.EDGE_COTAN_WEIGHTS]()
    assert_true(tri.flip_to_delaunay() > 0)
    _assert_cotan_weights_current(tri)
    assert_true(tri.delaunay_refine() > 0)
    _assert_cotan_weights_current(tri)
    # a single mutation still recomputes at once
    var v = tri.insert_vertex(SurfacePoint(Face(0), Vector3(0.2, 0.3, 0.5)))
    assert_true(tri.mesh().degree(v) == 3)
    _assert_cotan_weights_current(tri)


def test_scaling_by_powers_of_two_is_exact() raises:
    # every test is scale free, so refining lengths scaled by 2^k gives the
    # same triangulation with lengths scaled exactly
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var a = SignpostIntrinsicTriangulation(geom)
    _ = a.delaunay_refine(28.0)
    var mesh = geom.mesh().copy()
    geom.require[Quantity.EDGE_LENGTHS]()
    var lengths = geom.edge_lengths().copy()
    for e in mesh.edges():
        lengths[e] *= 1024.0
    var scaled = EdgeLengthGeometry(mesh^, lengths^)
    var b = SignpostIntrinsicTriangulation(scaled)
    _ = b.delaunay_refine(28.0)
    assert_equal(
        a.mesh().get_face_vertex_list(), b.mesh().get_face_vertex_list()
    )
    for e in a.mesh().edges():
        assert_equal(b.edge_lengths()[e], 1024.0 * a.edge_lengths()[e])
    for h in a.mesh().halfedges():
        assert_equal(b.signpost_angles()[h], a.signpost_angles()[h])
    for v in a.mesh().vertices():
        assert_true(b.vertex_locations()[v] == a.vertex_locations()[v])


def test_boundary_is_kept() raises:
    # refinement splits boundary edges at their midpoints: every boundary
    # vertex stays on the input's boundary and the boundary's length is kept
    var geom = _jittered_grid(7, 0.4)
    var tri = SignpostIntrinsicTriangulation(geom)
    _ = tri.delaunay_refine(30.0, 0.1)
    assert_true(tri.is_delaunay())
    assert_true(tri.min_angle_degrees() >= 30.0)
    ref mesh = tri.mesh()
    ref input_mesh = geom.mesh()
    var before = 0.0
    for e in input_mesh.edges():
        if input_mesh.is_boundary(e):
            before += geom.edge_lengths()[e]
    var after = 0.0
    var n_split = 0
    for e in mesh.edges():
        if mesh.is_boundary(e):
            after += tri.edge_lengths()[e]
    for v in mesh.vertices():
        ref p = tri.vertex_locations()[v]
        if mesh.is_boundary(v):
            if p.type == SurfacePointType.EDGE:
                assert_true(input_mesh.is_boundary(p.edge))
                n_split += 1
            else:
                assert_equal(p.type, SurfacePointType.VERTEX)
                assert_true(input_mesh.is_boundary(p.vertex))
        else:
            assert_true(
                p.type != SurfacePointType.VERTEX
                or not input_mesh.is_boundary(p.vertex)
            )
    assert_true(n_split > 0)
    assert_almost_equal(after, before, atol=1e-13, rtol=0)
    assert_equal(mesh.n_boundary_loops(), 1)


def test_insert_and_remove() raises:
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var tri = SignpostIntrinsicTriangulation(geom)
    var f = tri.mesh().face(17)
    var v = tri.insert_barycenter(f)
    var p = tri.vertex_locations()[v]
    assert_equal(p.type, SurfacePointType.FACE)
    assert_equal(p.face.index(), 17)
    for c in range(3):
        assert_almost_equal(p.face_coords[c], 1.0 / 3.0, atol=1e-15, rtol=0)
    for g in tri.mesh().adjacent_faces(v):
        assert_equal(tri.get_parent_face(g).index(), 17)
    assert_almost_equal(tri.vertex_angle_sums()[v], 2 * PI, atol=0, rtol=0)
    # an input vertex cannot be removed; the inserted one can
    assert_true(tri.remove_inserted_vertex(tri.mesh().vertex(3)) == Face())
    var merged = tri.remove_inserted_vertex(v)
    assert_true(merged != Face())
    assert_equal(tri.mesh().n_faces(), geom.mesh().n_faces())
    var areas = 0.0
    for g in tri.mesh().faces():
        areas += tri.face_area(g)
    var input_areas = 0.0
    for g in geom.mesh().faces():
        input_areas += geom.face_area(g)
    assert_almost_equal(areas, input_areas, atol=1e-13, rtol=0)


def test_sample_and_restrict() raises:
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var tri = SignpostIntrinsicTriangulation(geom)
    _ = tri.delaunay_refine()
    var pos = tri.sample_from_input(geom.vertex_positions())
    var back = tri.restrict_to_input(pos, Vector3.zero())
    for v in geom.mesh().vertices():
        assert_true(back[v] == geom.vertex_positions()[v])
    var x = VertexData[Float64](geom.mesh(), 0.0)
    for v in geom.mesh().vertices():
        x[v] = geom.vertex_positions()[v].x
    var xs = tri.sample_from_input(x)
    for v in tri.mesh().vertices():
        assert_almost_equal(xs[v], pos[v].x, atol=1e-15, rtol=0)


def test_other_queries() raises:
    var geom = _jittered_grid(6, 0.0)
    var tri = SignpostIntrinsicTriangulation(geom)
    _ = tri.flip_to_delaunay()
    ref pos = geom.vertex_positions()
    # every input edge, traced across the triangulation, runs from its
    # tail to its tip
    var paths = tri.trace_all_input_edges_along_intrinsic()
    for e in geom.mesh().edges():
        ref path = paths[e]
        var h = geom.mesh().halfedge(e)
        assert_equal(path[0].vertex.index(), geom.mesh().vertex(h).index())
        assert_equal(
            path[len(path) - 1].vertex.index(),
            geom.mesh().tip_vertex(h).index(),
        )
    # on a flat mesh a trace's t values are its points' distances along it
    for e in tri.mesh().edges():
        var path = tri.trace_intrinsic_halfedge_along_input(
            tri.mesh().halfedge(e)
        )
        var t = tri.recover_trace_t_values(path)
        var a = path[0].interpolate(geom.mesh(), pos)
        var b = path[len(path) - 1].interpolate(geom.mesh(), pos)
        for k in range(len(path)):
            var p = path[k].interpolate(geom.mesh(), pos)
            assert_almost_equal(
                t[k], (p - a).norm() / (b - a).norm(), atol=1e-14, rtol=0
            )
    # with no angle sum excluded, every face counts
    assert_almost_equal(
        tri.min_angle_degrees_at_valid_faces(0.0),
        tri.min_angle_degrees(),
        atol=0,
        rtol=0,
    )
    # a manual flip with the values an automatic one computes is the same
    var copy = tri.copy()
    var e = Edge()
    for c in tri.mesh().edges():
        if copy.flip_edge_if_possible(c):
            e = c
            break
    assert_true(e != Edge())
    var h = copy.mesh().halfedge(e)
    tri.flip_edge_manual(
        e,
        copy.edge_lengths()[e],
        copy.signpost_angles()[h],
        copy.signpost_angles()[copy.mesh().twin(h)],
        False,
    )
    assert_equal(
        tri.mesh().get_face_vertex_list(), copy.mesh().get_face_vertex_list()
    )
    for g in tri.mesh().halfedges():
        assert_equal(tri.signpost_angles()[g], copy.signpost_angles()[g])
    tri.require[Quantity.HALFEDGE_VECTORS_IN_FACE]()
    copy.require[Quantity.HALFEDGE_VECTORS_IN_FACE]()
    for g in tri.mesh().interior_halfedges():
        assert_true(
            tri.halfedge_vectors_in_face()[g]
            == copy.halfedge_vectors_in_face()[g]
        )


def test_errors() raises:
    var geom = _jittered_grid(4, 0.0)
    var tri = SignpostIntrinsicTriangulation(geom)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = tri.insert_vertex(SurfacePoint(tri.mesh().vertex(0)))
    # a quad
    var quad = make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2, 3]],
        [
            Vector3(0, 0, 0),
            Vector3(1, 0, 0),
            Vector3(1, 1, 0),
            Vector3(0, 1, 0),
        ],
    )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = SignpostIntrinsicTriangulation(quad)
    # not compressed
    var mesh = geom.mesh().copy()
    _ = mesh.insert_vertex(mesh.face(0))
    _ = mesh.remove_vertex(mesh.vertex(16))
    var lengths = EdgeData[Float64](mesh, 1.0)
    var holes = EdgeLengthGeometry(mesh^, lengths^)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = SignpostIntrinsicTriangulation(holes)


def test_keeps_the_quantities_it_maintains() raises:
    """`unrequire()` raises for a requirement that is the triangulation's own,
    so `purge_quantities()` cannot drop what its mutations write."""
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var tri = SignpostIntrinsicTriangulation(geom)
    tri.require[Quantity.EDGE_LENGTHS]()
    tri.unrequire[Quantity.EDGE_LENGTHS]()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .state):
        tri.unrequire[Quantity.EDGE_LENGTHS]()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .state):
        tri.unrequire[Quantity.HALFEDGE_VECTORS_IN_VERTEX]()
    tri.purge()
    var flips = tri.flip_to_delaunay()
    assert_true(flips > 0)
    for e in tri.mesh().edges():
        assert_true(tri.edge_lengths()[e] > 0.0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
