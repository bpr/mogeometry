# ===----------------------------------------------------------------------=== #
# mogeometry: tests of the integer coordinates intrinsic triangulation and the
# common subdivision against geometry-central
# (tests/data/integer_coordinates_intrinsic_triangulation/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import cos, sin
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
    IntegerCoordinatesIntrinsicTriangulation,
    ManifoldSurfaceMesh,
    NormalCoordinates,
    Quantity,
    SignpostIntrinsicTriangulation,
    SurfacePoint,
    SurfacePointType,
    Vector3,
    Vertex,
    VertexPositionGeometry,
    flip_normal_coordinates,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = (
    "tests/data/integer_coordinates_intrinsic_triangulation/reference.txt"
)
comptime EPS = 2.220446049250313e-16
comptime PI = 3.141592653589793

# Tolerances, in roundoffs (eps times the scale named); the observed worst
# cases are printed by test_matches_geometry_central. Every query agrees within
# 130 roundoffs but the cap's refinement, where two edges from an inserted
# vertex and one location carry a difference made when the vertex went in.
comptime ANGLE_TOLERANCE = 1024
"""Minimum angles, of 2 pi (observed 2.2)."""
comptime LENGTH_TOLERANCE = 32768
"""Edge lengths, of the mesh's mean edge length (observed 9376, the cap's
refinement; 86 elsewhere)."""
comptime POINT_TOLERANCE = 32768
"""Barycentric coordinates of vertex locations, crossings, and equivalent
points, of 1 (observed 10212, the same; 130 elsewhere)."""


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
    tri: IntegerCoordinatesIntrinsicTriangulation,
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
        assert_equal(tri.normal_coordinates().edge_coords[e], atol(x[5]), el)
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
        assert_equal(
            tri.normal_coordinates().roundabouts[h],
            atol(x[2]),
            String(t"{label} roundabout {h.index()}"),
        )


def _check_summary(
    tri: IntegerCoordinatesIntrinsicTriangulation,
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


def _check_input_traces(
    mut tri: IntegerCoordinatesIntrinsicTriangulation,
    mut lines: Lines,
    mut worst: Worst,
    label: String,
) raises:
    var w = lines.next()
    assert_equal(w[0], "input_traces", label)
    ref input_mesh = tri.input_mesh()
    for i in range(atol(w[1])):
        var path = tri.trace_input_halfedge_along_intrinsic(
            tri.input_mesh().halfedge(tri.input_mesh().edge(i))
        )
        _check_path(
            tri.mesh(), path, lines, worst, String(label, " input edge ", i)
        )
    _ = input_mesh


def _check_subdivision(
    mut tri: IntegerCoordinatesIntrinsicTriangulation,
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


def _query_delaunay(
    mut input: EdgeLengthGeometry,
    mut lines: Lines,
    scale: Float64,
    mut worst: Worst,
    label: String,
) raises:
    var tri = IntegerCoordinatesIntrinsicTriangulation(input)
    _ = tri.flip_to_delaunay()
    _check_state(tri, lines, scale, worst, label)
    _check_summary(tri, lines, worst, label)
    _check_input_traces(tri, lines, worst, label)
    var w = lines.next()
    assert_equal(w[0], "equivalent", label)
    for i in range(atol(w[1])):
        var x = lines.next()
        var k = 1
        var p = _point(x, k)
        var q = _point(x, k)
        var got = tri.equivalent_point_on_input(p)
        _check_point(
            tri.input_mesh(),
            got,
            q,
            worst,
            String(label, " equivalent point ", i),
        )
    _check_subdivision(tri, lines, worst, label)


def _query_insert(
    mut input: EdgeLengthGeometry,
    mut lines: Lines,
    scale: Float64,
    mut worst: Worst,
    label: String,
) raises:
    var tri = IntegerCoordinatesIntrinsicTriangulation(input)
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
    _check_input_traces(tri, lines, worst, label)
    _check_subdivision(tri, lines, worst, label)
    var w = lines.next()
    assert_equal(w[0], "intrinsic_traces", label)
    var edges = List[Edge]()
    for e in tri.mesh().edges():
        edges.append(e)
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
    var tri = IntegerCoordinatesIntrinsicTriangulation(input)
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
    _check_subdivision(tri, lines, worst, label)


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
            if w[1] == "transfer":
                # (tests/test_transfer_functions.mojo reads these)
                while lines.next()[0] != "done":
                    pass
                continue
            match w[1]:
                case "init":
                    var tri = IntegerCoordinatesIntrinsicTriangulation(input)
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
    assert_equal(n_queries, 19)


# ===----------------------------------------------------------------------=== #
# Exact answers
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


def _check_flat(
    mut tri: IntegerCoordinatesIntrinsicTriangulation,
    geom: VertexPositionGeometry,
    label: String,
    tolerance: Float64 = 1e-13,
) raises:
    """On a flat mesh: every length is the distance between its ends'
    positions, and every point of the common subdivision is at the same
    place located on either mesh."""
    var pos = tri.sample_from_input(geom.vertex_positions())
    ref mesh = tri.mesh()
    var worst = 0.0
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        var d = (pos[mesh.tip_vertex(h)] - pos[mesh.vertex(h)]).norm()
        worst = max(worst, abs(d - tri.edge_lengths()[e]))
    ref cs = tri.common_subdivision()
    for p in cs.points:
        # (a parallel marker is a flag at both edges' middles, not a point)
        if p.intersection_type == CSIntersectionType.EDGE_PARALLEL:
            continue
        var a = p.pos_a.interpolate(cs.mesh_a, geom.vertex_positions())
        var b = p.pos_b.interpolate(cs.mesh_b, pos)
        worst = max(worst, (a - b).norm())
    assert_true(worst < tolerance, String(t"{label}: off by {worst}"))


def test_flat_mesh_stays_flat() raises:
    # insertions everywhere, then an interior input edge split and its
    # halves flipped away (geometry-central misplaces the crossings after
    # the new vertex there, up to 0.19, and then cannot insert a vertex in
    # a face beside it)
    var geom = _jittered_grid(6, 0.0)
    var tri = IntegerCoordinatesIntrinsicTriangulation(geom)
    _check_flat(tri, geom, "copy")
    _ = tri.flip_to_delaunay()
    _check_flat(tri, geom, "delaunay")
    var e = tri.mesh().connecting_edge(Vertex(14), Vertex(21))
    var front = tri.split_edge(tri.mesh().halfedge(e), 0.37)
    var v = tri.mesh().vertex(front)
    var halves = List[Edge]()
    for c in tri.mesh().adjacent_edges(v):
        if tri.normal_coordinates().edge_coords[c] == -1:
            halves.append(c)
    var flipped = 0
    for c in halves:
        if tri.flip_edge_if_possible(c):
            flipped += 1
    assert_true(flipped > 0)
    _check_flat(tri, geom, "split")
    var faces = List[Face]()
    for f in tri.mesh().adjacent_faces(v):
        faces.append(f)
    for f in faces:
        _ = tri.insert_vertex(SurfacePoint(f, Vector3(0.3, 0.3, 0.4)))
    _check_flat(tri, geom, "inserted beside it")
    var n = tri.delaunay_refine(30.0, 0.1)
    assert_true(n > 20)
    assert_true(tri.is_delaunay())
    # a vertex is placed by a least-squares combination of the crossings
    # near it, which extrapolates where they cluster (geometry-central's
    # comment on it): 2.3e-9 here
    _check_flat(tri, geom, "refined", 1e-8)


def test_delaunay_refinement_on_spot() raises:
    # geometry-central's IntegerFlip, IntegerTrace, IntegerRefine, and
    # IntegerCommonSubdivision
    var geom = read_manifold_surface_mesh("tests/meshes/spot.ply")
    var tri = IntegerCoordinatesIntrinsicTriangulation(geom)
    _ = tri.flip_to_delaunay()
    assert_true(tri.is_delaunay())
    var paths = tri.trace_all_intrinsic_edges_along_input()
    for e in tri.mesh().edges():
        var n = tri.normal_coordinates().edge_coords[e]
        assert_equal(len(paths[e]), max(0, n) + 2)
    _ = tri.delaunay_refine()
    assert_true(tri.is_delaunay())
    assert_true(tri.mesh().n_vertices() > geom.mesh().n_vertices())
    assert_true(tri.min_angle_degrees() >= 25.0)
    var n_subdivided = tri.n_subdivided_vertices()
    ref cs = tri.common_subdivision()
    cs.construct_mesh(triangulate=False)
    var c = cs.element_counts()
    assert_equal(cs.mesh().n_vertices(), c[0])
    assert_equal(cs.mesh().n_edges(), c[1])
    assert_equal(cs.mesh().n_faces(), c[2])
    assert_equal(c[0], n_subdivided)


def test_signpost_and_integer_agree() raises:
    # geometry-central's DelaunayTriangulationsAgree,
    # TraceInputEdgeAlongIntrinsicSignpostVsInteger, and
    # CommonSubdivisionCompareIntegerSignpost, to rounding
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var sp = SignpostIntrinsicTriangulation(geom)
    var ic = IntegerCoordinatesIntrinsicTriangulation(geom)
    _ = sp.flip_to_delaunay()
    _ = ic.flip_to_delaunay()
    assert_equal(
        sp.mesh().get_face_vertex_list(), ic.mesh().get_face_vertex_list()
    )
    for e in sp.mesh().edges():
        assert_almost_equal(
            sp.edge_lengths()[e], ic.edge_lengths()[e], atol=1e-14, rtol=0
        )
    var worst = 0.0
    var halfedges = List[Halfedge]()
    for h in geom.mesh().halfedges():
        halfedges.append(h)
    for h in halfedges:
        var a = sp.trace_input_halfedge_along_intrinsic(h)
        var b = ic.trace_input_halfedge_along_intrinsic(h)
        assert_equal(len(a), len(b))
        for k in range(len(a)):
            assert_equal(a[k].type, b[k].type)
            if a[k].type == SurfacePointType.EDGE:
                assert_equal(a[k].edge.index(), b[k].edge.index())
                worst = max(worst, abs(a[k].t_edge - b[k].t_edge))
            elif a[k].type == SurfacePointType.VERTEX:
                assert_equal(a[k].vertex.index(), b[k].vertex.index())
    assert_true(worst < 1e-10, String(t"traces differ by {worst}"))
    ref cs_s = sp.common_subdivision()
    ref cs_i = ic.common_subdivision()
    cs_s.construct_mesh()
    cs_i.construct_mesh()
    assert_equal(cs_s.mesh().n_vertices(), cs_i.mesh().n_vertices())
    assert_equal(cs_s.mesh().n_edges(), cs_i.mesh().n_edges())
    assert_equal(cs_s.mesh().n_faces(), cs_i.mesh().n_faces())
    geom.require[Quantity.EDGE_LENGTHS]()
    var la = cs_s.interpolate_edge_lengths_a(geom.edge_lengths())
    var lb = cs_i.interpolate_edge_lengths_a(geom.edge_lengths())
    for e in cs_s.mesh().edges():
        var ei = cs_i.mesh().edge(e.index())
        assert_almost_equal(la[e], lb[ei], atol=1e-10, rtol=0)


def test_boundary_insertion_angle_sum() raises:
    # a vertex inserted on the boundary has angle sum pi (geometry-central
    # stores 2 pi)
    var geom = _jittered_grid(5, 0.3)
    var tri = IntegerCoordinatesIntrinsicTriangulation(geom)
    var e = Edge()
    for c in tri.mesh().edges():
        if tri.mesh().is_boundary(c):
            e = c
            break
    var front = tri.split_edge(tri.mesh().halfedge(e), 0.4)
    var v = tri.mesh().vertex(front)
    assert_equal(tri.vertex_angle_sums()[v], PI)
    var s = 0.0
    for c in tri.mesh().adjacent_corners(v):
        s += tri.corner_angle(c)
    assert_almost_equal(s, PI, atol=1e-14, rtol=0)
    # from the exterior halfedge, the same split
    var tri2 = IntegerCoordinatesIntrinsicTriangulation(geom)
    var f2 = tri2.split_edge(tri2.mesh().twin(tri2.mesh().halfedge(e)), 0.6)
    assert_equal(f2, front)
    assert_true(
        tri2.vertex_locations()[tri2.mesh().vertex(f2)]
        == tri.vertex_locations()[v]
    )


def test_handles_stay_valid() raises:
    # the common subdivision is built without renumbering the mesh: a
    # handle from before still names its edge (geometry-central compresses
    # first, and aborted on the last halfedge of a refined grid)
    var geom = _jittered_grid(9, 0.3)
    var tri = IntegerCoordinatesIntrinsicTriangulation(geom)
    _ = tri.delaunay_refine(30.0, 0.1)
    assert_false(tri.mesh().is_compressed())
    var last = Halfedge()
    for h in tri.mesh().halfedges():
        last = h
    var tail = tri.vertex_locations()[tri.mesh().vertex(last)]
    var tip = tri.vertex_locations()[tri.mesh().tip_vertex(last)]
    var path = tri.trace_intrinsic_halfedge_along_input(last)
    assert_true(path[0] == tail)
    assert_true(path[len(path) - 1] == tip)


def test_normal_coordinates() raises:
    # a corner's coordinate floors halves (geometry-central's unsigned
    # arithmetic): one arc leaving it counts -1
    from mogeometry import corner_coord, strict_corner_coord, strict_degree

    assert_equal(corner_coord(1, 0, 0), -1)
    assert_equal(corner_coord(3, 0, 0), -2)
    assert_equal(corner_coord(1, 1, 0), 0)
    assert_equal(corner_coord(0, 1, 1), 1)
    assert_equal(strict_corner_coord(1, 0, 0), 0)
    assert_equal(strict_degree(3, 1, 1), 1)
    # a diamond whose diagonal is an input edge: flipping it crosses it once
    assert_equal(flip_normal_coordinates(-1, -1, -1, -1, -1), 1)
    # no curves: none after the flip either
    assert_equal(flip_normal_coordinates(0, 0, 0, 0, 0), 0)
    # the input's edges as curves along each edge
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var nc = NormalCoordinates(geom.mesh())
    nc.set_curves_from_edges(geom.mesh())
    for e in geom.mesh().edges():
        assert_equal(nc.edge_coords[e], -1)
    for v in geom.mesh().vertices():
        assert_equal(nc.roundabout_degrees[v], geom.mesh().degree(v))


def test_errors() raises:
    var geom = _jittered_grid(4, 0.0)
    var tri = IntegerCoordinatesIntrinsicTriangulation(geom)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = tri.equivalent_point_on_intrinsic(
            SurfacePoint(geom.mesh().vertex(0))
        )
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
        _ = IntegerCoordinatesIntrinsicTriangulation(quad)


def test_keeps_the_quantities_it_maintains() raises:
    """`unrequire()` raises for a requirement that is the triangulation's own,
    so `purge()` cannot drop what its mutations write."""
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var tri = IntegerCoordinatesIntrinsicTriangulation(geom)
    tri.require[Quantity.EDGE_LENGTHS]()
    tri.unrequire[Quantity.EDGE_LENGTHS]()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .state):
        tri.unrequire[Quantity.EDGE_LENGTHS]()
    tri.purge()
    var flips = tri.flip_to_delaunay()
    assert_true(flips > 0)
    for e in tri.mesh().edges():
        assert_true(tri.edge_lengths()[e] > 0.0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
