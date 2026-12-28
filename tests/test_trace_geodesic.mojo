# ===----------------------------------------------------------------------=== #
# mogeometry: tests of geodesic tracing against geometry-central
# (tests/data/trace_geodesic/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import sqrt
from std.memory import bitcast
from std.testing import (
    TestSuite,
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
    PI,
    Quantity,
    SurfacePoint,
    SurfacePointType,
    TraceGeodesicResult,
    TraceOptions,
    Vector2,
    Vector3,
    Vertex,
    VertexPositionGeometry,
    barycentric_displacement_to_cartesian,
    cartesian_vector_to_barycentric,
    displacement_length,
    halfedge_index_in_triangle,
    is_inside_triangle,
    make_manifold_surface_mesh_and_geometry,
    normalize_barycentric,
    permute_barycentric_from_canonical,
    permute_barycentric_to_canonical,
    project_inside_triangle,
    read_manifold_surface_mesh,
    trace_geodesic,
    trim_trace_result,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/trace_geodesic/reference.txt"
comptime EPS = 2.220446049250313e-16

# Tolerances in roundoffs, by kind of trace (observed worst in comments).
# Coordinates drift with the number of edges crossed. The rest is the
# frames: the port lays out each face's third vertex by the law of cosines
# (`compute_halfedge_vectors_in_face`), geometry-central by
# `sqrt(l^2 - h^2)`, which loses half its digits near a right angle, so
# on the wavy grid and spot their frames differ by up to 1e-12 and
# directions and lengths inherit it; lengths are relative to the mean
# edge length.
comptime SHORT_COORDS = 4096.0  # 782 (half an edge)
comptime MEDIUM_COORDS = 131072.0  # 31185 (three edges)
comptime LONG_COORDS = 1048576.0  # 261201 (15 edges)
comptime OTHER_COORDS = 2048.0  # 415
comptime DIRECTION = 65536.0  # 13169
comptime LENGTH = 8192.0  # 1743


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


@fieldwise_init
struct Source(Copyable, Movable):
    var kind: String
    var index: Int
    var coords: Vector3


struct Expected(Copyable, Movable):
    var hit: Bool
    var length: Float64
    var dir: Vector2
    var end: Source
    var path: List[Source]
    var trimmed: Bool

    def __init__(out self):
        self.hit = False
        self.length = 0.0
        self.dir = Vector2.zero()
        self.end = Source(String(), 0, Vector3.zero())
        self.path = List[Source]()
        self.trimmed = False


struct Query(Copyable, Movable):
    var kind: String
    """`trace`, `bary`, or `trim`."""
    var start: Source
    var vec: Vector2
    var bary_vec: Vector3
    var path: Bool
    var max_iters: Int
    var barrier: Bool
    var target: Int
    var expected: Expected

    def __init__(out self, kind: String):
        self.kind = kind
        self.start = Source(String(), 0, Vector3.zero())
        self.vec = Vector2.zero()
        self.bary_vec = Vector3.zero()
        self.path = False
        self.max_iters = -1
        self.barrier = False
        self.target = -1
        self.expected = Expected()


struct MeshCase(Copyable, Movable):
    var name: String
    var file: String
    var faces: List[List[Int]]
    var positions: List[Vector3]
    var queries: List[Query]

    def __init__(out self, name: String):
        self.name = name
        self.file = String()
        self.faces = List[List[Int]]()
        self.positions = List[Vector3]()
        self.queries = List[Query]()


def _source(x: List[StringSpan[_]], mut k: Int) raises -> Source:
    var kind = String(x[k])
    var index = atol(x[k + 1])
    k += 2
    var coords = Vector3.zero()
    if kind == "e":
        coords = Vector3(_bits(x[k]), 0.0, 0.0)
        k += 1
    elif kind == "f":
        coords = Vector3(_bits(x[k]), _bits(x[k + 1]), _bits(x[k + 2]))
        k += 3
    return Source(kind, index, coords)


def _read_result(
    lines: List[StringSpan[_]], mut i: Int, path: Bool, mut q: Query
) raises:
    var r = List(lines[i].split(" "))
    i += 1
    q.expected.hit = atol(r[1]) == 1
    q.expected.length = _bits(r[2])
    q.expected.dir = Vector2(_bits(r[3]), _bits(r[4]))
    var k = 5
    q.expected.end = _source(r, k)
    if path:
        var p = List(lines[i].split(" "))
        i += 1
        var k2 = 2
        for _ in range(atol(p[1])):
            q.expected.path.append(_source(p, k2))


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
                case "trace":
                    var q = Query("trace")
                    var k = 1
                    q.start = _source(x, k)
                    q.vec = Vector2(_bits(x[k]), _bits(x[k + 1]))
                    q.path = atol(x[k + 2]) == 1
                    q.max_iters = atol(x[k + 3])
                    q.barrier = atol(x[k + 4]) == 1
                    _read_result(lines, i, q.path, q)
                    c.queries.append(q^)
                case "bary":
                    var q = Query("bary")
                    q.start = Source(
                        "f",
                        atol(x[1]),
                        Vector3(_bits(x[2]), _bits(x[3]), _bits(x[4])),
                    )
                    q.bary_vec = Vector3(_bits(x[5]), _bits(x[6]), _bits(x[7]))
                    q.path = atol(x[8]) == 1
                    _read_result(lines, i, q.path, q)
                    c.queries.append(q^)
                case "trim":
                    var q = Query("trim")
                    var k = 1
                    q.start = _source(x, k)
                    q.vec = Vector2(_bits(x[k]), _bits(x[k + 1]))
                    q.target = atol(x[k + 2])
                    q.path = True
                    var t = List(lines[i].split(" "))
                    i += 1
                    q.expected.trimmed = atol(t[1]) == 1
                    _read_result(lines, i, True, q)
                    c.queries.append(q^)
                case _:
                    raise Error(t"unexpected line: {x[0]}")
        out.append(c^)
    return out^


def _geometry(c: MeshCase) raises -> VertexPositionGeometry:
    if c.file:
        return read_manifold_surface_mesh(c.file)
    return make_manifold_surface_mesh_and_geometry(c.faces, c.positions)


def _point(mesh: ManifoldSurfaceMesh, s: Source) -> SurfacePoint:
    if s.kind == "v":
        return SurfacePoint(mesh.vertex(s.index))
    if s.kind == "e":
        return SurfacePoint(mesh.edge(s.index), s.coords.x)
    return SurfacePoint(mesh.face(s.index), s.coords)


def _same_element(p: SurfacePoint, s: Source) -> Bool:
    comptime T = SurfacePointType
    if s.kind == "v":
        return p.type == T.VERTEX and p.vertex.index() == s.index
    if s.kind == "e":
        return p.type == T.EDGE and p.edge.index() == s.index
    return p.type == T.FACE and p.face.index() == s.index


def _coord_error(p: SurfacePoint, s: Source) -> Float64:
    """Returns the largest coordinate difference, in roundoffs."""
    if s.kind == "e":
        return abs(p.t_edge - s.coords.x) / EPS
    if s.kind == "f":
        var d = 0.0
        for k in range(3):
            d = max(d, abs(p.face_coords[k] - s.coords[k]))
        return d / EPS
    return 0.0


def _at_vertex(
    mesh: ManifoldSurfaceMesh, p: SurfacePoint, v: Int, tol: Float64
) -> Bool:
    """Returns whether a point is within `tol` (in barycentric
    coordinates) of vertex `v`."""
    comptime T = SurfacePointType
    if p.type == T.VERTEX:
        return p.vertex.index() == v
    if p.type == T.EDGE:
        if mesh.first_vertex(p.edge).index() == v:
            return p.t_edge <= tol
        return mesh.second_vertex(p.edge).index() == v and p.t_edge >= 1 - tol
    var k = 0
    for w in mesh.adjacent_vertices(p.face):
        if w.index() == v:
            return p.face_coords[k] >= 1 - tol
        k += 1
    return False


def _class(q: Query, mean_length: Float64) -> String:
    if q.kind != "trace":
        return q.kind
    if q.max_iters >= 0:
        return String("max_iters")
    if q.barrier:
        return String("barrier")
    var r = q.vec.norm() / mean_length
    if r < 1:
        return String("short")
    if r < 5:
        return String("medium")
    return String("long")


def _coord_tolerance(fam: String) -> Float64:
    if fam == "short":
        return SHORT_COORDS
    if fam == "medium":
        return MEDIUM_COORDS
    if fam == "long":
        return LONG_COORDS
    return OTHER_COORDS


def test_traces_match_geometry_central() raises:
    """Every trace of every mesh: the end point's element, whether it hit
    the boundary, and the path's elements exactly; coordinates, lengths,
    and directions in roundoffs (by length of trace).

    Two kinds of query are compared differently. A trace from a boundary
    edge pointing out of the mesh ends where it starts; geometry-central
    then reports an uninitialized length, the port 0. A trace along an
    edge ends at the edge's tip vertex, where the face it reports is
    decided by rounding: for those (`trim`), the end point must be at the
    tip (within 1e-8), and the trimmed path and its verdict match."""
    var worst = Dict[String, Float64]()
    for c in _cases():
        var geom = _geometry(c)
        geom.require[Quantity.EDGE_LENGTHS]()
        var mean_length = 0.0
        for e in geom.mesh().edges():
            mean_length += geom.edge_lengths()[e]
        mean_length /= Float64(geom.mesh().n_edges())
        var barriers = EdgeData[Bool](geom.mesh(), False)
        for e in geom.mesh().edges():
            if e.index() % 5 == 0:
                barriers[e] = True
        var kq = 0
        for q in c.queries:
            kq += 1
            ref mesh = geom.mesh()
            var r: TraceGeodesicResult
            var opts = TraceOptions(include_path=q.path, max_iters=q.max_iters)
            if q.barrier:
                opts.barrier_edges = barriers.copy()
            var trimmed = False
            if q.kind == "bary":
                r = trace_geodesic(
                    geom,
                    mesh.face(q.start.index),
                    q.start.coords,
                    q.bary_vec,
                    opts,
                )
            else:
                r = trace_geodesic(geom, _point(mesh, q.start), q.vec, opts)
                if q.kind == "trim":
                    trimmed = trim_trace_result(
                        geom.mesh(), r, geom.mesh().vertex(q.target)
                    )
            ref ex = q.expected
            var label = String(c.name, " ", q.kind, " #", kq, ": ")
            assert_equal(r.hit_boundary, ex.hit, label)
            var fam = _class(q, mean_length)
            if q.kind == "trim":
                assert_equal(trimmed, ex.trimmed, label)
                assert_true(
                    _at_vertex(geom.mesh(), r.end_point, q.target, 1e-8), label
                )
            else:
                assert_true(_same_element(r.end_point, ex.end), label)
            if q.path:
                assert_equal(len(r.path_points), len(ex.path), label)
                for k in range(len(ex.path)):
                    assert_true(
                        _same_element(r.path_points[k], ex.path[k]),
                        String(t"{label}path point {k}"),
                    )
                    var pc = _coord_error(r.path_points[k], ex.path[k])
                    worst[fam + " coords"] = max(
                        worst.get(fam + " coords", 0.0), pc
                    )
                    assert_true(pc <= _coord_tolerance(fam), String(label, pc))
            if q.kind == "trim":
                continue
            var ec = _coord_error(r.end_point, ex.end)
            worst[fam + " coords"] = max(worst.get(fam + " coords", 0.0), ec)
            assert_true(ec <= _coord_tolerance(fam), String(label, ec))
            var ed = (r.ending_dir - ex.dir).norm() / EPS
            worst[fam + " dir"] = max(worst.get(fam + " dir", 0.0), ed)
            assert_true(ed <= DIRECTION, String(label, ed))
            var stayed = (
                q.start.kind == "e"
                and ex.hit
                and _same_element(r.end_point, q.start)
                and ec == 0
                and r.end_point.t_edge == q.start.coords.x
            )
            if stayed:
                assert_equal(r.length, 0.0, label)
                continue
            var el = abs(r.length - ex.length) / (EPS * mean_length)
            worst[fam + " length"] = max(worst.get(fam + " length", 0.0), el)
            assert_true(el <= LENGTH, String(label, el))
        geom.unrequire[Quantity.EDGE_LENGTHS]()
    for e in worst.items():
        print("   ", e.key, "worst:", e.value, "roundoffs")


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _flat_grid(n: Int) raises -> VertexPositionGeometry:
    """Builds an `n x n` grid over the unit square in the plane z = 0,
    each square cut into two right triangles (alternating diagonals), normal
    up. Vertex `i * n + j` is at `(i, j) / (n - 1)`."""
    var h = 1.0 / Float64(n - 1)
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(n):
            ps.append(Vector3(Float64(i) * h, Float64(j) * h, 0.0))
    for i in range(n - 1):
        for j in range(n - 1):
            var a = i * n + j
            var b = a + 1
            var c = a + n + 1
            var d = a + n
            if (i + j) % 2 == 0:
                faces.append([a, c, b])
                faces.append([a, d, c])
            else:
                faces.append([a, d, b])
                faces.append([b, d, c])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def _frame(
    geom: VertexPositionGeometry, tail: Int, tip: Int
) -> Tuple[Vector3, Vector3]:
    """Returns the tangent frame whose x axis points from vertex `tail` to
    `tip`, in the plane z = 0 (y = z cross x)."""
    ref p = geom.vertex_positions()
    var x = (
        p[geom.mesh().vertex(tip)] - p[geom.mesh().vertex(tail)]
    ).normalize()
    return (x, Vector3(0.0, 0.0, 1.0).cross(x))


def _in_frame(f: Tuple[Vector3, Vector3], v: Vector2) -> Vector3:
    return v.x * f[0] + v.y * f[1]


def test_traces_on_a_plane_are_straight() raises:
    """In the plane, a trace is a straight segment: from a face point, an
    interior vertex, or an edge point, in any direction, it ends at the
    start plus the vector (in the start's frame), with the full length,
    arriving in the same direction."""
    var n = 11
    var geom = _flat_grid(n)
    ref mesh = geom.mesh()
    ref p = geom.vertex_positions()
    var center = mesh.vertex(5 * n + 5)
    # starts near the middle, so no trace reaches the boundary
    var face = mesh.face(110)
    var he_f = mesh.halfedge(face)
    var face_frame = _frame(
        geom, mesh.vertex(he_f).index(), mesh.tip_vertex(he_f).index()
    )
    var he_v = mesh.halfedge(center)
    var vertex_frame = _frame(
        geom, mesh.vertex(he_v).index(), mesh.tip_vertex(he_v).index()
    )
    var e = mesh.edge(mesh.halfedge(mesh.face(112)))
    var he_e = mesh.halfedge(e)
    var edge_frame = _frame(
        geom, mesh.vertex(he_e).index(), mesh.tip_vertex(he_e).index()
    )
    var starts: List[SurfacePoint] = [
        SurfacePoint(face, Vector3(0.2, 0.3, 0.5)),
        SurfacePoint(center),
        SurfacePoint(e, 0.4),
    ]
    var frames = [face_frame, vertex_frame, edge_frame]
    for s in range(3):
        var start = starts[s]
        var origin = start.interpolate(mesh, p)
        for k in range(12):
            var dir = Vector2.from_angle(0.3 + Float64(k) * 0.52)
            for length in [0.04, 0.17, 0.33]:
                var r = trace_geodesic(geom, start, dir * length)
                var expected = origin + _in_frame(frames[s], dir * length)
                var got = r.end_point.interpolate(mesh, p)
                assert_true(
                    (got - expected).norm() < 1e-14, String(got - expected)
                )
                assert_true(abs(r.length - length) < 1e-15)
                assert_true(not r.hit_boundary)
                # the arriving direction, in the end face's frame
                var hf = mesh.halfedge(r.end_point.face)
                var end_frame = _frame(
                    geom, mesh.vertex(hf).index(), mesh.tip_vertex(hf).index()
                )
                var arriving = _in_frame(end_frame, r.ending_dir)
                var along = _in_frame(frames[s], dir)
                assert_true((arriving - along).norm() < 1e-13)


def test_trace_stops_at_the_boundary_and_barriers() raises:
    """A trace toward the side of the square stops on it, at the point the
    straight line meets it, having traced only that far; one that crosses
    a barrier edge stops there; `max_iters` stops at a crossing."""
    var n = 11
    var geom = _flat_grid(n)
    ref mesh = geom.mesh()
    ref p = geom.vertex_positions()
    var face = mesh.face(97)
    var he_f = mesh.halfedge(face)
    var frame = _frame(
        geom, mesh.vertex(he_f).index(), mesh.tip_vertex(he_f).index()
    )
    var start = SurfacePoint(face, Vector3(0.2, 0.3, 0.5))
    var origin = start.interpolate(mesh, p)
    # straight toward x = 1, in the face's frame
    var toward = Vector2(frame[0].x, frame[1].x)
    var r = trace_geodesic(geom, start, toward * 2.0)
    assert_true(r.hit_boundary)
    assert_true(r.end_point.type == SurfacePointType.EDGE)
    var at = r.end_point.interpolate(mesh, p)
    assert_true(abs(at.x - 1.0) < 1e-14 and abs(at.y - origin.y) < 1e-14)
    assert_true(abs(r.length - (1.0 - origin.x)) < 1e-14)
    # a barrier on every edge stops at the first crossing
    var all_edges = EdgeData[Bool](mesh, True)
    var b = trace_geodesic(
        geom,
        start,
        toward * 0.5,
        TraceOptions(include_path=True, barrier_edges=all_edges^),
    )
    assert_true(b.hit_boundary)
    assert_equal(len(b.path_points), 2)
    var free = trace_geodesic(
        geom, start, toward * 0.5, TraceOptions(include_path=True)
    )
    var first = free.path_points[1]
    assert_true(first.type == SurfacePointType.EDGE)
    assert_true(b.end_point.edge == first.edge)
    assert_true(abs(b.end_point.t_edge - first.t_edge) < 1e-15)
    # max_iters: the end is the second crossing
    var m = trace_geodesic(
        geom, start, toward * 0.5, TraceOptions(include_path=True, max_iters=1)
    )
    assert_equal(len(m.path_points), 3)
    assert_true(m.end_point.edge == free.path_points[2].edge)


def test_trace_from_a_corner_scales_the_angle() raises:
    """A corner of the square has angle sum pi/2; its tangent space spans
    a half turn (pi on the boundary), so a direction at pi/3 from the
    vertex's halfedge leaves at pi/6."""
    var n = 11
    var geom = _flat_grid(n)
    ref mesh = geom.mesh()
    ref p = geom.vertex_positions()
    var corner = mesh.vertex(0)
    var he = mesh.halfedge(corner)
    var frame = _frame(geom, 0, mesh.tip_vertex(he).index())
    var r = trace_geodesic(
        geom, SurfacePoint(corner), Vector2.from_angle(PI / 3) * 0.3
    )
    var got = r.end_point.interpolate(mesh, p)
    var expected = p[corner] + _in_frame(
        frame, Vector2.from_angle(PI / 6) * 0.3
    )
    assert_true((got - expected).norm() < 1e-14, String(t"{got} {expected}"))


def test_trace_wraps_around_a_flat_torus() raises:
    """On a flat torus (edge lengths only), a trace along a grid axis for
    one period comes back to its start."""
    var n = 8
    var h = 0.25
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
        var he = mesh.halfedge(e)
        var u = mesh.vertex(he).index()
        var w = mesh.tip_vertex(he).index()
        var di = (w // n - u // n + n + n // 2) % n - n // 2
        var dj = (w % n - u % n + n + n // 2) % n - n // 2
        lengths[e] = h * sqrt(Float64(di * di + dj * dj))
    var geom = EdgeLengthGeometry(mesh^, lengths^)
    ref m = geom.mesh()
    var f = m.face(9)
    var hf = m.halfedge(f)
    var u = m.vertex(hf).index()
    var w = m.tip_vertex(hf).index()
    var di = (w // n - u // n + n + n // 2) % n - n // 2
    var dj = (w % n - u % n + n + n // 2) % n - n // 2
    var he_dir = Vector2(Float64(di), Float64(dj)).normalize()
    var start = SurfacePoint(f, Vector3(0.2, 0.3, 0.5))
    for axis in [Vector2(1.0, 0.0), Vector2(0.0, 1.0), Vector2(1.0, 1.0)]:
        var period = Float64(n) * h * axis.norm()
        var r = trace_geodesic(
            geom, start, (axis / he_dir).normalize() * period
        )
        assert_true(r.end_point.type == SurfacePointType.FACE)
        assert_true(r.end_point.face == f, String(r.end_point))
        for k in range(3):
            assert_true(
                abs(r.end_point.face_coords[k] - start.face_coords[k]) < 1e-13
            )
        assert_true(abs(r.length - period) < 1e-14)


def test_trace_aimed_at_an_edge_ends_on_it() raises:
    # From inside a triangle to points of its edge to the next: rounding
    # puts some ends a hair outside, and those end on the edge too
    # (geometry-central steps 1e-9 of the length into the next face)
    var geom = make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2], [0, 2, 3]],
        [
            Vector3(0, 0, 0),
            Vector3(1.3, 0.1, 0),
            Vector3(1.1, 0.9, 0),
            Vector3(-0.2, 1.2, 0),
        ],
    )
    ref pos = geom.vertex_positions()
    var start = SurfacePoint(geom.mesh().face(0), Vector3(0.2, 0.5, 0.3))
    var a = start.interpolate(geom.mesh(), pos)
    var worst = 0.0
    for k in range(1, 200):
        var t = Float64(k) / 200.0
        var target = (1 - t) * pos[Vertex(0)] + t * pos[Vertex(2)]
        var d = target - a
        # in face 0's frame: its first halfedge (0 -> 1) along x
        var x = (pos[Vertex(1)] - pos[Vertex(0)]).normalize()
        var y = Vector3(-x.y, x.x, 0.0)
        var r = trace_geodesic(geom, start, Vector2(d.dot(x), d.dot(y)))
        var end = r.end_point.interpolate(geom.mesh(), pos)
        worst = max(worst, (end - target).norm())
    assert_true(worst < 1e-15, String(t"ended off the edge by {worst}"))


def test_zero_vector_and_barycentric_form() raises:
    """A zero vector ends at the start (raising if asked to); the
    barycentric form agrees with the Cartesian one."""
    var geom = _flat_grid(11)
    ref mesh = geom.mesh()
    var start = SurfacePoint(mesh.face(40), Vector3(0.2, 0.3, 0.5))
    var r = trace_geodesic(geom, start, Vector2.zero())
    assert_true(r.end_point == start)
    assert_equal(r.length, 0.0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .geometry):
        _ = trace_geodesic(
            geom, start, Vector2.zero(), TraceOptions(error_on_problem=True)
        )
    geom.require[Quantity.HALFEDGE_VECTORS_IN_FACE]()
    var hf = mesh.halfedge(mesh.face(40))
    var c0 = Vector2(0.0, 0.0)
    var c1 = geom.halfedge_vectors_in_face()[hf]
    var c2 = -geom.halfedge_vectors_in_face()[mesh.next(mesh.next(hf))]
    var bary_vec = Vector3(2.0, -0.5, -1.5)
    var cart = barycentric_displacement_to_cartesian(c0, c1, c2, bary_vec)
    for scale in [0.05, 1.0]:
        var a = trace_geodesic(
            geom, mesh.face(40), start.face_coords, bary_vec * scale
        )
        var b = trace_geodesic(geom, start, cart * scale)
        ref pos = geom.vertex_positions()
        var pa = a.end_point.interpolate(mesh, pos)
        var pb = b.end_point.interpolate(mesh, pos)
        assert_true((pa - pb).norm() < 1e-15, String(t"{pa} {pb}"))
        assert_equal(a.hit_boundary, b.hit_boundary)
        assert_true(abs(a.length - b.length) < 1e-15)


def test_barycentric_helpers() raises:
    """Conversions between Cartesian and barycentric vectors invert each
    other; lengths agree; the permutations invert each other; projection
    and normalization."""
    var c0 = Vector2(0.0, 0.0)
    var c1 = Vector2(1.3, 0.0)
    var c2 = Vector2(0.4, 0.9)
    var v = Vector2(0.37, -0.21)
    var b = cartesian_vector_to_barycentric(c0, c1, c2, v)
    assert_true(abs(b.sum()) < 1e-16)
    var back = barycentric_displacement_to_cartesian(c0, c1, c2, b)
    assert_true((back - v).norm() < 1e-16)
    # lengths: l_i opposite vertex i
    var lengths = Vector3((c2 - c1).norm(), (c0 - c2).norm(), (c1 - c0).norm())
    assert_true(abs(displacement_length(b, lengths) - v.norm()) < 1e-15)
    var geom = _flat_grid(5)
    ref mesh = geom.mesh()
    var f = mesh.face(3)
    var x = Vector3(0.1, 0.2, 0.7)
    for he in mesh.adjacent_halfedges(f):
        var y = permute_barycentric_from_canonical(mesh, x, he)
        assert_true(permute_barycentric_to_canonical(mesh, y, he) == x)
    assert_equal(halfedge_index_in_triangle(mesh, mesh.halfedge(f)), 0)
    var pr = project_inside_triangle(Vector3(-0.5, 1.0, 3.0))
    assert_true(pr == Vector3(0.0, 0.25, 0.75))
    assert_true(
        normalize_barycentric(Vector3.zero()) == Vector3.constant(1.0 / 3.0)
    )
    assert_true(is_inside_triangle(Vector3(0.0, 0.5, 0.5)))
    assert_true(not is_inside_triangle(Vector3(-1e-300, 0.5, 0.5)))


def test_rejects_starts_off_the_mesh() raises:
    """A start out of range, or deleted, raises."""
    var geom = _flat_grid(7)
    # a collapse leaves the dead endpoint's handle without a dense index
    var he = geom.mesh().halfedge(Vertex(24))
    var a = geom.mesh().tail_vertex(he)
    var b = geom.mesh().tip_vertex(he)
    _ = geom.mesh_mut().collapse_edge_triangular(geom.mesh().edge(he))
    var dead = a if geom.mesh().is_dead(a) else b
    assert_true(geom.mesh().is_dead(dead))
    geom.refresh()
    for bad in [
        SurfacePoint(dead),
        SurfacePoint(Vertex(1_000_000)),
        SurfacePoint(Edge(1_000_000), 0.5),
        SurfacePoint(Face(1_000_000), Vector3(0.2, 0.3, 0.5)),
    ]:
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = trace_geodesic(geom, bad, Vector2(0.1, 0.0))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
        _ = trace_geodesic(
            geom,
            Face(1_000_000),
            Vector3(0.2, 0.3, 0.5),
            Vector3(0.1, -0.1, 0.0),
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
