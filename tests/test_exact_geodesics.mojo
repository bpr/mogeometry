# ===----------------------------------------------------------------------=== #
# mogeometry: tests of exact geodesics (MMP) against geometry-central
# (tests/data/exact_geodesics/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import cos, inf, isfinite, isnan, sqrt
from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from mogeometry import (
    Edge,
    EdgeData,
    EdgeLengthGeometry,
    Face,
    GeodesicAlgorithmExact,
    Halfedge,
    ManifoldSurfaceMesh,
    SurfacePoint,
    SurfacePointType,
    Vector2,
    Vector3,
    Vertex,
    VertexPositionGeometry,
    displacement_length,
    exact_geodesic_distance,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
    shared_face,
)
from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity

comptime REFERENCE = "tests/data/exact_geodesics/reference.txt"
comptime EPS = 2.220446049250313e-16
comptime PI = 3.141592653589793


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


@fieldwise_init
struct Point(Copyable, Movable, Writable):
    var kind: String
    var index: Int
    var coords: Vector3

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.kind, " ", self.index)
        if self.kind == "e":
            writer.write(" ", self.coords.x)
        elif self.kind == "f":
            writer.write(" ", self.coords)


@fieldwise_init
struct At(Copyable, Movable):
    var point: Point
    var distance: Float64
    var source: Int


@fieldwise_init
struct Trace(Copyable, Movable):
    var point: Point
    var threw: Bool
    var length: Float64
    var path: List[Point]


@fieldwise_init
struct VectorAt(Copyable, Movable):
    var point: Point
    var threw: Bool
    var value: Vector2
    var dup: Bool


struct Query(Copyable, Movable):
    var name: String
    var sources: List[Point]
    var max_distance: Float64
    var stops: List[Point]
    var stride: Int
    var vals: List[Float64]
    var closest: List[Int]
    var ats: List[At]
    var traces: List[Trace]
    var logs: List[VectorAt]
    var grads: List[VectorAt]

    def __init__(out self, name: String):
        self.name = name
        self.sources = List[Point]()
        self.max_distance = inf[.float64]()
        self.stops = List[Point]()
        self.stride = 1
        self.vals = List[Float64]()
        self.closest = List[Int]()
        self.ats = List[At]()
        self.traces = List[Trace]()
        self.logs = List[VectorAt]()
        self.grads = List[VectorAt]()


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


def _point(x: List[StringSpan[_]], mut k: Int) raises -> Point:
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
    return Point(kind, index, coords)


def _points(x: List[StringSpan[_]]) raises -> List[Point]:
    var out = List[Point]()
    var k = 2
    for _ in range(atol(x[1])):
        out.append(_point(x, k))
    return out^


def _vector_at(x: List[StringSpan[_]]) raises -> VectorAt:
    var k = 1
    var p = _point(x, k)
    if x[k] == "threw":
        return VectorAt(p^, True, Vector2.zero(), False)
    var dup = len(x) > k + 2 and x[k + 2] == "dup"
    return VectorAt(p^, False, Vector2(_bits(x[k]), _bits(x[k + 1])), dup)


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
                case "query":
                    c.queries.append(Query(String(x[1])))
                case "sources":
                    c.queries[len(c.queries) - 1].sources = _points(x)
                case "max":
                    c.queries[len(c.queries) - 1].max_distance = _bits(x[1])
                case "stop":
                    c.queries[len(c.queries) - 1].stops = _points(x)
                case "vals":
                    ref q = c.queries[len(c.queries) - 1]
                    q.stride = atol(x[1])
                    for j in range(atol(x[2])):
                        q.vals.append(_bits(x[3 + j]))
                case "closest":
                    ref q = c.queries[len(c.queries) - 1]
                    for j in range(atol(x[2])):
                        q.closest.append(atol(x[3 + j]))
                case "at":
                    var k = 1
                    var p = _point(x, k)
                    c.queries[len(c.queries) - 1].ats.append(
                        At(p^, _bits(x[k]), atol(x[k + 1]))
                    )
                case "trace":
                    var k = 1
                    var p = _point(x, k)
                    if x[k] == "threw":
                        c.queries[len(c.queries) - 1].traces.append(
                            Trace(p^, True, 0.0, List[Point]())
                        )
                    else:
                        var length = _bits(x[k])
                        var n = atol(x[k + 1])
                        k += 2
                        var path = List[Point]()
                        for _ in range(n):
                            path.append(_point(x, k))
                        c.queries[len(c.queries) - 1].traces.append(
                            Trace(p^, False, length, path^)
                        )
                case "log":
                    c.queries[len(c.queries) - 1].logs.append(_vector_at(x))
                case "grad":
                    c.queries[len(c.queries) - 1].grads.append(_vector_at(x))
                case _:
                    raise Error(t"unexpected line: {x[0]}")
        out.append(c^)
    return out^


def _geometry(c: MeshCase) raises -> VertexPositionGeometry:
    if c.file:
        return read_manifold_surface_mesh(c.file)
    return make_manifold_surface_mesh_and_geometry(c.faces, c.positions)


def _surface_point(mesh: ManifoldSurfaceMesh, p: Point) -> SurfacePoint:
    if p.kind == "v":
        return SurfacePoint(mesh.vertex(p.index))
    if p.kind == "e":
        return SurfacePoint(mesh.edge(p.index), p.coords.x)
    return SurfacePoint(mesh.face(p.index), p.coords)


def _surface_points(
    mesh: ManifoldSurfaceMesh, ps: List[Point]
) -> List[SurfacePoint]:
    var out = List[SurfacePoint]()
    for p in ps:
        out.append(_surface_point(mesh, p))
    return out^


# ===----------------------------------------------------------------------=== #
# Path checks
# ===----------------------------------------------------------------------=== #


def _segment_length(
    mesh: ManifoldSurfaceMesh,
    lengths: EdgeData[Float64],
    a: SurfacePoint,
    b: SurfacePoint,
) raises -> Float64:
    """Returns the straight distance between two points of one face
    (raises if they share none)."""
    var f = shared_face(mesh, a, b)
    if f == type_of(f)():
        raise Error(t"no shared face: {a} {b}")
    var h = mesh.halfedge(f)
    var tl = Vector3(
        lengths[mesh.edge(mesh.next(h))],
        lengths[mesh.edge(mesh.next(mesh.next(h)))],
        lengths[mesh.edge(h)],
    )
    return displacement_length(
        a.in_face(mesh, f).face_coords - b.in_face(mesh, f).face_coords, tl
    )


def _check_path(
    mesh: ManifoldSurfaceMesh,
    lengths: EdgeData[Float64],
    path: List[SurfacePoint],
    start: SurfacePoint,
    length: Float64,
    sources: List[SurfacePoint],
    tol: Float64,
    label: String,
) raises:
    """Checks that a traced path starts at its point, ends at a source,
    has each consecutive pair in one face, and is as long as the
    distance."""
    assert_true(len(path) >= 1, label)
    assert_true(path[0] == start, label)
    var is_source = False
    for s in sources:
        is_source = is_source or path[len(path) - 1] == s
    assert_true(is_source, String(t"{label} ends at {path[len(path) - 1]}"))
    var total = 0.0
    for i in range(len(path) - 1):
        total += _segment_length(mesh, lengths, path[i], path[i + 1])
    assert_true(
        abs(total - length) <= tol,
        String(t"{label}: path length {total}, distance {length}"),
    )


def _polyline_length(
    mesh: ManifoldSurfaceMesh,
    lengths: EdgeData[Float64],
    path: List[SurfacePoint],
) raises -> Float64:
    var total = 0.0
    for i in range(len(path) - 1):
        total += _segment_length(mesh, lengths, path[i], path[i + 1])
    return total


def _roundoffs(a: Float64, b: Float64, scale: Float64) -> Float64:
    return abs(a - b) / (EPS * max(1.0, scale))


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #

comptime TOLERANCE = 64.0
"""Roundoffs of the query's largest distance, for distances (observed
worst: 3.4); for log maps and gradients, times their conditioning: a
log map's direction is its path's last segment's, a gradient's its
first's, so their error grows as the segment shrinks (observed: see the
test's output)."""

comptime PATH_TOLERANCE = 4096.0
"""Roundoffs of the query's largest distance, for the points where paths
cross edges: each crossing is the intersection of a line with an edge,
ill-conditioned where they are nearly parallel, and errors accumulate
along the path (observed worst: 843)."""


def test_matches_geometry_central() raises:
    """Distances at vertices, edge points, and face points, each one's
    closest source, traced paths, log maps, and gradients, on five
    meshes, against geometry-central's; the stop point's distance.
    Every path the port traces is also checked: it ends at a source, its
    consecutive points share a face, and it is as long as the distance.
    Where geometry-central's path differs, the port's must be no
    longer."""
    var cases = _cases()
    var worst_vals = 0.0
    var worst_at = 0.0
    var worst_path = 0.0
    var worst_log = 0.0
    var worst_grad = 0.0
    var n_traces = 0
    var n_path_differs = 0
    var n_gc_longer = 0
    var ties = List[String]()
    var n_dup = 0
    var n_log_dup = 0
    var n_queries = 0
    for ref c in cases:
        var geom = _geometry(c)
        geom.require[Quantity.EDGE_LENGTHS]()
        var lengths = geom.edge_lengths().copy()
        var mmp = GeodesicAlgorithmExact(geom)
        for ref q in c.queries:
            n_queries += 1
            var label = String(c.name, " ", q.name)
            ref mesh = geom.mesh()
            var sources = _surface_points(mesh, q.sources)
            mmp.propagate(
                geom, sources, q.max_distance, _surface_points(mesh, q.stops)
            )
            var scale = 0.0
            for x in q.vals:
                scale = max(scale, x)
            for a in q.ats:
                scale = max(scale, a.distance)

            if len(q.stops) > 0:
                for a in q.ats:
                    var cs = mmp.closest_source(
                        geom, _surface_point(mesh, a.point)
                    )
                    var r = _roundoffs(cs.distance, a.distance, scale)
                    worst_at = max(worst_at, r)
                    assert_true(r <= TOLERANCE, String(t"{label} {a.point}"))
                    assert_equal(cs.index, a.source, label)
                continue

            var d = mmp.distance_function(geom)
            var k = 0
            for j in range(len(q.vals)):
                var v = mesh.vertex(j * q.stride)
                var r = _roundoffs(d[v], q.vals[j], scale)
                worst_vals = max(worst_vals, r)
                assert_true(
                    r <= TOLERANCE,
                    String(t"{label} v{v.index()}: {d[v]} {q.vals[j]}"),
                )
                assert_equal(
                    mmp.closest_source(geom, v).index, q.closest[j], label
                )
                k += 1

            for a in q.ats:
                var cs = mmp.closest_source(geom, _surface_point(mesh, a.point))
                var r = _roundoffs(cs.distance, a.distance, scale)
                worst_at = max(worst_at, r)
                assert_true(r <= TOLERANCE, String(t"{label} at {a.point}"))
                assert_equal(cs.index, a.source, String(t"{label} {a.point}"))

            for t in q.traces:
                n_traces += 1
                var p = _surface_point(mesh, t.point)
                var mine = mmp.trace_back(geom, p)
                var tl = String(label, " trace ", t.point)
                assert_true(not t.threw, tl)
                _check_path(
                    mesh,
                    lengths,
                    mine.path,
                    p,
                    mine.length,
                    sources,
                    TOLERANCE * EPS * max(1.0, scale),
                    tl,
                )
                var r = _roundoffs(mine.length, t.length, scale)
                assert_true(r <= TOLERANCE, tl)
                var gc_path = t.path.copy()
                var n = len(gc_path)
                if (
                    n >= 2
                    and gc_path[n - 1].kind == "e"
                    and gc_path[n - 2].kind == "e"
                    and gc_path[n - 1].index == gc_path[n - 2].index
                    and abs(gc_path[n - 1].coords.x - gc_path[n - 2].coords.x)
                    < 1e-9
                ):
                    # geometry-central's path ends with the source twice
                    _ = gc_path.pop(n - 2)
                    n_dup += 1
                var same = len(mine.path) == len(gc_path)
                if same:
                    for i in range(len(gc_path)):
                        var g = _surface_point(mesh, gc_path[i])
                        var m = mine.path[i]
                        if g.type != m.type:
                            same = False
                        elif g.type == SurfacePointType.VERTEX:
                            same = same and g.vertex == m.vertex
                        elif g.type == SurfacePointType.EDGE:
                            same = same and g.edge == m.edge
                            if same:
                                var e = lengths[g.edge]
                                var r = _roundoffs(
                                    g.t_edge * e, m.t_edge * e, scale
                                )
                                worst_path = max(worst_path, r)
                                assert_true(r <= PATH_TOLERANCE, tl)
                        else:
                            same = same and g.face == m.face
                if not same:
                    # a tie (two shortest paths) or geometry-central's
                    # path is longer (or not a path)
                    n_path_differs += 1
                    var gc_points = List[SurfacePoint]()
                    for x in gc_path:
                        gc_points.append(_surface_point(mesh, x))
                    var gc_length = inf[.float64]()
                    try:
                        gc_length = _polyline_length(mesh, lengths, gc_points)
                    except:
                        pass
                    var gap = (gc_length - mine.length) / (
                        EPS * max(1.0, scale)
                    )
                    assert_true(gap >= -PATH_TOLERANCE, tl)
                    if gap <= PATH_TOLERANCE:
                        ties.append(String(label, " ", t.point))
                    else:
                        n_gc_longer += 1

            for l in q.logs:
                var p = _surface_point(mesh, l.point)
                assert_true(not l.threw, label)
                var mine = mmp.log(geom, p)
                if l.dup:
                    # geometry-central's direction is that of an empty
                    # segment; only the length is right
                    n_log_dup += 1
                    var r = _roundoffs(mine.norm(), l.value.norm(), scale)
                    assert_true(
                        r <= TOLERANCE, String(t"{label} log {l.point}")
                    )
                    continue
                if String(label, " ", l.point) in ties:
                    continue
                # the direction is the last segment's: its error grows as
                # the segment shrinks
                var tr = mmp.trace_back(geom, p)
                var n = len(tr.path)
                var cond = 1.0
                if n >= 2:
                    var last = _segment_length(
                        mesh, lengths, tr.path[n - 2], tr.path[n - 1]
                    )
                    cond = max(1.0, tr.length / last)
                var r = (mine - l.value).norm() / (EPS * max(1.0, scale) * cond)
                worst_log = max(worst_log, r)
                assert_true(
                    r <= TOLERANCE,
                    String(t"{label} log {l.point}: {mine} {l.value}"),
                )

            for g in q.grads:
                var p = _surface_point(mesh, g.point)
                assert_true(not g.threw, label)
                var mine = mmp.distance_gradient(geom, p)
                if isnan(g.value.x):
                    # geometry-central's gradient at a source: 0 / 0
                    assert_equal(mine, Vector2.zero(), label)
                    continue
                if String(label, " ", g.point) in ties:
                    continue
                # the direction is the first segment's
                var tr = mmp.trace_back(geom, p)
                var first = _segment_length(
                    mesh, lengths, tr.path[0], tr.path[1]
                )
                var cond = max(1.0, scale / first)
                var r = (mine - g.value).norm() / (EPS * cond)
                worst_grad = max(worst_grad, r)
                assert_true(
                    r <= TOLERANCE,
                    String(t"{label} grad {g.point}: {mine} {g.value}"),
                )
    print(
        "  ",
        n_queries,
        "queries; worst roundoffs: vertex distances",
        worst_vals,
        ", point distances",
        worst_at,
        ", path points",
        worst_path,
        "; per unit of conditioning: log maps",
        worst_log,
        ", gradients",
        worst_grad,
        ";",
        n_path_differs,
        "of",
        n_traces,
        "paths differ (",
        len(ties),
        "ties,",
        n_gc_longer,
        "longer in geometry-central);",
        n_dup,
        "of geometry-central's end with the source twice (",
        n_log_dup,
        "log maps from such paths)",
    )


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _grid(n: Int, h: Float64) raises -> VertexPositionGeometry:
    """Builds an `n x n` grid of squares of side `h` in the plane, each cut
    into two right triangles (alternating diagonals). Vertex `i * n + j` is
    at `(i h, j h)`."""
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


def _position(geom: VertexPositionGeometry, p: SurfacePoint) raises -> Vector3:
    """Returns a point's position in space."""
    ref mesh = geom.mesh()
    var f = p.in_some_face(mesh)
    var x = Vector3.zero()
    var i = 0
    for v in mesh.adjacent_vertices(f.face):
        x += geom.vertex_positions()[v] * f.face_coords[i]
        i += 1
    return x


def _planar(v: Vector3) -> Vector2:
    return Vector2(v.x, v.y)


def _probes(mesh: ManifoldSurfaceMesh) -> List[SurfacePoint]:
    """Returns every vertex, a point on every third edge, and one in every
    third face."""
    var out = List[SurfacePoint]()
    for v in mesh.vertices():
        out.append(SurfacePoint(v))
    for e in mesh.edges():
        if e.index() % 3 == 0:
            out.append(SurfacePoint(e, 0.29))
    for f in mesh.faces():
        if f.index() % 3 == 1:
            out.append(SurfacePoint(f, Vector3(0.15, 0.25, 0.6)))
    return out^


def test_flat_grid() raises:
    """On a flat grid, from a vertex, an edge point, and a face point: the
    distance is the Euclidean distance at every probe, paths are
    straight, the log map is the displacement from the source in its
    tangent basis, and the gradient the unit displacement in the point's
    (tangent bases: along a vertex's first halfedge, an edge's, or a
    face's; a flat interior vertex's angles are not rescaled)."""
    var n = 9
    var h = 0.25
    var geom = _grid(n, h)
    geom.require[Quantity.EDGE_LENGTHS]()
    var lengths = geom.edge_lengths().copy()
    var mmp = GeodesicAlgorithmExact(geom)
    ref mesh = geom.mesh()
    var center = mesh.vertex(4 * n + 4)
    var sources: List[SurfacePoint] = [
        SurfacePoint(center),
        SurfacePoint(mesh.edge(mesh.halfedge(center)), 0.4),
        SurfacePoint(mesh.face(mesh.halfedge(center)), Vector3(0.5, 0.3, 0.2)),
    ]
    var tol = 1e-14
    for s in sources:
        mmp.propagate(geom, s)
        var xs = _planar(_position(geom, s))
        # the source's tangent basis: its first halfedge's direction
        var frame: Vector2
        match s.type:
            case .VERTEX:
                var he = mesh.halfedge(s.vertex)
                frame = _planar(
                    geom.vertex_positions()[mesh.tip_vertex(he)]
                    - geom.vertex_positions()[mesh.tail_vertex(he)]
                ).normalize()
            case .EDGE:
                var he = mesh.halfedge(s.edge)
                frame = _planar(
                    geom.vertex_positions()[mesh.tip_vertex(he)]
                    - geom.vertex_positions()[mesh.tail_vertex(he)]
                ).normalize()
            case _:
                var he = mesh.halfedge(s.face)
                frame = _planar(
                    geom.vertex_positions()[mesh.tip_vertex(he)]
                    - geom.vertex_positions()[mesh.tail_vertex(he)]
                ).normalize()
        for p in _probes(mesh):
            var label = String(s, " -> ", p)
            var xp = _planar(_position(geom, p))
            var want = (xp - xs).norm()
            var d = mmp.distance(geom, p)
            assert_true(abs(d - want) <= tol, String(t"{label}: {d} {want}"))
            var t = mmp.trace_back(geom, p)
            assert_true(abs(t.length - d) <= tol, label)
            _check_path(mesh, lengths, t.path, p, d, [s], tol, label)
            for q in t.path:
                # on the segment from the source
                var x = _planar(_position(geom, q))
                assert_true(
                    abs((x - xs).cross(xp - xs)) <= tol * max(want, 1.0), label
                )
            if want < 1e-12:
                assert_equal(len(t.path), 1, label)
                assert_equal(mmp.log(geom, p), Vector2.zero(), label)
                continue
            var log = mmp.log(geom, p)
            var log_want = (xp - xs) / frame
            assert_true(
                (log - log_want).norm() <= tol,
                String(t"{label} log {log} {log_want}"),
            )
            # the gradient in the point's tangent basis
            var g = mmp.distance_gradient(geom, p)
            var he: Halfedge
            match p.type:
                case .VERTEX:
                    he = mesh.halfedge(p.vertex)
                case .EDGE:
                    he = mesh.halfedge(p.edge)
                case _:
                    he = mesh.halfedge(p.face)
            var pframe = _planar(
                geom.vertex_positions()[mesh.tip_vertex(he)]
                - geom.vertex_positions()[mesh.tail_vertex(he)]
            ).normalize()
            if p.type == SurfacePointType.VERTEX and mesh.is_boundary(p.vertex):
                continue  # the angles at a boundary vertex are rescaled
            var g_want = ((xp - xs) / pframe).normalize()
            assert_true(
                (g - g_want).norm() <= 1e-12,
                String(t"{label} grad {g} {g_want}"),
            )


def test_around_a_reflex_corner() raises:
    """On a flat L-shaped domain, the points the source cannot see past
    the reflex corner are at its distance to the corner plus the corner's
    to them, and their paths pass through the corner (a boundary vertex,
    where shortest paths may bend)."""
    var n = 9  # vertices per side; the squares with i, j >= 4 are missing
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(n):
            ps.append(Vector3(Float64(i), Float64(j), 0.0))
    for i in range(n - 1):
        for j in range(n - 1):
            if i >= 4 and j >= 4:
                continue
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
    # drop the vertices no face uses (i, j > 4): renumber
    var used = List[Int](length=n * n, fill=-1)
    var kept = List[Vector3]()
    for ref f in faces:
        for ref v in f:
            if used[v] < 0:
                used[v] = len(kept)
                kept.append(ps[v])
            v = used[v]
    var geom = make_manifold_surface_mesh_and_geometry(faces, kept)
    ref mesh = geom.mesh()
    var mmp = GeodesicAlgorithmExact(geom)
    var s = mesh.vertex(used[7 * n + 1])
    var corner = mesh.vertex(used[4 * n + 4])
    var xs = Vector2(7.0, 1.0)
    var xc = Vector2(4.0, 4.0)
    mmp.propagate(geom, s)
    var n_hidden = 0
    for v in mesh.vertices():
        var xp = _planar(geom.vertex_positions()[v])
        var hidden = xp.y > 4.0 and (xc - xs).cross(xp - xs) < 0.0
        var want = (xp - xs).norm()
        if hidden:
            n_hidden += 1
            want = (xc - xs).norm() + (xp - xc).norm()
        var d = mmp.distance(geom, v)
        assert_true(abs(d - want) <= 1e-13, String(t"{xp}: {d} {want}"))
        var t = mmp.trace_back(geom, v)
        if hidden:
            var through = False
            for q in t.path:
                through = through or q == SurfacePoint(corner)
            assert_true(through, String(xp))
    assert_true(n_hidden >= 10)


def test_saddle() raises:
    """Around a flat saddle (six right isosceles triangles meeting at a
    vertex, angle sum 3 pi), the distance between points less than pi
    apart around it is straight, and between points farther apart it is
    through the vertex."""
    var faces = List[List[Int]]()
    for k in range(6):
        faces.append([0, 1 + k, 1 + (k + 1) % 6])
    var mesh = ManifoldSurfaceMesh(faces)
    var lengths = EdgeData[Float64](mesh, 1.0)
    for e in mesh.edges():
        var he = mesh.halfedge(e)
        if (
            mesh.tail_vertex(he).index() != 0
            and mesh.tip_vertex(he).index() != 0
        ):
            lengths[e] = sqrt(2.0)
    var geom = EdgeLengthGeometry(mesh^, lengths^)
    ref m = geom.mesh()

    # each point's polar coordinates around the center: ring vertex k at
    # radius 1 and angle (k - 1) pi / 2, in [0, 3 pi)
    def polar(m: ManifoldSurfaceMesh, p: SurfacePoint) raises -> Vector2:
        var f = p.in_some_face(m)
        var ks = List[Int]()
        for v in m.adjacent_vertices(f.face):
            ks.append(v.index() - 1)  # -1 for the center
        # the face's ring vertices: ka, then kb = ka + 1 (mod 6)
        var ka = -1
        for k in ks:
            if k >= 0 and ((k + 1) % 6) in ks:
                ka = k
        var x = Vector2.zero()
        for i in range(3):
            if ks[i] == ka:
                x += Vector2(1.0, 0.0) * f.face_coords[i]
            elif ks[i] >= 0:
                x += Vector2(0.0, 1.0) * f.face_coords[i]
        var r = x.norm()
        var angle = Float64(ka) * PI / 2.0
        if r > 0:
            angle += x.arg()
        return Vector2(r, angle)

    var probes = _probes(m)
    var mmp = GeodesicAlgorithmExact(geom)
    var n_through = 0
    for s in [
        SurfacePoint(m.vertex(1)),
        SurfacePoint(m.face(2), Vector3(0.2, 0.5, 0.3)),
    ]:
        mmp.propagate(geom, s)
        var ps = polar(m, s)
        for p in probes:
            var pp = polar(m, p)
            var sep = abs(pp.y - ps.y)
            while sep > 3.0 * PI:
                sep -= 3.0 * PI
            sep = min(sep, 3.0 * PI - sep)
            var want: Float64
            if sep >= PI:
                want = ps.x + pp.x
                n_through += 1
            else:
                want = sqrt(
                    ps.x * ps.x + pp.x * pp.x - 2.0 * ps.x * pp.x * cos(sep)
                )
            var d = mmp.distance(geom, p)
            assert_true(
                abs(d - want) <= 1e-14, String(t"{s} -> {p}: {d} {want}")
            )
    assert_true(n_through >= 6)


def test_cube() raises:
    """On a cube's surface (positive curvature at its corners): from a
    corner, the distance to the opposite corner is sqrt 5, to the center
    of an opposite face sqrt 2.5, to each other corner its edge or face
    diagonal."""
    var ps: List[Vector3] = [
        Vector3(0, 0, 0),
        Vector3(1, 0, 0),
        Vector3(1, 1, 0),
        Vector3(0, 1, 0),
        Vector3(0, 0, 1),
        Vector3(1, 0, 1),
        Vector3(1, 1, 1),
        Vector3(0, 1, 1),
    ]
    var quads: List[List[Int]] = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
    var faces = List[List[Int]]()
    for q in quads:
        faces.append([q[0], q[1], q[2]])
        faces.append([q[0], q[2], q[3]])
    var geom = make_manifold_surface_mesh_and_geometry(faces, ps)
    ref mesh = geom.mesh()
    var d = exact_geodesic_distance(geom, mesh.vertex(0))
    var want: List[Float64] = [
        0.0,
        1.0,
        sqrt(2.0),
        1.0,
        1.0,
        sqrt(2.0),
        sqrt(5.0),
        sqrt(2.0),
    ]
    for i in range(8):
        assert_true(abs(d[mesh.vertex(i)] - want[i]) <= 1e-15, String(i))
    var mmp = GeodesicAlgorithmExact(geom)
    mmp.propagate(geom, mesh.vertex(0))
    # the top face's diagonal, and its midpoint
    for e in mesh.edges():
        var he = mesh.halfedge(e)
        var a = geom.vertex_positions()[mesh.tail_vertex(he)]
        var b = geom.vertex_positions()[mesh.tip_vertex(he)]
        if a.z == 1.0 and b.z == 1.0 and a.x != b.x and a.y != b.y:
            var dist = mmp.distance(geom, SurfacePoint(e, 0.5))
            assert_true(abs(dist - sqrt(2.5)) <= 1e-15, String(dist))


def _periodic(k: Int, n: Int) -> Int:
    """Returns `k` mod `n`, in `(-n/2, n/2]`."""
    var m = k % n
    if m < 0:
        m += n
    if 2 * m > n:
        m -= n
    return m


def test_flat_torus_from_edge_lengths() raises:
    """On a flat torus with no embedding (an `EdgeLengthGeometry`), the
    distance is to the nearest copy of the source in the periodic plane,
    and paths are as long as the distance."""
    var n = 10
    var h = 0.1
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
        var di = _periodic(w // n - u // n, n)
        var dj = _periodic(w % n - u % n, n)
        lengths[e] = h * sqrt(Float64(di * di + dj * dj))
    var copy = lengths.copy()
    var geom = EdgeLengthGeometry(mesh^, lengths^)
    ref m = geom.mesh()
    var mmp = GeodesicAlgorithmExact(geom)
    mmp.propagate(geom, m.vertex(0))
    for v in m.vertices():
        var i = _periodic(v.index() // n, n)
        var j = _periodic(v.index() % n, n)
        var want = h * sqrt(Float64(i * i + j * j))
        var d = mmp.distance(geom, v)
        assert_true(abs(d - want) <= 1e-15, String(t"{v}: {d} {want}"))
        var t = mmp.trace_back(geom, v)
        _check_path(
            m,
            copy,
            t.path,
            SurfacePoint(v),
            d,
            [SurfacePoint(m.vertex(0))],
            1e-15,
            String(v),
        )


def test_several_sources() raises:
    """With several sources, each point's closest source is the nearest
    one, its path ends there, and the distance is the smallest."""
    var n = 11
    var h = 0.2
    var geom = _grid(n, h)
    geom.require[Quantity.EDGE_LENGTHS]()
    var lengths = geom.edge_lengths().copy()
    ref mesh = geom.mesh()
    var sources: List[SurfacePoint] = [
        SurfacePoint(mesh.vertex(2 * n + 3)),
        SurfacePoint(mesh.edge(57), 0.7),
        SurfacePoint(mesh.face(140), Vector3(0.1, 0.6, 0.3)),
        SurfacePoint(mesh.vertex(9 * n + 9)),
    ]
    var xs = List[Vector2]()
    for s in sources:
        xs.append(_planar(_position(geom, s)))
    var mmp = GeodesicAlgorithmExact(geom)
    mmp.propagate(geom, sources)
    for p in _probes(mesh):
        var xp = _planar(_position(geom, p))
        var best = 0
        var second = inf[.float64]()
        for i in range(1, len(xs)):
            var di = (xp - xs[i]).norm()
            if di < (xp - xs[best]).norm():
                second = (xp - xs[best]).norm()
                best = i
            else:
                second = min(second, di)
        var want = (xp - xs[best]).norm()
        var c = mmp.closest_source(geom, p)
        assert_true(abs(c.distance - want) <= 1e-14, String(p))
        if second - want > 1e-9:
            assert_equal(c.index, best, String(p))
            var t = mmp.trace_back(geom, p)
            _check_path(
                mesh,
                lengths,
                t.path,
                p,
                want,
                [sources[best]],
                1e-14,
                String(p),
            )


def test_stopping_early() raises:
    """A maximum distance stops the propagation once every point that near
    is covered: their distances are those of a full propagation, the rest
    are unreached, and it does less work (geometry-central never stops
    on the distance alone). A stop point stops it once the point is
    covered."""
    var geom = read_manifold_surface_mesh("tests/meshes/spot.ply")
    ref mesh = geom.mesh()
    var s = mesh.vertex(1000)
    var full = GeodesicAlgorithmExact(geom)
    full.propagate(geom, s)
    var d = full.distance_function(geom)
    var max_d = 0.0
    for v in mesh.vertices():
        max_d = max(max_d, d[v])
    var mmp = GeodesicAlgorithmExact(geom)
    var r = 0.3 * max_d
    mmp.propagate(geom, s, r)
    var stats = mmp.statistics()
    assert_true(stats.stopped_at >= r)
    assert_true(stats.iterations < full.statistics().iterations // 2)
    var part = mmp.distance_function(geom)
    var n_reached = 0
    for v in mesh.vertices():
        if d[v] <= stats.stopped_at:
            n_reached += 1
            assert_true(abs(part[v] - d[v]) <= 1e-15, String(v))
        else:
            assert_equal(part[v], inf[.float64](), String(v))
    assert_true(n_reached > 100)

    # a stop point
    var target = mesh.vertex(2000)
    mmp.propagate(geom, s, stop_points=[target])
    assert_true(abs(mmp.distance(geom, target) - d[target]) <= 1e-15)
    assert_true(
        mmp.statistics().iterations < full.statistics().iterations
        or d[target] > 0.9 * max_d
    )


def test_edge_intervals() raises:
    """After a full propagation on a closed mesh, every edge's intervals
    cover it in order, each reached, and give the distance at its ends."""
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    geom.require[Quantity.EDGE_LENGTHS]()
    ref mesh = geom.mesh()
    var mmp = GeodesicAlgorithmExact(geom)
    mmp.propagate(geom, mesh.vertex(17))
    var d = mmp.distance_function(geom)
    for e in mesh.edges():
        var ivs = mmp.edge_intervals(e)
        var length = geom.edge_lengths()[e]
        assert_true(len(ivs) >= 1)
        assert_equal(ivs[0].start, 0.0)
        assert_equal(ivs[len(ivs) - 1].stop, length)
        for i in range(len(ivs)):
            assert_true(isfinite(ivs[i].pseudo_source_distance))
            assert_true(ivs[i].start < ivs[i].stop)
            if i > 0:
                assert_equal(ivs[i].start, ivs[i - 1].stop)
        var he = mesh.halfedge(e)
        var tail = d[mesh.tail_vertex(he)]
        var tip = d[mesh.tip_vertex(he)]
        assert_true(ivs[0].distance(0.0) >= tail - 1e-14)
        assert_true(ivs[len(ivs) - 1].distance(length) >= tip - 1e-14)


def test_errors_and_unreached_components() raises:
    """Another component is unreached (distance infinity, no source, no
    path, a zero log map, an undefined gradient); a mesh that is not
    triangular, or another geometry, raises; `exact_geodesic_distance`
    is the solver's distance function."""
    var faces: List[List[Int]] = [[0, 1, 2], [3, 4, 5]]
    var ps: List[Vector3] = [
        Vector3(0, 0, 0),
        Vector3(1, 0, 0),
        Vector3(0, 1, 0),
        Vector3(5, 0, 0),
        Vector3(6, 0, 0),
        Vector3(5, 1, 0),
    ]
    var two = make_manifold_surface_mesh_and_geometry(faces, ps)
    var mmp = GeodesicAlgorithmExact(two)
    var far = two.mesh().vertex(4)
    mmp.propagate(two, two.mesh().vertex(0))
    assert_equal(mmp.distance(two, two.mesh().vertex(1)), 1.0)
    assert_equal(mmp.distance(two, far), inf[.float64]())
    assert_equal(mmp.closest_source(two, far).index, -1)
    assert_equal(len(mmp.trace_back(two, far).path), 0)
    assert_equal(mmp.log(two, far), Vector2.zero())
    assert_true(isnan(mmp.distance_gradient(two, far).x))
    assert_equal(
        mmp.distance_gradient(two, two.mesh().vertex(0)), Vector2.zero()
    )
    var d = exact_geodesic_distance(two, two.mesh().vertex(0))
    var e = mmp.distance_function(two)
    for v in two.mesh().vertices():
        assert_equal(d[v], e[v])

    var grid = _grid(4, 1.0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        mmp.propagate(grid, grid.mesh().vertex(0))
    var quads: List[List[Int]] = [[0, 1, 2, 3]]
    var qs: List[Vector3] = [
        Vector3(0, 0, 0),
        Vector3(1, 0, 0),
        Vector3(1, 1, 0),
        Vector3(0, 1, 0),
    ]
    var quad = make_manifold_surface_mesh_and_geometry(quads, qs)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = GeodesicAlgorithmExact(quad)


def test_rejects_points_off_the_mesh() raises:
    """A source, stop point, or query point out of range, or deleted,
    raises."""
    var geom = _grid(7, 0.2)
    # a collapse leaves the dead endpoint's handle without a dense index
    var he = geom.mesh().halfedge(Vertex(24))
    var a = geom.mesh().tail_vertex(he)
    var b = geom.mesh().tip_vertex(he)
    _ = geom.mesh_mut().collapse_edge_triangular(geom.mesh().edge(he))
    var dead = a if geom.mesh().is_dead(a) else b
    assert_true(geom.mesh().is_dead(dead))
    geom.refresh()
    var mmp = GeodesicAlgorithmExact(geom)
    var v = SurfacePoint(geom.mesh().vertex(0))
    mmp.propagate(geom, v)
    for bad in [
        SurfacePoint(dead),
        SurfacePoint(Vertex(1_000_000)),
        SurfacePoint(Edge(1_000_000), 0.5),
        SurfacePoint(Face(1_000_000), Vector3(0.2, 0.3, 0.5)),
    ]:
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            mmp.propagate(geom, [v, bad])
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            mmp.propagate(geom, [v], stop_points=[bad])
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = mmp.closest_source(geom, bad)
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = mmp.distance(geom, bad)
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = mmp.trace_back(geom, bad)
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = mmp.distance_gradient(geom, bad)
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = mmp.log(geom, bad)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
