# ===----------------------------------------------------------------------=== #
# mogeometry: tests of the fast marching method against geometry-central
# (tests/data/fast_marching/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import inf, isfinite, sqrt
from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from mogeometry import (
    EdgeData,
    EdgeLengthGeometry,
    Halfedge,
    InitialDistance,
    ManifoldSurfaceMesh,
    SurfacePoint,
    Vector3,
    VertexData,
    VertexPositionGeometry,
    fmm_distance,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)

comptime REFERENCE = "tests/data/fast_marching/reference.txt"
comptime EPS = 2.220446049250313e-16
comptime TOLERANCE = 128.0
"""Roundoffs of the query's largest value (observed worst: 26, two
signed rings on the jittered torus; under 4 on every mesh but that
one). The front pops in the same order as geometry-central's (the same
heap), so only rounding differs."""


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSlice) raises -> Float64:
    return bitcast[DType.float64](Int64(atol(word)))


@fieldwise_init
struct Source(Copyable, Movable):
    var kind: String
    var index: Int
    var coords: Vector3
    var distance: Float64


struct Query(Copyable, Movable):
    var name: String
    var signed: Bool
    var vertices: Bool
    var curves: List[List[Source]]
    var threw: Bool
    var stride: Int
    var vals: List[Float64]

    def __init__(out self):
        self.name = String()
        self.signed = False
        self.vertices = False
        self.curves = List[List[Source]]()
        self.threw = False
        self.stride = 1
        self.vals = List[Float64]()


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


def _source(x: List[StringSlice[_]], mut k: Int) raises -> Source:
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
    var distance = _bits(x[k])
    k += 1
    return Source(kind, index, coords, distance)


def _cases() raises -> List[MeshCase]:
    var out = List[MeshCase]()
    var text: String
    with open(REFERENCE, "r") as f:
        text = f.read()
    var lines = text.splitlines()
    var i = 0
    while i < len(lines):
        var w = lines[i].split(" ")
        i += 1
        if w[0] != "mesh":
            raise Error(String("unexpected line: ", w[0]))
        var c = MeshCase(String(w[1]))
        while True:
            var x = lines[i].split(" ")
            i += 1
            if x[0] == "end":
                break
            elif x[0] == "file":
                c.file = String(x[1])
            elif x[0] == "faces":
                for _ in range(atol(x[1])):
                    var y = lines[i].split(" ")
                    i += 1
                    var face = List[Int]()
                    for k in range(1, len(y)):
                        face.append(atol(y[k]))
                    c.faces.append(face^)
            elif x[0] == "positions":
                for k in range(atol(x[1]) // 3):
                    c.positions.append(
                        Vector3(
                            _bits(x[2 + 3 * k]),
                            _bits(x[3 + 3 * k]),
                            _bits(x[4 + 3 * k]),
                        )
                    )
            elif x[0] == "query":
                var q = Query()
                q.name = String(x[1])
                q.signed = atol(x[2]) == 1
                q.vertices = atol(x[3]) == 1
                for _ in range(atol(x[4])):
                    var y = lines[i].split(" ")
                    i += 1
                    var curve = List[Source]()
                    var k = 2
                    for _ in range(atol(y[1])):
                        curve.append(_source(y, k))
                    q.curves.append(curve^)
                var r = lines[i].split(" ")
                i += 1
                if r[0] == "threw":
                    q.threw = True
                else:
                    q.stride = atol(r[1])
                    for j in range(atol(r[2])):
                        q.vals.append(_bits(r[3 + j]))
                c.queries.append(q^)
            else:
                raise Error(String("unexpected line: ", x[0]))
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


def _check_spokes(
    geom: VertexPositionGeometry,
    q: Query,
    got: VertexData[Float64],
    label: String,
) raises:
    """The loop through points on the spokes of a vertex `c`: every
    segment joins two edge points, and geometry-central's
    `BarycentricVector` along an edge has the wrong sign (see
    `barycentric_vector`'s doc string), so it puts `c` and the spoke's
    tip on the wrong sides; the port must have `c` (on the loop's right)
    positive and every other vertex negative."""
    ref mesh = geom.mesh()
    var e0 = mesh.edge(q.curves[0][0].index)
    var e1 = mesh.edge(q.curves[0][1].index)
    var c = mesh.first_vertex(e0)
    if c != mesh.first_vertex(e1) and c != mesh.second_vertex(e1):
        c = mesh.second_vertex(e0)
    for v in mesh.vertices():
        if v == c:
            assert_true(got[v] > 0, label)
        else:
            assert_true(got[v] < 0, String(label, v.index()))


def test_fmm_matches_geometry_central() raises:
    """Every query of every mesh: unsigned distance from vertices, edge
    points, and face points, with zero and nonzero initial distances, as
    one list or several; signed distance to closed curves along edges
    and through faces, both ways round, and to the boundary loop; both
    overloads; and a curve with no shared face, which must raise. The
    loop through the spokes is checked by its signs instead
    (`_check_spokes`)."""
    var worst = Dict[String, Float64]()
    var n_threw = 0
    for c in _cases():
        var geom = _geometry(c)
        for q in c.queries:
            ref mesh = geom.mesh()
            var label = String(c.name, " ", q.name, ": ")
            var curves = List[List[InitialDistance]]()
            for cs in q.curves:
                var curve = List[InitialDistance]()
                for s in cs:
                    curve.append(InitialDistance(_point(mesh, s), s.distance))
                curves.append(curve^)
            if q.threw:
                n_threw += 1
                with assert_raises(contains="share a face"):
                    _ = fmm_distance(geom, curves, signed=q.signed)
                continue
            var got: VertexData[Float64]
            if q.vertices:
                assert_equal(len(curves), 1)
                got = fmm_distance(geom, curves[0], signed=q.signed)
            else:
                got = fmm_distance(geom, curves, signed=q.signed)
            if q.name == "signed_spokes":
                _check_spokes(geom, q, got, label)
                continue
            var scale = 1.0
            for x in q.vals:
                scale = max(scale, abs(x))
            var err = 0.0
            var j = 0
            var k = 0
            for v in geom.mesh().vertices():
                if k % q.stride == 0:
                    var want = q.vals[j]
                    var have = got[v]
                    if isfinite(want) or isfinite(have):
                        err = max(err, abs(have - want) / (EPS * scale))
                    j += 1
                k += 1
            assert_equal(j, len(q.vals), label)
            worst[q.name] = max(worst.get(q.name, 0.0), err)
            assert_true(err <= TOLERANCE, String(label, err, " roundoffs"))
    for e in worst.items():
        print("   ", e.key, "worst:", e.value, "roundoffs")
    # signed_gap on every mesh but bob_small, where its two points happen
    # to share a face
    assert_equal(n_threw, 4)


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _grid(n: Int, h: Float64) raises -> VertexPositionGeometry:
    """An `n x n` grid of squares of side `h` in the plane, each cut into
    two right triangles (alternating diagonals). Vertex `i * n + j` is at
    `(i h, j h)`."""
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


def test_point_source_on_a_flat_grid() raises:
    """From the center of a flat square: along the grid lines the
    distance is exact (edge paths); everywhere it is an upper bound on
    the Euclidean distance (to roundoff) that approaches it as the grid
    is refined (observed errors 0.018, 0.012, 0.0079, 0.0049, about
    h^0.65); and an initial distance shifts the result by itself."""
    var previous = 1.0
    for n in [11, 21, 41, 81]:
        var h = 1.0 / Float64(n - 1)
        var geom = _grid(n, h)
        ref mesh = geom.mesh()
        var c = mesh.vertex((n // 2) * n + n // 2)
        var d = fmm_distance(geom, [InitialDistance(c)])
        assert_equal(d[c], 0.0)
        var worst = 0.0
        for i in range(n):
            for j in range(n):
                var x = Float64(i - n // 2) * h
                var y = Float64(j - n // 2) * h
                var e = sqrt(x * x + y * y)
                var got = d[mesh.vertex(i * n + j)]
                assert_true(got >= e - 4 * EPS, String(i, " ", j))
                if i == n // 2 or j == n // 2:
                    assert_true(abs(got - e) <= 2 * EPS, String(i, " ", j))
                worst = max(worst, got - e)
        assert_true(worst < previous, String(n, " ", worst))
        previous = worst
        var shifted = fmm_distance(geom, [InitialDistance(c, 0.37)])
        for v in mesh.vertices():
            assert_true(abs(shifted[v] - d[v] - 0.37) <= 8 * EPS)
    assert_true(previous < 0.005)


def test_edge_and_face_sources() raises:
    """A source on an edge is `t l` and `(1 - t) l` from the edge's ends;
    one in a flat face is at its Euclidean distance from the face's
    corners; with an initial distance, that much more."""
    var n = 5
    var h = 0.25
    var geom = _grid(n, h)
    ref mesh = geom.mesh()
    ref p = geom.vertex_positions()
    for e in mesh.edges():
        var d = fmm_distance(geom, [InitialDistance(SurfacePoint(e, 0.3), 0.1)])
        var l = (p[mesh.second_vertex(e)] - p[mesh.first_vertex(e)]).norm()
        assert_true(abs(d[mesh.first_vertex(e)] - (0.1 + 0.3 * l)) <= 2 * EPS)
        assert_true(abs(d[mesh.second_vertex(e)] - (0.1 + 0.7 * l)) <= 2 * EPS)
    var b = Vector3(0.2, 0.5, 0.3)
    for f in mesh.faces():
        var d = fmm_distance(geom, [InitialDistance(SurfacePoint(f, b))])
        var corners = List[Vector3]()
        for v in mesh.adjacent_vertices(f):
            corners.append(p[v])
        var x = b.x * corners[0] + b.y * corners[1] + b.z * corners[2]
        var k = 0
        for v in mesh.adjacent_vertices(f):
            assert_true(abs(d[v] - (corners[k] - x).norm()) <= 4 * EPS)
            k += 1


def _square_loop(
    mesh: ManifoldSurfaceMesh, n: Int, lo: Int, hi: Int
) -> List[InitialDistance]:
    """The vertices around the square `[lo, hi]^2` of an `n x n` grid,
    counterclockwise, closed."""
    var loop = List[InitialDistance]()
    for i in range(lo, hi):
        loop.append(InitialDistance(mesh.vertex(i * n + lo)))
    for j in range(lo, hi):
        loop.append(InitialDistance(mesh.vertex(hi * n + j)))
    for i in range(hi, lo, -1):
        loop.append(InitialDistance(mesh.vertex(i * n + hi)))
    for j in range(hi, lo, -1):
        loop.append(InitialDistance(mesh.vertex(lo * n + j)))
    loop.append(loop[0])
    return loop^


def test_signed_distance_to_a_square() raises:
    """A counterclockwise square of grid edges: inside (on its left) the
    distance is minus the distance to the nearest side, exactly (along
    grid lines); outside it is positive; its magnitude is the unsigned
    distance from the same vertices (observed differences 1e-16)."""
    var n = 21
    var h = 1.0 / Float64(n - 1)
    var lo = 5
    var hi = 15
    var geom = _grid(n, h)
    ref mesh = geom.mesh()
    var loop = _square_loop(mesh, n, lo, hi)
    var phi = fmm_distance(geom, loop, signed=True)
    var unsigned = fmm_distance(geom, loop)
    for i in range(n):
        for j in range(n):
            var v = mesh.vertex(i * n + j)
            assert_true(abs(abs(phi[v]) - unsigned[v]) <= 2 * EPS)
            if lo < i < hi and lo < j < hi:
                var d = Float64(min(i - lo, hi - i, j - lo, hi - j)) * h
                assert_true(abs(phi[v] + d) <= 2 * EPS, String(i, " ", j))
            elif i < lo or i > hi or j < lo or j > hi:
                assert_true(phi[v] > 0, String(i, " ", j))
            else:
                assert_equal(phi[v], 0.0)


def _periodic(k: Int, n: Int) -> Int:
    """`k` mod `n`, in `(-n/2, n/2]`."""
    var m = k % n
    if m < 0:
        m += n
    if 2 * m > n:
        m -= n
    return m


def test_flat_torus_from_edge_lengths() raises:
    """On a flat torus with no embedding (an `EdgeLengthGeometry`), the
    distance from a vertex along its grid lines is the shorter way
    round, exactly."""
    var n = 12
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
    var geom = EdgeLengthGeometry(mesh^, lengths^)
    var d = fmm_distance(geom, [InitialDistance(geom.mesh().vertex(0))])
    for k in range(n):
        var want = Float64(min(k, n - k)) * h
        assert_true(abs(d[geom.mesh().vertex(k * n)] - want) <= 4 * EPS)
        assert_true(abs(d[geom.mesh().vertex(k)] - want) <= 4 * EPS)


def test_errors_and_unreached_components() raises:
    """A vertex the front never reaches (another component) stays
    infinite; a signed curve whose points share no face, and a mesh
    that is not triangular, raise."""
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
    var d = fmm_distance(two, [InitialDistance(two.mesh().vertex(0))])
    assert_equal(d[two.mesh().vertex(1)], 1.0)
    assert_equal(d[two.mesh().vertex(4)], inf[DType.float64]())
    var grid = _grid(6, 0.2)
    ref mesh = grid.mesh()
    with assert_raises(contains="share a face"):
        _ = fmm_distance(
            grid,
            [InitialDistance(mesh.vertex(0)), InitialDistance(mesh.vertex(35))],
            signed=True,
        )
    var quads: List[List[Int]] = [[0, 1, 2, 3]]
    var qs: List[Vector3] = [
        Vector3(0, 0, 0),
        Vector3(1, 0, 0),
        Vector3(1, 1, 0),
        Vector3(0, 1, 0),
    ]
    var quad = make_manifold_surface_mesh_and_geometry(quads, qs)
    with assert_raises(contains="triangle"):
        _ = fmm_distance(quad, [InitialDistance(quad.mesh().vertex(0))])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
