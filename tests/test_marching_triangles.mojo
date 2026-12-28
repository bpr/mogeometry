# ===----------------------------------------------------------------------=== #
# mogeometry: tests of marching triangles against geometry-central
# (tests/data/marching_triangles/), its GoogleTest cases, and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import cos, nan, pi, sin
from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_true

from mogeometry import (
    Face,
    ManifoldSurfaceMesh,
    SurfacePoint,
    SurfacePointType,
    Vector3,
    VertexData,
    VertexPositionGeometry,
    make_manifold_surface_mesh_and_geometry,
    marching_triangles,
    read_manifold_surface_mesh,
    shared_face,
)

comptime REFERENCE = "tests/data/marching_triangles/reference.txt"


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    """Returns the double whose bit pattern is the decimal integer `word`."""
    return bitcast[.float64](Int64(atol(word)))


@fieldwise_init
struct Point(Copyable, Equatable, Movable, Writable):
    """Holds a point of a curve as the reference writes it."""

    var kind: String
    """`v` (a vertex) or `e` (an edge)."""
    var index: Int
    """The element's index."""
    var t: Float64
    """The position along the edge (0 for a vertex)."""

    def __eq__(self, other: Self) -> Bool:
        """Returns whether the points are the same, bit for bit."""
        return (
            self.kind == other.kind
            and self.index == other.index
            and bitcast[.int64](self.t) == bitcast[.int64](other.t)
        )

    def write_to(self, mut writer: Some[Writer]):
        """Writes the point."""
        writer.write(self.kind, " ", self.index, " ", self.t)


struct Query(Copyable, Movable):
    """Holds a query and geometry-central's curves."""

    var function: String
    var iso: Float64
    var curves: List[List[Point]]

    def __init__(out self, function: String, iso: Float64):
        self.function = function
        self.iso = iso
        self.curves = List[List[Point]]()


struct MeshCase(Copyable, Movable):
    """Holds one mesh of the reference data, its functions, and queries."""

    var name: String
    var file: String
    var faces: List[List[Int]]
    var positions: List[Vector3]
    var function_names: List[String]
    var functions: List[List[Float64]]
    var queries: List[Query]

    def __init__(out self, name: String):
        self.name = name
        self.file = String()
        self.faces = List[List[Int]]()
        self.positions = List[Vector3]()
        self.function_names = List[String]()
        self.functions = List[List[Float64]]()
        self.queries = List[Query]()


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
                case "function":
                    c.function_names.append(String(x[1]))
                    var values = List[Float64]()
                    for k in range(atol(x[2])):
                        values.append(_bits(x[3 + k]))
                    c.functions.append(values^)
                case "query":
                    var q = Query(String(x[1]), _bits(x[2]))
                    var y = List(lines[i].split(" "))
                    i += 1
                    for _ in range(atol(y[1])):
                        var z = List(lines[i].split(" "))
                        i += 1
                        var curve = List[Point]()
                        var k = 1
                        for _ in range(atol(z[0])):
                            if z[k] == "v":
                                curve.append(Point("v", atol(z[k + 1]), 0.0))
                                k += 2
                            else:
                                curve.append(
                                    Point("e", atol(z[k + 1]), _bits(z[k + 2]))
                                )
                                k += 3
                        q.curves.append(curve^)
                    c.queries.append(q^)
                case _:
                    raise Error(t"unexpected line: {x[0]}")
        out.append(c^)
    return out^


def _geometry(c: MeshCase) raises -> VertexPositionGeometry:
    """Returns the case's mesh and geometry."""
    if c.file:
        return read_manifold_surface_mesh(c.file)
    return make_manifold_surface_mesh_and_geometry(c.faces, c.positions)


def _point(p: SurfacePoint) -> Point:
    """Returns a vertex or edge point in the reference's form."""
    if p.type == SurfacePointType.VERTEX:
        return Point("v", p.vertex.index(), 0.0)
    return Point("e", p.edge.index(), p.t_edge)


def _curves(curves: List[List[SurfacePoint]]) -> List[List[Point]]:
    """Returns the port's curves in the reference's form."""
    var out = List[List[Point]]()
    for c in curves:
        var curve = List[Point]()
        for p in c:
            curve.append(_point(p))
        out.append(curve^)
    return out^


@fieldwise_init
struct Segment(Copyable, Equatable, Movable):
    """Holds an oriented segment of a curve."""

    var start: Point
    var end: Point

    def __eq__(self, other: Self) -> Bool:
        """Returns whether the segments are the same, oriented the same."""
        return self.start == other.start and self.end == other.end


def _segments(curves: List[List[Point]]) -> List[Segment]:
    """Returns every curve's segments, in order."""
    var out = List[Segment]()
    for c in curves:
        for k in range(len(c) - 1):
            out.append(Segment(c[k].copy(), c[k + 1].copy()))
    return out^


def _corrected(segments: List[Segment]) -> List[Segment]:
    """Returns geometry-central's segments with its iso-edge mistakes
    undone: a segment along an edge (between two vertices) is reversed,
    since its `between` along an edge has the wrong sign; then a segment
    repeated is kept once, and a segment together with its reverse (an
    edge the level set only touches) is dropped."""
    var flipped = List[Segment]()
    for s in segments:
        if s.start.kind == "v" and s.end.kind == "v":
            flipped.append(Segment(s.end.copy(), s.start.copy()))
        else:
            flipped.append(s.copy())
    var out = List[Segment]()
    for i in range(len(flipped)):
        ref s = flipped[i]
        var reverse = Segment(s.end.copy(), s.start.copy())
        var repeated = False
        var reversed = False
        for j in range(len(flipped)):
            if j < i and flipped[j] == s:
                repeated = True
            if flipped[j] == reverse:
                reversed = True
        if not repeated and not reversed:
            out.append(s.copy())
    return out^


def _along_edges(segments: List[Segment]) -> Int:
    """Returns the number of segments between two vertices."""
    var n = 0
    for s in segments:
        if s.start.kind == "v" and s.end.kind == "v":
            n += 1
    return n


def _same_segments(a: List[Segment], b: List[Segment]) -> Bool:
    """Returns whether `a` and `b` hold the same segments, as multisets."""
    if len(a) != len(b):
        return False
    var used = List[Bool](length=len(b), fill=False)
    for s in a:
        var found = False
        for j in range(len(b)):
            if not used[j] and b[j] == s:
                used[j] = True
                found = True
                break
        if not found:
            return False
    return True


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #


def test_matches_geometry_central() raises:
    """Checks every query against geometry-central's curves: the same
    curves, point for point and bit for bit, where no segment runs along an
    edge; otherwise the same segments once its iso-edge mistakes are
    undone (`_corrected`)."""
    var n_exact = 0
    var n_fixed = 0
    for c in _cases():
        var geom = _geometry(c)
        ref mesh = geom.mesh()
        for q in c.queries:
            var what = String(c.name, " ", q.function, " ", q.iso)
            var k = 0
            while c.function_names[k] != q.function:
                k += 1
            var u = VertexData[Float64](mesh, 0.0)
            for v in mesh.vertices():
                u[v] = c.functions[k][v.index()]
            var got = _curves(marching_triangles(geom, u, q.iso))
            var theirs = _segments(q.curves)
            if _along_edges(theirs) == 0:
                assert_equal(len(got), len(q.curves), what)
                for i in range(len(got)):
                    assert_equal(len(got[i]), len(q.curves[i]), what)
                    for j in range(len(got[i])):
                        assert_true(
                            got[i][j] == q.curves[i][j],
                            String(t"{what}: {got[i][j]} {q.curves[i][j]}"),
                        )
                n_exact += 1
            else:
                assert_true(
                    _same_segments(_segments(got), _corrected(theirs)), what
                )
                n_fixed += 1
    print(
        "  ",
        n_exact,
        "queries identical;",
        n_fixed,
        "the same once geometry-central's iso-edge segments are corrected",
    )


# ===----------------------------------------------------------------------=== #
# geometry-central's GoogleTest cases
# ===----------------------------------------------------------------------=== #


def _triangle() raises -> VertexPositionGeometry:
    """Returns the right triangle with legs 1 along x and y."""
    return make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2]], [Vector3(0, 0, 0), Vector3(1, 0, 0), Vector3(0, 1, 0)]
    )


def _square() raises -> VertexPositionGeometry:
    """Returns the unit square cut into two triangles along a diagonal."""
    return make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2], [0, 2, 3]],
        [
            Vector3(0, 0, 0),
            Vector3(1, 0, 0),
            Vector3(1, 1, 0),
            Vector3(0, 1, 0),
        ],
    )


def _values(
    mesh: ManifoldSurfaceMesh, xs: List[Float64]
) -> VertexData[Float64]:
    """Returns `xs` as vertex values."""
    var u = VertexData[Float64](mesh, 0.0)
    for i in range(len(xs)):
        u[mesh.vertex(i)] = xs[i]
    return u^


def test_exact_iso_vertex_creates_segment() raises:
    """Checks that a vertex on the iso value and a crossing of the opposite
    edge make one segment (geometry-central's
    `ExactIsoVertexCreatesSegment`)."""
    var geom = _triangle()
    ref mesh = geom.mesh()
    var curves = marching_triangles(geom, _values(mesh, [0.0, 1.0, -1.0]))
    assert_equal(len(curves), 1)
    assert_equal(len(curves[0]), 2)
    var has_vertex = False
    var has_crossing = False
    for p in curves[0]:
        if p.type == SurfacePointType.VERTEX and p.vertex == mesh.vertex(0):
            has_vertex = True
        if p.type == SurfacePointType.EDGE:
            var h = mesh.halfedge(p.edge)
            var a = mesh.vertex(h).index()
            var b = mesh.tip_vertex(h).index()
            if (a == 1 and b == 2) or (a == 2 and b == 1):
                has_crossing = True
                assert_true(abs(p.t_edge - 0.5) <= 1e-12)
    assert_true(has_vertex)
    assert_true(has_crossing)


def test_shared_edge_crossings_stitch_into_one_curve() raises:
    """Checks that the crossings of a shared edge join two faces' segments
    into one curve (geometry-central's
    `SharedEdgeCrossingsStitchIntoOneCurve`)."""
    var geom = _square()
    ref mesh = geom.mesh()
    var a = -0.8929741240814866
    var b = 0.1403065708384703
    var curves = marching_triangles(
        geom, _values(mesh, [a, a, b, b]), -0.891336467690912
    )
    assert_equal(len(curves), 1)
    assert_equal(len(curves[0]), 3)


def test_fully_iso_valued_face_is_skipped() raises:
    """Checks that a face lying wholly on the iso value gives no curve
    (geometry-central's `FullyIsoValuedFaceIsSkipped`)."""
    var geom = _triangle()
    ref mesh = geom.mesh()
    var curves = marching_triangles(geom, _values(mesh, [0.0, 0.0, 0.0]))
    assert_equal(len(curves), 0)


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def test_iso_edges() raises:
    """Checks an edge with both ends on the iso value: one curve along it
    where the level set crosses there, none where it only touches it, one
    at the mesh boundary."""
    var geom = _square()
    ref mesh = geom.mesh()
    # vertices 0 and 2 on the diagonal; 1 below, 3 above
    var crossing = marching_triangles(
        geom, _values(mesh, [0.0, -1.0, 0.0, 1.0])
    )
    assert_equal(len(crossing), 1)
    assert_equal(len(crossing[0]), 2)
    # smaller values on the left: from vertex 2 to 0, with 1 on the left
    assert_true(crossing[0][0] == SurfacePoint(mesh.vertex(2)))
    assert_true(crossing[0][1] == SurfacePoint(mesh.vertex(0)))
    var touching = marching_triangles(geom, _values(mesh, [0.0, 1.0, 0.0, 2.0]))
    assert_equal(len(touching), 0)
    var touching_below = marching_triangles(
        geom, _values(mesh, [0.0, -1.0, 0.0, -2.0])
    )
    assert_equal(len(touching_below), 0)
    # a boundary edge on the iso value: vertices 0 and 1
    var boundary = marching_triangles(geom, _values(mesh, [0.0, 0.0, 1.0, 1.0]))
    assert_equal(len(boundary), 1)
    assert_equal(len(boundary[0]), 2)


def _grid(n: Int) raises -> VertexPositionGeometry:
    """Returns an `n x n` grid of unit squares in the plane, cut into
    triangles along alternating diagonals; vertex `i * n + j` is at
    `(i, j)`."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(n):
            ps.append(Vector3(Float64(i), Float64(j), 0.0))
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
    """Returns a vertex or edge point's position."""
    ref mesh = geom.mesh()
    if p.type == SurfacePointType.VERTEX:
        return geom.vertex_positions()[p.vertex]
    var h = mesh.halfedge(p.edge)
    var a = geom.vertex_positions()[mesh.vertex(h)]
    var b = geom.vertex_positions()[mesh.tip_vertex(h)]
    return a + p.t_edge * (b - a)


def test_circle_on_a_grid() raises:
    """Checks the level set of a linear function's square, the distance
    squared from a point: one closed curve, counterclockwise around the
    point (smaller values inside), each point where the interpolated
    value equals the iso value, consecutive points sharing a face."""
    var n = 12
    var geom = _grid(n)
    ref mesh = geom.mesh()
    var center = Vector3(5.3, 5.6, 0.0)
    var u = VertexData[Float64](mesh, 0.0)
    for v in mesh.vertices():
        u[v] = (geom.vertex_positions()[v] - center).norm2()
    var iso = 9.7
    var curves = marching_triangles(geom, u, iso)
    assert_equal(len(curves), 1)
    ref curve = curves[0]
    assert_true(curve[0] == curve[len(curve) - 1], "closed")
    var area = 0.0
    for k in range(len(curve) - 1):
        var p = _position(geom, curve[k]) - center
        var q = _position(geom, curve[k + 1]) - center
        area += 0.5 * (p.x * q.y - p.y * q.x)
        assert_true(
            shared_face(mesh, curve[k], curve[k + 1]) != Face(), String(k)
        )
    # counterclockwise, and close to the disk's area
    assert_true(area > 0.0, String(area))
    assert_true(abs(area - pi * iso) < 0.1 * pi * iso, String(area))
    for p in curve:
        if p.type == SurfacePointType.EDGE:
            var h = mesh.halfedge(p.edge)
            var value = u[mesh.vertex(h)] + p.t_edge * (
                u[mesh.tip_vertex(h)] - u[mesh.vertex(h)]
            )
            assert_true(abs(value - iso) <= 1e-12, String(value))


def test_reversing_the_function_reverses_the_curves() raises:
    """Checks that negating the function and the iso value gives the same
    curves, each reversed."""
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    ref mesh = geom.mesh()
    var u = VertexData[Float64](mesh, 0.0)
    var w = VertexData[Float64](mesh, 0.0)
    for v in mesh.vertices():
        var p = geom.vertex_positions()[v]
        u[v] = sin(3.0 * p.x) + cos(2.0 * p.y) + p.z
        w[v] = -u[v]
    var a = marching_triangles(geom, u, 0.4)
    var b = marching_triangles(geom, w, -0.4)
    assert_true(len(a) >= 1)
    var segments_a = _segments(_curves(a))
    var segments_b = _segments(_curves(b))
    var reversed_b = List[Segment]()
    for s in segments_b:
        reversed_b.append(Segment(s.end.copy(), s.start.copy()))
    assert_true(_same_segments(segments_a, reversed_b))


def test_values_that_are_not_finite() raises:
    """Checks that faces with a value that is not finite give no segment,
    and the rest of the level set is still traced."""
    var geom = _square()
    ref mesh = geom.mesh()
    # face (0, 2, 3) has a NaN; face (0, 1, 2) is crossed
    var curves = marching_triangles(
        geom, _values(mesh, [-1.0, 1.0, 1.0, nan[.float64]()])
    )
    assert_equal(len(curves), 1)
    assert_equal(len(curves[0]), 2)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
