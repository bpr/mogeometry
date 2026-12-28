# ===----------------------------------------------------------------------=== #
# mogeometry: tests of quadric error simplification against geometry-central
# (tests/data/quadric_error_simplification/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import cos, sin
from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
)

from mogeometry import (
    EdgeData,
    ManifoldSurfaceMesh,
    MutationManager,
    MutationPolicy,
    Quadric,
    Quantity,
    Vector3,
    Vertex,
    VertexPositionGeometry,
    make_manifold_surface_mesh_and_geometry,
    quadric_error_simplify,
    read_manifold_surface_mesh,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/quadric_error_simplification/reference.txt"
comptime EPS = 2.220446049250313e-16
comptime PI = 3.141592653589793
comptime TOLERANCE = 4096.0
"""Roundoffs of the mesh's size (its largest coordinate) for positions: each
is a least-cost point, a solve with eigenvalues down to 1e-6 of the largest
(observed 412, on the wavy sheet)."""


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


struct Result(Copyable, Movable):
    var tol: Float64
    var faces: List[List[Int]]
    var edges: List[Int]
    var positions: List[Vector3]

    def __init__(out self, tol: Float64):
        self.tol = tol
        self.faces = List[List[Int]]()
        self.edges = List[Int]()
        self.positions = List[Vector3]()


struct MeshCase(Copyable, Movable):
    var name: String
    var file: String
    var faces: List[List[Int]]
    var positions: List[Vector3]
    var results: List[Result]

    def __init__(out self, name: String):
        self.name = name
        self.file = String()
        self.faces = List[List[Int]]()
        self.positions = List[Vector3]()
        self.results = List[Result]()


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
                    c.positions = _positions_of(String(lines[i - 1]))
                case "result":
                    var r = Result(_bits(x[1]))
                    while True:
                        var y = List(lines[i].split(" "))
                        i += 1
                        match y[0]:
                            case "done":
                                break
                            case "faces":
                                for _ in range(atol(y[1])):
                                    var z = List(lines[i].split(" "))
                                    i += 1
                                    var face = List[Int]()
                                    for k in range(1, len(z)):
                                        face.append(atol(z[k]))
                                    r.faces.append(face^)
                            case "edges":
                                for k in range(atol(y[1])):
                                    r.edges.append(atol(y[2 + k]))
                            case "positions":
                                r.positions = _positions_of(
                                    String(lines[i - 1])
                                )
                            case _:
                                raise Error(t"unexpected line: {y[0]}")
                    c.results.append(r^)
                case _:
                    raise Error(t"unexpected line: {x[0]}")
        out.append(c^)
    return out^


def _positions_of(line: String) raises -> List[Vector3]:
    var words = List(line.split(" "))
    var out = List[Vector3]()
    for k in range(atol(words[1]) // 3):
        out.append(
            Vector3(
                _bits(words[2 + 3 * k]),
                _bits(words[3 + 3 * k]),
                _bits(words[4 + 3 * k]),
            )
        )
    return out^


def _geometry(c: MeshCase) raises -> VertexPositionGeometry:
    if c.file:
        return read_manifold_surface_mesh(c.file)
    return make_manifold_surface_mesh_and_geometry(c.faces, c.positions)


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


def _positions(mut geom: VertexPositionGeometry) raises -> List[Vector3]:
    """The positions by vertex index (the mesh compressed)."""
    geom.require[Quantity.VERTEX_POSITIONS]()
    var out = List[Vector3]()
    for v in geom.mesh().vertices():
        out.append(geom.vertex_positions()[v])
    geom.unrequire[Quantity.VERTEX_POSITIONS]()
    return out^


def _edges(mesh: ManifoldSurfaceMesh) -> List[Int]:
    var out = List[Int]()
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        out.append(mesh.tail_vertex(h).index())
        out.append(mesh.tip_vertex(h).index())
    return out^


def _size(points: List[Vector3]) -> Float64:
    var s = 1.0
    for p in points:
        s = max(s, abs(p.x), abs(p.y), abs(p.z))
    return s


def _worst(a: List[Vector3], b: List[Vector3]) raises -> Float64:
    """The largest coordinate difference, in roundoffs of the larger size."""
    assert_equal(len(a), len(b))
    var worst = 0.0
    for i in range(len(a)):
        var d = a[i] - b[i]
        worst = max(worst, abs(d.x), abs(d.y), abs(d.z))
    return worst / (EPS * max(_size(a), _size(b)))


# ===----------------------------------------------------------------------=== #
# Tests
# ===----------------------------------------------------------------------=== #


def _grid(
    n: Int, x0: Float64, y0: Float64, z: Float64
) raises -> VertexPositionGeometry:
    """A flat unit square at `(x0, y0, z)`, `n` by `n` vertices, jittered
    inside (the sides straight)."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(n):
            var x = Float64(i) / Float64(n - 1)
            var y = Float64(j) / Float64(n - 1)
            if i != 0 and i != n - 1 and j != 0 and j != n - 1:
                x += (
                    0.2
                    * sin(7.1 * Float64(i) + 3.3 * Float64(j))
                    / Float64(n - 1)
                )
                y += (
                    0.2
                    * cos(5.3 * Float64(i) + 2.9 * Float64(j))
                    / Float64(n - 1)
                )
            ps.append(Vector3(x0 + x, y0 + y, z))
    for i in range(n - 1):
        for j in range(n - 1):
            var a = i * n + j
            faces.append([a, a + n, a + n + 1])
            faces.append([a, a + n + 1, a + 1])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def _cube(n: Int) raises -> VertexPositionGeometry:
    """The unit cube's surface, each side an `n` by `n` grid of triangle
    pairs."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    var index = Dict[String, Int]()

    def vertex(
        p: Vector3, mut ps: List[Vector3], mut index: Dict[String, Int]
    ) raises -> Int:
        var key = String(p.x, ",", p.y, ",", p.z)
        if key in index:
            return index[key]
        index[key] = len(ps)
        ps.append(p)
        return len(ps) - 1

    # each side: an origin and two directions, ordered for an outward normal
    var sides = List[Tuple[Vector3, Vector3, Vector3]]()
    sides.append((Vector3(0, 0, 0), Vector3(0, 1, 0), Vector3(1, 0, 0)))
    sides.append((Vector3(0, 0, 1), Vector3(1, 0, 0), Vector3(0, 1, 0)))
    sides.append((Vector3(0, 0, 0), Vector3(1, 0, 0), Vector3(0, 0, 1)))
    sides.append((Vector3(0, 1, 0), Vector3(0, 0, 1), Vector3(1, 0, 0)))
    sides.append((Vector3(0, 0, 0), Vector3(0, 0, 1), Vector3(0, 1, 0)))
    sides.append((Vector3(1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, 1)))
    for s in sides:
        var o = s[0]
        var u = s[1]
        var w = s[2]
        for i in range(n):
            for j in range(n):
                var a = vertex(
                    o
                    + (Float64(i) / Float64(n)) * u
                    + (Float64(j) / Float64(n)) * w,
                    ps,
                    index,
                )
                var b = vertex(
                    o
                    + (Float64(i + 1) / Float64(n)) * u
                    + (Float64(j) / Float64(n)) * w,
                    ps,
                    index,
                )
                var c = vertex(
                    o
                    + (Float64(i + 1) / Float64(n)) * u
                    + (Float64(j + 1) / Float64(n)) * w,
                    ps,
                    index,
                )
                var d = vertex(
                    o
                    + (Float64(i) / Float64(n)) * u
                    + (Float64(j + 1) / Float64(n)) * w,
                    ps,
                    index,
                )
                faces.append([a, b, c])
                faces.append([a, c, d])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def _area(geom: VertexPositionGeometry) -> Float64:
    var a = 0.0
    for f in geom.mesh().faces():
        a += geom.face_area(f)
    return a


def _min_normal_dot(geom: VertexPositionGeometry) -> Float64:
    """The smallest dot product of the normals across an interior edge."""
    ref mesh = geom.mesh()
    var lowest = 1.0
    for e in mesh.edges():
        if mesh.is_boundary(e):
            continue
        var h = mesh.halfedge(e)
        lowest = min(
            lowest,
            geom.face_normal(mesh.face(h)).dot(
                geom.face_normal(mesh.face(mesh.twin(h)))
            ),
        )
    return lowest


# ===----------------------------------------------------------------------=== #
# Tests
# ===----------------------------------------------------------------------=== #


def test_matches_geometry_central() raises:
    var worst = 0.0
    for c in _cases():
        for r in c.results:
            var geom = _geometry(c)
            quadric_error_simplify(geom, r.tol)
            var label = String(c.name, " ", r.tol)
            assert_equal(geom.mesh().get_face_vertex_list(), r.faces, label)
            assert_equal(_edges(geom.mesh()), r.edges, label)
            var d = _worst(_positions(geom), r.positions)
            worst = max(worst, d)
            assert_true(d <= TOLERANCE, String(t"{label}: {d}"))
    print("worst position difference (roundoffs):", worst)


def test_quadric() raises:
    # A plane's quadric is the squared distance to it; the least-cost point
    # of three planes is their intersection, of two the point of their line
    # nearest the given one, of one its projection
    var n = Vector3(1, 2, 2) / 3.0
    var plane = Quadric(n, -1.0)  # n . x = 1
    var x = Vector3(0.3, -0.7, 2.0)
    assert_almost_equal(
        plane.cost(x), (n.dot(x) - 1.0) ** 2, atol=1e-15, rtol=0
    )
    var p = plane.optimal_point(x)
    assert_almost_equal(n.dot(p), 1.0, atol=1e-15, rtol=0)
    var along = p - x
    assert_almost_equal(along.cross(n).norm(), 0.0, atol=1e-15, rtol=0)

    var xy = Quadric(Vector3(0, 0, 1), -0.5) + Quadric(Vector3(1, 0, 0), -3.0)
    var q = xy.optimal_point(Vector3(1, 2, 3))
    assert_almost_equal(q.x, 3.0, atol=1e-15, rtol=0)
    assert_almost_equal(q.y, 2.0, atol=1e-15, rtol=0)
    assert_almost_equal(q.z, 0.5, atol=1e-15, rtol=0)

    var three = xy + Quadric(Vector3(0, 1, 0), 4.0)
    var r = three.optimal_point(Vector3(10, 10, 10))
    assert_almost_equal(r.x, 3.0, atol=1e-14, rtol=0)
    assert_almost_equal(r.y, -4.0, atol=1e-14, rtol=0)
    assert_almost_equal(r.z, 0.5, atol=1e-14, rtol=0)
    assert_almost_equal(three.cost(r), 0.0, atol=1e-13, rtol=0)

    # rotated: the same through the Jacobi iteration
    var a = Vector3(1, 1, 0) / Vector3(1, 1, 0).norm()
    var b = Vector3(-1, 1, 1) / Vector3(-1, 1, 1).norm()
    var c = a.cross(b)
    var rotated = Quadric(a, -1.0) + Quadric(b, -2.0) + Quadric(c, 0.5)
    var s = rotated.optimal_point(Vector3.zero())
    assert_almost_equal(s.dot(a), 1.0, atol=1e-14, rtol=0)
    assert_almost_equal(s.dot(b), 2.0, atol=1e-14, rtol=0)
    assert_almost_equal(s.dot(c), -0.5, atol=1e-14, rtol=0)
    var line = Quadric(a, -1.0) + Quadric(b, -2.0)
    var t = line.optimal_point(5.0 * c)
    assert_almost_equal(t.dot(a), 1.0, atol=1e-14, rtol=0)
    assert_almost_equal(t.dot(b), 2.0, atol=1e-14, rtol=0)
    assert_almost_equal(t.dot(c), 5.0, atol=1e-14, rtol=0)


def test_flat_square_keeps_its_shape() raises:
    # A flat square away from the origin simplifies to a few triangles with
    # its corners, plane, and area (geometry-central's ends as one triangle
    # reaching (0, 0, 0.5))
    var geom = _grid(9, 3.0, 2.0, 0.5)
    quadric_error_simplify(geom, 1e-6)
    var ps = _positions(geom)
    assert_true(geom.mesh().n_faces() <= 8, String(geom.mesh().n_faces()))
    var corners = 0
    for p in ps:
        assert_equal(p.z, 0.5)
        assert_true(
            abs(p.x - 3.0) < 1e-14
            or abs(p.x - 4.0) < 1e-14
            or abs(p.y - 2.0) < 1e-14
            or abs(p.y - 3.0) < 1e-14,
            String(t"off the boundary: {p}"),
        )
        if (abs(p.x - 3.0) < 1e-14 or abs(p.x - 4.0) < 1e-14) and (
            abs(p.y - 2.0) < 1e-14 or abs(p.y - 3.0) < 1e-14
        ):
            corners += 1
    assert_equal(corners, 4)
    assert_almost_equal(_area(geom), 1.0, atol=1e-13, rtol=0)
    geom.mesh().validate_connectivity()


def test_cube_keeps_its_corners() raises:
    # A finely triangulated cube simplifies at a tiny tolerance to the
    # vertices on its edges and corners, its volume's surface unchanged
    var geom = _cube(4)
    quadric_error_simplify(geom, 1e-12)
    var ps = _positions(geom)
    var corners = 0
    for p in ps:
        var on = 0
        for k in range(3):
            var x = [p.x, p.y, p.z][k]
            if abs(x) < 1e-13 or abs(x - 1.0) < 1e-13:
                on += 1
        assert_true(on >= 2, String(t"off the cube's edges: {p}"))
        if on == 3:
            corners += 1
    assert_equal(corners, 8)
    assert_almost_equal(_area(geom), 6.0, atol=1e-12, rtol=0)
    assert_equal(geom.mesh().euler_characteristic(), 2)
    geom.mesh().validate_connectivity()
    print("cube: ", geom.mesh().n_vertices(), "vertices")


def test_open_boundary_stays() raises:
    # A boundary vertex costs its squared distance from the boundary's
    # lines, so the boundary moves at most about sqrt(tol)
    # (geometry-central's wavy sheet lost 6% of its width at 1e-4)
    for c in _cases():
        if c.name != "wavy_grid":
            continue
        var geom = _geometry(c)
        var before = _positions(geom)
        quadric_error_simplify(geom, 1e-4)
        var after = _positions(geom)
        var lo_b = Vector3(1e300, 1e300, 1e300)
        var hi_b = -lo_b
        var lo_a = lo_b
        var hi_a = hi_b
        for p in before:
            lo_b = Vector3(min(lo_b.x, p.x), min(lo_b.y, p.y), 0)
            hi_b = Vector3(max(hi_b.x, p.x), max(hi_b.y, p.y), 0)
        for p in after:
            lo_a = Vector3(min(lo_a.x, p.x), min(lo_a.y, p.y), 0)
            hi_a = Vector3(max(hi_a.x, p.x), max(hi_a.y, p.y), 0)
        for d in [lo_a - lo_b, hi_a - hi_b]:
            assert_true(abs(d.x) < 0.01 and abs(d.y) < 0.01, String(d))


def test_no_folds() raises:
    # Collapses that turn a face over are refused: spot keeps its surface
    # unfolded (geometry-central's, at 0.05, has faces at 166 degrees to
    # their neighbors; spot's own sharpest edge is 77)
    var geom = read_manifold_surface_mesh("tests/meshes/spot.ply")
    quadric_error_simplify(geom, 0.01)
    var lowest = _min_normal_dot(geom)
    assert_true(lowest > -0.5, String(lowest))
    assert_equal(geom.mesh().euler_characteristic(), 2)
    geom.mesh().validate_connectivity()


def test_scale_invariance() raises:
    # Scaling by a power of two (and the tolerance by its square) scales
    # the result exactly (geometry-central's staleness test is absolute:
    # spot at 1e-3 simplified to 466 vertices, at 1 to 1180)
    var base = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var base_ps = _positions(base)
    quadric_error_simplify(base, 1e-3)
    var base_faces = base.mesh().get_face_vertex_list()
    var base_after = _positions(base)
    for k in [-10, 10]:
        var scale = 2.0 ** Float64(k)
        var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
        ref pos = geom.vertex_positions_mut()
        for i in range(len(base_ps)):
            pos[Vertex(i)] = scale * base_ps[i]
        quadric_error_simplify(geom, 1e-3 * scale * scale)
        assert_equal(geom.mesh().get_face_vertex_list(), base_faces)
        var ps = _positions(geom)
        for i in range(len(ps)):
            assert_true(ps[i] == scale * base_after[i])


struct _Count(MutationPolicy):
    var collapses: Int

    def __init__(out self):
        self.collapses = 0

    def after_edge_collapse(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, t: Float64
    ) raises:
        self.collapses += 1


def test_through_a_manager() raises:
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var n = geom.mesh().n_vertices()
    var mm = MutationManager(_Count())
    quadric_error_simplify(geom, 1e-3, mm)
    assert_true(mm.policy.collapses > 0)
    assert_equal(geom.mesh().n_vertices(), n - mm.policy.collapses)

    var other = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var faces = other.mesh().get_face_vertex_list()
    var frozen = MutationManager()
    frozen.set_collapsible_edges(EdgeData[Bool](other.mesh(), False), False)
    quadric_error_simplify(other, 1.0, frozen)
    assert_equal(other.mesh().get_face_vertex_list(), faces)


def test_errors() raises:
    var quads = make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2, 3]],
        [
            Vector3(0, 0, 0),
            Vector3(1, 0, 0),
            Vector3(1, 1, 0),
            Vector3(0, 1, 0),
        ],
    )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        quadric_error_simplify(quads)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
