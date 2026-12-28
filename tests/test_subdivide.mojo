# ===----------------------------------------------------------------------=== #
# mogeometry: tests of subdivision against geometry-central
# (tests/data/subdivide/) and exact answers.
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
    Edge,
    EdgeData,
    Halfedge,
    ManifoldSurfaceMesh,
    MutationManager,
    MutationPolicy,
    Quantity,
    Vector3,
    VertexPositionGeometry,
    catmull_clark_subdivide,
    linear_subdivide,
    loop_subdivide,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/subdivide/reference.txt"
comptime EPS = 2.220446049250313e-16
comptime PI = 3.141592653589793
comptime TOLERANCE = 16.0
"""Roundoffs of the mesh's size (its largest coordinate) for positions."""


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


struct Result(Copyable, Movable):
    var kind: String
    var faces: List[List[Int]]
    var edges: List[Int]
    var positions: List[Vector3]

    def __init__(out self, kind: String):
        self.kind = kind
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
                    var r = Result(String(x[1]))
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


def _canonical(faces: List[List[Int]]) -> List[String]:
    """Each face as text from its smallest vertex, sorted: faces compared
    regardless of their numbering and starting vertex."""
    var out = List[String]()
    for f in faces:
        var start = 0
        for k in range(len(f)):
            if f[k] < f[start]:
                start = k
        var s = String()
        for k in range(len(f)):
            s += String(f[(start + k) % len(f)], " ")
        out.append(s^)
    sort(out)
    return out^


def _grid(
    n: Int, m: Int, z: Float64 = 0.0
) -> Tuple[List[List[Int]], List[Vector3]]:
    """A flat triangulated grid, `n` by `m` vertices, spacing 1."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(m):
            ps.append(Vector3(Float64(i), Float64(j), z))
    for i in range(n - 1):
        for j in range(m - 1):
            var a = i * m + j
            if (i + j) % 2 == 0:
                faces.append([a, a + m, a + m + 1])
                faces.append([a, a + m + 1, a + 1])
            else:
                faces.append([a, a + m, a + 1])
                faces.append([a + 1, a + m, a + m + 1])
    return (faces^, ps^)


def _quad_grid(
    n: Int, m: Int, heights: List[Float64]
) raises -> VertexPositionGeometry:
    """A quad grid, `n` by `m` vertices at `(i, j, heights[i*m + j])`."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(m):
            ps.append(Vector3(Float64(i), Float64(j), heights[i * m + j]))
    for i in range(n - 1):
        for j in range(m - 1):
            var a = i * m + j
            faces.append([a, a + m, a + m + 1, a + 1])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def _polar(first: Int, last: Int, m: Int) raises -> VertexPositionGeometry:
    """Triangles between rings `first` and `last` of a wavy polar grid with
    `m` vertices a ring (ring 0 the center), numbered from ring `first`."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    var lo = first
    if first == 0:
        ps.append(Vector3(0, 0, 0.2))
        lo = 1
        for k in range(m):
            faces.append([0, 1 + k, 1 + (k + 1) % m])
    var base = 1 if first == 0 else 0
    for r in range(lo, last + 1):
        for k in range(m):
            var a = 2 * PI * (Float64(k) + 0.2 * Float64(r % 2)) / Float64(m)
            var radius = Float64(r) * (1.0 + 0.1 * sin(3.0 * a))
            ps.append(
                Vector3(
                    radius * cos(a),
                    radius * sin(a),
                    0.3 * sin(Float64(r) + 2.0 * a),
                )
            )
    for r in range(lo, last):
        var inner = base + (r - lo) * m
        var outer = inner + m
        for k in range(m):
            var k1 = (k + 1) % m
            faces.append([inner + k, outer + k, outer + k1])
            faces.append([inner + k, outer + k1, inner + k1])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def _boundary_points(mut geom: VertexPositionGeometry) raises -> List[Vector3]:
    var ps = _positions(geom)
    var out = List[Vector3]()
    for v in geom.mesh().vertices():
        if geom.mesh().is_boundary(v):
            out.append(ps[v.index()])
    return out^


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #


def test_matches_geometry_central() raises:
    for c in _cases():
        var loop_faces = List[List[Int]]()
        var triangular = False
        for r in c.results:
            var geom = _geometry(c)
            match r.kind:
                case "linear":
                    triangular = geom.mesh().is_triangular()
                    linear_subdivide(geom)
                case "catmull_clark":
                    catmull_clark_subdivide(geom)
                case "loop":
                    loop_subdivide(geom)
                case "loop_gc":
                    # geometry-central's own Loop subdivision of a closed mesh:
                    # the same triangles, labeled otherwise (its single flips)
                    assert_true(_canonical(r.faces) == _canonical(loop_faces))
                    print(c.name, r.kind, "same triangles")
                    continue
                case _:
                    raise Error(t"unknown result {r.kind}")
            ref mesh = geom.mesh()
            assert_true(mesh.get_face_vertex_list() == r.faces)
            assert_true(_edges(mesh) == r.edges)
            var worst = _worst(_positions(geom), r.positions)
            print(c.name, r.kind, "worst", worst, "roundoffs")
            assert_true(worst <= TOLERANCE)
            if r.kind == "loop":
                loop_faces = r.faces.copy()
        if not triangular:
            var geom = _geometry(c)
            with assert_raises(
                check=lambda (e: GeometryError): e.kind == .unsupported
            ):
                loop_subdivide(geom)


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _spline_weight(odd: Int, k: Int) -> Float64:
    """The cubic B-spline's refinement weight of the control point `k`
    away (rounded down) from a new point, even or odd."""
    if odd == 0:
        return 0.75 if k == 0 else (0.125 if k == -1 or k == 1 else 0.0)
    return 0.5 if k == 0 or k == 1 else 0.0


def test_catmull_clark_is_the_bicubic_b_spline() raises:
    # On a regular quad grid, away from the boundary, Catmull-Clark is the
    # bicubic B-spline's refinement: x and y are kept linear and z is the
    # tensor product of the cubic B-spline's rules (geometry-central's
    # differs: an edge point of this grid at 1.625 instead of 1.3125)
    var n = 7
    var m = 6
    var heights = List[Float64]()
    for i in range(n):
        for j in range(m):
            heights.append(Float64((i * 7 + j * 3) % 5) + 0.1 * Float64(i * j))
    var geom = _quad_grid(n, m, heights)
    catmull_clark_subdivide(geom)
    var checked = 0
    for p in _positions(geom):
        var i2 = Int(round(2 * p.x))
        var j2 = Int(round(2 * p.y))
        if i2 < 1 or i2 > 2 * n - 3 or j2 < 1 or j2 > 2 * m - 3:
            continue  # on the boundary
        assert_almost_equal(p.x, Float64(i2) / 2, atol=1e-14, rtol=0)
        assert_almost_equal(p.y, Float64(j2) / 2, atol=1e-14, rtol=0)
        var z = 0.0
        for a in range(-1, 3):
            for b in range(-1, 3):
                var w = _spline_weight(i2 % 2, a) * _spline_weight(j2 % 2, b)
                if w != 0.0:
                    z += w * heights[(i2 // 2 + a) * m + j2 // 2 + b]
        assert_almost_equal(p.z, z, atol=1e-14, rtol=0)
        checked += 1
    assert_equal(checked, (2 * n - 3) * (2 * m - 3))


def test_loop_is_the_box_spline() raises:
    # On a regular triangle grid (every interior vertex of degree 6), Loop
    # subdivision is the quartic box spline's refinement: 5/8 and 1/16 at
    # a vertex, 3/8 and 1/8 at an edge
    var grid = _grid(7, 7)
    var faces = grid[0].copy()
    var ps = grid[1].copy()
    for i in range(len(ps)):
        ps[i].z = Float64((i * 5) % 7) * 0.25
    # every quad split along the same diagonal, so each interior vertex
    # has six neighbors
    faces.clear()
    for i in range(6):
        for j in range(6):
            var a = i * 7 + j
            faces.append([a, a + 7, a + 8])
            faces.append([a, a + 8, a + 1])
    var geom = make_manifold_surface_mesh_and_geometry(faces, ps)
    loop_subdivide(geom)
    var out = _positions(geom)
    for i in range(1, 6):
        for j in range(1, 6):
            var v = i * 7 + j
            var z = 5.0 / 8.0 * ps[v].z
            for d in [-8, -7, -1, 1, 7, 8]:
                z += 1.0 / 16.0 * ps[v + d].z
            assert_almost_equal(out[v].z, z, atol=1e-14, rtol=0)
            assert_almost_equal(out[v].x, ps[v].x, atol=1e-14, rtol=0)


def _moved(p: Vector3) -> Vector3:
    return Vector3(
        2.0 * p.x - 0.5 * p.y + 3.0,
        0.3 * p.x + 1.5 * p.y - 0.2 * p.z - 1.0,
        p.z * 0.7 + p.x * 0.1 + 4.0,
    )


def test_affine_invariance() raises:
    # Every rule is an affine combination, so subdividing a moved mesh
    # gives the moved subdivision
    for kind in range(3):
        var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
        var faces = geom.mesh().get_face_vertex_list()
        var ps = _positions(geom)
        var shifted = List[Vector3]()
        for p in ps:
            shifted.append(_moved(p))
        var other = make_manifold_surface_mesh_and_geometry(faces, shifted)
        match kind:
            case 0:
                linear_subdivide(geom)
                linear_subdivide(other)
            case 1:
                catmull_clark_subdivide(geom)
                catmull_clark_subdivide(other)
            case _:
                loop_subdivide(geom)
                loop_subdivide(other)
        var expected = List[Vector3]()
        for p in _positions(geom):
            expected.append(_moved(p))
        assert_true(_worst(_positions(other), expected) < 64.0)


def test_shared_boundary_loop() raises:
    # A disk and the annulus around it share a boundary loop; subdivided
    # apart, they still share it (the boundary rules see only the loop)
    for kind in range(2):
        var disk = _polar(0, 2, 9)
        var annulus = _polar(2, 4, 9)
        if kind == 0:
            loop_subdivide(disk)
            loop_subdivide(annulus)
        else:
            catmull_clark_subdivide(disk)
            catmull_clark_subdivide(annulus)
        var inner = _boundary_points(disk)
        var outer = _boundary_points(annulus)
        assert_equal(len(inner), 18)
        assert_equal(len(outer), 36)
        for p in inner:
            var best = 1e300
            for q in outer:
                best = min(best, (p - q).norm())
            assert_true(best < 1e-14)


def test_straight_boundary_stays_straight() raises:
    # On a flat grid the boundary vertices between corners stay on their
    # side (geometry-central's Loop pulls them inward)
    for kind in range(2):
        var grid = _grid(6, 5)
        var geom = make_manifold_surface_mesh_and_geometry(grid[0], grid[1])
        if kind == 0:
            loop_subdivide(geom)
        else:
            catmull_clark_subdivide(geom)
        var n_on_sides = 0
        for p in _boundary_points(geom):
            var near_x = min(p.x, 5.0 - p.x)
            var near_y = min(p.y, 4.0 - p.y)
            if near_x > 0.75 or near_y > 0.75:  # not beside a corner
                assert_true(near_x == 0.0 or near_y == 0.0)
                n_on_sides += 1
        assert_true(n_on_sides > 20)


def test_counts() raises:
    # Loop: V + E vertices, 4F triangles; quads: V + E + F vertices, one quad
    # per face corner; the Euler characteristic kept
    for name in ["tests/meshes/bob_small.ply", "tests/meshes/spot.ply"]:
        var geom = read_manifold_surface_mesh(name)
        var nv = geom.mesh().n_vertices()
        var ne = geom.mesh().n_edges()
        var nf = geom.mesh().n_faces()
        var chi = geom.mesh().euler_characteristic()
        loop_subdivide(geom)
        assert_equal(geom.mesh().n_vertices(), nv + ne)
        assert_equal(geom.mesh().n_faces(), 4 * nf)
        assert_true(geom.mesh().is_triangular())
        assert_equal(geom.mesh().euler_characteristic(), chi)
        nv = geom.mesh().n_vertices()
        ne = geom.mesh().n_edges()
        nf = geom.mesh().n_faces()
        catmull_clark_subdivide(geom)
        assert_equal(geom.mesh().n_vertices(), nv + ne + nf)
        assert_equal(geom.mesh().n_faces(), 3 * nf)
        for f in geom.mesh().faces():
            assert_equal(geom.mesh().degree(f), 4)
        assert_equal(geom.mesh().euler_characteristic(), chi)
        assert_true(geom.mesh().is_compressed())
        geom.mesh().validate_connectivity()


def test_linear_keeps_the_surface() raises:
    # Linear subdivision keeps the original vertices bit for bit, and a flat
    # mesh's area
    var grid = _grid(5, 4, 0.5)
    var geom = make_manifold_surface_mesh_and_geometry(grid[0], grid[1])
    linear_subdivide(geom)
    var ps = _positions(geom)
    for i in range(len(grid[1])):
        assert_true(ps[i] == grid[1][i])
    geom.require[Quantity.FACE_AREAS]()
    var area = 0.0
    for f in geom.mesh().faces():
        area += geom.face_areas()[f]
    assert_almost_equal(area, 12.0, atol=1e-13, rtol=0)


def _interior_edge(mesh: ManifoldSurfaceMesh) raises -> Edge:
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        if not mesh.is_boundary(mesh.tail_vertex(h)) and not mesh.is_boundary(
            mesh.tip_vertex(h)
        ):
            return e
    raise Error("no interior edge")


def test_uncompressed_input() raises:
    # A mesh with dead elements subdivides as it does compressed
    var grid = _grid(6, 5)
    for kind in range(3):
        var geom = make_manifold_surface_mesh_and_geometry(grid[0], grid[1])
        var copy = make_manifold_surface_mesh_and_geometry(grid[0], grid[1])
        var e = _interior_edge(geom.mesh())
        if kind == 2:
            # a collapse kills a vertex, two faces, and three edges
            _ = geom.mesh_mut().collapse_edge_triangular(e)
            _ = copy.mesh_mut().collapse_edge_triangular(e)
        else:
            # a removed edge kills a face and an edge
            _ = geom.mesh_mut().remove_edge(e)
            _ = copy.mesh_mut().remove_edge(e)
        copy.mesh_mut().compress()
        assert_true(not geom.mesh().is_compressed())
        match kind:
            case 0:
                linear_subdivide(geom)
                linear_subdivide(copy)
            case 1:
                catmull_clark_subdivide(geom)
                catmull_clark_subdivide(copy)
            case _:
                loop_subdivide(geom)
                loop_subdivide(copy)
        assert_true(
            geom.mesh().get_face_vertex_list()
            == copy.mesh().get_face_vertex_list()
        )
        assert_true(_edges(geom.mesh()) == _edges(copy.mesh()))
        assert_true(_positions(geom) == _positions(copy))


struct _Count(MutationPolicy):
    var splits: Int
    var flips: Int

    def __init__(out self):
        self.splits = 0
        self.flips = 0

    def after_edge_split(
        mut self,
        mesh: ManifoldSurfaceMesh,
        he1: Halfedge,
        he2: Halfedge,
        t: Float64,
    ) raises:
        self.splits += 1

    def after_edge_flip(mut self, mesh: ManifoldSurfaceMesh, e: Edge) raises:
        self.flips += 1


def test_loop_through_a_manager() raises:
    # The policy sees a split per edge and a flip per triangle (of each
    # triangle's three inner edges, one was flipped from an old vertex)
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var ne = geom.mesh().n_edges()
    var nf = geom.mesh().n_faces()
    var mm = MutationManager(_Count())
    loop_subdivide(geom, mm)
    assert_equal(mm.policy.splits, ne)
    assert_equal(mm.policy.flips, nf)

    # An edge that may not be split stops it
    var other = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var splittable = EdgeData[Bool](other.mesh(), True)
    splittable[Edge(7)] = False
    var constrained = MutationManager()
    constrained.set_splittable_edges(splittable^)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        loop_subdivide(other, constrained)


def test_errors_and_symmetry() raises:
    var cube = make_manifold_surface_mesh_and_geometry(
        [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ],
        [
            Vector3(0, 0, 0),
            Vector3(1, 0, 0),
            Vector3(1, 1, 0),
            Vector3(0, 1, 0),
            Vector3(0, 0, 1),
            Vector3(1, 0, 1),
            Vector3(1, 1, 1),
            Vector3(0, 1, 1),
        ],
    )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        loop_subdivide(cube)
    # The cube, Catmull-Clark subdivided twice, keeps its center
    catmull_clark_subdivide(cube)
    catmull_clark_subdivide(cube)
    var ps = _positions(cube)
    var center = Vector3.zero()
    for p in ps:
        center += p
    center = center / Float64(len(ps))
    assert_almost_equal(center.x, 0.5, atol=1e-15, rtol=0)
    assert_almost_equal(center.y, 0.5, atol=1e-15, rtol=0)
    assert_almost_equal(center.z, 0.5, atol=1e-15, rtol=0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
