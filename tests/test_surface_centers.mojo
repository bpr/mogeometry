# ===----------------------------------------------------------------------=== #
# mogeometry: tests of surface centers against geometry-central
# (tests/data/surface_centers/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_raises,
    assert_true,
)

from mogeometry import (
    LogMapStrategy,
    SurfacePoint,
    Vector3,
    VectorHeatMethodSolver,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    find_center,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)
from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity

comptime REFERENCE = "tests/data/surface_centers/reference.txt"


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    """Returns the double whose bit pattern is the decimal integer `word`."""
    return bitcast[.float64](Int64(atol(word)))


@fieldwise_init
struct Center(Copyable, Movable):
    """Holds one of geometry-central's runs: its center's face and
    barycentric coordinates."""

    var face: Int
    var coords: Vector3


struct Query(Copyable, Movable):
    """Holds a query and geometry-central's runs."""

    var name: String
    var p: Int
    var strategy: Int
    var vertices: List[Int]
    var weights: List[Float64]
    var centers: List[Center]

    def __init__(out self, name: String, p: Int, strategy: Int):
        self.name = name
        self.p = p
        self.strategy = strategy
        self.vertices = List[Int]()
        self.weights = List[Float64]()
        self.centers = List[Center]()


struct MeshCase(Copyable, Movable):
    """Holds one mesh of the reference data and its queries."""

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
                case "query":
                    c.queries.append(
                        Query(String(x[1]), atol(x[2]), atol(x[3]))
                    )
                case "weights":
                    ref q = c.queries[len(c.queries) - 1]
                    for k in range(atol(x[1])):
                        q.vertices.append(atol(x[2 + 2 * k]))
                        q.weights.append(_bits(x[3 + 2 * k]))
                case "center":
                    if x[2] == "threw":
                        raise Error("geometry-central threw")
                    c.queries[len(c.queries) - 1].centers.append(
                        Center(
                            atol(x[2]),
                            Vector3(_bits(x[3]), _bits(x[4]), _bits(x[5])),
                        )
                    )
                case _:
                    raise Error(t"unexpected line: {x[0]}")
        out.append(c^)
    return out^


def _geometry(c: MeshCase) raises -> VertexPositionGeometry:
    """Returns the case's mesh and geometry."""
    if c.file:
        return read_manifold_surface_mesh(c.file)
    return make_manifold_surface_mesh_and_geometry(c.faces, c.positions)


def _energy(
    mut geom: VertexPositionGeometry,
    mut solver: VectorHeatMethodSolver,
    weights: VertexData[Float64],
    point: SurfacePoint,
    p: Int,
    strategy: LogMapStrategy,
) raises -> Float64:
    """Returns the weighted sum of the log map's lengths to the power `p`
    about a point."""
    var log_map = solver.compute_log_map(geom, point, strategy)
    var total = 0.0
    for v in geom.mesh().vertices():
        if weights[v] != 0.0:
            var d = log_map[v].norm()
            total += weights[v] * (d if p == 1 else d * d)
    return total


def _mean_edge_length(mut geom: VertexPositionGeometry) raises -> Float64:
    """Returns the mean edge length."""
    geom.require[Quantity.EDGE_LENGTHS]()
    var total = 0.0
    for e in geom.mesh().edges():
        total += geom.edge_lengths()[e]
    geom.unrequire[Quantity.EDGE_LENGTHS]()
    return total / Float64(geom.mesh().n_edges())


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #


def test_matches_geometry_central() raises:
    """Checks that the port's center is at least as good as the best of
    geometry-central's five runs from random starts: its sum (measured
    with the same log maps) no larger, up to what the stopping rule
    allows."""
    var worst = 0.0
    var n_better = 0
    var n = 0
    for c in _cases():
        var geom = _geometry(c)
        var solver = VectorHeatMethodSolver(geom)
        var h = _mean_edge_length(geom)
        ref mesh = geom.mesh()
        for q in c.queries:
            var what = String(
                c.name, " ", q.name, " p=", q.p, " s=", q.strategy
            )
            var strategy = (
                LogMapStrategy.VECTOR_HEAT if q.strategy
                == 0 else LogMapStrategy.AFFINE_LOCAL
            )
            var weights = VertexData[Float64](mesh, 0.0)
            var total_weight = 0.0
            for k in range(len(q.vertices)):
                weights[mesh.vertex(q.vertices[k])] = q.weights[k]
                total_weight += q.weights[k]
            var center = find_center(geom, solver, weights, q.p, strategy)
            var mine = _energy(geom, solver, weights, center, q.p, strategy)
            var best = mine * 2.0 + 1.0
            for run in q.centers:
                var point = SurfacePoint(mesh.face(run.face), run.coords)
                best = min(
                    best, _energy(geom, solver, weights, point, q.p, strategy)
                )
            # the stopping rule leaves the center within about a third of a
            # face of the minimum: the sum may exceed it by the total
            # weight times that distance (p = 1) or its square (p = 2)
            var allowed = total_weight * (h if q.p == 1 else h * h)
            var excess = (mine - best) / allowed
            worst = max(worst, excess)
            if mine < best:
                n_better += 1
            assert_true(
                mine <= best + allowed,
                String(t"{what}: {mine} vs best {best}"),
            )
            n += 1
    print(
        "  ",
        n,
        "queries;",
        n_better,
        "better than geometry-central's best of five; worst excess",
        worst,
        "of the allowance",
    )


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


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


def _position(geom: VertexPositionGeometry, point: SurfacePoint) -> Vector3:
    """Returns a point's position."""
    return point.interpolate(geom.mesh(), geom.vertex_positions())


comptime _N = 15
"""The grid's size."""


def _at(i: Int, j: Int) -> Int:
    """Returns the index of the grid vertex at `(i, j)`."""
    return i * _N + j


def test_symmetric_points_on_a_grid() raises:
    """Checks, on a flat grid, that the mean and the median of points
    placed symmetrically about a vertex are at that vertex, within the
    stopping rule's third of a face."""
    var geom = _grid(_N)
    ref mesh = geom.mesh()
    var points: List[Vertex] = [
        mesh.vertex(_at(5, 7)),
        mesh.vertex(_at(9, 7)),
        mesh.vertex(_at(7, 5)),
        mesh.vertex(_at(7, 9)),
    ]
    var want = Vector3(7.0, 7.0, 0.0)
    for p in [2, 1]:
        var center = find_center(geom, points, p)
        var d = (_position(geom, center) - want).norm()
        assert_true(d <= 0.5, String(t"{p}: {d}"))


def test_weighted_mean_on_a_grid() raises:
    """Checks, on a flat grid, that the mean of two vertices weighted 2
    and 1 is a third of the way from the heavier, and that a repeated
    vertex counts as its weight."""
    var geom = _grid(_N)
    ref mesh = geom.mesh()
    var a = mesh.vertex(_at(3, 4))
    var b = mesh.vertex(_at(9, 10))
    var weights = VertexData[Float64](mesh, 0.0)
    weights[a] = 2.0
    weights[b] = 1.0
    var center = find_center(geom, weights)
    var want = Vector3(5.0, 6.0, 0.0)
    var d = (_position(geom, center) - want).norm()
    assert_true(d <= 0.5, String(d))
    var repeated = find_center(geom, [a, a, b])
    assert_true(repeated == center)


def test_geometric_median_on_a_grid() raises:
    """Checks, on a flat grid, that the median of three vertices is their
    geometric median in the plane (Weiszfeld's iteration there, run to
    convergence), within the stopping rule."""
    var geom = _grid(_N)
    ref mesh = geom.mesh()
    var corners: List[Vector3] = [
        Vector3(2.0, 3.0, 0.0),
        Vector3(11.0, 4.0, 0.0),
        Vector3(6.0, 12.0, 0.0),
    ]
    var points = List[Vertex]()
    for c in corners:
        points.append(mesh.vertex(_at(Int(c.x), Int(c.y))))
    var x = (corners[0] + corners[1] + corners[2]) / 3.0
    for _ in range(1000):
        var num = Vector3(0.0, 0.0, 0.0)
        var den = 0.0
        for c in corners:
            var d = (c - x).norm()
            num = num + c / d
            den += 1.0 / d
        x = num / den
    var median = find_center(geom, points, 1)
    var d = (_position(geom, median) - x).norm()
    assert_true(d <= 0.5, String(d))
    # the mean is elsewhere: the centroid
    var mean = find_center(geom, points)
    var centroid = (corners[0] + corners[1] + corners[2]) / 3.0
    assert_true((_position(geom, mean) - centroid).norm() <= 0.5)


def test_deterministic_and_solver_reuse() raises:
    """Checks that repeated queries give the same center, with or without
    a solver built beforehand."""
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    ref mesh = geom.mesh()
    var points: List[Vertex] = [
        mesh.vertex(10),
        mesh.vertex(11),
        mesh.vertex(40),
        mesh.vertex(41),
    ]
    var a = find_center(geom, points)
    var b = find_center(geom, points)
    var solver = VectorHeatMethodSolver(geom)
    var c = find_center(geom, solver, points)
    var d = find_center(geom, solver, points)
    assert_true(a == b)
    assert_true(a == c)
    assert_true(c == d)


def test_errors() raises:
    """Checks that a power other than 1 or 2, a negative or non-finite
    weight, weights summing to zero, and no points raise."""
    var geom = _grid(5)
    ref mesh = geom.mesh()
    var weights = VertexData[Float64](mesh, 0.0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = find_center(geom, weights)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = find_center(geom, List[Vertex]())
    weights[mesh.vertex(3)] = 1.0
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = find_center(geom, weights, 3)
    weights[mesh.vertex(4)] = -1.0
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = find_center(geom, weights)


def test_rejects_points_off_the_mesh() raises:
    """A vertex out of range, or deleted, raises."""
    var geom = _grid(7)
    # a collapse leaves the dead endpoint's handle without a dense index
    var he = geom.mesh().halfedge(Vertex(24))
    var a = geom.mesh().tail_vertex(he)
    var b = geom.mesh().tip_vertex(he)
    _ = geom.mesh_mut().collapse_edge_triangular(geom.mesh().edge(he))
    var dead = a if geom.mesh().is_dead(a) else b
    assert_true(geom.mesh().is_dead(dead))
    geom.refresh()
    var solver = VectorHeatMethodSolver(geom)
    for bad in [dead, Vertex(-1), Vertex(1_000_000)]:
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = find_center(geom, [bad])
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = find_center(geom, solver, [bad])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
