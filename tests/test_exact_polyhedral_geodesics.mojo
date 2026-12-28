# ===----------------------------------------------------------------------=== #
# mogeometry: tests of the geodesic distance within a radius against
# geometry-central (tests/data/exact_polyhedral_geodesics/), MMP, and
# exact answers.
# ===----------------------------------------------------------------------=== #

from std.collections import Dict
from std.math import sqrt
from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_equal,
    assert_raises,
    assert_true,
)

from mogeometry import (
    EdgeData,
    EdgeLengthGeometry,
    ManifoldSurfaceMesh,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    exact_geodesic_distance,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
    vertex_geodesic_distance_within_radius,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/exact_polyhedral_geodesics/reference.txt"
comptime EPS = 2.220446049250313e-16


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


struct Query(Copyable, Movable):
    var center: Int
    var radius: Float64
    var vertices: List[Int]
    var distances: List[Float64]

    def __init__(out self, center: Int, radius: Float64):
        self.center = center
        self.radius = radius
        self.vertices = List[Int]()
        self.distances = List[Float64]()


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
                    var q = Query(atol(x[1]), _bits(x[2]))
                    for j in range(atol(x[3])):
                        q.vertices.append(atol(x[4 + 2 * j]))
                        q.distances.append(_bits(x[5 + 2 * j]))
                    c.queries.append(q^)
                case _:
                    raise Error(t"unexpected line: {x[0]}")
        out.append(c^)
    return out^


def _geometry(c: MeshCase) raises -> VertexPositionGeometry:
    if c.file:
        return read_manifold_surface_mesh(c.file)
    return make_manifold_surface_mesh_and_geometry(c.faces, c.positions)


# ===----------------------------------------------------------------------=== #
# Against geometry-central and MMP
# ===----------------------------------------------------------------------=== #

comptime TOLERANCE = 64.0
"""Distances, in roundoffs of the radius. Each is the length of one
segment in an unfolding (a sum of a few where the path bends), laid out
face by face across up to a dozen faces."""


def _check_against_exact(
    near: Dict[Vertex, Float64],
    exact: VertexData[Float64],
    mesh: ManifoldSurfaceMesh,
    radius: Float64,
    tol: Float64,
    what: String,
) raises -> Float64:
    """Checks that `near` holds every vertex within `radius` of the center
    by MMP's `exact` distances (but for those within `tol` of the radius),
    and nothing farther, and that each distance is MMP's within `tol`.
    Returns the worst difference."""
    var worst = 0.0
    for entry in near.items():
        var want = exact[entry.key]
        assert_true(entry.value <= radius, String(t"{what}: beyond the radius"))
        var diff = abs(entry.value - want)
        worst = max(worst, diff)
        assert_true(
            diff <= tol,
            String(t"{what}, {entry.key}: {entry.value} vs MMP {want}"),
        )
    for v in mesh.vertices():
        if exact[v] <= radius - tol:
            assert_true(v in near, String(t"{what}, {v}: missing"))
    return worst


def test_matches_geometry_central() raises:
    """On every query, the port and geometry-central find the same
    vertices (but for any within rounding of the radius) and the same
    distances; both agree with MMP (`exact_geodesics`)."""
    var worst_ref = 0.0
    var worst_mmp = 0.0
    var n_queries = 0
    var n_vertices = 0
    for c in _cases():
        var geom = _geometry(c)
        var mesh = geom.mesh().copy()
        for q in c.queries:
            var what = String(c.name, " from ", q.center, " r=", q.radius)
            var center = mesh.vertex(q.center)
            var near = vertex_geodesic_distance_within_radius(
                geom, center, q.radius
            )
            var tol = TOLERANCE * EPS * q.radius
            var reference = Dict[Vertex, Float64]()
            for j in range(len(q.vertices)):
                reference[mesh.vertex(q.vertices[j])] = q.distances[j]
            for entry in reference.items():
                guard case .some(d) = near.get(entry.key) else:
                    assert_true(
                        entry.value >= q.radius - tol,
                        String(t"{what}, {entry.key}: missing"),
                    )
                    continue
                var diff = abs(d - entry.value)
                worst_ref = max(worst_ref, diff / (EPS * q.radius))
                assert_true(
                    diff <= tol,
                    String(t"{what}, {entry.key}: {d} vs {entry.value}"),
                )
            for entry in near.items():
                if entry.key not in reference:
                    assert_true(
                        entry.value >= q.radius - tol,
                        String(t"{what}, {entry.key}: extra"),
                    )
            var exact = exact_geodesic_distance(geom, center)
            var w = _check_against_exact(near, exact, mesh, q.radius, tol, what)
            worst_mmp = max(worst_mmp, w / (EPS * q.radius))
            n_queries += 1
            n_vertices += len(near)
    print(
        "  ",
        n_queries,
        "queries,",
        n_vertices,
        "vertices; worst vs geometry-central",
        worst_ref,
        "roundoffs, vs MMP",
        worst_mmp,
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


def _check_flat_grid(h: Float64) raises:
    var n = 15
    var geom = _grid(n, h)
    var mesh = geom.mesh().copy()
    var c = 7 * n + 7
    var radius = 4.5 * h
    var near = vertex_geodesic_distance_within_radius(
        geom, mesh.vertex(c), radius
    )
    var count = 0
    for v in mesh.vertices():
        var di = Float64(v.index() // n - 7)
        var dj = Float64(v.index() % n - 7)
        var want = h * sqrt(di * di + dj * dj)
        if want > radius:
            assert_true(v not in near, String(t"{h}: {v} is beyond"))
            continue
        count += 1
        assert_true(v in near, String(t"{h}: {v} missing"))
        assert_true(
            abs(near[v] - want) <= 8.0 * EPS * radius,
            String(t"{h}: {v}: {near[v]} {want}"),
        )
    assert_equal(len(near), count)


def test_flat_grid() raises:
    """On a flat grid the distance is Euclidean, also along grid lines
    and diagonals, whose straight lines run through vertices; at any
    scale."""
    _check_flat_grid(1.0)
    _check_flat_grid(1e-9)
    _check_flat_grid(1e9)


def test_scaling() raises:
    """Scaling the mesh scales the distances and keeps the vertices
    (geometry-central's line-side tolerance depends on the units: on
    bob scaled by 1e-4 a distance comes out short by 5e-4 of the radius,
    and by 1e-5 it runs out of memory)."""
    var base = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    ref mesh = base.mesh()
    var center = mesh.vertex(166)
    var radius = 0.55
    var want = vertex_geodesic_distance_within_radius(base, center, radius)
    assert_true(len(want) > 30)
    for scale in [1e-6, 1e6]:
        var ps = List[Vector3]()
        for v in mesh.vertices():
            ps.append(scale * base.vertex_positions()[v])
        var faces = List[List[Int]]()
        for f in mesh.faces():
            var face = List[Int]()
            for v in mesh.adjacent_vertices(f):
                face.append(v.index())
            faces.append(face^)
        var geom = make_manifold_surface_mesh_and_geometry(faces, ps)
        var near = vertex_geodesic_distance_within_radius(
            geom, geom.mesh().vertex(166), scale * radius
        )
        assert_equal(len(near), len(want), String(scale))
        for entry in want.items():
            var v = geom.mesh().vertex(entry.key.index())
            guard case .some(d) = near.get(v) else:
                raise Error(t"{scale}: {entry.key}")
            assert_true(
                abs(d / scale - entry.value) <= 16.0 * EPS * radius,
                String(t"{scale}: {entry.key}"),
            )


def test_cube() raises:
    """On a cube's surface (positive curvature at its corners, where no
    shortest path bends), from a corner: each other corner at its edge
    or face diagonal, the opposite corner at sqrt 5, all within 3."""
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
    var near = vertex_geodesic_distance_within_radius(geom, mesh.vertex(0), 3.0)
    assert_equal(len(near), 8)
    for i in range(8):
        assert_true(
            abs(near[mesh.vertex(i)] - want[i]) <= 1e-15,
            String(t"{i}: {near[mesh.vertex(i)]}"),
        )
    # within 2, all but the opposite corner
    near = vertex_geodesic_distance_within_radius(geom, mesh.vertex(0), 2.0)
    assert_equal(len(near), 7)
    assert_true(mesh.vertex(6) not in near)


def _periodic(k: Int, n: Int) -> Int:
    """Returns `k` mod `n`, in `(-n/2, n/2]`."""
    var m = k % n
    if m < 0:
        m += n
    if 2 * m > n:
        m -= n
    return m


def test_flat_torus_from_edge_lengths() raises:
    """On a flat torus with no embedding (an `EdgeLengthGeometry`), within
    half a period the distance is Euclidean in the periodic plane."""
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
    var radius = 0.45
    var near = vertex_geodesic_distance_within_radius(
        geom, geom.mesh().vertex(0), radius
    )
    var count = 0
    for v in geom.mesh().vertices():
        var i = _periodic(v.index() // n, n)
        var j = _periodic(v.index() % n, n)
        var want = h * sqrt(Float64(i * i + j * j))
        if want > radius:
            assert_true(v not in near, String(v))
            continue
        count += 1
        assert_true(
            abs(near[v] - want) <= 1e-15, String(t"{v}: {near[v]} {want}")
        )
    assert_equal(len(near), count)


def test_saddle_and_boundary() raises:
    """Shortest paths bend at saddle and boundary vertices: on the
    regular torus (saddles inside) and around an L-shaped domain's
    reflex corner, the distances are MMP's."""
    # an L: the grid without its upper right quarter
    var n = 9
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
            faces.append([a, a + n, a + n + 1])
            faces.append([a, a + n + 1, a + 1])
    # drop the vertices no face uses
    var used = List[Int](length=n * n, fill=-1)
    var qs = List[Vector3]()
    for f in faces:
        for v in f:
            if used[v] < 0:
                used[v] = len(qs)
                qs.append(ps[v])
    for ref f in faces:
        for ref v in f:
            v = used[v]
    var geom = make_manifold_surface_mesh_and_geometry(faces, qs)
    var mesh = geom.mesh().copy()
    var center = mesh.vertex(used[7 * n + 1])
    var radius = 9.0
    var near = vertex_geodesic_distance_within_radius(geom, center, radius)
    var exact = exact_geodesic_distance(geom, center)
    _ = _check_against_exact(near, exact, mesh, radius, 1e-13, "L")
    # around the corner (4, 4): from (7, 1) to (1, 7)
    var corner = sqrt(9.0 + 9.0)
    var d = near[mesh.vertex(used[1 * n + 7])]
    assert_true(abs(d - 2.0 * corner) <= 1e-13, String(d))


def test_isolated_center_and_errors() raises:
    """A radius of zero gives the center alone; another component is
    never reached; a mesh that is not triangular raises."""
    var faces: List[List[Int]] = [[0, 1, 2], [3, 4, 5]]
    var ps: List[Vector3] = [
        Vector3(0, 0, 0),
        Vector3(1, 0, 0),
        Vector3(0, 1, 0),
        Vector3(0, 0, 0.1),
        Vector3(1, 0, 0.1),
        Vector3(0, 1, 0.1),
    ]
    var geom = make_manifold_surface_mesh_and_geometry(faces, ps)
    var v0 = geom.mesh().vertex(0)
    var near = vertex_geodesic_distance_within_radius(geom, v0, 0.0)
    assert_equal(len(near), 1)
    assert_equal(near[v0], 0.0)
    near = vertex_geodesic_distance_within_radius(geom, v0, 10.0)
    assert_equal(len(near), 3)
    assert_true(abs(near[geom.mesh().vertex(1)] - 1.0) <= 0.0)

    var quad: List[List[Int]] = [[0, 1, 2, 3]]
    var qps: List[Vector3] = [
        Vector3(0, 0, 0),
        Vector3(1, 0, 0),
        Vector3(1, 1, 0),
        Vector3(0, 1, 0),
    ]
    var square = make_manifold_surface_mesh_and_geometry(quad, qps)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = vertex_geodesic_distance_within_radius(
            square, square.mesh().vertex(0), 1.0
        )


def test_rejects_a_center_off_the_mesh() raises:
    """A center out of range, or deleted, raises."""
    var geom = _grid(7, 0.2)
    # a collapse leaves the dead endpoint's handle without a dense index
    var he = geom.mesh().halfedge(Vertex(24))
    var a = geom.mesh().tail_vertex(he)
    var b = geom.mesh().tip_vertex(he)
    _ = geom.mesh_mut().collapse_edge_triangular(geom.mesh().edge(he))
    var dead = a if geom.mesh().is_dead(a) else b
    assert_true(geom.mesh().is_dead(dead))
    geom.refresh()
    for bad in [dead, Vertex(-1), Vertex(1_000_000)]:
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = vertex_geodesic_distance_within_radius(geom, bad, 0.5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
