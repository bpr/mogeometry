# ===----------------------------------------------------------------------=== #
# mogeometry: tests of uniformization and disk parameterization against
# geometry-central (tests/data/uniformize/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import cos, log, pi, sin, sqrt
from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from mogeometry import (
    EdgeData,
    EdgeLengthGeometry,
    Vector2,
    Vector3,
    VertexData,
    VertexPositionGeometry,
    make_manifold_surface_mesh_and_geometry,
    parameterize_disk,
    uniformize_disk,
)
from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.simple_idt import FlipType, flip_to_delaunay

comptime REFERENCE = "tests/data/uniformize/reference.txt"
comptime EPS = 2.220446049250313e-16


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    """Returns the double whose bit pattern is the decimal integer `word`."""
    return bitcast[.float64](Int64(atol(word)))


struct Query(Copyable, Movable):
    """Holds one query of the reference data and geometry-central's
    answer."""

    var name: String
    var values: List[Float64]
    """The lengths or the positions (`x0, y0, x1, ...`)."""
    var threw: String
    """The error message geometry-central threw, if any."""

    def __init__(out self, name: String):
        self.name = name
        self.values = List[Float64]()
        self.threw = String()


struct MeshCase(Copyable, Movable):
    """Holds one mesh of the reference data and its queries."""

    var name: String
    var faces: List[List[Int]]
    var positions: List[Vector3]
    var queries: List[Query]

    def __init__(out self, name: String):
        self.name = name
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
                case "lengths" | "uv":
                    for j in range(atol(x[1])):
                        c.queries[len(c.queries) - 1].values.append(
                            _bits(x[2 + j])
                        )
                case "threw":
                    var words = List[String]()
                    for k in range(1, len(x)):
                        words.append(String(x[k]))
                    c.queries[len(c.queries) - 1].threw = String(" ").join(
                        words
                    )
                case "iters":
                    pass
                case _:
                    raise Error(t"unexpected line: {x[0]}")
        out.append(c^)
    return out^


# ===----------------------------------------------------------------------=== #
# Checks
# ===----------------------------------------------------------------------=== #


def _check_flat(
    mut flat: EdgeLengthGeometry, original: EdgeData[Float64], what: String
) raises:
    """Checks that every interior vertex of `flat` is flat and that every
    boundary edge kept its length exactly."""
    flat.require[Quantity.VERTEX_ANGLE_SUMS]()
    ref mesh = flat.mesh()
    for v in mesh.vertices():
        if not mesh.is_boundary(v):
            var defect = abs(flat.vertex_angle_sums()[v] - 2.0 * pi)
            assert_true(defect <= 1e-12, String(t"{what}, {v}: {defect}"))
    for e in mesh.edges():
        if mesh.is_boundary(e):
            assert_equal(
                flat.edge_lengths()[e], original[e], String(t"{what}, {e}")
            )


def _check_layout(
    mut flat: EdgeLengthGeometry, uv: VertexData[Vector2], what: String
) raises:
    """Checks that the flattening realizes `flat`'s lengths on its faces,
    and keeps their orientation."""
    ref mesh = flat.mesh()
    var scale = 0.0
    for e in mesh.edges():
        scale = max(scale, flat.edge_lengths()[e])
    for f in mesh.faces():
        var h = mesh.halfedge(f)
        var ps = List[Vector2]()
        for _ in range(3):
            var a = uv[mesh.vertex(h)]
            var b = uv[mesh.tip_vertex(h)]
            var d = (b - a).norm()
            var want = flat.edge_lengths()[mesh.edge(h)]
            assert_true(
                abs(d - want) <= 1e-12 * scale,
                String(t"{what}, {f}: {d} {want}"),
            )
            ps.append(a)
            h = mesh.next(h)
        assert_true(
            (ps[1] - ps[0]).cross(ps[2] - ps[0]) > 0.0,
            String(t"{what}, {f} flipped"),
        )


def _lengths(mut geom: VertexPositionGeometry) raises -> EdgeData[Float64]:
    """Returns a copy of the geometry's edge lengths."""
    geom.require[Quantity.EDGE_LENGTHS]()
    return geom.edge_lengths().copy()


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #

comptime TOLERANCE = 1024.0
"""Uniformized lengths, in roundoffs of the largest: each of 50 steps is a
Cholesky solve, by another factorization than geometry-central's, but the
iteration is a contraction, so errors do not accumulate."""


def test_matches_geometry_central() raises:
    """Checks the unflipped uniformization against geometry-central's, the
    port's error where geometry-central's lengths become NaN, and that the
    port runs where geometry-central throws."""
    var worst = 0.0
    var n_compared = 0
    var n_threw = 0
    for c in _cases():
        var geom = make_manifold_surface_mesh_and_geometry(c.faces, c.positions)
        var original = _lengths(geom)
        for q in c.queries:
            var what = String(c.name, " ", q.name)
            if q.name == "uniformize":
                if q.threw:
                    # geometry-central's lengths became NaN; the port says
                    # which triangle failed
                    assert_true("non-finite" in q.threw.lower(), what)
                    with assert_raises(
                        check=lambda (e: GeometryError): e.kind == .geometry
                    ):
                        _ = uniformize_disk(geom, False)
                    n_threw += 1
                    continue
                var flat = uniformize_disk(geom, False)
                var scale = 0.0
                for x in q.values:
                    scale = max(scale, x)
                var i = 0
                for e in flat.mesh().edges():
                    var err = abs(flat.edge_lengths()[e] - q.values[i]) / (
                        EPS * scale
                    )
                    worst = max(worst, err)
                    assert_true(err <= TOLERANCE, String(t"{what}, {e}: {err}"))
                    i += 1
                _check_flat(flat, original, what)
                n_compared += 1
            else:
                # with flips geometry-central throws at the first boundary
                # edge; the port's flips leave boundary edges alone
                assert_equal(q.threw, "boundary", what)
                var flat = uniformize_disk(geom)
                _check_flat(flat, original, what)
                if q.name == "parameterize_disk":
                    _check_layout(flat, parameterize_disk(geom), what)
                n_threw += 1
    print(
        "  ",
        n_compared,
        "compared, worst",
        worst,
        "roundoffs;",
        n_threw,
        "where geometry-central threw",
    )


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _polar_disk(
    rings: Int, n: Int, curvature: Float64, jitter: Float64
) raises -> VertexPositionGeometry:
    """Returns a polar disk: a center vertex and `rings` rings of `n`
    vertices (radii jittered inside). `curvature` 0 is flat, positive a
    spherical cap reaching that polar angle, negative a saddle
    `z = -curvature (x^2 - y^2)`."""
    var faces = List[List[Int]]()
    for j in range(n):
        faces.append([0, 1 + j, 1 + (j + 1) % n])
    for r in range(1, rings):
        for j in range(n):
            var a = 1 + (r - 1) * n + j
            var b = 1 + (r - 1) * n + (j + 1) % n
            var c = 1 + r * n + j
            var d = 1 + r * n + (j + 1) % n
            faces.append([a, c, d])
            faces.append([a, d, b])
    var ps = List[Vector3]()
    ps.append(Vector3(0.0, 0.0, 1.0) if curvature > 0.0 else Vector3(0, 0, 0))
    for r in range(1, rings + 1):
        for j in range(n):
            var rho = Float64(r) / Float64(rings)
            if r < rings:
                rho += (
                    jitter
                    * sin(1.3 * Float64(r) + 2.1 * Float64(j))
                    / Float64(rings)
                )
            var phi = (
                2.0 * pi * (Float64(j) + 0.5 * Float64(r % 2)) / Float64(n)
            )
            if curvature > 0.0:
                var t = curvature * rho
                ps.append(Vector3(sin(t) * cos(phi), sin(t) * sin(phi), cos(t)))
            else:
                var x = rho * cos(phi)
                var y = rho * sin(phi)
                ps.append(Vector3(x, y, -curvature * (x * x - y * y)))
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def _triangle_lattice(n: Int) raises -> VertexPositionGeometry:
    """Returns an `n x n` patch of the equilateral triangle lattice (every
    edge strictly Delaunay), slightly sheared so that no edge lies along
    an axis."""
    var h = sqrt(3.0) / 2.0
    var ps = List[Vector3]()
    for j in range(n):
        for i in range(n):
            var x = Float64(i) + 0.5 * Float64(j % 2)
            var y = Float64(j) * h
            ps.append(Vector3(x + 0.1 * y, y, 0.0))
    var faces = List[List[Int]]()
    for j in range(n - 1):
        for i in range(n - 1):
            var a = j * n + i
            var b = a + 1
            var c = a + n
            var d = c + 1
            if j % 2 == 0:
                faces.append([a, b, c])
                faces.append([b, d, c])
            else:
                faces.append([a, d, c])
                faces.append([a, b, d])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def test_flat_disk_parameterizes_to_itself() raises:
    """Checks that a flat Delaunay disk is laid out as itself, up to a
    rigid motion: every distance between vertices is kept.

    A flat disk that is not Delaunay is not: Ptolemy flips change its
    metric to another in its discrete conformal class.
    """
    var geom = _triangle_lattice(7)
    var mesh_copy = geom.mesh().copy()
    var lengths = _lengths(geom)
    assert_equal(flip_to_delaunay(mesh_copy, lengths, FlipType.HYPERBOLIC), 0)
    var uv = parameterize_disk(geom)
    ref mesh = geom.mesh()
    var worst = 0.0
    for v in mesh.vertices():
        for w in mesh.vertices():
            var p = geom.vertex_positions()[v]
            var q = geom.vertex_positions()[w]
            var want = sqrt((p.x - q.x) ** 2 + (p.y - q.y) ** 2)
            worst = max(worst, abs((uv[v] - uv[w]).norm() - want))
    assert_true(worst <= 1e-13, String(worst))


def test_curved_disks() raises:
    """Checks, on a spherical cap and a saddle, that the uniformized metric
    is flat inside, keeps the boundary lengths, and that the
    parameterization realizes it with every face kept in orientation."""
    for curvature in [1.3, -0.8]:
        var geom = _polar_disk(6, 14, curvature, 0.2)
        var original = _lengths(geom)
        var flat = uniformize_disk(geom)
        var what = String(curvature)
        _check_flat(flat, original, what)
        _check_layout(flat, parameterize_disk(geom), what)


def test_conformal_without_flips() raises:
    """Checks that, without flips, each length is the original scaled by
    `exp((u_i + u_j) / 2)` for one `u` per vertex, zero on the boundary
    (the definition of a discrete conformal change)."""
    var geom = _polar_disk(5, 12, -0.5, 0.2)
    var original = _lengths(geom)
    var flat = uniformize_disk(geom, False)
    ref mesh = flat.mesh()
    # each face gives each of its vertices' u from its three log ratios
    var u = VertexData[Float64](mesh, 0.0)
    var seen = VertexData[Bool](mesh, False)
    for f in mesh.faces():
        var h = mesh.halfedge(f)
        var a = List[Float64]()
        for _ in range(3):
            var e = mesh.edge(h)
            a.append(log(flat.edge_lengths()[e] / original[e]))
            h = mesh.next(h)
        # halfedge k runs from vertex k to vertex k + 1:
        # u_k = a_(k-1) + a_k - a_(k+1)
        for k in range(3):
            var v = mesh.vertex(h)
            var uk = a[(k + 2) % 3] + a[k] - a[(k + 1) % 3]
            if seen[v]:
                assert_true(abs(u[v] - uk) <= 1e-13, String(v))
            else:
                u[v] = uk
                seen[v] = True
            h = mesh.next(h)
    for v in mesh.vertices():
        if mesh.is_boundary(v):
            assert_true(abs(u[v]) <= 1e-13, String(t"{v}: {u[v]}"))


def test_edge_length_geometry() raises:
    """Checks that an `EdgeLengthGeometry` with the same lengths
    uniformizes the same way."""
    var geom = _polar_disk(4, 10, 1.0, 0.2)
    var lengths = _lengths(geom)
    var mesh = geom.mesh().copy()
    var intrinsic = EdgeLengthGeometry(mesh^, lengths^)
    var a = uniformize_disk(geom)
    var b = uniformize_disk(intrinsic)
    for e in a.mesh().edges():
        assert_true(
            abs(a.edge_lengths()[e] - b.edge_lengths()[e]) <= 1e-14,
            String(e),
        )


def test_errors() raises:
    """Checks that input which is not a connected triangle mesh with
    boundary raises, and that `parameterize_disk()` also rejects an
    annulus, which `uniformize_disk()` takes."""
    var tet = make_manifold_surface_mesh_and_geometry(
        [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        [
            Vector3(0, 0, 0),
            Vector3(1, 0, 0),
            Vector3(0, 1, 0),
            Vector3(0, 0, 1),
        ],
    )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = uniformize_disk(tet)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = parameterize_disk(tet)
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
        _ = uniformize_disk(quad)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = parameterize_disk(quad)
    var two = make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2], [3, 4, 5]],
        [
            Vector3(0, 0, 0),
            Vector3(1, 0, 0),
            Vector3(0, 1, 0),
            Vector3(5, 0, 0),
            Vector3(6, 0, 0),
            Vector3(5, 1, 0),
        ],
    )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = uniformize_disk(two)
    # an annulus: flat inside, but not a disk
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    var n = 10
    for ring in range(3):
        for j in range(n):
            var phi = 2.0 * pi * (Float64(j) + 0.5 * Float64(ring)) / Float64(n)
            var rho = 1.0 + 0.5 * Float64(ring)
            ps.append(Vector3(rho * cos(phi), rho * sin(phi), 0.3 * rho * rho))
    for ring in range(2):
        for j in range(n):
            var a = ring * n + j
            var b = ring * n + (j + 1) % n
            var c = (ring + 1) * n + j
            var d = (ring + 1) * n + (j + 1) % n
            faces.append([a, c, d])
            faces.append([a, d, b])
    var annulus = make_manifold_surface_mesh_and_geometry(faces, ps)
    var original = _lengths(annulus)
    var flat = uniformize_disk(annulus)
    _check_flat(flat, original, "annulus")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = parameterize_disk(annulus)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
