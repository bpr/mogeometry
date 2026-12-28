# ===----------------------------------------------------------------------=== #
# mogeometry: tests of boundary first flattening against geometry-central
# (tests/data/bff/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import cos, pi, sin, sqrt
from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from mogeometry import (
    BFF,
    EdgeLengthGeometry,
    ManifoldSurfaceMesh,
    Vector2,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    make_manifold_surface_mesh_and_geometry,
    parameterize_bff,
    parameterize_bff_from_exterior_angles,
    parameterize_bff_from_scale_factors,
)
from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.utilities.utilities import libm_exp

comptime REFERENCE = "tests/data/bff/reference.txt"
comptime EPS = 2.220446049250313e-16


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


struct Query(Copyable, Movable):
    var name: String
    var input: List[Float64]
    var output: List[Float64]
    """The flattening (x0, y0, x1, ...) or a map's boundary values."""
    var threw: Bool

    def __init__(out self, name: String):
        self.name = name
        self.input = List[Float64]()
        self.output = List[Float64]()
        self.threw = False


struct MeshCase(Copyable, Movable):
    var name: String
    var faces: List[List[Int]]
    var positions: List[Vector3]
    var queries: List[Query]

    def __init__(out self, name: String):
        self.name = name
        self.faces = List[List[Int]]()
        self.positions = List[Vector3]()
        self.queries = List[Query]()


def _values(x: List[StringSpan[_]]) raises -> List[Float64]:
    var out = List[Float64]()
    for j in range(atol(x[1])):
        out.append(_bits(x[2 + j]))
    return out^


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
                case "input":
                    c.queries[len(c.queries) - 1].input = _values(x)
                case "uv" | "out":
                    c.queries[len(c.queries) - 1].output = _values(x)
                case "threw":
                    c.queries[len(c.queries) - 1].threw = True
                case _:
                    raise Error(t"unexpected line: {x[0]}")
        out.append(c^)
    return out^


def _on_boundary(
    mesh: ManifoldSurfaceMesh, values: List[Float64]
) raises -> VertexData[Float64]:
    """Returns boundary values in boundary index order as vertex data."""
    var out = VertexData[Float64](mesh, 0.0)
    var i = 0
    for v in mesh.vertices():
        if mesh.is_boundary(v):
            out[v] = values[i]
            i += 1
    return out^


def _boundary_list(
    mesh: ManifoldSurfaceMesh, data: VertexData[Float64]
) -> List[Float64]:
    var out = List[Float64]()
    for v in mesh.vertices():
        if mesh.is_boundary(v):
            out.append(data[v])
    return out^


def _uv_list(
    mesh: ManifoldSurfaceMesh, uv: VertexData[Vector2]
) -> List[Float64]:
    var out = List[Float64]()
    for v in mesh.vertices():
        out.append(uv[v].x)
        out.append(uv[v].y)
    return out^


def _max_abs(x: List[Float64]) -> Float64:
    var m = 0.0
    for v in x:
        m = max(m, abs(v))
    return m


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #

comptime TOLERANCE = 256.0
"""In roundoffs of the query's largest value (with a floor of 1, for
the angles), against geometry-central with its blocks unshifted and
its Dirichlet-to-Neumann sign fixed (the driver's `Unshifted`). Each
result is one or two sparse Cholesky solves, by another factorization
than geometry-central's."""

comptime SHIFT_TOLERANCE = 262144.0
"""Against geometry-central as is (`flatten_as_is`): its blocks are
shifted by 1e-12, which moves the interior solves by about 1e-12 times
the inverse of `Lii`'s smallest eigenvalue (observed 50,000 roundoffs,
1.1e-11 relative, on the wavy grid)."""


def test_matches_geometry_central() raises:
    """Every query agrees with geometry-central's (with its blocks
    unshifted and its Dirichlet-to-Neumann sign fixed); the flattening
    agrees with geometry-central as is up to its shift; its flattening
    from scale factors as is does not (its boundary angles are those of
    `-u`)."""
    var worst = 0.0
    var worst_what = String()
    var worst_as_is = 0.0
    var n = 0
    for c in _cases():
        var geom = make_manifold_surface_mesh_and_geometry(c.faces, c.positions)
        var mesh = geom.mesh().copy()
        var bff = BFF(geom)
        for q in c.queries:
            assert_true(not q.threw, String(t"{c.name} {q.name}"))
            var got: List[Float64]
            var tolerance = TOLERANCE
            match q.name:
                case "flatten_as_is":
                    got = _uv_list(mesh, parameterize_bff(geom))
                    tolerance = SHIFT_TOLERANCE
                case "scale_factors_as_is":
                    # geometry-central's boundary is far from the port's
                    got = _uv_list(
                        mesh,
                        bff.flatten_from_scale_factors(
                            geom, _on_boundary(mesh, q.input)
                        ),
                    )
                    var far = 0.0
                    for i in range(len(got)):
                        far = max(far, abs(got[i] - q.output[i]))
                    assert_true(far > 1e-2, String(t"{c.name}: {far}"))
                    continue
                case "flatten":
                    got = _uv_list(mesh, bff.flatten(geom))
                case "scale_factors":
                    got = _uv_list(
                        mesh,
                        bff.flatten_from_scale_factors(
                            geom, _on_boundary(mesh, q.input)
                        ),
                    )
                case "circle" | "rectangle":
                    got = _uv_list(
                        mesh,
                        bff.flatten_from_exterior_angles(
                            geom, _on_boundary(mesh, q.input)
                        ),
                    )
                case "dirichlet_to_neumann":
                    got = _boundary_list(
                        mesh,
                        bff.dirichlet_to_neumann(
                            geom, _on_boundary(mesh, q.input)
                        ),
                    )
                case _ if q.name.startswith("neumann_to_dirichlet"):
                    got = _boundary_list(
                        mesh,
                        bff.neumann_to_dirichlet(
                            geom, _on_boundary(mesh, q.input)
                        ),
                    )
                case _:
                    raise Error(t"unknown query {q.name}")
            assert_equal(len(got), len(q.output))
            var scale = max(1.0, _max_abs(q.output))
            var err = 0.0
            for i in range(len(got)):
                err = max(err, abs(got[i] - q.output[i]) / (EPS * scale))
            if tolerance == SHIFT_TOLERANCE:
                worst_as_is = max(worst_as_is, err)
            elif err > worst:
                worst = err
                worst_what = String(c.name, " ", q.name)
            assert_true(
                err <= tolerance,
                String(t"{c.name} {q.name}: {err} roundoffs"),
            )
            n += 1
    print(
        "  ",
        n,
        "queries; worst",
        worst,
        "roundoffs (",
        worst_what,
        "); as is",
        worst_as_is,
    )


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _signed_area(
    mesh: ManifoldSurfaceMesh, uv: VertexData[Vector2], f: Int
) -> Float64:
    var ps = List[Vector2]()
    for v in mesh.adjacent_vertices(mesh.face(f)):
        ps.append(uv[v])
    return 0.5 * (ps[1] - ps[0]).cross(ps[2] - ps[0])


def _check_orientation(
    mesh: ManifoldSurfaceMesh, uv: VertexData[Vector2], what: String
) raises:
    for f in range(mesh.n_faces()):
        assert_true(
            _signed_area(mesh, uv, f) > 0.0,
            String(t"{what}: face {f} flipped"),
        )


def _polar_disk(
    rings: Int, n: Int, height: Float64, jitter: Float64
) raises -> VertexPositionGeometry:
    """Builds a polar disk of radius 1: a center vertex and `rings` rings
    of `n` vertices (radii jittered inside), lifted to
    `z = height (x^2 - y^2)`."""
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
    var ps: List[Vector3] = [Vector3(0, 0, 0)]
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
            var x = rho * cos(phi)
            var y = rho * sin(phi)
            ps.append(Vector3(x, y, height * (x * x - y * y)))
    # a graph over the plane: no face folded over
    for f in faces:
        var a = ps[f[0]]
        var b = ps[f[1]]
        var c = ps[f[2]]
        if (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x) <= 0.0:
            raise Error("_polar_disk: a folded face")
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def test_flat_disk_flattens_to_itself() raises:
    """A flat mesh flattens (with zero scale factors) to itself up to a
    rigid motion: every distance between vertices is kept, and the faces
    keep their orientation."""
    var geom = _polar_disk(6, 13, 0.0, 0.3)
    var mesh = geom.mesh().copy()
    var uv = parameterize_bff(geom)
    _check_orientation(mesh, uv, "flat")
    var worst = 0.0
    for v in mesh.vertices():
        for w in mesh.vertices():
            var p = geom.vertex_positions()[v]
            var q = geom.vertex_positions()[w]
            var want = sqrt((p.x - q.x) ** 2 + (p.y - q.y) ** 2)
            worst = max(worst, abs((uv[v] - uv[w]).norm() - want))
    assert_true(worst <= 1e-13, String(worst))


def test_flat_disk_from_edge_lengths() raises:
    """The same from edge lengths alone (an `EdgeLengthGeometry`): every
    edge keeps its length."""
    var g = _polar_disk(5, 12, 0.0, 0.2)
    var mesh = g.mesh().copy()
    g.require[Quantity.EDGE_LENGTHS]()
    var lengths = g.edge_lengths().copy()
    var copy = lengths.copy()
    var geom = EdgeLengthGeometry(mesh^, lengths^)
    var uv = parameterize_bff(geom)
    ref m = geom.mesh()
    _check_orientation(m, uv, "lengths")
    for e in m.edges():
        var h = m.halfedge(e)
        var d = (uv[m.vertex(h)] - uv[m.tip_vertex(h)]).norm()
        assert_true(abs(d - copy[e]) <= 1e-14, String(t"{e}: {d} {copy[e]}"))


def test_rectangle() raises:
    """Exterior angles of `pi / 2` at four boundary vertices and 0
    elsewhere give a rectangle: its sides are straight and meet at
    right angles; on a saddle the faces keep their orientation."""
    var geom = _polar_disk(5, 16, 0.5, 0.2)
    var mesh = geom.mesh().copy()
    var k = VertexData[Float64](mesh, 0.0)
    var loop = List[Vertex]()
    for h in mesh.adjacent_halfedges(mesh.boundary_loop(0)):
        loop.append(mesh.vertex(h))
    var nb = len(loop)
    for c in range(4):
        k[loop[(c * nb) // 4]] = pi / 2.0
    var bff = BFF(geom)
    var uv = bff.flatten_from_exterior_angles(geom, k)
    _check_orientation(mesh, uv, "rectangle")
    # each side: the vertices from one corner to the next are on a line
    for c in range(4):
        var a = (c * nb) // 4
        var b = ((c + 1) * nb) // 4
        var p = uv[loop[a]]
        var q = uv[loop[b % nb]]
        var dir = (q - p) / (q - p).norm()
        for j in range(a, b):
            var off = dir.cross(uv[loop[j]] - p)
            assert_true(abs(off) <= 1e-14, String(t"{c} {j}: {off}"))
    # the corners are right angles
    for c in range(4):
        var a = uv[loop[(c * nb) // 4]]
        var b = uv[loop[(((c + 1) * nb) // 4) % nb]]
        var d = uv[loop[(((c + 2) * nb) // 4) % nb]]
        var u = (a - b) / (a - b).norm()
        var w = (d - b) / (d - b).norm()
        assert_true(abs(u.dot(w)) <= 1e-14, String(c))


def test_maps_are_inverse() raises:
    """The Dirichlet-to-Neumann and Neumann-to-Dirichlet maps invert each
    other (up to the scale factors' mean), the exterior angles of any
    scale factors turn by `2 pi` (Gauss-Bonnet), and flattening from
    both is flattening from either."""
    for height in [0.0, 0.6, -0.4]:
        var geom = _polar_disk(5, 12, height, 0.2)
        var mesh = geom.mesh().copy()
        var bff = BFF(geom)
        var u = VertexData[Float64](mesh, 0.0)
        for v in mesh.vertices():
            if mesh.is_boundary(v):
                var p = geom.vertex_positions()[v]
                u[v] = 0.3 * sin(2.0 * p.x + 1.0) + 0.2 * cos(3.0 * p.y)
        var k = bff.dirichlet_to_neumann(geom, u)
        var total = 0.0
        var mean = 0.0
        var nb = 0
        for v in mesh.vertices():
            if mesh.is_boundary(v):
                total += k[v]
                mean += u[v]
                nb += 1
        mean /= Float64(nb)
        assert_true(abs(total - 2.0 * pi) <= 1e-13, String(total))
        var back = bff.neumann_to_dirichlet(geom, k)
        for v in mesh.vertices():
            if mesh.is_boundary(v):
                assert_true(
                    abs(back[v] - (u[v] - mean)) <= 1e-13,
                    String(t"{height} {v}: {back[v]} {u[v] - mean}"),
                )
            else:
                assert_equal(back[v], 0.0)
        var a = bff.flatten_from_scale_factors(geom, u)
        var b = bff.flatten_from_both(geom, u, k)
        var c = bff.flatten_from_exterior_angles(geom, k)
        _check_orientation(mesh, a, String(height))
        for v in mesh.vertices():
            assert_true((a[v] - b[v]).norm() <= 0.0, String(v))
            # exterior angles fix the scale factors up to a constant, so
            # the flattening up to a scaling about the first vertex
            var s = libm_exp(mean)
            assert_true(
                (c[v] * s - a[v]).norm() <= 1e-12, String(t"{height} {v}")
            )
        # the boundary curve is the flattening's boundary
        var curve = bff.boundary_positions(geom, u, k)
        for v in mesh.vertices():
            if mesh.is_boundary(v):
                assert_true((curve[v] - a[v]).norm() <= 0.0)


def test_scale_factors_scale_the_boundary() raises:
    """A constant scale factor `u` scales the whole flattening by
    `exp(u)`."""
    var geom = _polar_disk(4, 10, 0.5, 0.2)
    var mesh = geom.mesh().copy()
    var zero = parameterize_bff(geom)
    var u = VertexData[Float64](mesh, 0.7)
    var scaled = parameterize_bff_from_scale_factors(geom, u)
    var s = libm_exp(0.7)
    for v in mesh.vertices():
        var err = (scaled[v] - zero[v] * s).norm()
        assert_true(err <= 1e-13, String(t"{v}: {err}"))


def test_circle() raises:
    """Equal exterior angles `2 pi / n` give an equiangular boundary; on
    a regular polar disk (equal boundary edges by symmetry), a regular
    polygon."""
    var geom = _polar_disk(4, 12, 0.0, 0.0)
    var mesh = geom.mesh().copy()
    var k = VertexData[Float64](mesh, 0.0)
    var nb = 0
    for v in mesh.vertices():
        if mesh.is_boundary(v):
            nb += 1
    for v in mesh.vertices():
        if mesh.is_boundary(v):
            k[v] = 2.0 * pi / Float64(nb)
    var uv = parameterize_bff_from_exterior_angles(geom, k)
    _check_orientation(mesh, uv, "circle")
    var center = Vector2(0.0, 0.0)
    for v in mesh.vertices():
        if mesh.is_boundary(v):
            center = center + uv[v]
    center = center / Float64(nb)
    var r0 = -1.0
    for v in mesh.vertices():
        if mesh.is_boundary(v):
            var r = (uv[v] - center).norm()
            if r0 < 0.0:
                r0 = r
            assert_true(abs(r - r0) <= 1e-14, String(t"{v}: {r} {r0}"))
    # the polar disk's boundary is already a regular 12-gon
    assert_true(abs(r0 - 1.0) <= 1e-14, String(r0))


def test_errors() raises:
    """Input that is not a triangulated disk raises, as do exterior
    angles that do not turn by `2 pi` and another geometry."""
    # a closed mesh (a tetrahedron)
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
        _ = BFF(tet)
    # an annulus (two boundary loops)
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    var n = 8
    for j in range(n):
        var phi = 2.0 * pi * Float64(j) / Float64(n)
        ps.append(Vector3(cos(phi), sin(phi), 0.0))
    for j in range(n):
        var phi = 2.0 * pi * Float64(j) / Float64(n)
        ps.append(Vector3(2.0 * cos(phi), 2.0 * sin(phi), 0.0))
    for j in range(n):
        var a = j
        var b = (j + 1) % n
        faces.append([a, n + a, n + b])
        faces.append([a, n + b, b])
    var annulus = make_manifold_surface_mesh_and_geometry(faces, ps)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = BFF(annulus)
    # a disk and a closed component: Euler characteristic 2 + 2, so
    # caught; a disk and a torus would have 2 (geometry-central takes it)
    var torus_faces = List[List[Int]]()
    var tps = List[Vector3]()
    var tn = 4
    for i in range(tn):
        for j in range(tn):
            var a = i * tn + j
            var b = ((i + 1) % tn) * tn + j
            var c = ((i + 1) % tn) * tn + (j + 1) % tn
            var d = i * tn + (j + 1) % tn
            torus_faces.append([a, b, c])
            torus_faces.append([a, c, d])
            var u = 2.0 * pi * Float64(i) / Float64(tn)
            var w = 2.0 * pi * Float64(j) / Float64(tn)
            tps.append(
                Vector3(
                    (3.0 + cos(w)) * cos(u), (3.0 + cos(w)) * sin(u), sin(w)
                )
            )
    var both_faces = torus_faces.copy()
    var both_ps = tps.copy()
    var off = len(tps)
    both_faces.append([off, off + 1, off + 2])
    both_ps.append(Vector3(10, 0, 0))
    both_ps.append(Vector3(11, 0, 0))
    both_ps.append(Vector3(10, 1, 0))
    var disk_and_torus = make_manifold_surface_mesh_and_geometry(
        both_faces, both_ps
    )
    assert_equal(disk_and_torus.mesh().euler_characteristic(), 2)
    assert_equal(disk_and_torus.mesh().n_boundary_loops(), 1)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = BFF(disk_and_torus)
    # a quad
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
        _ = BFF(quad)
    # exterior angles that do not turn by 2 pi
    var geom = _polar_disk(3, 8, 0.0, 0.0)
    var bff = BFF(geom)
    var k = VertexData[Float64](geom.mesh(), 0.0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = bff.flatten_from_exterior_angles(geom, k)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = bff.neumann_to_dirichlet(geom, k)
    # another geometry
    var other = _polar_disk(3, 9, 0.0, 0.0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        _ = bff.flatten(other)


def test_single_triangle() raises:
    """A disk with no interior vertex: the triangle itself."""
    var geom = make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2]],
        [Vector3(0, 0, 0), Vector3(3, 0, 0), Vector3(0, 4, 0)],
    )
    var uv = parameterize_bff(geom)
    ref mesh = geom.mesh()
    _check_orientation(mesh, uv, "triangle")
    var d01 = (uv[mesh.vertex(0)] - uv[mesh.vertex(1)]).norm()
    var d12 = (uv[mesh.vertex(1)] - uv[mesh.vertex(2)]).norm()
    var d20 = (uv[mesh.vertex(2)] - uv[mesh.vertex(0)]).norm()
    assert_true(abs(d01 - 3.0) <= 1e-14, String(d01))
    assert_true(abs(d12 - 5.0) <= 1e-14, String(d12))
    assert_true(abs(d20 - 4.0) <= 1e-14, String(d20))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
