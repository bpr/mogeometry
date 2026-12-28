# ===----------------------------------------------------------------------=== #
# mogeometry: tests of the polygon mesh heat solver (distance, scalar
# extension, vector transport, signed distance) against geometry-central
# (tests/data/polygon_mesh_heat_solver/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import acos, cos, isinf, isnan, pi, sin
from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from mogeometry import (
    LevelSetConstraint,
    ManifoldSurfaceMesh,
    PolygonMeshHeatSolver,
    Quantity,
    Vector2,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/polygon_mesh_heat_solver/reference.txt"
comptime EPS = 2.220446049250313e-16


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


struct Query(Copyable, Movable):
    var kind: String
    """`distance`, `extend`, `transport`, or `signed`."""
    var t_coef: Float64
    var constraint: String
    var sources: List[Int]
    var values: List[Float64]
    var vectors: List[Vector2]
    var bases: List[Vector3]
    """The tangent basis of geometry-central at each source (x, then y), which
    `vectors` are in."""
    var curves: List[List[Int]]
    var threw: Bool
    var vals: List[Float64]
    var vec3s: List[Vector3]
    var raw_threw: Bool
    var raw: List[Float64]

    def __init__(out self, kind: String, t_coef: Float64):
        self.kind = kind
        self.t_coef = t_coef
        self.constraint = String()
        self.sources = List[Int]()
        self.values = List[Float64]()
        self.vectors = List[Vector2]()
        self.bases = List[Vector3]()
        self.curves = List[List[Int]]()
        self.threw = False
        self.vals = List[Float64]()
        self.vec3s = List[Vector3]()
        self.raw_threw = False
        self.raw = List[Float64]()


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


def _result(
    y: List[StringSpan[_]],
    s: Int,
    mut vals: List[Float64],
    mut vec3s: List[Vector3],
) raises -> Bool:
    """Reads a `vals` or `vec3s` result starting at word `s`; returns
    False for `threw`."""
    if y[s] == "threw":
        return False
    var n = atol(y[s + 1])
    for j in range(n):
        if y[s] == "vals":
            vals.append(_bits(y[s + 2 + j]))
        else:
            vec3s.append(
                Vector3(
                    _bits(y[s + 2 + 3 * j]),
                    _bits(y[s + 3 + 3 * j]),
                    _bits(y[s + 4 + 3 * j]),
                )
            )
    return True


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
                    for k in range(atol(x[1])):
                        c.positions.append(
                            Vector3(
                                _bits(x[2 + 3 * k]),
                                _bits(x[3 + 3 * k]),
                                _bits(x[4 + 3 * k]),
                            )
                        )
                case _:
                    var q = Query(String(x[0]), _bits(x[1]))
                    if q.kind == "signed":
                        q.constraint = String(x[2])
                        for _ in range(atol(x[3])):
                            var y = List(lines[i].split(" "))
                            i += 1
                            var curve = List[Int]()
                            for k in range(atol(y[1])):
                                curve.append(atol(y[2 + k]))
                            q.curves.append(curve^)
                    else:
                        var k = 3
                        for _ in range(atol(x[2])):
                            q.sources.append(atol(x[k]))
                            k += 1
                            if q.kind == "extend":
                                q.values.append(_bits(x[k]))
                                k += 1
                            elif q.kind == "transport":
                                q.vectors.append(
                                    Vector2(_bits(x[k]), _bits(x[k + 1]))
                                )
                                k += 2
                    if q.kind == "transport":
                        var b = List(lines[i].split(" "))
                        i += 1
                        for k in range(2 * len(q.sources)):
                            q.bases.append(
                                Vector3(
                                    _bits(b[1 + 3 * k]),
                                    _bits(b[2 + 3 * k]),
                                    _bits(b[3 + 3 * k]),
                                )
                            )
                    var y = List(lines[i].split(" "))
                    i += 1
                    q.threw = not _result(y, 0, q.vals, q.vec3s)
                    if q.kind == "signed":
                        var r = List(lines[i].split(" "))
                        i += 1
                        var unused = List[Vector3]()
                        q.raw_threw = not _result(r, 1, q.raw, unused)
                    c.queries.append(q^)
        out.append(c^)
    return out^


def _geometry(c: MeshCase) raises -> VertexPositionGeometry:
    if c.file:
        return read_manifold_surface_mesh(c.file)
    return make_manifold_surface_mesh_and_geometry(c.faces, c.positions)


def _constraint(name: String) -> LevelSetConstraint:
    if name == "none":
        return LevelSetConstraint.NONE
    if name == "multiple":
        return LevelSetConstraint.MULTIPLE
    return LevelSetConstraint.ZERO_SET


def _vertices(mesh: ManifoldSurfaceMesh, indices: List[Int]) -> List[Vertex]:
    var out = List[Vertex]()
    for i in indices:
        out.append(mesh.vertex(i))
    return out^


def _in_3d(
    mut geom: VertexPositionGeometry, field: VertexData[Vector2]
) raises -> List[Vector3]:
    """Returns each vertex's vector in 3D, in the port's tangent basis."""
    geom.require[Quantity.VERTEX_TANGENT_BASIS]()
    var out = List[Vector3]()
    for v in geom.mesh().vertices():
        ref b = geom.vertex_tangent_basis()[v]
        out.append(b.basis_x * field[v].x + b.basis_y * field[v].y)
    geom.unrequire[Quantity.VERTEX_TANGENT_BASIS]()
    return out^


def _in_port_bases(
    mut geom: VertexPositionGeometry, q: Query
) raises -> List[Vector2]:
    """Returns the query's source vectors, given in geometry-central's
    tangent bases (which differ from the port's on polygons by a rotation
    about the normal), in the port's."""
    geom.require[Quantity.VERTEX_TANGENT_BASIS]()
    var out = List[Vector2]()
    for k in range(len(q.sources)):
        var x = q.bases[2 * k] * q.vectors[k].x
        x += q.bases[2 * k + 1] * q.vectors[k].y
        ref b = geom.vertex_tangent_basis()[geom.mesh().vertex(q.sources[k])]
        out.append(Vector2(b.basis_x.dot(x), b.basis_y.dot(x)))
    geom.unrequire[Quantity.VERTEX_TANGENT_BASIS]()
    return out^


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #


comptime SCALAR_TOLERANCE = 65536.0
"""Roundoffs (`EPS * max(1, scale)`, `scale` the query's largest value)
between the port's distances and extended scalars and
geometry-central's (observed 11,534 and 12,172). The polygon operators
themselves differ by up to 2,543 (the Laplacian; `test_geometry`): each
rests on a least-squares solve per face whose error is its conditioning
in either code, and the heat and Poisson solves carry that along."""

comptime VECTOR_TOLERANCE = 262144.0
"""Roundoffs (of the largest vector length) between transported vectors
(observed 55,920): each is a solution entry normalized to the source's
length, so its error is magnified where the flowed field is small."""

comptime SIGNED_TOLERANCE = 65536.0
"""Roundoffs between signed distances, to the driver's corrected
geometry-central and to geometry-central's own where its solve did not
throw (observed 8,912 and 8,764)."""


def test_matches_geometry_central() raises:
    """Every query of every mesh (quads, a mix of hexagons, quads, and
    triangles, a quad torus, and a triangle mesh): distance, scalar
    extension, transport, and signed distance by each constraint, at two
    time steps, in roundoffs of the query's largest value, on one solver
    per time step. Transport is compared in 3D, the source vectors
    converted from geometry-central's tangent bases to the port's (on
    polygons they differ by a rotation about the normal)."""
    var worst_by_kind = Dict[String, Float64]()
    var worst_raw = 0.0
    var n_raw_threw = 0
    for c in _cases():
        var geom = _geometry(c)
        var solver = PolygonMeshHeatSolver(geom)
        for q in c.queries:
            assert_true(not q.threw, c.name)
            if q.t_coef != solver.t_coef:
                solver = PolygonMeshHeatSolver(geom, q.t_coef)
            var label = String(c.name, " ", q.kind, " ", q.constraint, " ")
            var worst = 0.0
            var key = q.kind
            if q.kind == "transport":
                var vectors = _in_port_bases(geom, q)
                var got = _in_3d(
                    geom,
                    solver.transport_tangent_vectors(
                        geom, _vertices(geom.mesh(), q.sources), vectors
                    ),
                )
                var scale = 1.0
                for x in q.vec3s:
                    scale = max(scale, x.norm())
                assert_equal(len(got), len(q.vec3s), label)
                for j in range(len(got)):
                    worst = max(
                        worst, (got[j] - q.vec3s[j]).norm() / (EPS * scale)
                    )
                assert_true(
                    worst <= VECTOR_TOLERANCE,
                    String(t"{label}{worst} roundoffs"),
                )
            else:
                var got: VertexData[Float64]
                match q.kind:
                    case "distance":
                        got = solver.compute_distance(
                            geom, _vertices(geom.mesh(), q.sources)
                        )
                    case "extend":
                        got = solver.extend_scalars(
                            geom, _vertices(geom.mesh(), q.sources), q.values
                        )
                    case _:
                        var curves = List[List[Vertex]]()
                        for curve in q.curves:
                            curves.append(_vertices(geom.mesh(), curve))
                        got = solver.compute_signed_distance(
                            geom, curves, _constraint(q.constraint)
                        )
                        key = String("signed ", q.constraint)
                var scale = 1.0
                for x in q.vals:
                    scale = max(scale, abs(x))
                var j = 0
                var raw = 0.0
                for v in geom.mesh().vertices():
                    worst = max(worst, abs(got[v] - q.vals[j]) / (EPS * scale))
                    if q.kind == "signed" and not q.raw_threw:
                        raw = max(raw, abs(got[v] - q.raw[j]) / (EPS * scale))
                    j += 1
                assert_true(
                    raw <= SIGNED_TOLERANCE,
                    String(
                        t"{label}{raw} roundoffs from geometry-central's own"
                    ),
                )
                worst_raw = max(worst_raw, raw)
                if q.kind == "signed" and q.raw_threw:
                    n_raw_threw += 1
                var tolerance = SCALAR_TOLERANCE
                if q.kind == "signed":
                    tolerance = SIGNED_TOLERANCE
                assert_true(
                    worst <= tolerance, String(t"{label}{worst} roundoffs")
                )
            worst_by_kind[key] = max(worst_by_kind.get(key, 0.0), worst)
    for item in worst_by_kind.items():
        print("   worst", item.key, item.value, "roundoffs")
    print(
        "   from geometry-central's own signed distance:",
        worst_raw,
        "roundoffs;",
        n_raw_threw,
        "of its queries threw",
    )
    # its MULTIPLE solves are singular: they throw on every mesh
    assert_equal(n_raw_threw, 8)


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _mixed_faces(n: Int, m: Int) -> List[List[Int]]:
    """Rows of hexagons (two cells), triangles (a cell split), and quads,
    in turn, on an `n x m` grid of vertices (`m` odd, so the hexagons
    fill their rows)."""
    var faces = List[List[Int]]()
    for i in range(n - 1):
        for j in range(m - 1):
            var a = i * m + j
            var d = a + m
            match i % 3:
                case 0:
                    if j % 2 == 0:
                        faces.append([a, a + 1, a + 2, d + 2, d + 1, d])
                case 1:
                    faces.append([a, a + 1, d + 1])
                    faces.append([a, d + 1, d])
                case _:
                    faces.append([a, a + 1, d + 1, d])
    return faces^


def _flat_mixed(
    n: Int, m: Int, h: Float64, offset: Int = 0
) -> Tuple[List[List[Int]], List[Vector3]]:
    """The mixed mesh, flat with spacing `h`, its vertices numbered from
    `offset`."""
    var faces = _mixed_faces(n, m)
    for ref f in faces:
        for ref v in f:
            v += offset
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(m):
            ps.append(Vector3(Float64(j) * h, Float64(i) * h, 0.0))
    return (faces^, ps^)


def _flat(n: Int, m: Int, h: Float64) raises -> VertexPositionGeometry:
    var fp = _flat_mixed(n, m, h)
    return make_manifold_surface_mesh_and_geometry(fp[0], fp[1])


def test_transport_on_flat_polygons_is_parallel() raises:
    """On a flat mesh of hexagons, quads, and triangles the connection is
    trivial, so a transported vector is the source vector everywhere, of
    its length."""
    var geom = _flat(13, 11, 0.1)
    var solver = PolygonMeshHeatSolver(geom)
    var source = geom.mesh().vertex(6 * 11 + 5)
    for vector in [Vector2(1.0, 0.0), Vector2(-0.3, 0.7)]:
        var got = _in_3d(
            geom, solver.transport_tangent_vector(geom, source, vector)
        )
        var expected = got[6 * 11 + 5]
        assert_true(abs(expected.norm() - vector.norm()) < 1e-15)
        for x in got:
            assert_true((x - expected).norm() < 1e-13, String(x, expected))


def _at(s: Int, i: Int, j: Int) -> Int:
    """The index of vertex `j` (mod `s`) of circle `i` of a UV sphere."""
    return 1 + (i - 1) * s + j % s


def _uv_sphere(rings: Int) raises -> VertexPositionGeometry:
    """A unit sphere of quads between `rings - 1` circles of latitude of
    `2 rings` vertices, and triangles at the poles (vertex 0 the north
    pole, then circle by circle)."""
    var s = 2 * rings
    var ps: List[Vector3] = [Vector3(0.0, 0.0, 1.0)]
    for i in range(1, rings):
        for j in range(s):
            var t = pi * Float64(i) / Float64(rings)
            var p = 2.0 * pi * Float64(j) / Float64(s)
            ps.append(Vector3(sin(t) * cos(p), sin(t) * sin(p), cos(t)))
    ps.append(Vector3(0.0, 0.0, -1.0))
    var south = len(ps) - 1

    var faces = List[List[Int]]()
    for j in range(s):
        faces.append([0, _at(s, 1, j), _at(s, 1, j + 1)])
    for i in range(1, rings - 1):
        for j in range(s):
            faces.append(
                [
                    _at(s, i, j),
                    _at(s, i + 1, j),
                    _at(s, i + 1, j + 1),
                    _at(s, i, j + 1),
                ]
            )
    for j in range(s):
        faces.append([_at(s, rings - 1, j), south, _at(s, rings - 1, j + 1)])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def test_transport_on_a_sphere() raises:
    """A vector transported from the pole of a sphere along the meridians
    keeps its angle to them; on a sphere of quads the port converges to
    that (geometry-central's connection Laplacian, which drops the quads'
    diagonal couplings, is off by 150 to 160 degrees on average at every
    resolution; see the module's doc string). The far cap, where the
    meridians meet again, is left out."""
    var previous = 1e300
    for rings in [8, 12, 24]:
        var geom = _uv_sphere(rings)
        var solver = PolygonMeshHeatSolver(geom)
        var pole = geom.mesh().vertex(0)
        var got = _in_3d(
            geom, solver.transport_tangent_vector(geom, pole, Vector2(1.0, 0.0))
        )
        var e = got[0]
        var s = 2 * rings
        var worst = 0.0
        for i in range(1, rings):
            var t = pi * Float64(i) / Float64(rings)
            if t > 0.75 * pi:
                continue
            for j in range(s):
                var p = 2.0 * pi * Float64(j) / Float64(s)
                var m0 = Vector3(cos(p), sin(p), 0.0)
                var q0 = Vector3(-sin(p), cos(p), 0.0)
                var m = Vector3(cos(t) * cos(p), cos(t) * sin(p), -sin(t))
                var exact = m * e.dot(m0) + q0 * e.dot(q0)
                var x = got[1 + (i - 1) * s + j]
                var c = x.dot(exact) / (x.norm() * exact.norm())
                worst = max(worst, acos(min(1.0, c)) * 180.0 / pi)
        print("   rings", rings, "worst", worst, "degrees")
        assert_true(worst < previous)
        previous = worst
    assert_true(previous < 0.2)


def test_signed_distance_to_a_line_on_flat_polygons() raises:
    """The signed distance to a straight row of vertices across a flat
    mesh of hexagons, quads, and triangles is exact (the polygon operators
    reproduce linear functions), by every constraint: the row runs along
    +x, so it is negative on its left (+y)."""
    var n = 13
    var m = 11
    var h = 0.1
    var geom = _flat(n, m, h)
    var solver = PolygonMeshHeatSolver(geom)
    var row = 5
    var line = List[Vertex]()
    for j in range(m):
        line.append(geom.mesh().vertex(row * m + j))
    var reversed = List[Vertex]()
    for j in range(m - 1, -1, -1):
        reversed.append(line[j])
    for constraint in [
        LevelSetConstraint.ZERO_SET,
        LevelSetConstraint.NONE,
        LevelSetConstraint.MULTIPLE,
    ]:
        var phi = solver.compute_signed_distance(
            geom, [line.copy()], constraint
        )
        var back = solver.compute_signed_distance(
            geom, [reversed.copy()], constraint
        )
        for v in geom.mesh().vertices():
            var y = geom.vertex_positions()[v].y
            var expected = -(y - Float64(row) * h)
            assert_true(
                abs(phi[v] - expected) < 1e-13,
                String(constraint, phi[v], expected),
            )
            assert_true(abs(back[v] + expected) < 1e-13)


def _square(
    mesh: ManifoldSurfaceMesh, m: Int, i0: Int, j0: Int, size: Int
) -> List[Vertex]:
    """The closed loop of grid vertices around a square of `size` cells
    from row `i0`, column `j0`, counterclockwise."""
    var out = List[Vertex]()
    for j in range(j0, j0 + size):
        out.append(mesh.vertex(i0 * m + j))
    for i in range(i0, i0 + size):
        out.append(mesh.vertex(i * m + j0 + size))
    for j in range(j0 + size, j0, -1):
        out.append(mesh.vertex((i0 + size) * m + j))
    for i in range(i0 + size, i0 - 1, -1):
        out.append(mesh.vertex(i * m + j0))
    return out^


def test_signed_distance_level_sets() raises:
    """With `MULTIPLE`, each closed curve lies on a level set of its own;
    with `ZERO_SET`, both on zero; reversing the curves negates the
    distance."""
    var geom = _flat(13, 11, 0.1)
    ref mesh = geom.mesh()
    var a = _square(mesh, 11, 2, 1, 3)
    var b = _square(mesh, 11, 7, 5, 4)
    var solver = PolygonMeshHeatSolver(geom)
    var phi = solver.compute_signed_distance(
        geom, [a.copy(), b.copy()], LevelSetConstraint.MULTIPLE
    )
    for curve in [a.copy(), b.copy()]:
        for v in curve:
            assert_true(abs(phi[v] - phi[curve[0]]) < 1e-12)
    assert_true(abs(phi[a[0]] - phi[b[0]]) > 1e-3)
    var zero = solver.compute_signed_distance(geom, [a.copy(), b.copy()])
    for curve in [a.copy(), b.copy()]:
        for v in curve:
            assert_equal(zero[v], 0.0)
    # inside the squares (their left) negative, outside positive
    assert_true(zero[mesh.vertex(3 * 11 + 2)] < 0.0)
    assert_true(zero[mesh.vertex(0)] > 0.0)
    var ra = a.copy()
    ra.reverse()
    var rb = b.copy()
    rb.reverse()
    var back = solver.compute_signed_distance(geom, [ra^, rb^])
    for v in mesh.vertices():
        assert_true(abs(back[v] + zero[v]) < 1e-12)


def test_distance_on_flat_polygons() raises:
    """On a flat mesh of hexagons, quads, and triangles the distance from
    a vertex is near the Euclidean distance (within 0.1 on a mesh 1.2
    across), is zero at the source, and is closer on a finer mesh (not
    steadily: at 1, 2, 3, and 4 times the resolution, the worst errors
    were 0.069, 0.025, 0.028, and 0.019)."""
    var errors = List[Float64]()
    for k in [1, 4]:
        var n = 12 * k + 1
        var m = 10 * k + 1
        var h = 1.0 / Float64(10 * k)
        var geom = _flat(n, m, h)
        var solver = PolygonMeshHeatSolver(geom)
        var source = geom.mesh().vertex((n // 2) * m + m // 2)
        var d = solver.compute_distance(geom, source)
        var p0 = geom.vertex_positions()[source]
        var worst = 0.0
        for v in geom.mesh().vertices():
            var exact = (geom.vertex_positions()[v] - p0).norm()
            worst = max(worst, abs(d[v] - exact))
        assert_true(d[source] < 0.5 * h)
        assert_true(worst < 0.1, String(worst))
        errors.append(worst)
    assert_true(errors[1] < 0.5 * errors[0])


def test_extend_scalars() raises:
    """One source extends to a constant; a source repeated gets the mean
    of its values (bit for bit what one source with the mean gives)."""
    var geom = _flat(13, 11, 0.1)
    var solver = PolygonMeshHeatSolver(geom)
    var v = geom.mesh().vertex(40)
    var w = geom.mesh().vertex(100)
    var one = solver.extend_scalars(geom, [v], [2.5])
    for u in geom.mesh().vertices():
        assert_true(abs(one[u] - 2.5) < 1e-14)
    var twice = solver.extend_scalars(geom, [v, v, w], [1.0, 3.0, -1.0])
    var mean = solver.extend_scalars(geom, [v, w], [2.0, -1.0])
    for u in geom.mesh().vertices():
        assert_true(abs(twice[u] - mean[u]) < 1e-14)
    assert_true(abs(twice[v] - 2.0) < 0.1)
    assert_true(abs(twice[w] + 1.0) < 0.1)


def test_transport_lengths() raises:
    """Sources of one length give every vector that length; of different
    lengths, the lengths are extended as scalars."""
    var geom = _flat(13, 11, 0.1)
    var solver = PolygonMeshHeatSolver(geom)
    var v = geom.mesh().vertex(40)
    var w = geom.mesh().vertex(100)
    var same = solver.transport_tangent_vectors(
        geom, [v, w], [Vector2(0.6, 0.8), Vector2(-1.0, 0.0)]
    )
    for u in geom.mesh().vertices():
        assert_true(abs(same[u].norm() - 1.0) < 1e-14)
    var lengths = solver.extend_scalars(geom, [v, w], [1.0, 3.0])
    var different = solver.transport_tangent_vectors(
        geom, [v, w], [Vector2(1.0, 0.0), Vector2(0.0, 3.0)]
    )
    for u in geom.mesh().vertices():
        assert_true(abs(different[u].norm() - lengths[u]) < 1e-14)


def test_two_components() raises:
    """On two separate meshes in one (the second a copy of the first, so
    that the mean edge length, and so the time step, is the same), each
    component is solved and shifted on its own: the one with the sources
    as if it were alone, the other infinitely far (distance) or undefined
    (NaN)."""
    var a = _flat_mixed(7, 7, 0.2)
    var b = _flat_mixed(7, 7, 0.2, offset=49)
    var faces = a[0].copy()
    var ps = a[1].copy()
    for f in b[0]:
        faces.append(f.copy())
    for p in b[1]:
        ps.append(p + Vector3(5.0, 0.0, 0.0))
    var both = make_manifold_surface_mesh_and_geometry(faces, ps)
    var alone = make_manifold_surface_mesh_and_geometry(a[0], a[1])
    var solver = PolygonMeshHeatSolver(both)
    var single = PolygonMeshHeatSolver(alone)
    var d = solver.compute_distance(both, both.mesh().vertex(24))
    var e = single.compute_distance(alone, alone.mesh().vertex(24))
    var curve: List[Int] = [8, 9, 10, 17, 24, 23, 22, 15, 8]
    var phi = solver.compute_signed_distance(
        both, [_vertices(both.mesh(), curve)], LevelSetConstraint.NONE
    )
    var psi = single.compute_signed_distance(
        alone, [_vertices(alone.mesh(), curve)], LevelSetConstraint.NONE
    )
    var s = solver.extend_scalars(both, [both.mesh().vertex(3)], [1.5])
    for i in range(both.mesh().n_vertices()):
        var v = both.mesh().vertex(i)
        if i < 49:
            assert_true(
                abs(d[v] - e[alone.mesh().vertex(i)]) < 1e-12,
                String(t"{i} {d[v]} {e[alone.mesh().vertex(i)]}"),
            )
            assert_true(
                abs(phi[v] - psi[alone.mesh().vertex(i)]) < 1e-12,
                String(t"{i} {phi[v]} {psi[alone.mesh().vertex(i)]}"),
            )
            assert_true(abs(s[v] - 1.5) < 1e-14)
        else:
            assert_true(isinf(d[v]) and d[v] > 0)
            assert_true(isnan(phi[v]))
            assert_true(isnan(s[v]))


def test_errors() raises:
    var geom = _flat(7, 7, 0.2)
    var v = geom.mesh().vertex(3)
    var w = geom.mesh().vertex(4)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = PolygonMeshHeatSolver(geom, 0.0)
    var solver = PolygonMeshHeatSolver(geom)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = solver.compute_distance(geom, List[Vertex]())
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = solver.extend_scalars(geom, List[Vertex](), List[Float64]())
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = solver.extend_scalars(geom, [v, w], [1.0])
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = solver.transport_tangent_vectors(
            geom, List[Vertex](), List[Vector2]()
        )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = solver.transport_tangent_vectors(
            geom, [v, w], [Vector2(1.0, 0.0), Vector2(0.0, 0.0)]
        )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = solver.compute_signed_distance(geom, List[List[Vertex]]())
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = solver.compute_signed_distance(geom, [[v]])
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = solver.compute_signed_distance(geom, [[v, w, w]])
    var other = _flat(5, 5, 0.2)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        _ = solver.compute_distance(other, other.mesh().vertex(0))


def test_rejects_sources_off_the_mesh() raises:
    """A source or curve vertex out of range, or deleted, raises (the dense
    index of a deleted vertex is -1)."""
    var geom = _flat(7, 7, 0.2)
    var dead = geom.mesh().vertex(24)
    _ = geom.mesh_mut().remove_vertex(dead)
    geom.refresh()
    assert_true(geom.mesh().is_dead(dead))
    var solver = PolygonMeshHeatSolver(geom)
    var v = geom.mesh().vertex(3)
    for bad in [dead, Vertex(-1), Vertex(1_000_000)]:
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.compute_distance(geom, [v, bad])
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.extend_scalars(geom, [v, bad], [1.0, 2.0])
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.transport_tangent_vectors(
                geom, [v, bad], [Vector2(1.0, 0.0), Vector2(0.0, 1.0)]
            )
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.compute_signed_distance(geom, [[v, bad]])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
