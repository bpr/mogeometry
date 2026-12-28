# ===----------------------------------------------------------------------=== #
# mogeometry: tests of the vector heat method (scalar extension, tangent
# vector transport, the log map) against geometry-central
# (tests/data/vector_heat/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import cos, isnan, sin
from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from molina import real_vector

from mogeometry import (
    Edge,
    EdgeData,
    EdgeLengthGeometry,
    Face,
    Halfedge,
    IntrinsicGeometry,
    LogMapStrategy,
    ManifoldSurfaceMesh,
    Quantity,
    SurfacePoint,
    SurfacePointType,
    Vector2,
    Vector3,
    VectorHeatMethodSolver,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/vector_heat/reference.txt"
comptime EPS = 2.220446049250313e-16


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


@fieldwise_init
struct Source(Copyable, Movable):
    var kind: String
    var index: Int
    var coords: Vector3


struct Query(Copyable, Movable):
    var kind: String
    """`scalar`, `transport`, or `logmap`."""
    var t_coef: Float64
    var strategy: String
    var sources: List[Source]
    var values: List[Float64]
    var vectors: List[Vector2]
    var threw: Bool
    var stride: Int
    var vals: List[Float64]
    var vecs: List[Vector2]

    def __init__(out self, kind: String, t_coef: Float64):
        self.kind = kind
        self.t_coef = t_coef
        self.strategy = String()
        self.sources = List[Source]()
        self.values = List[Float64]()
        self.vectors = List[Vector2]()
        self.threw = False
        self.stride = 1
        self.vals = List[Float64]()
        self.vecs = List[Vector2]()


struct MeshCase(Copyable, Movable):
    var name: String
    var file: String
    var faces: List[List[Int]]
    var positions: List[Vector3]
    var delaunay: Bool
    var queries: List[Query]

    def __init__(out self, name: String):
        self.name = name
        self.file = String()
        self.faces = List[List[Int]]()
        self.positions = List[Vector3]()
        self.delaunay = False
        self.queries = List[Query]()


def _source(x: List[StringSpan[_]], mut k: Int) raises -> Source:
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
    return Source(kind, index, coords)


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
                case "delaunay":
                    c.delaunay = atol(x[1]) == 1
                case _:
                    var q = Query(String(x[0]), _bits(x[1]))
                    var k = 3
                    if q.kind == "logmap":
                        q.strategy = String(x[2])
                        q.sources.append(_source(x, k))
                    else:
                        for _ in range(atol(x[2])):
                            q.sources.append(_source(x, k))
                            if q.kind == "scalar":
                                q.values.append(_bits(x[k]))
                                k += 1
                            else:
                                q.vectors.append(
                                    Vector2(_bits(x[k]), _bits(x[k + 1]))
                                )
                                k += 2
                    var y = List(lines[i].split(" "))
                    i += 1
                    if y[0] == "threw":
                        q.threw = True
                    else:
                        q.stride = atol(y[1])
                        var n = atol(y[2])
                        for j in range(n):
                            if y[0] == "vals":
                                q.vals.append(_bits(y[3 + j]))
                            else:
                                q.vecs.append(
                                    Vector2(
                                        _bits(y[3 + 2 * j]), _bits(y[4 + 2 * j])
                                    )
                                )
                    c.queries.append(q^)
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


def _strategy(name: String) -> LogMapStrategy:
    if name == "affine_local":
        return LogMapStrategy.AFFINE_LOCAL
    if name == "affine_adaptive":
        return LogMapStrategy.AFFINE_ADAPTIVE
    return LogMapStrategy.VECTOR_HEAT


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #


comptime SCALAR_TOLERANCE = 64.0
"""Roundoffs (`EPS * max(1, scale)`, `scale` the largest reference value
of the query) between the port's extended scalars and geometry-central's
(observed at most 9). Two sparse factorizations solve the systems
(molina's and Eigen's), so results agree to the solves' conditioning."""

comptime TRANSPORT_TOLERANCE = 256.0
"""Roundoffs (`EPS * max(1, scale)`, `scale` the largest reference vector
length) between transported vectors (observed at most 92, on spot)."""

comptime LOG_MAP_TOLERANCE = 1024.0
"""Roundoffs between `VECTOR_HEAT` log maps, which add a Poisson solve
(observed at most 203, on spot, 2,930 vertices)."""

comptime AFFINE_TOLERANCE = 256.0
"""Roundoffs between `AFFINE_*` log maps at a vertex, times the ratio by
which its homogeneous coordinate falls short of the largest: the log
map divides by that coordinate, the heat that reached the vertex, so
the solves' errors grow by the ratio (it reaches 442,000 on the
jittered torus, where the port and geometry-central differ by 26,000
roundoffs; elsewhere at most 119, at ratios up to 3,000)."""


def _amplification(
    mut solver: VectorHeatMethodSolver,
    mut geom: Some[IntrinsicGeometry],
    source: SurfacePoint,
) raises -> VertexData[Float64]:
    """Returns, for an affine log map about `source`, how much smaller the
    homogeneous coordinate is at each vertex than its largest, at least 1.
    That coordinate is scalar heat flowed from the source's vertex (the
    last row of every affine transport is `[0, 0, 1]`); a point on an
    edge or in a face blends its vertices' maps, so the worst of them."""
    ref mesh = geom.mesh()
    var corners = List[Vertex]()
    match source.type:
        case .VERTEX:
            corners.append(source.vertex)
        case .EDGE:
            var he = mesh.halfedge(source.edge)
            corners.append(mesh.vertex(he))
            corners.append(mesh.tip_vertex(he))
        case _:
            for he in mesh.adjacent_halfedges(source.face):
                corners.append(mesh.vertex(he))
    var out = VertexData[Float64](geom.mesh(), 1.0)
    for c in corners:
        var delta = VertexData[Float64](geom.mesh(), 0.0)
        delta[c] = 1.0
        var heat = solver.scalar_diffuse(geom, delta)
        var top = 0.0
        for v in geom.mesh().vertices():
            top = max(top, abs(heat[v]))
        for v in geom.mesh().vertices():
            out[v] = max(out[v], top / abs(heat[v]))
    return out^


def _is_delaunay(mut geom: VertexPositionGeometry) raises -> Bool:
    geom.require[Quantity.EDGE_COTAN_WEIGHTS]()
    var out = True
    for e in geom.mesh().edges():
        if geom.edge_cotan_weights()[e] < -1e-6:
            out = False
    geom.unrequire[Quantity.EDGE_COTAN_WEIGHTS]()
    return out


def test_vector_heat_matches_geometry_central() raises:
    """Every query of every mesh: scalar extension and vector transport
    from vertices, edge points, and face points, and the log map by each
    strategy, at two time steps; on four non-Delaunay meshes (the vector
    heat operator factored by LU) and one Delaunay mesh (by Cholesky)."""
    var n_delaunay = 0
    for c in _cases():
        var geom = _geometry(c)
        assert_equal(_is_delaunay(geom), c.delaunay, c.name)
        if c.delaunay:
            n_delaunay += 1
        for q in c.queries:
            assert_true(not q.threw, c.name)
            var solver = VectorHeatMethodSolver(geom, q.t_coef)
            var points = List[SurfacePoint]()
            for s in q.sources:
                points.append(_point(geom.mesh(), s))
            var label = String(c.name, " ", q.kind, " ", q.strategy, " ")
            label += String(q.t_coef, ": ")
            var worst = 0.0
            var j = 0
            var k = 0
            if q.kind == "scalar":
                var got = solver.extend_scalar(geom, points, q.values)
                var scale = 1.0
                for x in q.vals:
                    scale = max(scale, abs(x))
                for v in geom.mesh().vertices():
                    if k % q.stride == 0:
                        var d = abs(got[v] - q.vals[j]) / (EPS * scale)
                        worst = max(worst, d)
                        j += 1
                    k += 1
                assert_equal(j, len(q.vals), label)
                assert_true(
                    worst <= SCALAR_TOLERANCE,
                    String(t"{label}{worst} roundoffs"),
                )
                continue
            var got: VertexData[Vector2]
            var allowed = VertexData[Float64](geom.mesh(), 1.0)
            var tolerance = TRANSPORT_TOLERANCE
            if q.kind == "transport":
                got = solver.transport_tangent_vectors(geom, points, q.vectors)
            else:
                var strategy = _strategy(q.strategy)
                got = solver.compute_log_map(geom, points[0], strategy)
                if strategy == LogMapStrategy.VECTOR_HEAT:
                    tolerance = LOG_MAP_TOLERANCE
                else:
                    tolerance = AFFINE_TOLERANCE
                    allowed = _amplification(solver, geom, points[0])
            var scale = 1.0
            for x in q.vecs:
                scale = max(scale, x.norm())
            for v in geom.mesh().vertices():
                if k % q.stride == 0:
                    var d = (got[v] - q.vecs[j]).norm() / (EPS * scale)
                    assert_true(
                        d <= tolerance * allowed[v],
                        String(t"{label}{d} roundoffs at vertex {k}")
                        + String(t" (allowed {tolerance * allowed[v]})"),
                    )
                    j += 1
                k += 1
            assert_equal(j, len(q.vecs), label)
    assert_equal(n_delaunay, 1)


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _flat_grid(n: Int, h: Float64) raises -> VertexPositionGeometry:
    """Builds an `n x n` grid of squares of side `h` in the plane, each cut
    into two right triangles (alternating diagonals): Delaunay."""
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


def _periodic(d: Int, n: Int) -> Int:
    """Returns `d` modulo `n`, in `[-n/2, n/2)`."""
    return (d + n + n // 2) % n - n // 2


def _flat_torus(n: Int, h: Float64) raises -> EdgeLengthGeometry:
    """Builds a flat torus: an `n x n` periodic grid of squares of side
    `h`, each cut into two right triangles, by its edge lengths (it has no
    embedding). Every vertex has angle sum `2 pi` and the connection has
    no holonomy, so parallel transport is the identity in the grid's
    frame. Vertex `i * n + j` is at grid point `(i, j)`."""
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
        var d = _grid_offset(mesh, mesh.halfedge(e), n, h)
        lengths[e] = d.norm()
    return EdgeLengthGeometry(mesh^, lengths^)


def _grid_offset(
    mesh: ManifoldSurfaceMesh, he: Halfedge, n: Int, h: Float64
) -> Vector2:
    """Returns the vector along `he` in the flat torus's grid frame."""
    var u = mesh.vertex(he).index()
    var w = mesh.tip_vertex(he).index()
    return Vector2(
        Float64(_periodic(w // n - u // n, n)) * h,
        Float64(_periodic(w % n - u % n, n)) * h,
    )


def test_transport_on_flat_torus_is_parallel() raises:
    """On a flat torus parallel transport is path independent, and the
    vector heat method keeps it exactly: diffused in the grid's frame,
    both components are the same scalar heat. So every transported
    vector is its neighbor's carried across the edge, to roundoff, with
    one source or several (directions alike, lengths extended)."""
    var geom = _flat_torus(12, 0.25)
    var solver = VectorHeatMethodSolver(geom)
    var got = solver.transport_tangent_vector(
        geom, geom.mesh().vertex(30), Vector2(0.3, -0.4)
    )
    geom.require[Quantity.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
    ref mesh = geom.mesh()
    ref transport = geom.transport_vectors_along_halfedge()
    var worst = 0.0
    for he in mesh.halfedges():
        var carried = transport[he] * got[mesh.vertex(he)]
        worst = max(worst, (carried - got[mesh.tip_vertex(he)]).norm())
    assert_true(worst <= 16 * EPS * 0.5, String(worst))
    geom.unrequire[Quantity.TRANSPORT_VECTORS_ALONG_HALFEDGE]()

    # a second source holding the first's vector, transported, times 3
    var at_far = got[geom.mesh().vertex(100)]
    var srcs: List[Vertex] = [geom.mesh().vertex(30), geom.mesh().vertex(100)]
    var xs: List[Vector2] = [Vector2(0.3, -0.4), at_far * 3.0]
    var many = solver.transport_tangent_vectors(geom, srcs, xs)
    var lengths = solver.extend_scalar(geom, srcs, [0.5, 1.5])
    for v in geom.mesh().vertices():
        var expected = got[v] * (lengths[v] / 0.5)
        assert_true((many[v] - expected).norm() <= 16 * EPS * 1.5)
        assert_true(lengths[v] >= 0.5 - 1e-14 and lengths[v] <= 1.5 + 1e-14)


def _torus_log_map_error(
    strategy: LogMapStrategy, n: Int
) raises -> Tuple[Float64, Float64]:
    """Returns, on an `n x n` flat torus of side 1, the worst and mean
    error of the log map about vertex 0 against the grid offset (its exact value
    inside the injectivity radius, 1/2), relative to the distance, at
    vertices from two rings out to a quarter of the period."""
    var h = 1.0 / Float64(n)
    var geom = _flat_torus(n, h)
    var solver = VectorHeatMethodSolver(geom)
    ref mesh = geom.mesh()
    var src = mesh.vertex(0)
    var log = solver.compute_log_map(geom, src, strategy)
    assert_true(log[src].norm() < 1e-15, String(log[src]))
    # the source's basis: along its halfedge
    var frame = _grid_offset(mesh, mesh.halfedge(src), n, h).unit()
    var worst = 0.0
    var total = 0.0
    var count = 0
    for v in mesh.vertices():
        var d = Vector2(
            Float64(_periodic(v.index() // n, n)) * h,
            Float64(_periodic(v.index() % n, n)) * h,
        )
        if d.norm() <= 2.5 * h or d.norm() > 0.25:
            continue
        var err = (log[v] - d / frame).norm() / d.norm()
        worst = max(worst, err)
        total += err
        count += 1
    return (worst, total / Float64(count))


def test_log_map_on_flat_torus() raises:
    """Inside the injectivity radius of a flat torus the log map is the
    grid offset. The affine strategies reproduce it but for the heat
    that wraps around the torus (the homogeneous point `z - w p` flows
    as scalar heat, so `z / w` would be exact in the plane); `VECTOR_HEAT`
    integrates a smoothed distance, so it errs more (here its lengths are
    short by about 0.6 edge lengths everywhere, and directions off the
    grid's axes turn by up to 5 degrees; geometry-central's do the same),
    and converges."""
    for strategy in [
        LogMapStrategy.AFFINE_LOCAL,
        LogMapStrategy.AFFINE_ADAPTIVE,
    ]:
        var e = _torus_log_map_error(strategy, 24)
        # observed 8.3e-5 (mean 1.2e-5)
        assert_true(e[0] < 2e-4, String(t"{strategy}: {e[0]}"))
    var coarse = _torus_log_map_error(LogMapStrategy.VECTOR_HEAT, 12)
    var fine = _torus_log_map_error(LogMapStrategy.VECTOR_HEAT, 24)
    # observed: worst 0.24 and 0.22, mean 0.21 and 0.14
    assert_true(fine[0] < 0.3, String(fine[0]))
    assert_true(fine[1] < 0.75 * coarse[1], String(t"{coarse[1]} {fine[1]}"))


def test_extend_scalar() raises:
    """One source: its value everywhere. Several: values between theirs,
    each source's own value at it on a mesh with heat concentrated
    there (a fine grid), and no sources: NaN."""
    var geom = _flat_grid(9, 0.125)
    var solver = VectorHeatMethodSolver(geom)
    ref mesh = geom.mesh()
    var one = solver.extend_scalar(geom, [mesh.vertex(10)], [3.25])
    for v in mesh.vertices():
        assert_true(abs(one[v] - 3.25) <= 4 * EPS * 3.25, String(one[v]))
    var p = SurfacePoint(mesh.face(7), Vector3(0.2, 0.3, 0.5))
    var two = solver.extend_scalar(
        geom, [SurfacePoint(mesh.vertex(0)), p], [-1.0, 2.0]
    )
    for v in mesh.vertices():
        assert_true(two[v] >= -1.0 - 1e-12 and two[v] <= 2.0 + 1e-12)
    assert_true(two[mesh.vertex(0)] < 0.0)
    assert_true(two[mesh.vertex(80)] > 1.0)
    var none = solver.extend_scalar(geom, List[Vertex](), List[Float64]())
    for v in mesh.vertices():
        assert_true(isnan(none[v]))
    var undefined = solver.transport_tangent_vectors(
        geom, List[Vertex](), List[Vector2]()
    )
    for v in mesh.vertices():
        assert_true(not undefined[v].is_defined())


def test_transport_keeps_length() raises:
    """One source: every vector has its length; on a curved mesh too."""
    var geom = _flat_grid(7, 0.2)
    ref mesh = geom.mesh()
    geom.vertex_positions_mut()[mesh.vertex(24)] = Vector3(0.6, 0.6, 0.3)
    var solver = VectorHeatMethodSolver(geom, 2.0)
    var got = solver.transport_tangent_vector(
        geom, mesh.vertex(8), Vector2(-0.3, 0.4)
    )
    for v in geom.mesh().vertices():
        assert_true(abs(got[v].norm() - 0.5) <= 4 * EPS)


def test_log_map_of_surface_points() raises:
    """A point at a vertex gives the vertex's log map, bit for bit; a
    point on an edge at `t = 0`, the tail's, rotated into the edge's
    basis (along its halfedge), so the edge's tip is on its first axis
    (at its length, for the affine strategies); at `t = 1`, the tip's,
    rotated likewise (to an ulp or two: the blend's multiply-adds may be
    fused)."""
    var geom = _flat_grid(9, 0.125)
    var solver = VectorHeatMethodSolver(geom)
    ref mesh = geom.mesh()
    var e = mesh.edge(mesh.halfedge(mesh.vertex(40)))
    var he = mesh.halfedge(e)
    var tail = mesh.vertex(he)
    var tip = mesh.tip_vertex(he)
    geom.require[Quantity.HALFEDGE_VECTORS_IN_VERTEX]()
    var tail_rot = geom.halfedge_vectors_in_vertex()[he].inv().normalize()
    var tip_rot = (
        -geom.halfedge_vectors_in_vertex()[mesh.twin(he)].inv().normalize()
    )
    geom.unrequire[Quantity.HALFEDGE_VECTORS_IN_VERTEX]()
    for strategy in [
        LogMapStrategy.VECTOR_HEAT,
        LogMapStrategy.AFFINE_LOCAL,
        LogMapStrategy.AFFINE_ADAPTIVE,
    ]:
        var at_tail = solver.compute_log_map(geom, tail, strategy)
        var at_tip = solver.compute_log_map(geom, tip, strategy)
        var as_point = solver.compute_log_map(
            geom, SurfacePoint(tail), strategy
        )
        var t0 = solver.compute_log_map(geom, SurfacePoint(e, 0.0), strategy)
        var t1 = solver.compute_log_map(geom, SurfacePoint(e, 1.0), strategy)
        for v in mesh.vertices():
            assert_equal(as_point[v], at_tail[v])
            var want0 = at_tail[v] * tail_rot
            var want1 = at_tip[v] * tip_rot
            assert_true((t0[v] - want0).norm() <= 4 * EPS * want0.norm())
            assert_true((t1[v] - want1).norm() <= 4 * EPS * want1.norm())
        assert_true(abs(t0[tip].y) < 0.02, String(strategy, t0[tip]))
        assert_true(t0[tip].x > 0.05, String(strategy, t0[tip]))
        if strategy != LogMapStrategy.VECTOR_HEAT:
            # (VECTOR_HEAT's lengths are short by about 0.6 edges here)
            assert_true(
                abs(t0[tip].x - 0.125) < 1e-3, String(strategy, t0[tip])
            )
        assert_true(t1[tip].norm() < 1e-15, String(strategy, t1[tip]))


def test_low_level_solves() raises:
    """`scalar_diffuse` and `vector_diffuse` invert `M + t L` and
    `M + t L_conn`; `poisson_solve` solves `L x = b - mean(b)` with
    `x = 0` at each component's first vertex."""
    var geom = _flat_grid(6, 0.2)
    ref mesh = geom.mesh()
    geom.vertex_positions_mut()[mesh.vertex(14)] = Vector3(0.4, 0.8, 0.25)
    var solver = VectorHeatMethodSolver(geom, 0.5)
    var b = VertexData[Float64](geom.mesh(), 0.0)
    var k = 0
    for v in geom.mesh().vertices():
        b[v] = sin(Float64(k))
        k += 1
    geom.require[Quantity.COTAN_LAPLACIAN]()
    geom.require[Quantity.VERTEX_LUMPED_MASS_MATRIX]()
    geom.require[Quantity.VERTEX_CONNECTION_LAPLACIAN]()
    var l = geom.cotan_laplacian().copy()
    var m = geom.vertex_lumped_mass_matrix().copy()
    var lc = geom.vertex_connection_laplacian().copy()
    geom.unrequire[Quantity.COTAN_LAPLACIAN]()
    geom.unrequire[Quantity.VERTEX_LUMPED_MASS_MATRIX]()
    geom.unrequire[Quantity.VERTEX_CONNECTION_LAPLACIAN]()
    var n = geom.mesh().n_vertices()
    var t = solver.short_time

    var x = solver.scalar_diffuse(geom, b)
    var xa = real_vector(n)
    var ba = real_vector(n)
    for v in geom.mesh().vertices():
        # SAFETY: the mesh is compressed, so indices are below `n`, the length
        # of the vectors here and of their products with the `n x n` matrices.
        xa.unsafe_set(v.index(), x[v])
        ba.unsafe_set(v.index(), b[v])
    var r = m @ xa
    var lx = l @ xa
    for i in range(n):
        assert_true(
            abs(r.unsafe_get(i) + t * lx.unsafe_get(i) - ba.unsafe_get(i))
            < 1e-14
        )

    var z = VertexData[Vector2](geom.mesh(), Vector2.zero())
    for v in geom.mesh().vertices():
        z[v] = Vector2(b[v], cos(Float64(v.index())))
    var y = solver.vector_diffuse(geom, z)
    var ya = real_vector(2 * n)
    for v in geom.mesh().vertices():
        # SAFETY: `ya`, and so `lcy`, has two entries per vertex.
        ya.unsafe_set(2 * v.index(), y[v].x)
        ya.unsafe_set(2 * v.index() + 1, y[v].y)
    var lcy = lc @ ya
    for v in geom.mesh().vertices():
        var i = v.index()
        var mi = m[i, i]
        var re = mi * y[v].x + t * lcy.unsafe_get(2 * i)
        var im = mi * y[v].y + t * lcy.unsafe_get(2 * i + 1)
        assert_true(abs(re - z[v].x) < 1e-14 and abs(im - z[v].y) < 1e-14)

    var phi = solver.poisson_solve(geom, b)
    assert_equal(phi[geom.mesh().vertex(0)], 0.0)
    var pa = real_vector(n)
    var mean = 0.0
    for v in geom.mesh().vertices():
        # SAFETY: `pa`, and so `lp`, has an entry per vertex.
        pa.unsafe_set(v.index(), phi[v])
        mean += b[v]
    mean /= Float64(n)
    var lp = l @ pa
    for v in geom.mesh().vertices():
        assert_true(abs(lp.unsafe_get(v.index()) - (b[v] - mean)) < 1e-13)


def test_poisson_on_two_components() raises:
    """Two separate patches: each is grounded at its first vertex, and
    the right-hand side's mean is removed from each."""
    var faces: List[List[Int]] = [[0, 1, 2], [1, 3, 2], [4, 5, 6], [5, 7, 6]]
    var ps: List[Vector3] = [
        Vector3(0.0, 0.0, 0.0),
        Vector3(1.0, 0.0, 0.0),
        Vector3(0.0, 1.0, 0.0),
        Vector3(1.0, 1.0, 0.2),
        Vector3(3.0, 0.0, 0.0),
        Vector3(4.0, 0.0, 0.0),
        Vector3(3.0, 1.0, 0.0),
        Vector3(4.0, 1.5, 0.0),
    ]
    var geom = make_manifold_surface_mesh_and_geometry(faces, ps)
    var solver = VectorHeatMethodSolver(geom)
    var b = VertexData[Float64](geom.mesh(), 0.0)
    var values: List[Float64] = [1.0, 2.0, -0.5, 0.25, 4.0, -1.0, 0.0, 3.0]
    for v in geom.mesh().vertices():
        b[v] = values[v.index()]
    var phi = solver.poisson_solve(geom, b)
    assert_equal(phi[geom.mesh().vertex(0)], 0.0)
    assert_equal(phi[geom.mesh().vertex(4)], 0.0)
    geom.require[Quantity.COTAN_LAPLACIAN]()
    var pa = real_vector(8)
    for v in geom.mesh().vertices():
        # SAFETY: `pa`, and so `lp`, has an entry for each of the 8 vertices.
        pa.unsafe_set(v.index(), phi[v])
    var lp = geom.cotan_laplacian() @ pa
    geom.unrequire[Quantity.COTAN_LAPLACIAN]()
    var means: List[Float64] = [
        (1.0 + 2.0 - 0.5 + 0.25) / 4.0,
        (4.0 - 1.0 + 0.0 + 3.0) / 4.0,
    ]
    for i in range(8):
        var want = values[i] - means[i // 4]
        assert_true(abs(lp.unsafe_get(i) - want) < 1e-13)


def test_solver_errors() raises:
    var geom = _flat_grid(5, 0.25)
    var solver = VectorHeatMethodSolver(geom)
    ref mesh = geom.mesh()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = solver.extend_scalar(geom, [mesh.vertex(0)], [1.0, 2.0])
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = solver.transport_tangent_vectors(
            geom, [mesh.vertex(0)], List[Vector2]()
        )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = solver.transport_tangent_vector(
            geom, mesh.vertex(0), Vector2(0.0, 0.0)
        )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = solver.transport_tangent_vectors(
            geom,
            [mesh.vertex(0), mesh.vertex(3)],
            [Vector2(1.0, 0.0), Vector2.undefined()],
        )
    var other = _flat_grid(4, 0.25)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        _ = solver.compute_log_map(other, other.mesh().vertex(0))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        _ = solver.extend_scalar(other, [other.mesh().vertex(0)], [1.0])
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        _ = solver.poisson_solve(other, VertexData[Float64](other.mesh(), 0.0))


def test_rejects_sources_off_the_mesh() raises:
    """A source out of range, or deleted, raises (the dense index of a
    deleted vertex is -1)."""
    var geom = _flat_grid(7, 0.25)
    # a collapse leaves the dead endpoint's handle without a dense index
    var he = geom.mesh().halfedge(Vertex(24))
    var a = geom.mesh().tail_vertex(he)
    var b = geom.mesh().tip_vertex(he)
    _ = geom.mesh_mut().collapse_edge_triangular(geom.mesh().edge(he))
    var dead = a if geom.mesh().is_dead(a) else b
    assert_true(geom.mesh().is_dead(dead))
    geom.refresh()
    var solver = VectorHeatMethodSolver(geom)
    var v = geom.mesh().vertex(0)
    for bad in [dead, Vertex(-1), Vertex(1_000_000)]:
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.extend_scalar(geom, [v, bad], [1.0, 2.0])
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.transport_tangent_vectors(
                geom, [v, bad], [Vector2(1.0, 0.0), Vector2(0.0, 1.0)]
            )
        for strategy in [
            LogMapStrategy.VECTOR_HEAT,
            LogMapStrategy.AFFINE_LOCAL,
            LogMapStrategy.AFFINE_ADAPTIVE,
        ]:
            with assert_raises(
                check=lambda (e: GeometryError): e.kind == .index
            ):
                _ = solver.compute_log_map(geom, bad, strategy)
    for bad in [
        SurfacePoint(dead),
        SurfacePoint(Edge(1_000_000), 0.5),
        SurfacePoint(Face(1_000_000), Vector3(0.2, 0.3, 0.5)),
    ]:
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.extend_scalar(geom, [bad], [1.0])
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.transport_tangent_vectors(geom, [bad], [Vector2(1, 0)])
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.compute_log_map(geom, bad)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
