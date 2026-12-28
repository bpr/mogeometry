# ===----------------------------------------------------------------------=== #
# mogeometry: tests of geodesic distance (the heat method) and of the
# intrinsic mollification and Delaunay flips its robust Laplacian uses,
# against geometry-central (tests/data/distance/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import isfinite, sqrt
from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_equal,
    assert_raises,
    assert_true,
)

from molina import real_vector

from mogeometry import (
    EdgeData,
    EdgeLengthGeometry,
    Face,
    FlipType,
    HeatMethodDistanceSolver,
    ManifoldSurfaceMesh,
    Quantity,
    SurfacePoint,
    SurfacePointType,
    Vector3,
    Vertex,
    VertexPositionGeometry,
    check_adjacent,
    flip_to_delaunay,
    heat_method_distance,
    make_manifold_surface_mesh_and_geometry,
    mollify_intrinsic,
    mollify_intrinsic_absolute,
    on_same_element,
    read_manifold_surface_mesh,
    shared_edge,
    shared_face,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/distance/reference.txt"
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


struct DistCase(Copyable, Movable):
    var t_coef: Float64
    var robust: Bool
    var sources: List[Source]
    var threw: Bool
    var stride: Int
    var dist: List[Float64]

    def __init__(out self, t_coef: Float64, robust: Bool):
        self.t_coef = t_coef
        self.robust = robust
        self.sources = List[Source]()
        self.threw = False
        self.stride = 1
        self.dist = List[Float64]()


struct Idt(Copyable, Movable):
    var flip_type: FlipType
    var threw: Bool
    var n_flips: Int
    var stride: Int
    var faces: List[List[Int]]
    var lengths: List[Float64]

    def __init__(out self, flip_type: FlipType):
        self.flip_type = flip_type
        self.threw = False
        self.n_flips = 0
        self.stride = 1
        self.faces = List[List[Int]]()
        self.lengths = List[Float64]()


@fieldwise_init
struct Mollify(Copyable, Movable):
    var factor: Float64
    var stride: Int
    var lengths: List[Float64]


struct MeshCase(Copyable, Movable):
    var name: String
    var file: String
    var faces: List[List[Int]]
    var positions: List[Vector3]
    var mollify: List[Mollify]
    var idt: List[Idt]
    var cases: List[DistCase]

    def __init__(out self, name: String):
        self.name = name
        self.file = String()
        self.faces = List[List[Int]]()
        self.positions = List[Vector3]()
        self.mollify = List[Mollify]()
        self.idt = List[Idt]()
        self.cases = List[DistCase]()


def _strided(x: List[StringSpan[_]], at: Int) raises -> List[Float64]:
    """Returns the values of `STRIDE N V0 V1 ...` starting at word `at`."""
    var out = List[Float64]()
    for k in range(atol(x[at + 1])):
        out.append(_bits(x[at + 2 + k]))
    return out^


def _face_lines(
    lines: List[StringSpan[_]], mut i: Int, n: Int
) raises -> List[List[Int]]:
    var out = List[List[Int]]()
    for _ in range(n):
        var y = List(lines[i].split(" "))
        i += 1
        var face = List[Int]()
        for k in range(1, len(y)):
            face.append(atol(y[k]))
        out.append(face^)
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
                case "file":
                    c.file = String(x[1])
                case "faces":
                    c.faces = _face_lines(lines, i, atol(x[1]))
                case "positions":
                    for k in range(atol(x[1]) // 3):
                        c.positions.append(
                            Vector3(
                                _bits(x[2 + 3 * k]),
                                _bits(x[3 + 3 * k]),
                                _bits(x[4 + 3 * k]),
                            )
                        )
                case "mollify":
                    c.mollify.append(
                        Mollify(_bits(x[1]), atol(x[2]), _strided(x, 2))
                    )
                case "idt":
                    var r = Idt(
                        FlipType.EUCLIDEAN if x[1]
                        == "euclidean" else FlipType.HYPERBOLIC
                    )
                    if x[2] == "threw":
                        r.threw = True
                    else:
                        r.n_flips = atol(x[2])
                        var y = List(lines[i].split(" "))  # flipped STRIDE F
                        i += 1
                        r.stride = atol(y[1])
                        r.faces = _face_lines(lines, i, atol(y[2]))
                        var z = List(
                            lines[i].split(" ")
                        )  # lengths STRIDE N ...
                        i += 1
                        r.lengths = _strided(z, 1)
                    c.idt.append(r^)
                case "case":
                    var d = DistCase(_bits(x[1]), atol(x[2]) == 1)
                    var k = 4
                    for _ in range(atol(x[3])):
                        var kind = String(x[k])
                        var index = atol(x[k + 1])
                        k += 2
                        var coords = Vector3.zero()
                        if kind == "e":
                            coords = Vector3(_bits(x[k]), 0.0, 0.0)
                            k += 1
                        elif kind == "f":
                            coords = Vector3(
                                _bits(x[k]), _bits(x[k + 1]), _bits(x[k + 2])
                            )
                            k += 3
                        d.sources.append(Source(kind, index, coords))
                    var y = List(lines[i].split(" "))
                    i += 1
                    if y[0] == "threw":
                        d.threw = True
                    else:
                        d.stride = atol(y[1])
                        d.dist = _strided(y, 1)
                    c.cases.append(d^)
                case _:
                    raise Error(t"unexpected line: {x[0]}")
        out.append(c^)
    return out^


def _geometry(c: MeshCase) raises -> VertexPositionGeometry:
    if c.file:
        return read_manifold_surface_mesh(c.file)
    return make_manifold_surface_mesh_and_geometry(c.faces, c.positions)


def _points(
    mesh: ManifoldSurfaceMesh, sources: List[Source]
) -> List[SurfacePoint]:
    var out = List[SurfacePoint]()
    for s in sources:
        match s.kind:
            case "v":
                out.append(SurfacePoint(mesh.vertex(s.index)))
            case "e":
                out.append(SurfacePoint(mesh.edge(s.index), s.coords.x))
            case _:
                out.append(SurfacePoint(mesh.face(s.index), s.coords))
    return out^


def _roundoffs(got: Float64, want: Float64) -> Float64:
    return abs(got - want) / (EPS * max(1.0, abs(want)))


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #


comptime DISTANCE_TOLERANCE = 1024.0
"""Roundoffs (`EPS * max(1, |d|)`) between the port's distances and
geometry-central's. Two sparse factorizations (molina's and Eigen's
`SimplicialLDLT`, with different orderings) solve the heat and Poisson
systems, so the distances differ by the solves' conditioning, which
grows with the mesh; and the gradient is taken in the face frames, which
the port lays out by the law of cosines where geometry-central uses
`sqrt(l^2 - h^2)` (AGENTS.md, Testing). Observed: at most 123 roundoffs,
and 378 on spot with the robust Laplacian (2,930 vertices)."""


def test_distance_matches_geometry_central() raises:
    """Every case of every mesh: sources at vertices, along edges, and in
    faces, three time steps, and the robust Laplacian. Where
    geometry-central threw (the robust Laplacian on a mesh with
    boundary; see `simple_idt`), the port must not, and its sources must
    still sit at zero."""
    var n_threw = 0
    for c in _cases():
        var geom = _geometry(c)
        for d in c.cases:
            var solver = HeatMethodDistanceSolver(geom, d.t_coef, d.robust)
            var points = _points(geom.mesh(), d.sources)
            var got = solver.compute_distance(geom, points)
            if d.threw:
                assert_true(d.robust, c.name)
                assert_true(geom.mesh().has_boundary(), c.name)
                n_threw += 1
                for v in geom.mesh().vertices():
                    assert_true(got[v] >= -1e-9, c.name)
                continue
            var worst = 0.0
            var k = 0
            var j = 0
            for v in geom.mesh().vertices():
                if k % d.stride == 0:
                    worst = max(worst, _roundoffs(got[v], d.dist[j]))
                    j += 1
                k += 1
            assert_equal(j, len(d.dist), c.name)
            assert_true(
                worst <= DISTANCE_TOLERANCE,
                String(t"{c.name} t {d.t_coef} robust {d.robust}: ")
                + String(t"{worst} roundoffs"),
            )
    assert_equal(n_threw, 2)


def _compare_lengths(
    mesh: ManifoldSurfaceMesh,
    got: EdgeData[Float64],
    stride: Int,
    want: List[Float64],
    what: String,
) raises:
    var k = 0
    var j = 0
    for e in mesh.edges():
        if k % stride == 0:
            assert_true(
                _roundoffs(got[e], want[j]) <= 16.0,
                String(t"{what} edge {e}: {got[e]} vs {want[j]}"),
            )
            j += 1
        k += 1
    assert_equal(j, len(want), what)


def test_mollify_matches_geometry_central() raises:
    """`mollify_intrinsic` with a tiny factor (no change on these meshes)
    and a large one (every edge lengthened)."""
    for c in _cases():
        var geom = _geometry(c)
        geom.require[Quantity.EDGE_LENGTHS]()
        for m in c.mollify:
            var lengths = geom.edge_lengths().copy()
            mollify_intrinsic(geom.mesh(), lengths, m.factor)
            _compare_lengths(
                geom.mesh(), lengths, m.stride, m.lengths, c.name + " mollify"
            )


def test_delaunay_flips_match_geometry_central() raises:
    """`flip_to_delaunay` in both geometries: the same number of flips,
    the same faces after, and the same lengths in roundoffs. On a mesh
    with boundary geometry-central throws; the port flips the interior
    edges and leaves every edge Delaunay."""
    for c in _cases():
        var geom = _geometry(c)
        geom.require[Quantity.EDGE_LENGTHS]()
        for r in c.idt:
            var mesh = geom.mesh().copy()
            var lengths = geom.edge_lengths().copy()
            var n = flip_to_delaunay(mesh, lengths, r.flip_type)
            var what = String(c.name, " ", r.flip_type)
            if r.threw:
                assert_true(mesh.has_boundary(), what)
                if r.flip_type == FlipType.EUCLIDEAN:
                    _check_delaunay(mesh^, lengths^, what)
                continue
            assert_equal(n, r.n_flips, what)
            var faces = mesh.get_face_vertex_list()
            var j = 0
            for k in range(0, len(faces), r.stride):
                assert_true(faces[k] == r.faces[j], String(t"{what} face {k}"))
                j += 1
            assert_equal(j, len(r.faces), what)
            _compare_lengths(mesh, lengths, r.stride, r.lengths, what)


def _check_delaunay(
    var mesh: ManifoldSurfaceMesh, var lengths: EdgeData[Float64], what: String
) raises:
    """Checks that every interior edge's cotan weight is at least -1e-6."""
    var g = EdgeLengthGeometry(mesh^, lengths^)
    g.require[Quantity.EDGE_COTAN_WEIGHTS]()
    for e in g.mesh().edges():
        if not g.mesh().is_boundary(e):
            assert_true(
                g.edge_cotan_weights()[e] >= -1e-6, String(t"{what} edge {e}")
            )


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _flat_grid(n: Int, h: Float64) raises -> VertexPositionGeometry:
    """Builds an `n x n` grid of squares of side `h` in the plane, each cut
    into two right triangles (alternating diagonals)."""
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


def test_distance_at_sources() raises:
    """A vertex source sits at exactly zero, and a source given as the
    same point in a face (barycentric `(1, 0, 0)` and its rotations) or
    at an edge's end gives exactly the same distances."""
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var solver = HeatMethodDistanceSolver(geom)
    ref mesh = geom.mesh()
    var v = mesh.vertex(17)
    var d = solver.compute_distance(geom, v)
    assert_equal(d[v], 0.0)
    for f in mesh.adjacent_faces(v):
        var p = SurfacePoint(v).in_face(mesh, f)
        var df = solver.compute_distance(geom, p)
        for w in mesh.vertices():
            assert_equal(df[w], d[w])
    for e in mesh.adjacent_edges(v):
        var p = SurfacePoint(v).in_edge(mesh, e)
        var de = solver.compute_distance(geom, p)
        for w in mesh.vertices():
            assert_equal(de[w], d[w])
    # the one-off function is the default solver
    var once = heat_method_distance(geom, v)
    for w in mesh.vertices():
        assert_equal(once[w], d[w])


def _flat_error(n: Int) raises -> Tuple[Float64, Float64]:
    """Measures the heat method's distance from the center of an `n x n`
    grid on the unit square against the Euclidean one beyond radius 0.25:
    returns its worst relative error and its mean absolute error."""
    var h = 1.0 / Float64(n - 1)
    var geom = _flat_grid(n, h)
    ref mesh = geom.mesh()
    var center = mesh.vertex((n // 2) * n + n // 2)
    var d = HeatMethodDistanceSolver(geom).compute_distance(geom, center)
    var worst = 0.0
    var total = 0.0
    var count = 0
    for v in mesh.vertices():
        var i = v.index() // n - n // 2
        var j = v.index() % n - n // 2
        var r = h * sqrt(Float64(i * i + j * j))
        if r > 0.25:
            worst = max(worst, abs(d[v] - r) / r)
            total += abs(d[v] - r)
            count += 1
    return (worst, total / Float64(count))


def test_distance_flat_grid() raises:
    """On a flat grid the distance from the center approaches the
    Euclidean one as the grid is refined (the method is first-order
    accurate at best): beyond radius 0.25, the mean error drops from
    0.011 (21 x 21) to 0.0065 (41 x 41), and the worst relative error on
    the finer grid is 3.7% (observed)."""
    var coarse = _flat_error(21)
    var fine = _flat_error(41)
    assert_true(fine[1] < coarse[1] / 1.5, String(t"{coarse[1]} {fine[1]}"))
    assert_true(fine[0] < 0.04, String(fine[0]))


def test_distance_multiple_sources() raises:
    """From two vertices, the distance approximates the nearer one's:
    near each source it matches that source's own distance closely."""
    comptime N = 31
    var h = 1.0 / Float64(N - 1)
    var geom = _flat_grid(N, h)
    ref mesh = geom.mesh()
    var a = mesh.vertex(5 * N + 5)
    var b = mesh.vertex(25 * N + 25)
    var solver = HeatMethodDistanceSolver(geom)
    var both = solver.compute_distance(geom, [a, b])
    var from_a = solver.compute_distance(geom, a)
    var from_b = solver.compute_distance(geom, b)
    for v in mesh.vertices():
        var nearer = min(from_a[v], from_b[v])
        assert_true(abs(both[v] - nearer) < 0.05, String(v))


def test_robust_on_delaunay_mesh_is_plain() raises:
    """On a flat grid of right triangles nothing is flipped (the
    diagonals' weights are zero) or mollified, so the robust solver gives
    bit for bit the plain one's distances on an `EdgeLengthGeometry` of
    the same lengths (it builds one), though the mesh has boundary (where
    geometry-central throws). From positions they differ in roundoff."""
    var geom = _flat_grid(9, 0.125)
    geom.require[Quantity.EDGE_LENGTHS]()
    var lengths = EdgeLengthGeometry(
        geom.mesh().copy(),
        geom.edge_lengths().copy(),
    )
    var v = geom.mesh().vertex(20)
    var plain = HeatMethodDistanceSolver(lengths).compute_distance(lengths, v)
    var robust = HeatMethodDistanceSolver(geom, 1.0, True).compute_distance(
        geom, v
    )
    var from_positions = HeatMethodDistanceSolver(geom).compute_distance(
        geom, v
    )
    for w in geom.mesh().vertices():
        assert_equal(robust[w], plain[w])
        assert_true(abs(from_positions[w] - plain[w]) < 1e-8)


def test_robust_on_degenerate_face() raises:
    """A grid vertex moved onto the opposite edge of one of its triangles
    makes that triangle flat, with an angle of 180 degrees: the plain
    solver's cotan weights are infinite, so it fails or gives non-finite
    distances; the robust one (mollified lengths, then flips) gives
    finite distances, zero at the source and growing away from it."""
    comptime N = 7
    var geom = _flat_grid(N, 1.0)
    # vertex (2, 2) is in the triangle (2, 2), (3, 3), (2, 3); put it on
    # the segment between the other two
    var a = geom.mesh().vertex(2 * N + 2)
    geom.vertex_positions_mut()[a] = Vector3(2.5, 3.0, 0.0)
    var source = geom.mesh().vertex(0)
    var plain_failed = False
    try:
        var plain = HeatMethodDistanceSolver(geom).compute_distance(
            geom, source
        )
        for w in geom.mesh().vertices():
            if not isfinite(plain[w]):
                plain_failed = True
    except:
        plain_failed = True
    assert_true(plain_failed)
    var d = HeatMethodDistanceSolver(geom, 1.0, True).compute_distance(
        geom, source
    )
    assert_equal(d[source], 0.0)
    for w in geom.mesh().vertices():
        assert_true(isfinite(d[w]) and d[w] >= 0.0, String(w))
    ref mesh = geom.mesh()
    assert_true(d[mesh.vertex(N * N - 1)] > d[mesh.vertex(N + 1)])


def test_solver_errors() raises:
    """The solver refuses a geometry with another vertex count, and a
    right-hand side of the wrong length."""
    var geom = _flat_grid(5, 1.0)
    var other = _flat_grid(6, 1.0)
    var solver = HeatMethodDistanceSolver(geom)
    var raised = False
    try:
        _ = solver.compute_distance(other, other.mesh().vertex(0))
    except:
        raised = True
    assert_true(raised)
    raised = False
    try:
        _ = solver.compute_distance_rhs(real_vector(7))
    except:
        raised = True
    assert_true(raised)
    # an unshifted solve from a hand-made right-hand side
    var rhs = real_vector(25)
    # SAFETY: `rhs`, and so `raw` below, has an entry for each of the grid's 25
    # vertices.
    rhs.unsafe_set(12, 1.0)
    var raw = solver.compute_distance_rhs(rhs)
    var d = solver.compute_distance(geom, geom.mesh().vertex(12))
    var shift = d[geom.mesh().vertex(12)] - raw.unsafe_get(12)
    for i in range(25):
        var w = geom.mesh().vertex(i)
        assert_true(abs(raw.unsafe_get(i) + shift - d[w]) < 1e-12)


# ===----------------------------------------------------------------------=== #
# Mollification and flips
# ===----------------------------------------------------------------------=== #


def test_mollify_degenerate() raises:
    """A flat triangle `1 + 1 = 2` gets exactly the margin: every edge
    lengthened by `delta`, after which `l_a + l_b - l_c = delta` for the
    long edge; a margin already met changes nothing."""
    var geom = make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2]],
        [
            Vector3(0.0, 0.0, 0.0),
            Vector3(2.0, 0.0, 0.0),
            Vector3(1.0, 0.0, 0.0),
        ],
    )
    geom.require[Quantity.EDGE_LENGTHS]()
    ref mesh = geom.mesh()
    var lengths = geom.edge_lengths().copy()
    mollify_intrinsic_absolute(mesh, lengths, 0.25)
    var total = 0.0
    for e in mesh.edges():
        assert_equal(lengths[e], geom.edge_lengths()[e] + 0.25)
        total += lengths[e]
    assert_equal(total, 4.75)
    var again = lengths.copy()
    mollify_intrinsic_absolute(mesh, again, 0.25)
    for e in mesh.edges():
        assert_equal(again[e], lengths[e])


def test_flip_to_delaunay_flat() raises:
    """A flat square cut along its long diagonal by a rhombus-like
    layout: the bad diagonal is flipped to the short one, with the
    planar length; flipping again changes nothing."""
    # a kite: the diagonal 0-2 has two angles of more than 90 degrees
    var geom = make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2], [0, 2, 3]],
        [
            Vector3(0.0, 0.0, 0.0),
            Vector3(1.0, -0.2, 0.0),
            Vector3(2.0, 0.0, 0.0),
            Vector3(1.0, 0.2, 0.0),
        ],
    )
    geom.require[Quantity.EDGE_LENGTHS]()
    var mesh = geom.mesh().copy()
    var lengths = geom.edge_lengths().copy()
    assert_equal(flip_to_delaunay(mesh, lengths), 1)
    var diagonal = mesh.connecting_edge(mesh.vertex(1), mesh.vertex(3))
    assert_true(diagonal.is_valid())
    assert_true(abs(lengths[diagonal] - 0.4) < 1e-15)
    assert_equal(flip_to_delaunay(mesh, lengths), 0)
    _check_delaunay(mesh^, lengths^, "kite")


# ===----------------------------------------------------------------------=== #
# SurfacePoint
# ===----------------------------------------------------------------------=== #


def test_surface_point_conversions() raises:
    """`in_some_face`, `in_face`, `in_edge`, `along_halfedge`, and
    `nearest_vertex` agree on where a point is: each conversion
    interpolates the positions to the same place."""
    var geom = _flat_grid(4, 1.0)
    ref mesh = geom.mesh()
    ref pos = geom.vertex_positions()
    for v in mesh.vertices():
        var p = SurfacePoint(v)
        var at = pos[v]
        assert_true(p.in_some_face(mesh).interpolate(mesh, pos) == at)
        for f in mesh.adjacent_faces(v):
            assert_true(p.in_face(mesh, f).interpolate(mesh, pos) == at)
        for e in mesh.adjacent_edges(v):
            assert_true(p.in_edge(mesh, e).interpolate(mesh, pos) == at)
        assert_equal(p.in_some_face(mesh).nearest_vertex(mesh), v)
    for e in mesh.edges():
        var p = SurfacePoint(e, 0.25)
        var he = mesh.halfedge(e)
        var at = 0.75 * pos[mesh.vertex(he)] + 0.25 * pos[mesh.tip_vertex(he)]
        assert_true((p.interpolate(mesh, pos) - at).norm() < 1e-15)
        assert_true(
            (p.in_some_face(mesh).interpolate(mesh, pos) - at).norm() < 1e-15
        )
        for f in mesh.adjacent_faces(e):
            assert_true(
                (p.in_face(mesh, f).interpolate(mesh, pos) - at).norm() < 1e-15
            )
        assert_true(p.in_edge(mesh, e) == p)
        assert_equal(p.nearest_vertex(mesh), mesh.vertex(he))
        var q = SurfacePoint.along_halfedge(mesh, mesh.twin(he), 0.75)
        assert_true(q == p)
    var f = mesh.face(3)
    var p = SurfacePoint(f, Vector3(0.1, 0.7, 0.2))
    assert_true(p.in_some_face(mesh) == p)
    assert_true(p.in_face(mesh, f) == p)
    assert_equal(
        p.nearest_vertex(mesh), mesh.vertex(mesh.next(mesh.halfedge(f)))
    )


def test_surface_point_errors_and_validation() raises:
    """Conversions to a face or edge the point is not on raise;
    `validate` rejects invalid elements and coordinates out of range."""
    var geom = _flat_grid(4, 1.0)
    ref mesh = geom.mesh()
    var v = mesh.vertex(0)
    var far = mesh.face(mesh.n_faces() - 1)
    var raised = False
    try:
        _ = SurfacePoint(v).in_face(mesh, far)
    except:
        raised = True
    assert_true(raised)
    raised = False
    try:
        _ = SurfacePoint(v).in_edge(mesh, mesh.edge(mesh.n_edges() - 1))
    except:
        raised = True
    assert_true(raised)
    SurfacePoint(v).validate()
    SurfacePoint(mesh.edge(0), 0.5).validate()
    SurfacePoint(far, Vector3(0.2, 0.3, 0.5)).validate()
    var bad = List[SurfacePoint]()
    bad.append(SurfacePoint())
    bad.append(SurfacePoint(mesh.edge(0), 1.5))
    bad.append(SurfacePoint(mesh.edge(0), SurfacePoint().t_edge))
    bad.append(SurfacePoint(far, Vector3(-0.1, 0.6, 0.5)))
    bad.append(SurfacePoint(far, Vector3(0.5, 0.6, 0.5)))
    for p in bad:
        raised = False
        try:
            p.validate()
        except:
            raised = True
        assert_true(raised, String(p))
    assert_equal(
        String(SurfacePoint(mesh.edge(2), 0.5)),
        "[SurfacePoint: type=Edge, edge= e_2 t_edge= 0.5]",
    )


def test_surface_point_adjacency() raises:
    """`check_adjacent`, `on_same_element`, `shared_face`, and
    `shared_edge` around one face of a grid."""
    var geom = _flat_grid(4, 1.0)
    ref mesh = geom.mesh()
    var f = mesh.face(4)
    var he = mesh.halfedge(f)
    var a = mesh.vertex(he)
    var b = mesh.tip_vertex(he)
    var e = mesh.edge(he)
    var pf = SurfacePoint(f, Vector3(0.2, 0.3, 0.5))
    var pa = SurfacePoint(a)
    var pb = SurfacePoint(b)
    var pe = SurfacePoint(e, 0.5)
    assert_true(check_adjacent(mesh, pa, pb))
    assert_true(check_adjacent(mesh, pa, pe) and check_adjacent(mesh, pe, pa))
    assert_true(check_adjacent(mesh, pa, pf) and check_adjacent(mesh, pf, pa))
    assert_true(check_adjacent(mesh, pe, pf) and check_adjacent(mesh, pf, pe))
    assert_true(check_adjacent(mesh, pf, pf))
    assert_true(not check_adjacent(mesh, pa, pa))
    var far = SurfacePoint(mesh.vertex(mesh.n_vertices() - 1))
    assert_true(not check_adjacent(mesh, pa, far))
    assert_true(on_same_element(pe, SurfacePoint(e, 0.9)))
    assert_true(not on_same_element(pe, pa))
    assert_true(shared_face(mesh, pf, pa) == f)
    var s = shared_face(mesh, pe, pf)
    assert_true(s == f)
    assert_true(not shared_face(mesh, pa, far).is_valid())
    assert_true(shared_edge(mesh, pa, pb) == e)
    assert_true(shared_edge(mesh, pa, pe) == e)
    assert_true(shared_edge(mesh, pe, pb) == e)
    assert_true(shared_edge(mesh, pe, SurfacePoint(e, 0.1)) == e)
    assert_true(not shared_edge(mesh, pa, pf).is_valid())
    assert_true(not shared_edge(mesh, pa, far).is_valid())
    assert_true(SurfacePoint().type == SurfacePointType.VERTEX)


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
    var solver = HeatMethodDistanceSolver(geom)
    for bad in [dead, Vertex(-1), Vertex(1_000_000)]:
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.compute_distance(geom, bad)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
        _ = solver.compute_distance(
            geom, [SurfacePoint(Face(1_000_000), Vector3(0.2, 0.3, 0.5))]
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
