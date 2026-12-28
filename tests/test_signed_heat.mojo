# ===----------------------------------------------------------------------=== #
# mogeometry: tests of the signed heat method against geometry-central
# (tests/data/signed_heat/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import isfinite, sqrt
from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from mogeometry import (
    Curve,
    LevelSetConstraint,
    ManifoldSurfaceMesh,
    SignedHeatOptions,
    SignedHeatSolver,
    SurfacePoint,
    Vector3,
    Vertex,
    VertexPositionGeometry,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/signed_heat/reference.txt"
comptime EPS = 2.220446049250313e-16
comptime TOLERANCE = 1024.0
"""Roundoffs of the query's largest value (observed worst: 336, a curve
through faces with its normals preserved; most families under 100)."""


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


@fieldwise_init
struct CurveSpec(Copyable, Movable):
    var signed: Bool
    var nodes: List[Source]


struct Query(Copyable, Movable):
    var t_coef: Float64
    var preserve: Bool
    var constraint: String
    var soft: Float64
    var curves: List[CurveSpec]
    var points: List[Source]
    var threw: Bool
    var stride: Int
    var vals: List[Float64]

    def __init__(out self):
        self.t_coef = 1.0
        self.preserve = False
        self.constraint = String()
        self.soft = -1.0
        self.curves = List[CurveSpec]()
        self.points = List[Source]()
        self.threw = False
        self.stride = 1
        self.vals = List[Float64]()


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


def _sources(x: List[StringSpan[_]], start: Int) raises -> List[Source]:
    var out = List[Source]()
    var k = start + 1
    for _ in range(atol(x[start])):
        out.append(_source(x, k))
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
                case "query":
                    var q = Query()
                    q.t_coef = _bits(x[1])
                    q.preserve = atol(x[2]) == 1
                    q.constraint = String(x[3])
                    q.soft = _bits(x[4])
                    for _ in range(atol(x[5])):
                        var y = List(lines[i].split(" "))
                        i += 1
                        q.curves.append(
                            CurveSpec(atol(y[1]) == 1, _sources(y, 2))
                        )
                    var z = List(lines[i].split(" "))
                    i += 1
                    q.points = _sources(z, 1)
                    var r = List(lines[i].split(" "))
                    i += 1
                    if r[0] == "threw":
                        q.threw = True
                    else:
                        q.stride = atol(r[1])
                        for j in range(atol(r[2])):
                            q.vals.append(_bits(r[3 + j]))
                    c.queries.append(q^)
                case _:
                    raise Error(t"unexpected line: {x[0]}")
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


def _constraint(name: String) -> LevelSetConstraint:
    if name == "none":
        return LevelSetConstraint.NONE
    if name == "multiple":
        return LevelSetConstraint.MULTIPLE
    return LevelSetConstraint.ZERO_SET


def _invalid_input(q: Query) -> Bool:
    """Returns whether the query is one geometry-central rejects: a point
    source off the vertices, or an unsigned curve off the edges."""
    for p in q.points:
        if p.kind != "v":
            return True
    for c in q.curves:
        if not c.signed:
            for p in c.nodes:
                if p.kind != "v":
                    return True
    return False


def _family(q: Query) -> String:
    var kinds = String()
    for c in q.curves:
        var through_faces = False
        for p in c.nodes:
            if p.kind != "v":
                through_faces = True
        kinds += "signed" if c.signed else "unsigned"
        kinds += "-faces " if through_faces else " "
    if len(q.points) > 0:
        kinds += "points "
    kinds += q.constraint
    if q.soft >= 0:
        kinds += " soft"
    if q.preserve:
        kinds += " preserve"
    return kinds


def test_signed_heat_matches_geometry_central() raises:
    """Every query of every mesh, on one solver per mesh as the driver
    ran them: signed curves along edges and through faces, unsigned
    curves and points, each level-set constraint, soft constraints,
    preserved normals, a curve with a gap, two time steps. Where
    geometry-central's singular level-set system failed to factor, the
    port (which grounds it) must give finite values."""
    var worst = Dict[String, Float64]()
    var n_singular = 0
    for c in _cases():
        var geom = _geometry(c)
        var solver = SignedHeatSolver(geom)
        var t_coef = 1.0
        var k_query = 0
        for q in c.queries:
            k_query += 1
            if q.t_coef != t_coef:
                t_coef = q.t_coef
                solver.set_diffusion_time_coefficient(t_coef)
            ref mesh = geom.mesh()
            var curves = List[Curve]()
            for cs in q.curves:
                var nodes = List[SurfacePoint]()
                for s in cs.nodes:
                    nodes.append(_point(mesh, s))
                curves.append(Curve(nodes^, cs.signed))
            var points = List[SurfacePoint]()
            for s in q.points:
                points.append(_point(mesh, s))
            var options = SignedHeatOptions(
                preserve_source_normals=q.preserve,
                level_set_constraint=_constraint(q.constraint),
                soft_level_set_weight=q.soft,
            )
            var label = String(
                c.name, " query ", k_query, " (", _family(q), "): "
            )
            if q.threw and _invalid_input(q):
                with assert_raises(
                    check=lambda (e: GeometryError): e.kind == .unsupported
                ):
                    _ = solver.compute_distance(geom, curves, points, options)
                continue
            var got = solver.compute_distance(geom, curves, points, options)
            if q.threw:
                n_singular += 1
                for v in geom.mesh().vertices():
                    assert_true(isfinite(got[v]), label)
                continue
            var scale = 1.0
            for x in q.vals:
                scale = max(scale, abs(x))
            var err = 0.0
            var j = 0
            var k = 0
            for v in geom.mesh().vertices():
                if k % q.stride == 0:
                    err = max(err, abs(got[v] - q.vals[j]) / (EPS * scale))
                    j += 1
                k += 1
            assert_equal(j, len(q.vals), label)
            var fam = _family(q)
            worst[fam] = max(worst.get(fam, 0.0), err)
            assert_true(err <= TOLERANCE, String(t"{label}{err} roundoffs"))
    for e in worst.items():
        print("   ", e.key, "worst:", e.value, "roundoffs")
    # the regular torus's curve through faces (three queries) and bob's
    # two curves held to separate level sets
    assert_equal(n_singular, 4)


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _grid(
    n: Int, h: Float64, z: Float64 = 0.0
) -> Tuple[List[List[Int]], List[Vector3]]:
    """Builds an `n x n` grid of squares of side `h` in the plane at height
    `z`, each cut into two right triangles (alternating diagonals),
    oriented with the normal up. Vertex `i * n + j` is at `(i h, j h)`."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(n):
            ps.append(Vector3(Float64(i) * h, Float64(j) * h, z))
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
    return (faces^, ps^)


def _flat_grid(n: Int) raises -> VertexPositionGeometry:
    var g = _grid(n, 1.0 / Float64(n - 1))
    return make_manifold_surface_mesh_and_geometry(g[0], g[1])


def _line(mesh: ManifoldSurfaceMesh, n: Int, reverse: Bool = False) -> Curve:
    """Returns the vertices along `x = 1/2` of an `n x n` grid (odd `n`),
    going up (or down)."""
    var nodes = List[SurfacePoint]()
    for k in range(n):
        var j = n - 1 - k if reverse else k
        nodes.append(SurfacePoint(mesh.vertex((n // 2) * n + j)))
    return Curve(nodes^)


def test_signed_distance_to_a_line_is_exact() raises:
    """A straight curve across a flat square splits it in two, and the
    method recovers the signed distance exactly (to roundoff): `1/2 - x`,
    positive on the curve's left; reversing the curve flips the sign.
    The same with each constraint and with the normals preserved."""
    var n = 21
    var h = 1.0 / Float64(n - 1)
    var geom = _flat_grid(n)
    var solver = SignedHeatSolver(geom)
    var all_options: List[SignedHeatOptions] = [
        SignedHeatOptions(),
        SignedHeatOptions(level_set_constraint=LevelSetConstraint.NONE),
        SignedHeatOptions(level_set_constraint=LevelSetConstraint.MULTIPLE),
        SignedHeatOptions(soft_level_set_weight=10.0),
        SignedHeatOptions(preserve_source_normals=True),
    ]
    for options in all_options:
        for reverse in [False, True]:
            var phi = solver.compute_distance(
                geom, [_line(geom.mesh(), n, reverse)], options
            )
            var worst = 0.0
            for i in range(n):
                for j in range(n):
                    var expected = 0.5 - Float64(i) * h
                    if reverse:
                        expected = -expected
                    var got = phi[geom.mesh().vertex(i * n + j)]
                    worst = max(worst, abs(got - expected))
            # observed 1.7e-13
            assert_true(worst < 1e-12, String(worst))


def test_distance_to_a_point_converges() raises:
    """The unsigned distance from the center of a flat square approaches
    the Euclidean distance as the grid is refined (as for the heat
    method, the error is first order near the source)."""
    var errors = List[Float64]()
    for n in [11, 21, 41]:
        var h = 1.0 / Float64(n - 1)
        var geom = _flat_grid(n)
        var solver = SignedHeatSolver(geom)
        var c = geom.mesh().vertex((n // 2) * n + n // 2)
        var d = solver.compute_distance(geom, [SurfacePoint(c)])
        assert_equal(d[c], 0.0)
        var worst = 0.0
        for i in range(n):
            for j in range(n):
                var x = Float64(i) * h - 0.5
                var y = Float64(j) * h - 0.5
                var r = sqrt(x * x + y * y)
                worst = max(worst, abs(d[geom.mesh().vertex(i * n + j)] - r))
        errors.append(worst)
    assert_true(errors[2] < errors[1] and errors[1] < errors[0])
    assert_true(errors[2] < 0.02, String(errors[2]))


def test_level_set_constraints_hold() raises:
    """`ZERO_SET` with vertex sources pins them to zero exactly; through
    faces, the distance interpolated at every node is the same; with
    `MULTIPLE`, each curve is a level set of its own."""
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var solver = SignedHeatSolver(geom)
    ref mesh = geom.mesh()
    var a = mesh.vertex(40)
    var b = mesh.vertex(200)
    var ring_a = List[SurfacePoint]()
    for w in mesh.adjacent_vertices(a):
        ring_a.append(SurfacePoint(w))
    ring_a.append(ring_a[0])
    var ring_b = List[SurfacePoint]()
    for w in mesh.adjacent_vertices(b):
        ring_b.append(SurfacePoint(w))
    ring_b.append(ring_b[0])
    var phi = solver.compute_distance(geom, [Curve(ring_a.copy())])
    for p in ring_a:
        assert_equal(phi[p.vertex], 0.0)
    # through faces: midpoints of the spokes around a
    var mids = List[SurfacePoint]()
    for he in mesh.outgoing_halfedges(a):
        mids.append(SurfacePoint(mesh.edge(he), 0.5))
    mids.append(mids[0])
    var psi = solver.compute_distance(geom, [Curve(mids.copy())])
    for p in mids:
        var at = 0.5 * (
            psi[mesh.first_vertex(p.edge)] + psi[mesh.second_vertex(p.edge)]
        )
        assert_true(abs(at) < 1e-14, String(at))
    var multi = solver.compute_distance(
        geom,
        [
            Curve(ring_a.copy()),
            Curve(ring_b.copy()),
        ],
        SignedHeatOptions(level_set_constraint=LevelSetConstraint.MULTIPLE),
    )
    for ring in [
        ring_a.copy(),
        ring_b.copy(),
    ]:
        var v0 = multi[ring[0].vertex]
        for p in ring:
            assert_true(abs(multi[p.vertex] - v0) < 1e-14)
    assert_true(abs(multi[ring_a[0].vertex] - multi[ring_b[0].vertex]) > 1e-3)


def test_a_component_without_sources() raises:
    """On a mesh of two disjoint squares with sources on one, the other's
    Laplacian is singular (geometry-central hands it to a factorization
    with a roundoff pivot); grounded, the sourced square's distance is
    what it is alone, and the other's is finite."""
    var n = 11
    var h = 1.0 / Float64(n - 1)
    var one = _grid(n, h)
    var two = _grid(n, h, 5.0)
    var faces = one[0].copy()
    for f in two[0]:
        var g = List[Int]()
        for v in f:
            g.append(v + n * n)
        faces.append(g^)
    var ps = one[1].copy()
    for p in two[1]:
        ps.append(p)
    var both = make_manifold_surface_mesh_and_geometry(faces, ps)
    var alone = make_manifold_surface_mesh_and_geometry(one[0], one[1])
    var s_both = SignedHeatSolver(both)
    var s_alone = SignedHeatSolver(alone)
    var c = (n // 2) * n + n // 2
    var all_options: List[SignedHeatOptions] = [
        SignedHeatOptions(),
        SignedHeatOptions(level_set_constraint=LevelSetConstraint.NONE),
        SignedHeatOptions(level_set_constraint=LevelSetConstraint.MULTIPLE),
    ]
    for options in all_options:
        var d_both = s_both.compute_distance(
            both, [SurfacePoint(both.mesh().vertex(c))], options
        )
        var d_alone = s_alone.compute_distance(
            alone, [SurfacePoint(alone.mesh().vertex(c))], options
        )
        for i in range(n * n):
            var x = d_both[both.mesh().vertex(i)]
            var y = d_alone[alone.mesh().vertex(i)]
            assert_true(abs(x - y) < 1e-13, String(t"{i}: {x} {y}"))
        for v in both.mesh().vertices():
            assert_true(isfinite(d_both[v]))


def test_signed_heat_errors() raises:
    var geom = _flat_grid(11)
    var solver = SignedHeatSolver(geom)
    ref mesh = geom.mesh()
    var c = mesh.vertex(60)
    var w = mesh.vertex(61)
    var far = mesh.vertex(100)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = solver.compute_distance(geom, List[Curve]())
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = solver.compute_distance(geom, [Curve([SurfacePoint(c)])])
    with assert_raises(check=lambda (e: GeometryError): e.kind == .geometry):
        _ = solver.compute_distance(
            geom, [Curve([SurfacePoint(c), SurfacePoint(c), SurfacePoint(w)])]
        )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = solver.compute_distance(
            geom, [Curve([SurfacePoint(c), SurfacePoint(far)])]
        )
    var e = mesh.edge(mesh.halfedge(c))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = solver.compute_distance(geom, [SurfacePoint(e, 0.5)])
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = solver.compute_distance(
            geom, [SurfacePoint(mesh.face(3), Vector3(0.2, 0.3, 0.5))]
        )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = solver.compute_distance(
            geom, [Curve([SurfacePoint(e, 0.5), SurfacePoint(c)], False)]
        )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = solver.compute_distance(
            geom, [Curve([SurfacePoint(c), SurfacePoint(far)], False)]
        )
    # an unsigned curve along the boundary
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = solver.compute_distance(
            geom,
            [
                Curve(
                    [
                        SurfacePoint(mesh.vertex(0)),
                        SurfacePoint(mesh.vertex(1)),
                        SurfacePoint(mesh.vertex(2)),
                    ],
                    False,
                )
            ],
        )
    var other = _flat_grid(5)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        _ = solver.compute_distance(
            other, [SurfacePoint(other.mesh().vertex(0))]
        )


def test_rejects_sources_off_the_mesh() raises:
    """A curve node or point source out of range, or deleted, raises (the
    dense index of a deleted vertex is -1)."""
    var geom = _flat_grid(7)
    # a collapse leaves the dead endpoint's handle without a dense index
    var he = geom.mesh().halfedge(Vertex(24))
    var a = geom.mesh().tail_vertex(he)
    var b = geom.mesh().tip_vertex(he)
    _ = geom.mesh_mut().collapse_edge_triangular(geom.mesh().edge(he))
    var dead = a if geom.mesh().is_dead(a) else b
    assert_true(geom.mesh().is_dead(dead))
    geom.refresh()
    var solver = SignedHeatSolver(geom)
    var v = SurfacePoint(geom.mesh().vertex(0))
    for vertex in [dead, Vertex(-1), Vertex(1_000_000)]:
        var bad = SurfacePoint(vertex)
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.compute_distance(geom, [bad])
        for signed in [False, True]:
            with assert_raises(
                check=lambda (e: GeometryError): e.kind == .index
            ):
                _ = solver.compute_distance(geom, [Curve([v, bad], signed)])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
