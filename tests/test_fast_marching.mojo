# ===----------------------------------------------------------------------=== #
# mogeometry: tests of the fast marching method against geometry-central
# (tests/data/fast_marching/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import cos, inf, isfinite, sin, sqrt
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
    EdgeLengthGeometry,
    Face,
    Halfedge,
    InitialDistance,
    ManifoldSurfaceMesh,
    SurfacePoint,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    fmm_distance,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/fast_marching/reference.txt"
comptime EPS = 2.220446049250313e-16
comptime TOLERANCE = 128.0
"""Roundoffs of the query's largest value (observed worst: 26, two
signed rings on the jittered torus; under 4 on every mesh but that
one). The front pops in the same order as geometry-central's (the same
heap), so only rounding differs."""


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
    var distance: Float64


struct Query(Copyable, Movable):
    var name: String
    var signed: Bool
    var vertices: Bool
    var curves: List[List[Source]]
    var threw: Bool
    var stride: Int
    var vals: List[Float64]

    def __init__(out self):
        self.name = String()
        self.signed = False
        self.vertices = False
        self.curves = List[List[Source]]()
        self.threw = False
        self.stride = 1
        self.vals = List[Float64]()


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
    var distance = _bits(x[k])
    k += 1
    return Source(kind, index, coords, distance)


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
                    var q = Query()
                    q.name = String(x[1])
                    q.signed = atol(x[2]) == 1
                    q.vertices = atol(x[3]) == 1
                    for _ in range(atol(x[4])):
                        var y = List(lines[i].split(" "))
                        i += 1
                        var curve = List[Source]()
                        var k = 2
                        for _ in range(atol(y[1])):
                            curve.append(_source(y, k))
                        q.curves.append(curve^)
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


def _expected_side(
    q: Query, v: Vertex, c: Vertex, far: Vertex, on_curve: Bool
) -> Int:
    """Returns the side every vertex must be on, for a closed signed query
    (0 for those on the curve, and for the open `signed_gap`). The rings and
    loops around `c` follow its outgoing halfedges, clockwise, so `c` is
    on their right (+); the boundary loop has the mesh on its right."""
    if on_curve or q.name == "signed_gap":
        return 0
    if q.name == "signed_boundary":
        return 1
    var inside = v == c or (q.name == "signed_two_rings" and v == far)
    var s = 1 if inside else -1
    return -s if q.name.endswith("_reversed") else s


def _sign(x: Float64) -> Int:
    return 1 if x > 0 else (-1 if x < 0 else 0)


def test_fmm_matches_geometry_central() raises:
    """Every query of every mesh: unsigned distance from vertices, edge
    points, and face points, with zero and nonzero initial distances, as
    one list or several; signed distance to closed curves along edges
    and through faces, both ways round, and to the boundary loop; both
    overloads; and a curve with no shared face, which must raise.
    Unsigned results must agree with geometry-central's to roundoff.
    Signed results must have every vertex on its side of the curve, and
    agree with geometry-central's on the positive side where its signs
    are all right (its sign rule and its negative side are not the
    port's; see `fast_marching_method`'s doc string)."""
    var worst = Dict[String, Float64]()
    var n_threw = 0
    var n_gc_wrong = 0
    for c in _cases():
        var geom = _geometry(c)
        var c_v = Vertex()
        var far_v = Vertex()
        for q in c.queries:
            if q.name == "two_vertices":
                c_v = Vertex(q.curves[0][0].index)
                far_v = Vertex(q.curves[0][1].index)
        for q in c.queries:
            ref mesh = geom.mesh()
            var label = String(c.name, " ", q.name, ": ")
            var curves = List[List[InitialDistance]]()
            for cs in q.curves:
                var curve = List[InitialDistance]()
                for s in cs:
                    curve.append(InitialDistance(_point(mesh, s), s.distance))
                curves.append(curve^)
            if q.threw:
                n_threw += 1
                with assert_raises(
                    check=lambda (e: GeometryError): e.kind == .value
                ):
                    _ = fmm_distance(geom, curves, signed=q.signed)
                continue
            var got: VertexData[Float64]
            if q.vertices:
                assert_equal(len(curves), 1)
                got = fmm_distance(geom, curves[0], signed=q.signed)
            else:
                got = fmm_distance(geom, curves, signed=q.signed)
            if q.signed:
                # every vertex on its side
                var on_curve = VertexData[Bool](mesh, False)
                for cs in q.curves:
                    for src in cs:
                        if src.kind == "v":
                            on_curve[mesh.vertex(src.index)] = True
                for v in mesh.vertices():
                    assert_true(isfinite(got[v]), label)
                    var want = _expected_side(q, v, c_v, far_v, on_curve[v])
                    if want != 0:
                        assert_equal(
                            _sign(got[v]), want, String(label, v.index())
                        )
                # compared with geometry-central's values where its signs
                # are right too
                var right = True
                var j = 0
                var k = 0
                for v in mesh.vertices():
                    if k % q.stride == 0:
                        var want = _expected_side(q, v, c_v, far_v, on_curve[v])
                        if want != 0 and _sign(q.vals[j]) != want:
                            right = False
                        j += 1
                    k += 1
                if not right:
                    n_gc_wrong += 1
                    continue
            var scale = 1.0
            for x in q.vals:
                scale = max(scale, abs(x))
            var err = 0.0
            var j = 0
            var k = 0
            for v in geom.mesh().vertices():
                if k % q.stride == 0:
                    var want = q.vals[j]
                    var have = got[v]
                    # signed: the positive side only (geometry-central's
                    # negative side is not its mirror image; see
                    # `_eikonal_distance`)
                    if (isfinite(want) or isfinite(have)) and not (
                        q.signed and have < 0
                    ):
                        err = max(err, abs(have - want) / (EPS * scale))
                    j += 1
                k += 1
            assert_equal(j, len(q.vals), label)
            worst[q.name] = max(worst.get(q.name, 0.0), err)
            assert_true(err <= TOLERANCE, String(t"{label}{err} roundoffs"))
    for e in worst.items():
        print("   ", e.key, "worst:", e.value, "roundoffs")
    # signed_gap, on every mesh
    assert_equal(n_threw, 5)
    # the signed queries (of 36 that run) where geometry-central puts some
    # vertex on the wrong side: the rings (one, two, and the vertex-pair
    # overload) on the wavy grid and bob, clockwise, so with the wide
    # sectors on their negative sides; the loops through faces, both
    # ways round, but for the wavy grid's reversed one; and the loops
    # through the spokes (its `BarycentricVector` sign)
    assert_equal(n_gc_wrong, 20)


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


def test_point_source_on_a_flat_grid() raises:
    """From the center of a flat square: along the grid lines the
    distance is exact (edge paths); everywhere it is an upper bound on
    the Euclidean distance (to roundoff) that approaches it as the grid
    is refined (observed errors 0.018, 0.012, 0.0079, 0.0049, about
    h^0.65); and an initial distance shifts the result by itself."""
    var previous = 1.0
    for n in [11, 21, 41, 81]:
        var h = 1.0 / Float64(n - 1)
        var geom = _grid(n, h)
        ref mesh = geom.mesh()
        var c = mesh.vertex((n // 2) * n + n // 2)
        var d = fmm_distance(geom, [InitialDistance(c)])
        assert_equal(d[c], 0.0)
        var worst = 0.0
        for i in range(n):
            for j in range(n):
                var x = Float64(i - n // 2) * h
                var y = Float64(j - n // 2) * h
                var e = sqrt(x * x + y * y)
                var got = d[mesh.vertex(i * n + j)]
                assert_true(got >= e - 4 * EPS, String(t"{i} {j}"))
                if i == n // 2 or j == n // 2:
                    assert_true(abs(got - e) <= 2 * EPS, String(t"{i} {j}"))
                worst = max(worst, got - e)
        assert_true(worst < previous, String(t"{n} {worst}"))
        previous = worst
        var shifted = fmm_distance(geom, [InitialDistance(c, 0.37)])
        for v in mesh.vertices():
            assert_true(abs(shifted[v] - d[v] - 0.37) <= 8 * EPS)
    assert_true(previous < 0.005)


def test_edge_and_face_sources() raises:
    """A source on an edge is `t l` and `(1 - t) l` from the edge's ends;
    one in a flat face is at its Euclidean distance from the face's
    corners; with an initial distance, that much more."""
    var n = 5
    var h = 0.25
    var geom = _grid(n, h)
    ref mesh = geom.mesh()
    ref p = geom.vertex_positions()
    for e in mesh.edges():
        var d = fmm_distance(geom, [InitialDistance(SurfacePoint(e, 0.3), 0.1)])
        var l = (p[mesh.second_vertex(e)] - p[mesh.first_vertex(e)]).norm()
        assert_true(abs(d[mesh.first_vertex(e)] - (0.1 + 0.3 * l)) <= 2 * EPS)
        assert_true(abs(d[mesh.second_vertex(e)] - (0.1 + 0.7 * l)) <= 2 * EPS)
    var b = Vector3(0.2, 0.5, 0.3)
    for f in mesh.faces():
        var d = fmm_distance(geom, [InitialDistance(SurfacePoint(f, b))])
        var corners = List[Vector3]()
        for v in mesh.adjacent_vertices(f):
            corners.append(p[v])
        var x = b.x * corners[0] + b.y * corners[1] + b.z * corners[2]
        var k = 0
        for v in mesh.adjacent_vertices(f):
            assert_true(abs(d[v] - (corners[k] - x).norm()) <= 4 * EPS)
            k += 1


def _square_loop(
    mesh: ManifoldSurfaceMesh, n: Int, lo: Int, hi: Int
) -> List[InitialDistance]:
    """Returns the vertices around the square `[lo, hi]^2` of an `n x n`
    grid, counterclockwise, closed."""
    var loop = List[InitialDistance]()
    for i in range(lo, hi):
        loop.append(InitialDistance(mesh.vertex(i * n + lo)))
    for j in range(lo, hi):
        loop.append(InitialDistance(mesh.vertex(hi * n + j)))
    for i in range(hi, lo, -1):
        loop.append(InitialDistance(mesh.vertex(i * n + hi)))
    for j in range(hi, lo, -1):
        loop.append(InitialDistance(mesh.vertex(lo * n + j)))
    loop.append(loop[0])
    return loop^


def test_signed_distance_to_a_square() raises:
    """A square of grid edges: counterclockwise, inside (its left) the
    distance is minus the distance to the nearest side, exactly (along
    grid lines), and outside positive; clockwise, the same with the signs
    swapped (outside, the wide corners, where geometry-central's rule
    let the positive side flood in). Either way its magnitude is the
    unsigned distance from the same vertices (to roundoff)."""
    var n = 21
    var h = 1.0 / Float64(n - 1)
    var lo = 5
    var hi = 15
    var geom = _grid(n, h)
    ref mesh = geom.mesh()
    var ccw = _square_loop(mesh, n, lo, hi)
    var cw = _reversed(ccw)
    var unsigned = fmm_distance(geom, ccw)
    for clockwise in [False, True]:
        var phi = fmm_distance(geom, cw if clockwise else ccw, signed=True)
        var s = -1.0 if clockwise else 1.0
        for i in range(n):
            for j in range(n):
                var v = mesh.vertex(i * n + j)
                var label = String(clockwise, " ", i, " ", j)
                assert_true(abs(abs(phi[v]) - unsigned[v]) <= 2 * EPS, label)
                if lo < i < hi and lo < j < hi:
                    var d = Float64(min(i - lo, hi - i, j - lo, hi - j)) * h
                    assert_true(abs(s * phi[v] + d) <= 2 * EPS, label)
                elif i < lo or i > hi or j < lo or j > hi:
                    assert_true(s * phi[v] > 0, label)
                else:
                    assert_equal(phi[v], 0.0)


def _reversed(curve: List[InitialDistance]) -> List[InitialDistance]:
    var out = List[InitialDistance]()
    for k in range(len(curve) - 1, -1, -1):
        out.append(curve[k])
    return out^


def _region(mesh: ManifoldSurfaceMesh, c: Vertex, r: Int) -> VertexData[Bool]:
    """Returns the vertices within `r` edges of `c`, with the holes in
    that set filled (every vertex not connected to the far side outside it), so
    that its border is one loop."""
    var hops = VertexData[Int](mesh, -1)
    var queue: List[Vertex] = [c]
    hops[c] = 0
    var i = 0
    while i < len(queue):
        var u = queue[i]
        i += 1
        for w in mesh.adjacent_vertices(u):
            if hops[w] < 0:
                hops[w] = hops[u] + 1
                queue.append(w)
    var out = VertexData[Bool](mesh, False)
    var seed = c
    for v in mesh.vertices():
        out[v] = 0 <= hops[v] and hops[v] <= r
        if hops[v] > hops[seed]:
            seed = v
    # the outside: what the farthest vertex reaches without entering
    var outside = VertexData[Bool](mesh, False)
    outside[seed] = True
    queue = [seed]
    i = 0
    while i < len(queue):
        var u = queue[i]
        i += 1
        for w in mesh.adjacent_vertices(u):
            if not outside[w] and not out[w]:
                outside[w] = True
                queue.append(w)
    for v in mesh.vertices():
        out[v] = not outside[v]
    return out^


def _loop_around(
    mesh: ManifoldSurfaceMesh, inside: VertexData[Bool], seed: Int
) raises -> List[InitialDistance]:
    """Builds a closed curve around the `inside` vertices through the
    faces between them and the rest: a point on each edge it crosses and one
    in each face between (both pseudo-random), in the order of marching
    triangles, so that the inside is on the curve's left. Checks that
    it crosses every such face (one loop)."""
    var start = Halfedge()
    var n_mixed = 0
    for f in mesh.faces():
        var k = 0
        for v in mesh.adjacent_vertices(f):
            k += 1 if inside[v] else 0
        if k == 1 or k == 2:
            n_mixed += 1
    for e in mesh.edges():
        var he = mesh.halfedge(e)
        for _ in range(2):
            if (
                start == Halfedge()
                and inside[mesh.vertex(he)]
                and not inside[mesh.tip_vertex(he)]
            ):
                start = he
            he = mesh.twin(he)
    var nodes = List[InitialDistance]()
    var he = start
    var k = seed
    while True:
        k += 1
        var r1 = Float64((k * 7919) % 1000) / 1000.0
        var r2 = Float64((k * 104729) % 997) / 997.0
        nodes.append(
            InitialDistance(
                SurfacePoint.along_halfedge(mesh, he, 0.15 + 0.7 * r1)
            )
        )
        var a = 0.1 + 0.4 * r2
        var b = 0.1 + 0.4 * r1
        nodes.append(
            InitialDistance(
                SurfacePoint(mesh.face(he), Vector3(a, b, 1 - a - b))
            )
        )
        var z = mesh.tip_vertex(mesh.next(he))
        var exit = mesh.next(he) if inside[z] else mesh.next(mesh.next(he))
        he = mesh.twin(exit)
        if he == start:
            break
    assert_equal(len(nodes), 2 * n_mixed)
    nodes.append(nodes[0])
    return nodes^


def test_curves_through_faces() raises:
    """Closed curves that bend inside faces (where geometry-central's
    rule sides a face's vertices by one segment's line), around regions
    of 1 to 3 rings on a flat grid, bob, and spot: every vertex inside
    is on the left (negative), every other one on the right; reversed,
    the negation, up to rounding (the curves have no vertices, which
    count as positive either way)."""
    var meshes = List[VertexPositionGeometry]()
    meshes.append(_grid(15, 1.0 / 14.0))
    meshes.append(read_manifold_surface_mesh("tests/meshes/bob_small.ply"))
    meshes.append(read_manifold_surface_mesh("tests/meshes/spot.ply"))
    var seed = 0
    for ref geom in meshes:
        var centers: List[Int] = [7 * 15 + 7, 6 * 15 + 8] if (
            geom.mesh().n_vertices() == 225
        ) else [geom.mesh().n_vertices() // 3, geom.mesh().n_vertices() // 2]
        for ci in centers:
            for r in [1, 2, 3]:
                seed += 17
                ref mesh = geom.mesh()
                var inside = _region(mesh, mesh.vertex(ci), r)
                var loop = _loop_around(mesh, inside, seed)
                var phi = fmm_distance(geom, loop, signed=True)
                var back = fmm_distance(geom, _reversed(loop), signed=True)
                for v in mesh.vertices():
                    var label = String(ci, " ", r, " ", v.index())
                    var s = -1.0 if inside[v] else 1.0
                    assert_true(s * phi[v] > 0, label)
                    assert_true(s * back[v] < 0, label)
                    # The method is symmetric under reversal, but for
                    # rounding: on ARM the compiler fuses other
                    # multiply-adds, and the last bit may differ.
                    assert_almost_equal(
                        phi[v], -back[v], msg=label, atol=1e-15, rtol=0
                    )


def test_loop_around_a_torus_tube() raises:
    """A loop of edges around the tube of a torus does not separate it,
    so there is no inside: the two sides' fronts go round the torus in
    opposite directions and meet halfway, the distance on each side
    growing until they do.
    geometry-central settles the positive side first and lets the fronts
    update each other where they meet, as if across the curve, giving
    values near zero and wrong signs from a quarter of the way round."""
    var n = 16
    var m = 8
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(m):
            var u = 2 * 3.141592653589793 * Float64(i) / Float64(n)
            var w = 2 * 3.141592653589793 * Float64(j) / Float64(m)
            var rr = 1.0 + 0.35 * cos(w)
            ps.append(Vector3(rr * cos(u), rr * sin(u), 0.35 * sin(w)))
            var a = i * m + j
            var b = ((i + 1) % n) * m + j
            var c = ((i + 1) % n) * m + (j + 1) % m
            var d = i * m + (j + 1) % m
            faces.append([a, b, c])
            faces.append([a, c, d])
    var geom = make_manifold_surface_mesh_and_geometry(faces, ps)
    ref mesh = geom.mesh()
    var loop = List[InitialDistance]()
    for j in range(m + 1):
        loop.append(InitialDistance(mesh.vertex(j % m)))
    var phi = fmm_distance(geom, loop, signed=True)
    var s = 1.0 if phi[mesh.vertex(m)] > 0 else -1.0
    for j in range(m):
        assert_equal(phi[mesh.vertex(j)], 0.0)
        for k in range(1, n // 2):
            var a = phi[mesh.vertex(k * m + j)]
            var b = phi[mesh.vertex((n - k) * m + j)]
            assert_true(s * a > 0 and s * b < 0, String(t"{k} {j}"))
            # growing away from the loop on both sides
            if k + 1 < n // 2:
                var a1 = phi[mesh.vertex((k + 1) * m + j)]
                var b1 = phi[mesh.vertex((n - k - 1) * m + j)]
                assert_true(abs(a1) > abs(a), String(t"{k} {j}"))
                assert_true(abs(b1) > abs(b), String(t"{k} {j}"))
        # the middle ring goes to the side that reaches it first
        var mid = abs(phi[mesh.vertex((n // 2) * m + j)])
        var before = abs(phi[mesh.vertex((n // 2 - 1) * m + j)])
        var after = abs(phi[mesh.vertex((n // 2 + 1) * m + j)])
        assert_true(mid > min(before, after), String(j))


def _periodic(k: Int, n: Int) -> Int:
    """Returns `k` mod `n`, in `(-n/2, n/2]`."""
    var m = k % n
    if m < 0:
        m += n
    if 2 * m > n:
        m -= n
    return m


def test_flat_torus_from_edge_lengths() raises:
    """On a flat torus with no embedding (an `EdgeLengthGeometry`), the
    distance from a vertex along its grid lines is the shorter way
    round, exactly."""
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
    var d = fmm_distance(geom, [InitialDistance(geom.mesh().vertex(0))])
    for k in range(n):
        var want = Float64(min(k, n - k)) * h
        assert_true(abs(d[geom.mesh().vertex(k * n)] - want) <= 4 * EPS)
        assert_true(abs(d[geom.mesh().vertex(k)] - want) <= 4 * EPS)


def test_errors_and_unreached_components() raises:
    """A vertex the front never reaches (another component) stays
    infinite; a signed curve whose points share no face, and a mesh
    that is not triangular, raise."""
    var faces: List[List[Int]] = [[0, 1, 2], [3, 4, 5]]
    var ps: List[Vector3] = [
        Vector3(0, 0, 0),
        Vector3(1, 0, 0),
        Vector3(0, 1, 0),
        Vector3(5, 0, 0),
        Vector3(6, 0, 0),
        Vector3(5, 1, 0),
    ]
    var two = make_manifold_surface_mesh_and_geometry(faces, ps)
    var d = fmm_distance(two, [InitialDistance(two.mesh().vertex(0))])
    assert_equal(d[two.mesh().vertex(1)], 1.0)
    assert_equal(d[two.mesh().vertex(4)], inf[.float64]())
    var grid = _grid(6, 0.2)
    ref mesh = grid.mesh()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = fmm_distance(
            grid,
            [InitialDistance(mesh.vertex(0)), InitialDistance(mesh.vertex(35))],
            signed=True,
        )
    var quads: List[List[Int]] = [[0, 1, 2, 3]]
    var qs: List[Vector3] = [
        Vector3(0, 0, 0),
        Vector3(1, 0, 0),
        Vector3(1, 1, 0),
        Vector3(0, 1, 0),
    ]
    var quad = make_manifold_surface_mesh_and_geometry(quads, qs)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = fmm_distance(quad, [InitialDistance(quad.mesh().vertex(0))])


def test_rejects_sources_off_the_mesh() raises:
    """A source out of range, or deleted, raises."""
    var geom = _grid(7, 0.2)
    # a collapse leaves the dead endpoint's handle without a dense index
    var he = geom.mesh().halfedge(Vertex(24))
    var a = geom.mesh().tail_vertex(he)
    var b = geom.mesh().tip_vertex(he)
    _ = geom.mesh_mut().collapse_edge_triangular(geom.mesh().edge(he))
    var dead = a if geom.mesh().is_dead(a) else b
    assert_true(geom.mesh().is_dead(dead))
    geom.refresh()
    for bad in [
        SurfacePoint(dead),
        SurfacePoint(Vertex(1_000_000)),
        SurfacePoint(Face(1_000_000), Vector3(0.2, 0.3, 0.5)),
    ]:
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = fmm_distance(geom, [InitialDistance(bad)])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
