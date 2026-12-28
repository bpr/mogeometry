# ===----------------------------------------------------------------------=== #
# mogeometry: tests of stripe patterns and their polylines against
# geometry-central (tests/data/stripe_patterns/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import cos, floor, sin
from std.memory import bitcast
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from mogeometry import (
    CornerData,
    FaceData,
    ManifoldSurfaceMesh,
    Quantity,
    StripePattern,
    StripePolylines,
    StripeSegment,
    Vector2,
    Vector3,
    VertexData,
    VertexPositionGeometry,
    compute_smoothest_vertex_direction_field,
    compute_stripe_pattern,
    compute_stripe_pattern_polylines,
    extract_polylines_from_stripe_pattern,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/stripe_patterns/reference.txt"
comptime EPS = 2.220446049250313e-16
comptime PI = 3.141592653589793


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


struct Lines(Copyable, Movable):
    var status: String
    """`ok`, `unsafe`, or `crashed`."""
    var points: List[Vector3]
    var segments: List[StripeSegment]

    def __init__(out self):
        self.status = String("ok")
        self.points = List[Vector3]()
        self.segments = List[StripeSegment]()


def _lines(line: String) raises -> Lines:
    var w = List(line.split(" "))
    var out = Lines()
    if w[2] == "unsafe" or w[2] == "crashed":
        out.status = String(w[2])
        return out^
    var n = atol(w[2])
    for k in range(n):
        out.points.append(
            Vector3(
                _bits(w[3 + 3 * k]), _bits(w[4 + 3 * k]), _bits(w[5 + 3 * k])
            )
        )
    var at = 3 + 3 * n
    var s = atol(w[at])
    for k in range(s):
        out.segments.append(
            StripeSegment(atol(w[at + 1 + 2 * k]), atol(w[at + 2 + 2 * k]))
        )
    return out^


struct Query(Copyable, Movable):
    var name: String
    var field: List[Vector2]
    var frequencies: List[Float64]
    var values: List[Float64]
    var stripe: List[Tuple[Int, Int]]
    var branch: List[Tuple[Int, Int]]
    var lines: List[Lines]
    """Without (0) and with (1) connecting singular faces."""

    def __init__(out self, name: String):
        self.name = name
        self.field = List[Vector2]()
        self.frequencies = List[Float64]()
        self.values = List[Float64]()
        self.stripe = List[Tuple[Int, Int]]()
        self.branch = List[Tuple[Int, Int]]()
        self.lines = List[Lines]()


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


def _pairs(line: String) raises -> List[Tuple[Int, Int]]:
    var w = List(line.split(" "))
    var out = List[Tuple[Int, Int]]()
    for k in range(atol(w[1])):
        out.append((atol(w[2 + 2 * k]), atol(w[3 + 2 * k])))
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
            var line = String(lines[i])
            var x = List(line.split(" "))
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
                    c.queries.append(Query(String(x[1])))
                case "field":
                    ref q = c.queries[len(c.queries) - 1]
                    for k in range(atol(x[1]) // 2):
                        q.field.append(
                            Vector2(_bits(x[2 + 2 * k]), _bits(x[3 + 2 * k]))
                        )
                case "frequencies":
                    ref q = c.queries[len(c.queries) - 1]
                    for k in range(atol(x[1])):
                        q.frequencies.append(_bits(x[2 + k]))
                case "values":
                    ref q = c.queries[len(c.queries) - 1]
                    for k in range(atol(x[1])):
                        q.values.append(_bits(x[2 + k]))
                case "stripe":
                    c.queries[len(c.queries) - 1].stripe = _pairs(line)
                case "branch":
                    c.queries[len(c.queries) - 1].branch = _pairs(line)
                case "lines":
                    c.queries[len(c.queries) - 1].lines.append(_lines(line))
                case _:
                    raise Error(t"unexpected line: {x[0]}")
        out.append(c^)
    return out^


def _geometry(c: MeshCase) raises -> VertexPositionGeometry:
    if c.file:
        return read_manifold_surface_mesh(c.file)
    return make_manifold_surface_mesh_and_geometry(c.faces, c.positions)


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


def _wrap(x: Float64) -> Float64:
    """Returns `x` minus the nearest multiple of `2 pi`."""
    return x - 2 * PI * floor(x / (2 * PI) + 0.5)


def _vertex_data[
    T: Copyable & Deinitable
](mesh: ManifoldSurfaceMesh, values: List[T], fill: T) -> VertexData[T]:
    var out = VertexData[T](mesh, fill)
    var k = 0
    for v in mesh.vertices():
        out[v] = values[k].copy()
        k += 1
    return out^


def _face_indices(
    mesh: ManifoldSurfaceMesh, pairs: List[Tuple[Int, Int]]
) -> FaceData[Int]:
    var faces = List[Int]()
    for f in mesh.faces():
        faces.append(f.index())
    var out = FaceData[Int](mesh, 0)
    var k = 0
    for f in mesh.faces():
        for p in pairs:
            if p[0] == k:
                out[f] = p[1]
        k += 1
    return out^


struct Comparison(Movable):
    """How a port pattern differs from a reference one, up to the
    eigenvector's sign (or phase)."""

    var within_face: Float64
    """The largest change, between the two, of a corner's value relative
    to its face's first corner."""
    var offset_spread: Float64
    """The spread of `|offset|` over faces, the offset being the change
    of the first corner's value (modulo `2 pi`)."""

    def __init__(out self):
        self.within_face = 0.0
        self.offset_spread = 0.0


def _compare(
    mesh: ManifoldSurfaceMesh,
    got: CornerData[Float64],
    expected: CornerData[Float64],
    field_indices: FaceData[Int],
) -> Comparison:
    """Compares two patterns face by face: within each face the values
    relative to the first corner must agree, and the first corners must
    differ by `+-alpha` (modulo `2 pi`) for one `alpha`: a sign flip of
    the eigenvector shifts every phase by `pi`, and a rotation of it (where
    the sheets can be relabeled consistently) by `alpha` on one sheet and
    `-alpha` on the other.

    Faces where the field is singular are left out of the first check:
    their sheets do not close up, so a rotation of the eigenvector changes
    their values relative to the first corner (on the wavy grid, whose
    sheets can be relabeled once those faces are left out of the energy,
    the two codes' eigenvectors differ by such a rotation)."""
    var out = Comparison()
    var lo = Float64.max
    var hi = 0.0
    for f in mesh.faces():
        var h0 = mesh.halfedge(f)
        var c0 = mesh.corner(h0)
        var d = abs(_wrap(got[c0] - expected[c0]))
        lo = min(lo, d)
        hi = max(hi, d)
        if field_indices[f] != 0:
            continue
        for he in mesh.adjacent_halfedges(f):
            var c = mesh.corner(he)
            var x = (got[c] - got[c0]) - (expected[c] - expected[c0])
            out.within_face = max(out.within_face, abs(x))
    out.offset_spread = hi - lo
    return out^


def _degrees(lines: StripePolylines) -> List[Int]:
    var deg = List[Int](length=len(lines.points), fill=0)
    for s in lines.segments:
        deg[s.first] += 1
        deg[s.second] += 1
    return deg^


def _on_edge(p: Vector3, a: Vector3, b: Vector3, tol: Float64) -> Bool:
    """Returns whether `p` lies on the segment from `a` to `b`, within
    `tol`."""
    var t = (p - a).dot(b - a) / (b - a).norm2()
    if t < -tol or t > 1 + tol:
        return False
    return (a + (b - a) * t - p).norm() <= tol


def _in_face_of(
    mut geom: VertexPositionGeometry,
    s: StripeSegment,
    lines: StripePolylines,
    faces: FaceData[Int],
    tol: Float64,
) -> Bool:
    """Returns whether both ends of `s` lie on edges of one face where
    `faces` is nonzero."""
    ref mesh = geom.mesh()
    ref pos = geom.vertex_positions()
    for f in mesh.faces():
        if faces[f] == 0:
            continue
        var found = 0
        for p in [lines.points[s.first], lines.points[s.second]]:
            for he in mesh.adjacent_halfedges(f):
                if _on_edge(
                    p, pos[mesh.vertex(he)], pos[mesh.tip_vertex(he)], tol
                ):
                    found += 1
                    break
        if found == 2:
            return True
    return False


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #


# Tolerances. The values are phases (radians) of an eigenvector, which
# both codes converge to 1e-15 but whose last bits differ; a phase is the
# vector's entry divided by its length, so its error grows where the
# pattern is small (near its singularities). Observed worst cases in
# comments.
comptime VALUE_TOLERANCE = 1e-9
comptime POINT_TOLERANCE = 64.0  # roundoffs of the largest coordinate


def test_matches_geometry_central() raises:
    """Every query of every mesh: the field's indices exactly, the
    pattern's indices exactly (but where the field is singular, where
    geometry-central's is arbitrary and the port's 0), the values up to
    the eigenvector's sign or phase; the polylines of geometry-central's
    values, exactly as geometry-central extracts them without connecting
    singular faces, and with it where geometry-central's connection works
    (plus the port's joins across the field's singularities)."""
    var worst_within = 0.0
    var worst_spread = 0.0
    var worst_point = 0.0
    var n_queries = 0
    var n_connected = 0
    for c in _cases():
        var geom = _geometry(c)
        var scale = 0.0
        for v in geom.mesh().vertices():
            var p = geom.vertex_positions()[v]
            scale = max(scale, max(abs(p.x), max(abs(p.y), abs(p.z))))
        for q in c.queries:
            var label = String(c.name, " ", q.name)
            ref mesh = geom.mesh()
            var field = _vertex_data(mesh, q.field, Vector2(0.0, 0.0))
            var freq = _vertex_data(mesh, q.frequencies, 0.0)
            var pattern = compute_stripe_pattern(geom, freq, field)
            ref mesh2 = geom.mesh()
            var branch = _face_indices(mesh2, q.branch)
            var stripe = _face_indices(mesh2, q.stripe)
            for f in mesh2.faces():
                assert_equal(pattern.field_indices[f], branch[f], label)
                if branch[f] == 0:
                    assert_equal(pattern.stripe_indices[f], stripe[f], label)
                else:
                    assert_equal(pattern.stripe_indices[f], 0, label)
                    stripe[f] = 0
            var expected = CornerData[Float64](mesh2, 0.0)
            var k = 0
            for cr in mesh2.corners():
                expected[cr] = q.values[k]
                k += 1
            var cmp = _compare(mesh2, pattern.values, expected, branch)
            worst_within = max(worst_within, cmp.within_face)
            worst_spread = max(worst_spread, cmp.offset_spread)
            assert_true(cmp.within_face <= VALUE_TOLERANCE, label)
            assert_true(cmp.offset_spread <= VALUE_TOLERANCE, label)
            n_queries += 1

            # the polylines of the reference's values
            var ref_pattern = StripePattern(
                expected.copy(), stripe.copy(), branch.copy()
            )
            for connect in range(2):
                ref want = q.lines[connect]
                var lines = extract_polylines_from_stripe_pattern(
                    geom,
                    ref_pattern,
                    field,
                    connect_on_singularities=connect == 1,
                )
                var deg = _degrees(lines)
                for d in deg:
                    assert_true(d <= 2, label)
                if want.status != "ok":
                    continue
                if connect == 1:
                    n_connected += 1
                if connect == 0:
                    assert_equal(len(lines.points), len(want.points), label)
                    assert_equal(len(lines.segments), len(want.segments), label)
                else:
                    assert_true(len(lines.points) >= len(want.points), label)
                    assert_true(
                        len(lines.segments) >= len(want.segments), label
                    )
                for i in range(len(want.points)):
                    var d = (lines.points[i] - want.points[i]).norm()
                    worst_point = max(worst_point, d / (EPS * scale))
                    assert_true(d <= POINT_TOLERANCE * EPS * scale, label)
                for i in range(len(want.segments)):
                    assert_true(lines.segments[i] == want.segments[i], label)
                # the port's own joins: across the field's singularities
                for i in range(len(want.segments), len(lines.segments)):
                    assert_true(
                        _in_face_of(
                            geom, lines.segments[i], lines, branch, 1e-9 * scale
                        ),
                        label,
                    )
    print(
        "stripe patterns:",
        n_queries,
        "queries; worst within a face",
        worst_within,
        "offset spread",
        worst_spread,
        "points",
        worst_point,
        "roundoffs;",
        n_connected,
        "connected as geometry-central",
    )
    assert_equal(n_queries, 14)


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _cylinder_faces(n: Int, m: Int) -> List[List[Int]]:
    """Returns the faces of a cylinder of `m` rings of `n` vertices."""
    var faces = List[List[Int]]()
    for i in range(m - 1):
        for j in range(n):
            var a = i * n + j
            var b = i * n + (j + 1) % n
            faces.append([a, b, b + n])
            faces.append([a, b + n, a + n])
    return faces^


def _cylinder(n: Int, m: Int, h: Float64) raises -> VertexPositionGeometry:
    """Returns a prism over a regular `n`-gon inscribed in the unit
    circle, `m` rings `h` apart: intrinsically flat, with straight
    boundaries."""
    var ps = List[Vector3]()
    for i in range(m):
        for j in range(n):
            var phi = 2 * PI * Float64(j) / Float64(n)
            ps.append(Vector3(cos(phi), sin(phi), h * Float64(i)))
    return make_manifold_surface_mesh_and_geometry(_cylinder_faces(n, m), ps)


def _unrolled_field(
    mut geom: VertexPositionGeometry, n: Int, theta: Float64
) raises -> VertexData[Vector2]:
    """Returns the line field at angle `theta` from the circumference (in
    the unrolled cylinder), squared, in each vertex's tangent basis: the
    angle from the vertex's halfedge to its next vertex around the ring,
    plus `theta`."""
    geom.require[Quantity.HALFEDGE_VECTORS_IN_VERTEX]()
    ref mesh = geom.mesh()
    var out = VertexData[Vector2](mesh, Vector2(0.0, 0.0))
    for v in mesh.vertices():
        var i = v.index()
        var along = (i // n) * n + (i % n + 1) % n
        for he in mesh.outgoing_halfedges(v):
            if mesh.tip_vertex(he).index() == along:
                var a = geom.halfedge_vectors_in_vertex()[he].arg() + theta
                out[v] = Vector2.from_angle(2 * a)
    geom.unrequire[Quantity.HALFEDGE_VECTORS_IN_VERTEX]()
    return out^


def _unrolled(p: Vector3, n: Int) -> Vector2:
    """Returns a cylinder vertex's position in the unrolled plane: its arc
    along the polygon from vertex 0 of its ring, and its height."""
    var phi = Vector2(p.x, p.y).arg()
    if phi < 0:
        phi += 2 * PI
    var chord = 2 * sin(PI / Float64(n))
    return Vector2(phi / (2 * PI / Float64(n)) * chord, p.z)


def test_plane_waves_on_a_flat_cylinder() raises:
    """On a flat cylinder with a constant line field, the pattern is a
    plane wave: in each face the values advance by `2 pi f` times the
    offset along the field (up to the sign of the face's sheet), whether
    the field runs along the axis (ring-shaped stripes, any frequency) or
    as a helix (a whole number of turns around)."""
    var n = 24
    var chord = 2 * sin(PI / Float64(n))
    var circumference = Float64(n) * chord
    for kind in range(2):
        var geom = _cylinder(n, 9, 0.1)
        var theta = PI / 2 if kind == 0 else 0.4
        var f = 2.5 if kind == 0 else 3.0 / (circumference * cos(theta))
        var field = _unrolled_field(geom, n, theta)
        var freq = VertexData[Float64](geom.mesh(), f)
        var pattern = compute_stripe_pattern(geom, freq, field)
        ref mesh = geom.mesh()
        ref pos = geom.vertex_positions()
        var x = Vector2(cos(theta), sin(theta))
        var worst = 0.0
        for fc in mesh.faces():
            assert_equal(pattern.stripe_indices[fc], 0)
            assert_equal(pattern.field_indices[fc], 0)
            var h0 = mesh.halfedge(fc)
            var u0 = _unrolled(pos[mesh.vertex(h0)], n)
            var sign = 0.0
            for he in mesh.adjacent_halfedges(fc):
                var u = _unrolled(pos[mesh.vertex(he)], n)
                var du = u - u0
                # across the seam, the arc wraps
                if du.x > circumference / 2:
                    du.x -= circumference
                elif du.x < -circumference / 2:
                    du.x += circumference
                var want = 2 * PI * f * du.dot(x)
                var got = (
                    pattern.values[mesh.corner(he)]
                    - pattern.values[mesh.corner(h0)]
                )
                if abs(want) > 1e-3:
                    if sign == 0.0:
                        sign = 1.0 if got * want > 0 else -1.0
                    worst = max(worst, abs(got - sign * want))
                else:
                    worst = max(worst, abs(got) - abs(want))
        assert_true(worst < 1e-12, String(t"kind {kind}: {worst}"))


def test_ring_stripes_on_a_flat_cylinder() raises:
    """With the field along the cylinder's axis, the stripes are rings:
    every point of the polylines lies at a height where the phase is a
    multiple of `2 pi`, both ends of each segment at the same height,
    every point joined twice (closed rings), with `2.5 * 0.8` rings."""
    var n = 24
    var geom = _cylinder(n, 9, 0.1)
    var field = _unrolled_field(geom, n, PI / 2)
    var freq = VertexData[Float64](geom.mesh(), 2.5)
    var lines = compute_stripe_pattern_polylines(geom, freq, field)
    assert_true(len(lines.points) > 0)
    for s in lines.segments:
        var a = lines.points[s.first].z
        var b = lines.points[s.second].z
        assert_true(abs(a - b) < 1e-12, String(t"{a} {b}"))
    for d in _degrees(lines):
        assert_equal(d, 2)
    # the heights: 2 pi f z + phase = 0 mod 2 pi, one phase for all
    var phase = -2 * PI * 2.5 * lines.points[0].z
    var heights = List[Float64]()
    for p in lines.points:
        assert_true(abs(_wrap(2 * PI * 2.5 * p.z + phase)) < 1e-10)
        var seen = False
        for h in heights:
            if abs(h - p.z) < 1e-9:
                seen = True
        if not seen:
            heights.append(p.z)
    # stripes 0.4 apart over a height of 0.8: two rings (or three, if one
    # falls on each end; it does not here)
    assert_equal(len(heights), 2)
    assert_equal(len(lines.points), 2 * n * 2)


def test_scale_invariance() raises:
    """Scaling the mesh by `s` and the frequencies by `1 / s` leaves the
    pattern unchanged: the energy's cotan weights and phase changes do
    not change, and its shift scales with the mass."""
    var base = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var field = compute_smoothest_vertex_direction_field(base, n_sym=2)
    var freq = VertexData[Float64](base.mesh(), 12.0)
    var pattern = compute_stripe_pattern(base, freq, field)
    for s in [1e-3, 1e3]:
        var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
        for v in geom.mesh().vertices():
            geom.vertex_positions_mut()[v] = geom.vertex_positions()[v] * s
        var scaled = VertexData[Float64](geom.mesh(), 12.0 / s)
        var other = compute_stripe_pattern(geom, scaled, field)
        var cmp = _compare(
            geom.mesh(), other.values, pattern.values, pattern.field_indices
        )
        assert_true(cmp.within_face < 1e-9, String(t"{s} {cmp.within_face}"))
        assert_true(cmp.offset_spread < 1e-9, String(s))


def test_two_components() raises:
    """Two copies of a mesh, side by side, each get the pattern of one
    copy alone (up to the eigenvector's sign or phase, on each copy):
    each component is solved on its own."""
    var one = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var field = compute_smoothest_vertex_direction_field(one, n_sym=2)
    var freq = VertexData[Float64](one.mesh(), 12.0)
    var alone = compute_stripe_pattern(one, freq, field)
    ref m1 = one.mesh()
    var nv = m1.n_vertices()
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    var f2 = List[Vector2]()
    for copy in range(2):
        for v in m1.vertices():
            ps.append(
                one.vertex_positions()[v]
                + Vector3(3.0 * Float64(copy), 0.0, 0.0)
            )
            f2.append(field[v])
        for f in m1.faces():
            var face = List[Int]()
            for v in m1.adjacent_vertices(f):
                face.append(v.index() + copy * nv)
            faces.append(face^)
    var two = make_manifold_surface_mesh_and_geometry(faces, ps)
    var field2 = _vertex_data(two.mesh(), f2, Vector2(0.0, 0.0))
    var freq2 = VertexData[Float64](two.mesh(), 12.0)
    var both = compute_stripe_pattern(two, freq2, field2)
    ref m2 = two.mesh()
    # compare each copy's faces with the single mesh's, face by face
    var nf = m1.n_faces()
    for copy in range(2):
        var lo = Float64.max
        var hi = 0.0
        var within = 0.0
        var k = 0
        var faces1 = List[Int]()
        for f in m1.faces():
            faces1.append(f.index())
        var j = 0
        for f in m2.faces():
            if j // nf != copy:
                j += 1
                continue
            var g = m1.face(faces1[j % nf])
            var h1 = m1.halfedge(g)
            var h2 = m2.halfedge(f)
            var d = abs(
                _wrap(both.values[m2.corner(h2)] - alone.values[m1.corner(h1)])
            )
            lo = min(lo, d)
            hi = max(hi, d)
            for _ in range(2):
                var a1 = m1.next(h1)
                var a2 = m2.next(h2)
                var x = (
                    both.values[m2.corner(a2)]
                    - both.values[m2.corner(m2.halfedge(f))]
                ) - (
                    alone.values[m1.corner(a1)]
                    - alone.values[m1.corner(m1.halfedge(g))]
                )
                within = max(within, abs(x))
                h1 = a1
                h2 = a2
            j += 1
            k += 1
        assert_equal(k, nf)
        assert_true(within < 1e-9, String(t"{copy} {within}"))
        assert_true(hi - lo < 1e-9, String(t"{copy} {hi - lo}"))


def test_polylines_on_singular_meshes() raises:
    """On spot (with its field's 22 singularities and the pattern's), the
    connected polylines join each point at most twice, and more points
    than without connecting; every segment's ends differ."""
    var geom = read_manifold_surface_mesh("tests/meshes/spot.ply")
    var field = compute_smoothest_vertex_direction_field(geom, n_sym=2)
    geom.require[Quantity.EDGE_LENGTHS]()
    var mean = 0.0
    for e in geom.mesh().edges():
        mean += geom.edge_lengths()[e]
    mean /= Float64(geom.mesh().n_edges())
    var freq = VertexData[Float64](geom.mesh(), 1.0 / (3 * mean))
    var pattern = compute_stripe_pattern(geom, freq, field)
    var open = extract_polylines_from_stripe_pattern(
        geom, pattern, field, connect_on_singularities=False
    )
    var joined = extract_polylines_from_stripe_pattern(geom, pattern, field)
    var ends_open = 0
    var ends_joined = 0
    for d in _degrees(open):
        assert_true(d >= 1 and d <= 2)
        ends_open += 1 if d == 1 else 0
    for d in _degrees(joined):
        assert_true(d <= 2)
        ends_joined += 1 if d == 1 else 0
    for s in joined.segments:
        assert_true(s.first != s.second)
    assert_true(ends_joined < ends_open, String(t"{ends_joined} {ends_open}"))


def test_errors() raises:
    """A quad mesh, a frequency that is not finite, and a zero or
    non-finite field vector raise."""
    var quads = make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2, 3]],
        [
            Vector3(0.0, 0.0, 0.0),
            Vector3(1.0, 0.0, 0.0),
            Vector3(1.0, 1.0, 0.0),
            Vector3(0.0, 1.0, 0.0),
        ],
    )
    var qf = VertexData[Vector2](quads.mesh(), Vector2(1.0, 0.0))
    var qq = VertexData[Float64](quads.mesh(), 1.0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = compute_stripe_pattern(quads, qq, qf)
    var geom = _cylinder(8, 3, 0.3)
    var field = _unrolled_field(geom, 8, 0.0)
    var freq = VertexData[Float64](geom.mesh(), 1.0)
    var v = geom.mesh().vertex(3)
    freq[v] = Float64.max * 2
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = compute_stripe_pattern(geom, freq, field)
    freq[v] = 1.0
    field[v] = Vector2(0.0, 0.0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .geometry):
        _ = compute_stripe_pattern(geom, freq, field)
    field[v] = Vector2(Float64.max * 2, 0.0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .geometry):
        _ = compute_stripe_pattern(geom, freq, field)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
