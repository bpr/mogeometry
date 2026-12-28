# ===----------------------------------------------------------------------=== #
# mogeometry: tests of the mesh ray tracer against geometry-central
# (tests/data/mesh_ray_tracer/) and exact answers, and of
# SimplePolygonMesh.consistently_orient_faces's outward orientation.
# ===----------------------------------------------------------------------=== #

from std.math import cos, inf, nan, sin, sqrt
from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
)

from mogeometry import (
    Face,
    MeshRayTracer,
    Quantity,
    RayHitResult,
    SimplePolygonMesh,
    SurfacePointType,
    Vector3,
    VertexPositionGeometry,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
    to_surface_point,
)
from mogeometry.errors import GeometryError

comptime REFERENCE = "tests/data/mesh_ray_tracer/reference.txt"
comptime EPS = 2.220446049250313e-16
comptime PI = 3.141592653589793
comptime TOLERANCE = 32.0
"""Roundoffs of the ray's size (its origin's norm plus the mesh's diagonal)
for the distance and the hit point (observed 5.2 and 4.8)."""


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


struct Ray(Copyable, Movable):
    var kind: String
    var origin: Vector3
    var direction: Vector3
    var expected: RayHitResult

    def __init__(out self, line: String) raises:
        var w = List(line.split(" "))
        self.kind = String(w[1])
        self.origin = Vector3(_bits(w[2]), _bits(w[3]), _bits(w[4]))
        self.direction = Vector3(_bits(w[5]), _bits(w[6]), _bits(w[7]))
        if w[8] == "1":
            self.expected = RayHitResult(
                _bits(w[9]),
                atol(w[10]),
                Vector3(_bits(w[11]), _bits(w[12]), _bits(w[13])),
            )
        else:
            self.expected = RayHitResult()


struct MeshCase(Copyable, Movable):
    var name: String
    var file: String
    var faces: List[List[Int]]
    var positions: List[Vector3]
    var rays: List[Ray]

    def __init__(out self, name: String):
        self.name = name
        self.file = String()
        self.faces = List[List[Int]]()
        self.positions = List[Vector3]()
        self.rays = List[Ray]()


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
                case "ray":
                    c.rays.append(Ray(line))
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


def _corners(mut geom: VertexPositionGeometry, face: Int) -> List[Vector3]:
    var out = List[Vector3]()
    for v in geom.mesh().adjacent_vertices(Face(face)):
        out.append(geom.vertex_positions()[v])
    return out^


def _point(
    mut geom: VertexPositionGeometry, face: Int, coords: Vector3
) -> Vector3:
    var p = _corners(geom, face)
    return coords[0] * p[0] + coords[1] * p[1] + coords[2] * p[2]


def _min(v: Vector3) -> Float64:
    return min(v[0], min(v[1], v[2]))


def _may_miss(
    mut geom: VertexPositionGeometry, hit: RayHitResult, direction: Vector3
) -> Bool:
    """Returns whether a hit at a vertex may be missed: the vertex is on the
    boundary, or on the silhouette (not all its faces face the ray)."""
    var k = 0
    for i in range(3):
        if hit.face_coords[i] > hit.face_coords[k]:
            k = i
    if hit.face_coords[k] < 1.0 - 1e-12:
        return False
    var j = 0
    for v in geom.mesh().adjacent_vertices(Face(hit.face_index)):
        if j == k:
            if geom.mesh().is_boundary(v):
                return True
            for f in geom.mesh().adjacent_faces(v):
                if geom.face_normals()[f].dot(direction) >= 0.0:
                    return True
        j += 1
    return False


def _soup(
    var faces: List[List[Int]], var positions: List[Vector3]
) -> SimplePolygonMesh:
    return SimplePolygonMesh(faces^, positions^)


def _volume(m: SimplePolygonMesh) -> Float64:
    var v = 0.0
    for ref p in m.polygons:
        ref x = m.vertex_coordinates
        for i in range(2, len(p)):
            v += x[p[0]].dot(x[p[i - 1]].cross(x[p[i]]))
    return v / 6.0


def _reversed(var m: SimplePolygonMesh) -> SimplePolygonMesh:
    for ref p in m.polygons:
        p.reverse()
    return m^


def _cube(flip: Bool) -> SimplePolygonMesh:
    """A unit cube of quads, outward (or all reversed)."""
    var m = SimplePolygonMesh()
    for i in range(8):
        m.vertex_coordinates.append(
            Vector3(
                Float64(i & 1), Float64((i >> 1) & 1), Float64((i >> 2) & 1)
            )
        )
    m.polygons = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ]
    return _reversed(m^) if flip else m^


def _sphere(
    mut m: SimplePolygonMesh,
    center: Vector3,
    r: Float64,
    n: Int,
    rings: Int,
    outward: Bool,
    lowest: Float64 = PI,
):
    """Appends a sphere of triangles (`n` around, `rings` between the poles),
    or, with `lowest` below pi, a bowl down to that polar angle (open)."""
    var base = len(m.vertex_coordinates)
    m.vertex_coordinates.append(center + Vector3(0, 0, r))
    for j in range(1, rings + 1):
        var theta = lowest * Float64(j) / Float64(rings + 1)
        for i in range(n):
            var phi = 2.0 * PI * Float64(i) / Float64(n)
            m.vertex_coordinates.append(
                center
                + r
                * Vector3(
                    sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)
                )
            )
    var closed = lowest == PI
    if closed:
        m.vertex_coordinates.append(center - Vector3(0, 0, r))
    var faces = List[List[Int]]()
    for i in range(n):
        faces.append([base, base + 1 + i, base + 1 + (i + 1) % n])
    for j in range(rings - 1):
        for i in range(n):
            var a = base + 1 + j * n + i
            var b = base + 1 + j * n + (i + 1) % n
            var c = b + n
            var d = a + n
            faces.append([a, d, c])
            faces.append([a, c, b])
    if closed:
        var south = base + 1 + rings * n
        var last = base + 1 + (rings - 1) * n
        for i in range(n):
            faces.append([south, last + (i + 1) % n, last + i])
    for ref f in faces:
        if not outward:
            f.reverse()
        m.polygons.append(f.copy())


def _ring(
    mut m: SimplePolygonMesh,
    n: Int,
    rings: Int,
    r: Float64,
    length: Float64,
    outward: Bool,
):
    """Appends an open tube around the z axis, of `rings` rings of `n`
    points, facing away from the axis or toward it."""
    var base = len(m.vertex_coordinates)
    for j in range(rings):
        for i in range(n):
            var a = 2.0 * PI * Float64(i) / Float64(n)
            m.vertex_coordinates.append(
                Vector3(
                    r * cos(a),
                    r * sin(a),
                    length * Float64(j) / Float64(rings - 1),
                )
            )
    for j in range(rings - 1):
        for i in range(n):
            var a = base + j * n + i
            var b = base + j * n + (i + 1) % n
            var c = base + (j + 1) * n + (i + 1) % n
            var d = base + (j + 1) * n + i
            if outward:
                m.polygons.append([a, b, c])
                m.polygons.append([a, c, d])
            else:
                m.polygons.append([a, c, b])
                m.polygons.append([a, d, c])


def _pipe() -> SimplePolygonMesh:
    """A closed thick pipe facing outward: outer radius 1 (coarse), bore
    radius 0.1 (fine, most of the faces), length 4; geometry-central turns
    it inside out."""
    var m = SimplePolygonMesh()
    comptime N = 16
    comptime RINGS_OUT = 3
    comptime RINGS_IN = 161
    _ring(m, N, RINGS_OUT, 1.0, 4.0, True)
    var inner = len(m.vertex_coordinates)
    _ring(m, N, RINGS_IN, 0.1, 4.0, False)
    for end in range(2):
        var o = 0 if end == 0 else (RINGS_OUT - 1) * N
        var i0 = inner + (0 if end == 0 else (RINGS_IN - 1) * N)
        for i in range(N):
            var a = o + i
            var b = o + (i + 1) % N
            var c = i0 + (i + 1) % N
            var d = i0 + i
            if end == 0:
                m.polygons.append([a, d, c])
                m.polygons.append([a, c, b])
            else:
                m.polygons.append([a, b, c])
                m.polygons.append([a, c, d])
    return m^


# ===----------------------------------------------------------------------=== #
# Tests
# ===----------------------------------------------------------------------=== #


def test_matches_geometry_central() raises:
    """Every ray hits where geometry-central's does, but where its maximum
    distance stops it (`far` rays, and `scaled` ones it measures in
    multiples of the direction); and where it aims exactly at a vertex
    (another face there, or a miss at a boundary or silhouette vertex)."""
    var worst_t = 0.0
    var worst_point = 0.0
    var compared = 0
    var ties = 0
    var vertex_misses = 0
    var far = 0
    for ref c in _cases():
        var geom = _geometry(c)
        geom.require[Quantity.VERTEX_POSITIONS]()
        geom.require[Quantity.FACE_NORMALS]()
        var tracer = MeshRayTracer(geom)
        var scale = tracer.length_scale()
        for ref ray in c.rays:
            var what = String(
                c.name, " ", ray.kind, " ray ", ray.origin, " ", ray.direction
            )
            var got = tracer.trace(ray.origin, ray.direction)
            var expected = ray.expected
            var length = ray.direction.norm()
            if not expected.hit:
                if ray.kind == "vertex" and got.hit:
                    assert_true(_may_miss(geom, got, ray.direction), what)
                    vertex_misses += 1
                    continue
                if ray.kind == "far" or got.hit:
                    assert_true(got.hit, what)
                    assert_true(
                        ray.kind == "far" or got.t > 10.0 * scale * length,
                        String(t"{what}: {got}"),
                    )
                    # the same hit from 2 diagonals before it
                    var u = ray.direction / length
                    var nearer = ray.origin + (got.t - 2.0 * scale) * u
                    var again = tracer.trace(nearer, u)
                    assert_equal(again.face_index, got.face_index, what)
                    far += 1
                continue
            if ray.kind == "scaled":
                expected.t *= length
            if not got.hit:
                assert_true(ray.kind == "vertex", what)
                assert_true(_may_miss(geom, expected, ray.direction), what)
                vertex_misses += 1
                continue
            compared += 1
            var size = ray.origin.norm() + scale
            var dt = abs(got.t - expected.t) / (EPS * size)
            var p = _point(geom, got.face_index, got.face_coords)
            var q = _point(geom, expected.face_index, expected.face_coords)
            var dp = (p - q).norm() / (EPS * size)
            assert_true(dt <= TOLERANCE, String(t"{what}: t {dt}"))
            assert_true(dp <= TOLERANCE, String(t"{what}: point {dp}"))
            worst_t = max(worst_t, dt)
            worst_point = max(worst_point, dp)
            assert_true(
                abs(got.face_coords.sum() - 1.0) <= 4.0 * EPS
                and _min(got.face_coords) >= 0.0,
                String(t"{what}: coordinates {got.face_coords}"),
            )
            if got.face_index != expected.face_index:
                assert_true(ray.kind == "vertex", String(t"{what}: face"))
                ties += 1
    print(
        "  ",
        compared,
        "hits within",
        worst_t,
        "roundoffs (t) and",
        worst_point,
        "(point);",
        ties,
        "at a vertex in another face,",
        vertex_misses,
        "hit by one of the two at a boundary or silhouette vertex;",
        far,
        "beyond geometry-central's maximum",
    )
    assert_true(compared >= 900)


def test_soup_matches_geometry() raises:
    """A tracer built from a `SimplePolygonMesh` gives exactly what one built
    from the geometry of the same faces gives."""
    for ref c in _cases():
        if c.file:
            continue
        var geom = _geometry(c)
        var a = MeshRayTracer(geom)
        var b = MeshRayTracer(_soup(c.faces.copy(), c.positions.copy()))
        for ref ray in c.rays:
            var x = a.trace(ray.origin, ray.direction)
            var y = b.trace(ray.origin, ray.direction)
            assert_equal(x.hit, y.hit)
            assert_equal(x.face_index, y.face_index)
            assert_true(x.t == y.t and x.face_coords == y.face_coords)


def test_geometry_central_cases() raises:
    """The ray tracer tests of geometry-central's utilities_test.cpp."""
    var geom = make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2]], [Vector3(0, 0, 0), Vector3(2, 0, 0), Vector3(0, 2, 0)]
    )
    var tracer = MeshRayTracer(geom)
    var hit = tracer.trace(Vector3(0.5, 0.5, -1), Vector3(0, 0, 1))
    assert_true(hit.hit)
    assert_almost_equal(hit.t, 1.0, atol=1e-15, rtol=0)
    assert_equal(hit.face_index, 0)
    assert_true(not tracer.trace(Vector3(5, 5, -1), Vector3(0, 0, 1)).hit)
    hit = tracer.trace(Vector3(0.01, 0.01, -1), Vector3(0, 0, 1))
    assert_true(hit.hit)
    assert_almost_equal(hit.face_coords.sum(), 1.0, atol=1e-15, rtol=0)
    assert_almost_equal(hit.face_coords[0], 0.99, atol=1e-15, rtol=0)


def test_watertight() raises:
    """Rays from inside a closed convex mesh toward each of its vertices
    and edge midpoints (where faces meet) all hit, there."""
    var m = SimplePolygonMesh()
    _sphere(m, Vector3(0.1, -0.2, 0.3), 1.3, 13, 9, True)
    var tracer = MeshRayTracer(m)
    var targets = m.vertex_coordinates.copy()
    for ref f in m.polygons:
        for i in range(3):
            var a = m.vertex_coordinates[f[i]]
            var b = m.vertex_coordinates[f[(i + 1) % 3]]
            targets.append(0.5 * (a + b))
    var origins: List[Vector3] = [
        Vector3(0.1, -0.2, 0.3),
        Vector3(0.4, 0.1, 0.0),
        Vector3(-0.5, -0.6, 0.9),
    ]
    for o in origins:
        for t in targets:
            var hit = tracer.trace(o, t - o)
            assert_true(hit.hit, String(t"missed {t} from {o}"))
            assert_almost_equal(hit.t, (t - o).norm(), atol=1e-14, rtol=0)


def test_distances() raises:
    """`t` is the distance along the ray for any direction length; the
    minimum and maximum distances; no maximum by default."""
    var tracer = MeshRayTracer(
        _soup(
            [[0, 1, 2]], [Vector3(0, 0, 0), Vector3(2, 0, 0), Vector3(0, 2, 0)]
        )
    )
    var o = Vector3(0.5, 0.25, -3)
    for scale in [1e-3, 0.5, 1.0, 7.0, 1e5]:
        var hit = tracer.trace(o, Vector3(0, 0, scale))
        assert_almost_equal(hit.t, 3.0, atol=4e-16, rtol=0)
    # from far away: geometry-central's rays end at 10 diagonals
    var far = tracer.trace(Vector3(0.5, 0.25, -1e6), Vector3(0, 0, 1))
    assert_true(far.hit)
    assert_almost_equal(far.t, 1e6, atol=0, rtol=0)
    # bounded
    assert_true(not tracer.trace(o, Vector3(0, 0, 1), max_distance=2.9).hit)
    assert_true(tracer.trace(o, Vector3(0, 0, 1), max_distance=3.0).hit)
    assert_true(not tracer.trace(o, Vector3(0, 0, 1), min_distance=3.1).hit)
    # from a point in the face: the default minimum skips it, 0 does not
    var p = Vector3(0.5, 0.25, 0)
    assert_true(not tracer.trace(p, Vector3(0, 0, 1)).hit)
    var own = tracer.trace(p, Vector3(0, 0, 1), min_distance=0.0)
    assert_true(own.hit and own.t == 0.0)
    assert_almost_equal(tracer.length_scale(), sqrt(8.0), atol=0, rtol=0)


def test_ties_go_to_the_smallest_face() raises:
    """A ray through the edge two faces share reports the one with the
    smaller index, in either order."""
    var x: List[Vector3] = [
        Vector3(0, 0, 0),
        Vector3(1, 0, 0),
        Vector3(1, 1, 0),
        Vector3(0, 1, 0),
    ]
    for order in range(2):
        var faces: List[List[Int]] = [[0, 1, 2], [0, 2, 3]]
        if order == 1:
            faces.reverse()
        var tracer = MeshRayTracer(_soup(faces^, x.copy()))
        var hit = tracer.trace(Vector3(0.5, 0.5, 1), Vector3(0, 0, -1))
        assert_equal(hit.face_index, 0)
        # and through the corner all of them share
        hit = tracer.trace(Vector3(0, 0, 1), Vector3(0, 0, -1))
        assert_equal(hit.face_index, 0)


def test_to_surface_point() raises:
    var geom = make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2], [0, 2, 3]],
        [
            Vector3(0, 0, 0),
            Vector3(1, 0, 0),
            Vector3(1, 1, 0),
            Vector3(0, 1, 0),
        ],
    )
    var tracer = MeshRayTracer(geom)
    var hit = tracer.trace(Vector3(0.25, 0.75, 1), Vector3(0, 0, -1))
    var p = to_surface_point(hit, geom.mesh())
    assert_true(p.type == SurfacePointType.FACE)
    assert_equal(p.face.index(), 1)
    geom.require[Quantity.VERTEX_POSITIONS]()
    var q = _point(geom, 1, p.face_coords)
    assert_true((q - Vector3(0.25, 0.75, 0)).norm() < 1e-15)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .state):
        _ = to_surface_point(RayHitResult(), geom.mesh())
    with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
        _ = to_surface_point(
            RayHitResult(1.0, 7, Vector3(1, 0, 0)), geom.mesh()
        )


def test_errors() raises:
    var tracer = MeshRayTracer(
        _soup(
            [[0, 1, 2]], [Vector3(0, 0, 0), Vector3(2, 0, 0), Vector3(0, 2, 0)]
        )
    )
    var o = Vector3(0.5, 0.25, -3)
    var up = Vector3(0, 0, 1)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .geometry):
        _ = tracer.trace(o, Vector3.zero())
    with assert_raises(check=lambda (e: GeometryError): e.kind == .geometry):
        _ = tracer.trace(o, Vector3(0, inf[.float64](), 1))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .geometry):
        _ = tracer.trace(Vector3(nan[.float64](), 0, 0), up)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = tracer.trace(o, up, min_distance=-1.0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = tracer.trace(o, up, min_distance=2.0, max_distance=1.0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = tracer.trace(o, up, max_distance=nan[.float64]())
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = MeshRayTracer(_cube(False))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
        _ = MeshRayTracer(
            _soup([[0, 1, 5]], [Vector3(0, 0, 0), Vector3(1, 0, 0)])
        )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .geometry):
        _ = MeshRayTracer(
            _soup(
                [[0, 1, 2]],
                [
                    Vector3(0, 0, 0),
                    Vector3(1, 0, 0),
                    Vector3(0, inf[.float64](), 0),
                ],
            )
        )
    var quads = make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2, 3]],
        [
            Vector3(0, 0, 0),
            Vector3(1, 0, 0),
            Vector3(1, 1, 0),
            Vector3(0, 1, 0),
        ],
    )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = MeshRayTracer(quads)
    # a mesh without faces: every ray misses
    var empty = MeshRayTracer(SimplePolygonMesh())
    assert_true(not empty.trace(o, up).hit)


# ===----------------------------------------------------------------------=== #
# Outward orientation (SimplePolygonMesh.consistently_orient_faces)
# ===----------------------------------------------------------------------=== #


def test_orients_closed_meshes_outward() raises:
    """A quad cube (geometry-central raises: its tracer takes only
    triangles), spot, and a thick pipe (geometry-central turns it inside
    out), from either orientation; outward meshes are left as they are."""
    var meshes = List[SimplePolygonMesh]()
    meshes.append(_cube(False))
    meshes.append(SimplePolygonMesh("tests/meshes/spot.ply"))
    meshes.append(_pipe())
    for ref m in meshes:
        var volume = _volume(m)
        assert_true(volume > 0.0)
        var same = m.copy()
        same.consistently_orient_faces()
        assert_true(same.polygons == m.polygons)
        var flipped = _reversed(m.copy())
        flipped.consistently_orient_faces()
        assert_true(flipped.polygons == m.polygons)
    # half the faces reversed: consistent, then outward
    var spot = SimplePolygonMesh("tests/meshes/spot.ply")
    var mixed = spot.copy()
    for i in range(0, len(mixed.polygons), 2):
        mixed.polygons[i].reverse()
    mixed.consistently_orient_faces()
    assert_true(mixed.polygons == spot.polygons)


def test_cavities_face_inward() raises:
    """A sphere inside another bounds a cavity: by the even-odd rule its
    faces point into it, whatever the two spheres' orientations."""
    for outer_out in [True, False]:
        for inner_out in [True, False]:
            var m = SimplePolygonMesh()
            _sphere(m, Vector3(0, 0, 0), 2.0, 16, 10, outer_out)
            var split = len(m.polygons)
            _sphere(m, Vector3(0.3, 0.1, -0.2), 0.7, 12, 8, inner_out)
            m.consistently_orient_faces()
            var outer = m.copy()
            outer.polygons.shrink(split)
            var inner = m.copy()
            inner.polygons = List[List[Int]]()
            for i in range(split, len(m.polygons)):
                inner.polygons.append(m.polygons[i].copy())
            assert_true(_volume(outer) > 0.0)
            assert_true(_volume(inner) < 0.0)


def test_open_meshes() raises:
    """A bowl deeper than a hemisphere faces outward (its far side is
    crossed looking in); a flat square and a hemisphere, which see the
    outside both ways, keep their first face's orientation
    (geometry-central reverses them)."""
    for outward in [True, False]:
        var bowl = SimplePolygonMesh()
        _sphere(bowl, Vector3(0, 0, 0), 1.0, 16, 10, outward, lowest=0.8 * PI)
        bowl.consistently_orient_faces()
        var top = bowl.vertex_coordinates[bowl.polygons[0][0]]
        var a = bowl.vertex_coordinates[bowl.polygons[0][1]]
        var b = bowl.vertex_coordinates[bowl.polygons[0][2]]
        assert_true((a - top).cross(b - top).dot(top) > 0.0)
        var half = SimplePolygonMesh()
        _sphere(half, Vector3(0, 0, 0), 1.0, 16, 10, outward, lowest=0.5 * PI)
        var before = half.copy()
        half.consistently_orient_faces()
        assert_true(half.polygons == before.polygons)
    var square = _soup(
        [[0, 1, 2], [0, 2, 3]],
        [
            Vector3(0, 0, 0),
            Vector3(1, 0, 0),
            Vector3(1, 1, 0),
            Vector3(0, 1, 0),
        ],
    )
    square.consistently_orient_faces()
    assert_true(square.polygons == [[0, 1, 2], [0, 2, 3]])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
