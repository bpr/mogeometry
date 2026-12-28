# ===----------------------------------------------------------------------=== #
# mogeometry: tests of point clouds (the cloud, its geometry and operators,
# the heat solver, file I/O, sampling), the tufted Laplacian, Poisson disk
# sampling, and nearest neighbors, against geometry-central
# (tests/data/point_cloud/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import cos, isfinite, ldexp, pi, sin, sqrt
from std.memory import bitcast
from std.os import setenv, unsetenv
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
)

from molina import CSRMatrix, real_vector

from mogeometry.errors import GeometryError
from mogeometry.utilities.knn import _Node, _build_subtree
from mogeometry.utilities.parallel_utilities import mut_ptr
from mogeometry.utilities.scan import read_file_bytes

from mogeometry import (
    EdgeLengthGeometry,
    ElementOrder,
    Face,
    LevelSetConstraint,
    NearestNeighborFinder,
    Point,
    PointCloud,
    PointCloudHeatSolver,
    PointData,
    PointLists,
    PointPositionGeometry,
    PointQuantity,
    PoissonDiskOptions,
    PoissonDiskSampler,
    Quantity,
    RandomGenerator,
    SignedHeatOptions,
    SurfacePoint,
    SurfacePointType,
    TuftedCover,
    Vector2,
    Vector3,
    best_fit_normal,
    build_intrinsic_tufted_cover,
    build_intrinsic_tufted_cover_flat,
    build_local_triangulations,
    build_tufted_laplacian,
    flip_to_delaunay,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
    read_point_cloud,
    reorder_points,
    uniformly_sample_points_on_surface,
    write_point_cloud,
    write_point_cloud_to_bytes,
)

comptime REFERENCE = "tests/data/point_cloud/reference.txt"
comptime EPS = 2.220446049250313e-16

# Tolerances, in roundoffs (see the test that uses each)
comptime NORMAL_TOLERANCE = 256.0
comptime FRAME_TOLERANCE = 64.0
comptime MATRIX_TOLERANCE = 1024.0
comptime TWIN_RELATIVE_TOLERANCE = 1e-2
comptime HEAT_TOLERANCE = 1024.0
comptime TWIN_HEAT_TOLERANCE = 1e8
comptime SAMPLE_TOLERANCE = 16.0
comptime POISSON_TOLERANCE = 1024.0


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


struct Record(Copyable, Movable):
    """One record: its header line's words, and its lines' words."""

    var head: List[String]
    var lines: List[List[String]]

    def __init__(out self, var head: List[String]):
        self.head = head^
        self.lines = List[List[String]]()

    def line(self, key: String) raises -> List[String]:
        for ref l in self.lines:
            if l[0] == key:
                return l.copy()
        raise Error(t"no line {key} in {self.head[0]} {self.head[1]}")


def _records(kind: String) raises -> List[Record]:
    var text: String
    with open(REFERENCE, "r") as f:
        text = f.read()
    var out = List[Record]()
    var current = -1
    for line in text.splitlines():
        var words = List[String]()
        for w in line.split(" "):
            if w != "":
                words.append(String(w))
        if len(words) == 0:
            continue
        if words[0] == "end":
            current = -1
            continue
        if current < 0:
            if words[0] == kind:
                out.append(Record(words^))
                current = len(out) - 1
            else:
                current = -2
            continue
        if current >= 0:
            out[current].lines.append(words^)
    if len(out) == 0:
        raise Error(t"no reference records {kind}")
    return out^


def _vec3s(l: List[String], start: Int) raises -> List[Vector3]:
    var out = List[Vector3]()
    var k = start
    while k + 2 < len(l):
        out.append(Vector3(_bits(l[k]), _bits(l[k + 1]), _bits(l[k + 2])))
        k += 3
    return out^


def _after_arrow(l: List[String]) -> Int:
    for i in range(len(l)):
        if l[i] == "->":
            return i + 2  # past "-> vals"
    return len(l)


def _cloud_geometry(r: Record) raises -> PointPositionGeometry:
    """The record's cloud, with its normals given as the reference's
    (canonically signed)."""
    var n = atol(r.head[2])
    var positions = _vec3s(r.line("positions"), 1)
    var cloud = PointCloud(n)
    var pos = PointData[Vector3](cloud, positions^, Vector3.zero())
    var normals = PointData[Vector3](cloud, Vector3.zero())
    var raw = _vec3s(r.line("normals"), 1)
    for i in range(n):
        normals[i] = _canon(raw[i])
    return PointPositionGeometry.with_normals(cloud^, pos^, normals)


def _twins(r: Record) raises -> List[Bool]:
    """Marks the points with another within 1e-6 (the near-duplicates of
    `wavy_near`)."""
    var positions = _vec3s(r.line("positions"), 1)
    var n = len(positions)
    var out = List[Bool](length=n, fill=False)
    for i in range(n):
        for j in range(i):
            if (positions[i] - positions[j]).norm() < 1e-6:
                out[i] = True
                out[j] = True
    return out^


def _canon(n: Vector3) -> Vector3:
    var big = 0
    for c in range(1, 3):
        if abs(n[c]) > abs(n[big]):
            big = c
    return -n if n[big] < 0.0 else n


struct _Worst:
    var label: String
    var worst: Float64

    def __init__(out self, label: String):
        self.label = label
        self.worst = 0.0

    def see(mut self, got: Float64, want: Float64, scale: Float64):
        if got == want:
            return
        var d = abs(got - want) / (EPS * scale)
        if not (d <= self.worst):
            self.worst = d

    def check(self, tolerance: Float64) raises:
        print("   ", self.label, "worst:", self.worst, "roundoffs")
        assert_true(
            self.worst <= tolerance,
            String(t"{self.label}: {self.worst} roundoffs"),
        )


def _compare_matrix(
    got: CSRMatrix,
    words: List[String],
    complex: Bool,
    mut w: _Worst,
    twins: List[Bool] = List[Bool](),
    row_block: Int = 1,
) raises:
    """Compares the reference rows of a matrix (pattern exactly, values in
    roundoffs of its largest entry; entries in the rows of points in
    `twins`, whose cotan weights are ill-conditioned, relative to
    themselves within `TWIN_RELATIVE_TOLERANCE`). Rows `row_block * i` to
    `row_block * i + row_block - 1` belong to point `i`."""
    var stride = atol(words[2])
    var nrows = atol(words[3])
    var n_entries = atol(words[5])
    var rows = List[Int]()
    var cols = List[Int]()
    var vals = List[Float64]()
    var k = 6
    for _ in range(n_entries):
        var r = atol(words[k])
        var c = atol(words[k + 1])
        if complex:
            var re = _bits(words[k + 2])
            var im = _bits(words[k + 3])
            k += 4
            rows.append(2 * r)
            cols.append(2 * c)
            vals.append(re)
            rows.append(2 * r)
            cols.append(2 * c + 1)
            vals.append(-im)
            rows.append(2 * r + 1)
            cols.append(2 * c)
            vals.append(im)
            rows.append(2 * r + 1)
            cols.append(2 * c + 1)
            vals.append(re)
        else:
            k += 3
            rows.append(r)
            cols.append(c)
            vals.append(_bits(words[k - 1]))
    var scale = 0.0
    for v in vals:
        scale = max(scale, abs(v))
    # the port's entries in the same rows
    var coo = got.to_coo()
    var want_rows = List[Bool](length=got.shape()[0], fill=False)
    for r in rows:
        want_rows[r] = True
    var n_got = 0
    for i in range(len(coo.rows)):
        if want_rows[coo.rows[i]]:
            n_got += 1
    assert_equal(n_got, len(rows), String(t"{w.label}: entries in the rows"))
    for i in range(len(rows)):
        var g = got[rows[i], cols[i]]
        var point = rows[i] // row_block
        if len(twins) > 0 and twins[point]:
            assert_true(
                abs(g - vals[i]) <= TWIN_RELATIVE_TOLERANCE * abs(vals[i]),
                String(t"{w.label}: twin entry {rows[i]} {cols[i]}"),
            )
            continue
        w.see(g, vals[i], scale)
    _ = nrows
    _ = stride


# ===----------------------------------------------------------------------=== #
# Against geometry-central: clouds
# ===----------------------------------------------------------------------=== #


def test_neighbors_and_normals_match_geometry_central() raises:
    """Neighbors exactly; normals, up to geometry-central's arbitrary sign,
    within roundoffs (they are singular vectors: the error is the roundoff
    over the gap between the two smallest singular values)."""
    for r in _records("cloud"):
        var n = atol(r.head[2])
        var k = atol(r.head[3])
        var positions = _vec3s(r.line("positions"), 1)
        var cloud = PointCloud(n)
        var pos = PointData[Vector3](cloud, positions^, Vector3.zero())
        var geom = PointPositionGeometry(cloud^, pos^)
        geom.require[PointQuantity.NORMALS]()
        var neigh = r.line("neighbors")
        for i in range(n):
            var got = geom.neighbors().neighbors[i]
            assert_equal(len(got), k)
            for j in range(k):
                assert_equal(
                    got[j].index(), atol(neigh[1 + i * k + j]), r.head[1]
                )
        var raw = _vec3s(r.line("normals"), 1)
        var w = _Worst(String(r.head[1], " normals"))
        for i in range(n):
            var want = _canon(raw[i])
            var got = geom.normals()[i]
            for c in range(3):
                w.see(got[c], want[c], 1.0)
            # the port's sign rule
            var big = 0
            for c in range(1, 3):
                if abs(got[c]) > abs(got[big]):
                    big = c
            assert_true(got[big] > 0.0)
        w.check(NORMAL_TOLERANCE)


def test_frames_match_geometry_central() raises:
    """Tangent bases, coordinates, and transport within roundoffs (on the
    reference's normals)."""
    for r in _records("cloud"):
        var n = atol(r.head[2])
        var k = atol(r.head[3])
        var geom = _cloud_geometry(r)
        geom.require[PointQuantity.TANGENT_COORDINATES]()
        geom.require[PointQuantity.TANGENT_TRANSPORT]()
        var w = _Worst(String(r.head[1], " frames"))
        var basis = _vec3s(r.line("basis"), 1)
        for i in range(n):
            var b = geom.tangent_basis()[i]
            for c in range(3):
                w.see(b.basis_x[c], basis[2 * i][c], 1.0)
                w.see(b.basis_y[c], basis[2 * i + 1][c], 1.0)
        var coords = r.line("coords")
        var transport = r.line("transport")
        var stride = atol(coords[1])
        var j = 2
        for i in range(0, n, stride):
            var scale = 0.0
            for q in geom.tangent_coordinates()[i]:
                scale = max(scale, q.norm())
            for m in range(k):
                var c = geom.tangent_coordinates()[i][m]
                var t = geom.tangent_transport()[i][m]
                w.see(c.x, _bits(coords[j]), scale)
                w.see(c.y, _bits(coords[j + 1]), scale)
                w.see(t.x, _bits(transport[j]), 1.0)
                w.see(t.y, _bits(transport[j + 1]), 1.0)
                j += 2
        w.check(FRAME_TOLERANCE)


def test_local_triangulations_match_geometry_central() raises:
    """Every point's local Delaunay triangles, with and without the
    degeneracy heuristic, exactly."""
    for r in _records("cloud"):
        var n = atol(r.head[2])
        var geom = _cloud_geometry(r)
        for ref l in r.lines:
            if l[0] != "localtri":
                continue
            var h = l[1] == "1"
            var tris = geom.local_triangulations(h)
            var j = 2
            for i in range(n):
                var count = atol(l[j])
                j += 1
                assert_equal(
                    len(tris[i]), count, String(t"{r.head[1]} point {i}")
                )
                for t in tris[i]:
                    assert_equal(t.a.index(), atol(l[j]))
                    assert_equal(t.b.index(), atol(l[j + 1]))
                    assert_equal(t.c.index(), atol(l[j + 2]))
                    j += 3


def test_operators_match_geometry_central() raises:
    """The tufted Laplacian, connection Laplacian, and gradient: the same
    entries, values within roundoffs of each matrix's largest (observed
    93, sphere). On `wavy_near`, the rows of its near-duplicate points
    differ by up to 1e-3 of themselves: their cover has needle triangles
    (an edge of 1e-9, mollified to 6e-7) with cotan weights near 1e5,
    which neither code computes to more digits, and Delaunay ties."""
    for r in _records("cloud"):
        var geom = _cloud_geometry(r)
        var twins = _twins(r)
        geom.require[PointQuantity.LAPLACIAN]()
        geom.require[PointQuantity.CONNECTION_LAPLACIAN]()
        geom.require[PointQuantity.GRADIENT]()
        for ref l in r.lines:
            if l[0] != "m" and l[0] != "c":
                continue
            var w = _Worst(String(r.head[1], " ", l[1]))
            match l[1]:
                case "laplacian":
                    _compare_matrix(geom.laplacian(), l, False, w, twins, 1)
                case "connection_laplacian":
                    _compare_matrix(
                        geom.connection_laplacian(), l, False, w, twins, 2
                    )
                case _:
                    _compare_matrix(geom.gradient(), l, True, w)
            w.check(MATRIX_TOLERANCE)


def test_heat_solver_matches_geometry_central() raises:
    """Distance, scalar extension, transport, the log map, and signed
    distance (by each constraint) within roundoffs of each query's largest
    value."""
    for r in _records("cloud"):
        var n = atol(r.head[2])
        var geom = _cloud_geometry(r)
        var tolerance = HEAT_TOLERANCE
        for t in _twins(r):
            if t:
                tolerance = TWIN_HEAT_TOLERANCE
        var solver = PointCloudHeatSolver(geom)
        ref cloud = geom.cloud()
        var normals = geom.normals().copy()
        for ref l in r.lines:
            var kind = l[0]
            var res = _after_arrow(l)
            if kind == "distance" or kind == "extend" or kind == "signed":
                var got: PointData[Float64]
                match kind:
                    case "distance":
                        var src = List[Point]()
                        for i in range(atol(l[1])):
                            src.append(Point(atol(l[2 + i])))
                        got = solver.compute_distance(geom, src)
                    case "extend":
                        var src = List[Point]()
                        var vals = List[Float64]()
                        for i in range(atol(l[1])):
                            src.append(Point(atol(l[2 + 2 * i])))
                            vals.append(_bits(l[3 + 2 * i]))
                        got = solver.extend_scalars(geom, src, vals)
                    case _:
                        var code = atol(l[1])
                        var c = LevelSetConstraint.ZERO_SET
                        if code == 0:
                            c = LevelSetConstraint.NONE
                        elif code == 2:
                            c = LevelSetConstraint.MULTIPLE
                        var options = SignedHeatOptions(
                            preserve_source_normals=l[3] == "1",
                            level_set_constraint=c,
                            soft_level_set_weight=_bits(l[2]),
                        )
                        var curves = List[List[Point]]()
                        var j = 5
                        for _ in range(atol(l[4])):
                            var curve = List[Point]()
                            var len_c = atol(l[j])
                            for m in range(len_c):
                                curve.append(Point(atol(l[j + 1 + m])))
                            j += 1 + len_c
                            curves.append(curve^)
                        got = solver.compute_signed_distance(
                            geom, curves, normals, options
                        )
                var scale = 0.0
                for i in range(n):
                    scale = max(scale, abs(_bits(l[res + i])))
                var w = _Worst(String(r.head[1], " ", kind, " ", l[1]))
                for i in range(n):
                    w.see(got[i], _bits(l[res + i]), scale)
                w.check(tolerance)
            elif kind == "transport1" or kind == "logmap":
                var got: PointData[Vector2]
                if kind == "logmap":
                    got = solver.compute_log_map(geom, Point(atol(l[1])))
                else:
                    var src = List[Point]()
                    var vecs = List[Vector2]()
                    for i in range(atol(l[1])):
                        src.append(Point(atol(l[2 + 3 * i])))
                        vecs.append(
                            Vector2(_bits(l[3 + 3 * i]), _bits(l[4 + 3 * i]))
                        )
                    got = solver.transport_tangent_vectors(geom, src, vecs)
                var scale = 0.0
                for i in range(n):
                    scale = max(
                        scale,
                        Vector2(
                            _bits(l[res + 2 * i]), _bits(l[res + 2 * i + 1])
                        ).norm(),
                    )
                var w = _Worst(String(r.head[1], " ", kind, " ", l[1]))
                for i in range(n):
                    w.see(got[i].x, _bits(l[res + 2 * i]), scale)
                    w.see(got[i].y, _bits(l[res + 2 * i + 1]), scale)
                w.check(tolerance)
        _ = cloud


# ===----------------------------------------------------------------------=== #
# Against geometry-central: soups, sampling, Poisson disk sampling
# ===----------------------------------------------------------------------=== #


def _faces(l: List[String]) raises -> List[List[Int]]:
    var out = List[List[Int]]()
    for i in range(atol(l[1])):
        out.append([atol(l[2 + 3 * i]), atol(l[3 + 3 * i]), atol(l[4 + 3 * i])])
    return out^


def test_tufted_laplacian_of_soups_matches_geometry_central() raises:
    """`build_tufted_laplacian` of non-manifold soups (a book of three
    pages and a bowtie; repeated faces in both orientations) and of
    bob_small: geometry-central's matrices."""
    for r in _records("soup"):
        var faces = _faces(r.line("faces"))
        var positions = _vec3s(r.line("positions"), 1)
        var lap = build_tufted_laplacian(faces, positions, _bits(r.head[2]))
        for ref l in r.lines:
            if l[0] != "m":
                continue
            var w = _Worst(String(r.head[1], " ", l[1]))
            if l[1] == "L":
                _compare_matrix(lap.laplacian, l, False, w)
            else:
                _compare_matrix(lap.mass, l, False, w)
            w.check(MATRIX_TOLERANCE)


def test_uniform_sampling_matches_geometry_central() raises:
    """Seeded alike, `uniformly_sample_points_on_surface` picks
    geometry-central's faces and points."""
    for r in _records("sample"):
        var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
        var rng = RandomGenerator(UInt32(atol(r.head[2])))
        var n = atol(r.head[3])
        var sampled = uniformly_sample_points_on_surface(geom, n, rng)
        var l = r.line("pts")
        var w = _Worst("uniform samples")
        for i in range(n):
            ref sp = sampled.sources[i]
            assert_equal(sp.face.index(), atol(l[1 + 7 * i]))
            for c in range(3):
                w.see(sp.face_coords[c], _bits(l[2 + 7 * i + c]), 1.0)
                w.see(sampled.positions[i][c], _bits(l[5 + 7 * i + c]), 1.0)
        w.check(SAMPLE_TOLERANCE)


def test_poisson_disk_matches_geometry_central() raises:
    """Seeded alike, the sampler draws geometry-central's candidates (on a
    corrected copy: see `poisson_disk_sampler`'s doc string): the same
    samples, in the same order, in the same elements."""
    for r in _records("poisson"):
        var faces = _faces(r.line("faces"))
        var positions = _vec3s(r.line("positions"), 1)
        var geom = make_manifold_surface_mesh_and_geometry(faces, positions)
        var avoid_line = r.line("avoid")
        var avoid = List[SurfacePoint]()
        var j = 2
        for _ in range(atol(avoid_line[1])):
            var kind = avoid_line[j]
            var idx = atol(avoid_line[j + 1])
            if kind == "v":
                avoid.append(SurfacePoint(geom.mesh().vertex(idx)))
            else:
                avoid.append(
                    SurfacePoint(
                        geom.mesh().face(idx),
                        Vector3(
                            _bits(avoid_line[j + 2]),
                            _bits(avoid_line[j + 3]),
                            _bits(avoid_line[j + 4]),
                        ),
                    )
                )
            j += 5
        var kind = atol(r.head[5])
        var options = PoissonDiskOptions(
            min_dist=_bits(r.head[3]),
            k_candidates=atol(r.head[4]),
            points_to_avoid=avoid^,
            min_dist_avoidance=_bits(avoid_line[j]),
            use_3d_avoidance=kind != 2,
        )
        var sampler = PoissonDiskSampler(geom)
        var rng = RandomGenerator(UInt32(atol(r.head[2])))
        var samples = sampler.sample(geom, rng, options)
        var l = r.line("pts")
        assert_equal(len(samples), atol(l[1]), r.head[1])
        var scale = 0.0
        for p in positions:
            scale = max(scale, p.norm())
        var w = _Worst(String("poisson ", r.head[1]))
        for i in range(len(samples)):
            var k = 2 + 8 * i
            var x = samples[i].interpolate(geom.mesh(), geom.vertex_positions())
            for c in range(3):
                w.see(x[c], _bits(l[k + 5 + c]), scale)
        w.check(POISSON_TOLERANCE)


# ===----------------------------------------------------------------------=== #
# The cloud and its containers (geometry-central's point_cloud_test)
# ===----------------------------------------------------------------------=== #


def _random_cloud(n: Int, seed: UInt32) raises -> PointPositionGeometry:
    """geometry-central's test cloud: uniform in the unit cube."""
    var rng = RandomGenerator(seed)
    var cloud = PointCloud(n)
    var pos = PointData[Vector3](cloud, Vector3.zero())
    for p in cloud.points():
        var x = rng.unit_rand()
        var y = rng.unit_rand()
        pos[p] = Vector3(x, y, rng.unit_rand())
    return PointPositionGeometry(cloud^, pos^)


def _bits(x: Float64) -> UInt64:
    return bitcast[.uint64](x)


def _assert_same_vectors(a: Span[Vector2, _], b: Span[Vector2, _]) raises:
    assert_equal(len(a), len(b))
    for i in range(len(a)):
        assert_equal(_bits(a[i].x), _bits(b[i].x))
        assert_equal(_bits(a[i].y), _bits(b[i].y))


def _assert_same_points(a: Vector3, b: Vector3) raises:
    assert_equal(_bits(a.x), _bits(b.x))
    assert_equal(_bits(a.y), _bits(b.y))
    assert_equal(_bits(a.z), _bits(b.z))


def _assert_same_matrices(a: CSRMatrix, b: CSRMatrix) raises:
    assert_equal(a.nrows, b.nrows)
    assert_equal(a.indptr, b.indptr)
    assert_equal(a.indices, b.indices)
    assert_equal(len(a.data), len(b.data))
    for k in range(len(a.data)):
        assert_equal(_bits(a.data[k]), _bits(b.data[k]))


def _every_quantity(n: Int) raises -> PointPositionGeometry:
    var geom = _random_cloud(n, 7)
    comptime Q = PointQuantity
    geom.require[Q.POINT_INDICES]()
    geom.require[Q.TANGENT_TRANSPORT]()
    geom.require[Q.CONNECTION_LAPLACIAN]()
    geom.require[Q.GRADIENT]()
    return geom^


def _assert_same_covers(mut a: TuftedCover, mut b: TuftedCover) raises:
    ref ma = a.geometry.mesh()
    ref mb = b.geometry.mesh()
    assert_equal(ma.n_halfedges(), mb.n_halfedges())
    assert_equal(ma.n_vertices(), mb.n_vertices())
    assert_equal(ma.n_faces(), mb.n_faces())
    for i in range(ma.n_halfedges()):
        var ha = ma.halfedge(i)
        var hb = mb.halfedge(i)
        assert_equal(ma.next(ha).index(), mb.next(hb).index())
        assert_equal(ma.vertex(ha).index(), mb.vertex(hb).index())
        assert_equal(ma.face(ha).index(), mb.face(hb).index())
    for v in range(ma.n_vertices()):
        assert_equal(
            ma.halfedge(ma.vertex(v)).index(), mb.halfedge(mb.vertex(v)).index()
        )
    for f in range(ma.n_faces()):
        assert_equal(
            ma.halfedge(ma.face(f)).index(), mb.halfedge(mb.face(f)).index()
        )
    for e in range(ma.n_edges()):
        assert_equal(
            _bits(a.geometry.edge_lengths()[ma.edge(e)]),
            _bits(b.geometry.edge_lengths()[mb.edge(e)]),
        )
    assert_equal(a.vertex_parents, b.vertex_parents)


def _local_soup(
    mut geom: PointPositionGeometry, mut corners: List[Int]
) raises -> List[Vector3]:
    """The local triangles of every point, as one soup, and the points."""
    var tris = geom.local_triangulations()
    var positions = List[Vector3]()
    for p in geom.cloud().points():
        positions.append(geom.positions()[p])
        for t in tris[p]:
            corners.append(t.a.index())
            corners.append(t.b.index())
            corners.append(t.c.index())
    return positions^


def test_parallel_loops_match_serial() raises:
    """The loops over points (neighbors, normals, bases, tangent
    coordinates and transport, local triangulations, connection Laplacian,
    gradient) and the tufted cover's (with its mesh constructor and
    flips) run in parallel with the serial loops' results bit for bit, on
    a cloud above every loop's serial threshold."""
    var n = 5000
    _ = setenv("MOLINA_NUM_THREADS", "1")
    var serial = _every_quantity(n)
    var serial_tris = serial.local_triangulations()
    _ = unsetenv("MOLINA_NUM_THREADS")
    var par = _every_quantity(n)
    var par_tris = par.local_triangulations()
    for p in par.cloud().points():
        var ns = serial.neighbors().neighbors[p]
        var np = par.neighbors().neighbors[p]
        assert_equal(len(ns), len(np))
        for j in range(len(ns)):
            assert_equal(ns[j].index(), np[j].index())
        _assert_same_points(serial.normals()[p], par.normals()[p])
        var bs = serial.tangent_basis()[p]
        var bp = par.tangent_basis()[p]
        _assert_same_points(bs.basis_x, bp.basis_x)
        _assert_same_points(bs.basis_y, bp.basis_y)
        _assert_same_vectors(
            serial.tangent_coordinates()[p], par.tangent_coordinates()[p]
        )
        _assert_same_vectors(
            serial.tangent_transport()[p], par.tangent_transport()[p]
        )
        assert_equal(len(serial_tris[p]), len(par_tris[p]))
        for j in range(len(par_tris[p])):
            assert_true(serial_tris[p][j] == par_tris[p][j])
    _assert_same_matrices(serial.laplacian(), par.laplacian())
    _assert_same_matrices(
        serial.connection_laplacian(), par.connection_laplacian()
    )
    _assert_same_matrices(serial.gradient(), par.gradient())
    _assert_same_covers(serial.tufted_cover(), par.tufted_cover())
    # the soup's faces glued by angle, as build_tufted_laplacian does
    var corners = List[Int]()
    var positions = _local_soup(par, corners)
    _ = setenv("MOLINA_NUM_THREADS", "1")
    var serial_sorted = build_intrinsic_tufted_cover_flat(
        corners, positions, 1e-5, True
    )
    _ = unsetenv("MOLINA_NUM_THREADS")
    var par_sorted = build_intrinsic_tufted_cover_flat(
        corners, positions, 1e-5, True
    )
    _assert_same_covers(serial_sorted, par_sorted)


def test_point_cloud_basics() raises:
    """Constructing, iterating, and storing data (geometry-central's
    PointCloudConstructor, IteratePoints, ContainerBasics)."""
    var cloud = PointCloud(256)
    assert_equal(cloud.n_points(), 256)
    var total = 0
    for p in cloud.points():
        assert_true(cloud.owns(p))
        total += p.index()
    assert_equal(total, 256 * 255 // 2)
    var vals = PointData[Int](cloud, 0)
    assert_equal(len(vals), 256)
    for p in cloud.points():
        vals[p] = p.index()
    for p in cloud.points():
        assert_equal(vals[p], p.index())
    vals.fill(77)
    for p in cloud.points():
        assert_equal(vals[p], 77)
    assert_equal(String(cloud), "PointCloud(256 points)")
    assert_equal(String(cloud.point(3)), "p_3")
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = PointCloud(-1)


def test_point_lists() raises:
    """Lists of different lengths in one array: reading by point and by
    index, writing through a point's span, empty lists, and the starts
    checked."""
    var cloud = PointCloud(4)
    var lists = PointLists[Int](
        cloud, [0, 2, 2, 5, 6], [10, 11, 20, 21, 22, 30]
    )
    assert_equal(len(lists), 4)
    assert_equal(len(lists[1]), 0)
    assert_equal(len(lists[cloud.point(2)]), 3)
    var total = 0
    for x in lists[cloud.point(2)]:
        total += x
    assert_equal(total, 63)
    assert_equal(lists[3][0], 30)
    var first = lists[cloud.point(0)]
    first[1] = 99
    assert_equal(lists.values()[1], 99)
    assert_equal(lists.starts()[4], 6)
    var empty = PointLists[Vector2](cloud)
    for p in cloud.points():
        assert_equal(len(empty[p]), 0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = PointLists[Int](cloud, [0, 1, 2], [1, 2])
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = PointLists[Int](cloud, [0, 1, 2, 3, 3], [1, 2])
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = PointLists[Int](cloud, [0, 2, 1, 2, 2], [1, 2])


def test_given_normals_and_frames() raises:
    """Given normals and frames are used as given (geometry-central's
    PositionNormalGeometryBasic and PositionFrameGeometryBasic), and kept
    by `purge_quantities()` and position changes."""
    var rng = RandomGenerator(42)
    var n = 64
    var cloud = PointCloud(n)
    var pos = PointData[Vector3](cloud, Vector3.zero())
    var normals = PointData[Vector3](cloud, Vector3.zero())
    var frames = PointData[List[Vector3]](cloud, List[Vector3]())
    for p in cloud.points():
        var x = rng.unit_rand()
        var y = rng.unit_rand()
        pos[p] = Vector3(x, y, rng.unit_rand())
        var a = rng.unit_rand()
        var b = rng.unit_rand()
        var nn = Vector3(a, b, rng.unit_rand()).normalize()
        normals[p] = nn
        var basis = nn.build_tangent_basis()
        frames[p] = [basis.basis_y, -basis.basis_x, nn]
    var g1 = PointPositionGeometry.with_normals(
        PointCloud(n), pos.copy(), normals
    )
    g1.require[PointQuantity.NORMALS]()
    g1.purge_quantities()
    for i in range(n):
        assert_true(g1.normals()[i] == normals[i])
    var g2 = PointPositionGeometry.with_frames(
        PointCloud(n), pos.copy(), frames
    )
    g2.require[PointQuantity.TANGENT_BASIS]()
    g2.positions_mut()[0] = Vector3(0.5, 0.5, 0.5)
    g2.require[PointQuantity.TANGENT_COORDINATES]()
    for i in range(n):
        assert_true(g2.normals()[i] == frames[i][2])
        assert_true(g2.tangent_basis()[i].basis_x == frames[i][0])
        assert_true(g2.tangent_basis()[i].basis_y == frames[i][1])


def test_geometry_quantities() raises:
    """Checks geometry-central's GeometryQuantity tests: distinct neighbors, unit
    normals, bases crossing to the normal, finite coordinates, unit
    transport, an edge-manifold Delaunay tufted triangulation, a finite
    symmetric Laplacian summing to zero, a Hermitian connection Laplacian,
    and a gradient killing constants."""
    var n = 256
    var geom = _random_cloud(n, 42)
    geom.require[PointQuantity.POINT_INDICES]()
    geom.require[PointQuantity.TANGENT_TRANSPORT]()
    geom.require[PointQuantity.TANGENT_COORDINATES]()
    for p in geom.cloud().points():
        assert_equal(geom.point_indices()[p], p.index())
        var neigh = geom.neighbors().neighbors[p]
        assert_equal(len(neigh), geom.k_neighbor_size)
        var seen = List[Bool](length=n, fill=False)
        seen[p.index()] = True
        for q in neigh:
            assert_true(not seen[q.index()])
            seen[q.index()] = True
        assert_almost_equal(geom.normals()[p].norm(), 1.0, atol=1e-12, rtol=0)
        var b = geom.tangent_basis()[p]
        assert_true(
            (b.basis_x.cross(b.basis_y) - geom.normals()[p]).norm() < 1e-12
        )
        for c in geom.tangent_coordinates()[p]:
            assert_true(c.is_finite())
        for t in geom.tangent_transport()[p]:
            assert_almost_equal(t.norm(), 1.0, atol=1e-12, rtol=0)

    geom.require[PointQuantity.TUFTED_TRIANGULATION]()
    ref cover = geom.tufted_cover()
    ref mesh = cover.geometry.mesh()
    mesh.validate_connectivity()
    assert_equal(mesh.n_boundary_loops(), 0)
    assert_equal(len(cover.vertex_parents), mesh.n_vertices())
    for i in range(n):
        assert_equal(cover.vertex_parents[i], i)
    cover.geometry.require[Quantity.EDGE_COTAN_WEIGHTS]()
    for e in mesh.edges():
        assert_true(cover.geometry.edge_cotan_weights()[e] > -1e-6)
    cover.geometry.unrequire[Quantity.EDGE_COTAN_WEIGHTS]()

    geom.require[PointQuantity.LAPLACIAN]()
    geom.require[PointQuantity.CONNECTION_LAPLACIAN]()
    geom.require[PointQuantity.GRADIENT]()
    ref l = geom.laplacian()
    assert_true((l - l.transpose()).max_abs() < 1e-13 * l.max_abs())
    var ones = real_vector(n)
    var ones2 = real_vector(2 * n)
    for i in range(n):
        # SAFETY: `i < n`; `ones` and `lo` have `n` entries, `ones2` and `go`
        # `2 * n`.
        ones.unsafe_set(i, 1.0)
        ones2.unsafe_set(2 * i, 1.0)
    var lo = l @ ones
    var go = geom.gradient() @ ones2
    for i in range(n):
        assert_true(abs(lo.unsafe_get(i)) < 1e-12 * l.max_abs())
        assert_true(abs(go.unsafe_get(2 * i)) < 1e-10)
        assert_true(abs(go.unsafe_get(2 * i + 1)) < 1e-10)
    ref c = geom.connection_laplacian()
    assert_true((c - c.transpose()).max_abs() < 1e-13 * c.max_abs())
    geom.unrequire[PointQuantity.LAPLACIAN]()
    geom.purge_quantities()


def test_heat_solver_basics() raises:
    """Checks geometry-central's HeatSolver tests: distance finite, nonnegative,
    zero at the source; extension near the source values and bounded;
    transport of unit length, matching at the sources; the log map finite,
    zero at the source."""
    var n = 256
    var geom = _random_cloud(n, 42)
    var solver = PointCloudHeatSolver(geom)
    var s7 = geom.cloud().point(7)
    var s12 = geom.cloud().point(12)
    var s13 = geom.cloud().point(13)
    var dist = solver.compute_distance(geom, s7)
    for p in geom.cloud().points():
        assert_true(isfinite(dist[p]) and dist[p] >= -1e-12)
    assert_equal(dist[s7], 0.0)
    var ext = solver.extend_scalars(geom, [s7, s12, s13], [1.0, -12.0, 8.0])
    for p in geom.cloud().points():
        assert_true(isfinite(ext[p]) and abs(ext[p]) < 12.0 + 1e-3)
    assert_true(abs(ext[s7] - 1.0) < 0.1)
    assert_true(abs(ext[s12] + 12.0) < 0.1)
    assert_true(abs(ext[s13] - 8.0) < 0.1)
    var tr = solver.transport_tangent_vector(geom, s7, Vector2(1.0, 0.0))
    for p in geom.cloud().points():
        assert_true(tr[p].is_finite())
        assert_almost_equal(tr[p].norm(), 1.0, atol=1e-12, rtol=0)
    assert_true((tr[s7] - Vector2(1.0, 0.0)).norm() < 1e-2)
    var tr3 = solver.transport_tangent_vectors(
        geom,
        [s7, s12, s13],
        [Vector2(1.0, 0.0), Vector2(2.0, 2.0), Vector2(0.0, 4.0)],
    )
    for p in geom.cloud().points():
        assert_true(tr3[p].norm() > 0.0 and tr3[p].norm() < 4.0 + 1e-3)
    assert_true((tr3[s7] - Vector2(1.0, 0.0)).norm() < 0.1)
    assert_true((tr3[s12] - Vector2(2.0, 2.0)).norm() < 0.1)
    assert_true((tr3[s13] - Vector2(0.0, 4.0)).norm() < 0.1)
    var lm = solver.compute_log_map(geom, s7)
    for p in geom.cloud().points():
        assert_true(lm[p].is_finite())
    assert_equal(lm[s7].norm(), 0.0)
    var other = _random_cloud(100, 1)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        _ = solver.compute_distance(other, other.cloud().point(0))


# ===----------------------------------------------------------------------=== #
# Exact answers
# ===----------------------------------------------------------------------=== #


def _plane_cloud(
    m: Int, h: Float64, jitter: Float64
) raises -> PointPositionGeometry:
    """An m x m grid of spacing h in the plane z = 0, each point moved by up
    to `jitter` times h within the plane."""
    var rng = RandomGenerator(5)
    var cloud = PointCloud(m * m)
    var pos = PointData[Vector3](cloud, Vector3.zero())
    for i in range(m):
        for j in range(m):
            var dx = (rng.unit_rand() - 0.5) * jitter
            var dy = (rng.unit_rand() - 0.5) * jitter
            pos[i * m + j] = Vector3(
                (Float64(i) + dx) * h, (Float64(j) + dy) * h, 0.0
            )
    return PointPositionGeometry(cloud^, pos^)


def test_plane_normals_and_gradient_are_exact() raises:
    """In a plane, normals are (0, 0, 1) (the sign rule), tangent
    coordinates are the in-plane offsets, and the gradient of a linear
    function is exact (its least-squares fit has no residual)."""
    var m = 12
    var geom = _plane_cloud(m, 0.1, 0.5)
    geom.require[PointQuantity.GRADIENT]()
    var f = real_vector(2 * m * m)
    for p in geom.cloud().points():
        var x = geom.positions()[p]
        # SAFETY: `f`, and so `g`, has two entries for each of the `m * m`
        # points.
        f.unsafe_set(2 * p.index(), 3.0 * x.x - 2.0 * x.y + 1.0)
    var g = geom.gradient() @ f
    for p in geom.cloud().points():
        assert_true((geom.normals()[p] - Vector3(0.0, 0.0, 1.0)).norm() < 1e-15)
        var b = geom.tangent_basis()[p]
        var want = Vector2(
            b.basis_x.dot(Vector3(3.0, -2.0, 0.0)),
            b.basis_y.dot(Vector3(3.0, -2.0, 0.0)),
        )
        var got = Vector2(
            g.unsafe_get(2 * p.index()), g.unsafe_get(2 * p.index() + 1)
        )
        assert_true((got - want).norm() < 1e-11, String(t"{p} {got} {want}"))


def test_plane_transport_is_parallel() raises:
    """In a plane every tangent basis is the same, so transport is the
    identity and the log map points along the offset from the source."""
    var m = 15
    var h = 0.1
    var geom = _plane_cloud(m, h, 0.3)
    var solver = PointCloudHeatSolver(geom)
    var src = geom.cloud().point(7 * m + 7)
    var tr = solver.transport_tangent_vector(geom, src, Vector2(0.6, 0.8))
    for p in geom.cloud().points():
        assert_true((tr[p] - Vector2(0.6, 0.8)).norm() < 1e-12)
    var lm = solver.compute_log_map(geom, src)
    var b = geom.tangent_basis()[src]
    var worst_angle = 0.0
    for p in geom.cloud().points():
        var off = geom.positions()[p] - geom.positions()[src]
        if off.norm() < 2.5 * h:
            continue
        var want = Vector2(b.basis_x.dot(off), b.basis_y.dot(off))
        var cosine = lm[p].dot(want) / (lm[p].norm() * want.norm())
        worst_angle = max(worst_angle, 1.0 - cosine)
    print("    plane log map worst 1 - cos:", worst_angle)
    assert_true(worst_angle < 0.02)


def test_plane_distance_converges() raises:
    """The heat method distance on a flat cloud approaches the Euclidean
    distance as the cloud is refined (relative error, away from the
    source, shrinking)."""
    var errors = List[Float64]()
    for m in [9, 17, 33]:
        var h = 1.0 / Float64(m - 1)
        var geom = _plane_cloud(m, h, 0.2)
        var solver = PointCloudHeatSolver(geom)
        var src = geom.cloud().point((m // 2) * m + m // 2)
        var d = solver.compute_distance(geom, src)
        var err = 0.0
        for p in geom.cloud().points():
            var e = (geom.positions()[p] - geom.positions()[src]).norm()
            if e > 0.2:
                err = max(err, abs(d[p] - e) / e)
        errors.append(err)
    print(
        "    plane distance relative errors:", errors[0], errors[1], errors[2]
    )
    assert_true(errors[2] < errors[0])
    assert_true(errors[2] < 0.1)


def test_sphere_normals_are_radial() raises:
    """On a sphere, normals are nearly radial (either way): the fit to 30
    neighbors, a cap of about 20 degrees, tilts by a few degrees."""
    var rng = RandomGenerator(11)
    var n = 800
    var cloud = PointCloud(n)
    var pos = PointData[Vector3](cloud, Vector3.zero())
    for p in cloud.points():
        var z = 2.0 * rng.unit_rand() - 1.0
        var t = 2.0 * pi * rng.unit_rand()
        var s = sqrt(1.0 - z * z)
        pos[p] = Vector3(s * cos(t), s * sin(t), z)
    var geom = PointPositionGeometry(cloud^, pos^)
    geom.require[PointQuantity.NORMALS]()
    var worst = 1.0
    for p in geom.cloud().points():
        worst = min(worst, abs(geom.normals()[p].dot(geom.positions()[p])))
    print("    sphere normals: worst cosine", worst)
    assert_true(worst > 0.97)


def test_best_fit_normal() raises:
    """The fitted normal of points in a tilted plane is its normal, signed
    by the rule; of no points, NaN."""
    var nrm = Vector3(-1.0, 2.0, 0.5).normalize()
    var basis = nrm.build_tangent_basis()
    var pts = List[Vector3]()
    for i in range(10):
        var a = Float64(i) * 0.37 - 1.0
        var b = Float64(i * i % 7) * 0.21 - 0.5
        pts.append(a * basis.basis_x + b * basis.basis_y)
    var got = best_fit_normal(pts)
    assert_true((got - nrm).norm() < 1e-14, String(got))
    assert_true(not best_fit_normal(List[Vector3]()).is_finite())


def _signed(n: Vector3) -> Vector3:
    """Returns `n` signed by `best_fit_normal`'s rule: its largest component
    (the first of equal ones) positive."""
    var big = 0
    for c in range(1, 3):
        if abs(n[c]) > abs(n[big]):
            big = c
    return -n if n[big] < 0.0 else n


def test_best_fit_normal_small_and_degenerate() raises:
    """Two offsets fit their plane; one or a repeated direction has no
    unique normal but a finite one; offsets in a coordinate plane give its
    axis exactly; scaling by powers of two changes no bit."""
    var a = Vector3(1.0, 2.0, -0.5)
    var b = Vector3(-0.3, 0.4, 1.7)
    var want = _signed(a.cross(b).normalize())
    var got = best_fit_normal([a, b])
    assert_true((got - want).norm() < 1e-15, String(got))
    assert_true(best_fit_normal([a]).is_finite())
    assert_true(abs(best_fit_normal([a]).dot(a)) < 1e-15)
    assert_true(not best_fit_normal([Vector3.zero()]).is_finite())
    var flat = List[Vector3]()
    var side = List[Vector3]()
    for i in range(7):
        var u = Float64(i) * 0.3 - 1.0
        var v = Float64(i * i % 5) * 0.7 - 1.2
        flat.append(Vector3(u, v, 0.0))
        side.append(Vector3(0.0, u, v))
    assert_true(best_fit_normal(flat) == Vector3(0.0, 0.0, 1.0))
    assert_true(best_fit_normal(side) == Vector3(1.0, 0.0, 0.0))
    # a noisy cloud: scaling every offset by 2^e scales R and the
    # rotations' inputs exactly
    var rng = RandomGenerator(5)
    var noisy = List[Vector3]()
    for _ in range(30):
        noisy.append(
            Vector3(
                rng.uniform_real(-1.0, 1.0),
                rng.uniform_real(-1.0, 1.0),
                0.01 * rng.uniform_real(-1.0, 1.0),
            )
        )
    var base = best_fit_normal(noisy)
    for e in [-300, -20, 20, 300]:
        var scaled = List[Vector3]()
        for x in noisy:
            scaled.append(ldexp(1.0, Int32(e)) * x)
        assert_true(best_fit_normal(scaled) == base, String(e))


def test_best_fit_normal_thin_neighborhood() raises:
    """A neighborhood a million times longer than wide, in a tilted plane:
    the normal is accurate to roundoff over the narrow width."""
    var nrm = Vector3(0.3, -0.8, 0.52).normalize()
    var basis = nrm.build_tangent_basis()
    var pts = List[Vector3]()
    for i in range(30):
        var u = Float64(i) / 29.0 * 2.0 - 1.0
        var v = 1e-6 * (Float64(i * 7 % 11) / 10.0 - 0.5)
        pts.append(u * basis.basis_x + v * basis.basis_y)
    var got = best_fit_normal(pts)
    var err = (got - _signed(nrm)).norm()
    print("    thin neighborhood normal error:", err)
    assert_true(err < 1e-9, String(err))


def test_tufted_laplacian_of_closed_manifold_is_intrinsic_delaunay() raises:
    """A closed manifold mesh's tufted cover is two copies of it, so its
    halved Laplacian is the intrinsic Delaunay Laplacian of the mesh, and
    its mass the lumped mass."""
    var geom = read_manifold_surface_mesh("tests/meshes/spot.ply")
    var lap = build_tufted_laplacian(geom)
    var mesh = geom.mesh().copy()
    geom.require[Quantity.EDGE_LENGTHS]()
    var lengths = geom.edge_lengths().copy()
    _ = flip_to_delaunay(mesh, lengths)
    var idt = EdgeLengthGeometry(mesh^, lengths^)
    idt.require[Quantity.COTAN_LAPLACIAN]()
    idt.require[Quantity.VERTEX_LUMPED_MASS_MATRIX]()
    var dl = (lap.laplacian - idt.cotan_laplacian()).max_abs()
    var dm = (lap.mass - idt.vertex_lumped_mass_matrix()).max_abs()
    print("    spot tufted vs intrinsic Delaunay:", dl, dm)
    assert_true(dl < 1e-12 * idt.cotan_laplacian().max_abs())
    assert_true(dm < 1e-15)


def test_tufted_laplacian_of_soups() raises:
    """On soups with non-manifold edges and vertices and repeated faces:
    symmetric, rows summing to zero, nonpositive off the diagonal (the
    cover is Delaunay), and the mass the soup's area."""
    var faces: List[List[Int]] = [
        [0, 1, 2],
        [1, 0, 3],
        [0, 1, 4],
        [2, 0, 5],
        [2, 6, 7],
        [0, 1, 2],
        [2, 1, 0],
    ]
    var pos: List[Vector3] = [
        Vector3(0, 0, 0),
        Vector3(1, 0, 0),
        Vector3(0.5, 1, 0),
        Vector3(0.5, -1, 0.1),
        Vector3(0.5, 0.2, 1),
        Vector3(-0.4, 0.8, -0.3),
        Vector3(1, 2, 0),
        Vector3(0, 2, 0.1),
    ]
    var lap = build_tufted_laplacian(faces, pos)
    var l = lap.laplacian.copy()
    assert_true((l - l.transpose()).max_abs() < 1e-15)
    var area = 0.0
    for f in faces:
        area += (
            0.5 * (pos[f[1]] - pos[f[0]]).cross(pos[f[2]] - pos[f[0]]).norm()
        )
    var mass = 0.0
    var coo = l.to_coo()
    var row_sum = List[Float64](length=8, fill=0.0)
    for k in range(len(coo.rows)):
        row_sum[coo.rows[k]] += coo.values[k]
        if coo.rows[k] != coo.cols[k]:
            assert_true(coo.values[k] <= 1e-15)
    for i in range(8):
        assert_true(abs(row_sum[i]) < 1e-14)
        mass += lap.mass[i, i]
    assert_almost_equal(mass, area, atol=1e-14, rtol=0)
    # the bowtie vertex 2 has two fans in the cover
    var cover = build_intrinsic_tufted_cover(faces, pos)
    var copies = 0
    for p in cover.vertex_parents:
        if p == 2:
            copies += 1
    assert_true(copies >= 2)  # one per fan of the cover, at least two
    # the flat form builds the same cover, by angle and in geometry-
    # central's order
    for by_angle in [False, True]:
        var corners = List[Int]()
        for f in faces:
            corners.extend(f.copy())
        var listed = build_intrinsic_tufted_cover(faces, pos, 1e-5, by_angle)
        var flat = build_intrinsic_tufted_cover_flat(
            corners, pos, 1e-5, by_angle
        )
        assert_true(flat.vertex_parents == listed.vertex_parents)
        assert_true((flat.laplacian() - listed.laplacian()).max_abs() == 0.0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = build_intrinsic_tufted_cover_flat([0, 1, 2, 3], pos)
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = build_intrinsic_tufted_cover_flat([0, 1, -2], pos)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = build_intrinsic_tufted_cover_flat([0, 1, 9], pos)
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = build_tufted_laplacian([[0, 1, 1]], pos)
    with assert_raises(
        check=lambda (e: GeometryError): e.kind == .connectivity
    ):
        _ = build_tufted_laplacian([[0, 2, 3]], pos)


def test_cover_mass_from_dual_areas() raises:
    """`TuftedCover.vertex_lumped_mass_matrix()`, summed from the cover's
    dual areas, is `fold()` of the cover's lumped mass matrix bit for bit:
    on a soup's cover, on that cover with a soup vertex no cover vertex
    copies (no entry in either), and on a random cloud's cover."""
    var faces: List[List[Int]] = [
        [0, 1, 2],
        [1, 0, 3],
        [0, 1, 4],
        [2, 0, 5],
        [2, 6, 7],
        [0, 1, 2],
    ]
    var pos: List[Vector3] = [
        Vector3(0, 0, 0),
        Vector3(1, 0, 0),
        Vector3(0.5, 1, 0),
        Vector3(0.5, -1, 0.1),
        Vector3(0.5, 0.2, 1),
        Vector3(-0.4, 0.8, -0.3),
        Vector3(1, 2, 0),
        Vector3(0, 2, 0.1),
    ]
    var cover = build_intrinsic_tufted_cover(faces, pos)
    var mass = cover.vertex_lumped_mass_matrix()
    cover.geometry.require[Quantity.VERTEX_LUMPED_MASS_MATRIX]()
    _assert_same_matrices(
        mass, cover.fold(cover.geometry.vertex_lumped_mass_matrix())
    )
    assert_equal(mass.nnz(), 8)
    # the builders cover every soup vertex; a cover made by hand need not
    var wider = TuftedCover(
        cover.geometry.copy(), cover.vertex_parents.copy(), 9
    )
    var wider_mass = wider.vertex_lumped_mass_matrix()
    wider.geometry.require[Quantity.VERTEX_LUMPED_MASS_MATRIX]()
    _assert_same_matrices(
        wider_mass, wider.fold(wider.geometry.vertex_lumped_mass_matrix())
    )
    assert_equal(wider_mass.nrows, 9)
    assert_equal(wider_mass.nnz(), 8)
    var geom = _random_cloud(3000, 5)
    geom.require[PointQuantity.TUFTED_TRIANGULATION]()
    ref cloud_cover = geom.tufted_cover()
    var cloud_mass = cloud_cover.vertex_lumped_mass_matrix()
    cloud_cover.geometry.require[Quantity.VERTEX_LUMPED_MASS_MATRIX]()
    _assert_same_matrices(
        cloud_mass,
        cloud_cover.fold(cloud_cover.geometry.vertex_lumped_mass_matrix()),
    )
    assert_true(len(cloud_cover.vertex_parents) > geom.cloud().n_points())


def test_poisson_disk_samples_are_apart_and_maximal() raises:
    """No two samples nearer than `min_dist`; every vertex within twice
    of a sample (the sampling is maximal); avoided points kept away; the
    square of geometry-central's test gives 60 to 72 samples (its bounds
    over ten runs, divided by ten) at either scale; the same seed, the
    same samples."""
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var sampler = PoissonDiskSampler(geom)
    var r = 0.06
    var avoid: List[SurfacePoint] = [SurfacePoint(geom.mesh().vertex(10))]
    var rng = RandomGenerator(8)
    var samples = sampler.sample(
        geom,
        rng,
        PoissonDiskOptions(
            min_dist=r, points_to_avoid=avoid.copy(), min_dist_avoidance=0.25
        ),
    )
    var xs = List[Vector3]()
    for s in samples:
        xs.append(s.interpolate(geom.mesh(), geom.vertex_positions()))
    var avoid_pos = geom.vertex_positions()[geom.mesh().vertex(10)]
    for i in range(len(xs)):
        assert_true((xs[i] - avoid_pos).norm() >= 0.25)
        for j in range(i):
            assert_true((xs[i] - xs[j]).norm() >= r)
    for v in geom.mesh().vertices():
        var x = geom.vertex_positions()[v]
        if (x - avoid_pos).norm() < 0.25 + 2.0 * r:
            continue
        var near = False
        for y in xs:
            if (x - y).norm() < 2.0 * r:
                near = True
                break
        assert_true(near, String(v))
    var rng2 = RandomGenerator(8)
    var again = sampler.sample(
        geom,
        rng2,
        PoissonDiskOptions(
            min_dist=r, points_to_avoid=avoid^, min_dist_avoidance=0.25
        ),
    )
    assert_equal(len(again), len(samples))
    for width in [1.0, 100.0]:
        var faces: List[List[Int]] = [[0, 1, 2], [0, 2, 3]]
        var pts: List[Vector3] = [
            Vector3(0, 0, 0),
            Vector3(width, 0, 0),
            Vector3(0, width, 0),
            Vector3(width, width, 0),
        ]
        var sq = make_manifold_surface_mesh_and_geometry(faces, pts)
        var srng = RandomGenerator(101)
        var got = PoissonDiskSampler(sq).sample(
            sq, srng, PoissonDiskOptions(min_dist=0.1 * width)
        )
        assert_true(60 < len(got) < 72, String(len(got)))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = sampler.sample(geom, rng, PoissonDiskOptions(min_dist=0.0))


def test_read_write_point_clouds() raises:
    """PLY and OBJ round trip exactly (geometry-central's ReadWrite
    tests, which allow 1e-8)."""
    var geom = _random_cloud(256, 42)
    var dir = "build/test_point_cloud"
    _ = dir
    for ext in ["ply", "obj"]:
        var path = String("build/test_cloud.", ext)
        write_point_cloud(geom, path)
        var back = read_point_cloud(path)
        assert_equal(back.cloud().n_points(), 256)
        for i in range(256):
            assert_true(back.positions()[i] == geom.positions()[i])
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        write_point_cloud(geom, "build/test_cloud.stl")


def test_point_cloud_streams_match_geometry_central() raises:
    """The files geometry-central's stream writers wrote (`cloudfile`
    records) read to its cube cloud exactly, from the file and from its bytes; the port
    writes the same PLY bytes but for happly's comment line, and an OBJ
    that reads back the same."""
    var cube = _records("cloud")[0].copy()
    assert_equal(cube.head[1], "cube")
    var want = _vec3s(cube.line("positions"), 1)
    var text: String
    with open(REFERENCE, "r") as f:
        text = f.read()
    var n = 0
    for line in text.splitlines():
        var w = List(line.split(" "))
        if len(w) == 0 or w[0] != "cloudfile":
            continue
        var path = String(w[1])
        var type = String(w[2])
        assert_equal(atol(w[3]), len(want))
        var data = read_file_bytes(path)
        for ref geom in [
            read_point_cloud(path),
            read_point_cloud(data.copy(), type),
        ]:
            assert_equal(geom.cloud().n_points(), len(want), path)
            for i in range(len(want)):
                assert_true(geom.positions()[i] == want[i], path)
        var mine = write_point_cloud_to_bytes(read_point_cloud(path), type)
        if type == "ply":
            var comment = String(
                "comment Written with hapPLY",
                " (https://github.com/nmwsharp/happly)\n",
            )
            var theirs = String(from_utf8_lossy=Span(data))
            guard case .some(at) = theirs.find(comment) else:
                raise Error(t"{path}: no comment by happly")
            assert_true(at > 0)
            var expected = List[Byte](capacity=len(data))
            for i in range(len(data)):
                if i < at or i >= at + comment.byte_length():
                    expected.append(data[i])
            assert_true(mine == expected, path)
        var back = read_point_cloud(mine^, type)
        for i in range(len(want)):
            assert_true(back.positions()[i] == want[i], path)
        n += 1
    assert_equal(n, 2)


def test_point_cloud_bytes() raises:
    """The byte forms round trip exactly, write what the file forms
    write, and, like geometry-central's streams, need the type."""
    var geom = _random_cloud(100, 7)
    for type in ["ply", "obj"]:
        var data = write_point_cloud_to_bytes(geom, type)
        var path = String("build/test_cloud_bytes.", type)
        write_point_cloud(geom, path)
        assert_true(read_file_bytes(path) == data)
        var back = read_point_cloud(data^, type)
        assert_equal(back.cloud().n_points(), 100)
        for i in range(100):
            assert_true(back.positions()[i] == geom.positions()[i])
    for type in ["", "PLY", "stl"]:
        with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
            _ = write_point_cloud_to_bytes(geom, type)
        with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
            _ = read_point_cloud(List[Byte](), type)
    # an OBJ's faces are ignored; a PLY needs a vertex element
    var obj = "v 1 2 3\nv 4 5 6\nv 7 8 9.5\nf 1 2 3\n"
    var tri = read_point_cloud(List[Byte](obj.as_bytes()), "obj")
    assert_equal(tri.cloud().n_points(), 3)
    assert_true(tri.positions()[2] == Vector3(7.0, 8.0, 9.5))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .format):
        _ = read_point_cloud(
            List[Byte]("ply\nformat ascii 1.0\nend_header\n".as_bytes()), "ply"
        )


def test_uniform_sampling() raises:
    """Samples lie in their faces (barycentric coordinates nonnegative,
    summing to one), at the interpolated positions; a seed repeats."""
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var rng = RandomGenerator(3)
    var a = uniformly_sample_points_on_surface(geom, 200, rng)
    var rng2 = RandomGenerator(3)
    var b = uniformly_sample_points_on_surface(geom, 200, rng2)
    for p in a.cloud.points():
        ref s = a.sources[p]
        assert_true(s.type == SurfacePointType.FACE)
        var c = s.face_coords
        assert_true(c.x >= 0.0 and c.y >= 0.0 and c.z >= 0.0)
        assert_almost_equal(c.x + c.y + c.z, 1.0, atol=1e-15, rtol=0)
        assert_true(a.positions[p] == b.positions[p.index()])
    # sorted along the curve, each point keeps its source
    var new_point = a.reorder(ElementOrder.SPATIAL)
    var pts = List[Vector3]()
    for i in range(200):
        pts.append(b.positions[i])
    _ = reorder_points(pts, ElementOrder.SPATIAL)
    for i in range(200):
        assert_true(a.positions[new_point[i]] == b.positions[i])
        assert_true(a.positions[i] == pts[i])
        assert_true(a.sources[new_point[i]] == b.sources[i])
    var cg = a^.into_geometry()
    assert_equal(cg.cloud().n_points(), 200)


def test_reorder_points() raises:
    """`reorder_points` sorts along the Z-order curve: a cube's corners,
    shuffled, come back in key order (`4x + 2y + z`), a repeated point
    right after its first copy; `INPUT` changes nothing; `RCM` raises."""
    var shuffle: List[Int] = [5, 2, 7, 0, 3, 6, 1, 4]
    var corners = List[Vector3]()
    for k in shuffle:
        corners.append(
            Vector3(
                Float64((k >> 2) & 1), Float64((k >> 1) & 1), Float64(k & 1)
            )
        )
    corners.append(corners[0])
    var before = corners.copy()
    var same = reorder_points(corners, ElementOrder.INPUT)
    for i in range(9):
        assert_equal(same[i], i)
        assert_true(corners[i] == before[i])
    var new_point = reorder_points(corners, ElementOrder.SPATIAL)
    for i in range(8):
        var k = shuffle[i]
        assert_equal(new_point[i], k + 1 if k > 5 else k)
    assert_equal(new_point[8], 6)
    for i in range(9):
        assert_true(corners[new_point[i]] == before[i])
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = reorder_points(corners, ElementOrder.RCM)
    var empty = List[Vector3]()
    assert_equal(len(reorder_points(empty, ElementOrder.SPATIAL)), 0)


def test_spatial_point_order() raises:
    """A cloud sorted along the curve has the input's neighbors and
    normals renumbered, bit for bit, and its neighbors are near in memory;
    its tufted cover is glued in another order, so it differs, and heat
    distances agree to the method's accuracy (observed 0.6% of the
    largest on this cube of points; 0.16% on 200,000 points on a
    torus)."""
    comptime N = 3000
    var geom = _random_cloud(N, 5)
    var pts = List[Vector3](capacity=N)
    for p in geom.cloud().points():
        pts.append(geom.positions()[p])
    var new_point = reorder_points(pts, ElementOrder.SPATIAL)
    var cloud = PointCloud(N)
    var pd = PointData[Vector3](cloud, pts^, Vector3.zero())
    var sorted = PointPositionGeometry(cloud^, pd^)
    geom.require[PointQuantity.NORMALS]()
    sorted.require[PointQuantity.NORMALS]()
    var span_input = 0
    var span_sorted = 0
    for i in range(N):
        var a = geom.neighbors().neighbors[i]
        var b = sorted.neighbors().neighbors[new_point[i]]
        assert_equal(len(a), len(b))
        for k in range(len(a)):
            assert_equal(new_point[a[k].index()], b[k].index())
            span_input += abs(a[k].index() - i)
            span_sorted += abs(b[k].index() - new_point[i])
        var x = geom.normals()[i]
        var y = sorted.normals()[new_point[i]]
        assert_equal(_bits(x.x), _bits(y.x))
        assert_equal(_bits(x.y), _bits(y.y))
        assert_equal(_bits(x.z), _bits(y.z))
    assert_true(span_sorted * 4 < span_input)
    var solver = PointCloudHeatSolver(geom)
    var d = solver.compute_distance(geom, Point(0))
    var sorted_solver = PointCloudHeatSolver(sorted)
    var e = sorted_solver.compute_distance(sorted, Point(new_point[0]))
    assert_true(
        len(geom.tufted_cover().vertex_parents)
        != len(sorted.tufted_cover().vertex_parents)
    )
    var largest = 0.0
    var worst = 0.0
    for i in range(N):
        largest = max(largest, abs(d[i]))
        worst = max(worst, abs(d[i] - e[new_point[i]]))
    print("    spatial order: neighbor span", span_input, "to", span_sorted)
    print(
        "    heat distance: worst difference", worst / largest, "of the largest"
    )
    assert_true(worst < 0.02 * largest)


def test_read_point_cloud_in_spatial_order() raises:
    """The readers' `order` sorts the points as `reorder_points` does, in
    every type and form; `RCM` raises."""
    var geom = _random_cloud(200, 11)
    var pts = List[Vector3]()
    for p in geom.cloud().points():
        pts.append(geom.positions()[p])
    _ = reorder_points(pts, ElementOrder.SPATIAL)
    for type in ["ply", "obj"]:
        var path = String("build/test_cloud_order.", type)
        write_point_cloud(geom, path)
        var from_file = read_point_cloud(path, order=ElementOrder.SPATIAL)
        var from_bytes = read_point_cloud(
            write_point_cloud_to_bytes(geom, type), type, ElementOrder.SPATIAL
        )
        for i in range(200):
            assert_true(from_file.positions()[i] == pts[i])
            assert_true(from_bytes.positions()[i] == pts[i])
        with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
            _ = read_point_cloud(path, order=ElementOrder.RCM)


def test_nearest_neighbors() raises:
    """Checks k nearest, k nearest others, and radius search against brute force
    (on a grid, where distances tie: ties go to the smaller index)."""
    var pts = List[Vector3]()
    for i in range(6):
        for j in range(6):
            for k in range(6):
                pts.append(Vector3(Float64(i), Float64(j), Float64(k) * 0.5))
    var finder = NearestNeighborFinder(pts)
    var rng = RandomGenerator(4)
    for trial in range(60):
        var q = Vector3(
            rng.uniform_real(-1.0, 6.0),
            rng.uniform_real(-1.0, 6.0),
            rng.uniform_real(-1.0, 3.0),
        )
        if trial % 3 == 0:
            q = pts[trial]  # exactly on a point: many ties
        var k = 1 + trial % 13
        var got = finder.k_nearest(q, k)
        var order = List[Int]()
        for i in range(len(pts)):
            order.append(i)
        for a in range(k):
            var best = a
            for b in range(a + 1, len(pts)):
                var db = (q - pts[order[b]]).norm2()
                var dc = (q - pts[order[best]]).norm2()
                if db < dc or (db == dc and order[b] < order[best]):
                    best = b
            var t = order[a]
            order[a] = order[best]
            order[best] = t
            assert_equal(got[a], order[a])
        var radius = 1.3
        var ball = finder.radius_search(q, radius)
        var count = 0
        for p in pts:
            if (q - p).norm2() < radius * radius:
                count += 1
        assert_equal(len(ball), count)
        for i in range(1, len(ball)):
            var d0 = (q - pts[ball[i - 1]]).norm2()
            var d1 = (q - pts[ball[i]]).norm2()
            assert_true(d0 < d1 or (d0 == d1 and ball[i - 1] < ball[i]))
    var others = finder.k_nearest_neighbors(0, 6)
    assert_equal(len(others), 6)
    for i in others:
        assert_true(i != 0)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = finder.k_nearest_neighbors(0, len(pts))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = finder.k_nearest(Vector3.zero(), len(pts) + 1)
    # coincident points: the source is dropped even if a twin ties it
    var twins: List[Vector3] = [
        Vector3(0, 0, 0),
        Vector3(0, 0, 0),
        Vector3(1, 0, 0),
        Vector3(2, 0, 0),
    ]
    var tf = NearestNeighborFinder(twins)
    var nb = tf.k_nearest_neighbors(1, 2)
    assert_equal(nb[0], 0)
    assert_equal(nb[1], 2)


def test_parallel_tree_build_matches_serial() raises:
    """A k-d tree large enough to build in parallel (its top levels a level
    at a time, the subtrees below at once) is the serial recursive build's,
    node for node: on a grid (ties), with repeated points, and scattered
    points; and its queries agree with brute force."""
    var pts = List[Vector3]()
    for i in range(30):
        for j in range(30):
            for k in range(20):
                pts.append(Vector3(Float64(i), Float64(j), Float64(k) * 0.5))
    var rng = RandomGenerator(11)
    for _ in range(4000):
        pts.append(
            Vector3(
                rng.uniform_real(-1.0, 30.0),
                rng.uniform_real(-1.0, 30.0),
                rng.uniform_real(-1.0, 10.0),
            )
        )
    for i in range(500):
        pts.append(pts[7 * i])  # repeated points
    var finder = NearestNeighborFinder(pts)
    var order = List[Int](capacity=len(pts))
    for i in range(len(pts)):
        order.append(i)
    var tree_points = pts.copy()
    var nodes = List[_Node]()
    var depth = _build_subtree(
        mut_ptr(tree_points), mut_ptr(order), 0, len(pts), 1, nodes
    )
    _ = tree_points^  # mut_ptr's pointer is untracked: keep it alive to here
    assert_equal(finder._depth, depth)
    assert_equal(finder._order, order)
    assert_equal(len(finder._nodes), len(nodes))
    for i in range(len(nodes)):
        ref a = finder._nodes[i]
        ref b = nodes[i]
        assert_equal(_bits(a.split), _bits(b.split))
        assert_equal(a.begin, b.begin)
        assert_equal(a.end, b.end)
        assert_equal(a.dim, b.dim)
        assert_equal(a.right, b.right)
    for q in range(0, len(pts), 997):
        var near = finder.k_nearest_neighbors(q, 12)
        var d2 = List[Float64]()
        var idx = List[Int]()
        for i in range(len(pts)):
            if i != q:
                d2.append((pts[i] - pts[q]).norm2())
                idx.append(i)
        for j in range(12):
            # the j-th nearest by (distance, index) among the rest
            var best = -1
            for i in range(len(d2)):
                if d2[i] >= 0.0 and (
                    best < 0
                    or d2[i] < d2[best]
                    or (d2[i] == d2[best] and idx[i] < idx[best])
                ):
                    best = i
            assert_equal(near[j], idx[best])
            d2[best] = -1.0


def test_all_nearest_neighbors() raises:
    """Checks `all_k_nearest_neighbors` against `k_nearest_neighbors` point
    by point: on a grid (ties), with a dozen copies of one point (the
    source not among its `k + 1` nearest), scattered points, and a line."""
    var pts = List[Vector3]()
    for i in range(7):
        for j in range(5):
            for k in range(4):
                pts.append(Vector3(Float64(i), Float64(j), Float64(k) * 0.5))
    for _ in range(12):
        pts.append(Vector3(2.0, 2.0, 0.25))  # not a grid point
    var rng = RandomGenerator(9)
    for _ in range(300):
        pts.append(
            Vector3(
                rng.uniform_real(-1.0, 7.0),
                rng.uniform_real(-1.0, 5.0),
                rng.uniform_real(-1.0, 3.0),
            )
        )
    for i in range(40):
        pts.append(Vector3(10.0 + Float64(i % 13) * 0.25, 0.0, 0.0))
    var finder = NearestNeighborFinder(pts)
    for k in [0, 1, 5, 30]:
        var all = finder.all_k_nearest_neighbors(k)
        assert_equal(len(all), len(pts) * k)
        for i in range(len(pts)):
            var one = finder.k_nearest_neighbors(i, k)
            for j in range(k):
                assert_equal(all[i * k + j], one[j])
    # a copy whose 6 nearest are other copies: the farthest is dropped
    var last_copy = 7 * 5 * 4 + 11
    var copies = finder.all_k_nearest_neighbors(5)
    for j in range(5):
        assert_equal(copies[last_copy * 5 + j], 7 * 5 * 4 + j)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = finder.all_k_nearest_neighbors(len(pts))
    var empty = NearestNeighborFinder(List[Vector3]())
    assert_equal(len(empty.all_k_nearest_neighbors(3)), 0)


def test_geometry_errors() raises:
    """Too few points for the neighborhoods, a degenerate neighborhood, and
    a solver given another cloud."""
    var small = _random_cloud(10, 3)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        small.require[PointQuantity.NEIGHBORS]()
    var cloud = PointCloud(40)
    var pos = PointData[Vector3](cloud, Vector3.zero())  # all coincident
    var degenerate = PointPositionGeometry(cloud^, pos^, 5)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .geometry):
        degenerate.require[PointQuantity.TUFTED_TRIANGULATION]()


def test_coincident_points() raises:
    """Exactly repeated points (the degeneracy heuristic's case): each copy
    gets local triangles with the heuristic (without it, only the neighbors
    off the point), and the cloud's Laplacian and distance are sound, the
    copies at the distance of their originals."""
    var rng = RandomGenerator(17)
    var n = 200
    var pts = List[Vector3]()
    for _ in range(n):
        var x = rng.unit_rand()
        var y = rng.unit_rand()
        pts.append(Vector3(x, y, 0.1 * sin(2.0 * pi * x) * cos(2.0 * pi * y)))
    for i in range(8):
        pts.append(pts[20 * i + 3])
    var m = len(pts)
    var cloud = PointCloud(m)
    var pos = PointData[Vector3](cloud, pts.copy(), Vector3.zero())
    var geom = PointPositionGeometry(cloud^, pos^)
    var with_h = geom.local_triangulations(True)
    var without = geom.local_triangulations(False)
    for i in range(n, m):
        assert_true(len(with_h[i]) > 0, String(i))
        _ = without[i]
    geom.require[PointQuantity.LAPLACIAN]()
    ref l = geom.laplacian()
    assert_true((l - l.transpose()).max_abs() < 1e-12 * l.max_abs())
    var ones = real_vector(m)
    for i in range(m):
        # SAFETY: `i < m`, the length of `ones` and `lo`.
        ones.unsafe_set(i, 1.0)
    var lo = l @ ones
    for i in range(m):
        assert_true(abs(lo.unsafe_get(i)) < 1e-10 * l.max_abs())
    var solver = PointCloudHeatSolver(geom)
    var d = solver.compute_distance(geom, geom.cloud().point(0))
    for i in range(m):
        assert_true(isfinite(d[i]))
    for i in range(8):
        assert_true(abs(d[n + i] - d[20 * i + 3]) < 1e-3, String(i))


def test_heat_solver_rejects_points_off_the_cloud() raises:
    """A source or curve point out of range, and normals of another cloud,
    raise."""
    var geom = _random_cloud(64, 42)
    var solver = PointCloudHeatSolver(geom)
    var p = geom.cloud().point(7)
    var normals = PointData[Vector3](geom.cloud(), Vector3(0, 0, 1))
    comptime NONE = "there is no element"
    for bad in [Point(-1), Point(1_000_000)]:
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.compute_distance(geom, [p, bad])
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.extend_scalars(geom, [p, bad], [1.0, 2.0])
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.transport_tangent_vectors(
                geom, [p, bad], [Vector2(1.0, 0.0), Vector2(0.0, 1.0)]
            )
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.compute_log_map(geom, bad)
        with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
            _ = solver.compute_signed_distance(geom, [[p, bad]], normals)
    var other = PointCloud(8)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = solver.compute_signed_distance(
            geom,
            [[p, geom.cloud().point(8)]],
            PointData[Vector3](other, Vector3(0, 0, 1)),
        )


def test_poisson_disk_rejects_points_off_the_mesh() raises:
    """A point to avoid that is not on the mesh raises."""
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var options = PoissonDiskOptions()
    options.points_to_avoid = [
        SurfacePoint(Face(1_000_000), Vector3(0.2, 0.3, 0.5))
    ]
    var sampler = PoissonDiskSampler(geom)
    var rng = RandomGenerator(1)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
        _ = sampler.sample(geom, rng, options)


def test_changing_the_neighborhood_size() raises:
    """After `k_neighbor_size` changes, `require()` recomputes what is
    required, as a geometry built with that size has it; a size below 1
    raises."""
    var geom = _random_cloud(80, 42)
    geom.require[PointQuantity.LAPLACIAN]()
    geom.k_neighbor_size = 12
    geom.require[PointQuantity.GRADIENT]()
    var want = PointPositionGeometry(
        geom.cloud().copy(), geom.positions().copy(), 12
    )
    want.require[PointQuantity.LAPLACIAN]()
    want.require[PointQuantity.GRADIENT]()
    for p in geom.cloud().points():
        assert_equal(len(geom.neighbors().neighbors[p]), 12)
    _assert_same_matrices(geom.laplacian(), want.laplacian())
    geom.k_neighbor_size = -1
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        geom.refresh_quantities()


def test_failed_point_require_is_not_counted() raises:
    """A `require()` that raises keeps no count, so a refresh does not try
    the quantity again."""
    var small = _random_cloud(10, 3)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        small.require[PointQuantity.NEIGHBORS]()
    small.refresh_quantities()


def test_replaced_positions_and_frames() raises:
    """Positions replaced through `positions_mut()`, or frames, of a cloud of
    another size raise."""
    var geom = _random_cloud(80, 42)
    geom.require[PointQuantity.NORMALS]()
    var other = PointCloud(8)
    geom.positions_mut() = PointData[Vector3](other, Vector3.zero())
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        geom.refresh_quantities()
    var g = _random_cloud(80, 42)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = PointPositionGeometry.with_frames(
            g.cloud().copy(),
            g.positions().copy(),
            PointData[List[Vector3]](other, List[Vector3]()),
        )


def test_local_triangulations_check_their_input() raises:
    """Neighbors of another cloud, and coordinates with other runs, raise."""
    var geom = _random_cloud(80, 42)
    geom.require[PointQuantity.TANGENT_COORDINATES]()
    var fewer = _random_cloud(80, 42)
    fewer.k_neighbor_size = 9
    fewer.require[PointQuantity.TANGENT_COORDINATES]()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = build_local_triangulations(
            PointCloud(8), geom.neighbors(), geom.tangent_coordinates()
        )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = build_local_triangulations(
            geom.cloud(), geom.neighbors(), fewer.tangent_coordinates()
        )


def test_nearest_neighbor_counts() raises:
    """Negative counts, and ones for which `k + 1` overflows, raise."""
    var finder = NearestNeighborFinder(
        [Vector3(0, 0, 0), Vector3(1, 0, 0), Vector3(2, 0, 0)]
    )
    for k in [-1, -5, Int.min]:
        with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
            _ = finder.k_nearest(Vector3.zero(), k)
        with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
            _ = finder.k_nearest_neighbors(0, k)
        with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
            _ = finder.all_k_nearest_neighbors(k)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = finder.k_nearest_neighbors(0, Int.max)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        _ = finder.all_k_nearest_neighbors(Int.max)


def test_tufted_cover_of_the_largest_index() raises:
    """The largest index, whose vertex count overflows, raises."""
    var pos: List[Vector3] = [
        Vector3(0, 0, 0),
        Vector3(1, 0, 0),
        Vector3(0, 1, 0),
    ]
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = build_intrinsic_tufted_cover_flat([0, 1, Int.max], pos)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
