# The cached geometry (VertexPositionGeometry, EdgeLengthGeometry) against
# geometry-central: tests/data/geometry/reference.txt is written by
# tests/data/geometry/reference.cpp (`pixi run -e ref ref-data`), which
# computes every quantity on a few meshes (one of them after splits, flips,
# and collapses). The values are compared in roundoffs (AGENTS.md,
# Testing). The other tests port geometry-central's
# test/src/halfedge_geometry_test.cpp (on bob_small and spot, as lego.ply
# and sphere_small.ply are not ours to copy) and cover the cache itself.

from std.collections import Optional
from std.math import isnan, sqrt
from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from mogeometry import (
    PI,
    BoundaryLoop,
    Corner,
    Edge,
    EdgeData,
    EdgeLengthGeometry,
    Face,
    Halfedge,
    IntrinsicGeometry,
    ManifoldSurfaceMesh,
    Quantity,
    TangentBasis,
    Vector2,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)

comptime REFERENCE = "tests/data/geometry/reference.txt"
comptime BOB = "tests/meshes/bob_small.ply"
comptime SPOT = "tests/meshes/spot.ply"
comptime EPS = 2.220446049250313e-16


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct Op(Copyable, Movable):
    """A mutation: `split`, `flip`, or `collapse` of an edge."""

    var kind: String
    var edge: Int
    var position: Vector3
    """Where a split puts the new vertex."""


@fieldwise_init
struct Record(Copyable, Movable):
    """A quantity: `vpg.face_areas`, sampled every `stride` elements."""

    var name: String
    var stride: Int
    var values: List[Float64]


struct Case(Copyable, Movable):
    var name: String
    var faces: List[List[Int]]
    var positions: List[Vector3]
    var ops: List[Op]
    var records: List[Record]

    def __init__(out self, name: String):
        self.name = name
        self.faces = List[List[Int]]()
        self.positions = List[Vector3]()
        self.ops = List[Op]()
        self.records = List[Record]()


def _bits(word: StringSlice) raises -> Float64:
    return bitcast[DType.float64](Int64(atol(word)))


def _cases() raises -> List[Case]:
    var out = List[Case]()
    var text: String
    with open(REFERENCE, "r") as f:
        text = f.read()
    var lines = text.splitlines()
    var i = 0
    while i < len(lines):
        var w = lines[i].split(" ")
        i += 1
        if w[0] != "mesh":
            raise Error(String("unexpected line: ", w[0]))
        var c = Case(String(w[1]))
        while True:
            var x = lines[i].split(" ")
            i += 1
            if x[0] == "end":
                break
            elif x[0] == "faces":
                for _ in range(atol(x[1])):
                    var y = lines[i].split(" ")
                    i += 1
                    var face = List[Int]()
                    for k in range(1, len(y)):
                        face.append(atol(y[k]))
                    c.faces.append(face^)
            elif x[0] == "positions":
                for k in range(atol(x[1]) // 3):
                    c.positions.append(
                        Vector3(
                            _bits(x[2 + 3 * k]),
                            _bits(x[3 + 3 * k]),
                            _bits(x[4 + 3 * k]),
                        )
                    )
            elif x[0] == "split":
                c.ops.append(
                    Op(
                        "split",
                        atol(x[1]),
                        Vector3(_bits(x[2]), _bits(x[3]), _bits(x[4])),
                    )
                )
            elif x[0] == "flip" or x[0] == "collapse":
                c.ops.append(Op(String(x[0]), atol(x[1]), Vector3.zero()))
            elif x[0] == "q":
                var values = List[Float64]()
                for k in range(atol(x[3])):
                    values.append(_bits(x[4 + k]))
                c.records.append(Record(String(x[1]), atol(x[2]), values^))
            else:
                raise Error(String("unexpected line: ", x[0]))
        out.append(c^)
    return out^


def _geometry(c: Case) raises -> VertexPositionGeometry:
    return make_manifold_surface_mesh_and_geometry(c.faces, c.positions)


def _replay(mut geom: VertexPositionGeometry, ops: List[Op]) raises:
    for op in ops:
        var e = geom.mesh().edge(op.edge)
        if op.kind == "split":
            var h = geom.mesh_mut().split_edge_triangular(e)
            var v = geom.mesh().vertex(h)
            geom.vertex_positions_mut()[v] = op.position
        elif op.kind == "flip":
            assert_true(geom.mesh_mut().flip(e), String("flip ", op.edge))
        else:
            var v = geom.mesh_mut().collapse_edge_triangular(e)
            assert_true(v != Vertex(), String("collapse ", op.edge))
    geom.mesh().validate_connectivity()


# ===----------------------------------------------------------------------=== #
# Extracting quantities as geometry-central's driver writes them
# ===----------------------------------------------------------------------=== #


struct Sample(Movable):
    """Every `stride`-th live element of each kind, in mesh order."""

    var v: List[Vertex]
    var h: List[Halfedge]
    var c: List[Corner]
    var e: List[Edge]
    var f: List[Face]
    var b: List[BoundaryLoop]

    def __init__(out self, mesh: ManifoldSurfaceMesh, stride: Int):
        self.v = List[Vertex]()
        self.h = List[Halfedge]()
        self.c = List[Corner]()
        self.e = List[Edge]()
        self.f = List[Face]()
        self.b = List[BoundaryLoop]()
        var k = 0
        for x in mesh.vertices():
            if k % stride == 0:
                self.v.append(x)
            k += 1
        k = 0
        for x in mesh.halfedges():
            if k % stride == 0:
                self.h.append(x)
            k += 1
        k = 0
        for x in mesh.corners():
            if k % stride == 0:
                self.c.append(x)
            k += 1
        k = 0
        for x in mesh.edges():
            if k % stride == 0:
                self.e.append(x)
            k += 1
        k = 0
        for x in mesh.faces():
            if k % stride == 0:
                self.f.append(x)
            k += 1
        k = 0
        for x in mesh.boundary_loops():
            if k % stride == 0:
                self.b.append(x)
            k += 1


def _put(mut out: List[Float64], x: Float64):
    out.append(x)


def _put(mut out: List[Float64], x: Int):
    out.append(Float64(x))


def _put(mut out: List[Float64], v: Vector2):
    out.append(v.x)
    out.append(v.y)


def _put(mut out: List[Float64], v: Vector3):
    out.append(v.x)
    out.append(v.y)
    out.append(v.z)


def _put(mut out: List[Float64], b: TangentBasis):
    _put(out, b.basis_x)
    _put(out, b.basis_y)


def _intrinsic[
    G: IntrinsicGeometry
](mut g: G, name: String, s: Sample) raises -> List[Float64]:
    """Requires the named intrinsic (or base) quantity and returns it on the
    sampled elements."""
    comptime Q = Quantity
    var o = List[Float64]()
    if name == "vertex_indices":
        g.require[Q.VERTEX_INDICES]()
        for x in s.v:
            _put(o, g.vertex_indices()[x])
    elif name == "interior_vertex_indices":
        g.require[Q.INTERIOR_VERTEX_INDICES]()
        for x in s.v:
            _put(o, g.interior_vertex_indices()[x])
    elif name == "edge_indices":
        g.require[Q.EDGE_INDICES]()
        for x in s.e:
            _put(o, g.edge_indices()[x])
    elif name == "halfedge_indices":
        g.require[Q.HALFEDGE_INDICES]()
        for x in s.h:
            _put(o, g.halfedge_indices()[x])
    elif name == "corner_indices":
        g.require[Q.CORNER_INDICES]()
        for x in s.c:
            _put(o, g.corner_indices()[x])
    elif name == "face_indices":
        g.require[Q.FACE_INDICES]()
        for x in s.f:
            _put(o, g.face_indices()[x])
    elif name == "boundary_loop_indices":
        g.require[Q.BOUNDARY_LOOP_INDICES]()
        for x in s.b:
            _put(o, g.boundary_loop_indices()[x])
    elif name == "edge_lengths":
        g.require[Q.EDGE_LENGTHS]()
        for x in s.e:
            _put(o, g.edge_lengths()[x])
    elif name == "face_areas":
        g.require[Q.FACE_AREAS]()
        for x in s.f:
            _put(o, g.face_areas()[x])
    elif name == "vertex_dual_areas":
        g.require[Q.VERTEX_DUAL_AREAS]()
        for x in s.v:
            _put(o, g.vertex_dual_areas()[x])
    elif name == "corner_angles":
        g.require[Q.CORNER_ANGLES]()
        for x in s.c:
            _put(o, g.corner_angles()[x])
    elif name == "vertex_angle_sums":
        g.require[Q.VERTEX_ANGLE_SUMS]()
        for x in s.v:
            _put(o, g.vertex_angle_sums()[x])
    elif name == "corner_scaled_angles":
        g.require[Q.CORNER_SCALED_ANGLES]()
        for x in s.c:
            _put(o, g.corner_scaled_angles()[x])
    elif name == "vertex_gaussian_curvatures":
        g.require[Q.VERTEX_GAUSSIAN_CURVATURES]()
        for x in s.v:
            _put(o, g.vertex_gaussian_curvatures()[x])
    elif name == "face_gaussian_curvatures":
        g.require[Q.FACE_GAUSSIAN_CURVATURES]()
        for x in s.f:
            _put(o, g.face_gaussian_curvatures()[x])
    elif name == "halfedge_cotan_weights":
        g.require[Q.HALFEDGE_COTAN_WEIGHTS]()
        for x in s.h:
            _put(o, g.halfedge_cotan_weights()[x])
    elif name == "edge_cotan_weights":
        g.require[Q.EDGE_COTAN_WEIGHTS]()
        for x in s.e:
            _put(o, g.edge_cotan_weights()[x])
    elif name == "shape_length_scale":
        g.require[Q.SHAPE_LENGTH_SCALE]()
        _put(o, g.shape_length_scale())
    elif name == "mesh_length_scale":
        g.require[Q.MESH_LENGTH_SCALE]()
        _put(o, g.mesh_length_scale())
    elif name == "halfedge_vectors_in_face":
        g.require[Q.HALFEDGE_VECTORS_IN_FACE]()
        for x in s.h:
            _put(o, g.halfedge_vectors_in_face()[x])
    elif name == "transport_vectors_across_halfedge":
        g.require[Q.TRANSPORT_VECTORS_ACROSS_HALFEDGE]()
        for x in s.h:
            _put(o, g.transport_vectors_across_halfedge()[x])
    elif name == "halfedge_vectors_in_vertex":
        g.require[Q.HALFEDGE_VECTORS_IN_VERTEX]()
        for x in s.h:
            _put(o, g.halfedge_vectors_in_vertex()[x])
    elif name == "transport_vectors_along_halfedge":
        g.require[Q.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
        for x in s.h:
            _put(o, g.transport_vectors_along_halfedge()[x])
    else:
        raise Error(String("not an intrinsic quantity: ", name))
    return o^


def _embedded(
    mut g: VertexPositionGeometry, name: String, s: Sample
) raises -> List[Float64]:
    """Requires any named quantity of a VertexPositionGeometry and returns
    it on the sampled elements."""
    comptime Q = Quantity
    var o = List[Float64]()
    if name == "edge_dihedral_angles":
        g.require[Q.EDGE_DIHEDRAL_ANGLES]()
        for x in s.e:
            _put(o, g.edge_dihedral_angles()[x])
    elif name == "vertex_mean_curvatures":
        g.require[Q.VERTEX_MEAN_CURVATURES]()
        for x in s.v:
            _put(o, g.vertex_mean_curvatures()[x])
    elif name == "vertex_min_principal_curvatures":
        g.require[Q.VERTEX_MIN_PRINCIPAL_CURVATURES]()
        for x in s.v:
            _put(o, g.vertex_min_principal_curvatures()[x])
    elif name == "vertex_max_principal_curvatures":
        g.require[Q.VERTEX_MAX_PRINCIPAL_CURVATURES]()
        for x in s.v:
            _put(o, g.vertex_max_principal_curvatures()[x])
    elif name == "vertex_principal_curvature_directions":
        g.require[Q.VERTEX_PRINCIPAL_CURVATURE_DIRECTIONS]()
        for x in s.v:
            _put(o, g.vertex_principal_curvature_directions()[x])
    elif name == "face_principal_curvature_directions":
        g.require[Q.FACE_PRINCIPAL_CURVATURE_DIRECTIONS]()
        for x in s.f:
            _put(o, g.face_principal_curvature_directions()[x])
    elif name == "vertex_positions":
        g.require[Q.VERTEX_POSITIONS]()
        for x in s.v:
            _put(o, g.vertex_positions()[x])
    elif name == "face_centroids":
        g.require[Q.FACE_CENTROIDS]()
        for x in s.f:
            _put(o, g.face_centroids()[x])
    elif name == "face_normals":
        g.require[Q.FACE_NORMALS]()
        for x in s.f:
            _put(o, g.face_normals()[x])
    elif name == "vertex_normals":
        g.require[Q.VERTEX_NORMALS]()
        for x in s.v:
            _put(o, g.vertex_normals()[x])
    elif name == "face_tangent_basis":
        g.require[Q.FACE_TANGENT_BASIS]()
        for x in s.f:
            _put(o, g.face_tangent_basis()[x])
    elif name == "vertex_tangent_basis":
        g.require[Q.VERTEX_TANGENT_BASIS]()
        for x in s.v:
            _put(o, g.vertex_tangent_basis()[x])
    elif name == "vertex_dual_mean_curvature_normals":
        g.require[Q.VERTEX_DUAL_MEAN_CURVATURE_NORMALS]()
        for x in s.v:
            _put(o, g.vertex_dual_mean_curvature_normals()[x])
    else:
        return _intrinsic(g, name, s)
    return o^


# ===----------------------------------------------------------------------=== #
# Comparing
# ===----------------------------------------------------------------------=== #


def _roundoffs(got: Float64, want: Float64) -> Float64:
    """The difference in roundoffs, `EPS * max(1, |want|)`; 0 when both are
    NaN, infinite when only one is."""
    if isnan(want) or isnan(got):
        return 0.0 if isnan(want) and isnan(got) else Float64.MAX
    return abs(got - want) / (EPS * max(1.0, abs(want)))


def _tolerance(name: String) -> Float64:
    """How many roundoffs a quantity may differ by (the worst observed is
    printed). Most are a few operations from the positions: under 16. Two
    families cancel, so the port's fused multiply-adds (Mojo contracts
    `a * b - c * d`; the reference is built with -ffp-contract=off) move
    their last bits further:

    - The halfedge vectors in a face place the third corner at
      `sqrt(l_ca^2 - h^2)`, which cancels when the corner's angle is near
      90 degrees; the transport across halfedges divides two of them.
      Observed: 152 and 1,731.
    - The principal curvatures take `sqrt(H^2 - K)` of pointwise
      curvatures, after dividing by dual areas. Observed: 239.
    """
    if (
        name == "halfedge_vectors_in_face"
        or name == "transport_vectors_across_halfedge"
    ):
        return 16384.0
    if (
        name == "vertex_min_principal_curvatures"
        or name == "vertex_max_principal_curvatures"
    ):
        return 4096.0
    return 32.0


struct Worst(Movable):
    var names: List[String]
    var worst: List[Float64]
    var where_: List[String]

    def __init__(out self):
        self.names = List[String]()
        self.worst = List[Float64]()
        self.where_ = List[String]()

    def note(mut self, name: String, err: Float64, where_: String):
        for i in range(len(self.names)):
            if self.names[i] == name:
                if err > self.worst[i]:
                    self.worst[i] = err
                    self.where_[i] = where_
                return
        self.names.append(name)
        self.worst.append(err)
        self.where_.append(where_)


def _compare(
    mut worst: Worst, case_name: String, rec: Record, got: List[Float64]
) raises:
    assert_equal(len(got), len(rec.values), String(case_name, " ", rec.name))
    var w = 0.0
    var at = 0
    for i in range(len(got)):
        var r = _roundoffs(got[i], rec.values[i])
        if r > w:
            w = r
            at = i
    var bare = String(rec.name.split(".")[1])
    worst.note(rec.name, w, String(case_name, "[", at, "]"))
    if w > _tolerance(bare):
        raise Error(
            String(
                case_name,
                " ",
                rec.name,
                "[",
                at,
                "]: ",
                got[at],
                " vs geometry-central's ",
                rec.values[at],
                " (",
                w,
                " roundoffs)",
            )
        )


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #


def test_quantities_match_geometry_central() raises:
    """Every quantity of both geometries, on every mesh of the reference
    data, within a few roundoffs of geometry-central's (the curvatures
    within more; see `_tolerance`)."""
    var worst = Worst()
    var n = 0
    for c in _cases():
        var geom = _geometry(c)
        if len(c.ops) > 0:
            # quantities required before the mutations are recomputed after
            geom.require[Quantity.FACE_AREAS]()
            geom.require[Quantity.VERTEX_NORMALS]()
            _replay(geom, c.ops)
            assert_false(geom.is_fresh())
            geom.refresh()
            assert_true(geom.is_fresh())
            assert_true(geom.is_computed[Quantity.VERTEX_NORMALS]())
            assert_false(geom.is_computed[Quantity.EDGE_DIHEDRAL_ANGLES]())
        var elg = Optional[EdgeLengthGeometry]()
        for rec in c.records:
            var s = Sample(geom.mesh(), rec.stride)
            var parts = rec.name.split(".")
            var name = String(parts[1])
            if parts[0] == "vpg":
                _compare(worst, c.name, rec, _embedded(geom, name, s))
            else:
                if not elg:
                    geom.require[Quantity.EDGE_LENGTHS]()
                    elg = EdgeLengthGeometry(
                        geom.mesh().copy(), geom.edge_lengths().copy()
                    )
                _compare(worst, c.name, rec, _intrinsic(elg.value(), name, s))
            n += 1
    assert_true(n > 250)
    print("    worst difference in roundoffs, per quantity:")
    for i in range(len(worst.names)):
        print("     ", worst.names[i], worst.worst[i], "at", worst.where_[i])


def test_polygon_meshes() raises:
    """On a quad mesh, the quantities that need triangles raise; the others
    are checked against geometry-central above."""
    var c = Case("")
    for x in _cases():
        if x.name == "wavy_quads":
            c = x.copy()
    var geom = _geometry(c)
    geom.require[Quantity.FACE_NORMALS]()
    geom.require[Quantity.VERTEX_NORMALS]()
    with assert_raises(contains="triangular"):
        geom.require[Quantity.HALFEDGE_COTAN_WEIGHTS]()
    with assert_raises(contains="triangular"):
        geom.require[Quantity.FACE_GAUSSIAN_CURVATURES]()
    with assert_raises(contains="triangular"):
        geom.require[Quantity.FACE_TANGENT_BASIS]()
    var lengths = EdgeLengthGeometry(geom.mesh().copy())
    with assert_raises(contains="triangular"):
        lengths.require[Quantity.FACE_AREAS]()


# ===----------------------------------------------------------------------=== #
# geometry-central's halfedge_geometry_test.cpp
# ===----------------------------------------------------------------------=== #


def _bob() raises -> VertexPositionGeometry:
    return read_manifold_surface_mesh(BOB)


def test_purge() raises:
    """Purge: unrequire keeps a quantity, purge frees it."""
    var geom = _bob()
    assert_false(geom.is_computed[Quantity.VERTEX_INDICES]())
    geom.require[Quantity.VERTEX_INDICES]()
    assert_equal(len(geom.vertex_indices()), geom.mesh().n_vertices())
    geom.unrequire[Quantity.VERTEX_INDICES]()
    assert_true(geom.is_computed[Quantity.VERTEX_INDICES]())
    geom.purge()
    assert_false(geom.is_computed[Quantity.VERTEX_INDICES]())
    # the input is never purged
    geom.purge()
    assert_true(geom.is_computed[Quantity.VERTEX_POSITIONS]())


def test_copy() raises:
    """CopyTest: copies of both geometries compute on their own."""
    var geom = _bob()
    var copy1 = geom.copy()
    copy1.require[Quantity.FACE_AREAS]()
    assert_false(geom.is_computed[Quantity.FACE_AREAS]())
    copy1.require[Quantity.EDGE_LENGTHS]()
    var lengths = EdgeLengthGeometry(
        geom.mesh().copy(), copy1.edge_lengths().copy()
    )
    var copy2 = lengths.copy()
    copy2.require[Quantity.FACE_AREAS]()
    for f in geom.mesh().faces():
        var a = copy1.face_areas()[f]
        assert_true(abs(copy2.face_areas()[f] - a) <= 1e-12 * max(1.0, a))


def test_refresh_after_mutation() raises:
    """RefreshMutationTest (on bob_small): split every edge, positions at
    the midpoints; after the refresh the quantities are valid and the area
    is unchanged."""
    var geom = _bob()
    geom.require[Quantity.VERTEX_GAUSSIAN_CURVATURES]()
    geom.require[Quantity.FACE_AREAS]()
    var before = 0.0
    for f in geom.mesh().faces():
        before += geom.face_areas()[f]
    var n_v = geom.mesh().n_vertices()
    var edges = List[Edge]()
    for e in geom.mesh().edges():
        edges.append(e)
    for e in edges:
        var h = geom.mesh().halfedge(e)
        var a = geom.vertex_positions()[geom.mesh().tail_vertex(h)]
        var b = geom.vertex_positions()[geom.mesh().tip_vertex(h)]
        var he = geom.mesh_mut().split_edge_triangular(e)
        geom.vertex_positions_mut()[geom.mesh().vertex(he)] = 0.5 * (a + b)
    geom.mesh().validate_connectivity()
    assert_true(geom.mesh().n_vertices() > n_v)
    geom.refresh()
    var after = 0.0
    for f in geom.mesh().faces():
        assert_true(geom.face_areas()[f] == geom.face_areas()[f])
        after += geom.face_areas()[f]
    for v in geom.mesh().vertices():
        assert_true(abs(geom.vertex_gaussian_curvatures()[v]) < 1e300)
    assert_true(abs(after - before) < 1e-4)


def test_indices() raises:
    """VertexIndices ... FaceIndices: dense, in range."""
    var geom = _bob()
    geom.require[Quantity.VERTEX_INDICES]()
    geom.require[Quantity.EDGE_INDICES]()
    geom.require[Quantity.FACE_INDICES]()
    geom.require[Quantity.HALFEDGE_INDICES]()
    geom.require[Quantity.CORNER_INDICES]()
    ref mesh = geom.mesh()
    for v in mesh.vertices():
        assert_true(0 <= geom.vertex_indices()[v] < mesh.n_vertices())
    for e in mesh.edges():
        assert_true(0 <= geom.edge_indices()[e] < mesh.n_edges())
    for f in mesh.faces():
        assert_true(0 <= geom.face_indices()[f] < mesh.n_faces())
    for h in mesh.halfedges():
        assert_true(0 <= geom.halfedge_indices()[h] < mesh.n_halfedges())
    for c in mesh.corners():
        assert_true(0 <= geom.corner_indices()[c] < mesh.n_corners())


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol


def test_overrides() raises:
    """EdgeLengthOverrides, FaceAreaOverrides, CornerAngleOverrides,
    *CotanWeightOverrides: an EdgeLengthGeometry built from a
    VertexPositionGeometry's lengths agrees to 1e-6, but not bit for bit
    everywhere (each computes its own way)."""
    var geom = _bob()
    geom.require[Quantity.EDGE_LENGTHS]()
    var lengths = EdgeLengthGeometry(
        geom.mesh().copy(), geom.edge_lengths().copy()
    )
    comptime Q = Quantity
    geom.require[Q.FACE_AREAS]()
    geom.require[Q.CORNER_ANGLES]()
    geom.require[Q.HALFEDGE_COTAN_WEIGHTS]()
    geom.require[Q.EDGE_COTAN_WEIGHTS]()
    lengths.require[Q.FACE_AREAS]()
    lengths.require[Q.CORNER_ANGLES]()
    lengths.require[Q.HALFEDGE_COTAN_WEIGHTS]()
    lengths.require[Q.EDGE_COTAN_WEIGHTS]()
    ref mesh = geom.mesh()
    var same_area = True
    var same_angle = True
    for e in mesh.edges():
        assert_true(geom.edge_lengths()[e] == lengths.edge_lengths()[e])
        assert_true(
            _near(
                geom.edge_cotan_weights()[e],
                lengths.edge_cotan_weights()[e],
                1e-6,
            )
        )
    for f in mesh.faces():
        var a = geom.face_areas()[f]
        assert_true(_near(a, lengths.face_areas()[f], 1e-6))
        same_area = same_area and a == lengths.face_areas()[f]
    for c in mesh.corners():
        var t = geom.corner_angles()[c]
        assert_true(_near(t, lengths.corner_angles()[c], 1e-6))
        same_angle = same_angle and t == lengths.corner_angles()[c]
    for h in mesh.halfedges():
        assert_true(
            _near(
                geom.halfedge_cotan_weights()[h],
                lengths.halfedge_cotan_weights()[h],
                1e-6,
            )
        )
    assert_false(same_area)
    assert_false(same_angle)


def test_immediates() raises:
    """The *Immediate_Length and *Immediate_Position tests: each immediate
    agrees with the cached quantity."""
    var geom = _bob()
    comptime Q = Quantity
    geom.require[Q.EDGE_LENGTHS]()
    geom.require[Q.FACE_NORMALS]()
    geom.require[Q.EDGE_DIHEDRAL_ANGLES]()
    geom.require[Q.VERTEX_MEAN_CURVATURES]()
    geom.require[Q.VERTEX_GAUSSIAN_CURVATURES]()
    geom.require[Q.VERTEX_MIN_PRINCIPAL_CURVATURES]()
    geom.require[Q.VERTEX_MAX_PRINCIPAL_CURVATURES]()
    geom.require[Q.VERTEX_DUAL_MEAN_CURVATURE_NORMALS]()
    geom.require[Q.EDGE_COTAN_WEIGHTS]()
    geom.require[Q.HALFEDGE_COTAN_WEIGHTS]()
    geom.require[Q.CORNER_ANGLES]()
    geom.require[Q.FACE_AREAS]()
    geom.require[Q.VERTEX_DUAL_AREAS]()
    var lengths = EdgeLengthGeometry(
        geom.mesh().copy(), geom.edge_lengths().copy()
    )
    lengths.require[Q.FACE_AREAS]()
    lengths.require[Q.VERTEX_DUAL_AREAS]()
    lengths.require[Q.CORNER_ANGLES]()
    lengths.require[Q.HALFEDGE_COTAN_WEIGHTS]()
    lengths.require[Q.EDGE_COTAN_WEIGHTS]()
    lengths.require[Q.VERTEX_GAUSSIAN_CURVATURES]()
    ref mesh = geom.mesh()
    comptime tol = 1e-6
    for e in mesh.edges():
        assert_true(_near(geom.edge_length(e), geom.edge_lengths()[e], tol))
        assert_true(
            _near(geom.edge_cotan_weight(e), geom.edge_cotan_weights()[e], tol)
        )
        assert_true(
            _near(
                geom.edge_dihedral_angle(e), geom.edge_dihedral_angles()[e], tol
            )
        )
        assert_true(
            _near(
                lengths.edge_cotan_weight(e),
                lengths.edge_cotan_weights()[e],
                tol,
            )
        )
    for f in mesh.faces():
        assert_true(_near(geom.face_area(f), geom.face_areas()[f], tol))
        assert_true(_near(lengths.face_area(f), lengths.face_areas()[f], tol))
        assert_true((geom.face_normal(f) - geom.face_normals()[f]).norm() < tol)
        assert_true(lengths.face_circumradius(f) > 0)
    for c in mesh.corners():
        assert_true(_near(geom.corner_angle(c), geom.corner_angles()[c], tol))
        assert_true(
            _near(lengths.corner_angle(c), lengths.corner_angles()[c], tol)
        )
    for h in mesh.halfedges():
        assert_true(
            _near(
                geom.halfedge_cotan_weight(h),
                geom.halfedge_cotan_weights()[h],
                tol,
            )
        )
        assert_true(
            _near(
                lengths.halfedge_cotan_weight(h),
                lengths.halfedge_cotan_weights()[h],
                tol,
            )
        )
        var d = (
            geom.vertex_positions()[mesh.tip_vertex(h)]
            - geom.vertex_positions()[mesh.tail_vertex(h)]
        )
        assert_true(geom.halfedge_vector(h) == d)
    for v in mesh.vertices():
        assert_true(
            _near(geom.vertex_dual_area(v), geom.vertex_dual_areas()[v], tol)
        )
        assert_true(
            _near(
                lengths.vertex_dual_area(v), lengths.vertex_dual_areas()[v], tol
            )
        )
        assert_true(
            _near(
                geom.vertex_mean_curvature(v),
                geom.vertex_mean_curvatures()[v],
                tol,
            )
        )
        assert_true(
            _near(
                geom.vertex_gaussian_curvature(v),
                geom.vertex_gaussian_curvatures()[v],
                tol,
            )
        )
        assert_true(
            _near(
                lengths.vertex_gaussian_curvature(v),
                lengths.vertex_gaussian_curvatures()[v],
                tol,
            )
        )
        var k_max = geom.vertex_max_principal_curvatures()[v]
        var k_min = geom.vertex_min_principal_curvatures()[v]
        assert_true(
            _near(
                geom.vertex_max_principal_curvature(v),
                k_max,
                tol * max(1.0, abs(k_max)),
            )
        )
        assert_true(
            _near(
                geom.vertex_min_principal_curvature(v),
                k_min,
                tol * max(1.0, abs(k_min)),
            )
        )
        assert_true(
            (
                geom.vertex_dual_mean_curvature_normal(v)
                - geom.vertex_dual_mean_curvature_normals()[v]
            ).norm()
            < tol
        )


def test_gauss_bonnet() raises:
    """VertexGaussianCurvaturesSum and FaceGaussianCurvaturesSum: on closed
    meshes, the curvatures sum to 2 pi times the Euler characteristic."""
    for path in [BOB, SPOT]:
        var geom = read_manifold_surface_mesh(path)
        geom.require[Quantity.VERTEX_GAUSSIAN_CURVATURES]()
        geom.require[Quantity.FACE_GAUSSIAN_CURVATURES]()
        var k_v = 0.0
        for v in geom.mesh().vertices():
            k_v += geom.vertex_gaussian_curvatures()[v]
        var k_f = 0.0
        for f in geom.mesh().faces():
            k_f += geom.face_gaussian_curvatures()[f]
        var want = 2.0 * PI * Float64(geom.mesh().euler_characteristic())
        assert_true(_near(k_v, want, 1e-6), String(path, ": ", k_v))
        assert_true(_near(k_f, want, 1e-2), String(path, ": ", k_f))


def test_surface_area_equivalence() raises:
    """SurfaceAreaEquivalence (the parts without operators): the face areas
    and the vertex dual areas sum to the same area."""
    for path in [BOB, SPOT]:
        var geom = read_manifold_surface_mesh(path)
        geom.require[Quantity.FACE_AREAS]()
        geom.require[Quantity.VERTEX_DUAL_AREAS]()
        var a_f = 0.0
        for f in geom.mesh().faces():
            a_f += geom.face_areas()[f]
        var a_v = 0.0
        for v in geom.mesh().vertices():
            a_v += geom.vertex_dual_areas()[v]
        assert_true(_near(a_f, a_v, 1e-6))


def _orthonormal(n: Vector3, b: TangentBasis) raises:
    comptime tol = 1e-6
    assert_true(_near(n.norm(), 1.0, tol))
    assert_true(_near(b.basis_x.norm(), 1.0, tol))
    assert_true(_near(b.basis_y.norm(), 1.0, tol))
    assert_true(_near(n.dot(b.basis_x), 0.0, tol))
    assert_true(_near(n.dot(b.basis_y), 0.0, tol))
    assert_true(_near(b.basis_x.dot(b.basis_y), 0.0, tol))
    assert_true((n - b.basis_x.cross(b.basis_y)).norm() < tol)


def test_tangent_bases_orthonormal() raises:
    """FaceTangentOrthonormal and VertexTangentOrthonormal."""
    for path in [BOB, SPOT]:
        var geom = read_manifold_surface_mesh(path)
        geom.require[Quantity.FACE_NORMALS]()
        geom.require[Quantity.FACE_TANGENT_BASIS]()
        geom.require[Quantity.VERTEX_NORMALS]()
        geom.require[Quantity.VERTEX_TANGENT_BASIS]()
        for f in geom.mesh().faces():
            _orthonormal(geom.face_normals()[f], geom.face_tangent_basis()[f])
        for v in geom.mesh().vertices():
            _orthonormal(
                geom.vertex_normals()[v], geom.vertex_tangent_basis()[v]
            )


def test_convex_dihedral_angles() raises:
    """ConvexDiheralAngles: a tetrahedron's dihedral angles are positive."""
    var geom = make_manifold_surface_mesh_and_geometry(
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
        [
            Vector3(0, 0, 0),
            Vector3(1, 0, 0),
            Vector3(0, 1, 0),
            Vector3(0, 0, 1),
        ],
    )
    geom.require[Quantity.EDGE_DIHEDRAL_ANGLES]()
    for e in geom.mesh().edges():
        assert_true(geom.edge_dihedral_angles()[e] > 0)


def _flat_grid(n: Int) raises -> VertexPositionGeometry:
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(n):
            ps.append(Vector3(Float64(i) + 0.1 * Float64(j % 3), Float64(j), 0))
    for i in range(n - 1):
        for j in range(n - 1):
            var a = i * n + j
            faces.append([a, a + n, a + n + 1])
            faces.append([a, a + n + 1, a + 1])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def test_principal_directions_flat() raises:
    """VertexPrincipalCurvatureDirectionsUmbilic, the flat half: zero on a
    plane (with boundary)."""
    var geom = _flat_grid(6)
    geom.require[Quantity.VERTEX_PRINCIPAL_CURVATURE_DIRECTIONS]()
    for v in geom.mesh().vertices():
        assert_true(
            geom.vertex_principal_curvature_directions()[v].norm() < 1e-5
        )


def test_undefined_vectors_on_the_boundary() raises:
    """HalfedgeVectorsInFace and TransportVectorsAcrossHalfedge: undefined
    (NaN) exactly on exterior halfedges and boundary edges."""
    var geom = _flat_grid(5)
    geom.require[Quantity.HALFEDGE_VECTORS_IN_FACE]()
    geom.require[Quantity.TRANSPORT_VECTORS_ACROSS_HALFEDGE]()
    geom.require[Quantity.EDGE_DIHEDRAL_ANGLES]()
    ref mesh = geom.mesh()
    for h in mesh.halfedges():
        assert_equal(
            geom.halfedge_vectors_in_face()[h].is_finite(), mesh.is_interior(h)
        )
        assert_equal(
            geom.transport_vectors_across_halfedge()[h].is_finite(),
            not mesh.is_boundary(mesh.edge(h)),
        )
    for e in mesh.edges():
        assert_true(geom.edge_dihedral_angles()[e] == 0.0)


# ===----------------------------------------------------------------------=== #
# The cache
# ===----------------------------------------------------------------------=== #


def test_require_computes_dependencies() raises:
    """A quantity's dependencies are computed with it (and purged when not
    required themselves)."""
    var geom = _bob()
    comptime Q = Quantity
    geom.require[Q.VERTEX_TANGENT_BASIS]()
    for q in [
        Q.VERTEX_NORMALS,
        Q.FACE_NORMALS,
        Q.CORNER_ANGLES,
        Q.HALFEDGE_VECTORS_IN_VERTEX,
        Q.CORNER_SCALED_ANGLES,
        Q.VERTEX_ANGLE_SUMS,
        Q.EDGE_LENGTHS,
    ]:
        assert_true(geom._cache().has(q), Quantity.name(q))
    assert_false(geom.is_computed[Q.FACE_AREAS]())
    assert_true(geom.is_required[Q.VERTEX_TANGENT_BASIS]())
    assert_false(geom.is_required[Q.VERTEX_NORMALS]())
    geom.purge()
    assert_true(geom.is_computed[Q.VERTEX_TANGENT_BASIS]())
    assert_false(geom.is_computed[Q.VERTEX_NORMALS]())


def test_unrequire_counts() raises:
    """Requires are counted; unrequiring more often than requiring raises."""
    var geom = _bob()
    geom.require[Quantity.FACE_AREAS]()
    geom.require[Quantity.FACE_AREAS]()
    geom.unrequire[Quantity.FACE_AREAS]()
    assert_true(geom.is_required[Quantity.FACE_AREAS]())
    geom.unrequire[Quantity.FACE_AREAS]()
    assert_false(geom.is_required[Quantity.FACE_AREAS]())
    with assert_raises(contains="unrequired more often"):
        geom.unrequire[Quantity.FACE_AREAS]()


def test_changing_positions() raises:
    """Writing positions marks the cache stale; require recomputes."""
    var geom = _bob()
    geom.require[Quantity.FACE_AREAS]()
    var f = geom.mesh().face(0)
    var a = geom.face_areas()[f]
    assert_true(geom.is_fresh())
    for v in geom.mesh().adjacent_vertices(f):
        geom.vertex_positions_mut()[v] *= 2.0
    assert_false(geom.is_fresh())
    geom.require[Quantity.VERTEX_DUAL_AREAS]()
    assert_true(geom.is_fresh())
    assert_true(_near(geom.face_areas()[f], 4.0 * a, 1e-12))


def test_edge_length_geometry_follows_its_mesh() raises:
    """An EdgeLengthGeometry's lengths grow with its mesh (zero for new
    edges until set) and are renumbered by compress()."""
    var geom = _bob()
    geom.require[Quantity.EDGE_LENGTHS]()
    var lengths = EdgeLengthGeometry(
        geom.mesh().copy(), geom.edge_lengths().copy()
    )
    lengths.require[Quantity.FACE_AREAS]()
    var total = 0.0
    for f in lengths.mesh().faces():
        total += lengths.face_areas()[f]
    # split an edge: the halves get half its length, the edges to the
    # opposite vertices the triangles' median lengths
    ref m0 = lengths.mesh()
    var e = m0.edge(10)
    var h = m0.halfedge(e)
    var l = lengths.edge_lengths()[e]
    var ends = [m0.tail_vertex(h), m0.tip_vertex(h)]
    var opposite = List[Vertex]()
    var medians = List[Float64]()
    for side in [h, m0.twin(h)]:
        var a = lengths.edge_lengths()[m0.edge(m0.next(side))]
        var b = lengths.edge_lengths()[m0.edge(m0.next(m0.next(side)))]
        opposite.append(m0.vertex(m0.next(m0.next(side))))
        medians.append(sqrt((2 * a * a + 2 * b * b - l * l) / 4))
    var v = lengths.mesh().vertex(lengths.mesh_mut().split_edge_triangular(e))
    var spokes = List[Edge]()
    for out_h in lengths.mesh().outgoing_halfedges(v):
        spokes.append(lengths.mesh().edge(out_h))
    assert_equal(len(spokes), 4)
    var zeros = 0
    for se in spokes:
        if lengths.edge_lengths_mut()[se] == 0.0:
            zeros += 1
    assert_equal(zeros, 3)  # the split keeps `e` as one half
    for se in spokes:
        var w = lengths.mesh().other_vertex(se, v)
        if w == ends[0] or w == ends[1]:
            lengths.edge_lengths_mut()[se] = l / 2
        elif w == opposite[0]:
            lengths.edge_lengths_mut()[se] = medians[0]
        else:
            assert_true(w == opposite[1])
            lengths.edge_lengths_mut()[se] = medians[1]
    lengths.mesh_mut().compress()
    lengths.require[Quantity.FACE_AREAS]()
    var after = 0.0
    for f in lengths.mesh().faces():
        after += lengths.face_areas()[f]
    assert_true(_near(after, total, 1e-9), String(after, " ", total))


def test_construction_errors() raises:
    """A container from another mesh is rejected."""
    var a = _bob()
    var other = ManifoldSurfaceMesh([[0, 1, 2]])
    with assert_raises(contains="not the mesh"):
        _ = VertexPositionGeometry(
            a.mesh().copy(), VertexData[Vector3](other, Vector3.zero())
        )
    with assert_raises(contains="not the mesh"):
        _ = EdgeLengthGeometry(a.mesh().copy(), EdgeData[Float64](other, 1.0))


def test_into_mesh() raises:
    """A geometry gives its mesh back."""
    var geom = _bob()
    var n = geom.mesh().n_faces()
    var mesh = geom^.into_mesh()
    assert_equal(mesh.n_faces(), n)


def _total_dual_area[G: IntrinsicGeometry](mut geom: G) raises -> Float64:
    geom.require[Quantity.VERTEX_DUAL_AREAS]()
    var s = 0.0
    for v in geom.mesh().vertices():
        s += geom.vertex_dual_areas()[v]
    geom.unrequire[Quantity.VERTEX_DUAL_AREAS]()
    return s


def test_generic_over_geometries() raises:
    """A function over IntrinsicGeometry runs on both realizations."""
    var geom = _bob()
    geom.require[Quantity.EDGE_LENGTHS]()
    var lengths = EdgeLengthGeometry(
        geom.mesh().copy(), geom.edge_lengths().copy()
    )
    assert_true(_near(_total_dual_area(geom), _total_dual_area(lengths), 1e-9))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
