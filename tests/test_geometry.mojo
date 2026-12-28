# The cached geometry (VertexPositionGeometry, EdgeLengthGeometry) against
# geometry-central: tests/data/geometry/reference.txt is written by
# tests/data/geometry/reference.cpp (`pixi run -e ref ref-data`), which
# computes every quantity on a few meshes (one of them after splits, flips,
# and collapses). The values are compared in roundoffs (AGENTS.md,
# Testing). The other tests port geometry-central's
# test/src/halfedge_geometry_test.cpp (on bob_small and spot, as lego.ply
# and sphere_small.ply are not ours to copy) and cover the cache itself.

from std.collections import Dict, Optional
from std.math import cos, isnan, sin, sqrt
from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from molina import CSRMatrix, SparseCholesky, real_vector

from mogeometry import (
    BoundaryLoop,
    ComplexTriplets,
    Corner,
    Edge,
    EdgeData,
    EdgeLengthGeometry,
    Face,
    Halfedge,
    IntrinsicGeometry,
    ManifoldSurfaceMesh,
    PI,
    Quantity,
    RandomGenerator,
    TangentBasis,
    Vector2,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    complex_to_real,
    compute_corner_angles,
    compute_edge_cotan_weights,
    compute_edge_cotan_weights_from_positions,
    compute_edge_lengths_from_positions,
    compute_face_areas,
    compute_face_areas_from_positions,
    compute_halfedge_cotan_weights,
    compute_halfedge_cotan_weights_from_positions,
    compute_halfedge_vectors_in_face,
    compute_vertex_dual_areas,
    compute_vertex_lumped_mass_matrix,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
    real_to_complex,
)
from mogeometry.errors import GeometryError


comptime REFERENCE = "tests/data/geometry/reference.txt"
comptime BOB = "tests/meshes/bob_small.ply"
comptime SPOT = "tests/meshes/spot.ply"
comptime MOJODEC = "tests/data/mojodec/reference.txt"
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


@fieldwise_init
struct MatrixRecord(Copyable, Movable):
    """An operator: its shape and its stored entries in the sampled rows,
    row by row. A real operator's sampled rows are those divisible by
    `stride`; a complex one's (`block == 2`, read from a `c` record and
    expanded to real form) are `2i` and `2i + 1` for `i` divisible by
    `stride`."""

    var name: String
    var stride: Int
    var block: Int
    var nrows: Int
    var ncols: Int
    var rows: List[Int]
    var cols: List[Int]
    var values: List[Float64]


struct Case(Copyable, Movable):
    var name: String
    var faces: List[List[Int]]
    var positions: List[Vector3]
    var ops: List[Op]
    var records: List[Record]
    var matrices: List[MatrixRecord]

    def __init__(out self, name: String):
        self.name = name
        self.faces = List[List[Int]]()
        self.positions = List[Vector3]()
        self.ops = List[Op]()
        self.records = List[Record]()
        self.matrices = List[MatrixRecord]()


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


def _complex_record(x: List[StringSpan[_]]) raises -> MatrixRecord:
    """Reads a `c` record (a complex operator's entries, `r c re im`, row
    by row) as its real form's: complex row `i` becomes rows `2i` (`re` at `2j`,
    `-im` at `2j + 1`) and `2i + 1` (`im`, `re`)."""
    var n = atol(x[5])
    var rows = List[Int]()
    var cols = List[Int]()
    var values = List[Float64]()
    var k = 0
    while k < n:
        var r = atol(x[6 + 4 * k])
        var end = k
        while end < n and atol(x[6 + 4 * end]) == r:
            end += 1
        for half in range(2):
            for q in range(k, end):
                var col = atol(x[7 + 4 * q])
                var re = _bits(x[8 + 4 * q])
                var im = _bits(x[9 + 4 * q])
                rows.append(2 * r + half)
                cols.append(2 * col)
                values.append(re if half == 0 else im)
                rows.append(2 * r + half)
                cols.append(2 * col + 1)
                values.append(-im if half == 0 else re)
        k = end
    return MatrixRecord(
        String(x[1]),
        atol(x[2]),
        2,
        2 * atol(x[3]),
        2 * atol(x[4]),
        rows^,
        cols^,
        values^,
    )


def _cases() raises -> List[Case]:
    var out = List[Case]()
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
        var c = Case(String(w[1]))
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
                case "split":
                    c.ops.append(
                        Op(
                            "split",
                            atol(x[1]),
                            Vector3(_bits(x[2]), _bits(x[3]), _bits(x[4])),
                        )
                    )
                case "flip" | "collapse":
                    c.ops.append(Op(String(x[0]), atol(x[1]), Vector3.zero()))
                case "q":
                    var values = List[Float64]()
                    for k in range(atol(x[3])):
                        values.append(_bits(x[4 + k]))
                    c.records.append(Record(String(x[1]), atol(x[2]), values^))
                case "m":
                    var rows = List[Int]()
                    var cols = List[Int]()
                    var values = List[Float64]()
                    for k in range(atol(x[5])):
                        rows.append(atol(x[6 + 3 * k]))
                        cols.append(atol(x[7 + 3 * k]))
                        values.append(_bits(x[8 + 3 * k]))
                    c.matrices.append(
                        MatrixRecord(
                            String(x[1]),
                            atol(x[2]),
                            1,
                            atol(x[3]),
                            atol(x[4]),
                            rows^,
                            cols^,
                            values^,
                        )
                    )
                case "c":
                    c.matrices.append(_complex_record(x))
                case _:
                    raise Error(t"unexpected line: {x[0]}")
        out.append(c^)
    return out^


def _geometry(c: Case) raises -> VertexPositionGeometry:
    return make_manifold_surface_mesh_and_geometry(c.faces, c.positions)


def _replay(mut geom: VertexPositionGeometry, ops: List[Op]) raises:
    for op in ops:
        var e = geom.mesh().edge(op.edge)
        match op.kind:
            case "split":
                var h = geom.mesh_mut().split_edge_triangular(e)
                var v = geom.mesh().vertex(h)
                geom.vertex_positions_mut()[v] = op.position
            case "flip":
                assert_true(geom.mesh_mut().flip(e), String(t"flip {op.edge}"))
            case _:
                var v = geom.mesh_mut().collapse_edge_triangular(e)
                assert_true(v != Vertex(), String(t"collapse {op.edge}"))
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


def _intrinsic(
    mut g: Some[IntrinsicGeometry], name: String, s: Sample
) raises -> List[Float64]:
    """Requires the named intrinsic (or base) quantity and returns it on the
    sampled elements."""
    comptime Q = Quantity
    var o = List[Float64]()
    match name:
        case "vertex_indices":
            g.require[Q.VERTEX_INDICES]()
            for x in s.v:
                _put(o, g.vertex_indices()[x])
        case "interior_vertex_indices":
            g.require[Q.INTERIOR_VERTEX_INDICES]()
            for x in s.v:
                _put(o, g.interior_vertex_indices()[x])
        case "edge_indices":
            g.require[Q.EDGE_INDICES]()
            for x in s.e:
                _put(o, g.edge_indices()[x])
        case "halfedge_indices":
            g.require[Q.HALFEDGE_INDICES]()
            for x in s.h:
                _put(o, g.halfedge_indices()[x])
        case "corner_indices":
            g.require[Q.CORNER_INDICES]()
            for x in s.c:
                _put(o, g.corner_indices()[x])
        case "face_indices":
            g.require[Q.FACE_INDICES]()
            for x in s.f:
                _put(o, g.face_indices()[x])
        case "boundary_loop_indices":
            g.require[Q.BOUNDARY_LOOP_INDICES]()
            for x in s.b:
                _put(o, g.boundary_loop_indices()[x])
        case "edge_lengths":
            g.require[Q.EDGE_LENGTHS]()
            for x in s.e:
                _put(o, g.edge_lengths()[x])
        case "face_areas":
            g.require[Q.FACE_AREAS]()
            for x in s.f:
                _put(o, g.face_areas()[x])
        case "vertex_dual_areas":
            g.require[Q.VERTEX_DUAL_AREAS]()
            for x in s.v:
                _put(o, g.vertex_dual_areas()[x])
        case "corner_angles":
            g.require[Q.CORNER_ANGLES]()
            for x in s.c:
                _put(o, g.corner_angles()[x])
        case "vertex_angle_sums":
            g.require[Q.VERTEX_ANGLE_SUMS]()
            for x in s.v:
                _put(o, g.vertex_angle_sums()[x])
        case "corner_scaled_angles":
            g.require[Q.CORNER_SCALED_ANGLES]()
            for x in s.c:
                _put(o, g.corner_scaled_angles()[x])
        case "vertex_gaussian_curvatures":
            g.require[Q.VERTEX_GAUSSIAN_CURVATURES]()
            for x in s.v:
                _put(o, g.vertex_gaussian_curvatures()[x])
        case "face_gaussian_curvatures":
            g.require[Q.FACE_GAUSSIAN_CURVATURES]()
            for x in s.f:
                _put(o, g.face_gaussian_curvatures()[x])
        case "halfedge_cotan_weights":
            g.require[Q.HALFEDGE_COTAN_WEIGHTS]()
            for x in s.h:
                _put(o, g.halfedge_cotan_weights()[x])
        case "edge_cotan_weights":
            g.require[Q.EDGE_COTAN_WEIGHTS]()
            for x in s.e:
                _put(o, g.edge_cotan_weights()[x])
        case "shape_length_scale":
            g.require[Q.SHAPE_LENGTH_SCALE]()
            _put(o, g.shape_length_scale())
        case "mesh_length_scale":
            g.require[Q.MESH_LENGTH_SCALE]()
            _put(o, g.mesh_length_scale())
        case "halfedge_vectors_in_face":
            g.require[Q.HALFEDGE_VECTORS_IN_FACE]()
            for x in s.h:
                _put(o, g.halfedge_vectors_in_face()[x])
        case "transport_vectors_across_halfedge":
            g.require[Q.TRANSPORT_VECTORS_ACROSS_HALFEDGE]()
            for x in s.h:
                _put(o, g.transport_vectors_across_halfedge()[x])
        case "halfedge_vectors_in_vertex":
            g.require[Q.HALFEDGE_VECTORS_IN_VERTEX]()
            for x in s.h:
                _put(o, g.halfedge_vectors_in_vertex()[x])
        case "transport_vectors_along_halfedge":
            g.require[Q.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
            for x in s.h:
                _put(o, g.transport_vectors_along_halfedge()[x])
        case _:
            raise Error(t"not an intrinsic quantity: {name}")
    return o^


def _embedded(
    mut g: VertexPositionGeometry, name: String, s: Sample
) raises -> List[Float64]:
    """Requires any named quantity of a VertexPositionGeometry and returns
    it on the sampled elements."""
    comptime Q = Quantity
    var o = List[Float64]()
    match name:
        case "edge_dihedral_angles":
            g.require[Q.EDGE_DIHEDRAL_ANGLES]()
            for x in s.e:
                _put(o, g.edge_dihedral_angles()[x])
        case "vertex_mean_curvatures":
            g.require[Q.VERTEX_MEAN_CURVATURES]()
            for x in s.v:
                _put(o, g.vertex_mean_curvatures()[x])
        case "vertex_min_principal_curvatures":
            g.require[Q.VERTEX_MIN_PRINCIPAL_CURVATURES]()
            for x in s.v:
                _put(o, g.vertex_min_principal_curvatures()[x])
        case "vertex_max_principal_curvatures":
            g.require[Q.VERTEX_MAX_PRINCIPAL_CURVATURES]()
            for x in s.v:
                _put(o, g.vertex_max_principal_curvatures()[x])
        case "vertex_principal_curvature_directions":
            g.require[Q.VERTEX_PRINCIPAL_CURVATURE_DIRECTIONS]()
            for x in s.v:
                _put(o, g.vertex_principal_curvature_directions()[x])
        case "face_principal_curvature_directions":
            g.require[Q.FACE_PRINCIPAL_CURVATURE_DIRECTIONS]()
            for x in s.f:
                _put(o, g.face_principal_curvature_directions()[x])
        case "vertex_positions":
            g.require[Q.VERTEX_POSITIONS]()
            for x in s.v:
                _put(o, g.vertex_positions()[x])
        case "face_centroids":
            g.require[Q.FACE_CENTROIDS]()
            for x in s.f:
                _put(o, g.face_centroids()[x])
        case "face_normals":
            g.require[Q.FACE_NORMALS]()
            for x in s.f:
                _put(o, g.face_normals()[x])
        case "vertex_normals":
            g.require[Q.VERTEX_NORMALS]()
            for x in s.v:
                _put(o, g.vertex_normals()[x])
        case "face_tangent_basis":
            g.require[Q.FACE_TANGENT_BASIS]()
            for x in s.f:
                _put(o, g.face_tangent_basis()[x])
        case "vertex_tangent_basis":
            g.require[Q.VERTEX_TANGENT_BASIS]()
            for x in s.v:
                _put(o, g.vertex_tangent_basis()[x])
        case "vertex_dual_mean_curvature_normals":
            g.require[Q.VERTEX_DUAL_MEAN_CURVATURE_NORMALS]()
            for x in s.v:
                _put(o, g.vertex_dual_mean_curvature_normals()[x])
        case "virtual_refinement_area_weights":
            g.require[Q.VIRTUAL_REFINEMENT_AREA_WEIGHTS]()
            for x in s.h:
                _put(o, g.virtual_refinement_area_weights()[x])
        case "virtual_refinement_area_points":
            g.require[Q.VIRTUAL_REFINEMENT_AREA_POINTS]()
            for x in s.f:
                _put(o, g.virtual_refinement_area_points()[x])
        case _:
            return _intrinsic(g, name, s)
    return o^


def _operator(mut g: Some[IntrinsicGeometry], name: String) raises -> CSRMatrix:
    """Requires the named operator and returns a copy."""
    comptime Q = Quantity
    if name == "cotan_laplacian":
        g.require[Q.COTAN_LAPLACIAN]()
        return g.cotan_laplacian().copy()
    if name == "vertex_lumped_mass_matrix":
        g.require[Q.VERTEX_LUMPED_MASS_MATRIX]()
        return g.vertex_lumped_mass_matrix().copy()
    if name == "vertex_galerkin_mass_matrix":
        g.require[Q.VERTEX_GALERKIN_MASS_MATRIX]()
        return g.vertex_galerkin_mass_matrix().copy()
    if name == "face_galerkin_mass_matrix":
        g.require[Q.FACE_GALERKIN_MASS_MATRIX]()
        return g.face_galerkin_mass_matrix().copy()
    if name == "vertex_connection_laplacian":
        g.require[Q.VERTEX_CONNECTION_LAPLACIAN]()
        return g.vertex_connection_laplacian().copy()
    if name == "face_connection_laplacian":
        g.require[Q.FACE_CONNECTION_LAPLACIAN]()
        return g.face_connection_laplacian().copy()
    if name == "crouzeix_raviart_laplacian":
        g.require[Q.CROUZEIX_RAVIART_LAPLACIAN]()
        return g.crouzeix_raviart_laplacian().copy()
    if name == "crouzeix_raviart_mass_matrix":
        g.require[Q.CROUZEIX_RAVIART_MASS_MATRIX]()
        return g.crouzeix_raviart_mass_matrix().copy()
    if name == "crouzeix_raviart_connection_laplacian":
        g.require[Q.CROUZEIX_RAVIART_CONNECTION_LAPLACIAN]()
        return g.crouzeix_raviart_connection_laplacian().copy()
    if name.startswith("hodge") or name == "d0" or name == "d1":
        g.require[Q.DEC_OPERATORS]()
        ref d = g.dec_operators()
        if name == "hodge0":
            return d.hodge0.copy()
        if name == "hodge0_inverse":
            return d.hodge0_inverse.copy()
        if name == "hodge1":
            return d.hodge1.copy()
        if name == "hodge1_inverse":
            return d.hodge1_inverse.copy()
        if name == "hodge2":
            return d.hodge2.copy()
        if name == "hodge2_inverse":
            return d.hodge2_inverse.copy()
        if name == "d0":
            return d.d0.copy()
        if name == "d1":
            return d.d1.copy()
    raise Error(t"not an operator: {name}")


def _embedded_operator(
    mut g: VertexPositionGeometry, name: String
) raises -> CSRMatrix:
    """Requires the named operator of a VertexPositionGeometry (the polygon
    operators, or any intrinsic one) and returns a copy."""
    comptime Q = Quantity
    if name == "simple_polygon_laplacian":
        g.require[Q.SIMPLE_POLYGON_LAPLACIAN]()
        return g.simple_polygon_laplacian().copy()
    if name == "simple_polygon_vertex_galerkin_mass_matrix":
        g.require[Q.SIMPLE_POLYGON_VERTEX_GALERKIN_MASS_MATRIX]()
        return g.simple_polygon_vertex_galerkin_mass_matrix().copy()
    if name == "simple_polygon_vertex_lumped_mass_matrix":
        g.require[Q.SIMPLE_POLYGON_VERTEX_LUMPED_MASS_MATRIX]()
        return g.simple_polygon_vertex_lumped_mass_matrix().copy()
    if name == "simple_polygon_prolongation_matrix":
        g.require[Q.SIMPLE_POLYGON_PROLONGATION_MATRIX]()
        return g.simple_polygon_prolongation_matrix().copy()
    if name == "simple_polygon_gradient_matrix":
        g.require[Q.SIMPLE_POLYGON_GRADIENT_MATRIX]()
        return g.simple_polygon_gradient_matrix().copy()
    if name == "simple_polygon_divergence_matrix":
        g.require[Q.SIMPLE_POLYGON_DIVERGENCE_MATRIX]()
        return g.simple_polygon_divergence_matrix().copy()
    if name == "simple_polygon_vertex_connection_laplacian":
        g.require[Q.SIMPLE_POLYGON_VERTEX_CONNECTION_LAPLACIAN]()
        return g.simple_polygon_vertex_connection_laplacian().copy()
    return _operator(g, name)


def _compare_matrix(
    mut worst: Worst, case_name: String, rec: MatrixRecord, a: CSRMatrix
) raises:
    """Checks that a matrix has the same shape, the same stored entries in
    the sampled rows, and values within the quantity's tolerance."""
    var what = String(case_name, " ", rec.name)
    assert_equal(a.nrows, rec.nrows, what)
    assert_equal(a.ncols, rec.ncols, what)
    var got = List[Float64]()
    var k = 0
    for r in range(a.nrows):
        if (r // rec.block) % rec.stride != 0:
            continue
        for p in range(a.indptr[r], a.indptr[r + 1]):
            assert_true(k < len(rec.rows), what)
            assert_equal(rec.rows[k], r, what)
            assert_equal(rec.cols[k], a.indices[p], what)
            got.append(a.data[p])
            k += 1
    assert_equal(k, len(rec.rows), what)
    var want = rec.values.copy()
    if rec.name.endswith("_inverse"):
        # An inverse star is one over the star's entry in both codes, and
        # a cotan weight that is zero in exact arithmetic (a right angle)
        # leaves a ~1e-17 residue of either sign, so the inverses
        # themselves can differ without bound: compare their reciprocals.
        for i in range(len(got)):
            got[i] = 1.0 / got[i]
            want[i] = 1.0 / want[i]
    _compare(worst, case_name, Record(rec.name, rec.stride, want^), got)


def test_complex_record() raises:
    """A `c` record expands to the real form's 2x2 blocks."""
    var line = String("c vpg.x 1 2 2 2 0 1 ")
    line += String(Int(bitcast[.int64](Float64(3))), " ")
    line += String(Int(bitcast[.int64](Float64(4))), " 1 0 ")
    line += String(Int(bitcast[.int64](Float64(5))), " ")
    line += String(Int(bitcast[.int64](Float64(-6))))
    var rec = _complex_record(List(line.split(" ")))
    assert_equal(rec.nrows, 4)
    assert_equal(rec.block, 2)
    var want_rows: List[Int] = [0, 0, 1, 1, 2, 2, 3, 3]
    var want_cols: List[Int] = [2, 3, 2, 3, 0, 1, 0, 1]
    var want_vals: List[Float64] = [3, -4, 4, 3, 5, 6, -6, 5]
    for i in range(8):
        assert_equal(rec.rows[i], want_rows[i])
        assert_equal(rec.cols[i], want_cols[i])
        assert_equal(rec.values[i], want_vals[i])


# ===----------------------------------------------------------------------=== #
# Comparing
# ===----------------------------------------------------------------------=== #


def _roundoffs(got: Float64, want: Float64) -> Float64:
    """Returns the difference in roundoffs, `EPS * max(1, |want|)`; 0 when
    both are NaN, infinite when only one is."""
    if isnan(want) or isnan(got):
        return 0.0 if isnan(want) and isnan(got) else Float64.max
    return abs(got - want) / (EPS * max(1.0, abs(want)))


def _tolerance(name: String) -> Float64:
    """Returns how many roundoffs a quantity may differ by (the worst
    observed is printed). Most are a few operations from the positions:
    under 16. Two families cancel, so the port's fused multiply-adds (Mojo
    contracts `a * b - c * d`; the reference is built with
    -ffp-contract=off) move their last bits further:

    - The halfedge vectors in a face place the third corner at
      `sqrt(l_ca^2 - h^2)`, which cancels when the corner's angle is near
      90 degrees (the port computes `(l_ca - h)(l_ca + h)`, exactly 0 when
      `h == l_ca`, where geometry-central's own rounding decides); the
      transport across halfedges divides two of them, the face connection
      Laplacian is the transport (negated), and the face principal
      curvature directions square them. Observed: 560, 3,026, 1,300, and
      320.
    - The principal curvatures take `sqrt(H^2 - K)` of pointwise
      curvatures, after dividing by dual areas. Observed: 239.

    And the polygon operators rest on a least-squares solve per face (the
    virtual vertex weights), whose error is its conditioning times eps in
    either code, so the two differ by that, not by the port's roundoff.
    On triangles the exact weights are 1/3; where the two differ most on
    bob_small, geometry-central's is off by 4e-13, the port's by 2e-14
    (`test_virtual_vertex_of_a_triangle`). The weights (and the
    prolongation, which holds them) differ by up to 13,800 roundoffs on
    wavy_quads and 21,310 on the mutated mesh (whose collinear triangles
    are rank-deficient systems); the gradient, a sum of the fan's hat
    gradients that cancels, by 69,595 on wavy_quads. What is computed
    from the weights is closer: observed 1,734 (the virtual vertices),
    2,543 (the Laplacian), 1,276 (its connection Laplacian), 2,951 (the
    divergence), and 909 (the lumped mass matrix).
    """
    if (
        name == "halfedge_vectors_in_face"
        or name == "transport_vectors_across_halfedge"
        or name == "face_connection_laplacian"
        or name == "face_principal_curvature_directions"
    ):
        return 16384.0
    if (
        name == "vertex_min_principal_curvatures"
        or name == "vertex_max_principal_curvatures"
    ):
        return 4096.0
    if (
        name == "virtual_refinement_area_weights"
        or name == "simple_polygon_prolongation_matrix"
        or name == "simple_polygon_gradient_matrix"
    ):
        return 262144.0
    if name.startswith("simple_polygon") or name.startswith("virtual"):
        return 16384.0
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
    assert_equal(len(got), len(rec.values), String(t"{case_name} {rec.name}"))
    var w = 0.0
    var at = 0
    for i in range(len(got)):
        var r = _roundoffs(got[i], rec.values[i])
        if r > w:
            w = r
            at = i
    var bare = String(List(rec.name.split("."))[1])
    worst.note(rec.name, w, String(case_name, "[", at, "]"))
    if w > _tolerance(bare):
        raise Error(
            t"{case_name} {rec.name}[{at}]: {got[at]} vs geometry-central's"
            t" {rec.values[at]} ({w} roundoffs)"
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
            var parts = List(rec.name.split("."))
            var name = String(parts[1])
            if parts[0] == "vpg":
                _compare(worst, c.name, rec, _embedded(geom, name, s))
            else:
                if not elg:
                    geom.require[Quantity.EDGE_LENGTHS]()
                    elg = EdgeLengthGeometry(
                        geom.mesh().copy(),
                        geom.edge_lengths().copy(),
                    )
                guard case .some(ref intrinsic) = elg else:
                    raise Error("the edge length geometry was just built")
                _compare(worst, c.name, rec, _intrinsic(intrinsic, name, s))
            n += 1
        for rec in c.matrices:
            var parts = List(rec.name.split("."))
            var name = String(parts[1])
            if parts[0] == "vpg":
                _compare_matrix(
                    worst, c.name, rec, _embedded_operator(geom, name)
                )
            else:
                guard case .some(ref intrinsic) = elg else:
                    raise Error(t"{c.name}: no intrinsic records before {name}")
                _compare_matrix(worst, c.name, rec, _operator(intrinsic, name))
            n += 1
    assert_true(n > 370)
    print("    worst difference in roundoffs, per quantity:")
    for i in range(len(worst.names)):
        print("     ", worst.names[i], worst.worst[i], "at", worst.where_[i])


# ===----------------------------------------------------------------------=== #
# Against MojoDEC
# ===----------------------------------------------------------------------=== #


struct DecCase(Movable):
    """MojoDEC's operators on one mesh (tests/data/mojodec/)."""

    var name: String
    var edges: List[Int]
    """Sorted vertex pairs, flat."""
    var faces: List[Int]
    """Sorted vertex triples and parity, flat (4 per face)."""
    var stars: List[List[Float64]]
    var matrices: Dict[String, Dict[Int, Float64]]
    """`d0`, `d1`, `laplacian`: entry `(r, c)` at key `r * 2^32 + c`."""

    def __init__(out self, name: String):
        self.name = name
        self.edges = List[Int]()
        self.faces = List[Int]()
        self.stars = List[List[Float64]]()
        self.matrices = Dict[String, Dict[Int, Float64]]()


def _key(r: Int, c: Int) -> Int:
    return (r << 32) + c


def _dec_cases() raises -> List[DecCase]:
    var out = List[DecCase]()
    var text: String
    with open(MOJODEC, "r") as f:
        text = f.read()
    var lines = text.splitlines()
    var i = 0
    while i < len(lines):
        var c = DecCase(String(List(lines[i].split(" "))[1]))
        i += 1
        while lines[i] != "end":
            var x = List(lines[i].split(" "))
            i += 1
            match x[0]:
                case "edges":
                    for k in range(2 * atol(x[1])):
                        c.edges.append(atol(x[2 + k]))
                case "faces":
                    for k in range(4 * atol(x[1])):
                        c.faces.append(atol(x[2 + k]))
                case _ if x[0].startswith("star"):
                    var vals = List[Float64]()
                    for k in range(atol(x[1])):
                        vals.append(_bits(x[2 + k]))
                    c.stars.append(vals^)
                case _:
                    var m = Dict[Int, Float64]()
                    for k in range(atol(x[1])):
                        m[_key(atol(x[2 + 3 * k]), atol(x[3 + 3 * k]))] = _bits(
                            x[4 + 3 * k]
                        )
                    c.matrices[String(x[0])] = m^
        i += 1
        out.append(c^)
    return out^


def _entries(a: CSRMatrix) -> Dict[Int, Float64]:
    var m = Dict[Int, Float64]()
    for r in range(a.nrows):
        for p in range(a.indptr[r], a.indptr[r + 1]):
            m[_key(r, a.indices[p])] = a.data[p]
    return m^


def test_dec_operators_match_mojodec() raises:
    """The DEC operators against MojoDEC's (circumcentric)
    on the same meshes. After matching edges and faces by their vertices,
    with the signs that relate the two orientations: `d0` and `d1` agree
    exactly; `hodge1` is MojoDEC's `star1` (the circumcentric dual edge
    over the edge is half the sum of the cotangents) and `hodge2` its
    `star2`, within roundoffs of the two formulas; `hodge0` differs (the
    barycentric dual against the circumcentric one) but both sum to the
    area; and the cotan Laplacian is MojoDEC's `d0^T star1 d0`."""
    var meshes = _cases()
    var worst_star1 = 0.0
    var worst_star2 = 0.0
    var worst_lap = 0.0
    var n = 0
    for dc in _dec_cases():
        var c = Case("")
        for x in meshes:
            if x.name == dc.name:
                c = x.copy()
        var geom = _geometry(c)
        geom.require[Quantity.DEC_OPERATORS]()
        geom.require[Quantity.COTAN_LAPLACIAN]()
        geom.require[Quantity.VERTEX_INDICES]()
        geom.require[Quantity.EDGE_INDICES]()
        geom.require[Quantity.FACE_INDICES]()
        ref mesh = geom.mesh()
        for v in mesh.vertices():
            assert_equal(geom.vertex_indices()[v], v.index())
        ref d = geom.dec_operators()
        var d0 = _entries(d.d0)
        var d1 = _entries(d.d1)
        var lap = _entries(geom.cotan_laplacian())
        # edges: MojoDEC's k is (a, b), a < b, oriented a -> b
        var n_e = len(dc.edges) // 2
        assert_equal(n_e, mesh.n_edges())
        var edge_of = Dict[Int, Int]()  # MojoDEC edge -> our dense index
        var edge_sign = List[Float64]()
        for k in range(n_e):
            var a = dc.edges[2 * k]
            var b = dc.edges[2 * k + 1]
            var e = mesh.connecting_edge(Vertex(a), Vertex(b))
            var ie = geom.edge_indices()[e]
            var s = (
                1.0 if mesh.tail_vertex(mesh.halfedge(e)).index() == a else -1.0
            )
            edge_of[k] = ie
            edge_sign.append(s)
            for v in [a, b]:
                assert_equal(d0[_key(ie, v)], s * dc.matrices["d0"][_key(k, v)])
            var w = d.hodge1.data[d.hodge1.indptr[ie]]
            worst_star1 = max(worst_star1, _roundoffs(w, dc.stars[1][k]))
        # faces: by their vertices; both orient them as the input does
        # (MojoDEC's d1 applies the sorted simplices' parity)
        var face_of = Dict[Int, Int]()
        for f in mesh.faces():
            var vs = List[Int]()
            for v in mesh.adjacent_vertices(f):
                vs.append(v.index())
            sort(vs)
            face_of[_key(vs[0], (vs[1] << 16) + vs[2])] = geom.face_indices()[f]
        var n_f = len(dc.faces) // 4
        assert_equal(n_f, mesh.n_faces())
        for k in range(n_f):
            var key = _key(
                dc.faces[4 * k],
                (dc.faces[4 * k + 1] << 16) + dc.faces[4 * k + 2],
            )
            var i_f = face_of[key]
            for item in dc.matrices["d1"].items():
                if item.key >> 32 != k:
                    continue
                var ke = item.key & 0xFFFFFFFF
                var ie = edge_of[ke]
                assert_equal(d1[_key(i_f, ie)], edge_sign[ke] * item.value)
            var a2 = d.hodge2.data[d.hodge2.indptr[i_f]]
            worst_star2 = max(worst_star2, _roundoffs(a2, dc.stars[2][k]))
        assert_equal(len(d1), len(dc.matrices["d1"]))
        # the vertex stars: different duals, the same total area
        var bary = 0.0
        var circ = 0.0
        for x in d.hodge0.data:
            bary += x
        for x in dc.stars[0]:
            circ += x
        assert_true(_near(bary, circ, 1e-12 * bary), String(t"{bary} {circ}"))
        # the Laplacian, entry for entry
        assert_equal(len(lap), len(dc.matrices["laplacian"]))
        for item in dc.matrices["laplacian"].items():
            var r = _roundoffs(lap[item.key], item.value)
            worst_lap = max(worst_lap, r)
        n += 1
    assert_equal(n, 5)
    print(
        "    worst roundoffs against MojoDEC: star1",
        worst_star1,
        " star2",
        worst_star2,
        " laplacian",
        worst_lap,
    )
    assert_true(worst_star1 < 64)
    assert_true(worst_star2 < 64)
    assert_true(worst_lap < 64)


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
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        geom.require[Quantity.HALFEDGE_COTAN_WEIGHTS]()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        geom.require[Quantity.FACE_GAUSSIAN_CURVATURES]()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        geom.require[Quantity.FACE_TANGENT_BASIS]()
    var lengths = EdgeLengthGeometry(geom.mesh().copy())
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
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
        geom.mesh().copy(),
        copy1.edge_lengths().copy(),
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
        geom.mesh().copy(),
        geom.edge_lengths().copy(),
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
        geom.mesh().copy(),
        geom.edge_lengths().copy(),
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
        assert_true(_near(k_v, want, 1e-6), String(t"{path}: {k_v}"))
        assert_true(_near(k_f, want, 1e-2), String(t"{path}: {k_f}"))


def _entry_sum(a: CSRMatrix) -> Float64:
    var s = 0.0
    for x in a.data:
        s += x
    return s


def test_surface_area_equivalence() raises:
    """SurfaceAreaEquivalence (without the DEC operators): the face areas,
    the vertex dual areas, and the entries of the lumped, Galerkin, and
    face mass matrices all sum to the surface area."""
    for path in [BOB, SPOT]:
        var geom = read_manifold_surface_mesh(path)
        comptime Q = Quantity
        geom.require[Q.FACE_AREAS]()
        geom.require[Q.VERTEX_DUAL_AREAS]()
        geom.require[Q.VERTEX_LUMPED_MASS_MATRIX]()
        geom.require[Q.VERTEX_GALERKIN_MASS_MATRIX]()
        geom.require[Q.FACE_GALERKIN_MASS_MATRIX]()
        var a_f = 0.0
        for f in geom.mesh().faces():
            a_f += geom.face_areas()[f]
        var a_v = 0.0
        for v in geom.mesh().vertices():
            a_v += geom.vertex_dual_areas()[v]
        assert_true(_near(a_f, a_v, 1e-6))
        assert_true(
            _near(a_v, _entry_sum(geom.vertex_lumped_mass_matrix()), 1e-6)
        )
        assert_true(
            _near(a_v, _entry_sum(geom.vertex_galerkin_mass_matrix()), 1e-6)
        )
        assert_true(
            _near(a_f, _entry_sum(geom.face_galerkin_mass_matrix()), 1e-6)
        )
        geom.require[Q.DEC_OPERATORS]()
        assert_true(_near(a_v, _entry_sum(geom.hodge0()), 1e-6))
        assert_true(_near(a_f, _entry_sum(geom.hodge2_inverse()), 1e-6))
        geom.require[Q.CROUZEIX_RAVIART_MASS_MATRIX]()
        assert_true(
            _near(a_f, _entry_sum(geom.crouzeix_raviart_mass_matrix()), 1e-6)
        )


def test_operator_shapes() raises:
    """CotanLaplacian, VertexLumpedMassMatrix, VertexGalerkinMassMatrix,
    VertexConnectionLaplacian (on bob_small and spot, both geometries; the
    connection Laplacians in real form, four entries per complex one):
    the shapes, the number of stored entries, and Laplacians whose
    entries sum to zero."""
    for path in [BOB, SPOT]:
        var geom = read_manifold_surface_mesh(path)
        geom.require[Quantity.EDGE_LENGTHS]()
        var lengths = EdgeLengthGeometry(
            geom.mesh().copy(),
            geom.edge_lengths().copy(),
        )
        _check_operator_shapes(geom)
        _check_operator_shapes(lengths)


def _check_operator_shapes(mut g: Some[IntrinsicGeometry]) raises:
    comptime Q = Quantity
    g.require[Q.COTAN_LAPLACIAN]()
    g.require[Q.VERTEX_LUMPED_MASS_MATRIX]()
    g.require[Q.VERTEX_GALERKIN_MASS_MATRIX]()
    g.require[Q.FACE_GALERKIN_MASS_MATRIX]()
    var n_v = g.mesh().n_vertices()
    var n_e = g.mesh().n_edges()
    var n_f = g.mesh().n_faces()
    ref l = g.cotan_laplacian()
    assert_equal(l.nrows, n_v)
    assert_equal(l.ncols, n_v)
    assert_equal(l.nnz(), n_v + 2 * n_e)
    assert_true(_near(_entry_sum(l), 0.0, 1e-6))
    assert_equal(g.vertex_lumped_mass_matrix().nrows, n_v)
    assert_equal(g.vertex_lumped_mass_matrix().nnz(), n_v)
    assert_equal(g.vertex_galerkin_mass_matrix().ncols, n_v)
    assert_equal(g.vertex_galerkin_mass_matrix().nnz(), n_v + 2 * n_e)
    assert_equal(g.face_galerkin_mass_matrix().nrows, n_f)
    assert_equal(g.face_galerkin_mass_matrix().nnz(), n_f)
    g.require[Q.VERTEX_CONNECTION_LAPLACIAN]()
    g.require[Q.FACE_CONNECTION_LAPLACIAN]()
    g.require[Q.CROUZEIX_RAVIART_LAPLACIAN]()
    g.require[Q.CROUZEIX_RAVIART_MASS_MATRIX]()
    g.require[Q.CROUZEIX_RAVIART_CONNECTION_LAPLACIAN]()
    var n_interior_e = 0
    for e in g.mesh().edges():
        if not g.mesh().is_boundary(e):
            n_interior_e += 1
    ref lv = g.vertex_connection_laplacian()
    assert_equal(lv.nrows, 2 * n_v)
    assert_equal(lv.ncols, 2 * n_v)
    assert_equal(lv.nnz(), 4 * (n_v + 2 * n_e))
    ref lf = g.face_connection_laplacian()
    assert_equal(lf.nrows, 2 * n_f)
    assert_equal(lf.nnz(), 4 * (n_f + 2 * n_interior_e))
    # each pair of edges of a face is a stored entry, twice
    ref lcr = g.crouzeix_raviart_laplacian()
    assert_equal(lcr.nrows, n_e)
    assert_equal(lcr.nnz(), n_e + 6 * n_f)
    assert_true(_near(_entry_sum(lcr), 0.0, 1e-6))
    assert_equal(g.crouzeix_raviart_mass_matrix().nnz(), n_e)
    ref lcrc = g.crouzeix_raviart_connection_laplacian()
    assert_equal(lcrc.nrows, 2 * n_e)
    assert_equal(lcrc.nnz(), 4 * (n_e + 6 * n_f))


def test_heat_step_with_molina() raises:
    """The operators in a solve: one backward Euler step of heat flow,
    `(M + t L) u = M u0` from a unit spike, with molina's sparse Cholesky
    factor. The residual is at roundoff level and the total heat `1^T M u`
    is conserved (`L` is symmetric and kills constants)."""
    var geom = read_manifold_surface_mesh(SPOT)
    comptime Q = Quantity
    geom.require[Q.COTAN_LAPLACIAN]()
    geom.require[Q.VERTEX_LUMPED_MASS_MATRIX]()
    geom.require[Q.MESH_LENGTH_SCALE]()
    var h = geom.mesh_length_scale()
    ref l = geom.cotan_laplacian()
    ref m = geom.vertex_lumped_mass_matrix()
    var a = m + l * (h * h)
    var n = l.nrows
    var u0 = real_vector(n)
    # SAFETY: every vector here has `n` entries, one per vertex, and there is a
    # vertex.
    u0.unsafe_set(0, 1.0)
    var b = m @ u0
    var u = SparseCholesky(a).solve(b)
    var r = a @ u
    var worst = 0.0
    for i in range(n):
        worst = max(worst, abs(r.unsafe_get(i) - b.unsafe_get(i)))
    assert_true(worst < 1e-15, String(worst))
    var mu = m @ u
    var heat = 0.0
    for i in range(n):
        heat += mu.unsafe_get(i)
    assert_true(_near(heat, b.unsafe_get(0), 1e-12 * b.unsafe_get(0)))
    assert_true(u.unsafe_get(0) > 0 and u.unsafe_get(0) < 1)


def test_dec_operators() raises:
    """DECOperators, CotanLaplacianEquivalence, PurgeTestDEC (on bob_small
    and spot, both geometries): the shapes; `d0^T hodge1 d0` is the cotan
    Laplacian; `d1 d0 = 0`; each inverse star inverts its star; purging
    frees all eight."""
    for path in [BOB, SPOT]:
        var geom = read_manifold_surface_mesh(path)
        geom.require[Quantity.EDGE_LENGTHS]()
        var lengths = EdgeLengthGeometry(
            geom.mesh().copy(),
            geom.edge_lengths().copy(),
        )
        _check_dec_operators(geom)
        _check_dec_operators(lengths)


def _check_dec_operators(mut g: Some[IntrinsicGeometry]) raises:
    comptime Q = Quantity
    assert_false(g.is_computed[Q.DEC_OPERATORS]())
    g.require[Q.DEC_OPERATORS]()
    g.require[Q.COTAN_LAPLACIAN]()
    var n_v = g.mesh().n_vertices()
    var n_e = g.mesh().n_edges()
    var n_f = g.mesh().n_faces()
    ref d = g.dec_operators()
    for pair in [
        (d.hodge0.shape(), n_v, n_v),
        (d.hodge0_inverse.shape(), n_v, n_v),
        (d.hodge1.shape(), n_e, n_e),
        (d.hodge1_inverse.shape(), n_e, n_e),
        (d.hodge2.shape(), n_f, n_f),
        (d.hodge2_inverse.shape(), n_f, n_f),
        (d.d0.shape(), n_e, n_v),
        (d.d1.shape(), n_f, n_e),
    ]:
        assert_equal(pair[0][0], pair[1])
        assert_equal(pair[0][1], pair[2])
    var weak = d.d0.transpose() @ (d.hodge1 @ d.d0)
    var diff = g.cotan_laplacian() - weak
    var total = 0.0
    for x in diff.data:
        total += abs(x)
    assert_true(total < 1e-6)
    assert_equal((d.d1 @ d.d0).max_abs(), 0.0)
    for pair in [
        (d.hodge0.copy(), d.hodge0_inverse.copy()),
        (d.hodge1.copy(), d.hodge1_inverse.copy()),
        (d.hodge2.copy(), d.hodge2_inverse.copy()),
    ]:
        var one = pair[0] @ pair[1]
        for x in one.data:
            assert_true(_near(x, 1.0, 1e-14))
    # the accessors read the same matrices
    assert_true(g.d0().data == d.d0.data and g.d1().indices == d.d1.indices)
    assert_true(g.hodge1().data == d.hodge1.data)
    assert_true(g.hodge0_inverse().data == d.hodge0_inverse.data)
    assert_true(g.hodge2().data == d.hodge2.data)
    g.unrequire[Q.DEC_OPERATORS]()
    assert_true(g.is_computed[Q.DEC_OPERATORS]())
    g.purge()
    assert_false(g.is_computed[Q.DEC_OPERATORS]())


def test_operator_identities() raises:
    """The Galerkin mass matrix's row sums are the barycentric dual areas;
    half the cotan Laplacian of the positions is the dual mean curvature
    normal; the Laplacian is symmetric and kills constants."""
    var geom = read_manifold_surface_mesh(SPOT)
    comptime Q = Quantity
    geom.require[Q.COTAN_LAPLACIAN]()
    geom.require[Q.VERTEX_GALERKIN_MASS_MATRIX]()
    geom.require[Q.VERTEX_DUAL_AREAS]()
    geom.require[Q.VERTEX_INDICES]()
    geom.require[Q.VERTEX_DUAL_MEAN_CURVATURE_NORMALS]()
    ref mesh = geom.mesh()
    ref l = geom.cotan_laplacian()
    ref m = geom.vertex_galerkin_mass_matrix()
    assert_true(_near((l - l.transpose()).max_abs(), 0.0, 1e-12))
    for v in mesh.vertices():
        var i = geom.vertex_indices()[v]
        var row_m = 0.0
        var row_l = 0.0
        var lp = Vector3.zero()
        for p in range(l.indptr[i], l.indptr[i + 1]):
            row_l += l.data[p]
            lp += l.data[p] * geom.vertex_positions()[mesh.vertex(l.indices[p])]
        for p in range(m.indptr[i], m.indptr[i + 1]):
            row_m += m.data[p]
        var a = geom.vertex_dual_areas()[v]
        assert_true(_near(row_m, a, 1e-14 * max(1.0, a)))
        assert_true(_near(row_l, 0.0, 1e-9))
        var hn = geom.vertex_dual_mean_curvature_normals()[v]
        assert_true((0.5 * lp - hn).norm() < 1e-9)


def _coeff(a: CSRMatrix, r: Int, c: Int) -> Float64:
    for p in range(a.indptr[r], a.indptr[r + 1]):
        if a.indices[p] == c:
            return a.data[p]
    return 0.0


def _check_complex_form(a: CSRMatrix, what: String) raises:
    """Checks that `a` is the real form of a Hermitian matrix: every entry
    belongs to a stored 2x2 block `[[x, -y], [y, x]]`, and `a` is
    symmetric."""
    var scale = a.max_abs()
    assert_equal(a.nrows % 2, 0, what)
    for r in range(0, a.nrows, 2):
        for p in range(a.indptr[r], a.indptr[r + 1]):
            var c = a.indices[p]
            if c % 2 == 1:
                continue
            var x = a.data[p]
            var y = _coeff(a, r + 1, c)
            assert_equal(_coeff(a, r + 1, c + 1), x, what)
            assert_equal(_coeff(a, r, c + 1), -y, what)
    assert_equal(a.nnz() % 4, 0, what)
    var asym = (a - a.transpose()).max_abs()
    assert_true(asym <= 1e-14 * scale, String(t"{what} asymmetry {asym}"))


def test_connection_laplacians_hermitian() raises:
    """The complex operators' real forms (on bob_small and spot): 2x2
    blocks, Hermitian (so symmetric); and a solve with one, a backward
    Euler step of vector heat flow `(M + t L) z = M z0` in real form, with
    molina's sparse Cholesky factor (the vector heat method's first
    step): the residual is at roundoff level, and the vectors convert to
    real form and back unchanged."""
    for path in [BOB, SPOT]:
        var geom = read_manifold_surface_mesh(path)
        comptime Q = Quantity
        geom.require[Q.VERTEX_CONNECTION_LAPLACIAN]()
        geom.require[Q.FACE_CONNECTION_LAPLACIAN]()
        geom.require[Q.CROUZEIX_RAVIART_CONNECTION_LAPLACIAN]()
        _check_complex_form(geom.vertex_connection_laplacian(), "vertex")
        _check_complex_form(geom.face_connection_laplacian(), "face")
        _check_complex_form(
            geom.crouzeix_raviart_connection_laplacian(), "crouzeix_raviart"
        )

    var geom = read_manifold_surface_mesh(SPOT)
    comptime Q = Quantity
    geom.require[Q.VERTEX_CONNECTION_LAPLACIAN]()
    geom.require[Q.VERTEX_GALERKIN_MASS_MATRIX]()
    geom.require[Q.MESH_LENGTH_SCALE]()
    ref m = geom.vertex_galerkin_mass_matrix()
    var mt = ComplexTriplets()
    for r in range(m.nrows):
        for p in range(m.indptr[r], m.indptr[r + 1]):
            mt.add(r, m.indices[p], m.data[p])
    var m2 = mt.to_real(m.nrows, m.ncols)
    _check_complex_form(m2, "mass")
    var h = geom.mesh_length_scale()
    var a = m2 + geom.vertex_connection_laplacian() * (h * h)
    var z0 = List[Vector2](length=m.nrows, fill=Vector2(0.0, 0.0))
    z0[0] = Vector2(0.6, -0.8)
    var x0 = complex_to_real(z0)
    var back = real_to_complex(x0)
    for i in range(len(z0)):
        assert_true(back[i] == z0[i])
    var b = m2 @ x0
    var x = SparseCholesky(a).solve(b)
    var r = a @ x
    var worst = 0.0
    for i in range(len(r)):
        # SAFETY: `r` and `b` are products with matrices of as many rows.
        worst = max(worst, abs(r.unsafe_get(i) - b.unsafe_get(i)))
    assert_true(worst < 1e-15, String(worst))
    var z = real_to_complex(x)
    assert_true(z[0].norm() > 0.0 and z[0].norm() < 1.0)


def _unscaled[
    origin: ImmOrigin
](ref[origin] geom: VertexPositionGeometry, v: Vertex) -> Bool:
    """Returns whether `v`'s corner angles are not rescaled (its angle sum
    is 2 pi, or pi on the boundary), so its tangent space is the plane's."""
    var s = geom.vertex_angle_sums()[v]
    var want = PI if geom.mesh().is_boundary(v) else 2.0 * PI
    return abs(s - want) < 1e-12


def test_connection_laplacians_flat() raises:
    """On a plane, a constant vector field is parallel, so each connection
    Laplacian maps it (written in each element's tangent basis) to zero:
    the vertex one at vertices whose one-ring has unscaled angles (a
    boundary vertex's angle sum other than pi rescales its angles), the
    face and Crouzeix-Raviart ones everywhere (the latter with each edge's
    vector in the basis of its halfedge's direction)."""
    var geom = _flat_grid(6)
    comptime Q = Quantity
    geom.require[Q.VERTEX_CONNECTION_LAPLACIAN]()
    geom.require[Q.FACE_CONNECTION_LAPLACIAN]()
    geom.require[Q.CROUZEIX_RAVIART_CONNECTION_LAPLACIAN]()
    geom.require[Q.VERTEX_TANGENT_BASIS]()
    geom.require[Q.FACE_TANGENT_BASIS]()
    geom.require[Q.VERTEX_ANGLE_SUMS]()
    geom.require[Q.VERTEX_INDICES]()
    geom.require[Q.EDGE_INDICES]()
    geom.require[Q.FACE_INDICES]()
    ref mesh = geom.mesh()
    var d = Vector3(0.6, 0.8, 0.0)

    var zv = List[Vector2](length=mesh.n_vertices(), fill=Vector2(0.0, 0.0))
    for v in mesh.vertices():
        ref b = geom.vertex_tangent_basis()[v]
        zv[geom.vertex_indices()[v]] = Vector2(
            d.dot(b.basis_x), d.dot(b.basis_y)
        )
    var lv = real_to_complex(
        geom.vertex_connection_laplacian() @ complex_to_real(zv)
    )
    var checked = 0
    for v in mesh.vertices():
        var ok = _unscaled(geom, v)
        for w in mesh.adjacent_vertices(v):
            ok = ok and _unscaled(geom, w)
        if ok:
            assert_true(lv[geom.vertex_indices()[v]].norm() < 1e-12)
            checked += 1
    assert_true(checked >= 9, String(checked))

    var zf = List[Vector2](length=mesh.n_faces(), fill=Vector2(0.0, 0.0))
    for f in mesh.faces():
        ref b = geom.face_tangent_basis()[f]
        zf[geom.face_indices()[f]] = Vector2(d.dot(b.basis_x), d.dot(b.basis_y))
    var lf = real_to_complex(
        geom.face_connection_laplacian() @ complex_to_real(zf)
    )
    for i in range(len(lf)):
        assert_true(lf[i].norm() < 1e-12, String(t"face {i}"))

    var n = Vector3(0.0, 0.0, 1.0)
    var ze = List[Vector2](length=mesh.n_edges(), fill=Vector2(0.0, 0.0))
    for e in mesh.edges():
        var he = mesh.halfedge(e)
        var u = (
            geom.vertex_positions()[mesh.tip_vertex(he)]
            - geom.vertex_positions()[mesh.tail_vertex(he)]
        ).unit()
        ze[geom.edge_indices()[e]] = Vector2(d.dot(u), d.dot(n.cross(u)))
    var le = real_to_complex(
        geom.crouzeix_raviart_connection_laplacian() @ complex_to_real(ze)
    )
    for i in range(len(le)):
        assert_true(le[i].norm() < 1e-12, String(t"edge {i} {le[i].norm()}"))


# ===----------------------------------------------------------------------=== #
# The polygon operators (geometry-central's polygon_operators_test.cpp, and
# what they satisfy in exact arithmetic)
# ===----------------------------------------------------------------------=== #


def _wavy_quads() raises -> VertexPositionGeometry:
    for c in _cases():
        if c.name == "wavy_quads":
            return _geometry(c)
    raise Error("no wavy_quads in the reference data")


def _flat_quads(n: Int) raises -> VertexPositionGeometry:
    """Builds an `n x n` grid of planar, irregular (but convex) quads."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(n):
            ps.append(
                Vector3(
                    Float64(i) + 0.2 * Float64(j % 3),
                    Float64(j) + 0.1 * Float64(i % 3),
                    0,
                )
            )
    for i in range(n - 1):
        for j in range(n - 1):
            var a = i * n + j
            faces.append([a, a + n, a + n + 1, a + 1])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def _frobenius(a: CSRMatrix) -> Float64:
    var s = 0.0
    for x in a.data:
        s += x * x
    return sqrt(s)


def test_polygon_mass_lumping() raises:
    """MassLumpingTest: the lumped mass matrix is the Galerkin one's row
    sums (on triangles, quads, and flat quads)."""
    var geoms = List[VertexPositionGeometry]()
    geoms.append(_bob())
    geoms.append(read_manifold_surface_mesh(SPOT))
    geoms.append(_wavy_quads())
    geoms.append(_flat_quads(5))
    comptime Q = Quantity
    for ref geom in geoms:
        geom.require[Q.SIMPLE_POLYGON_VERTEX_GALERKIN_MASS_MATRIX]()
        geom.require[Q.SIMPLE_POLYGON_VERTEX_LUMPED_MASS_MATRIX]()
        ref g = geom.simple_polygon_vertex_galerkin_mass_matrix()
        ref l = geom.simple_polygon_vertex_lumped_mass_matrix()
        assert_equal(l.nnz(), l.nrows)
        for i in range(g.nrows):
            var row = 0.0
            for p in range(g.indptr[i], g.indptr[i + 1]):
                row += g.data[p]
            assert_true(abs(row - _coeff(l, i, i)) < 1e-13, String(i))


def test_polygon_operators_on_triangles() raises:
    """TriangularTest: on triangle meshes the polygon Laplacian and mass
    matrices are the cotan ones (geometry-central allows 1e-8 relative in
    the Frobenius norm; here 1e-13)."""
    for path in [BOB, SPOT]:
        var geom = read_manifold_surface_mesh(path)
        comptime Q = Quantity
        geom.require[Q.COTAN_LAPLACIAN]()
        geom.require[Q.VERTEX_GALERKIN_MASS_MATRIX]()
        geom.require[Q.VERTEX_LUMPED_MASS_MATRIX]()
        geom.require[Q.SIMPLE_POLYGON_LAPLACIAN]()
        geom.require[Q.SIMPLE_POLYGON_VERTEX_GALERKIN_MASS_MATRIX]()
        geom.require[Q.SIMPLE_POLYGON_VERTEX_LUMPED_MASS_MATRIX]()
        var pairs = List[Tuple[String, CSRMatrix, CSRMatrix]]()
        pairs.append(
            (
                "laplacian",
                geom.simple_polygon_laplacian().copy(),
                geom.cotan_laplacian().copy(),
            )
        )
        pairs.append(
            (
                "galerkin",
                CSRMatrix(
                    copy=geom.simple_polygon_vertex_galerkin_mass_matrix()
                ),
                geom.vertex_galerkin_mass_matrix().copy(),
            )
        )
        pairs.append(
            (
                "lumped",
                geom.simple_polygon_vertex_lumped_mass_matrix().copy(),
                geom.vertex_lumped_mass_matrix().copy(),
            )
        )
        for ref t in pairs:
            var rel = _frobenius(t[1] - t[2]) / _frobenius(t[2])
            assert_true(rel < 1e-13, String(t"{path} {t[0]} {rel}"))
            assert_equal(t[1].nnz(), t[2].nnz(), t[0])


def test_virtual_vertex_of_a_triangle() raises:
    """A triangle's virtual vertex (the point minimizing the squared
    areas of its fan) is its centroid: the weights are 1/3. How close
    they come depends on the face's size relative to its distance from
    the origin, since the system is built from cross products with the
    absolute positions (geometry-central's formulation): on bob_small the
    weights are within 2.2e-12 and the points within 3.6e-13 of the
    centroids; on spot, whose smallest faces have area 2.5e-5 at distance
    1, within 6.4e-9 and 8.1e-11."""
    var paths: List[String] = [BOB, SPOT]
    var weight_tol: List[Float64] = [1e-11, 1e-7]
    var point_tol: List[Float64] = [1e-12, 1e-9]
    for k in range(2):
        var geom = read_manifold_surface_mesh(paths[k])
        comptime Q = Quantity
        geom.require[Q.VIRTUAL_REFINEMENT_AREA_POINTS]()
        geom.require[Q.FACE_CENTROIDS]()
        ref mesh = geom.mesh()
        var worst = 0.0
        var worst_point = 0.0
        for f in mesh.faces():
            for he in mesh.adjacent_halfedges(f):
                var w = geom.virtual_refinement_area_weights()[he]
                worst = max(worst, abs(w - 1.0 / 3.0))
            var d = (
                geom.virtual_refinement_area_points()[f]
                - geom.face_centroids()[f]
            ).norm()
            worst_point = max(worst_point, d)
        assert_true(worst < weight_tol[k], String(t"{paths[k]} {worst}"))
        assert_true(
            worst_point < point_tol[k], String(t"{paths[k]} {worst_point}")
        )


def test_polygon_operators_flat() raises:
    """On a planar quad mesh: the Laplacian of a linear function is zero
    at interior vertices, and of a constant everywhere (Bunge et al.'s
    linear precision); the gradient of a linear function is its constant
    gradient on every fan triangle; and the connection Laplacian maps a
    constant vector field (in each vertex's tangent basis) to zero
    everywhere, which needs the couplings across the quads' diagonals
    that geometry-central drops."""
    var geom = _flat_quads(6)
    comptime Q = Quantity
    geom.require[Q.SIMPLE_POLYGON_LAPLACIAN]()
    geom.require[Q.SIMPLE_POLYGON_GRADIENT_MATRIX]()
    geom.require[Q.SIMPLE_POLYGON_VERTEX_CONNECTION_LAPLACIAN]()
    geom.require[Q.VERTEX_TANGENT_BASIS]()
    geom.require[Q.VERTEX_INDICES]()
    ref mesh = geom.mesh()
    var nv = mesh.n_vertices()
    var xs = real_vector(nv)
    var ys = real_vector(nv)
    var ones = real_vector(nv)
    for v in mesh.vertices():
        var i = geom.vertex_indices()[v]
        # SAFETY: the vectors, and their products with the `nv x nv` Laplacian,
        # have an entry per vertex, and `i` is a vertex's dense index.
        xs.unsafe_set(i, geom.vertex_positions()[v].x)
        ys.unsafe_set(i, geom.vertex_positions()[v].y)
        ones.unsafe_set(i, 1.0)
    ref lap = geom.simple_polygon_laplacian()
    var lx = lap @ xs
    var ly = lap @ ys
    var l1 = lap @ ones
    var interior = 0
    for v in mesh.vertices():
        var i = geom.vertex_indices()[v]
        assert_true(abs(l1.unsafe_get(i)) < 1e-13)
        if not mesh.is_boundary(v):
            assert_true(abs(lx.unsafe_get(i)) < 1e-13, String(i))
            assert_true(abs(ly.unsafe_get(i)) < 1e-13, String(i))
            interior += 1
    assert_equal(interior, 16)

    ref g = geom.simple_polygon_gradient_matrix()
    assert_equal(g.nrows, 3 * 4 * mesh.n_faces())
    var gx = g @ xs
    var gy = g @ ys
    for t in range(g.nrows // 3):
        for j in range(3):
            var want_x = 1.0 if j == 0 else 0.0
            var want_y = 1.0 if j == 1 else 0.0
            # SAFETY: `gx` and `gy` have an entry per row of `g`, whose rows
            # come in threes.
            assert_true(abs(gx.unsafe_get(3 * t + j) - want_x) < 1e-12)
            assert_true(abs(gy.unsafe_get(3 * t + j) - want_y) < 1e-12)

    var d = Vector3(0.6, 0.8, 0.0)
    var z = List[Vector2](length=nv, fill=Vector2(0.0, 0.0))
    for v in mesh.vertices():
        ref b = geom.vertex_tangent_basis()[v]
        z[geom.vertex_indices()[v]] = Vector2(
            d.dot(b.basis_x), d.dot(b.basis_y)
        )
    var lz = real_to_complex(
        geom.simple_polygon_vertex_connection_laplacian() @ complex_to_real(z)
    )
    for i in range(nv):
        assert_true(lz[i].norm() < 1e-12, String(t"vertex {i} {lz[i]}"))


def test_vertex_tangent_spaces_on_polygons() raises:
    """On a planar quad mesh, each interior vertex's halfedge vectors are
    its edges in its tangent basis (lengths and angles both), which needs
    the orbit around the vertex to step to the previous halfedge of each
    face, not two ahead (geometry-central's, right on triangles only)."""
    var geom = _flat_quads(5)
    comptime Q = Quantity
    geom.require[Q.HALFEDGE_VECTORS_IN_VERTEX]()
    geom.require[Q.VERTEX_TANGENT_BASIS]()
    ref mesh = geom.mesh()
    var checked = 0
    for v in mesh.vertices():
        if mesh.is_boundary(v):
            continue
        ref b = geom.vertex_tangent_basis()[v]
        for he in mesh.outgoing_halfedges(v):
            var e = (
                geom.vertex_positions()[mesh.tip_vertex(he)]
                - geom.vertex_positions()[mesh.tail_vertex(he)]
            )
            var want = Vector2(e.dot(b.basis_x), e.dot(b.basis_y))
            var got = geom.halfedge_vectors_in_vertex()[he]
            assert_true((got - want).norm() < 1e-12, String(got, want))
            checked += 1
    assert_equal(checked, 9 * 4)


def test_polygon_divergence_and_shapes() raises:
    """The divergence is minus the gradient's transpose weighted by the
    fan triangles' areas, so `-D G` is the Laplacian; and the operators'
    shapes and stored entries: on triangles, pairs of a face's vertices are
    edges; a quad adds its two diagonals; each fan triangle's gradient
    row involves its face's vertices. The connection Laplacian is in real
    form, with every one of the Laplacian's couplings (its entries have
    the Laplacian's magnitudes)."""
    var geoms = List[VertexPositionGeometry]()
    geoms.append(_bob())
    geoms.append(_wavy_quads())
    comptime Q = Quantity
    for k in range(len(geoms)):
        ref geom = geoms[k]
        geom.require[Q.SIMPLE_POLYGON_DIVERGENCE_MATRIX]()
        geom.require[Q.SIMPLE_POLYGON_LAPLACIAN]()
        geom.require[Q.SIMPLE_POLYGON_PROLONGATION_MATRIX]()
        geom.require[Q.SIMPLE_POLYGON_VERTEX_CONNECTION_LAPLACIAN]()
        ref mesh = geom.mesh()
        var nv = mesh.n_vertices()
        var ne = mesh.n_edges()
        var nf = mesh.n_faces()
        var deg = 3 if k == 0 else 4
        var diagonals = 0 if k == 0 else 2 * nf
        ref lap = geom.simple_polygon_laplacian()
        ref g = geom.simple_polygon_gradient_matrix()
        ref d = geom.simple_polygon_divergence_matrix()
        ref p = geom.simple_polygon_prolongation_matrix()
        ref c = geom.simple_polygon_vertex_connection_laplacian()
        assert_equal(lap.nnz(), nv + 2 * ne + 2 * diagonals)
        assert_equal(p.nrows, nv + nf)
        assert_equal(p.nnz(), nv + deg * nf)
        assert_equal(g.nrows, 3 * deg * nf)
        assert_equal(g.ncols, nv)
        assert_equal(g.nnz(), 3 * deg * nf * deg)
        assert_equal(d.nrows, nv)
        assert_equal(d.ncols, g.nrows)
        assert_equal(d.nnz(), g.nnz())
        var dg = -(d @ g)
        var err = (dg - lap).max_abs() / lap.max_abs()
        assert_true(err < 1e-12, String(err))

        assert_equal(c.nrows, 2 * nv)
        assert_equal(c.nnz(), 4 * lap.nnz())
        _check_complex_form(c, "simple_polygon_vertex_connection_laplacian")
        for i in range(nv):
            for q in range(lap.indptr[i], lap.indptr[i + 1]):
                var j = lap.indices[q]
                var x = _coeff(c, 2 * i, 2 * j)
                var y = _coeff(c, 2 * i + 1, 2 * j)
                var m = sqrt(x * x + y * y)
                assert_true(
                    abs(m - abs(lap.data[q])) <= 1e-14 * lap.max_abs(),
                    String(t"{i} {j}"),
                )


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
    with assert_raises(check=lambda (e: GeometryError): e.kind == .state):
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
        geom.mesh().copy(),
        geom.edge_lengths().copy(),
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
    assert_true(_near(after, total, 1e-9), String(t"{after} {total}"))


def test_construction_errors() raises:
    """A container from another mesh is rejected."""
    var a = _bob()
    var other = ManifoldSurfaceMesh([[0, 1, 2]])
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        _ = VertexPositionGeometry(
            a.mesh().copy(),
            VertexData[Vector3](other, Vector3.zero()),
        )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .mismatch):
        _ = EdgeLengthGeometry(a.mesh().copy(), EdgeData[Float64](other, 1.0))


def test_into_mesh() raises:
    """A geometry gives its mesh back."""
    var geom = _bob()
    var n = geom.mesh().n_faces()
    var mesh = geom^.into_mesh()
    assert_equal(mesh.n_faces(), n)


def _total_dual_area(mut geom: Some[IntrinsicGeometry]) raises -> Float64:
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
        geom.mesh().copy(),
        geom.edge_lengths().copy(),
    )
    assert_true(_near(_total_dual_area(geom), _total_dual_area(lengths), 1e-9))


# ===----------------------------------------------------------------------=== #
# The parallel kernels against serial loops
# ===----------------------------------------------------------------------=== #


def _mutated_wavy_grid(n: Int) raises -> VertexPositionGeometry:
    """Builds a jittered wavy `n x n` grid of triangles (diagonals both
    ways), then splits, flips, and collapses edges without compressing,
    so it has a boundary, dead elements, and elements past the
    originals."""
    var rng = RandomGenerator(7)
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(n):
            var x = Float64(i) + rng.uniform_real(-0.2, 0.2)
            var y = Float64(j) + rng.uniform_real(-0.2, 0.2)
            ps.append(Vector3(x, y, 0.5 * sin(x / 7.0) * cos(y / 5.0)))
    for i in range(n - 1):
        for j in range(n - 1):
            var a = i * n + j
            if (i + j) % 2 == 0:
                faces.append([a, a + n, a + n + 1])
                faces.append([a, a + n + 1, a + 1])
            else:
                faces.append([a, a + n, a + 1])
                faces.append([a + 1, a + n, a + n + 1])
    var geom = make_manifold_surface_mesh_and_geometry(faces, ps)
    var n_e = geom.mesh().n_edges()
    for k in range(0, n_e, 29):
        var e = geom.mesh().edge(k)
        if geom.mesh().is_dead(e):
            continue
        match k % 3:
            case 0:
                var h = geom.mesh().halfedge(e)
                var a = geom.vertex_positions()[geom.mesh().tail_vertex(h)]
                var b = geom.vertex_positions()[geom.mesh().tip_vertex(h)]
                var he = geom.mesh_mut().split_edge_triangular(e)
                geom.vertex_positions_mut()[geom.mesh().vertex(he)] = 0.5 * (
                    a + b
                )
            case 1:
                _ = geom.mesh_mut().flip(e)
            case _:
                _ = geom.mesh_mut().collapse_edge_triangular(e)
    geom.mesh().validate_connectivity()
    geom.refresh()
    return geom^


def _same_bits(got: List[Float64], want: List[Float64], what: String) raises:
    assert_equal(len(got), len(want), what)
    for i in range(len(got)):
        if bitcast[.uint64](got[i]) != bitcast[.uint64](want[i]):
            raise Error(t"{what}: entry {i}: {got[i]} != {want[i]}")


def _same_bits(got: List[Vector2], want: List[Vector2], what: String) raises:
    assert_equal(len(got), len(want), what)
    for i in range(len(got)):
        var g = got[i]
        var w = want[i]
        if bitcast[.uint64](g.x) != bitcast[.uint64](w.x) or bitcast[
            DType.uint64
        ](g.y) != bitcast[.uint64](w.y):
            raise Error(t"{what}: entry {i}")


def test_parallel_kernels_match_serial() raises:
    """The per-element kernels, which run in parallel (vertex by vertex
    and edge by edge where geometry-central's loops go face by face),
    give geometry-central's serial loops' results bit for bit, on a mesh
    above their serial threshold with a boundary and dead elements."""
    var geom = _mutated_wavy_grid(140)
    ref mesh = geom.mesh()
    assert_false(mesh.is_compressed())
    assert_true(mesh.n_faces() > 32_768)
    ref pos = geom.vertex_positions()
    var lengths = compute_edge_lengths_from_positions(mesh, pos)

    # geometry-central's loops
    var want_areas = List[Float64](length=mesh.n_faces_capacity(), fill=0.0)
    for f in mesh.faces():
        var h = mesh.halfedge(f)
        var a = lengths[mesh.edge(h)]
        var b = lengths[mesh.edge(mesh.next(h))]
        var c = lengths[mesh.edge(mesh.next(mesh.next(h)))]
        var s = (a + b + c) / 2.0
        want_areas[f.index()] = sqrt(max(0.0, s * (s - a) * (s - b) * (s - c)))
    var got_areas = compute_face_areas(mesh, lengths)
    _same_bits(got_areas.raw(), want_areas, "face areas")

    var want_dual = List[Float64](length=mesh.n_vertices_capacity(), fill=0.0)
    for f in mesh.faces():
        for v in mesh.adjacent_vertices(f):
            want_dual[v.index()] += got_areas[f] / 3.0
    _same_bits(
        compute_vertex_dual_areas(mesh, got_areas).raw(), want_dual, "dual"
    )

    var want_hw = List[Float64](length=mesh.n_halfedges_capacity(), fill=0.0)
    var want_vecs = List[Vector2](
        length=mesh.n_halfedges_capacity(), fill=Vector2.zero()
    )
    for f in mesh.faces():
        var h0 = mesh.halfedge(f)
        var h1 = mesh.next(h0)
        var h2 = mesh.next(h1)
        var l0 = lengths[mesh.edge(h0)]
        var l1 = lengths[mesh.edge(h1)]
        var l2 = lengths[mesh.edge(h2)]
        var area = got_areas[f]
        want_hw[h0.index()] = _cot_half(l0, l1, l2, area)
        want_hw[h1.index()] = _cot_half(l1, l2, l0, area)
        want_hw[h2.index()] = _cot_half(l2, l0, l1, area)
        var p_b = Vector2(l0, 0.0)
        var p_c = Vector2(
            (l0 * l0 - l1 * l1 + l2 * l2) / (2.0 * l0), 2.0 * area / l0
        )
        want_vecs[h0.index()] = p_b
        want_vecs[h1.index()] = p_c - p_b
        want_vecs[h2.index()] = -p_c
    for h in mesh.exterior_halfedges():
        want_vecs[h.index()] = Vector2.undefined()
    _same_bits(
        compute_halfedge_cotan_weights(mesh, lengths, got_areas).raw(),
        want_hw,
        "halfedge cotan weights",
    )
    _same_bits(
        compute_halfedge_vectors_in_face(mesh, lengths, got_areas).raw(),
        want_vecs,
        "halfedge vectors in face",
    )

    var want_ew = List[Float64](length=mesh.n_edges_capacity(), fill=0.0)
    for e in mesh.edges():
        var s = 0.0
        for h in mesh.adjacent_interior_halfedges(e):
            s += want_hw[h.index()]
        want_ew[e.index()] = s
    _same_bits(
        compute_edge_cotan_weights(mesh, lengths, got_areas).raw(),
        want_ew,
        "edge cotan weights",
    )

    # from positions
    var want_pa = List[Float64](length=mesh.n_faces_capacity(), fill=0.0)
    for f in mesh.faces():
        var nrm = Vector3.zero()
        for h in mesh.adjacent_halfedges(f):
            nrm += pos[mesh.vertex(h)].cross(pos[mesh.vertex(mesh.next(h))])
        want_pa[f.index()] = 0.5 * nrm.norm()
    _same_bits(
        compute_face_areas_from_positions(mesh, pos).raw(),
        want_pa,
        "face areas from positions",
    )
    var want_phw = List[Float64](length=mesh.n_halfedges_capacity(), fill=0.0)
    for h in mesh.interior_halfedges():
        var p_b = pos[mesh.vertex(h)]
        var p_c = pos[mesh.vertex(mesh.next(h))]
        var p_a = pos[mesh.vertex(mesh.next(mesh.next(h)))]
        var vec_r = p_b - p_a
        var vec_l = p_c - p_a
        want_phw[h.index()] = vec_r.dot(vec_l) / vec_r.cross(vec_l).norm() / 2
    _same_bits(
        compute_halfedge_cotan_weights_from_positions(mesh, pos).raw(),
        want_phw,
        "halfedge cotan weights from positions",
    )
    var want_pew = List[Float64](length=mesh.n_edges_capacity(), fill=0.0)
    for e in mesh.edges():
        var s = 0.0
        for h in mesh.adjacent_interior_halfedges(e):
            s += want_phw[h.index()]
        want_pew[e.index()] = s
    _same_bits(
        compute_edge_cotan_weights_from_positions(mesh, pos).raw(),
        want_pew,
        "edge cotan weights from positions",
    )


@inline(.never)
def _cot_half(
    l_ij: Float64, l_jk: Float64, l_ki: Float64, area: Float64
) -> Float64:
    """The kernels' half cotangent, not inlined as theirs is."""
    var cot = (-l_ij * l_ij + l_jk * l_jk + l_ki * l_ki) / (4.0 * area)
    return cot / 2


def test_parallel_kernels_reject_polygons() raises:
    """A quad in a mesh above the kernels' serial threshold is refused by
    each kernel that needs triangles."""
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    var n = 140
    for i in range(n):
        for j in range(n):
            ps.append(Vector3(Float64(i), Float64(j), 0.0))
    for i in range(n - 1):
        for j in range(n - 1):
            var a = i * n + j
            if i == n // 2 and j == n // 2:
                faces.append([a, a + n, a + n + 1, a + 1])
            else:
                faces.append([a, a + n, a + n + 1])
                faces.append([a, a + n + 1, a + 1])
    var geom = make_manifold_surface_mesh_and_geometry(faces, ps)
    ref mesh = geom.mesh()
    ref pos = geom.vertex_positions()
    var lengths = compute_edge_lengths_from_positions(mesh, pos)
    var areas = compute_face_areas_from_positions(mesh, pos)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = compute_face_areas(mesh, lengths)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = compute_halfedge_cotan_weights(mesh, lengths, areas)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = compute_edge_cotan_weights(mesh, lengths, areas)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = compute_halfedge_vectors_in_face(mesh, lengths, areas)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = compute_halfedge_cotan_weights_from_positions(mesh, pos)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        _ = compute_edge_cotan_weights_from_positions(mesh, pos)


def test_failed_require_is_not_counted() raises:
    """A `require()` whose computation raises keeps no count, so a refresh
    after the mesh is repaired does not compute the quantity again."""
    var geom = make_manifold_surface_mesh_and_geometry(
        [[0, 1, 2, 3]],
        [
            Vector3(0, 0, 0),
            Vector3(1, 0, 0),
            Vector3(1, 1, 0),
            Vector3(0, 1, 0),
        ],
    )
    with assert_raises(check=lambda (e: GeometryError): e.kind == .unsupported):
        geom.require[Quantity.HALFEDGE_COTAN_WEIGHTS]()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .state):
        geom.unrequire[Quantity.HALFEDGE_COTAN_WEIGHTS]()
    geom.refresh()


def test_immediates_check_container_sizes() raises:
    """The `compute_*` functions raise for a container of another mesh (or
    one not synced), instead of reading past its end."""
    var geom = _mutated_wavy_grid(12)
    var small = _mutated_wavy_grid(5)
    ref mesh = geom.mesh()
    ref pos = small.vertex_positions()
    var lengths = compute_edge_lengths_from_positions(small.mesh(), pos)
    var areas = compute_face_areas(small.mesh(), lengths)
    var dual = compute_vertex_dual_areas(small.mesh(), areas)
    var good = compute_edge_lengths_from_positions(
        mesh, geom.vertex_positions()
    )
    comptime SIZE = "expected a container"
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = compute_face_areas(mesh, lengths)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = compute_vertex_dual_areas(mesh, areas)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = compute_vertex_lumped_mass_matrix(mesh, dual)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = compute_halfedge_cotan_weights(mesh, good, areas)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = compute_edge_cotan_weights(mesh, good, areas)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = compute_halfedge_vectors_in_face(mesh, good, areas)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = compute_corner_angles(mesh, lengths)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = compute_face_areas_from_positions(mesh, pos)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = compute_halfedge_cotan_weights_from_positions(mesh, pos)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = compute_edge_cotan_weights_from_positions(mesh, pos)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
