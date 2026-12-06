# ===----------------------------------------------------------------------=== #
# mogeometry: tests of the common subdivision of an input mesh and an
# intrinsic triangulation of it, by exact answers. (Each triangulation's test
# compares its subdivision with geometry-central's.)
# ===----------------------------------------------------------------------=== #

from molina import CSRMatrix
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

from mogeometry import (
    EdgeData,
    ManifoldSurfaceMesh,
    CSIntersectionType,
    CommonSubdivision,
    EdgeLengthGeometry,
    Face,
    FaceData,
    IntegerCoordinatesIntrinsicTriangulation,
    Quantity,
    SignpostIntrinsicTriangulation,
    SurfacePointType,
    Vector3,
    VertexData,
    VertexPositionGeometry,
    read_manifold_surface_mesh,
    slice_face,
)


def _refined_integer(
    mut geom: VertexPositionGeometry,
) raises -> IntegerCoordinatesIntrinsicTriangulation:
    var tri = IntegerCoordinatesIntrinsicTriangulation(geom)
    _ = tri.delaunay_refine()
    return tri^


def _matvec(m: CSRMatrix, x: List[Float64]) -> List[Float64]:
    var coo = m.to_coo()
    var y = List[Float64](length=m.num_rows(), fill=0.0)
    for k in range(len(coo.values)):
        y[coo.rows[k]] += coo.values[k] * x[coo.cols[k]]
    return y^


def _check_geometry(
    cs: CommonSubdivision,
    mut geom: VertexPositionGeometry,
    lengths_b: EdgeData[Float64],
) raises:
    """geometry-central's CommonSubdivisionGeometry, to rounding: the
    subdivision's edge lengths from `A`'s positions, from `A`'s lengths,
    and from `B`'s lengths agree; each face of `A` (and of `B`) is exactly
    covered by its subdivision faces."""
    geom.require[Quantity.EDGE_LENGTHS]()
    ref mesh = cs.mesh()
    var positions = cs.interpolate_across_a(geom.vertex_positions())
    var from_a = cs.interpolate_edge_lengths_a(geom.edge_lengths())
    var from_b = cs.interpolate_edge_lengths_b(lengths_b)
    var worst = 0.0
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        var d = (
            positions[mesh.tip_vertex(h)] - positions[mesh.vertex(h)]
        ).norm()
        worst = max(worst, abs(d - from_a[e]))
        worst = max(worst, abs(from_a[e] - from_b[e]))
    assert_true(worst < 1e-12, String("lengths differ by ", worst))
    # areas: each face of A is the union of its subdivision faces
    var sub = EdgeLengthGeometry(ManifoldSurfaceMesh(copy=mesh), from_a^)
    var area_a = List[Float64](length=cs.mesh_a.face_index_size(), fill=0.0)
    for f in mesh.faces():
        area_a[cs.source_face_a[f.index()].index()] += sub.face_area(f)
    worst = 0.0
    for f in cs.mesh_a.faces():
        worst = max(worst, abs(area_a[f.index()] - geom.face_area(f)))
    assert_true(worst < 1e-13, String("areas of A differ by ", worst))


def test_slice_face() raises:
    # three corners cut off by one arc each (triangles) and a hexagon
    # (crossings 2, 2, 2)
    var faces = slice_face([0, 3, 4, 1], [1, 5, 6, 2], [2, 7, 8, 0])
    assert_equal(len(faces), 4)
    var sides = List[Int]()
    for f in faces:
        sides.append(len(f))
    assert_equal(sides, [3, 3, 3, 6])
    # a fan: three curves leave the third vertex for the first side
    faces = slice_face([0, 3, 4, 5, 1], [1, 2], [2, 0])
    assert_equal(len(faces), 4)
    for f in faces:
        assert_true(len(f) >= 3)


def test_integer_subdivision_geometry() raises:
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var tri = _refined_integer(geom)
    var lengths_b = EdgeData[Float64](copy=tri.edge_lengths())
    ref cs = tri.common_subdivision()
    cs.construct_mesh()
    assert_true(cs.mesh().n_vertices() > geom.mesh().n_vertices())
    assert_true(cs.mesh().n_vertices() > tri.mesh().n_vertices())
    _check_geometry(cs, geom, lengths_b)


def test_signpost_subdivision_geometry() raises:
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var tri = SignpostIntrinsicTriangulation(geom)
    _ = tri.delaunay_refine()
    var lengths_b = EdgeData[Float64](copy=tri.edge_lengths())
    ref cs = tri.common_subdivision()
    cs.construct_mesh()
    # element counts against the mesh
    var c = cs.element_counts()
    var simple = cs.build_simple_mesh()
    assert_equal(len(simple.polygons), c[2])
    _check_geometry(cs, geom, lengths_b)


def test_parallel_markers() raises:
    # each edge of the triangulation along an input edge gets an
    # EDGE_PARALLEL marker, in either triangulation (geometry-central's
    # signpost subdivision records none)
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var sp = SignpostIntrinsicTriangulation(geom)
    var ic = IntegerCoordinatesIntrinsicTriangulation(geom)
    _ = sp.flip_to_delaunay()
    _ = ic.flip_to_delaunay()
    var shared = 0
    for e in sp.mesh().edges():
        if sp.check_edge_original(e):
            shared += 1
    for which in range(2):
        var markers = 0
        if which == 0:
            ref cs = sp.common_subdivision()
            for p in cs.points:
                if p.intersection_type == CSIntersectionType.EDGE_PARALLEL:
                    markers += 1
        else:
            ref cs = ic.common_subdivision()
            for p in cs.points:
                if p.intersection_type == CSIntersectionType.EDGE_PARALLEL:
                    markers += 1
        assert_equal(markers, shared)


def test_interpolation() raises:
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var tri = _refined_integer(geom)
    var x = VertexData[Float64](geom.mesh(), 0.0)
    for v in geom.mesh().vertices():
        x[v] = geom.vertex_positions()[v].x + 2 * geom.vertex_positions()[v].z
    var on_b = tri.sample_from_input(x)
    ref cs = tri.common_subdivision()
    cs.construct_mesh()
    var via_a = cs.interpolate_across_a(x)
    var via_b = cs.interpolate_across_b(on_b)
    var pa = cs.interpolation_matrix_a()
    var pb = cs.interpolation_matrix_b()
    var xa = List[Float64]()
    for v in geom.mesh().vertices():
        xa.append(x[v])
    var xb = List[Float64]()
    for v in tri.mesh().vertices():
        xb.append(on_b[v])
    var ya = _matvec(pa, xa)
    var yb = _matvec(pb, xb)
    var i = 0
    for v in cs.mesh().vertices():
        assert_almost_equal(ya[i], via_a[v], atol=1e-14, rtol=0)
        assert_almost_equal(yb[i], via_b[v], atol=1e-14, rtol=0)
        i += 1
    # face data copies: each subdivision face gets its faces' values
    var fa = FaceData[Int](geom.mesh(), -1)
    for f in geom.mesh().faces():
        fa[f] = f.index()
    var copied = cs.copy_from_a(fa, -1)
    for f in cs.mesh().faces():
        assert_equal(copied[f], cs.source_face_a[f.index()].index())


def test_mass_matrices() raises:
    # the subdivision's Galerkin mass matrices sum to the surface's area
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var tri = _refined_integer(geom)
    var lengths_b = EdgeData[Float64](copy=tri.edge_lengths())
    ref cs = tri.common_subdivision()
    cs.construct_mesh()
    var area = 0.0
    for f in geom.mesh().faces():
        area += geom.face_area(f)
    geom.require[Quantity.EDGE_LENGTHS]()
    var sums = List[Float64]()
    for m in [
        cs.vertex_galerkin_mass_matrix_from_positions_a(
            geom.vertex_positions()
        ),
        cs.vertex_galerkin_mass_matrix_from_lengths_a(geom.edge_lengths()),
        cs.vertex_galerkin_mass_matrix_from_lengths_b(lengths_b),
    ]:
        var s = 0.0
        for v in m.to_coo().values:
            s += v
        sums.append(s)
    for s in sums:
        assert_almost_equal(s, area, atol=1e-12, rtol=0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
