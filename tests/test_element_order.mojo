# Element order (`ElementOrder`, `element_renumbering`,
# `SimplePolygonMesh.reorder`): geometry-central has none, so the tests
# check exact answers. Each order is a permutation that keeps the mesh
# (faces, positions, texture coordinates, every quantity up to roundoff),
# sorts faces by their lowest vertex, and makes a shuffled grid local
# again; the Z-order curve visits a grid in Morton order; reverse
# Cuthill-McKee keeps a grid's bandwidth within its level structure.
# Timings are in benchmarks/bench_element_order.mojo.

from std.math import sqrt
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
)

from mogeometry import (
    ElementOrder,
    ElementRenumbering,
    SimplePolygonMesh,
    Vector2,
    Vector3,
    compute_corner_angles_from_positions,
    compute_face_areas_from_positions,
    compute_vertex_angle_sums,
    element_renumbering,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


def _grid(rows: Int, cols: Int) -> SimplePolygonMesh:
    """Returns a triangulated grid of `rows x cols` vertices, wavy in z,
    with texture coordinates at its corners."""
    var positions = List[Vector3]()
    for i in range(rows):
        for j in range(cols):
            var x = Float64(j)
            var y = Float64(i)
            positions.append(Vector3(x, y, 0.1 * (x * x - y * y) / 100))
    var faces = List[List[Int]]()
    var params = List[List[Vector2]]()
    for i in range(rows - 1):
        for j in range(cols - 1):
            var a = i * cols + j
            var b = a + 1
            var c = a + cols + 1
            var d = a + cols
            faces.append([a, b, c])
            faces.append([a, c, d])
            var u = Float64(j)
            var v = Float64(i)
            params.append(
                [Vector2(u, v), Vector2(u + 1, v), Vector2(u + 1, v + 1)]
            )
            params.append(
                [Vector2(u, v), Vector2(u + 1, v + 1), Vector2(u, v + 1)]
            )
    return SimplePolygonMesh(faces^, positions^, params^)


def _shuffled(n: Int, seed: UInt64) -> List[Int]:
    """Returns a permutation of `0..n-1` from a fixed linear congruential
    generator."""
    var p = List[Int]()
    for i in range(n):
        p.append(i)
    var s = seed
    for i in range(n - 1, 0, -1):
        s = s * 6364136223846793005 + 1442695040888963407
        var j = Int((s >> 33) % UInt64(i + 1))
        var t = p[i]
        p[i] = p[j]
        p[j] = t
    return p^


def _shuffle(soup: SimplePolygonMesh) -> SimplePolygonMesh:
    """Returns the soup with its vertices and faces randomly relabeled."""
    var nv = len(soup.vertex_coordinates)
    var nf = len(soup.polygons)
    var pv = _shuffled(nv, 7)
    var pf = _shuffled(nf, 11)
    var positions = List[Vector3](length=nv, fill=Vector3.zero())
    for i in range(nv):
        positions[pv[i]] = soup.vertex_coordinates[i]
    var faces = List[List[Int]](length=nf, fill=List[Int]())
    var params = List[List[Vector2]](length=nf, fill=List[Vector2]())
    for f in range(nf):
        var face = List[Int]()
        for v in soup.polygons[f]:
            face.append(pv[v])
        faces[pf[f]] = face^
        params[pf[f]] = List[Vector2](copy=soup.param_coordinates[f])
    return SimplePolygonMesh(faces^, positions^, params^)


def _assert_permutation(p: List[Int]) raises:
    var seen = List[Bool](length=len(p), fill=False)
    for i in p:
        assert_true(i >= 0 and i < len(p))
        assert_true(not seen[i])
        seen[i] = True


def _bandwidth(soup: SimplePolygonMesh) -> Int:
    """Returns the largest `|i - j|` over the soup's edges `ij`."""
    var b = 0
    for ref poly in soup.polygons:
        for k in range(len(poly)):
            b = max(b, abs(poly[k] - poly[(k + 1) % len(poly)]))
    return b


def _mean_log_span(soup: SimplePolygonMesh) -> Float64:
    """Returns the mean of `log2(|i - j| + 1)` over the soup's edges."""
    var s = 0.0
    var n = 0
    for ref poly in soup.polygons:
        for k in range(len(poly)):
            var d = abs(poly[k] - poly[(k + 1) % len(poly)])
            var l = 0.0
            var x = d + 1
            while x > 1:
                x >>= 1
                l += 1
            s += l
            n += 1
    return s / Float64(n)


def _check_reorder(
    before: SimplePolygonMesh, order: ElementOrder
) raises -> SimplePolygonMesh:
    """Reorders a copy of the soup, checks it is the same mesh with its
    faces sorted by their lowest vertex, and returns it."""
    var after = SimplePolygonMesh(copy=before)
    var r = after.reorder(order)
    _assert_permutation(r.new_vertex)
    _assert_permutation(r.new_face)
    assert_equal(len(r.new_vertex), len(before.vertex_coordinates))
    assert_equal(len(r.new_face), len(before.polygons))
    for v in range(len(before.vertex_coordinates)):
        assert_true(
            after.vertex_coordinates[r.new_vertex[v]]
            == before.vertex_coordinates[v]
        )
    for f in range(len(before.polygons)):
        ref old = before.polygons[f]
        ref new = after.polygons[r.new_face[f]]
        assert_equal(len(new), len(old))
        for k in range(len(old)):
            assert_equal(new[k], r.new_vertex[old[k]])
        if before.has_parameterization():
            ref uv = after.param_coordinates[r.new_face[f]]
            for k in range(len(old)):
                assert_true(uv[k] == before.param_coordinates[f][k])
    var last = -1
    for ref poly in after.polygons:
        var m = poly[0]
        for v in poly:
            m = min(m, v)
        assert_true(m >= last, "faces not sorted by their lowest vertex")
        last = m
    return after^


# ===----------------------------------------------------------------------=== #
# Tests
# ===----------------------------------------------------------------------=== #


def test_input_order_is_identity() raises:
    var soup = _grid(5, 7)
    var after = SimplePolygonMesh(copy=soup)
    var r = after.reorder(ElementOrder.INPUT)
    for i in range(len(r.new_vertex)):
        assert_equal(r.new_vertex[i], i)
    for f in range(len(r.new_face)):
        assert_equal(r.new_face[f], f)
        assert_true(after.polygons[f] == soup.polygons[f])


def test_orders_keep_the_mesh() raises:
    var soup = _shuffle(_grid(9, 13))
    for order in [ElementOrder.SPATIAL, ElementOrder.RCM]:
        var after = _check_reorder(soup, order)
        # The same surface: angle sums agree vertex by vertex
        var g0 = make_manifold_surface_mesh_and_geometry(
            soup.polygons, soup.vertex_coordinates
        )
        var g1 = make_manifold_surface_mesh_and_geometry(
            after.polygons, after.vertex_coordinates
        )
        var r = element_renumbering(
            soup.polygons, soup.vertex_coordinates, order
        )
        var s0 = compute_vertex_angle_sums(
            g0.mesh(),
            compute_corner_angles_from_positions(
                g0.mesh(), g0.vertex_positions()
            ),
        )
        var s1 = compute_vertex_angle_sums(
            g1.mesh(),
            compute_corner_angles_from_positions(
                g1.mesh(), g1.vertex_positions()
            ),
        )
        for v in g0.mesh().vertices():
            var w = g1.mesh().vertex(r.new_vertex[v.index()])
            assert_almost_equal(s0[v], s1[w], atol=1e-14, rtol=0)
        assert_equal(g1.mesh().n_edges(), g0.mesh().n_edges())
        assert_equal(g1.mesh().n_boundary_loops(), g0.mesh().n_boundary_loops())


def test_orders_make_a_shuffled_grid_local() raises:
    comptime ROWS = 8
    comptime COLS = 40
    var grid = _grid(ROWS, COLS)
    var soup = _shuffle(grid)
    var shuffled_span = _mean_log_span(soup)
    assert_true(shuffled_span > 5.0)  # a typical |i - j| near a hundred
    for order in [ElementOrder.SPATIAL, ElementOrder.RCM]:
        var after = _check_reorder(soup, order)
        var span = _mean_log_span(after)
        assert_true(span < 0.5 * shuffled_span, String(order, ": ", span))
    # Reverse Cuthill-McKee: edges join consecutive breadth-first levels,
    # so the bandwidth is below twice the widest level (here a column of
    # ROWS vertices, plus one for the diagonals)
    var rcm = _check_reorder(soup, ElementOrder.RCM)
    assert_true(_bandwidth(rcm) < 2 * (ROWS + 1), String(_bandwidth(rcm)))
    assert_true(_bandwidth(soup) > 10 * ROWS)


def test_spatial_order_is_morton() raises:
    # A 4 x 4 grid of points: the Z-order curve, x the higher bit of each
    # pair, visits (x, y) by the key x1 y1 x0 y0
    var positions = List[Vector3]()
    for x in range(4):
        for y in range(4):
            positions.append(Vector3(Float64(x), Float64(y), 0))
    var r = element_renumbering(
        List[List[Int]](), positions, ElementOrder.SPATIAL
    )
    for x in range(4):
        for y in range(4):
            var key = (
                ((x >> 1) << 3) | ((y >> 1) << 2) | ((x & 1) << 1) | (y & 1)
            )
            assert_equal(r.new_vertex[4 * x + y], key)


def test_rcm_components_and_isolated_vertices() raises:
    # Two triangles apart and a vertex no face uses
    var positions = List[Vector3]()
    for i in range(7):
        positions.append(Vector3(Float64(i), Float64(i * i), 0))
    var faces: List[List[Int]] = [[0, 2, 4], [1, 5, 6]]
    var soup = SimplePolygonMesh(faces^, positions^)
    var after = _check_reorder(soup, ElementOrder.RCM)
    # Each triangle's vertices are consecutive
    for ref poly in after.polygons:
        var lo = min(poly[0], min(poly[1], poly[2]))
        var hi = max(poly[0], max(poly[1], poly[2]))
        assert_equal(hi - lo, 2)
    _ = _check_reorder(soup, ElementOrder.SPATIAL)


def test_deterministic_and_degenerate_positions() raises:
    var soup = _shuffle(_grid(6, 6))
    var a = SimplePolygonMesh(copy=soup)
    var b = SimplePolygonMesh(copy=soup)
    _ = a.reorder(ElementOrder.SPATIAL)
    _ = b.reorder(ElementOrder.SPATIAL)
    assert_true(a.polygons == b.polygons)
    # All positions equal (no extent), and one not finite: still a
    # permutation
    var flat = SimplePolygonMesh(copy=soup)
    for ref p in flat.vertex_coordinates:
        p = Vector3(1, 1, 1)
    flat.vertex_coordinates[3] = Vector3(Float64.MAX * 2, 0, 0)
    _ = _check_reorder(flat, ElementOrder.SPATIAL)
    # No vertices at all
    var empty = SimplePolygonMesh()
    var r = empty.reorder(ElementOrder.RCM)
    assert_equal(len(r.new_vertex), 0)


def test_index_out_of_range_raises() raises:
    var soup = _grid(3, 3)
    soup.polygons[2][1] = 9
    var before = SimplePolygonMesh(copy=soup)
    with assert_raises(contains="out of range"):
        _ = soup.reorder(ElementOrder.SPATIAL)
    assert_true(soup.polygons == before.polygons)


def test_read_in_order() raises:
    var file = read_manifold_surface_mesh("tests/meshes/spot.ply")
    for order in [ElementOrder.SPATIAL, ElementOrder.RCM]:
        var geom = read_manifold_surface_mesh(
            "tests/meshes/spot.ply", order=order
        )
        assert_equal(geom.mesh().n_vertices(), file.mesh().n_vertices())
        assert_equal(geom.mesh().n_faces(), file.mesh().n_faces())
        assert_equal(geom.mesh().n_edges(), file.mesh().n_edges())
        var a0 = 0.0
        var a1 = 0.0
        var areas0 = compute_face_areas_from_positions(
            file.mesh(), file.vertex_positions()
        )
        var areas1 = compute_face_areas_from_positions(
            geom.mesh(), geom.vertex_positions()
        )
        for f in file.mesh().faces():
            a0 += areas0[f]
        for f in geom.mesh().faces():
            a1 += areas1[f]
        assert_almost_equal(a0, a1, atol=1e-12 * a0, rtol=0)
        # The faces come sorted by their lowest vertex
        var last = -1
        for f in geom.mesh().faces():
            var m = geom.mesh().n_vertices()
            for v in geom.mesh().adjacent_vertices(f):
                m = min(m, v.index())
            assert_true(m >= last)
            last = m


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
