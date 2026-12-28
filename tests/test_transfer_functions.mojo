# ===----------------------------------------------------------------------=== #
# mogeometry: tests of transferring functions between an input mesh and an
# intrinsic triangulation, against geometry-central (the `transfer` queries of
# tests/data/integer_coordinates_intrinsic_triangulation/) and exact answers.
# ===----------------------------------------------------------------------=== #

from std.math import cos, sin, sqrt
from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

from molina import CSRMatrix

from mogeometry import (
    AttributeTransfer,
    EdgeData,
    EdgeLengthGeometry,
    IntegerCoordinatesIntrinsicTriangulation,
    ManifoldSurfaceMesh,
    SignpostIntrinsicTriangulation,
    TransferMethod,
    Vector3,
    VertexData,
    VertexPositionGeometry,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
    transfer_a_to_b,
    transfer_b_to_a,
)

comptime REFERENCE = (
    "tests/data/integer_coordinates_intrinsic_triangulation/reference.txt"
)
comptime EPS = 2.220446049250313e-16
comptime TOLERANCE = 4096
"""Roundoffs of the largest value: the L2 transfers are solves (Cholesky
here, LU in geometry-central) of well-conditioned mass systems (observed
849)."""


def _bits(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


def _words(line: StringSpan) -> List[String]:
    var out = List[String]()
    for w in line.split(" "):
        out.append(String(w))
    return out^


def _compare(
    mesh: ManifoldSurfaceMesh,
    got: VertexData[Float64],
    words: List[String],
    label: String,
) raises -> Float64:
    """Compares values at the live vertices, in index order; returns the
    difference in roundoffs of the largest value."""
    assert_equal(atol(words[1]), mesh.n_vertices(), label)
    var scale = 0.0
    for k in range(mesh.n_vertices()):
        scale = max(scale, abs(_bits(words[2 + k])))
    var worst = 0.0
    var k = 0
    for v in mesh.vertices():
        var r = abs(got[v] - _bits(words[2 + k])) / (EPS * max(scale, 1.0))
        worst = max(worst, r)
        k += 1
    if worst > TOLERANCE:
        raise Error(t"{label}: off by {worst} roundoffs")
    return worst


def test_matches_geometry_central() raises:
    var text: String
    with open(REFERENCE, "r") as f:
        text = f.read()
    var lines = text.splitlines()
    var i = 0
    var worst = 0.0
    var n_queries = 0
    var faces = List[List[Int]]()
    var lengths_words = List[String]()
    var name = String()
    while i < len(lines):
        var w = _words(lines[i])
        i += 1
        match w[0]:
            case "mesh":
                name = w[1]
                faces = List[List[Int]]()
            case "faces" if len(faces) == 0 and len(w) == 2:
                for _ in range(atol(w[1])):
                    var x = _words(lines[i])
                    i += 1
                    faces.append([atol(x[1]), atol(x[2]), atol(x[3])])
            case "lengths":
                lengths_words = w.copy()
            case "query" if w[1] == "transfer":
                var label = String(name, " transfer")
                var mesh = ManifoldSurfaceMesh(faces)
                var lengths = EdgeData[Float64](mesh, 0.0)
                for k in range(atol(lengths_words[1])):
                    lengths[mesh.edge(k)] = _bits(lengths_words[2 + k])
                var input = EdgeLengthGeometry(mesh^, lengths^)
                var pw = _words(lines[i])
                i += 1
                var ps = List[Vector3]()
                for k in range(atol(pw[1])):
                    ps.append(
                        Vector3(
                            _bits(pw[2 + 3 * k]),
                            _bits(pw[3 + 3 * k]),
                            _bits(pw[4 + 3 * k]),
                        )
                    )
                var geom_a = make_manifold_surface_mesh_and_geometry(faces, ps)
                var f = VertexData[Float64](geom_a.mesh(), 0.0)
                var g = VertexData[Float64](geom_a.mesh(), 0.0)
                for v in geom_a.mesh().vertices():
                    var p = geom_a.vertex_positions()[v]
                    f[v] = sin(2.0 * p.x) + p.y * p.z
                    g[v] = cos(3.0 * p.y) + p.x
                var tri = IntegerCoordinatesIntrinsicTriangulation(input)
                _ = tri.delaunay_refine()
                var g_b = tri.sample_from_input(g)
                var t = AttributeTransfer(tri)
                ref cs = tri.common_subdivision()
                var by_positions = AttributeTransfer(cs, geom_a)
                while True:
                    var x = _words(lines[i])
                    i += 1
                    if x[0] == "done":
                        break
                    var ql = String(label, " ", x[0])
                    match x[0]:
                        case "a_to_b_pointwise":
                            worst = max(
                                worst,
                                _compare(
                                    tri.mesh(),
                                    t.transfer_a_to_b(
                                        f, TransferMethod.POINTWISE
                                    ),
                                    x,
                                    ql,
                                ),
                            )
                        case "a_to_b_l2":
                            worst = max(
                                worst,
                                _compare(
                                    tri.mesh(),
                                    t.transfer_a_to_b(f, TransferMethod.L2),
                                    x,
                                    ql,
                                ),
                            )
                        case "b_to_a_pointwise":
                            worst = max(
                                worst,
                                _compare(
                                    geom_a.mesh(),
                                    t.transfer_b_to_a(
                                        g_b, TransferMethod.POINTWISE
                                    ),
                                    x,
                                    ql,
                                ),
                            )
                        case "b_to_a_l2":
                            worst = max(
                                worst,
                                _compare(
                                    geom_a.mesh(),
                                    t.transfer_b_to_a(g_b, TransferMethod.L2),
                                    x,
                                    ql,
                                ),
                            )
                        case "a_to_b_l2_positions":
                            worst = max(
                                worst,
                                _compare(
                                    tri.mesh(),
                                    by_positions.transfer_a_to_b(
                                        f, TransferMethod.L2
                                    ),
                                    x,
                                    ql,
                                ),
                            )
                        case "b_to_a_l2_positions":
                            worst = max(
                                worst,
                                _compare(
                                    geom_a.mesh(),
                                    by_positions.transfer_b_to_a(
                                        g_b, TransferMethod.L2
                                    ),
                                    x,
                                    ql,
                                ),
                            )
                        case _:
                            raise Error(t"unknown transfer line {x[0]}")
                n_queries += 1
            case _:
                pass
    print("worst:", worst, "roundoffs over", n_queries, "meshes")
    assert_equal(n_queries, 4)


def _flat_grid(n: Int) raises -> VertexPositionGeometry:
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(n):
            var x = Float64(i) / Float64(n - 1)
            var y = Float64(j) / Float64(n - 1)
            if 0 < i < n - 1:
                x += (
                    0.3
                    * sin(7.1 * Float64(i) + 3.3 * Float64(j))
                    / Float64(n - 1)
                )
            if 0 < j < n - 1:
                y += (
                    0.3
                    * cos(5.3 * Float64(i) + 2.9 * Float64(j))
                    / Float64(n - 1)
                )
            ps.append(Vector3(x, y, 0.0))
    for i in range(n - 1):
        for j in range(n - 1):
            var a = i * n + j
            faces.append([a, a + n, a + n + 1])
            faces.append([a, a + n + 1, a + 1])
    return make_manifold_surface_mesh_and_geometry(faces, ps)


def test_linear_functions_transfer_exactly() raises:
    # on a flat mesh a linear function is linear on both meshes, so every
    # transfer reproduces it, with either triangulation
    var geom = _flat_grid(7)
    var f = VertexData[Float64](geom.mesh(), 0.0)
    for v in geom.mesh().vertices():
        var p = geom.vertex_positions()[v]
        f[v] = 0.7 * p.x - 1.3 * p.y + 0.25
    var ic = IntegerCoordinatesIntrinsicTriangulation(geom)
    _ = ic.delaunay_refine(30.0, 0.1)
    var sp = SignpostIntrinsicTriangulation(geom)
    _ = sp.delaunay_refine(30.0, 0.1)
    for which in range(2):
        var t = AttributeTransfer(ic) if which == 0 else AttributeTransfer(sp)
        var expected_b = ic.sample_from_input(
            f
        ) if which == 0 else sp.sample_from_input(f)
        for method in [TransferMethod.POINTWISE, TransferMethod.L2]:
            var on_b = t.transfer_a_to_b(f, method)
            ref mesh_b = t.cs.mesh_b
            for v in mesh_b.vertices():
                assert_almost_equal(on_b[v], expected_b[v], atol=1e-12, rtol=0)
            var back = t.transfer_b_to_a(on_b, method)
            for v in geom.mesh().vertices():
                assert_almost_equal(back[v], f[v], atol=1e-12, rtol=0)


def test_l2_beats_pointwise() raises:
    # geometry-central's FunctionTransfer: from B to A, the L2 transfer is
    # closer (in the subdivision's mass norm) than the pointwise one, and
    # solves its system
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var tri = IntegerCoordinatesIntrinsicTriangulation(geom)
    _ = tri.delaunay_refine()
    var t = AttributeTransfer(tri)
    var data_b = VertexData[Float64](t.cs.mesh_b, 0.0)
    var k = 0
    for v in t.cs.mesh_b.vertices():
        data_b[v] = sin(1.7 * Float64(k)) + 0.3 * cos(0.37 * Float64(k * k))
        k += 1
    var pointwise = t.transfer_b_to_a(data_b, TransferMethod.POINTWISE)
    var l2 = t.transfer_b_to_a(data_b, TransferMethod.L2)
    var xb = _vector(t.cs.mesh_b, data_b)
    var truth = _matvec(t.p_b, xb)
    var err_pw = _mass_norm2(
        t.m_cs_galerkin,
        _minus(_matvec(t.p_a, _vector(t.cs.mesh_a, pointwise)), truth),
    )
    var err_l2 = _mass_norm2(
        t.m_cs_galerkin, _minus(_matvec(t.p_a, _vector(t.cs.mesh_a, l2)), truth)
    )
    assert_true(err_l2 <= err_pw, String(t"{err_l2} > {err_pw}"))
    var m = t.construct_b_to_a_matrices()
    var r = _minus(_matvec(m.lhs, _vector(t.cs.mesh_a, l2)), _matvec(m.rhs, xb))
    var norm = 0.0
    for x in r:
        norm += x * x
    assert_true(sqrt(norm) < 1e-12, String(t"residual {sqrt(norm)}"))


def test_one_off_functions_and_constants() raises:
    var geom = read_manifold_surface_mesh("tests/meshes/bob_small.ply")
    var tri = SignpostIntrinsicTriangulation(geom)
    _ = tri.delaunay_refine()
    var ones = VertexData[Float64](geom.mesh(), 1.0)
    var on_b = transfer_a_to_b(tri, ones, TransferMethod.L2)
    for v in tri.mesh().vertices():
        assert_almost_equal(on_b[v], 1.0, atol=1e-12, rtol=0)
    var back = transfer_b_to_a(tri, on_b, TransferMethod.L2)
    for v in geom.mesh().vertices():
        assert_almost_equal(back[v], 1.0, atol=1e-12, rtol=0)


def _vector(mesh: ManifoldSurfaceMesh, x: VertexData[Float64]) -> List[Float64]:
    var out = List[Float64]()
    for v in mesh.vertices():
        out.append(x[v])
    return out^


def _matvec(m: CSRMatrix, x: List[Float64]) -> List[Float64]:
    var coo = m.to_coo()
    var y = List[Float64](length=m.num_rows(), fill=0.0)
    for k in range(len(coo.values)):
        y[coo.rows[k]] += coo.values[k] * x[coo.cols[k]]
    return y^


def _minus(a: List[Float64], b: List[Float64]) -> List[Float64]:
    var out = List[Float64]()
    for k in range(len(a)):
        out.append(a[k] - b[k])
    return out^


def _mass_norm2(m: CSRMatrix, x: List[Float64]) -> Float64:
    var mx = _matvec(m, x)
    var s = 0.0
    for k in range(len(x)):
        s += x[k] * mx[k]
    return s


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
