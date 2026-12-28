# Vector2, Vector3, Quaternion, elementary geometry, and the scalar helpers, against
# geometry-central: tests/data/utilities/reference.txt is written by
# tests/data/utilities/reference.cpp (`pixi run -e ref ref-data`), which
# calls geometry-central on random inputs. Hand-checked cases cover what
# random inputs do not reach (special values, degenerate input).

from std.collections import Dict
from std.math import cos, isnan, ldexp, nan, sin, sqrt
from std.memory import bitcast
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from mogeometry.errors import GeometryError
from mogeometry.utilities.scan import ByteReader

from mogeometry import (
    PI,
    Quaternion,
    RandomGenerator,
    Vector2,
    Vector3,
    clamp,
    discrete_cumulative,
    fmax,
    fmin,
    in_circle_test,
    layout_triangle_vertex,
    libm_exp,
    libm_pow,
    point_line_segment_distance,
    point_line_segment_nearest_location,
    ray_ray_intersection,
    ray_segment_intersection,
    regularize_angle,
    segment_segment_intersection,
    tet_fourth_point,
    tri_tri_intersection,
    triangle_area,
    triangle_is_valid,
    triangulate_polygon,
)

comptime REFERENCE = "tests/data/utilities/reference.txt"


# ===----------------------------------------------------------------------=== #
# Reading the reference data
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct Case(Copyable, Movable):
    """One line of reference data: inputs and geometry-central's outputs."""

    var name: String
    var inputs: List[Float64]
    var outputs: List[Float64]


def _bits_to_float(word: StringSpan) raises -> Float64:
    return bitcast[.float64](Int64(atol(word)))


def _cases(name: String) raises -> List[Case]:
    var out = List[Case]()
    with open(REFERENCE, "r") as f:
        for line in f.read().split("\n"):
            var words = List(line.split())
            if len(words) == 0 or words[0] != name:
                continue
            var inputs = List[Float64]()
            var outputs = List[Float64]()
            var seen_arrow = False
            for i in range(1, len(words)):
                if words[i] == "->":
                    seen_arrow = True
                elif seen_arrow:
                    outputs.append(_bits_to_float(words[i]))
                else:
                    inputs.append(_bits_to_float(words[i]))
            out.append(Case(String(name), inputs^, outputs^))
    if len(out) == 0:
        raise Error(t"no reference cases named {name}")
    return out^


struct Inputs:
    """Reads a case's inputs in order."""

    var values: List[Float64]
    var pos: Int

    def __init__(out self, values: List[Float64]):
        self.values = values.copy()
        self.pos = 0

    def f(mut self) -> Float64:
        self.pos += 1
        return self.values[self.pos - 1]

    def v2(mut self) -> Vector2:
        var x = self.f()
        return Vector2(x, self.f())

    def v3(mut self) -> Vector3:
        var x = self.f()
        var y = self.f()
        return Vector3(x, y, self.f())

    def q(mut self) -> Quaternion:
        var re = self.f()
        return Quaternion(re, self.v3())


struct Outputs:
    """Collects the port's outputs in the order the reference lists them."""

    var values: List[Float64]

    def __init__(out self):
        self.values = List[Float64]()

    def f(mut self, x: Float64):
        self.values.append(x)

    def b(mut self, x: Bool):
        self.values.append(1.0 if x else 0.0)

    def v2(mut self, v: Vector2):
        self.f(v.x)
        self.f(v.y)

    def v3(mut self, v: Vector3):
        self.f(v.x)
        self.f(v.y)
        self.f(v.z)

    def q(mut self, q: Quaternion):
        self.f(q.re)
        self.v3(q.im)


comptime EPS = 2.220446049250313e-16
"""Double precision machine epsilon, `2^-52`."""


def _compare(cases: List[Case], got: List[List[Float64]], ulps: Float64) raises:
    # every output within `ulps` roundoffs of geometry-central's, a
    # roundoff being EPS * max(1, |value|), and NaN matching NaN. Mojo
    # contracts a * b + c into fused multiply-adds where the reference
    # (built with -ffp-contract=off) rounds twice, so results differ in
    # the last bits, by more where the problem is ill-conditioned. The
    # worst case is found first and printed, so a pass shows the margin.
    # The driver keeps its random inputs well-conditioned, so the observed
    # worst is under 12 roundoffs; ill-conditioned input is tested by hand.
    var worst = 0.0
    var worst_k = 0
    var worst_i = 0
    for k in range(len(cases)):
        ref want = cases[k].outputs
        assert_equal(len(got[k]), len(want), cases[k].name)
        for i in range(len(want)):
            if isnan(want[i]) or isnan(got[k][i]):
                assert_true(
                    isnan(want[i]) and isnan(got[k][i]),
                    String(t"{cases[k].name} case {k} output {i}: NaN"),
                )
                continue
            if got[k][i] == want[i]:
                continue
            var err = abs(got[k][i] - want[i]) / (EPS * max(1.0, abs(want[i])))
            if err > worst:
                worst = err
                worst_k = k
                worst_i = i
    print("   ", cases[0].name, "worst difference in roundoffs:", worst)
    ref want = cases[worst_k].outputs[worst_i]
    assert_almost_equal(
        got[worst_k][worst_i],
        want,
        atol=ulps * EPS * max(1.0, abs(want)),
        rtol=0,
        msg=String(t"{cases[worst_k].name} case {worst_k} output {worst_i}"),
    )


# ===----------------------------------------------------------------------=== #
# Against geometry-central
# ===----------------------------------------------------------------------=== #


def test_vector3_matches_reference() raises:
    var cases = _cases("vector3")
    var got = List[List[Float64]]()
    for c in cases:
        var r = Inputs(c.inputs)
        var u = r.v3()
        var v = r.v3()
        var w = Outputs()
        w.f(u.norm())
        w.f(u.norm2())
        w.v3(u.normalize())
        w.v3(u.normalize_cutoff(1.5))
        w.v3(u.cross(v))
        w.f(u.dot(v))
        w.f(u.sum())
        w.f(u.angle(v))
        w.v3(u / 3.0)
        w.v3(3.0 * u - v)
        var q = u
        q /= 3.0
        w.v3(q)
        got.append(w.values.copy())
    _compare(cases, got, ulps=16)


def test_vector3_frames_match_reference() raises:
    var cases = _cases("vector3_frame")
    var got = List[List[Float64]]()
    for c in cases:
        var r = Inputs(c.inputs)
        var u = r.v3()
        var v = r.v3()
        var n = r.v3()
        var theta = r.f()
        var n_hat = r.v3()
        var w = Outputs()
        w.f(u.angle_in_plane(v, n))
        w.v3(u.rotate_around(n, theta))
        w.v3(u.remove_component(n_hat))
        got.append(w.values.copy())
    _compare(cases, got, ulps=16)


def test_tangent_basis_matches_reference() raises:
    var cases = _cases("vector3_tangent_basis")
    var got = List[List[Float64]]()
    for c in cases:
        var r = Inputs(c.inputs)
        var basis = r.v3().build_tangent_basis()
        var w = Outputs()
        w.v3(basis.basis_x)
        w.v3(basis.basis_y)
        got.append(w.values.copy())
    _compare(cases, got, ulps=16)


def test_vector2_matches_reference() raises:
    var cases = _cases("vector2")
    var got = List[List[Float64]]()
    for c in cases:
        var r = Inputs(c.inputs)
        var u = r.v2()
        var v = r.v2()
        var theta = r.f()
        var w = Outputs()
        w.v2(u * v)
        w.v2(u / v)
        w.v2(u.inv())
        w.f(u.norm())
        w.v2(u.normalize())
        w.v2(u.normalize_cutoff(1.5))
        w.f(u.arg())
        w.f(u.angle(v))
        w.f(u.oriented_angle(v))
        w.f(u.dot(v))
        w.f(u.cross(v))
        w.v2(u.rotate_cw(theta))
        w.v2(u.rotate_ccw(theta))
        w.v2(Vector2.from_angle(theta))
        w.v2(u / 3.0)
        got.append(w.values.copy())
    _compare(cases, got, ulps=16)


def test_vector2_pow_matches_reference() raises:
    var cases = _cases("vector2_pow")
    var got = List[List[Float64]]()
    for c in cases:
        var r = Inputs(c.inputs)
        var z = r.v2()
        var p = r.f()
        var q = r.v2()
        var w = Outputs()
        w.v2(z.pow(p))
        w.v2(z.pow(q))
        got.append(w.values.copy())
    # exp(e) multiplies the error in e by |e| (up to ~9 here)
    _compare(cases, got, ulps=32)


def test_regularize_angle_matches_reference() raises:
    var cases = _cases("regularize_angle")
    var got = List[List[Float64]]()
    for c in cases:
        var w = Outputs()
        w.f(regularize_angle(c.inputs[0]))
        got.append(w.values.copy())
    _compare(cases, got, ulps=16)


def test_triangles_match_reference() raises:
    var cases = _cases("triangle")
    var got = List[List[Float64]]()
    for c in cases:
        var r = Inputs(c.inputs)
        var p_a = r.v2()
        var p_b = r.v2()
        var l_ab = r.f()
        var l_bc = r.f()
        var l_ca = r.f()
        var w = Outputs()
        w.f(triangle_area(l_ab, l_bc, l_ca))
        w.b(triangle_is_valid(l_ab, l_bc, l_ca))
        w.b(triangle_is_valid(l_ab, l_bc, l_ca, 0.1))
        w.v2(layout_triangle_vertex(p_a, p_b, l_bc, l_ca))
        got.append(w.values.copy())
    _compare(cases, got, ulps=16)


def test_segments_match_reference() raises:
    var cases = _cases("segments2")
    var got = List[List[Float64]]()
    for c in cases:
        var r = Inputs(c.inputs)
        var p = r.v2()
        var a = r.v2()
        var b = r.v2()
        var d = r.v2()
        var s = segment_segment_intersection(p, a, b, d)
        var ray = ray_segment_intersection(p, a, b, d)
        var rr = ray_ray_intersection(p, a, b, d)
        var w = Outputs()
        w.f(point_line_segment_distance(p, a, b))
        w.f(s.t_a)
        w.f(s.t_b)
        w.b(s.hit)
        w.f(ray.t_ray)
        w.f(ray.t_line)
        w.f(rr.t_ray1)
        w.f(rr.t_ray2)
        w.b(in_circle_test(a, b, d, p))
        got.append(w.values.copy())
    _compare(cases, got, ulps=16)


def test_space_matches_reference() raises:
    var cases = _cases("space3")
    var got = List[List[Float64]]()
    for c in cases:
        var r = Inputs(c.inputs)
        var p = r.v3()
        var a = r.v3()
        var b = r.v3()
        var d = r.v3()
        var l_ad = r.f()
        var l_bd = r.f()
        var l_cd = r.f()
        var w = Outputs()
        w.f(point_line_segment_nearest_location(p, a, b))
        w.f(point_line_segment_distance(p, a, b))
        w.v3(tet_fourth_point(a, b, d, l_ad, l_bd, l_cd))
        got.append(w.values.copy())
    _compare(cases, got, ulps=16)


def test_quaternion_matches_reference() raises:
    var cases = _cases("quaternion")
    var got = List[List[Float64]]()
    for c in cases:
        var r = Inputs(c.inputs)
        var q = r.q()
        var p = r.q()
        var s = r.f()
        var w = Outputs()
        w.q(q + p)
        w.q(q - p)
        w.q(-q)
        w.q(q * s)
        w.q(s * q)
        w.q(q / s)
        w.q(q * p)
        w.q(p * q)
        w.q(q.bar())
        w.q(q.conjugate())
        w.q(q.inv())
        w.f(q.norm())
        w.f(q.norm2())
        w.q(q.unit())
        var u = q
        u += p
        w.q(u)
        u += s
        w.q(u)
        u -= q
        w.q(u)
        u -= s
        w.q(u)
        u *= s
        w.q(u)
        u /= s
        w.q(u)
        u *= q
        w.q(u)
        u.normalize()
        w.q(u)
        var m = q.to_matrix()
        for i in range(4):
            for j in range(4):
                w.f(m[i][j])
        for i in range(4):
            w.f(q[i])
        got.append(w.values.copy())
    _compare(cases, got, ulps=16)


def test_quaternion_slerp_matches_reference() raises:
    # the port takes the angle from atan2 of the chords, geometry-central
    # from acos of the dot product, which the driver keeps well-conditioned
    var cases = _cases("quaternion_slerp")
    var got = List[List[Float64]]()
    for c in cases:
        var r = Inputs(c.inputs)
        var q = r.q()
        var p = r.q()
        var t = r.f()
        var w = Outputs()
        w.q(q.slerp(p, t))
        got.append(w.values.copy())
    _compare(cases, got, ulps=16)


# ===----------------------------------------------------------------------=== #
# Special values and degenerate input
# ===----------------------------------------------------------------------=== #


def test_vector3_basics() raises:
    var v = Vector3(1, 2, 3)
    assert_equal(v[0], 1)
    assert_equal(v[2], 3)
    v[1] = 5
    assert_true(v == Vector3(1, 5, 3))
    assert_true(v != Vector3(1, 2, 3))
    assert_true(Vector3.zero() == Vector3.constant(0))
    assert_true(-v + v == Vector3.zero())
    assert_equal(String(Vector3(1, -2, 0.5)), "<1.0, -2.0, 0.5>")
    assert_true(v.is_finite() and v.is_defined())
    assert_false(Vector3.infinity().is_finite())
    assert_true(Vector3.infinity().is_defined())
    assert_false(Vector3.undefined().is_defined())
    var w = Vector3(1, 2, 3)
    w += Vector3(1, 1, 1)
    w -= Vector3(0, 1, 0)
    w *= 2.0
    assert_true(w == Vector3(4, 4, 8))


def test_vector3_normalize_cutoff_keeps_short_vectors() raises:
    var short = Vector3(0.1, 0.2, 0.2)  # length 0.3
    assert_true(short.normalize_cutoff(0.5) == short)
    assert_almost_equal(
        short.normalize_cutoff(0.1).norm(), 1, atol=4 * EPS, rtol=0
    )
    # the zero vector: NaNs from normalize, itself from normalize_cutoff
    assert_false(Vector3.zero().normalize().is_defined())
    assert_true(Vector3.zero().normalize_cutoff() == Vector3.zero())


def test_vector3_componentwise() raises:
    var nan = Vector3.undefined().x
    var u = Vector3(1, nan, -3)
    var v = Vector3(2, 0, -4)
    assert_true(u.componentwise_min(v) == Vector3(1, 0, -4))
    assert_true(u.componentwise_max(v) == Vector3(2, 0, -3))
    var c = Vector3(-5, 0.5, 9).clamp(Vector3.constant(0), Vector3.constant(1))
    assert_true(c == Vector3(0, 0.5, 1))
    assert_equal(Vector3(1, 2, 3).sum(), 6)


def test_tangent_basis_is_orthonormal() raises:
    # both branches: along x (test vector y) and elsewhere (test vector x)
    var normals: List[Vector3] = [Vector3(3, 0.1, -0.2), Vector3(0.2, -1, 2)]
    for n in normals:
        var b = n.build_tangent_basis()
        var n_hat = n.unit()
        assert_almost_equal(b.basis_x.norm(), 1, atol=2 * EPS, rtol=0)
        assert_almost_equal(b.basis_y.norm(), 1, atol=2 * EPS, rtol=0)
        assert_almost_equal(b.basis_x.dot(b.basis_y), 0, atol=2 * EPS, rtol=0)
        assert_almost_equal(b.basis_x.dot(n_hat), 0, atol=2 * EPS, rtol=0)
        var z = b.basis_x.cross(b.basis_y)
        for i in range(3):
            assert_almost_equal(z[i], n_hat[i], atol=4 * EPS, rtol=0)


def test_rotate_around() raises:
    # a quarter turn about z takes x to y; a vector along the axis stays
    var r = Vector3(1, 0, 0).rotate_around(Vector3(0, 0, 2), PI / 2)
    assert_almost_equal(r.x, 0, atol=2 * EPS, rtol=0)
    assert_almost_equal(r.y, 1, atol=2 * EPS, rtol=0)
    assert_equal(r.z, 0)
    assert_true(
        Vector3(0, 0, 3).rotate_around(Vector3(0, 0, 1), 1.0)
        == Vector3(0, 0, 3)
    )


def _assert_quaternion_near(
    got: Quaternion, want: Quaternion, tol: Float64, msg: String = ""
) raises:
    for i in range(4):
        assert_almost_equal(
            got[i], want[i], atol=tol, rtol=0, msg=String(t"{msg} [{i}]")
        )


def test_quaternion_basics() raises:
    var q = Quaternion(1, 2, 3, 4)
    assert_equal(q.re, 1)
    assert_true(q.im == Vector3(2, 3, 4))
    assert_equal(q[0], 1)
    assert_equal(q[3], 4)
    q[0] = -1
    q[2] = 7
    assert_true(q == Quaternion(-1, Vector3(2, 7, 4)))
    assert_true(q != Quaternion(1, 2, 3, 4))
    assert_true(Quaternion(2.5) == Quaternion(2.5, 0, 0, 0))
    assert_true(Quaternion(Vector3(1, 2, 3)) == Quaternion(0, 1, 2, 3))
    assert_true(Quaternion.zero() == Quaternion(0, 0, 0, 0))
    assert_true(Quaternion.identity() == Quaternion(1.0))
    assert_equal(String(Quaternion(1, -2, 0.5, 3)), "( 1.0, <-2.0, 0.5, 3.0> )")
    # norm and norm2 of a quaternion with exact squares
    assert_equal(Quaternion(1, 2, 2, 4).norm(), 5)
    assert_equal(Quaternion(1, 2, 2, 4).norm2(), 25)
    assert_true(Quaternion(1, 2, 3, 4).bar() == Quaternion(1, -2, -3, -4))
    assert_true(
        Quaternion(1, 2, 3, 4).conjugate() == Quaternion(1, 2, 3, 4).bar()
    )
    # / multiplies the imaginary part by the reciprocal; /= divides
    var d = Quaternion(3, 3, 3, 3)
    assert_true(d / 3.0 == Quaternion(1, Vector3(3, 3, 3) / 3.0))
    d /= 3.0
    assert_true(d == Quaternion(1, 1, 1, 1))
    d += 2.0
    d -= Quaternion(0, 1, 1, 1)
    assert_true(d == Quaternion(3, 0, 0, 0))


def test_quaternion_units_multiply_as_hamilton() raises:
    # i^2 = j^2 = k^2 = ijk = -1, ij = k = -ji, jk = i, ki = j
    var one = Quaternion.identity()
    var i = Quaternion(0, 1, 0, 0)
    var j = Quaternion(0, 0, 1, 0)
    var k = Quaternion(0, 0, 0, 1)
    assert_true(i * i == -one)
    assert_true(j * j == -one)
    assert_true(k * k == -one)
    assert_true(i * j * k == -one)
    assert_true(i * j == k)
    assert_true(j * i == -k)
    assert_true(j * k == i)
    assert_true(k * i == j)
    assert_true(one * Quaternion(1, 2, 3, 4) == Quaternion(1, 2, 3, 4))
    var q = Quaternion(1, 2, 3, 4)
    q *= i
    assert_true(q == Quaternion(1, 2, 3, 4) * i)


def test_quaternion_algebra() raises:
    var rng = RandomGenerator(7)
    for _ in range(50):
        var q = Quaternion(
            rng.uniform_real(-2, 2),
            rng.uniform_real(-2, 2),
            rng.uniform_real(-2, 2),
            rng.uniform_real(-2, 2),
        )
        var p = Quaternion(
            rng.uniform_real(-2, 2),
            rng.uniform_real(-2, 2),
            rng.uniform_real(-2, 2),
            rng.uniform_real(-2, 2),
        )
        var r = Quaternion(
            rng.uniform_real(-2, 2),
            rng.uniform_real(-2, 2),
            rng.uniform_real(-2, 2),
            rng.uniform_real(-2, 2),
        )
        # associative, the norm multiplicative, conjugation reversing
        _assert_quaternion_near((q * p) * r, q * (p * r), 64 * EPS)
        assert_almost_equal(
            (q * p).norm(), q.norm() * p.norm(), atol=32 * EPS, rtol=0
        )
        _assert_quaternion_near((q * p).bar(), p.bar() * q.bar(), 16 * EPS)
        # q q^-1 = q^-1 q = 1, q bar(q) = |q|^2
        _assert_quaternion_near(q * q.inv(), Quaternion.identity(), 8 * EPS)
        _assert_quaternion_near(q.inv() * q, Quaternion.identity(), 8 * EPS)
        _assert_quaternion_near(q * q.bar(), Quaternion(q.norm2()), 32 * EPS)
        assert_almost_equal(q.unit().norm(), 1, atol=4 * EPS, rtol=0)
        var n = q
        n.normalize()
        assert_almost_equal(n.norm(), 1, atol=4 * EPS, rtol=0)
        # the matrix multiplies on the left
        var m = q.to_matrix()
        var qp = q * p
        for row in range(4):
            var e = 0.0
            for col in range(4):
                e += m[row][col] * p[col]
            assert_almost_equal(e, qp[row], atol=32 * EPS, rtol=0)


def test_quaternion_rotates_vectors() raises:
    # (cos(theta / 2), sin(theta / 2) axis) v its conjugate rotates v by
    # theta about the axis, as Vector3.rotate_around does
    var rng = RandomGenerator(11)
    for _ in range(50):
        var axis = Vector3(
            rng.uniform_real(-1, 1),
            rng.uniform_real(-1, 1),
            rng.uniform_real(-1, 1),
        )
        var v = Vector3(
            rng.uniform_real(-2, 2),
            rng.uniform_real(-2, 2),
            rng.uniform_real(-2, 2),
        )
        var theta = rng.uniform_real(-7, 7)
        var q = Quaternion(cos(theta / 2), sin(theta / 2) * axis.unit())
        var r = q * Quaternion(v) * q.bar()
        var want = v.rotate_around(axis, theta)
        assert_almost_equal(r.re, 0, atol=16 * EPS, rtol=0)
        for i in range(3):
            assert_almost_equal(r.im[i], want[i], atol=32 * EPS, rtol=0)
        # rotations compose by multiplication: twice q is 2 theta
        var r2 = (q * q) * Quaternion(v) * (q * q).bar()
        var want2 = v.rotate_around(axis, 2 * theta)
        for i in range(3):
            assert_almost_equal(r2.im[i], want2[i], atol=64 * EPS, rtol=0)


def test_quaternion_slerp() raises:
    var i = Quaternion(0, 1, 0, 0)
    var j = Quaternion(0, 0, 1, 0)
    # the ends, and constant speed along a quarter circle
    _assert_quaternion_near(i.slerp(j, 0), i, 2 * EPS)
    _assert_quaternion_near(i.slerp(j, 1), j, 2 * EPS)
    for k in range(11):
        var t = Float64(k) / 10
        var a = t * PI / 2
        _assert_quaternion_near(
            i.slerp(j, t), Quaternion(0, cos(a), sin(a), 0), 4 * EPS
        )
    # the length interpolated linearly, the direction on the arc
    var s = (2.0 * i).slerp(4.0 * j, 0.5)
    assert_almost_equal(s.norm(), 3, atol=4 * EPS, rtol=0)
    _assert_quaternion_near(
        s, 3.0 * Quaternion(0, sqrt(0.5), sqrt(0.5), 0), 8 * EPS
    )
    # equal directions: the direction kept (geometry-central: 0 / 0)
    var q = Quaternion(1, 2, 3, 4)
    _assert_quaternion_near(q.slerp(2.0 * q, 0.25), 1.25 * q, 8 * EPS)
    _assert_quaternion_near(q.slerp(q, 0.7), q, 4 * EPS)
    # nearly equal directions, 1e-9 apart: the arc's midpoint (their dot
    # product rounds to 1, so geometry-central's acos gives 0 and 0 / 0)
    var e = 1e-9
    var p0 = Quaternion(1, 0, 0, 0)
    var p1 = Quaternion(cos(e), sin(e), 0, 0)
    _assert_quaternion_near(
        p0.slerp(p1, 0.5), Quaternion(cos(e / 2), sin(e / 2), 0, 0), 2 * EPS
    )
    # a zero end: the linear interpolation
    assert_true(Quaternion.zero().slerp(q, 0.5) == 0.5 * q)
    assert_true(q.slerp(Quaternion.zero(), 0.25) == 0.75 * q)
    # opposite directions: no arc is singled out
    var o = q.slerp(-2.0 * q, 0.5)
    for c in range(4):
        assert_true(isnan(o[c]))


def test_vector2_complex_arithmetic() raises:
    var i = Vector2(0, 1)
    assert_true(i * i == Vector2(-1, 0))
    assert_true(Vector2(1, 2) * Vector2(3, 4) == Vector2(-5, 10))
    assert_true(Vector2(-5, 10) / Vector2(3, 4) == Vector2(1, 2))
    assert_true(Vector2(0, 2).inv() == Vector2(0, -0.5))
    assert_true(Vector2(1, 2).conj() == Vector2(1, -2))
    assert_true(Vector2(1, 2).rotate90() == i * Vector2(1, 2))
    var z = Vector2(1, 2)
    z *= Vector2(3, 4)
    assert_true(z == Vector2(-5, 10))
    z /= Vector2(3, 4)
    assert_true(z == Vector2(1, 2))
    z *= 2.0
    assert_true(z == Vector2(2, 4))
    assert_true(
        Vector2.from_complex(Vector2(3, -1).to_complex()) == Vector2(3, -1)
    )
    assert_true(Vector2(1, 0).cross3(Vector2(0, 1)) == Vector3(0, 0, 1))
    assert_equal(String(Vector2(1, -2)), "<1.0, -2.0>")


def test_vector2_pow_branches() raises:
    # a positive real base takes the real pow: exact for exact results
    assert_true(Vector2(4, 0).pow(0.5) == Vector2(2, 0))
    assert_true(Vector2(2, 0).pow(-2.0) == Vector2(0.25, 0))
    # the principal square root of -1 is i
    var r = Vector2(-1, 0).pow(0.5)
    assert_almost_equal(r.x, 0, atol=EPS, rtol=0)
    assert_almost_equal(r.y, 1, atol=EPS, rtol=0)
    # i^i = exp(-pi/2), real
    var ii = Vector2(0, 1).pow(Vector2(0, 1))
    assert_almost_equal(ii.x, 0.20787957635076193, atol=2 * EPS, rtol=0)
    assert_almost_equal(ii.y, 0, atol=EPS, rtol=0)


def test_vector2_angles() raises:
    assert_almost_equal(
        Vector2(1, 0).oriented_angle(Vector2(0, 1)), PI / 2, atol=EPS, rtol=0
    )
    assert_almost_equal(
        Vector2(0, 1).oriented_angle(Vector2(1, 0)), -PI / 2, atol=EPS, rtol=0
    )
    assert_almost_equal(
        Vector2(1, 0).angle(Vector2(-1, 0)), PI, atol=EPS, rtol=0
    )
    # parallel vectors: the cosine of unit vectors rounds to within an ulp
    # of 1, and acos's slope there is infinite, so the angle is only good
    # to sqrt(2 eps) ~ 2e-8; the clamp keeps a cosine past 1 from giving NaN
    var pairs: List[Vector3] = [
        Vector3(0.1, 0.3, 0.7),
        Vector3(1, 1, 0),
        Vector3(3, -7, 2),
        Vector3(0.3, 0.3, 0.3),
    ]
    for v in pairs:
        var a3 = v.angle(v * 3.0)
        assert_false(isnan(a3))
        assert_almost_equal(a3, 0, atol=sqrt(4 * EPS), rtol=0)
        var w = Vector2(v.x, v.y)
        var a2 = w.angle(w * 3.0)
        assert_false(isnan(a2))
        assert_almost_equal(a2, 0, atol=sqrt(4 * EPS), rtol=0)
    var r = Vector2(1, 0).rotate_ccw(PI / 2)
    assert_almost_equal(r.x, 0, atol=EPS, rtol=0)
    assert_almost_equal(r.y, 1, atol=EPS, rtol=0)


def test_scalar_helpers() raises:
    var nan = Vector3.undefined().x
    assert_equal(clamp(5, 0, 1), 1)
    assert_equal(clamp(-5, 0, 1), 0)
    assert_true(isnan(clamp(nan, 0, 1)))
    assert_equal(regularize_angle(2 * PI), 0)
    assert_almost_equal(
        regularize_angle(-PI / 2), 3 * PI / 2, atol=4 * EPS, rtol=0
    )
    # libm's pow is correctly rounded here; Mojo's ** is not
    assert_equal(libm_pow(2, 0.5), sqrt(2.0))
    assert_equal(libm_exp(0), 1)
    assert_equal(fmin(nan, 2), 2)
    assert_equal(fmax(1, nan), 1)


def test_triangle_degenerate() raises:
    assert_equal(triangle_area(3, 4, 5), 6)
    # lengths that violate the triangle inequality give area 0
    assert_equal(triangle_area(1, 1, 3), 0)
    assert_false(triangle_is_valid(1, 1, 3))
    assert_true(triangle_is_valid(1, 1, 2.05, tolerance=0.1))
    # the 3-4-5 triangle, counterclockwise
    var c = layout_triangle_vertex(Vector2(0, 0), Vector2(3, 0), 4, 5)
    assert_true(c == Vector2(3, 4))


def test_segments_degenerate() raises:
    # a degenerate segment is a point
    assert_equal(
        point_line_segment_distance(
            Vector2(3, 4), Vector2(0, 0), Vector2(0, 0)
        ),
        5,
    )
    assert_equal(
        point_line_segment_nearest_location(
            Vector3(1, 1, 1), Vector3(0, 0, 0), Vector3(0, 0, 0)
        ),
        0,
    )
    # beyond an end, the distance is to that end
    assert_equal(
        point_line_segment_distance(
            Vector3(5, 0, 0), Vector3(0, 0, 0), Vector3(1, 0, 0)
        ),
        4,
    )
    # crossing diagonals of the unit square
    var s = segment_segment_intersection(
        Vector2(0, 0), Vector2(1, 1), Vector2(0, 1), Vector2(1, 0)
    )
    assert_equal(s.t_a, 0.5)
    assert_equal(s.t_b, 0.5)
    assert_true(s.hit)
    var miss = segment_segment_intersection(
        Vector2(0, 0), Vector2(1, 1), Vector2(3, 0), Vector2(3, 1)
    )
    assert_false(miss.hit)
    # parallel lines: no crossing, an infinite or NaN parameter, no hit
    var par = ray_segment_intersection(
        Vector2(0, 0), Vector2(1, 0), Vector2(0, 1), Vector2(1, 1)
    )
    assert_false(Vector2(par.t_ray, 0).is_finite())
    var rr = ray_ray_intersection(
        Vector2(0, 0), Vector2(1, 0), Vector2(0, 1), Vector2(2, 0)
    )
    assert_false(Vector2(rr.t_ray1, rr.t_ray2).is_finite())


def test_in_circle() raises:
    var a = Vector2(1, 0)
    var b = Vector2(0, 1)
    var c = Vector2(-1, 0)
    assert_true(in_circle_test(a, b, c, Vector2(0.1, -0.2)))
    assert_false(in_circle_test(a, b, c, Vector2(0, -1.5)))
    # clockwise triangles flip the sign
    assert_false(in_circle_test(c, b, a, Vector2(0.1, -0.2)))


def test_tet_fourth_point() raises:
    # the corner of the unit cube's corner tetrahedron, on geometry-central's
    # "positive" side, which is -z for this base
    var d = tet_fourth_point(
        Vector3(0, 0, 0),
        Vector3(1, 0, 0),
        Vector3(0, 1, 0),
        1,
        sqrt(2.0),
        sqrt(2.0),
    )
    assert_almost_equal(d.x, 0, atol=2 * EPS, rtol=0)
    assert_almost_equal(d.y, 0, atol=2 * EPS, rtol=0)
    assert_almost_equal(d.z, -1, atol=2 * EPS, rtol=0)
    # lengths that admit no tetrahedron put d in the base's plane
    var flat = tet_fourth_point(
        Vector3(0, 0, 0), Vector3(1, 0, 0), Vector3(0, 1, 0), 0.1, 2, 2
    )
    assert_equal(flat.z, 0)


# ===----------------------------------------------------------------------=== #
# Random numbers
# ===----------------------------------------------------------------------=== #


# ===----------------------------------------------------------------------=== #
# Triangle-triangle intersection
# ===----------------------------------------------------------------------=== #


def _tri_tri_outputs(c: Case) raises -> List[Float64]:
    """The port's outputs for a tri_tri case, in the reference's form:
    where geometry-central leaves `coplanar` or the ends unset (-1, NaN),
    the port's must be False or zero, and are written as unset."""
    var r = Inputs(c.inputs)
    var p_a = r.v3()
    var p_b = r.v3()
    var p_c = r.v3()
    var q_a = r.v3()
    var q_b = r.v3()
    var q_c = r.v3()
    var res = tri_tri_intersection(p_a, p_b, p_c, q_a, q_b, q_c)
    var w = Outputs()
    w.b(res.intersect)
    if c.outputs[1] == -1.0:
        assert_false(res.coplanar, "coplanar where geometry-central is not")
        w.f(-1.0)
    else:
        w.b(res.coplanar)
    if isnan(c.outputs[2]):
        assert_true(res.x_a == Vector3.zero() and res.x_b == Vector3.zero())
        for _ in range(6):
            w.f(nan[.float64]())
    else:
        w.v3(res.x_a)
        w.v3(res.x_b)
    return w.values.copy()


def test_tri_tri_matches_reference() raises:
    # random, well-conditioned pairs: the flags exactly, the segment's ends
    # in roundoffs (each a crossing of an edge with a plane)
    var cases = _cases("tri_tri")
    var got = List[List[Float64]]()
    for c in cases:
        got.append(_tri_tri_outputs(c))
    _compare(cases, got, ulps=16)


def test_tri_tri_exact_matches_reference() raises:
    # coordinates in eighths, so every plane distance is exact: coplanar
    # pairs, shared vertices and edges, vertices on the other's plane
    var cases = _cases("tri_tri_exact")
    var got = List[List[Float64]]()
    for c in cases:
        got.append(_tri_tri_outputs(c))
    _compare(cases, got, ulps=16)


def test_tri_tri_scale_invariant() raises:
    # geometry-central's absolute tolerance takes every pair scaled by
    # 2^-14 for coplanar (the reference records how many answers change);
    # the port's answers scale exactly, by any power of two
    for c in _cases("tri_tri_scale"):
        if c.inputs[0] < 1.0:
            assert_equal(c.outputs[0], c.outputs[1])
        else:
            assert_equal(c.outputs[0], 0.0)
    var cases = _cases("tri_tri")
    for k in range(len(cases)):
        var r = Inputs(cases[k].inputs)
        var v = List[Vector3]()
        for _ in range(6):
            v.append(r.v3())
        var base = tri_tri_intersection(v[0], v[1], v[2], v[3], v[4], v[5])
        for e in [-40, -14, 14, 40]:
            var s = ldexp(1.0, Int32(e))
            var res = tri_tri_intersection(
                v[0] * s, v[1] * s, v[2] * s, v[3] * s, v[4] * s, v[5] * s
            )
            var at = String("case ", k, " scale 2^", e)
            assert_equal(res.intersect, base.intersect, at)
            assert_equal(res.coplanar, base.coplanar, at)
            assert_true(res.x_a == base.x_a * s, at)
            assert_true(res.x_b == base.x_b * s, at)


def _assert_segment(
    got_a: Vector3, got_b: Vector3, a: Vector3, b: Vector3, tol: Float64
) raises:
    """The segment `got_a got_b` is `a b`, either way round."""
    var same = (got_a - a).norm() <= tol and (got_b - b).norm() <= tol
    var swapped = (got_a - b).norm() <= tol and (got_b - a).norm() <= tol
    assert_true(same or swapped, String(t"{got_a} {got_b} is not {a} {b}"))


def test_tri_tri_segments() raises:
    # a vertical triangle through a horizontal one
    var p_a = Vector3(0.0, 0.0, 0.0)
    var p_b = Vector3(2.0, 0.0, 0.0)
    var p_c = Vector3(0.0, 2.0, 0.0)
    var r = tri_tri_intersection(
        p_a,
        p_b,
        p_c,
        Vector3(0.5, 0.5, -1.0),
        Vector3(0.5, 0.5, 1.0),
        Vector3(1.0, 0.5, 1.0),
    )
    assert_true(r.intersect)
    assert_false(r.coplanar)
    _assert_segment(
        r.x_a, r.x_b, Vector3(0.5, 0.5, 0.0), Vector3(0.75, 0.5, 0.0), 1e-15
    )
    # the order of the triangles, and of their vertices, does not matter
    var s = tri_tri_intersection(
        Vector3(1.0, 0.5, 1.0),
        Vector3(0.5, 0.5, -1.0),
        Vector3(0.5, 0.5, 1.0),
        p_b,
        p_c,
        p_a,
    )
    assert_true(s.intersect)
    _assert_segment(
        s.x_a, s.x_b, Vector3(0.5, 0.5, 0.0), Vector3(0.75, 0.5, 0.0), 1e-15
    )
    # clipped by both: a wide vertical triangle across the corner at p_b
    r = tri_tri_intersection(
        p_a,
        p_b,
        p_c,
        Vector3(1.0, -5.0, -1.0),
        Vector3(1.0, 5.0, -1.0),
        Vector3(1.0, 0.0, 3.0),
    )
    assert_true(r.intersect)
    _assert_segment(
        r.x_a, r.x_b, Vector3(1.0, 0.0, 0.0), Vector3(1.0, 1.0, 0.0), 1e-15
    )
    # touching at a vertex: a point; touching along an edge: the edge
    r = tri_tri_intersection(
        p_a,
        p_b,
        p_c,
        Vector3(0.5, 0.5, 0.0),
        Vector3(0.5, 0.0, 1.0),
        Vector3(0.0, 0.5, 1.0),
    )
    assert_true(r.intersect)
    _assert_segment(
        r.x_a, r.x_b, Vector3(0.5, 0.5, 0.0), Vector3(0.5, 0.5, 0.0), 0.0
    )
    r = tri_tri_intersection(p_a, p_b, p_c, p_b, p_a, Vector3(0.5, 0.5, 1.0))
    assert_true(r.intersect)
    _assert_segment(r.x_a, r.x_b, p_a, p_b, 0.0)
    # just apart, above the plane or beside the triangle
    r = tri_tri_intersection(
        p_a,
        p_b,
        p_c,
        Vector3(0.5, 0.5, 1e-9),
        Vector3(0.5, 0.0, 1.0),
        Vector3(0.0, 0.5, 1.0),
    )
    assert_false(r.intersect)
    assert_false(r.coplanar)
    assert_true(r.x_a == Vector3.zero() and r.x_b == Vector3.zero())
    r = tri_tri_intersection(
        p_a,
        p_b,
        p_c,
        Vector3(1.5, 1.5, -1.0),
        Vector3(1.5, 1.5, 1.0),
        Vector3(2.0, 2.0, 0.0),
    )
    assert_false(r.intersect)


def test_tri_tri_coplanar() raises:
    var p_a = Vector3(0.0, 0.0, 1.0)
    var p_b = Vector3(2.0, 0.0, 1.0)
    var p_c = Vector3(0.0, 2.0, 1.0)

    def at(x: Float64, y: Float64) -> Vector3:
        return Vector3(x, y, 1.0)

    # overlapping, one inside the other (both ways), sharing an edge from
    # the other side, touching at a vertex, apart
    var cases: List[List[Vector3]] = [
        [at(1.0, 1.0), at(3.0, 0.0), at(3.0, 2.0)],
        [at(0.2, 0.2), at(0.6, 0.2), at(0.2, 0.6)],
        [at(-1.0, -1.0), at(5.0, -1.0), at(-1.0, 5.0)],
        [p_a, p_b, at(1.0, -1.0)],
        [p_b, at(3.0, 0.0), at(3.0, 1.0)],
        [at(1.5, 1.5), at(3.0, 1.0), at(1.0, 3.0)],
    ]
    var want: List[Bool] = [True, True, True, True, True, False]
    for k in range(len(cases)):
        ref q = cases[k]
        var r = tri_tri_intersection(p_a, p_b, p_c, q[0], q[1], q[2])
        assert_true(r.coplanar, String(t"case {k}"))
        assert_equal(r.intersect, want[k], String(t"case {k}"))
        var s = tri_tri_intersection(q[0], q[1], q[2], p_a, p_b, p_c)
        assert_true(s.coplanar, String(t"swapped case {k}"))
        assert_equal(s.intersect, want[k], String(t"swapped case {k}"))
    # within the tolerance of a plane: a small triangle tilted by 1e-15
    var r = tri_tri_intersection(
        p_a,
        p_b,
        p_c,
        at(0.5, 0.5),
        at(0.6, 0.5) + Vector3(0.0, 0.0, 1e-16),
        at(0.5, 0.6),
    )
    assert_true(r.coplanar)
    assert_true(r.intersect)


def test_tri_tri_one_sided_plane() raises:
    # a large triangle tilted by 2e-7 through a small one: the large one's
    # vertices are within geometry-central's absolute tolerance of the
    # small one's plane, the small one's are not within it of the large
    # one's, and geometry-central reads interval ends it never computed.
    # Measured against the longest edge, neither is on the other's plane,
    # and the large plane crosses the small triangle along x = 0.303.
    var theta = 2e-7

    def q(x: Float64, y: Float64, theta: Float64) -> Vector3:
        return Vector3(x, y, theta * (x - 0.303))

    var p_a = Vector3(0.3, 0.3, 0.0)
    var p_b = Vector3(0.31, 0.3, 0.0)
    var p_c = Vector3(0.3, 0.31, 0.0)
    var r = tri_tri_intersection(
        p_a,
        p_b,
        p_c,
        q(-1.0, -1.0, theta),
        q(2.0, -1.0, theta),
        q(-1.0, 2.0, theta),
    )
    assert_true(r.intersect)
    assert_false(r.coplanar)
    _assert_segment(
        r.x_a,
        r.x_b,
        Vector3(0.303, 0.3, 0.0),
        Vector3(0.303, 0.307, 0.0),
        1e-12,
    )
    # the other way round: the small triangle's vertices all within the
    # tolerance of the large one's plane, but not the reverse; coplanar
    r = tri_tri_intersection(
        Vector3(0.0, 0.0, 0.0),
        Vector3(1.0, 0.0, 0.0),
        Vector3(0.0, 1.0, 0.0),
        Vector3(0.2, 0.2, 5e-11),
        Vector3(0.2001, 0.2, -5e-11),
        Vector3(0.2, 0.2001, 0.0),
    )
    assert_true(r.coplanar)
    assert_true(r.intersect)


def test_mt19937_matches_reference() raises:
    """`RandomGenerator` is `std::mt19937`: the first 20 outputs and the
    1021st, for four seeds."""
    for c in _cases("mt19937"):
        var g = RandomGenerator(UInt32(Int(c.inputs[0])))
        for k in range(20):
            assert_equal(Float64(g.next_u32()), c.outputs[k], String(k))
        for _ in range(1000):
            _ = g.next_u32()
        assert_equal(Float64(g.next_u32()), c.outputs[20])


def test_uniform_real_matches_reference() raises:
    """`uniform_real` draws libstdc++'s `uniform_real_distribution`
    (bit for bit but for a fused multiply-add: within a roundoff)."""
    for c in _cases("uniform_real"):
        var g = RandomGenerator(UInt32(Int(c.inputs[0])))
        for k in range(20):
            var x = g.uniform_real(c.inputs[1], c.inputs[2])
            assert_almost_equal(
                x,
                c.outputs[k],
                atol=2 * EPS * max(1.0, abs(c.outputs[k])),
                rtol=0,
            )


def test_random_index_matches_reference() raises:
    """`random_index` draws libstdc++'s `uniform_int_distribution`
    (Lemire's method), including sizes where it rejects."""
    for c in _cases("random_index"):
        var g = RandomGenerator(12345)
        var size = Int(c.inputs[0])
        for k in range(20):
            assert_equal(Float64(g.random_index(size)), c.outputs[k])


def test_discrete_matches_reference() raises:
    """`discrete` draws `std::discrete_distribution` (a single weight
    always gives 0)."""
    for c in _cases("discrete"):
        var g = RandomGenerator(9)
        var cp = discrete_cumulative(c.inputs)
        for k in range(20):
            assert_equal(Float64(g.discrete(cp)), c.outputs[k])


# ===----------------------------------------------------------------------=== #
# Polygon triangulation (not in geometry-central: exact answers)
# ===----------------------------------------------------------------------=== #


def _identity(n: Int) -> List[Int]:
    var out = List[Int](capacity=n)
    for i in range(n):
        out.append(i)
    return out^


def _planar(xy: List[Vector2]) -> List[Vector3]:
    var out = List[Vector3](capacity=len(xy))
    for p in xy:
        out.append(Vector3(p.x, p.y, 0.0))
    return out^


def _area_vector(points: List[Vector3], poly: List[Int]) -> Vector3:
    var a = Vector3.zero()
    var p0 = points[poly[0]]
    for i in range(2, len(poly)):
        a += (points[poly[i - 1]] - p0).cross(points[poly[i]] - p0)
    return 0.5 * a


def _check_cycle(n: Int, tris: List[Int], label: String) raises:
    """The triangles are a combinatorial disk bounded by the polygon: each
    of its edges once and in its direction, each other edge once each way.
    """
    assert_equal(len(tris), 3 * (n - 2), label)
    var count = Dict[Int, Int]()
    for t in range(0, len(tris), 3):
        for k in range(3):
            var a = tris[t + k]
            var b = tris[t + (k + 1) % 3]
            assert_true(a >= 0 and a < n and a != b, label)
            var key = a * n + b
            count[key] = count.get(key, 0) + 1
    for entry in count.items():
        var a = entry.key // n
        var b = entry.key % n
        assert_equal(entry.value, 1, String(t"{label}: edge {a} {b}"))
        if b != (a + 1) % n:
            # an interior edge: also there the other way round
            assert_true(
                b * n + a in count, String(t"{label}: diagonal {a} {b}")
            )
    for a in range(n):
        assert_true(a * n + (a + 1) % n in count, String(t"{label}: side {a}"))


def _check_cover(
    points: List[Vector3],
    poly: List[Int],
    tris: List[Int],
    label: String,
    tol: Float64 = 0.0,
) raises:
    """The triangles of a flat simple polygon turn its way and their areas
    sum to its area (so they cover it once)."""
    _check_cycle(len(poly), tris, label)
    var area = _area_vector(points, poly)
    var unit = area.unit()
    var total = 0.0
    for t in range(0, len(tris), 3):
        var a = points[poly[tris[t]]]
        var b = points[poly[tris[t + 1]]]
        var c = points[poly[tris[t + 2]]]
        var s = 0.5 * (b - a).cross(c - a).dot(unit)
        assert_true(s > 0.0, String(t"{label}: triangle {t // 3} {s}"))
        total += s
    assert_almost_equal(total, area.norm(), atol=tol, rtol=0, msg=label)


def _l_shape() -> List[Vector2]:
    return [
        Vector2(0, 0),
        Vector2(2, 0),
        Vector2(2, 1),
        Vector2(1, 1),
        Vector2(1, 2),
        Vector2(0, 2),
    ]


def _comb(teeth: Int) -> List[Vector2]:
    """A comb of `teeth` teeth, 1 wide and 2 tall, on a bar 1 tall,
    counterclockwise."""
    var k = teeth
    var out: List[Vector2] = [Vector2(0, 0), Vector2(Float64(2 * k - 1), 0)]
    for t in range(k - 1, -1, -1):
        out.append(Vector2(Float64(2 * t + 1), 3))
        out.append(Vector2(Float64(2 * t), 3))
        if t > 0:
            out.append(Vector2(Float64(2 * t), 1))
            out.append(Vector2(Float64(2 * t - 1), 1))
    return out^


def _rotated(poly: List[Int], start: Int) -> List[Int]:
    var out = List[Int](capacity=len(poly))
    for i in range(len(poly)):
        out.append(poly[(start + i) % len(poly)])
    return out^


def _reversed(poly: List[Int]) -> List[Int]:
    var out = poly.copy()
    out.reverse()
    return out^


def test_triangulate_convex_polygon_is_fan() raises:
    """A strictly convex polygon gets the fan from its first corner, in
    the plane and tilted in space, either way round."""
    for n in range(3, 13):
        var points = List[Vector3]()
        for i in range(n):
            var t = 2.0 * PI * Float64(i) / Float64(n)
            points.append(
                Vector3(cos(t), sin(t), 0.0).rotate_around(
                    Vector3(1.0, 2.0, 3.0), 0.3 * Float64(n)
                )
            )
        var fan = List[Int]()
        for i in range(2, n):
            fan.append(0)
            fan.append(i - 1)
            fan.append(i)
        var poly = _identity(n)
        assert_equal(triangulate_polygon(points, poly), fan, String(n))
        assert_equal(
            triangulate_polygon(points, _reversed(poly)), fan, String(n)
        )


def test_triangulate_nonconvex_polygons() raises:
    """L shapes from every corner, either way round, combs, and a square
    with corners in the middle of its sides are covered once; the L from
    beside its reflex corner is not a fan."""
    var l_points = _planar(_l_shape())
    var l_poly = _identity(6)
    for start in range(6):
        var poly = _rotated(l_poly, start)
        _check_cover(l_points, poly, triangulate_polygon(l_points, poly), "L")
        var rev = _reversed(poly)
        _check_cover(l_points, rev, triangulate_polygon(l_points, rev), "L")
    var want: List[Int] = [1, 2, 3, 1, 3, 4, 1, 4, 5, 1, 5, 0]
    assert_equal(triangulate_polygon(l_points, _rotated(l_poly, 2)), want)
    for teeth in range(1, 8):
        var points = _planar(_comb(teeth))
        var poly = _identity(len(points))
        for start in range(len(poly)):
            var p = _rotated(poly, start)
            _check_cover(
                points,
                p,
                triangulate_polygon(points, p),
                String("comb ", teeth),
            )
    # collinear corners: no triangle of no area
    var square = _planar(
        [
            Vector2(0, 0),
            Vector2(1, 0),
            Vector2(2, 0),
            Vector2(2, 1),
            Vector2(2, 2),
            Vector2(1, 2),
            Vector2(0, 2),
            Vector2(0, 1),
        ]
    )
    for start in range(8):
        var p = _rotated(_identity(8), start)
        _check_cover(square, p, triangulate_polygon(square, p), "square")


def test_triangulate_random_star_polygons() raises:
    """Random polygons star-shaped about the origin (radii from 0.1 to 1)
    are covered once."""
    var rng = RandomGenerator(17)
    for trial in range(200):
        var n = 4 + trial % 30
        var points = List[Vector3]()
        for i in range(n):
            var t = (
                2.0
                * PI
                * (Float64(i) + rng.uniform_real(0.0, 0.5))
                / Float64(n)
            )
            var r = rng.uniform_real(0.1, 1.0)
            points.append(Vector3(r * cos(t), r * sin(t), 0.0))
        var poly = _identity(n)
        _check_cover(
            points,
            poly,
            triangulate_polygon(points, poly),
            String("star ", trial),
            tol=1e-14,
        )


def test_triangulate_keyhole() raises:
    """A square with a square hole, joined by a slit (corners repeated at
    the same points), is covered once."""
    var points = _planar(
        [
            Vector2(0, 0),
            Vector2(4, 0),
            Vector2(4, 4),
            Vector2(0, 4),
            Vector2(0, 0),
            Vector2(1, 1),
            Vector2(1, 3),
            Vector2(3, 3),
            Vector2(3, 1),
            Vector2(1, 1),
        ]
    )
    for start in range(10):
        var poly = _rotated(_identity(10), start)
        var tris = triangulate_polygon(points, poly)
        _check_cover(points, poly, tris, String("keyhole ", start))


def test_triangulate_in_space() raises:
    """The comb in each coordinate plane, either way round, and tilted, is
    covered once with its triangles turning its way; the triangulation of
    each coordinate plane's comb is the same."""
    var xy = _comb(4)
    var n = len(xy)
    var first = triangulate_polygon(_planar(xy), _identity(n))
    for axis in range(3):
        for flip in range(2):
            var points = List[Vector3]()
            for p in xy:
                var c = Vector3.zero()
                c[(axis + 1) % 3] = p.x
                c[(axis + 2) % 3] = p.y
                c[axis] = 5.0
                points.append(c)
            var poly = _identity(n)
            if flip == 1:
                poly = _reversed(poly)
            var tris = triangulate_polygon(points, poly)
            _check_cover(points, poly, tris, String("axis ", axis))
            if flip == 0:
                assert_equal(tris, first)
    var tilted = List[Vector3]()
    for p in xy:
        tilted.append(
            Vector3(p.x, p.y, 0.0).rotate_around(Vector3(1.0, -2.0, 0.5), 1.1)
            + Vector3(3.0, 4.0, 5.0)
        )
    var poly = _identity(n)
    _check_cover(
        tilted, poly, triangulate_polygon(tilted, poly), "tilted", tol=1e-13
    )
    # a bent face: still n - 2 triangles bounded by its sides
    var bent = _planar(xy)
    for i in range(n):
        bent[i].z = 0.1 * xy[i].x * xy[i].y
    _check_cycle(n, triangulate_polygon(bent, poly), "bent")


def test_triangulate_scale_invariant() raises:
    """Scaling by a power of two changes nothing."""
    var xy = _comb(5)
    var poly = _identity(len(xy))
    var want = triangulate_polygon(_planar(xy), poly)
    for e in [-60, -20, 20, 60]:
        var points = List[Vector3]()
        for p in xy:
            points.append(
                ldexp(1.0, Int32(e)) * Vector3(p.x + 0.3, p.y - 0.7, 1.0)
            )
        assert_equal(triangulate_polygon(points, poly), want, String(e))


def test_triangulate_degenerate() raises:
    """Collinear or non-finite corners get the fan; a self-crossing polygon
    still gets `n - 2` triangles bounded by its sides; too few corners or an
    index out of range raise."""
    var fan: List[Int] = [0, 1, 2, 0, 2, 3]
    var line = _planar(
        [Vector2(0, 0), Vector2(1, 0), Vector2(2, 0), Vector2(3, 0)]
    )
    assert_equal(triangulate_polygon(line, _identity(4)), fan)
    var bad = _planar(_l_shape())
    bad[3].x = nan[.float64]()
    var fan6 = List[Int]()
    for i in range(2, 6):
        fan6.append(0)
        fan6.append(i - 1)
        fan6.append(i)
    assert_equal(triangulate_polygon(bad, _identity(6)), fan6)
    # a bow tie's area vector is zero: the fan
    var bow = _planar(
        [Vector2(0, 0), Vector2(2, 2), Vector2(2, 0), Vector2(0, 2)]
    )
    assert_equal(triangulate_polygon(bow, _identity(4)), fan)
    # a pentagram and a figure eight with lobes of different sizes
    var star = List[Vector3]()
    for i in range(5):
        var t = 2.0 * PI * Float64(2 * i) / 5.0
        star.append(Vector3(cos(t), sin(t), 0.0))
    _check_cycle(5, triangulate_polygon(star, _identity(5)), "pentagram")
    var eight = _planar(
        [
            Vector2(0, 0),
            Vector2(3, 3),
            Vector2(3, 0),
            Vector2(0, 3),
            Vector2(-1, 2),
            Vector2(-1, 1),
        ]
    )
    _check_cycle(6, triangulate_polygon(eight, _identity(6)), "eight")
    var two: List[Int] = [0, 1]
    with assert_raises(check=lambda (e: GeometryError): e.kind == .shape):
        _ = triangulate_polygon(line, two)
    var out: List[Int] = [0, 1, 2, 4]
    with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
        _ = triangulate_polygon(line, out)
    var negative: List[Int] = [0, 1, 2, -1]
    with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
        _ = triangulate_polygon(line, negative)


def test_byte_reader_checks_offsets() raises:
    """`is_text()` and `digits()` refuse offsets that are not a range of the
    data."""
    var r = ByteReader(List("12 34".as_bytes()), "test")
    assert_true(r.is_text(0, 2, "12"))
    assert_equal(r.digits(3, 5).value(), 34)
    assert_false(r.is_text(-2, 0, "12"))
    assert_false(r.is_text(4, 6, "4x"))
    assert_false(r.is_text(3, 1, ""))
    assert_false(Bool(r.digits(-3, 2)))
    assert_false(Bool(r.digits(3, 9)))
    assert_false(Bool(r.digits(4, 2)))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
