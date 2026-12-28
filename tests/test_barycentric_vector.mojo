# ===----------------------------------------------------------------------=== #
# mogeometry: tests of BarycentricVector against the 3D vectors they stand
# for on an embedded mesh (geometry-central has no tests of its own).
# ===----------------------------------------------------------------------=== #

from std.math import cos, sin
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from mogeometry import (
    BarycentricVector,
    BarycentricVectorType,
    Face,
    PI,
    Quantity,
    SurfacePoint,
    Vector2,
    Vector3,
    VertexPositionGeometry,
    read_manifold_surface_mesh,
)
from mogeometry.errors import GeometryError

comptime EPS = 2.220446049250313e-16


def _geometry() raises -> VertexPositionGeometry:
    return read_manifold_surface_mesh("tests/meshes/bob_small.ply")


def _in_3d(
    geom: VertexPositionGeometry, v: BarycentricVector
) raises -> Vector3:
    """Returns the 3D vector a barycentric vector stands for."""
    ref mesh = geom.mesh()
    ref p = geom.vertex_positions()
    comptime T = BarycentricVectorType
    if v.type == T.FACE:
        var out = Vector3.zero()
        var k = 0
        for he in mesh.adjacent_halfedges(v.face):
            out += v.face_coords[k] * p[mesh.vertex(he)]
            k += 1
        return out
    if v.type == T.EDGE:
        return (
            v.edge_coords.x * p[mesh.first_vertex(v.edge)]
            + v.edge_coords.y * p[mesh.second_vertex(v.edge)]
        )
    return Vector3.zero()


def _face_vector(f: Face, a: Float64, b: Float64) -> BarycentricVector:
    return BarycentricVector(f, Vector3(a, b, -a - b))


def _close(x: Vector3, y: Vector3, scale: Float64) -> Bool:
    return (x - y).norm() <= 64 * EPS * scale


def test_lengths_inner_products_and_rotations() raises:
    """In every face, for a few vectors: the length and inner product
    from the edge lengths are the 3D ones; a quarter turn is the face
    normal crossed with the vector; a turn by any angle is the 3D
    rotation about the normal."""
    var geom = _geometry()
    geom.require[Quantity.FACE_NORMALS]()
    geom.require[Quantity.EDGE_LENGTHS]()
    ref mesh = geom.mesh()
    ref lengths = geom.edge_lengths()
    var worst = 0.0
    for f in mesh.faces():
        var n = geom.face_normals()[f]
        var u = _face_vector(f, 0.3, -0.7)
        var w = _face_vector(f, -0.25, 0.1)
        var u3 = _in_3d(geom, u)
        var w3 = _in_3d(geom, w)
        var s = u3.norm()
        assert_true(abs(u.norm(mesh, lengths) - s) <= 64 * EPS * s)
        assert_true(
            abs(u.dot(mesh, lengths, w) - u3.dot(w3))
            <= 64 * EPS * s * w3.norm()
        )
        assert_true(
            _close(_in_3d(geom, u.rotate90(mesh, lengths)), n.cross(u3), s)
        )
        for angle in [0.4, 2.0, -1.1, PI]:
            var expected = cos(angle) * u3 + sin(angle) * n.cross(u3)
            var got = _in_3d(geom, u.rotate(mesh, lengths, angle))
            worst = max(worst, (got - expected).norm() / (EPS * s))
    # the turn by an angle goes through the area from the lengths (Heron),
    # which cancels in thin triangles: observed 327 roundoffs
    assert_true(worst <= 1024, String(worst))
    # the geometry-taking forms agree
    var f0 = mesh.face(7)
    var u = _face_vector(f0, 0.5, 0.2)
    assert_equal(u.norm(geom), u.norm(mesh, lengths))
    assert_equal(u.norm2(geom), u.norm2(mesh, lengths))
    assert_true(u.rotate90(geom) == u.rotate90(mesh, lengths))
    assert_true(u.rotate(geom, 1.0) == u.rotate(mesh, lengths, 1.0))
    assert_equal(u.dot(geom, u), u.dot(mesh, lengths, u))


def test_vectors_between_points() raises:
    """The vector between two points is the difference of their 3D
    positions, at a vertex, along an edge, or in a face; along a
    halfedge, tail to tip."""
    var geom = _geometry()
    ref mesh = geom.mesh()
    ref p = geom.vertex_positions()
    var he = mesh.halfedge(mesh.face(11))
    var f = mesh.face(he)
    var a = mesh.vertex(he)
    var b = mesh.tip_vertex(he)
    var same = BarycentricVector.between(mesh, SurfacePoint(a), SurfacePoint(a))
    assert_true(same.type == BarycentricVectorType.VERTEX)
    var ab = BarycentricVector.between(mesh, SurfacePoint(a), SurfacePoint(b))
    assert_true(ab.type == BarycentricVectorType.EDGE)
    assert_true(_close(_in_3d(geom, ab), p[b] - p[a], 1.0))
    var on_edge = SurfacePoint.along_halfedge(mesh, he, 0.25)
    var ae = BarycentricVector.between(mesh, SurfacePoint(a), on_edge)
    assert_true(ae.type == BarycentricVectorType.EDGE)
    assert_true(_close(_in_3d(geom, ae), 0.25 * (p[b] - p[a]), 1.0))
    var inside = SurfacePoint(f, Vector3(0.2, 0.3, 0.5))
    var ai = BarycentricVector.between(mesh, SurfacePoint(a), inside)
    assert_true(ai.type == BarycentricVectorType.FACE)
    var c = mesh.vertex(mesh.next(mesh.next(he)))
    var expected = 0.2 * p[a] + 0.3 * p[b] + 0.5 * p[c] - p[a]
    assert_true(_close(_in_3d(geom, ai), expected, 1.0))
    var along = BarycentricVector.along_halfedge(mesh, he, f)
    assert_true(_close(_in_3d(geom, along), p[b] - p[a], 1.0))
    var back = BarycentricVector.along_halfedge(mesh, mesh.twin(he), f)
    assert_true(_close(_in_3d(geom, back), p[a] - p[b], 1.0))


def test_conversions_and_sums() raises:
    """An edge vector in either of its faces, a vertex vector in any face
    at the vertex, and sums on a shared edge or face, all keep the 3D
    vector."""
    var geom = _geometry()
    ref mesh = geom.mesh()
    var e = mesh.edge(25)
    var v = BarycentricVector(e, Vector2(-0.4, 0.4))
    var v3 = _in_3d(geom, v)
    for f in mesh.adjacent_faces(e):
        assert_true(_close(_in_3d(geom, v.in_face(mesh, f)), v3, 1.0))
    assert_true(_close(_in_3d(geom, v.in_some_face(mesh)), v3, 1.0))
    var a = mesh.first_vertex(e)
    var z = BarycentricVector(a)
    var ze = z.in_edge(mesh, e)
    assert_true(ze.type == BarycentricVectorType.EDGE)
    assert_equal(ze.edge_coords.x, 0.0)
    for f in mesh.adjacent_faces(a):
        assert_true(z.in_face(mesh, f).face_coords == Vector3.zero())
    var w = BarycentricVector(e, Vector2(0.1, -0.1))
    var s = v.add(mesh, w)
    assert_true(s.type == BarycentricVectorType.EDGE)
    assert_true(_close(_in_3d(geom, s), v3 + _in_3d(geom, w), 1.0))
    var f = mesh.face(mesh.halfedge(e))
    var u = _face_vector(f, 0.3, 0.1)
    var t = v.sub(mesh, u)
    assert_true(t.type == BarycentricVectorType.FACE)
    assert_true(_close(_in_3d(geom, t), v3 - _in_3d(geom, u), 1.0))
    # scaling
    assert_true(_close(_in_3d(geom, 2.0 * v), 2.0 * v3, 2.0))
    assert_true(_close(_in_3d(geom, -v / 4.0), -0.25 * v3, 1.0))
    # an edge vector's quarter turn: in the face on its left
    var r = v.rotate90(geom)
    assert_true(r.type == BarycentricVectorType.FACE)
    assert_true(abs(r.dot(geom, v.in_face(mesh, r.face))) < 1e-15)
    # a half turn keeps an edge vector on its edge
    var h = v.rotate(geom, PI)
    assert_true(h.type == BarycentricVectorType.EDGE)
    assert_true(h.edge_coords == -v.edge_coords)
    # displacements
    var off = BarycentricVector(f, Vector3(1.0, 2.0, 3.0))
    var fixed = off.normalized_displacement()
    assert_equal(fixed.face_coords.sum(), 0.0)
    off.normalize_displacement()
    assert_true(off == fixed)
    fixed.validate()


def test_barycentric_vector_errors() raises:
    var geom = _geometry()
    ref mesh = geom.mesh()
    var a = mesh.vertex(0)
    var far = mesh.vertex(200)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
        _ = BarycentricVector.between(mesh, SurfacePoint(a), SurfacePoint(far))
    var f = mesh.face(0)
    var he_far = mesh.halfedge(mesh.face(150))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
        _ = BarycentricVector.along_halfedge(mesh, he_far, f)
    var u = _face_vector(f, 0.1, 0.2)
    with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
        _ = u.in_face(mesh, mesh.face(150))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
        _ = u.in_edge(mesh, mesh.edge(0))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
        _ = u.add(mesh, _face_vector(mesh.face(150), 0.1, 0.2))
    with assert_raises(check=lambda (e: GeometryError): e.kind == .value):
        BarycentricVector(f, Vector3(1.0, 0.0, 0.0)).validate()
    with assert_raises(check=lambda (e: GeometryError): e.kind == .index):
        BarycentricVector().validate()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
