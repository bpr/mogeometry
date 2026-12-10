# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's src/utilities/tri_tri_intersect.cpp and the
# declarations in include/geometrycentral/utilities/elementary_geometry.h
# (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and
# the geometry-central contributors); see NOTICE. That file is Tomas
# Moller's triangle-triangle test ("A Fast Triangle-Triangle Intersection
# Test", Journal of Graphics Tools 2(2), 1997; updated 2001 with the line of
# intersection), which geometry-central bundles.
# ===----------------------------------------------------------------------=== #
"""Intersects two triangles in space.

`tri_tri_intersection` decides whether two triangles meet, and if they do
and are not coplanar, returns the segment where they meet, by Moller's
interval test: each triangle's vertices are measured against the other's
plane, and the two triangles' intervals on the line where the planes meet
must overlap. Coplanar triangles are tested in two dimensions, projected
onto the axis plane where they have the largest area. Triangles are closed:
touching at a point or along an edge counts as meeting.

geometry-central ports the C code as is, which has three faults, fixed here:

- Outputs it never sets: where one triangle lies on one side of the other's
  plane, `coplanar` is never set, and the segment's ends are never set
  unless the triangles meet in a segment, so geometry-central returns stack
  garbage in them. Here `coplanar` is always set, and the ends are zero
  where there is no segment.
- An absolute tolerance: a vertex counts as on the other triangle's plane
  when its unnormalized plane distance (a length cubed) is below `1e-10`.
  Scaled by 2^-14, every one of 300 random pairs in the reference data
  is taken for coplanar, and geometry-central's answer changes; scaled by
  2^14, nothing is ever on a plane. Here the distance is compared with
  `1e-10` times the longest edge of either triangle, which is the same at
  unit size and makes the test invariant under scaling.
- One-sided coplanarity: only the first triangle's vertices all on the
  second's plane takes the coplanar path. When only the second triangle's
  vertices are on the first's plane (the second triangle much smaller, or
  thinner, than the first), the C code reads interval ends it never
  computed. Here either triangle on the other's plane makes them coplanar,
  tested with the larger triangle's normal.

Triangles without area (collinear or repeated vertices) are not handled,
as in geometry-central: the result is unspecified.

Examples:

```mojo
var r = tri_tri_intersection(
    Vector3(0.0, 0.0, 0.0), Vector3(2.0, 0.0, 0.0), Vector3(0.0, 2.0, 0.0),
    Vector3(0.5, 0.5, -1.0), Vector3(0.5, 0.5, 1.0), Vector3(1.0, 0.5, 1.0),
)
print(r.intersect, r.coplanar)  # True False
print(r.x_a, r.x_b)  # the segment in z = 0
```
"""

from mogeometry.utilities.vector3 import Vector3

comptime _EPSILON = 1e-10
"""A vertex is on the other triangle's plane when its distance from it is
below this times the longest edge of either triangle."""


@fieldwise_init
struct TriTriIntersectionResult3D(TrivialRegisterPassable):
    """Holds whether two triangles meet and where, as
    `tri_tri_intersection` returns it."""

    var x_a: Vector3
    """One end of the segment where the triangles meet; zero if they do
    not meet or are coplanar."""
    var x_b: Vector3
    """The other end; equal to `x_a` where the triangles touch at a
    point."""
    var intersect: Bool
    """Whether the triangles meet (touching counts)."""
    var coplanar: Bool
    """Whether the triangles lie in one plane, within the tolerance;
    their meeting is then a region of the plane, with no segment."""


@fieldwise_init
struct _Interval(TrivialRegisterPassable):
    """A triangle's interval on the line where the planes meet: the two
    ends' projections and positions."""

    var t0: Float64
    var t1: Float64
    var point0: Vector3
    var point1: Vector3


def _isect2(
    vtx0: Vector3,
    vtx1: Vector3,
    vtx2: Vector3,
    vv0: Float64,
    vv1: Float64,
    vv2: Float64,
    d0: Float64,
    d1: Float64,
    d2: Float64,
) -> _Interval:
    """Returns where edges 01 and 02 cross the plane (`isect2`): vertex 0
    is alone on its side."""
    var tmp = d0 / (d0 - d1)
    var t0 = vv0 + (vv1 - vv0) * tmp
    var point0 = tmp * (vtx1 - vtx0) + vtx0
    tmp = d0 / (d0 - d2)
    var t1 = vv0 + (vv2 - vv0) * tmp
    var point1 = vtx0 + tmp * (vtx2 - vtx0)
    return _Interval(t0, t1, point0, point1)


def _compute_interval(
    vert0: Vector3,
    vert1: Vector3,
    vert2: Vector3,
    vv0: Float64,
    vv1: Float64,
    vv2: Float64,
    d0: Float64,
    d1: Float64,
    d2: Float64,
) -> _Interval:
    """Returns a triangle's interval (`compute_intervals_isectline`), given
    its vertices' signed plane distances, not all zero."""
    if d0 * d1 > 0.0:
        # vertices 0 and 1 on one side, 2 on the other or on the plane
        return _isect2(vert2, vert0, vert1, vv2, vv0, vv1, d2, d0, d1)
    if d0 * d2 > 0.0:
        return _isect2(vert1, vert0, vert2, vv1, vv0, vv2, d1, d0, d2)
    if d1 * d2 > 0.0 or d0 != 0.0:
        return _isect2(vert0, vert1, vert2, vv0, vv1, vv2, d0, d1, d2)
    if d1 != 0.0:
        return _isect2(vert1, vert0, vert2, vv1, vv0, vv2, d1, d0, d2)
    return _isect2(vert2, vert0, vert1, vv2, vv0, vv1, d2, d0, d1)


def _edge_against_tri_edges(
    v0: Vector3,
    v1: Vector3,
    u0: Vector3,
    u1: Vector3,
    u2: Vector3,
    i0: Int,
    i1: Int,
) -> Bool:
    """Returns whether edge `v0 v1` meets an edge of triangle `u`, projected
    on axes `i0, i1` (`EDGE_AGAINST_TRI_EDGES`, after Franklin Antonio's
    "Faster Line Segment Intersection", Graphics Gems III)."""
    var ax = v1[i0] - v0[i0]
    var ay = v1[i1] - v0[i1]

    def edge_edge(
        v0: Vector3,
        u0: Vector3,
        u1: Vector3,
        i0: Int,
        i1: Int,
        ax: Float64,
        ay: Float64,
    ) -> Bool:
        var bx = u0[i0] - u1[i0]
        var by = u0[i1] - u1[i1]
        var cx = v0[i0] - u0[i0]
        var cy = v0[i1] - u0[i1]
        var f = ay * bx - ax * by
        var d = by * cx - bx * cy
        if (f > 0.0 and d >= 0.0 and d <= f) or (
            f < 0.0 and d <= 0.0 and d >= f
        ):
            var e = ax * cy - ay * cx
            if f > 0.0:
                return e >= 0.0 and e <= f
            return e <= 0.0 and e >= f
        return False

    return (
        edge_edge(v0, u0, u1, i0, i1, ax, ay)
        or edge_edge(v0, u1, u2, i0, i1, ax, ay)
        or edge_edge(v0, u2, u0, i0, i1, ax, ay)
    )


def _point_in_tri(
    v0: Vector3, u0: Vector3, u1: Vector3, u2: Vector3, i0: Int, i1: Int
) -> Bool:
    """Returns whether `v0` is strictly inside triangle `u`, projected on
    axes `i0, i1` (`POINT_IN_TRI`)."""

    def side(
        v0: Vector3, ua: Vector3, ub: Vector3, i0: Int, i1: Int
    ) -> Float64:
        var a = ub[i1] - ua[i1]
        var b = -(ub[i0] - ua[i0])
        var c = -a * ua[i0] - b * ua[i1]
        return a * v0[i0] + b * v0[i1] + c

    var d0 = side(v0, u0, u1, i0, i1)
    var d1 = side(v0, u1, u2, i0, i1)
    var d2 = side(v0, u2, u0, i0, i1)
    return d0 * d1 > 0.0 and d0 * d2 > 0.0


def _coplanar_tri_tri(
    n: Vector3,
    v0: Vector3,
    v1: Vector3,
    v2: Vector3,
    u0: Vector3,
    u1: Vector3,
    u2: Vector3,
) -> Bool:
    """Returns whether two coplanar triangles meet (`coplanar_tri_tri`),
    given their plane's normal `n`."""
    # project onto the axis plane that maximizes the triangles' area
    var a0 = abs(n[0])
    var a1 = abs(n[1])
    var a2 = abs(n[2])
    var i0: Int
    var i1: Int
    if a0 > a1:
        if a0 > a2:
            i0 = 1  # a0 is greatest
            i1 = 2
        else:
            i0 = 0  # a2 is greatest
            i1 = 1
    elif a2 > a1:
        i0 = 0  # a2 is greatest
        i1 = 1
    else:
        i0 = 0  # a1 is greatest
        i1 = 2
    # every edge of the first triangle against the edges of the second
    if _edge_against_tri_edges(v0, v1, u0, u1, u2, i0, i1):
        return True
    if _edge_against_tri_edges(v1, v2, u0, u1, u2, i0, i1):
        return True
    if _edge_against_tri_edges(v2, v0, u0, u1, u2, i0, i1):
        return True
    # one triangle inside the other
    return _point_in_tri(v0, u0, u1, u2, i0, i1) or _point_in_tri(
        u0, v0, v1, v2, i0, i1
    )


def tri_tri_intersection(
    p_a: Vector3,
    p_b: Vector3,
    p_c: Vector3,
    q_a: Vector3,
    q_b: Vector3,
    q_c: Vector3,
) -> TriTriIntersectionResult3D:
    """Returns whether two triangles meet, and where.

    Triangles are closed: touching at a point or along an edge counts. If
    they meet and are not coplanar, they meet in a segment (a point where
    they touch at one), whose ends `x_a` and `x_b` the result holds.

    Args:
        p_a: The first triangle's first vertex.
        p_b: The first triangle's second vertex.
        p_c: The first triangle's third vertex.
        q_a: The second triangle's first vertex.
        q_b: The second triangle's second vertex.
        q_c: The second triangle's third vertex.

    Returns:
        Whether the triangles meet, whether they are coplanar, and the
        ends of the segment where they meet (zero where there is none). The
        result for a triangle without area is unspecified.
    """
    var zero = Vector3.zero()
    var no = TriTriIntersectionResult3D(zero, zero, False, False)
    var scale = max(
        max(max((p_b - p_a).norm(), (p_c - p_b).norm()), (p_a - p_c).norm()),
        max(max((q_b - q_a).norm(), (q_c - q_b).norm()), (q_a - q_c).norm()),
    )

    # the plane of p, and q's distances from it (times |n1|)
    var n1 = (p_b - p_a).cross(p_c - p_a)
    var d1 = -n1.dot(p_a)
    var du0 = n1.dot(q_a) + d1
    var du1 = n1.dot(q_b) + d1
    var du2 = n1.dot(q_c) + d1
    var tol1 = _EPSILON * n1.norm() * scale
    if abs(du0) < tol1:
        du0 = 0.0
    if abs(du1) < tol1:
        du1 = 0.0
    if abs(du2) < tol1:
        du2 = 0.0
    var du0du1 = du0 * du1
    var du0du2 = du0 * du2
    if du0du1 > 0.0 and du0du2 > 0.0:
        return no  # q on one side of p's plane

    # the plane of q, and p's distances from it
    var n2 = (q_b - q_a).cross(q_c - q_a)
    var d2 = -n2.dot(q_a)
    var dv0 = n2.dot(p_a) + d2
    var dv1 = n2.dot(p_b) + d2
    var dv2 = n2.dot(p_c) + d2
    var tol2 = _EPSILON * n2.norm() * scale
    if abs(dv0) < tol2:
        dv0 = 0.0
    if abs(dv1) < tol2:
        dv1 = 0.0
    if abs(dv2) < tol2:
        dv2 = 0.0
    var dv0dv1 = dv0 * dv1
    var dv0dv2 = dv0 * dv2
    if dv0dv1 > 0.0 and dv0dv2 > 0.0:
        return no  # p on one side of q's plane

    if (dv0 == 0.0 and dv1 == 0.0 and dv2 == 0.0) or (
        du0 == 0.0 and du1 == 0.0 and du2 == 0.0
    ):
        var n = n1 if n1.norm2() >= n2.norm2() else n2
        var hit = _coplanar_tri_tri(n, p_a, p_b, p_c, q_a, q_b, q_c)
        return TriTriIntersectionResult3D(zero, zero, hit, True)

    # the line where the planes meet; project on its largest axis
    var dir = n1.cross(n2)
    var largest = abs(dir[0])
    var index = 0
    if abs(dir[1]) > largest:
        largest = abs(dir[1])
        index = 1
    if abs(dir[2]) > largest:
        index = 2

    var a = _compute_interval(
        p_a, p_b, p_c, p_a[index], p_b[index], p_c[index], dv0, dv1, dv2
    )
    var b = _compute_interval(
        q_a, q_b, q_c, q_a[index], q_b[index], q_c[index], du0, du1, du2
    )
    # sort each interval, remembering whether its ends swapped
    var smallest1 = a.t0 > a.t1
    if smallest1:
        var t = a.t0
        a.t0 = a.t1
        a.t1 = t
    var smallest2 = b.t0 > b.t1
    if smallest2:
        var t = b.t0
        b.t0 = b.t1
        b.t1 = t
    if a.t1 < b.t0 or b.t1 < a.t0:
        return no

    # the overlap's ends: the later start, the earlier end
    var x_a: Vector3
    var x_b: Vector3
    if b.t0 < a.t0:
        x_a = a.point1 if smallest1 else a.point0
        if b.t1 < a.t1:
            x_b = b.point0 if smallest2 else b.point1
        else:
            x_b = a.point0 if smallest1 else a.point1
    else:
        x_a = b.point1 if smallest2 else b.point0
        if b.t1 > a.t1:
            x_b = a.point0 if smallest1 else a.point1
        else:
            x_b = b.point0 if smallest2 else b.point1
    return TriTriIntersectionResult3D(x_a, x_b, True, False)
