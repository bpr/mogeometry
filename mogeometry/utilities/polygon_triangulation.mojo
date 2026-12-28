# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Not in geometry-central, which splits every polygon into a fan.
# ===----------------------------------------------------------------------=== #
"""Splits polygons in space into triangles by ear clipping.

geometry-central triangulates a polygon as a fan around its first vertex,
which is right only for a convex polygon: the fan of an L-shaped face
covers part of the plane twice and some of the face not at all.
`triangulate_polygon` clips ears instead (ElGindy, Everett, and
Toussaint; Eberly's "Triangulation by Ear Clipping" describes the method
used here), so the triangles of a simple polygon cover it exactly. It
tries the corners in the fan's order, so a strictly convex polygon, and
any polygon whose fan is a triangulation of it, still gets
geometry-central's fan.

The polygon is projected onto the coordinate plane most nearly
perpendicular to its area vector (the sum of its fan triangles' normals,
Newell's normal), by dropping that coordinate, so the projected
coordinates are the input's, unrounded, and a polygon scaled by a power
of two is triangulated the same way. A corner is an ear when it turns
left there (strictly: a corner between two collinear edges is not an
ear) and no corner of the remaining polygon that does not turn left lies
in or on its triangle, but for corners at the same point as one of the
triangle's (a polygon that touches itself, or a face folded in space so
two corners project to one point).

Input that is not a simple polygon (one that crosses itself, or one
that is not flat enough to project without crossing) may run out of
ears. Then the corner whose triangle is the best shaped of those turning
left (the largest area over the sum of its squared sides) is clipped
anyway, or, when no corner turns left, the one turning right least, so
every polygon of `n` corners gives `n - 2` triangles, and they have the
polygon's edges and corners. A polygon whose area vector is zero or not
finite (its corners collinear, or not finite) gets the fan.

Examples:

```mojo
# an L-shaped hexagon starting at (2, 1), next to its reflex corner (1, 1):
# its fan from corner 0 would overlap itself
var points: List[Vector3] = [
    Vector3(0, 0, 0), Vector3(2, 0, 0), Vector3(2, 1, 0),
    Vector3(1, 1, 0), Vector3(1, 2, 0), Vector3(0, 2, 0),
]
var corners: List[Int] = [2, 3, 4, 5, 0, 1]
print(triangulate_polygon(points, corners))
# [1, 2, 3, 1, 3, 4, 1, 4, 5, 1, 5, 0]: a fan from the reflex corner
```
"""

from std.math import abs

from mogeometry.errors import GeometryError
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


def _orient(a: Vector2, b: Vector2, c: Vector2) -> Float64:
    """Returns twice the signed area of the triangle `a`, `b`, `c`: positive
    when it turns left."""
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)


def _in_triangle(a: Vector2, b: Vector2, c: Vector2, p: Vector2) -> Bool:
    """Returns whether `p` lies in or on the triangle `a`, `b`, `c`, which
    turns left."""
    return (
        _orient(a, b, p) >= 0.0
        and _orient(b, c, p) >= 0.0
        and _orient(c, a, p) >= 0.0
    )


def _shape(a: Vector2, b: Vector2, c: Vector2) -> Float64:
    """Returns the triangle's signed area over the sum of its squared
    sides (scale invariant; at most `sqrt(3) / 12`, for an equilateral
    triangle)."""
    var sides = (b - a).norm2() + (c - b).norm2() + (a - c).norm2()
    if sides == 0.0:
        return 0.0
    return _orient(a, b, c) / sides


def triangulate_polygon(
    positions: List[Vector3], polygon: List[Int]
) raises GeometryError -> List[Int]:
    """Returns triangles covering a polygon in space, by ear clipping.

    The triangles turn the way the polygon does (each one's normal points
    along the polygon's area vector), and are listed as three corners each,
    by their place in `polygon` (from 0 to `len(polygon) - 1`), not by
    vertex index. Corners are tried in order starting from corner 1, so a
    polygon whose fan from corner 0 is a triangulation of it (a strictly
    convex one, for example) gets that fan: `[0, 1, 2, 0, 2, 3, ...]`. The
    module's doc string describes the method and what happens to input that is
    not a simple polygon.

    Args:
        positions: The vertex positions.
        polygon: The polygon's vertex indices into `positions`, in order
            around it (at least 3).

    Returns:
        `3 * (len(polygon) - 2)` corners, three per triangle.

    Raises:
        GeometryError: If the polygon has fewer than 3 corners or a vertex index
            is out of range.
    """
    var n = len(polygon)
    if n < 3:
        raise GeometryError(
            .shape, t"triangulate_polygon: polygon has {n} corners, not 3"
        )
    for v in polygon:
        if v < 0 or v >= len(positions):
            raise GeometryError(
                .index,
                (
                    t"triangulate_polygon: vertex {v} out of range"
                    t" ({len(positions)} positions)"
                ),
            )
    var out = List[Int](capacity=3 * (n - 2))
    if n == 3:
        out.append(0)
        out.append(1)
        out.append(2)
        return out^

    # the area vector, and the coordinate plane to project onto
    var p0 = positions[polygon[0]]
    var normal = Vector3.zero()
    for i in range(2, n):
        normal += (positions[polygon[i - 1]] - p0).cross(
            positions[polygon[i]] - p0
        )
    var axis = 0
    for k in range(1, 3):
        if abs(normal[k]) > abs(normal[axis]):
            axis = k
    var largest = normal[axis]
    if not normal.is_finite() or largest == 0.0:
        for i in range(2, n):
            out.append(0)
            out.append(i - 1)
            out.append(i)
        return out^
    # (axis + 1, axis + 2) turn the projection the polygon's way round when
    # the area vector points along +axis
    var first = (axis + 1) % 3
    var second = (axis + 2) % 3
    if largest < 0.0:
        first = (axis + 2) % 3
        second = (axis + 1) % 3
    var q = List[Vector2](capacity=n)
    for v in polygon:
        var p = positions[v]
        q.append(Vector2(p[first], p[second]))

    # the remaining polygon as a doubly linked cycle
    var prev = List[Int](capacity=n)
    var next = List[Int](capacity=n)
    for i in range(n):
        prev.append((i + n - 1) % n)
        next.append((i + 1) % n)

    var remaining = n
    var cursor = 1
    while remaining > 3:
        var ear = -1
        var i = cursor
        for _ in range(remaining):
            if _is_ear(q, prev, next, i):
                ear = i
                break
            i = next[i]
        if ear < 0:
            # no ear: not a simple polygon; clip the best-shaped corner
            var best = -1
            var best_shape = 0.0
            i = cursor
            for _ in range(remaining):
                var s = _shape(q[prev[i]], q[i], q[next[i]])
                if best < 0 or s > best_shape:
                    best = i
                    best_shape = s
                i = next[i]
            ear = best
        out.append(prev[ear])
        out.append(ear)
        out.append(next[ear])
        next[prev[ear]] = next[ear]
        prev[next[ear]] = prev[ear]
        cursor = next[ear]
        remaining -= 1
    out.append(prev[cursor])
    out.append(cursor)
    out.append(next[cursor])
    return out^


def _is_ear(q: List[Vector2], prev: List[Int], next: List[Int], i: Int) -> Bool:
    """Returns whether corner `i` of the remaining polygon is an ear: it
    turns left, and no corner that does not turn left lies in or on its
    triangle (but for corners at the same point as one of the triangle's).
    """
    var a = q[prev[i]]
    var b = q[i]
    var c = q[next[i]]
    if _orient(a, b, c) <= 0.0:
        return False
    var j = next[next[i]]
    while j != prev[i]:
        var p = q[j]
        if (
            _orient(q[prev[j]], p, q[next[j]]) <= 0.0
            and p != a
            and p != b
            and p != c
            and _in_triangle(a, b, c, p)
        ):
            return False
        j = next[j]
    return True
