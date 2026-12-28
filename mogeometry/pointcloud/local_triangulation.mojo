# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/pointcloud/
# local_triangulation.h and src/pointcloud/local_triangulation.cpp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Builds each point's local Delaunay triangles: the triangles at the
point of the planar Delaunay triangulation of it and its neighbors,
projected to its tangent plane.

For each point, its neighbors' tangent coordinates are sorted by angle
around it; a neighbor is dropped while the circle through the point and
the neighbors before and after it does not contain it (the two
triangles there are not Delaunay), and the triangles between
consecutive neighbors that remain, but for a gap where they turn by
half a turn or more (the point is on the boundary), are the result.
The union over all points of these fans is the triangle soup the
tufted Laplacian is built on (Sharp and Crane, "A Laplacian for
Nonmanifold Triangle Meshes", 2020).

With the degeneracy heuristic (the default), neighbors within `1e-7` of
the neighborhood's radius of the point are pushed out to about `1e-6`
of it, and of neighbors in nearly the same direction (within an angle
of about `1e-7`) only the nearest is kept, so that even coincident
points get triangles.

*Differences from geometry-central:* the function takes the cloud, the
neighborhoods, and the tangent coordinates
(`PointPositionGeometry.local_triangulations()` requires them and calls
it), so that this module does not import the geometry. A degenerate
neighborhood (every neighbor at the point) gets no triangles silently;
geometry-central prints "skipping degenerate neighborhood". Neighbors
at exactly the same angle keep their neighbor order (geometry-central's
`std::sort` leaves it to the library). `handle_to_inds` returns lists
of three indices. Points are triangulated in parallel (each builds its
own fan, so the result is the serial one).

Examples:

```mojo
var tris = geom.local_triangulations()
var soup = handle_to_flat_inds(cloud, tris)  # a triangle soup
```
"""

from std.math import isfinite, sqrt

from molina.parallel import chunk_scratch, parallel_ranges

from mogeometry.errors import GeometryError
from mogeometry.pointcloud.neighborhoods import Neighborhoods
from mogeometry.pointcloud.point_cloud import (
    Point,
    PointCloud,
    PointData,
    PointLists,
)
from mogeometry.utilities.elementary_geometry import in_circle_test
from mogeometry.utilities.utilities import PI, fmax
from mogeometry.utilities.vector2 import Vector2

comptime _DEGENERATE_THRESH = 1e-7
"""The degeneracy heuristic's threshold, relative to the neighborhood's
radius (or, for directions, to the product of two lengths)."""

comptime _PARALLEL_POINTS = 256
"""Clouds of fewer points are triangulated serially."""

comptime _BAD_ANGLE = -777.0
"""The angle a neighbor with no direction gets."""

comptime _NONE = -1
"""A dropped neighbor in the sorted list."""


@fieldwise_init
struct PointTriangle(Equatable, TrivialRegisterPassable, Writable):
    """Holds a triangle of a point's local triangulation: the point, then
    two of its neighbors, counterclockwise in its tangent plane."""

    var a: Point
    """The point."""
    var b: Point
    """The first neighbor."""
    var c: Point
    """The second neighbor."""


def build_local_triangulations(
    cloud: PointCloud,
    neighbors: Neighborhoods,
    tangent_coordinates: PointLists[Vector2],
    with_degeneracy_heuristic: Bool = True,
) raises GeometryError -> PointData[List[PointTriangle]]:
    """Builds each point's triangles of its local Delaunay triangulation.

    Args:
        cloud: The cloud.
        neighbors: Each point's neighbors.
        tangent_coordinates: Each point's neighbors in its tangent plane,
            in the order of `neighbors`.
        with_degeneracy_heuristic: Perturb neighbors at the point and drop
            all but the nearest of neighbors in one direction (defaults to
            True).

    Returns:
        For each point, its triangles, in angular order.

    Raises:
        GeometryError: If `neighbors` is not of a cloud of as many points, or a
            point has another number of tangent coordinates than of neighbors.
    """
    var n = cloud.n_points()
    if len(neighbors.neighbors.starts()) != n + 1:
        raise GeometryError(
            .shape,
            (
                t"build_local_triangulations: neighbors of"
                t" {len(neighbors.neighbors.starts()) - 1} points for a cloud"
                t" of {n}"
            ),
        )
    if tangent_coordinates.starts() != neighbors.neighbors.starts():
        raise GeometryError(
            .shape,
            (
                "build_local_triangulations: the points' tangent coordinates"
                " and neighbors differ in number"
            ),
        )
    var result = PointData[List[PointTriangle]](cloud, List[PointTriangle]())
    var k_max = 0
    ref starts = neighbors.neighbors.starts()
    for i in range(n):
        k_max = max(k_max, starts[i + 1] - starts[i])
    # SAFETY: `neighbors`, `tangent_coordinates`, and `result` outlive the loop,
    # the only user of these pointers, which does not resize them.
    var sp = starts.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    var nbr = (
        neighbors.neighbors.values()
        .unsafe_ptr()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    )
    var cp = (
        tangent_coordinates.values()
        .unsafe_ptr()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    )
    var rp = (
        result.raw().unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var tag = cloud.mesh_tag()

    # each point builds its own fan, so points run in parallel
    def points(
        chunk: Int, lo: Int, hi: Int
    ) {sp, nbr, cp, rp, k_max, tag, with_degeneracy_heuristic}:
        # buffers reused from point to point
        var pts = chunk_scratch(k_max, Vector2(0.0, 0.0))
        var angles = chunk_scratch(k_max, 0.0)
        var order = chunk_scratch(k_max, 0)
        var live_next = chunk_scratch(k_max, 0)
        var live_prev = chunk_scratch(k_max, 0)
        var dirty = chunk_scratch(k_max, False)
        # SAFETY: `i` is below `n`, the number of points: `neighbors` has
        # `n + 1` starts and `result` a list per point, which only this chunk
        # writes. The starts bound each point's run of `neighbors`' values.
        # `tangent_coordinates` has the same runs (checked above).
        for i in range(lo, hi):
            var begin = sp.unsafe_offset(i)[]
            var k = sp.unsafe_offset(i + 1)[] - begin
            var tris = List[PointTriangle]()
            _triangulate_point(
                Point(index=i, tag=tag),
                Span(unsafe_ptr=cp.unsafe_offset(begin), length=k),
                Span(unsafe_ptr=nbr.unsafe_offset(begin), length=k),
                with_degeneracy_heuristic,
                pts,
                angles,
                order,
                live_next,
                live_prev,
                dirty,
                tris,
            )
            rp.unsafe_offset(i)[] = tris^

    parallel_ranges(n, _PARALLEL_POINTS, points)
    return result^


def _triangulate_point(
    p: Point,
    coords: Span[Vector2, _],
    neigh: Span[Point, _],
    with_degeneracy_heuristic: Bool,
    mut pts: List[Vector2],
    mut angles: List[Float64],
    mut order: List[Int],
    mut live_next: List[Int],
    mut live_prev: List[Int],
    mut dirty: List[Bool],
    mut tris: List[PointTriangle],
):
    """Appends one point's local triangles to `tris` (the other lists are
    its scratch space, cleared here)."""
    var n_neigh = len(coords)

    # the neighborhood's radius
    var len_scale2 = 0.0
    for i in range(n_neigh):
        len_scale2 = fmax(len_scale2, coords[i].norm2())
    var len_scale = sqrt(len_scale2)
    if not isfinite(len_scale) or len_scale <= 0.0:
        return  # hopelessly degenerate: no triangles

    pts.clear()
    for i in range(n_neigh):
        pts.append(coords[i])
    if with_degeneracy_heuristic:
        # push neighbors (nearly) at the point out a little
        for i in range(n_neigh):
            var dist = pts[i].norm()
            if dist < len_scale * _DEGENERATE_THRESH:
                var dir = pts[i].normalize()
                if not dir.is_finite():
                    dir = Vector2.from_angle(
                        (2.0 * PI * Float64(i)) / Float64(n_neigh)
                    )
                var length = (
                    (1.0 + Float64(i) / Float64(n_neigh))
                    * len_scale
                    * _DEGENERATE_THRESH
                    * 10.0
                )
                pts[i] = dir * length

    # sort the neighbors by angle (stable)
    angles.clear()
    order.clear()
    for i in range(n_neigh):
        var angle = pts[i].normalize().arg()
        if not isfinite(angle):
            angle = _BAD_ANGLE
        angles.append(angle)
        order.append(i)
    for i in range(1, n_neigh):
        var k = order[i]
        var j = i
        while j > 0 and angles[order[j - 1]] > angles[k]:
            order[j] = order[j - 1]
            j -= 1
        order[j] = k
    for i in range(n_neigh):
        if angles[order[i]] == _BAD_ANGLE:
            order[i] = _NONE

    # drop neighbors until the fan is Delaunay. The live neighbors are
    # a circular linked list in angular order; passes run over them in
    # order until one drops none. Whether a neighbor stays depends only
    # on it and its two live neighbors, so a neighbor kept since those
    # last changed is not tested again (`dirty` marks the others).
    var n = n_neigh
    live_next.clear()
    live_prev.clear()
    dirty.clear()
    var first_live = _NONE
    var last_live = _NONE
    for i in range(n):
        live_next.append(_NONE)
        live_prev.append(_NONE)
        dirty.append(order[i] != _NONE)
        if order[i] == _NONE:
            continue
        if first_live == _NONE:
            first_live = i
        else:
            live_next[last_live] = i
            live_prev[i] = last_live
        last_live = i
    if first_live != _NONE:
        live_next[last_live] = first_live
        live_prev[first_live] = last_live
    var any_changed = True
    while any_changed:
        any_changed = False
        for i_mid in range(n):
            if not dirty[i_mid]:
                continue
            dirty[i_mid] = False
            var i_prev = live_prev[i_mid]
            var i_next = live_next[i_mid]
            var prev = order[i_prev]
            var curr = order[i_mid]
            var next = order[i_next]
            if curr == prev or curr == next or prev == next:
                continue

            var drop = False
            # of collinear neighbors, keep the nearest
            if with_degeneracy_heuristic:
                var len_prev = pts[prev].norm()
                var len_curr = pts[curr].norm()
                var len_next = pts[next].norm()
                var collinear_prev = (
                    abs(pts[curr].cross(pts[prev]))
                    < (len_prev * len_curr) * _DEGENERATE_THRESH
                    and pts[curr].dot(pts[prev]) > 0.0
                )
                var collinear_next = (
                    abs(pts[curr].cross(pts[next]))
                    < (len_next * len_curr) * _DEGENERATE_THRESH
                    and pts[curr].dot(pts[next]) > 0.0
                )
                drop = (collinear_next and len_curr > len_next) or (
                    collinear_prev and len_curr > len_prev
                )

            # a gap of half a turn or more is the boundary
            if not drop and (
                pts[prev].cross(pts[curr]) <= 0.0
                or pts[curr].cross(pts[next]) <= 0.0
            ):
                continue

            if not drop and not in_circle_test(
                Vector2(0.0, 0.0), pts[prev], pts[next], pts[curr]
            ):
                drop = True
            if drop:
                order[i_mid] = _NONE
                live_next[i_prev] = i_next
                live_prev[i_next] = i_prev
                dirty[i_prev] = True
                dirty[i_next] = True
                any_changed = True

    # the triangles between consecutive neighbors
    for i_prev in range(n):
        if order[i_prev] == _NONE:
            continue
        var i_next = live_next[i_prev]
        if i_prev == i_next:
            continue
        var prev = order[i_prev]
        var next = order[i_next]
        if not (pts[prev].cross(pts[next]) <= 0.0):
            tris.append(PointTriangle(p, neigh[prev], neigh[next]))


def handle_to_inds(
    cloud: PointCloud, triangles: PointData[List[PointTriangle]]
) -> PointData[List[List[Int]]]:
    """Returns each point's local triangles as point indices.

    Args:
        cloud: The cloud.
        triangles: Each point's triangles.

    Returns:
        For each point, its triangles as lists of three indices.
    """
    var out = PointData[List[List[Int]]](cloud, List[List[Int]]())
    for p in cloud.points():
        var tris = List[List[Int]]()
        for t in triangles[p]:
            tris.append([t.a.index(), t.b.index(), t.c.index()])
        out[p] = tris^
    return out^


def handle_to_flat_inds(
    cloud: PointCloud, triangles: PointData[List[PointTriangle]]
) -> List[List[Int]]:
    """Returns every point's local triangles, in point order, as one
    triangle soup of point indices.

    Args:
        cloud: The cloud.
        triangles: Each point's triangles.

    Returns:
        The triangles, each a list of three indices.
    """
    var out = List[List[Int]]()
    for p in cloud.points():
        for t in triangles[p]:
            out.append([t.a.index(), t.b.index(), t.c.index()])
    return out^
