# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# fast_marching_method.h and src/surface/fast_marching_method.cpp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE. The priority queue follows
# libstdc++'s std::priority_queue (GPL-3.0 with the GCC Runtime Library
# Exception), so that ties pop in the same order.
# ===----------------------------------------------------------------------=== #
"""Computes geodesic distance on a triangle mesh by the fast marching
method.

Kimmel and Sethian's fast marching method ("Computing geodesic paths on
manifolds", 1998) for the geodesic distance on a triangle mesh: a
front grows from the sources in order of distance, each vertex taking
the smallest distance a triangle with two settled vertices gives it
(the planar wave through them, when it arrives from inside the
triangle; else along an edge). Unlike the heat method it needs no
linear solve. Its error shrinks with the mesh size (on a flat grid it
is an upper bound on the distance, exact along the grid lines).

Sources are surface points (at vertices, on edges, in faces) with
initial distances (often 0). Unsigned, they are a set of points; signed
(`signed=True`), each list is a curve whose consecutive points share a
face, and the distance is positive on the curve's right and negative on
its left (the opposite of the signed heat method's convention).

Signed distance starts from the side of every vertex next to the
curves (in a face a curve passes through, or a neighbor of a curve's
vertex), worked out from the curve's whole path: around each of the
curve's vertices, the neighbors in the counterclockwise sweep from the
way out to the way back in are on its left; in each face, a piece of
the curve from one boundary point to another leaves on its left the
vertices met going counterclockwise around the face from the exit to
the entry (a piece that closes leaves them outside it). The curves'
own vertices count as positive. The front carries the sides on from
there and never across a curve: a vertex it reaches unsigned has no
face a curve crosses. So every closed curve that does not touch itself
or another curve gets the right sign everywhere, and reversing a curve
through faces negates the result exactly. A curve that does not
separate the surface (around a torus's tube) has no inside; its two
sides' fronts meet where they meet. Where curves touch, the vertices
between them take the side of the curve listed last; an open curve's
ends are sided by the line of their segments.

Obtuse triangles get geometry-central's approximation: the smallest of
the two edge paths and the distance to the opposite edge plus the
larger of the two settled distances (no unfolding).

*Differences from geometry-central:* a source is an `InitialDistance` (a
point and its distance) instead of a `std::pair`; `sign` is the keyword
`signed`. Unsigned results are geometry-central's (to rounding: the
front is libstdc++'s binary heap, so entries of equal priority pop in
the same order).

*Where geometry-central is wrong:* its loop over a signed curve's
segments underflows on an empty curve; here empty curves are skipped.
Its signed distance is wrong for most curves (reversing one does not
negate the result), so the port's signed distance is not
geometry-central's:

- Its sides come from the line through each segment (wrong where a
  curve bends inside a face, and swapped at the ends of an edge a
  segment starts on, by its `BarycentricVector` sign error), and around
  a curve's vertex from one pass that sides a vertex after a negative
  one; the rest take the sign of the first neighbor to reach them,
  which next to a curve vertex is positive, so a wide sector on the
  negative side floods positive. Here: the sides above.
- Its front pops every positive entry before any negative one; here
  entries pop by distance from the curve (positive first on ties).
- Its update in a triangle tests causality and picks the nearest
  fallback for the positive side only; here the negative side is its
  mirror image.
- It lets a vertex update a neighbor of the other sign anywhere (the
  distance continued across a curve), which where two fronts meet away
  from a curve gives values near zero and wrong signs; here only where
  the update can cross a curve (from a source).

Examples:

```mojo
var d = fmm_distance(geom, [InitialDistance(v)])
var d2 = fmm_distance(geom, [InitialDistance(a), InitialDistance(b, 0.3)])
var phi = fmm_distance(geom, [loop], signed=True)  # loop: a closed curve
```
"""

from std.math import cos, inf, isfinite, sin, sqrt

from mogeometry.errors import GeometryError
from mogeometry.surface.barycentric_coordinate_helpers import (
    halfedge_index_in_triangle,
)
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.halfedge_element_types import (
    CornerData,
    Edge,
    EdgeData,
    Face,
    Halfedge,
    Vertex,
    VertexData,
)
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.surface_point import (
    SurfacePoint,
    SurfacePointType,
    _check_point,
    shared_edge,
    shared_face,
)
from mogeometry.utilities.utilities import PI
from mogeometry.utilities.vector3 import Vector3


struct InitialDistance(ImplicitlyCopyable, Movable):
    """Represents a source of the fast marching method: a point and its
    distance."""

    var point: SurfacePoint
    """The point."""
    var distance: Float64
    """The distance there."""

    def __init__(out self, point: SurfacePoint, distance: Float64 = 0.0):
        """Makes a source at a surface point.

        Args:
            point: The point.
            distance: The distance there (defaults to 0).
        """
        self.point = point
        self.distance = distance

    def __init__(out self, v: Vertex, distance: Float64 = 0.0):
        """Makes a source at a vertex.

        Args:
            v: The vertex.
            distance: The distance there (defaults to 0).
        """
        self.point = SurfacePoint(v)
        self.distance = distance


def fmm_distance(
    mut geom: Some[IntrinsicGeometry],
    curves: List[List[InitialDistance]],
    *,
    signed: Bool = False,
) raises GeometryError -> VertexData[Float64]:
    """Returns the geodesic distance from sources, by the fast marching
    method.

    Args:
        geom: The geometry of a triangle mesh.
        curves: The sources, in lists: each a set of points (unsigned)
            or a curve (signed: consecutive points share a face).
        signed: Whether the distance is signed across the curves
            (positive on their right; closed curves; defaults to False).

    Returns:
        The distance at each vertex (infinite where the front does not
        reach: components without a source).

    Raises:
        GeometryError: If a face is not a triangle, (signed) consecutive points
            of a curve share no face, or a source is at an element the mesh does
            not have (out of range or deleted).
    """
    for ref curve in curves:
        for ref x in curve:
            _check_point(geom.mesh(), x.point, "fmm_distance")
    comptime Q = Quantity
    geom.require[Q.EDGE_LENGTHS]()
    geom.require[Q.CORNER_ANGLES]()
    var out = _fmm(
        geom.mesh(), geom.edge_lengths(), geom.corner_angles(), curves, signed
    )
    geom.unrequire[Q.CORNER_ANGLES]()
    geom.unrequire[Q.EDGE_LENGTHS]()
    return out^


def fmm_distance(
    mut geom: Some[IntrinsicGeometry],
    sources: List[InitialDistance],
    *,
    signed: Bool = False,
) raises GeometryError -> VertexData[Float64]:
    """Returns the geodesic distance from sources, by the fast marching
    method: one set of points, or one curve.

    Args:
        geom: The geometry of a triangle mesh.
        sources: The sources (signed: a curve, consecutive points
            sharing a face).
        signed: Whether the distance is signed across the curve
            (positive on its right; a closed curve; defaults to False).

    Returns:
        The distance at each vertex (infinite where the front does not
        reach).

    Raises:
        GeometryError: If a face is not a triangle, (signed) consecutive points
            share no face, or a source is at an element the mesh does not have
            (out of range or deleted).
    """
    var curves = List[List[InitialDistance]]()
    curves.append(sources.copy())
    return fmm_distance(geom, curves, signed=signed)


# ===----------------------------------------------------------------------=== #
# The eikonal update in a triangle
# ===----------------------------------------------------------------------=== #


def _min(x: Float64, y: Float64) -> Float64:
    """Returns `x` unless `y` is less, as `std::min` (so NaN in `y`
    loses)."""
    return y if y < x else x


def _nearest(x: Float64, y: Float64, sign: Int) -> Float64:
    """Returns the one nearer the curve: `std::min` on the positive side
    (as geometry-central), the larger on the negative side."""
    if sign < 0:
        return -_min(-x, -y)
    return _min(x, y)


def _eikonal_distance(
    a: Float64,
    b: Float64,
    theta: Float64,
    d_a: Float64,
    d_b: Float64,
    sign: Int,
) -> Float64:
    """Returns the distance at a triangle's third vertex `C` from settled
    vertices `A` (at `d_a`) and `B` (at `d_b`).

    `a = |BC|`, `b = |AC|`, and `theta` is the angle at `C`
    (geometry-central's `eikonal_distance_subroutine`, with its names).
    On the negative side (`sign` -1) values fall away from the curve, so
    the wave arrives from inside the triangle if `-u < -t`, and the
    nearest of the fallbacks is the largest; geometry-central tests
    `u < -t` and takes the smallest there, so its negative side was not
    the mirror of its positive side. Here
    `f(-d_a, -d_b, -1) = -f(d_a, d_b, 1)`."""
    var s = Float64(sign)
    if theta <= PI / 2.0:
        var u = d_b - d_a
        var c_theta = cos(theta)
        var s_theta2 = 1.0 - c_theta * c_theta
        # the quadratic for the wave's travel time t from A
        var quad_a = a * a + b * b - 2 * a * b * c_theta
        var quad_b = 2 * b * u * (a * c_theta - b)
        var quad_c = b * b * (u * u - a * a * s_theta2)
        var sqrt_val = sqrt(quad_b * quad_b - 4 * quad_a * quad_c)
        var t: Float64
        if sign > 0:
            t = (-quad_b + sqrt_val) / (2 * quad_a)
        else:
            t = (-quad_b - sqrt_val) / (2 * quad_a)
        var y = b * (t - u) / t
        var su = -u if sign < 0 else u
        if su < s * t and a * c_theta < y and y < a / c_theta:
            return d_a + t
        return _nearest(b * s + d_a, a * s + d_b, sign)
    # obtuse at C: every point of AB is within max(d_a, d_b), so C is within
    # that plus its altitude over AB
    var max_dist = max(s * d_a, s * d_b)
    var c = sqrt(a * a + b * b - 2 * a * b * cos(theta))
    var area = 0.5 * sin(theta) * a * b
    var altitude = 2 * area / c
    var base_dist = max_dist + altitude
    return _nearest(
        _nearest(b * s + d_a, a * s + d_b, sign), s * base_dist, sign
    )


# ===----------------------------------------------------------------------=== #
# The front: libstdc++'s binary heap
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _Entry(ImplicitlyCopyable, Movable):
    """Holds an entry of the front."""

    var dist: Float64
    """The vertex's distance when the entry was pushed."""
    var v: Vertex
    """The vertex."""
    var label: Int
    """The label of the source it was reached from."""


def _below(left: _Entry, right: _Entry, signs: VertexData[Int]) -> Bool:
    """Returns whether `left` pops after `right`: by distance from the
    sources (the signed distance times its sign), on ties positive first.

    geometry-central pops every positive entry before any negative one
    (it expects signs to differ only across an edge of the curve), which
    settles one side wholesale before the other, out of order (wrong
    where the two fronts meet, around a curve that does not separate
    the surface, and not symmetric when the curve is reversed)."""
    var sl = signs[left.v]
    var sr = signs[right.v]
    var kl = abs(left.dist) if sl == 0 else Float64(sl) * left.dist
    var kr = abs(right.dist) if sr == 0 else Float64(sr) * right.dist
    if kl != kr:
        return kl > kr
    if sl != sr:
        return sl != 1
    return False


struct _Front(Movable, Sized):
    """Represents the front as libstdc++'s
    `std::priority_queue<Entry, std::vector<Entry>, cmp>`.

    It has the same sift-up and sift-down as libstdc++'s `push_heap` and
    `pop_heap`.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var heap: List[_Entry]
    """The binary heap."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self):
        """Makes an empty front."""
        self.heap = List[_Entry]()

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def __len__(self) -> Int:
        """Returns the number of entries."""
        return len(self.heap)

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def push(mut self, e: _Entry, signs: VertexData[Int]):
        """Pushes an entry."""
        self.heap.append(e)
        self._sift_up(len(self.heap) - 1, 0, e, signs)

    def pop(mut self, signs: VertexData[Int]) -> _Entry:
        """Removes and returns the top (`top()` then `pop()`)."""
        var top = self.heap[0]
        var n = len(self.heap)
        if n > 1:
            # __pop_heap(first, last - 1, last - 1): the last entry fills
            # the hole left at the root by __adjust_heap
            var value = self.heap[n - 1]
            self.heap[n - 1] = self.heap[0]
            var length = n - 1
            var hole = 0
            var child = 0
            while child < (length - 1) // 2:
                child = 2 * (child + 1)
                if _below(self.heap[child], self.heap[child - 1], signs):
                    child -= 1
                self.heap[hole] = self.heap[child]
                hole = child
            if length & 1 == 0 and child == (length - 2) // 2:
                child = 2 * (child + 1)
                self.heap[hole] = self.heap[child - 1]
                hole = child - 1
            self._sift_up(hole, 0, value, signs)
        _ = self.heap.pop()
        return top

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _sift_up(
        mut self,
        var hole: Int,
        top: Int,
        value: _Entry,
        signs: VertexData[Int],
    ):
        """Moves `value` up from `hole`, as libstdc++'s `__push_heap`."""
        var parent = (hole - 1) // 2
        while hole > top and _below(self.heap[parent], value, signs):
            self.heap[hole] = self.heap[parent]
            hole = parent
            parent = (hole - 1) // 2
        self.heap[hole] = value


# ===----------------------------------------------------------------------=== #
# The method
# ===----------------------------------------------------------------------=== #


struct _State(Movable):
    """Holds the state of the method."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var distances: VertexData[Float64]
    """The distance found so far at each vertex."""
    var signs: VertexData[Int]
    """The side of each vertex: -1, 0 (not yet known), or 1."""
    var finalized: VertexData[Bool]
    """Whether each vertex is settled."""
    var is_source: VertexData[Bool]
    """Whether each vertex is a vertex of a source's element."""
    var source_labels: VertexData[Int]
    """The label each vertex's distance came from."""
    var is_source_base_edge: EdgeData[Bool]
    """Whether each edge is an edge of a source's element or of a curve."""
    var source_base_labels: EdgeData[Int]
    """The first label of each such edge."""
    var front: _Front
    """The front."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, mesh: ManifoldSurfaceMesh):
        """Makes the state: every distance infinite, every sign 1."""
        self.distances = VertexData[Float64](mesh, inf[.float64]())
        self.signs = VertexData[Int](mesh, 1)
        self.finalized = VertexData[Bool](mesh, False)
        self.is_source = VertexData[Bool](mesh, False)
        self.source_labels = VertexData[Int](mesh, -1)
        self.is_source_base_edge = EdgeData[Bool](mesh, False)
        self.source_base_labels = EdgeData[Int](mesh, -1)
        self.front = _Front()

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def into_distances(deinit self) -> VertexData[Float64]:
        """Returns the distances, consuming the state."""
        return self.distances^

    def same_side(self, u: Vertex, v: Vertex) -> Bool:
        """Returns whether an update may pass from `u` to `v`: they are on
        the same side, or `u` is a source (on the curves or next to them).

        Away from the curves vertices of opposite signs are where the two
        fronts meet (around a curve that does not separate the surface),
        and geometry-central's update across a curve (`d_u - l`, the
        signed distance continued linearly) would be meaningless there;
        an edge or face the curves cross has sources at its ends (a curve
        crosses an edge only at a point of its own, whose element's
        vertices are sources)."""
        return self.signs[u] == self.signs[v] or self.is_source[u]

    def improves(self, v: Vertex, candidate: Float64) -> Bool:
        """Returns whether `candidate` is nearer the sources than `v`'s
        distance so far."""
        if not isfinite(candidate):
            return False
        var d = self.distances[v]
        if not isfinite(d):
            return True
        var s = self.signs[v]
        if s == 0:
            return abs(candidate) < abs(d)
        return Float64(s) * candidate < Float64(s) * d

    def add_candidate(mut self, v: Vertex, candidate: Float64, label: Int):
        """Records and pushes `candidate` if it improves `v`'s distance."""
        if not self.improves(v, candidate):
            return
        self.distances[v] = candidate
        self.source_labels[v] = label
        self.front.push(_Entry(candidate, v, label), self.signs)

    def mark_source_base_edge(mut self, e: Edge, label: Int):
        """Marks an edge as a source's, keeping its first label."""
        self.is_source_base_edge[e] = True
        if self.source_base_labels[e] == -1:
            self.source_base_labels[e] = label


# ===----------------------------------------------------------------------=== #
# Signs: which side of the curves each vertex next to them is on
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _SegmentFaces(ImplicitlyCopyable, Movable):
    """Holds the faces a segment of a curve lies in: one for a segment
    through a face, those beside its edge (one on the boundary) for a
    segment along an edge."""

    var f0: Face
    """The first face."""
    var f1: Face
    """The second face, or the null face."""

    def has(self, f: Face) -> Bool:
        """Returns whether the segment lies in `f`."""
        return f == self.f0 or f == self.f1


def _segment_faces(
    mesh: ManifoldSurfaceMesh, a: SurfacePoint, b: SurfacePoint
) raises GeometryError -> _SegmentFaces:
    """Returns the faces the segment from `a` to `b` lies in."""
    var e = shared_edge(mesh, a, b)
    if e != Edge():
        var f0 = Face()
        var f1 = Face()
        var he = mesh.halfedge(e)
        if mesh.is_interior(he):
            f0 = mesh.face(he)
        if mesh.is_interior(mesh.twin(he)):
            f1 = mesh.face(mesh.twin(he))
        return _SegmentFaces(f0, f1)
    var f = shared_face(mesh, a, b)
    if f == Face():
        raise GeometryError(
            .value,
            (
                "fmm_distance: for signed distance, consecutive points of a"
                " curve must share a face"
            ),
        )
    return _SegmentFaces(f, Face())


def _in_sweep(a: Float64, b: Float64, x: Float64) -> Bool:
    """Returns whether `x` is strictly inside the counterclockwise sweep
    from `a` to `b` (positions around a circle, or along a fan that does
    not close: then a sweep with `a > b` is the two ends)."""
    if a < b:
        return a < x and x < b
    return x > a or x < b


def _perimeter(c: Vector3) -> Float64:
    """Returns where a point of a triangle is on its boundary, going around
    from its first vertex (at 0) through the second (1) and the third
    (2); -1 inside."""
    if c.z == 0:
        return c.y
    if c.x == 0:
        return 1.0 + c.z
    if c.y == 0:
        return 2.0 + c.x
    return -1.0


def _cross(a: Vector3, b: Vector3, p: Vector3) -> Float64:
    """Returns a value positive if `p` is left of the line from `a` to `b`
    (barycentric coordinates in one triangle: an affine map that keeps
    orientation takes them to the plane, so the sign is the layout's)."""
    return (b.y - a.y) * (p.z - a.z) - (b.z - a.z) * (p.y - a.y)


def _set_side(mut st: _State, v: Vertex, left: Bool):
    """Sets a vertex's sign: -1 on the left, 1 on the right."""
    st.signs[v] = -1 if left else 1


def _corner_vertices(mesh: ManifoldSurfaceMesh, f: Face) -> List[Vertex]:
    """Returns a face's vertices, from its halfedge's tail."""
    var out = List[Vertex]()
    for he in mesh.adjacent_halfedges(f):
        out.append(mesh.vertex(he))
    return out^


def _face_sides(
    mesh: ManifoldSurfaceMesh,
    nodes: List[SurfacePoint],
    segs: List[_SegmentFaces],
    closed: Bool,
    mut st: _State,
) raises GeometryError:
    """Sets, in each face the curve passes through, the side of each of its
    vertices off the curve, from each piece of the curve in the face (a
    run of consecutive segments in it). A piece from boundary point `E`
    to boundary point `X` cuts the face in two: the vertices met going
    counterclockwise around the face from `X` to `E` are on its left. A
    piece that closes (inside the face, or back to where it entered)
    leaves the vertices outside it: on its right if it turns
    counterclockwise. A piece that starts or ends inside the face (an
    open curve's end) sides them by the line of each of its segments."""
    var n_seg = len(segs)
    var n_nodes = len(nodes)
    for k in range(n_seg):
        for which in range(2):
            var f = segs[k].f0 if which == 0 else segs[k].f1
            if f == Face():
                continue
            var whole = closed
            for j in range(n_seg):
                whole = whole and segs[j].has(f)
            if whole:
                if k != 0:
                    continue
            elif k > 0 and segs[k - 1].has(f):
                continue
            elif k == 0 and closed and segs[n_seg - 1].has(f):
                continue
            var length = 1
            while (
                length < n_seg
                and (closed or k + length < n_seg)
                and segs[(k + length) % n_seg].has(f)
            ):
                length += 1
            var cs = List[Vector3]()
            var n_piece = length if whole else length + 1
            for j in range(n_piece):
                cs.append(nodes[(k + j) % n_nodes].in_face(mesh, f).face_coords)
            var corners = _corner_vertices(mesh, f)
            var unit: List[Vector3] = [
                Vector3(1, 0, 0),
                Vector3(0, 1, 0),
                Vector3(0, 0, 1),
            ]
            var s_e = _perimeter(cs[0])
            var s_x = _perimeter(cs[len(cs) - 1])
            if whole or (s_e >= 0 and s_e == s_x):
                # a closed loop: the vertices are outside it
                var area = 0.0
                for j in range(len(cs)):
                    var p = cs[j]
                    var q = cs[(j + 1) % len(cs)]
                    area += p.y * q.z - q.y * p.z
                if area == 0:
                    continue
                for i in range(3):
                    if _perimeter(unit[i]) != s_e or whole:
                        _set_side(st, corners[i], area < 0)
            elif s_e >= 0 and s_x >= 0:
                for i in range(3):
                    var s = Float64(i)
                    if s == s_e or s == s_x:
                        continue
                    _set_side(st, corners[i], _in_sweep(s_x, s_e, s))
            else:
                for j in range(len(cs) - 1):
                    for i in range(3):
                        var side = _cross(cs[j], cs[j + 1], unit[i])
                        if side != 0:
                            _set_side(st, corners[i], side > 0)


def _fan(mesh: ManifoldSurfaceMesh, v: Vertex) -> List[Halfedge]:
    """Returns the halfedges out of `v` counterclockwise; at a boundary vertex
    from the boundary edge with the face on its left to the other one
    (its last halfedge is outside the mesh)."""
    var start = mesh.halfedge(v)
    if mesh.is_boundary(v):
        for he in mesh.outgoing_halfedges(v):
            if mesh.is_interior(he) and not mesh.is_interior(mesh.twin(he)):
                start = he
    var out = List[Halfedge]()
    var he = start
    while True:
        out.append(he)
        if not mesh.is_interior(he):
            break
        he = mesh.twin(mesh.next(mesh.next(he)))
        if he == start:
            break
    return out^


def _direction(
    mesh: ManifoldSurfaceMesh,
    fan: List[Halfedge],
    cyclic: Bool,
    p: SurfacePoint,
    seg: _SegmentFaces,
) raises GeometryError -> Float64:
    """Returns the direction from the fan's vertex to `p` (along a segment in
    `seg`'s faces) as a position in the fan: `k` along its `k`-th
    halfedge, `k + t` between the `k`-th and the next (the order of rays
    in a corner is affine, so barycentric coordinates give it); -1 if
    `p` is the vertex."""
    var f = seg.f0 if seg.f0 != Face() else seg.f1
    for k in range(len(fan)):
        var he = fan[k]
        if not mesh.is_interior(he) or mesh.face(he) != f:
            continue
        var c = p.in_face(mesh, f).face_coords
        var i = halfedge_index_in_triangle(mesh, he)
        var w_a = c[(i + 1) % 3]
        var w_b = c[(i + 2) % 3]
        if w_a + w_b <= 0:
            return -1.0
        var pos = Float64(k) + w_b / (w_a + w_b)
        if cyclic and pos >= Float64(len(fan)):
            pos -= Float64(len(fan))
        return pos
    raise GeometryError(
        .internal, "fmm_distance: internal error: segment not at its vertex"
    )


def _fan_sides(
    mesh: ManifoldSurfaceMesh,
    nodes: List[SurfacePoint],
    segs: List[_SegmentFaces],
    closed: Bool,
    mut st: _State,
) raises GeometryError:
    """Sets, around each vertex of the curve (not an open curve's ends),
    the side of each neighbor: left if it is in the counterclockwise sweep
    from the curve's way out to its way back in."""
    var n = len(nodes)
    for i in range(n):
        if nodes[i].type != SurfacePointType.VERTEX:
            continue
        if not closed and (i == 0 or i == n - 1):
            continue
        var v = nodes[i].vertex
        var fan = _fan(mesh, v)
        var cyclic = not mesh.is_boundary(v)
        var back = _direction(
            mesh, fan, cyclic, nodes[(i - 1 + n) % n], segs[(i - 1 + n) % n]
        )
        var out = _direction(mesh, fan, cyclic, nodes[(i + 1) % n], segs[i])
        if back < 0 or out < 0 or back == out:
            continue
        for j in range(len(fan)):
            var pos = Float64(j)
            if pos == back or pos == out:
                continue
            _set_side(st, mesh.tip_vertex(fan[j]), _in_sweep(out, back, pos))


def _init_signs(
    mesh: ManifoldSurfaceMesh,
    curves: List[List[InitialDistance]],
    mut st: _State,
    mut next_label: Int,
) raises GeometryError:
    """Sets the side of every vertex next to the curves (in a face a curve
    passes through, or a neighbor of a curve's vertex): -1 on the left,
    +1 on the right; the curves' own vertices +1. The front carries the
    sides on from there, never across a curve, since a vertex it reaches
    unsigned has no face the curve crosses."""
    for v in mesh.vertices():
        st.signs[v] = 0
    for curve in curves:
        # the distinct points; closed if the last is the first
        var nodes = List[SurfacePoint]()
        for x in curve:
            if len(nodes) == 0 or not (nodes[len(nodes) - 1] == x.point):
                nodes.append(x.point)
        var closed = len(nodes) >= 3 and nodes[0] == nodes[len(nodes) - 1]
        if closed:
            _ = nodes.pop()
        var n_seg = len(nodes) if closed else len(nodes) - 1
        var segs = List[_SegmentFaces]()
        for k in range(n_seg):
            segs.append(
                _segment_faces(mesh, nodes[k], nodes[(k + 1) % len(nodes)])
            )
        _fan_sides(mesh, nodes, segs, closed, st)
        _face_sides(mesh, nodes, segs, closed, st)
    for curve in curves:
        for i in range(len(curve) - 1):
            var common_edge = shared_edge(
                mesh, curve[i].point, curve[i + 1].point
            )
            if common_edge != Edge():
                st.mark_source_base_edge(common_edge, next_label)
                next_label += 1
    # vertices on a curve are positive
    for curve in curves:
        for x in curve:
            if x.point.type == SurfacePointType.VERTEX:
                st.signs[x.point.vertex] = 1


def _init_distances(
    mesh: ManifoldSurfaceMesh,
    lengths: EdgeData[Float64],
    curves: List[List[InitialDistance]],
    mut st: _State,
    mut next_label: Int,
):
    """Adds each source's distances to the vertices of its element, under
    one new label per source."""
    for curve in curves:
        for x in curve:
            ref p = x.point
            var label = next_label
            next_label += 1
            match p.type:
                case .VERTEX:
                    st.add_candidate(p.vertex, x.distance, label)
                    st.is_source[p.vertex] = True
                case .EDGE:
                    var v_a = mesh.first_vertex(p.edge)
                    var v_b = mesh.second_vertex(p.edge)
                    var l = lengths[p.edge]
                    st.add_candidate(
                        v_a,
                        x.distance + Float64(st.signs[v_a]) * p.t_edge * l,
                        label,
                    )
                    st.add_candidate(
                        v_b,
                        x.distance
                        + Float64(st.signs[v_b]) * (1.0 - p.t_edge) * l,
                        label,
                    )
                    st.is_source[v_a] = True
                    st.is_source[v_b] = True
                    st.mark_source_base_edge(p.edge, label)
                case _:
                    var he = mesh.halfedge(p.face)
                    var he1 = mesh.next(he)
                    var he2 = mesh.next(he1)
                    var v_a = mesh.vertex(he)
                    var v_b = mesh.vertex(he1)
                    var v_c = mesh.vertex(he2)
                    var l_ab = lengths[mesh.edge(he)]
                    var l_bc = lengths[mesh.edge(he1)]
                    var l_ca = lengths[mesh.edge(he2)]
                    var l_ab2 = l_ab * l_ab
                    var l_bc2 = l_bc * l_bc
                    var l_ca2 = l_ca * l_ca
                    var u = p.face_coords.x
                    var v = p.face_coords.y
                    var w = p.face_coords.z
                    # squared distances from the point to A, B, C
                    var dist2_a = (
                        l_ab2 * (v * (1.0 - u))
                        + l_ca2 * (w * (1.0 - u))
                        - l_bc2 * v * w
                    )
                    var dist2_b = (
                        l_ab2 * (u * (1.0 - v))
                        + l_bc2 * (w * (1.0 - v))
                        - l_ca2 * u * w
                    )
                    var dist2_c = (
                        l_ca2 * (u * (1.0 - w))
                        + l_bc2 * (v * (1.0 - w))
                        - l_ab2 * u * v
                    )
                    st.add_candidate(
                        v_a,
                        x.distance
                        + Float64(st.signs[v_a]) * sqrt(max(0.0, dist2_a)),
                        label,
                    )
                    st.add_candidate(
                        v_b,
                        x.distance
                        + Float64(st.signs[v_b]) * sqrt(max(0.0, dist2_b)),
                        label,
                    )
                    st.add_candidate(
                        v_c,
                        x.distance
                        + Float64(st.signs[v_c]) * sqrt(max(0.0, dist2_c)),
                        label,
                    )
                    st.is_source[v_a] = True
                    st.is_source[v_b] = True
                    st.is_source[v_c] = True
                    st.mark_source_base_edge(mesh.edge(he), label)
                    st.mark_source_base_edge(mesh.edge(he1), label)
                    st.mark_source_base_edge(mesh.edge(he2), label)


def _update_across(
    mesh: ManifoldSurfaceMesh,
    lengths: EdgeData[Float64],
    angles: CornerData[Float64],
    mut st: _State,
    curr_v: Vertex,
    curr_dist: Float64,
    neigh: Vertex,
    len_a_he: Halfedge,
    len_b_he: Halfedge,
    corner_he: Halfedge,
    label: Int,
):
    """Makes the eikonal update of a triangle's third vertex (the tail of
    `corner_he`) from `curr_v` and its settled neighbor `neigh`."""
    var new_vert = mesh.vertex(corner_he)
    if st.finalized[new_vert] or st.is_source[new_vert]:
        return
    var len_b = lengths[mesh.edge(len_b_he)]
    var len_a = lengths[mesh.edge(len_a_he)]
    var theta = angles[mesh.corner(corner_he)]
    if st.signs[new_vert] == 0:
        # geometry-central falls back to the sign of `he.next().vertex()`,
        # which is curr_v itself
        st.signs[new_vert] = st.signs[curr_v]
    if not (
        st.same_side(curr_v, new_vert) and st.same_side(neigh, new_vert)
    ) and not (st.is_source[curr_v] and st.is_source[neigh]):
        return
    var new_dist = _eikonal_distance(
        len_a,
        len_b,
        theta,
        st.distances[neigh],
        curr_dist,
        st.signs[new_vert],
    )
    st.add_candidate(new_vert, new_dist, label)


def _fmm(
    mesh: ManifoldSurfaceMesh,
    lengths: EdgeData[Float64],
    angles: CornerData[Float64],
    curves: List[List[InitialDistance]],
    signed: Bool,
) raises GeometryError -> VertexData[Float64]:
    """Runs the method on a mesh's edge lengths and corner angles."""
    if not mesh.is_triangular():
        raise GeometryError(
            .unsupported, "fmm_distance: the mesh must be a triangle mesh"
        )
    var st = _State(mesh)
    var next_label = 0
    if signed:
        _init_signs(mesh, curves, st, next_label)
    _init_distances(mesh, lengths, curves, st, next_label)

    var n_found = 0
    var n_vert = mesh.n_vertices()
    while n_found < n_vert and len(st.front) > 0:
        var e = st.front.pop(st.signs)
        var curr_dist = e.dist
        var curr_v = e.v
        var curr_label = e.label
        # skip stale entries
        if (
            st.finalized[curr_v]
            or curr_dist != st.distances[curr_v]
            or curr_label != st.source_labels[curr_v]
        ):
            continue
        st.distances[curr_v] = curr_dist
        st.finalized[curr_v] = True
        n_found += 1

        for he in mesh.incoming_halfedges(curr_v):
            var neigh = mesh.vertex(he)
            # along the edge
            if not st.finalized[neigh] and not st.is_source[neigh]:
                if st.signs[neigh] == 0:
                    st.signs[neigh] = st.signs[curr_v]
                if not st.same_side(curr_v, neigh):
                    continue
                var new_dist = (
                    curr_dist
                    + Float64(st.signs[neigh]) * lengths[mesh.edge(he)]
                )
                st.add_candidate(neigh, new_dist, curr_label)
                continue

            # across the triangles on either side, if the edge's other end
            # was reached from the same source (or both ends are sources on
            # an edge of one)
            var use_base_edge = (
                st.source_labels[neigh] != curr_label
                and st.is_source[curr_v]
                and st.is_source[neigh]
                and st.is_source_base_edge[mesh.edge(he)]
            )
            if st.source_labels[neigh] != curr_label and not use_base_edge:
                continue
            var label = st.source_base_labels[
                mesh.edge(he)
            ] if use_base_edge else curr_label
            if mesh.is_interior(he):
                var n1 = mesh.next(he)
                var n2 = mesh.next(n1)
                _update_across(
                    mesh,
                    lengths,
                    angles,
                    st,
                    curr_v,
                    curr_dist,
                    neigh,
                    n1,
                    n2,
                    n2,
                    label,
                )
            var he_t = mesh.twin(he)
            if mesh.is_interior(he_t):
                var n1 = mesh.next(he_t)
                var n2 = mesh.next(n1)
                _update_across(
                    mesh,
                    lengths,
                    angles,
                    st,
                    curr_v,
                    curr_dist,
                    neigh,
                    n2,
                    n1,
                    n2,
                    label,
                )
    return st^.into_distances()
