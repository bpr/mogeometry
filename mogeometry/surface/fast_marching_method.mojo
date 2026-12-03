# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# fast_marching_method.h and src/surface/fast_marching_method.cpp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE. The priority queue follows
# libstdc++'s std::priority_queue (GPL-3.0 with the GCC Runtime Library
# Exception), so that ties pop in the same order.
# ===----------------------------------------------------------------------=== #
"""
The fast marching method (`mogeometry.surface.fast_marching_method`)
====================================================================
Kimmel and Sethian's fast marching method ("Computing geodesic paths on
manifolds", 1998) for the geodesic distance on a triangle mesh: a
front grows from the sources in order of distance, each vertex taking
the smallest distance a triangle with two settled vertices gives it
(the planar wave through them, when it arrives from inside the
triangle; else along an edge). Unlike the heat method it needs no
linear solve. Its error shrinks with the mesh size (on a flat grid it
is an upper bound on the distance, exact along the grid lines).

```mojo
var d = fmm_distance(geom, [InitialDistance(v)])
var d2 = fmm_distance(geom, [InitialDistance(a), InitialDistance(b, 0.3)])
var phi = fmm_distance(geom, [loop], signed=True)  # loop: a closed curve
```

Sources are surface points (at vertices, on edges, in faces) with
initial distances (often 0). Unsigned, they are a set of points; signed
(`signed=True`), each list is a curve whose consecutive points share a
face, and the distance is positive on the curve's right and negative on
its left (the opposite of the signed heat method's convention).

Signed distance is geometry-central's, with its limits. The curve's
vertices count as positive; each segment gives the vertices of its face
(or of the faces beside its edge) the side of the segment's line they
are on; around each of the curve's vertices, one pass puts an unsigned
vertex after a negative one on the negative side; every other vertex
takes the sign of the neighbor that reaches it first. So the result is
right where every vertex next to the curve gets its true side, as
around a counterclockwise square of edges (negative inside, exact),
and wrong where one does not, the positive sign then flooding the
negative side: a curve vertex with a wide sector on its negative side
(the same square clockwise), or a curve that bends inside a face (a
segment's line need not separate the face's vertices as the curve
does). geometry-central's documentation recommends the signed heat
method (`SignedHeatSolver`) for robust signed distance.

Obtuse triangles get geometry-central's approximation: the smallest of
the two edge paths and the distance to the opposite edge plus the
larger of the two settled distances (no unfolding).

Differences from geometry-central: `FMMDistance` is `fmm_distance`; a
source is an `InitialDistance` (a point and its distance) instead of a
`std::pair`; `sign` is the keyword `signed`; empty curves are skipped
(geometry-central's loop over a signed curve's segments underflows).
A segment that starts on an edge sides that edge's ends by a vector
along the edge, which geometry-central's `BarycentricVector` negates
(`barycentric_vector`'s doc string) and the port does not; where no
later segment overwrites them (a curve through points on the edges
around a vertex), the port's signs are right and geometry-central's
swapped. On a boundary vertex of a signed curve, geometry-central's walk around the
vertex's faces (`next().next().twin()`) runs off the vertex at the
boundary and around the boundary loop, setting signs near other
boundary vertices, until it comes back; here it stops at the boundary,
having visited all of the vertex's faces. The priority queue is
libstdc++'s binary heap, the same algorithm, so that entries of equal
priority pop in geometry-central's order.
"""

from std.math import cos, inf, isfinite, sin, sqrt

from mogeometry.surface.barycentric_vector import BarycentricVector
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
    shared_edge,
    shared_face,
)
from mogeometry.utilities.utilities import PI


struct InitialDistance(ImplicitlyCopyable, Movable):
    """A source of the fast marching method: a point and its distance."""

    var point: SurfacePoint
    """The point."""
    var distance: Float64
    """The distance there."""

    def __init__(out self, point: SurfacePoint, distance: Float64 = 0.0):
        """A source at a surface point.

        Args:
            point: The point.
            distance: The distance there.
        """
        self.point = point
        self.distance = distance

    def __init__(out self, v: Vertex, distance: Float64 = 0.0):
        """A source at a vertex.

        Args:
            v: The vertex.
            distance: The distance there.
        """
        self.point = SurfacePoint(v)
        self.distance = distance


def fmm_distance[
    G: IntrinsicGeometry
](
    mut geom: G,
    curves: List[List[InitialDistance]],
    *,
    signed: Bool = False,
) raises -> VertexData[Float64]:
    """The geodesic distance from sources, by the fast marching method.

    Parameters:
        G: The geometry type.

    Args:
        geom: The geometry of a triangle mesh.
        curves: The sources, in lists: each a set of points (unsigned)
            or a curve (signed: consecutive points share a face).
        signed: Whether the distance is signed across the curves
            (positive on their right; closed curves).

    Returns:
        The distance at each vertex (infinite where the front does not
        reach: components without a source).

    Raises:
        If a face is not a triangle, or (signed) consecutive points of
        a curve share no face.
    """
    comptime Q = Quantity
    geom.require[Q.EDGE_LENGTHS]()
    geom.require[Q.CORNER_ANGLES]()
    var out = _fmm(
        geom.mesh(), geom.edge_lengths(), geom.corner_angles(), curves, signed
    )
    geom.unrequire[Q.CORNER_ANGLES]()
    geom.unrequire[Q.EDGE_LENGTHS]()
    return out^


def fmm_distance[
    G: IntrinsicGeometry
](
    mut geom: G,
    sources: List[InitialDistance],
    *,
    signed: Bool = False,
) raises -> VertexData[Float64]:
    """The geodesic distance from sources, by the fast marching method:
    one set of points, or one curve.

    Parameters:
        G: The geometry type.

    Args:
        geom: The geometry of a triangle mesh.
        sources: The sources (signed: a curve, consecutive points
            sharing a face).
        signed: Whether the distance is signed across the curve
            (positive on its right; a closed curve).

    Returns:
        The distance at each vertex (infinite where the front does not
        reach).

    Raises:
        If a face is not a triangle, or (signed) consecutive points
        share no face.
    """
    var curves = List[List[InitialDistance]]()
    curves.append(sources.copy())
    return fmm_distance(geom, curves, signed=signed)


# ===----------------------------------------------------------------------=== #
# The eikonal update in a triangle
# ===----------------------------------------------------------------------=== #


def _min(x: Float64, y: Float64) -> Float64:
    """`std::min`: `x` unless `y` is less (so NaN in `y` loses)."""
    return y if y < x else x


def _eikonal_distance(
    a: Float64,
    b: Float64,
    theta: Float64,
    d_a: Float64,
    d_b: Float64,
    sign: Int,
) -> Float64:
    """The distance at a triangle's third vertex `C` from settled
    vertices `A` (at `d_a`) and `B` (at `d_b`): `a = |BC|`, `b = |AC|`,
    `theta` the angle at `C` (geometry-central's
    `eikonalDistanceSubroutine`, with its names)."""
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
        if u < s * t and a * c_theta < y and y < a / c_theta:
            return d_a + t
        return _min(b * s + d_a, a * s + d_b)
    # obtuse at C: every point of AB is within max(dA, dB), so C is within
    # that plus its altitude over AB
    var max_dist = max(s * d_a, s * d_b)
    var c = sqrt(a * a + b * b - 2 * a * b * cos(theta))
    var area = 0.5 * sin(theta) * a * b
    var altitude = 2 * area / c
    var base_dist = max_dist + altitude
    return _min(_min(b * s + d_a, a * s + d_b), s * base_dist)


# ===----------------------------------------------------------------------=== #
# The front: libstdc++'s binary heap
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _Entry(ImplicitlyCopyable, Movable):
    var dist: Float64
    var v: Vertex
    var label: Int


def _below(left: _Entry, right: _Entry, signs: VertexData[Int]) -> Bool:
    """geometry-central's comparator: whether `left` pops after `right`
    (it reads the current signs, which change while entries wait)."""
    var sl = signs[left.v]
    var sr = signs[right.v]
    if sl != sr:
        # an edge across the source; the positive vertex lies on it
        return sl != 1
    return Float64(sl) * left.dist > Float64(sr) * right.dist


struct _Front(Movable, Sized):
    """`std::priority_queue<Entry, std::vector<Entry>, cmp>`: the same
    sift-up and sift-down as libstdc++'s `push_heap` and `pop_heap`."""

    var heap: List[_Entry]

    def __init__(out self):
        self.heap = List[_Entry]()

    def __len__(self) -> Int:
        return len(self.heap)

    def _sift_up(
        mut self,
        var hole: Int,
        top: Int,
        value: _Entry,
        signs: VertexData[Int],
    ):
        """libstdc++'s `__push_heap`."""
        var parent = (hole - 1) // 2
        while hole > top and _below(self.heap[parent], value, signs):
            self.heap[hole] = self.heap[parent]
            hole = parent
            parent = (hole - 1) // 2
        self.heap[hole] = value

    def push(mut self, e: _Entry, signs: VertexData[Int]):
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


# ===----------------------------------------------------------------------=== #
# The method
# ===----------------------------------------------------------------------=== #


struct _State(Movable):
    var distances: VertexData[Float64]
    var signs: VertexData[Int]
    var finalized: VertexData[Bool]
    var is_source: VertexData[Bool]
    var source_labels: VertexData[Int]
    var is_source_base_edge: EdgeData[Bool]
    var source_base_labels: EdgeData[Int]
    var front: _Front

    def __init__(out self, mesh: ManifoldSurfaceMesh):
        self.distances = VertexData[Float64](mesh, inf[DType.float64]())
        self.signs = VertexData[Int](mesh, 1)
        self.finalized = VertexData[Bool](mesh, False)
        self.is_source = VertexData[Bool](mesh, False)
        self.source_labels = VertexData[Int](mesh, -1)
        self.is_source_base_edge = EdgeData[Bool](mesh, False)
        self.source_base_labels = EdgeData[Int](mesh, -1)
        self.front = _Front()

    def into_distances(deinit self) -> VertexData[Float64]:
        return self.distances^

    def improves(self, v: Vertex, candidate: Float64) -> Bool:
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
        if not self.improves(v, candidate):
            return
        self.distances[v] = candidate
        self.source_labels[v] = label
        self.front.push(_Entry(candidate, v, label), self.signs)

    def mark_source_base_edge(mut self, e: Edge, label: Int):
        self.is_source_base_edge[e] = True
        if self.source_base_labels[e] == -1:
            self.source_base_labels[e] = label


def _init_signs(
    mesh: ManifoldSurfaceMesh,
    lengths: EdgeData[Float64],
    curves: List[List[InitialDistance]],
    mut st: _State,
    mut next_label: Int,
) raises:
    """The signs of the vertices near the curves: of each segment's
    face's (faces') vertices by side, then the curve's vertices positive,
    then the third vertices of faces around those whose sides differ."""
    for v in mesh.vertices():
        st.signs[v] = 0
    for curve in curves:
        for i in range(len(curve) - 1):
            ref p_a = curve[i].point
            ref p_b = curve[i + 1].point
            var common_edge = shared_edge(mesh, p_a, p_b)
            if common_edge != Edge():
                # the third vertices of the faces on either side
                var he = mesh.halfedge(common_edge)
                var third = mesh.tip_vertex(mesh.next(he))
                st.signs[third] = -1 if mesh.vertex(he) == p_a.vertex else 1
                if not mesh.is_boundary(common_edge):
                    st.signs[mesh.tip_vertex(mesh.next(mesh.twin(he)))] = -(
                        st.signs[third]
                    )
            else:
                var common_face = shared_face(mesh, p_a, p_b)
                if common_face == Face():
                    raise Error(
                        "fmm_distance: for signed distance, consecutive"
                        " points of a curve must share a face"
                    )
                var tangent = BarycentricVector.between(mesh, p_a, p_b)
                var normal = -tangent.rotate90(mesh, lengths)
                for v in mesh.adjacent_vertices(common_face):
                    var u = BarycentricVector.between(
                        mesh, p_a, SurfacePoint(v)
                    )
                    st.signs[v] = 1 if normal.dot(mesh, lengths, u) > 0 else -1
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
    # around a curve's vertex, a face whose other two vertices are on
    # opposite sides puts its unsigned third vertex on the negative one
    for curve in curves:
        for x in curve:
            if x.point.type != SurfacePointType.VERTEX:
                continue
            var p = x.point.vertex
            var start = mesh.halfedge(p)
            var he = start
            while True:
                if not mesh.is_interior(he):
                    break
                var tip = mesh.tip_vertex(he)
                var third = mesh.tip_vertex(mesh.next(he))
                if (
                    st.signs[tip] != 0
                    and st.signs[tip] != st.signs[p]
                    and st.signs[third] == 0
                ):
                    st.signs[third] = -1
                he = mesh.twin(mesh.next(mesh.next(he)))
                if he == start:
                    break


def _init_distances(
    mesh: ManifoldSurfaceMesh,
    lengths: EdgeData[Float64],
    curves: List[List[InitialDistance]],
    mut st: _State,
    mut next_label: Int,
):
    """Each source's distances to the vertices of its element, under one
    new label per source."""
    for curve in curves:
        for x in curve:
            ref p = x.point
            var label = next_label
            next_label += 1
            if p.type == SurfacePointType.VERTEX:
                st.add_candidate(p.vertex, x.distance, label)
                st.is_source[p.vertex] = True
            elif p.type == SurfacePointType.EDGE:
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
                    x.distance + Float64(st.signs[v_b]) * (1.0 - p.t_edge) * l,
                    label,
                )
                st.is_source[v_a] = True
                st.is_source[v_b] = True
                st.mark_source_base_edge(p.edge, label)
            else:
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
    """The eikonal update of a triangle's third vertex (the tail of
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
) raises -> VertexData[Float64]:
    if not mesh.is_triangular():
        raise Error("fmm_distance: the mesh must be a triangle mesh")
    var st = _State(mesh)
    var next_label = 0
    if signed:
        _init_signs(mesh, lengths, curves, st, next_label)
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
