# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# marching_triangles.h and src/surface/marching_triangles.cpp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Extracts the level sets of a function on the vertices as curves of
surface points.

`marching_triangles()` takes a value at each vertex, interpolated
linearly over each triangle, and returns the curves where it equals an
iso value. Each face the level set crosses gives one segment: between
the points where it crosses two edges (at the linear interpolation of
the edge's end values) or passes through a vertex exactly at the iso
value. Segments are oriented so that smaller values lie on their left
(a closed curve runs counterclockwise around a region below the iso
value), and joined end to end into curves; a closed curve repeats its
first point at its end. A level set that only touches a face (at one
vertex) or covers a whole face is left out, since it is not a curve
there.

*Differences from geometry-central:* the iso value is `iso_value`
(geometry-central's `isoval`). The segments are joined in the same
order, so the curves come out the same, but through per-point lists
instead of a search of every remaining segment at each step, and points
are found by key instead of a search of all points: linear time instead
of quadratic.

*Where geometry-central is wrong:* along an edge whose two ends both
lie exactly on the iso value, in three ways.

- The edge is a segment of each of its two faces. When the faces' third
  vertices lie on opposite sides, the level set crosses the surface
  along the edge, and geometry-central returns that segment twice, as
  two separate curves (in its test data, two triangles valued
  `0, -1, 0, 1`).
- When the third vertices lie on the same side, the level set only
  touches the edge, and geometry-central returns a curve that runs
  along the edge and back.
- It orients such a segment backwards, with the larger values on its
  left, because its `between(a, b)` along an edge is `a - b` (see
  `barycentric_vector`).

Here such an edge is a segment once where the level set crosses there
(from the face below the iso value), oriented as every other segment,
and not at all where it only touches, as geometry-central already
treats a level set that touches a face at one vertex; at the mesh
boundary, or next to a face lying wholly on the iso value, it is a
segment once.

Examples:

```mojo
var curves = marching_triangles(geom, heights, 0.5)
for curve in curves:
    print(len(curve))  # the number of points along each curve
```
"""

from std.math import isfinite

from mogeometry.errors import GeometryError
from mogeometry.surface.barycentric_vector import BarycentricVector
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.halfedge_element_types import (
    Edge,
    Face,
    Vertex,
    VertexData,
)
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.surface_point import SurfacePoint, SurfacePointType

comptime _BELOW = 0
comptime _EQUAL = 1
comptime _ABOVE = 2
comptime _INVALID = 3


def _iso_sign(x: Float64, iso: Float64) -> Int:
    """Returns which side of `iso` the value `x` is on (`_INVALID` if
    either is not finite)."""
    if not isfinite(x) or not isfinite(iso):
        return _INVALID
    if x < iso:
        return _BELOW
    if x > iso:
        return _ABOVE
    return _EQUAL


def _add_unique(mut hits: List[SurfacePoint], p: SurfacePoint):
    """Appends `p` to `hits` unless it is there already."""
    for q in hits:
        if q == p:
            return
    hits.append(p)


def _add_edge_hits(
    mesh: ManifoldSurfaceMesh,
    e: Edge,
    u: VertexData[Float64],
    iso: Float64,
    mut hits: List[SurfacePoint],
):
    """Appends where the level set meets an edge: its ends that lie on
    the iso value, or the point where it crosses the edge."""
    var h = mesh.halfedge(e)
    var v0 = mesh.vertex(h)
    var v1 = mesh.tip_vertex(h)
    var u0 = u[v0]
    var u1 = u[v1]
    var s0 = _iso_sign(u0, iso)
    var s1 = _iso_sign(u1, iso)
    if s0 == _INVALID or s1 == _INVALID:
        return
    if s0 == _EQUAL or s1 == _EQUAL:
        if s0 == _EQUAL:
            _add_unique(hits, SurfacePoint(v0))
        if s1 == _EQUAL:
            _add_unique(hits, SurfacePoint(v1))
        return
    if s0 != s1:
        var t = (iso - u0) / (u1 - u0)
        _add_unique(hits, SurfacePoint(e, max(0.0, min(1.0, t))))


def _iso_edge_is_segment(
    mesh: ManifoldSurfaceMesh,
    f: Face,
    a: Vertex,
    b: Vertex,
    u: VertexData[Float64],
    iso: Float64,
) -> Bool:
    """Returns whether the edge `ab` of `f`, with both ends on the iso
    value, is a segment of the level set to emit from `f`: once where the
    level set crosses along it, never where it only touches it."""
    var h = mesh.halfedge(f)
    while not (
        (mesh.vertex(h) == a and mesh.tip_vertex(h) == b)
        or (mesh.vertex(h) == b and mesh.tip_vertex(h) == a)
    ):
        h = mesh.next(h)
    var side = _iso_sign(u[mesh.vertex(mesh.next(mesh.next(h)))], iso)
    if side != _BELOW and side != _ABOVE:
        return False
    var twin = mesh.twin(h)
    if not mesh.is_interior(twin):
        return True
    var other = _iso_sign(u[mesh.vertex(mesh.next(mesh.next(twin)))], iso)
    if other != _BELOW and other != _ABOVE:
        return True
    return side != other and side == _BELOW


@fieldwise_init
struct _Segment(Copyable, Movable):
    """Holds an oriented segment between two points of the level set."""

    var start: Int
    """The index of its first point."""
    var end: Int
    """The index of its second point."""


struct _PointsOnLevelSet(Movable):
    """Holds the points of the level set, each once, found by key."""

    var points: List[SurfacePoint]
    """The points, in order of discovery."""
    var index: Dict[Int, Int]
    """Each point's index in `points`, by its key: a vertex's index, or
    the number of vertices plus an edge's index (an edge is crossed at one
    point at most)."""
    var n_vertices: Int
    """The number of vertices, to offset the edges' keys."""

    def __init__(out self, n_vertices: Int):
        """Creates an empty set.

        Args:
            n_vertices: The number of vertices of the mesh.
        """
        self.points = List[SurfacePoint]()
        self.index = Dict[Int, Int]()
        self.n_vertices = n_vertices

    def find_or_add(mut self, p: SurfacePoint) raises GeometryError -> Int:
        """Returns the index of `p`, adding it if it is new.

        Args:
            p: A vertex point or an edge point.

        Returns:
            Its index.
        """
        var key = p.vertex.index()
        if p.type == SurfacePointType.EDGE:
            key = self.n_vertices + p.edge.index()
        if case .some(found) = self.index.get(key):
            return found
        self.index[key] = len(self.points)
        self.points.append(p)
        return len(self.points) - 1


def _join(segments: List[_Segment], n_points: Int) -> List[List[_Segment]]:
    """Returns the segments joined into chains, as geometry-central's
    `get_curve_components` joins them: take the last segment left, extend
    its front by the first segment left that starts where it ends, as
    long as there is one, then its back by the first that ends where it
    starts."""
    var n = len(segments)
    var used = List[Bool](length=n, fill=False)
    # the segments starting (ending) at each point, in order
    var starting = List[List[Int]](length=n_points, fill=List[Int]())
    var ending = List[List[Int]](length=n_points, fill=List[Int]())
    for i in range(n):
        starting[segments[i].start].append(i)
        ending[segments[i].end].append(i)
    # the first entry of each list that may still be unused
    var next_starting = List[Int](length=n_points, fill=0)
    var next_ending = List[Int](length=n_points, fill=0)

    var chains = List[List[_Segment]]()
    var last = n - 1
    while True:
        while last >= 0 and used[last]:
            last -= 1
        if last < 0:
            break
        used[last] = True
        var chain = List[_Segment]()
        chain.append(segments[last].copy())
        # extend the front
        var point = segments[last].end
        while True:
            ref candidates = starting[point]
            var k = next_starting[point]
            while k < len(candidates) and used[candidates[k]]:
                k += 1
            next_starting[point] = k
            if k == len(candidates):
                break
            var i = candidates[k]
            used[i] = True
            chain.append(segments[i].copy())
            point = segments[i].end
        # extend the back
        var front = List[_Segment]()
        point = segments[last].start
        while True:
            ref candidates = ending[point]
            var k = next_ending[point]
            while k < len(candidates) and used[candidates[k]]:
                k += 1
            next_ending[point] = k
            if k == len(candidates):
                break
            var i = candidates[k]
            used[i] = True
            front.append(segments[i].copy())
            point = segments[i].start
        var joined = List[_Segment]()
        for k in range(len(front) - 1, -1, -1):
            joined.append(front[k].copy())
        for s in chain:
            joined.append(s.copy())
        chains.append(joined^)
    return chains^


def marching_triangles(
    mut geom: Some[IntrinsicGeometry],
    u: VertexData[Float64],
    iso_value: Float64 = 0.0,
) raises GeometryError -> List[List[SurfacePoint]]:
    """Returns the curves on which a function, linear over each triangle,
    equals an iso value.

    Each curve is a list of vertex and edge points, consecutive points
    sharing a face, oriented with smaller values on its left; a closed
    curve repeats its first point at its end. Where values are not finite
    the level set is left out.

    Args:
        geom: The geometry (a triangle mesh); its edge lengths orient the
            segments.
        u: The value at each vertex.
        iso_value: The value whose level set is traced (defaults to 0).

    Returns:
        The curves, in geometry-central's order.

    Raises:
        GeometryError: If the mesh is not triangular.

    Examples:

    ```mojo
    var curves = marching_triangles(geom, heights, 0.5)
    print(curves[0][0])  # the first point of the first curve
    ```
    """
    if not geom.mesh().is_triangular():
        raise GeometryError(
            .unsupported, "marching_triangles: the mesh must be triangular"
        )
    geom.require[Quantity.EDGE_LENGTHS]()
    ref mesh = geom.mesh()
    ref lengths = geom.edge_lengths()
    var points = _PointsOnLevelSet(mesh.n_vertices())
    var segments = List[_Segment]()
    for f in mesh.faces():
        var hits = List[SurfacePoint]()
        var gradient = BarycentricVector(f)
        for he in mesh.adjacent_halfedges(f):
            _add_edge_hits(mesh, mesh.edge(he), u, iso_value, hits)
            # the gradient, up to a positive factor: the sum of each
            # vertex's value times its opposite edge turned a quarter turn
            var opposite = BarycentricVector.along_halfedge(
                mesh, mesh.next(he), f
            )
            var perp = opposite.rotate90(mesh, lengths)
            gradient = gradient.add(mesh, perp * u[mesh.vertex(he)])
        if len(hits) != 2:
            # none: no level set; one: it touches a vertex; three: the
            # face lies on the iso value
            continue
        if (
            hits[0].type == SurfacePointType.VERTEX
            and hits[1].type == SurfacePointType.VERTEX
            and not _iso_edge_is_segment(
                mesh, f, hits[0].vertex, hits[1].vertex, u, iso_value
            )
        ):
            continue
        var a = points.find_or_add(hits[0])
        var b = points.find_or_add(hits[1])
        var tangent = BarycentricVector.between(mesh, hits[0], hits[1])
        var normal = -tangent.in_face(mesh, f).rotate90(mesh, lengths)
        if normal.dot(mesh, lengths, gradient) > 0.0:
            segments.append(_Segment(a, b))
        else:
            segments.append(_Segment(b, a))

    var curves = List[List[SurfacePoint]]()
    for chain in _join(segments, len(points.points)):
        var curve = List[SurfacePoint]()
        for s in chain:
            curve.append(points.points[s.start])
        curve.append(points.points[chain[len(chain) - 1].end])
        curves.append(curve^)
    geom.unrequire[Quantity.EDGE_LENGTHS]()
    return curves^
