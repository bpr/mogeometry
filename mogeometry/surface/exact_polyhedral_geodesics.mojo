# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's
# include/geometrycentral/surface/exact_polyhedral_geodesics.h and
# src/surface/exact_polyhedral_geodesics.cpp (commit 019669d, MIT License,
# Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""
Geodesic distance within a radius (`mogeometry.surface.exact_polyhedral_geodesics`)
===================================================================================
The exact polyhedral geodesic distance from a vertex to every vertex
within a radius, by unfolding: every straight line from the center
through a strip of unfolded faces is followed until it leaves the
radius, and new lines start at each saddle or boundary vertex reached
(where shortest paths can bend). It touches only the faces within the
radius, so it suits small queries on large meshes, but the number of
strips grows exponentially with the radius (MMP, in
`exact_geodesics`, does not); keep the radius to a few edge lengths.

```mojo
var near = vertex_geodesic_distance_within_radius(geom, v, 0.1)
for entry in near.items():
    print(entry.key, entry.value)
```

Differences from geometry-central: `vertexGeodesicDistanceWithinRadius`
returns a `Dict[Vertex, Float64]` (in the order vertices were first
reached) instead of an `unordered_map`; a mesh that is not triangular
raises. geometry-central's `ExactPolyhedralGeodesics` class, commented
out in its source, is not ported.

Where geometry-central is wrong, the port is not: its test of which
side of a line a point lies on (lenient, so that lines through a vertex
are followed on both sides) allows a cross product down to
`-1e-6 * max(|p1|, |p2|)`, a length compared with an area, so how
lenient it is depends on the mesh's units. On bob (`bob_small.ply`)
scaled by 1e-3 it follows lines through surface that is not there, and
a distance comes out short by 4e-6 of the radius; by 1e-4, short by
5e-4; by 1e-5, it accepts lines at almost any angle and runs out of
memory. Here the bound is on the sine of the angle,
`-1e-6 * |p1| * |p2|`, so scaling the mesh scales the distances.
Saddle and boundary vertices reached again by a shorter path start
their lines again from a work list instead of by recursion.
"""

from std.collections import Dict
from std.math import pi

from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.halfedge_element_types import (
    EdgeData,
    Halfedge,
    Vertex,
    VertexData,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.utilities.elementary_geometry import (
    layout_triangle_vertex,
    point_line_segment_distance,
)
from mogeometry.utilities.vector2 import Vector2

comptime _LINESIDE_EPS = 1e-6


@fieldwise_init
struct _Spawn(Copyable, Movable):
    """A vertex to start lines from, at a distance."""

    var vertex: Vertex
    var distance: Float64


@fieldwise_init
struct _UnfoldingEdge(Copyable, Movable):
    """An edge to unfold across, in the plane of the current strip, with
    the center (or the vertex the lines start from) at the origin."""

    var across: Halfedge
    """The halfedge on the side unfolded into."""
    var left: Vector2
    """The left end of the edge."""
    var right: Vector2
    """The right end of the edge."""
    var left_limit: Vector2
    """The left side of the cone of lines still through the strip."""
    var right_limit: Vector2
    """The right side of that cone."""
    var offset: Float64
    """The distance to the origin of the lines."""


def _is_ccw(p1: Vector2, p2: Vector2) -> Bool:
    return p1.cross(p2) > 0.0


def _is_strictly_ccw(p1: Vector2, p2: Vector2) -> Bool:
    """Whether `p2` is counterclockwise of `p1` seen from the origin, or
    clockwise by an angle whose sine is under 1e-6 (geometry-central's
    `isStrictlyCCW`, which prefers true where rounding decides, so that
    a line through a vertex is followed on both sides; scaled by both
    lengths instead of the longer one)."""
    return p1.cross(p2) > -_LINESIDE_EPS * p1.norm() * p2.norm()


struct _Search:
    """geometry-central's `SparsePolyhedralDistance`."""

    var radius: Float64
    var distance: Dict[Vertex, Float64]
    var edges: List[_UnfoldingEdge]
    var next_edge: Int
    var spawns: List[_Spawn]

    def __init__(out self, radius: Float64):
        self.radius = radius
        self.distance = Dict[Vertex, Float64]()
        self.edges = List[_UnfoldingEdge]()
        self.next_edge = 0
        self.spawns = List[_Spawn]()

    def consider(mut self, mesh: ManifoldSurfaceMesh, var edge: _UnfoldingEdge):
        """Queue an edge, unless nothing within the radius lies beyond it
        along a line through the cone."""
        if not mesh.is_interior(edge.across):
            return
        if (
            point_line_segment_distance(
                Vector2(0.0, 0.0), edge.left, edge.right
            )
            + edge.offset
            > self.radius
        ):
            return
        if not _is_strictly_ccw(
            edge.right, edge.left_limit
        ) or not _is_strictly_ccw(edge.right_limit, edge.left):
            return
        self.edges.append(edge^)

    def check(
        mut self,
        mesh: ManifoldSurfaceMesh,
        angle_sums: VertexData[Float64],
        v: Vertex,
        d: Float64,
    ) raises:
        """Record `d` if it is the shortest distance to `v` yet; then a
        saddle or boundary vertex within the radius starts new lines."""
        var old = self.distance.get(v)
        if old and old.value() <= d:
            return
        self.distance[v] = d
        if d < self.radius and (
            mesh.is_boundary(v) or angle_sums[v] > 2.0 * pi
        ):
            self.spawns.append(_Spawn(v, d))

    def spawn(
        mut self,
        mesh: ManifoldSurfaceMesh,
        lengths: EdgeData[Float64],
        angle_sums: VertexData[Float64],
        source: Vertex,
        source_distance: Float64,
    ) raises:
        """Start lines from a vertex at a distance across the opposite
        edge of each face around it, and along each edge."""
        for h in mesh.outgoing_halfedges(source):
            var length = lengths[mesh.edge(h)]
            self.check(
                mesh, angle_sums, mesh.tip_vertex(h), source_distance + length
            )
            if not mesh.is_interior(h):
                continue
            var right = Vector2(length, 0.0)
            var hn = mesh.next(h)
            var left = layout_triangle_vertex(
                Vector2(0.0, 0.0),
                right,
                lengths[mesh.edge(hn)],
                lengths[mesh.edge(mesh.next(hn))],
            )
            self.consider(
                mesh,
                _UnfoldingEdge(
                    mesh.twin(hn), left, right, left, right, source_distance
                ),
            )

    def run(
        mut self,
        mesh: ManifoldSurfaceMesh,
        lengths: EdgeData[Float64],
        angle_sums: VertexData[Float64],
        center: Vertex,
    ) raises:
        self.distance[center] = 0.0
        self.spawn(mesh, lengths, angle_sums, center, 0.0)
        while True:
            if len(self.spawns) > 0:
                var s = self.spawns.pop()
                # skip it if a shorter path has reached it since
                if self.distance[s.vertex] == s.distance:
                    self.spawn(mesh, lengths, angle_sums, s.vertex, s.distance)
                continue
            if self.next_edge == len(self.edges):
                break
            var edge = self.edges[self.next_edge].copy()
            self.next_edge += 1
            if self.next_edge == len(self.edges):
                # the queue is drained: reuse its storage
                self.edges.clear()
                self.next_edge = 0

            # lay out the third vertex
            var hn = mesh.next(edge.across)
            var hnn = mesh.next(hn)
            var p = layout_triangle_vertex(
                edge.left,
                edge.right,
                lengths[mesh.edge(hn)],
                lengths[mesh.edge(hnn)],
            )

            # a line from the origin reaches it through the strip
            if _is_strictly_ccw(edge.right_limit, p) and _is_strictly_ccw(
                p, edge.left_limit
            ):
                self.check(
                    mesh, angle_sums, mesh.vertex(hnn), edge.offset + p.norm()
                )

            # go on across the two other edges, narrowing the cone where
            # the new vertex does
            self.consider(
                mesh,
                _UnfoldingEdge(
                    mesh.twin(hn),
                    p,
                    edge.right,
                    edge.left_limit if _is_ccw(edge.left_limit, p) else p,
                    edge.right_limit,
                    edge.offset,
                ),
            )
            self.consider(
                mesh,
                _UnfoldingEdge(
                    mesh.twin(hnn),
                    edge.left,
                    p,
                    edge.left_limit,
                    edge.right_limit if _is_ccw(p, edge.right_limit) else p,
                    edge.offset,
                ),
            )


def vertex_geodesic_distance_within_radius[
    G: IntrinsicGeometry
](mut geom: G, center: Vertex, radius: Float64) raises -> Dict[Vertex, Float64]:
    """The exact geodesic distance from a vertex to each vertex within a
    radius (geometry-central's `vertexGeodesicDistanceWithinRadius`).

    The work grows exponentially with the radius: use it for a few edge
    lengths, and `GeodesicAlgorithmExact` beyond.

    Parameters:
        G: The geometry type.

    Args:
        geom: The geometry (a triangle mesh).
        center: The vertex to measure from.
        radius: The largest distance kept.

    Returns:
        Each vertex within `radius` of `center` (`center` included) and
        its distance, in the order they were first reached.

    Raises:
        If a face is not a triangle.
    """
    if not geom.mesh().is_triangular():
        raise Error(
            "vertex_geodesic_distance_within_radius: the mesh must be"
            " triangular"
        )
    geom.require[Quantity.EDGE_LENGTHS]()
    geom.require[Quantity.VERTEX_ANGLE_SUMS]()
    var search = _Search(radius)
    search.run(
        geom.mesh(), geom.edge_lengths(), geom.vertex_angle_sums(), center
    )
    geom.unrequire[Quantity.EDGE_LENGTHS]()
    geom.unrequire[Quantity.VERTEX_ANGLE_SUMS]()

    # drop the vertices beyond the radius
    var result = Dict[Vertex, Float64]()
    for entry in search.distance.items():
        if entry.value <= radius:
            result[entry.key] = entry.value
    return result^
