# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# simple_idt.h and src/surface/simple_idt.cpp (commit 019669d, MIT
# License, Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Builds the intrinsic Delaunay triangulation of a triangle mesh by edge
flips.

`flip_to_delaunay()` flips the edges of a triangle mesh with edge lengths
until every edge is intrinsically Delaunay (its cotan weight is not
negative), giving each flipped edge the length of the new diagonal in
the flat quadrilateral of its two triangles. The cotan Laplacian of the
result is then an M-matrix (Bobenko and Springborn's intrinsic Delaunay
triangulation). The signpost and integer-coordinate triangulations
(layer 6) do the same while tracking the original mesh; this one keeps
only the lengths. `FlipType.HYPERBOLIC` uses Ptolemy's relation and the
hyperbolic Delaunay criterion instead (for uniformization).

*Differences from geometry-central:* boundary edges are never flipped.
geometry-central's loop throws "boundary" on the first boundary edge in
its queue (the commented-out line above the throw returns false
instead), so it fails on every mesh with boundary. The orientation
check for non-oriented meshes is dropped: a manifold mesh is oriented.

Examples:

```mojo
var mesh = ManifoldSurfaceMesh(copy=geom.mesh())
var lengths = EdgeData[Float64](copy=geom.edge_lengths())
var n_flips = flip_to_delaunay(mesh, lengths)
var idt = EdgeLengthGeometry(mesh^, lengths^)
```
"""

from std.math import isfinite

from mogeometry.surface.halfedge_element_types import (
    Edge,
    EdgeData,
    Face,
    Halfedge,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.utilities.elementary_geometry import (
    layout_triangle_vertex,
    triangle_area,
)
from mogeometry.utilities.vector2 import Vector2


struct FlipType(Equatable, ImplicitlyCopyable, Writable):
    """Selects the geometry `flip_to_delaunay()` flips in."""

    # ===------------------------------------------------------------------=== #
    # Aliases
    # ===------------------------------------------------------------------=== #

    comptime EUCLIDEAN = FlipType(0)
    """Flat triangles; the Delaunay criterion is the cotan weight."""
    comptime HYPERBOLIC = FlipType(1)
    """Ideal hyperbolic triangles (Penner coordinates); Ptolemy flips."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _code: UInt8
    """The member's code."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, code: UInt8):
        """Makes a flip type from its code; use the named members instead.

        Args:
            code: 0 or 1.
        """
        self._code = code

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __eq__(self, other: Self) -> Bool:
        """Returns whether two flip types are the same.

        Args:
            other: The other flip type.

        Returns:
            True if they are equal.
        """
        return self._code == other._code

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the flip type's name.

        Args:
            writer: The destination.
        """
        writer.write("euclidean" if self._code == 0 else "hyperbolic")


def _flipped_edge_length(
    mesh: ManifoldSurfaceMesh,
    lengths: EdgeData[Float64],
    he: Halfedge,
    flip_type: FlipType,
) -> Float64:
    """Returns the length the edge of `he` would have after a flip."""
    var a1 = mesh.next(he)
    var a2 = mesh.next(a1)
    var b0 = mesh.twin(he)
    var b1 = mesh.next(b0)
    var b2 = mesh.next(b1)
    var l01 = lengths[mesh.edge(a1)]
    var l12 = lengths[mesh.edge(a2)]
    var l23 = lengths[mesh.edge(b1)]
    var l30 = lengths[mesh.edge(b2)]
    var l02 = lengths[mesh.edge(he)]
    if flip_type == FlipType.HYPERBOLIC:
        return (l01 * l23 + l12 * l30) / l02
    var p3 = Vector2(0.0, 0.0)
    var p0 = Vector2(l30, 0.0)
    var p2 = layout_triangle_vertex(p3, p0, l02, l23)
    var p1 = layout_triangle_vertex(p2, p0, l01, l12)
    return (p1 - p3).norm()


def _face_area(
    mesh: ManifoldSurfaceMesh, lengths: EdgeData[Float64], f: Face
) -> Float64:
    """Returns the area of a face from its edge lengths."""
    var he = mesh.halfedge(f)
    var a = lengths[mesh.edge(he)]
    he = mesh.next(he)
    var b = lengths[mesh.edge(he)]
    he = mesh.next(he)
    var c = lengths[mesh.edge(he)]
    return triangle_area(a, b, c)


def _halfedge_cotan_weight(
    mesh: ManifoldSurfaceMesh, lengths: EdgeData[Float64], he: Halfedge
) -> Float64:
    """Returns half the cotangent of the angle opposite `he` (0 on the
    boundary)."""
    if not mesh.is_interior(he):
        return 0.0
    var n = mesh.next(he)
    var l_ij = lengths[mesh.edge(he)]
    var l_jk = lengths[mesh.edge(n)]
    var l_ki = lengths[mesh.edge(mesh.next(n))]
    var area = _face_area(mesh, lengths, mesh.face(he))
    var cot = (-l_ij * l_ij + l_jk * l_jk + l_ki * l_ki) / (4.0 * area)
    return cot / 2.0


def _should_flip(
    mesh: ManifoldSurfaceMesh,
    lengths: EdgeData[Float64],
    e: Edge,
    flip_type: FlipType,
    delaunay_eps: Float64,
) -> Bool:
    """Returns whether an interior edge fails the Delaunay criterion."""
    if mesh.is_boundary(e):
        return False
    var h = mesh.halfedge(e)
    if flip_type == FlipType.HYPERBOLIC:
        var score = 0.0
        for he in [h, mesh.twin(h)]:
            var n = mesh.next(he)
            var l_a = lengths[mesh.edge(he)]
            var l_b = lengths[mesh.edge(n)]
            var l_c = lengths[mesh.edge(mesh.next(n))]
            score -= l_a / (l_b * l_c)
            score += l_b / (l_c * l_a)
            score += l_c / (l_a * l_b)
        return score < -delaunay_eps
    var weight = _halfedge_cotan_weight(
        mesh, lengths, h
    ) + _halfedge_cotan_weight(mesh, lengths, mesh.twin(h))
    return weight < -delaunay_eps


def _flip_if_not_delaunay(
    mut mesh: ManifoldSurfaceMesh,
    mut lengths: EdgeData[Float64],
    e: Edge,
    flip_type: FlipType,
    delaunay_eps: Float64,
) -> Bool:
    """Flips an edge that is not Delaunay, and returns whether it did."""
    if not _should_flip(mesh, lengths, e, flip_type, delaunay_eps):
        return False
    var new_length = _flipped_edge_length(
        mesh, lengths, mesh.halfedge(e), flip_type
    )
    # a non-finite length means a bad numerical place: leave the edge
    if not isfinite(new_length):
        return False
    if not mesh.flip(e, False):
        return False
    lengths[e] = new_length
    return True


def flip_to_delaunay(
    mut mesh: ManifoldSurfaceMesh,
    mut edge_lengths: EdgeData[Float64],
    flip_type: FlipType = FlipType.EUCLIDEAN,
    delaunay_eps: Float64 = 1e-6,
) raises -> Int:
    """Flips edges until every interior edge is Delaunay.

    An edge is Delaunay when its cotan weight (or, for `HYPERBOLIC`, its
    hyperbolic score) is at least `-delaunay_eps`. Edges are checked in a
    queue, starting with every edge in mesh order; the four edges around
    a flipped one are queued again.

    Args:
        mesh: The triangle mesh; its edges are flipped (edge indices are
            kept).
        edge_lengths: The length of each edge; flipped edges get their new
            lengths.
        flip_type: The geometry to flip in (defaults to `EUCLIDEAN`).
        delaunay_eps: How negative a weight may be and still count as
            Delaunay (defaults to 1e-6).

    Returns:
        The number of flips made.

    Raises:
        Error: If `edge_lengths` cannot be synced to the mesh.
    """
    edge_lengths.sync(mesh)
    var queue = List[Edge]()
    var in_queue = EdgeData[Bool](mesh, True)
    for e in mesh.edges():
        queue.append(e)
    var n_flips = 0
    var front = 0
    while front < len(queue):
        var e = queue[front]
        front += 1
        in_queue[e] = False
        if not _flip_if_not_delaunay(
            mesh, edge_lengths, e, flip_type, delaunay_eps
        ):
            continue
        n_flips += 1
        var he = mesh.halfedge(e)
        var hn = mesh.next(he)
        var tn = mesh.next(mesh.twin(he))
        for n in [
            mesh.edge(hn),
            mesh.edge(mesh.next(hn)),
            mesh.edge(tn),
            mesh.edge(mesh.next(tn)),
        ]:
            if not in_queue[n]:
                queue.append(n)
                in_queue[n] = True
    return n_flips
