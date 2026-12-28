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
var mesh = geom.mesh().copy()
var lengths = geom.edge_lengths().copy()
var n_flips = flip_to_delaunay(mesh, lengths)
var idt = EdgeLengthGeometry(mesh^, lengths^)
```
"""

from std.math import isfinite

from molina.parallel import parallel_ranges

from mogeometry.errors import GeometryError
from mogeometry.surface.halfedge_element_types import Edge, EdgeData, Halfedge
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.utilities.elementary_geometry import (
    layout_triangle_vertex,
    triangle_area,
)
from mogeometry.utilities.parallel_utilities import mut_ptr
from mogeometry.utilities.vector2 import Vector2

comptime _PARALLEL_EDGES = 16_384
"""`flip_to_delaunay` tests the edges of smaller meshes serially."""


struct FlipType(Equatable, ImplicitlyCopyable, Writable):
    """Selects the geometry `flip_to_delaunay()` flips in."""

    # ===------------------------------------------------------------------=== #
    # Comptime members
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
    # Heron's formula on the lengths already read, taken in order from the
    # face's halfedge on (so the area does not depend on which side asks)
    var first = mesh.halfedge(mesh.face(he))
    var area: Float64
    if first == he:
        area = triangle_area(l_ij, l_jk, l_ki)
    elif first == n:
        area = triangle_area(l_jk, l_ki, l_ij)
    else:
        area = triangle_area(l_ki, l_ij, l_jk)
    var cot = (-l_ij * l_ij + l_jk * l_jk + l_ki * l_ki) / (4.0 * area)
    return cot / 2.0


@inline(.never)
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


def _flip_known_non_delaunay(
    mut mesh: ManifoldSurfaceMesh,
    mut lengths: EdgeData[Float64],
    e: Edge,
    flip_type: FlipType,
) -> Bool:
    """Flips an edge already found not Delaunay, and returns whether it
    did (not where the new length would not be finite)."""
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


comptime _FAILED: UInt8 = 1
"""`flip_to_delaunay`: the edge failed the first sweep's test."""
comptime _TOUCHED: UInt8 = 2
"""`flip_to_delaunay`: a flip has changed the edge's faces since."""
comptime _QUEUED: UInt8 = 4
"""`flip_to_delaunay`: the edge is waiting in the queue."""


@inline(.always)
def _touch(mut state: List[UInt8], mut queue: List[Edge], e: Edge):
    """Marks an edge beside a flip touched, and queues it unless it is
    queued already."""
    var st = state[e.index()]
    if not (st & _QUEUED):
        queue.append(e)
    state[e.index()] = st | _TOUCHED | _QUEUED


def flip_to_delaunay(
    mut mesh: ManifoldSurfaceMesh,
    mut edge_lengths: EdgeData[Float64],
    flip_type: FlipType = FlipType.EUCLIDEAN,
    delaunay_eps: Float64 = 1e-6,
) raises GeometryError -> Int:
    """Flips edges until every interior edge is Delaunay.

    An edge is Delaunay when its cotan weight (or, for `HYPERBOLIC`, its
    hyperbolic score) is at least `-delaunay_eps`. Edges are checked in a
    queue, starting with every edge in mesh order; the four edges around
    a flipped one are queued again. The first pass's tests run in parallel
    beforehand (an edge no flip has touched by its turn keeps its answer),
    so the flips are the serial loop's.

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
        GeometryError: If `edge_lengths` cannot be synced to the mesh.
    """
    edge_lengths.sync(mesh)
    # The first sweep's tests run in parallel on the unflipped mesh. A flip
    # changes the faces of the flipped edge and its four neighbors only, so
    # when an edge's turn comes and it has not been one of those, its faces
    # and lengths are those tested and that answer stands (the test is one
    # compiled function, so it is the same bits); otherwise the edge is
    # tested again. Each edge's state is one byte: whether the first test
    # failed, whether a flip touched it, whether it is queued.
    var n_slots = mesh.n_edges_capacity()
    # SAFETY: `first_sweep` writes every entry before one is read.
    var state = List[UInt8](unsafe_uninit_length=n_slots)
    var stp = mut_ptr(state)
    # SAFETY: the caller's `mesh` and `edge_lengths` outlive `first_sweep`, the
    # only user of these pointers, and it only reads them.
    var mp = Pointer(to=mesh).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var lp = Pointer(to=edge_lengths).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def first_sweep(
        chunk: Int, lo: Int, hi: Int
    ) {stp, mp, lp, flip_type, delaunay_eps}:
        # SAFETY: `i` is below `n_slots`, the length of `state`, and each chunk
        # writes its own entries.
        for i in range(lo, hi):
            var e = Edge(i)
            if mp[].is_dead(e):
                stp.unsafe_offset(i)[] = 0
            elif _should_flip(mp[], lp[], e, flip_type, delaunay_eps):
                stp.unsafe_offset(i)[] = _QUEUED | _FAILED
            else:
                stp.unsafe_offset(i)[] = _QUEUED

    parallel_ranges(n_slots, _PARALLEL_EDGES, first_sweep)
    var queue = List[Edge]()
    var n_flips = 0

    # every edge in order, then the edges queued again, in order
    var i = 0
    var front = 0
    while True:
        var e: Edge
        if i < n_slots:
            e = Edge(i)
            i += 1
            if state[e.index()] == _QUEUED:
                state[e.index()] = 0  # passes, untouched: nothing to do
                continue
            if state[e.index()] == 0:
                continue  # dead
        elif front < len(queue):
            e = queue[front]
            front += 1
        else:
            break
        var st = state[e.index()]
        state[e.index()] = st & ~_QUEUED
        var flip: Bool
        if st & _TOUCHED:
            flip = _should_flip(mesh, edge_lengths, e, flip_type, delaunay_eps)
        else:
            flip = (st & _FAILED) != 0
        if not flip or not _flip_known_non_delaunay(
            mesh, edge_lengths, e, flip_type
        ):
            continue
        n_flips += 1
        state[e.index()] |= _TOUCHED
        var he = mesh.halfedge(e)
        var hn = mesh.next(he)
        var tn = mesh.next(mesh.twin(he))
        _touch(state, queue, mesh.edge(hn))
        _touch(state, queue, mesh.edge(mesh.next(hn)))
        _touch(state, queue, mesh.edge(tn))
        _touch(state, queue, mesh.edge(mesh.next(tn)))
    return n_flips
