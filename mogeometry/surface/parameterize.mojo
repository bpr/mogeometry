# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# parameterize.h and src/surface/parameterize.cpp (commit 019669d, MIT
# License, Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Flattens a disk into the plane by uniformization and layout.

`parameterize_disk()` computes the flat metric of `uniformize_disk()`
(conformal to the input, with the boundary lengths kept) and lays its
triangles out in the plane, starting from one edge and placing each
vertex from the triangles around it that are already placed. Since the
metric is flat and the surface a disk, the triangles meet without gaps,
up to rounding; a vertex placed from several triangles takes the mean of
their positions. For a flattening with other boundary conditions (given
scale factors or exterior angles), use `BFF`.

*Differences from geometry-central:* a mesh that is not a triangulated,
connected disk raises (geometry-central's check is commented out, and
on a surface with more than one boundary loop its layout is not
consistent). geometry-central's `parameterize` with a cut, declared but
not implemented, is not ported.

*Where geometry-central is wrong:* its `parameterize_disk` always throws
on a disk, since the edge flips of its `uniformize_disk` throw at the
first boundary edge (see `uniformize`).

Examples:

```mojo
var uv = parameterize_disk(geom)
print(uv[geom.mesh().vertex(0)])  # the first vertex's position
```
"""

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.halfedge_element_types import (
    EdgeData,
    Vertex,
    VertexData,
)
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.uniformize import uniformize_disk
from mogeometry.utilities.elementary_geometry import layout_triangle_vertex
from mogeometry.utilities.vector2 import Vector2


@fieldwise_init
struct _Candidate(Copyable, Movable):
    """Holds a vertex ready to be placed, with its priority."""

    var placed_neighbors: Int
    """The number of its triangles whose other two vertices are placed."""
    var round: Int
    """The layout round it was queued in (earlier first)."""
    var vertex: Vertex
    """The vertex."""

    def before(self, other: Self) -> Bool:
        """Returns whether this candidate is placed before `other`: more
        placed neighbors first, then the earlier round, then the higher
        vertex index (geometry-central's `std::priority_queue` of
        `(count, -round, vertex)`)."""
        if self.placed_neighbors != other.placed_neighbors:
            return self.placed_neighbors > other.placed_neighbors
        if self.round != other.round:
            return self.round < other.round
        return self.vertex.index() > other.vertex.index()


struct _Queue(Movable, Sized):
    """Orders the candidates in a binary heap, first to be placed on
    top."""

    var heap: List[_Candidate]
    """The heap."""

    def __init__(out self):
        """Creates an empty queue."""
        self.heap = List[_Candidate]()

    def push(mut self, var candidate: _Candidate):
        """Adds a candidate.

        Args:
            candidate: The candidate.
        """
        self.heap.append(candidate^)
        var i = len(self.heap) - 1
        while i > 0:
            var parent = (i - 1) // 2
            if not self.heap[i].before(self.heap[parent]):
                break
            self.heap.swap_elements(i, parent)
            i = parent

    def pop(mut self) -> _Candidate:
        """Removes and returns the first candidate.

        Returns:
            The candidate to place next.
        """
        var last = len(self.heap) - 1
        self.heap.swap_elements(0, last)
        var top = self.heap.pop()
        var i = 0
        var n = len(self.heap)
        while True:
            var first = i
            var left = 2 * i + 1
            var right = left + 1
            if left < n and self.heap[left].before(self.heap[first]):
                first = left
            if right < n and self.heap[right].before(self.heap[first]):
                first = right
            if first == i:
                break
            self.heap.swap_elements(i, first)
            i = first
        return top^

    def __len__(self) -> Int:
        """Returns the number of candidates.

        Returns:
            The number of candidates queued.
        """
        return len(self.heap)


def _placed_neighbors(
    mesh: ManifoldSurfaceMesh, placed: VertexData[Bool], v: Vertex
) -> Int:
    """Returns the number of triangles at `v` whose other two vertices are
    placed."""
    var count = 0
    for h in mesh.outgoing_halfedges(v):
        if not mesh.is_interior(h):
            continue
        var opposite = mesh.next(h)
        if placed[mesh.vertex(opposite)] and placed[mesh.tip_vertex(opposite)]:
            count += 1
    return count


def _layout(
    mesh: ManifoldSurfaceMesh, lengths: EdgeData[Float64]
) raises GeometryError -> VertexData[Vector2]:
    """Returns the positions of a flat metric's vertices, laid out
    triangle by triangle from the mesh's first halfedge."""
    var coords = VertexData[Vector2](mesh, Vector2(0.0, 0.0))
    var placed = VertexData[Bool](mesh, False)
    var queue = _Queue()
    var round = 0

    var h0 = mesh.halfedge(0)
    var v0 = mesh.vertex(h0)
    var v1 = mesh.tip_vertex(h0)
    coords[v1] = Vector2(lengths[mesh.edge(h0)], 0.0)
    placed[v0] = True
    placed[v1] = True
    for v in [
        mesh.vertex(mesh.next(mesh.next(h0))),
        mesh.vertex(mesh.next(mesh.next(mesh.twin(h0)))),
    ]:
        var count = _placed_neighbors(mesh, placed, v)
        if not placed[v] and count >= 1:
            queue.push(_Candidate(count, round, v))

    while len(queue) > 0:
        var top = queue.pop()
        var v = top.vertex
        if placed[v]:
            continue
        # the mean of its positions from each triangle already placed
        var sum = Vector2(0.0, 0.0)
        var n = 0
        for h in mesh.outgoing_halfedges(v):
            if not mesh.is_interior(h):
                continue
            var opposite = mesh.next(h)
            var a = mesh.vertex(opposite)
            var b = mesh.tip_vertex(opposite)
            if placed[a] and placed[b]:
                sum = sum + layout_triangle_vertex(
                    coords[a],
                    coords[b],
                    lengths[mesh.edge(mesh.next(opposite))],
                    lengths[mesh.edge(h)],
                )
                n += 1
        coords[v] = sum / Float64(n)
        placed[v] = True
        for w in mesh.adjacent_vertices(v):
            var count = _placed_neighbors(mesh, placed, w)
            if not placed[w] and count >= 1:
                queue.push(_Candidate(count, round, w))
        round += 1
    return coords^


def parameterize_disk(
    mut geom: Some[IntrinsicGeometry],
) raises GeometryError -> VertexData[Vector2]:
    """Returns a flattening of a disk, conformal and keeping the boundary's
    lengths.

    The positions are those of the flat metric of `uniformize_disk()`
    (with edge flips), laid out in the plane; its first halfedge's tail
    is at the origin and its tip on the positive x axis.

    Args:
        geom: The geometry: a connected triangulated disk.

    Returns:
        Each vertex's position in the plane.

    Raises:
        GeometryError: If the mesh is not a connected triangulated disk, or the
            uniformization fails (see `uniformize_disk()`).
    """
    ref mesh = geom.mesh()
    if not mesh.is_triangular():
        raise GeometryError(
            .unsupported, "parameterize_disk: the mesh must be triangular"
        )
    if (
        mesh.n_boundary_loops() != 1
        or mesh.euler_characteristic() != 2
        or mesh.n_connected_components() != 1
    ):
        raise GeometryError(
            .unsupported,
            "parameterize_disk: the mesh must be a topological disk",
        )
    var flat = uniformize_disk(geom)
    flat.require[Quantity.EDGE_LENGTHS]()
    var coords = _layout(flat.mesh(), flat.edge_lengths())
    # vertices keep their indices through the flips
    ref original = geom.mesh()
    var out = VertexData[Vector2](original, Vector2(0.0, 0.0))
    for v in original.vertices():
        out[v] = coords[flat.mesh().vertex(v.index())]
    return out^
