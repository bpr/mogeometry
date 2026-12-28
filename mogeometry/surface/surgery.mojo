# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/surgery.h
# and src/surface/surgery.cpp (commit 019669d, MIT License, Copyright (c)
# 2017-2019 Nicholas Sharp and the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Cuts a mesh along a set of its edges.

`cut_along_edges(mesh, cut)` returns a new mesh: the input cut open along
every edge where `cut` is true, each cut edge becoming two boundary edges
and each vertex on the cut split into one copy per side. With it comes a
map from each halfedge of the new mesh to the halfedge of the input it came
from, so data on the input carries over (a vertex's position is its
outgoing halfedge's parent's tail's). The new mesh keeps the input's
elements at their indices (it starts as a copy) and adds the new ones
after them.

The cut may be any set of edges: a tree inside the mesh opens a slit (a
new boundary loop), a path from the boundary opens a notch in it, a path
between two boundary points or a closed curve that separates the surface
splits it in two, and a cut graph opens a closed surface to a disk (a
torus cut along a meridian and a longitude). Edges already on the boundary
need no cutting and are left alone.

The edges are cut one at a time (`ManifoldSurfaceMesh.separate_edge`), in
breadth-first order from the first leaf of the cut (an edge with an end
that no other cut edge touches), then from the next leaf of what is left,
and so on, or from any edge of a part without leaves (a cycle).

*Differences from geometry-central:*

- It cuts along one tree only, inside the mesh: its `separate_edge`
  throws on an edge whose ends are both on the boundary, so the tree may
  not touch the boundary or close a cycle, and it walks only the tree it
  starts from, silently leaving the rest of the cut uncut (a forest of two
  stars of six edges on a torus came back with one star intact). The port's
  `separate_edge` handles every edge, and the walk goes on to the rest; a
  tree inside the mesh is cut in geometry-central's order, so the results
  agree there.
- It clears the parent of every exterior halfedge, the input's boundary
  included (all 20 of a grid's), though its documentation says only the
  new ones along the cut are cleared; the port keeps the input's.
- It maps the copy's halfedges to the input's by raw index up to the
  input's number of halfedges, which is wrong for an input with deleted
  elements; the port maps each live halfedge to itself.
- A cut edge on the boundary throws in geometry-central; the port leaves
  it.

Examples:

```mojo
var cut = EdgeData[Bool](mesh, False)
for e in path:
    cut[e] = True
var result = cut_along_edges(mesh, cut)
var parent = result.parent_halfedges[h]  # h in result.mesh
```
"""

from mogeometry.errors import GeometryError
from mogeometry.surface.halfedge_element_types import (
    Edge,
    EdgeData,
    Halfedge,
    HalfedgeData,
    Vertex,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh


struct CutMesh(Movable):
    """Holds a mesh cut along edges and where its halfedges came from."""

    var mesh: ManifoldSurfaceMesh
    """The cut mesh."""
    var parent_halfedges: HalfedgeData[Halfedge]
    """For each halfedge of `mesh`, the input's halfedge it came from; the
    null `Halfedge()` for the exterior halfedges the cut made."""

    def __init__(
        out self,
        var mesh: ManifoldSurfaceMesh,
        var parent_halfedges: HalfedgeData[Halfedge],
    ):
        """Initializes the result.

        Args:
            mesh: The cut mesh.
            parent_halfedges: The halfedges' parents.
        """
        self.mesh = mesh^
        self.parent_halfedges = parent_halfedges^


def cut_along_edges(
    mesh: ManifoldSurfaceMesh, cut: EdgeData[Bool]
) raises GeometryError -> CutMesh:
    """Returns a copy of a mesh cut open along a set of edges, with a map
    from its halfedges to the input's.

    See the module's doc string.

    Args:
        mesh: The mesh (not changed).
        cut: True at the edges to cut (synced to `mesh`).

    Returns:
        The cut mesh and each of its halfedges' parent in `mesh`.

    Raises:
        GeometryError: If the mesh would outgrow its index type.
    """
    var out = mesh.copy()
    var parents = HalfedgeData[Halfedge](out, Halfedge())
    for h in out.halfedges():
        parents[h] = h

    var n_original = out.edge_index_size()
    var is_cut = List[Bool](length=n_original, fill=False)
    for e in out.edges():
        is_cut[e.index()] = cut[e]
    var considered = List[Bool](length=n_original, fill=False)

    var queue = List[Edge]()
    var head = 0
    while True:
        if head == len(queue):
            var start = _next_start(out, is_cut, considered)
            if start == Edge():
                break
            considered[start.index()] = True
            queue.append(start)
        var e = queue[head]
        head += 1
        if not out.is_boundary(e):
            var he = out.halfedge(e)
            var old_parent = parents[he]
            var old_parent_twin = parents[out.twin(he)]
            var sep = out.separate_edge(e)
            parents.sync(out)
            parents[sep.halfedge] = old_parent
            parents[sep.twin] = old_parent_twin
        # the cut edges at its ends, as geometry-central finds them (after
        # the separation, from each end's copy holding the edge)
        var he = out.halfedge(e)
        for v in [out.vertex(he), out.vertex(out.twin(he))]:
            for en in out.adjacent_edges(v):
                var i = en.index()
                if i < n_original and is_cut[i] and not considered[i]:
                    considered[i] = True
                    queue.append(en)

    # the exterior halfedges the cut made still name the interior halfedge
    # they were before
    for h in out.exterior_halfedges():
        var p = parents[h]
        if p != Halfedge() and mesh.is_interior(p):
            parents[h] = Halfedge()
    return CutMesh(out^, parents^)


def _cut_degree(
    mesh: ManifoldSurfaceMesh, is_cut: List[Bool], v: Vertex
) -> Int:
    """Returns the number of cut edges at a vertex."""
    var n = 0
    for e in mesh.adjacent_edges(v):
        if e.index() < len(is_cut) and is_cut[e.index()]:
            n += 1
    return n


def _next_start(
    mesh: ManifoldSurfaceMesh, is_cut: List[Bool], considered: List[Bool]
) -> Edge:
    """Returns the first cut edge not yet reached with an end that no other
    cut edge touches (geometry-central's leaf), else the first one not yet
    reached, else `Edge()`."""
    var any = Edge()
    for e in mesh.edges():
        var i = e.index()
        if i >= len(is_cut) or not is_cut[i] or considered[i]:
            continue
        var he = mesh.halfedge(e)
        if (
            _cut_degree(mesh, is_cut, mesh.vertex(he)) == 1
            or _cut_degree(mesh, is_cut, mesh.vertex(mesh.twin(he))) == 1
        ):
            return e
        if any == Edge():
            any = e
    return any
