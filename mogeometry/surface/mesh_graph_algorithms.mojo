# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# mesh_graph_algorithms.h and src/surface/mesh_graph_algorithms.cpp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Computes shortest paths and spanning trees in a mesh's graph of edges.

These treat the mesh as a graph whose vertices are its vertices and whose
edges, weighted by length, are its edges: `shortest_edge_path()` and
`vertex_dijkstra_distance_within_radius()` run Dijkstra's algorithm
(touching only the vertices they reach, so a short query on a large mesh
is cheap), `minimal_spanning_tree()` runs Kruskal's, and
`spanning_tree_between_vertices()` prunes that tree to the branches that
join a set of vertices. Distances along edges are an upper bound on the
geodesic distance; `GeodesicAlgorithmExact` gives the geodesic distance
itself.

*Differences from geometry-central:* the spanning trees are
`EdgeData[Bool]` instead of `EdgeData<char>`, and the distances within a
radius a `Dict[Vertex, Float64]` (in the order vertices were settled)
instead of an `unordered_map`.

*Where geometry-central is wrong:*

- It declares `minimal_spanning_tree` and
  `spanning_tree_between_vertices` but does not define them: their
  definitions are commented out, written against the `Geometry<Euclidean>`
  interface it no longer has, so a program calling them does not link
  ("undefined reference"). They are ported here from those definitions.
- `vertex_dijkstra_distance_within_radius` requires the edge lengths and
  never releases them, so they stay computed after it returns.

Examples:

```mojo
var path = shortest_edge_path(geom, start, end)  # halfedges, start to end
var near = vertex_dijkstra_distance_within_radius(geom, start, 0.1)
var tree = minimal_spanning_tree(geom)  # True on the tree's edges
```
"""

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.halfedge_element_types import (
    EdgeData,
    Halfedge,
    Vertex,
    VertexData,
)
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.utilities.disjoint_sets import DisjointSets
from mogeometry.utilities.element import _check_element


@fieldwise_init
struct _Entry(Comparable, Copyable, Movable):
    """Holds an element waiting in the queue, with its distance."""

    var distance: Float64
    """The distance it was queued at."""
    var index: Int
    """The element's index (ties are broken by the smaller)."""

    def before(self, other: Self) -> Bool:
        """Returns whether this entry comes out of the queue first: the
        smaller distance, then the smaller index (geometry-central's
        `std::priority_queue` of `(distance, element)` with
        `std::greater`)."""
        if self.distance != other.distance:
            return self.distance < other.distance
        return self.index < other.index

    def __lt__(self, other: Self) -> Bool:
        """Returns whether this entry sorts before `other`, as `before()`.

        Args:
            other: The other entry.

        Returns:
            Whether it sorts first.
        """
        return self.before(other)

    def __eq__(self, other: Self) -> Bool:
        """Returns whether the entries are the same.

        Args:
            other: The other entry.

        Returns:
            Whether the distances and indices are equal.
        """
        return self.distance == other.distance and self.index == other.index


struct _MinQueue(Movable, Sized):
    """Orders entries in a binary heap, the first to come out on top."""

    var heap: List[_Entry]
    """The heap."""

    def __init__(out self):
        """Creates an empty queue."""
        self.heap = List[_Entry]()

    def __len__(self) -> Int:
        """Returns the number of entries.

        Returns:
            The number of entries queued.
        """
        return len(self.heap)

    def push(mut self, distance: Float64, index: Int):
        """Adds an entry.

        Args:
            distance: Its distance.
            index: The element's index.
        """
        self.heap.append(_Entry(distance, index))
        var i = len(self.heap) - 1
        while i > 0:
            var parent = (i - 1) // 2
            if not self.heap[i].before(self.heap[parent]):
                break
            self.heap.swap_elements(i, parent)
            i = parent

    def pop(mut self) -> _Entry:
        """Removes and returns the first entry.

        Returns:
            The entry with the smallest distance.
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


def shortest_edge_path(
    mut geom: Some[IntrinsicGeometry], start: Vertex, end: Vertex
) raises GeometryError -> List[Halfedge]:
    """Returns a shortest path along edges between two vertices, by
    Dijkstra's algorithm.

    The search stops when it reaches `end`, so its cost depends on how far
    that is. Among paths of equal length, the one through the halfedges of
    smaller index is taken, as in geometry-central.

    Args:
        geom: The geometry.
        start: The vertex the path starts at.
        end: The vertex the path ends at.

    Returns:
        The halfedges of the path, in order from `start` to `end`; empty if
        `start` is `end` or `end` cannot be reached.

    Raises:
        GeometryError: If the geometry cannot compute its edge lengths, or
            `start` or `end` is not a vertex of the mesh (out of range or
            deleted).

    Examples:

    ```mojo
    var path = shortest_edge_path(geom, start, end)
    print(geom.mesh().tip_vertex(path[len(path) - 1]) == end)  # True
    ```
    """
    _check_element(geom.mesh(), start, "shortest_edge_path")
    _check_element(geom.mesh(), end, "shortest_edge_path")
    if start == end:
        return List[Halfedge]()
    geom.require[Quantity.EDGE_LENGTHS]()
    ref mesh = geom.mesh()
    ref lengths = geom.edge_lengths()
    # the halfedge each vertex was reached by, once settled
    var incoming = VertexData[Int](mesh, -1)
    var queue = _MinQueue()
    for h in mesh.outgoing_halfedges(start):
        if mesh.tip_vertex(h) != start:
            queue.push(lengths[mesh.edge(h)], h.index())
    var path = List[Halfedge]()
    while len(queue) > 0:
        var entry = queue.pop()
        var h = mesh.halfedge(entry.index)
        var v = mesh.tip_vertex(h)
        if v == start or incoming[v] >= 0:
            continue
        incoming[v] = entry.index
        if v == end:
            var walk = v
            while walk != start:
                var back = mesh.halfedge(incoming[walk])
                path.append(back)
                walk = mesh.vertex(back)
            path.reverse()
            break
        for next_he in mesh.outgoing_halfedges(v):
            var w = mesh.tip_vertex(next_he)
            if w != start and incoming[w] < 0:
                queue.push(
                    entry.distance + lengths[mesh.edge(next_he)],
                    next_he.index(),
                )
    geom.unrequire[Quantity.EDGE_LENGTHS]()
    return path^


def vertex_dijkstra_distance_within_radius(
    mut geom: Some[IntrinsicGeometry], start: Vertex, radius: Float64
) raises GeometryError -> Dict[Vertex, Float64]:
    """Returns the distance along edges from a vertex to each vertex within
    a radius, by Dijkstra's algorithm.

    Only the vertices within the radius are visited.

    Args:
        geom: The geometry.
        start: The vertex to measure from.
        radius: The largest distance kept.

    Returns:
        Each vertex within `radius` of `start` (`start` included, at 0,
        whatever the radius) and its distance, in the order they were
        settled.

    Raises:
        GeometryError: If the geometry cannot compute its edge lengths, or
            `start` is not a vertex of the mesh (out of range or deleted).

    Examples:

    ```mojo
    var near = vertex_dijkstra_distance_within_radius(geom, start, 0.1)
    print(near[start])  # 0.0
    ```
    """
    _check_element(geom.mesh(), start, "vertex_dijkstra_distance_within_radius")
    geom.require[Quantity.EDGE_LENGTHS]()
    ref mesh = geom.mesh()
    ref lengths = geom.edge_lengths()
    var distance = Dict[Vertex, Float64]()
    var queue = _MinQueue()
    queue.push(0.0, start.index())
    while len(queue) > 0:
        var entry = queue.pop()
        var v = mesh.vertex(entry.index)
        if v in distance:
            continue
        distance[v] = entry.distance
        for e in mesh.adjacent_edges(v):
            var h = mesh.halfedge(e)
            var w = mesh.tip_vertex(h) if mesh.vertex(h) == v else mesh.vertex(
                h
            )
            var d = entry.distance + lengths[e]
            if d <= radius and w not in distance:
                queue.push(d, w.index())
    geom.unrequire[Quantity.EDGE_LENGTHS]()
    return distance^


def minimal_spanning_tree(
    mut geom: Some[IntrinsicGeometry],
) raises GeometryError -> EdgeData[Bool]:
    """Returns a spanning tree of the edges of least total length, by
    Kruskal's algorithm.

    Edges are taken shortest first (ties by edge index) whenever they join
    two parts not yet joined. On a mesh of several connected components the
    result is a spanning tree of each.

    Args:
        geom: The geometry.

    Returns:
        True on each edge of the tree.

    Raises:
        GeometryError: If the geometry cannot compute its edge lengths.

    Examples:

    ```mojo
    var tree = minimal_spanning_tree(geom)
    var n_tree_edges = 0
    for e in geom.mesh().edges():
        if tree[e]:
            n_tree_edges += 1  # one fewer than the vertices, if connected
    ```
    """
    geom.require[Quantity.EDGE_LENGTHS]()
    geom.require[Quantity.VERTEX_INDICES]()
    ref mesh = geom.mesh()
    ref lengths = geom.edge_lengths()
    ref index = geom.vertex_indices()
    var tree = EdgeData[Bool](mesh, False)
    var by_length = List[_Entry]()
    for e in mesh.edges():
        by_length.append(_Entry(lengths[e], e.index()))
    sort(by_length)
    var sets = DisjointSets(mesh.n_vertices())
    var n_joined = 1
    for entry in by_length:
        if n_joined >= mesh.n_vertices():
            break
        var e = mesh.edge(entry.index)
        var h = mesh.halfedge(e)
        var a = index[mesh.vertex(h)]
        var b = index[mesh.tip_vertex(h)]
        if sets.find(a) == sets.find(b):
            continue
        tree[e] = True
        sets.merge(a, b)
        n_joined += 1
    geom.unrequire[Quantity.EDGE_LENGTHS]()
    geom.unrequire[Quantity.VERTEX_INDICES]()
    return tree^


def spanning_tree_between_vertices(
    mut geom: Some[IntrinsicGeometry], required: List[Vertex]
) raises GeometryError -> EdgeData[Bool]:
    """Returns a tree of edges joining given vertices: the minimal spanning
    tree with every branch that leads to none of them pruned.

    The tree is short but not the shortest that joins the vertices (that is
    the Steiner tree problem, which is NP-hard). Components of the mesh
    holding none of the vertices get no edges.

    Args:
        geom: The geometry.
        required: The vertices to join.

    Returns:
        True on each edge of the tree.

    Raises:
        GeometryError: If the geometry cannot compute its edge lengths, or one
            of `required` is not a vertex of the mesh (out of range or deleted).

    Examples:

    ```mojo
    var tree = spanning_tree_between_vertices(geom, [a, b, c])
    ```
    """
    ref mesh0 = geom.mesh()
    if len(required) == 0:
        return EdgeData[Bool](mesh0, False)
    for v in required:
        _check_element(mesh0, v, "spanning_tree_between_vertices")
    var tree = minimal_spanning_tree(geom)
    ref mesh = geom.mesh()
    var needed = VertexData[Bool](mesh, False)
    for v in required:
        needed[v] = True

    # each vertex's degree in the tree, and the leaves
    var degree = VertexData[Int](mesh, 0)
    var leaves = List[Vertex]()
    for v in mesh.vertices():
        var d = 0
        for e in mesh.adjacent_edges(v):
            if tree[e]:
                d += 1
        degree[v] = d
        if d == 1:
            leaves.append(v)

    # cut leaves that are not needed until none is left
    while len(leaves) > 0:
        var v = leaves.pop()
        if needed[v]:
            continue
        var found = Halfedge()
        for h in mesh.incoming_halfedges(v):
            if tree[mesh.edge(h)]:
                found = h
                break
        if found == Halfedge():
            # the last edge of a component with no needed vertex is gone
            continue
        tree[mesh.edge(found)] = False
        degree[v] -= 1
        var other = mesh.vertex(found)
        degree[other] -= 1
        if degree[other] == 1:
            leaves.append(other)
    return tree^
