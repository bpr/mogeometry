# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Not in geometry-central, which keeps the order of the input.
# ===----------------------------------------------------------------------=== #
"""Renumbers a polygon soup's vertices and faces so that elements near
each other on the surface are near each other in memory.

A `ManifoldSurfaceMesh` built from faces keeps their vertex and face
indices and numbers edges and halfedges by face, so the order of the
soup is the order of the whole mesh. Computations on a mesh read
neighbors' data by index, and when neighbors are far apart in memory
every read is a cache miss: on a torus of a million faces, the
geometry kernels ran 7 to 20 times slower with its elements shuffled
than in grid order. Mesh files are ordered by whatever wrote them, and
some real ones are poorly ordered (`benchmarks/bench_element_order.mojo`
and `docs/plan.md`, Performance experiments, have the measurements).

`SimplePolygonMesh.reorder` and the `order` argument of the mesh
readers apply an `ElementOrder`:

- `SPATIAL`: vertices along a Z-order (Morton) curve through their
  positions, quantized to 21 bits per axis in their bounding cube.
  Cheap (a radix sort), and on every mesh measured as good as a Hilbert
  curve.
- `RCM`: vertices by reverse Cuthill-McKee on the edge graph: each
  connected component breadth first from a pseudo-peripheral vertex
  (George and Liu's search), neighbors by increasing degree, the whole
  order reversed. It needs no positions, and keeps a grid's rows
  together.

Either way the faces are then sorted by their lowest vertex (stably, so
faces with the same lowest vertex keep their input order), which orders
the edges and halfedges too. Both orders are deterministic.

Reordering is never done unless asked for: indices are visible to the
caller, and results compared with geometry-central's need its order.

Examples:

```mojo
var soup = SimplePolygonMesh("armadillo.ply")
_ = soup.strip_unused_vertices()
var renumbering = soup.reorder(ElementOrder.SPATIAL)
var geom = make_manifold_surface_mesh_and_geometry(
    soup.polygons, soup.vertex_coordinates
)
```
"""

from mogeometry.errors import GeometryError
from mogeometry.utilities.vector3 import Vector3


struct ElementOrder(Equatable, ImplicitlyCopyable, Writable):
    """Names an order to number a mesh's elements in."""

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime INPUT = ElementOrder(0)
    """The order given (no renumbering)."""
    comptime SPATIAL = ElementOrder(1)
    """Vertices along a Z-order curve through their positions, faces by
    their lowest vertex."""
    comptime RCM = ElementOrder(2)
    """Vertices by reverse Cuthill-McKee on the edge graph, faces by their
    lowest vertex."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _code: UInt8
    """The order's code, 0 to 2."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, code: UInt8):
        """Makes an order from its code; use the named members instead.

        Args:
            code: 0 to 2.
        """
        self._code = code

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __eq__(self, other: Self) -> Bool:
        """Compares two orders.

        Args:
            other: The other order.

        Returns:
            True if they are equal.
        """
        return self._code == other._code

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the order's name: `input`, `spatial`, or `rcm`.

        Args:
            writer: The destination.
        """
        match self:
            case Self.SPATIAL:
                writer.write("spatial")
            case Self.RCM:
                writer.write("rcm")
            case _:
                writer.write("input")


struct ElementRenumbering(Copyable, Movable):
    """Holds where a renumbering sent each vertex and face."""

    var new_vertex: List[Int]
    """Each old vertex's new index."""
    var new_face: List[Int]
    """Each old face's new index."""

    def __init__(out self, var new_vertex: List[Int], var new_face: List[Int]):
        """Makes a renumbering from its two maps.

        Args:
            new_vertex: Each old vertex's new index.
            new_face: Each old face's new index.
        """
        self.new_vertex = new_vertex^
        self.new_face = new_face^


def element_renumbering(
    polygons: List[List[Int]],
    vertex_positions: List[Vector3],
    order: ElementOrder,
) raises GeometryError -> ElementRenumbering:
    """Computes a renumbering of a soup's vertices and faces.

    Args:
        polygons: The faces, each a list of vertex indices.
        vertex_positions: The position of each vertex (its length is the
            number of vertices; `RCM` reads only that).
        order: The order (`INPUT` gives the identity).

    Returns:
        Each old vertex's and face's new index.

    Raises:
        GeometryError: If a face has a vertex index out of range.
    """
    var n = len(vertex_positions)
    for ref poly in polygons:
        for v in poly:
            if v < 0 or v >= n:
                raise GeometryError(
                    .index,
                    (
                        t"element_renumbering: vertex index {v} out of range"
                        t" for {n} vertices"
                    ),
                )
    var nf = len(polygons)
    if order == ElementOrder.INPUT or n == 0:
        return ElementRenumbering(_identity(n), _identity(nf))
    var vertex_order: List[Int]  # new -> old
    if order == ElementOrder.SPATIAL:
        vertex_order = _morton_order(vertex_positions)
    else:
        vertex_order = _rcm_order(n, polygons)
    var new_vertex = List[Int](length=n, fill=0)
    for i in range(n):
        new_vertex[vertex_order[i]] = i
    var new_face = _faces_by_lowest_vertex(polygons, new_vertex)
    return ElementRenumbering(new_vertex^, new_face^)


# ===----------------------------------------------------------------------=== #
# Private functions
# ===----------------------------------------------------------------------=== #


def _identity(n: Int) -> List[Int]:
    """Returns `0, 1, ..., n - 1`."""
    var p = List[Int](capacity=n)
    for i in range(n):
        p.append(i)
    return p^


def _faces_by_lowest_vertex(
    polygons: List[List[Int]], new_vertex: List[Int]
) -> List[Int]:
    """Returns each face's new index with the faces sorted by their lowest
    new vertex, stably (a counting sort)."""
    var nf = len(polygons)
    var nv = len(new_vertex)
    var low = List[Int](capacity=nf)
    var start = List[Int](length=nv + 1, fill=0)
    for f in range(nf):
        var m = nv - 1
        for v in polygons[f]:
            m = min(m, new_vertex[v])
        low.append(m)
        start[m + 1] += 1
    for i in range(nv):
        start[i + 1] += start[i]
    var new_face = List[Int](length=nf, fill=0)
    for f in range(nf):
        new_face[f] = start[low[f]]
        start[low[f]] += 1
    return new_face^


def _radix_order(keys: List[UInt64]) -> List[Int]:
    """Returns the indices sorted by key, stably: a least significant digit
    radix sort by bytes, skipping the bytes all keys share."""
    var n = len(keys)
    var idx = _identity(n)
    var tmp = List[Int](length=n, fill=0)
    for byte in range(8):
        var shift = UInt64(8 * byte)
        var count = List[Int](length=257, fill=0)
        for i in range(n):
            count[Int((keys[i] >> shift) & 255) + 1] += 1
        var trivial = False
        for b in range(256):
            if count[b + 1] == n:
                trivial = True
        if trivial:
            continue
        for b in range(256):
            count[b + 1] += count[b]
        for k in range(n):
            var i = idx[k]
            var b = Int((keys[i] >> shift) & 255)
            tmp[count[b]] = i
            count[b] += 1
        swap(idx, tmp)
    return idx^


@inline(.always)
def _spread(v: UInt64) -> UInt64:
    """Returns the low 21 bits of `v` spread out to every third bit."""
    var x = v & 0x1FFFFF
    x = (x | (x << 32)) & 0x1F00000000FFFF
    x = (x | (x << 16)) & 0x1F0000FF0000FF
    x = (x | (x << 8)) & 0x100F00F00F00F00F
    x = (x | (x << 4)) & 0x10C30C30C30C30C3
    x = (x | (x << 2)) & 0x1249249249249249
    return x


def _morton_order(positions: List[Vector3]) -> List[Int]:
    """Returns the vertices (new -> old) along a Z-order curve through
    their positions, quantized to 21 bits per axis in their bounding cube;
    a position that is not finite goes to the cube's low corner."""
    comptime BITS = 21
    var n = len(positions)
    var lo = Vector3(Float64.max, Float64.max, Float64.max)
    var hi = Vector3(-Float64.max, -Float64.max, -Float64.max)
    for i in range(n):
        var p = positions[i]
        if _finite(p):
            lo = Vector3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
            hi = Vector3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var extent = max(hi.x - lo.x, max(hi.y - lo.y, hi.z - lo.z))
    var scale = Float64((1 << BITS) - 1) / extent if extent > 0 else 0.0
    var keys = List[UInt64](capacity=n)
    for i in range(n):
        var p = positions[i]
        if not _finite(p):
            keys.append(0)
            continue
        var x = _spread(UInt64(Int((p.x - lo.x) * scale)))
        var y = _spread(UInt64(Int((p.y - lo.y) * scale)))
        var z = _spread(UInt64(Int((p.z - lo.z) * scale)))
        keys.append((x << 2) | (y << 1) | z)
    return _radix_order(keys)


@inline(.always)
def _finite(p: Vector3) -> Bool:
    """Returns whether every coordinate is finite."""
    var s = p.x + p.y + p.z
    return s == s and s - s == 0


struct _Graph(Movable):
    """The vertex adjacency of a soup's edges, in compressed rows, each
    row sorted and without repeats."""

    var start: List[Int]
    var adj: List[Int]

    def __init__(out self, n: Int, polygons: List[List[Int]]):
        var count = List[Int](length=n + 1, fill=0)
        for ref poly in polygons:
            var d = len(poly)
            for k in range(d):
                count[poly[k] + 1] += 1
                count[poly[(k + 1) % d] + 1] += 1
        for i in range(n):
            count[i + 1] += count[i]
        var raw = List[Int](length=count[n], fill=0)
        var fill = count.copy()
        for ref poly in polygons:
            var d = len(poly)
            for k in range(d):
                var a = poly[k]
                var b = poly[(k + 1) % d]
                raw[fill[a]] = b
                fill[a] += 1
                raw[fill[b]] = a
                fill[b] += 1
        self.start = List[Int](capacity=n + 1)
        self.adj = List[Int](capacity=count[n] // 2 + 1)
        self.start.append(0)
        for i in range(n):
            var lo = count[i]
            var hi = count[i + 1]
            # Insertion sort: rows are short
            for k in range(lo + 1, hi):
                var x = raw[k]
                var j = k - 1
                while j >= lo and raw[j] > x:
                    raw[j + 1] = raw[j]
                    j -= 1
                raw[j + 1] = x
            for k in range(lo, hi):
                if raw[k] != i and (k == lo or raw[k] != raw[k - 1]):
                    self.adj.append(raw[k])
            self.start.append(len(self.adj))

    @inline(.always)
    def degree(self, v: Int) -> Int:
        return self.start[v + 1] - self.start[v]


def _bfs_levels(
    g: _Graph,
    root: Int,
    mut stamp: List[Int],
    mark: Int,
    mut queue: List[Int],
    mut level: List[Int],
) -> Int:
    """Searches breadth first from `root`, leaving the vertices reached in
    `queue` by level, and returns the last level's number."""
    queue.clear()
    queue.append(root)
    stamp[root] = mark
    level[root] = 0
    var head = 0
    while head < len(queue):
        var v = queue[head]
        head += 1
        for k in range(g.start[v], g.start[v + 1]):
            var w = g.adj[k]
            if stamp[w] != mark:
                stamp[w] = mark
                level[w] = level[v] + 1
                queue.append(w)
    return level[queue[len(queue) - 1]]


def _rcm_order(n: Int, polygons: List[List[Int]]) -> List[Int]:
    """Returns the vertices (new -> old) in reverse Cuthill-McKee order."""
    var g = _Graph(n, polygons)
    var visited = List[Bool](length=n, fill=False)
    var stamp = List[Int](length=n, fill=-1)
    var level = List[Int](length=n, fill=0)
    var queue = List[Int]()
    var order = List[Int](capacity=n)
    var mark = 0
    var tmp = List[Int]()
    for s in range(n):
        if visited[s]:
            continue
        # A pseudo-peripheral root: from the farthest level's vertex of
        # least degree, while that lengthens the search (George and Liu)
        var root = s
        var ecc = _bfs_levels(g, root, stamp, mark, queue, level)
        mark += 1
        for _ in range(8):
            var best = -1
            for k in range(len(queue) - 1, -1, -1):
                var v = queue[k]
                if level[v] != ecc:
                    break
                if best < 0 or g.degree(v) < g.degree(best):
                    best = v
            var e = _bfs_levels(g, best, stamp, mark, queue, level)
            mark += 1
            if e <= ecc:
                break
            root = best
            ecc = e
        # Cuthill-McKee from the root: neighbors by increasing degree
        var head = len(order)
        order.append(root)
        visited[root] = True
        while head < len(order):
            var v = order[head]
            head += 1
            tmp.clear()
            for k in range(g.start[v], g.start[v + 1]):
                var w = g.adj[k]
                if not visited[w]:
                    visited[w] = True
                    tmp.append(w)
            for a in range(1, len(tmp)):
                var x = tmp[a]
                var j = a - 1
                while j >= 0 and g.degree(tmp[j]) > g.degree(x):
                    tmp[j + 1] = tmp[j]
                    j -= 1
                tmp[j + 1] = x
            for w in tmp:
                order.append(w)
    order.reverse()
    return order^
