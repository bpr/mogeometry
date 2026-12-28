# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# ===----------------------------------------------------------------------=== #
"""Measures how much element order matters on real meshes, and what a
reordering at load costs and saves (the element order experiment of
docs/plan.md, Performance experiments).

Each mesh is read as a polygon soup, reordered, and built into a
`ManifoldSurfaceMesh`, which keeps the soup's vertex and face indices
and numbers edges and halfedges by face; so reordering the soup orders
the whole mesh. The orders:

- `file`: the file's own.
- `faces`: the file's vertices, faces sorted by their lowest vertex.
- `morton`: `ElementOrder.SPATIAL`, vertices along a Z-order curve
  through their positions, faces by their lowest vertex.
- `hilbert`: the same along a Hilbert curve (written here; it was no
  better than Morton's and costs more, so it does not ship).
- `rcm`: `ElementOrder.RCM`, vertices by reverse Cuthill-McKee on the
  edge graph, faces by their lowest vertex.
- `random`: vertices and faces shuffled (the worst case).

For each order, the first table gives what it costs (`reorder`, the
permutation and the new soup; `build`, the mesh) and how ordered the
result is: `span`, the geometric mean of `|i - j| + 1` over edges `ij`;
and cache misses per element simulated in an L1-like (32 KB) and an
L2-like (256 KB) cache, 8-way LRU, 64-byte lines, for a face loop
(`f`: each face's halfedges, their vertices, the positions) and a
one-ring loop (`v`: each vertex's outgoing halfedges, their tips, the
positions). The second table times the shipping code, best of a few
runs: face areas, face normals, edge cotan weights, the Laplacian of
the positions (`lap-pos`, an edge loop scattering to vertices), vertex
normals (a vertex loop gathering from faces), a one-ring sum of
positions (`ring`), the cotan Laplacian's assembly (`lapl`), AMD's
ordering of its pattern (`amd`; `fill` is the factor's entries per
entry of the Laplacian in that ordering), and the heat method distance (`heat-f`:
building and factoring its systems; `heat-s`: one solve), skipped above
`HEAT_MAX_FACES` (as is `amd`). Areas are summed per order as a check that the mesh is the same.

```sh
pixi run bench-order                      # the test meshes and a torus
pixi run bench-order path/to/mesh.ply ... # any mesh files
```

A file that does not make a manifold, oriented mesh is read again with
`repair=True` (non-manifold edges and vertices split, faces oriented, and
repeated faces dropped), and its read time is then reading and repairing;
its meshes are built from their twin lists (`build`), since a repair can
leave two edges between the same vertices.
"""

from std.math import cos, log2, sin
from std.random import random_ui64, seed
from std.sys import argv
from std.time import perf_counter_ns

from molina import amd_ordering, cholesky_nonzeros

from mogeometry import (
    EdgeData,
    ElementOrder,
    FaceSide,
    HeatMethodDistanceSolver,
    ManifoldSurfaceMesh,
    MeshFileType,
    PI,
    SimplePolygonMesh,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    compute_corner_angles_from_positions,
    compute_cotan_laplacian,
    compute_edge_cotan_weights_from_positions,
    compute_face_areas_from_positions,
    compute_face_normals,
    compute_vertex_dual_mean_curvature_normals,
    compute_vertex_normals,
    make_manifold_surface_mesh_and_geometry,
    read_manifold_surface_mesh,
)

comptime RUNS = 7
"""Each kernel timing is the best of this many runs."""
comptime HEAT_RUNS = 2
"""The heat method timings are the best of this many runs."""
comptime HEAT_MAX_FACES = 2_000_000
"""Meshes with more faces skip AMD and the heat method (their memory)."""


# ===----------------------------------------------------------------------=== #
# Orders
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct Order(Equatable, ImplicitlyCopyable):
    """An element order to build a mesh in."""

    var value: Int

    comptime FILE = Order(0)
    comptime FACES = Order(1)
    comptime MORTON = Order(2)
    comptime HILBERT = Order(3)
    comptime RCM = Order(4)
    comptime RANDOM = Order(5)

    def name(self) -> String:
        if self == Order.FILE:
            return "file"
        if self == Order.FACES:
            return "faces"
        if self == Order.MORTON:
            return "morton"
        if self == Order.HILBERT:
            return "hilbert"
        if self == Order.RCM:
            return "rcm"
        return "random"


struct Reordered(Movable):
    """A soup in a new order, where each old vertex went, its twin list
    (if it has one) in the new order, and how long the reordering took."""

    var soup: SimplePolygonMesh
    var rank: List[Int]
    """`rank[old] = new`, for vertices."""
    var twins: List[List[FaceSide]]
    var ms: Float64

    def __init__(
        out self,
        var soup: SimplePolygonMesh,
        var rank: List[Int],
        var twins: List[List[FaceSide]],
        ms: Float64,
    ):
        self.soup = soup^
        self.rank = rank^
        self.twins = twins^
        self.ms = ms


def renumber_twins(
    twins: List[List[FaceSide]], new_face: List[Int]
) -> List[List[FaceSide]]:
    """Returns a twin list with its faces moved (`new_face[old] = new`;
    faces are not rotated, so sides keep their numbers)."""
    if len(twins) == 0:
        return List[List[FaceSide]]()
    var out = List[List[FaceSide]](length=len(twins), fill=[])
    for f in range(len(twins)):
        var row = List[FaceSide](capacity=len(twins[f]))
        for t in twins[f]:
            if t.is_none():
                row.append(FaceSide())
            else:
                row.append(FaceSide(face=new_face[t.face], side=t.side))
        out[new_face[f]] = row^
    return out^


def reorder(
    soup: SimplePolygonMesh, twins: List[List[FaceSide]], order: Order
) raises -> Reordered:
    """Returns the soup (and its twin list, if not empty) in an order
    (texture coordinates are dropped). Morton and RCM are the shipping
    `SimplePolygonMesh.reorder` (timed on a copy of the soup); the others
    are written here."""
    if order == Order.MORTON or order == Order.RCM:
        var out = SimplePolygonMesh(
            soup.polygons.copy(),
            soup.vertex_coordinates.copy(),
        )
        var t0 = perf_counter_ns()
        var r = out.reorder(
            ElementOrder.SPATIAL if order == Order.MORTON else ElementOrder.RCM
        )
        var new_twins = renumber_twins(twins, r.new_face)
        var ms = _ms(t0)
        return Reordered(out^, r.new_vertex.copy(), new_twins^, ms)
    var t0 = perf_counter_ns()
    var nv = len(soup.vertex_coordinates)
    var nf = len(soup.polygons)
    var vertex_order: List[Int]  # new -> old
    match order:
        case Order.HILBERT:
            vertex_order = hilbert_order(soup.vertex_coordinates)
        case Order.RANDOM:
            vertex_order = shuffled(nv)
        case _:
            vertex_order = identity(nv)
    var rank = List[Int](length=nv, fill=0)
    for i in range(nv):
        rank[vertex_order[i]] = i
    var positions = List[Vector3](capacity=nv)
    for i in range(nv):
        positions.append(soup.vertex_coordinates[vertex_order[i]])
    var face_order: List[Int]
    match order:
        case Order.FILE:
            face_order = identity(nf)
        case Order.RANDOM:
            face_order = shuffled(nf)
        case _:
            face_order = faces_by_lowest_vertex(soup.polygons, rank)
    var polygons = List[List[Int]](capacity=nf)
    for k in range(nf):
        ref poly = soup.polygons[face_order[k]]
        var face = List[Int](capacity=len(poly))
        for v in poly:
            face.append(rank[v])
        polygons.append(face^)
    var new_twins = List[List[FaceSide]]()
    if len(twins) > 0:
        var new_face = List[Int](length=nf, fill=0)
        for k in range(nf):
            new_face[face_order[k]] = k
        new_twins = renumber_twins(twins, new_face)
    var ms = _ms(t0)
    return Reordered(
        SimplePolygonMesh(polygons^, positions^), rank^, new_twins^, ms
    )


def identity(n: Int) -> List[Int]:
    var p = List[Int](capacity=n)
    for i in range(n):
        p.append(i)
    return p^


def shuffled(n: Int) -> List[Int]:
    var p = identity(n)
    for i in range(n - 1, 0, -1):
        var j = Int(random_ui64(0, UInt64(i)))
        var t = p[i]
        p[i] = p[j]
        p[j] = t
    return p^


def faces_by_lowest_vertex(
    polygons: List[List[Int]], rank: List[Int]
) -> List[Int]:
    """Returns the faces sorted by their lowest (new) vertex, stably: a
    counting sort."""
    var nf = len(polygons)
    var nv = len(rank)
    var low = List[Int](capacity=nf)
    var start = List[Int](length=nv + 1, fill=0)
    for f in range(nf):
        var m = nv
        for v in polygons[f]:
            m = min(m, rank[v])
        low.append(m)
        start[m + 1] += 1
    for i in range(nv):
        start[i + 1] += start[i]
    var out = List[Int](length=nf, fill=0)
    for f in range(nf):
        out[start[low[f]]] = f
        start[low[f]] += 1
    return out^


def radix_order(keys: List[UInt64]) -> List[Int]:
    """Returns the indices sorted by key, stably: an LSD radix sort by
    bytes, skipping the bytes all keys share."""
    var n = len(keys)
    var idx = identity(n)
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


def hilbert_order(positions: List[Vector3]) -> List[Int]:
    """Returns the vertices in the order of a Hilbert curve through their
    positions, quantized to 21 bits per axis in their bounding cube."""
    comptime BITS = 21
    var n = len(positions)
    if n == 0:
        return List[Int]()
    var lo = positions[0]
    var hi = positions[0]
    for i in range(n):
        var p = positions[i]
        lo = Vector3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vector3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    var extent = max(hi.x - lo.x, max(hi.y - lo.y, hi.z - lo.z))
    var scale = Float64((1 << BITS) - 1) / extent if extent > 0 else 0.0
    var keys = List[UInt64](capacity=n)
    for i in range(n):
        var p = positions[i]
        var x = UInt64(Int((p.x - lo.x) * scale))
        var y = UInt64(Int((p.y - lo.y) * scale))
        var z = UInt64(Int((p.z - lo.z) * scale))
        keys.append(hilbert_key(x, y, z, BITS))
    return radix_order(keys)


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


@inline(.always)
def interleave(x: UInt64, y: UInt64, z: UInt64) -> UInt64:
    """Returns the Morton key of 21-bit coordinates: their bits
    interleaved, `x` highest."""
    return (_spread(x) << 2) | (_spread(y) << 1) | _spread(z)


def hilbert_key(x0: UInt64, y0: UInt64, z0: UInt64, bits: Int) -> UInt64:
    """Returns the Hilbert curve index of a point (Skilling's transform,
    "Programming the Hilbert curve", 2004, then interleaved)."""
    var x = x0
    var y = y0
    var z = z0
    var m = UInt64(1) << UInt64(bits - 1)
    # Inverse undo
    var q = m
    while q > 1:
        var p = q - 1
        if x & q:
            x ^= p
        if y & q:
            x ^= p
        else:
            var t = (x ^ y) & p
            x ^= t
            y ^= t
        if z & q:
            x ^= p
        else:
            var t = (x ^ z) & p
            x ^= t
            z ^= t
        q >>= 1
    # Gray encode
    y ^= x
    z ^= y
    var t: UInt64 = 0
    q = m
    while q > 1:
        if z & q:
            t ^= q - 1
        q >>= 1
    return interleave(x ^ t, y ^ t, z ^ t)


# ===----------------------------------------------------------------------=== #
# How ordered a mesh is
# ===----------------------------------------------------------------------=== #


struct Cache(Movable):
    """A set-associative LRU cache of 64-byte lines, counting misses."""

    var sets: Int
    var ways: Int
    var lines: List[UInt64]  # per set, most recent first; 0 is empty
    var misses: Int

    def __init__(out self, bytes: Int, ways: Int):
        self.ways = ways
        self.sets = bytes // 64 // ways
        self.lines = List[UInt64](length=self.sets * ways, fill=0)
        self.misses = 0

    @inline(.always)
    def access(mut self, address: UInt64):
        var line = (address >> 6) + 1
        var base = Int(line % UInt64(self.sets)) * self.ways
        var k = 0
        while k < self.ways and self.lines[base + k] != line:
            k += 1
        if k == self.ways:
            self.misses += 1
            k = self.ways - 1
        while k > 0:
            self.lines[base + k] = self.lines[base + k - 1]
            k -= 1
        self.lines[base] = line


comptime _POSITIONS: UInt64 = 0
comptime _HE_NEXT: UInt64 = 1 << 40
comptime _HE_VERTEX: UInt64 = 2 << 40
comptime _F_HALFEDGE: UInt64 = 3 << 40
comptime _V_HALFEDGE: UInt64 = 4 << 40


@inline(.always)
def _access_all(mut l1: Cache, mut l2: Cache, address: UInt64):
    l1.access(address)
    l2.access(address)


struct Locality(ImplicitlyCopyable):
    var span: Float64
    var l1_face: Float64
    var l2_face: Float64
    var l1_vertex: Float64
    var l2_vertex: Float64

    def __init__(out self, mesh: ManifoldSurfaceMesh):
        """Measures a mesh's order: the mean edge span, and the misses
        of a face loop and a one-ring loop in simulated caches (positions
        32 bytes each, connectivity 4)."""
        var log_sum = 0.0
        for e in mesh.edges():
            var h = mesh.halfedge(e)
            var i = mesh.tail_vertex(h).index()
            var j = mesh.tip_vertex(h).index()
            log_sum += log2(Float64(abs(i - j) + 1))
        self.span = 2.0 ** (log_sum / Float64(mesh.n_edges()))

        var l1 = Cache(32 * 1024, 8)
        var l2 = Cache(256 * 1024, 8)
        for f in mesh.faces():
            _access_all(l1, l2, _F_HALFEDGE + UInt64(4 * f.index()))
            for h in mesh.adjacent_halfedges(f):
                var i = UInt64(h.index())
                _access_all(l1, l2, _HE_VERTEX + 4 * i)
                var v = UInt64(mesh.vertex(h).index())
                _access_all(l1, l2, _POSITIONS + 32 * v)
                _access_all(l1, l2, _HE_NEXT + 4 * i)
        var nf = Float64(mesh.n_faces())
        self.l1_face = Float64(l1.misses) / nf
        self.l2_face = Float64(l2.misses) / nf

        l1 = Cache(32 * 1024, 8)
        l2 = Cache(256 * 1024, 8)
        for v in mesh.vertices():
            _access_all(l1, l2, _V_HALFEDGE + UInt64(4 * v.index()))
            _access_all(l1, l2, _POSITIONS + UInt64(32 * v.index()))
            for h in mesh.outgoing_halfedges(v):
                var t = UInt64(mesh.twin(h).index())
                _access_all(l1, l2, _HE_VERTEX + 4 * t)
                var w = UInt64(mesh.tip_vertex(h).index())
                _access_all(l1, l2, _POSITIONS + 32 * w)
                _access_all(l1, l2, _HE_NEXT + 4 * t)
        var nv = Float64(mesh.n_vertices())
        self.l1_vertex = Float64(l1.misses) / nv
        self.l2_vertex = Float64(l2.misses) / nv


# ===----------------------------------------------------------------------=== #
# Timing
# ===----------------------------------------------------------------------=== #


def _ms(t0: Int) -> Float64:
    return Float64(perf_counter_ns() - t0) / 1e6


def _cell(x: Float64, width: Int, digits: Int = 1) -> String:
    var scale = 10.0**digits
    var r = Float64(Int(x * scale + 0.5)) / scale
    var s = String(r)
    while s.byte_length() < width:
        s = String(" ", s)
    return s


def _pad(s: String, width: Int) -> String:
    var out = s
    while out.byte_length() < width:
        out += " "
    return out


struct Timings(Copyable):
    var values: List[Float64]
    var area: Float64
    var fill: Float64
    """`nnz(L) / nnz(A)` for the cotan Laplacian `A` in AMD's order."""

    def __init__(out self):
        self.values = List[Float64]()
        self.area = 0.0
        self.fill = 0.0


def ring_sum(mesh: ManifoldSurfaceMesh, p: VertexData[Vector3]) -> Float64:
    """Sums each vertex's neighbors' positions (a smoothing step, reduced
    to a checksum)."""
    var check = 0.0
    for v in mesh.vertices():
        var s = Vector3.zero()
        for h in mesh.outgoing_halfedges(v):
            s += p[mesh.tip_vertex(h)]
        check += s.x + s.y + s.z
    return check


def time_kernels(
    mut geom: VertexPositionGeometry, source: Int
) raises -> Timings:
    var out = Timings()
    ref mesh = geom.mesh()
    ref p = geom.vertex_positions()

    var best = Float64.max
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        var r = compute_face_areas_from_positions(mesh, p)
        best = min(best, _ms(t0))
        out.area = 0.0
        for f in mesh.faces():
            out.area += r[f]
    out.values.append(best)

    best = Float64.max
    var normals = compute_face_normals(mesh, p)
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        normals = compute_face_normals(mesh, p)
        best = min(best, _ms(t0))
    out.values.append(best)

    best = Float64.max
    var w = compute_edge_cotan_weights_from_positions(mesh, p)
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        w = compute_edge_cotan_weights_from_positions(mesh, p)
        best = min(best, _ms(t0))
    out.values.append(best)

    best = Float64.max
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        var r = compute_vertex_dual_mean_curvature_normals(mesh, p, w)
        best = min(best, _ms(t0))
        _ = r^
    out.values.append(best)

    var angles = compute_corner_angles_from_positions(mesh, p)
    best = Float64.max
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        var r = compute_vertex_normals(mesh, normals, angles)
        best = min(best, _ms(t0))
        _ = r^
    out.values.append(best)

    best = Float64.max
    var check = 0.0
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        check = ring_sum(mesh, p)
        best = min(best, _ms(t0))
    out.values.append(best)
    if check != check:
        print("ring sum is NaN")

    var indices = VertexData[Int](mesh, 0)
    for v in mesh.vertices():
        indices[v] = v.index()
    best = Float64.max
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        var lap = compute_cotan_laplacian(mesh, indices, w)
        best = min(best, _ms(t0))
        _ = lap^
    out.values.append(best)

    if mesh.n_faces() > HEAT_MAX_FACES:
        return out^
    # AMD and the fill depend on the pattern alone: the graph Laplacian
    # (a scan's faces of no area give the cotan one NaN weights)
    var ones = EdgeData[Float64](mesh, 1.0)
    var lap = compute_cotan_laplacian(mesh, indices, ones)
    best = Float64.max
    var perm = List[Int]()
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        perm = amd_ordering(lap)
        best = min(best, _ms(t0))
    out.values.append(best)
    out.fill = Float64(cholesky_nonzeros(lap, perm)) / Float64(lap.nnz())

    if mesh.n_faces() <= HEAT_MAX_FACES:
        var build = Float64.max
        var solve = Float64.max
        try:
            for _ in range(HEAT_RUNS):
                var t0 = perf_counter_ns()
                var solver = HeatMethodDistanceSolver(
                    geom, use_robust_laplacian=True
                )
                build = min(build, _ms(t0))
                t0 = perf_counter_ns()
                var d = solver.compute_distance(geom, Vertex(source))
                solve = min(solve, _ms(t0))
                _ = d^
            out.values.append(build)
            out.values.append(solve)
        except e:
            print("  heat method failed:", e)
    return out^


# ===----------------------------------------------------------------------=== #
# The meshes
# ===----------------------------------------------------------------------=== #


def torus(n_around: Int, n_along: Int) -> SimplePolygonMesh:
    """Returns a torus of `2 n_around n_along` triangles, in grid order."""
    var positions = List[Vector3](capacity=n_around * n_along)
    for i in range(n_around):
        for j in range(n_along):
            var u = 2 * PI * Float64(i) / Float64(n_around)
            var w = 2 * PI * Float64(j) / Float64(n_along)
            positions.append(
                Vector3((2 + cos(w)) * cos(u), (2 + cos(w)) * sin(u), sin(w))
            )
    var tris = List[List[Int]]()
    for i in range(n_around):
        for j in range(n_along):
            var a = i * n_along + j
            var b = ((i + 1) % n_around) * n_along + j
            var c = ((i + 1) % n_around) * n_along + (j + 1) % n_along
            var d = i * n_along + (j + 1) % n_along
            tris.append([a, b, c])
            tris.append([a, c, d])
    return SimplePolygonMesh(tris^, positions^)


def build(
    soup: SimplePolygonMesh, twins: List[List[FaceSide]]
) raises -> VertexPositionGeometry:
    """Builds a soup's mesh, from its twin list if it has one."""
    if len(twins) == 0:
        return make_manifold_surface_mesh_and_geometry(
            soup.polygons, soup.vertex_coordinates
        )
    var mesh = ManifoldSurfaceMesh(soup.polygons, twins)
    var positions = VertexData[Vector3](mesh, Vector3(0.0, 0.0, 0.0))
    for i in range(len(soup.vertex_coordinates)):
        positions[Vertex(i)] = soup.vertex_coordinates[i]
    return VertexPositionGeometry(mesh^, positions^)


def twin_list(mesh: ManifoldSurfaceMesh) -> List[List[FaceSide]]:
    """Returns the twin list of a compressed mesh, in the order of its
    `get_face_vertex_list()`."""
    var side = List[Int](length=mesh.n_halfedges(), fill=-1)
    for f in mesh.faces():
        var k = 0
        for h in mesh.adjacent_halfedges(f):
            side[h.index()] = k
            k += 1
    var out = List[List[FaceSide]](capacity=mesh.n_faces())
    for f in mesh.faces():
        var row = List[FaceSide]()
        for h in mesh.adjacent_halfedges(f):
            var t = mesh.twin(h)
            if not mesh.is_interior(t):
                row.append(FaceSide())
            else:
                row.append(
                    FaceSide(face=mesh.face(t).index(), side=side[t.index()])
                )
        out.append(row^)
    return out^


def run(
    name: String,
    soup: SimplePolygonMesh,
    read_ms: Float64,
    twins: List[List[FaceSide]] = List[List[FaceSide]](),
) raises:
    print()
    print(
        name,
        ":",
        len(soup.vertex_coordinates),
        "vertices,",
        len(soup.polygons),
        "faces; read",
        _cell(read_ms, 1),
        "ms",
    )
    var orders = [
        Order.FILE,
        Order.FACES,
        Order.MORTON,
        Order.HILBERT,
        Order.RCM,
        Order.RANDOM,
    ]
    var rows = List[String]()
    var timing_rows = List[Timings]()
    for order in orders:
        var r = reorder(soup, twins, order)
        var reorder_ms = r.ms
        var t0 = perf_counter_ns()
        var geom = build(r.soup, r.twins)
        var build_ms = _ms(t0)
        var loc = Locality(geom.mesh())
        rows.append(
            String(
                "  ",
                _pad(order.name(), 8),
                _cell(reorder_ms, 9),
                _cell(build_ms, 9),
                _cell(loc.span, 10),
                _cell(loc.l1_face, 7, 2),
                _cell(loc.l2_face, 7, 2),
                _cell(loc.l1_vertex, 7, 2),
                _cell(loc.l2_vertex, 7, 2),
            )
        )
        var source = r.rank[0]
        _ = r^
        timing_rows.append(time_kernels(geom, source))
    print("  order     reorder    build      span   L1/f   L2/f   L1/v   L2/v")
    for row in rows:
        print(row)
    print(
        "  order     areas  normals  e-cotan  lap-pos  v-norms     ring   "
        " lapl      amd   heat-f   heat-s   fill   area"
    )
    for k in range(len(orders)):
        var line = String("  ", _pad(orders[k].name(), 8))
        ref values = timing_rows[k].values
        for x in values:
            line += _cell(x, 9)
        for _ in range(len(values), 10):
            line += "        -"
        line += _cell(timing_rows[k].fill, 7, 2)
        line += String("   ", timing_rows[k].area)
        print(line)


def main() raises:
    seed(1)
    var args = argv()
    if len(args) <= 1:
        run("torus", torus(1000, 500), 0.0)
        for path in ["tests/meshes/bob_small.ply", "tests/meshes/spot.ply"]:
            var t0 = perf_counter_ns()
            var soup = SimplePolygonMesh(path)
            var read_ms = _ms(t0)
            _ = soup.strip_unused_vertices()
            run(path, soup, read_ms)
        return
    for i in range(1, len(args)):
        var path = String(args[i])
        try:
            load_and_run(path)
        except e:
            print()
            print(path, ": skipped,", e)


def load_and_run(path: String) raises:
    var soup = SimplePolygonMesh()
    var t0 = perf_counter_ns()
    var t = soup.read_mesh_from_file(path)
    _ = soup.strip_unused_vertices()
    if t == MeshFileType.STL:
        soup.merge_identical_vertices()
    var read_ms = _ms(t0)
    try:
        _ = make_manifold_surface_mesh_and_geometry(
            soup.polygons, soup.vertex_coordinates
        )
    except e:
        # Not a manifold, oriented mesh: read it again with repair (the
        # read's time is then that of reading and repairing)
        print()
        print(path, ":", e)
        t0 = perf_counter_ns()
        var geom = read_manifold_surface_mesh(path, repair=True)
        read_ms = _ms(t0)
        ref mesh = geom.mesh()
        var positions = List[Vector3](capacity=mesh.n_vertices())
        for v in mesh.vertices():
            positions.append(geom.vertex_positions()[v])
        print(
            "  repaired:",
            len(soup.vertex_coordinates),
            "->",
            mesh.n_vertices(),
            "vertices,",
            len(soup.polygons),
            "->",
            mesh.n_faces(),
            "faces,",
            mesh.n_connected_components(),
            "components,",
            mesh.n_boundary_loops(),
            "boundary loops",
        )
        soup = SimplePolygonMesh(mesh.get_face_vertex_list(), positions^)
        # a repaired mesh may have two edges between the same vertices (an
        # edge cut where its ends stayed whole), so it is built from its
        # twins, as the reader built it
        run(path, soup, read_ms, twin_list(mesh))
        return
    run(path, soup, read_ms)
