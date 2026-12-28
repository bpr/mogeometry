# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# The kernels follow geometry-central's embedded_geometry_interface.cpp
# (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and
# the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Measures which `Vector3` layout is faster: three `Float64` fields, or
a `SIMD[.float64, 4]` (the layout experiment of docs/plan.md,
Performance experiments).

Two parts, on a torus of 1M triangles (500K vertices), in grid order and
with its vertices and faces randomly relabeled:

- `ship`: the layer 3 computations as they ship
  (`compute_face_normals`, ... from `mogeometry.surface`), with whatever
  `Vector3` this tree has. Run it before and after swapping
  `mogeometry/utilities/vector3.mojo` to compare the two layouts on the
  real code.
- `layout`: the same kernels written once, generic over the vector type
  and the storage, on the real `ManifoldSurfaceMesh`:
  - `fields`: three `Float64` fields (as `Vector3` was), in a list
    (24 bytes per position);
  - `simd`: a `SIMD[.float64, 4]` (32 bytes per position);
  - `fields-soa`, `simd-soa`: the positions as three lists of `Float64`
    (structure of arrays), loaded into each vector type.

Kernels: `normals` (each face's unit normal, written as a vector),
`areas` (each face's area), `he-cotan` (each interior halfedge's cotan
weight from positions), `e-cotan` (each edge's), `lap-pos` (half the
cotan Laplacian of the positions, from precomputed edge weights: a
gather and scatter of vectors over vertices), and `assemble` (the cotan
Laplacian's triplets, weights computed from positions, as its assembly
does before sorting). Each row prints a checksum, so the variants can be
seen to compute the same thing.

```sh
pixi run bench-vector3
```
"""

from std.math import cos, sin, sqrt
from std.random import random_ui64, seed
from std.time import perf_counter_ns

from mogeometry import (
    ManifoldSurfaceMesh,
    PI,
    Vector3,
    VertexData,
    compute_edge_cotan_weights_from_positions,
    compute_edge_lengths_from_positions,
    compute_face_areas_from_positions,
    compute_face_normals,
    compute_halfedge_cotan_weights_from_positions,
    compute_vertex_dual_mean_curvature_normals,
)

comptime RUNS = 7
"""Each timing is the best of this many runs."""
comptime N_AROUND = 1000
comptime N_ALONG = 500


# ===----------------------------------------------------------------------=== #
# The two vector types
# ===----------------------------------------------------------------------=== #


trait Vec(Deinitable, ImplicitlyCopyable, Movable):
    @staticmethod
    def make(x: Float64, y: Float64, z: Float64) -> Self:
        ...

    def __add__(self, v: Self) -> Self:
        ...

    def __sub__(self, v: Self) -> Self:
        ...

    def __mul__(self, s: Float64) -> Self:
        ...

    def __iadd__(mut self, v: Self):
        ...

    def dot(self, v: Self) -> Float64:
        ...

    def cross(self, v: Self) -> Self:
        ...

    def norm(self) -> Float64:
        ...

    def unit(self) -> Self:
        ...

    def xyz(self) -> Vector3:
        ...


@fieldwise_init
struct Fields(TrivialRegisterPassable, Vec):
    """Three fields, the arithmetic of `Vector3` before the experiment."""

    var x: Float64
    var y: Float64
    var z: Float64

    @inline(.always)
    @staticmethod
    def make(x: Float64, y: Float64, z: Float64) -> Self:
        return Self(x, y, z)

    @inline(.always)
    def __add__(self, v: Self) -> Self:
        return Self(self.x + v.x, self.y + v.y, self.z + v.z)

    @inline(.always)
    def __sub__(self, v: Self) -> Self:
        return Self(self.x - v.x, self.y - v.y, self.z - v.z)

    @inline(.always)
    def __mul__(self, s: Float64) -> Self:
        return Self(self.x * s, self.y * s, self.z * s)

    @inline(.always)
    def __iadd__(mut self, v: Self):
        self.x += v.x
        self.y += v.y
        self.z += v.z

    @inline(.always)
    def dot(self, v: Self) -> Float64:
        return self.x * v.x + self.y * v.y + self.z * v.z

    @inline(.always)
    def cross(self, v: Self) -> Self:
        return Self(
            self.y * v.z - self.z * v.y,
            self.z * v.x - self.x * v.z,
            self.x * v.y - self.y * v.x,
        )

    @inline(.always)
    def norm(self) -> Float64:
        return sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    @inline(.always)
    def unit(self) -> Self:
        return self * (1.0 / self.norm())

    def xyz(self) -> Vector3:
        return Vector3(self.x, self.y, self.z)


@fieldwise_init
struct Simd(TrivialRegisterPassable, Vec):
    """`(x, y, z, 0)` in one SIMD register; sums add x, y, z in order."""

    var v: SIMD[.float64, 4]

    @inline(.always)
    @staticmethod
    def make(x: Float64, y: Float64, z: Float64) -> Self:
        return Self(SIMD[.float64, 4](x, y, z, 0.0))

    @inline(.always)
    def __add__(self, v: Self) -> Self:
        return Self(self.v + v.v)

    @inline(.always)
    def __sub__(self, v: Self) -> Self:
        return Self(self.v - v.v)

    @inline(.always)
    def __mul__(self, s: Float64) -> Self:
        return Self(self.v * s)

    @inline(.always)
    def __iadd__(mut self, v: Self):
        self.v += v.v

    @inline(.always)
    def dot(self, v: Self) -> Float64:
        var p = self.v * v.v
        return p[0] + p[1] + p[2]

    @inline(.always)
    def cross(self, v: Self) -> Self:
        var a = self.v
        var b = v.v
        return Self(
            a.shuffle[1, 2, 0, 3]() * b.shuffle[2, 0, 1, 3]()
            - a.shuffle[2, 0, 1, 3]() * b.shuffle[1, 2, 0, 3]()
        )

    @inline(.always)
    def norm(self) -> Float64:
        return sqrt(self.dot(self))

    @inline(.always)
    def unit(self) -> Self:
        return self * (1.0 / self.norm())

    def xyz(self) -> Vector3:
        return Vector3(self.v[0], self.v[1], self.v[2])


struct Points[VectorType: Vec, soa: Bool](Movable):
    """Vectors by index: a list of `VectorType`, or (`soa`) three lists of
    `Float64`."""

    var aos: List[Self.VectorType]
    var xs: List[Float64]
    var ys: List[Float64]
    var zs: List[Float64]

    def __init__(out self, n: Int):
        self.aos = List[Self.VectorType]()
        self.xs = List[Float64]()
        self.ys = List[Float64]()
        self.zs = List[Float64]()
        comptime if Self.soa:
            self.xs = List[Float64](length=n, fill=0.0)
            self.ys = List[Float64](length=n, fill=0.0)
            self.zs = List[Float64](length=n, fill=0.0)
        else:
            self.aos = List[Self.VectorType](
                length=n, fill=Self.VectorType.make(0, 0, 0)
            )

    def __init__(out self, ps: List[Vector3]):
        self = Self(len(ps))
        for i in range(len(ps)):
            self.set(i, Self.VectorType.make(ps[i].x, ps[i].y, ps[i].z))

    @inline(.always)
    def get(self, i: Int) -> Self.VectorType:
        comptime if Self.soa:
            return Self.VectorType.make(self.xs[i], self.ys[i], self.zs[i])
        else:
            return self.aos[i]

    @inline(.always)
    def set(mut self, i: Int, v: Self.VectorType):
        comptime if Self.soa:
            var p = v.xyz()
            self.xs[i] = p.x
            self.ys[i] = p.y
            self.zs[i] = p.z
        else:
            self.aos[i] = v

    @inline(.always)
    def add(mut self, i: Int, v: Self.VectorType):
        comptime if Self.soa:
            var p = v.xyz()
            self.xs[i] += p.x
            self.ys[i] += p.y
            self.zs[i] += p.z
        else:
            self.aos[i] += v

    def checksum(self) -> Float64:
        var s = 0.0
        var n = len(self.xs) if Self.soa else len(self.aos)
        for i in range(n):
            var p = self.get(i).xyz()
            s += p.x + 2 * p.y + 3 * p.z
        return s


# ===----------------------------------------------------------------------=== #
# The kernels, generic over the layout
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _cot[
    VectorType: Vec, soa: Bool
](mesh: ManifoldSurfaceMesh, p: Points[VectorType, soa], h0: Int) -> Float64:
    var h = mesh.halfedge(h0)
    var p_b = p.get(mesh.vertex(h).index())
    h = mesh.next(h)
    var p_c = p.get(mesh.vertex(h).index())
    h = mesh.next(h)
    var p_a = p.get(mesh.vertex(h).index())
    var r = p_b - p_a
    var l = p_c - p_a
    return r.dot(l) / r.cross(l).norm() / 2


def k_normals[
    VectorType: Vec, soa: Bool
](
    mesh: ManifoldSurfaceMesh,
    p: Points[VectorType, soa],
    mut out: Points[VectorType, soa],
):
    for f in mesh.faces():
        var h = mesh.halfedge(f)
        var a = p.get(mesh.vertex(h).index())
        h = mesh.next(h)
        var b = p.get(mesh.vertex(h).index())
        h = mesh.next(h)
        var c = p.get(mesh.vertex(h).index())
        out.set(f.index(), (b - a).cross(c - a).unit())


def k_areas[
    VectorType: Vec, soa: Bool
](
    mesh: ManifoldSurfaceMesh,
    p: Points[VectorType, soa],
    mut out: List[Float64],
):
    for f in mesh.faces():
        var h = mesh.halfedge(f)
        var a = p.get(mesh.vertex(h).index())
        h = mesh.next(h)
        var b = p.get(mesh.vertex(h).index())
        h = mesh.next(h)
        var c = p.get(mesh.vertex(h).index())
        out[f.index()] = 0.5 * (b - a).cross(c - a).norm()


def k_he_cotan[
    VectorType: Vec, soa: Bool
](
    mesh: ManifoldSurfaceMesh,
    p: Points[VectorType, soa],
    mut out: List[Float64],
):
    for h in mesh.interior_halfedges():
        out[h.index()] = _cot(mesh, p, h.index())


def k_e_cotan[
    VectorType: Vec, soa: Bool
](
    mesh: ManifoldSurfaceMesh,
    p: Points[VectorType, soa],
    mut out: List[Float64],
):
    for e in mesh.edges():
        var s = 0.0
        for h in mesh.adjacent_interior_halfedges(e):
            s += _cot(mesh, p, h.index())
        out[e.index()] = s


def k_lap_pos[
    VectorType: Vec, soa: Bool
](
    mesh: ManifoldSurfaceMesh,
    p: Points[VectorType, soa],
    w: List[Float64],
    mut out: Points[VectorType, soa],
):
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        var i = mesh.tail_vertex(h).index()
        var j = mesh.tip_vertex(h).index()
        var d = (p.get(i) - p.get(j)) * (w[e.index()] / 2)
        out.add(i, d)
        out.add(j, d * -1.0)


def k_assemble[
    VectorType: Vec, soa: Bool
](
    mesh: ManifoldSurfaceMesh,
    p: Points[VectorType, soa],
    mut rows: List[Int32],
    mut cols: List[Int32],
    mut vals: List[Float64],
):
    var k = 0
    for e in mesh.edges():
        var w = 0.0
        for h in mesh.adjacent_interior_halfedges(e):
            w += _cot(mesh, p, h.index())
        var h = mesh.halfedge(e)
        var i = Int32(mesh.tail_vertex(h).index())
        var j = Int32(mesh.tip_vertex(h).index())
        rows[k] = i
        cols[k] = j
        vals[k] = -w
        rows[k + 1] = j
        cols[k + 1] = i
        vals[k + 1] = -w
        rows[k + 2] = i
        cols[k + 2] = i
        vals[k + 2] = w
        rows[k + 3] = j
        cols[k + 3] = j
        vals[k + 3] = w
        k += 4


# ===----------------------------------------------------------------------=== #
# The mesh
# ===----------------------------------------------------------------------=== #


struct Torus(Movable):
    var mesh: ManifoldSurfaceMesh
    var positions: List[Vector3]

    def __init__(out self, shuffle: Bool) raises:
        comptime n = N_AROUND
        comptime m = N_ALONG
        var perm_v = _permutation(n * m, shuffle)
        self.positions = List[Vector3](length=n * m, fill=Vector3.zero())
        for i in range(n):
            for j in range(m):
                var u = 2 * PI * Float64(i) / Float64(n)
                var w = 2 * PI * Float64(j) / Float64(m)
                self.positions[perm_v[i * m + j]] = Vector3(
                    (2 + cos(w)) * cos(u), (2 + cos(w)) * sin(u), sin(w)
                )
        var tris = List[List[Int]]()
        for i in range(n):
            for j in range(m):
                var a = perm_v[i * m + j]
                var b = perm_v[((i + 1) % n) * m + j]
                var c = perm_v[((i + 1) % n) * m + (j + 1) % m]
                var d = perm_v[i * m + (j + 1) % m]
                tris.append([a, b, c])
                tris.append([a, c, d])
        var perm_f = _permutation(len(tris), shuffle)
        var faces = List[List[Int]](length=len(tris), fill=List[Int]())
        for f in range(len(tris)):
            faces[perm_f[f]] = tris[f].copy()
        self.mesh = ManifoldSurfaceMesh(faces)


def _permutation(n: Int, shuffle: Bool) -> List[Int]:
    var p = List[Int](capacity=n)
    for i in range(n):
        p.append(i)
    if shuffle:
        for i in range(n - 1, 0, -1):
            var j = Int(random_ui64(0, UInt64(i)))
            var t = p[i]
            p[i] = p[j]
            p[j] = t
    return p^


# ===----------------------------------------------------------------------=== #
# Timing
# ===----------------------------------------------------------------------=== #


def _ms(t0: Int) -> Float64:
    return Float64(perf_counter_ns() - t0) / 1e6


def _sum(xs: List[Float64]) -> Float64:
    var s = 0.0
    for i in range(len(xs)):
        s += xs[i] * Float64(1 + i % 7)
    return s


def _row(kernel: String, variant: String, ms: Float64, check: Float64):
    var k = kernel
    while k.byte_length() < 10:
        k += " "
    var v = variant
    while v.byte_length() < 12:
        v += " "
    print("  ", k, v, String(Float64(Int(ms * 10)) / 10), "ms   check", check)


def bench_layout[VectorType: Vec, soa: Bool](t: Torus, variant: String):
    ref mesh = t.mesh
    var p = Points[VectorType, soa](t.positions)
    var nv = len(t.positions)
    var nf = mesh.n_faces()
    var normals = Points[VectorType, soa](nf)
    var best = Float64.max
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        k_normals(mesh, p, normals)
        best = min(best, _ms(t0))
    _row("normals", variant, best, normals.checksum())

    var areas = List[Float64](length=nf, fill=0.0)
    best = Float64.max
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        k_areas(mesh, p, areas)
        best = min(best, _ms(t0))
    _row("areas", variant, best, _sum(areas))

    var hc = List[Float64](length=mesh.n_halfedges(), fill=0.0)
    best = Float64.max
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        k_he_cotan(mesh, p, hc)
        best = min(best, _ms(t0))
    _row("he-cotan", variant, best, _sum(hc))

    var ec = List[Float64](length=mesh.n_edges(), fill=0.0)
    best = Float64.max
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        k_e_cotan(mesh, p, ec)
        best = min(best, _ms(t0))
    _row("e-cotan", variant, best, _sum(ec))

    best = Float64.max
    var lp = Points[VectorType, soa](nv)
    for _ in range(RUNS):
        lp = Points[VectorType, soa](nv)
        var t0 = perf_counter_ns()
        k_lap_pos(mesh, p, ec, lp)
        best = min(best, _ms(t0))
    _row("lap-pos", variant, best, lp.checksum())

    var nt = 4 * mesh.n_edges()
    var rows = List[Int32](length=nt, fill=0)
    var cols = List[Int32](length=nt, fill=0)
    var vals = List[Float64](length=nt, fill=0.0)
    best = Float64.max
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        k_assemble(mesh, p, rows, cols, vals)
        best = min(best, _ms(t0))
    _row("assemble", variant, best, _sum(vals))


def bench_ship(t: Torus) raises:
    ref mesh = t.mesh
    var values = List[Vector3](capacity=len(t.positions))
    for i in range(len(t.positions)):
        values.append(t.positions[i])
    var p = VertexData[Vector3](mesh, values^, Vector3.zero())
    var best = Float64.max
    var check = 0.0
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        var r = compute_face_normals(mesh, p)
        best = min(best, _ms(t0))
        check = 0.0
        for f in mesh.faces():
            check += r[f].x + 2 * r[f].y + 3 * r[f].z
    _row("normals", "ship", best, check)

    best = Float64.max
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        var r = compute_face_areas_from_positions(mesh, p)
        best = min(best, _ms(t0))
        check = _sum(r.raw())
    _row("areas", "ship", best, check)

    best = Float64.max
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        var r = compute_halfedge_cotan_weights_from_positions(mesh, p)
        best = min(best, _ms(t0))
        check = _sum(r.raw())
    _row("he-cotan", "ship", best, check)

    best = Float64.max
    var w = compute_edge_cotan_weights_from_positions(mesh, p)
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        w = compute_edge_cotan_weights_from_positions(mesh, p)
        best = min(best, _ms(t0))
        check = _sum(w.raw())
    _row("e-cotan", "ship", best, check)

    best = Float64.max
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        var r = compute_vertex_dual_mean_curvature_normals(mesh, p, w)
        best = min(best, _ms(t0))
        check = 0.0
        for v in mesh.vertices():
            check += r[v].x + 2 * r[v].y + 3 * r[v].z
    _row("lap-pos", "ship", best, check)

    best = Float64.max
    for _ in range(RUNS):
        var t0 = perf_counter_ns()
        var r = compute_edge_lengths_from_positions(mesh, p)
        best = min(best, _ms(t0))
        check = _sum(r.raw())
    _row("lengths", "ship", best, check)


def main() raises:
    seed(1)
    for shuffle in [False, True]:
        var t = Torus(shuffle)
        print(
            "torus,",
            t.mesh.n_faces(),
            "faces,",
            "shuffled" if shuffle else "grid order",
        )
        bench_ship(t)
        bench_layout[Fields, False](t, "fields")
        bench_layout[Simd, False](t, "simd")
        bench_layout[Fields, True](t, "fields-soa")
        bench_layout[Simd, True](t, "simd-soa")
