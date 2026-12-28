# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# ===----------------------------------------------------------------------=== #
"""Times mogeometry against geometry-central, stage by stage, on the same
inputs (its C++ twin is
`benchmarks/geometry_central/bench_vs_geometry_central.cpp`).

`benchmarks/bench_vs_geometry_central.sh` builds both and runs them in
turn, a few times each, and prints each stage's median in both and their
ratio. Run it through pixi:

```sh
pixi run -e gcbench bench-gc-build   # compile geometry-central's side
pixi run bench-gc [args]             # run both, print the table
```

The inputs:

- A torus of about `--torus-faces` triangles (default 1,000,000): an
  `n` by `n / 2` grid, each square split along the same diagonal, so its
  elements are in grid order.
- A second torus of `--exact-faces` triangles (default 100,000), with
  the same stages and exact geodesics too (MMP on the large torus takes
  too long to repeat). `0` skips it; equal to `--torus-faces`, the large
  torus gets the exact geodesics instead.
- Each mesh file named, read by `read_manifold_surface_mesh` and
  geometry-central's `readManifoldSurfaceMesh`; exact geodesics only
  with `--exact-files`.
- `--points` points (default 200,000) on the same torus, at parameters
  drawn by `RandomGenerator(1).uniform_real(0, 1)`, which is
  `std::mt19937` and libstdc++'s distribution, so both clouds are the
  same.

The stages on a mesh: building it from its face list (or reading the
file), edge lengths, face areas, halfedge cotan weights, the lumped mass
matrix, the cotan Laplacian (each `require`d in turn, so each times its
own work), the heat method's solver (building and factoring its two
systems) and one distance from vertex 0, fast marching from vertex 0,
and exact geodesics from vertex 0. On a point cloud: neighbors (30
each), normals, tangent coordinates, tangent transport, the tufted
triangulation (local Delaunay triangulations and the intrinsic Delaunay
cover), its Laplacian, and the heat solver with one distance from point
0.

Each line printed is `input<TAB>stage<TAB>milliseconds`.
"""

from std.math import cos, sin, sqrt
from std.sys import argv
from std.time import perf_counter_ns

from mogeometry import (
    GeodesicAlgorithmExact,
    HeatMethodDistanceSolver,
    InitialDistance,
    ManifoldSurfaceMesh,
    PI,
    Point,
    PointCloud,
    PointCloudHeatSolver,
    PointData,
    PointPositionGeometry,
    PointQuantity,
    Quantity,
    RandomGenerator,
    SurfacePoint,
    Vector3,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    fmm_distance,
    read_manifold_surface_mesh,
)


def _ms(t0: Int) -> Float64:
    return Float64(perf_counter_ns() - t0) / 1e6


def _row(input: String, stage: String, ms: Float64):
    print(input, "\t", stage, "\t", ms, sep="")


def surface_stages(
    label: String, mut geom: VertexPositionGeometry, exact: Bool
) raises -> Float64:
    """Times the stages after the mesh is built; returns a sum of results,
    so that none is optimized away."""
    var sink = 0.0
    comptime Q = Quantity
    var t0 = perf_counter_ns()
    geom.require[Q.EDGE_LENGTHS]()
    _row(label, "edge lengths", _ms(t0))
    t0 = perf_counter_ns()
    geom.require[Q.FACE_AREAS]()
    _row(label, "face areas", _ms(t0))
    t0 = perf_counter_ns()
    geom.require[Q.HALFEDGE_COTAN_WEIGHTS]()
    _row(label, "cotan weights", _ms(t0))
    t0 = perf_counter_ns()
    geom.require[Q.VERTEX_LUMPED_MASS_MATRIX]()
    _row(label, "lumped mass matrix", _ms(t0))
    t0 = perf_counter_ns()
    geom.require[Q.COTAN_LAPLACIAN]()
    _row(label, "cotan Laplacian", _ms(t0))

    t0 = perf_counter_ns()
    var heat = HeatMethodDistanceSolver(geom)
    _row(label, "heat method: factor", _ms(t0))
    t0 = perf_counter_ns()
    var d = heat.compute_distance(geom, Vertex(0))
    _row(label, "heat method: distance", _ms(t0))
    sink += d[Vertex(1)]

    t0 = perf_counter_ns()
    var sources: List[InitialDistance] = [
        InitialDistance(SurfacePoint(Vertex(0)))
    ]
    var f = fmm_distance(geom, sources)
    _row(label, "fast marching", _ms(t0))
    sink += f[Vertex(1)]

    if exact:
        t0 = perf_counter_ns()
        var mmp = GeodesicAlgorithmExact(geom)
        var vertex_sources: List[Vertex] = [Vertex(0)]
        mmp.propagate(geom, vertex_sources)
        var e = mmp.distance_function(geom)
        _row(label, "exact geodesics", _ms(t0))
        sink += e[Vertex(1)]
    return sink


def torus(n_faces: Int, exact: Bool) raises -> Float64:
    """Times the stages on a torus of about `n_faces` triangles."""
    var m = Int(sqrt(Float64(n_faces) / 4.0) + 0.5)
    var n = 2 * m
    var label = String("torus ", 2 * n * m)
    var positions = List[Vector3](capacity=n * m)
    for i in range(n):
        for j in range(m):
            var u = 2 * PI * Float64(i) / Float64(n)
            var w = 2 * PI * Float64(j) / Float64(m)
            positions.append(
                Vector3((2 + cos(w)) * cos(u), (2 + cos(w)) * sin(u), sin(w))
            )
    var faces = List[List[Int]](capacity=2 * n * m)
    for i in range(n):
        for j in range(m):
            var a = i * m + j
            var b = ((i + 1) % n) * m + j
            var c = ((i + 1) % n) * m + (j + 1) % m
            var d = i * m + (j + 1) % m
            faces.append([a, b, c])
            faces.append([a, c, d])
    var t0 = perf_counter_ns()
    var mesh = ManifoldSurfaceMesh(faces)
    _row(label, "build mesh", _ms(t0))
    var p = VertexData[Vector3](mesh, positions^, Vector3.zero())
    var geom = VertexPositionGeometry(mesh^, p^)
    return surface_stages(label, geom, exact)


def mesh_file(path: String, exact: Bool) raises -> Float64:
    """Times reading a mesh file, then the stages on it."""
    var start = path.rfind("/").or_else(-1) + 1
    var label = String(path[byte=start:])
    var t0 = perf_counter_ns()
    var geom = read_manifold_surface_mesh(path)
    _row(label, "read mesh", _ms(t0))
    return surface_stages(label, geom, exact)


def cloud(n_points: Int) raises -> Float64:
    """Times the stages on `n_points` points on the torus."""
    var label = String("cloud ", n_points)
    var rng = RandomGenerator(1)
    var pts = List[Vector3](capacity=n_points)
    for _ in range(n_points):
        var u = 2 * PI * rng.uniform_real(0.0, 1.0)
        var w = 2 * PI * rng.uniform_real(0.0, 1.0)
        pts.append(
            Vector3((2 + cos(w)) * cos(u), (2 + cos(w)) * sin(u), sin(w))
        )
    var cloud = PointCloud(n_points)
    var pd = PointData[Vector3](cloud, pts^, Vector3.zero())
    var geom = PointPositionGeometry(cloud^, pd^)
    comptime Q = PointQuantity
    var t0 = perf_counter_ns()
    geom.require[Q.NEIGHBORS]()
    _row(label, "neighbors", _ms(t0))
    t0 = perf_counter_ns()
    geom.require[Q.NORMALS]()
    _row(label, "normals", _ms(t0))
    t0 = perf_counter_ns()
    geom.require[Q.TANGENT_COORDINATES]()
    _row(label, "tangent coordinates", _ms(t0))
    t0 = perf_counter_ns()
    geom.require[Q.TANGENT_TRANSPORT]()
    _row(label, "tangent transport", _ms(t0))
    t0 = perf_counter_ns()
    geom.require[Q.TUFTED_TRIANGULATION]()
    _row(label, "tufted triangulation", _ms(t0))
    t0 = perf_counter_ns()
    geom.require[Q.LAPLACIAN]()
    _row(label, "Laplacian", _ms(t0))
    t0 = perf_counter_ns()
    var solver = PointCloudHeatSolver(geom)
    var d = solver.compute_distance(geom, Point(0))
    _row(label, "heat solver and distance", _ms(t0))
    return d[Point(1)]


def main() raises:
    var torus_faces = 1_000_000
    var exact_faces = 100_000
    var points = 200_000
    var exact_files = False
    var files = List[String]()
    var args = argv()
    var i = 1
    while i < len(args):
        var a = String(args[i])
        match a:
            case "--torus-faces" if i + 1 < len(args):
                i += 1
                torus_faces = atol(args[i])
            case "--exact-faces" if i + 1 < len(args):
                i += 1
                exact_faces = atol(args[i])
            case "--points" if i + 1 < len(args):
                i += 1
                points = atol(args[i])
            case "--exact-files":
                exact_files = True
            case _:
                files.append(a)
        i += 1
    var sink = 0.0
    if torus_faces > 0:
        sink += torus(torus_faces, exact_faces == torus_faces)
    if exact_faces > 0 and exact_faces != torus_faces:
        sink += torus(exact_faces, True)
    for f in files:
        sink += mesh_file(f, exact_files)
    if points > 0:
        sink += cloud(points)
    print("sink", sink)
