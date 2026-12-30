# mogeometry

Geometry processing on surface meshes and point clouds, in pure Mojo: a
port of [geometry-central](https://github.com/nmwsharp/geometry-central),
the C++ library behind Keenan Crane's discrete differential geometry
course. It follows geometry-central's API and module layout (a C++ file
`src/surface/heat_method_distance.cpp` is the Mojo module
`mogeometry/surface/heat_method_distance.mojo`), with Mojo naming.

The port starts from geometry-central commit `019669d` (2026-06-13), and
every layer of its algorithms is ported. Sparse linear algebra (sparse
Cholesky and LDLᵀ, Krylov and eigenvalue solvers) comes from
[molina](https://github.com/bpr/molina), which was split out of
[MojoDEC](https://github.com/bpr/MojoDEC), a sibling project on discrete
exterior calculus.

## What's in it

- **Meshes.** Halfedge `ManifoldSurfaceMesh` and the general
  `SurfaceMesh` (non-manifold edges and vertices, any orientation), with
  repairs from one to the other. Element handles, navigation and
  iterators, `MeshData` containers, mutations (flip, split, collapse,
  insert) with `compress()` and `MutationManager`. Mesh files: OBJ, PLY,
  STL and OFF in, OBJ out, and PLY with per-element data both ways
  (`RichSurfaceMeshData`). Elements can be reordered for memory locality
  (`ElementOrder`).
- **Geometry.** `VertexPositionGeometry` and `EdgeLengthGeometry`, with
  geometry-central's cached quantities: lengths, angles, areas,
  normals, curvatures, tangent frames and transport. Operators as molina
  `CSRMatrix`es: the cotan Laplacian, mass matrices, DEC operators,
  connection Laplacians, Crouzeix-Raviart and polygon operators.
- **Algorithms on fixed meshes.** Geodesic distance by the heat method,
  fast marching, and exact polyhedral geodesics (MMP). Also:
  - the vector heat method (parallel transport, the log map) and the
    signed heat method;
  - direction fields, stripe patterns and geodesic tracing;
  - boundary first flattening and uniformization;
  - marching triangles, mesh graph algorithms, surface centers, the
    polygon mesh heat solver, and a ray tracer.
- **Mesh-changing algorithms.** Linear, Catmull-Clark and Loop
  subdivision, remeshing, quadric error simplification, cutting along
  edges, intrinsic mollification.
- **Intrinsic triangulations.** Signpost and integer coordinates
  (normal coordinates) triangulations, the common subdivision and
  transfer of functions between the two meshes, flip geodesics, the
  geodesic centroidal Voronoi tessellation, and convex embedding.
- **Point clouds.** `PointCloud` and `PointPositionGeometry`
  (neighbors, normals, tangent frames, the tufted Laplacian), local
  triangulations, `PointCloudHeatSolver` (distance, transport, the log
  map, signed distance), point cloud files, and sampling (uniform,
  Poisson disk).
- **Utilities.** `Vector2`, `Vector3`, `Quaternion`, elementary geometry,
  triangle-triangle intersection, polygon triangulation by ear clipping,
  `DisjointSets`, a k-d tree for nearest neighbors, and
  `RandomGenerator`, which reproduces geometry-central's seeded runs.

```mojo
from mogeometry import (
    HeatMethodDistanceSolver,
    Quantity,
    VectorHeatMethodSolver,
    read_manifold_surface_mesh,
)


def main() raises:
    var geom = read_manifold_surface_mesh("tests/meshes/spot.ply")
    ref mesh = geom.mesh()
    print(mesh.n_vertices(), "vertices, genus", mesh.genus())

    # quantities are computed on request and cached, as in geometry-central
    geom.require[Quantity.COTAN_LAPLACIAN]()
    print(geom.cotan_laplacian().nnz(), "Laplacian entries")

    # geodesic distance from a vertex, by the heat method
    var source = mesh.vertex(0)
    var dist = HeatMethodDistanceSolver(geom).compute_distance(geom, source)
    var far = source
    for v in mesh.vertices():
        if dist[v] > dist[far]:
            far = v
    print("farthest vertex", far.index(), "at", dist[far])

    # the log map around it, by the vector heat method
    var solver = VectorHeatMethodSolver(geom)
    var log_map = solver.compute_log_map(geom, far)
    print("vertex 0 in the log map:", log_map[source])
```

Everything that raises, raises a `GeometryError`: a `message`, which printing
it shows, and a `kind` (`connectivity`, `unsupported`, `index`, `mismatch`,
`file`, `format`, ...; see `GeometryErrorKind`) to handle some failures and
not others. A function with plain `raises` can call mogeometry as it is.

```mojo
from mogeometry import GeometryError, ManifoldSurfaceMesh

def is_manifold(faces: List[List[Int]]) raises GeometryError -> Bool:
    try:
        _ = ManifoldSurfaceMesh(faces)
        return True
    except e:
        if e.kind == .connectivity:
            return False
        raise e^
```

### Differences from geometry-central

- **Real operators.** geometry-central builds its connection Laplacians
  as complex matrices. Here they are real matrices of twice the size,
  in geometry-central's own `complex_to_real` layout, so molina's real
  solvers apply.
- **Not ported:**
  - `numerical/`, geometry-central's Eigen and SuiteSparse wrappers:
    molina takes their place.
  - Geometries and algorithms on the general `SurfaceMesh`: they take a
    `ManifoldSurfaceMesh`, as in geometry-central.
  - `UnitVector3`: geometry-central doesn't build it.
- **Faults fixed.** Where geometry-central has a bug, the port fixes it
  rather than copying it. A module's doc string lists how it differs from
  geometry-central, and AGENTS.md (Testing) says how each fix is tested.

## Testing

The tests compare mogeometry with geometry-central itself. For each area
a C++ driver in `tests/data/<area>/` runs geometry-central on the test
meshes and writes the expected results (see `tests/data/README.md`).
Connectivity must match exactly. Numbers must match within a tolerance in
roundoffs set by each problem's conditioning, since Mojo fuses
multiply-adds where the reference build doesn't. Where geometry-central is
wrong, the driver records a corrected copy of its code. Other tests check
the mathematics directly, for example that the heat method's distance on
a refined flat grid approaches the Euclidean one.

## Performance

`pixi run bench-gc` times both libraries on the same inputs, stage by
stage. geometry-central is built with `-O3 -march=native` and either
Eigen's solvers or SuiteSparse. The latest run (2026-12-16, an 8-core
i7-10875H) used a 1M-face torus and a 200,000-point cloud.

- **Faster, on one thread:**
  - the heat method's factorization: molina's supernodal Cholesky, 3.2x
    Eigen's and 1.6x CHOLMOD's;
  - building meshes from faces: 5.8x;
  - the point cloud's neighbors, normals and transport: 1.9 to 5.4x;
  - its tufted triangulation and Laplacian: 1.4 to 1.9x.
- **Slower, on one thread:** the 1M-face torus's cotan weights (0.82x)
  and lumped mass matrix (0.55x: 14.6 ms against 8.0), and fast marching
  at 100K faces (0.95x).
- **On all 16 threads:** the heat factorization is 14x Eigen's (7x
  CHOLMOD's), and the point cloud stages are 2.7 to 34x
  geometry-central's, which is serial.

`docs/plan.md` (Performance experiments) has every result and the
reasons behind them.

## Getting started

mogeometry needs Mojo 1.3 or 1.4, and runs on Linux (x86-64 and ARM) and on
macOS (Apple silicon). To use it in a [pixi](https://pixi.sh) project, add
[Mojo Forge](https://prefix.dev/channels/mojo-forge) to the channels in
`pixi.toml`, and then mogeometry:

```toml
channels = ["https://conda.modular.com/max", "conda-forge", "https://forge.mojolang.org"]
```

```sh
pixi add mogeometry
```

`from mogeometry import HeatMethodDistanceSolver` then works without any
`-I`. The package holds mogeometry's sources, and brings
[molina](https://github.com/bpr/molina), its linear algebra.

To work on mogeometry itself, in a checkout, with pixi 0.84 or newer (`pixi
self-update`):

```sh
pixi install                # Mojo 1.3.0 and molina
pixi run test               # every tests/test_*.mojo
pixi run test-release       # the same with bounds checks compiled out
pixi run package            # build/mogeometry.mojoc
pixi run doc-check          # doc strings against docs/docstring-baseline.txt
pixi run format
```

Run one test file with `pixi run mojo run -I . tests/test_distance.mojo`.
`docs/publishing.md` has how a version is released.

## License

MIT (`LICENSE`). geometry-central is MIT too; its notice is in `NOTICE`.
The test meshes are CC0 (`tests/meshes/README.md`).
