# AGENTS.md

Project context for AI coding assistants working on mogeometry. Tool-specific
workflow instructions live in each tool's own file, e.g.
CLAUDE.md.

## What this is

mogeometry is a pure Mojo port of geometry-central
(https://github.com/nmwsharp/geometry-central, MIT), the C++ geometry
processing library used in Keenan Crane's discrete differential geometry
course: halfedge surface meshes, their intrinsic and embedded geometry,
and algorithms on them (heat method distance, vector heat method,
direction fields, intrinsic triangulations, parameterization, remeshing,
point clouds). The port starts from geometry-central commit `019669d`
(2026-06-13; full hash in `NOTICE`).

It runs on Mojo 1.3 and builds on molina (https://github.com/bpr/molina,
a sibling checkout at `../molina`) for sparse linear algebra. molina was
split out of MojoDEC (`../MojoDEC`), a discrete exterior calculus
library by the same author. Much of the course's material is DEC, so
mogeometry and MojoDEC overlap (the cotan Laplacian, dual areas,
`d0`/`d1` and the Hodge stars); mogeometry works on halfedge meshes,
MojoDEC on simplicial complexes of any dimension. mogeometry does not
depend on MojoDEC; MojoDEC may come to depend on mogeometry.

Status: the start of layer 1 is ported (`Vector2`, `Vector3`,
`Quaternion`, elementary geometry with `tri_tri_intersection`,
polygon triangulation by ear clipping (`triangulate_polygon`, not in
geometry-central), the
scalar helpers of `utilities.h`,
`DisjointSets`, `RandomGenerator`, `NearestNeighborFinder`), and the
start of layer 2: `ManifoldSurfaceMesh` built from face lists (or a twin
list), its
element handles, navigation and iterators, `MeshData` containers (with
elementwise arithmetic), the
mutations and `compress()`, and mesh files (OBJ, PLY, STL, OFF in; OBJ
out) through `SimplePolygonMesh` and `meshio`, with an optional
reordering for memory locality (`ElementOrder`), and the general
`SurfaceMesh` (non-manifold edges and vertices, any orientation) with
its repairs into a `ManifoldSurfaceMesh` (`read_surface_mesh`, or
`repair=True` on the manifold readers), and meshes with their data in
PLY files (`RichSurfaceMeshData`, over `PlyData`); and the start of layer 3:
the cached geometry (`VertexPositionGeometry`, `EdgeLengthGeometry`)
with every quantity and every operator (molina `CSRMatrix`es): the
cotan Laplacian, the mass matrices, the DEC operators, the connection
Laplacians, the Crouzeix-Raviart operators, and the polygon operators;
and `MutationManager`; and the start of layer 4 (algorithms on fixed
meshes): `SurfacePoint`, intrinsic mollification, `flip_to_delaunay`,
the heat method distance, the vector heat method, direction fields,
and the signed heat method (with `BarycentricVector`), geodesic
tracing (`trace_geodesic`), the fast marching method
(`fmm_distance`), exact geodesics (`GeodesicAlgorithmExact`, MMP;
`vertex_geodesic_distance_within_radius`, by unfolding), and boundary
first flattening (`BFF`, `parameterize_bff`), and uniformization
(`uniformize_disk`, `parameterize_disk`), marching triangles
(`marching_triangles`), and the mesh graph algorithms (shortest edge
paths, Dijkstra balls, spanning trees), and surface centers
(`find_center`), and the polygon mesh heat solver
(`PolygonMeshHeatSolver`), and stripe patterns
(`compute_stripe_pattern`, `extract_polylines_from_stripe_pattern`),
and the ray tracer (`MeshRayTracer`, which also orients a
`SimplePolygonMesh`'s faces outward); and the start of layer 5
(mesh-changing algorithms): subdivision (`linear_subdivide`,
`catmull_clark_subdivide`, `loop_subdivide`), remeshing (`remesh`),
quadric error simplification (`quadric_error_simplify`), and surgery
(`cut_along_edges`); and the start of layer 6 (intrinsic
triangulations): the signpost and integer coordinates triangulations
(`SignpostIntrinsicTriangulation`,
`IntegerCoordinatesIntrinsicTriangulation`, both an
`IntrinsicTriangulation`), normal coordinates, the common
subdivision (`CommonSubdivision`), the transfer of functions between
the two meshes (`AttributeTransfer`), flip geodesics
(`FlipEdgeNetwork`), the geodesic centroidal Voronoi tessellation
(`compute_geodesic_centroidal_voronoi_tessellation`), and convex
embedding (`embed_convex`, `ConvexEmbedder`); and layer 7 (point
clouds): `PointCloud`, `PointPositionGeometry` (neighbors, normals,
tangent frames and transport, the tufted Laplacian, connection
Laplacian, gradient), local triangulations, `PointCloudHeatSolver`,
point cloud files, uniform sampling, and with them the tufted Laplacian
of triangle soups (`build_tufted_laplacian`) and Poisson disk sampling
(`PoissonDiskSampler`). Every layer of geometry-central's algorithms is
ported.
The reference-data pipeline tests all of it against geometry-central.
`docs/plan.md` gives the order and what is left out.

## Commands

All tooling runs through pixi (linux-64, linux-aarch64, and osx-arm64):

```sh
pixi install                 # Mojo 1.3.0 (MojoDEC's version) + MAX, Python, molina
pixi run test                # every tests/test_*.mojo
pixi run test-release        # tests with -D ASSERT=none
pixi run package             # build/mogeometry.mojoc
pixi run format              # mojo format mogeometry tests benchmarks
pixi run doc-check           # doc string warnings vs docs/docstring-baseline.txt
pixi run -e ref ref-data     # rebuild tests/data/*/reference.txt from geometry-central
                             # (or name areas: ref-data distance)
pixi run ref-mojodec         # rebuild tests/data/mojodec/ from ../MojoDEC
pixi run bench-handles       # the element-handle experiment (release build)
pixi run bench-order [files] # element order: file order vs reorderings
pixi run -e gcbench bench-gc-build  # compile geometry-central's timing side
pixi run bench-gc [args]     # mogeometry vs geometry-central, stage by stage
```

The `gcbench` environment is `ref` plus SuiteSparse: `bench-gc-build`
compiles geometry-central with its release flags twice, with Eigen's
solvers and with CHOLMOD/UMFPACK; `bench-gc` runs those and the Mojo
side on the same inputs (`benchmarks/bench_vs_geometry_central.mojo`
lists the stages and arguments) and prints medians, on one thread
unless `BENCH_THREADS=1`.

The `ref` environment has a C++ compiler and Eigen 3.3.9 (the version
geometry-central's CMake downloads), and no Mojo. It compiles each
`tests/data/<area>/reference.cpp` against geometry-central at
`$GEOMETRY_CENTRAL_PATH` (default `../../c++/geometry-central`, checked
out at the commit in `NOTICE`); see `tests/data/README.md`.

Run a single test file from the repo root:

```sh
pixi run mojo run -I . tests/test_build.mojo
```

Property tests (`tests/test_properties*.mojo`, none yet) need proptest at
`../proptest`; set `PROPTEST_PATH` to use another checkout.

## Project layout

Packages follow geometry-central's directories, so a C++ file maps to one
Mojo module of the same name (`src/surface/heat_method_distance.cpp` ->
`mogeometry/surface/heat_method_distance.mojo`):

- `mogeometry/utilities`: vectors, quaternions, operator traits
  (`arithmetic.mojo`), elementary geometry, disjoint sets, nearest
  neighbors, and what meshes and point clouds share: element handles
  (`element.mojo`), `MeshData`, and file reading (`scan.mojo`, a byte
  reader with correctly rounded number parsing; `ply.mojo`, after
  happly, geometry-central's PLY library).
- `mogeometry/surface`: meshes, mesh data, geometry, algorithms.
- `mogeometry/pointcloud`: point clouds.
- `mogeometry/__init__.mojo` re-exports the public API (add new public
  names there).
- geometry-central's `numerical/` has no counterpart: use molina.
- `tests/`: one `test_*.mojo` per area; reference data from
  geometry-central in `tests/data/<area>/` with the C++ driver that
  wrote it; meshes in `tests/meshes/`.
- `benchmarks/`: timing experiments behind design decisions (each
  file's doc string says what it measures; AGENTS.md, Architecture,
  records the results).
- `docs/`: the plan, the doc string guide, the doc-check baseline.

## Tech stack and toolchain

- **molina dependency.** molina comes from Mojo Forge
  (`https://forge.mojolang.org`): a release, with bounds in
  `pixi.toml` and the version in use in `pixi.lock`. The package installs
  molina's sources into the environment, so code compiles with `-I .`
  alone. Sparse matrices and
  solvers: `from molina import CSRMatrix, SparseCholesky`. Read
  `../molina/AGENTS.md` before using the solvers: `SparseLDLT`
  (refinement steps, supernodal layout), `SparseCholesky` (SPD, no
  refinement), `cg`/`minres` (keyword options, `nullspace=`), and
  `eigsh` are all described there. A fix molina needs goes into molina,
  with its tests; release it, then `pixi update molina`, and raise the
  lower bound if mogeometry needs the fix. To work on both at once, set the
  dependency to `{ path = "../molina" }` locally (pixi 0.84 or newer) and
  don't commit that.
- **No MojoDEC dependency.** mogeometry imports nothing from mojodec, so
  that MojoDEC can import mogeometry later. Code it needs from MojoDEC
  moves into molina (if it is linear algebra) or is ported here.
- **Pinned Mojo.** mogeometry targets Mojo 1.3.0, the stable release
  (2026-12-17), and is published on Mojo Forge as sources that Mojo
  1.3 and 1.4 compile (`docs/publishing.md`); it must not need a 1.4
  nightly, but it should compile on one without warnings. `pixi.toml`
  takes Mojo from the stable channel and pins `mojo` and `max-core`
  exactly, to the same releases as MojoDEC (`1.3.0` and `26.8.0`), so the
  two can be built together later. When MojoDEC moves to a new Mojo, move
  the pins with it. A release that needs a new molina follows molina's.
- `.github/workflows/test.yml` runs the tests on GitHub, on Linux x86-64,
  Linux ARM, and macOS, for each push to `master` and each pull request; the
  job `nightly` runs them every Monday with the newest Mojo nightly. It
  splits the files over four jobs for each system.
- **One source for every platform**: no system calls of one system, no CPU
  intrinsics, no branches for a platform. If one source can't do it, use MAX
  before platform-specific code.
- `-D ASSERT=none` removes `debug_assert` bounds checks. `mojo run`/`build`
  accept it (the `*-release` tasks pass it via `MOJO_FLAGS`); `mojo
  precompile` does not, so it applies only to code compiled from source.
- Modular's official agent skills
  ([modular/skills](https://github.com/modular/skills)) are cloned at
  `~/src/mojo/repos/skills` and linked into `~/.claude/skills/`;
  elsewhere, install them with `npx skills add modular/skills`.
  `mojo-syntax` corrects outdated Mojo: read it before writing Mojo here.
  This repository's own skills, `.claude/skills/mojo-code-style` and
  `.claude/skills/mojo-docstring-style`, apply Modular's stdlib code and
  docstring style guides with this project's exceptions; other agents can
  read their `SKILL.md` files directly.

### Known toolchain bugs

These are from MojoDEC's and molina's experience with the same
toolchain; their AGENTS.md files have the details and more.

- Write floats as text with `write_float`
  (`mogeometry.utilities.scan`, from MojoDEC), not `String(x)`: Mojo
  prints some doubles with a digit too few, so they don't read back.
  Parse integer text with `atol`, not `atof`. Parse decimals with
  `ByteReader.float_()`: Clinger's fast path, then `atof`, which is
  correctly rounded (it matched C++'s `>> double` on every test file).
- `assert_almost_equal` has a default `rtol=1e-5` on top of `atol`, so
  every call passes `rtol` explicitly (normally `rtol=0`);
  `tests/run_all.sh` fails on a call without one.
- Write `sqrt(x)` (`std.math`), never `x ** 0.5`: Mojo's `**` with a
  fractional exponent is off by up to ~5e-12 relative. For other powers
  use `libm_pow` (`mogeometry.utilities.utilities`), the C library's.
- Mojo's `std.math.exp` on `Float64` is off by up to ~35,000 ulps
  (~8e-12 relative; measured against libm on 200,000 points in
  [-10, 10]); use `libm_exp`. `log`, `sin`, `cos`, `atan2`, `acos`, and
  `hypot` are within an ulp of libm.
- Mojo's float operations allow contraction, so LLVM may fuse `a * b + c`
  into one rounding, or not, depending on the code around it. Where two
  code paths must agree bit for bit, write explicit `x.fma(y, acc)`.
  It is why the port does not match geometry-central bit for bit: even
  `Vector3.norm2()` differs in the last bit (the reference is built with
  `-ffp-contract=off`). Tests compare in roundoffs instead (Testing).
  Contraction is not just a last-bit matter where a difference cancels:
  `a * a - b * b` with `a == b` fuses to `fma(a, a, -b*b)`, the rounding
  error of `b*b`, not 0, and a `sqrt` of it is `1e-9`. Avoid such
  formulas (`compute_halfedge_vectors_in_face` uses the law of cosines,
  not geometry-central's `sqrt(l^2 - h^2)`).
- Mojo does not merge overloads of a name imported from two modules
  (`from .a import f` and `from .b import f` is an "ambiguous import"
  error), so a function geometry-central overloads across headers (a
  free `dot` for `Vector2` and for `Vector3`) becomes a method.
- Mojo's `>>` by 64 or more is undefined (it gave garbage): bound shift
  loops.
- molina's `RealArray` `+`, `-`, and scaling allocate their result: in
  hot loops, write the loop over `unsafe_get`/`unsafe_set`.
- Mojo 1.3.0rc4 miscompiled two `__init__`s that grow a `List` field of
  `out self` (`self.xs.append(...)` in a loop, before every field is
  set): molina's `SparseLU` freed the last factor's lists a second time,
  and MojoDEC's `_WhitneyElement` wrote past a buffer. Not reduced to a
  minimal repro. Build such lists in locals and move them in at the end
  (`self.xs = xs^`); `mojo build --sanitize address` finds the symptom.
- Since Mojo 1.3, `find()` and `rfind()` on strings return
  `Optional[Int]`. `s.find(x) == -1` and `s.find(x) != -1` still compile
  but are always `False` and `True`; test the `Optional` instead (`if
  case .some(i) = s.find(x):`), or `.or_else(-1)` to keep a sentinel.

## Architecture

`docs/plan.md` lists the layers in porting order and the design
questions to settle before the mesh (element handles, containers that
follow mesh mutation, cached geometry quantities, implicit twins).
Record each decision here, with its reason, when it is made.

- **`Vector3` is a `SIMD[DType.float64, 4]`; `Vector2` is two fields.**
  `Vector3` stores `(x, y, z, w)` in one SIMD value, so `+`, `-`,
  scaling, and `cross` are a few vector instructions; `v.x` and
  `v.x = ...` go through `__getattr__(self, name: StringLiteral)` and
  `__setattr__(mut self, name: StringLiteral, value)` (the
  runtime-name forms; Mojo does not route assignment to the
  `[name: StringLiteral]` parameter forms), which inline to one lane
  extract and one blend, so no call site changed. `dot`, `norm2`, and
  `sum` multiply as a vector but add `x + y + z` in order, keeping
  geometry-central's order of operations (`reduce_add` drifted 35
  roundoffs on the utilities reference). `benchmarks/bench_vector3_layout.mojo`
  (`pixi run bench-vector3`) measured the shipping `compute_*` kernels
  with each layout on a 1M-face torus (i7-10875H; 2026-12-01; median of
  three runs, whose spread was up to 2x): in grid order SIMD was 2 to
  21% faster on all six (face normals, areas, cotan weights, the cotan
  Laplacian of the positions, edge lengths); shuffled, -11% to +11%
  (the gather-and-scatter Laplacian 11% slower, from 32-byte vectors).
  A structure of arrays was slower than both everywhere. Accuracy was
  the same or slightly better. The cost is memory: 32 bytes per vector
  instead of 24. `Vector2` keeps its two fields, which is
  geometry-central's layout (a `SIMD[DType.float64, 2]` has not been
  measured).
- **Element handles are bare typed indices; the mesh navigates.**
  `Vertex`, `Halfedge`, `Corner`, `Edge`, `Face`, `BoundaryLoop` are
  one-`Int` structs, aliases of `ElementHandle[kind]`
  (`mogeometry/utilities/element.mojo`; distinct types, so a vertex
  cannot be passed as a face), and
  navigation goes through the mesh: `mesh.next(h)`, `mesh.twin(h)`,
  `mesh.vertex(h)`, `for h in mesh.outgoing_halfedges(v)`.
  geometry-central's handles carry a mesh pointer (`h.twin().vertex()`);
  `benchmarks/bench_handles.mojo` (`pixi run bench-handles`) measured both
  styles in Mojo, with safe `Pointer`s, on a torus of 1M faces
  (i7-10875H; 2026-11-18):
  - Bare indices ran as fast as raw array code in every kernel (one-ring
    sums, face areas, cotan weights, navigation only). Pointer handles
    were 7 to 10% slower on the one-ring position sum (in grid order,
    repeatably) and equal elsewhere. With shuffled element order, all
    variants were memory-bound and within run-to-run noise (+-25%).
  - Iterators (`for h in mesh.outgoing(v)`) cost nothing over a manual
    `do ... while` loop, in either style.
  - A pointer handle is 16 bytes, an index 8: stored handles (paths,
    surface points, lists of elements) would double.
  - A pointer handle's type carries the mesh's origin
    (`Halfedge[o: ImmOrigin]`), so every struct and function that holds
    or passes handles would take that parameter, and a struct that owns
    a mesh could not hold handles into it (it would refer to itself).
  - Mojo does not stop mutation while pointer handles are alive (its
    exclusivity checks are per call, not across statements), so they
    would not make mutation safer; it does reject using one after the
    mesh is moved.
  The cost is wordier navigation (`mesh.vertex(mesh.twin(h))`), eased
  by iterators and by the mesh's compound queries (geometry-central's
  handle methods `h.tip_vertex()`, `v.degree()`, `v.is_boundary()`
  become `mesh.tip_vertex(h)`, `mesh.degree(v)`, `mesh.is_boundary(v)`).
  An index alone cannot tell
  which mesh it came from; the next two items are how that is checked.
- **Compile-time branding was tried and rejected.** A handle can carry
  its mesh's origin as a zero-size parameter (`Halfedge[o: ImmOrigin]`,
  still 8 bytes; mesh methods `def next[o: ImmOrigin](ref [o] self, h:
  Halfedge[o])`), and then a handle from one mesh passed to another is
  a compile error. But Mojo treats the brand as a reference into the
  mesh, so a mutating method cannot take a handle: `mesh.flip(e)` fails
  with "aliasing values passed mutably to 'self' and immutably to 'e'".
  The brand also spreads the origin parameter, as pointer handles do.
  (Checked on 1.3.0.dev2026110305.)
- **Debug builds tag handles with their mesh.** Each mesh gets a tag
  when it is built: a 24-bit id, a hash of its input (so copies keep it,
  as they have the same elements), and a 7-bit generation that
  `compress()` will bump. In debug builds, the handles a mesh returns
  carry the tag above the low 32 bits of their `Int` that hold the index
  (44 bits if `MESH_INDEX` becomes `Int64`), and every mesh method
  asserts that a handle's tag is its mesh's or 0, and that its index is
  in range; `MeshData[e]` checks the tag too. `h.index()` masks the tag
  off. A handle made from a plain integer (`Vertex(5)`) has tag 0 and is
  not checked. The checks are `debug_assert[assert_mode="safe"]`, so
  they stop the program (tests use `mesh.owns(h)`, the same check as a
  `Bool`). With `-D ASSERT=none` the tag is compiled out: handles are
  plain indices, at no cost. Handles compare and hash by index, so a
  tagged and an untagged handle to the same element are equal.
- **Functions that take sources or containers check them once, in every
  build.** A solver, tracer, or search raises for a source that is out of
  range or deleted (`_check_element()`, `_check_point()`): a deleted
  element's dense index is -1, which its loops would use unchecked. The
  `compute_*` functions that raise, and so all that read through raw
  pointers, raise for a container with another number of values than the
  mesh has slots (`MeshData._check_size()`). `MeshData[e]` and the mesh's
  per-element methods stay unchecked with `-D ASSERT=none`.
- **Mesh data containers sync explicitly.** Mutations (flip, split,
  collapse) never renumber: new elements go at the end, deleted ones
  are marked. Only `compress()` renumbers, and the mesh logs each
  renumbering with the generation it starts. Containers hold no
  reference to the mesh (geometry-central's `MeshData` holds a pointer
  and registers callbacks); they record the generation they match, and
  `data.sync(mesh)` grows them and applies the pending renumberings. In
  debug builds `data[v]` checks `v`'s tag against the container's, so
  a container not synced after a `compress()` stops the program instead
  of returning wrong values. This keeps containers free of an
  origin parameter, lets a struct own a mesh together with its data,
  and costs nothing per access in release builds; the price is a
  `sync` call after a phase of mutation. The log is bounded: a mesh
  keeps its last `DEFAULT_RENUMBERING_HISTORY` (4) renumberings
  (`set_renumbering_history` changes it), each about 4 bytes per
  element (24 MB for a 1M-face mesh, a third of its connectivity), so
  a loop that compresses often doesn't grow without limit; a container
  more compressions behind than that raises in `sync`. A `compress()`
  always bumps the generation, even when nothing was deleted, since
  trimming the face capacity moves the boundary loops' face indices.
- **Container arithmetic is gated by per-operator traits.**
  `MeshData`'s operators (`a + b`, `2.0 * a`, `mask &= b`) exist for every
  value type and check in their body, `comptime assert
  conforms_to(Self.ValueType, Addable)`, so a type without the operator
  is a compile error naming the trait. The traits are declared in
  `mogeometry/utilities/arithmetic.mojo` (the standard library has none)
  and the numbers and `Bool` get them by `__extension SIMD(...)` and
  `__extension Bool(...)`. Two Mojo behaviors shaped this (checked on
  1.3.0.dev2026110305): a `where conforms_to(...)` clause on a method
  does not see an extension's conformance for a concrete type
  (`MeshData[Vertex, Float64]` fails it), while a `comptime assert` in
  the body does, and refines the type so `+` resolves; and a method's
  `self` cannot be rebound to a narrower type. The vector scalings
  (`Scalable`: times or divided by a `Float64`) do use `where`, which
  keeps them away from number containers, whose `* value` overload
  would otherwise be ambiguous with them.
- **Two mesh types; the algorithms take the manifold one.** The mesh
  the geometries and algorithms use is geometry-central's
  `ManifoldSurfaceMesh`: implicit twins (`twin(h) = h ^ 1`,
  `edge(h) = h / 2`), no sibling arrays, no runtime twin flag (its
  general `SurfaceMesh` branches on `use_implicit_twin_flag` in every
  `twin`). Most of the course's algorithms need no more. The general
  `SurfaceMesh` is a second type, not a base class, with the same
  navigation method names over sibling cycles and per-vertex
  incoming/outgoing lists, its own iterators
  (`SurfaceNavigationIterator`), and no deletions (so it is always
  compressed); `MeshData` works on both through the `ElementMesh`
  trait. Its use is reading and repairing defective files
  (`separate_nonmanifold_edges`, `greedily_orient_faces`,
  `separate_nonmanifold_vertices`, `to_manifold_mesh`; and, not in
  geometry-central, `separate_unoriented_edges`, which cuts the edges
  where no orientation agrees, so a repair always yields an oriented
  mesh, and, in `SurfaceMeshWithPositions.repair()`, orientation by
  majority per sheet first and faces paired by angle around a
  non-manifold edge, so the result does not depend on face order and a
  repaired mesh written as a face list reads back the same: with it the Stanford VRIP scans and gmsh meshes that failed to
  load do, in 0.1 to 0.24 s for 90,000 to 290,000 faces, 4 to 6 times
  reading the file). Making the
  geometries generic over both would touch every struct holding a
  mesh (about 440 references) for meshes no algorithm here needs
  (the tufted cover does without it; see below).
- **Connectivity is stored as `Int32`; handles stay `Int`.** The
  storage type is one module-level constant (`comptime MESH_INDEX =
  DType.int32`), private behind the mesh methods, which widen every
  read to `Int`; switching all meshes to 64-bit is a one-line change.
  `benchmarks/bench_handles.mojo` also runs the raw and index kernels on a
  copy of the mesh whose arrays hold `Int32`. Three runs on the
  1M-face torus (i7-10875H; 2026-11-18), grid order: one-ring sums 20
  to 25% faster, navigation only 25 to 40%, face areas 5 to 20%, cotan
  weights 5 to 8%; on a 20,000-face torus, which fits in cache, 10 to
  15% on the one-ring kernels. Shuffled, `Int32` was usually about 10%
  faster but within run-to-run noise (+-25%). The connectivity arrays
  drop from 144 to 72 MB per 1M faces; the limit is 2^31 halfedges
  (about 700M faces). A per-mesh width parameter
  (`SurfaceMesh[I: DType = DType.int32]`) was considered: functions
  taking a bare `SurfaceMesh` are generic over it for free, but every
  struct that holds a mesh, and every return type, would have to bind
  or carry the width, and the unused width would need its own tests.
  Since the width is private, adding the parameter later touches only
  those structs. The benchmark's `mesh` variant runs the same kernels on
  the real `ManifoldSurfaceMesh` (positions in a `VertexData`): within 2%
  of the raw `Int32` arrays on every kernel, once the element ranges
  (`mesh.faces()`, ...) skip their deleted-element check on a compressed
  mesh (it cost 12% on face areas).
- **Element order is the input's unless a reordering is asked for.**
  A mesh built from faces keeps their vertex and face indices (edges
  and halfedges follow the faces), so it has its file's memory order,
  as geometry-central's does. `SimplePolygonMesh.reorder(order)` and
  the readers' `order=` argument renumber vertices along a Morton curve
  (`ElementOrder.SPATIAL`) or by reverse Cuthill-McKee
  (`ElementOrder.RCM`), then faces by their lowest vertex; the default
  is `ElementOrder.INPUT`, since indices are visible and results
  compared with geometry-central's need its order.
  `benchmarks/bench_element_order.mojo` (`pixi run bench-order
  [files]`) measured 16 real meshes (i7-10875H; 2026-12-06;
  `docs/plan.md`, Performance experiments, has the numbers): most files
  are within 1.1 to 1.3 of the best order, but some are not (Armadillo
  ran the geometry kernels 3 times slower, the gmsh meshes 2.1 to 4.6,
  the bunny 2, reduced scans read with `repair=True` up to 1.5), and a
  shuffled mesh of 1M faces or more runs 9 to 11 times slower.
  Reordering costs 0.15 to 0.25 of reading and building (0.7 on a 7.2M
  face mesh) and often repays itself in the build, which is
  memory-bound too. Morton and Hilbert curves were indistinguishable;
  RCM and Morton within 15% of each other on real meshes, RCM ahead on
  a grid and needing no positions, Morton half the cost.
  Point clouds likewise keep the order given; `reorder_points`,
  `read_point_cloud(..., order=)`, and `SampledCloud.reorder` sort them
  along the Morton curve (`RCM` raises: a cloud has no edges). A random
  cloud has no locality, and sorted, 200,000 points ran every stage
  through the heat method in half the time (3.0 s to 1.5, for a 12 ms
  sort; 2026-12-16). Neighbors and normals are the same renumbered, but
  the tufted cover glues its triangles in point order, so it and the
  Laplacian and distances change (0.2 to 0.6% of the largest distance),
  which is another reason it is not the default.
- **A geometry owns its mesh and caches quantities on demand.**
  `VertexPositionGeometry` and `EdgeLengthGeometry` hold their
  `ManifoldSurfaceMesh` by value (`geom.mesh()`, `geom.mesh_mut()`) and
  their input (`vertex_positions_mut()`, `edge_lengths_mut()`);
  `geom.require[Quantity.FACE_AREAS]()` computes a quantity and what it
  depends on, `geom.face_areas()[f]` reads it, `unrequire`/`purge()`
  free it, with geometry-central's require counts. The mesh readers and
  factories return a `VertexPositionGeometry`. Reasons:
  - Owning the mesh keeps origin parameters out (as for handles), lets a
    struct own a geometry and handles into its mesh, and lets the
    geometry notice changes: it records the mesh's
    `modification_tick()` and an input-changed flag, so `require`
    refreshes by itself (sync the input, drop everything computed,
    recompute what is required). Reading a quantity that is not computed
    stops the program in every build (the accessor would read an empty
    `Optional`); reading a stale one does in debug builds (compiled out
    with `-D ASSERT=none`, like handle tags). A geometry beside its mesh
    could not catch a stale read after a flip. The cost: two
    geometries on one mesh need two copies of it (72 MB per 1M faces),
    or one hands the mesh to the other (`into_mesh()`).
  - A `require` whose computation raises keeps no count. An intrinsic
    triangulation holds one requirement of each quantity its mutations
    maintain (`_held()`), and `unrequire` raises rather than undo it, so
    `purge()` cannot drop them.
  - One generic `require[q]` instead of 112 named methods; requiring a
    quantity a geometry lacks (face normals of an `EdgeLengthGeometry`)
    is a compile error (`comptime assert` on `Quantity.level(q)`).
  - The dependency graph is data: each realization's `_dependencies(q)`
    bit mask (the interface modules' `*_dependencies` functions), which
    `_ensure[q]` walks at compile time. The realizations differ (an
    embedded geometry computes areas, angles, and cotan weights from
    positions, as geometry-central's overrides do).
  - Every quantity is also a public function of its dependencies
    (`compute_face_areas(mesh, edge_lengths)`), usable without a cache.
  - The per-element kernels (face areas, dual areas, cotan weights,
    halfedge vectors in faces) run on molina's `parallel_ranges`, each
    element computed from its own neighborhood, with the serial loops'
    bits: dual areas add a vertex's faces in increasing order, as
    geometry-central's face loop does (on the cloud's 2.4M-face cover,
    4 to 6 times faster; `docs/plan.md`, Performance experiments).
  - The interfaces are traits (`BaseGeometry` > `IntrinsicGeometry` >
    `ExtrinsicGeometry` > `EmbeddedGeometry`) whose default methods hold
    the accessors and the cache logic; a realization implements
    `mesh`, `_cache`, `_sync_input`, `_compute[q]`, `_input`, `_level`,
    and `_dependencies`. Generic algorithms take `[G: IntrinsicGeometry]`.
  Two Mojo constraints shaped the accessors (checked on
  1.3.0.dev2026110305): a trait method returning `ref[self]` must be
  implemented with exactly that origin, and Mojo will not widen a
  field's origin to `self`'s, so accessors return the field through
  `unsafe_widen[o]` (`Pointer(to=x).unsafe_origin_cast[o]()[]`, sound
  since the field is part of `self`; `unsafe_`, as nothing checks that);
  and read-only accessors are
  `def face_areas[o: ImmOrigin](ref[o] self) -> ref[o] ...`, since a
  trait method taking plain `self` cannot return `self`'s origin.
- **Complex operators are real matrices of twice the size.** The
  connection Laplacians and the direction fields' and vector heat
  method's systems, complex in geometry-central, are real
  `CSRMatrix`es in the layout of its `complex_to_real`: `a + ib` at
  `(i, j)` is the block `[[a, -b], [b, a]]` at rows `2i, 2i + 1`,
  columns `2j, 2j + 1`; a complex vector is `(re0, im0, re1, ...)`
  (`ComplexTriplets`, `complex_to_real`, `real_to_complex`,
  `complexify` in `mogeometry/utilities/linear_algebra_utilities.mojo`).
  Hermitian becomes symmetric, so molina's `SparseCholesky`, `cg`, and
  `eigsh` apply unchanged (each eigenvalue appears twice; an eigenvector
  is determined up to a complex phase); `CholeskyOrLU` factors a system
  by Cholesky where it is definite, else by `SparseLU` (what
  geometry-central's `SquareSolver` always uses). Complex scalars in
  molina would be a large port for three algorithms. The cost is four
  stored entries per complex one. `docs/plan.md` has the reasoning.
- **A policy's methods are plain `raises`,** unlike everything else: they are
  the caller's code. An implementation with another error type does not
  override the trait's method, and Mojo says nothing, so do not type them.
  The manager reports their errors as `.external`.
- **`MutationManager` takes its policy as a type parameter and the mesh
  as an argument.** geometry-central's manager holds references to the
  mesh and geometry and a run-time list of policy objects (virtual
  classes, and `std::function` lambdas through `register*Handlers`).
  Here a policy is a struct implementing the `MutationPolicy` trait,
  whose methods do nothing unless overridden, fixed when the manager is
  made (`MutationManager(MyPolicy())`; `MutationPolicyPair` combines
  two); it keeps its own state, including what a `before_*` method
  hands to its `after_*`, and its methods receive the mesh. Each
  mutation takes the geometry, or for connectivity alone the mesh, it
  changes (`mm.split_edge(geom, e, t)`). Reasons: AGENTS.md's rule
  (traits where geometry-central has virtual interfaces); static calls,
  so no cost without a policy; no origin parameters (a manager holding
  a reference would need one, and owning the geometry would hide it
  from the algorithms, which in geometry-central take the mesh, the
  geometry, and the manager anyway). The cost: policies cannot be added
  or removed after the manager is made (a policy can carry its own
  on/off switch), and a manager does not know its mesh (its constraint
  containers, synced after each mutation, carry the mesh's tag, so in
  debug builds another mesh's handles stop the program).
- **Solvers copy what they need; their queries take the geometry.**
  An algorithm with state (geometry-central's `HeatMethodDistanceSolver`,
  `VectorHeatMethodSolver`, and `SignedHeatSolver`) keeps
  its factorizations and copies of the per-element values each solve
  reads (the heat method: each face's three tail indices, halfedge
  vectors, and cotan weights), not a reference to the geometry; methods
  that need more (placing a `SurfacePoint` source takes the mesh and
  edge lengths) take the geometry as an argument, which must be the one
  the solver was built from (checked by element counts only). Reasons as
  for `MutationManager`: no origin parameters, and a solver need not
  borrow the geometry for its lifetime. The copies cost about as much
  as the cached quantities they come from; the factorizations dominate
  anyway. Where every query takes the geometry anyway, the solver
  copies nothing but the mass and reads the rest at query time, and
  builds each system the first time a query needs it, as
  geometry-central does (the vector heat solver: four systems, of which
  a query uses one or two; the signed heat solver keeps the
  Crouzeix-Raviart mass and builds the rest on first use).
- **Singular Laplacian solves are grounded.** Where geometry-central
  factors a Laplacian with its constant null space still in it (the
  Poisson solves of the vector and signed heat methods, the signed heat
  method's level-set systems), relying on the last pivot coming out as
  roundoff (when it comes out exactly zero, geometry-central throws:
  four of the signed heat reference queries), the port removes the
  right-hand side's mean and holds one vertex at zero per component
  (per group of components the constraints tie together). Only a
  constant changes, which the algorithms' own normalization removes.
- **The tufted cover is a `ManifoldSurfaceMesh` with its pinched
  vertices split.** geometry-central builds the tufted cover (each
  triangle twice, front and back, glued around every edge; Sharp and
  Crane 2020) in its general `SurfaceMesh`, whose vertices may be
  non-manifold, and runs the heat method and its operators on it with
  vertices that are the input's. Here the cover is built by the
  twin-list constructor (`ManifoldSurfaceMesh(polygons, twins)`, which
  can glue two faces along several edges between the same vertices),
  each fan of a pinched vertex gets a vertex of its own, and
  `TuftedCover.vertex_parents` maps them back: matrices are folded onto
  the input's vertices (`P^T A P`), and `HeatMethodDistanceSolver` built
  on a cover reads and writes per-face values at the parents. Flips and
  cotan weights depend only on lengths and which faces meet at an edge,
  so the Delaunay cover and its matrices are geometry-central's (to
  roundoff; faces glued in its order). Reasons: a general mesh would be
  a second mesh type (~2,000 lines of C++ and every geometry generic
  over it) for this one use; the cover is the only non-manifold mesh
  the algorithms build. The cost: the cover's edges are numbered
  otherwise, so `flip_to_delaunay` can break ties within its `1e-6`
  differently.
- **`PointPositionGeometry` caches like a mesh geometry, with a fixed
  normal sign.** It owns its cloud and positions, and
  `require[PointQuantity.X]()` computes a quantity and its dependencies
  (a small runtime dependency table; ten quantities do not need the
  mesh cache's compile-time graph). After `k_neighbor_size` or the
  positions change, the next `require` recomputes what is required. Given normals or frames
  (`with_normals`, `with_frames`) are never recomputed or freed.
  Computed normals have their largest component positive (the first of
  equal ones): geometry-central's sign is whatever Eigen's SVD returns,
  which decides the tangent bases and so every coordinate and transport,
  so the reference driver canonicalizes its normals the same way and
  compares downstream quantities on a geometry with given normals.
  The neighbors, tangent coordinates, and tangent transport are
  `PointLists` (every point's list in one array, `lists[p]` a `Span`),
  not geometry-central's list per point: on 200,000 points the 200,000
  allocations were a fifth of the tangent coordinates' time.
  The loops over points (the k-d tree's build and queries, normals,
  bases, tangent coordinates and transport, local triangulations, the
  connection Laplacian's rows, the gradient) and the tufted cover's
  build (with the flat mesh constructor and `flip_to_delaunay`'s first
  pass of tests) run on molina's `parallel_ranges`: each chunk writes
  its own entries, at offsets known before the loop (`PointLists`
  starts, prefix sums of per-chunk counts), so the results are the
  serial loops' bit for bit (`test_parallel_loops_match_serial`
  compares them with `MOLINA_NUM_THREADS=1`;
  `test_parallel_tree_build_matches_serial`,
  `test_twin_list_constructor_large`). A check that fails in parallel
  is rerun serially, for the serial error message. On 200,000 points
  and 16 logical cores (i7-10875H; 2026-12-15, load 2 to 3): neighbors
  472 to 82 ms, normals 130 to 15, tangent coordinates 82 to 16,
  transport 188 to 36, the tufted triangulation 3,130 to 740
  (`docs/plan.md`, Performance experiments, has the phases). The
  bodies reach lists through untracked pointers (`imm_ptr`, `mut_ptr`
  in `mogeometry/utilities/parallel_utilities.mojo`), which do not keep
  them alive: Mojo frees a list after its last direct use, so a list
  that only a later loop reads needs `_ = x^` after that loop
  (forgotten, the flat mesh constructor crashed).
- **Vector operations are methods, not free functions:** `u.dot(v)`,
  `u.cross(v)`, `v.norm()`, `v.unit()` (Mojo cannot import two free
  `dot`s; see Known toolchain bugs). Geometry code ported later follows
  the same rule: `BarycentricVector`'s `dot`, `shared_face`, and
  `shared_edge` are methods, taking the mesh (and the geometry, or the
  mesh and edge lengths, to measure).

## Porting

- geometry-central is MIT: port its code directly. Each ported file's
  header names the geometry-central file(s) it follows and the license
  (`NOTICE` has the full text and commit), as molina's ports of faer
  do. Its bundled dependencies are permissive too (happly MIT, nanoflann
  BSD, nanort MIT, Eigen MPL2); credit any that a port follows.
- Keep geometry-central's algorithms and numerics (the same formulas,
  the same order of operations where results are compared to the
  reference data), but write Mojo, not transliterated C++: snake_case
  names (`compute_distance`, `vertex_dual_areas`), structs instead of
  class hierarchies (traits where geometry-central has virtual
  interfaces), raising a `GeometryError` (`mogeometry/errors.mojo`) of the
  right kind instead of exceptions or silent garbage.
  Record each renaming that is not mechanical in the module's doc
  string.
- Parallelize only after the serial port matches the reference, and
  then with molina's `parallel_ranges` (`molina.parallel`),
  keeping results bit for bit serial (see molina's AGENTS.md, Parallel
  loops). geometry-central itself is serial.

## Coding standards

- Follow the Mojo standard library's style guide and doc string style
  guide, as `docs/writing-docs.md` restates them for this project:
  `snake_case` names and no camelCase anywhere in Mojo code, doc
  strings, comments, or messages (geometry-central's names are written
  `snake_case` too, its `get_distance` for example); `Some[Trait]`
  for a type parameter inferred once, descriptive parameter names
  otherwise; copies through the copy initializer
  (`values.copy()`); banner sections in large structs;
  benchmarks named `bench_*.mojo`. The skills in
  `.claude/skills/mojo-code-style` and
  `.claude/skills/mojo-docstring-style` hold the current guides and
  list where this project departs from them.
- Use American spelling everywhere (code, comments, doc strings, docs,
  commit messages): "-ize", not "-ise" (`normalize`, `initialize`).
- Return a small struct with named fields rather than a tuple, and an
  enum-like struct with `comptime` members rather than a Bool or String
  flag.
- Public symbols get doc strings in the stdlib's form: a verb-phrase
  summary, then `Parameters:`, `Args:`, `Returns:`, `Raises:`
  (`GeometryError: If ...`), and the other sections in the guide's order,
  `Examples:` last (see `docs/writing-docs.md`). The doc-check warning
  count must not get worse than `docs/docstring-baseline.txt`.

## Testing

- Each test file ends with
  `TestSuite.discover_tests[__functions_in_module()]().run()`, so any
  `def test_*() raises` in the file is picked up automatically.
  `TestSuite` prints each test's time in milliseconds (`PASS [ 2033.3 ]`
  is 2 seconds). The whole suite takes 5 to 10 minutes in either build,
  mostly compiling.
- Tests compare against geometry-central's own results (its GoogleTest
  cases, and reference data its C++ writes), and against MojoDEC where
  both compute the same quantity, through data exported from MojoDEC
  (as molina's tests take MojoDEC's matrices).
- Floating-point checks use `assert_almost_equal(..., atol=..., rtol=0)`
  with a tolerance from the problem's conditioning, not a loose default.
- Reference data stores each double as its bit pattern, so the expected
  values are exactly geometry-central's. The port differs from them in
  the last bits (FMA contraction), so `tests/test_utilities.mojo`
  compares in roundoffs, `eps * max(1, |value|)`, and prints the worst
  difference per family. The drivers keep random inputs well-conditioned
  (no nearly parallel lines, no flat tetrahedra) so the tolerance can be
  tight (16 roundoffs); degenerate input gets hand-written tests.
  `tri_tri_intersection` is compared on random pairs and on pairs in
  eighths (exact plane distances: coplanar, shared vertices and edges,
  vertices on a plane), its flags exactly; where geometry-central leaves
  an output unset, the driver records that and the port's must be false
  or zero. Its fixes have exact-answer tests: answers scaling exactly by
  powers of two (geometry-central's change for all 300 pairs at 2^-14),
  and a slightly tilted large triangle through a small one.
- Mesh reference data (`tests/data/surface/`) is integers, compared
  exactly: the port numbers halfedges, edges, and boundary loops as
  geometry-central does, so its connectivity arrays and element queries
  must match index for index. The driver writes each mesh's face list
  too, so the Mojo test needs no mesh file reader. Test meshes are
  generated (grids, tori, annuli, fans) or geometry-central's CC0
  assets (`tests/meshes/`: `bob_small.ply`, `spot.ply`); its other
  assets carry no license, so they are not copied.
- Geometry reference data (`tests/data/geometry/`) is every quantity
  and operator (sparsity pattern compared exactly, values in roundoffs)
  of both geometries on a few meshes (one after splits, flips, and
  collapses, replayed by the test), compared in roundoffs: most within
  16; the halfedge vectors in faces and the transport across halfedges
  further (geometry-central places each face's third vertex at
  `sqrt(l^2 - h^2)`, which loses half its digits near a right angle; the
  port uses the law of cosines), and the principal curvatures
  (`sqrt(H^2 - K)`), because Mojo fuses multiply-adds there
  (`_tolerance` in `tests/test_geometry.mojo` gives the bounds and the
  observed worst cases). The polygon operators differ more (up to
  ~70,000 roundoffs): they rest on a least-squares solve per face whose
  error is its conditioning in either code, so the tests also check
  them against exact answers (a triangle's weights are 1/3, linear
  precision on a planar mesh). Complex operators are stored as complex
  entries (`c` records) and expanded to the real form by the test.
- MojoDEC reference data (`tests/data/mojodec/`) is MojoDEC's
  circumcentric DEC operators on the geometry meshes, written by
  `tests/data/mojodec/export.mojo`, a driver that imports mojodec (the
  library never does) and runs in MojoDEC's environment (`pixi run
  ref-mojodec`). The test matches edges and faces by their vertices:
  `d0` and `d1` agree exactly up to the edge orientations, `star1` and
  the Laplacian `d0^T star1 d0` within 4 roundoffs of the cotan
  formulas, `star2` within 13; the vertex stars differ (barycentric
  against circumcentric duals) but sum to the same area.
- Mutation reference data (`tests/data/mutation/`) is scripts of
  mutations with geometry-central's result for each and its raw arrays
  (dead elements included) and container contents after them; the test
  replays each script and compares exactly. Where geometry-central is
  wrong (see `manifold_surface_mesh`'s doc string), the driver records
  a recount or skips the script, and Mojo-only tests cover the port.
- `MutationManager` reference data (`tests/data/manager/`) is scripts
  of manager operations with constraints and a policy recording every
  callback; the test replays them and compares the results, the
  callbacks, the raw arrays, and the constraints exactly (parameters
  and positions in roundoffs). geometry-central has no tests of its
  own for the manager.
- Distance reference data (`tests/data/distance/`) is the heat method
  distance (sources at vertices, along edges, in faces; three time
  steps; the robust Laplacian), and the mollified lengths and the
  Delaunay flips (flip count, faces, lengths) on four meshes. The flips
  must match exactly; lengths within 16 roundoffs; distances within
  1024, since two factorizations solve the systems and the gradient is
  taken in the face frames (observed 378 on spot, robust).
  Exact-answer tests cover the rest: convergence to Euclidean distance
  on flat grids, sources given as equivalent surface points
  giving identical distances.
- Vector heat reference data (`tests/data/vector_heat/`) is scalar
  extension, vector transport, and the log map by each strategy on five
  meshes (one Delaunay, so both factorizations of the vector heat
  operator are compared). Tolerances by family, in roundoffs of the
  query's largest value (`tests/test_vector_heat.mojo` gives the
  observed worst cases): 64 for scalars, 256 for vectors, 1024 for
  `VECTOR_HEAT` log maps (a Poisson solve more); the affine log maps
  divide by a homogeneous coordinate, the heat that reached the vertex,
  so their bound (256) is multiplied by how far that heat falls below
  its peak (up to 442,000). Exact-answer tests use a flat torus built
  from edge lengths (no boundary, no holonomy): transport is parallel
  to roundoff, and the affine log maps match the grid offset.
- Direction field reference data (`tests/data/direction_fields/`) is
  every field (smoothest, boundary aligned, curvature aligned; at
  vertices and in faces; 1, 2, and 4 directions) on the vector heat
  meshes, with each field's nonzero indices (compared exactly). The
  smoothest fields are eigenvectors, compared up to a global rotation,
  and the driver iterates them to convergence (geometry-central's 50
  steps are not; `tests/data/README.md`). Each vector is a solution
  entry normalized to unit length, so where the field is small (near
  its singularities) its error is magnified: tolerances are 8192
  roundoffs for boundary-aligned fields, 65536 for smoothest, 262144 for
  curvature-aligned (observed 4762, 46859, 84733, all in faces, whose
  frames differ from geometry-central's: see the geometry bullet). Exact-answer tests: on a flat torus the smoothest
  fields are parallel (in faces to roundoff; at vertices to 1e-10, since
  the Galerkin mass mixes neighboring tangent bases); indices sum to
  `n_sym` times the Euler characteristic on closed meshes.
- Signed heat reference data (`tests/data/signed_heat/`) is 22 queries
  per mesh on one solver (the vector heat meshes): signed curves along
  edges and through faces, unsigned curves, points, each level-set
  constraint, soft constraints, preserved normals, a curve with a gap,
  two time steps, and two inputs geometry-central rejects. Within 1024
  roundoffs of the query's largest value (observed 336). Four queries
  failed in geometry-central (its singular level-set systems; the port
  grounds them), and the test requires finite values there. Exact
  answers: the signed distance to a line across a flat square (to
  1e-12), convergence to the Euclidean distance from a point, the
  level-set constraints, a component without sources. `BarycentricVector`
  is tested against the 3D vectors on an embedded mesh (geometry-central
  has no tests of it).
- Trace reference data (`tests/data/trace_geodesic/`) is 180 to 190
  traces per mesh: from vertices, edge points, and face points in eight
  directions at three lengths (half an edge to 15 edges), the
  barycentric form, the iteration limit, barrier edges, and traces along
  each edge of a vertex trimmed at the tip. The end point's element, the
  path's elements, and `hit_boundary` must match exactly; coordinates,
  lengths, and directions in roundoffs by trace length
  (`tests/test_trace_geodesic.mojo` gives the bounds and observed worst
  cases; up to 6e-11 after 15 edges). Two kinds are compared otherwise:
  a trace out of the mesh from a boundary edge (geometry-central reports
  an uninitialized length; the port 0), and a trace exactly along an
  edge, whose end face at the tip vertex is decided by rounding. Exact
  answers: straight traces in a plane (to 1e-14), a flat torus period,
  the boundary, barriers, the iteration limit, the angle scaling at a
  corner, traces aimed at points of an edge ending on it to rounding
  (geometry-central's step 1e-9 past it when rounding puts the end
  outside: 6.4e-10 off in the test).
- Fast marching reference data (`tests/data/fast_marching/`) is 19 to
  21 queries per mesh: unsigned distance from vertices, edge points,
  and face points, with initial distances; signed distance to closed
  curves along edges and through faces, both ways round, two rings, and
  the boundary loop; both overloads. Unsigned results follow
  geometry-central's algorithm (the front is libstdc++'s heap, so it
  pops in the same order) and agree within 128 roundoffs of the query's
  largest value (observed 26). Signed distance does not: geometry-central's
  is wrong in 20 of the 36 signed queries (vertices on the wrong side),
  so the port replaces its sign rule, front order, negative-side update,
  and cross-sign updates (`fast_marching_method`'s doc string). The test
  checks every vertex's side in every signed query, and compares values
  with geometry-central's on the positive side where its signs are all
  right. Exact answers: on flat grids the distance along grid lines, the
  convergence to Euclidean distance from above, initial distances as a
  shift, edge and face sources, a square both ways round (exact inside);
  loops through faces around regions on a grid, bob, and spot (every
  vertex on its side; reversed, exactly negated); a loop around a torus's
  tube; a flat torus from edge lengths.
- Exact geodesics reference data (`tests/data/exact_geodesics/`) is,
  per mesh, `GeodesicAlgorithmExact` from a vertex, an edge point, a face
  point, four sources at once, and a boundary vertex: the distance and
  closest source at vertices, edge points, and face points, traced
  paths, log maps, and gradients; and a stop point. Distances within 64
  roundoffs of the query's largest (observed 3.4); path points within
  4096 (observed 843: each crossing is a line meeting an edge); log maps
  and gradients within 64 times their conditioning (their direction is
  a path's last or first segment's; observed 28). The port fixes
  geometry-central where it is wrong (`exact_geodesics`' doc string):
  its paths to an edge source sometimes end with the source twice, a
  rounding error apart, and its log map there points along the edge
  (the driver flags those, and the test checks only their length); its
  maximum distance never stops the propagation. One path differs, a tie
  on the symmetric torus (both paths checked equally long). Every path
  the port traces is checked: consecutive points in one face, its length
  the distance. Exact answers: Euclidean distance, straight paths, log
  maps, and gradients on a flat grid; paths around a reflex boundary
  corner; through a flat saddle; a cube's corners; a flat torus from
  edge lengths; several sources; stopping at a distance or a point.
- Within-radius reference data (`tests/data/exact_polyhedral_geodesics/`)
  is `vertex_geodesic_distance_within_radius` from two or three centers
  at four radii (0.7 to 5 mean edge lengths) on the exact geodesics
  meshes, and on the wavy grid scaled by 1e-3 and 1e6. The same vertices
  must come back (but for any within 64 roundoffs of the radius), their
  distances within 64 roundoffs of the radius (observed 4.4) of
  geometry-central's and of MMP's (observed 5.2). The port's line-side
  tolerance is scale invariant (geometry-central's is not: the module's
  doc string); a test checks that scaling bob by 1e-6 or 1e6 scales the
  distances. Exact answers: a flat grid at three scales, a cube's
  corners, a flat torus from edge lengths, around an L's reflex corner.
- BFF reference data (`tests/data/bff/`) is, on three disks (the wavy
  grid, a jittered spherical cap, a saddle), every flattening (zero
  scale factors, given ones, a circle's and a rectangle's exterior
  angles) and both maps. geometry-central's BFF is wrong twice (the
  module's doc string): its Dirichlet-to-Neumann map takes `u` with the
  wrong sign, and its blocks are shifted by 1e-12. So the driver runs
  most queries on a subclass that rebuilds the blocks unshifted and
  passes `-u`, and the port agrees with that within 256 roundoffs of the
  query's largest value (observed 29); geometry-central as is, within
  262144 for `u = 0` (observed 50,000, the shift), and more than 0.01
  away for other scale factors. Exact answers: a flat disk flattens to
  itself (to 1e-13; from edge lengths alone too), a rectangle's straight
  sides and right angles, a regular polygon from equal exterior angles,
  the two maps inverse to each other and Gauss-Bonnet, a constant scale
  factor scaling the flattening, orientation kept, a single triangle;
  input that is not a connected triangulated disk raises.
- Uniformization reference data (`tests/data/uniformize/`) is, on the
  BFF disks, `uniformize_disk` without flips (the lengths), and whether
  it runs with flips and `parameterize_disk` does: geometry-central's
  throw "boundary" on every disk (its flips throw at a boundary edge),
  and without flips its spherical cap's lengths become NaN (the port
  raises, naming the triangle). Lengths within 1024 roundoffs of the
  largest (observed 6.3). Where geometry-central threw, and in the
  exact-answer tests: interior angle sums `2 pi` (to 1e-12), boundary
  lengths kept exactly, the layout realizing every face's lengths (to
  1e-12 of the largest) with its orientation, a flat Delaunay lattice
  laid out as itself, the unflipped result conformal (one scale factor
  per vertex, zero on the boundary), and an `EdgeLengthGeometry` giving
  the same.
- Marching triangles reference data (`tests/data/marching_triangles/`)
  is `marching_triangles` on the five exact geodesics meshes for a
  smooth function and the same quantized to quarters (so that vertices
  and whole edges lie on the iso value), three iso values each, with the
  functions' values; and two squares with their diagonal on the iso
  value. Where no segment runs along an edge, the curves must be
  geometry-central's point for point and bit for bit (every smooth
  query). Otherwise geometry-central is wrong along such edges (the
  module's doc string: repeated, back and forth, reversed), and the test
  compares the segments once those mistakes are undone. Plus
  geometry-central's three GoogleTest cases, and exact answers: the
  iso-edge cases, a circle on a grid (closed, counterclockwise around
  the smaller values, on the iso value), negating the function reverses
  the curves, values that are not finite.
- Mesh graph reference data (`tests/data/mesh_graph_algorithms/`) is
  `shortest_edge_path` from a deep vertex to every few vertices and
  `vertex_dijkstra_distance_within_radius` at four radii on the five
  exact geodesics meshes, and an unreachable path and a path to itself
  on two triangles apart. Paths must be geometry-central's halfedge for
  halfedge (or, in a tie the lengths' last bits break otherwise, as
  long; none so far); distances within 16 roundoffs (observed 0). Its
  spanning trees are declared but not defined, so the port's are checked
  against exact answers: the minimal tree's weight equals Prim's, the
  pruned tree joins the required vertices with only them as leaves.
  Plus edge distances on a grid (`min(i, j) sqrt 2 + |i - j|`), two
  components, and the edge lengths released after each call.
- Surface centers reference data (`tests/data/surface_centers/`) is
  `find_center` on the five exact geodesics meshes: the mean (p = 2)
  and median (p = 1) of a cluster, a smooth bump of weights, and two
  clusters apart, by vector heat log maps, and a cluster's mean by
  affine log maps. geometry-central starts from a random vertex, so the
  driver reseeds its generator and records five runs per query; they
  land up to 2 apart on a torus 2.8 across. The port starts
  deterministically (the module's doc string), so the test compares
  quality: the port's sum, measured with the port's log maps, must not
  exceed the best of the five runs' by more than the stopping rule
  allows (the total weight times the mean edge length, or its square
  for p = 2; observed 0.75 of that, and better than all five runs in 16
  of 35 queries). Exact answers on a flat grid: points symmetric about a
  vertex, a weighted mean of two vertices, a geometric median against
  Weiszfeld's iteration in the plane (all within half an edge);
  repeated vertices as weights, determinism, and errors.
- Polygon heat reference data (`tests/data/polygon_mesh_heat_solver/`)
  is every query of `PolygonMeshHeatSolver` (distance, scalar
  extension, transport, signed distance by each constraint, open and
  closed curves) on a wavy quad grid, a mix of hexagons, quads, and
  triangles, a quad torus, and bob_small. geometry-central's connection
  Laplacian drops the quads' and hexagons' diagonal couplings, and its
  `NONE` and `MULTIPLE` solves are singular (`MULTIPLE` throws on every
  mesh), so the driver runs its solver on a geometry whose connection
  Laplacian couples every pair, and its signed distance with grounded
  solves; its own signed distance is recorded too, and matches where it
  did not throw. Tolerances in roundoffs of the query's largest value
  (the polygon operators already differ by thousands): 65536 for
  scalars (observed 12,172) and signed distance (8,912), 262144 for
  transport (55,920), compared in 3D since the codes' tangent bases
  differ on polygons. Exact answers: transport parallel on a flat mixed
  mesh, and converging to the exact transport from a sphere's pole
  (worst 1.27, 0.60, 0.15 degrees at 8, 12, 24 rings; geometry-central's
  is off by 150 degrees on average); signed distance to a line on a flat
  mixed mesh exact by every constraint; level sets of `MULTIPLE`;
  distance near Euclidean; repeated sources; two components.
- Stripe pattern reference data (`tests/data/stripe_patterns/`) is
  `compute_stripe_pattern` of the smoothest line field (stripes six and
  three edges apart, and varying) and of the curvature-aligned one on
  the wavy grid, a jittered torus, bob_small, and spot, with
  geometry-central's polylines of each pattern. The driver's pattern is
  geometry-central's code with the port's two changes (its 20 steps of
  inverse iteration run to convergence; the shift a multiple of the
  mass), since geometry-central's is far from converged. The eigenvector
  is determined up to its sign or a phase, so the values are compared
  face by face (relative to the first corner, and the first corners'
  offsets equal in size): within 1e-9 radians (observed 5.5e-11, spot);
  faces where the field is singular are left out of the first check, as
  a phase changes their values. The indices must match exactly (but in
  those faces, where geometry-central's stripe index is arbitrary and the
  port's 0). The polylines are the port's extraction of the reference
  values: without joining singular faces, geometry-central's exactly
  (points within 64 roundoffs, observed 1); with it, where
  geometry-central's joining works (9 of 14 queries), geometry-central's
  followed by the port's joins across the field's singularities. Exact
  answers: plane waves on a flat cylinder (the field along the axis and
  a helix: values exact to 1e-12), its ring-shaped stripes as polylines,
  scale invariance, two components, polylines on spot.
- Ray tracer reference data (`tests/data/mesh_ray_tracer/`) is 500 rays
  per mesh (a triangle, the wavy grid, a jittered torus, bob_small,
  spot): from around the mesh in random directions, aimed at faces, from
  faces along their normals, with directions of length 1/4 and 4, from
  beyond geometry-central's maximum distance, and aimed exactly at
  vertices, with geometry-central's hit for each. Hits must be in the
  same face, the distance and the hit point within 32 roundoffs of the
  ray's size (its origin's norm plus the mesh's diagonal; observed 5.2
  and 4.8). geometry-central's `t` is in multiples of the direction (the
  test scales it), and its rays end at 10 diagonals (the port's do not:
  those hits are checked by tracing again from nearer). Aimed exactly at
  a vertex, the faces there tie (another face is accepted if the point
  agrees), and at a boundary or silhouette vertex either code may miss.
  Exact answers: geometry-central's three GoogleTest cases, rays from
  inside a closed convex mesh toward every vertex and edge midpoint all
  hit (watertight), distances for any direction length, minimum and
  maximum distances, ties to the smallest face, `to_surface_point`, and
  a soup tracer equal to the geometry's. Outward orientation: a quad
  cube, spot, and a thick pipe (which geometry-central turns inside
  out) from either orientation, a sphere inside another facing into the
  cavity, a deep bowl outward, a flat square and a hemisphere kept.
- Subdivision reference data (`tests/data/subdivide/`) is linear,
  Catmull-Clark, and Loop subdivision of seven meshes (triangles, quads,
  mixed polygons; closed and open), with each result's faces, edges, and
  positions. geometry-central's Catmull-Clark rules are not Catmull and
  Clark's, its boundaries are wrong in both smoothing schemes, and its
  Loop flips bypass the manager (`subdivide`'s doc string), so the
  driver records copies of its code with those fixed. Faces and edges
  must match exactly; positions within 16 roundoffs of the mesh's size
  (observed 1.5). geometry-central's own Loop subdivision of the closed
  meshes must give the same triangles (labeled otherwise). Exact
  answers: the bicubic B-spline on a regular quad grid and the box
  spline on a regular triangle grid (to 1e-14), affine invariance, a
  disk and the annulus around it still sharing their boundary loop, a
  straight boundary kept straight, element counts and the Euler
  characteristic, linear subdivision keeping the vertices and a flat
  area, an uncompressed input, the manager's policy (a split per edge, a
  flip per triangle) and constraints.
- Remeshing reference data (`tests/data/remeshing/`) is `fix_delaunay`,
  both smoothings under each boundary condition, `adjust_edge_lengths`,
  and `remesh` (with curvature adaptation, fixed boundaries, Laplacian
  smoothing) on five meshes, open and closed. geometry-central's
  collapses ignore the boundary condition, its Delaunay test is in
  single precision, its stopping test and its curvature adaptation are
  wrong (`remeshing`'s doc string), so the driver records a corrected
  copy of its code (and checks that its own smoothing and flips equal
  the copy's bit for bit). Faces and edges must match exactly; positions
  within 64 roundoffs of the mesh's size after one step (observed 1.1),
  4096 after a whole remesh (observed 1.4). Exact answers: a fixed
  boundary kept (every boundary vertex, the corners, the area), a flat
  mesh kept flat, the Delaunay criterion after `fix_delaunay` (a regular
  right-triangle grid not flipped), scale invariance, the target length
  reached, curvature adaptation still refining in a second call, the
  manager's policy and constraints.
- Simplification reference data (`tests/data/quadric_error_simplification/`)
  is `quadric_error_simplify` at two or three tolerances on five meshes
  without symmetry (a symmetric mesh's mirror edges tie in exact
  arithmetic, so roundoff orders them). geometry-central's point solve,
  boundary, staleness test, and folds are wrong (the module's doc
  string), so the driver records a corrected copy. Faces and edges must
  match exactly; positions within 4096 roundoffs (each is a solve with
  eigenvalues down to 1e-6 of the largest; observed 412). Exact answers:
  the `Quadric` (planes, lines, points, rotated), a flat square keeping
  its corners, plane, and area, a cube simplified to its eight corners,
  an open boundary moving at most `sqrt(tol)`, no folds on spot, exact
  invariance under scaling by powers of two, the manager.
- Surgery reference data (`tests/data/surgery/`) is geometry-central's
  own `cutAlongEdges` of twelve trees inside a grid, a torus, and
  bob_small, compared exactly (faces, edges, loops, the interior
  halfedges' parents). Exact answers for the cuts it cannot make: a
  torus opened to a disk by a cut graph (the area kept through the
  parents), a forest, a notch from the boundary, a chord splitting a
  grid, boundary edges left alone. The two mesh fixes these needed are
  in `tests/test_mutation.mojo`: the collapse at an ear, and
  `separate_edge` between boundary vertices (also run where the mutation
  scripts record geometry-central throwing, on a copy).
- Signpost reference data (`tests/data/signpost_intrinsic_triangulation/`)
  is, on four meshes given by faces and edge lengths, a new
  triangulation's signposts, the intrinsic Delaunay triangulation with
  every edge traced both ways and equivalent points, a script of
  insertions, splits, and a removal, and Delaunay refinement (angle and
  size thresholds, an insertion limit, marked edges), each as the full
  state: vertex locations, edges (lengths, original flags), faces,
  signposts. geometry-central is wrong in places
  (`signpost_intrinsic_triangulation`'s doc string; its tracer too), so
  the driver records a corrected copy of its signpost code and tracer.
  Connectivity, returned elements, and parent faces must match exactly;
  points (locations, path points, equivalent points) within 16384
  roundoffs (observed 8147), lengths within 2048 of the mean length
  (576), signposts within 64 of `2 pi` (11), compared modulo the angle
  sum; the largest from refinement compounding a hundred dependent steps.
  The driver lays faces out by the law of cosines, as the port does
  (geometry-central's `sqrt(l^2 - h^2)` put bob's face of 90.1 degrees
  393 roundoffs off in angle), and inserts a circumcenter within 1e-9 of
  an edge on that edge (geometry-central makes a triangle of no area;
  both triangulations, the integer driver too), with refinement's keys
  truncated to 32 bits (at 40, two codes' areas, 1.4e-12 apart after a
  hundred insertions, ordered the halves of a split face apart). Its copy
  is `fixed_signpost.h`, shared with the flip geodesics driver. A point within 1e-9
  of an edge or vertex is compared there, since rounding picks the face
  either code reports. Exact answers: a flat mesh stays flat (every
  length the distance between its ends' positions, every trace on that
  segment, to 1e-13), vertices inserted on input edges lie on them and
  split input edges trace as chains of vertices, equivalent points
  round trip (1e-13 inside faces, 1e-7 at vertices), geometry-central's
  flip, trace, and refine tests on spot, exact invariance under scaling
  by a power of two, the boundary kept, insertion and removal, sampling
  and restricting data, errors.
- Integer coordinates reference data
  (`tests/data/integer_coordinates_intrinsic_triangulation/`) is, on the
  signpost meshes, the same kinds of queries (a new triangulation, the
  intrinsic Delaunay triangulation with input edges traced and points of
  the triangulation placed on the input, a script of insertions and
  splits that flips the halves of a split input edge away, refinement on
  the grid, torus, and cap), each state with its normal coordinates and
  roundabouts, and the common subdivision: every point (both locations),
  the points along every edge of both meshes, and the triangulated mesh
  with each face's sources. geometry-central is wrong in places (the
  module's doc string), so the driver records a corrected copy.
  Connectivity, coordinates, roundabouts, and the subdivision's
  structure must match exactly; points and lengths within 32768
  roundoffs (observed 10212 and 9376, both in the cap's refinement, where
  a difference from one inserted vertex carries on; 130 elsewhere).
  The signpost reference records its subdivision too (the driver's
  corrected copy: every parallel marker, no compress). Exact answers: a
  flat mesh's lengths, and every subdivision point placed alike on both
  meshes, to 1e-13 through insertions beside a split input edge whose
  halves were flipped away (1e-8 after refinement: a vertex is placed by
  least squares from nearby crossings), geometry-central's integer and
  subdivision tests on spot and bob (the two triangulations' traces and
  subdivisions agreeing), a boundary insertion's angle sum, handles
  valid across the subdivision, normal coordinate arithmetic (a corner
  coordinate floors halves, as geometry-central's unsigned arithmetic
  does). `tests/test_common_subdivision.mojo` checks the subdivision of
  either triangulation by exact answers: lengths from `A`'s positions,
  `A`'s lengths, and `B`'s lengths agreeing; each face of `A` exactly
  covered; interpolation matrices; face data copies; mass matrices
  summing to the area; one parallel marker per shared edge.
- Transfer function reference data is the `transfer` queries of the
  integer coordinates reference: after refinement, geometry-central's
  `AttributeTransfer` of a function of the input's positions to the
  triangulation and of another back, pointwise and by L2 projection, and
  the L2 ones with the mass matrix from the positions. Within 4096
  roundoffs of the largest value (observed 849: the L2 transfers are
  solves, by Cholesky here and LU in geometry-central). Exact answers: a
  linear function on a flat mesh transferred exactly by every method,
  with either triangulation; constants kept; geometry-central's
  FunctionTransfer (the L2 transfer closer than the pointwise one in the
  subdivision's mass norm, its system solved).
- Flip geodesics reference data (`tests/data/flip_geodesics/`) is, on the
  signpost meshes and spot (by faces and edge lengths),
  `FlipEdgeNetwork` shortening Dijkstra paths, piecewise paths (open,
  with marked interior points, closed, loops around the torus's tube and
  hole), a network of three paths from a center, the iteration and length
  limits, `makeDelaunay` and `delaunayRefine` (and shortening again),
  Bezier curves, and a rewind, each with its input paths, length,
  smallest angles, flip and iteration counts, paths (ends, lengths), and
  traced polylines. geometry-central is wrong in places (the module's doc
  string), so the driver records a corrected copy on the signpost
  driver's corrected triangulation. Input paths, counts, and path
  connectivity must match exactly; angles within 1024 roundoffs of `2 pi`
  (observed 234), lengths within 4096 of the mean length (440), polyline
  points within 2^22 (1045645: a trace across 40 of spot's faces is an
  initial-value problem). Exact answers: straight segments on a flat
  grid, a network meeting at a center, Bezier curves in the plane equal to
  de Casteljau's (to 1e-12), a bend blocked on its smaller side
  straightened on its larger, a closed loop, shortening after
  `make_delaunay()` reaching the geodesic, refinement keeping the path's
  curve and length, rewinding to the input, and geometry-central's
  GoogleTest cases (on bob and spot; its fox and cat head carry no
  license).
- Centroidal Voronoi reference data
  (`tests/data/geodesic_centroidal_voronoi_tessellation/`) is, on the
  wavy grid, a jittered torus, a cap, and bob_small (by faces and edge
  lengths), the tessellation from four to six given sites: on the
  intrinsic Delaunay triangulation (eight iterations, with each cell's
  share at every vertex), on the input (five), and with half steps and
  two sub-iterations. geometry-central divides each step by the cell's
  weight twice (its result depends on the mesh's size), so the driver
  records a corrected copy, on the signpost driver's corrected
  triangulation. Sites within 65536 roundoffs (observed 6515), shares
  within 4096 (485). Exact answers: scale invariance (exact for powers of
  two; geometry-central's sites land elsewhere at scales 0.1 and 10), a
  single site staying at a symmetric square's center and moving toward
  it from off center, shares summing to 1, deterministic default sites
  (farthest point sampling), a square lattice on a flat torus nearly
  fixed (within 0.02 of a spacing of 1.5: the vector heat log map is not
  odd under the mesh's half turns, in geometry-central's code too).
- Convex embedding reference data (`tests/data/embed_convex/`) is, for an
  ellipsoidal icosphere, a flatter and finer one (far from Delaunay), a
  box, and a lopsided octahedron (by faces and edge lengths), the
  embedding at the default tolerance, at 1e-6 (the flat ellipsoid fails
  to converge in both codes), and scaled by 1e-3: success, the embedded
  mesh's faces (exact), the radii and positions. geometry-central's
  margins are absolute (it fails on the small meshes) and its Delaunay
  flips bypass its triangulation, so the driver records a corrected copy.
  Radii and positions within 2^23 roundoffs of the mean edge length
  (observed 3.3e6 on the flat ellipsoid, whose Newton steps are
  ill-conditioned solves; under 15000 elsewhere). Exact answers: a
  stretched icosahedron's metric comes back congruent (every vertex
  distance within 1e-6 of its size) at scales 1e-3, 1, and 1e3; texture
  coordinates giving the same lengths and polyhedron; flipped edges not
  reported as input edges; boundaries, tori, and negative curvature
  refused with a message.
- Point cloud reference data (`tests/data/point_cloud/`) is, on four
  clouds (geometry-central's own test cloud, 256 points in a cube; 300
  on a torus, on a sphere, and on a wavy patch with ten points repeated
  1e-9 away), the neighbors (compared exactly), the normals (up to sign,
  within 256 roundoffs; observed 34), and, on a geometry given those
  normals signed by the port's rule, the tangent bases, coordinates, and
  transport (64; observed 6.5), the local triangulations with and
  without the degeneracy heuristic (exactly), the Laplacian, connection
  Laplacian, and gradient (same entries; values within 1024 roundoffs of
  the largest, observed 93), and every `PointCloudHeatSolver` query (1024
  of the query's largest; observed 46). The near-duplicates' rows
  differ by up to 1e-3 of themselves (needle triangles in the cover,
  cotan weights near 1e5, Delaunay ties), so their queries are allowed
  1e8 roundoffs (observed 2.3e7, 5e-9 relative). Exact repeats are left
  to a Mojo test: they tie in distance from every other point, and
  nanoflann orders ties by its traversal. Signed distance is compared
  with a corrected copy (the port's three fixes). Also: the tufted
  Laplacian of non-manifold soups and bob_small (observed 2.6); a seeded
  copy of `uniformlySamplePointsOnSurface` (0.5); a corrected, seeded
  copy of `PoissonDiskSampler` (same samples in the same order, within
  54 roundoffs of the mesh's size; with 3D and geodesic avoidance, and
  geometry-central's test square at two scales). `RandomGenerator` is
  compared with `std::mt19937` and libstdc++'s distributions exactly
  (`tests/data/utilities/`). Exact answers: a plane's normals, gradient
  of linear functions, parallel transport, log map directions, and
  distance converging to Euclidean; radial normals on a sphere; a closed
  mesh's tufted Laplacian equal to its intrinsic Delaunay Laplacian;
  soups' Laplacians (symmetric, rows summing to zero, Delaunay, mass the
  soup's area); Poisson samples at least `min_dist` apart and maximal;
  exact repeats; files round tripping, and the files geometry-central's
  stream writers wrote read exactly from the file and from its bytes
  (the port's PLY its bytes but for happly's comment line); k-d tree
  queries against brute force, ties included; geometry-central's
  GoogleTest cases.
- General mesh reference data (`tests/data/general_surface_mesh/`) is
  scripts on geometry-central's `SurfaceMesh` (books of three and four
  faces at an edge, bow ties, two cubes sharing an edge or a vertex,
  scrambled grids and tori, a Mobius band, a twisted strip, a fin and a
  repeated face, mixed polygons, bob_small scrambled with repeated
  faces): flips (between faces that agree and that do not), inversions,
  duplicated faces, `separate_to_new_edge`, then the three repairs and
  `to_manifold_mesh`, with every array, element query, and navigation
  order after each step, compared exactly. The driver pairs non-manifold
  edges by the port's rule (geometry-central's pairing turns the twisted
  strip into a Mobius band: recorded and checked); its wrong component
  count and interior halfedge count are not recorded. Exact answers: the
  repairs of a book and a bow tie, components of a lone triangle, a
  duplicated face's corner count, a manifold mesh round-tripping to
  `ManifoldSurfaceMesh(faces)` index for index, flips equal to the
  manifold mesh's, a scrambled torus reoriented, the Mobius band
  rejected and then cut open into a disk, a repeated face cut apart
  from its copy, positions and texture coordinates carried through a repair,
  `MeshData` synced onto new vertices, and an OBJ with every defect read
  with `repair=True`. The pairing by angle (`repair()`; geometry-central
  has none): touching cubes and prisms pulled apart, touching cavities
  joined, crossing planes into two L-shaped sheets, the same gluing from
  shuffled faces with a minority inverted, and a repaired mesh written
  with `RepeatedEdges.KEEP` reading back glued the same
  (`tests/test_meshio.mojo`; before, 16 to 21% of shuffled inputs did
  not).
- Mesh file reference data (`tests/data/meshio/`) is hashes of what
  geometry-central read (faces, coordinate bit patterns, texture
  coordinates), so the port must read the same doubles. The test files
  the driver writes are committed with it; geometry-central's own test
  meshes are read from its checkout (`$GEOMETRY_CENTRAL_PATH`) and
  skipped with a note when it is not there.
- Rich mesh data reference data (`tests/data/rich_surface_mesh_data/`)
  is PLY files geometry-central's `RichSurfaceMeshData` wrote (committed
  in `files/`, every encoding): a grid, a grid after collapses, a torus
  after splits, a disk after insertions, and a general mesh (three faces
  on an edge), each with its connectivity, positions, edge lengths,
  colors, and data of eight types on every element kind; and what its
  getters read back, in each type (happly's promotions and refusals).
  The port must read the same values and meshes, and write the same
  bytes (but happly's comment line; ASCII floats compared as values,
  the port writing fewer digits). geometry-central reads its own file
  of the grown disk back invalid (the module's doc string): the port
  refuses that file, and writes and reads its own. Exact answers:
  `has_element` against the iterators, geometries round tripping,
  happly's type rules, lists over 255 entries, comments, malformed and
  corrupt files, data from another mesh.
- Polygon triangulation (`triangulate_polygon`, in
  `tests/test_utilities.mojo`) has no reference (geometry-central fans),
  so its tests are exact answers: strictly convex polygons get the fan
  from their first corner; L shapes from every corner, combs, keyholes,
  collinear corners, and random star-shaped polygons are covered once
  (every triangle turning the polygon's way, the areas summing to its
  area, each side once and each diagonal both ways), in each coordinate
  plane and tilted; scaling by powers of two changes nothing; collinear
  and non-finite corners get the fan; self-crossing polygons still get
  `n - 2` triangles bounded by their sides. `SimplePolygonMesh`: an
  L-shaped prism inside out is oriented and triangulated into a closed
  surface of its area and volume (`tests/test_meshio.mojo`).
- Element order (`tests/test_element_order.mojo`) has no reference
  (geometry-central keeps the input order), so its tests are exact
  answers: each order is a permutation that keeps the mesh (faces,
  positions, texture coordinates, angle sums vertex by vertex within
  1e-14, spot read in each order with the same area) with faces sorted
  by their lowest vertex; a shuffled grid made local again; the Z-order
  curve's visits on a 4 x 4 grid; reverse Cuthill-McKee's bandwidth on a
  grid within its level structure (the column height plus one);
  components, unused vertices, positions all equal or not finite, and
  an index out of range (raises, the mesh unchanged).
