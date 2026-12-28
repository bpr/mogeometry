# Plan

The port follows geometry-central's layers, bottom up, and each layer is
tested before the next one starts. Line counts are geometry-central's
(`src/` plus its headers' inline code), to size the work; the whole
library is about 40,000 lines of C++.

## Order

1. **Utilities** (`utilities/`): `Vector2` (also complex arithmetic,
   as geometry-central uses it for tangent vectors), `Vector3`,
   `Quaternion`, `elementary_geometry` (triangle and segment helpers),
   `DisjointSets`, k-nearest neighbors (geometry-central wraps nanoflann;
   a kd-tree in Mojo).
   *Done:* `Vector2`, `Vector3`, `elementary_geometry`, and
   `utilities.h`'s `PI`, `clamp`,
   `regularize_angle`, `DisjointSets`; with layer 7, the random-number
   helpers (`RandomGenerator`) and k-nearest neighbors
   (`NearestNeighborFinder`, a k-d tree written here: MojoDEC's `KDTree`
   keeps each point as a `List` and breaks ties by traversal; its speed
   against nanoflann's is not measured). `Quaternion` (2026-12-09;
   geometry-central has no users or tests of it): its `slerp`, defined
   in `quaternion.cpp` but declared in no header, is a method, with the
   angle from `atan2` of the chords, so equal and nearly equal directions
   interpolate (geometry-central's `acos` gives `0 / 0`), and zero or
   opposite end points have a defined result. `UnitVector3` is not
   ported: `unit_vector3.cpp` includes a header geometry-central does not
   have and is not in its build, so there is nothing to port but its
   `interpolate`, which `Quaternion.slerp` and `Vector3.rotate_around`
   cover.
   `tri_tri_intersection` (2026-12-09; geometry-central has no users or
   tests of it): Moller's test with the segment of intersection, in its
   own module after the C++ file. Three faults fixed (the module's doc
   string): outputs left unset (garbage `coplanar` and ends), a
   tolerance on plane distances that is absolute (every random pair
   scaled by 2^-14 taken for coplanar), and coplanarity tested on one
   triangle only (uncomputed interval ends read when the other lies on
   its plane).
2. **Surface mesh** (`surface/surface_mesh`, `manifold_surface_mesh`,
   `halfedge_element_types`, `surface_mesh_factories`, `meshio`):
   the halfedge arrays, element handles and their navigation,
   iteration (`vertices()`, `outgoing_halfedges()`, ...), the data
   containers (`MeshData<E, T>`: `VertexData`, `FaceData`, ...),
   construction from a polygon soup, `SimplePolygonMesh`, OBJ/PLY/OFF/STL
   input and output, then the mutations (`flip`, `split_edge`,
   `collapse_edge`, `insert_vertex`, ...) and `MutationManager`.
   *Done:* `ManifoldSurfaceMesh` from face lists (exactly
   geometry-central's element numbering), the handles with debug mesh
   tags, navigation, element ranges and navigation iterators, the
   whole-mesh queries (counts, Euler characteristic, genus, components,
   index maps, `validate_connectivity`), `MeshData` and its `sync`, the
   mutations (all of `ManifoldSurfaceMesh`'s, plus `flip`) and
   `compress()` with its renumbering log, and mesh files:
   `SimplePolygonMesh` (OBJ, PLY, STL, OFF in, OBJ out, and its
   clean-ups except the outward orientation, which needs the ray
   tracer), `meshio`, and `surface_mesh_factories`, which return a
   `VertexPositionGeometry` (layer 3).
   The construction from a twin list (`FaceSide`) came with layer 7,
   which builds the tufted cover with it.
   The general `SurfaceMesh` came after layer 7 (2026-12-06): its
   navigation (sibling cycles, vertex in/out lists, geometry-central's
   iteration orders), mutations (`invert_orientation`, `duplicate_face`,
   `flip`, `separate_to_new_edge`), repairs
   (`separate_nonmanifold_edges`, `greedily_orient_faces`,
   `separate_nonmanifold_vertices`, and `separate_unoriented_edges`,
   which cuts what orientation cannot fix), `to_manifold_mesh`, and the general
   readers (`read_surface_mesh`, and `repair=True` on the manifold
   readers), so files with non-manifold edges and vertices or
   inconsistent orientations load. Geometries and algorithms still take
   only a `ManifoldSurfaceMesh` (AGENTS.md, Architecture).
   A repair can leave two edges between the same vertices (where
   `separate_nonmanifold_edges` glues the faces at an edge across two
   sheets), which a face list cannot tell apart. Decided (2026-12-07):
   the writers write the faces as they are by default
   (`RepeatedEdges.KEEP`, what other tools read), and
   `RepeatedEdges.SPLIT` splits all but one such edge at its midpoint, so
   the file reads back without repair as the same surface. Reading a
   `KEEP` file with `repair=True` was not reliable: on two cubes sharing an
   edge, repaired, written, and read back, 16 to 21% of shuffled and
   flipped input face orders came back glued otherwise (two cubes instead
   of one surface), since the repair paired faces by sibling order and
   orientation, not geometry. So (2026-12-07) `repair()` now orients each
   sheet by majority first and pairs the faces at a non-manifold edge by
   angle (`separate_nonmanifold_edges(positions)`: like parentheses around
   the edge, keeping glued two faces whose normals point away from each
   other), which pulls touching solids apart and joins touching cavities;
   the circle's sense is from the edge's lexicographically smaller end,
   ties broken by face index, so all 300 shuffled and flipped inputs read
   back glued the same. On the scans (2026-12-09, Performance
   experiments) it leaves a third as many repeated edges (1 in 800 to
   3,500 edges, from 1 in 200 to 800), and every repaired scan written
   with `KEEP` reads back the same (4 of 5 did not before).
   *`MeshData` arithmetic (2026-12-09):* every operator of
   geometry-central's (`+ - * / % & | ^ << >>` between containers, or a
   container and a value on either side, the compound assignments,
   unary `- + ~`), plus `//`, for value types declaring the operator's
   trait (`mogeometry/utilities/arithmetic.mojo`; the numbers and `Bool`
   through an `__extension` of `SIMD` and `Bool`, since the standard
   library names no arithmetic traits). Operands have one value type
   (no `double` with `float`), except vectors scaled by a `Float64` or a
   container of them. Tested by geometry-central's six arithmetic cases,
   per-element values, and an uncompressed mesh.
   *`RichSurfaceMeshData` (2026-12-09):* a mesh, its connectivity
   arrays, positions, edge lengths, and `MeshData` of any element kind in
   one PLY file, over a happly-like `PlyData` (`ply.mojo`: elements,
   typed and list properties with happly's type rules, comments, every
   encoding). Files are geometry-central's byte for byte (but happly's
   comment line). Its writer is wrong for a mesh whose face arrays grew
   past their fill (after `insertVertex` on a disk: boundary halfedges
   keep their loop's face index in the grown arrays, and the file reads
   back invalid); the port writes it relative to the file's arrays.
   Reading validates the arrays and raises; a list longer than 255 gets
   a `uint` count (happly throws).
3. **Geometry** (`base_geometry_interface`, `intrinsic_`,
   `extrinsic_`, `embedded_geometry_interface`,
   `edge_length_geometry`, `vertex_position_geometry`): edge lengths,
   angles, areas, cotan weights, curvatures, tangent bases and
   transport, the Laplacians and mass matrices (cotan,
   connection, Crouzeix-Raviart, polygon), and the DEC operators
   (`d0`, `d1`, `hodge0..2`).
   *Done:* the cache (`require[Quantity.X]()`, the dependency tables,
   staleness checks; AGENTS.md, Architecture), the four interfaces as
   traits, `EdgeLengthGeometry` and `VertexPositionGeometry` with their
   immediates, and every quantity except the operators: indices,
   lengths, areas, angles, Gaussian, mean, and principal curvatures,
   cotan weights, length scales, tangent vectors and transport, normals,
   centroids, tangent bases, dual mean curvature normals; the `Vector3`
   SIMD layout (Performance experiments); and on molina, the cotan
   Laplacian and the vertex (lumped, Galerkin) and face mass matrices,
   entry for entry geometry-central's (molina's `from_coo` sums
   duplicates in insertion order, as Eigen's construction from triplets does);
   the DEC operators (`d0`, `d1`, the Hodge stars and their inverses),
   also checked against MojoDEC's; the vertex and face connection
   Laplacians in real form (Complex operators, below), and the
   Crouzeix-Raviart Laplacian, mass matrix, and connection Laplacian;
   the polygon operators (Bunge et al.'s virtual refinement: Laplacian,
   mass matrices, prolongation, gradient, divergence, vertex connection
   Laplacian), their per-face least-squares systems solved with molina's
   `CompleteOrthogonalDecomposition`, the one dense solver they needed
   (added to molina for them); and `MutationManager` (layer 2's last
   piece, done here since it moves positions along with the mutations;
   AGENTS.md, Architecture, for its policies).
   Layer 3 is done.
4. **Algorithms on fixed meshes**: heat method distance, vector heat
   method, signed heat method, direction fields, fast marching, exact
   geodesics (MMP), trace geodesic and surface points, parameterization
   (BFF, `parameterize`), stripe patterns, tufted Laplacian,
   uniformization, marching triangles, mesh graph algorithms, ray
   tracing.
   *Done:* `SurfacePoint` (its conversions, interpolation, and adjacency
   queries), intrinsic mollification and `flip_to_delaunay` (layers 5
   and 6, but small, and the robust Laplacian needs them), the heat
   method distance (`HeatMethodDistanceSolver`, robust Laplacian
   included; AGENTS.md, Architecture, for how solvers hold state), and
   the vector heat method (`VectorHeatMethodSolver`: scalar extension,
   vector transport, the log map by all three strategies; the affine
   ones on molina's `SparseLU`), and direction fields (smoothest,
   boundary aligned, curvature aligned, at vertices and in faces, and
   their singularity indices; the smoothest by inverse iteration run to
   convergence), and the signed heat method (`SignedHeatSolver`, with
   `BarycentricVector`; its singular Poisson and level-set systems
   grounded), and geodesic tracing (`trace_geodesic`,
   `trim_trace_result`, the barycentric coordinate helpers), and the
   fast marching method (`fmm_distance`; signed distance with a new
   sign rule, since geometry-central's puts vertices on the wrong side
   of most curves), and exact geodesics (`GeodesicAlgorithmExact`, MMP:
   distance, closest sources, traced paths, log maps, and gradients at
   any point; geometry-central's maximum distance, which never stopped
   it, and its log map at edge sources fixed), and the geodesic distance
   within a radius by unfolding (`vertex_geodesic_distance_within_radius`;
   its line-side tolerance made scale invariant), and boundary first
   flattening (`BFF`, `parameterize_bff*`; its Dirichlet-to-Neumann
   sign and the 1e-12 shift of its blocks fixed), and uniformization
   and disk parameterization (`uniformize_disk`, `parameterize_disk`;
   geometry-central's throw on every disk, at its flips' first boundary
   edge), and marching triangles (`marching_triangles`; its segments
   along an edge on the iso value repeated, back and forth, and
   reversed in geometry-central, fixed), and the mesh graph algorithms
   (`shortest_edge_path`, `vertex_dijkstra_distance_within_radius`, and
   `minimal_spanning_tree` and `spanning_tree_between_vertices`, which
   geometry-central declares but does not define), and surface centers
   (`find_center`; deterministic starts instead of geometry-central's
   random one), and the polygon mesh heat solver
   (`PolygonMeshHeatSolver`; on the port's polygon connection Laplacian,
   and with its singular solves grounded), and stripe patterns
   (`compute_stripe_pattern`, `extract_polylines_from_stripe_pattern`;
   its inverse iteration converged, each component solved on its own,
   and its joining across singular faces made safe and extended to the
   field's singularities), and the ray tracer (`MeshRayTracer`, its own
   BVH in place of nanort, with nanort's watertight triangle test made
   independent of multiply-add fusion; `t` a distance and no maximum,
   where geometry-central's rays end at 10 diagonals; and
   `SimplePolygonMesh.consistently_orient_faces` orienting outward by
   the even-odd rule, where geometry-central's random votes reverse flat
   patches and thick pipes and raise for polygons).
   Of layer 5: subdivision (`linear_subdivide`, `catmull_clark_subdivide`,
   `loop_subdivide`; geometry-central's Catmull-Clark edge points and
   vertex rule are not Catmull and Clark's and it reads past its face
   data at a boundary, and its Loop smooths boundary vertices by the
   interior rule and flips around its `MutationManager`: all fixed),
   remeshing (`remesh`, `fix_delaunay`, the smoothing, and
   `adjust_edge_lengths`; geometry-central's collapses ignore the
   boundary condition, its Delaunay test is in single precision, its
   stopping test depends on scale, and its curvature adaptation reads a
   stale cache: all fixed), quadric error simplification
   (`quadric_error_simplify`; geometry-central's point solve jumps toward
   the axes where the quadric is singular, it has no boundary planes, its
   staleness test depends on scale, and it folds faces: all fixed), and
   surgery (`cut_along_edges`, along any set of edges: geometry-central's
   cuts one tree inside the mesh). Two mesh fixes came with them:
   `collapse_edge_triangular` at an ear removes the ear (geometry-central
   removes another vertex, so its manager moves the wrong one), and
   `separate_edge` handles an edge with both ends on the boundary.
   Layer 5 is complete (intrinsic mollification came with layer 4). The
   start of layer 6: the intrinsic triangulations, sharing a trait
   (`IntrinsicTriangulation`: flipping to Delaunay, Delaunay refinement,
   circumcenter insertion, the queries) and each an `IntrinsicGeometry`
   of its own mesh: the signpost triangulation
   (`SignpostIntrinsicTriangulation`) and the integer coordinates one
   (`IntegerCoordinatesIntrinsicTriangulation`, on `NormalCoordinates`),
   with their common subdivision (`CommonSubdivision`: its mesh,
   interpolation, lengths, mass matrices) and the transfer of functions
   at vertices between the two meshes, pointwise or by L2 projection
   (`AttributeTransfer`). geometry-central is wrong in
   places in each (the modules' doc strings), and its tracer ends traces
   aimed at an edge 1e-9 past it: all fixed. Its refinement leaves faces
   beside a vertex between fixed edges under 60 degrees unrefined,
   slivers included (1.9 degrees beside a marked diagonal's end on a flat
   grid); the port keeps that rule. The integer triangulation places an
   inserted vertex by a least-squares fit to nearby crossings, accurate
   to about 1e-9 where they cluster (geometry-central's own note).
   Flip geodesics (`FlipEdgeNetwork`, FlipOut) straighten paths, loops,
   and networks along edges into geodesics on a signpost triangulation,
   with Delaunay flips and refinement around them, Bezier curves, and
   rewinding. geometry-central never straightens a bend on its larger
   side when its smaller side is blocked, never queues a closed path's
   first bend, and leaves the path edges fixed after `makeDelaunay()`:
   fixed. A circumcenter on an edge of its face (refinement makes right
   triangles when it splits an isosceles face's base) is now inserted on
   that edge in both triangulations, not in the face as a triangle of no
   area. The geodesic centroidal Voronoi tessellation (soft cells by heat
   diffusion, sites stepped to their Karcher means by vector heat log
   maps; geometry-central divides each step by the cell's weight twice,
   so its result depends on the mesh's size: fixed) and convex embedding
   (Bobenko and Izmestiev's method on an integer coordinates
   triangulation; geometry-central's margins are absolute and its
   Delaunay flips bypass the triangulation: fixed) complete layer 6.
   The tufted Laplacian and Poisson disk sampling came with layer 7.
5. **Mesh-changing algorithms**: subdivision, remeshing, quadric error
   simplification, surgery, intrinsic mollification.
6. **Intrinsic triangulations**: simple IDT, signpost, integer
   coordinates (normal coordinates), common subdivision, flip
   geodesics, geodesic centroidal Voronoi tessellation, embed convex.
7. **Point clouds** (`pointcloud/`): neighborhoods, local
   triangulations, the point cloud heat solver, sampling.
   *Done:* `PointCloud` and `PointData` (a `Point` element kind; the
   cloud's unfinished mutation scaffolding left out), nearest neighbors
   (`NearestNeighborFinder`, a k-d tree in place of nanoflann, ties by
   index), `PointPositionGeometry` (and its given-normals and
   given-frames forms) with every quantity: neighbors, normals (signed
   by a fixed rule where geometry-central's sign is Eigen's SVD's),
   tangent bases, coordinates, and transport, the tufted triangulation,
   Laplacian, connection Laplacian, and gradient; the local Delaunay
   triangulations; `PointCloudHeatSolver` (distance, scalar extension,
   transport, the log map, signed distance: its curve normals summed at
   the nodes, its soft zero-set constraint holding every node, and its
   singular systems grounded); `read_point_cloud`/`write_point_cloud`;
   `uniformly_sample_points_on_surface`; and from `surface/`, the tufted
   Laplacian of any triangle soup (`build_tufted_laplacian`,
   `build_intrinsic_tufted_cover`) and Poisson disk sampling
   (`PoissonDiskSampler`, its neighbor check and avoidance fixed), with
   `RandomGenerator` (`std::mt19937` and libstdc++'s distributions, so
   seeded runs repeat geometry-central's). Layer 7 is done, and with it
   the port of geometry-central's algorithms.
   `point_cloud_io`'s stream forms (2026-12-09) are byte forms
   (`read_point_cloud(data, type)`, `write_point_cloud_to_bytes`), tested
   on files geometry-central's stream writers wrote; an empty type no
   longer writes PLY silently.
   *Not ported:* geometries and algorithms on the general `SurfaceMesh`
   (layer 2 has the mesh itself).

**Beyond geometry-central** (*not scheduled*). geompp
(https://github.com/amastrobera/geompp, MIT, C++20; surveyed at
`afe2a2a`, 2026-10-10) is a general 2D/3D computational geometry
library (Sunday, O'Rourke, de Berg et al.) that barely overlaps
geometry-central. What it has and mogeometry lacks: the 2D convex hull
(monotone chain); polygon triangulation (ear clipping, best-fit ears,
monotone partition, constrained Delaunay of a ring); Delaunay of a 2D
point set; the minimum-area rectangle (rotating calipers); a bounding
ball; PCA axes and an oriented box; segment intersection (Shamos-Hoey,
Bentley-Ottmann); winding numbers; polyline simplification (RDP,
Visvalingam-Whyatt); polygon booleans by map overlay; polygonization
(Hertel-Mehlhorn, merging coplanar triangles). A port would credit it
but not keep its numerics: every predicate compares against one
absolute, thread-global tolerance (`DECIMAL_PRECISION`, about 1e-9), so
results depend on scale, and its "minimum" bounding ball is Ritter's
approximation (Welzl's algorithm is exact). A reference driver can
build it with the `ref` environment's gcc 15.
*Done:* ear clipping (2026-12-11, written from Eberly's description, not
geompp's code), `triangulate_polygon`: each polygon projected onto the
coordinate plane most nearly perpendicular to its area vector (no
rounding), corners tried in the fan's order so strictly convex faces
keep geometry-central's fan, and a best-shaped corner clipped when a
polygon that is not simple runs out of ears. `SimplePolygonMesh`'s
`triangulate` and the outward votes of `consistently_orient_faces` use
it (geometry-central fans every face, covering part of a non-convex one
twice).

`numerical/` (Eigen and SuiteSparse wrappers) is not ported: its users
call molina's `CSRMatrix`, `SparseLDLT`/`SparseCholesky`, `cg`,
`minres`, and `eigsh`.

**Complex operators** (*decided*: the real form). geometry-central
builds the connection Laplacians, and solves the direction fields and
the vector heat method, with `std::complex<double>` matrices. Here they
are real `CSRMatrix`es of twice the size, in the layout of
geometry-central's own `complex_to_real`: an entry `a + ib` at `(i, j)`
is the block `[[a, -b], [b, a]]` at rows `2i, 2i + 1` and columns
`2j, 2j + 1`, and a complex vector is `(re0, im0, re1, im1, ...)`.

- A Hermitian matrix becomes a symmetric one, and a Hermitian positive
  definite one a symmetric positive definite one, so `SparseCholesky`,
  `cg`, `minres`, and `eigsh` work as they are. Each eigenvalue appears
  twice (`z` and `iz` are both eigenvectors), and `eigsh` returns some
  vector of that plane: harmless, since a complex eigenvector's phase is
  arbitrary anyway.
- The alternative, complex scalars in molina (a complex `CSRMatrix`,
  complex LDLT and Cholesky, a complex Lanczos), is a large port for
  three algorithms. The real form costs memory: four stored entries
  (and indices) per complex one instead of one. The arithmetic is the
  same (a complex multiply is four real ones), and a 2x2 block structure
  suits molina's supernodal factorization.
- `ComplexTriplets` (`mogeometry/utilities/linear_algebra_utilities`)
  collects complex triplets as geometry-central does and builds the
  real matrix; each complex triplet becomes four real ones, summed in
  insertion order, so every entry matches `complex_to_real` of
  geometry-central's matrix. `complex_to_real` and `real_to_complex`
  convert vectors (`List[Vector2]`, as geometry-central uses `Vector2`
  for complex numbers).
- The reference data stores `complex_to_real` of each complex matrix, so
  the tests compare real matrices as for the other operators.
- The signed heat method builds its own real matrices in another layout
  (all real parts, then all imaginary ones); it keeps that layout.

## Performance experiments

Comparisons to run before a choice hardens. Each records what to
measure and where; the result and the decision go in AGENTS.md
(Architecture).

- **Against geometry-central** (2026-12-11, i7-10875H, otherwise idle;
  `pixi run bench-gc tests/meshes/spot.ply`, medians of three runs, one
  thread). geometry-central built with `-O3 -march=native -DNDEBUG`,
  with Eigen's solvers and with SuiteSparse; ratios are its time over
  the port's (above 1: the port is faster).
  - Faster: building a mesh from faces (1M-face torus: 245 ms against
    1,430, 5.8x; reading spot 2.5x), the heat method's factorizations
    (molina's supernodal Cholesky: 14.2 s against 44.3 with Eigen's
    `SimplicialLDLT` and 22.1 with CHOLMOD on the 1M torus; 3.1 and 1.6x,
    3.2 and 4.1x at 100K faces), exact geodesics (1.3x), the point
    cloud's heat solver and first distance (1.4 and 1.8x), edge lengths
    and face areas (1.4 to 1.6x).
  - Even (within 10%): fast marching, the heat method's distance query,
    the cotan Laplacian's assembly, the point cloud's neighbors, tangent
    coordinates (Eigen build), and tufted triangulation (5.7 s against
    5.3).
  - Slower: point cloud normals (1,394 ms against 357: 0.26), the point
    cloud Laplacian (0.61), and on the 1M torus the lumped mass matrix
    (0.62) and cotan weights (0.79), though not at 100K faces; spot's
    heat factorization (10.6 ms against 6.9, 0.65: small systems).
  - So the serial hot spots to fix first are the normals and the
    tufted triangulation (5.7 of the cloud's 12.7 s, as in
    geometry-central), then the point cloud Laplacian.
  - *Done (2026-12-12):* the normals, 1,394 ms to 158 (2.3x
    geometry-central's 358). `best_fit_normal` allocated four lists per
    point and ran its Jacobi sweeps over all 30 rows, and its stopping
    test (`|gamma| <= 1e-17 sqrt(alpha beta)`, below roundoff) almost
    never passed, so 99% of points ran all 60 sweeps. Now Householder
    reflections reduce the rows to a 3 x 3 triangle (one SIMD row at a
    time), the sweeps run on its columns and stop at Demmel and
    Veselic's `3 eps` (three or four sweeps), and the offsets go into
    one buffer for the whole cloud. The normals are as close to
    geometry-central's as before (34 roundoffs at worst, against 36),
    and the stopping test no longer overflows at coordinates near
    `2^300` or underflows near `2^-300` (it was `sqrt(alpha beta)`).
  - *Done (2026-12-12):* the tufted triangulation, 6.3 to 6.8 s to
    4.1 (1.4 to 1.6x geometry-central's; timed with other jobs on the
    machine, so both sides were slower than above), every result bit
    for bit as before. Phases before (ms): local triangulations 1150,
    the soup's edges (a `Dict`) 610, gluing and splitting vertices
    (lists per face, `DisjointSets` and a `Dict` by root) 1870, the
    twin-list mesh constructor 1600, flips 800. Now: the cover is built
    from flat arrays (`build_intrinsic_tufted_cover_flat`; edges by two
    stable counting sorts, vertex fans by walking each orbit, the flat
    mesh constructor called directly); the local triangulations' pruning
    keeps its live neighbors in a linked list and retests only those
    whose live neighbors changed (the same drops in the same order:
    about 650 ms); the Delaunay test reads each face's lengths once
    (flips 410 to 600 ms); the mesh constructor checks each glued pair's
    ends once and reads a twin's halfedge only when it has one. What is
    left (the constructor's 1.1 s, the flips, the edges' 400 ms) is
    random access: a random cloud's point order has no locality. On an
    idle machine (2026-12-13): 3.1 s against 5.8 (1.85x).
  - *Done (2026-12-13):* the point cloud Laplacian, 1,473 ms to 620
    (1.5x geometry-central's 936; idle machine). Phases before (ms): face areas 100, edge cotan
    weights 290 (two halfedges an edge, each walking its face), the
    cover's Laplacian 870 (`from_coo` of 14.4M triplets), folding it
    onto the points 230 (`to_coo`, then `from_coo` again). Now the
    weights are summed face by face into the edges (220 ms; the same
    bits); `compute_cotan_laplacian` puts each edge's entries straight
    into its rows, the diagonal summed as it goes, and merges each row
    with a marker array (the same bits as `from_coo`, half the time); and
    `TuftedCover.laplacian()` assembles the points' matrix from the
    cover's edges with their ends replaced by their parents (about
    250 ms), without the cover's matrix, which also no longer stays in
    the cover's cache (85 MB here). Its entries are summed in edge
    order, so they differ from folding the matrix in the last bits (4.7
    roundoffs of the row's largest entry at worst; against
    geometry-central, 93 roundoffs as before). Indexing `List`s in the
    random-access loops took four times as long as raw pointers. What
    is left is random access, as in the tufted triangulation.
  - *Done (2026-12-13):* the neighbors, 1,033 ms to 481 (1.9x
    geometry-central's 909), and the tangent coordinates, 115 to 92
    (1.07x its 99). Phases before (ms): tree build 72, queries 885 (4.4
    us each), the per-point lists 40. The k-d tree now keeps its points
    in tree order (a leaf's are contiguous; the quickselect partitions
    them with the indices, so the build reads sequentially: 55 ms),
    packs its nodes into one array, prunes by nanoflann's box distance
    (shrunk by `1e-9` so roundoff never prunes a tie), and allocates
    nothing per query; `all_k_nearest_neighbors` runs the queries in
    tree order (350 ms; the same queries in input order take 550).
    The neighbors are the same, index for index (on grids, repeated
    points, lines, clusters, and coordinates near `1e-160`). Per query:
    75 nodes, 16 leaves, 95 distances, 53 insertions; the insertions
    are 40% of the time, and neither a bound from the previous query, a
    branchless position count, nor larger leaves (10 to 32) helped. The
    tangent coordinates prefetch the next point's neighbors' positions
    (~12%); visiting points in tree order was slower (the per-point
    lists are then read at random). Then both quantities moved from a
    list per point to `PointLists` (one array; `lists[p]` a `Span`),
    which saved the 200K allocations (22 ms) of the coordinates; the
    neighbors' stayed at about 450 ms, their lists having been cheap
    beside the search. With other jobs on the machine (load 3.5):
    neighbors 518 against 1,038 (2.0x), tangent coordinates 89 against
    106 (1.2x; 67 to 86 ms in the stage's own profile). What is left
    in the coordinates is the random reads of the neighbors' positions.
    The tangent transport moved to `PointLists` too, for the same
    layout, at no change in time: about 1.2 s on 200K points (200 ns
    per neighbor), nearly all of it `_transport_between`'s
    `angle_in_plane` and `rotate_around` (an `atan2`, a `sin` and a
    `cos`, and seven normalizations per neighbor). So
    `_transport_between` now rotates by Rodrigues' formula, its cos and
    sin being the normals' dot and cross product over their lengths
    (geometry-central's rotation about the cross product is kept below
    its 1e-6 threshold): 4.3x (1,220 to 285 ms); then prefetching the
    next point's neighbors' normals and bases, 1.9x more (152 ms).
    Against 60-digit arithmetic it is as accurate as the trig or more
    (random normals 12.8 roundoffs against 13.5; nearly opposite, both
    ~466,000, the cross product's rounding; the worst torus pair 52
    against 119). The connection Laplacian uses it too. Benchmark
    (load 3.7 to 8.8): 197 ms against 1,142 (5.8x), a stage added to
    `bench-gc`.
  - *Done (2026-12-15):* the loops over points in parallel (molina's
    `parallel_ranges`, 16 logical cores; AGENTS.md, Architecture, has
    the rule that keeps them bit for bit serial): neighbors 472 to 138
    ms, normals 130 to 15, tangent coordinates 82 to 16, transport 188 to
    36, the tufted triangulation 3,130 to 2,600. What was left of the
    triangulation was the cover, serial: 2,378 ms on 1.2M soup triangles
    (2.4M cover faces). Phases (ms): the soup's edges (two counting
    sorts) 356, lengths 37, gluing 116, giving each fan its vertex 326,
    the flat mesh constructor 1,055 (its input hash, byte-wise FNV-1a, 170;
    checking the gluing 259; the halfedge walk 342; the vertex orbits
    238), flips 430 (one sweep of Delaunay tests 312 of it; 207K flips of
    3.6M edges). Now every step runs in parallel with the same result:
    the soup's sides grouped by lower end (a counting sort, each chunk
    counting and placing its own), then by upper end within each lower
    end (a marker array per chunk), edges numbered by prefix sums over
    their first sides; each fan found from its vertex's own sides; the
    constructor numbers halfedges by prefix sums over the sides that
    open an edge, takes each vertex's halfedge from its last side by
    atomic max, checks in parallel (rerunning serially for the message),
    and hashes its input in fixed blocks (the mesh id changed, and no
    longer depends on anything but the input); `flip_to_delaunay` tests
    every edge in parallel first, and the serial queue retests only edges
    beside a flip (one state byte per edge: failed, touched, queued). The
    cover: 2,378 to 635 ms (2,223 on one thread), the same bits (all
    arrays hashed on 200K, 20K, and 3K points, glued both ways). What is
    left: the flat constructor about 165 ms (memory-bound random access),
    the flips' serial queue about 150 (3.9M pops, 726K retests), the
    parallel sweep 64. The k-d tree's build, 45 ms serial, now splits
    the top levels a level at a time (each level's ranges at once) until
    there are four ranges per thread, builds the subtrees below at once,
    and lays all nodes out depth first: the same tree, 13 ms (1M points:
    307 to 94). Benchmark (load 2 to 3): neighbors 82 ms, tufted
    triangulation 740.
  - *Rerun (2026-12-15, load 0.8 to 1.8; `pixi run bench-gc`, then with
    `BENCH_THREADS=1`), ratios against geometry-central with Eigen.* One
    thread: every stage at least even but the lumped mass matrix (0.69
    on the 1M torus) and fast marching at 100K faces (0.94); the cloud's
    neighbors 1.9x, normals 2.8x, transport 5.4x, tufted triangulation
    1.9x (2,981 ms against 5,713), Laplacian 1.6x, heat solver and
    distance 1.3x; the heat factorization 3.2x (1.6x CHOLMOD's). All 16
    threads: the heat factorization 13.6x (3,666 ms; 6.7x CHOLMOD's),
    neighbors 10x, normals 27x, transport 26x, tufted triangulation 6.9x
    (865 ms). The cloud's Laplacian (650 ms) and heat solver and distance
    (3.7 s) gain nothing from threads: they are now its slowest stages.
  - *Profiled (2026-12-15, the bench's 200,000-point cloud, 16 threads;
    scratch harness, not committed).* The cover has 700,000 vertices,
    2.4M faces, 3.6M edges. Its numbering has no locality: the cloud is
    in random order, so a face's edges are on average 466,000 apart
    (of 3.6M), and every per-face kernel waits on memory. Face areas
    take 100 ms, edge cotan weights 233, vertex dual areas 250 (the
    1M-face torus takes 8, 25, and 6). The Laplacian stage is edge
    cotan weights with face areas (330), gathering the ends (31 to 47),
    and assembly (160; 310 in one run, so the stage varies). The heat
    solver and distance stage, about 3.3 s:
    - the cover's quantities, about 1.1 s: the mass matrix 250, the
      cotan Laplacian 380, halfedge vectors and cotan weights 360 to
      470;
    - folding both matrices onto the points, 220;
    - AMD twice, 480 each, on matrices with the same pattern
      (`M + tL` and `L + 1e-6 I`);
    - the numeric factors, 235 and 265 (401 and 443 on one thread:
      the only parallel step);
    - the first distance, 167 (the solves 42, the rest gradient and
      divergence on 2.4M faces).
    molina's AMD is not the problem: SuiteSparse's `amd_l_order` on the
    same matrix takes 420 ms against 490, with the same fill (2.4
    against 1.8 times molina's on the 1M torus Laplacian, 132 ms against
    236 to 313). The same cloud sorted along a Morton curve
    (`_morton_order`) halves most stages: the tufted triangulation 725
    to 375 ms, edge cotan weights 331 to 80, assembly 159 to 78, the
    mass matrix 249 to 27, AMD 482 to 200 (SuiteSparse 160), the solver
    without the cover's quantities 2,286 to 1,229. The order changes
    the cover itself (632,000 vertices instead of 700,000): gluing at
    non-manifold edges follows face order, in geometry-central too. Ways
    to cut the stage, by size: one AMD for both systems (done, below);
    the folded Laplacian assembled from the cover's
    edges onto the points (`TuftedCover.laplacian()`, the `LAPLACIAN`
    quantity's, last bits differ) instead of the cover's 700,000-row
    Laplacian and `_fold` (done, below); the per-face kernels in
    parallel (face areas, halfedge cotan weights and vectors: each face
    writes its own; edge cotan weights per edge and dual areas per
    vertex, or by chunks; done, below); a spatial order for clouds, like the meshes'
    `ElementOrder.SPATIAL`, left to the caller since point indices are
    visible (done, below).
  - *Lumped mass matrix on the 1M torus (2026-12-15).* 11.5 ms against
    geometry-central's 7.9, from extra passes and allocation. Warm: the
    dual areas 5.75 ms (4.5 over the raw arrays; the `adjacent_vertices`
    iterator is the difference, and the order of the sums is the same),
    copying them to a list 0.75, `CSRMatrix.diag` 1.95 (append loops, a
    copy of the values, the constructor's validation and canonical-order
    passes; 0.6 built directly). A cold call (the bench's) also faults in
    about 20 MB of new arrays against geometry-central's 16 (its indices
    are 32-bit): 12.5 ms in the harness. Raw loops and a diagonal
    constructor in molina that takes the values and skips the checks
    would make it about 5 ms warm (done, below).
  - *Done (2026-12-15): one AMD ordering for both heat method systems.*
    `_systems` orders `M + tL` and factors `L + 1e-6 I` under the same
    permutation. AMD of the second gave the same permutation on the
    random and the Morton cloud and on the 1M torus, so the factors and
    distances are unchanged bit for bit. Harness, random cloud: the
    solver's first query 2,286 to 1,804 ms (Morton: 1,229 to 1,010).
    `bench-gc`'s binary, old and new alternating three times on a
    machine loaded to 4 to 9 by another build: the 1M torus's heat
    factor 4,398 to 4,983 ms old against 3,503 to 3,933 new; the cloud's
    stage within the load's noise (3,474 to 3,622 against 3,121 to
    3,815).
  - *Done (2026-12-15): the cover solver's Laplacian from the cover's
    edges.* `HeatMethodDistanceSolver(cover)` takes `cover.laplacian()`
    (assembled on the points from the cover's edges: the folded cotan
    Laplacian to roundoff) instead of building the cover's cotan
    Laplacian (380 ms) and folding it (200); `PointCloudHeatSolver`
    requires the cloud's `LAPLACIAN` and hands it over, so the cloud
    builds it once and the solver's matrix is `geom.laplacian()`. The
    shared AMD ordering still equals the Poisson matrix's own (random
    and Morton clouds). The reference queries that use the heat method
    moved toward geometry-central's (worst roundoffs: sphere distance
    22.7 to 9.0, torus log map 31.7 to 10.1, unconstrained signed
    distance on the sphere 21.7 to 10.8; none more than 0.7 roundoffs
    worse, the near-duplicate cloud's within 2% of before).
    `bench-gc`'s binary on the 200,000-point cloud, old and new
    alternating eight times under load 8 to 11 from another build: the
    heat solver and distance stage 3,150 to 4,173 ms (median about
    3,710) against 2,473 to 3,419 (median about 2,530).
  - *Done (2026-12-16): the per-element geometry kernels in parallel.*
    Face areas, vertex dual areas, halfedge and edge cotan weights, and
    halfedge vectors in faces (and the embedded geometry's face areas
    and cotan weights from positions) run on `parallel_ranges`, each
    chunk writing its own slots of an uninitialized container, dead and
    unused ones included (the serial fill of a 96 MB container was most
    of the halfedge vectors' time). Each element's value is computed
    from its own neighborhood: edge cotan weights edge by edge (as
    geometry-central's loop), halfedge cotan weights halfedge by
    halfedge, and dual areas vertex by vertex with the faces around a
    vertex sorted, so they add in geometry-central's face order. The
    results are the serial loops' bit for bit
    (`test_parallel_kernels_match_serial` replays the face loops on a
    mutated, uncompressed grid; dropping the sort fails it). Idle
    machine, 16 threads, best of five (ms), serial against parallel: the
    cloud's 2.4M-face cover, face areas 110 to 17, dual areas 254 to 58,
    halfedge cotan weights 255 to 48, edge cotan weights 243 to 45,
    halfedge vectors 263 to 48; the 1M-face torus, 8.1 to 1.2, 5.8 to
    2.3, 11.4 to 3.2, 15.2 to 3.4, 26 to 7.3, and from positions face
    areas 9.1 to 1.8, halfedge cotan weights 29 to 3.9, edge cotan
    weights 25 to 3.3. `bench-gc`'s binary, three runs each, idle: the
    cloud's Laplacian 529 to 565 ms against 263 to 308, its heat solver
    and distance 2,461 to 2,544 against 1,889 to 2,122; the torus's
    cotan weights 29 to 30 against 5 to 7, face areas 8.5 against 2 to
    3.
  - *Done (2026-12-16): the lumped mass matrix from the dual areas.*
    molina's `CSRMatrix(diagonal=values^)` takes the values and writes
    the arrays directly (no copy, validation, or canonical-order pass;
    `diag()` and `identity()` use it), and
    `compute_vertex_lumped_mass_matrix` copies a compressed mesh's dual
    areas into it in one `memcpy` (the DEC Hodge stars use it too). The
    tufted cover's folded mass, `TuftedCover.vertex_lumped_mass_matrix()`,
    is summed onto the soup's vertices from the cover's dual areas,
    without the cover's matrix and `fold()`; the heat solver on a cover
    takes it as it takes `laplacian()`. Same bits in both
    (`test_cover_mass_from_dual_areas`). Harness, old and new
    alternating in one process (load 5 to 8 from another build): the
    1M torus's matrix from its dual areas 5.8 ms to 0.95 (a cold
    `require`, with the dual areas and new pages, about 10); the
    cloud's folded cover mass 23 ms to 4.8.
  - *Done (2026-12-16): a spatial order for clouds.* `reorder_points`
    (positions sorted along the meshes' Morton curve, returning each old
    point's new index), the readers' `order=`, and
    `SampledCloud.reorder`; never by default. The 200,000-point torus
    cloud, release build, three alternations on an idle machine (load
    1 to 2), input order against sorted (ms): the sort 0 against 12,
    neighbors 56 to 82 against 61 to 64, normals and tangent
    coordinates and transport about 50 against 32 to 43, the tufted
    triangulation 698 to 740 against 343 to 366, the Laplacian 258 to
    315 against 113 to 150, the heat solver and first distance 1,782 to
    1,851 against 924 to 962: 3.0 s to 1.5 in all. The neighbors and
    normals are the input's renumbered, bit for bit; the cover is glued
    in the new face order (632,000 vertices instead of 700,000), so
    distances moved by 0.16% of the largest (0.6% on a 3,000-point
    cube, `test_spatial_point_order`). `bench-gc` keeps the input
    order, which geometry-central's side shares.
  - *Rerun (2026-12-16, idle, load 0.7 to 1.5; `BENCH_THREADS=1 pixi
    run bench-gc`, then one thread), ratios against geometry-central with
    Eigen.* 16 threads: the cloud's heat solver and distance 1,813 ms
    (2.7x; 3.7 s on 2026-12-15), its Laplacian 291 (3.1x; 650), the
    tufted triangulation 705 (8.0x), neighbors 13.8x, normals 33x,
    transport 34x; the 1M torus's face areas 5.7x, cotan weights 5.8x,
    lumped mass matrix 1.43x (5.7 ms against 8.1, a cold `require`),
    heat factorization 14.4x (7.1x CHOLMOD's). One thread: the cloud's
    heat solver and distance 1.6x (2,988 ms), Laplacian 1.4x, tufted
    triangulation 1.9x, tangent coordinates 1.2x (78 ms; but 0.79
    against the SuiteSparse binary, at 62 ms against Eigen's 95 for a
    stage with no solve, unexplained); below even, the 1M torus's cotan weights 0.82 (31 ms
    against 25; 29 to 30 before the kernels went parallel, so not a
    regression) and lumped mass matrix 0.55 (14.6 ms against 8.0;
    11.5 on 2026-12-15: the dual areas, vertex by vertex with each
    vertex's faces sorted, cost more serially than the face loop), and
    fast marching at 100K faces 0.95.

- **`Vector3` as `SIMD[DType.float64, 4]`.** *Decided: SIMD, with sums
  in order* (AGENTS.md, Architecture). `Vector3` was three
  `Float64` fields, which keeps
  geometry-central's operations in its order. A 4-lane SIMD layout (the
  fourth lane zero) could make arithmetic, `dot`, `cross`, and `norm`
  one or two vector instructions each, which may be a big win in the
  geometry layer's loops. To measure:
  - Write `Vector3Simd` with the same API in a scratch module.
    `__getattr__(self, name: StringLiteral)` keeps `v.x` working
    (checked on this toolchain), and `__setattr__` would have to keep
    `v.x = ...` working; check in the generated assembly that both cost
    nothing.
  - Microbenchmark the kernels that dominate layer 3, on a mesh with
    about 1M faces: face normals and areas, cotan weights, assembly of
    the cotan Laplacian, and a gather and scatter over vertex positions.
    Use real data access patterns: positions are read through face
    indices, not sequentially.
  - Compare storage too. `List[Vector3]` is 24 bytes per entry with
    fields, 32 with SIMD (a third more memory traffic); also try a
    structure of arrays (separate x, y, z lists) for the hot loops.
  - Check accuracy against `tests/data/utilities/reference.txt`. SIMD
    reductions (`reduce_add` in `dot` and `norm2`) sum in a different
    order, so results move by a few roundoffs; the test's 16-roundoff
    tolerance should still hold, and the worst-case numbers it prints
    show by how much.
  - When: the microbenchmark can run now. The decision is best made
    once the first layer 3 kernels exist, so it is measured on code that
    will ship. If the swap stays inside `vector3.mojo` (the `__getattr__`
    route), deciding later costs little; if it needs call sites to
    change, decide before layer 3 grows.
  - *Measured (2026-12-01, i7-10875H; `pixi run bench-vector3`,
    `benchmarks/bench_vector3_layout.mojo`).* The swap stays inside
    `vector3.mojo`: `__getattr__(self, name: StringLiteral)` and
    `__setattr__(mut self, name: StringLiteral, value)` (runtime-name
    forms; the `[name: StringLiteral]` parameter forms are not used for
    assignment) compile to one lane shuffle and one blend, and every call
    site compiled unchanged. Accuracy: with sums in order (`p[0] + p[1] +
    p[2]` after a SIMD multiply) the utilities reference stays within 8
    roundoffs (fields: 8), and the geometry reference within its
    tolerances; `reduce_add` reaches 35.5 roundoffs and fails. Speed of
    the shipping `compute_*` kernels on a 1M-face torus, median of three
    runs, SIMD vs fields: grid order, face normals -3%, face areas -17%,
    halfedge cotan weights -8%, edge cotan weights -2%, Laplacian of the
    positions (gather and scatter) -21%, edge lengths -14%; shuffled
    (memory-bound), -10%, -5%, +1%, -2%, +11%, -11%. Run-to-run spread
    was large (up to 2x on a single run), so only these medians mean
    anything. Structure of arrays was slower than both array layouts in
    every kernel (three cache lines per gathered position), so it is
    out. Storage: 32 bytes per vector instead of 24. The costs that
    dominate are memory traffic and the divisions and square roots of
    the cotan weights, which the layout does not touch.

- **Element order.** *Decided: an optional reordering at load,
  `ElementOrder.SPATIAL` or `ElementOrder.RCM`, never by default*
  (AGENTS.md, Architecture). The handle experiment found memory order
  matters far more than handle style: on a 1M-face torus, the same
  kernels run 15 to 20 times slower when vertices and faces are randomly
  relabeled than in grid order. geometry-central keeps the order of the
  input file. To measure: how ordered real meshes are, and what an
  optional reordering at load costs and saves (vertices along a
  space-filling curve or by reverse Cuthill-McKee, faces sorted by their
  lowest vertex, halfedges by face). It must stay optional and
  explicit: indices are user-visible, and results compared with
  geometry-central's need its order.
  - *Measured (2026-12-06, i7-10875H, with another job using six of the
    sixteen threads; `pixi run bench-order [files]`,
    `benchmarks/bench_element_order.mojo`).* Meshes: the test meshes; the
    Stanford scans (bunny, Armadillo, and the VRIP dragon and Happy
    Buddha, 0.07M to 1.1M faces); the XYZ RGB dragon (7.2M); five
    decimated models from Alec Jacobson's common-3d-test-models (lucy,
    nefertiti, max-planck, igea, bimba, 0.1M to 0.27M); two gmsh meshes
    and three STL files. Orders: the file's; faces sorted by lowest
    vertex; vertices along a Morton or Hilbert curve; reverse
    Cuthill-McKee; shuffled. Each also gets a cache simulation (misses
    per face and per vertex in 32 KB and 256 KB LRU caches) and the mean
    edge span, so small meshes are rated too.
  - How ordered files are. Two groups, by the six kernels' summed time
    (face areas and normals, edge cotan weights, the positions'
    Laplacian, vertex normals, a one-ring sum) in file order over the
    better of Morton and RCM. Well ordered, 1.09 to 1.30: the VRIP scans
    (marching cubes' slab order; Happy Buddha 1.09, the dragon 1.30),
    the XYZ RGB dragon (1.15), and the other decimated models (1.13 to 1.19).
    Poorly ordered, 1.24 to 4.6: max-planck (1.24, but its vertex
    loops 1.6), the bunny (2.0), Armadillo (2.8 and 3.3 in two runs),
    and the gmsh meshes (2.2 and 4.6; their edge spans, 1,000
    to 1,300, are near a shuffle's). Shuffled is 9 to 11 times the best
    on every mesh of 0.9M faces or more. Sorting only the faces recovers 40
    to 75% of the loss on four of the poorly ordered files, none on
    max-planck.
  - What it saves beyond the kernels. The mesh build is itself
    memory-bound: Armadillo builds in 187 to 223 ms in file order and 64
    to 80 ms reordered; a gmsh sphere in 97 ms and 22 ms; the shuffled
    XYZ RGB dragon in 21 s against 1.7 s. AMD's time follows the same
    pattern (Armadillo 229 to 249 ms, 175 to 200 reordered). The fill
    of the factor in AMD's order moves by a few percent on real meshes;
    on the torus it was 9.0 entries per Laplacian entry from RCM's
    order, 11.6 from the grid's, and 13.7 to 14.0 from a curve's, and
    the robust heat method's factorizations followed (2.1, 4.0, and 5.0
    to 5.5 s).
  - What it costs. A Morton sort and rebuilding the soup took 0.15 to
    0.25 of the file-order read and build time on meshes of 0.07M to
    1.1M faces, and 0.7 on the 7.2M one (1.9 s, mostly the soup's face
    lists); RCM about twice as long as Morton. On the poorly ordered
    files the faster build alone repaid it (Armadillo: 56 ms of sorting,
    140 ms less building).
  - Which order. Morton and Hilbert were indistinguishable on every
    mesh (Hilbert's key costs more), so the curve is Morton's. RCM and
    Morton were within 15% of each other on every real mesh, each
    ahead on some; on the torus RCM kept grid speed and Morton was 15 to
    50% slower (two runs). Both ship: `SPATIAL` (Morton; cheaper) and `RCM`
    (connectivity alone, so it suits meshes without meaningful
    positions). `SimplePolygonMesh.reorder(order)` returns where each
    vertex and face went, and the readers take `order=`
    (`ElementOrder.INPUT` by default).
  - *Files that needed repair (2026-12-06, the same machine, otherwise
    idle).* Once the general `SurfaceMesh` was ported, the benchmark
    reads a file that is not a manifold, oriented mesh again with
    `repair=True` and builds it from its twin list (a repair can leave
    two edges between the same vertices: 1 edge in 200 to 800 on the
    scans with the pairing of the time). That completes the table with
    the reduced VRIP scans (dragon and Happy Buddha at resolutions 2 and
    3, 47,000 to 290,000 faces, 337 to 872 components after repair) and
    the reduced bunny (16,000), which did not load before, and loads the
    gmsh meshes, which only needed orienting, through the repair. The
    six kernels in file order over the better of Morton and RCM: 1.46
    and 1.16 at resolution 2 (shuffled, 4.2 and 5.7), 1.41, 1.09, and
    1.5 for the smaller three (which fit in cache and run in a few
    milliseconds, so their cache simulation says more: 5 to 8 L1 misses
    per vertex in file order, 1.7 reordered), and 2.2 and 2.1 for the
    gmsh sphere and disk (4.6 for the disk in the earlier, loaded run).
    Their edge spans in file order, 140 to 200 (10 to 12 along a curve),
    are worse than the full scans' marching-cubes order: decimation and
    the repair's new vertices, numbered last, scatter them. Reading and
    repairing took 0.5 to 0.9 s at resolution 2, against 60 to 80 ms to
    build the mesh. Flat arrays in place of a list per face and per
    vertex (the twin-list constructor, `to_manifold_mesh`,
    `is_manifold`, orienting, stripping repeated faces by lowest vertex
    instead of string keys) brought that to 0.19 and 0.24 s (the gmsh
    meshes 0.10 and 0.11 s, from 0.3): 4 to 6 times reading the file
    into a soup, of which building the general mesh, repairing it, and
    building the manifold mesh take about a quarter each. Then
    `is_manifold()` was made free right after
    `separate_nonmanifold_vertices()` (so `to_manifold_mesh` does not
    check the vertices again) and the vertex lists linked in one pass: 7
    to 11% less (A/B alternating under the same load: 180 to 185 ms
    against 161 to 168 on the dragon). Relinking only the split
    vertices' lists would save about 5 ms more but would change the
    others' order wherever orienting had reordered them, and the order
    is geometry-central's (it relinks every vertex).
  - *Repair by angle (2026-12-09, the same machine, otherwise idle).*
    With faces paired by angle at non-manifold edges and sheets oriented
    by majority (layer 2), the same seven files again. The repair
    separates more and splits less: 10 to 25% more components (543, 872,
    337, 495, 29 became 628, 1093, 394, 579, 32), 19 to 42% fewer new
    vertices on the VRIP scans (2,969 became 2,235 on the dragon at
    resolution 2, 6,930 became 4,047 on Happy Buddha; the bunny 7 more),
    boundary loops within 4%, and 70% fewer repeated edges (560, 921,
    339, 470, 32 became 199, 296, 82, 123, 7: 1 edge in 800 to 3,500).
    Written with `KEEP` and read back with `repair=True`, every file
    gave the same faces and twins (with the old pairing, all but Happy
    Buddha at resolution 3 came back with other faces or vertices);
    written with `SPLIT`, each reads back without repair with one vertex
    more per repeated edge and the same components. The gmsh meshes have
    no non-manifold edge and are unchanged. Reading and repairing costs
    the same: alternating the two builds, 162 to 165 ms against 153 to
    160 on the dragon, 240 against 247 to 252 on Happy Buddha. Element
    order is unchanged too (spans and simulated misses within 4%; the
    kernels' file-order ratios, 1.12 to 1.36, moved both ways by noise
    on millisecond timings).

## Design questions to settle at layer 2

- **Element handles.** *Decided: bare typed indices, navigation on the
  mesh* (AGENTS.md, Architecture, has the reasons and the numbers from
  `benchmarks/bench_handles.mojo`). geometry-central's `Vertex`, `Halfedge`,
  ... carry a pointer to their mesh, so `v.halfedge().twin().vertex()`
  works. Measured in Mojo, that style is no faster, doubles the size of
  a stored handle, and puts an origin parameter on every type that
  holds a handle.
- **Checking a handle's mesh.** *Decided: a mesh tag in debug builds*
  (AGENTS.md, Architecture). Compile-time branding was tried and fails
  on mutating calls.
- **Containers that follow mutation.** *Decided: explicit sync*
  (AGENTS.md, Architecture). geometry-central's `MeshData` registers
  callbacks with its mesh so it grows, shrinks, and permutes when the
  mesh changes; here containers hold no reference to the mesh and
  `data.sync(mesh)` catches up, with a generation check in debug builds.
- **Index width in storage.** *Decided: `Int32`, set by one constant*
  (AGENTS.md, Architecture). Handles stay `Int`; navigation is 20 to
  40% faster on a 1M-face mesh in grid order, 5 to 20% on face and
  edge kernels.
- **Cached geometry.** geometry-central computes quantities on demand
  (`require_edge_lengths()`, then `geometry.edge_lengths`) and keeps them
  until `unrequire`. MojoDEC caches nothing; here the cache is the
  library's API, so port it, with the dependency graph between
  quantities explicit. *Decided: the geometry owns its mesh; generic
  `require[Quantity.X]()`; staleness checked in debug builds, presence in
  every build*
  (AGENTS.md, Architecture).
- **Implicit twins.** *Decided: two mesh types, the algorithms on the
  manifold one* (AGENTS.md, Architecture). `ManifoldSurfaceMesh` stores
  no twin array (the twin of halfedge `h` is `h ^ 1`); the general
  `SurfaceMesh`, a separate type with the same navigation methods,
  stores siblings and vertex lists, and is for reading and repairing
  defective input.

## Testing

- geometry-central's GoogleTest suite (`test/src/`, 16 files) is the
  starting point: port each test with the code it covers.
- Reference values come from geometry-central itself: a small C++
  driver per area, built in the pixi `ref` environment (a C++ compiler
  and Eigen 3.3.9), writes the expected results to `tests/data/<area>/`
  (as molina does for faer's AMD and amgcl). Commit the data and the
  driver, not the build. `tests/data/README.md` describes the format;
  `tests/data/utilities/` is the first. Layers that need geometry-central
  compiled (not just its headers) list the sources to build in
  `tests/data/build_reference.sh`; once that list gets long, build the
  library with CMake instead.
- Check the license of each of geometry-central's test meshes
  (`test/assets/`) before copying it in; Keenan Crane's models (spot,
  bob) are CC0.
- Where a quantity also exists in MojoDEC (the DEC operators, cotan
  Laplacian, dual areas), compare the two on the same mesh, minding
  orientation and sign conventions, with MojoDEC's results exported as
  test data (mogeometry doesn't import MojoDEC).
