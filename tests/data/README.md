# Reference data

Expected results from geometry-central itself, one directory per area,
each with the C++ driver that wrote it:

| Directory    | Driver                     | Tested by                    |
| ------------ | -------------------------- | ---------------------------- |
| `utilities/` | `utilities/reference.cpp`  | `tests/test_utilities.mojo`  |
| `surface/`   | `surface/reference.cpp`    | `tests/test_surface_mesh.mojo` |
| `meshio/`    | `meshio/reference.cpp`     | `tests/test_meshio.mojo`     |
| `mutation/`  | `mutation/reference.cpp`   | `tests/test_mutation.mojo`   |
| `manager/`   | `manager/reference.cpp`    | `tests/test_mutation.mojo`   |
| `geometry/`  | `geometry/reference.cpp`   | `tests/test_geometry.mojo`   |
| `distance/`  | `distance/reference.cpp`   | `tests/test_distance.mojo`   |
| `vector_heat/` | `vector_heat/reference.cpp` | `tests/test_vector_heat.mojo` |
| `direction_fields/` | `direction_fields/reference.cpp` | `tests/test_direction_fields.mojo` |
| `signed_heat/` | `signed_heat/reference.cpp` | `tests/test_signed_heat.mojo` |
| `trace_geodesic/` | `trace_geodesic/reference.cpp` | `tests/test_trace_geodesic.mojo` |
| `fast_marching/` | `fast_marching/reference.cpp` | `tests/test_fast_marching.mojo` |
| `exact_geodesics/` | `exact_geodesics/reference.cpp` | `tests/test_exact_geodesics.mojo` |
| `bff/` | `bff/reference.cpp` | `tests/test_boundary_first_flattening.mojo` |
| `uniformize/` | `uniformize/reference.cpp` | `tests/test_uniformize.mojo` |
| `marching_triangles/` | `marching_triangles/reference.cpp` | `tests/test_marching_triangles.mojo` |
| `mesh_graph_algorithms/` | `mesh_graph_algorithms/reference.cpp` | `tests/test_mesh_graph_algorithms.mojo` |
| `surface_centers/` | `surface_centers/reference.cpp` | `tests/test_surface_centers.mojo` |
| `polygon_mesh_heat_solver/` | `polygon_mesh_heat_solver/reference.cpp` | `tests/test_polygon_mesh_heat_solver.mojo` |
| `stripe_patterns/` | `stripe_patterns/reference.cpp` | `tests/test_stripe_patterns.mojo` |
| `mesh_ray_tracer/` | `mesh_ray_tracer/reference.cpp` | `tests/test_mesh_ray_tracer.mojo` |
| `subdivide/` | `subdivide/reference.cpp` | `tests/test_subdivide.mojo` |
| `remeshing/` | `remeshing/reference.cpp` | `tests/test_remeshing.mojo` |
| `quadric_error_simplification/` | `quadric_error_simplification/reference.cpp` | `tests/test_quadric_error_simplification.mojo` |
| `surgery/` | `surgery/reference.cpp` | `tests/test_surgery.mojo` |
| `signpost_intrinsic_triangulation/` | `signpost_intrinsic_triangulation/reference.cpp` | `tests/test_signpost_intrinsic_triangulation.mojo` |
| `integer_coordinates_intrinsic_triangulation/` | `integer_coordinates_intrinsic_triangulation/reference.cpp` | `tests/test_integer_coordinates_intrinsic_triangulation.mojo` |
| `exact_polyhedral_geodesics/` | `exact_polyhedral_geodesics/reference.cpp` | `tests/test_exact_polyhedral_geodesics.mojo` |
| `point_cloud/` | `point_cloud/reference.cpp` | `tests/test_point_cloud.mojo` |
| `rich_surface_mesh_data/` | `rich_surface_mesh_data/reference.cpp` | `tests/test_rich_surface_mesh_data.mojo` |
| `mojodec/`   | `mojodec/export.mojo`      | `tests/test_geometry.mojo`   |

Rebuild with `pixi run -e ref ref-data` (`build_reference.sh`; name
areas after it to rebuild only those, `ref-data distance`). It
compiles each driver, with any geometry-central sources it needs,
against the checkout at `$GEOMETRY_CENTRAL_PATH` (default
`../../c++/geometry-central`). That checkout should be at the commit in
`NOTICE`; the script prints the commit it used. geometry-central's PLY
reader, happly, is a git submodule of it; if the checkout lacks it, the
script downloads the `happly.h` of the commit geometry-central pins into
`build/ref/happly/`. The `ref` pixi
environment provides the compiler and Eigen 3.3.9, the version
geometry-central's CMake downloads. Drivers are built with
`-ffp-contract=off`, so every operation rounds as the C++ is written.

## Format

`utilities/reference.txt` has one case per line:

```
name in1 in2 ... -> out1 out2 ...
```

Every number is a double written as its IEEE 754 bit pattern, as a
signed 64-bit decimal integer, so it reads back exactly (Mojo: `atol`,
then `bitcast[DType.float64]`). Booleans are the doubles 0 and 1. The
driver's `l.i(...)` and `l.o(...)` calls list each name's inputs and
outputs in order.
Inputs are random, from a fixed seed, and filtered to be well-conditioned
(see the driver), so the tests can use tight tolerances. The `mt19937`,
`uniform_real`, `random_index`, and `discrete` cases are the draws of
`std::mt19937` and libstdc++'s distributions from given seeds.

`surface/reference.txt` holds whole meshes, all integers: for each, its
face list and the arrays geometry-central's `ManifoldSurfaceMesh` built
from it (`he_next`, `he_vertex`, ..., one line each, the name and length
first), up to `end`; and inputs geometry-central must reject, as
`invalid NAME THREW` and their faces. The driver's header gives the
layout. It reads two of geometry-central's test meshes from the checkout
(passed as its argument) and generates the rest.

`general_surface_mesh/reference.txt` holds scripts run on
geometry-central's general `SurfaceMesh`: for each, its face list, then
each step (`op build`, `op flip E PREVENT RESULT`, `op separate_edges`,
...) followed by the connectivity, the element queries, and the
navigation orders after it (per-vertex lists flattened, each preceded by
its length); and after `op to_manifold THREW`, the manifold mesh's
arrays. The driver pairs non-manifold edges by the port's rule, through
the public `separateToNewEdge`, but in the case named `*_gc`, which
records geometry-central's own pairing failing. The driver's header
gives the layout.

`meshio/` holds test files in `meshio/files/`, which the driver writes
(some with geometry-central's OBJ writer, the rest by hand: every PLY
encoding, ASCII and binary STL, OFF and OBJ variants), and
`meshio/reference.txt`, one line per file read or clean-up applied, with
counts and hashes (FNV-1a over 64-bit words) of the faces, the
coordinates' bit patterns, and the texture coordinates. Hashes keep
geometry-central's unlicensed test meshes out of this repository: the
test reads those from the checkout, and skips them if it is not there.
The driver's header gives the layout.

`rich_surface_mesh_data/` holds PLY files in `files/` that
geometry-central's `RichSurfaceMeshData` wrote (binary, ASCII, and
big-endian), and `reference.txt`, the mutations replayed and what its
getters read back from each file (floats as bit patterns). The driver's
header gives the layout.

`mutation/reference.txt` holds scripts: a starting face list, then
operations (`op NAME ARGS = RESULTS`, or `= threw`) and, between them,
the mesh's state (counts, capacities, index sizes, and the raw
connectivity over every index in use, dead elements as -1) and the
contents of containers made by `op label` (each element's index when
labeled, -1 for elements made later), up to `end`. The operations and
their arguments are chosen by the driver, after geometry-central's
`halfedge_mutation_test.cpp`; the test only replays them. The driver's
header gives the layout.

`manager/reference.txt` holds scripts of `MutationManager` operations
(edge splits and collapses by parameter, by position, or both, flips,
face splits, vertex moves) on a mesh with positions or on connectivity
alone, with constraints set by element index and a policy that writes
every callback (`ev NAME INTS ; DOUBLES`, before the line of its op);
then the mesh's raw arrays (as above), the positions, and each
constraint over the live elements. The test replays them with the same
constraints and a recording policy, and compares results, callbacks,
and arrays exactly, parameters and positions in roundoffs.

`geometry/reference.txt` holds, for each mesh, its faces and vertex
positions (bit patterns), the mutations applied to it if any (`split E
X Y Z`, `flip E`, `collapse E`, replayed by the test), and every
quantity geometry-central's `VertexPositionGeometry` computes on it
(`q vpg.NAME STRIDE N ...`), and on triangle meshes those of an
`EdgeLengthGeometry` built from its edge lengths (`q elg.NAME ...`):
the values on the live elements in mesh order, as bit patterns, NAME
being the Mojo accessor's name. Operators (`m GEOM.NAME STRIDE ROWS COLS N
...`) are their stored entries, row by row, each as row, column, and
value; complex operators (the connection Laplacians, `c vpg.NAME ...`,
written for the `VertexPositionGeometry` only) the same with a real and
an imaginary part per entry, which the test expands to the real form
mogeometry stores. On bob_small only every fifth element (STRIDE), or
every fifth row of an operator, is written, and the polygon gradient
and divergence only on the tetrahedron, the quad grid, and bob_small,
to keep the file near 2 MB (2.3 MB, 0.8 MB compressed); the quantities
are still computed in full. The meshes are generated (a tetrahedron, a
wavy grid, a torus, an open tube, a quad grid) or
`tests/meshes/bob_small.ply`, plain and after splits, flips, and
collapses. Where geometry-central is wrong (the polygon operators'
connection Laplacian on polygons, their gradient on a mesh with deleted
elements, NaN mass entries from degenerate faces), the driver leaves the
record out and the Mojo tests cover the port. The driver's header
gives the layout.

`distance/reference.txt` holds, for each mesh (two generated, written
as faces and positions; bob_small and spot, read by the test from
`tests/meshes/`), the edge lengths after `mollify_intrinsic` with two
factors, the result of `flip_to_delaunay` in both flip types on a copy
(the flip count, the faces after, the lengths after, or `threw`: it
throws on any mesh with boundary), and heat method distances (`case`:
the time coefficient, the robust flag, and the sources, as vertices,
edge points, or face points by index; then the distance at each
vertex, or `threw`). On spot only every fifth element is written. The
driver's header gives the layout.

`vector_heat/reference.txt` holds, for each mesh (three generated: the
wavy grid, the jittered torus, and a 13 x 7 torus of revolution, which
is Delaunay, so the vector heat operator is factored as definite; and
bob_small and spot), whether it is Delaunay, then `VectorHeatMethodSolver`
queries at two time steps: `extend_scalar` and `transport_tangent_vectors`
from vertices, edge points, and face points, and `compute_log_map` by each
strategy, each followed by the scalars or vectors at every vertex (every
tenth on spot). The regular torus has odd sizes because on an even one
a vertex sits exactly opposite the source, where the log map's radial
field cancels to roundoff and its direction (and so the whole log map)
is noise, in geometry-central and the port alike.

`direction_fields/reference.txt` holds, for the same five meshes, every
direction field for 1, 2, and 4 directions (curvature aligned: 2, 4, and
3, which throws): smoothest, boundary aligned (which throws on the
closed meshes), and curvature aligned, at vertices and in faces, each
at every element (every tenth on spot) followed by its nonzero indices.
The smoothest fields are not geometry-central's functions' output:
their 50 steps of inverse iteration from a random start are far from
converged on most of these meshes, so the driver runs the same
iteration (geometry-central's energies, copied, and its
`smallest_eigenvector_square`) for 4000 steps. On the regular torus the
smallest eigenvalue of the face energy for 4 directions is double, so
that field is not determined and the test skips it.

`signed_heat/reference.txt` holds, for the same five meshes, 22
`SignedHeatSolver.compute_distance` queries run in order on one solver
(the last two after `set_diffusion_time_coefficient(0.5)`), around a vertex
whose neighbors are all interior: the ring of its neighbors as a signed
curve (under each level-set constraint, a soft constraint, and with the
normals preserved), a loop through its spokes' midpoints and the faces
between (nodes on edges and in faces), an unsigned path of edges through
it, vertex point sources, combinations, a curve with a gap, two rings
held to separate level sets, and two inputs geometry-central rejects (a
point source on an edge, an unsigned curve off the edges). Each is
followed by the distance at every vertex (every tenth on spot) or
`threw`. Besides the two rejected inputs, geometry-central threw on four
queries whose level-set system is singular in exact arithmetic and came
out exactly singular (three on the regular torus, one on bob_small).

`trace_geodesic/reference.txt` holds, for the same five meshes, the
result of `trace_geodesic` (end point, hit-boundary flag, length, ending
direction, and for some the path) from three vertices (on the wavy grid
one is a boundary corner), two edge points (one on a boundary edge), and
two face points, in eight directions at half an edge, 3 edges, and 15
edges (the mean length); a few long traces with `max_iters` 3 or every
fifth edge a barrier; three barycentric-form traces; and a trace along
each edge out of one vertex, its path trimmed at the tip by
`trim_trace_result`. From the boundary edge, traces pointing out of the
mesh end where they start, and geometry-central's length there is an
uninitialized value.

`fast_marching/reference.txt` holds, for the same five meshes, 19 to
21 `FMMDistance` queries around the same vertex as `signed_heat` and a
second one at least four edges away (so that their rings are apart):
unsigned distance from the first, from both (as one list and as two,
with and without an initial distance), from an edge point, a face
point, a mix, the ring of its neighbors, and the boundary loop; signed
distance to the ring and to the loop through its spokes' midpoints and
faces (both ways round), to a loop through points on its spokes, to
both rings, and to the boundary loop; both overloads; and a signed
curve whose points share no face (geometry-central throws). Each is
followed by the distance at every vertex (every tenth on spot, for
unsigned queries) or `threw`. geometry-central's signed results put
vertices on the wrong side in 20 of the 36 signed queries that run, and
the port's signed method differs from its (see the port's doc string);
the test checks each signed result's sides and compares the positive
side where geometry-central's sides are right.

`exact_geodesics/reference.txt` holds, for the same five meshes,
`GeodesicAlgorithmExact` queries around the same vertex as `signed_heat`
(and a second, deep vertex two thirds of the way through the vertices):
from the vertex, an edge point, a face point, four sources at once, two
vertices, and on the wavy grid a boundary vertex. Each is followed by
the distance and closest source at every vertex (every tenth on spot),
then, at probes (every few vertices, a point on every few edges and in
every few faces, and the sources), the distance and closest source, the
traced path (at every third probe), the log map, and the gradient. A log
map is flagged `dup` where geometry-central's path ends with the source
twice, a rounding error apart, so that its direction is that of an empty
segment. A last query stops at two points, and only their distances are
written.

`exact_polyhedral_geodesics/reference.txt` holds, for the same five
meshes and the wavy grid scaled by 1e-3 and by 1e6,
`vertex_geodesic_distance_within_radius` from the same two deep vertices
(and a boundary vertex where there is a boundary) at radii of 0.7, 1.5,
3, and 5 mean edge lengths: the vertices within the radius and their
distances. Its line-side tolerance is not scale invariant: on the grid
scaled by 1e-6 it ran out of memory, so the driver scales by 1e-3.

`bff/reference.txt` holds, for three generated disks (the wavy grid, a
jittered spherical cap, a saddle over a polar disk), BFF's flattening
with zero scale factors, with smooth scale factors along the boundary,
and from exterior angles (equal ones, a circle; a quarter turn at four
vertices, a rectangle), and its Dirichlet-to-Neumann and
Neumann-to-Dirichlet maps on those inputs. Since geometry-central's BFF
shifts its blocks by 1e-12 and its Dirichlet-to-Neumann map takes `u`
with the wrong sign, these come from `Unshifted`, a subclass in the
driver that rebuilds the blocks without the shift, with `-u` passed to
`dirichlet_to_neumann`; the `_as_is` queries are geometry-central
unchanged.

`uniformize/reference.txt` holds, for the BFF disks, `uniformize_disk`
without edge flips (the lengths, by edge index, and the largest change
of each of its 50 steps, which it prints and the driver captures), and
the errors of `uniformize_disk` with flips and of `parameterize_disk`,
which throw "boundary" on every disk.

`marching_triangles/reference.txt` holds, for the five exact geodesics
meshes, two vertex functions (smooth, of the positions scaled to the
bounding box; and that rounded to quarters, so that vertices and edges
lie exactly on the iso value) and `marching_triangles` of each at three
iso values; and two squares with values `0, -1, 0, 1` and `0, 1, 0, 2`
(their diagonal on the iso value 0, its other vertices on opposite
sides, then on the same side), where geometry-central returns a curve
twice and a curve along the edge and back.

`mesh_graph_algorithms/reference.txt` holds, for the five exact
geodesics meshes, `shortest_edge_path` from a deep vertex to every
fortieth of the vertices and to itself, and
`vertex_dijkstra_distance_within_radius` from it at 0.5, 2, and 5 mean
edge lengths and an infinite radius; and on two triangles apart, a path
between them (empty), a path to itself, and a ball. geometry-central's
`minimal_spanning_tree` and `spanning_tree_between_vertices` do not
link, so they have no data.

`surface_centers/reference.txt` holds, for the five exact geodesics
meshes, `find_center` of a cluster (a vertex's two rings), a Gaussian
bump of weights, and two clusters of weights 2 and 1 apart, with p = 2
and p = 1 by vector heat log maps, and the cluster with p = 2 by affine
local ones: each query's nonzero weights and five runs' centers (face,
barycentric coordinates, position), the random generator reseeded with
0 to 4 before each, since geometry-central starts from a random vertex.

`polygon_mesh_heat_solver/reference.txt` holds, for a wavy quad grid, a
grid of rows of hexagons, triangles, and quads, a quad torus, and
bob_small, `PolygonMeshHeatSolver`'s distance, scalar extension,
transport (with geometry-central's tangent basis at each source, in
which the vectors are given, and the results in 3D), and signed distance
to closed and open vertex curves by each level-set constraint, at two
time steps. The solver runs on `FixedGeometry`, a `VertexPositionGeometry`
whose connection Laplacian couples every pair of a face's vertices, and
the signed distance by a copy with grounded solves, each followed by
geometry-central's own (`raw`, or `raw threw`); the driver's header
says why.

`stripe_patterns/reference.txt` holds, for the wavy grid, a jittered
torus, bob_small, and spot, stripe patterns of the smoothest line field
with stripes six and three edges apart and with varying frequencies, and
(wavy grid, bob) of the curvature-aligned field: the inputs, the value at
every corner, the nonzero stripe and field indices, and
geometry-central's polylines of those values, without and with joining
across singular faces (or `unsafe` where its joining reads out of bounds,
`crashed` where it fails an assertion: it runs in a child process). The
pattern comes from a copy of geometry-central's code whose inverse
iteration runs until it converges and whose shift is a multiple of the
mass, as the port's; the driver's header says why.

`mesh_ray_tracer/reference.txt` holds, for a single triangle, the wavy
grid, a jittered torus, bob_small, and spot, 500 rays each and
geometry-central's `MeshRayTracer` hit for each (distance, face,
barycentric coordinates, or a miss): from points around the mesh in
random directions, aimed at random points of faces, from points on
faces along and against their normals, with directions of length 1/4
and 4, from beyond geometry-central's maximum distance, and aimed at
vertices. The rays come from a seeded `std::mt19937` and are written
out with the hits.

`subdivide/reference.txt` holds, for an octahedron, the wavy grid, a
jittered torus, bob_small, a quad cube, a disk of a pentagon, quads, and
triangles, and a quad torus, each subdivision's faces, edges, and vertex
positions: geometry-central's `linearSubdivide`, and copies of its
Catmull-Clark and Loop code with the port's corrections (the driver's
header lists them), since geometry-central's own are wrong there. Of
geometry-central's own Loop subdivision, on the closed triangle meshes,
it holds the faces; the driver checks that its positions equal the
corrected copy's bit for bit.

`remeshing/reference.txt` holds, for the wavy grid, a jittered flat
square, a jittered torus, a spherical cap, and bob_small, each query's
value (flips, mean movement, or whether anything changed), faces, edges,
and positions: `fix_delaunay`, both smoothings under each boundary
condition, `adjust_edge_lengths` three ways, and `remesh` three ways,
from a copy of geometry-central's code with the port's corrections (the
driver's header lists them). The driver checks that geometry-central's
own smoothing and Delaunay flips equal the copy's bit for bit. Its
meshes are a subclass of geometry-central's whose collapse at an ear
removes the ear, as the port's does.

`quadric_error_simplification/reference.txt` holds, for the wavy grid, a
jittered torus, a spherical cap, bob_small, and bob_small after one Loop
subdivision, the simplification at two or three tolerances (faces,
edges, positions), from a corrected copy of geometry-central's code
(likewise listed, and with the same ear collapse). The meshes have no
symmetry: on a symmetric one (spot) mirror edges cost the same in exact
arithmetic, so roundoff orders their collapses and the codes diverge.

`surgery/reference.txt` holds geometry-central's own `cutAlongEdges` of
trees of edges inside a grid, a torus, and bob_small (the cuts it
handles): the cut mesh's faces, edges, number of boundary loops, and its
interior halfedges' parents.

`signpost_intrinsic_triangulation/reference.txt` holds, for the wavy
grid, a jittered torus, a spherical cap, and bob_small (each given by its
faces and its edge lengths, the input of an `EdgeLengthGeometry`), a new
triangulation's signposts; the intrinsic Delaunay triangulation (state,
both kinds of traces, equivalent points); a script of insertions,
splits, and a removal; and Delaunay refinement with angle and size
thresholds, an insertion limit, and marked edges. A state is every
live vertex's location, edge, face, and (but after refinement)
halfedge's signpost, by raw index. It comes from a corrected copy of
geometry-central's signpost code and of its tracer (in
`fixed_signpost.h`, the fixes listed in the driver's header, each marked
FIX; the input is a `FixedEdgeLengthGeometry`, laying faces out by the law
of cosines); the driver checks that
geometry-central's own `flipToDelaunay` equals the copy's bit for bit.
The Delaunay and insertion queries end with the common subdivision (its
points, the points along each edge of both meshes, its triangulated
mesh).

`integer_coordinates_intrinsic_triangulation/reference.txt` holds the
same kinds of queries for the integer coordinates triangulation on the
same meshes (refinement on all but bob_small, its variants on the grid
and the torus), each state with the normal coordinates and roundabouts,
and the common subdivision (in full for the Delaunay, insertion, and
plain refinement queries, counted for the variants). It comes from a
corrected copy of geometry-central's class, with the signpost driver's
tracer and refinement fixes (listed in the driver's header); the driver
checks that geometry-central's own `flipToDelaunay` equals the copy's.
Its `transfer` queries (read by `tests/test_transfer_functions.mojo`)
hold geometry-central's `AttributeTransfer` results on the refined
triangulation, with the input's positions.

`flip_geodesics/reference.txt` holds, for the signpost meshes and spot
(given alike), geometry-central's `FlipEdgeNetwork` shortening Dijkstra
paths between three pairs of vertices (spot: those alone), and on the
other meshes piecewise paths (open, with marked interior points, closed,
and loops around the torus's tube and hole), a network of three paths
from a center (`constructFromEdgeSet`), the iteration and length limits,
`makeDelaunay` and `delaunayRefine` (then shortening again), Bezier
curves of one and three rounds, and a rewind followed by a new path. Each
query records the input paths (halfedge indices), then the length, the
smallest angles, the flip and iteration counts, every path's halfedges
(ends and lengths), and the traced polylines. It comes from a corrected
copy of geometry-central's network (`fixed_flip_geodesics.h`, listed in
the driver's header) on the signpost driver's corrected triangulation
(`signpost_intrinsic_triangulation/fixed_signpost.h`, which both drivers
include); the driver checks that geometry-central's own network shortens
the Dijkstra paths to the same paths.

`geodesic_centroidal_voronoi_tessellation/reference.txt` holds, for the
wavy grid, a jittered torus, a cap, and bob_small (by faces and edge
lengths), the tessellation from given sites (on the intrinsic Delaunay
triangulation, with each cell's share; on the input; with half steps and
sub-iterations): the sites, and the shares. It comes from a copy of
geometry-central's function with its step corrected (FIX in the driver),
on the signpost driver's corrected triangulation (`fixed_signpost.h`).

`embed_convex/reference.txt` holds, for four convex metrics (two
ellipsoidal icospheres, a box, an octahedron), the embedding at two
tolerances and at scale 1e-3: success, the embedded mesh's faces, radii,
and vertex positions. It comes from a copy of geometry-central's
`ConvexEmbedder` with the port's corrections (`fixed_embed_convex.h`,
listed in the driver's header), on geometry-central's own integer
coordinates triangulation.

`point_cloud/reference.txt` holds four point clouds (`cloud`: positions,
neighbors, geometry-central's normals, and, on a geometry given those
normals signed so the largest component is positive, the tangent bases,
coordinates and transport of every third point, the local triangulations
with and without the degeneracy heuristic, every third row of the
Laplacian, connection Laplacian, and gradient, and `PointCloudHeatSolver`
queries, each followed by its result); the tufted Laplacian of four
triangle soups (`soup`); a seeded copy of `uniformlySamplePointsOnSurface`
(`sample`); and a corrected, seeded copy of `PoissonDiskSampler`
(`poisson`). Signed distance comes from a copy of `computeSignedDistance`
with the port's fixes. The driver's header gives the layout and the
fixes.

`mojodec/reference.txt` comes from MojoDEC, not geometry-central:
`mojodec/export.mojo` imports mojodec, builds a `SimplicialComplex` from
each unmutated triangle mesh of `geometry/reference.txt`, and writes its
edges and faces (sorted vertex lists, faces with their parity), its
circumcentric Hodge stars, `d0`, `d1`, and `d0^T star1 d0`. Rebuild it
with `pixi run ref-mojodec` (`build_mojodec_reference.sh`, which runs in
the MojoDEC checkout at `$MOJODEC_PATH`, default `../MojoDEC`), and again
whenever `ref-data` changes the geometry meshes. The driver's header
gives the layout.
