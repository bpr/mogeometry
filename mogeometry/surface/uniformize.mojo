# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# uniformize.h and src/surface/uniformize.cpp (commit 019669d, MIT License,
# Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Computes a flat metric conformal to a surface with boundary, keeping
the boundary's lengths.

`uniformize_disk()` finds scale factors `u` at the interior vertices
(zero on the boundary) such that the lengths `l * exp((u_i + u_j) / 2)`
make every interior vertex flat (its angles sum to `2 pi`): the discrete
conformal flattening with "natural" boundary conditions. Each step
solves `L u = -K` on the interior vertices (`L` the cotan Laplacian, `K`
the angle defects; scaling by `u` changes the angle sums by `-L u`),
takes half of that Newton step, as geometry-central does, and rescales
the lengths. With edge flips (the default), the mesh is kept Delaunay in
the hyperbolic sense between steps (Ptolemy flips of
`flip_to_delaunay()`), which keeps every triangle valid however far the
lengths move; without them, a strongly curved surface can break a
triangle inequality. A Ptolemy flip gives the new edge the length that
keeps the metric in its *discrete conformal class*, which is the
Euclidean diagonal only when the quadrilateral is cyclic: so a flat
mesh that is not Delaunay comes out as another flat metric, not as
itself. `parameterize_disk()` lays the result out in the plane.

*Differences from geometry-central:* the input geometry is left as it
is: the result is a new `EdgeLengthGeometry` on a copy of the mesh
(flipped, if flips are on), where geometry-central flips the input mesh
in place and returns lengths on it. The iteration count is a keyword
argument (`max_iterations`, 50 as in geometry-central), and the result
is checked: it raises if an interior angle defect is still above 1e-10. Nothing
is printed (geometry-central prints each step's largest change). A mesh that is
not triangular, not connected, or has no boundary raises.

*Where geometry-central is wrong:*

- With edge flips (its default), it fails on every mesh it is meant for:
  its `flip_to_delaunay` throws "boundary" at the first boundary edge
  it meets (see `simple_idt`), so `uniformize_disk` and
  `parameterize_disk` never run on a disk. The port's flips leave
  boundary edges alone.
- Without flips, a step that breaks a triangle inequality gives NaN
  lengths, and the next factorization throws ("non-finite matrix
  entry"; on the test's spherical cap, at the second step). Here that
  raises at once, saying which face failed.

Examples:

```mojo
var flat = uniformize_disk(geom)  # an `EdgeLengthGeometry`
flat.require[Quantity.VERTEX_ANGLE_SUMS]()  # 2 pi at interior vertices
```
"""


from molina import SparseCholesky, real_vector

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.edge_length_geometry import EdgeLengthGeometry
from mogeometry.surface.halfedge_element_types import EdgeData
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.simple_idt import FlipType, flip_to_delaunay
from mogeometry.utilities.utilities import libm_exp

comptime _CONVERGED_DEFECT = 1e-10
"""The largest interior angle defect accepted at the end."""


def _check_triangles(
    mesh: ManifoldSurfaceMesh, lengths: EdgeData[Float64]
) raises GeometryError:
    """Raises unless every face's lengths satisfy the triangle
    inequality."""
    for f in mesh.faces():
        var h = mesh.halfedge(f)
        var a = lengths[mesh.edge(h)]
        var b = lengths[mesh.edge(mesh.next(h))]
        var c = lengths[mesh.edge(mesh.next(mesh.next(h)))]
        if not (a < b + c and b < c + a and c < a + b):
            raise GeometryError(
                .geometry,
                (
                    t"uniformize_disk: face {f} breaks the triangle inequality"
                    t" (lengths {a}, {b}, {c}); try with_edge_flips=True"
                ),
            )


def _step(
    mut geom: EdgeLengthGeometry, interior: List[Int], block: List[Int]
) raises GeometryError -> EdgeData[Float64]:
    """Returns the lengths after one damped Newton step: half the solution
    `u` of `L u = -K` on the interior vertices, zero on the boundary."""
    geom.require[Quantity.VERTEX_INDICES]()
    geom.require[Quantity.COTAN_LAPLACIAN]()
    geom.require[Quantity.VERTEX_GAUSSIAN_CURVATURES]()
    ref mesh = geom.mesh()
    ref index = geom.vertex_indices()
    var n = len(interior)
    var rhs = real_vector(n)
    for v in mesh.vertices():
        var b = block[index[v]]
        if b >= 0:
            # SAFETY: `block` holds, for each interior vertex, its position in
            # `interior`, below `n`, and -1 for the others (`uniformize_disk()`
            # builds both).
            rhs.unsafe_set(b, -geom.vertex_gaussian_curvatures()[v])
    var u = List[Float64](length=mesh.n_vertices(), fill=0.0)
    if n > 0:
        var lii = geom.cotan_laplacian().select(interior, interior)
        var x = SparseCholesky(lii).solve(rhs)
        for b in range(n):
            # SAFETY: The solution has as many entries as `rhs`: `n`.
            u[interior[b]] = 0.5 * x.unsafe_get(b)
    var lengths = geom.edge_lengths().copy()
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        var s = libm_exp(
            (u[index[mesh.vertex(h)]] + u[index[mesh.tip_vertex(h)]]) / 2.0
        )
        lengths[e] = lengths[e] * s
    return lengths^


def uniformize_disk(
    mut geom: Some[IntrinsicGeometry],
    with_edge_flips: Bool = True,
    *,
    max_iterations: Int = 50,
) raises GeometryError -> EdgeLengthGeometry:
    """Returns a flat metric conformal to the geometry's, with the same
    boundary lengths.

    Interior vertices end with angles summing to `2 pi`; boundary edges
    keep their lengths exactly (their scale factors are zero). With
    flips, the result's mesh is the input's with some interior edges
    flipped (vertex and edge indices are kept); lay it out with
    `parameterize_disk()`.

    Args:
        geom: The geometry: a connected triangle mesh with boundary.
        with_edge_flips: Whether to keep the mesh Delaunay (hyperbolic
            Ptolemy flips) between steps (defaults to True).
        max_iterations: The most damped Newton steps (defaults to 50).

    Returns:
        A geometry with the flat lengths, on a copy of the mesh.

    Raises:
        GeometryError: If the mesh is not triangular, not connected, or has no
            boundary; if, without flips, a step breaks a triangle
            inequality; or if the angle defects have not vanished after
            `max_iterations` steps.
    """
    ref mesh0 = geom.mesh()
    if not mesh0.is_triangular():
        raise GeometryError(
            .unsupported, "uniformize_disk: the mesh must be triangular"
        )
    if mesh0.n_boundary_loops() == 0 or mesh0.n_connected_components() != 1:
        raise GeometryError(
            .unsupported,
            "uniformize_disk: the mesh must be connected and have a boundary",
        )
    geom.require[Quantity.EDGE_LENGTHS]()
    geom.require[Quantity.VERTEX_INDICES]()
    var mesh = geom.mesh().copy()
    var lengths = geom.edge_lengths().copy()

    # the interior vertices' block of the Laplacian, in index order
    ref index = geom.vertex_indices()
    var n = mesh.n_vertices()
    var is_interior = List[Bool](length=n, fill=False)
    for v in geom.mesh().vertices():
        is_interior[index[v]] = not geom.mesh().is_boundary(v)
    var interior = List[Int]()
    var block = List[Int](length=n, fill=-1)
    for i in range(n):
        if is_interior[i]:
            block[i] = len(interior)
            interior.append(i)
    geom.unrequire[Quantity.EDGE_LENGTHS]()
    geom.unrequire[Quantity.VERTEX_INDICES]()

    if with_edge_flips:
        _ = flip_to_delaunay(mesh, lengths, FlipType.HYPERBOLIC)
    else:
        _check_triangles(mesh, lengths)
    for _ in range(max_iterations):
        var step = EdgeLengthGeometry(mesh^, lengths^)
        lengths = _step(step, interior, block)
        mesh = step^.into_mesh()
        if with_edge_flips:
            _ = flip_to_delaunay(mesh, lengths, FlipType.HYPERBOLIC)
        else:
            _check_triangles(mesh, lengths)

    var flat = EdgeLengthGeometry(mesh^, lengths^)
    flat.require[Quantity.VERTEX_GAUSSIAN_CURVATURES]()
    var worst = 0.0
    for v in flat.mesh().vertices():
        if not flat.mesh().is_boundary(v):
            worst = max(worst, abs(flat.vertex_gaussian_curvatures()[v]))
    flat.unrequire[Quantity.VERTEX_GAUSSIAN_CURVATURES]()
    if worst > _CONVERGED_DEFECT:
        raise GeometryError(
            .not_converged,
            (
                t"uniformize_disk: not flat after {max_iterations} steps (an"
                t" angle defect of {worst})"
            ),
        )
    return flat^
