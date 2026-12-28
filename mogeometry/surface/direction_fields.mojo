# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# direction_fields.h and src/surface/direction_fields.cpp, with
# smallest_eigenvector_square from src/numerical/eigenproblem_solvers.cpp
# (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and
# the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Computes globally optimal direction fields on a triangle mesh, and the
indices of their singularities.

Knöppel, Crane, Pinkall, and Schröder's globally optimal direction
fields ("Globally Optimal Direction Fields", 2013): the smoothest
`n`-direction field on a surface, at vertices or in faces, free, aligned
to the boundary, or aligned to the principal curvature directions; and
the index of each singularity of a field.

An `n`-direction field (`n_sym` directions at each point, a quarter turn
apart for `n_sym = 4`) is stored by its `n`-th power: a unit vector
`u` in each vertex's (`halfedge_vectors_in_vertex`) or face's
(`halfedge_vectors_in_face`) tangent basis stands for the `n` directions
whose `n`-th power is `u`; take `u.pow(1.0 / n)` and its rotations by
`2 pi / n` for the directions themselves. The energy is the connection
Laplacian with each transport raised to the `n`-th power (cotan weights
at vertices, weight 1 across each interior edge in faces), shifted by
`1e-9` to make it definite:

- `compute_smoothest_vertex_direction_field()`,
  `compute_smoothest_face_direction_field()`: the eigenvector of the
  smallest eigenvalue of the energy against the Galerkin mass, by
  inverse iteration.
- `compute_smoothest_boundary_aligned_vertex_direction_field()`,
  `compute_smoothest_boundary_aligned_face_direction_field()`: the field
  fixed to the outward normal at the boundary (vertices on it, faces with
  an edge on it), and smoothest inside.
- `compute_curvature_aligned_vertex_direction_field()`,
  `compute_curvature_aligned_face_direction_field()`: the smoothest field
  pulled toward the principal curvature directions (`n_sym` 2 or 4).
- `compute_face_index()` (of a vertex field), `compute_vertex_index()`
  (of a face field): the number of turns the field makes around each
  face or vertex, curvature included; they sum to `n_sym` times the
  Euler characteristic on a closed surface.

The systems are complex, in real form (`ComplexTriplets`); the definite
ones are factored by molina's `SparseCholesky` when it succeeds, else
by `SparseLU` (`CholeskyOrLU`), and the boundary-aligned ones, which are
not symmetric, by `SparseLU`.

*Differences from geometry-central:* the inverse iteration starts from
molina's `probe_vector` instead of a random vector, so a smoothest field
is the same on every run (geometry-central's, converged, agrees with it
up to a global rotation: the eigenvector's phase). Invalid input raises:
`n_sym` below 1 (curvature alignment: other than 2 or 4, as
geometry-central), boundary alignment on a mesh without boundary.

*Where geometry-central is wrong:* its inverse iteration runs for 50
steps, which on most meshes leave it far from the eigenvector: each step
shrinks the error by the ratio of the two smallest eigenvalues, 0.6 to
0.98 on the test meshes (spot, bob, tori), so 50 steps leave between
1e-11 and 30% of the starting error. Here it runs until it converges (up
to 20000 steps).

Examples:

```mojo
var field = compute_smoothest_vertex_direction_field(geom, n_sym=4)
var index = compute_face_index(geom, field, n_sym=4)
var cross = compute_curvature_aligned_face_direction_field(geom, n_sym=4)
```
"""

from std.math import floor, sqrt

from molina import CSRMatrix, RealArray, real_vector
from molina.utils import probe_vector

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.embedded_geometry_interface import EmbeddedGeometry
from mogeometry.surface.extrinsic_geometry_interface import ExtrinsicGeometry
from mogeometry.surface.halfedge_element_types import FaceData, VertexData
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.utilities.linear_algebra_utilities import (
    CholeskyOrLU,
    ComplexTriplets,
    complexify,
)
from mogeometry.utilities.utilities import PI, regularize_angle
from mogeometry.utilities.vector2 import Vector2

comptime _SHIFT = 1e-9
"""Added to the energy's diagonal to make it definite."""
comptime _MAX_ITERATIONS = 20000
"""The most steps of inverse iteration."""


# ===----------------------------------------------------------------------=== #
# The energies
# ===----------------------------------------------------------------------=== #


def _check_n_sym(n_sym: Int, name: StaticString) raises GeometryError:
    """Raises if `n_sym` is below 1."""
    if n_sym < 1:
        raise GeometryError(
            .value, t"{name}: n_sym must be at least 1, not {n_sym}"
        )


def _vertex_energy(
    mut geom: Some[IntrinsicGeometry], n_sym: Int
) raises GeometryError -> ComplexTriplets:
    """Returns the vertex connection Laplacian of `n_sym`-th powers of the
    transports, shifted (geometry-central's
    `compute_vertex_connection_laplacian`).

    For each halfedge `ij`, its edge's cotan weight `w` is at `(i, i)` and
    `-w r^n` at `(i, j)`, for the transport `r` from `j` to `i`; `1e-9` is
    on the diagonal, last."""
    comptime Q = Quantity
    geom.require[Q.VERTEX_INDICES]()
    geom.require[Q.EDGE_COTAN_WEIGHTS]()
    geom.require[Q.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
    ref mesh = geom.mesh()
    ref index = geom.vertex_indices()
    ref weights = geom.edge_cotan_weights()
    ref transport = geom.transport_vectors_along_halfedge()
    var p = Float64(n_sym)
    var t = ComplexTriplets(capacity=2 * mesh.n_halfedges() + mesh.n_vertices())
    for he in mesh.halfedges():
        var i_tail = index[mesh.vertex(he)]
        var i_tip = index[mesh.tip_vertex(he)]
        var rot = transport[mesh.twin(he)].pow(p)
        var w = weights[mesh.edge(he)]
        t.add(i_tail, i_tail, w)
        t.add(i_tail, i_tip, rot * -w)
    for i in range(mesh.n_vertices()):
        t.add(i, i, _SHIFT)
    geom.unrequire[Q.VERTEX_INDICES]()
    geom.unrequire[Q.EDGE_COTAN_WEIGHTS]()
    geom.unrequire[Q.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
    return t^


def _face_energy(
    mut geom: Some[IntrinsicGeometry], n_sym: Int
) raises GeometryError -> ComplexTriplets:
    """Returns the face connection Laplacian of `n_sym`-th powers of the
    transports, shifted (geometry-central's
    `compute_face_connection_laplacian`).

    For each interior halfedge of face `i` across from face `j`, `-r^n` is
    at `(i, j)`, for the transport `r` from `j` to `i`; the number of such
    halfedges plus `1e-9` is at `(i, i)`."""
    comptime Q = Quantity
    geom.require[Q.FACE_INDICES]()
    geom.require[Q.TRANSPORT_VECTORS_ACROSS_HALFEDGE]()
    ref mesh = geom.mesh()
    ref index = geom.face_indices()
    ref transport = geom.transport_vectors_across_halfedge()
    var p = Float64(n_sym)
    var t = ComplexTriplets(capacity=4 * mesh.n_faces())
    for f in mesh.faces():
        var i = index[f]
        var diag = 0.0
        for he in mesh.adjacent_halfedges(f):
            var tw = mesh.twin(he)
            if mesh.is_interior(tw):
                var j = index[mesh.face(tw)]
                var rot = transport[tw].pow(p)
                t.add(i, j, -rot)
                diag += 1.0
        t.add(i, i, diag + _SHIFT)
    geom.unrequire[Q.FACE_INDICES]()
    geom.unrequire[Q.TRANSPORT_VECTORS_ACROSS_HALFEDGE]()
    return t^


def _mass_norm(x: RealArray, mass: CSRMatrix) raises GeometryError -> Float64:
    """Returns `sqrt(|x^H M x|)` (geometry-central's `norm(x, M)`)."""
    var mx = mass @ x
    var s = 0.0
    for k in range(x.size):
        # SAFETY: The product exists, so `mass` has `x.size` columns; it is
        # square (the callers' mass matrices are), so `mx` has `x.size` entries
        # too.
        s += x.unsafe_get(k) * mx.unsafe_get(k)
    return sqrt(abs(s))


def _divide(mut x: RealArray, s: Float64):
    """Divides `x` by `s` in place."""
    for k in range(x.size):
        # SAFETY: `k` runs over the entries of `x`.
        x.unsafe_set(k, x.unsafe_get(k) / s)


def _phase_change(x: RealArray, y: RealArray, my: RealArray) -> Vector2:
    """Returns the unit complex number `c` best taking `x` to `y`
    (`y ~ c x`): the phase of `<x, y>_M`, given `my = M y`."""
    var re = 0.0
    var im = 0.0
    for i in range(x.size // 2):
        # SAFETY: `2 i + 1 < x.size`, and `my` is as long as `x` (the caller
        # multiplies a solution of the same system).
        var xr = x.unsafe_get(2 * i)
        var xi = x.unsafe_get(2 * i + 1)
        var yr = my.unsafe_get(2 * i)
        var yi = my.unsafe_get(2 * i + 1)
        re += xr * yr + xi * yi
        im += xr * yi - xi * yr
    var c = Vector2(re, im)
    var a = c.norm()
    return c / a if a > 0 else Vector2(1.0, 0.0)


def _smallest_eigenvector(
    energy: CSRMatrix, mass: CSRMatrix
) raises GeometryError -> RealArray:
    """Returns the eigenvector of the eigenvalue of
    `energy x = lambda mass x` nearest 0, by inverse iteration.

    This is geometry-central's `smallest_eigenvector_square` (solve with
    `mass x`, normalize in the mass norm), run until it converges instead
    of for 50 steps.

    Each step shrinks the error by `lambda_1 / lambda_2`. The change `d`
    between steps (after removing the global rotation, which is free)
    estimates the error as `d r / (1 - r)` for the observed rate `r`; the
    iteration stops when that is below `1e-15`, when `d` stops shrinking
    below `1e-12` (rounding), or after 20000 steps (a gap under 0.2%,
    where the eigenvector is barely determined).

    molina's `eigsh` (shift-invert Lanczos at 0) converges in fewer
    steps but less accurately here: the `1e-9` shift makes the energy
    nearly singular on a surface with little holonomy, and shift-invert
    then loses the other components to rounding (on a flat torus its
    field was parallel to 1e-10, this iteration's to roundoff)."""
    var solver = CholeskyOrLU(energy, try_cholesky=True)
    var x = probe_vector(energy.nrows, 1)
    _divide(x, _mass_norm(x, mass))
    var previous = Float64.max
    for _ in range(_MAX_ITERATIONS):
        var y = solver.solve(mass @ x)
        _divide(y, _mass_norm(y, mass))
        var c = _phase_change(x, y, mass @ y)
        var z = real_vector(y.size)
        for i in range(y.size // 2):
            # SAFETY: `x`, `y`, and `z` have an entry per row of `energy`, and
            # `2 i + 1` is below that.
            var cx = c * Vector2(x.unsafe_get(2 * i), x.unsafe_get(2 * i + 1))
            z.unsafe_set(2 * i, y.unsafe_get(2 * i) - cx.x)
            z.unsafe_set(2 * i + 1, y.unsafe_get(2 * i + 1) - cx.y)
        var change = _mass_norm(z, mass)
        x = y^
        if previous < Float64.max:
            if change < previous:
                var r = change / previous
                if change * r / (1 - r) <= 1e-15:
                    break
            elif change < 1e-12:
                break
        previous = change
    return x^


def _unit_at(x: RealArray, i: Int) -> Vector2:
    """Returns complex entry `i` of `x` as a unit vector."""
    # SAFETY: The callers pass a dense element index, and a solution with two
    # entries per element.
    return Vector2(x.unsafe_get(2 * i), x.unsafe_get(2 * i + 1)).unit()


def _dirichlet(
    energy: ComplexTriplets,
    fixed: List[Bool],
    values: List[Vector2],
    mass: CSRMatrix,
) raises GeometryError -> RealArray:
    """Solves the energy with the entries fixed (`fixed`, by dense index)
    held at `values`, as geometry-central does.

    Each entry `(i, j)` with `i` free and `j` fixed is removed and moved
    to the right-hand side (`b_i -= A_ij values_j`); the fixed rows are
    kept, so the system is not symmetric; the right-hand side is `M b`."""
    var n = len(fixed)
    var kept = ComplexTriplets(capacity=len(energy))
    var b = List[Vector2](length=n, fill=Vector2.zero())
    for k in range(len(energy)):
        var i = energy.rows[k]
        var j = energy.cols[k]
        if not fixed[i] and fixed[j]:
            b[i] += -energy.values[k] * values[j]
        else:
            kept.add(i, j, energy.values[k])
    var b_real = real_vector(2 * n)
    for i in range(n):
        # SAFETY: `b_real` has `2 n` entries.
        b_real.unsafe_set(2 * i, b[i].x)
        b_real.unsafe_set(2 * i + 1, b[i].y)
    var lhs = kept.to_real(n, n)
    return CholeskyOrLU(lhs, try_cholesky=False).solve(mass @ b_real)


def _check_curvature_n_sym(n_sym: Int, name: StaticString) raises GeometryError:
    """Raises if `n_sym` is not 2 or 4."""
    if n_sym != 2 and n_sym != 4:
        raise GeometryError(
            .value,
            t"{name}: curvature alignment needs n_sym 2 or 4, not {n_sym}",
        )


def _as_n_directions(d: Vector2, n_sym: Int) -> Vector2:
    """Returns a principal direction (a 2-direction) as an
    `n_sym`-direction: itself for 2, squared for 4 (`std::pow(z, 2)`, one
    product)."""
    return d if n_sym == 2 else d * d


def _aligned(
    energy: ComplexTriplets, mass: CSRMatrix, target: List[Vector2]
) raises GeometryError -> RealArray:
    """Returns the solution of `E x = M d` for the target `d` scaled to
    unit mass norm (`lambda_t = 0` in geometry-central)."""
    var n = len(target)
    var d = real_vector(2 * n)
    for i in range(n):
        # SAFETY: `d` has `2 n` entries.
        d.unsafe_set(2 * i, target[i].x)
        d.unsafe_set(2 * i + 1, target[i].y)
    _divide(d, _mass_norm(d, mass))
    var lhs = energy.to_real(n, n)
    return CholeskyOrLU(lhs, try_cholesky=True).solve(mass @ d)


# ===----------------------------------------------------------------------=== #
# Smoothest fields
# ===----------------------------------------------------------------------=== #


def compute_smoothest_vertex_direction_field(
    mut geom: Some[IntrinsicGeometry], n_sym: Int = 1
) raises GeometryError -> VertexData[Vector2]:
    """Returns the smoothest unit `n_sym`-direction field at the vertices.

    The field is the eigenvector of the smallest eigenvalue of the vertex
    connection Laplacian (of `n_sym`-th powers) against the Galerkin
    mass.

    Args:
        geom: The geometry of a triangle mesh.
        n_sym: The number of directions (1 for a vector field, 2 for a
            line field, 4 for a cross field; defaults to 1).

    Returns:
        The field's `n_sym`-th power at each vertex, a unit vector in its
        tangent basis; determined up to a global rotation.

    Raises:
        GeometryError: If `n_sym` is below 1, or a face is not a triangle.
    """
    _check_n_sym(n_sym, "compute_smoothest_vertex_direction_field")
    comptime Q = Quantity
    var energy = _vertex_energy(geom, n_sym)
    geom.require[Q.VERTEX_INDICES]()
    geom.require[Q.VERTEX_GALERKIN_MASS_MATRIX]()
    var mass = complexify(geom.vertex_galerkin_mass_matrix())
    ref mesh = geom.mesh()
    var n = mesh.n_vertices()
    var x = _smallest_eigenvector(energy.to_real(n, n), mass)
    var out = VertexData[Vector2](mesh, Vector2.zero())
    for v in mesh.vertices():
        out[v] = _unit_at(x, geom.vertex_indices()[v])
    geom.unrequire[Q.VERTEX_INDICES]()
    geom.unrequire[Q.VERTEX_GALERKIN_MASS_MATRIX]()
    return out^


def compute_smoothest_face_direction_field(
    mut geom: Some[IntrinsicGeometry], n_sym: Int = 1
) raises GeometryError -> FaceData[Vector2]:
    """Returns the smoothest unit `n_sym`-direction field in the faces.

    The field is the eigenvector of the smallest eigenvalue of the face
    connection Laplacian (of `n_sym`-th powers) against the face areas.

    Args:
        geom: The geometry of a triangle mesh.
        n_sym: The number of directions (defaults to 1).

    Returns:
        The field's `n_sym`-th power in each face, a unit vector in its
        tangent basis; determined up to a global rotation.

    Raises:
        GeometryError: If `n_sym` is below 1, or a face is not a triangle.
    """
    _check_n_sym(n_sym, "compute_smoothest_face_direction_field")
    comptime Q = Quantity
    var energy = _face_energy(geom, n_sym)
    geom.require[Q.FACE_INDICES]()
    geom.require[Q.FACE_GALERKIN_MASS_MATRIX]()
    var mass = complexify(geom.face_galerkin_mass_matrix())
    ref mesh = geom.mesh()
    var n = mesh.n_faces()
    var x = _smallest_eigenvector(energy.to_real(n, n), mass)
    var out = FaceData[Vector2](mesh, Vector2.zero())
    for f in mesh.faces():
        out[f] = _unit_at(x, geom.face_indices()[f])
    geom.unrequire[Q.FACE_INDICES]()
    geom.unrequire[Q.FACE_GALERKIN_MASS_MATRIX]()
    return out^


def _check_boundary(
    mesh: ManifoldSurfaceMesh, name: StaticString
) raises GeometryError:
    """Raises if the mesh has no boundary."""
    if not mesh.has_boundary():
        raise GeometryError(
            .unsupported,
            t"{name}: boundary alignment on a mesh without boundary",
        )


def compute_smoothest_boundary_aligned_vertex_direction_field(
    mut geom: Some[IntrinsicGeometry], n_sym: Int = 1
) raises GeometryError -> VertexData[Vector2]:
    """Returns the smoothest unit `n_sym`-direction field at the vertices
    that is the outward normal at the boundary.

    At a boundary vertex the field is the normal to the average of its
    two boundary edges; the interior solves the vertex connection
    Laplacian with those values held fixed.

    Args:
        geom: The geometry of a triangle mesh with boundary.
        n_sym: The number of directions (defaults to 1).

    Returns:
        The field's `n_sym`-th power at each vertex, a unit vector in its
        tangent basis.

    Raises:
        GeometryError: If `n_sym` is below 1, the mesh has no boundary, or a
            face is not a triangle.
    """
    comptime name = "compute_smoothest_boundary_aligned_vertex_direction_field"
    _check_n_sym(n_sym, name)
    _check_boundary(geom.mesh(), name)
    comptime Q = Quantity
    var energy = _vertex_energy(geom, n_sym)
    geom.require[Q.VERTEX_INDICES]()
    geom.require[Q.VERTEX_GALERKIN_MASS_MATRIX]()
    geom.require[Q.HALFEDGE_VECTORS_IN_VERTEX]()
    ref mesh = geom.mesh()
    ref index = geom.vertex_indices()
    ref vectors = geom.halfedge_vectors_in_vertex()
    var n = mesh.n_vertices()
    var fixed = List[Bool](length=n, fill=False)
    var values = List[Vector2](length=n, fill=Vector2.zero())
    var p = Float64(n_sym)
    for v in mesh.vertices():
        if mesh.is_boundary(v):
            # the incoming and outgoing boundary edges
            var he_a = mesh.halfedge(v)
            var he_b = mesh.next(mesh.twin(he_a))
            var tangent = (-vectors[he_a] + vectors[he_b]).unit()
            var i = index[v]
            fixed[i] = True
            values[i] = tangent.rotate90().pow(p)
    var mass = complexify(geom.vertex_galerkin_mass_matrix())
    var x = _dirichlet(energy, fixed, values, mass)
    var out = VertexData[Vector2](mesh, Vector2.zero())
    for v in mesh.vertices():
        var i = index[v]
        out[v] = values[i] if fixed[i] else _unit_at(x, i)
    geom.unrequire[Q.VERTEX_INDICES]()
    geom.unrequire[Q.VERTEX_GALERKIN_MASS_MATRIX]()
    geom.unrequire[Q.HALFEDGE_VECTORS_IN_VERTEX]()
    return out^


def compute_smoothest_boundary_aligned_face_direction_field(
    mut geom: Some[IntrinsicGeometry], n_sym: Int = 1
) raises GeometryError -> FaceData[Vector2]:
    """Returns the smoothest unit `n_sym`-direction field in the faces
    that is the outward normal in faces on the boundary.

    A face with an edge on the boundary gets the normal to the sum of its
    boundary edges; the other faces solve the face connection Laplacian
    with those values held fixed.

    Args:
        geom: The geometry of a triangle mesh with boundary.
        n_sym: The number of directions (defaults to 1).

    Returns:
        The field's `n_sym`-th power in each face, a unit vector in its
        tangent basis.

    Raises:
        GeometryError: If `n_sym` is below 1, the mesh has no boundary, or a
            face is not a triangle.
    """
    comptime name = "compute_smoothest_boundary_aligned_face_direction_field"
    _check_n_sym(n_sym, name)
    _check_boundary(geom.mesh(), name)
    comptime Q = Quantity
    var energy = _face_energy(geom, n_sym)
    geom.require[Q.FACE_INDICES]()
    geom.require[Q.FACE_GALERKIN_MASS_MATRIX]()
    geom.require[Q.HALFEDGE_VECTORS_IN_FACE]()
    ref mesh = geom.mesh()
    ref index = geom.face_indices()
    ref vectors = geom.halfedge_vectors_in_face()
    var n = mesh.n_faces()
    var fixed = List[Bool](length=n, fill=False)
    var values = List[Vector2](length=n, fill=Vector2.zero())
    var p = Float64(n_sym)
    for f in mesh.faces():
        var on_boundary = False
        for e in mesh.adjacent_edges(f):
            if mesh.is_boundary(e):
                on_boundary = True
        if on_boundary:
            var b = Vector2.zero()
            for he in mesh.adjacent_halfedges(f):
                if mesh.is_boundary(mesh.edge(he)):
                    # negated, to point outward
                    b -= vectors[he].rotate90()
            var i = index[f]
            fixed[i] = True
            values[i] = b.unit().pow(p)
    var mass = complexify(geom.face_galerkin_mass_matrix())
    var x = _dirichlet(energy, fixed, values, mass)
    var out = FaceData[Vector2](mesh, Vector2.zero())
    for f in mesh.faces():
        var i = index[f]
        out[f] = values[i] if fixed[i] else _unit_at(x, i)
    geom.unrequire[Q.FACE_INDICES]()
    geom.unrequire[Q.FACE_GALERKIN_MASS_MATRIX]()
    geom.unrequire[Q.HALFEDGE_VECTORS_IN_FACE]()
    return out^


# ===----------------------------------------------------------------------=== #
# Curvature-aligned fields
# ===----------------------------------------------------------------------=== #


def compute_curvature_aligned_vertex_direction_field(
    mut geom: Some[ExtrinsicGeometry], n_sym: Int = 2
) raises GeometryError -> VertexData[Vector2]:
    """Returns a smooth unit `n_sym`-direction field at the vertices
    aligned to the principal curvature directions.

    The field is the solution of `E x = M d`, for the vertex connection
    Laplacian `E` and the principal directions `d` (as `n_sym`-directions,
    scaled to unit mass norm), so the field follows them where the
    curvature is anisotropic and is smooth elsewhere.

    Args:
        geom: The geometry of a triangle mesh (extrinsic: with principal
            curvatures).
        n_sym: 2 (a line field) or 4 (a cross field; defaults to 2).

    Returns:
        The field's `n_sym`-th power at each vertex, a unit vector in its
        tangent basis.

    Raises:
        GeometryError: If `n_sym` is not 2 or 4, or a face is not a triangle.
    """
    _check_curvature_n_sym(
        n_sym, "compute_curvature_aligned_vertex_direction_field"
    )
    comptime Q = Quantity
    var energy = _vertex_energy(geom, n_sym)
    geom.require[Q.VERTEX_INDICES]()
    geom.require[Q.VERTEX_PRINCIPAL_CURVATURE_DIRECTIONS]()
    geom.require[Q.VERTEX_GALERKIN_MASS_MATRIX]()
    ref mesh = geom.mesh()
    ref index = geom.vertex_indices()
    var target = List[Vector2](length=mesh.n_vertices(), fill=Vector2.zero())
    for v in mesh.vertices():
        target[index[v]] = _as_n_directions(
            geom.vertex_principal_curvature_directions()[v], n_sym
        )
    var mass = complexify(geom.vertex_galerkin_mass_matrix())
    var x = _aligned(energy, mass, target)
    var out = VertexData[Vector2](mesh, Vector2.zero())
    for v in mesh.vertices():
        out[v] = _unit_at(x, index[v])
    geom.unrequire[Q.VERTEX_INDICES]()
    geom.unrequire[Q.VERTEX_PRINCIPAL_CURVATURE_DIRECTIONS]()
    geom.unrequire[Q.VERTEX_GALERKIN_MASS_MATRIX]()
    return out^


def compute_curvature_aligned_face_direction_field(
    mut geom: Some[EmbeddedGeometry], n_sym: Int = 2
) raises GeometryError -> FaceData[Vector2]:
    """Returns a smooth unit `n_sym`-direction field in the faces aligned
    to the principal curvature directions.

    The field is computed as by
    `compute_curvature_aligned_vertex_direction_field()`, with the face
    connection Laplacian and each face's principal direction.

    Args:
        geom: The geometry of a triangle mesh (embedded: with face
            principal directions).
        n_sym: 2 (a line field) or 4 (a cross field; defaults to 2).

    Returns:
        The field's `n_sym`-th power in each face, a unit vector in its
        tangent basis.

    Raises:
        GeometryError: If `n_sym` is not 2 or 4, or a face is not a triangle.
    """
    _check_curvature_n_sym(
        n_sym, "compute_curvature_aligned_face_direction_field"
    )
    comptime Q = Quantity
    var energy = _face_energy(geom, n_sym)
    geom.require[Q.FACE_INDICES]()
    geom.require[Q.FACE_PRINCIPAL_CURVATURE_DIRECTIONS]()
    geom.require[Q.FACE_GALERKIN_MASS_MATRIX]()
    ref mesh = geom.mesh()
    ref index = geom.face_indices()
    var target = List[Vector2](length=mesh.n_faces(), fill=Vector2.zero())
    for f in mesh.faces():
        target[index[f]] = _as_n_directions(
            geom.face_principal_curvature_directions()[f], n_sym
        )
    var mass = complexify(geom.face_galerkin_mass_matrix())
    var x = _aligned(energy, mass, target)
    var out = FaceData[Vector2](mesh, Vector2.zero())
    for f in mesh.faces():
        out[f] = _unit_at(x, index[f])
    geom.unrequire[Q.FACE_INDICES]()
    geom.unrequire[Q.FACE_PRINCIPAL_CURVATURE_DIRECTIONS]()
    geom.unrequire[Q.FACE_GALERKIN_MASS_MATRIX]()
    return out^


# ===----------------------------------------------------------------------=== #
# Singularities
# ===----------------------------------------------------------------------=== #


def _turns(total: Float64) -> Int:
    """Returns `total / 2 pi` rounded half away from zero
    (`std::round`)."""
    var x = total / (2 * PI)
    if x >= 0:
        return Int(floor(x + 0.5))
    return -Int(floor(-x + 0.5))


def _angle_change(x0: Vector2, x1: Vector2, rot: Vector2) -> Float64:
    """Returns the angle from `rot x0` to `x1`, in `[-pi, pi)`."""
    return regularize_angle(x1.arg() - (rot * x0).arg() + PI) - PI


def compute_face_index(
    mut geom: Some[IntrinsicGeometry],
    field: VertexData[Vector2],
    n_sym: Int = 1,
) raises GeometryError -> FaceData[Int]:
    """Returns the index of a vertex `n_sym`-direction field in each face.

    The index is how many times the field's `n_sym`-th power turns going
    around the face, relative to parallel transport, plus `n_sym` times
    the face's curvature.

    Args:
        geom: The geometry of a triangle mesh.
        field: The field's `n_sym`-th power at each vertex, in its tangent
            basis (as the direction field functions return it).
        n_sym: The number of directions (defaults to 1).

    Returns:
        The index in each face, in units of `1 / n_sym` turn; nonzero at
        the field's singularities.

    Raises:
        GeometryError: If `n_sym` is below 1, a face is not a triangle, or
            `field` does not have a value per element of the mesh.
    """
    field._check_size(geom.mesh(), "compute_face_index")
    _check_n_sym(n_sym, "compute_face_index")
    comptime Q = Quantity
    geom.require[Q.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
    geom.require[Q.FACE_GAUSSIAN_CURVATURES]()
    ref mesh = geom.mesh()
    ref transport = geom.transport_vectors_along_halfedge()
    var p = Float64(n_sym)
    var out = FaceData[Int](mesh, 0)
    for f in mesh.faces():
        var total = geom.face_gaussian_curvatures()[f] * p
        for he in mesh.adjacent_halfedges(f):
            if mesh.is_interior(mesh.twin(he)):
                total += _angle_change(
                    field[mesh.vertex(he)],
                    field[mesh.tip_vertex(he)],
                    transport[he].pow(p),
                )
        out[f] = _turns(total)
    geom.unrequire[Q.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
    geom.unrequire[Q.FACE_GAUSSIAN_CURVATURES]()
    return out^


def compute_vertex_index(
    mut geom: Some[IntrinsicGeometry],
    field: FaceData[Vector2],
    n_sym: Int = 1,
) raises GeometryError -> VertexData[Int]:
    """Returns the index of a face `n_sym`-direction field at each vertex.

    The index is how many times the field's `n_sym`-th power turns going
    around the vertex, relative to parallel transport, plus `n_sym` times
    the vertex's angle defect.

    Args:
        geom: The geometry of a triangle mesh.
        field: The field's `n_sym`-th power in each face, in its tangent
            basis.
        n_sym: The number of directions (defaults to 1).

    Returns:
        The index at each vertex, in units of `1 / n_sym` turn; at a
        boundary vertex, from its angle defect alone (as
        geometry-central).

    Raises:
        GeometryError: If `n_sym` is below 1, a face is not a triangle, or
            `field` does not have a value per element of the mesh.
    """
    field._check_size(geom.mesh(), "compute_vertex_index")
    _check_n_sym(n_sym, "compute_vertex_index")
    comptime Q = Quantity
    geom.require[Q.TRANSPORT_VECTORS_ACROSS_HALFEDGE]()
    geom.require[Q.VERTEX_GAUSSIAN_CURVATURES]()
    ref mesh = geom.mesh()
    ref transport = geom.transport_vectors_across_halfedge()
    var p = Float64(n_sym)
    var out = VertexData[Int](mesh, 0)
    for v in mesh.vertices():
        var total = geom.vertex_gaussian_curvatures()[v] * p
        if not mesh.is_boundary(v):
            for he in mesh.incoming_halfedges(v):
                total += _angle_change(
                    field[mesh.face(he)],
                    field[mesh.face(mesh.twin(he))],
                    transport[he].pow(p),
                )
        out[v] = _turns(total)
    geom.unrequire[Q.TRANSPORT_VECTORS_ACROSS_HALFEDGE]()
    geom.unrequire[Q.VERTEX_GAUSSIAN_CURVATURES]()
    return out^
