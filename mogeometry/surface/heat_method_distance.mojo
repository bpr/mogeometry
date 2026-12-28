# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# heat_method_distance.h and src/surface/heat_method_distance.cpp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Computes geodesic distance on a triangle mesh by the heat method.

Crane, Weischedel, and Wardetzky's heat method ("Geodesics in Heat",
2013; "The Heat Method for Distance Computation", 2017): heat flowed from
the sources for a short time `t` has a gradient pointing away from them;
normalizing it gives the gradient of the distance, which a Poisson solve
integrates. `HeatMethodDistanceSolver` factors the two systems once
(the heat operator `M + t L` and the shifted Laplacian `L + 1e-6 I`,
with molina's `SparseCholesky`, both under one AMD ordering, since
their patterns are the same), so each distance costs two triangular
solves and a pass over the faces; `heat_method_distance()` is a one-off.

The time is `t_coef` times the mean edge length squared; larger values
give smoother, less accurate distances. With `use_robust_laplacian`,
the systems are built on an intrinsic Delaunay triangulation of the
mollified edge lengths (Sharp and Crane, "A Laplacian for Nonmanifold
Triangle Meshes", 2020), which keeps the method accurate on meshes with
poor triangles. Distances are shifted so that the sources sit at zero
(a source inside a face at the distance its face's vertices have from
it in the plane of the face).

*Differences from geometry-central:* the solver copies what each solve
needs (the per-face vectors and cotan weights of the geometry it was
built from) instead of keeping a reference to the geometry, so
`compute_distance()` takes the geometry (for its edge lengths, to place
the sources), and `compute_distance_rhs()` takes nothing but the
right-hand side. Its geometry must be the one the solver was built
from, unchanged since. A solver can also be built on a tufted cover
(`tufted_laplacian`), on the vertices it covers, as the point cloud heat
solver does; its Laplacian is then the cover's `laplacian()`, assembled
on those vertices from the cover's edges, which is the cover's cotan
Laplacian folded onto them to roundoff (and 3 to 4 times cheaper than
building and folding that on a point cloud's cover). The robust Laplacian works
on meshes with boundary, where geometry-central's `flip_to_delaunay` throws (see
`simple_idt`).

Examples:

```mojo
var solver = HeatMethodDistanceSolver(geom)
var d = solver.compute_distance(geom, v)  # from a vertex
var d2 = solver.compute_distance(geom, [v, w])  # from the nearer
var p = SurfacePoint(f, Vector3(0.2, 0.3, 0.5))
var d3 = solver.compute_distance(geom, p)  # from a point
var d4 = heat_method_distance(geom, v)  # one-off
```
"""

from std.math import sqrt

from molina import (
    CSRMatrix,
    RealArray,
    SparseCholesky,
    amd_ordering,
    real_vector,
)

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.edge_length_geometry import EdgeLengthGeometry
from mogeometry.surface.halfedge_element_types import Vertex, VertexData
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.intrinsic_mollification import mollify_intrinsic
from mogeometry.surface.simple_idt import flip_to_delaunay
from mogeometry.surface.surface_point import SurfacePoint, _check_point
from mogeometry.surface.tufted_laplacian import TuftedCover
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


def heat_method_distance(
    mut geom: Some[IntrinsicGeometry], v: Vertex
) raises GeometryError -> VertexData[Float64]:
    """Returns the geodesic distance from one vertex, by the heat method
    with the default options (one solver, used once).

    Args:
        geom: The geometry of a triangle mesh.
        v: The source vertex.

    Returns:
        The distance at each vertex.

    Raises:
        GeometryError: If a face is not a triangle, or a system does not factor.
    """
    var solver = HeatMethodDistanceSolver(geom)
    return solver.compute_distance(geom, v)


@fieldwise_init
struct _Systems(Movable):
    """Holds what the solver keeps from the geometry it is built on."""

    var short_time: Float64
    """The time heat flows for."""
    var heat: SparseCholesky
    """`M + t L`."""
    var poisson: SparseCholesky
    """`L + 1e-6 I`."""
    var tails: List[Int]
    """For each face (in mesh order) and each of its halfedges, the dense
    index of the halfedge's tail."""
    var vectors: List[Vector2]
    """The halfedge vectors in face, in the same order."""
    var cotans: List[Float64]
    """The halfedge cotan weights, in the same order."""


def _systems(
    mut geom: Some[IntrinsicGeometry],
    t_coef: Float64,
    parents: List[Int] = List[Int](),
    n_parents: Int = 0,
    var laplacian: Optional[CSRMatrix] = None,
    var mass: Optional[CSRMatrix] = None,
) raises GeometryError -> _Systems:
    """Factors the heat and Poisson systems of a geometry and copies its
    per-face data. With `parents` (a tufted cover's `vertex_parents`), the
    face data are folded onto the `n_parents` vertices the cover's
    vertices copy, the Laplacian is `laplacian` (the cover's
    `laplacian()`, assembled on them from its edges), or, if that is not
    given, the cotan Laplacian folded, and the mass matrix is `mass` (the
    cover's `vertex_lumped_mass_matrix()`), or, if that is not given, the
    lumped mass matrix folded."""
    comptime Q = Quantity
    ref mesh = geom.mesh()

    geom.require[Q.EDGE_LENGTHS]()
    var mean_edge_length = 0.0
    for e in mesh.edges():
        mean_edge_length += geom.edge_lengths()[e]
    mean_edge_length /= Float64(mesh.n_edges())
    var short_time = t_coef * mean_edge_length * mean_edge_length

    var folded = len(parents) > 0
    var n = n_parents if folded else mesh.n_vertices()
    var m: CSRMatrix
    if mass:
        m = mass.take()
        _check_square(m, n, "mass matrix")
    else:
        geom.require[Q.VERTEX_LUMPED_MASS_MATRIX]()
        m = _fold(geom.vertex_lumped_mass_matrix(), parents, n)
        geom.unrequire[Q.VERTEX_LUMPED_MASS_MATRIX]()
    var l: CSRMatrix
    if laplacian:
        l = laplacian.take()
        _check_square(l, n, "Laplacian")
    else:
        geom.require[Q.COTAN_LAPLACIAN]()
        l = _fold(geom.cotan_laplacian(), parents, n)
        geom.unrequire[Q.COTAN_LAPLACIAN]()
    var heat_matrix = m + l * short_time
    # The two systems have the same pattern (the mass is diagonal and the
    # Laplacian's diagonal is stored), and AMD reads only the pattern and
    # which diagonal entries are zero, so one ordering serves both: the
    # same permutation AMD would give the second, at half the cost.
    var perm = amd_ordering(heat_matrix)
    var heat = SparseCholesky(heat_matrix, perm=perm.copy())
    # L is only semidefinite; the shift makes it definite (geometry-central
    # does the same for Eigen's Cholesky)
    var poisson = SparseCholesky(l + CSRMatrix.identity(n) * 1e-6, perm=perm^)

    # each face's tails, halfedge vectors, and cotan weights, in the order
    # of its halfedges, for the divergence
    geom.require[Q.VERTEX_INDICES]()
    geom.require[Q.HALFEDGE_VECTORS_IN_FACE]()
    geom.require[Q.HALFEDGE_COTAN_WEIGHTS]()
    ref index = geom.vertex_indices()
    ref vectors = geom.halfedge_vectors_in_face()
    ref cotans = geom.halfedge_cotan_weights()
    var n_slots = 3 * mesh.n_faces()
    var out = _Systems(
        short_time,
        heat^,
        poisson^,
        List[Int](capacity=n_slots),
        List[Vector2](capacity=n_slots),
        List[Float64](capacity=n_slots),
    )
    for f in mesh.faces():
        for he in mesh.adjacent_halfedges(f):
            var tail = index[mesh.vertex(he)]
            out.tails.append(parents[tail] if folded else tail)
            out.vectors.append(vectors[he])
            out.cotans.append(cotans[he])

    geom.unrequire[Q.EDGE_LENGTHS]()
    geom.unrequire[Q.VERTEX_INDICES]()
    geom.unrequire[Q.HALFEDGE_VECTORS_IN_FACE]()
    geom.unrequire[Q.HALFEDGE_COTAN_WEIGHTS]()
    return out^


def _check_square(
    a: CSRMatrix, n: Int, what: StaticString
) raises GeometryError:
    """Raises unless `a` is `n x n`."""
    if a.shape()[0] != n or a.shape()[1] != n:
        raise GeometryError(
            .shape,
            (
                t"HeatMethodDistanceSolver: expected a {n} x {n} {what}, found"
                t" {a.shape()[0]} x {a.shape()[1]}"
            ),
        )


def _fold(
    matrix: CSRMatrix, parents: List[Int], n: Int
) raises GeometryError -> CSRMatrix:
    """Returns `matrix` with each row and column index replaced by its
    parent (entries summed), or a copy if `parents` is empty."""
    if len(parents) == 0:
        return matrix.copy()
    var coo = matrix.to_coo()
    for k in range(len(coo.rows)):
        coo.rows[k] = parents[coo.rows[k]]
        coo.cols[k] = parents[coo.cols[k]]
    return CSRMatrix.from_coo(n, n, coo.rows, coo.cols, coo.values)


def _bary_distance(b1: Vector3, b2: Vector3, lengths: Vector3) -> Float64:
    """Returns the distance between two points of a triangle given by
    barycentric coordinates, from its edge lengths (Schindler and Chen,
    "Barycentric Coordinates in Olympiad Geometry", 2012, 3.2)."""
    var b = b2 - b1
    var d2 = 0.0
    for i in range(3):
        d2 += lengths[i] * lengths[i] * b[i] * b[(i + 1) % 3]
    if not (d2 <= 0.0):
        d2 = 0.0  # so that the square root succeeds
    return sqrt(-d2)


struct HeatMethodDistanceSolver(Movable):
    """Solves for geodesic distance by the heat method, with the two linear
    systems factored once for repeated solves.

    This is geometry-central's `HeatMethodDistanceSolver`.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var t_coef: Float64
    """The time step, as a multiple of the mean edge length squared."""
    var use_robust_laplacian: Bool
    """Whether the systems are built on the intrinsic Delaunay
    triangulation of the mollified lengths."""
    var short_time: Float64
    """The time heat flows for: `t_coef * mean_edge_length^2`."""
    var _n_vertices: Int
    """The number of vertices of the mesh the solver was built on."""
    var _s: _Systems
    """The factored systems and the per-face data."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self,
        mut geom: Some[IntrinsicGeometry],
        t_coef: Float64 = 1.0,
        use_robust_laplacian: Bool = False,
    ) raises GeometryError:
        """Builds and factors the heat and Poisson systems.

        Args:
            geom: The geometry of a triangle mesh (its quantities are
                required and unrequired; the solver keeps no reference).
            t_coef: The time step, as a multiple of the mean edge length
                squared (defaults to 1).
            use_robust_laplacian: Build the systems on the intrinsic
                Delaunay triangulation of the edge lengths mollified by
                1e-5 of the mean edge length (defaults to False).

        Raises:
            GeometryError: If a face is not a triangle, or a system does not
                factor.
        """
        var systems: _Systems
        if use_robust_laplacian:
            geom.require[Quantity.EDGE_LENGTHS]()
            var mesh = geom.mesh().copy()
            var lengths = geom.edge_lengths().copy()
            geom.unrequire[Quantity.EDGE_LENGTHS]()
            mollify_intrinsic(mesh, lengths, 1e-5)
            _ = flip_to_delaunay(mesh, lengths)
            var robust = EdgeLengthGeometry(mesh^, lengths^)
            systems = _systems(robust, t_coef)
        else:
            systems = _systems(geom, t_coef)
        self.t_coef = t_coef
        self.use_robust_laplacian = use_robust_laplacian
        self.short_time = systems.short_time
        self._n_vertices = geom.mesh().n_vertices()
        self._s = systems^

    def __init__(
        out self,
        mut cover: TuftedCover,
        t_coef: Float64 = 1.0,
        *,
        var laplacian: Optional[CSRMatrix] = None,
    ) raises GeometryError:
        """Builds and factors the heat and Poisson systems of a tufted
        cover, on the vertices it covers: the cover's mass matrix folded
        onto them (`cover.vertex_lumped_mass_matrix()`, summed from its
        dual areas), its Laplacian assembled on them from its edges
        (`cover.laplacian()`), and its faces' gradients and divergences
        read and written at the vertices their corners copy
        (geometry-central runs its solver on the cover itself, whose
        vertices are the input's, with the cover's own Laplacian: the
        same matrix, folded, to roundoff).

        Args:
            cover: The tufted cover (its quantities are required and
                unrequired).
            t_coef: The time step, as a multiple of the cover's mean edge
                length squared (defaults to 1).
            laplacian: `cover.laplacian()`, if it is already at hand (a
                point cloud's `laplacian()`); computed if not given.

        Raises:
            GeometryError: If a system does not factor, or `laplacian` is not
                `n_input_vertices` square.
        """
        if not laplacian:
            laplacian = cover.laplacian()
        var mass = cover.vertex_lumped_mass_matrix()
        var systems = _systems(
            cover.geometry,
            t_coef,
            cover.vertex_parents,
            cover.n_input_vertices,
            laplacian^,
            mass^,
        )
        self.t_coef = t_coef
        self.use_robust_laplacian = False
        self.short_time = systems.short_time
        self._n_vertices = cover.n_input_vertices
        self._s = systems^

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def compute_distance(
        self, mut geom: Some[IntrinsicGeometry], source: Vertex
    ) raises GeometryError -> VertexData[Float64]:
        """Returns the distance from a vertex.

        Args:
            geom: The geometry the solver was built from.
            source: The source vertex.

        Returns:
            The distance at each vertex (0 at the source).

        Raises:
            GeometryError: If the geometry has another number of vertices, or a
                source is not a vertex of the mesh (out of range or deleted).
        """
        return self.compute_distance(geom, [SurfacePoint(source)])

    def compute_distance(
        self, mut geom: Some[IntrinsicGeometry], sources: List[Vertex]
    ) raises GeometryError -> VertexData[Float64]:
        """Returns the distance from the nearest of several vertices.

        Args:
            geom: The geometry the solver was built from.
            sources: The source vertices.

        Returns:
            The distance at each vertex.

        Raises:
            GeometryError: If the geometry has another number of vertices, or a
                source is not a vertex of the mesh (out of range or deleted).
        """
        var points = List[SurfacePoint](capacity=len(sources))
        for v in sources:
            points.append(SurfacePoint(v))
        return self.compute_distance(geom, points)

    def compute_distance(
        self, mut geom: Some[IntrinsicGeometry], source: SurfacePoint
    ) raises GeometryError -> VertexData[Float64]:
        """Returns the distance from a point on the surface.

        Args:
            geom: The geometry the solver was built from.
            source: The source point.

        Returns:
            The distance at each vertex.

        Raises:
            GeometryError: If the geometry has another number of vertices, or a
                source is at an element the mesh does not have (out of range or
                deleted).
        """
        return self.compute_distance(geom, [source])

    def compute_distance(
        self, mut geom: Some[IntrinsicGeometry], sources: List[SurfacePoint]
    ) raises GeometryError -> VertexData[Float64]:
        """Returns the distance from the nearest of several points on the
        surface.

        Heat starts at each point's face's vertices, in proportion to its
        barycentric coordinates; the result is shifted so that the
        sources' vertices are, on average (weighted alike), at their
        distance from the source in its face.

        Args:
            geom: The geometry the solver was built from.
            sources: The source points.

        Returns:
            The distance at each vertex.

        Raises:
            GeometryError: If the geometry has another number of vertices, or a
                source is at an element the mesh does not have (out of range or
                deleted).
        """
        comptime Q = Quantity
        ref mesh = geom.mesh()
        if mesh.n_vertices() != self._n_vertices:
            raise GeometryError(
                .mismatch,
                (
                    t"HeatMethodDistanceSolver: built on {self._n_vertices}"
                    t" vertices, given a geometry with {mesh.n_vertices()}"
                ),
            )
        for ref p in sources:
            _check_point(mesh, p, "HeatMethodDistanceSolver.compute_distance")
        geom.require[Q.EDGE_LENGTHS]()
        geom.require[Q.VERTEX_INDICES]()
        ref lengths = geom.edge_lengths()
        ref index = geom.vertex_indices()

        var rhs = real_vector(self._n_vertices)
        # SAFETY: `rhs` has an entry per vertex of the mesh (the counts were
        # compared above), and `index` numbers the vertices of a face, which
        # are live, `[0, n)`.
        for p in sources:
            var fp = p.in_some_face(mesh)
            var he = mesh.halfedge(fp.face)
            for k in range(3):
                var i = index[mesh.vertex(he)]
                rhs.unsafe_set(i, rhs.unsafe_get(i) + fp.face_coords[k])
                he = mesh.next(he)

        var dist = self.compute_distance_rhs(rhs)

        # shift the distance so that the sources sit at zero
        var diff_at_source = 0.0
        var weight_sum = 0.0
        for p in sources:
            var fp = p.in_some_face(mesh)
            var he0 = mesh.halfedge(fp.face)
            var he1 = mesh.next(he0)
            var face_lengths = Vector3(
                lengths[mesh.edge(he0)],
                lengths[mesh.edge(he1)],
                lengths[mesh.edge(mesh.next(he1))],
            )
            var i = 0
            for he in mesh.adjacent_halfedges(fp.face):
                var target = Vector3.zero()
                target[i] = 1.0
                var expected = _bary_distance(
                    fp.face_coords, target, face_lengths
                )
                # SAFETY: `dist` is as long as `rhs`, and `he` is in a face, so
                # its vertex is live and has a dense index.
                var actual = dist.unsafe_get(index[mesh.vertex(he)])
                var w = fp.face_coords[i]
                diff_at_source += (actual - expected) * w
                weight_sum += w
                i += 1
        diff_at_source /= weight_sum
        var shift = -diff_at_source

        var out = VertexData[Float64](mesh, 0.0)
        for v in mesh.vertices():
            # SAFETY: `dist` has an entry per vertex, and `v` is live, so it
            # has a dense index.
            out[v] = dist.unsafe_get(index[v]) + shift
        geom.unrequire[Q.EDGE_LENGTHS]()
        geom.unrequire[Q.VERTEX_INDICES]()
        return out^

    def n_vertices(self) -> Int:
        """Returns the number of vertices the systems are on.

        Returns:
            The count.
        """
        return self._n_vertices

    def heat_solve(self, rhs: RealArray) raises GeometryError -> RealArray:
        """Solves the heat system `(M + t L) u = rhs` (geometry-central's
        `heatSolver->solve`).

        Args:
            rhs: The right-hand side, by dense vertex index.

        Returns:
            The solution.

        Raises:
            GeometryError: If `rhs` has the wrong length.
        """
        self._check_length(rhs)
        return self._s.heat.solve(rhs)

    def poisson_solve(self, rhs: RealArray) raises GeometryError -> RealArray:
        """Solves the Poisson system `(L + 1e-6 I) u = rhs`
        (geometry-central's `poissonSolver->solve`).

        Args:
            rhs: The right-hand side, by dense vertex index.

        Returns:
            The solution.

        Raises:
            GeometryError: If `rhs` has the wrong length.
        """
        self._check_length(rhs)
        return self._s.poisson.solve(rhs)

    def _check_length(self, rhs: RealArray) raises GeometryError:
        if len(rhs) != self._n_vertices:
            raise GeometryError(
                .shape,
                (
                    t"HeatMethodDistanceSolver: {len(rhs)} values for"
                    t" {self._n_vertices} vertices"
                ),
            )

    def compute_distance_rhs(
        self, rhs: RealArray
    ) raises GeometryError -> RealArray:
        """Returns the distance from heat placed by hand.

        Flows `rhs` (by dense vertex index) for the solver's time,
        normalizes its gradient in each face, and integrates it. The
        result is not shifted: the distance is defined up to a constant,
        here the one `L + 1e-6 I` picks.

        Args:
            rhs: The initial heat at each vertex.

        Returns:
            The unshifted distance at each vertex.

        Raises:
            GeometryError: If `rhs` has the wrong length.
        """
        if len(rhs) != self._n_vertices:
            raise GeometryError(
                .shape,
                (
                    t"HeatMethodDistanceSolver: {len(rhs)} values for"
                    t" {self._n_vertices} vertices"
                ),
            )
        var heat = self._s.heat.solve(rhs)

        # normalize the gradient in each face and take its divergence
        var div = real_vector(self._n_vertices)
        # SAFETY: `heat` and `div` have `_n_vertices` entries, and `tails`
        # holds dense vertex indices of the mesh the solver was built on, or
        # parents below its vertex count
        # (`TuftedCover.vertex_lumped_mass_matrix()` checked them).
        for k in range(0, len(self._s.tails), 3):
            var grad = Vector2(0.0, 0.0)  # its length does not matter
            for j in range(3):
                var e_perp = self._s.vectors[k + (j + 1) % 3].rotate90()
                grad += e_perp * heat.unsafe_get(self._s.tails[k + j])
            grad = grad.normalize_cutoff()
            for j in range(3):
                var val = self._s.cotans[k + j] * self._s.vectors[k + j].dot(
                    grad
                )
                var tail = self._s.tails[k + j]
                var tip = self._s.tails[k + (j + 1) % 3]
                div.unsafe_set(tail, div.unsafe_get(tail) + val)
                div.unsafe_set(tip, div.unsafe_get(tip) - val)

        return self._s.poisson.solve(div)
