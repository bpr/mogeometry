# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/pointcloud/
# point_cloud_heat_solver.h and src/pointcloud/point_cloud_heat_solver.cpp
# (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and
# the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Computes geodesic distance, scalar extension, parallel transport, the
log map, and signed distance on a point cloud, by the heat method.

Every query runs on the point cloud's tufted triangulation
(`PointQuantity.TUFTED_TRIANGULATION`): distance is the mesh heat method
on it (`HeatMethodDistanceSolver`, built on the cover and folded onto
the points, with the cloud's `laplacian()`, which it requires), scalar extension
two heat solves, transport the vector heat method with the point cloud's
connection Laplacian (Sharp, Soliman, and Crane, "The Vector Heat Method",
2019), the log map the transport of the source's neighbors' directions times the
distance, and signed distance the heat method for generalized signed distance
(Feng and Crane, "A Heat Method for Generalized Signed Distance", 2024) with
curves through points. The time is `t_coef` times the cover's mean edge length
squared. The solver factors each system the first time a query needs it.

*Differences from geometry-central:*

- Queries take the geometry (the one the solver was built from,
  checked by its number of points); the solver keeps no reference.
- Sources are lists (`extend_scalars(geom, points, values)`) rather than
  lists of tuples.
- Signed distance: each curve node's source vector sums the normals of
  the curve's segments at it (geometry-central assigns them, so a node
  keeps only its later segment's, while its normal-preserving
  constraint sums both); the soft zero-set constraint holds every node
  of each curve (geometry-central's skips the first node); and the
  `MULTIPLE` systems, whose constants are in their null space (their
  constraints are differences), and any system with a component of the
  cloud no constraint touches, are grounded (one point per such
  component held at zero, the right-hand side's mean removed), as the
  mesh signed heat port does. The `MULTIPLE` result is then shifted to
  mean zero along the curves, as the unconstrained one is
  (geometry-central's is whatever its LU makes of a singular system, or
  a throw).
- A face of the tufted cover whose averaged field vanishes contributes
  no divergence (geometry-central's normalization makes it NaN).

Examples:

```mojo
var solver = PointCloudHeatSolver(geom)
var source = geom.cloud().point(7)
var dist = solver.compute_distance(geom, source)
var logmap = solver.compute_log_map(geom, source)
```
"""


from molina import CSRMatrix, RealArray, SparseCholesky, SparseLU, real_vector

from mogeometry.errors import GeometryError
from mogeometry.pointcloud.point_cloud import Point, PointData
from mogeometry.pointcloud.point_position_geometry import (
    PointPositionGeometry,
    PointQuantity,
)
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.heat_method_distance import HeatMethodDistanceSolver
from mogeometry.surface.signed_heat_method import (
    LevelSetConstraint,
    SignedHeatOptions,
)
from mogeometry.utilities.disjoint_sets import DisjointSets
from mogeometry.utilities.element import _check_element
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


struct PointCloudHeatSolver(Movable):
    """Solves heat-method problems on a point cloud's tufted
    triangulation (geometry-central's `PointCloudHeatSolver`)."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var t_coef: Float64
    """The time step, as a multiple of the mean edge length squared."""
    var short_time: Float64
    """The time heat flows for: `t_coef * mean_edge_length^2`, over the
    tufted cover's edges."""
    var _n: Int
    """The number of points."""
    var _heat: List[HeatMethodDistanceSolver]
    """The scalar heat and Poisson systems, once built."""
    var _vector: List[SparseCholesky]
    """The vector heat system `M + t L_conn`, once built."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self, mut geom: PointPositionGeometry, t_coef: Float64 = 1.0
    ) raises GeometryError:
        """Builds the tufted triangulation, if needed, and sets the time
        step.

        Args:
            geom: The cloud's geometry (its quantities are required and
                unrequired).
            t_coef: The time step, as a multiple of the mean edge length
                squared (defaults to 1).

        Raises:
            GeometryError: If the tufted triangulation cannot be built.
        """
        geom.require[PointQuantity.TUFTED_TRIANGULATION]()
        ref cover = geom.tufted_cover()
        cover.geometry.require[Quantity.EDGE_LENGTHS]()
        var mean = 0.0
        for e in cover.geometry.mesh().edges():
            mean += cover.geometry.edge_lengths()[e]
        mean /= Float64(cover.geometry.mesh().n_edges())
        cover.geometry.unrequire[Quantity.EDGE_LENGTHS]()
        geom.unrequire[PointQuantity.TUFTED_TRIANGULATION]()
        self.t_coef = t_coef
        self.short_time = t_coef * mean * mean
        self._n = geom.cloud().n_points()
        self._heat = List[HeatMethodDistanceSolver]()
        self._vector = List[SparseCholesky]()

    # ===------------------------------------------------------------------=== #
    # Systems
    # ===------------------------------------------------------------------=== #

    def _check(self, geom: PointPositionGeometry) raises GeometryError:
        if geom.cloud().n_points() != self._n:
            raise GeometryError(
                .mismatch,
                (
                    t"PointCloudHeatSolver: built on {self._n} points, given a"
                    t" geometry with {geom.cloud().n_points()}"
                ),
            )

    def _ensure_heat(
        mut self, mut geom: PointPositionGeometry
    ) raises GeometryError:
        if len(self._heat) > 0:
            return
        geom.require[PointQuantity.TUFTED_TRIANGULATION]()
        # the cloud's Laplacian, which the cloud keeps: built once for
        # both, and the solver's is the one `geom.laplacian()` returns
        geom.require[PointQuantity.LAPLACIAN]()
        self._heat.append(
            HeatMethodDistanceSolver(
                geom.tufted_cover(),
                self.t_coef,
                laplacian=geom.laplacian().copy(),
            )
        )
        geom.unrequire[PointQuantity.LAPLACIAN]()
        geom.unrequire[PointQuantity.TUFTED_TRIANGULATION]()

    def _ensure_vector(
        mut self, mut geom: PointPositionGeometry
    ) raises GeometryError:
        if len(self._vector) > 0:
            return
        self._vector.append(SparseCholesky(self._vector_operator(geom)))

    def _vector_operator(
        self, mut geom: PointPositionGeometry
    ) raises GeometryError -> CSRMatrix:
        """Returns `M + t L_conn` in real form."""
        geom.require[PointQuantity.TUFTED_TRIANGULATION]()
        geom.require[PointQuantity.CONNECTION_LAPLACIAN]()
        var m = geom.tufted_cover().vertex_lumped_mass_matrix()
        var d = m.diagonal()
        var mass2 = List[Float64](capacity=2 * self._n)
        for i in range(self._n):
            # SAFETY: the mass matrix, and so its diagonal, has a row per point,
            # and `_check()` found the cloud to have `_n` points.
            mass2.append(d.unsafe_get(i))
            mass2.append(d.unsafe_get(i))
        var op = CSRMatrix.diag(mass2) + geom.connection_laplacian() * (
            self.short_time
        )
        geom.unrequire[PointQuantity.CONNECTION_LAPLACIAN]()
        geom.unrequire[PointQuantity.TUFTED_TRIANGULATION]()
        return op^

    # ===------------------------------------------------------------------=== #
    # Distance and scalar extension
    # ===------------------------------------------------------------------=== #

    def compute_distance(
        mut self, mut geom: PointPositionGeometry, source: Point
    ) raises GeometryError -> PointData[Float64]:
        """Returns the geodesic distance from a point.

        Args:
            geom: The geometry the solver was built from.
            source: The source point.

        Returns:
            The distance at each point (0 at the source).

        Raises:
            GeometryError: If the geometry has another number of points, a
                system does not factor, or a source is not a point of the cloud.
        """
        return self.compute_distance(geom, [source])

    def compute_distance(
        mut self, mut geom: PointPositionGeometry, sources: List[Point]
    ) raises GeometryError -> PointData[Float64]:
        """Returns the geodesic distance from the nearest of several points.

        Heat starts at the sources, and the result is shifted so that
        their mean is zero.

        Args:
            geom: The geometry the solver was built from.
            sources: The source points.

        Returns:
            The distance at each point.

        Raises:
            GeometryError: If the geometry has another number of points, there
                are no sources, a system does not factor, or a source is not a
                point of the cloud.
        """
        self._check(geom)
        if len(sources) == 0:
            raise GeometryError(
                .value, "PointCloudHeatSolver: must have at least one source"
            )
        for p in sources:
            _check_element(
                geom.cloud(), p, "PointCloudHeatSolver.compute_distance"
            )
        self._ensure_heat(geom)
        var rhs = real_vector(self._n)
        # SAFETY: `rhs` and `dist` have an entry per point, and the sources are
        # points of the cloud (checked above).
        for p in sources:
            rhs.unsafe_set(p.index(), rhs.unsafe_get(p.index()) + 1.0)
        var dist = self._heat[0].compute_distance_rhs(rhs)
        var at_sources = 0.0
        for p in sources:
            at_sources += dist.unsafe_get(p.index())
        var shift = -(at_sources / Float64(len(sources)))
        var out = PointData[Float64](geom.cloud(), 0.0)
        for p in geom.cloud().points():
            # SAFETY: `p` is a point of the cloud, and `dist` has an entry per
            # point.
            out[p] = dist.unsafe_get(p.index()) + shift
        return out^

    def extend_scalars(
        mut self,
        mut geom: PointPositionGeometry,
        sources: List[Point],
        values: List[Float64],
    ) raises GeometryError -> PointData[Float64]:
        """Returns the values at the sources extended to every point: at
        each point, the value of the nearest source, smoothly blended
        (the ratio of two heat flows).

        A source listed twice keeps its last value.

        Args:
            geom: The geometry the solver was built from.
            sources: The source points.
            values: The value at each source.

        Returns:
            The extended values.

        Raises:
            GeometryError: If the geometry has another number of points, there
                are no sources or not one value per source, a system does not
                factor, or a source is not a point of the cloud.
        """
        self._check(geom)
        if len(sources) == 0:
            raise GeometryError(
                .value, "PointCloudHeatSolver: must have at least one source"
            )
        for p in sources:
            _check_element(
                geom.cloud(), p, "PointCloudHeatSolver.extend_scalars"
            )
        if len(values) != len(sources):
            raise GeometryError(
                .shape,
                (
                    t"PointCloudHeatSolver.extend_scalars: {len(values)} values"
                    t" for {len(sources)} sources"
                ),
            )
        self._ensure_heat(geom)
        var rhs_vals = real_vector(self._n)
        var rhs_ones = real_vector(self._n)
        for i in range(len(sources)):
            # SAFETY: both vectors have an entry per point, and the sources are
            # points of the cloud (checked above).
            rhs_ones.unsafe_set(sources[i].index(), 1.0)
            rhs_vals.unsafe_set(sources[i].index(), values[i])
        var interp_vals = self._heat[0].heat_solve(rhs_vals)
        var interp_ones = self._heat[0].heat_solve(rhs_ones)
        var out = PointData[Float64](geom.cloud(), 0.0)
        for p in geom.cloud().points():
            # SAFETY: `p` is a point of the cloud, and both solutions have an
            # entry per point.
            out[p] = interp_vals.unsafe_get(p.index()) / interp_ones.unsafe_get(
                p.index()
            )
        return out^

    # ===------------------------------------------------------------------=== #
    # Transport and the log map
    # ===------------------------------------------------------------------=== #

    def transport_tangent_vector(
        mut self,
        mut geom: PointPositionGeometry,
        source: Point,
        vector: Vector2,
    ) raises GeometryError -> PointData[Vector2]:
        """Returns a tangent vector transported from a point to every point
        along shortest geodesics.

        Args:
            geom: The geometry the solver was built from.
            source: The source point.
            vector: The vector, in the source's tangent basis.

        Returns:
            The vector at each point, in its tangent basis, as long as the
            source's.

        Raises:
            GeometryError: If the geometry has another number of points, a
                system does not factor, or a source is not a point of the cloud.
        """
        return self.transport_tangent_vectors(geom, [source], [vector])

    def transport_tangent_vectors(
        mut self,
        mut geom: PointPositionGeometry,
        sources: List[Point],
        vectors: List[Vector2],
    ) raises GeometryError -> PointData[Vector2]:
        """Returns tangent vectors at several points transported to every
        point, each point taking the nearest source's (smoothly blended).

        Directions come from the vector heat flow; lengths are the sources'
        common length, or, if they differ, their lengths extended as
        scalars.

        Args:
            geom: The geometry the solver was built from.
            sources: The source points.
            vectors: The vector at each source, in its tangent basis.

        Returns:
            The vector at each point, in its tangent basis.

        Raises:
            GeometryError: If the geometry has another number of points, there
                are no sources or not one vector per source, a system does not
                factor, or a source is not a point of the cloud.
        """
        self._check(geom)
        if len(sources) == 0:
            raise GeometryError(
                .value, "PointCloudHeatSolver: must have at least one source"
            )
        for p in sources:
            _check_element(
                geom.cloud(),
                p,
                "PointCloudHeatSolver.transport_tangent_vectors",
            )
        if len(vectors) != len(sources):
            raise GeometryError(
                .shape,
                (
                    t"PointCloudHeatSolver.transport_tangent_vectors:"
                    t" {len(vectors)} vectors for {len(sources)} sources"
                ),
            )
        self._ensure_vector(geom)
        var n = self._n
        var rhs = real_vector(2 * n)
        var norms_all_same = True
        var first_norm = vectors[0].norm()
        for i in range(len(sources)):
            var k = sources[i].index()
            # SAFETY: `rhs` has two entries per point, and the sources are
            # points of the cloud (checked above).
            rhs.unsafe_set(2 * k, rhs.unsafe_get(2 * k) + vectors[i].x)
            rhs.unsafe_set(2 * k + 1, rhs.unsafe_get(2 * k + 1) + vectors[i].y)
            var this_norm = vectors[i].norm()
            if abs(first_norm - this_norm) > max(first_norm, this_norm) * 1e-10:
                norms_all_same = False
        var packed = self._vector[0].solve(rhs)
        var dirs = List[Vector2](capacity=n)
        for i in range(n):
            # SAFETY: `packed` has `2 * n` entries, as `rhs` has.
            dirs.append(
                Vector2(
                    packed.unsafe_get(2 * i), packed.unsafe_get(2 * i + 1)
                ).normalize_cutoff()
            )
        if norms_all_same:
            for i in range(n):
                dirs[i] = dirs[i] * first_norm
        else:
            self._ensure_heat(geom)
            var rhs_norm = real_vector(n)
            var rhs_ones = real_vector(n)
            for i in range(len(sources)):
                # SAFETY: both vectors have an entry per point, and the sources
                # are points of the cloud (checked above).
                rhs_ones.unsafe_set(sources[i].index(), 1.0)
                rhs_norm.unsafe_set(sources[i].index(), vectors[i].norm())
            var interp_norm = self._heat[0].heat_solve(rhs_norm)
            var interp_ones = self._heat[0].heat_solve(rhs_ones)
            for i in range(n):
                # SAFETY: both solutions have `n` entries.
                dirs[i] = dirs[i] * (
                    interp_norm.unsafe_get(i) / interp_ones.unsafe_get(i)
                )
        var out = PointData[Vector2](geom.cloud(), Vector2(0.0, 0.0))
        for p in geom.cloud().points():
            out[p] = dirs[p.index()]
        return out^

    def compute_log_map(
        mut self, mut geom: PointPositionGeometry, source: Point
    ) raises GeometryError -> PointData[Vector2]:
        """Returns the log map from a point: for each point, the direction
        (in the source's tangent basis) and distance at which a geodesic
        from the source reaches it.

        The direction is the heat flow of the source's neighbors' tangent
        coordinates (geometry-central's "unit circle strategy"), and the
        length the heat method distance on the tufted triangulation.

        Args:
            geom: The geometry the solver was built from.
            source: The source point.

        Returns:
            The log map at each point, in the source's tangent basis.

        Raises:
            GeometryError: If the geometry has another number of points, a
                system does not factor, or a source is not a point of the cloud.
        """
        self._check(geom)
        _check_element(
            geom.cloud(), source, "PointCloudHeatSolver.compute_log_map"
        )
        self._ensure_heat(geom)
        self._ensure_vector(geom)
        var n = self._n
        geom.require[PointQuantity.NEIGHBORS]()
        geom.require[PointQuantity.TANGENT_COORDINATES]()
        var rhs_x = real_vector(n)
        var rhs_y = real_vector(n)
        var neigh = geom.neighbors().neighbors[source]
        var coords = geom.tangent_coordinates()[source]
        for i_n in range(len(neigh)):
            # SAFETY: the neighbors are points of the cloud, and both vectors
            # have an entry per point.
            rhs_x.unsafe_set(neigh[i_n].index(), coords[i_n].x)
            rhs_y.unsafe_set(neigh[i_n].index(), coords[i_n].y)
        geom.unrequire[PointQuantity.NEIGHBORS]()
        geom.unrequire[PointQuantity.TANGENT_COORDINATES]()
        var dir_x = self._heat[0].heat_solve(rhs_x)
        var dir_y = self._heat[0].heat_solve(rhs_y)
        var dist = self.compute_distance(geom, source)
        var out = PointData[Vector2](geom.cloud(), Vector2(0.0, 0.0))
        for p in geom.cloud().points():
            # SAFETY: `p` is a point of the cloud, and both solutions have an
            # entry per point.
            var i = p.index()
            out[p] = (
                Vector2(dir_x.unsafe_get(i), dir_y.unsafe_get(i)).normalize()
                * dist[p]
            )
        return out^

    # ===------------------------------------------------------------------=== #
    # Signed distance
    # ===------------------------------------------------------------------=== #

    def compute_signed_distance(
        mut self,
        mut geom: PointPositionGeometry,
        curves: List[List[Point]],
        cloud_normals: PointData[Vector3],
        options: SignedHeatOptions = SignedHeatOptions(),
    ) raises GeometryError -> PointData[Float64]:
        """Returns the signed distance to curves through points: positive on
        the side the curves' normals (the cloud normal crossed with the
        curve's direction) point to.

        Each segment's normal, in the tangent plane of each of its ends,
        is added at that end; the vectors are diffused (keeping them normal
        to the curves, with `preserve_source_normals`), normalized in each
        face of the tufted cover, and integrated by a Poisson solve with
        the level sets the options say.

        Args:
            geom: The geometry the solver was built from.
            curves: The curves, each a list of points (closed if the last
                is the first).
            cloud_normals: A normal at each point, which orients the curves.
            options: How to integrate (defaults to `SignedHeatOptions()`).

        Returns:
            The signed distance at each point.

        Raises:
            GeometryError: If the geometry has another number of points, there
                are no curves, a system does not factor, a curve's point is not
                a point of the cloud, or `cloud_normals` does not have a value
                per point.
        """
        self._check(geom)
        if len(curves) == 0:
            raise GeometryError(
                .value, "PointCloudHeatSolver: must have at least one source"
            )
        cloud_normals._check_size(
            geom.cloud(), "PointCloudHeatSolver.compute_signed_distance"
        )
        for ref curve in curves:
            for p in curve:
                _check_element(
                    geom.cloud(),
                    p,
                    "PointCloudHeatSolver.compute_signed_distance",
                )
        self._ensure_vector(geom)
        var n = self._n
        geom.require[PointQuantity.TANGENT_BASIS]()

        # == The curves' normals at their nodes
        var x0 = real_vector(2 * n)
        var c_rows = List[Int]()
        var c_cols = List[Int]()
        var c_vals = List[Float64]()
        var n_constraints = 0
        var constraint_of = List[Int](length=n, fill=-1)
        for ref curve in curves:
            for i in range(len(curve) - 1):
                var a = curve[i]
                var b = curve[i + 1]
                var segment = 0.5 * (geom.positions()[b] - geom.positions()[a])
                for end in range(2):
                    var v = a if end == 0 else b
                    var normal = cloud_normals[v].normalize()
                    var basis = geom.tangent_basis()[v]
                    var tangent = (
                        basis.basis_x.dot(segment) * basis.basis_x
                        + basis.basis_y.dot(segment) * basis.basis_y
                    )
                    var in_plane = normal.cross(tangent)
                    var k = v.index()
                    # SAFETY: `x0` has two entries per point, and the curves'
                    # points are points of the cloud (checked above).
                    x0.unsafe_set(
                        2 * k,
                        x0.unsafe_get(2 * k) + basis.basis_x.dot(in_plane),
                    )
                    x0.unsafe_set(
                        2 * k + 1,
                        x0.unsafe_get(2 * k + 1) + basis.basis_y.dot(in_plane),
                    )
                    if options.preserve_source_normals:
                        if constraint_of[k] < 0:
                            constraint_of[k] = n_constraints
                            n_constraints += 1
                        c_rows.append(constraint_of[k])
                        c_cols.append(2 * k)
                        c_vals.append(basis.basis_x.dot(tangent))
                        c_rows.append(constraint_of[k])
                        c_cols.append(2 * k + 1)
                        c_vals.append(basis.basis_y.dot(tangent))

        # == Diffuse
        var xt: RealArray
        if not options.preserve_source_normals or n_constraints == 0:
            xt = self._vector[0].solve(x0)
        else:
            var c = CSRMatrix.from_coo(
                n_constraints, 2 * n, c_rows, c_cols, c_vals
            )
            var blocks = List[List[Optional[CSRMatrix]]]()
            blocks.append(
                [Optional(self._vector_operator(geom)), Optional(c.T())]
            )
            blocks.append([Optional(c.copy()), Optional[CSRMatrix](None)])
            var lhs = CSRMatrix.bmat(blocks)
            var rhs = real_vector(2 * n + n_constraints)
            for i in range(2 * n):
                # SAFETY: `x0` has `2 * n` entries, and `rhs` as many and more.
                rhs.unsafe_set(i, x0.unsafe_get(i))
            var soln = SparseLU(lhs).solve(rhs)
            xt = real_vector(2 * n)
            for i in range(2 * n):
                # SAFETY: `xt` has `2 * n` entries, and `soln`, as long as
                # `rhs`, more.
                xt.unsafe_set(i, soln.unsafe_get(i))

        # == Normalize in each face of the cover and take the divergence
        geom.require[PointQuantity.TUFTED_TRIANGULATION]()
        ref cover = geom.tufted_cover()
        cover.geometry.require[Quantity.HALFEDGE_COTAN_WEIGHTS]()
        ref mesh = cover.geometry.mesh()
        ref parents = cover.vertex_parents
        var div = real_vector(n)
        for f in mesh.faces():
            var grad = Vector3.zero()
            for v in mesh.adjacent_vertices(f):
                var k = parents[v.index()]
                var basis = geom.tangent_basis()[k]
                # SAFETY: `xt` has two entries per point, and a cover vertex's
                # parent `k` is a point.
                grad += (
                    xt.unsafe_get(2 * k) * basis.basis_x
                    + xt.unsafe_get(2 * k + 1) * basis.basis_y
                )
            if not (grad.norm2() > 0.0):
                continue
            grad = grad.normalize()
            for he in mesh.adjacent_halfedges(f):
                var cot = cover.geometry.halfedge_cotan_weights()[he]
                var a = parents[mesh.vertex(he).index()]
                var b = parents[mesh.tip_vertex(he).index()]
                var he_vec = geom.positions()[b] - geom.positions()[a]
                var val = cot * he_vec.dot(grad)
                # SAFETY: `div` has an entry per point, and the parents `a` and
                # `b` are points.
                div.unsafe_set(a, div.unsafe_get(a) + val)
                div.unsafe_set(b, div.unsafe_get(b) - val)
        cover.geometry.unrequire[Quantity.HALFEDGE_COTAN_WEIGHTS]()
        var l = cover.laplacian()
        geom.unrequire[PointQuantity.TUFTED_TRIANGULATION]()
        geom.unrequire[PointQuantity.TANGENT_BASIS]()

        # == Integrate
        var phi: RealArray
        var constraint = options.level_set_constraint
        var soft = options.soft_level_set_weight
        match constraint:
            case LevelSetConstraint.NONE:
                self._ensure_heat(geom)
                phi = self._heat[0].poisson_solve(div)
                _shift_to_curves(phi, geom, curves)
            case LevelSetConstraint.ZERO_SET if soft < 0.0:
                # every curve point held at zero
                var on_curve = List[Bool](length=n, fill=False)
                for ref curve in curves:
                    for p in curve:
                        on_curve[p.index()] = True
                var keep = List[Int]()
                for i in range(n):
                    if not on_curve[i]:
                        keep.append(i)
                phi = real_vector(n)
                if len(keep) > 0:
                    var aa = (
                        l.select(keep, keep)
                        + CSRMatrix.identity(len(keep)) * 1e-8
                    )
                    var rhs = real_vector(len(keep))
                    for i in range(len(keep)):
                        # SAFETY: `keep` holds indices of points, `div` has an
                        # entry per point, and `rhs` one per entry of `keep`.
                        rhs.unsafe_set(i, div.unsafe_get(keep[i]))
                    var sol = SparseCholesky(aa).solve(rhs)
                    for i in range(len(keep)):
                        # SAFETY: `phi` has an entry per point, and `sol` one
                        # per entry of `keep`, as `rhs` has.
                        phi.unsafe_set(keep[i], sol.unsafe_get(i))
            case _:
                # rows of A: each node at zero (ZERO_SET), or each node at its
                # curve's first node's level (MULTIPLE)
                var multiple = constraint == LevelSetConstraint.MULTIPLE
                var a_rows = List[Int]()
                var a_cols = List[Int]()
                var a_vals = List[Float64]()
                var m = 0
                for ref curve in curves:
                    var n_nodes = len(curve)
                    if n_nodes == 0:
                        continue
                    var closed = n_nodes > 1 and curve[0] == curve[n_nodes - 1]
                    var upper = n_nodes - 1 if closed else n_nodes
                    var first = 1 if multiple else 0
                    for i in range(first, upper):
                        a_rows.append(m)
                        a_cols.append(curve[i].index())
                        a_vals.append(-1.0 if multiple else 1.0)
                        if multiple:
                            a_rows.append(m)
                            a_cols.append(curve[0].index())
                            a_vals.append(1.0)
                        m += 1
                var a = CSRMatrix.from_coo(m, n, a_rows, a_cols, a_vals)
                phi = _grounded_solve(l, a, div, soft, not multiple)
                if multiple:
                    _shift_to_curves(phi, geom, curves)

        var out = PointData[Float64](geom.cloud(), 0.0)
        for p in geom.cloud().points():
            # SAFETY: `p` is a point of the cloud, and `phi` has an entry per
            # point.
            out[p] = phi.unsafe_get(p.index())
        return out^


def _shift_to_curves(
    mut phi: RealArray,
    geom: PointPositionGeometry,
    curves: List[List[Point]],
):
    """Shifts `phi` so that its mean along the curves (by length) is
    zero."""
    var shift = 0.0
    var total = 0.0
    for ref curve in curves:
        for i in range(len(curve) - 1):
            var a = curve[i]
            var b = curve[i + 1]
            var length = (geom.positions()[b] - geom.positions()[a]).norm()
            # SAFETY: `phi` has an entry per point, and the curves' points are
            # points of the cloud (`compute_signed_distance()` checks them).
            shift += (
                length
                * 0.5
                * (phi.unsafe_get(a.index()) + phi.unsafe_get(b.index()))
            )
            total += length
    if not (total > 0.0):
        return
    shift /= total
    for i in range(len(phi)):
        # SAFETY: `i` is below the length of `phi`.
        phi.unsafe_set(i, phi.unsafe_get(i) - shift)


def _grounded_solve(
    l: CSRMatrix, a: CSRMatrix, rhs: RealArray, soft: Float64, pins: Bool
) raises GeometryError -> RealArray:
    """Solves `L phi = rhs` with `A phi = 0` (a saddle system, by
    `SparseLU`) or, for `soft >= 0`, `(L + soft A^T A) phi = rhs` (by
    Cholesky). Each connected component of `L` whose constants the system
    does not fix (every component, if the rows of `A` are differences, as
    `pins` false says; else those `A` does not touch) gets one point held
    at zero, and the right-hand side's mean on it removed."""
    var n = l.shape()[0]
    var dj = DisjointSets(n)
    var coo = l.to_coo()
    for k in range(len(coo.rows)):
        if coo.rows[k] != coo.cols[k] and coo.values[k] != 0.0:
            dj.merge(coo.rows[k], coo.cols[k])
    var pinned = List[Bool](length=n, fill=False)
    if pins:
        var acoo = a.to_coo()
        for k in range(len(acoo.rows)):
            pinned[dj.find(acoo.cols[k])] = True
    # the first point of each unpinned component is grounded
    var grounded = List[Bool](length=n, fill=False)
    var seen = List[Bool](length=n, fill=False)
    var sums = List[Float64](length=n, fill=0.0)
    var counts = List[Int](length=n, fill=0)
    for i in range(n):
        var r = dj.find(i)
        # SAFETY: the caller's `rhs` has an entry per row of `l`, `n` in all.
        sums[r] += rhs.unsafe_get(i)
        counts[r] += 1
        if not pinned[r] and not seen[r]:
            seen[r] = True
            grounded[i] = True
    var b = real_vector(n)
    for i in range(n):
        var r = dj.find(i)
        # SAFETY: `rhs`, as above, and `b` have `n` entries.
        var x = rhs.unsafe_get(i)
        if not pinned[r]:
            x -= sums[r] / Float64(counts[r])
        b.unsafe_set(i, x)
    var keep = List[Int]()
    for i in range(n):
        if not grounded[i]:
            keep.append(i)
    var phi = real_vector(n)
    var m = a.shape()[0]
    var all_rows = List[Int]()
    for i in range(m):
        all_rows.append(i)
    var a_k = a.select(all_rows, keep)
    var l_k = l.select(keep, keep)
    var b_k = real_vector(len(keep))
    for i in range(len(keep)):
        # SAFETY: `keep` holds indices below `n`, the length of `b`, and `b_k`
        # has an entry per entry of `keep`.
        b_k.unsafe_set(i, b.unsafe_get(keep[i]))
    var sol: RealArray
    if soft >= 0.0:
        sol = SparseCholesky(l_k + (a_k.T() @ a_k) * soft).solve(b_k)
    elif m == 0:
        sol = SparseCholesky(l_k).solve(b_k)
    else:
        var blocks = List[List[Optional[CSRMatrix]]]()
        blocks.append([Optional(l_k.copy()), Optional(a_k.T())])
        blocks.append([Optional(a_k.copy()), Optional[CSRMatrix](None)])
        var rhs_full = real_vector(len(keep) + m)
        for i in range(len(keep)):
            # SAFETY: `b_k` has an entry per entry of `keep`, and `rhs_full` as
            # many and more.
            rhs_full.unsafe_set(i, b_k.unsafe_get(i))
        sol = SparseLU(CSRMatrix.bmat(blocks)).solve(rhs_full)
    for i in range(len(keep)):
        # SAFETY: `phi` has `n` entries, above every index in `keep`, and `sol`
        # at least one per entry of `keep`.
        phi.unsafe_set(keep[i], sol.unsafe_get(i))
    return phi^
