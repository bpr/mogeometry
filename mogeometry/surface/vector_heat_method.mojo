# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# vector_heat_method.h and src/surface/vector_heat_method.cpp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Extends scalars and transports tangent vectors on a triangle mesh, and
computes the logarithmic map, by the vector heat method.

Sharp, Soliman, and Crane's vector heat method ("The Vector Heat
Method", 2019): heat flow of tangent vectors under the connection
Laplacian for a short time, then normalized, transports vectors along
shortest geodesics. `VectorHeatMethodSolver` uses it to extend scalars
and tangent vectors from points to the whole surface and to compute the
logarithmic map (geodesic polar coordinates) about a point.

The time is `t_coef` times the mean edge length squared. Each system is
built and factored the first time a query needs it, then reused: the
scalar heat operator `M + t L` and the Laplacian `L` (molina's
`SparseCholesky`), the vector heat operator `M + t L_conn` (in real
form; `SparseCholesky` if every edge is Delaunay, else `SparseLU`), and
the affine heat operator of `AFFINE_LOCAL` (`SparseLU`). Tangent vectors
are in each vertex's tangent basis (`halfedge_vectors_in_vertex`); a log
map's vectors are in the source's basis.

The log map strategies (`LogMapStrategy`): `VECTOR_HEAT`, the original
paper's, integrates a transported radial field for the distance and
transports a horizontal one for the angle; `AFFINE_LOCAL` (the affine
heat method) diffuses homogeneous affine coordinates under a prefactored
affine connection Laplacian, more accurate near the source;
`AFFINE_ADAPTIVE` builds that Laplacian in the frame of a transported
vector, so it is factored anew for every source, and is the most
accurate.

*Differences from geometry-central:* sources and their values are two
lists (`extend_scalar(geom, points, values)`) instead of a list of
tuples; queries take the geometry the solver was built from (as the heat
method distance's do; AGENTS.md, Architecture), whose quantities they
require and unrequire. A source vector that is zero or not finite
raises (geometry-central returns NaNs everywhere). `L` is singular, so
the Poisson solve grounds one vertex per connected component after
projecting the right-hand side onto `L`'s range (geometry-central hands
the singular `L` to an `LDL^T`, whose last pivot is roundoff):
`poisson_solve()` returns the solution that is zero at each component's
first vertex. A non-Delaunay vector heat operator is factored by
`SparseLU` (geometry-central's `SquareSolver`, Eigen's `SparseLU`).

Examples:

```mojo
var solver = VectorHeatMethodSolver(geom)
var s = solver.extend_scalar(geom, [v, w], [1.0, 2.0])
var x = solver.transport_tangent_vector(geom, v, Vector2(1.0, 0.0))
var log = solver.compute_log_map(geom, v)
var log2 = solver.compute_log_map(geom, v, LogMapStrategy.AFFINE_LOCAL)
```
"""

from std.math import cos, hypot, isfinite, nan, pi, sin
from std.os import abort

from molina import CSRMatrix, RealArray, SparseCholesky, SparseLU, real_vector

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.halfedge_element_types import (
    EdgeData,
    FaceData,
    Halfedge,
    Vertex,
    VertexData,
)
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.surface_point import (
    SurfacePoint,
    SurfacePointType,
    _check_point,
)
from mogeometry.utilities.disjoint_sets import DisjointSets
from mogeometry.utilities.element import _check_element
from mogeometry.utilities.linear_algebra_utilities import CholeskyOrLU
from mogeometry.utilities.vector2 import Vector2


struct LogMapStrategy(Equatable, ImplicitlyCopyable, Writable):
    """Selects how `VectorHeatMethodSolver.compute_log_map()` computes the
    log map."""

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime VECTOR_HEAT = LogMapStrategy(0)
    """The original vector heat method's: a radial field, integrated for
    the distance, and a horizontal one for the angle."""
    comptime AFFINE_LOCAL = LogMapStrategy(1)
    """The affine heat method's, with the affine connection Laplacian
    prefactored for repeated solves; more accurate near the source."""
    comptime AFFINE_ADAPTIVE = LogMapStrategy(2)
    """The affine heat method's in the frame of a transported vector,
    factored anew for each source; the most accurate."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _code: UInt8
    """The member's code."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, code: UInt8):
        """Makes a strategy from its code; use the named members instead.

        Args:
            code: 0, 1, or 2.
        """
        self._code = code

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __eq__(self, other: Self) -> Bool:
        """Returns whether two strategies are the same.

        Args:
            other: The other strategy.

        Returns:
            True if they are equal.
        """
        return self._code == other._code

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the strategy's name.

        Args:
            writer: The destination.
        """
        match self._code:
            case 0:
                writer.write("vector_heat")
            case 1:
                writer.write("affine_local")
            case _:
                writer.write("affine_adaptive")


struct _Poisson(Movable):
    """Holds `L` with one vertex per connected component grounded (its row
    and column replaced by the identity's), factored."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var factor: SparseCholesky
    """The factored grounded Laplacian."""
    var component: List[Int]
    """The component of each vertex (by dense index)."""
    var size: List[Int]
    """The number of vertices of each component."""
    var ground: List[Int]
    """Each component's grounded vertex: its first."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self, laplacian: CSRMatrix, var component: List[Int]
    ) raises GeometryError:
        """Grounds and factors a Laplacian, given each vertex's component."""
        var n = len(component)
        var n_components = 0
        for c in component:
            n_components = max(n_components, c + 1)
        var size = List[Int](length=n_components, fill=0)
        var ground = List[Int](length=n_components, fill=-1)
        var grounded = List[Bool](length=n, fill=False)
        for i in range(n):
            var c = component[i]
            size[c] += 1
            if ground[c] < 0:
                ground[c] = i
                grounded[i] = True
        var rows = List[Int]()
        var cols = List[Int]()
        var vals = List[Float64]()
        for i in range(n):
            if grounded[i]:
                rows.append(i)
                cols.append(i)
                vals.append(1.0)
                continue
            for t in range(laplacian.indptr[i], laplacian.indptr[i + 1]):
                var j = laplacian.indices[t]
                if not grounded[j]:
                    rows.append(i)
                    cols.append(j)
                    vals.append(laplacian.data[t])
        self.factor = SparseCholesky(CSRMatrix.from_coo(n, n, rows, cols, vals))
        self.component = component^
        self.size = size^
        self.ground = ground^

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def solve(self, rhs: RealArray) raises GeometryError -> RealArray:
        """Returns the solution of `L x = rhs` (rhs projected onto `L`'s range:
        its mean removed per component) that is zero at the grounded
        vertices."""
        # SAFETY: `b` has `n` entries, and the solvers pass a `rhs` with one
        # per vertex, which is `n`. `ground` holds vertices below `n`.
        var n = len(self.component)
        var sums = List[Float64](length=len(self.size), fill=0.0)
        for i in range(n):
            sums[self.component[i]] += rhs.unsafe_get(i)
        var b = real_vector(n)
        for i in range(n):
            var c = self.component[i]
            b.unsafe_set(i, rhs.unsafe_get(i) - sums[c] / Float64(self.size[c]))
        for g in self.ground:
            b.unsafe_set(g, 0.0)
        return self.factor.solve(b)


def _vertex_components(
    mesh: ManifoldSurfaceMesh, index: VertexData[Int]
) raises GeometryError -> List[Int]:
    """Returns the connected component of each vertex (by dense index),
    numbered in order of each component's first vertex."""
    var n = mesh.n_vertices()
    var sets = DisjointSets(n)
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        sets.merge(index[mesh.vertex(h)], index[mesh.tip_vertex(h)])
    var label = List[Int](length=n + 1, fill=-1)
    var component = List[Int](capacity=n)
    var n_components = 0
    for i in range(n):
        var r = sets.find(i)
        if label[r] < 0:
            label[r] = n_components
            n_components += 1
        component.append(label[r])
    return component^


def _complex_at(z: RealArray, i: Int) -> Vector2:
    """Returns entry `i` of a complex vector in real form."""
    # SAFETY: The caller passes `i` in `[0, z.size / 2)`.
    return Vector2(z.unsafe_get(2 * i), z.unsafe_get(2 * i + 1))


def _add_complex(mut z: RealArray, i: Int, value: Vector2):
    """Adds `value` to entry `i` of a complex vector in real form."""
    # SAFETY: The callers pass `i` in `[0, z.size / 2)`: the dense index of a
    # vertex of the mesh.
    z.unsafe_set(2 * i, z.unsafe_get(2 * i) + value.x)
    z.unsafe_set(2 * i + 1, z.unsafe_get(2 * i + 1) + value.y)


def _normalized(z: Vector2) -> Vector2:
    """Returns `z / |z|` as Eigen divides a complex by its `abs`
    (`hypot`)."""
    var a = hypot(z.x, z.y)
    return Vector2(z.x / a, z.y / a)


def _affine_heat_operator(
    var triplets_rows: List[Int],
    var triplets_cols: List[Int],
    var triplets_vals: List[Float64],
    dual_areas: List[Float64],
    short_time: Float64,
) raises GeometryError -> CSRMatrix:
    """Returns `M + t L` for an affine connection Laplacian `L` given by
    triplets (3 x 3 blocks per vertex) and the dual areas, each repeated
    three times on `M`'s diagonal."""
    var n = len(dual_areas)
    var laplacian = CSRMatrix.from_coo(
        3 * n, 3 * n, triplets_rows, triplets_cols, triplets_vals
    )
    var mass = List[Float64](capacity=3 * n)
    for i in range(n):
        for _ in range(3):
            mass.append(dual_areas[i])
    return CSRMatrix.diag(mass) + laplacian * short_time


def _add_block(
    mut rows: List[Int],
    mut cols: List[Int],
    mut vals: List[Float64],
    i_tail: Int,
    i_tip: Int,
    weight: Float64,
    linear: Vector2,
    translation: Vector2,
):
    """Appends the triplets of one halfedge of an affine connection
    Laplacian: `weight` on the tail's diagonal block, `-weight * T` on the
    (tail, tip) block, for the affine map `T` that multiplies by the
    complex number `linear` and then adds `translation` (homogeneous
    coordinates: `[[a, -b, t.x], [b, a, t.y], [0, 0, 1]]`)."""
    var transport = SIMD[.float64, 16](0.0)
    transport[0] = linear.x
    transport[1] = -linear.y
    transport[2] = translation.x
    transport[3] = linear.y
    transport[4] = linear.x
    transport[5] = translation.y
    transport[8] = 1.0
    for p in range(3):
        rows.append(3 * i_tail + p)
        cols.append(3 * i_tail + p)
        vals.append(weight)
        for q in range(3):
            rows.append(3 * i_tail + p)
            cols.append(3 * i_tip + q)
            vals.append(-weight * transport[3 * p + q])


struct VectorHeatMethodSolver(Movable):
    """Solves for scalar and tangent vector extension and the logarithmic
    map by the vector heat method, with its linear systems factored on
    first use and kept for repeated queries.

    This is geometry-central's `VectorHeatMethodSolver`.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var t_coef: Float64
    """The time step, as a multiple of the mean edge length squared."""
    var short_time: Float64
    """The time heat flows for: `t_coef * mean_edge_length^2`."""
    var _n_vertices: Int
    """The number of vertices of the mesh the solver was built on."""
    var _mass: List[Float64]
    """The lumped mass (dual area) of each vertex, by dense index."""
    var _scalar_heat: Optional[SparseCholesky]
    """The factored scalar heat operator `M + t L`, once built."""
    var _vector_heat: Optional[CholeskyOrLU]
    """The factored vector heat operator `M + t L_conn`, once built."""
    var _affine_heat: Optional[SparseLU]
    """The factored affine heat operator of `AFFINE_LOCAL`, once built."""
    var _poisson: Optional[_Poisson]
    """The factored, grounded Laplacian `L`, once built."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self, mut geom: Some[IntrinsicGeometry], t_coef: Float64 = 1.0
    ) raises GeometryError:
        """Prepares the solver; the systems are built when first needed.

        Args:
            geom: The geometry of a triangle mesh (its quantities are
                required and unrequired; the solver keeps no reference).
            t_coef: The time step, as a multiple of the mean edge length
                squared (defaults to 1).

        Raises:
            GeometryError: If a face is not a triangle.
        """
        comptime Q = Quantity
        ref mesh = geom.mesh()
        geom.require[Q.EDGE_LENGTHS]()
        geom.require[Q.VERTEX_LUMPED_MASS_MATRIX]()
        var mean_edge_length = 0.0
        for e in mesh.edges():
            mean_edge_length += geom.edge_lengths()[e]
        mean_edge_length /= Float64(mesh.n_edges())
        self.t_coef = t_coef
        self.short_time = t_coef * mean_edge_length * mean_edge_length
        self._n_vertices = mesh.n_vertices()
        var diag = geom.vertex_lumped_mass_matrix().diagonal()
        self._mass = List[Float64](capacity=self._n_vertices)
        for i in range(self._n_vertices):
            # SAFETY: The mass matrix is square, with a row per vertex, so its
            # diagonal has `_n_vertices` entries.
            self._mass.append(diag.unsafe_get(i))
        self._scalar_heat = None
        self._vector_heat = None
        self._affine_heat = None
        self._poisson = None
        geom.unrequire[Q.VERTEX_LUMPED_MASS_MATRIX]()
        geom.unrequire[Q.EDGE_LENGTHS]()

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def extend_scalar(
        mut self,
        mut geom: Some[IntrinsicGeometry],
        sources: List[Vertex],
        values: List[Float64],
    ) raises GeometryError -> VertexData[Float64]:
        """Extends values at vertices to the whole surface.

        Each vertex gets the value of the nearest source, smoothly blended
        where two are about as near.

        Args:
            geom: The geometry the solver was built from.
            sources: The source vertices.
            values: The value at each source.

        Returns:
            The extended values (NaN everywhere if there are no sources).

        Raises:
            GeometryError: If the lists differ in length, the geometry has
                another number of vertices, or a source is not a vertex of the
                mesh (out of range or deleted).
        """
        var points = List[SurfacePoint](capacity=len(sources))
        for v in sources:
            points.append(SurfacePoint(v))
        return self.extend_scalar(geom, points, values)

    def extend_scalar(
        mut self,
        mut geom: Some[IntrinsicGeometry],
        sources: List[SurfacePoint],
        values: List[Float64],
    ) raises GeometryError -> VertexData[Float64]:
        """Extends values at points of the surface to the whole surface.

        The result is the heat-flowed values divided by the heat-flowed
        indicator, each point's value starting at its face's vertices in
        proportion to its barycentric coordinates.

        Args:
            geom: The geometry the solver was built from.
            sources: The source points.
            values: The value at each source.

        Returns:
            The extended values (NaN everywhere if there are no sources).

        Raises:
            GeometryError: If the lists differ in length, the geometry has
                another number of vertices, or a source is at an element the
                mesh does not have (out of range or deleted).
        """
        if len(sources) != len(values):
            raise GeometryError(
                .shape,
                (
                    t"VectorHeatMethodSolver.extend_scalar:"
                    t" {len(sources)} sources and {len(values)} values"
                ),
            )
        self._check(geom)
        if len(sources) == 0:
            return VertexData[Float64](geom.mesh(), nan[.float64]())
        for ref p in sources:
            _check_point(geom.mesh(), p, "VectorHeatMethodSolver.extend_scalar")
        self._ensure_scalar_heat(geom)
        geom.require[Quantity.VERTEX_INDICES]()
        ref mesh = geom.mesh()
        ref index = geom.vertex_indices()
        var data_rhs = real_vector(self._n_vertices)
        var indicator_rhs = real_vector(self._n_vertices)
        # SAFETY: Both vectors have an entry per vertex of the mesh (`_check()`
        # compared the counts), and `index` numbers the vertices of a face,
        # which are live, below that.
        for k in range(len(sources)):
            var fp = sources[k].in_some_face(mesh)
            var he = mesh.halfedge(fp.face)
            for c in range(3):
                var i = index[mesh.vertex(he)]
                var w = fp.face_coords[c]
                data_rhs.unsafe_set(i, data_rhs.unsafe_get(i) + w * values[k])
                indicator_rhs.unsafe_set(i, indicator_rhs.unsafe_get(i) + w)
                he = mesh.next(he)
        guard case .some(ref heat) = self._scalar_heat else:
            abort("_ensure_scalar_heat() built the system")
        var data = heat.solve(data_rhs)
        var indicator = heat.solve(indicator_rhs)
        var out = VertexData[Float64](mesh, 0.0)
        for v in mesh.vertices():
            var i = index[v]
            # SAFETY: The solutions have an entry per vertex, and `v` is live,
            # so its dense index is below that.
            out[v] = data.unsafe_get(i) / indicator.unsafe_get(i)
        geom.unrequire[Quantity.VERTEX_INDICES]()
        return out^

    def transport_tangent_vector(
        mut self,
        mut geom: Some[IntrinsicGeometry],
        source: Vertex,
        vector: Vector2,
    ) raises GeometryError -> VertexData[Vector2]:
        """Parallel transports a tangent vector from a vertex along the
        shortest geodesics to every vertex.

        Args:
            geom: The geometry the solver was built from.
            source: The source vertex.
            vector: The vector, in the source's tangent basis.

        Returns:
            The transported vector at each vertex, in its tangent basis,
            of the source vector's length.

        Raises:
            GeometryError: If the vector is zero or not finite, the geometry has
                another number of vertices, or a source is not a vertex of the
                mesh (out of range or deleted).
        """
        return self.transport_tangent_vectors(
            geom, [SurfacePoint(source)], [vector]
        )

    def transport_tangent_vectors(
        mut self,
        mut geom: Some[IntrinsicGeometry],
        sources: List[Vertex],
        vectors: List[Vector2],
    ) raises GeometryError -> VertexData[Vector2]:
        """Extends tangent vectors at vertices to a smooth field, each
        transported from the nearest source.

        Args:
            geom: The geometry the solver was built from.
            sources: The source vertices.
            vectors: The vector at each source, in its tangent basis.

        Returns:
            The field at each vertex, in its tangent basis (undefined
            vectors if there are no sources).

        Raises:
            GeometryError: If the lists differ in length, a vector is zero or
                not finite, the geometry has another number of vertices, or a
                source is not a vertex of the mesh (out of range or deleted).
        """
        var points = List[SurfacePoint](capacity=len(sources))
        for v in sources:
            points.append(SurfacePoint(v))
        return self.transport_tangent_vectors(geom, points, vectors)

    def transport_tangent_vectors(
        mut self,
        mut geom: Some[IntrinsicGeometry],
        sources: List[SurfacePoint],
        vectors: List[Vector2],
    ) raises GeometryError -> VertexData[Vector2]:
        """Extends tangent vectors at points of the surface to a smooth
        field.

        The unit vectors are diffused under the connection Laplacian, each
        starting at its face's vertices in proportion to its barycentric
        coordinates, and normalized; the lengths are extended as scalars
        (`extend_scalar()`), or with one source, are its length.

        Args:
            geom: The geometry the solver was built from.
            sources: The source points.
            vectors: The vector at each source, in the tangent basis of
                the vertex, edge, or face the point is on; a point
                inside a face or on an edge starts its vector at the
                face's vertices unchanged, as geometry-central does.

        Returns:
            The field at each vertex, in its tangent basis (undefined
            vectors if there are no sources).

        Raises:
            GeometryError: If the lists differ in length, a vector is zero or
                not finite, the geometry has another number of vertices, or a
                source is at an element the mesh does not have (out of range or
                deleted).
        """
        if len(sources) != len(vectors):
            raise GeometryError(
                .shape,
                (
                    t"VectorHeatMethodSolver.transport_tangent_vectors:"
                    t" {len(sources)} sources and {len(vectors)} vectors"
                ),
            )
        self._check(geom)
        if len(sources) == 0:
            return VertexData[Vector2](geom.mesh(), Vector2.undefined())
        for ref p in sources:
            _check_point(
                geom.mesh(),
                p,
                "VectorHeatMethodSolver.transport_tangent_vectors",
            )
        for k in range(len(vectors)):
            var n2 = vectors[k].norm2()
            if not (n2 > 0) or not isfinite(n2):
                raise GeometryError(
                    .value,
                    (
                        t"VectorHeatMethodSolver.transport_tangent_vectors:"
                        t" source vector {k} is {vectors[k]}"
                    ),
                )
        var single = len(sources) == 1
        self._ensure_vector_heat(geom)
        if not single:
            self._ensure_scalar_heat(geom)

        geom.require[Quantity.VERTEX_INDICES]()
        var rhs = real_vector(2 * self._n_vertices)
        var magnitudes = List[Float64](capacity=len(vectors))
        var dense = List[Int](capacity=self._n_vertices)
        ref mesh = geom.mesh()
        for k in range(len(sources)):
            var unit = vectors[k].normalize()
            magnitudes.append(vectors[k].norm())
            var fp = sources[k].in_some_face(mesh)
            var he = mesh.halfedge(fp.face)
            for c in range(3):
                var i = geom.vertex_indices()[mesh.vertex(he)]
                _add_complex(rhs, i, unit * fp.face_coords[c])
                he = mesh.next(he)
        for v in mesh.vertices():
            dense.append(geom.vertex_indices()[v])
        geom.unrequire[Quantity.VERTEX_INDICES]()

        guard case .some(ref vector_heat) = self._vector_heat else:
            abort("_ensure_vector_heat() built the system")
        var solution = vector_heat.solve(rhs)

        var out = VertexData[Vector2](geom.mesh(), Vector2.zero())
        if single:
            var target = vectors[0].norm()
            var k = 0
            for v in geom.mesh().vertices():
                out[v] = _normalized(_complex_at(solution, dense[k])) * target
                k += 1
            return out^
        var lengths = self.extend_scalar(geom, sources, magnitudes)
        var k = 0
        for v in geom.mesh().vertices():
            var direction = _complex_at(solution, dense[k]).normalize()
            out[v] = direction * lengths[v]
            k += 1
        return out^

    def compute_log_map(
        mut self,
        mut geom: Some[IntrinsicGeometry],
        source: Vertex,
        strategy: LogMapStrategy = LogMapStrategy.VECTOR_HEAT,
    ) raises GeometryError -> VertexData[Vector2]:
        """Returns the logarithmic map about a vertex.

        At each vertex it is the vector in the source's tangent space whose
        exponential reaches it (its length is the geodesic distance, its
        direction that of the geodesic leaving the source).

        Args:
            geom: The geometry the solver was built from.
            source: The source vertex.
            strategy: How to compute it (defaults to `VECTOR_HEAT`).

        Returns:
            The log map at each vertex, in the source's tangent basis
            (zero at the source).

        Raises:
            GeometryError: If the geometry has another number of vertices, a
                system does not factor, or the source is not a vertex of the
                mesh (out of range or deleted).
        """
        self._check(geom)
        _check_element(
            geom.mesh(), source, "VectorHeatMethodSolver.compute_log_map"
        )
        if strategy == LogMapStrategy.AFFINE_LOCAL:
            return self._log_map_affine_local(geom, source)
        if strategy == LogMapStrategy.AFFINE_ADAPTIVE:
            return self._log_map_affine_adaptive(geom, source)
        return self._log_map_vector_heat(geom, source)

    def compute_log_map(
        mut self,
        mut geom: Some[IntrinsicGeometry],
        source: SurfacePoint,
        strategy: LogMapStrategy = LogMapStrategy.VECTOR_HEAT,
    ) raises GeometryError -> VertexData[Vector2]:
        """Returns the logarithmic map about a point of the surface.

        It is the log maps about its edge's or face's vertices, rotated
        into the edge's or face's tangent basis and blended by the point's
        coordinates (an approximation away from the vertices).

        Args:
            geom: The geometry the solver was built from.
            source: The source point.
            strategy: How to compute each vertex's log map (defaults to
                `VECTOR_HEAT`).

        Returns:
            The log map at each vertex, in the tangent basis of the
            source's vertex, edge (its halfedge's direction), or face.

        Raises:
            GeometryError: If the geometry has another number of vertices, a
                system does not factor, or the source is at an element the mesh
                does not have (out of range or deleted).
        """
        comptime Q = Quantity
        if source.type == SurfacePointType.VERTEX:
            return self.compute_log_map(geom, source.vertex, strategy)
        self._check(geom)
        _check_point(
            geom.mesh(), source, "VectorHeatMethodSolver.compute_log_map"
        )
        # the rotations into the edge's or face's basis, before the log
        # maps (which require and unrequire)
        var corners = List[Vertex]()
        var rotations = List[Vector2]()
        var weights = List[Float64]()
        geom.require[Q.HALFEDGE_VECTORS_IN_VERTEX]()
        geom.require[Q.HALFEDGE_VECTORS_IN_FACE]()
        ref mesh = geom.mesh()
        ref in_vertex = geom.halfedge_vectors_in_vertex()
        if source.type == SurfacePointType.EDGE:
            var he = mesh.halfedge(source.edge)
            corners.append(mesh.vertex(he))
            rotations.append(in_vertex[he].inv().normalize())
            weights.append(1.0 - source.t_edge)
            corners.append(mesh.tip_vertex(he))
            rotations.append(-in_vertex[mesh.twin(he)].inv().normalize())
            weights.append(source.t_edge)
        else:
            ref in_face = geom.halfedge_vectors_in_face()
            var c = 0
            for he in mesh.adjacent_halfedges(source.face):
                corners.append(mesh.vertex(he))
                rotations.append((in_face[he] / in_vertex[he]).normalize())
                weights.append(source.face_coords[c])
                c += 1
        geom.unrequire[Q.HALFEDGE_VECTORS_IN_VERTEX]()
        geom.unrequire[Q.HALFEDGE_VECTORS_IN_FACE]()

        var out = VertexData[Vector2](geom.mesh(), Vector2.zero())
        for k in range(len(corners)):
            var log = self.compute_log_map(geom, corners[k], strategy)
            for v in geom.mesh().vertices():
                if source.type == SurfacePointType.EDGE:
                    out[v] += weights[k] * log[v] * rotations[k]
                else:
                    out[v] += weights[k] * rotations[k] * log[v]
        return out^

    def scalar_diffuse(
        mut self, mut geom: Some[IntrinsicGeometry], rhs: VertexData[Float64]
    ) raises GeometryError -> VertexData[Float64]:
        """Takes one step of scalar heat flow: `(M + t L)^-1 rhs`.

        Args:
            geom: The geometry the solver was built from.
            rhs: The right-hand side at each vertex.

        Returns:
            The solution at each vertex.

        Raises:
            GeometryError: If the geometry has another number of vertices.
        """
        self._check(geom)
        self._ensure_scalar_heat(geom)
        var b = _gather(geom, rhs)
        guard case .some(ref scalar_heat) = self._scalar_heat else:
            abort("_ensure_scalar_heat() built the system")
        var x = scalar_heat.solve(b)
        return _scatter(geom, x)

    def vector_diffuse(
        mut self, mut geom: Some[IntrinsicGeometry], rhs: VertexData[Vector2]
    ) raises GeometryError -> VertexData[Vector2]:
        """Takes one step of vector heat flow: `(M + t L_conn)^-1 rhs`,
        tangent vectors as complex numbers.

        Args:
            geom: The geometry the solver was built from.
            rhs: The right-hand side at each vertex, in its tangent basis.

        Returns:
            The solution at each vertex, in its tangent basis.

        Raises:
            GeometryError: If the geometry has another number of vertices.
        """
        self._check(geom)
        self._ensure_vector_heat(geom)
        geom.require[Quantity.VERTEX_INDICES]()
        ref mesh = geom.mesh()
        ref index = geom.vertex_indices()
        var b = real_vector(2 * self._n_vertices)
        for v in mesh.vertices():
            _add_complex(b, index[v], rhs[v])
        guard case .some(ref vector_heat) = self._vector_heat else:
            abort("_ensure_vector_heat() built the system")
        var x = vector_heat.solve(b)
        var out = VertexData[Vector2](mesh, Vector2.zero())
        for v in mesh.vertices():
            out[v] = _complex_at(x, index[v])
        geom.unrequire[Quantity.VERTEX_INDICES]()
        return out^

    def poisson_solve(
        mut self, mut geom: Some[IntrinsicGeometry], rhs: VertexData[Float64]
    ) raises GeometryError -> VertexData[Float64]:
        """Solves `L x = rhs`.

        `L` is singular (constants on each connected component), so `rhs`
        is first projected onto its range (its mean removed on each
        component), and of the solutions the one that is zero at each
        component's first vertex is returned.

        Args:
            geom: The geometry the solver was built from.
            rhs: The right-hand side at each vertex.

        Returns:
            The solution at each vertex.

        Raises:
            GeometryError: If the geometry has another number of vertices.
        """
        self._check(geom)
        self._ensure_poisson(geom)
        var b = _gather(geom, rhs)
        guard case .some(ref poisson) = self._poisson else:
            abort("_ensure_poisson() built the system")
        var x = poisson.solve(b)
        return _scatter(geom, x)

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _check(self, mut geom: Some[IntrinsicGeometry]) raises GeometryError:
        """Raises if the geometry has another number of vertices."""
        var n = geom.mesh().n_vertices()
        if n != self._n_vertices:
            raise GeometryError(
                .mismatch,
                (
                    t"VectorHeatMethodSolver: built on"
                    t" {self._n_vertices} vertices, given a geometry with {n}"
                ),
            )

    def _ensure_scalar_heat(
        mut self, mut geom: Some[IntrinsicGeometry]
    ) raises GeometryError:
        """Builds and factors the scalar heat operator, unless it is."""
        if self._scalar_heat:
            return
        geom.require[Quantity.COTAN_LAPLACIAN]()
        var op = CSRMatrix.diag(self._mass) + (
            geom.cotan_laplacian() * self.short_time
        )
        self._scalar_heat = SparseCholesky(op)
        geom.unrequire[Quantity.COTAN_LAPLACIAN]()

    def _ensure_vector_heat(
        mut self, mut geom: Some[IntrinsicGeometry]
    ) raises GeometryError:
        """Builds and factors the vector heat operator, unless it is."""
        if self._vector_heat:
            return
        comptime Q = Quantity
        geom.require[Q.VERTEX_CONNECTION_LAPLACIAN]()
        var mass = List[Float64](capacity=2 * self._n_vertices)
        for m in self._mass:
            mass.append(m)
            mass.append(m)
        var op = CSRMatrix.diag(mass) + (
            geom.vertex_connection_laplacian() * self.short_time
        )
        geom.unrequire[Q.VERTEX_CONNECTION_LAPLACIAN]()
        # definite if every edge is Delaunay (and then usually in practice;
        # geometry-central falls back when it is not)
        geom.require[Q.EDGE_COTAN_WEIGHTS]()
        var is_delaunay = True
        for e in geom.mesh().edges():
            if geom.edge_cotan_weights()[e] < -1e-6:
                is_delaunay = False
                break
        geom.unrequire[Q.EDGE_COTAN_WEIGHTS]()
        self._vector_heat = CholeskyOrLU(op, try_cholesky=is_delaunay)

    def _ensure_affine_heat(
        mut self, mut geom: Some[IntrinsicGeometry]
    ) raises GeometryError:
        """Builds and factors the affine heat operator, unless it is."""
        if self._affine_heat:
            return
        comptime Q = Quantity
        geom.require[Q.VERTEX_INDICES]()
        geom.require[Q.EDGE_COTAN_WEIGHTS]()
        geom.require[Q.HALFEDGE_VECTORS_IN_VERTEX]()
        geom.require[Q.VERTEX_DUAL_AREAS]()
        ref mesh = geom.mesh()
        ref index = geom.vertex_indices()
        ref weights = geom.edge_cotan_weights()
        ref vectors = geom.halfedge_vectors_in_vertex()
        var rows = List[Int]()
        var cols = List[Int]()
        var vals = List[Float64]()
        for he in mesh.halfedges():
            var e_ij = vectors[he]
            var e_ji = vectors[mesh.twin(he)]
            var rot = -e_ij / e_ji
            var t = -e_ij
            # rotation from T_j to T_i, then a translation in T_i
            _add_block(
                rows,
                cols,
                vals,
                index[mesh.vertex(he)],
                index[mesh.tip_vertex(he)],
                weights[mesh.edge(he)],
                rot,
                t,
            )
        var areas = List[Float64](length=self._n_vertices, fill=0.0)
        for v in mesh.vertices():
            areas[index[v]] = geom.vertex_dual_areas()[v]
        var op = _affine_heat_operator(
            rows^, cols^, vals^, areas, self.short_time
        )
        geom.unrequire[Q.VERTEX_INDICES]()
        geom.unrequire[Q.EDGE_COTAN_WEIGHTS]()
        geom.unrequire[Q.HALFEDGE_VECTORS_IN_VERTEX]()
        geom.unrequire[Q.VERTEX_DUAL_AREAS]()
        # not symmetric (the translations), so LU
        self._affine_heat = SparseLU(op)

    def _ensure_poisson(
        mut self, mut geom: Some[IntrinsicGeometry]
    ) raises GeometryError:
        """Builds and factors the grounded Laplacian, unless it is."""
        if self._poisson:
            return
        comptime Q = Quantity
        geom.require[Q.COTAN_LAPLACIAN]()
        geom.require[Q.VERTEX_INDICES]()
        var component = _vertex_components(geom.mesh(), geom.vertex_indices())
        self._poisson = _Poisson(geom.cotan_laplacian(), component^)
        geom.unrequire[Q.COTAN_LAPLACIAN]()
        geom.unrequire[Q.VERTEX_INDICES]()

    def _log_map_vector_heat(
        mut self, mut geom: Some[IntrinsicGeometry], source: Vertex
    ) raises GeometryError -> VertexData[Vector2]:
        """Returns the log map about a vertex by `VECTOR_HEAT`."""
        comptime Q = Quantity
        self._ensure_vector_heat(geom)
        self._ensure_poisson(geom)
        geom.require[Q.FACE_AREAS]()
        geom.require[Q.EDGE_LENGTHS]()
        geom.require[Q.CORNER_ANGLES]()
        geom.require[Q.EDGE_COTAN_WEIGHTS]()
        geom.require[Q.HALFEDGE_VECTORS_IN_VERTEX]()
        geom.require[Q.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
        geom.require[Q.VERTEX_INDICES]()
        ref mesh = geom.mesh()
        ref index = geom.vertex_indices()
        var n = self._n_vertices
        var src = index[source]

        # the radial field: diffused from the outward unit vectors around
        # the source, normalized
        var radial_rhs = real_vector(2 * n)
        _add_vertex_outward_ball(geom, source, radial_rhs)
        guard case .some(ref vector_heat) = self._vector_heat else:
            abort("_ensure_vector_heat() built the system")
        var radial = vector_heat.solve(radial_rhs)
        for i in range(n):
            var z = _normalized(_complex_at(radial, i))
            # SAFETY: `radial` has `2 n` entries.
            radial.unsafe_set(2 * i, z.x)
            radial.unsafe_set(2 * i + 1, z.y)
        # SAFETY: `radial` has `2 n` entries, and `src` is below `n`: the source
        # is a vertex of the mesh (`compute_log_map()` checks it).
        radial.unsafe_set(2 * src, 0.0)
        radial.unsafe_set(2 * src + 1, 0.0)

        # the horizontal field: the source's first basis vector,
        # transported
        var horizontal_rhs = real_vector(2 * n)
        # SAFETY: As for `radial` above.
        horizontal_rhs.unsafe_set(2 * src, 1.0)
        var horizontal = vector_heat.solve(horizontal_rhs)

        # the distance: the radial field integrated (its divergence by
        # the cotan weights, along each edge the mean of its two ends)
        ref transport = geom.transport_vectors_along_halfedge()
        ref vectors = geom.halfedge_vectors_in_vertex()
        ref weights = geom.edge_cotan_weights()
        var divergence = real_vector(n)
        for he in mesh.halfedges():
            var i = index[mesh.vertex(he)]
            var at_tail = _complex_at(radial, i)
            var at_tip = _complex_at(radial, index[mesh.tip_vertex(he)])
            var tip_at_tail = transport[mesh.twin(he)] * at_tip
            var at_edge = 0.5 * (at_tail + tip_at_tail)
            var along = at_edge.dot(vectors[he])
            var w = weights[mesh.edge(he)]
            # SAFETY: `divergence` has an entry per vertex, and a live
            # halfedge's tail is live, with a dense index below `n`.
            divergence.unsafe_set(i, divergence.unsafe_get(i) + -w * along)
        guard case .some(ref poisson) = self._poisson else:
            abort("_ensure_poisson() built the system")
        var distance = poisson.solve(divergence)
        # SAFETY: `distance` has `n` entries, and `src` is below `n`, as above.
        var shift = 0.0 - distance.unsafe_get(src)

        var out = VertexData[Vector2](mesh, Vector2.zero())
        for v in mesh.vertices():
            var i = index[v]
            var direction = _complex_at(radial, i) / _normalized(
                _complex_at(horizontal, i)
            )
            # SAFETY: `distance` has `n` entries, and `v` is live, so `i` is
            # below `n`.
            out[v] = direction * (distance.unsafe_get(i) + shift)
        geom.unrequire[Q.FACE_AREAS]()
        geom.unrequire[Q.EDGE_LENGTHS]()
        geom.unrequire[Q.CORNER_ANGLES]()
        geom.unrequire[Q.EDGE_COTAN_WEIGHTS]()
        geom.unrequire[Q.HALFEDGE_VECTORS_IN_VERTEX]()
        geom.unrequire[Q.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
        geom.unrequire[Q.VERTEX_INDICES]()
        return out^

    def _log_map_affine_local(
        mut self, mut geom: Some[IntrinsicGeometry], source: Vertex
    ) raises GeometryError -> VertexData[Vector2]:
        """Returns the log map about a vertex by `AFFINE_LOCAL`."""
        self._ensure_vector_heat(geom)
        self._ensure_affine_heat(geom)
        var parallel = self.transport_tangent_vector(
            geom, source, Vector2(1.0, 0.0)
        )
        geom.require[Quantity.VERTEX_INDICES]()
        ref mesh = geom.mesh()
        ref index = geom.vertex_indices()
        # the source's origin, (0, 0) in homogeneous coordinates
        var rhs = real_vector(3 * self._n_vertices)
        # SAFETY: `rhs` has three entries per vertex, and the source is a vertex
        # of the mesh (`compute_log_map()` checks it), so its dense index is
        # below `_n_vertices`.
        rhs.unsafe_set(3 * index[source] + 2, 1.0)
        guard case .some(ref affine_heat) = self._affine_heat else:
            abort("_ensure_affine_heat() built the system")
        var solution = affine_heat.solve(rhs)
        var out = VertexData[Vector2](mesh, Vector2.zero())
        for v in mesh.vertices():
            var i = index[v]
            # SAFETY: The solution has three entries per vertex, and `v` is
            # live, so `i` is below `_n_vertices`.
            var coord = Vector2(
                solution.unsafe_get(3 * i), solution.unsafe_get(3 * i + 1)
            )
            coord /= solution.unsafe_get(3 * i + 2)
            # into the source's frame
            out[v] = coord / parallel[v]
        geom.unrequire[Quantity.VERTEX_INDICES]()
        return out^

    def _log_map_affine_adaptive(
        mut self, mut geom: Some[IntrinsicGeometry], source: Vertex
    ) raises GeometryError -> VertexData[Vector2]:
        """Returns the log map about a vertex by `AFFINE_ADAPTIVE`."""
        comptime Q = Quantity
        var parallel = self.transport_tangent_vector(
            geom, source, Vector2(1.0, 0.0)
        )
        geom.require[Q.VERTEX_INDICES]()
        geom.require[Q.VERTEX_DUAL_AREAS]()
        geom.require[Q.EDGE_COTAN_WEIGHTS]()
        geom.require[Q.HALFEDGE_VECTORS_IN_VERTEX]()
        ref mesh = geom.mesh()
        ref index = geom.vertex_indices()
        ref weights = geom.edge_cotan_weights()
        ref vectors = geom.halfedge_vectors_in_vertex()
        # the developing connection in the frame of the transported
        # vector: a translation only (depends on the source, so it is
        # factored for each)
        var rows = List[Int]()
        var cols = List[Int]()
        var vals = List[Float64]()
        for he in mesh.halfedges():
            var tail = mesh.vertex(he)
            var t = -vectors[he] / parallel[tail]
            _add_block(
                rows,
                cols,
                vals,
                index[tail],
                index[mesh.tip_vertex(he)],
                weights[mesh.edge(he)],
                Vector2(1.0, 0.0),
                t,
            )
        var areas = List[Float64](length=self._n_vertices, fill=0.0)
        for v in mesh.vertices():
            areas[index[v]] = geom.vertex_dual_areas()[v]
        var op = _affine_heat_operator(
            rows^, cols^, vals^, areas, self.short_time
        )
        var solver = SparseLU(op)
        var rhs = real_vector(3 * self._n_vertices)
        # SAFETY: `rhs` has three entries per vertex, and the source is a vertex
        # of the mesh (`compute_log_map()` checks it), so its dense index is
        # below `_n_vertices`.
        rhs.unsafe_set(3 * index[source] + 2, 1.0)
        var solution = solver.solve(rhs)
        var out = VertexData[Vector2](mesh, Vector2.zero())
        for v in mesh.vertices():
            var i = index[v]
            # SAFETY: The solution has three entries per vertex, and `v` is
            # live, so `i` is below `_n_vertices`.
            var coord = Vector2(
                solution.unsafe_get(3 * i), solution.unsafe_get(3 * i + 1)
            )
            coord /= solution.unsafe_get(3 * i + 2)
            out[v] = coord
        geom.unrequire[Q.VERTEX_INDICES]()
        geom.unrequire[Q.VERTEX_DUAL_AREAS]()
        geom.unrequire[Q.EDGE_COTAN_WEIGHTS]()
        geom.unrequire[Q.HALFEDGE_VECTORS_IN_VERTEX]()
        return out^


def _gather(
    mut geom: Some[IntrinsicGeometry], data: VertexData[Float64]
) raises GeometryError -> RealArray:
    """Returns `data` as a vector by dense vertex index."""
    geom.require[Quantity.VERTEX_INDICES]()
    ref mesh = geom.mesh()
    var out = real_vector(mesh.n_vertices())
    for v in mesh.vertices():
        # SAFETY: `out` has an entry per vertex, and the live vertices' dense
        # indices are below that.
        out.unsafe_set(geom.vertex_indices()[v], data[v])
    geom.unrequire[Quantity.VERTEX_INDICES]()
    return out^


def _scatter(
    mut geom: Some[IntrinsicGeometry], x: RealArray
) raises GeometryError -> VertexData[Float64]:
    """Returns a vector by dense vertex index as vertex data."""
    geom.require[Quantity.VERTEX_INDICES]()
    ref mesh = geom.mesh()
    var out = VertexData[Float64](mesh, 0.0)
    for v in mesh.vertices():
        # SAFETY: The callers pass a solution with an entry per vertex, and the
        # live vertices' dense indices are below that.
        out[v] = x.unsafe_get(geom.vertex_indices()[v])
    geom.unrequire[Quantity.VERTEX_INDICES]()
    return out^


def _height(
    mesh: ManifoldSurfaceMesh,
    areas: FaceData[Float64],
    lengths: EdgeData[Float64],
    he: Halfedge,
) -> Float64:
    """Returns the height of `he`'s triangle above the edge opposite
    `he`'s tail."""
    return 2.0 * areas[mesh.face(he)] / lengths[mesh.edge(mesh.next(he))]


def _add_vertex_outward_ball(
    mut geom: Some[IntrinsicGeometry], vert: Vertex, mut rhs: RealArray
):
    """Adds the right-hand side of the radial field to `rhs`: the outward
    unit vector field of a small ball about `vert`, integrated against the
    hat functions (Vector Heat Method, Appendix A).

    Needs face areas, edge lengths, corner angles, halfedge vectors in
    vertex, and vertex indices required."""
    ref mesh = geom.mesh()
    ref index = geom.vertex_indices()
    ref areas = geom.face_areas()
    ref lengths = geom.edge_lengths()
    ref angles = geom.corner_angles()
    ref vectors = geom.halfedge_vectors_in_vertex()

    var i_center = index[vert]
    for he in mesh.outgoing_halfedges(vert):
        var twin = mesh.twin(he)
        var i_neighbor = index[mesh.vertex(twin)]
        var along_twin = vectors[twin].normalize()
        # the face of he
        if mesh.is_interior(he):
            var h = _height(mesh, areas, lengths, mesh.next(he))
            var theta = angles[mesh.corner(he)]
            var val = Vector2(
                -theta * sin(theta) / (2.0 * h),
                (theta * cos(theta) - sin(theta)) / (2.0 * h),
            )
            _add_complex(rhs, i_neighbor, val * along_twin)
        # the face of its twin
        if mesh.is_interior(twin):
            var h = _height(mesh, areas, lengths, twin)
            var theta = angles[mesh.corner(mesh.next(twin))]
            var val = Vector2(
                -theta * sin(theta) / (2.0 * h),
                -(theta * cos(theta) - sin(theta)) / (2.0 * h),
            )
            _add_complex(rhs, i_neighbor, val * along_twin)
        # the center vertex
        if mesh.is_interior(he):
            var h = _height(mesh, areas, lengths, he)
            var theta = angles[mesh.corner(he)]
            var gamma = angles[mesh.corner(mesh.next(he))]
            var alpha = pi / 2.0 - gamma
            var val = Vector2(
                -(theta * cos(alpha) + cos(alpha - theta) * sin(theta))
                / (2.0 * h),
                -(cos(alpha) - cos(alpha - 2 * theta) + 2 * theta * sin(alpha))
                / (4.0 * h),
            )
            _add_complex(rhs, i_center, val * vectors[he].normalize())
