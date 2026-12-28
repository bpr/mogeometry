# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# polygon_mesh_heat_solver.h and src/surface/polygon_mesh_heat_solver.cpp
# (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and
# the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Computes geodesic distance, extends scalars, transports tangent
vectors, and computes signed distance on polygon meshes by heat flow.

`PolygonMeshHeatSolver` runs the heat method (Crane et al.), the vector
heat method (Sharp et al.), and the signed heat method (Feng and Crane)
on a mesh of any polygons, with the polygon operators of Bunge et al.
("Polygon Laplacian Made Simple", 2020): the Laplacian, the lumped mass,
the gradient and divergence on each face's fan of triangles about its
virtual vertex, and the vertex connection Laplacian
(`EmbeddedGeometry.simple_polygon_laplacian()` and the others). On a
triangle mesh the Laplacian and mass are the cotan ones, and the vector
operators use the tangent planes of the vertex normals.

Sources are vertices. The time is `t_coef` times the mean edge length
squared. The heat operators `M + t L` and `M + t L_conn` and the
Laplacian are factored when a query first needs them and then reused.

- `compute_distance()`: heat flowed from the sources, its gradient
  normalized in each fan triangle, integrated by a Poisson solve, and
  shifted so that its minimum is zero.
- `extend_scalars()`: the values at the sources, heat flowed, divided by
  the flowed indicator of the sources.
- `transport_tangent_vectors()`: the source vectors flowed under the
  connection Laplacian and normalized; with sources of one length, that
  length, else the lengths extended as scalars.
- `compute_signed_distance()`: the curves' normals in the vertex tangent
  planes flowed under the connection Laplacian, averaged onto the fan
  triangles, normalized there, and integrated, with the curves held to one
  level set (`LevelSetConstraint.ZERO_SET`, zero on them), each to a
  level set of its own (`MULTIPLE`), or free (`NONE`); except with
  `ZERO_SET`, the result is shifted to a mean of zero along the curves.
  It is negative on a curve's left (the side its normals,
  `normal x tangent`, point to), positive on its right.

*Differences from geometry-central:* queries take the geometry the
solver was built from (as the other solvers'; AGENTS.md, Architecture);
the sources and their values or vectors are two lists. Every query
raises without sources, as geometry-central asserts. A source repeated
in `extend_scalars()` gets the mean of its values (geometry-central
keeps the last). A zero or not finite source vector raises, as in
`VectorHeatMethodSolver` (geometry-central gives NaNs). A curve of
fewer than two vertices, consecutive vertices that coincide, and a curve
with vertices in two connected components raise. A gradient or averaged
vector that is exactly zero stays zero instead of becoming NaN. The
singular solves are grounded, as elsewhere in the port (AGENTS.md,
Architecture), and each connected component is shifted on its own:
geometry-central shifts the whole mesh at once, leaving each further
component at an arbitrary offset. Where a component has no source the
distance is infinite and the signed distance, extended scalars, and
transported vectors are NaN.

geometry-central's signed distance says it normalizes the diffused
vectors at the vertices, but its `g / g.norm();` does nothing, so they
are averaged onto the fan triangles as they are. The port does the same:
normalizing at the vertices changes the result by 0.7 to 10% of its
largest value on the reference meshes, but is no more accurate (against
the exact distance to the curves on bob_small, a mean error of 0.0807
against 0.0794, and no better in any of the seven queries).

*Where geometry-central is wrong:*

- Its vertex connection Laplacian drops the couplings across the
  diagonals of quads and larger faces (see
  `compute_simple_polygon_vertex_connection_laplacian()`, which couples
  every pair). On a sphere of quads, a vector transported from the pole
  along the meridians keeps its angle to them; geometry-central's is off
  by 150 to 160 degrees on average at 8, 12, and 24 rings, the port's by
  0.44, 0.21, and 0.053. On the reference meshes the two differ by up to
  180 degrees in transport and 10% in signed distance.
- Its `NONE` and `MULTIPLE` solves are singular (the Laplacian's
  constants; with `MULTIPLE`, a closed curve's last vertex also adds a
  zero row): its `MULTIPLE` throws on every reference mesh. The port
  grounds them and adds one constraint for each vertex a curve brings to
  its level set (a spanning forest of the constraints, so they are
  independent).
- Its header describes the time as `t_coef` times the longest polygon
  diagonal; the code uses the mean edge length squared, as here.

Examples:

```mojo
var solver = PolygonMeshHeatSolver(geom)
var d = solver.compute_distance(geom, v)
var s = solver.extend_scalars(geom, [v, w], [1.0, 2.0])
var x = solver.transport_tangent_vector(geom, v, Vector2(1.0, 0.0))
var phi = solver.compute_signed_distance(geom, [[a, b, c, a]])
```
"""

from std.math import inf, isfinite, nan
from std.os import abort

from molina import CSRMatrix, RealArray, real_vector

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.embedded_geometry_interface import EmbeddedGeometry
from mogeometry.surface.halfedge_element_types import Vertex, VertexData
from mogeometry.surface.signed_heat_method import (
    LevelSetConstraint,
    _Constraints,
    _solve_with_constraints,
)
from mogeometry.surface.vector_heat_method import (
    _Poisson,
    _add_complex,
    _complex_at,
    _normalized,
    _vertex_components,
)
from mogeometry.utilities.disjoint_sets import DisjointSets
from mogeometry.utilities.element import _check_element
from mogeometry.utilities.linear_algebra_utilities import CholeskyOrLU
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


struct PolygonMeshHeatSolver(Movable):
    """Computes distance, scalar extension, vector transport, and signed
    distance on a polygon mesh by heat flow, with its linear systems
    factored on first use and kept for repeated queries.

    This is geometry-central's `PolygonMeshHeatSolver`.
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
    """The lumped mass of each vertex, by dense index."""
    var _laplacian: CSRMatrix
    """The polygon Laplacian."""
    var _component: List[Int]
    """The connected component of each vertex, by dense index."""
    var _n_components: Int
    """The number of connected components."""
    var _scalar_heat: Optional[CholeskyOrLU]
    """The factored scalar heat operator `M + t L`, once built."""
    var _vector_heat: Optional[CholeskyOrLU]
    """The factored vector heat operator `M + t L_conn`, once built."""
    var _poisson: Optional[_Poisson]
    """The factored, grounded Laplacian, once built."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self, mut geom: Some[EmbeddedGeometry], t_coef: Float64 = 1.0
    ) raises GeometryError:
        """Prepares the solver; the systems are built when first needed.

        Args:
            geom: The geometry of a polygon mesh (its quantities are
                required and unrequired; the solver keeps no reference).
            t_coef: The time step, as a multiple of the mean edge length
                squared (defaults to 1).

        Raises:
            GeometryError: If the mesh has no edges, or `t_coef` is not positive
                and finite.
        """
        if not (t_coef > 0.0) or not isfinite(t_coef):
            raise GeometryError(
                .value, t"PolygonMeshHeatSolver: t_coef is {t_coef}"
            )
        comptime Q = Quantity
        geom.require[Q.EDGE_LENGTHS]()
        geom.require[Q.SIMPLE_POLYGON_VERTEX_LUMPED_MASS_MATRIX]()
        geom.require[Q.SIMPLE_POLYGON_LAPLACIAN]()
        geom.require[Q.VERTEX_INDICES]()
        ref mesh = geom.mesh()
        if mesh.n_edges() == 0:
            raise GeometryError(
                .unsupported, "PolygonMeshHeatSolver: the mesh has no edges"
            )
        var mean_edge_length = 0.0
        for e in mesh.edges():
            mean_edge_length += geom.edge_lengths()[e]
        mean_edge_length /= Float64(mesh.n_edges())
        self.t_coef = t_coef
        self.short_time = t_coef * mean_edge_length * mean_edge_length
        self._n_vertices = mesh.n_vertices()
        var diag = geom.simple_polygon_vertex_lumped_mass_matrix().diagonal()
        self._mass = List[Float64](capacity=self._n_vertices)
        for i in range(self._n_vertices):
            # SAFETY: The mass matrix is square, with a row per vertex, so its
            # diagonal has `_n_vertices` entries.
            self._mass.append(diag.unsafe_get(i))
        self._laplacian = geom.simple_polygon_laplacian().copy()
        self._component = _vertex_components(mesh, geom.vertex_indices())
        self._n_components = 0
        for c in self._component:
            self._n_components = max(self._n_components, c + 1)
        self._scalar_heat = None
        self._vector_heat = None
        self._poisson = None
        geom.unrequire[Q.VERTEX_INDICES]()
        geom.unrequire[Q.SIMPLE_POLYGON_LAPLACIAN]()
        geom.unrequire[Q.SIMPLE_POLYGON_VERTEX_LUMPED_MASS_MATRIX]()
        geom.unrequire[Q.EDGE_LENGTHS]()

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def compute_distance(
        mut self, mut geom: Some[EmbeddedGeometry], source: Vertex
    ) raises GeometryError -> VertexData[Float64]:
        """Computes the geodesic distance from a vertex.

        Args:
            geom: The geometry the solver was built from.
            source: The source vertex.

        Returns:
            The distance at each vertex (infinite in other connected
            components).

        Raises:
            GeometryError: If the geometry has another number of vertices, or a
                source is not a vertex of the mesh (out of range or deleted).
        """
        return self.compute_distance(geom, [source])

    def compute_distance(
        mut self, mut geom: Some[EmbeddedGeometry], sources: List[Vertex]
    ) raises GeometryError -> VertexData[Float64]:
        """Computes the geodesic distance from the nearest of several
        vertices.

        Heat flowed from the sources has a gradient pointing toward them;
        normalized in each fan triangle and integrated, it gives the
        distance, shifted so that its minimum in each connected component
        is zero.

        Args:
            geom: The geometry the solver was built from.
            sources: The source vertices (a repeated one counts more in
                the heat flow).

        Returns:
            The distance at each vertex (infinite in a connected
            component without a source).

        Raises:
            GeometryError: If there are no sources, the geometry has another
                number of vertices, or a source is not a vertex of the mesh (out
                of range or deleted).
        """
        self._check(geom)
        if len(sources) == 0:
            raise GeometryError(
                .value, "PolygonMeshHeatSolver.compute_distance: no sources"
            )
        for v in sources:
            _check_element(
                geom.mesh(), v, "PolygonMeshHeatSolver.compute_distance"
            )
        self._ensure_scalar_heat()
        self._ensure_poisson()
        comptime Q = Quantity
        geom.require[Q.VERTEX_INDICES]()
        geom.require[Q.SIMPLE_POLYGON_GRADIENT_MATRIX]()
        geom.require[Q.SIMPLE_POLYGON_DIVERGENCE_MATRIX]()
        ref mesh = geom.mesh()
        ref index = geom.vertex_indices()
        var n = self._n_vertices
        var rho = real_vector(n)
        # SAFETY: `rho` has `n` entries, one per vertex, and the sources are
        # vertices of the mesh (checked above), so their dense indices are below
        # `n`.
        for v in sources:
            var i = index[v]
            rho.unsafe_set(i, rho.unsafe_get(i) + 1.0)
        guard case .some(ref scalar_heat) = self._scalar_heat else:
            abort("_ensure_scalar_heat() built the system")
        var x = scalar_heat.solve(rho)

        # normalize the gradient in each fan triangle
        ref gradient = geom.simple_polygon_gradient_matrix()
        var y = gradient @ x
        var k = 0
        # SAFETY: The gradient has three rows per fan triangle, and `y` an
        # entry per row.
        while k < gradient.nrows:
            var g = Vector3(
                y.unsafe_get(k), y.unsafe_get(k + 1), y.unsafe_get(k + 2)
            )
            var norm = g.norm()
            if norm > 0.0:
                for j in range(3):
                    y.unsafe_set(k + j, y.unsafe_get(k + j) / norm)
            k += 3

        var div = geom.simple_polygon_divergence_matrix() @ y
        guard case .some(ref poisson) = self._poisson else:
            abort("_ensure_poisson() built the system")
        var distances = poisson.solve(div)

        # shift each component's minimum to zero
        var has_source = List[Bool](length=self._n_components, fill=False)
        for v in sources:
            has_source[self._component[index[v]]] = True
        var low = List[Float64](length=self._n_components, fill=inf[.float64]())
        for i in range(n):
            var c = self._component[i]
            # SAFETY: The solution has an entry per vertex: `n`.
            low[c] = min(low[c], distances.unsafe_get(i))
        var out = VertexData[Float64](mesh, 0.0)
        for v in mesh.vertices():
            var i = index[v]
            var c = self._component[i]
            if has_source[c]:
                # SAFETY: `distances` has an entry per vertex, and `v` is live,
                # so its dense index is below `n`.
                out[v] = distances.unsafe_get(i) - low[c]
            else:
                out[v] = inf[.float64]()
        geom.unrequire[Q.SIMPLE_POLYGON_DIVERGENCE_MATRIX]()
        geom.unrequire[Q.SIMPLE_POLYGON_GRADIENT_MATRIX]()
        geom.unrequire[Q.VERTEX_INDICES]()
        return out^

    def extend_scalars(
        mut self,
        mut geom: Some[EmbeddedGeometry],
        sources: List[Vertex],
        values: List[Float64],
    ) raises GeometryError -> VertexData[Float64]:
        """Extends values at vertices to the whole mesh.

        Each vertex gets about the value of the nearest source, smoothly
        blended where two are about as near: the heat-flowed values
        divided by the heat-flowed indicator of the sources.

        Args:
            geom: The geometry the solver was built from.
            sources: The source vertices (a repeated one gets the mean
                of its values).
            values: The value at each source.

        Returns:
            The extended values (NaN in a connected component without a
            source).

        Raises:
            GeometryError: If there are no sources, the lists differ in length,
                the geometry has another number of vertices, or a source is not
                a vertex of the mesh (out of range or deleted).
        """
        self._check(geom)
        if len(sources) != len(values):
            raise GeometryError(
                .shape,
                (
                    t"PolygonMeshHeatSolver.extend_scalars:"
                    t" {len(sources)} sources and {len(values)} values"
                ),
            )
        if len(sources) == 0:
            raise GeometryError(
                .value, "PolygonMeshHeatSolver.extend_scalars: no sources"
            )
        for v in sources:
            _check_element(
                geom.mesh(), v, "PolygonMeshHeatSolver.extend_scalars"
            )
        self._ensure_scalar_heat()
        geom.require[Quantity.VERTEX_INDICES]()
        ref mesh = geom.mesh()
        ref index = geom.vertex_indices()
        var sums = Dict[Int, Float64]()
        var counts = Dict[Int, Int]()
        for k in range(len(sources)):
            var i = index[sources[k]]
            sums[i] = sums.get(i, 0.0) + values[k]
            counts[i] = counts.get(i, 0) + 1
        var data_rhs = real_vector(self._n_vertices)
        var indicator_rhs = real_vector(self._n_vertices)
        # SAFETY: Both vectors have an entry per vertex, and the sources are
        # vertices of the mesh (checked above), so their dense indices are below
        # that.
        for item in sums.items():
            var i = item.key
            data_rhs.unsafe_set(i, item.value / Float64(counts.get(i, 1)))
            indicator_rhs.unsafe_set(i, 1.0)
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
        mut geom: Some[EmbeddedGeometry],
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
        return self.transport_tangent_vectors(geom, [source], [vector])

    def transport_tangent_vectors(
        mut self,
        mut geom: Some[EmbeddedGeometry],
        sources: List[Vertex],
        vectors: List[Vector2],
    ) raises GeometryError -> VertexData[Vector2]:
        """Extends tangent vectors at vertices to a smooth field, each
        transported from the nearest source.

        The vectors are flowed under the connection Laplacian (a longer
        one weighs more where two meet) and normalized. If all the
        vectors have the same length (to 1e-10 relative), every vector
        gets that length; otherwise the lengths are extended as scalars
        (`extend_scalars()`).

        Args:
            geom: The geometry the solver was built from.
            sources: The source vertices.
            vectors: The vector at each source, in its tangent basis.

        Returns:
            The field at each vertex, in its tangent basis (NaN in a
            connected component without a source).

        Raises:
            GeometryError: If there are no sources, the lists differ in length,
                a vector is zero or not finite, the geometry has another number
                of vertices, or a source is not a vertex of the mesh (out of
                range or deleted).
        """
        self._check(geom)
        if len(sources) != len(vectors):
            raise GeometryError(
                .shape,
                (
                    t"PolygonMeshHeatSolver.transport_tangent_vectors:"
                    t" {len(sources)} sources and {len(vectors)} vectors"
                ),
            )
        if len(sources) == 0:
            raise GeometryError(
                .value,
                "PolygonMeshHeatSolver.transport_tangent_vectors: no sources",
            )
        for v in sources:
            _check_element(
                geom.mesh(),
                v,
                "PolygonMeshHeatSolver.transport_tangent_vectors",
            )
        for k in range(len(vectors)):
            var n2 = vectors[k].norm2()
            if not (n2 > 0) or not isfinite(n2):
                raise GeometryError(
                    .value,
                    (
                        t"PolygonMeshHeatSolver.transport_tangent_vectors:"
                        t" source vector {k} is {vectors[k]}"
                    ),
                )
        var first_norm = vectors[0].norm()
        var norms_all_same = True
        var magnitudes = List[Float64](capacity=len(vectors))
        for k in range(len(vectors)):
            var this_norm = vectors[k].norm()
            magnitudes.append(this_norm)
            if abs(first_norm - this_norm) > max(first_norm, this_norm) * 1e-10:
                norms_all_same = False
        self._ensure_vector_heat(geom)

        geom.require[Quantity.VERTEX_INDICES]()
        var rhs = real_vector(2 * self._n_vertices)
        for k in range(len(sources)):
            _add_complex(rhs, geom.vertex_indices()[sources[k]], vectors[k])
        var dense = List[Int](capacity=self._n_vertices)
        for v in geom.mesh().vertices():
            dense.append(geom.vertex_indices()[v])
        geom.unrequire[Quantity.VERTEX_INDICES]()

        guard case .some(ref vector_heat) = self._vector_heat else:
            abort("_ensure_vector_heat() built the system")
        var solution = vector_heat.solve(rhs)
        var out = VertexData[Vector2](geom.mesh(), Vector2.zero())
        if norms_all_same:
            var k = 0
            for v in geom.mesh().vertices():
                out[v] = (
                    _normalized(_complex_at(solution, dense[k])) * first_norm
                )
                k += 1
            return out^
        var lengths = self.extend_scalars(geom, sources, magnitudes)
        var k = 0
        for v in geom.mesh().vertices():
            var direction = _complex_at(solution, dense[k]).normalize()
            out[v] = direction * lengths[v]
            k += 1
        return out^

    def compute_signed_distance(
        mut self,
        mut geom: Some[EmbeddedGeometry],
        curves: List[List[Vertex]],
        level_set_constraint: LevelSetConstraint = LevelSetConstraint.ZERO_SET,
    ) raises GeometryError -> VertexData[Float64]:
        """Computes the signed geodesic distance to curves of vertices.

        Each segment's normal (the vertex normal crossed with the segment
        projected into the vertex's tangent plane, at both ends) is flowed
        under the connection Laplacian, averaged onto the fan triangles,
        normalized there, and integrated. The segments need not be edges.

        Args:
            geom: The geometry the solver was built from.
            curves: The curves, each a list of vertices (repeat the first
                at the end to close one).
            level_set_constraint: The level sets the curves are held to
                (defaults to `ZERO_SET`: zero on every curve).

        Returns:
            The signed distance at each vertex: negative on the curves'
            left, positive on their right (NaN in a connected component
            without a curve).

        Raises:
            GeometryError: If there are no curves, a curve has fewer than two
                vertices, consecutive vertices coincide, a curve has vertices in
                two connected components, the curves' normals cancel, the
                geometry has another number of vertices, or a curve's vertex is
                not a vertex of the mesh (out of range or deleted).
        """
        self._check(geom)
        if len(curves) == 0:
            raise GeometryError(
                .value,
                "PolygonMeshHeatSolver.compute_signed_distance: no curves",
            )
        for ref curve in curves:
            for v in curve:
                _check_element(
                    geom.mesh(),
                    v,
                    "PolygonMeshHeatSolver.compute_signed_distance",
                )
        self._ensure_vector_heat(geom)
        self._ensure_poisson()
        comptime Q = Quantity
        geom.require[Q.VERTEX_INDICES]()
        geom.require[Q.FACE_INDICES]()
        geom.require[Q.VERTEX_NORMALS]()
        geom.require[Q.VERTEX_TANGENT_BASIS]()
        geom.require[Q.SIMPLE_POLYGON_PROLONGATION_MATRIX]()
        geom.require[Q.SIMPLE_POLYGON_DIVERGENCE_MATRIX]()
        ref mesh = geom.mesh()
        ref index = geom.vertex_indices()
        ref positions = geom.vertex_positions()
        ref normals = geom.vertex_normals()
        ref basis = geom.vertex_tangent_basis()
        var n = self._n_vertices

        var has_curve = List[Bool](length=self._n_components, fill=False)
        for k in range(len(curves)):
            ref curve = curves[k]
            if len(curve) < 2:
                raise GeometryError(
                    .value,
                    (
                        t"PolygonMeshHeatSolver.compute_signed_distance: curve"
                        t" {k} has fewer than two vertices"
                    ),
                )
            var c = self._component[index[curve[0]]]
            has_curve[c] = True
            for i in range(len(curve)):
                if self._component[index[curve[i]]] != c:
                    raise GeometryError(
                        .index,
                        (
                            t"PolygonMeshHeatSolver.compute_signed_distance:"
                            t" curve {k} has vertices in two connected"
                            t" components"
                        ),
                    )
                if i > 0 and curve[i] == curve[i - 1]:
                    raise GeometryError(
                        .value,
                        (
                            t"PolygonMeshHeatSolver.compute_signed_distance:"
                            t" curve {k} repeats vertex {curve[i]}"
                        ),
                    )

        # the curves' normals in the vertex tangent planes
        var x0 = real_vector(2 * n)
        var any_source = False
        for curve in curves:
            for i in range(len(curve) - 1):
                var a = curve[i]
                var b = curve[i + 1]
                var tangent = positions[b] - positions[a]
                var za = _curve_normal(
                    basis[a].basis_x, basis[a].basis_y, normals[a], tangent
                )
                var zb = _curve_normal(
                    basis[b].basis_x, basis[b].basis_y, normals[b], tangent
                )
                _add_complex(x0, index[a], za)
                _add_complex(x0, index[b], zb)
        for i in range(2 * n):
            # SAFETY: `x0` has `2 n` entries.
            if x0.unsafe_get(i) != 0.0:
                any_source = True
        if not any_source:
            raise GeometryError(
                .geometry,
                (
                    "PolygonMeshHeatSolver.compute_signed_distance: the curves'"
                    " normals cancel"
                ),
            )
        guard case .some(ref vector_heat) = self._vector_heat else:
            abort("_ensure_vector_heat() built the system")
        var xt = vector_heat.solve(x0)

        # in 3D (not normalized: as geometry-central, whose
        # `g / g.norm();` does nothing)
        var yx = real_vector(n)
        var yy = real_vector(n)
        var yz = real_vector(n)
        for v in mesh.vertices():
            var i = index[v]
            var z = _complex_at(xt, i)
            var g = basis[v].basis_x * z.x + basis[v].basis_y * z.y
            # SAFETY: The three vectors have an entry per vertex, and `v` is
            # live, so `i` is below `n`.
            yx.unsafe_set(i, g.x)
            yy.unsafe_set(i, g.y)
            yz.unsafe_set(i, g.z)

        # averaged onto the fan triangles
        ref prolongation = geom.simple_polygon_prolongation_matrix()
        var px = prolongation @ yx
        var py = prolongation @ yy
        var pz = prolongation @ yz
        ref divergence = geom.simple_polygon_divergence_matrix()
        var y = real_vector(divergence.ncols)
        var t = 0
        # SAFETY: The prolongation has a row per vertex, then one per face, so
        # `px`, `py`, and `pz` have entries at the dense vertex index `i0` and
        # `i1` and at `n` plus the dense face index. The divergence has three
        # columns per interior halfedge, and `t` goes up by three at each of
        # them.
        for f in mesh.faces():
            var m = n + geom.face_indices()[f]
            var mid = Vector3(
                px.unsafe_get(m), py.unsafe_get(m), pz.unsafe_get(m)
            )
            for he in mesh.adjacent_halfedges(f):
                var i0 = index[mesh.tail_vertex(he)]
                var i1 = index[mesh.tip_vertex(he)]
                var s = (
                    mid
                    + Vector3(
                        px.unsafe_get(i0), py.unsafe_get(i0), pz.unsafe_get(i0)
                    )
                    + Vector3(
                        px.unsafe_get(i1), py.unsafe_get(i1), pz.unsafe_get(i1)
                    )
                )
                var avg = Vector3(s.x / 3.0, s.y / 3.0, s.z / 3.0)
                var norm = avg.norm()
                if norm > 0.0:
                    avg = Vector3(avg.x / norm, avg.y / norm, avg.z / norm)
                y.unsafe_set(t, avg.x)
                y.unsafe_set(t + 1, avg.y)
                y.unsafe_set(t + 2, avg.z)
                t += 3
        var div = divergence @ y

        var phi: RealArray
        match level_set_constraint:
            case LevelSetConstraint.NONE:
                guard case .some(ref poisson) = self._poisson else:
                    abort("_ensure_poisson() built the system")
                phi = poisson.solve(div)
            case LevelSetConstraint.ZERO_SET:
                phi = self._solve_zero_set(div, index, curves, has_curve)
            case _:
                var a = _level_set_constraints(index, curves, n)
                phi = _solve_with_constraints(
                    self._laplacian, div, mesh, index, a, -1.0
                )

        var shift = List[Float64](length=self._n_components, fill=0.0)
        if level_set_constraint != LevelSetConstraint.ZERO_SET:
            shift = self._curve_averages(
                phi, index, positions, curves, has_curve
            )
        var out = VertexData[Float64](mesh, 0.0)
        for v in mesh.vertices():
            var i = index[v]
            var c = self._component[i]
            if has_curve[c]:
                # SAFETY: `phi` has an entry per vertex, and `v` is live, so
                # its dense index is below `n`.
                out[v] = phi.unsafe_get(i) - shift[c]
            else:
                out[v] = nan[.float64]()
        geom.unrequire[Q.SIMPLE_POLYGON_DIVERGENCE_MATRIX]()
        geom.unrequire[Q.SIMPLE_POLYGON_PROLONGATION_MATRIX]()
        geom.unrequire[Q.VERTEX_TANGENT_BASIS]()
        geom.unrequire[Q.VERTEX_NORMALS]()
        geom.unrequire[Q.FACE_INDICES]()
        geom.unrequire[Q.VERTEX_INDICES]()
        return out^

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _check(self, mut geom: Some[EmbeddedGeometry]) raises GeometryError:
        """Raises if the geometry has another number of vertices."""
        var n = geom.mesh().n_vertices()
        if n != self._n_vertices:
            raise GeometryError(
                .mismatch,
                (
                    t"PolygonMeshHeatSolver: built on"
                    t" {self._n_vertices} vertices, given a geometry with {n}"
                ),
            )

    def _ensure_scalar_heat(mut self) raises GeometryError:
        """Builds and factors the scalar heat operator, unless it is."""
        if self._scalar_heat:
            return
        var op = CSRMatrix.diag(self._mass) + (
            self._laplacian * self.short_time
        )
        self._scalar_heat = CholeskyOrLU(op, try_cholesky=True)

    def _ensure_vector_heat(
        mut self, mut geom: Some[EmbeddedGeometry]
    ) raises GeometryError:
        """Builds and factors the vector heat operator, unless it is."""
        if self._vector_heat:
            return
        comptime Q = Quantity
        geom.require[Q.SIMPLE_POLYGON_VERTEX_CONNECTION_LAPLACIAN]()
        var mass = List[Float64](capacity=2 * self._n_vertices)
        for m in self._mass:
            mass.append(m)
            mass.append(m)
        var op = CSRMatrix.diag(mass) + (
            geom.simple_polygon_vertex_connection_laplacian() * self.short_time
        )
        geom.unrequire[Q.SIMPLE_POLYGON_VERTEX_CONNECTION_LAPLACIAN]()
        self._vector_heat = CholeskyOrLU(op, try_cholesky=True)

    def _ensure_poisson(mut self) raises GeometryError:
        """Builds and factors the grounded Laplacian, unless it is."""
        if self._poisson:
            return
        self._poisson = _Poisson(self._laplacian, self._component.copy())

    def _solve_zero_set(
        self,
        rhs: RealArray,
        index: VertexData[Int],
        curves: List[List[Vertex]],
        has_curve: List[Bool],
    ) raises GeometryError -> RealArray:
        """Solves `L phi = rhs` with `phi` zero at the curves' vertices; a
        component without a curve is grounded at its first vertex, its
        right-hand side's mean removed."""
        var n = self._n_vertices
        var fixed = List[Bool](length=n, fill=False)
        for curve in curves:
            for v in curve:
                fixed[index[v]] = True
        var grounded = List[Bool](length=n, fill=False)
        var seen = List[Bool](length=self._n_components, fill=False)
        var sums = List[Float64](length=self._n_components, fill=0.0)
        var sizes = List[Int](length=self._n_components, fill=0)
        for i in range(n):
            var c = self._component[i]
            if has_curve[c]:
                continue
            # SAFETY: The caller's `rhs` is a product with the divergence, with
            # an entry per vertex: `n`.
            sums[c] += rhs.unsafe_get(i)
            sizes[c] += 1
            if not seen[c]:
                seen[c] = True
                grounded[i] = True
        var b = real_vector(n)
        for i in range(n):
            if fixed[i] or grounded[i]:
                continue
            var c = self._component[i]
            # SAFETY: `rhs` (as above) and `b` have `n` entries.
            var value = rhs.unsafe_get(i)
            if not has_curve[c]:
                value -= sums[c] / Float64(sizes[c])
            b.unsafe_set(i, value)
        ref lap = self._laplacian
        var rows = List[Int]()
        var cols = List[Int]()
        var vals = List[Float64]()
        for i in range(n):
            if fixed[i] or grounded[i]:
                rows.append(i)
                cols.append(i)
                vals.append(1.0)
                continue
            for p in range(lap.indptr[i], lap.indptr[i + 1]):
                var j = lap.indices[p]
                if not fixed[j] and not grounded[j]:
                    rows.append(i)
                    cols.append(j)
                    vals.append(lap.data[p])
        var lhs = CSRMatrix.from_coo(n, n, rows, cols, vals)
        return CholeskyOrLU(lhs, try_cholesky=True).solve(b)

    def _curve_averages(
        self,
        phi: RealArray,
        index: VertexData[Int],
        positions: VertexData[Vector3],
        curves: List[List[Vertex]],
        has_curve: List[Bool],
    ) raises GeometryError -> List[Float64]:
        """Returns the mean of `phi` along the curves of each component
        (the trapezoid rule on each segment's chord)."""
        var shift = List[Float64](length=self._n_components, fill=0.0)
        var total = List[Float64](length=self._n_components, fill=0.0)
        for curve in curves:
            var c = self._component[index[curve[0]]]
            for i in range(len(curve) - 1):
                var ia = index[curve[i]]
                var ib = index[curve[i + 1]]
                var length = (
                    positions[curve[i + 1]] - positions[curve[i]]
                ).norm()
                # SAFETY: `phi` has an entry per vertex, and the curves'
                # vertices are vertices of the mesh (`compute_signed_distance()`
                # checks them), so their dense indices are below that.
                shift[c] += (
                    0.5 * length * (phi.unsafe_get(ia) + phi.unsafe_get(ib))
                )
                total[c] += length
        for c in range(self._n_components):
            if total[c] > 0.0:
                shift[c] /= total[c]
            elif has_curve[c]:
                raise GeometryError(
                    .geometry,
                    (
                        "PolygonMeshHeatSolver.compute_signed_distance: the"
                        " curves have no length"
                    ),
                )
        return shift^


def _curve_normal(
    basis_x: Vector3, basis_y: Vector3, normal: Vector3, tangent: Vector3
) -> Vector2:
    """Returns the normal to a segment at one of its ends, in that
    vertex's tangent basis: the vertex normal crossed with the segment
    projected into the tangent plane."""
    var projected = (
        basis_x.dot(tangent) * basis_x + basis_y.dot(tangent) * basis_y
    )
    var curve_normal = normal.cross(projected)
    return Vector2(basis_x.dot(curve_normal), basis_y.dot(curve_normal))


def _level_set_constraints(
    index: VertexData[Int], curves: List[List[Vertex]], n: Int
) -> _Constraints:
    """Returns one constraint `phi[first] - phi[v] = 0` for each vertex `v`
    a curve brings to its level set: a spanning forest of the curves'
    constraints, so the rows are independent."""
    var sets = DisjointSets(n)
    var a = _Constraints()
    for curve in curves:
        var i0 = index[curve[0]]
        for k in range(1, len(curve)):
            var i = index[curve[k]]
            if sets.find(i0) == sets.find(i):
                continue
            sets.merge(i0, i)
            a.add(a.m, i0, 1.0)
            a.add(a.m, i, -1.0)
            a.m += 1
    return a^
