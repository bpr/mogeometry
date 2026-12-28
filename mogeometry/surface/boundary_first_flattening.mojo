# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's
# include/geometrycentral/surface/boundary_first_flattening.h and
# src/surface/boundary_first_flattening.cpp (commit 019669d, MIT License,
# Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Flattens a disk conformally into the plane by boundary first
flattening.

The method is Sawhney and Crane's ("Boundary first flattening", 2017):
choose either the scale factors `u` (the log of how much lengths
stretch) or the exterior angles `k` (how much the boundary turns) at the
boundary vertices; the other follows from a Poisson problem (the
Dirichlet-to-Neumann or Neumann-to-Dirichlet map), the boundary curve is
drawn from both, its lengths rounded as little as possible so that it
closes, and the interior is its harmonic extension under the cotan
Laplacian.

`u = 0` (`flatten()`) gives the flattening with the least area
distortion; exterior angles of `2 pi / n` at every boundary vertex give
a disk whose boundary is (nearly) a circle; `pi / 2` at four vertices
and 0 elsewhere, a rectangle. The flattening keeps the faces'
orientation.

The solver (`BFF`) keeps the factored Laplacian blocks and copies of
the boundary's edge lengths, and reads nothing from the geometry after
it is built; its methods take the geometry (the one it was built from)
only for the mesh their `VertexData` results belong to.

*Differences from geometry-central:* boundary values come in and go out
as `VertexData[Float64]` (read and written at boundary vertices;
interior values are ignored on input and zero on output) instead of
vectors in boundary index order; `compute_boundary_positions` is
`boundary_positions()` and returns `VertexData[Vector2]`; input that is
not a disk, or exterior angles that do not sum to `2 pi`, raise.

*Where geometry-central is wrong:*

- Its Dirichlet-to-Neumann map takes `u` with the wrong sign: it gives
  the exterior angles of the scale factors `-u`. Its own
  Neumann-to-Dirichlet map is right (scaling by `u` changes the angle
  sums by `-L u`, checked by finite differences), so the two do not
  invert each other (`neumann_to_dirichlet(dirichlet_to_neumann(u))` is
  `-u`), and its `flatten_from_scale_factors` draws a boundary whose
  lengths are scaled by `u` but whose angles belong to `-u` (on the
  test's disks, more than 0.01 from the port's). With `u = 0`
  (`flatten`, `parameterize_bff`) it is right.
- Its constructor shifts the Laplacian blocks by 1e-12 on the diagonal
  (a local copy of `L`, shifted, shadows the member; the shift was
  presumably meant for the full Laplacian, which the
  Neumann-to-Dirichlet map factors though it is singular). The interior
  block is definite on a disk anyway, and the shift moves the
  flattening by about 1e-11 of its size, so that a flat mesh no longer
  flattens to itself (by 9e-12 on the test's disk), and the exterior
  angles from scale factors no longer sum to `2 pi` (off by 3e-13).
  Here the blocks are not shifted, and the singular solve is grounded
  (one vertex held at zero, the right-hand side's mean removed), as the
  port's other singular Laplacian solves are.
- It accepts a mesh made of a disk and a torus (Euler characteristic 2,
  one boundary loop); here the mesh must also be connected.

Examples:

```mojo
var uv = parameterize_bff(geom)  # u = 0 on the boundary

var bff = BFF(geom)  # factors once; each flattening reuses it
var circle = bff.flatten_from_exterior_angles(geom, k)
var scaled = bff.flatten_from_scale_factors(geom, u)
```
"""

from std.math import cos, pi, sin
from std.os import abort

from molina import CSRMatrix, RealArray, SparseCholesky, real_vector

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.halfedge_element_types import Vertex, VertexData
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.utilities.utilities import libm_exp
from mogeometry.utilities.vector2 import Vector2


@fieldwise_init
struct _Curve(Movable):
    """Holds boundary positions, in boundary index order."""

    var x: List[Float64]
    """The x coordinate of each boundary vertex."""
    var y: List[Float64]
    """The y coordinate of each boundary vertex."""


struct BFF(Movable):
    """Flattens a disk by boundary first flattening (geometry-central's
    `BFF`).

    Build it from a geometry, then flatten from scale factors, exterior
    angles, or both; each flattening reuses the factorization.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _n_vertices: Int
    """The mesh's vertex count, to check the geometry given."""
    var _n_edges: Int
    """The mesh's edge count, to check the geometry given."""
    var _n_interior: Int
    """The number of interior vertices."""
    var _n_boundary: Int
    """The number of boundary vertices."""
    var _index: VertexData[Int]
    """Each vertex's dense index."""
    var _is_boundary: List[Bool]
    """Whether each vertex (by dense index) is on the boundary."""
    var _block: List[Int]
    """Each vertex's index in its block (interior or boundary)."""
    var _lii: Optional[SparseCholesky]
    """The interior block of the cotan Laplacian, factored (none if there
    is no interior vertex)."""
    var _lib: CSRMatrix
    """The interior-by-boundary block of the cotan Laplacian."""
    var _lbi: CSRMatrix
    """The boundary-by-interior block (`_lib` transposed)."""
    var _lbb: CSRMatrix
    """The boundary-by-boundary block."""
    var _l: CSRMatrix
    """The whole cotan Laplacian, for the Neumann-to-Dirichlet map."""
    var _l_grounded: Optional[SparseCholesky]
    """`_l` with vertex 0 grounded, factored on first use."""
    var _omega_i: List[Float64]
    """The angle defect `2 pi - sum` at each interior vertex."""
    var _omega_b: List[Float64]
    """The turning `pi - sum` at each boundary vertex."""
    var _loop_tail: List[Int]
    """The boundary index of the tail of each of the boundary loop's
    halfedges, in order."""
    var _loop_tip: List[Int]
    """The boundary index of the tip of each of the loop's halfedges."""
    var _loop_length: List[Float64]
    """The edge length of each of the loop's halfedges."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self, mut geom: Some[IntrinsicGeometry]
    ) raises GeometryError:
        """Factors the cotan Laplacian's interior block.

        Args:
            geom: The geometry: a connected triangle mesh with the
                topology of a disk.

        Raises:
            GeometryError: If the mesh is not a triangulated disk, or a
                factorization
            fails (degenerate triangles).
        """
        comptime Q = Quantity
        ref m = geom.mesh()
        if not m.is_triangular():
            raise GeometryError(
                .unsupported, "BFF: the mesh must be triangular"
            )
        if (
            m.n_boundary_loops() != 1
            or m.euler_characteristic() != 2
            or m.n_connected_components() != 1
        ):
            raise GeometryError(
                .unsupported, "BFF: the mesh must be a topological disk"
            )
        geom.require[Q.VERTEX_INDICES]()
        geom.require[Q.COTAN_LAPLACIAN]()
        geom.require[Q.VERTEX_ANGLE_SUMS]()
        geom.require[Q.EDGE_LENGTHS]()
        ref mesh = geom.mesh()
        ref index = geom.vertex_indices()
        ref angle_sums = geom.vertex_angle_sums()
        ref lengths = geom.edge_lengths()

        var n = mesh.n_vertices()
        self._n_vertices = n
        self._n_edges = mesh.n_edges()
        self._index = index.copy()
        self._is_boundary = List[Bool](length=n, fill=False)
        self._block = List[Int](length=n, fill=-1)
        self._omega_i = List[Float64]()
        self._omega_b = List[Float64]()
        var interior = List[Int]()
        var boundary = List[Int]()
        # blocks in vertex index order, as geometry-central's
        # block_decompose_square orders them
        var by_index = List[Vertex](length=n, fill=Vertex())
        for v in mesh.vertices():
            by_index[index[v]] = v
        for i in range(n):
            var v = by_index[i]
            if mesh.is_boundary(v):
                self._is_boundary[i] = True
                self._block[i] = len(boundary)
                boundary.append(i)
                self._omega_b.append(pi - angle_sums[v])
            else:
                self._block[i] = len(interior)
                interior.append(i)
                self._omega_i.append(2.0 * pi - angle_sums[v])
        self._n_interior = len(interior)
        self._n_boundary = len(boundary)

        ref l = geom.cotan_laplacian()
        self._l = l.copy()
        self._lib = l.select(interior, boundary)
        self._lbi = self._lib.transpose()
        self._lbb = l.select(boundary, boundary)
        if len(interior) > 0:
            self._lii = SparseCholesky(l.select(interior, interior))
        else:
            self._lii = None
        self._l_grounded = None

        self._loop_tail = List[Int]()
        self._loop_tip = List[Int]()
        self._loop_length = List[Float64]()
        for h in mesh.adjacent_halfedges(mesh.boundary_loop(0)):
            self._loop_tail.append(self._block[index[mesh.vertex(h)]])
            self._loop_tip.append(self._block[index[mesh.tip_vertex(h)]])
            self._loop_length.append(lengths[mesh.edge(h)])

        geom.unrequire[Q.VERTEX_INDICES]()
        geom.unrequire[Q.COTAN_LAPLACIAN]()
        geom.unrequire[Q.VERTEX_ANGLE_SUMS]()
        geom.unrequire[Q.EDGE_LENGTHS]()

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def flatten(
        self, geom: Some[IntrinsicGeometry]
    ) raises GeometryError -> VertexData[Vector2]:
        """Returns the flattening with zero scale factors on the boundary,
        which has the least area distortion.

        Args:
            geom: The geometry the solver was built from.

        Returns:
            Each vertex's position in the plane.

        Raises:
            GeometryError: If `geom` is not the solver's geometry.
        """
        self._check(geom)
        var u = List[Float64](length=self._n_boundary, fill=0.0)
        return self._flatten(geom, u, self._dirichlet_to_neumann(u))

    def flatten_from_scale_factors(
        self, geom: Some[IntrinsicGeometry], u: VertexData[Float64]
    ) raises GeometryError -> VertexData[Vector2]:
        """Returns the flattening that scales lengths at the boundary by
        `exp(u)`.

        Args:
            geom: The geometry the solver was built from.
            u: The log scale factor at each boundary vertex (interior
                values are ignored).

        Returns:
            Each vertex's position in the plane.

        Raises:
            GeometryError: If `geom` is not the solver's geometry.
        """
        self._check(geom)
        var ub = self._boundary_values(geom, u)
        return self._flatten(geom, ub, self._dirichlet_to_neumann(ub))

    def flatten_from_exterior_angles(
        mut self, geom: Some[IntrinsicGeometry], k: VertexData[Float64]
    ) raises GeometryError -> VertexData[Vector2]:
        """Returns the flattening whose boundary turns by `k` at each
        boundary vertex.

        Args:
            geom: The geometry the solver was built from.
            k: The exterior angle at each boundary vertex (interior
                values are ignored); they must sum to `2 pi`.

        Returns:
            Each vertex's position in the plane.

        Raises:
            GeometryError: If `geom` is not the solver's geometry, or the angles
                do not
            sum to `2 pi` (within 1e-3).
        """
        self._check(geom)
        var kb = self._boundary_values(geom, k)
        _check_turning(kb)
        return self._flatten(geom, self._neumann_to_dirichlet(kb), kb)

    def flatten_from_both(
        self,
        geom: Some[IntrinsicGeometry],
        u: VertexData[Float64],
        k: VertexData[Float64],
    ) raises GeometryError -> VertexData[Vector2]:
        """Returns the flattening from scale factors and exterior angles
        both given (they should agree, as one map of the other).

        Args:
            geom: The geometry the solver was built from.
            u: The log scale factor at each boundary vertex.
            k: The exterior angle at each boundary vertex.

        Returns:
            Each vertex's position in the plane.

        Raises:
            GeometryError: If `geom` is not the solver's geometry.
        """
        self._check(geom)
        return self._flatten(
            geom,
            self._boundary_values(geom, u),
            self._boundary_values(geom, k),
        )

    def dirichlet_to_neumann(
        self, geom: Some[IntrinsicGeometry], u: VertexData[Float64]
    ) raises GeometryError -> VertexData[Float64]:
        """Returns the exterior angles of the flattening with scale factors
        `u`.

        Args:
            geom: The geometry the solver was built from.
            u: The log scale factor at each boundary vertex.

        Returns:
            The exterior angle at each boundary vertex (zero inside).

        Raises:
            GeometryError: If `geom` is not the solver's geometry.
        """
        self._check(geom)
        return self._on_boundary(
            geom, self._dirichlet_to_neumann(self._boundary_values(geom, u))
        )

    def neumann_to_dirichlet(
        mut self, geom: Some[IntrinsicGeometry], k: VertexData[Float64]
    ) raises GeometryError -> VertexData[Float64]:
        """Returns the scale factors of the flattening with exterior angles
        `k`, with mean zero on the boundary.

        Args:
            geom: The geometry the solver was built from.
            k: The exterior angle at each boundary vertex; they must sum
                to `2 pi`.

        Returns:
            The log scale factor at each boundary vertex (zero inside).

        Raises:
            GeometryError: If `geom` is not the solver's geometry, or the angles
                do not
            sum to `2 pi` (within 1e-3).
        """
        self._check(geom)
        var kb = self._boundary_values(geom, k)
        _check_turning(kb)
        return self._on_boundary(geom, self._neumann_to_dirichlet(kb))

    def boundary_positions(
        self,
        geom: Some[IntrinsicGeometry],
        u: VertexData[Float64],
        k: VertexData[Float64],
    ) raises GeometryError -> VertexData[Vector2]:
        """Returns the boundary curve of the flattening with scale factors
        `u` and exterior angles `k`, its lengths rounded so that it closes.

        This is geometry-central's `compute_boundary_positions`.

        Args:
            geom: The geometry the solver was built from.
            u: The log scale factor at each boundary vertex.
            k: The exterior angle at each boundary vertex.

        Returns:
            Each boundary vertex's position (zero inside).

        Raises:
            GeometryError: If `geom` is not the solver's geometry.
        """
        self._check(geom)
        var xy = self._boundary_positions(
            self._boundary_values(geom, u), self._boundary_values(geom, k)
        )
        ref mesh = geom.mesh()
        var out = VertexData[Vector2](mesh, Vector2(0.0, 0.0))
        for v in mesh.vertices():
            var i = self._index[v]
            if self._is_boundary[i]:
                var b = self._block[i]
                out[v] = Vector2(xy.x[b], xy.y[b])
        return out^

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _check(self, geom: Some[IntrinsicGeometry]) raises GeometryError:
        """Raises unless `geom` has the vertex and edge counts of the
        geometry the solver was built from."""
        ref mesh = geom.mesh()
        if (
            mesh.n_vertices() != self._n_vertices
            or mesh.n_edges() != self._n_edges
        ):
            raise GeometryError(
                .mismatch, "BFF: not the geometry the solver was built from"
            )

    def _boundary_values(
        self, geom: Some[IntrinsicGeometry], data: VertexData[Float64]
    ) raises GeometryError -> List[Float64]:
        """Returns `data` at the boundary vertices, in boundary index
        order."""
        ref mesh = geom.mesh()
        var out = List[Float64](length=self._n_boundary, fill=0.0)
        for v in mesh.vertices():
            var i = self._index[v]
            if self._is_boundary[i]:
                out[self._block[i]] = data[v]
        return out^

    def _on_boundary(
        self, geom: Some[IntrinsicGeometry], values: List[Float64]
    ) raises GeometryError -> VertexData[Float64]:
        """Returns boundary values (in boundary index order) as vertex
        data, zero in the interior."""
        ref mesh = geom.mesh()
        var out = VertexData[Float64](mesh, 0.0)
        for v in mesh.vertices():
            var i = self._index[v]
            if self._is_boundary[i]:
                out[v] = values[self._block[i]]
        return out^

    def _solve_interior(self, rhs: RealArray) raises GeometryError -> RealArray:
        """Solves with the factored interior block (an empty vector if
        there is no interior vertex)."""
        if case .some(ref lii) = self._lii:
            return lii.solve(rhs)
        return real_vector(0)

    def _dirichlet_to_neumann(
        self, u: List[Float64]
    ) raises GeometryError -> List[Float64]:
        """Returns the exterior angles of the scale factors `u`,
        `Omega_b - Lbi Lii^-1 (Omega_i + Lib u) + Lbb u`.

        This is the turning `pi - sum` after scaling by `u`
        (`Omega_b + (L w)_b`, as the angle sums change by `-L w`), where
        the interior of `w` makes the interior flat
        (`(L w)_i = -Omega_i`).
        """
        var ub = _array(u)
        var lib_u = self._lib @ ub
        var rhs = real_vector(self._n_interior)
        # SAFETY: `rhs` and `lib_u`, a product with `_lib`, have an entry per
        # interior vertex.
        for i in range(self._n_interior):
            rhs.unsafe_set(i, self._omega_i[i] + lib_u.unsafe_get(i))
        var a = self._solve_interior(rhs)
        var lbi_a = self._lbi @ a
        var lbb_u = self._lbb @ ub
        var k = List[Float64](capacity=self._n_boundary)
        # SAFETY: Products with `_lbi` and `_lbb` have an entry per boundary
        # vertex, `_n_boundary` of them.
        for i in range(self._n_boundary):
            k.append(
                self._omega_b[i] - lbi_a.unsafe_get(i) + lbb_u.unsafe_get(i)
            )
        return k^

    def _neumann_to_dirichlet(
        mut self, k: List[Float64]
    ) raises GeometryError -> List[Float64]:
        """Returns the scale factors of the exterior angles `k`: the
        boundary values of `-L^-1 (Omega_i, Omega_b - k)`, their mean
        removed."""
        if not self._l_grounded:
            self._l_grounded = SparseCholesky(_grounded(self._l))
        var n = self._n_vertices
        var rhs = List[Float64](length=n, fill=0.0)
        for i in range(n):
            var b = self._block[i]
            if self._is_boundary[i]:
                rhs[i] = self._omega_b[b] - k[b]
            else:
                rhs[i] = self._omega_i[b]
        # project onto L's range (the sum is zero already when k turns by
        # 2 pi), then hold vertex 0 at zero
        var mean = 0.0
        for x in rhs:
            mean += x
        mean /= Float64(n)
        var b = real_vector(n)
        for i in range(1, n):
            # SAFETY: `b` has `n` entries.
            b.unsafe_set(i, rhs[i] - mean)
        guard case .some(ref l_grounded) = self._l_grounded else:
            abort("the grounded Laplacian was factored above")
        var a = l_grounded.solve(b)
        var u = List[Float64](length=self._n_boundary, fill=0.0)
        var u_mean = 0.0
        for i in range(n):
            if self._is_boundary[i]:
                # SAFETY: The solution has as many entries as `b`: `n`.
                var x = -a.unsafe_get(i)
                u[self._block[i]] = x
                u_mean += x
        u_mean /= Float64(self._n_boundary)
        for ref x in u:
            x -= u_mean
        return u^

    def _boundary_positions(self, u: List[Float64], k: List[Float64]) -> _Curve:
        """Returns the boundary curve with edge lengths scaled by `u` and
        turning by `k`, its lengths rounded as little as possible (in the
        norm weighted by the inverse lengths) so that it closes."""
        var nb = self._n_boundary
        var target = List[Float64](length=nb, fill=0.0)
        var c = List[Float64](length=nb, fill=0.0)
        var s = List[Float64](length=nb, fill=0.0)
        var weight = List[Float64](length=nb, fill=0.0)
        var phi = 0.0
        for j in range(len(self._loop_tail)):
            var i = self._loop_tail[j]
            var tip = self._loop_tip[j]
            weight[i] = self._loop_length[j]
            target[i] = self._loop_length[j] * libm_exp(0.5 * (u[i] + u[tip]))
            c[i] = cos(phi)
            s[i] = sin(phi)
            phi += k[tip]

        # T N^-1 T^T (2 x 2) and T target
        var m00 = 0.0
        var m01 = 0.0
        var m11 = 0.0
        var r0 = 0.0
        var r1 = 0.0
        for i in range(nb):
            m00 += weight[i] * c[i] * c[i]
            m01 += weight[i] * c[i] * s[i]
            m11 += weight[i] * s[i] * s[i]
            r0 += c[i] * target[i]
            r1 += s[i] * target[i]
        var det = m00 * m11 - m01 * m01
        var s0 = (m11 * r0 - m01 * r1) / det
        var s1 = (m00 * r1 - m01 * r0) / det

        var xs = List[Float64](length=nb, fill=0.0)
        var ys = List[Float64](length=nb, fill=0.0)
        var x = 0.0
        var y = 0.0
        for j in range(len(self._loop_tail)):
            var i = self._loop_tail[j]
            var rounded = target[i] - weight[i] * (c[i] * s0 + s[i] * s1)
            # the loop runs clockwise around the disk, and k turns left:
            # mirror the curve back
            xs[i] = -x
            ys[i] = y
            x += rounded * c[i]
            y += rounded * s[i]
        return _Curve(xs^, ys^)

    def _flatten(
        self, geom: Some[IntrinsicGeometry], u: List[Float64], k: List[Float64]
    ) raises GeometryError -> VertexData[Vector2]:
        """Returns the flattening with boundary scale factors `u` and
        exterior angles `k`: the boundary curve, then its harmonic
        extension into the interior."""
        var xy = self._boundary_positions(u, k)
        var bx = _array(xy.x)
        var by = _array(xy.y)
        var rx = self._lib @ bx
        var ry = self._lib @ by
        for i in range(self._n_interior):
            # SAFETY: `rx` and `ry` are products with `_lib`, with an entry per
            # interior vertex.
            rx.unsafe_set(i, -rx.unsafe_get(i))
            ry.unsafe_set(i, -ry.unsafe_get(i))
        var ix = self._solve_interior(rx)
        var iy = self._solve_interior(ry)
        ref mesh = geom.mesh()
        var out = VertexData[Vector2](mesh, Vector2(0.0, 0.0))
        for v in mesh.vertices():
            var i = self._index[v]
            var b = self._block[i]
            if self._is_boundary[i]:
                out[v] = Vector2(xy.x[b], xy.y[b])
            else:
                # SAFETY: `_block` numbers the interior vertices below
                # `_n_interior`, and `ix` and `iy` have that many entries.
                out[v] = Vector2(ix.unsafe_get(b), iy.unsafe_get(b))
        return out^


def _array(x: List[Float64]) raises GeometryError -> RealArray:
    """Returns a list's values as a `RealArray`."""
    var out = real_vector(len(x))
    for i in range(len(x)):
        # SAFETY: `out` has `len(x)` entries.
        out.unsafe_set(i, x[i])
    return out^


def _check_turning(k: List[Float64]) raises GeometryError:
    """Raises unless the exterior angles sum to `2 pi` (within 1e-3)."""
    var total = 0.0
    for x in k:
        total += x
    if abs(total - 2.0 * pi) >= 1e-3:
        raise GeometryError(
            .value,
            (
                t"BFF: the exterior angles must sum to 2 pi, but they sum to"
                t" {total}"
            ),
        )


def _grounded(l: CSRMatrix) raises GeometryError -> CSRMatrix:
    """Returns `l` with vertex 0's row and column replaced by the
    identity's."""
    var n = l.nrows
    var rows: List[Int] = [0]
    var cols: List[Int] = [0]
    var vals: List[Float64] = [1.0]
    for i in range(1, n):
        for t in range(l.indptr[i], l.indptr[i + 1]):
            var j = l.indices[t]
            if j != 0:
                rows.append(i)
                cols.append(j)
                vals.append(l.data[t])
    return CSRMatrix.from_coo(n, n, rows, cols, vals)


def parameterize_bff(
    mut geom: Some[IntrinsicGeometry],
) raises GeometryError -> VertexData[Vector2]:
    """Returns the boundary first flattening of a disk with zero scale
    factors on the boundary.

    Args:
        geom: The geometry: a connected triangulated disk.

    Returns:
        Each vertex's position in the plane.

    Raises:
        GeometryError: If the mesh is not a triangulated disk.
    """
    var bff = BFF(geom)
    return bff.flatten(geom)


def parameterize_bff_from_scale_factors(
    mut geom: Some[IntrinsicGeometry],
    boundary_scale_factors: VertexData[Float64],
) raises GeometryError -> VertexData[Vector2]:
    """Returns the boundary first flattening of a disk with given scale
    factors on the boundary.

    Args:
        geom: The geometry: a connected triangulated disk.
        boundary_scale_factors: The log scale factor at each boundary
            vertex (interior values are ignored).

    Returns:
        Each vertex's position in the plane.

    Raises:
        GeometryError: If the mesh is not a triangulated disk.
    """
    var bff = BFF(geom)
    return bff.flatten_from_scale_factors(geom, boundary_scale_factors)


def parameterize_bff_from_exterior_angles(
    mut geom: Some[IntrinsicGeometry], exterior_angles: VertexData[Float64]
) raises GeometryError -> VertexData[Vector2]:
    """Returns the boundary first flattening of a disk with given exterior
    angles on the boundary.

    Args:
        geom: The geometry: a connected triangulated disk.
        exterior_angles: The exterior angle at each boundary vertex
            (interior values are ignored); they must sum to `2 pi`.

    Returns:
        Each vertex's position in the plane.

    Raises:
        GeometryError: If the mesh is not a triangulated disk, or the angles do
            not sum
        to `2 pi` (within 1e-3).
    """
    var bff = BFF(geom)
    return bff.flatten_from_exterior_angles(geom, exterior_angles)
