# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# transfer_functions.h and src/surface/transfer_functions.cpp (commit 019669d,
# MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Transfers functions at vertices between an input mesh and an intrinsic
triangulation of it.

A function given by its values at the vertices of mesh `A` (the input) is
piecewise linear on `A`; the same function on mesh `B` (an intrinsic
triangulation) can be taken two ways, through their common subdivision:

- `TransferMethod.POINTWISE`: `B`'s value at each of its vertices is the
  function's value there (interpolated in the face or on the edge of `A`
  it lies in). Exact at the vertices, not between them.
- `TransferMethod.L2`: `B`'s values are the piecewise linear function on
  `B` closest to it in the L2 norm over the surface, found on the common
  subdivision, where both are linear on every face: `(P_B^T M P_B) x_B =
  P_B^T M P_A x_A`, with `P_A`, `P_B` the subdivision's interpolation
  matrices and `M` its Galerkin mass matrix.

And the same from `B` to `A`. `AttributeTransfer` builds the matrices
once and keeps each factorization after its first use;
`transfer_a_to_b()` and `transfer_b_to_a()` do one transfer.

*Differences from geometry-central:* the L2 systems are symmetric
positive definite, so they are solved by Cholesky (geometry-central's
`SquareSolver` uses LU); `AttributeTransfer` copies the common
subdivision (geometry-central holds a reference) and builds its mesh if
needed; the matrices are molina `CSRMatrix`es.

Examples:

```mojo
var transfer = AttributeTransfer(tri)
var on_b = transfer.transfer_a_to_b(values_on_a, TransferMethod.L2)
var back = transfer.transfer_b_to_a(on_b, TransferMethod.POINTWISE)
```
"""

from std.os import abort

from molina import CSRMatrix, RealArray, SparseCholesky

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.common_subdivision import CommonSubdivision
from mogeometry.surface.halfedge_element_types import VertexData
from mogeometry.surface.intrinsic_triangulation import IntrinsicTriangulation
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.surface_point import SurfacePointType
from mogeometry.surface.vertex_position_geometry import VertexPositionGeometry


struct TransferMethod(Equatable, ImplicitlyCopyable, Writable):
    """Selects how a function is transferred between meshes."""

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime POINTWISE = TransferMethod(0)
    """The function's value at each vertex."""
    comptime L2 = TransferMethod(1)
    """The closest function in the L2 norm."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _code: UInt8
    """The member's code."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, code: UInt8):
        """Makes a method from its code; use the named members instead.

        Args:
            code: 0 or 1.
        """
        self._code = code

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __eq__(self, other: Self) -> Bool:
        """Returns whether two methods are the same.

        Args:
            other: The other method.

        Returns:
            True if they are.
        """
        return self._code == other._code

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the method's name.

        Args:
            writer: The writer.
        """
        writer.write("POINTWISE" if self._code == 0 else "L2")


@fieldwise_init
struct TransferMatrices(Movable):
    """The two sides of an L2 transfer system, `lhs x = rhs y`."""

    var lhs: CSRMatrix
    """`P_to^T M P_to`."""
    var rhs: CSRMatrix
    """`P_to^T M P_from`."""


struct AttributeTransfer(Movable):
    """Transfers functions at vertices between the two meshes of a common
    subdivision: geometry-central's `AttributeTransfer`.

    See the module doc string.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var cs: CommonSubdivision
    """The common subdivision (a copy, with its mesh built)."""
    var p_a: CSRMatrix
    """Interpolation from `A`'s vertices to the subdivision's."""
    var p_b: CSRMatrix
    """Interpolation from `B`'s vertices to the subdivision's."""
    var m_cs_galerkin: CSRMatrix
    """The subdivision's Galerkin mass matrix."""
    var _a_to_b: Optional[SparseCholesky]
    """The factorization of `P_B^T M P_B`, once used."""
    var _b_to_a: Optional[SparseCholesky]
    """The factorization of `P_A^T M P_A`, once used."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self, mut cs: CommonSubdivision, geom_a: VertexPositionGeometry
    ) raises GeometryError:
        """Prepares transfers on a common subdivision, its mass matrix from
        `A`'s vertex positions.

        Args:
            cs: The common subdivision (its mesh is built if it is not).
            geom_a: Mesh `A`'s geometry.

        Raises:
            GeometryError: If building the matrices fails.
        """
        cs.construct_mesh()
        self.p_a = cs.interpolation_matrix_a()
        self.p_b = cs.interpolation_matrix_b()
        self.m_cs_galerkin = cs.vertex_galerkin_mass_matrix_from_positions_a(
            geom_a.vertex_positions()
        )
        self.cs = cs.copy()
        self._a_to_b = None
        self._b_to_a = None

    def __init__(
        out self, mut tri: Some[IntrinsicTriangulation]
    ) raises GeometryError:
        """Prepares transfers between an intrinsic triangulation (`B`) and
        its input (`A`), the mass matrix from the triangulation's edge
        lengths.

        Args:
            tri: The triangulation.

        Raises:
            GeometryError: If building the subdivision or the matrices fails.
        """
        tri.require[Quantity.EDGE_LENGTHS]()
        var lengths = tri.edge_lengths().copy()
        tri.unrequire[Quantity.EDGE_LENGTHS]()
        var cs = tri.common_subdivision_copy()
        cs.construct_mesh()
        self.p_a = cs.interpolation_matrix_a()
        self.p_b = cs.interpolation_matrix_b()
        self.m_cs_galerkin = cs.vertex_galerkin_mass_matrix_from_lengths_b(
            lengths
        )
        self.cs = cs^
        self._a_to_b = None
        self._b_to_a = None

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def transfer_a_to_b(
        mut self, values_on_a: VertexData[Float64], method: TransferMethod
    ) raises GeometryError -> VertexData[Float64]:
        """Transfers a function from `A`'s vertices to `B`'s.

        Args:
            values_on_a: The function at `A`'s vertices.
            method: How.

        Returns:
            The function at `B`'s vertices (on `cs.mesh_b`, a copy of
            `B` that its handles index).

        Raises:
            GeometryError: If a solve fails.
        """
        if method == TransferMethod.POINTWISE:
            return self.transfer_a_to_b_pointwise(values_on_a)
        return self.transfer_a_to_b_l2(values_on_a)

    def transfer_b_to_a(
        mut self, values_on_b: VertexData[Float64], method: TransferMethod
    ) raises GeometryError -> VertexData[Float64]:
        """Transfers a function from `B`'s vertices to `A`'s.

        Args:
            values_on_b: The function at `B`'s vertices.
            method: How.

        Returns:
            The function at `A`'s vertices.

        Raises:
            GeometryError: If a solve fails.
        """
        if method == TransferMethod.POINTWISE:
            return self.transfer_b_to_a_pointwise(values_on_b)
        return self.transfer_b_to_a_l2(values_on_b)

    def transfer_a_to_b_pointwise(
        self, values_on_a: VertexData[Float64]
    ) raises GeometryError -> VertexData[Float64]:
        """Returns the function's value at each of `B`'s vertices.

        Args:
            values_on_a: The function at `A`'s vertices.

        Returns:
            The function at `B`'s vertices.

        Raises:
            GeometryError: If the subdivision's mesh is missing.
        """
        var out = VertexData[Float64](self.cs.mesh_b, 0.0)
        ref mesh = self.cs.mesh()
        for v in mesh.vertices():
            ref p = self.cs.points[self.cs.source_points[v.index()]]
            if p.pos_b.type == SurfacePointType.VERTEX:
                out[p.pos_b.vertex] = p.pos_a.interpolate(
                    self.cs.mesh_a, values_on_a
                )
        return out^

    def transfer_b_to_a_pointwise(
        self, values_on_b: VertexData[Float64]
    ) raises GeometryError -> VertexData[Float64]:
        """Returns the function's value at each of `A`'s vertices.

        Args:
            values_on_b: The function at `B`'s vertices.

        Returns:
            The function at `A`'s vertices.

        Raises:
            GeometryError: If the subdivision's mesh is missing.
        """
        var out = VertexData[Float64](self.cs.mesh_a, 0.0)
        ref mesh = self.cs.mesh()
        for v in mesh.vertices():
            ref p = self.cs.points[self.cs.source_points[v.index()]]
            if p.pos_a.type == SurfacePointType.VERTEX:
                out[p.pos_a.vertex] = p.pos_b.interpolate(
                    self.cs.mesh_b, values_on_b
                )
        return out^

    def transfer_a_to_b_l2(
        mut self, values_on_a: VertexData[Float64]
    ) raises GeometryError -> VertexData[Float64]:
        """Returns the function on `B` closest in L2 to the one on `A`.

        Args:
            values_on_a: The function at `A`'s vertices.

        Returns:
            The function at `B`'s vertices.

        Raises:
            GeometryError: If the factorization or solve fails.
        """
        if not self._a_to_b:
            var pbt = self.p_b.transpose()
            self._a_to_b = SparseCholesky(pbt @ (self.m_cs_galerkin @ self.p_b))
        var x = _to_vector(self.cs.mesh_a, values_on_a)
        var rhs = self.p_b.transpose() @ (self.m_cs_galerkin @ (self.p_a @ x))
        guard case .some(ref solver) = self._a_to_b else:
            abort("AttributeTransfer: the solver was factored above")
        var y = solver.solve(rhs)
        return _from_vector(self.cs.mesh_b, y)

    def transfer_b_to_a_l2(
        mut self, values_on_b: VertexData[Float64]
    ) raises GeometryError -> VertexData[Float64]:
        """Returns the function on `A` closest in L2 to the one on `B`.

        Args:
            values_on_b: The function at `B`'s vertices.

        Returns:
            The function at `A`'s vertices.

        Raises:
            GeometryError: If the factorization or solve fails.
        """
        if not self._b_to_a:
            var pat = self.p_a.transpose()
            self._b_to_a = SparseCholesky(pat @ (self.m_cs_galerkin @ self.p_a))
        var x = _to_vector(self.cs.mesh_b, values_on_b)
        var rhs = self.p_a.transpose() @ (self.m_cs_galerkin @ (self.p_b @ x))
        guard case .some(ref solver) = self._b_to_a else:
            abort("AttributeTransfer: the solver was factored above")
        var y = solver.solve(rhs)
        return _from_vector(self.cs.mesh_a, y)

    def construct_a_to_b_matrices(
        self,
    ) raises GeometryError -> TransferMatrices:
        """Returns the L2 transfer system from `A` to `B`.

        Returns:
            `P_B^T M P_B` and `P_B^T M P_A`.

        Raises:
            GeometryError: If a product fails.
        """
        var pbt = self.p_b.transpose()
        var mp_b = self.m_cs_galerkin @ self.p_b
        var mp_a = self.m_cs_galerkin @ self.p_a
        return TransferMatrices(pbt @ mp_b, pbt @ mp_a)

    def construct_b_to_a_matrices(
        self,
    ) raises GeometryError -> TransferMatrices:
        """Returns the L2 transfer system from `B` to `A`.

        Returns:
            `P_A^T M P_A` and `P_A^T M P_B`.

        Raises:
            GeometryError: If a product fails.
        """
        var pat = self.p_a.transpose()
        var mp_a = self.m_cs_galerkin @ self.p_a
        var mp_b = self.m_cs_galerkin @ self.p_b
        return TransferMatrices(pat @ mp_a, pat @ mp_b)


def transfer_a_to_b(
    mut tri: Some[IntrinsicTriangulation],
    values_on_a: VertexData[Float64],
    method: TransferMethod,
) raises GeometryError -> VertexData[Float64]:
    """Transfers a function from an intrinsic triangulation's input to it
    (`AttributeTransfer.transfer_a_to_b()`, once).

    Args:
        tri: The triangulation.
        values_on_a: The function at the input's vertices.
        method: How.

    Returns:
        The function at the triangulation's vertices.

    Raises:
        GeometryError: If building the transfer or a solve fails.
    """
    var transfer = AttributeTransfer(tri)
    return transfer.transfer_a_to_b(values_on_a, method)


def transfer_b_to_a(
    mut tri: Some[IntrinsicTriangulation],
    values_on_b: VertexData[Float64],
    method: TransferMethod,
) raises GeometryError -> VertexData[Float64]:
    """Transfers a function from an intrinsic triangulation to its input
    (`AttributeTransfer.transfer_b_to_a()`, once).

    Args:
        tri: The triangulation.
        values_on_b: The function at the triangulation's vertices.
        method: How.

    Returns:
        The function at the input's vertices.

    Raises:
        GeometryError: If building the transfer or a solve fails.
    """
    var transfer = AttributeTransfer(tri)
    return transfer.transfer_b_to_a(values_on_b, method)


def _to_vector(
    mesh: ManifoldSurfaceMesh, values: VertexData[Float64]
) raises GeometryError -> RealArray:
    """Returns values at the vertices as a vector by dense index."""
    var out = RealArray.zeros(mesh.n_vertices())
    var i = 0
    for v in mesh.vertices():
        out[i] = values[v]
        i += 1
    return out^


def _from_vector(
    mesh: ManifoldSurfaceMesh, x: RealArray
) raises GeometryError -> VertexData[Float64]:
    """Returns a vector by dense index as values at the vertices."""
    var out = VertexData[Float64](mesh, 0.0)
    var i = 0
    for v in mesh.vertices():
        out[v] = x[i]
        i += 1
    return out^
