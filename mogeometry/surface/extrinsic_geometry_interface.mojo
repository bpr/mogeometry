# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# extrinsic_geometry_interface.h and src/surface/
# extrinsic_geometry_interface.cpp (commit 019669d, MIT License, Copyright
# (c) 2017-2019 Nicholas Sharp and the geometry-central contributors); see
# NOTICE.
# ===----------------------------------------------------------------------=== #
"""Computes the quantities that depend on how a surface bends in space.

Beyond its metric, a surface has edge dihedral angles (which a
realization computes), and from them vertex mean curvatures, principal
curvatures, and principal curvature directions. `ExtrinsicGeometry` is
geometry-central's `ExtrinsicGeometryInterface`; `VertexPositionGeometry`
conforms to it.

*Differences from geometry-central:* see `base_geometry_interface`.
"""

from std.math import sqrt

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import (
    Quantity,
    depends,
    unsafe_widen,
)
from mogeometry.surface.halfedge_element_types import (
    EdgeData,
    FaceData,
    HalfedgeData,
    VertexData,
)
from mogeometry.surface.intrinsic_geometry_interface import (
    IntrinsicGeometry,
    intrinsic_dependencies,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.utilities.vector2 import Vector2


# ===----------------------------------------------------------------------=== #
# The computations
# ===----------------------------------------------------------------------=== #


def compute_vertex_mean_curvatures(
    mesh: ManifoldSurfaceMesh,
    edge_lengths: EdgeData[Float64],
    edge_dihedral_angles: EdgeData[Float64],
) -> VertexData[Float64]:
    """Computes each vertex's integrated mean curvature, by the Steiner
    approximation: half of the sum over its edges of half the dihedral
    angle times the length (1 per unit area on a unit sphere).

    Args:
        mesh: The mesh.
        edge_lengths: The length of each edge.
        edge_dihedral_angles: The dihedral angle at each edge.

    Returns:
        The mean curvature at each vertex.
    """
    var h = VertexData[Float64](mesh, 0.0)
    for v in mesh.vertices():
        var mean = 0.0
        for he in mesh.outgoing_halfedges(v):
            var e = mesh.edge(he)
            mean += edge_dihedral_angles[e] * edge_lengths[e] / 2.0
        h[v] = mean / 2.0
    return h^


def _principal_curvatures[
    maximum: Bool
](
    mesh: ManifoldSurfaceMesh,
    vertex_gaussian_curvatures: VertexData[Float64],
    vertex_mean_curvatures: VertexData[Float64],
    vertex_dual_areas: VertexData[Float64],
) -> VertexData[Float64]:
    """Returns the larger (`maximum`) or smaller principal curvature at
    each vertex."""
    var kappa = VertexData[Float64](mesh, 0.0)
    for v in mesh.vertices():
        # The curvatures are integrated; divide by the dual area.
        var a = vertex_dual_areas[v]
        var hm = vertex_mean_curvatures[v] / a
        var k = vertex_gaussian_curvatures[v] / a
        var d = hm * hm - k
        var c = sqrt(d if 0.0 < d else 0.0)
        var k1 = hm - c
        var k2 = hm + c
        comptime if maximum:
            kappa[v] = k2 if k1 < k2 else k1
        else:
            kappa[v] = k2 if k2 < k1 else k1
    return kappa^


def compute_vertex_min_principal_curvatures(
    mesh: ManifoldSurfaceMesh,
    vertex_gaussian_curvatures: VertexData[Float64],
    vertex_mean_curvatures: VertexData[Float64],
    vertex_dual_areas: VertexData[Float64],
) -> VertexData[Float64]:
    """Computes the smaller principal curvature at each vertex,
    `H - sqrt(H^2 - K)` from the pointwise mean and Gaussian curvatures
    (the integrated ones over the dual area).

    Args:
        mesh: The mesh.
        vertex_gaussian_curvatures: The Gaussian curvature at each
            vertex.
        vertex_mean_curvatures: The mean curvature at each vertex.
        vertex_dual_areas: The dual area of each vertex.

    Returns:
        The minimum principal curvature at each vertex.
    """
    return _principal_curvatures[False](
        mesh,
        vertex_gaussian_curvatures,
        vertex_mean_curvatures,
        vertex_dual_areas,
    )


def compute_vertex_max_principal_curvatures(
    mesh: ManifoldSurfaceMesh,
    vertex_gaussian_curvatures: VertexData[Float64],
    vertex_mean_curvatures: VertexData[Float64],
    vertex_dual_areas: VertexData[Float64],
) -> VertexData[Float64]:
    """Computes the larger principal curvature at each vertex,
    `H + sqrt(H^2 - K)` from the pointwise mean and Gaussian curvatures.

    Args:
        mesh: The mesh.
        vertex_gaussian_curvatures: The Gaussian curvature at each
            vertex.
        vertex_mean_curvatures: The mean curvature at each vertex.
        vertex_dual_areas: The dual area of each vertex.

    Returns:
        The maximum principal curvature at each vertex.
    """
    return _principal_curvatures[True](
        mesh,
        vertex_gaussian_curvatures,
        vertex_mean_curvatures,
        vertex_dual_areas,
    )


def compute_vertex_principal_curvature_directions(
    mesh: ManifoldSurfaceMesh,
    edge_lengths: EdgeData[Float64],
    halfedge_vectors_in_vertex: HalfedgeData[Vector2],
    edge_dihedral_angles: EdgeData[Float64],
) -> VertexData[Vector2]:
    """Computes the principal curvature direction at each vertex, as a
    2-symmetric vector (a complex number squared) in its tangent space,
    whose length grows with the difference of the principal curvatures.

    Args:
        mesh: The mesh.
        edge_lengths: The length of each edge.
        halfedge_vectors_in_vertex: The vector of each halfedge at its
            tail vertex.
        edge_dihedral_angles: The dihedral angle at each edge.

    Returns:
        The direction at each vertex.
    """
    var dirs = VertexData[Vector2](mesh, Vector2.zero())
    for v in mesh.vertices():
        var d = Vector2(0.0, 0.0)
        for he in mesh.outgoing_halfedges(v):
            var e = mesh.edge(he)
            var vec = halfedge_vectors_in_vertex[he]
            d += -vec * vec / edge_lengths[e] * edge_dihedral_angles[e]
        dirs[v] = d / 4
    return dirs^


def compute_face_principal_curvature_directions(
    mesh: ManifoldSurfaceMesh,
    edge_lengths: EdgeData[Float64],
    halfedge_vectors_in_face: HalfedgeData[Vector2],
    edge_dihedral_angles: EdgeData[Float64],
) -> FaceData[Vector2]:
    """Computes the principal curvature direction in each face, as a
    2-symmetric vector in its tangent space.

    Args:
        mesh: The mesh.
        edge_lengths: The length of each edge.
        halfedge_vectors_in_face: The vector of each halfedge in its
            face.
        edge_dihedral_angles: The dihedral angle at each edge.

    Returns:
        The direction in each face.
    """
    var dirs = FaceData[Vector2](mesh, Vector2.zero())
    for f in mesh.faces():
        var d = Vector2(0.0, 0.0)
        for he in mesh.adjacent_halfedges(f):
            var e = mesh.edge(he)
            var vec = halfedge_vectors_in_face[he]
            d += -vec * vec / edge_lengths[e] * edge_dihedral_angles[e]
        dirs[f] = d / 4
    return dirs^


def extrinsic_dependencies(quantity: Int) -> UInt64:
    """Returns what each extrinsic quantity is computed from (the
    dihedral angles depend on the realization).

    Args:
        quantity: The quantity.

    Returns:
        The bit mask of its dependencies.
    """
    if quantity == Quantity.EDGE_DIHEDRAL_ANGLES:
        return 0
    if quantity == Quantity.VERTEX_MEAN_CURVATURES:
        return depends(Quantity.EDGE_LENGTHS, Quantity.EDGE_DIHEDRAL_ANGLES)
    if (
        quantity == Quantity.VERTEX_MIN_PRINCIPAL_CURVATURES
        or quantity == Quantity.VERTEX_MAX_PRINCIPAL_CURVATURES
    ):
        return depends(
            Quantity.VERTEX_GAUSSIAN_CURVATURES,
            Quantity.VERTEX_MEAN_CURVATURES,
            Quantity.VERTEX_DUAL_AREAS,
        )
    if quantity == Quantity.VERTEX_PRINCIPAL_CURVATURE_DIRECTIONS:
        return depends(
            Quantity.EDGE_LENGTHS,
            Quantity.HALFEDGE_VECTORS_IN_VERTEX,
            Quantity.EDGE_DIHEDRAL_ANGLES,
        )
    if quantity == Quantity.FACE_PRINCIPAL_CURVATURE_DIRECTIONS:
        return depends(
            Quantity.EDGE_LENGTHS,
            Quantity.HALFEDGE_VECTORS_IN_FACE,
            Quantity.EDGE_DIHEDRAL_ANGLES,
        )
    return intrinsic_dependencies(quantity)


# ===----------------------------------------------------------------------=== #
# The interface
# ===----------------------------------------------------------------------=== #


trait ExtrinsicGeometry(IntrinsicGeometry):
    """Represents a geometry that also knows how its surface bends:
    geometry-central's `ExtrinsicGeometryInterface`.

    It refines `IntrinsicGeometry`. A realization computes the dihedral
    angles.
    """

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def edge_dihedral_angles[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] EdgeData[Float64]:
        """Returns the signed angle between the normals of the faces on either
        side of each edge, positive where the surface is convex; zero on
        boundary edges (`Quantity.EDGE_DIHEDRAL_ANGLES`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the angles.
        """
        self._check[Quantity.EDGE_DIHEDRAL_ANGLES]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().edge_dihedral_angles.unsafe_value()
        )

    def vertex_mean_curvatures[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] VertexData[Float64]:
        """Returns the integrated mean curvature at each vertex
        (`Quantity.VERTEX_MEAN_CURVATURES`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the curvatures.
        """
        self._check[Quantity.VERTEX_MEAN_CURVATURES]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().vertex_mean_curvatures.unsafe_value()
        )

    def vertex_min_principal_curvatures[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] VertexData[Float64]:
        """Returns the smaller pointwise principal curvature at each vertex
        (`Quantity.VERTEX_MIN_PRINCIPAL_CURVATURES`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the curvatures.
        """
        self._check[Quantity.VERTEX_MIN_PRINCIPAL_CURVATURES]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().vertex_min_principal_curvatures.unsafe_value()
        )

    def vertex_max_principal_curvatures[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] VertexData[Float64]:
        """Returns the larger pointwise principal curvature at each vertex
        (`Quantity.VERTEX_MAX_PRINCIPAL_CURVATURES`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the curvatures.
        """
        self._check[Quantity.VERTEX_MAX_PRINCIPAL_CURVATURES]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().vertex_max_principal_curvatures.unsafe_value()
        )

    def vertex_principal_curvature_directions[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] VertexData[Vector2]:
        """Returns the principal curvature direction at each vertex, a
        2-symmetric tangent vector
        (`Quantity.VERTEX_PRINCIPAL_CURVATURE_DIRECTIONS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the directions.
        """
        self._check[Quantity.VERTEX_PRINCIPAL_CURVATURE_DIRECTIONS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().vertex_principal_curvature_directions.unsafe_value()
        )

    def face_principal_curvature_directions[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] FaceData[Vector2]:
        """Returns the principal curvature direction in each face, a 2-symmetric
        tangent vector (`Quantity.FACE_PRINCIPAL_CURVATURE_DIRECTIONS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the directions.
        """
        self._check[Quantity.FACE_PRINCIPAL_CURVATURE_DIRECTIONS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().face_principal_curvature_directions.unsafe_value()
        )

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _compute_extrinsic[quantity: Int](mut self) raises GeometryError:
        """Computes an extrinsic (or intrinsic, or base) quantity.

        Parameters:
            quantity: The quantity.

        Raises:
            GeometryError: If a face is not a triangle, or the quantity is the
                dihedral angles (which a realization computes).
        """
        # SAFETY: `_ensure()` stores every quantity `_dependencies()` names
        # before it calls `_compute()`, and each case below reads only those
        # `extrinsic_dependencies()` names for it, so no `Optional` is empty.
        comptime match quantity:
            case Quantity.EDGE_DIHEDRAL_ANGLES:
                raise GeometryError(
                    .state, "dihedral angles are computed by the realization"
                )
            case Quantity.VERTEX_MEAN_CURVATURES:
                var r = compute_vertex_mean_curvatures(
                    self.mesh(),
                    self._cache().edge_lengths.unsafe_value(),
                    self._cache().edge_dihedral_angles.unsafe_value(),
                )
                self._cache().vertex_mean_curvatures = r^
            case Quantity.VERTEX_MIN_PRINCIPAL_CURVATURES:
                var r = compute_vertex_min_principal_curvatures(
                    self.mesh(),
                    self._cache().vertex_gaussian_curvatures.unsafe_value(),
                    self._cache().vertex_mean_curvatures.unsafe_value(),
                    self._cache().vertex_dual_areas.unsafe_value(),
                )
                self._cache().vertex_min_principal_curvatures = r^
            case Quantity.VERTEX_MAX_PRINCIPAL_CURVATURES:
                var r = compute_vertex_max_principal_curvatures(
                    self.mesh(),
                    self._cache().vertex_gaussian_curvatures.unsafe_value(),
                    self._cache().vertex_mean_curvatures.unsafe_value(),
                    self._cache().vertex_dual_areas.unsafe_value(),
                )
                self._cache().vertex_max_principal_curvatures = r^
            case Quantity.VERTEX_PRINCIPAL_CURVATURE_DIRECTIONS:
                var r = compute_vertex_principal_curvature_directions(
                    self.mesh(),
                    self._cache().edge_lengths.unsafe_value(),
                    self._cache().halfedge_vectors_in_vertex.unsafe_value(),
                    self._cache().edge_dihedral_angles.unsafe_value(),
                )
                self._cache().vertex_principal_curvature_directions = r^
            case Quantity.FACE_PRINCIPAL_CURVATURE_DIRECTIONS:
                var r = compute_face_principal_curvature_directions(
                    self.mesh(),
                    self._cache().edge_lengths.unsafe_value(),
                    self._cache().halfedge_vectors_in_face.unsafe_value(),
                    self._cache().edge_dihedral_angles.unsafe_value(),
                )
                self._cache().face_principal_curvature_directions = r^
            case _:
                self._compute_intrinsic[quantity]()
