# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Follows geometry-central's include/geometrycentral/surface/
# base_geometry_interface.h, src/surface/base_geometry_interface.cpp, and
# include/geometrycentral/utilities/dependent_quantity.h and .ipp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Computes the quantities of a surface geometry on demand and caches them.

Every surface geometry shares this machinery: `Quantity` names the
quantities a geometry can compute (edge lengths, face areas, normals,
...), `GeometryCache` stores them, and the `BaseGeometry` trait computes
them on demand and keeps them until they are no longer needed, as
geometry-central's `BaseGeometryInterface` and `DependentQuantity` do.

A geometry owns its mesh (`geom.mesh()`), and notices when it changes.
After a mutation through `geom.mesh_mut()`, or a change of its input
(`vertex_positions_mut()`, `edge_lengths_mut()`), the next `require()` or
`refresh()` syncs the input to the mesh, drops every computed quantity,
and recomputes the required ones. In debug builds, reading a quantity
that was never computed, or that is stale (`refresh()` not called since
the mesh or the input changed), stops the program; with `-D ASSERT=none`
the check compiles out.

Each realization (`VertexPositionGeometry`, `EdgeLengthGeometry`)
states, for each quantity, which quantities it is computed from
(`_dependencies()`); `require()` computes those first. The computations
are public functions too (`compute_face_areas()`, ...), usable without a
cache.

*Differences from geometry-central:*

- The geometry owns its mesh; geometry-central's holds a reference.
- `require[Quantity.X]()` and `unrequire[Quantity.X]()` replace
  `require_x()` and `unrequire_x()`, and accessor methods
  (`face_areas()`) replace the public fields. Reads are immutable; the
  input is changed through `vertex_positions_mut()` or
  `edge_lengths_mut()`.
- `require()` refreshes by itself after the mesh or the input changes;
  geometry-central needs `refresh_quantities()` (here `refresh()`, which
  does nothing when nothing changed).
- Requiring a quantity a geometry does not provide (face normals of an
  `EdgeLengthGeometry`) is a compile error.
- A copy (the copy initializer, `geom.copy()`)
  copies the computed quantities and the require counts;
  geometry-central's `copy()` starts with none.
- No `reinterpret_to`.
- The operators are molina `CSRMatrix`es, not Eigen matrices.
- The DEC operators come as one quantity, `Quantity.DEC_OPERATORS`
  (geometry-central's `require_dec_operators()`), read through
  `dec_operators()` or one by one (`d0()`, `hodge1_inverse()`, ...).
- The complex operators (the connection Laplacians) are real
  `CSRMatrix`es of twice the size, in the layout of geometry-central's
  `complex_to_real` (`mogeometry.utilities.linear_algebra_utilities`).
- The polygon operators' virtual vertex weights are a public quantity
  (`Quantity.VIRTUAL_REFINEMENT_AREA_WEIGHTS`, one per halfedge: the
  weight of its tail vertex), as are the virtual vertices
  (`Quantity.VIRTUAL_REFINEMENT_AREA_POINTS`); geometry-central keeps
  them protected, the weights as one vector per face.

Examples:

```mojo
geom.require[Quantity.FACE_AREAS]()      # computes them (and what they need)
var area = geom.face_areas()[f]
geom.unrequire[Quantity.FACE_AREAS]()    # may be freed by purge()
```
"""

from std.collections import Optional
from std.os import abort

from molina import CSRMatrix

from mogeometry.errors import GeometryError
from mogeometry.surface.halfedge_element_types import (
    BoundaryLoopData,
    CornerData,
    EdgeData,
    FaceData,
    HalfedgeData,
    VertexData,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.utilities.element import MESH_CHECKS
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import TangentBasis, Vector3


struct GeometryLevel:
    """Names the interface a quantity belongs to.

    A geometry provides the quantities of its level and below.
    """

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime BASE = 0
    """Element indices (`BaseGeometry`)."""
    comptime INTRINSIC = 1
    """Lengths, areas, angles, ... (`IntrinsicGeometry`)."""
    comptime EXTRINSIC = 2
    """Dihedral angles and curvatures (`ExtrinsicGeometry`)."""
    comptime EMBEDDED = 3
    """Positions, normals, tangent bases (`EmbeddedGeometry`)."""


struct Quantity:
    """Names the quantities a geometry computes.

    Each quantity is a `comptime` id for `require[quantity]()`,
    `unrequire[quantity]()`, and the dependency tables.
    """

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    # Base
    comptime VERTEX_INDICES = 0
    """`vertex_indices()`."""
    comptime INTERIOR_VERTEX_INDICES = 1
    """`interior_vertex_indices()`."""
    comptime EDGE_INDICES = 2
    """`edge_indices()`."""
    comptime HALFEDGE_INDICES = 3
    """`halfedge_indices()`."""
    comptime CORNER_INDICES = 4
    """`corner_indices()`."""
    comptime FACE_INDICES = 5
    """`face_indices()`."""
    comptime BOUNDARY_LOOP_INDICES = 6
    """`boundary_loop_indices()`."""
    # Intrinsic
    comptime EDGE_LENGTHS = 7
    """`edge_lengths()`."""
    comptime FACE_AREAS = 8
    """`face_areas()`."""
    comptime VERTEX_DUAL_AREAS = 9
    """`vertex_dual_areas()`."""
    comptime CORNER_ANGLES = 10
    """`corner_angles()`."""
    comptime VERTEX_ANGLE_SUMS = 11
    """`vertex_angle_sums()`."""
    comptime CORNER_SCALED_ANGLES = 12
    """`corner_scaled_angles()`."""
    comptime VERTEX_GAUSSIAN_CURVATURES = 13
    """`vertex_gaussian_curvatures()`."""
    comptime FACE_GAUSSIAN_CURVATURES = 14
    """`face_gaussian_curvatures()`."""
    comptime HALFEDGE_COTAN_WEIGHTS = 15
    """`halfedge_cotan_weights()`."""
    comptime EDGE_COTAN_WEIGHTS = 16
    """`edge_cotan_weights()`."""
    comptime SHAPE_LENGTH_SCALE = 17
    """`shape_length_scale()`."""
    comptime MESH_LENGTH_SCALE = 18
    """`mesh_length_scale()`."""
    comptime HALFEDGE_VECTORS_IN_FACE = 19
    """`halfedge_vectors_in_face()`."""
    comptime TRANSPORT_VECTORS_ACROSS_HALFEDGE = 20
    """`transport_vectors_across_halfedge()`."""
    comptime HALFEDGE_VECTORS_IN_VERTEX = 21
    """`halfedge_vectors_in_vertex()`."""
    comptime TRANSPORT_VECTORS_ALONG_HALFEDGE = 22
    """`transport_vectors_along_halfedge()`."""
    # Extrinsic
    comptime EDGE_DIHEDRAL_ANGLES = 23
    """`edge_dihedral_angles()`."""
    comptime VERTEX_MEAN_CURVATURES = 24
    """`vertex_mean_curvatures()`."""
    comptime VERTEX_MIN_PRINCIPAL_CURVATURES = 25
    """`vertex_min_principal_curvatures()`."""
    comptime VERTEX_MAX_PRINCIPAL_CURVATURES = 26
    """`vertex_max_principal_curvatures()`."""
    comptime VERTEX_PRINCIPAL_CURVATURE_DIRECTIONS = 27
    """`vertex_principal_curvature_directions()`."""
    comptime FACE_PRINCIPAL_CURVATURE_DIRECTIONS = 28
    """`face_principal_curvature_directions()`."""
    # Embedded
    comptime VERTEX_POSITIONS = 29
    """`vertex_positions()`."""
    comptime FACE_CENTROIDS = 30
    """`face_centroids()`."""
    comptime FACE_NORMALS = 31
    """`face_normals()`."""
    comptime VERTEX_NORMALS = 32
    """`vertex_normals()`."""
    comptime FACE_TANGENT_BASIS = 33
    """`face_tangent_basis()`."""
    comptime VERTEX_TANGENT_BASIS = 34
    """`vertex_tangent_basis()`."""
    comptime VERTEX_DUAL_MEAN_CURVATURE_NORMALS = 35
    """`vertex_dual_mean_curvature_normals()`."""

    # Intrinsic operators
    comptime COTAN_LAPLACIAN = 36
    """`cotan_laplacian()`."""
    comptime VERTEX_LUMPED_MASS_MATRIX = 37
    """`vertex_lumped_mass_matrix()`."""
    comptime VERTEX_GALERKIN_MASS_MATRIX = 38
    """`vertex_galerkin_mass_matrix()`."""
    comptime FACE_GALERKIN_MASS_MATRIX = 39
    """`face_galerkin_mass_matrix()`."""
    comptime DEC_OPERATORS = 40
    """`dec_operators()` (`d0()`, `hodge1()`, ...)."""
    comptime VERTEX_CONNECTION_LAPLACIAN = 41
    """`vertex_connection_laplacian()`."""
    comptime FACE_CONNECTION_LAPLACIAN = 42
    """`face_connection_laplacian()`."""
    comptime CROUZEIX_RAVIART_LAPLACIAN = 43
    """`crouzeix_raviart_laplacian()`."""
    comptime CROUZEIX_RAVIART_MASS_MATRIX = 44
    """`crouzeix_raviart_mass_matrix()`."""
    comptime CROUZEIX_RAVIART_CONNECTION_LAPLACIAN = 45
    """`crouzeix_raviart_connection_laplacian()`."""

    # Embedded operators: the polygon operators
    comptime VIRTUAL_REFINEMENT_AREA_WEIGHTS = 46
    """`virtual_refinement_area_weights()`."""
    comptime VIRTUAL_REFINEMENT_AREA_POINTS = 47
    """`virtual_refinement_area_points()`."""
    comptime SIMPLE_POLYGON_LAPLACIAN = 48
    """`simple_polygon_laplacian()`."""
    comptime SIMPLE_POLYGON_VERTEX_GALERKIN_MASS_MATRIX = 49
    """`simple_polygon_vertex_galerkin_mass_matrix()`."""
    comptime SIMPLE_POLYGON_VERTEX_LUMPED_MASS_MATRIX = 50
    """`simple_polygon_vertex_lumped_mass_matrix()`."""
    comptime SIMPLE_POLYGON_PROLONGATION_MATRIX = 51
    """`simple_polygon_prolongation_matrix()`."""
    comptime SIMPLE_POLYGON_GRADIENT_MATRIX = 52
    """`simple_polygon_gradient_matrix()`."""
    comptime SIMPLE_POLYGON_DIVERGENCE_MATRIX = 53
    """`simple_polygon_divergence_matrix()`."""
    comptime SIMPLE_POLYGON_VERTEX_CONNECTION_LAPLACIAN = 54
    """`simple_polygon_vertex_connection_laplacian()`."""

    comptime COUNT = 55
    """The number of quantities (they fit in a `UInt64` bit mask)."""

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    @staticmethod
    def level(quantity: Int) -> Int:
        """Returns the interface a quantity belongs to.

        Args:
            quantity: The quantity.

        Returns:
            A `GeometryLevel`.
        """
        if quantity >= Quantity.VIRTUAL_REFINEMENT_AREA_WEIGHTS:
            return GeometryLevel.EMBEDDED
        if quantity >= Quantity.COTAN_LAPLACIAN:
            return GeometryLevel.INTRINSIC
        if quantity < Quantity.EDGE_LENGTHS:
            return GeometryLevel.BASE
        if quantity < Quantity.EDGE_DIHEDRAL_ANGLES:
            return GeometryLevel.INTRINSIC
        if quantity < Quantity.VERTEX_POSITIONS:
            return GeometryLevel.EXTRINSIC
        return GeometryLevel.EMBEDDED

    @staticmethod
    def name(quantity: Int) -> StaticString:
        """Returns a quantity's name, for messages.

        Args:
            quantity: The quantity.

        Returns:
            Its accessor's name (`"face_areas"`).
        """
        comptime names: List[StaticString] = [
            "vertex_indices",
            "interior_vertex_indices",
            "edge_indices",
            "halfedge_indices",
            "corner_indices",
            "face_indices",
            "boundary_loop_indices",
            "edge_lengths",
            "face_areas",
            "vertex_dual_areas",
            "corner_angles",
            "vertex_angle_sums",
            "corner_scaled_angles",
            "vertex_gaussian_curvatures",
            "face_gaussian_curvatures",
            "halfedge_cotan_weights",
            "edge_cotan_weights",
            "shape_length_scale",
            "mesh_length_scale",
            "halfedge_vectors_in_face",
            "transport_vectors_across_halfedge",
            "halfedge_vectors_in_vertex",
            "transport_vectors_along_halfedge",
            "edge_dihedral_angles",
            "vertex_mean_curvatures",
            "vertex_min_principal_curvatures",
            "vertex_max_principal_curvatures",
            "vertex_principal_curvature_directions",
            "face_principal_curvature_directions",
            "vertex_positions",
            "face_centroids",
            "face_normals",
            "vertex_normals",
            "face_tangent_basis",
            "vertex_tangent_basis",
            "vertex_dual_mean_curvature_normals",
            "cotan_laplacian",
            "vertex_lumped_mass_matrix",
            "vertex_galerkin_mass_matrix",
            "face_galerkin_mass_matrix",
            "dec_operators",
            "vertex_connection_laplacian",
            "face_connection_laplacian",
            "crouzeix_raviart_laplacian",
            "crouzeix_raviart_mass_matrix",
            "crouzeix_raviart_connection_laplacian",
            "virtual_refinement_area_weights",
            "virtual_refinement_area_points",
            "simple_polygon_laplacian",
            "simple_polygon_vertex_galerkin_mass_matrix",
            "simple_polygon_vertex_lumped_mass_matrix",
            "simple_polygon_prolongation_matrix",
            "simple_polygon_gradient_matrix",
            "simple_polygon_divergence_matrix",
            "simple_polygon_vertex_connection_laplacian",
        ]
        comptime for i in range(len(names)):
            if quantity == i:
                comptime name = names[i]
                return name
        return "unknown quantity"


@inline(.always)
def depends(*quantities: Int) -> UInt64:
    """Returns a dependency set: the bit mask of some quantities.

    Args:
        quantities: The quantities.

    Returns:
        The mask, with the bit of each quantity set.
    """
    var m = UInt64(0)
    for quantity in quantities:
        m |= UInt64(1) << UInt64(quantity)
    return m


struct DECOperators(Copyable, Movable):
    """Holds the discrete exterior calculus operators of a triangle mesh.

    They are built as geometry-central builds them, with rows and columns
    by the dense `vertex_indices()`, `edge_indices()`, and
    `face_indices()`:

    - `d0` (edges x vertices): each edge's tip minus its tail, the edge
      oriented along its halfedge (`mesh.halfedge(e)`);
    - `d1` (faces x edges): each face's edges, +1 where the face's
      halfedge is the edge's halfedge, -1 where it is the twin;
    - the diagonal Hodge stars: `hodge0` the vertex dual areas
      (barycentric), `hodge1` the edge cotan weights, `hodge2` one over
      the face areas; and their inverses, each entry one over the star's.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var hodge0: CSRMatrix
    """Vertices x vertices: the barycentric dual areas."""
    var hodge0_inverse: CSRMatrix
    """One over `hodge0`'s entries."""
    var hodge1: CSRMatrix
    """Edges x edges: the cotan weights."""
    var hodge1_inverse: CSRMatrix
    """One over `hodge1`'s entries (infinite where a weight is zero)."""
    var hodge2: CSRMatrix
    """Faces x faces: one over the face areas."""
    var hodge2_inverse: CSRMatrix
    """One over `hodge2`'s entries."""
    var d0: CSRMatrix
    """Edges x vertices: the coboundary on vertices."""
    var d1: CSRMatrix
    """Faces x edges: the coboundary on edges."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self,
        var hodge0: CSRMatrix,
        var hodge0_inverse: CSRMatrix,
        var hodge1: CSRMatrix,
        var hodge1_inverse: CSRMatrix,
        var hodge2: CSRMatrix,
        var hodge2_inverse: CSRMatrix,
        var d0: CSRMatrix,
        var d1: CSRMatrix,
    ):
        """Gathers the eight operators.

        Args:
            hodge0: The vertex star.
            hodge0_inverse: Its inverse.
            hodge1: The edge star.
            hodge1_inverse: Its inverse.
            hodge2: The face star.
            hodge2_inverse: Its inverse.
            d0: The coboundary on vertices.
            d1: The coboundary on edges.
        """
        self.hodge0 = hodge0^
        self.hodge0_inverse = hodge0_inverse^
        self.hodge1 = hodge1^
        self.hodge1_inverse = hodge1_inverse^
        self.hodge2 = hodge2^
        self.hodge2_inverse = hodge2_inverse^
        self.d0 = d0^
        self.d1 = d1^


def base_dependencies(quantity: Int) -> UInt64:
    """Returns what each base quantity is computed from: nothing (the
    element indices come from the mesh).

    Args:
        quantity: The quantity.

    Returns:
        The bit mask of its dependencies (0).
    """
    return 0


struct GeometryCache(Copyable, Movable):
    """Holds the computed quantities of a geometry, with their require
    counts.

    A realization of `BaseGeometry` holds one and returns it from
    `_cache()`; the trait's methods do the rest. A quantity is stored
    when its bit in `computed` is set (its `Optional` is then not
    `None`). The fields are public for realizations; read quantities
    through the geometry's accessors.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var tick: Int
    """The mesh's `modification_tick()` the quantities were computed at."""
    var input_changed: Bool
    """Whether the input changed since the quantities were computed."""
    var computed: UInt64
    """The bit mask of the stored quantities (bit `Quantity.X` set when
    quantity `X` is stored)."""
    var counts: List[Int]
    """How many times each quantity is required."""

    var vertex_indices: Optional[VertexData[Int]]
    """`Quantity.VERTEX_INDICES`."""
    var interior_vertex_indices: Optional[VertexData[Int]]
    """`Quantity.INTERIOR_VERTEX_INDICES`."""
    var edge_indices: Optional[EdgeData[Int]]
    """`Quantity.EDGE_INDICES`."""
    var halfedge_indices: Optional[HalfedgeData[Int]]
    """`Quantity.HALFEDGE_INDICES`."""
    var corner_indices: Optional[CornerData[Int]]
    """`Quantity.CORNER_INDICES`."""
    var face_indices: Optional[FaceData[Int]]
    """`Quantity.FACE_INDICES`."""
    var boundary_loop_indices: Optional[BoundaryLoopData[Int]]
    """`Quantity.BOUNDARY_LOOP_INDICES`."""

    var edge_lengths: Optional[EdgeData[Float64]]
    """`Quantity.EDGE_LENGTHS`."""
    var face_areas: Optional[FaceData[Float64]]
    """`Quantity.FACE_AREAS`."""
    var vertex_dual_areas: Optional[VertexData[Float64]]
    """`Quantity.VERTEX_DUAL_AREAS`."""
    var corner_angles: Optional[CornerData[Float64]]
    """`Quantity.CORNER_ANGLES`."""
    var vertex_angle_sums: Optional[VertexData[Float64]]
    """`Quantity.VERTEX_ANGLE_SUMS`."""
    var corner_scaled_angles: Optional[CornerData[Float64]]
    """`Quantity.CORNER_SCALED_ANGLES`."""
    var vertex_gaussian_curvatures: Optional[VertexData[Float64]]
    """`Quantity.VERTEX_GAUSSIAN_CURVATURES`."""
    var face_gaussian_curvatures: Optional[FaceData[Float64]]
    """`Quantity.FACE_GAUSSIAN_CURVATURES`."""
    var halfedge_cotan_weights: Optional[HalfedgeData[Float64]]
    """`Quantity.HALFEDGE_COTAN_WEIGHTS`."""
    var edge_cotan_weights: Optional[EdgeData[Float64]]
    """`Quantity.EDGE_COTAN_WEIGHTS`."""
    var shape_length_scale: Float64
    """`Quantity.SHAPE_LENGTH_SCALE`."""
    var mesh_length_scale: Float64
    """`Quantity.MESH_LENGTH_SCALE`."""
    var halfedge_vectors_in_face: Optional[HalfedgeData[Vector2]]
    """`Quantity.HALFEDGE_VECTORS_IN_FACE`."""
    var transport_vectors_across_halfedge: Optional[HalfedgeData[Vector2]]
    """`Quantity.TRANSPORT_VECTORS_ACROSS_HALFEDGE`."""
    var halfedge_vectors_in_vertex: Optional[HalfedgeData[Vector2]]
    """`Quantity.HALFEDGE_VECTORS_IN_VERTEX`."""
    var transport_vectors_along_halfedge: Optional[HalfedgeData[Vector2]]
    """`Quantity.TRANSPORT_VECTORS_ALONG_HALFEDGE`."""

    var edge_dihedral_angles: Optional[EdgeData[Float64]]
    """`Quantity.EDGE_DIHEDRAL_ANGLES`."""
    var vertex_mean_curvatures: Optional[VertexData[Float64]]
    """`Quantity.VERTEX_MEAN_CURVATURES`."""
    var vertex_min_principal_curvatures: Optional[VertexData[Float64]]
    """`Quantity.VERTEX_MIN_PRINCIPAL_CURVATURES`."""
    var vertex_max_principal_curvatures: Optional[VertexData[Float64]]
    """`Quantity.VERTEX_MAX_PRINCIPAL_CURVATURES`."""
    var vertex_principal_curvature_directions: Optional[VertexData[Vector2]]
    """`Quantity.VERTEX_PRINCIPAL_CURVATURE_DIRECTIONS`."""
    var face_principal_curvature_directions: Optional[FaceData[Vector2]]
    """`Quantity.FACE_PRINCIPAL_CURVATURE_DIRECTIONS`."""

    var vertex_positions: Optional[VertexData[Vector3]]
    """`Quantity.VERTEX_POSITIONS`."""
    var face_centroids: Optional[FaceData[Vector3]]
    """`Quantity.FACE_CENTROIDS`."""
    var face_normals: Optional[FaceData[Vector3]]
    """`Quantity.FACE_NORMALS`."""
    var vertex_normals: Optional[VertexData[Vector3]]
    """`Quantity.VERTEX_NORMALS`."""
    var face_tangent_basis: Optional[FaceData[TangentBasis]]
    """`Quantity.FACE_TANGENT_BASIS`."""
    var vertex_tangent_basis: Optional[VertexData[TangentBasis]]
    """`Quantity.VERTEX_TANGENT_BASIS`."""
    var vertex_dual_mean_curvature_normals: Optional[VertexData[Vector3]]
    """`Quantity.VERTEX_DUAL_MEAN_CURVATURE_NORMALS`."""

    var cotan_laplacian: Optional[CSRMatrix]
    """`Quantity.COTAN_LAPLACIAN`."""
    var vertex_lumped_mass_matrix: Optional[CSRMatrix]
    """`Quantity.VERTEX_LUMPED_MASS_MATRIX`."""
    var vertex_galerkin_mass_matrix: Optional[CSRMatrix]
    """`Quantity.VERTEX_GALERKIN_MASS_MATRIX`."""
    var face_galerkin_mass_matrix: Optional[CSRMatrix]
    """`Quantity.FACE_GALERKIN_MASS_MATRIX`."""
    var dec_operators: Optional[DECOperators]
    """`Quantity.DEC_OPERATORS`."""
    var vertex_connection_laplacian: Optional[CSRMatrix]
    """`Quantity.VERTEX_CONNECTION_LAPLACIAN`."""
    var face_connection_laplacian: Optional[CSRMatrix]
    """`Quantity.FACE_CONNECTION_LAPLACIAN`."""
    var crouzeix_raviart_laplacian: Optional[CSRMatrix]
    """`Quantity.CROUZEIX_RAVIART_LAPLACIAN`."""
    var crouzeix_raviart_mass_matrix: Optional[CSRMatrix]
    """`Quantity.CROUZEIX_RAVIART_MASS_MATRIX`."""
    var crouzeix_raviart_connection_laplacian: Optional[CSRMatrix]
    """`Quantity.CROUZEIX_RAVIART_CONNECTION_LAPLACIAN`."""

    var virtual_refinement_area_weights: Optional[HalfedgeData[Float64]]
    """`Quantity.VIRTUAL_REFINEMENT_AREA_WEIGHTS`."""
    var virtual_refinement_area_points: Optional[FaceData[Vector3]]
    """`Quantity.VIRTUAL_REFINEMENT_AREA_POINTS`."""
    var simple_polygon_laplacian: Optional[CSRMatrix]
    """`Quantity.SIMPLE_POLYGON_LAPLACIAN`."""
    var simple_polygon_vertex_galerkin_mass_matrix: Optional[CSRMatrix]
    """`Quantity.SIMPLE_POLYGON_VERTEX_GALERKIN_MASS_MATRIX`."""
    var simple_polygon_vertex_lumped_mass_matrix: Optional[CSRMatrix]
    """`Quantity.SIMPLE_POLYGON_VERTEX_LUMPED_MASS_MATRIX`."""
    var simple_polygon_prolongation_matrix: Optional[CSRMatrix]
    """`Quantity.SIMPLE_POLYGON_PROLONGATION_MATRIX`."""
    var simple_polygon_gradient_matrix: Optional[CSRMatrix]
    """`Quantity.SIMPLE_POLYGON_GRADIENT_MATRIX`."""
    var simple_polygon_divergence_matrix: Optional[CSRMatrix]
    """`Quantity.SIMPLE_POLYGON_DIVERGENCE_MATRIX`."""
    var simple_polygon_vertex_connection_laplacian: Optional[CSRMatrix]
    """`Quantity.SIMPLE_POLYGON_VERTEX_CONNECTION_LAPLACIAN`."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, tick: Int):
        """Creates an empty cache.

        Args:
            tick: The mesh's current `modification_tick()`.
        """
        self.tick = tick
        self.input_changed = False
        self.computed = 0
        self.counts = List[Int](length=Quantity.COUNT, fill=0)
        self.vertex_indices = None
        self.interior_vertex_indices = None
        self.edge_indices = None
        self.halfedge_indices = None
        self.corner_indices = None
        self.face_indices = None
        self.boundary_loop_indices = None
        self.edge_lengths = None
        self.face_areas = None
        self.vertex_dual_areas = None
        self.corner_angles = None
        self.vertex_angle_sums = None
        self.corner_scaled_angles = None
        self.vertex_gaussian_curvatures = None
        self.face_gaussian_curvatures = None
        self.halfedge_cotan_weights = None
        self.edge_cotan_weights = None
        self.shape_length_scale = -1.0
        self.mesh_length_scale = -1.0
        self.halfedge_vectors_in_face = None
        self.transport_vectors_across_halfedge = None
        self.halfedge_vectors_in_vertex = None
        self.transport_vectors_along_halfedge = None
        self.edge_dihedral_angles = None
        self.vertex_mean_curvatures = None
        self.vertex_min_principal_curvatures = None
        self.vertex_max_principal_curvatures = None
        self.vertex_principal_curvature_directions = None
        self.face_principal_curvature_directions = None
        self.vertex_positions = None
        self.face_centroids = None
        self.face_normals = None
        self.vertex_normals = None
        self.face_tangent_basis = None
        self.vertex_tangent_basis = None
        self.vertex_dual_mean_curvature_normals = None
        self.cotan_laplacian = None
        self.vertex_lumped_mass_matrix = None
        self.vertex_galerkin_mass_matrix = None
        self.face_galerkin_mass_matrix = None
        self.dec_operators = None
        self.vertex_connection_laplacian = None
        self.face_connection_laplacian = None
        self.crouzeix_raviart_laplacian = None
        self.crouzeix_raviart_mass_matrix = None
        self.crouzeix_raviart_connection_laplacian = None
        self.virtual_refinement_area_weights = None
        self.virtual_refinement_area_points = None
        self.simple_polygon_laplacian = None
        self.simple_polygon_vertex_galerkin_mass_matrix = None
        self.simple_polygon_vertex_lumped_mass_matrix = None
        self.simple_polygon_prolongation_matrix = None
        self.simple_polygon_gradient_matrix = None
        self.simple_polygon_divergence_matrix = None
        self.simple_polygon_vertex_connection_laplacian = None

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def has(self, quantity: Int) -> Bool:
        """Returns whether a quantity is stored.

        Args:
            quantity: The quantity.

        Returns:
            True if it is computed.
        """
        return (self.computed >> UInt64(quantity)) & 1 == 1

    def drop(mut self, quantity: Int):
        """Frees a quantity (it is computed again when next needed).

        Args:
            quantity: The quantity.
        """
        self.computed &= ~(UInt64(1) << UInt64(quantity))
        match quantity:
            case Quantity.VERTEX_INDICES:
                self.vertex_indices = None
            case Quantity.INTERIOR_VERTEX_INDICES:
                self.interior_vertex_indices = None
            case Quantity.EDGE_INDICES:
                self.edge_indices = None
            case Quantity.HALFEDGE_INDICES:
                self.halfedge_indices = None
            case Quantity.CORNER_INDICES:
                self.corner_indices = None
            case Quantity.FACE_INDICES:
                self.face_indices = None
            case Quantity.BOUNDARY_LOOP_INDICES:
                self.boundary_loop_indices = None
            case Quantity.EDGE_LENGTHS:
                self.edge_lengths = None
            case Quantity.FACE_AREAS:
                self.face_areas = None
            case Quantity.VERTEX_DUAL_AREAS:
                self.vertex_dual_areas = None
            case Quantity.CORNER_ANGLES:
                self.corner_angles = None
            case Quantity.VERTEX_ANGLE_SUMS:
                self.vertex_angle_sums = None
            case Quantity.CORNER_SCALED_ANGLES:
                self.corner_scaled_angles = None
            case Quantity.VERTEX_GAUSSIAN_CURVATURES:
                self.vertex_gaussian_curvatures = None
            case Quantity.FACE_GAUSSIAN_CURVATURES:
                self.face_gaussian_curvatures = None
            case Quantity.HALFEDGE_COTAN_WEIGHTS:
                self.halfedge_cotan_weights = None
            case Quantity.EDGE_COTAN_WEIGHTS:
                self.edge_cotan_weights = None
            case Quantity.SHAPE_LENGTH_SCALE:
                self.shape_length_scale = -1.0
            case Quantity.MESH_LENGTH_SCALE:
                self.mesh_length_scale = -1.0
            case Quantity.HALFEDGE_VECTORS_IN_FACE:
                self.halfedge_vectors_in_face = None
            case Quantity.TRANSPORT_VECTORS_ACROSS_HALFEDGE:
                self.transport_vectors_across_halfedge = None
            case Quantity.HALFEDGE_VECTORS_IN_VERTEX:
                self.halfedge_vectors_in_vertex = None
            case Quantity.TRANSPORT_VECTORS_ALONG_HALFEDGE:
                self.transport_vectors_along_halfedge = None
            case Quantity.EDGE_DIHEDRAL_ANGLES:
                self.edge_dihedral_angles = None
            case Quantity.VERTEX_MEAN_CURVATURES:
                self.vertex_mean_curvatures = None
            case Quantity.VERTEX_MIN_PRINCIPAL_CURVATURES:
                self.vertex_min_principal_curvatures = None
            case Quantity.VERTEX_MAX_PRINCIPAL_CURVATURES:
                self.vertex_max_principal_curvatures = None
            case Quantity.VERTEX_PRINCIPAL_CURVATURE_DIRECTIONS:
                self.vertex_principal_curvature_directions = None
            case Quantity.FACE_PRINCIPAL_CURVATURE_DIRECTIONS:
                self.face_principal_curvature_directions = None
            case Quantity.VERTEX_POSITIONS:
                self.vertex_positions = None
            case Quantity.FACE_CENTROIDS:
                self.face_centroids = None
            case Quantity.FACE_NORMALS:
                self.face_normals = None
            case Quantity.VERTEX_NORMALS:
                self.vertex_normals = None
            case Quantity.FACE_TANGENT_BASIS:
                self.face_tangent_basis = None
            case Quantity.VERTEX_TANGENT_BASIS:
                self.vertex_tangent_basis = None
            case Quantity.VERTEX_DUAL_MEAN_CURVATURE_NORMALS:
                self.vertex_dual_mean_curvature_normals = None
            case Quantity.COTAN_LAPLACIAN:
                self.cotan_laplacian = None
            case Quantity.VERTEX_LUMPED_MASS_MATRIX:
                self.vertex_lumped_mass_matrix = None
            case Quantity.VERTEX_GALERKIN_MASS_MATRIX:
                self.vertex_galerkin_mass_matrix = None
            case Quantity.FACE_GALERKIN_MASS_MATRIX:
                self.face_galerkin_mass_matrix = None
            case Quantity.DEC_OPERATORS:
                self.dec_operators = None
            case Quantity.VERTEX_CONNECTION_LAPLACIAN:
                self.vertex_connection_laplacian = None
            case Quantity.FACE_CONNECTION_LAPLACIAN:
                self.face_connection_laplacian = None
            case Quantity.CROUZEIX_RAVIART_LAPLACIAN:
                self.crouzeix_raviart_laplacian = None
            case Quantity.CROUZEIX_RAVIART_MASS_MATRIX:
                self.crouzeix_raviart_mass_matrix = None
            case Quantity.CROUZEIX_RAVIART_CONNECTION_LAPLACIAN:
                self.crouzeix_raviart_connection_laplacian = None
            case Quantity.VIRTUAL_REFINEMENT_AREA_WEIGHTS:
                self.virtual_refinement_area_weights = None
            case Quantity.VIRTUAL_REFINEMENT_AREA_POINTS:
                self.virtual_refinement_area_points = None
            case Quantity.SIMPLE_POLYGON_LAPLACIAN:
                self.simple_polygon_laplacian = None
            case Quantity.SIMPLE_POLYGON_VERTEX_GALERKIN_MASS_MATRIX:
                self.simple_polygon_vertex_galerkin_mass_matrix = None
            case Quantity.SIMPLE_POLYGON_VERTEX_LUMPED_MASS_MATRIX:
                self.simple_polygon_vertex_lumped_mass_matrix = None
            case Quantity.SIMPLE_POLYGON_PROLONGATION_MATRIX:
                self.simple_polygon_prolongation_matrix = None
            case Quantity.SIMPLE_POLYGON_GRADIENT_MATRIX:
                self.simple_polygon_gradient_matrix = None
            case Quantity.SIMPLE_POLYGON_DIVERGENCE_MATRIX:
                self.simple_polygon_divergence_matrix = None
            case Quantity.SIMPLE_POLYGON_VERTEX_CONNECTION_LAPLACIAN:
                self.simple_polygon_vertex_connection_laplacian = None
            case _:
                pass


@inline(.always)
def unsafe_widen[
    ValueType: AnyType, //, origin: ImmOrigin
](x: ValueType) -> ref[origin] ValueType:
    """Returns `x` as a reference with origin `origin`, unchecked.

    Mojo does not let a method returning `ref[self]` return a field
    (`origin_of(self.field)` is not `origin_of(self)`), so the accessors
    widen the field's origin to their `self`'s, which is sound: the field
    is part of `self`.

    Parameters:
        ValueType: The value type.
        origin: The origin to give the reference (the accessor's `self`'s).

    Args:
        x: A part of the value with origin `origin`. With any other value,
            the reference could outlive it, which nothing checks.

    Returns:
        The same reference, with origin `origin`.
    """
    # SAFETY: The caller passes a part of the value `origin` belongs to, which
    # lives as long as that value.
    return Pointer(to=x).unsafe_origin_cast[origin]()[]


trait BaseGeometry(Copyable, Movable):
    """Represents a geometry on a `ManifoldSurfaceMesh` that it owns,
    computing quantities on demand: geometry-central's
    `BaseGeometryInterface`.

    A realization implements `mesh()`, `_cache()`, `_sync_input()`,
    `_compute()`, `_input()`, `_level()`, and `_dependencies()`; the
    default methods do the rest. The accessors stop the program when their
    quantity is not computed and, in debug builds, when it is stale (see
    `_check()`).
    """

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    # Implemented by each realization.

    def mesh[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] ManifoldSurfaceMesh:
        """Returns the mesh (immutable; realizations have `mesh_mut()`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the mesh.
        """
        ...

    # Quantity management.

    def require[quantity: Int](mut self) raises GeometryError:
        """Computes a quantity if needed and keeps it until a matching
        `unrequire()`.

        Refreshes first if the mesh or the input changed.

        Parameters:
            quantity: The quantity (`Quantity.FACE_AREAS`, ...).

        Raises:
            GeometryError: If the computation does (faces that must be
                triangles).

        Constraints:
            The geometry must provide the quantity
            (`Quantity.level(quantity) <= Self._level()`): requiring face
            normals of an `EdgeLengthGeometry` is a compile error.
        """
        comptime assert (
            Quantity.level(quantity) <= Self._level()
        ), "this geometry does not provide that quantity"
        self.refresh()
        # counted once it is stored: a computation that raises keeps nothing
        self._ensure[quantity]()
        self._cache().counts[quantity] += 1

    def unrequire[quantity: Int](mut self) raises GeometryError:
        """Notes that a `require[quantity]()` no longer needs the quantity.

        It stays computed until `purge()`.

        Parameters:
            quantity: The quantity.

        Raises:
            GeometryError: If it is unrequired more often than required. An
                intrinsic triangulation itself requires the quantities its
                mutations maintain; those requirements cannot be undone.

        Constraints:
            The geometry must provide the quantity
            (`Quantity.level(quantity) <= Self._level()`).
        """
        comptime assert (
            Quantity.level(quantity) <= Self._level()
        ), "this geometry does not provide that quantity"
        if self._cache().counts[quantity] <= Self._held(quantity):
            raise GeometryError(
                .state,
                (
                    t"{Quantity.name(quantity)} was unrequired more often than"
                    t" required"
                ),
            )
        self._cache().counts[quantity] -= 1

    def is_required[quantity: Int](self) -> Bool:
        """Returns whether a quantity is required.

        Parameters:
            quantity: The quantity.

        Returns:
            True if it was required more often than unrequired.
        """
        return self._cache().counts[quantity] > 0

    def is_computed[quantity: Int](self) -> Bool:
        """Returns whether a quantity is stored (it may be stale; see
        `is_fresh()`).

        Parameters:
            quantity: The quantity.

        Returns:
            True if it is computed.
        """
        return self._cache().has(quantity)

    def is_fresh(self) -> Bool:
        """Returns whether the stored quantities match the mesh and the
        input.

        Returns:
            False if the mesh or the input changed since they were
            computed.
        """
        return (
            not self._cache().input_changed
            and self._cache().tick == self.mesh().modification_tick()
        )

    def refresh(mut self) raises GeometryError:
        """Brings the quantities up to date after the mesh or the input
        changed.

        Syncs the input to the mesh, drops every computed quantity, and
        recomputes the required ones. Does nothing if nothing changed.

        Raises:
            GeometryError: If syncing the input or a computation does.
        """
        if self.is_fresh():
            return
        self._sync_input()
        comptime for quantity in range(Quantity.COUNT):
            comptime if quantity != Self._input():
                self._cache().drop(quantity)
        self._cache().tick = self.mesh().modification_tick()
        self._cache().input_changed = False
        comptime for quantity in range(Quantity.COUNT):
            comptime if Quantity.level(quantity) <= Self._level():
                if self._cache().counts[quantity] > 0:
                    self._ensure[quantity]()

    def purge(mut self):
        """Frees every computed quantity that is not required."""
        comptime for quantity in range(Quantity.COUNT):
            comptime if quantity != Self._input():
                if self._cache().counts[quantity] <= 0:
                    self._cache().drop(quantity)

    # Base quantities.

    def vertex_indices[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] VertexData[Int]:
        """Returns a dense index for each vertex, 0 to `n_vertices() - 1`
        (`Quantity.VERTEX_INDICES`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the indices.
        """
        self._check[Quantity.VERTEX_INDICES]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](self._cache().vertex_indices.unsafe_value())

    def interior_vertex_indices[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] VertexData[Int]:
        """Returns a dense index for each interior vertex, and -1 for
        boundary vertices (`Quantity.INTERIOR_VERTEX_INDICES`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the indices.
        """
        self._check[Quantity.INTERIOR_VERTEX_INDICES]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().interior_vertex_indices.unsafe_value()
        )

    def edge_indices[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] EdgeData[Int]:
        """Returns a dense index for each edge (`Quantity.EDGE_INDICES`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the indices.
        """
        self._check[Quantity.EDGE_INDICES]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](self._cache().edge_indices.unsafe_value())

    def halfedge_indices[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] HalfedgeData[Int]:
        """Returns a dense index for each halfedge
        (`Quantity.HALFEDGE_INDICES`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the indices.
        """
        self._check[Quantity.HALFEDGE_INDICES]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().halfedge_indices.unsafe_value()
        )

    def corner_indices[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CornerData[Int]:
        """Returns a dense index for each corner (`Quantity.CORNER_INDICES`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the indices.
        """
        self._check[Quantity.CORNER_INDICES]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](self._cache().corner_indices.unsafe_value())

    def face_indices[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] FaceData[Int]:
        """Returns a dense index for each face (`Quantity.FACE_INDICES`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the indices.
        """
        self._check[Quantity.FACE_INDICES]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](self._cache().face_indices.unsafe_value())

    def boundary_loop_indices[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] BoundaryLoopData[Int]:
        """Returns a dense index for each boundary loop
        (`Quantity.BOUNDARY_LOOP_INDICES`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the indices.
        """
        self._check[Quantity.BOUNDARY_LOOP_INDICES]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().boundary_loop_indices.unsafe_value()
        )

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    # Implemented by each realization.

    def _cache(ref self) -> ref[self] GeometryCache:
        """Returns the stored quantities.

        Returns:
            A reference to the cache.
        """
        ...

    def _sync_input(mut self) raises GeometryError:
        """Syncs the input (positions, lengths) to the mesh.

        Raises:
            GeometryError: If `MeshData.sync()` does.
        """
        ...

    def _compute[quantity: Int](mut self) raises GeometryError:
        """Computes a quantity into the cache; its dependencies are already
        computed.

        Parameters:
            quantity: The quantity.

        Raises:
            GeometryError: If the computation does (faces that must be
                triangles).
        """
        ...

    @staticmethod
    def _input() -> Int:
        """Returns the quantity that is the geometry's input, never
        recomputed.

        Returns:
            A `Quantity`.
        """
        ...

    @staticmethod
    def _level() -> Int:
        """Returns the geometry's interface: it provides the quantities of
        this level and below.

        Returns:
            A `GeometryLevel`.
        """
        ...

    @staticmethod
    def _dependencies(quantity: Int) -> UInt64:
        """Returns the quantities a quantity is computed from.

        Args:
            quantity: The quantity.

        Returns:
            Their bit mask (`depends(...)`).
        """
        ...

    @staticmethod
    def _held(quantity: Int) -> Int:
        """Returns how many of a quantity's requirements are the geometry's
        own, which `unrequire()` leaves (0 unless a realization says so).

        Args:
            quantity: The quantity.

        Returns:
            The count.
        """
        return 0

    # Shared by every realization.

    def _ensure[quantity: Int](mut self) raises GeometryError:
        """Computes a quantity, after its dependencies, unless it is
        stored.

        Parameters:
            quantity: The quantity.

        Raises:
            GeometryError: If a computation does.
        """
        if self._cache().has(quantity):
            return
        comptime dependencies = Self._dependencies(quantity)
        comptime for dependency in range(Quantity.COUNT):
            comptime if (dependencies >> UInt64(dependency)) & 1 == 1:
                self._ensure[dependency]()
        self._compute[quantity]()
        self._cache().computed |= UInt64(1) << UInt64(quantity)

    def _check[quantity: Int](self):
        """Stops the program unless a quantity is computed and, in debug
        builds, fresh.

        The first check is in every build, as the accessors read an
        `Optional` that is empty otherwise. The input itself needs no
        refresh to be read.

        Parameters:
            quantity: The quantity.

        Preconditions:
            The quantity must be computed and, unless it is the input,
            fresh (`refresh()` or `require()` called since the mesh or the
            input changed).
        """
        if not self._cache().has(quantity):
            abort(
                t"{Quantity.name(quantity)} is not computed: require it first"
            )
        comptime if MESH_CHECKS:
            comptime if quantity != Self._input():
                debug_assert[assert_mode="safe"](
                    self.is_fresh(),
                    (
                        t"{Quantity.name(quantity)} is stale (the mesh or the"
                        t" input changed): call refresh() or require()"
                    ),
                )

    def _compute_base[quantity: Int](mut self) raises GeometryError:
        """Computes the base quantities (element indices).

        Parameters:
            quantity: The quantity.

        Raises:
            GeometryError: Never; the signature matches `_compute()`.

        Constraints:
            The quantity must be a base quantity.
        """
        comptime match quantity:
            case Quantity.VERTEX_INDICES:
                var r = self.mesh().get_vertex_indices()
                self._cache().vertex_indices = r^
            case Quantity.INTERIOR_VERTEX_INDICES:
                var r = self.mesh().get_interior_vertex_indices()
                self._cache().interior_vertex_indices = r^
            case Quantity.EDGE_INDICES:
                var r = self.mesh().get_edge_indices()
                self._cache().edge_indices = r^
            case Quantity.HALFEDGE_INDICES:
                var r = self.mesh().get_halfedge_indices()
                self._cache().halfedge_indices = r^
            case Quantity.CORNER_INDICES:
                var r = self.mesh().get_corner_indices()
                self._cache().corner_indices = r^
            case Quantity.FACE_INDICES:
                var r = self.mesh().get_face_indices()
                self._cache().face_indices = r^
            case Quantity.BOUNDARY_LOOP_INDICES:
                var r = self.mesh().get_boundary_loop_indices()
                self._cache().boundary_loop_indices = r^
            case _:
                comptime assert False, "not a quantity this geometry computes"
