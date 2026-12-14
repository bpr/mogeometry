"""Provides halfedge surface meshes, the data stored on their elements,
their geometry, and the algorithms on them.

This is geometry-central's `surface/` directory, one module per file:
`ManifoldSurfaceMesh` and its mutations, the general `SurfaceMesh` and its
repairs, the cached geometries
(`VertexPositionGeometry`, `EdgeLengthGeometry`) and the traits they
conform to, mesh files (and meshes with their data in PLY files,
`RichSurfaceMeshData`), and the algorithms that run on a fixed or
changing mesh.
"""

from mogeometry.surface.barycentric_coordinate_helpers import (
    barycentric_displacement_to_cartesian,
    cartesian_vector_to_barycentric,
    displacement_length,
    displacement_length2,
    halfedge_index_in_triangle,
    is_inside_triangle,
    normalize_barycentric,
    normalize_barycentric_displacement,
    permute_barycentric_from_canonical,
    permute_barycentric_to_canonical,
    project_inside_triangle,
)
from mogeometry.surface.barycentric_vector import (
    BarycentricVector,
    BarycentricVectorType,
)
from mogeometry.surface.base_geometry_interface import (
    BaseGeometry,
    DECOperators,
    GeometryCache,
    GeometryLevel,
    Quantity,
)
from mogeometry.surface.edge_length_geometry import (
    EdgeLengthGeometry,
)
from mogeometry.surface.element_order import (
    ElementOrder,
    ElementRenumbering,
    element_renumbering,
)
from mogeometry.surface.embedded_geometry_interface import (
    EmbeddedGeometry,
    compute_corner_angles_from_positions,
    compute_edge_cotan_weights_from_positions,
    compute_edge_dihedral_angles,
    compute_edge_lengths_from_positions,
    compute_face_areas_from_positions,
    compute_face_centroids,
    compute_face_normals,
    compute_face_tangent_basis,
    compute_halfedge_cotan_weights_from_positions,
    compute_vertex_dual_mean_curvature_normals,
    compute_vertex_normals,
    compute_vertex_tangent_basis,
    compute_virtual_refinement_area_weights,
    compute_virtual_refinement_area_points,
    compute_simple_polygon_laplacian,
    compute_simple_polygon_vertex_galerkin_mass_matrix,
    compute_simple_polygon_vertex_lumped_mass_matrix,
    compute_simple_polygon_prolongation_matrix,
    compute_simple_polygon_gradient_matrix,
    compute_simple_polygon_divergence_matrix,
    compute_simple_polygon_vertex_connection_laplacian,
)
from mogeometry.surface.direction_fields import (
    compute_curvature_aligned_face_direction_field,
    compute_curvature_aligned_vertex_direction_field,
    compute_face_index,
    compute_smoothest_boundary_aligned_face_direction_field,
    compute_smoothest_boundary_aligned_vertex_direction_field,
    compute_smoothest_face_direction_field,
    compute_smoothest_vertex_direction_field,
    compute_vertex_index,
)
from mogeometry.surface.extrinsic_geometry_interface import (
    ExtrinsicGeometry,
    compute_face_principal_curvature_directions,
    compute_vertex_max_principal_curvatures,
    compute_vertex_mean_curvatures,
    compute_vertex_min_principal_curvatures,
    compute_vertex_principal_curvature_directions,
)
from mogeometry.surface.halfedge_element_types import (
    BoundaryLoop,
    BoundaryLoopData,
    Corner,
    CornerData,
    DiamondBoundary,
    Edge,
    EdgeData,
    EdgeVertices,
    ElementRange,
    Face,
    FaceData,
    Halfedge,
    HalfedgeData,
    NavigationIterator,
    Navigator,
    RangeFilter,
    Vertex,
    VertexData,
)
from mogeometry.surface.boundary_first_flattening import (
    BFF,
    parameterize_bff,
    parameterize_bff_from_exterior_angles,
    parameterize_bff_from_scale_factors,
)
from mogeometry.surface.exact_geodesics import (
    GEODESIC_INF,
    SMALLEST_INTERVAL_RATIO,
    ClosestSource,
    EdgeInterval,
    ExactGeodesicStatistics,
    GeodesicAlgorithmExact,
    TraceBackResult,
    exact_geodesic_distance,
)
from mogeometry.surface.exact_polyhedral_geodesics import (
    vertex_geodesic_distance_within_radius,
)
from mogeometry.surface.marching_triangles import marching_triangles
from mogeometry.surface.mesh_ray_tracer import (
    MeshRayTracer,
    RayHitResult,
    to_surface_point,
)
from mogeometry.surface.mesh_graph_algorithms import (
    minimal_spanning_tree,
    shortest_edge_path,
    spanning_tree_between_vertices,
    vertex_dijkstra_distance_within_radius,
)
from mogeometry.surface.parameterize import parameterize_disk
from mogeometry.surface.surface_centers import find_center
from mogeometry.surface.polygon_mesh_heat_solver import PolygonMeshHeatSolver
from mogeometry.surface.stripe_patterns import (
    StripePattern,
    StripePolylines,
    StripeSegment,
    compute_stripe_pattern,
    compute_stripe_pattern_polylines,
    extract_polylines_from_stripe_pattern,
)
from mogeometry.surface.quadric_error_simplification import (
    Quadric,
    quadric_error_simplify,
)
from mogeometry.surface.remeshing import (
    RemeshBoundaryCondition,
    RemeshOptions,
    RemeshSmoothStyle,
    adjust_edge_lengths,
    fix_delaunay,
    remesh,
    smooth_by_circumcenter,
    smooth_by_laplacian,
)
from mogeometry.surface.subdivide import (
    catmull_clark_subdivide,
    linear_subdivide,
    loop_subdivide,
)
from mogeometry.surface.common_subdivision import (
    CSIntersectionType,
    CommonSubdivision,
    CommonSubdivisionPoint,
    slice_face,
)
from mogeometry.surface.integer_coordinates_intrinsic_triangulation import (
    IntegerCoordinatesIntrinsicTriangulation,
)
from mogeometry.surface.normal_coordinates import (
    NormalCoordinates,
    NormalCoordinatesCrossing,
    NormalCoordinatesCurve,
    compute_vertex_insertion_crossing_counts,
    corner_coord,
    flip_normal_coordinates,
    generate_full_single_geodesic_geometry,
    strict_corner_coord,
    strict_degree,
)
from mogeometry.surface.intrinsic_triangulation import (
    AngleCircumradiusPredicate,
    IntrinsicTriangulation,
    RefinementPredicate,
    SplitObserver,
)
from mogeometry.surface.signpost_intrinsic_triangulation import (
    SignpostIntrinsicTriangulation,
)
from mogeometry.surface.surgery import CutMesh, cut_along_edges
from mogeometry.surface.transfer_functions import (
    AttributeTransfer,
    TransferMatrices,
    TransferMethod,
    transfer_a_to_b,
    transfer_b_to_a,
)
from mogeometry.surface.poisson_disk_sampler import (
    PoissonDiskOptions,
    PoissonDiskSampler,
)
from mogeometry.surface.tufted_laplacian import (
    TuftedCover,
    TuftedLaplacian,
    build_intrinsic_tufted_cover,
    build_intrinsic_tufted_cover_flat,
    build_tufted_laplacian,
)
from mogeometry.surface.uniformize import uniformize_disk
from mogeometry.surface.geodesic_centroidal_voronoi_tessellation import (
    VoronoiOptions,
    VoronoiResult,
    compute_geodesic_centroidal_voronoi_tessellation,
)
from mogeometry.surface.embed_convex import (
    ConvexEmbedder,
    EmbedConvexOptions,
    EmbedConvexResult,
    embed_convex,
    texture_lengths,
)
from mogeometry.surface.flip_geodesics import (
    FlipEdgeNetwork,
    FlipEdgePath,
    FlipPathSegment,
    SegmentAngleType,
)
from mogeometry.surface.fast_marching_method import (
    InitialDistance,
    fmm_distance,
)
from mogeometry.surface.heat_method_distance import (
    HeatMethodDistanceSolver,
    heat_method_distance,
)
from mogeometry.surface.intrinsic_geometry_interface import (
    IntrinsicGeometry,
    compute_corner_angles,
    compute_corner_scaled_angles,
    compute_cotan_laplacian,
    compute_crouzeix_raviart_connection_laplacian,
    compute_crouzeix_raviart_laplacian,
    compute_crouzeix_raviart_mass_matrix,
    compute_dec_operators,
    compute_edge_cotan_weights,
    compute_face_areas,
    compute_face_connection_laplacian,
    compute_face_galerkin_mass_matrix,
    compute_face_gaussian_curvatures,
    compute_halfedge_cotan_weights,
    compute_halfedge_vectors_in_face,
    compute_halfedge_vectors_in_vertex,
    compute_mesh_length_scale,
    compute_shape_length_scale,
    compute_transport_vectors_across_halfedge,
    compute_transport_vectors_along_halfedge,
    compute_vertex_angle_sums,
    compute_vertex_connection_laplacian,
    compute_vertex_dual_areas,
    compute_vertex_galerkin_mass_matrix,
    compute_vertex_gaussian_curvatures,
    compute_vertex_lumped_mass_matrix,
)
from mogeometry.surface.intrinsic_mollification import (
    mollify_intrinsic,
    mollify_intrinsic_absolute,
)
from mogeometry.surface.manifold_surface_mesh import (
    DEFAULT_RENUMBERING_HISTORY,
    ManifoldSurfaceMesh,
    FaceSide,
    SeparatedEdge,
)
from mogeometry.surface.mutation_manager import (
    MutationManager,
    MutationPolicy,
    MutationPolicyPair,
    NoMutationPolicy,
)
from mogeometry.surface.meshio import (
    RepeatedEdges,
    pack_to_param,
    read_manifold_surface_mesh,
    read_parameterized_manifold_surface_mesh,
    read_surface_mesh,
    write_surface_mesh,
)
from mogeometry.surface.rich_surface_mesh_data import (
    ManifoldMeshAndData,
    RichSurfaceMeshData,
    SurfaceMeshAndData,
    read_manifold_mesh_and_data,
    read_mesh_and_data,
)
from mogeometry.surface.signed_heat_method import (
    Curve,
    LevelSetConstraint,
    SignedHeatOptions,
    SignedHeatSolver,
)
from mogeometry.surface.simple_polygon_mesh import (
    MeshFileType,
    SimplePolygonMesh,
    union_meshes,
)
from mogeometry.surface.simple_idt import FlipType, flip_to_delaunay
from mogeometry.surface.surface_mesh import (
    SurfaceEdgeNavigator,
    SurfaceElementRange,
    SurfaceFaceFaceNavigator,
    SurfaceFaceNavigator,
    SurfaceMesh,
    SurfaceNavigationIterator,
    SurfaceNavigator,
    SurfaceVertexIncomingNavigator,
    SurfaceVertexNeighborNavigator,
    SurfaceVertexOutgoingNavigator,
)
from mogeometry.surface.surface_mesh_factories import (
    ParameterizedMesh,
    SurfaceMeshWithPositions,
    make_manifold_surface_mesh_and_geometry,
    make_parameterized_manifold_surface_mesh_and_geometry,
    make_parameterized_surface_mesh_and_geometry,
    make_surface_mesh_and_geometry,
)
from mogeometry.surface.surface_point import (
    SurfacePoint,
    SurfacePointType,
    check_adjacent,
    on_same_element,
    shared_edge,
    shared_face,
)
from mogeometry.surface.trace_geodesic import (
    TraceGeodesicResult,
    TraceOptions,
    trace_geodesic,
    trim_trace_result,
)
from mogeometry.surface.vector_heat_method import (
    LogMapStrategy,
    VectorHeatMethodSolver,
)
from mogeometry.surface.vertex_position_geometry import (
    VertexPositionGeometry,
)
