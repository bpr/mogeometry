# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# A port of geometry-central (https://github.com/nmwsharp/geometry-central,
# MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""
The Top-Level Package (`mogeometry`).
=====================================
Geometry processing on surface meshes and point clouds: halfedge meshes,
their intrinsic and embedded geometry, and the algorithms built on them
(geodesic distance, vector transport, direction fields, intrinsic
triangulations, parameterization, remeshing). A Mojo port of
geometry-central. Sparse linear algebra comes from molina.

Ported so far: the small vectors and elementary geometry of
`mogeometry.utilities`, and `ManifoldSurfaceMesh` with its element
handles, navigation, data containers, and mutations (flips, splits,
collapses, `compress()`), mesh files (OBJ, PLY, STL, OFF) through
`SimplePolygonMesh` and `read_manifold_surface_mesh`, and the cached
geometry: `VertexPositionGeometry` and `EdgeLengthGeometry` with their
lengths, areas, angles, curvatures, normals, and tangent spaces
(`require[Quantity.X]()`; `mogeometry.surface`). `docs/plan.md` gives the order of the rest.
"""

from mogeometry.surface import (
    DEFAULT_RENUMBERING_HISTORY,
    BaseGeometry,
    BoundaryLoop,
    BoundaryLoopData,
    Corner,
    CornerData,
    DECOperators,
    DiamondBoundary,
    Edge,
    EdgeData,
    EdgeLengthGeometry,
    EdgeVertices,
    EmbeddedGeometry,
    ExtrinsicGeometry,
    Face,
    FaceData,
    GeometryCache,
    GeometryLevel,
    Halfedge,
    HalfedgeData,
    IntrinsicGeometry,
    ManifoldSurfaceMesh,
    MeshFileType,
    ParameterizedMesh,
    Quantity,
    SeparatedEdge,
    SimplePolygonMesh,
    Vertex,
    VertexData,
    VertexPositionGeometry,
    compute_corner_angles,
    compute_corner_angles_from_positions,
    compute_corner_scaled_angles,
    compute_cotan_laplacian,
    compute_dec_operators,
    compute_edge_cotan_weights,
    compute_edge_cotan_weights_from_positions,
    compute_edge_dihedral_angles,
    compute_edge_lengths_from_positions,
    compute_face_areas,
    compute_face_areas_from_positions,
    compute_face_centroids,
    compute_face_galerkin_mass_matrix,
    compute_face_gaussian_curvatures,
    compute_face_normals,
    compute_face_principal_curvature_directions,
    compute_face_tangent_basis,
    compute_halfedge_cotan_weights,
    compute_halfedge_cotan_weights_from_positions,
    compute_halfedge_vectors_in_face,
    compute_halfedge_vectors_in_vertex,
    compute_mesh_length_scale,
    compute_shape_length_scale,
    compute_transport_vectors_across_halfedge,
    compute_transport_vectors_along_halfedge,
    compute_vertex_angle_sums,
    compute_vertex_dual_areas,
    compute_vertex_dual_mean_curvature_normals,
    compute_vertex_galerkin_mass_matrix,
    compute_vertex_gaussian_curvatures,
    compute_vertex_lumped_mass_matrix,
    compute_vertex_max_principal_curvatures,
    compute_vertex_mean_curvatures,
    compute_vertex_min_principal_curvatures,
    compute_vertex_normals,
    compute_vertex_principal_curvature_directions,
    compute_vertex_tangent_basis,
    make_manifold_surface_mesh_and_geometry,
    make_parameterized_manifold_surface_mesh_and_geometry,
    pack_to_param,
    read_manifold_surface_mesh,
    read_parameterized_manifold_surface_mesh,
    union_meshes,
    write_surface_mesh,
)
from mogeometry.utilities import (
    INVALID_IND,
    MESH_CHECKS,
    MESH_INDEX,
    PI,
    DisjointSets,
    ElementHandle,
    ElementKind,
    MarkedDisjointSets,
    MeshData,
    RayRayIntersectionResult2D,
    RaySegmentIntersectionResult2D,
    SegmentSegmentIntersectionResult2D,
    TangentBasis,
    Vector2,
    Vector3,
    clamp,
    fmax,
    fmin,
    in_circle_test,
    layout_triangle_vertex,
    libm_exp,
    libm_pow,
    point_line_segment_distance,
    point_line_segment_nearest_location,
    ray_ray_intersection,
    ray_segment_intersection,
    regularize_angle,
    segment_segment_intersection,
    tet_fourth_point,
    triangle_area,
    triangle_is_valid,
)
