"""
Surfaces (`mogeometry.surface`)
===============================
Halfedge meshes, the data stored on their elements, their geometry, and
the algorithms on them: geometry-central's `surface/`.
"""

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
from mogeometry.surface.manifold_surface_mesh import (
    DEFAULT_RENUMBERING_HISTORY,
    ManifoldSurfaceMesh,
    SeparatedEdge,
)
from mogeometry.surface.meshio import (
    pack_to_param,
    read_manifold_surface_mesh,
    read_parameterized_manifold_surface_mesh,
    write_surface_mesh,
)
from mogeometry.surface.simple_polygon_mesh import (
    MeshFileType,
    SimplePolygonMesh,
    union_meshes,
)
from mogeometry.surface.surface_mesh_factories import (
    MeshWithPositions,
    ParameterizedMesh,
    make_manifold_surface_mesh_and_geometry,
    make_parameterized_manifold_surface_mesh_and_geometry,
)
