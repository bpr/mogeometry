# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# surface_mesh_factories.h and src/surface/surface_mesh_factories.cpp
# (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and
# the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""
Building a mesh with its geometry (`mogeometry.surface.surface_mesh_factories`)
==============================================================================
A `VertexPositionGeometry` (a `ManifoldSurfaceMesh` with its vertex
positions), and texture coordinates, built from face lists and position
lists.

Differences from geometry-central:

- geometry-central returns the mesh and the geometry; here the geometry
  owns the mesh (`geom.mesh()`), and the texture coordinates come with
  it in a `ParameterizedMesh`.
- Too few positions, or texture coordinates that do not match the faces
  (another number of lists than of faces, or of coordinates than a
  face's corners), raise; geometry-central reads past the end, or
  silently leaves the texture coordinates zero.
- Not ported: the general `SurfaceMesh` versions, the construction from
  a twin list, and the Eigen matrix versions.
"""

from mogeometry.surface.halfedge_element_types import CornerData, VertexData
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.vertex_position_geometry import (
    VertexPositionGeometry,
)
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


struct ParameterizedMesh(Copyable, Movable):
    """A mesh with its vertex positions (a `VertexPositionGeometry`), and
    texture coordinates at its corners (so they can be discontinuous
    across edges, at seams)."""

    var geometry: VertexPositionGeometry
    """The mesh and its positions."""
    var param: CornerData[Vector2]
    """The texture coordinates at each corner (zero if the input had
    none)."""

    def __init__(
        out self,
        var geometry: VertexPositionGeometry,
        var param: CornerData[Vector2],
    ):
        """A geometry with texture coordinates.

        Args:
            geometry: The mesh and its positions.
            param: The texture coordinates at each corner of the mesh.
        """
        self.geometry = geometry^
        self.param = param^


def make_manifold_surface_mesh_and_geometry(
    polygons: List[List[Int]], vertex_positions: List[Vector3]
) raises -> VertexPositionGeometry:
    """A manifold mesh from its faces, with its vertex positions.

    Args:
        polygons: The faces, each a list of vertex indices.
        vertex_positions: The position of each vertex, by index (extra
            ones are ignored).

    Returns:
        The geometry (which owns the mesh).

    Raises:
        If the faces do not make a manifold, oriented mesh (see
        `ManifoldSurfaceMesh`), or there are fewer positions than
        vertices.
    """
    var mesh = ManifoldSurfaceMesh(polygons)
    var positions = _positions(mesh, vertex_positions)
    return VertexPositionGeometry(mesh^, positions^)


def make_parameterized_manifold_surface_mesh_and_geometry(
    polygons: List[List[Int]],
    vertex_positions: List[Vector3],
    param_coordinates: List[List[Vector2]],
) raises -> ParameterizedMesh:
    """A manifold mesh from its faces, with its vertex positions and the
    texture coordinates of its corners.

    Args:
        polygons: The faces, each a list of vertex indices.
        vertex_positions: The position of each vertex, by index (extra
            ones are ignored).
        param_coordinates: Empty (the coordinates are then zero), or the
            texture coordinates of each face's corners, in the face's
            vertex order.

    Returns:
        The geometry (which owns the mesh) and the texture coordinates.

    Raises:
        If the faces do not make a manifold, oriented mesh (see
        `ManifoldSurfaceMesh`), there are fewer positions than vertices,
        or the texture coordinates do not match the faces.
    """
    var mesh = ManifoldSurfaceMesh(polygons)
    var positions = _positions(mesh, vertex_positions)
    var param = CornerData[Vector2](mesh, Vector2.zero())
    if len(param_coordinates) > 0:
        if len(param_coordinates) != mesh.n_faces():
            raise Error(
                String(
                    len(param_coordinates),
                    " lists of texture coordinates for ",
                    mesh.n_faces(),
                    " faces",
                )
            )
        for i in range(mesh.n_faces()):
            ref coords = param_coordinates[i]
            var f = mesh.face(i)
            if len(coords) != mesh.degree(f):
                raise Error(
                    String(
                        "face ",
                        i,
                        " has ",
                        mesh.degree(f),
                        " corners and ",
                        len(coords),
                        " texture coordinates",
                    )
                )
            var h = mesh.halfedge(f)
            for j in range(len(coords)):
                param[mesh.corner(h)] = coords[j]
                h = mesh.next(h)
    return ParameterizedMesh(VertexPositionGeometry(mesh^, positions^), param^)


def _positions(
    mesh: ManifoldSurfaceMesh, vertex_positions: List[Vector3]
) raises -> VertexData[Vector3]:
    var n = mesh.n_vertices()
    if len(vertex_positions) < n:
        raise Error(
            String(len(vertex_positions), " positions for ", n, " vertices")
        )
    var values = List[Vector3](capacity=n)
    for i in range(n):
        values.append(vertex_positions[i])
    return VertexData[Vector3](mesh, values^, Vector3.zero())
