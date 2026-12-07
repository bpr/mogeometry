# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/meshio.h
# and src/surface/meshio.cpp (commit 019669d, MIT License, Copyright (c)
# 2017-2019 Nicholas Sharp and the geometry-central contributors); see
# NOTICE.
# ===----------------------------------------------------------------------=== #
"""Reads and writes mesh files.

Reading gives a `VertexPositionGeometry` (a `ManifoldSurfaceMesh` with
its vertex positions), and texture coordinates, from an OBJ, PLY, STL, or
OFF file; writing takes the geometry to an OBJ file.

As geometry-central does, reading drops the vertices no face uses, and
for STL files merges vertices with identical positions (STL lists each
triangle's corners separately). The mesh's vertices are then the file's
used vertices, in the file's order, and its faces are the file's, unless
an `order` other than `ElementOrder.INPUT` is given: then the vertices
and faces are renumbered for memory locality (not in geometry-central;
the `element_order` module has the orders and what they save).

*Differences from geometry-central:* the readers return the geometry,
which owns the mesh, not the mesh and the geometry; the writers take the
geometry. Not ported: the general `SurfaceMesh` readers
(`read_surface_mesh`), the legacy `load_mesh` and `WavefrontOBJ`, and the
Polyscope helpers.

Examples:

```mojo
var geom = read_manifold_surface_mesh("spot.ply")
for v in geom.mesh().vertices():
    var p = geom.vertex_positions()[v]
write_surface_mesh(geom, "spot.obj")
```
"""

from mogeometry.surface.element_order import ElementOrder
from mogeometry.surface.halfedge_element_types import CornerData, VertexData
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.simple_polygon_mesh import (
    MeshFileType,
    SimplePolygonMesh,
)
from mogeometry.surface.surface_mesh_factories import (
    ParameterizedMesh,
    make_manifold_surface_mesh_and_geometry,
    make_parameterized_manifold_surface_mesh_and_geometry,
)
from mogeometry.surface.vertex_position_geometry import (
    VertexPositionGeometry,
)
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


def read_manifold_surface_mesh(
    filename: String,
    type: MeshFileType = MeshFileType.DETECT,
    order: ElementOrder = ElementOrder.INPUT,
) raises -> VertexPositionGeometry:
    """Reads the manifold mesh in a file, with its vertex positions.

    Args:
        filename: The file.
        type: Its format; by default, the one its extension names.
        order: The order to number the elements in; by default, the
            file's (see `SimplePolygonMesh.reorder`).

    Returns:
        The mesh with its positions.

    Raises:
        Error: If the type cannot be detected, the file cannot be read or
            parsed, or its faces do not make a manifold, oriented mesh.
    """
    var soup = SimplePolygonMesh()
    var t = soup.read_mesh_from_file(filename, type)
    _process_loaded_mesh(soup, t, order)
    return make_manifold_surface_mesh_and_geometry(
        soup.polygons, soup.vertex_coordinates
    )


def read_manifold_surface_mesh(
    var data: List[Byte],
    type: MeshFileType,
    order: ElementOrder = ElementOrder.INPUT,
) raises -> VertexPositionGeometry:
    """Reads the manifold mesh in a file's contents, with its vertex
    positions.

    Args:
        data: The contents.
        type: Their format (not `DETECT`).
        order: The order to number the elements in; by default, the
            file's (see `SimplePolygonMesh.reorder`).

    Returns:
        The mesh with its positions.

    Raises:
        Error: If `type` is `DETECT`, the data cannot be parsed, or its
            faces do not make a manifold, oriented mesh.
    """
    var soup = SimplePolygonMesh.from_bytes(data^, type)
    _process_loaded_mesh(soup, type, order)
    return make_manifold_surface_mesh_and_geometry(
        soup.polygons, soup.vertex_coordinates
    )


def read_parameterized_manifold_surface_mesh(
    filename: String,
    type: MeshFileType = MeshFileType.DETECT,
    order: ElementOrder = ElementOrder.INPUT,
) raises -> ParameterizedMesh:
    """Reads the manifold mesh in a file, with its vertex positions and the
    texture coordinates at its corners (zero if the file has none).

    Args:
        filename: The file.
        type: Its format; by default, the one its extension names.
        order: The order to number the elements in; by default, the
            file's (see `SimplePolygonMesh.reorder`).

    Returns:
        The mesh with its positions, and its texture coordinates.

    Raises:
        Error: If the type cannot be detected, the file cannot be read or
            parsed, or its faces do not make a manifold, oriented mesh.
    """
    var soup = SimplePolygonMesh()
    var t = soup.read_mesh_from_file(filename, type)
    _process_loaded_mesh(soup, t, order)
    return make_parameterized_manifold_surface_mesh_and_geometry(
        soup.polygons, soup.vertex_coordinates, soup.param_coordinates
    )


def write_surface_mesh(
    geometry: VertexPositionGeometry,
    filename: String,
    type: MeshFileType = MeshFileType.DETECT,
) raises:
    """Writes a mesh and its vertex positions to a file (OBJ only, as in
    geometry-central).

    Numbers are written so that they read back exactly.

    Args:
        geometry: The mesh with its positions.
        filename: The file.
        type: Its format; by default, the one its extension names.

    Raises:
        Error: If the type is not OBJ, or the file cannot be written.
    """
    ref mesh = geometry.mesh()
    var soup = SimplePolygonMesh(
        mesh.get_face_vertex_list(),
        _position_list(mesh, geometry.vertex_positions()),
    )
    soup.write_mesh(filename, type)


def write_surface_mesh(
    geometry: VertexPositionGeometry,
    tex_coords: CornerData[Vector2],
    filename: String,
    type: MeshFileType = MeshFileType.DETECT,
) raises:
    """Writes a mesh, its vertex positions, and the texture coordinates at
    its corners to a file (OBJ only, as in geometry-central).

    Args:
        geometry: The mesh with its positions.
        tex_coords: The texture coordinates at each corner.
        filename: The file.
        type: Its format; by default, the one its extension names.

    Raises:
        Error: If the type is not OBJ, or the file cannot be written.
    """
    ref mesh = geometry.mesh()
    var uv = List[List[Vector2]](capacity=mesh.n_faces())
    for f in mesh.faces():
        var face = List[Vector2]()
        for c in mesh.adjacent_corners(f):
            face.append(tex_coords[c])
        uv.append(face^)
    var soup = SimplePolygonMesh(
        mesh.get_face_vertex_list(),
        _position_list(mesh, geometry.vertex_positions()),
        uv^,
    )
    soup.write_mesh(filename, type)


def pack_to_param(
    mesh: ManifoldSurfaceMesh, vals: VertexData[Float64]
) -> CornerData[Vector2]:
    """Returns texture coordinates `(vals[v], 0)` at each corner, `v` its
    vertex.

    This is a way to write a scalar function as an OBJ's texture
    coordinates.

    Args:
        mesh: The mesh.
        vals: A value at each vertex.

    Returns:
        The coordinates at each corner.
    """
    var out = CornerData[Vector2](mesh, Vector2.zero())
    for c in mesh.corners():
        out[c] = Vector2(vals[mesh.vertex(c)], 0.0)
    return out^


def pack_to_param(
    mesh: ManifoldSurfaceMesh,
    vals_x: VertexData[Float64],
    vals_y: VertexData[Float64],
) -> CornerData[Vector2]:
    """Returns texture coordinates `(vals_x[v], vals_y[v])` at each corner,
    `v` its vertex.

    Args:
        mesh: The mesh.
        vals_x: The first coordinate at each vertex.
        vals_y: The second coordinate at each vertex.

    Returns:
        The coordinates at each corner.
    """
    var out = CornerData[Vector2](mesh, Vector2.zero())
    for c in mesh.corners():
        var v = mesh.vertex(c)
        out[c] = Vector2(vals_x[v], vals_y[v])
    return out^


def _process_loaded_mesh(
    mut soup: SimplePolygonMesh, type: MeshFileType, order: ElementOrder
) raises:
    """Drops the unused vertices, for STL merges identical ones, and
    renumbers the elements in `order`."""
    _ = soup.strip_unused_vertices()
    if type == MeshFileType.STL:
        soup.merge_identical_vertices()
    _ = soup.reorder(order)


def _position_list(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3]
) -> List[Vector3]:
    """Returns the vertex positions as a list, in vertex order."""
    var out = List[Vector3](capacity=mesh.n_vertices())
    for v in mesh.vertices():
        out.append(positions[v])
    return out^
