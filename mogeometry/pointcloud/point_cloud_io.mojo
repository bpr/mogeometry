# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/pointcloud/
# point_cloud_io.h and src/pointcloud/point_cloud_io.cpp (commit 019669d,
# MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors), which write PLY through happly (MIT
# License, Copyright (c) 2018 Nick Sharp); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Reads and writes point clouds: OBJ (vertex lines) and PLY (the
`vertex` element's `x`, `y`, `z`).

`read_point_cloud()` returns a `PointPositionGeometry` holding the cloud
and its positions; `write_point_cloud()` writes one. OBJ is read with
`SimplePolygonMesh`'s reader (faces are ignored) and written with its
writer (exact decimals); PLY is read with `read_ply` (any encoding) and
written in binary little-endian doubles, as happly writes it.

geometry-central's stream overloads are the byte forms:
`read_point_cloud(data, type)` reads a file's contents and
`write_point_cloud_to_bytes(geom, type)` returns them. As with streams,
the type must be given, `obj` or `ply`.

*Differences from geometry-central:* the reader returns the geometry,
which owns the cloud (geometry-central returns the two), and takes an
`order` (by default the file's; see `reorder_points`). A PLY file has no
`comment Written with hapPLY` line.

Examples:

```mojo
write_point_cloud(geom, "cloud.ply")
var back = read_point_cloud("cloud.ply")
var bytes = write_point_cloud_to_bytes(geom, "obj")
var again = read_point_cloud(bytes^, "obj")
```
"""

from mogeometry.errors import GeometryError
from mogeometry.pointcloud.point_cloud import (
    PointCloud,
    PointData,
    reorder_points,
)
from mogeometry.pointcloud.point_position_geometry import PointPositionGeometry
from mogeometry.surface.element_order import ElementOrder
from mogeometry.surface.simple_polygon_mesh import (
    MeshFileType,
    SimplePolygonMesh,
)
from mogeometry.utilities.ply import PlyData, PlyFormat, read_ply
from mogeometry.utilities.scan import read_file_bytes
from mogeometry.utilities.vector3 import Vector3


def _type_from_filename(
    filename: String, type: String
) raises GeometryError -> String:
    """Returns the cloud file type: `type` if given, else the filename's
    extension in lower case; `obj` or `ply`."""
    var t = type
    if t == "":
        guard case .some(dot) = filename.rfind(".") else:
            raise GeometryError(
                .format,
                (
                    t"Could not auto-detect file type to read/write point cloud"
                    t" from {filename}"
                ),
            )
        t = String(filename[byte = dot + 1 :]).lower()
    if t != "obj" and t != "ply":
        raise GeometryError(
            .format,
            (
                t"Detected file type {t} to read/write point cloud from"
                t" {filename}. This is not a supported file type."
            ),
        )
    return t


def _check_type(type: String) raises GeometryError:
    """Raises unless `type` is `obj` or `ply` (the stream forms' check)."""
    if type != "obj" and type != "ply":
        raise GeometryError(
            .format, t"Did not recognize point cloud file type {type}"
        )


def _geometry(
    var positions: List[Vector3], order: ElementOrder
) raises GeometryError -> PointPositionGeometry:
    """Returns a cloud of the points in `order`, with its geometry."""
    _ = reorder_points(positions, order)
    var cloud = PointCloud(len(positions))
    var pos = PointData[Vector3](cloud, positions^, Vector3.zero())
    return PointPositionGeometry(cloud^, pos^)


def read_point_cloud(
    filename: String,
    type: String = "",
    order: ElementOrder = ElementOrder.INPUT,
) raises GeometryError -> PointPositionGeometry:
    """Reads a point cloud from a file.

    Args:
        filename: The file.
        type: `obj` or `ply`; by default, the file's extension.
        order: The order to number the points in: by default the file's;
            `ElementOrder.SPATIAL` sorts them along a curve (see
            `reorder_points`).

    Returns:
        The cloud's geometry (holding the cloud and its positions).

    Raises:
        GeometryError: If the type is unknown, the file cannot be read or
            parsed, or the order is `ElementOrder.RCM`.
    """
    var t = _type_from_filename(filename, type)
    if t == "obj":
        var mesh = SimplePolygonMesh()
        _ = mesh.read_mesh_from_file(filename, MeshFileType.OBJ)
        return _geometry(mesh.vertex_coordinates.copy(), order)
    var data: List[Byte]
    try:
        data = read_file_bytes(filename)
    except e:
        raise GeometryError(.file, t"couldn't open file {filename}: {e}")
    var ply = read_ply(data^, String(" in ", filename), False)
    return _geometry(ply.positions.copy(), order)


def read_point_cloud(
    var data: List[Byte],
    type: String,
    order: ElementOrder = ElementOrder.INPUT,
) raises GeometryError -> PointPositionGeometry:
    """Reads a point cloud from a file's contents (geometry-central's
    stream overload).

    Args:
        data: The contents.
        type: `obj` or `ply`.
        order: The order to number the points in: by default the file's;
            `ElementOrder.SPATIAL` sorts them along a curve (see
            `reorder_points`).

    Returns:
        The cloud's geometry (holding the cloud and its positions).

    Raises:
        GeometryError: If the type is not `obj` or `ply`, the data cannot be
            parsed, or the order is `ElementOrder.RCM`.
    """
    _check_type(type)
    if type == "obj":
        var mesh = SimplePolygonMesh.from_bytes(data^, MeshFileType.OBJ)
        return _geometry(mesh.vertex_coordinates.copy(), order)
    var ply = read_ply(data^, "", False)
    return _geometry(ply.positions.copy(), order)


def write_point_cloud_to_bytes(
    geom: PointPositionGeometry, type: String
) raises GeometryError -> List[Byte]:
    """Returns the contents of a point cloud file (geometry-central's
    stream overload of `writePointCloud`).

    Args:
        geom: The cloud's geometry.
        type: `obj` or `ply`.

    Returns:
        The bytes of the file.

    Raises:
        GeometryError: If the type is not `obj` or `ply`.
    """
    _check_type(type)
    var coords = List[Vector3](capacity=geom.cloud().n_points())
    for p in geom.cloud().points():
        coords.append(geom.positions()[p])
    if type == "obj":
        var mesh = SimplePolygonMesh(List[List[Int]](), coords^)
        var text = String()
        mesh.write_mesh_to(text, MeshFileType.OBJ)
        return List[Byte](text.as_bytes())
    var ply = PlyData()
    ply.add_vertex_positions(coords)
    return ply.to_bytes(PlyFormat.BINARY)


def write_point_cloud(
    geom: PointPositionGeometry, filename: String, type: String = ""
) raises GeometryError:
    """Writes a point cloud to a file.

    Args:
        geom: The cloud's geometry.
        filename: The file.
        type: `obj` or `ply`; by default, the file's extension.

    Raises:
        GeometryError: If the type is unknown, or the file cannot be written.
    """
    var t = _type_from_filename(filename, type)
    var data = write_point_cloud_to_bytes(geom, t)
    try:
        with open(filename, "w") as f:
            f.write_bytes(data)
    except e:
        raise GeometryError(.file, t"couldn't open output file {filename}: {e}")
