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

*Differences from geometry-central:* the reader returns the geometry,
which owns the cloud (geometry-central returns the two). There are no
stream versions; `write_point_cloud_to_bytes` gives the file's contents.

Examples:

```mojo
write_point_cloud(geom, "cloud.ply")
var back = read_point_cloud("cloud.ply")
```
"""

from std.memory import bitcast

from mogeometry.pointcloud.point_cloud import PointCloud, PointData
from mogeometry.pointcloud.point_position_geometry import PointPositionGeometry
from mogeometry.surface.simple_polygon_mesh import (
    MeshFileType,
    SimplePolygonMesh,
)
from mogeometry.utilities.ply import read_ply
from mogeometry.utilities.scan import read_file_bytes
from mogeometry.utilities.vector3 import Vector3


def _type_from_filename(filename: String, type: String) raises -> String:
    """Returns the cloud file type: `type` if given, else the filename's
    extension in lower case; `obj` or `ply`."""
    var t = type
    if t == "":
        var dot = filename.rfind(".")
        if dot < 0:
            raise Error(
                String(
                    "Could not auto-detect file type to read/write point",
                    " cloud from ",
                    filename,
                )
            )
        t = String(filename[byte = dot + 1 :]).lower()
    if t != "obj" and t != "ply":
        raise Error(
            String(
                "Detected file type ",
                t,
                " to read/write point cloud from ",
                filename,
                ". This is not a supported file type.",
            )
        )
    return t


def read_point_cloud(
    filename: String, type: String = ""
) raises -> PointPositionGeometry:
    """Reads a point cloud from a file.

    Args:
        filename: The file.
        type: `obj` or `ply`; by default, the file's extension.

    Returns:
        The cloud's geometry (holding the cloud and its positions).

    Raises:
        Error: If the type is unknown, or the file cannot be read or
            parsed.
    """
    var t = _type_from_filename(filename, type)
    var positions: List[Vector3]
    if t == "obj":
        var mesh = SimplePolygonMesh()
        _ = mesh.read_mesh_from_file(filename, MeshFileType.OBJ)
        positions = mesh.vertex_coordinates.copy()
    else:
        var data: List[Byte]
        try:
            data = read_file_bytes(filename)
        except e:
            raise Error(String("couldn't open file ", filename, ": ", e))
        var ply = read_ply(data^, String(" in ", filename), False)
        positions = ply.positions.copy()
    var cloud = PointCloud(len(positions))
    var pos = PointData[Vector3](cloud, positions^, Vector3.zero())
    return PointPositionGeometry(cloud^, pos^)


def write_point_cloud_to_bytes(
    geom: PointPositionGeometry, type: String
) raises -> List[Byte]:
    """Returns the contents of a point cloud file.

    Args:
        geom: The cloud's geometry.
        type: `obj` or `ply`.

    Returns:
        The bytes of the file.

    Raises:
        Error: If the type is unknown.
    """
    var t = _type_from_filename("", type) if type != "" else String("")
    var n = geom.cloud().n_points()
    if t == "obj":
        var coords = List[Vector3](capacity=n)
        for p in geom.cloud().points():
            coords.append(geom.positions()[p])
        var mesh = SimplePolygonMesh(List[List[Int]](), coords^)
        var text = String()
        mesh.write_mesh_to(text, MeshFileType.OBJ)
        return List[Byte](text.as_bytes())
    var header = String(
        "ply\nformat binary_little_endian 1.0\nelement vertex ",
        n,
        "\nproperty double x\nproperty double y\nproperty double z\n",
        "end_header\n",
    )
    var out = List[Byte](header.as_bytes())
    for p in geom.cloud().points():
        var x = geom.positions()[p]
        for c in range(3):
            var bits = bitcast[DType.uint64](x[c])
            for k in range(8):
                out.append(Byte((bits >> UInt64(8 * k)) & 0xFF))
    return out^


def write_point_cloud(
    geom: PointPositionGeometry, filename: String, type: String = ""
) raises:
    """Writes a point cloud to a file.

    Args:
        geom: The cloud's geometry.
        filename: The file.
        type: `obj` or `ply`; by default, the file's extension.

    Raises:
        Error: If the type is unknown, or the file cannot be written.
    """
    var t = _type_from_filename(filename, type)
    var data = write_point_cloud_to_bytes(geom, t)
    try:
        with open(filename, "w") as f:
            f.write_bytes(data)
    except e:
        raise Error(String("couldn't open output file ", filename, ": ", e))
