"""Provides point clouds, their neighborhoods and local triangulations,
and the heat method on them.

This is geometry-central's `pointcloud/` directory: `PointCloud` and its
`PointData` and `PointLists` containers, `PointPositionGeometry` (normals, tangent
frames, and the tufted Laplacian and other operators), the local
Delaunay triangulations, `PointCloudHeatSolver`, sampling clouds from
meshes, and reading and writing clouds.
"""

from mogeometry.pointcloud.local_triangulation import (
    PointTriangle,
    build_local_triangulations,
    handle_to_flat_inds,
    handle_to_inds,
)
from mogeometry.pointcloud.neighborhoods import Neighborhoods
from mogeometry.pointcloud.point_cloud_heat_solver import PointCloudHeatSolver
from mogeometry.pointcloud.point_cloud_io import (
    read_point_cloud,
    write_point_cloud,
    write_point_cloud_to_bytes,
)
from mogeometry.pointcloud.point_cloud import (
    Point,
    PointCloud,
    PointData,
    PointLists,
    PointRange,
    reorder_points,
)
from mogeometry.pointcloud.point_position_geometry import (
    OrientedTransport,
    PointPositionGeometry,
    PointQuantity,
    best_fit_normal,
)
from mogeometry.pointcloud.sample_cloud import (
    SampledCloud,
    uniformly_sample_points_on_surface,
)
