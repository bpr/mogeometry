# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/pointcloud/
# neighborhoods.h and src/pointcloud/neighborhoods.cpp (commit 019669d, MIT
# License, Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Finds each point's nearest neighbors in a point cloud.

`Neighborhoods` holds, for every point, its `k` nearest other points,
nearest first (`NearestNeighborFinder.all_k_nearest_neighbors`; ties by the
smaller index).

*Differences from geometry-central:* the neighborhoods hold no
reference to the cloud, and the neighbors are stored in one array
(`neighbors` is a `PointLists` built on the cloud; geometry-central's is
a list per point).

Examples:

```mojo
var hoods = Neighborhoods(cloud, positions, 30)
for q in hoods.neighbors[p]:
    print(q)
```
"""

from mogeometry.errors import GeometryError
from mogeometry.pointcloud.point_cloud import (
    Point,
    PointCloud,
    PointData,
    PointLists,
)
from mogeometry.utilities.knn import NearestNeighborFinder
from mogeometry.utilities.vector3 import Vector3


struct Neighborhoods(Copyable, Movable):
    """Holds the `k` nearest neighbors of every point of a cloud
    (geometry-central's `Neighborhoods`)."""

    var neighbors: PointLists[Point]
    """Each point's neighbors, nearest first."""

    def __init__(
        out self,
        cloud: PointCloud,
        positions: PointData[Vector3],
        n_neighbors: Int,
    ) raises GeometryError:
        """Finds every point's `n_neighbors` nearest other points.

        Args:
            cloud: The cloud.
            positions: The position of each point.
            n_neighbors: How many neighbors per point.

        Raises:
            GeometryError: If the cloud has no more than `n_neighbors` points.
        """
        var points = List[Vector3](capacity=cloud.n_points())
        for p in cloud.points():
            points.append(positions[p])
        var finder = NearestNeighborFinder(points)
        var near = finder.all_k_nearest_neighbors(n_neighbors)
        var n = cloud.n_points()
        var start = List[Int](capacity=n + 1)
        for i in range(n + 1):
            start.append(i * n_neighbors)
        var points_near = List[Point](capacity=len(near))
        for i in near:
            points_near.append(cloud.point(i))
        self.neighbors = PointLists[Point](cloud, start^, points_near^)
