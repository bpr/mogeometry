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
reference to the cloud (`neighbors` is a `PointData` built on it).

Examples:

```mojo
var hoods = Neighborhoods(cloud, positions, 30)
for q in hoods.neighbors[p]:
    print(q)
```
"""

from mogeometry.pointcloud.point_cloud import Point, PointCloud, PointData
from mogeometry.utilities.knn import NearestNeighborFinder
from mogeometry.utilities.vector3 import Vector3


struct Neighborhoods(Copyable, Movable):
    """Holds the `k` nearest neighbors of every point of a cloud
    (geometry-central's `Neighborhoods`)."""

    var neighbors: PointData[List[Point]]
    """Each point's neighbors, nearest first."""

    def __init__(
        out self,
        cloud: PointCloud,
        positions: PointData[Vector3],
        n_neighbors: Int,
    ) raises:
        """Finds every point's `n_neighbors` nearest other points.

        Args:
            cloud: The cloud.
            positions: The position of each point.
            n_neighbors: How many neighbors per point.

        Raises:
            Error: If the cloud has no more than `n_neighbors` points.
        """
        var points = List[Vector3](capacity=cloud.n_points())
        for p in cloud.points():
            points.append(positions[p])
        var finder = NearestNeighborFinder(points)
        var near = finder.all_k_nearest_neighbors(n_neighbors)
        self.neighbors = PointData[List[Point]](cloud, List[Point]())
        var k = n_neighbors
        for p in cloud.points():
            var at = p.index() * k
            var out = List[Point](capacity=k)
            for j in range(k):
                out.append(cloud.point(near[at + j]))
            self.neighbors[p] = out^
