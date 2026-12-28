# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/pointcloud/
# sample_cloud.h and src/pointcloud/sample_cloud.cpp (commit 019669d, MIT
# License, Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Samples a point cloud uniformly from a triangle mesh's surface.

Each sample picks a face with probability proportional to its area, then
a point uniform in it (barycentric coordinates `(1 - sqrt(r1),
sqrt(r1) (1 - r2), sqrt(r1) r2)` for `r1`, `r2` uniform in `[0, 1)`).

*Differences from geometry-central:* the random numbers come from a
`RandomGenerator` given by the caller (geometry-central seeds a new
`std::mt19937` from `std::random_device` on every call); with
`RandomGenerator(s)`, the result is that of geometry-central's code with
its generator seeded `s`. The result is a `SampledCloud` (the cloud, the
positions, and each point's place on the mesh) rather than a tuple.

Examples:

```mojo
var rng = RandomGenerator(7)
var sampled = uniformly_sample_points_on_surface(geom, 1000, rng)
var where = sampled.sources.copy()
var cloud_geom = sampled^.into_geometry()
```

Samples come in random order; `sampled.reorder(ElementOrder.SPATIAL)`
sorts them along a curve first, which about halves the time the cloud's
computations take (it changes the tufted cover: see `reorder_points`).
"""

from std.math import sqrt

from mogeometry.errors import GeometryError
from mogeometry.pointcloud.point_cloud import (
    PointCloud,
    PointData,
    reorder_points,
)
from mogeometry.pointcloud.point_position_geometry import PointPositionGeometry
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.element_order import ElementOrder
from mogeometry.surface.surface_point import SurfacePoint
from mogeometry.surface.vertex_position_geometry import (
    VertexPositionGeometry,
)
from mogeometry.utilities.utilities import (
    RandomGenerator,
    discrete_cumulative,
)
from mogeometry.utilities.vector3 import Vector3


struct SampledCloud(Movable):
    """Holds a point cloud sampled from a surface."""

    var cloud: PointCloud
    """The cloud."""
    var positions: PointData[Vector3]
    """Each point's position."""
    var sources: PointData[SurfacePoint]
    """Each point's place on the mesh (a point in a face)."""

    def __init__(
        out self,
        var cloud: PointCloud,
        var positions: PointData[Vector3],
        var sources: PointData[SurfacePoint],
    ):
        """Initializes the sample.

        Args:
            cloud: The cloud.
            positions: The positions.
            sources: The places on the mesh.
        """
        self.cloud = cloud^
        self.positions = positions^
        self.sources = sources^

    def into_geometry(
        deinit self, k_neighbors: Int = 30
    ) raises GeometryError -> PointPositionGeometry:
        """Returns the geometry of the sampled cloud (dropping `sources`;
        copy them first to keep them).

        Args:
            k_neighbors: How many neighbors each point gets (defaults to 30).

        Returns:
            The geometry, owning the cloud and positions.

        Raises:
            GeometryError: If the geometry cannot be built.
        """
        return PointPositionGeometry(self.cloud^, self.positions^, k_neighbors)

    def reorder(
        mut self, order: ElementOrder
    ) raises GeometryError -> List[Int]:
        """Renumbers the points so that points near each other are near each
        other in memory (`reorder_points`; the sources move with them).

        Samples come in random order, so the cloud's computations read
        memory at random; sorted along a curve, they took about half as
        long on 200,000 points. The tufted cover, and so the Laplacian and
        the heat method, come out otherwise (see `reorder_points`).

        Args:
            order: `ElementOrder.SPATIAL`, or `ElementOrder.INPUT` to
                change nothing.

        Returns:
            Each old point's new index.

        Raises:
            GeometryError: If the order is `ElementOrder.RCM`.
        """
        var n = self.cloud.n_points()
        var coords = List[Vector3](capacity=n)
        for i in range(n):
            coords.append(self.positions[i])
        var new_point = reorder_points(coords, order)
        if order == ElementOrder.INPUT:
            return new_point^
        var sources = PointData[SurfacePoint](self.cloud, SurfacePoint())
        for i in range(n):
            sources[new_point[i]] = self.sources[i]
        self.positions = PointData[Vector3](self.cloud, coords^, Vector3.zero())
        self.sources = sources^
        return new_point^


def uniformly_sample_points_on_surface(
    mut geom: VertexPositionGeometry, n_pts: Int, mut rng: RandomGenerator
) raises GeometryError -> SampledCloud:
    """Samples points uniformly by area from a triangle mesh's surface.

    Args:
        geom: The mesh's geometry.
        n_pts: How many points.
        rng: The random numbers.

    Returns:
        The cloud, its positions, and where on the mesh each point is.

    Raises:
        GeometryError: If a face is not a triangle, or `n_pts` is negative.
    """
    ref mesh = geom.mesh()
    geom.require[Quantity.FACE_AREAS]()
    var areas = List[Float64](capacity=mesh.n_faces())
    var faces = List[Int](capacity=mesh.n_faces())
    for f in mesh.faces():
        if mesh.degree(f) != 3:
            raise GeometryError(
                .unsupported,
                (
                    "uniformly_sample_points_on_surface: can only sample point"
                    " cloud from triangular mesh"
                ),
            )
        areas.append(geom.face_areas()[f])
        faces.append(f.index())
    geom.unrequire[Quantity.FACE_AREAS]()
    var cumulative = discrete_cumulative(areas)

    var cloud = PointCloud(n_pts)
    var pos = PointData[Vector3](cloud, Vector3.zero())
    var sources = PointData[SurfacePoint](cloud, SurfacePoint())
    for p in cloud.points():
        var f = mesh.face(faces[rng.discrete(cumulative)])
        var r1 = rng.unit_rand()
        var r2 = rng.unit_rand()
        var s1 = sqrt(r1)
        var sp = SurfacePoint(f, Vector3(1.0 - s1, s1 * (1.0 - r2), s1 * r2))
        pos[p] = sp.interpolate(mesh, geom.vertex_positions())
        sources[p] = sp
    return SampledCloud(cloud^, pos^, sources^)
