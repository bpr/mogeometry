# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# poisson_disk_sampler.h and src/surface/poisson_disk_sampler.cpp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Samples points on a surface no two of which are nearer than a distance
(Poisson disk sampling).

Bridson's algorithm ("Fast Poisson Disk Sampling in Arbitrary
Dimensions", 2007), on the surface: starting from a face's barycenter in
each connected component, repeatedly pick a random active sample and
trace geodesics from it in `k_candidates` random directions, at random
lengths between `min_dist` and twice that; the first end point at least
`min_dist` (in 3D) from every sample becomes a sample, and a sample none
of whose candidates succeed stops being active. A grid of buckets
`min_dist / sqrt(3)` wide finds the samples near a candidate.

Points to avoid keep samples away: in 3D, none within
`min_dist_avoidance` (or `min_dist`, if larger) of one; otherwise, none
within `min_dist` of a ring of points traced geodesically around it, out
to `min_dist_avoidance`.

*Differences from geometry-central:*

- A candidate is checked against the buckets within two of its own, and
  each bucket keeps every point in it. geometry-central checks only the
  adjacent buckets (but a point within `min_dist` can be two buckets
  away along an axis: `sqrt(3)` bucket widths), and keeps only a
  bucket's first point, so it accepts samples nearer than `min_dist`.
- 3D avoidance is by distance to the point. geometry-central fills a
  ball with fictitious samples whose spacing is in the wrong units (its
  steps in `z` and angle are `min_dist`, not `min_dist` over the layer's
  radius), so how much it avoids depends on the scale.
- The grid is centered at the bounding box's center (geometry-central's
  "bounding box" is a vertex no other vertex is below in every
  coordinate; it only shifts the grid).
- The random numbers come from a `RandomGenerator` the caller gives (in
  `sample`); geometry-central draws from its global generator, seeded
  from `std::random_device`. Seeded alike, the two draw the same
  candidates.

Examples:

```mojo
var sampler = PoissonDiskSampler(geom)
var rng = RandomGenerator(3)
var samples = sampler.sample(geom, rng, PoissonDiskOptions(min_dist=0.1))
```
"""

from std.math import floor, sqrt

from mogeometry.errors import GeometryError
from mogeometry.surface.halfedge_element_types import Face, FaceData
from mogeometry.surface.surface_point import SurfacePoint, _check_point
from mogeometry.surface.trace_geodesic import trace_geodesic
from mogeometry.surface.vertex_position_geometry import (
    VertexPositionGeometry,
)
from mogeometry.utilities.utilities import PI, RandomGenerator
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


struct PoissonDiskOptions(Copyable, Movable):
    """Holds how `PoissonDiskSampler.sample()` samples (geometry-central's
    `PoissonDiskOptions`)."""

    var min_dist: Float64
    """The least distance between samples."""
    var k_candidates: Int
    """How many candidates to try around a sample before retiring it."""
    var points_to_avoid: List[SurfacePoint]
    """Points samples must keep away from."""
    var min_dist_avoidance: Float64
    """How far from them."""
    var use_3d_avoidance: Bool
    """Whether that distance is in 3D (else geodesic)."""

    def __init__(
        out self,
        *,
        min_dist: Float64 = 1.0,
        k_candidates: Int = 30,
        var points_to_avoid: List[SurfacePoint] = List[SurfacePoint](),
        min_dist_avoidance: Float64 = 1.0,
        use_3d_avoidance: Bool = True,
    ):
        """Creates the options (geometry-central's defaults by default).

        Args:
            min_dist: The least distance between samples (defaults to 1).
            k_candidates: Candidates per sample (defaults to 30).
            points_to_avoid: Points to keep away from (defaults to none).
            min_dist_avoidance: How far from them (defaults to 1).
            use_3d_avoidance: Measure that in 3D (defaults to True).
        """
        self.min_dist = min_dist
        self.k_candidates = k_candidates
        self.points_to_avoid = points_to_avoid^
        self.min_dist_avoidance = min_dist_avoidance
        self.use_3d_avoidance = use_3d_avoidance


struct _Grid(Movable):
    """A grid of buckets holding points, keyed by integer coordinates."""

    var side: Float64
    var center: Vector3
    var buckets: Dict[Int, List[Vector3]]

    def __init__(out self, side: Float64, center: Vector3):
        self.side = side
        self.center = center
        self.buckets = Dict[Int, List[Vector3]]()

    @staticmethod
    def _key(i: Int, j: Int, k: Int) -> Int:
        # 21 bits per coordinate, offset to be nonnegative
        comptime OFF = 1 << 20
        return ((i + OFF) << 42) | ((j + OFF) << 21) | (k + OFF)

    def cell(self, p: Vector3) -> SIMD[.int64, 4]:
        var c = (p - self.center) / self.side
        return SIMD[.int64, 4](
            Int64(floor(c.x)), Int64(floor(c.y)), Int64(floor(c.z)), 0
        )

    def add(mut self, p: Vector3):
        var c = self.cell(p)
        var key = Self._key(Int(c[0]), Int(c[1]), Int(c[2]))
        self.buckets.setdefault(key, List[Vector3]()).append(p)

    def any_within(self, p: Vector3, r: Float64) -> Bool:
        var c = self.cell(p)
        for di in range(-2, 3):
            for dj in range(-2, 3):
                for dk in range(-2, 3):
                    var key = Self._key(
                        Int(c[0]) + di, Int(c[1]) + dj, Int(c[2]) + dk
                    )
                    if case .some(ref points) = self.buckets.get(key):
                        for q in points:
                            if (p - q).norm() < r:
                                return True
        return False


struct PoissonDiskSampler(Movable):
    """Samples a surface by Poisson disk sampling (geometry-central's
    `PoissonDiskSampler`)."""

    var _faces_per_component: List[Int]
    """A face of each connected component (its first face)."""
    var _map_center: Vector3
    """The center of the bucket grid."""
    var _n_vertices: Int
    """The number of vertices of the mesh it was built for."""

    def __init__(out self, geom: VertexPositionGeometry) raises GeometryError:
        """Prepares to sample a surface: finds its connected components and
        its bounding box.

        Args:
            geom: The surface's geometry.

        Raises:
            GeometryError: If the mesh has no vertices.
        """
        ref mesh = geom.mesh()
        var lo = Vector3.constant(Float64.max)
        var hi = Vector3.constant(-Float64.max)
        for v in mesh.vertices():
            lo = lo.componentwise_min(geom.vertex_positions()[v])
            hi = hi.componentwise_max(geom.vertex_positions()[v])
        self._map_center = 0.5 * (lo + hi)
        self._n_vertices = mesh.n_vertices()
        self._faces_per_component = List[Int]()
        var marked = FaceData[Bool](mesh, False)
        for f in mesh.faces():
            if marked[f]:
                continue
            marked[f] = True
            self._faces_per_component.append(f.index())
            var stack: List[Face] = [f]
            while len(stack) > 0:
                var g = stack.pop()
                for h in mesh.adjacent_faces(g):
                    if not marked[h]:
                        marked[h] = True
                        stack.append(h)

    def sample(
        self,
        mut geom: VertexPositionGeometry,
        mut rng: RandomGenerator,
        options: PoissonDiskOptions = PoissonDiskOptions(),
    ) raises GeometryError -> List[SurfacePoint]:
        """Samples the surface.

        Args:
            geom: The geometry the sampler was built for.
            rng: The random numbers.
            options: The distances and the points to avoid (defaults to
                `PoissonDiskOptions()`).

        Returns:
            The samples, in the order they were made.

        Raises:
            GeometryError: If the geometry has another number of vertices,
                `min_dist` is not positive, or a point to avoid is at an element
                the mesh does not have (out of range or deleted).
        """
        if geom.mesh().n_vertices() != self._n_vertices:
            raise GeometryError(
                .mismatch,
                "PoissonDiskSampler: not the geometry it was built for",
            )
        var r = options.min_dist
        if not (r > 0.0):
            raise GeometryError(
                .value,
                t"PoissonDiskSampler: min_dist must be positive, found {r}",
            )
        for ref pt in options.points_to_avoid:
            _check_point(geom.mesh(), pt, "PoissonDiskSampler.sample")
        var grid = _Grid(r / sqrt(3.0), self._map_center)
        var avoid = List[Vector3]()
        var avoid_radius = max(options.min_dist_avoidance, r)
        for pt in options.points_to_avoid:
            var pos = pt.interpolate(geom.mesh(), geom.vertex_positions())
            if options.use_3d_avoidance:
                avoid.append(pos)
                continue
            grid.add(pos)
            var radius = r
            while radius < options.min_dist_avoidance:
                var theta = 0.0
                while theta <= 2.0 * PI:
                    var trace = trace_geodesic(
                        geom, pt, Vector2.from_angle(theta) * radius
                    )
                    grid.add(
                        trace.end_point.interpolate(
                            geom.mesh(), geom.vertex_positions()
                        )
                    )
                    theta += r / radius / 2.0
                radius += r

        var samples = List[SurfacePoint]()
        for fi in self._faces_per_component:
            var x0 = SurfacePoint(
                geom.mesh().face(fi), Vector3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
            )
            var active: List[SurfacePoint] = [x0]
            samples.append(x0)
            grid.add(x0.interpolate(geom.mesh(), geom.vertex_positions()))
            while len(active) > 0:
                var idx = rng.random_index(len(active))
                var xi = active[idx]
                var got = False
                for _ in range(options.k_candidates):
                    var dir = Vector2.from_angle(
                        rng.uniform_real(0.0, 2.0 * PI)
                    )
                    var dist = rng.uniform_real(r, 2.0 * r)
                    var candidate = trace_geodesic(
                        geom, xi, dir * dist
                    ).end_point
                    var q = candidate.interpolate(
                        geom.mesh(), geom.vertex_positions()
                    )
                    var ok = not grid.any_within(q, r)
                    for a in avoid:
                        if (q - a).norm() < avoid_radius:
                            ok = False
                    if ok:
                        samples.append(candidate)
                        active.append(candidate)
                        grid.add(q)
                        got = True
                        break
                if got:
                    continue
                active[idx] = active[len(active) - 1]
                _ = active.pop()
        return samples^
