# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# surface_centers.h and src/surface/surface_centers.cpp (commit 019669d,
# MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Finds the center of points or of a distribution on a surface.

`find_center()` minimizes, over points `x` of the surface, the weighted
sum of the geodesic distances to the vertices raised to a power `p`:
with `p = 2` it is the *Karcher mean* (the weighted center of mass),
with `p = 1` the *geometric median*. Each step takes the log map about
the current point (by the vector heat method; see
`VectorHeatMethodSolver.compute_log_map()`), moves along the geodesic
toward the weighted mean of the log map's vectors (for `p = 1` with
weights divided by the distances, Weiszfeld's iteration), halving the
step until the sum decreases, and stops once a step is under a third of
the current face's size. A minimum is found to about that accuracy,
and since the log map is only meaningful within a region about the
point, it is a local minimum, the one nearest the start.

*Differences from geometry-central:* the geometry carries its mesh, so
the mesh argument is dropped. The weights must be finite and not
negative, with a positive sum, and `p` must be 1 or 2; anything else
raises (geometry-central divides by a zero sum). A line search whose
eight halvings all fail ends the search, since every later iteration
would repeat it; and a candidate step is not traced or measured once it is
small enough to stop. Neither changes the result.

*Where geometry-central is wrong:* it starts from a vertex chosen at
random (from a generator seeded by `std::random_device`, so each run
differs), though the log maps that drive the search are not meaningful
far from the point, so from a distant start it ends at another local
minimum or stalls. In its test data, five runs of the same query land
up to 0.86 apart (p = 2) and 1.99 apart (p = 1) on the jittered torus,
2.8 across. Here the search starts at the heaviest vertex (the start
geometry-central left commented out; ties go to the vertex of smaller
index), so the result is the same every time; for `p = 1` from the
`p = 2` center found that way, since Weiszfeld's iteration started at a
vertex of the distribution stops at once (that vertex's own term, of
distance zero, dominates the step): on the regular torus's uniform
cluster, the median found from its first vertex had twice the sum of
geometry-central's best run.

Examples:

```mojo
var center = find_center(geom, [a, b, c])  # the Karcher mean
var median = find_center(geom, weights, p=1)  # the weighted median
```
"""

from std.math import isfinite, sqrt

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.halfedge_element_types import Vertex, VertexData
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.surface_point import SurfacePoint
from mogeometry.surface.trace_geodesic import trace_geodesic
from mogeometry.surface.vector_heat_method import (
    LogMapStrategy,
    VectorHeatMethodSolver,
)
from mogeometry.utilities.element import _check_element
from mogeometry.utilities.vector2 import Vector2

comptime _MAX_ITERATIONS = 100
"""The most steps."""
comptime _LINE_SEARCH_STEPS = 8
"""The most halvings of a step."""
comptime _CONVERGED_FRACTION = 1.0 / 3.0
"""The step, as a fraction of the face's size, below which the search
stops."""
comptime _P1_DISTANCE_EPS = 1e-9
"""The softening of `1 / distance` for `p = 1`, as a fraction of the
square root of the surface's area."""


@fieldwise_init
struct _Evaluation(Copyable, Movable):
    """Holds the sum minimized and the step toward its minimum, at a
    point."""

    var energy: Float64
    """The weighted sum of the distances raised to `p`."""
    var update: Vector2
    """The step, in the point's tangent basis."""


def _evaluate(
    mut geom: Some[IntrinsicGeometry],
    mut solver: VectorHeatMethodSolver,
    support: List[Vertex],
    weights: List[Float64],
    point: SurfacePoint,
    p: Int,
    eps: Float64,
    strategy: LogMapStrategy,
) raises GeometryError -> _Evaluation:
    """Returns the sum and the step at a point, from its log map."""
    var log_map = solver.compute_log_map(geom, point, strategy)
    var energy = 0.0
    var update = Vector2(0.0, 0.0)
    var weight_sum = 0.0
    for k in range(len(support)):
        var coord = log_map[support[k]]
        var w = weights[k]
        var dist2 = coord.norm2()
        if p == 1:
            var dist = sqrt(dist2)
            energy += dist * w
            update = update + w * coord / (dist + eps)
            weight_sum += w / (dist + eps)
        else:
            energy += dist2 * w
            update = update + w * coord
            weight_sum += w
    return _Evaluation(energy, update / weight_sum)


def _search(
    mut geom: Some[IntrinsicGeometry],
    mut solver: VectorHeatMethodSolver,
    support: List[Vertex],
    weights: List[Float64],
    start: SurfacePoint,
    p: Int,
    eps: Float64,
    strategy: LogMapStrategy,
) raises GeometryError -> SurfacePoint:
    """Returns the local minimum reached from `start` by steps along the
    geodesic toward the weighted mean of the log map, each halved until
    the sum decreases, until a step is under a third of the face's size
    (the face areas must be required)."""
    var center = start
    for _ in range(_MAX_ITERATIONS):
        var here = _evaluate(
            geom, solver, support, weights, center, p, eps, strategy
        )
        var face_scale = sqrt(geom.face_areas()[center.face])
        var step_size = 1.0
        var moved = False
        var converged = False
        for _ in range(_LINE_SEARCH_STEPS):
            var step = here.update * step_size
            if step.norm() < _CONVERGED_FRACTION * face_scale:
                converged = True
                break
            var candidate = trace_geodesic(
                geom, center, step
            ).end_point.in_some_face(geom.mesh())
            var there = _evaluate(
                geom, solver, support, weights, candidate, p, eps, strategy
            )
            if there.energy < here.energy:
                center = candidate
                moved = True
                break
            step_size *= 0.5
        if converged or not moved:
            break
    return center


def find_center(
    mut geom: Some[IntrinsicGeometry],
    mut solver: VectorHeatMethodSolver,
    distribution: VertexData[Float64],
    p: Int = 2,
    strategy: LogMapStrategy = LogMapStrategy.VECTOR_HEAT,
) raises GeometryError -> SurfacePoint:
    """Returns the center of a distribution of weights on the vertices,
    with a solver already built.

    Building the `VectorHeatMethodSolver` is most of the cost of a first
    query; pass the same one to find several centers on a geometry.

    Args:
        geom: The geometry the solver was built from.
        solver: The vector heat solver of `geom`, for the log maps.
        distribution: The weight of each vertex (finite, not negative,
            with a positive sum).
        p: The power of the distances minimized: 2 for the Karcher mean,
            1 for the geometric median (defaults to 2).
        strategy: How the log maps are computed (defaults to
            `VECTOR_HEAT`).

    Returns:
        The center, as a point in a face.

    Raises:
        GeometryError: If `p` is not 1 or 2, a weight is negative or not finite,
            the weights sum to zero, or a log map or trace fails.

    Examples:

    ```mojo
    var solver = VectorHeatMethodSolver(geom)
    var center = find_center(geom, solver, weights)
    var median = find_center(geom, solver, weights, p=1)
    ```
    """
    if p != 1 and p != 2:
        raise GeometryError(.value, t"find_center: p must be 1 or 2, not {p}")
    ref mesh0 = geom.mesh()
    var support = List[Vertex]()
    var weights = List[Float64]()
    var total = 0.0
    var heaviest = Vertex()
    var heaviest_weight = 0.0
    for v in mesh0.vertices():
        var w = distribution[v]
        if not isfinite(w) or w < 0.0:
            raise GeometryError(
                .value, t"find_center: the weight at {v} is {w}"
            )
        if w == 0.0:
            continue
        support.append(v)
        weights.append(w)
        total += w
        if w > heaviest_weight:
            heaviest = v
            heaviest_weight = w
    if total <= 0.0:
        raise GeometryError(.value, "find_center: the weights sum to zero")

    geom.require[Quantity.FACE_AREAS]()
    var eps = 0.0
    if p == 1:
        var area = 0.0
        for f in geom.mesh().faces():
            area += geom.face_areas()[f]
        eps = _P1_DISTANCE_EPS * sqrt(area)

    var start = SurfacePoint(heaviest).in_some_face(geom.mesh())
    if p == 1:
        # Weiszfeld's iteration started at a vertex of the distribution
        # stops there (that vertex's own term dominates the step), so start
        # from the mean instead
        start = _search(geom, solver, support, weights, start, 2, 0.0, strategy)
    var center = _search(
        geom, solver, support, weights, start, p, eps, strategy
    )
    geom.unrequire[Quantity.FACE_AREAS]()
    return center


def find_center(
    mut geom: Some[IntrinsicGeometry],
    distribution: VertexData[Float64],
    p: Int = 2,
    strategy: LogMapStrategy = LogMapStrategy.VECTOR_HEAT,
) raises GeometryError -> SurfacePoint:
    """Returns the center of a distribution of weights on the vertices.

    Args:
        geom: The geometry (a triangle mesh).
        distribution: The weight of each vertex (finite, not negative,
            with a positive sum).
        p: The power of the distances minimized: 2 for the Karcher mean,
            1 for the geometric median (defaults to 2).
        strategy: How the log maps are computed (defaults to
            `VECTOR_HEAT`).

    Returns:
        The center, as a point in a face.

    Raises:
        GeometryError: If the mesh is not triangular, `p` is not 1 or 2, a
            weight is negative or not finite, or the weights sum to zero.

    Examples:

    ```mojo
    var center = find_center(geom, weights)
    ```
    """
    var solver = VectorHeatMethodSolver(geom)
    return find_center(geom, solver, distribution, p, strategy)


def _counts(
    mut geom: Some[IntrinsicGeometry], points: List[Vertex]
) raises GeometryError -> VertexData[Float64]:
    """Returns how many times each vertex appears in `points`; raises for
    one that is not a vertex of the mesh."""
    var counts = VertexData[Float64](geom.mesh(), 0.0)
    for v in points:
        _check_element(geom.mesh(), v, "find_center")
        counts[v] += 1.0
    return counts^


def find_center(
    mut geom: Some[IntrinsicGeometry],
    mut solver: VectorHeatMethodSolver,
    points: List[Vertex],
    p: Int = 2,
    strategy: LogMapStrategy = LogMapStrategy.VECTOR_HEAT,
) raises GeometryError -> SurfacePoint:
    """Returns the center of vertices, each weighted by how often it
    appears, with a solver already built.

    Args:
        geom: The geometry the solver was built from.
        solver: The vector heat solver of `geom`, for the log maps.
        points: The vertices (not empty).
        p: The power of the distances minimized: 2 for the Karcher mean,
            1 for the geometric median (defaults to 2).
        strategy: How the log maps are computed (defaults to
            `VECTOR_HEAT`).

    Returns:
        The center, as a point in a face.

    Raises:
        GeometryError: If `points` is empty, `p` is not 1 or 2, or one of
            `points` is not a vertex of the mesh (out of range or deleted).

    Examples:

    ```mojo
    var center = find_center(geom, solver, [a, b, c])
    ```
    """
    var counts = _counts(geom, points)
    return find_center(geom, solver, counts, p, strategy)


def find_center(
    mut geom: Some[IntrinsicGeometry],
    points: List[Vertex],
    p: Int = 2,
    strategy: LogMapStrategy = LogMapStrategy.VECTOR_HEAT,
) raises GeometryError -> SurfacePoint:
    """Returns the center of vertices, each weighted by how often it
    appears.

    Args:
        geom: The geometry (a triangle mesh).
        points: The vertices (not empty).
        p: The power of the distances minimized: 2 for the Karcher mean,
            1 for the geometric median (defaults to 2).
        strategy: How the log maps are computed (defaults to
            `VECTOR_HEAT`).

    Returns:
        The center, as a point in a face.

    Raises:
        GeometryError: If the mesh is not triangular, `points` is empty, `p` is
            not 1 or 2, or one of `points` is not a vertex of the mesh (out of
            range or deleted).

    Examples:

    ```mojo
    var center = find_center(geom, [a, b, c])
    ```
    """
    var counts = _counts(geom, points)
    var solver = VectorHeatMethodSolver(geom)
    return find_center(geom, solver, counts, p, strategy)
