# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# exact_geodesics.h, exact_geodesic_helpers.h and .ipp, and
# src/surface/exact_geodesics.cpp and exact_geodesic_helpers.cpp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors), which modify Danil Kirsanov's geodesic
# library (https://code.google.com/p/geodesic/, MIT License, Copyright (C)
# 2008 Danil Kirsanov); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Computes the exact polyhedral geodesic distance on a triangle mesh, by
the MMP algorithm.

The algorithm is that of Mitchell, Mount, and Papadimitriou ("The
discrete geodesic problem", 1987), as Surazhsky et al. implement it
("Fast exact and approximate geodesics on meshes", 2005): each edge
carries a list of intervals (*windows*), each a stretch of the edge over
which the distance is that from one pseudo-source (a source, or a saddle
or boundary vertex a shortest path bends around) seen through a sequence
of unfolded faces. Windows are propagated across faces in order of
their smallest distance, and where two cover the same stretch, the
nearer one wins. The distance is then exact (up to rounding) at every
point of the surface, not only at vertices, and shortest paths can be
traced back from any point.

`GeodesicAlgorithmExact` keeps the windows of its last `propagate()`;
every query reads them. A propagation may stop early, after a distance
(`max_propagation_distance`) or once given points are covered
(`stop_points`); points beyond where it stopped are unreached. Unreached
points (beyond the stop, or in another component) have distance
infinity and no path. `exact_geodesic_distance()` gives the distance
from one vertex to every vertex in one call.

*Differences from geometry-central:* `GeodesicAlgorithmExact` takes the
geometry in every method instead of holding references;
`get_distance`, `get_distance_function`, `get_distance_gradient`,
`get_log`, and `get_edge_intervals` are `distance()`,
`distance_function()`, `distance_gradient()`, `log()`, and
`edge_intervals()` (the last returns `EdgeInterval`s, copies);
`trace_back` returns a `TraceBackResult` (the path and its length)
instead of filling a reference; `closest_source` returns a
`ClosestSource` (index -1 if unreached); unreached points have distance
`inf` instead of `GEODESIC_INF` (1e100); a mesh that is not triangular
raises. geometry-central's handling of non-manifold vertices is left
out, since the mesh is manifold. Its `print_statistics` is
`statistics()`. The windows' priority queue is a binary heap with lazy
deletion instead of a `std::set`; it pops in the same order.

*Where geometry-central is wrong:*

- `max_propagation_distance` alone never stops geometry-central's
  propagation (its check returns early when there are no stop points);
  here it stops once the nearest window is that far, and with stop
  points it stops when either condition is met (geometry-central needs
  both when both are given).
- Its traces that reach an edge source through a face next to it end
  with the source twice, a rounding error apart (the point where the
  source's own window is crossed, then the source), and its log map
  there takes its direction from that empty last segment, along the
  edge. Here a trace (and the gradient) steps straight to a source
  sharing a face with the point when that is as short as any path
  through an edge (geometry-central asks whether an interval at the
  point comes straight from a source, which agrees but for ties).
- A point's coordinates in an edge's frame come from its barycentric
  coordinates in the face (the triangle's height from Kahan's form of
  Heron's formula) instead of `sqrt(d0^2 - x^2)` from its distances to
  the edge's ends, which loses half the digits near the edge.
- The gradient at a source is zero instead of NaN (0 / 0).

Examples:

```mojo
var d = exact_geodesic_distance(geom, v)  # from one vertex

var mmp = GeodesicAlgorithmExact(geom)
mmp.propagate(geom, [SurfacePoint(v), SurfacePoint(f, bary)])
var dist = mmp.distance_function(geom)  # at every vertex
var x = mmp.distance(geom, p)  # at any point
var path = mmp.trace_back(geom, p).path  # p, ..., its source
var log = mmp.log(geom, p)  # in the source's frame
```
"""

from std.math import cos, inf, isfinite, sin, sqrt

from mogeometry.errors import GeometryError
from mogeometry.surface.barycentric_coordinate_helpers import (
    barycentric_displacement_to_cartesian,
)
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.halfedge_element_types import (
    CornerData,
    Edge,
    EdgeData,
    Face,
    Halfedge,
    Vertex,
    VertexData,
)
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.surface_point import (
    SurfacePoint,
    SurfacePointType,
    _check_point,
    shared_face,
)
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3

comptime GEODESIC_INF: Float64 = 1e100
"""The distance of an interval no source reaches (geometry-central's
`GEODESIC_INF`); results report `inf` instead."""

comptime SMALLEST_INTERVAL_RATIO: Float64 = 1e-6
"""Intervals shorter than this fraction of their edge are dropped, and
positions this close to an edge's end are taken as the end."""

comptime _FROM_HALFEDGE = 0
"""The direction of an interval propagated across a face."""
comptime _FROM_SOURCE = 1
"""The direction of an interval seen directly from a source."""
comptime _UNDEFINED = 2
"""The direction of an interval no source reaches."""
comptime _NONE = -1
"""No interval: a null pool index."""


# ===----------------------------------------------------------------------=== #
# Results
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct TraceBackResult(Copyable, Movable):
    """Holds a shortest path traced back from a point to its nearest
    source."""

    var path: List[SurfacePoint]
    """The path's points: the start, the points where it crosses edges
    or passes through vertices, and the source. A single point if the
    start is a source; empty if it is unreached."""
    var length: Float64
    """The geodesic distance from the start to the source (`inf` if
    unreached)."""


@fieldwise_init
struct ClosestSource(ImplicitlyCopyable, Movable):
    """Holds the source nearest a point, and how far it is."""

    var index: Int
    """The source's index in the list given to `propagate` (-1 if the
    point is unreached)."""
    var distance: Float64
    """The geodesic distance (`inf` if unreached)."""


@fieldwise_init
struct EdgeInterval(ImplicitlyCopyable, Movable, Writable):
    """Holds one interval (window) of an edge: a stretch of the edge
    whose distance is that from a pseudo-source.

    The interval is laid out in the edge's frame (its first halfedge's
    tail at the origin, its tip at `(length, 0)`, the pseudo-source below
    the axis).
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var start: Float64
    """Where the interval starts, as a distance from the edge's tail."""
    var stop: Float64
    """Where it stops (the next interval's start, or the length)."""
    var pseudo_source_distance: Float64
    """The distance at the pseudo-source (`inf` for a stretch no source
    has reached)."""
    var pseudo_x: Float64
    """The pseudo-source's x coordinate."""
    var pseudo_y: Float64
    """Its y coordinate (at most 0)."""
    var min_distance: Float64
    """The smallest distance over the interval."""
    var source_index: Int
    """The source the distance comes from."""
    var from_source: Bool
    """Whether the pseudo-source is the source itself, seen directly."""

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the interval.

        Args:
            writer: The destination.
        """
        writer.write(
            "EdgeInterval([",
            self.start,
            ", ",
            self.stop,
            "], d=",
            self.pseudo_source_distance,
            ", at (",
            self.pseudo_x,
            ", ",
            self.pseudo_y,
            "), source ",
            self.source_index,
            ")",
        )

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def distance(self, x: Float64) -> Float64:
        """Returns the distance at a point of the interval.

        Args:
            x: The point, as a distance from the edge's tail.

        Returns:
            The distance there.
        """
        if not isfinite(self.pseudo_source_distance):
            return inf[.float64]()
        var dx = x - self.pseudo_x
        if self.pseudo_y == 0.0:
            return self.pseudo_source_distance + abs(dx)
        return self.pseudo_source_distance + sqrt(
            dx * dx + self.pseudo_y * self.pseudo_y
        )


@fieldwise_init
struct ExactGeodesicStatistics(ImplicitlyCopyable, Movable, Writable):
    """Holds what the last propagation did."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var intervals: Int
    """The intervals on all edges."""
    var edges: Int
    """The edges."""
    var max_queue_size: Int
    """The most intervals waiting in the queue at once."""
    var iterations: Int
    """The intervals propagated."""
    var stopped_at: Float64
    """The distance at which the propagation stopped (`inf` if it ran to
    the end)."""

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the statistics.

        Args:
            writer: The destination.
        """
        writer.write(
            self.intervals,
            " intervals on ",
            self.edges,
            " edges, at most ",
            self.max_queue_size,
            " queued, ",
            self.iterations,
            " propagated",
        )


# ===----------------------------------------------------------------------=== #
# Intervals
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _Interval(ImplicitlyCopyable, Movable):
    """Holds an interval of an edge as the propagation stores it
    (geometry-central's `Interval` and `IntervalWithStop` in one).

    `stop` is used only by candidates (a stored interval stops where the
    next one starts); `next` is a pool index or `_NONE`.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var start: Float64
    """Where the interval starts, as a distance from the edge's tail."""
    var stop: Float64
    """Where a candidate stops."""
    var d: Float64
    """The distance at the pseudo-source (`GEODESIC_INF` if no source
    reaches the interval)."""
    var pseudo_x: Float64
    """The pseudo-source's x coordinate in the edge's frame."""
    var pseudo_y: Float64
    """Its y coordinate (at most 0)."""
    var min: Float64
    """The smallest distance over the interval."""
    var next: Int
    """The pool index of the edge's next interval, or `_NONE`."""
    var edge: Edge
    """The edge."""
    var halfedge: Halfedge
    """The halfedge of `edge` in the face the interval came through (the
    null halfedge for a source's interval or an empty one)."""
    var edge_length: Float64
    """The edge's length."""
    var source_index: Int
    """The source the distance comes from."""
    var direction: Int
    """Where the interval comes from: `_FROM_HALFEDGE`, `_FROM_SOURCE`,
    or `_UNDEFINED`."""

    # ===------------------------------------------------------------------=== #
    # Factory methods
    # ===------------------------------------------------------------------=== #

    @staticmethod
    def empty(edge: Edge, edge_length: Float64) -> Self:
        """Returns a stretch of an edge no source reaches
        (`Interval::initialize` without a source)."""
        return Self(
            0.0,
            edge_length,
            GEODESIC_INF,
            0.0,
            0.0,
            GEODESIC_INF,
            _NONE,
            edge,
            Halfedge(),
            edge_length,
            0,
            _UNDEFINED,
        )

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def signal(self, x: Float64) -> Float64:
        """Returns the distance at a point of the edge through the
        interval's pseudo-source."""
        if self.d == GEODESIC_INF:
            return GEODESIC_INF
        var dx = x - self.pseudo_x
        if self.pseudo_y == 0.0:
            return self.d + abs(dx)
        return self.d + sqrt(dx * dx + self.pseudo_y * self.pseudo_y)

    def compute_min_distance(mut self, stop: Float64):
        """Sets `min` to the smallest distance over the interval, which
        stops at `stop`."""
        if self.d == GEODESIC_INF:
            self.min = GEODESIC_INF
        elif self.start > self.pseudo_x:
            self.min = self.signal(self.start)
        elif stop < self.pseudo_x:
            self.min = self.signal(stop)
        else:
            self.min = self.d - self.pseudo_y

    def find_closest_point(
        self, end: Float64, rs: Float64, hs: Float64
    ) -> _Closest:
        """Returns the point of the interval (ending at `end`) through
        which the path from its pseudo-source to the point `(rs, hs)` above
        the edge is shortest, and that path's length."""
        if self.d == GEODESIC_INF:
            return _Closest(GEODESIC_INF, GEODESIC_INF)
        var hc = -self.pseudo_y
        var rc = self.pseudo_x
        var local_epsilon = SMALLEST_INTERVAL_RATIO * self.edge_length
        if abs(hs + hc) < local_epsilon:
            if rs <= self.start:
                return _Closest(
                    self.start, self.signal(self.start) + abs(rs - self.start)
                )
            if rs >= end:
                return _Closest(end, self.signal(end) + abs(end - rs))
            return _Closest(rs, self.signal(rs))
        var ri = (rs * hc + hs * rc) / (hs + hc)
        if ri < self.start:
            return _Closest(
                self.start,
                self.signal(self.start) + _hypot(self.start - rs, hs),
            )
        if ri > end:
            return _Closest(end, self.signal(end) + _hypot(end - rs, hs))
        return _Closest(ri, self.d + _hypot(rc - rs, hc + hs))


@fieldwise_init
struct _Closest(ImplicitlyCopyable, Movable):
    """Holds the point of an interval through which a path is shortest,
    and the path's length."""

    var offset: Float64
    """The point, as a distance from the edge's tail."""
    var distance: Float64
    """The path's length."""


@fieldwise_init
struct _Best(ImplicitlyCopyable, Movable):
    """Holds the interval through which a point is nearest a source."""

    var interval: Int
    """The interval's pool index (`_NONE` if the point sees a source
    directly)."""
    var distance: Float64
    """The distance."""
    var position: Float64
    """The position along the interval's edge."""
    var source: Int
    """The source's index."""


@fieldwise_init
struct _Intersection(ImplicitlyCopyable, Movable):
    """Holds how two intervals split an edge: `n` pieces, each from
    `start`, taken from the new interval where `new` is set, else the
    old."""

    var n: Int
    """The number of pieces."""
    var start: SIMD[.float64, 8]
    """Where each piece starts."""
    var new: SIMD[.bool, 8]
    """Whether each piece is taken from the new interval."""


@fieldwise_init
struct _Key(ImplicitlyCopyable, Movable):
    """Holds a queue entry: the interval's key when it was queued, its
    pool index, and the stamp it had (stale if the interval was taken off
    the queue since)."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var min: Float64
    """The interval's smallest distance, the first part of the key."""
    var start: Float64
    """Its start, the second part of the key."""
    var edge: Int
    """Its edge's index, the third part of the key."""
    var slot: Int
    """Its pool index."""
    var stamp: Int
    """Its stamp when it was queued."""


def _before(a: _Key, b: _Key) -> Bool:
    """Returns whether `a` comes before `b` in geometry-central's queue
    order (`Interval::operator()`)."""
    if a.min != b.min:
        return a.min < b.min
    if a.start != b.start:
        return a.start < b.start
    return a.edge < b.edge


@fieldwise_init
struct _StopVertex(ImplicitlyCopyable, Movable):
    """Holds the vertex nearest a stop point."""

    var vertex: Vertex
    """The vertex."""
    var distance: Float64
    """Its distance from the stop point."""


def _hypot(a: Float64, b: Float64) -> Float64:
    """Returns `sqrt(a * a + b * b)`."""
    return sqrt(a * a + b * b)


def _height(base: Float64, b: Float64, c: Float64) -> Float64:
    """Returns the height over the side `base` of the triangle with sides
    `base`, `b`, `c`: twice its area (Kahan's form of Heron's formula, accurate
    for needle-like triangles) over the base; 0 if the sides violate the
    triangle inequality."""
    var x = base
    var y = b
    var z = c
    # sort so that x >= y >= z
    if x < y:
        x, y = y, x
    if y < z:
        y, z = z, y
    if x < y:
        x, y = y, x
    var p = (x + (y + z)) * (z - (x - y)) * (z + (x - y)) * (x + (y - z))
    if p <= 0.0:
        return 0.0
    return 0.5 * sqrt(p) / base


def _to_inf(x: Float64) -> Float64:
    """Returns `x`, or `inf` if it is `GEODESIC_INF` (at least half of
    it)."""
    if x >= GEODESIC_INF / 2.0:
        return inf[.float64]()
    return x


# ===----------------------------------------------------------------------=== #
# The algorithm
# ===----------------------------------------------------------------------=== #


struct GeodesicAlgorithmExact(Movable):
    """Computes the exact geodesic distance from a set of sources (MMP),
    with shortest paths, the gradient, and the log map at any point.

    Build it from a geometry (`GeodesicAlgorithmExact(geom)`), then
    `propagate()` from sources; the queries read the last propagation.
    Every method takes the geometry it was built from.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _n_vertices: Int
    """The mesh's vertex count, to check the geometry given."""
    var _n_edges: Int
    """The mesh's edge count, to check the geometry given."""
    var _n_faces: Int
    """The mesh's face count, to check the geometry given."""
    var _lengths: EdgeData[Float64]
    """The edge lengths."""
    var _angles: CornerData[Float64]
    """The corner angles."""
    var _turn: VertexData[Bool]
    """Whether shortest paths may bend at a vertex: a saddle (negative
    Gaussian curvature) or a boundary vertex."""
    var _first: EdgeData[Int]
    """The first interval of each edge (`_NONE` before it is reached)."""
    var _pool: List[_Interval]
    """The intervals of all edges, each edge's linked by `next`."""
    var _free: List[Int]
    """The pool indices free for reuse."""
    var _queued: List[Bool]
    """Whether each pool interval is in the queue."""
    var _stamp: List[Int]
    """Each pool interval's stamp, bumped when it is queued or taken off
    the queue, so that its older heap entries are stale."""
    var _heap: List[_Key]
    """The queue: a binary heap of keys, stale entries left in until they
    reach the top."""
    var _n_queued: Int
    """The number of intervals in the queue (stale entries not
    counted)."""
    var _sources: List[SurfacePoint]
    """The sources of the last propagation."""
    var _max_distance: Float64
    """The distance at which the propagation stops."""
    var _stop_vertices: List[_StopVertex]
    """The vertices nearest the stop points."""
    var _stopped_at: Float64
    """The distance at which the last propagation stopped
    (`GEODESIC_INF` if it ran to the end)."""
    var _iterations: Int
    """The intervals the last propagation propagated."""
    var _max_queue_size: Int
    """The most intervals the last propagation queued at once."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self, mut geom: Some[IntrinsicGeometry]
    ) raises GeometryError:
        """Creates a solver for a geometry; call `propagate()` before any
        query.

        Args:
            geom: The geometry (a triangle mesh).

        Raises:
            GeometryError: If a face is not a triangle.
        """
        if not geom.mesh().is_triangular():
            raise GeometryError(
                .unsupported,
                "GeodesicAlgorithmExact: the mesh must be triangular",
            )
        geom.require[Quantity.EDGE_LENGTHS]()
        geom.require[Quantity.CORNER_ANGLES]()
        geom.require[Quantity.VERTEX_GAUSSIAN_CURVATURES]()
        ref mesh = geom.mesh()
        self._n_vertices = mesh.n_vertices()
        self._n_edges = mesh.n_edges()
        self._n_faces = mesh.n_faces()
        self._lengths = geom.edge_lengths().copy()
        self._angles = geom.corner_angles().copy()
        self._turn = VertexData[Bool](mesh, False)
        for v in mesh.vertices():
            self._turn[v] = geom.vertex_gaussian_curvatures()[
                v
            ] < 0.0 or mesh.is_boundary(v)
        self._first = EdgeData[Int](mesh, _NONE)
        self._pool = List[_Interval]()
        self._free = List[Int]()
        self._queued = List[Bool]()
        self._stamp = List[Int]()
        self._heap = List[_Key]()
        self._n_queued = 0
        self._sources = List[SurfacePoint]()
        self._max_distance = inf[.float64]()
        self._stop_vertices = List[_StopVertex]()
        self._stopped_at = GEODESIC_INF
        self._iterations = 0
        self._max_queue_size = 0
        geom.unrequire[Quantity.VERTEX_GAUSSIAN_CURVATURES]()
        geom.unrequire[Quantity.CORNER_ANGLES]()
        geom.unrequire[Quantity.EDGE_LENGTHS]()

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def propagate(
        mut self,
        geom: Some[IntrinsicGeometry],
        sources: List[SurfacePoint],
        max_propagation_distance: Float64 = inf[.float64](),
        stop_points: List[SurfacePoint] = List[SurfacePoint](),
    ) raises GeometryError:
        """Computes the distance from the sources, replacing the last
        propagation's.

        Args:
            geom: The geometry the solver was built from.
            sources: The sources (points anywhere on the surface).
            max_propagation_distance: Stop once every point this near
                the sources is covered (farther points are unreached).
            stop_points: Stop once these points are covered (or the
                distance above, whichever comes first).

        Raises:
            GeometryError: If the geometry is not the solver's, or a point is
                invalid.
        """
        self._check(geom)
        ref mesh = geom.mesh()
        for s in sources:
            s.validate()
            _check_point(mesh, s, "GeodesicAlgorithmExact.propagate")
        for s in stop_points:
            s.validate()
            _check_point(mesh, s, "GeodesicAlgorithmExact.propagate")
        self._set_stop_conditions(mesh, stop_points, max_propagation_distance)
        self._sources = sources.copy()
        self._initialize_propagation_data(mesh)
        self._iterations = 0
        self._max_queue_size = 0
        var satisfied_index = 0
        var candidates: List[_Interval] = [
            _Interval.empty(Edge(), 0.0),
            _Interval.empty(Edge(), 0.0),
        ]

        while not self._queue_empty():
            self._max_queue_size = max(self._max_queue_size, self._n_queued)
            self._iterations += 1
            if self._iterations % 10 == 0:
                if self._check_stop_conditions(mesh, satisfied_index):
                    break

            var min_interval = self._pop()
            var mi = self._pool[min_interval]
            var mi_stop = self._stop(min_interval)
            var edge = mi.edge
            var he = mesh.halfedge(edge)
            var first_interval = mi.start == 0.0
            var last_interval = mi.next == _NONE
            var turn_left = self._turn[mesh.tail_vertex(he)]
            var turn_right = self._turn[mesh.tip_vertex(he)]

            for neighboring_halfedge in mesh.adjacent_halfedges(edge):
                if not mesh.is_interior(neighboring_halfedge):
                    continue
                # to be safe, always propagate boundary edges
                if (
                    not mesh.is_boundary(edge)
                    and mi.halfedge == neighboring_halfedge
                ):
                    continue
                var same = mesh.orientation(neighboring_halfedge)
                var nh_next = mesh.next(neighboring_halfedge)
                var nh_next_next = mesh.next(nh_next)

                # if we come from 1, go to 2
                var next_halfedge = nh_next_next if same else nh_next
                var next_edge = mesh.edge(next_halfedge)
                var next_edge_length = self._lengths[next_edge]
                var corner_angle = self._angles[
                    mesh.corner(neighboring_halfedge if same else nh_next)
                ]
                var num_propagated = _compute_propagated_parameters(
                    mi.pseudo_x,
                    mi.pseudo_y,
                    mi.d,
                    mi.start,
                    mi_stop,
                    corner_angle,
                    next_edge_length,
                    first_interval,
                    last_interval,
                    turn_left,
                    turn_right,
                    candidates,
                )
                var propagate_to_right = True
                if num_propagated > 0:
                    if candidates[num_propagated - 1].stop != next_edge_length:
                        propagate_to_right = False
                    var invert = mesh.orientation(
                        next_halfedge
                    ) if next_halfedge == nh_next_next else not mesh.orientation(
                        next_halfedge
                    )
                    num_propagated = self._construct_propagated_intervals(
                        invert,
                        mesh,
                        next_halfedge,
                        candidates,
                        num_propagated,
                        mi.source_index,
                    )
                    self._update_list_and_queue(
                        next_edge, candidates, num_propagated
                    )

                if propagate_to_right:
                    var length = self._lengths[edge]
                    next_halfedge = nh_next if same else nh_next_next
                    next_edge = mesh.edge(next_halfedge)
                    next_edge_length = self._lengths[next_edge]
                    corner_angle = self._angles[
                        mesh.corner(nh_next if same else neighboring_halfedge)
                    ]
                    num_propagated = _compute_propagated_parameters(
                        length - mi.pseudo_x,
                        mi.pseudo_y,
                        mi.d,
                        length - mi_stop,
                        length - mi.start,
                        corner_angle,
                        next_edge_length,
                        last_interval,
                        first_interval,
                        turn_right,
                        turn_left,
                        candidates,
                    )
                    if num_propagated > 0:
                        var invert = mesh.orientation(
                            next_halfedge
                        ) if next_halfedge == nh_next_next else not mesh.orientation(
                            next_halfedge
                        )
                        num_propagated = self._construct_propagated_intervals(
                            invert,
                            mesh,
                            next_halfedge,
                            candidates,
                            num_propagated,
                            mi.source_index,
                        )
                        self._update_list_and_queue(
                            next_edge, candidates, num_propagated
                        )

        self._stopped_at = (
            GEODESIC_INF if self._queue_empty() else self._peek_min()
        )

    def propagate(
        mut self,
        geom: Some[IntrinsicGeometry],
        sources: List[Vertex],
        max_propagation_distance: Float64 = inf[.float64](),
        stop_points: List[Vertex] = List[Vertex](),
    ) raises GeometryError:
        """Computes the distance from source vertices.

        Args:
            geom: The geometry the solver was built from.
            sources: The source vertices.
            max_propagation_distance: As for surface points.
            stop_points: Vertices to stop once covered.

        Raises:
            GeometryError: If the geometry is not the solver's, or a point is
                not a vertex of its mesh (out of range or deleted).
        """
        var s = List[SurfacePoint](capacity=len(sources))
        for v in sources:
            s.append(SurfacePoint(v))
        var t = List[SurfacePoint](capacity=len(stop_points))
        for v in stop_points:
            t.append(SurfacePoint(v))
        self.propagate(geom, s, max_propagation_distance, t)

    def propagate(
        mut self,
        geom: Some[IntrinsicGeometry],
        source: SurfacePoint,
        max_propagation_distance: Float64 = inf[.float64](),
        stop_points: List[SurfacePoint] = List[SurfacePoint](),
    ) raises GeometryError:
        """Computes the distance from one source point.

        Args:
            geom: The geometry the solver was built from.
            source: The source.
            max_propagation_distance: As for a list of sources.
            stop_points: As for a list of sources.

        Raises:
            GeometryError: If the geometry is not the solver's, or a point is
                invalid.
        """
        self.propagate(geom, [source], max_propagation_distance, stop_points)

    def propagate(
        mut self,
        geom: Some[IntrinsicGeometry],
        source: Vertex,
        max_propagation_distance: Float64 = inf[.float64](),
        stop_points: List[Vertex] = List[Vertex](),
    ) raises GeometryError:
        """Computes the distance from one source vertex.

        Args:
            geom: The geometry the solver was built from.
            source: The source vertex.
            max_propagation_distance: As for a list of sources.
            stop_points: Vertices to stop once covered.

        Raises:
            GeometryError: If the geometry is not the solver's, or a point is
                not a vertex of its mesh (out of range or deleted).
        """
        self.propagate(geom, [source], max_propagation_distance, stop_points)

    def closest_source(
        self, geom: Some[IntrinsicGeometry], point: SurfacePoint
    ) raises GeometryError -> ClosestSource:
        """Returns the source nearest a point, and its distance.

        Args:
            geom: The geometry the solver was built from.
            point: The point.

        Returns:
            The source's index and the distance (-1 and `inf` if
            unreached).

        Raises:
            GeometryError: If the geometry is not the solver's, or `point` is
                not on its mesh (out of range or deleted).
        """
        self._check(geom)
        _check_point(
            geom.mesh(), point, "GeodesicAlgorithmExact.closest_source"
        )
        var best = self._best_first_interval(geom.mesh(), point)
        if best.distance >= GEODESIC_INF / 2.0:
            return ClosestSource(-1, inf[.float64]())
        return ClosestSource(best.source, best.distance)

    def closest_source(
        self, geom: Some[IntrinsicGeometry], v: Vertex
    ) raises GeometryError -> ClosestSource:
        """Returns the source nearest a vertex, and its distance.

        Args:
            geom: The geometry the solver was built from.
            v: The vertex.

        Returns:
            As for a point.

        Raises:
            GeometryError: If the geometry is not the solver's, or `v` is not a
                vertex of its mesh (out of range or deleted).
        """
        return self.closest_source(geom, SurfacePoint(v))

    def distance(
        self, geom: Some[IntrinsicGeometry], point: SurfacePoint
    ) raises GeometryError -> Float64:
        """Returns the geodesic distance from the nearest source to a
        point.

        Args:
            geom: The geometry the solver was built from.
            point: The point.

        Returns:
            The distance (`inf` if unreached).

        Raises:
            GeometryError: If the geometry is not the solver's, or `point` is
                not on its mesh (out of range or deleted).
        """
        return self.closest_source(geom, point).distance

    def distance(
        self, geom: Some[IntrinsicGeometry], v: Vertex
    ) raises GeometryError -> Float64:
        """Returns the geodesic distance from the nearest source to a
        vertex.

        Args:
            geom: The geometry the solver was built from.
            v: The vertex.

        Returns:
            The distance (`inf` if unreached).

        Raises:
            GeometryError: If the geometry is not the solver's, or `v` is not a
                vertex of its mesh (out of range or deleted).
        """
        return self.closest_source(geom, SurfacePoint(v)).distance

    def distance_function(
        self, geom: Some[IntrinsicGeometry]
    ) raises GeometryError -> VertexData[Float64]:
        """Returns the geodesic distance at every vertex.

        Args:
            geom: The geometry the solver was built from.

        Returns:
            The distance at each vertex (`inf` where unreached).

        Raises:
            GeometryError: If the geometry is not the solver's.
        """
        self._check(geom)
        ref mesh = geom.mesh()
        var out = VertexData[Float64](mesh, 0.0)
        for v in mesh.vertices():
            out[v] = _to_inf(
                self._best_first_interval(mesh, SurfacePoint(v)).distance
            )
        return out^

    def trace_back(
        self, geom: Some[IntrinsicGeometry], point: SurfacePoint
    ) raises GeometryError -> TraceBackResult:
        """Returns the shortest path from a point back to its nearest
        source.

        Args:
            geom: The geometry the solver was built from.
            point: The start.

        Returns:
            The path (from `point` to the source, each consecutive pair
            in one face) and its length; an empty path if unreached.

        Raises:
            GeometryError: If the geometry is not the solver's, or `point` is
                not on its mesh (out of range or deleted).
        """
        self._check(geom)
        ref mesh = geom.mesh()
        _check_point(mesh, point, "GeodesicAlgorithmExact.trace_back")
        var best = self._best_first_interval(mesh, point)
        if best.distance >= GEODESIC_INF / 2.0:
            return TraceBackResult(List[SurfacePoint](), inf[.float64]())
        var path: List[SurfacePoint] = [point]
        var source: Int
        var limit = 4 * self._n_edges + 16
        while True:
            var step = self._step(mesh, path[len(path) - 1])
            if step.interval == _NONE:
                source = step.source
                break
            source = self._pool[step.interval].source_index
            path.append(self._point_on(mesh, step.interval, step.position))
            if self._pool[step.interval].direction == _FROM_SOURCE:
                break
            if len(path) > limit:
                raise GeometryError(
                    .internal,
                    "GeodesicAlgorithmExact: lost the path to the source",
                )
        var s = self._sources[source]
        var back = path[len(path) - 1]
        if back != s:
            var d = self._surface_distance(mesh, back, s)
            var f = shared_face(mesh, back, s)
            var scale = 0.0
            for e in mesh.adjacent_edges(f):
                scale = max(scale, self._lengths[e])
            if len(path) > 1 and d <= SMALLEST_INTERVAL_RATIO * scale:
                # the trace already ended at the source, to rounding
                path[len(path) - 1] = s
            elif d > 0.0:
                path.append(s)
        return TraceBackResult(path^, best.distance)

    def trace_back(
        self, geom: Some[IntrinsicGeometry], v: Vertex
    ) raises GeometryError -> TraceBackResult:
        """Returns the shortest path from a vertex back to its nearest
        source.

        Args:
            geom: The geometry the solver was built from.
            v: The start.

        Returns:
            As for a point.

        Raises:
            GeometryError: If the geometry is not the solver's, or `v` is not a
                vertex of its mesh (out of range or deleted).
        """
        return self.trace_back(geom, SurfacePoint(v))

    def distance_gradient(
        self, mut geom: Some[IntrinsicGeometry], point: SurfacePoint
    ) raises GeometryError -> Vector2:
        """Returns the gradient of the distance at a point: the unit
        vector along the shortest path, pointing away from the source, in
        the point's tangent basis (its vertex's, edge's, or face's).

        Args:
            geom: The geometry the solver was built from.
            point: The point.

        Returns:
            The gradient (zero at a source; NaN if unreached).

        Raises:
            GeometryError: If the geometry is not the solver's, or `point` is
                not on its mesh (out of range or deleted).
        """
        self._check(geom)
        _check_point(
            geom.mesh(), point, "GeodesicAlgorithmExact.distance_gradient"
        )
        var best = self._best_first_interval(geom.mesh(), point)
        if best.distance >= GEODESIC_INF / 2.0:
            return Vector2.undefined()
        var step = self._step(geom.mesh(), point)
        var closest = self._sources[step.source]
        if step.interval != _NONE:
            closest = self._point_on(geom.mesh(), step.interval, step.position)
        var f = shared_face(geom.mesh(), point, closest)
        var disp = (
            point.in_face(geom.mesh(), f).face_coords
            - closest.in_face(geom.mesh(), f).face_coords
        )
        if disp == Vector3.zero():
            return Vector2.zero()
        _require_frames(geom)
        var g = _to_point_frame(
            geom, _face_vector(geom, f, disp), f, point
        ).normalize()
        _unrequire_frames(geom)
        return g

    def distance_gradient(
        self, mut geom: Some[IntrinsicGeometry], v: Vertex
    ) raises GeometryError -> Vector2:
        """Returns the gradient of the distance at a vertex, in its
        tangent basis.

        Args:
            geom: The geometry the solver was built from.
            v: The vertex.

        Returns:
            As for a point.

        Raises:
            GeometryError: If the geometry is not the solver's, or `v` is not a
                vertex of its mesh (out of range or deleted).
        """
        return self.distance_gradient(geom, SurfacePoint(v))

    def log(
        self, mut geom: Some[IntrinsicGeometry], point: SurfacePoint
    ) raises GeometryError -> Vector2:
        """Returns the logarithmic map at the nearest source: the vector in
        the source's tangent basis (its vertex's, edge's, or face's) along
        the shortest path to the point, as long as the path.

        Args:
            geom: The geometry the solver was built from.
            point: The point.

        Returns:
            The log map (zero at a source or if unreached).

        Raises:
            GeometryError: If the geometry is not the solver's, or `point` is
                not on its mesh (out of range or deleted).
        """
        var trace = self.trace_back(geom, point)
        var n = len(trace.path) - 1
        if n <= 0:
            return Vector2.zero()
        ref mesh = geom.mesh()
        var source = trace.path[n]
        var f = shared_face(mesh, source, trace.path[n - 1])
        var disp = (
            trace.path[n - 1].in_face(mesh, f).face_coords
            - source.in_face(mesh, f).face_coords
        )
        _require_frames(geom)
        var dir = _to_point_frame(geom, _face_vector(geom, f, disp), f, source)
        _unrequire_frames(geom)
        return dir.normalize() * trace.length

    def log(
        self, mut geom: Some[IntrinsicGeometry], v: Vertex
    ) raises GeometryError -> Vector2:
        """Returns the logarithmic map at the nearest source, of a
        vertex.

        Args:
            geom: The geometry the solver was built from.
            v: The vertex.

        Returns:
            As for a point.

        Raises:
            GeometryError: If the geometry is not the solver's, or `v` is not a
                vertex of its mesh (out of range or deleted).
        """
        return self.log(geom, SurfacePoint(v))

    def edge_intervals(self, e: Edge) -> List[EdgeInterval]:
        """Returns the intervals of an edge after the last propagation, in
        order along it.

        Args:
            e: The edge.

        Returns:
            Its intervals (none before it is reached).
        """
        var out = List[EdgeInterval]()
        var p = self._first[e]
        while p != _NONE:
            ref iv = self._pool[p]
            out.append(
                EdgeInterval(
                    iv.start,
                    self._stop(p),
                    _to_inf(iv.d),
                    iv.pseudo_x,
                    iv.pseudo_y,
                    _to_inf(iv.min),
                    iv.source_index,
                    iv.direction == _FROM_SOURCE,
                )
            )
            p = iv.next
        return out^

    def statistics(self) -> ExactGeodesicStatistics:
        """Returns what the last propagation did.

        Returns:
            Its interval count, queue size, iterations, and where it
            stopped.
        """
        var n = 0
        for i in range(self._n_edges):
            var p = self._first[Edge(i)]
            while p != _NONE:
                n += 1
                p = self._pool[p].next
        return ExactGeodesicStatistics(
            n,
            self._n_edges,
            self._max_queue_size,
            self._iterations,
            _to_inf(self._stopped_at),
        )

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _check(self, geom: Some[IntrinsicGeometry]) raises GeometryError:
        """Raises unless `geom` has the element counts of the geometry the
        solver was built from."""
        ref mesh = geom.mesh()
        if (
            mesh.n_vertices() != self._n_vertices
            or mesh.n_edges() != self._n_edges
            or mesh.n_faces() != self._n_faces
        ):
            raise GeometryError(
                .mismatch,
                (
                    "GeodesicAlgorithmExact: given another geometry than the"
                    " one it was built from"
                ),
            )

    def _set_stop_conditions(
        mut self,
        mesh: ManifoldSurfaceMesh,
        stop_points: List[SurfacePoint],
        max_distance: Float64,
    ) raises GeometryError:
        """Records the maximum distance and the vertex nearest each stop
        point."""
        self._max_distance = max_distance
        self._stop_vertices = List[_StopVertex]()
        for point in stop_points:
            var closest = Vertex()
            var min_distance = 1e100
            for v in _closest_vertices(mesh, point):
                var d = self._surface_distance(mesh, point, SurfacePoint(v))
                if d < min_distance:
                    min_distance = d
                    closest = v
            self._stop_vertices.append(_StopVertex(closest, min_distance))

    def _check_stop_conditions(
        mut self, mesh: ManifoldSurfaceMesh, mut index: Int
    ) -> Bool:
        """Returns whether the propagation can stop: the nearest queued
        interval is at least the maximum distance away, or beyond every
        stop point.

        geometry-central ignores the distance when there are no stop
        points, and requires both when there are.
        """
        var queue_distance = self._peek_min()
        if queue_distance >= self._max_distance:
            return True
        if len(self._stop_vertices) == 0:
            return False
        while index < len(self._stop_vertices):
            var v = self._stop_vertices[index].vertex
            var h = mesh.halfedge(v)
            var e = mesh.edge(h)
            var x = 0.0 if mesh.orientation(h) else self._lengths[e]
            var distance = self._signal(e, x)
            if queue_distance < distance + self._stop_vertices[index].distance:
                return False
            index += 1
        return True

    def _initialize_propagation_data(
        mut self, mesh: ManifoldSurfaceMesh
    ) raises GeometryError:
        """Clears the intervals and queues the sources' intervals on the
        edges they see."""
        self._pool = List[_Interval]()
        self._free = List[Int]()
        self._queued = List[Bool]()
        self._stamp = List[Int]()
        self._heap = List[_Key]()
        self._n_queued = 0
        for e in mesh.edges():
            self._first[e] = _NONE
        self._stopped_at = GEODESIC_INF
        var candidates: List[_Interval] = [_Interval.empty(Edge(), 0.0)]
        for i in range(len(self._sources)):
            var source = self._sources[i]
            for e in _edges_visible_from_source(mesh, source):
                var length = self._lengths[e]
                var c = _Interval.empty(e, length)
                c.d = 0.0
                c.source_index = i
                var he = mesh.halfedge(e)
                if (
                    source.type == SurfacePointType.VERTEX
                    and source.vertex == mesh.tail_vertex(he)
                ):
                    c.pseudo_x = 0.0
                    c.pseudo_y = 0.0
                elif (
                    source.type == SurfacePointType.VERTEX
                    and source.vertex == mesh.tip_vertex(he)
                ):
                    c.pseudo_x = length
                    c.pseudo_y = 0.0
                else:
                    var xy = self._local_coordinates(mesh, e, source)
                    c.pseudo_x = xy.x
                    c.pseudo_y = -xy.y
                c.stop = length
                c.compute_min_distance(c.stop)
                c.direction = _FROM_SOURCE
                candidates[0] = c
                self._update_list_and_queue(e, candidates, 1)

    def _construct_propagated_intervals(
        self,
        invert: Bool,
        mesh: ManifoldSurfaceMesh,
        halfedge: Halfedge,
        mut candidates: List[_Interval],
        num_candidates: Int,
        source_index: Int,
    ) -> Int:
        """Fills in the candidates' remaining fields (in the frame of the
        new edge, inverted if its halfedge runs the other way), after
        dropping a piece too small to keep. Returns how many are left."""
        var edge = mesh.edge(halfedge)
        var edge_length = self._lengths[edge]
        var local_epsilon = SMALLEST_INTERVAL_RATIO * edge_length
        var n = num_candidates

        # kill very small intervals in order to avoid precision problems
        if n == 2:
            var start = min(candidates[0].start, candidates[1].start)
            var stop = max(candidates[0].stop, candidates[1].stop)
            if candidates[0].stop - candidates[0].start < local_epsilon:
                candidates[0] = candidates[1]
                n = 1
                candidates[0].start = start
                candidates[0].stop = stop
            elif candidates[1].stop - candidates[1].start < local_epsilon:
                n = 1
                candidates[0].start = start
                candidates[0].stop = stop

        var first = 0
        var second = 0
        if n == 2 and candidates[0].start > candidates[1].start:
            first = 1
        if n == 2:
            second = 1 - first
        if candidates[first].start < local_epsilon:
            candidates[first].start = 0.0
        if edge_length - candidates[second].stop < local_epsilon:
            candidates[second].stop = edge_length

        for i in range(n):
            candidates[i].edge = edge
            candidates[i].halfedge = halfedge
            candidates[i].edge_length = edge_length
            candidates[i].direction = _FROM_HALFEDGE
            candidates[i].source_index = source_index
            candidates[i].min = 0.0
            if invert:
                candidates[i].pseudo_x = edge_length - candidates[i].pseudo_x
                var start = edge_length - candidates[i].stop
                candidates[i].stop = edge_length - candidates[i].start
                candidates[i].start = start
        return n

    def _update_list_and_queue(
        mut self, edge: Edge, candidates: List[_Interval], num_candidates: Int
    ):
        """Merges up to two candidate intervals into an edge's list,
        keeping the nearer of old and new over each stretch, and queues
        what changed."""
        var edge_length = self._lengths[edge]
        var local_epsilon = SMALLEST_INTERVAL_RATIO * edge_length

        if self._first[edge] == _NONE:
            var first: _Interval
            var second: _Interval
            if num_candidates == 1:
                first = candidates[0]
                first.compute_min_distance(first.stop)
                second = first
            else:
                if candidates[0].start <= candidates[1].start:
                    first = candidates[0]
                    second = candidates[1]
                else:
                    first = candidates[1]
                    second = candidates[0]
                first.compute_min_distance(first.stop)
                second.compute_min_distance(second.stop)
            var last = _NONE
            if first.start > 0.0:
                last = self._append(
                    edge, last, _Interval.empty(edge, edge_length)
                )
            last = self._append(edge, last, first)
            self._insert(last)
            if num_candidates == 2:
                last = self._append(edge, last, second)
                self._insert(last)
            if second.stop < edge_length:
                var gap = _Interval.empty(edge, edge_length)
                gap.start = second.stop
                _ = self._append(edge, last, gap)
            return

        for i in range(num_candidates):
            var q = candidates[i]
            var previous = _NONE
            var p = self._first[edge]
            while p != _NONE and self._stop(p) - local_epsilon < q.start:
                p = self._pool[p].next

            # go through all old intervals
            while p != _NONE and self._pool[p].start < q.stop - local_epsilon:
                var x = self._intersect_intervals(p, q)
                var n = x.n
                if n == 1:
                    if not x.new[0]:
                        # p is better everywhere: close previous, if any
                        if previous != _NONE:
                            self._pool[previous].next = p
                            var stop = self._pool[p].start
                            self._pool[previous].compute_min_distance(stop)
                            self._insert(previous)
                            previous = _NONE
                        p = self._pool[p].next
                    elif previous != _NONE:
                        # extend previous to cover p; remove p
                        self._pool[previous].next = self._pool[p].next
                        _ = self._erase(p)
                        self._free.append(p)
                        p = self._pool[previous].next
                    else:
                        # p becomes previous
                        previous = p
                        var nxt = self._pool[p].next
                        _ = self._erase(p)
                        self._pool[p] = q
                        self._pool[p].start = x.start[0]
                        self._pool[p].next = nxt
                        p = nxt
                    continue

                var swap = self._pool[p]
                var propagate_flag = self._erase(p)
                var i_new = SIMD[.int64, 8](-1)
                for j in range(1, n):
                    i_new[j] = Int64(self._alloc())

                if not x.new[0]:
                    # finish previous, if any
                    if previous != _NONE:
                        self._pool[previous].next = p
                        var stop = self._stop(previous)
                        self._pool[previous].compute_min_distance(stop)
                        self._insert(previous)
                        previous = _NONE
                    i_new[0] = Int64(p)
                    self._pool[p].next = Int(i_new[1])
                    self._pool[p].start = x.start[0]
                elif previous != _NONE:
                    # extend previous to cover the first piece; remove p
                    i_new[0] = Int64(previous)
                    self._pool[previous].next = Int(i_new[1])
                    self._free.append(p)
                    previous = _NONE
                else:
                    # p becomes the first piece
                    i_new[0] = Int64(p)
                    self._pool[p] = q
                    self._pool[p].next = Int(i_new[1])
                    self._pool[p].start = x.start[0]

                for j in range(1, n):
                    var cur = Int(i_new[j])
                    if x.new[j]:
                        self._pool[cur] = q
                    else:
                        self._pool[cur] = swap
                    if j == n - 1:
                        self._pool[cur].next = swap.next
                    else:
                        self._pool[cur].next = Int(i_new[j + 1])
                    self._pool[cur].start = x.start[j]

                # find the minima and queue the pieces
                for j in range(n):
                    if j == n - 1 and x.new[j]:
                        previous = Int(i_new[j])
                    else:
                        var cur = Int(i_new[j])
                        var stop = self._stop(cur)
                        self._pool[cur].compute_min_distance(stop)
                        if x.new[j] or propagate_flag:
                            self._insert(cur)

                p = swap.next

            if previous != _NONE:
                # close previous and queue it
                var stop = self._stop(previous)
                self._pool[previous].compute_min_distance(stop)
                self._insert(previous)

    def _intersect_intervals(self, zero: Int, one: _Interval) -> _Intersection:
        """Returns the overlap of a stored interval and a candidate split
        into at most five pieces, each taken from the nearer of the
        two."""
        var z = self._pool[zero]
        var z_stop = self._stop(zero)
        var local_epsilon = SMALLEST_INTERVAL_RATIO * one.edge_length
        var start = SIMD[.float64, 8](0.0)
        var new = SIMD[.bool, 8](fill=False)

        var n = 0
        if z.min > GEODESIC_INF / 10.0:
            start[0] = z.start
            if z.start < one.start - local_epsilon:
                new[0] = False
                start[1] = one.start
                new[1] = True
                n = 2
            else:
                new[0] = True
                n = 1
            if z_stop > one.stop + local_epsilon:
                new[n] = False
                start[n] = one.stop
                n += 1
            return _Intersection(n, start, new)

        var local_small_epsilon = 1e-8 * one.edge_length
        var dd = z.d - one.d
        var x0 = z.pseudo_x
        var x1 = one.pseudo_x
        var r0 = x0 * x0 + z.pseudo_y * z.pseudo_y
        var r1 = x1 * x1 + one.pseudo_y * one.pseudo_y

        # the points where the two distances are equal
        var inter = SIMD[.float64, 2](0.0)
        var n_inter = 0
        if abs(dd) < local_epsilon:
            # equal distances at the pseudo-sources: the equation is linear
            var denom = x1 - x0
            if abs(denom) > local_small_epsilon:
                inter[0] = (r1 - r0) / (2.0 * denom)
                n_inter = 1
        else:
            var d2 = dd * dd
            var q = 0.5 * (r1 - r0 - d2)
            var xx = x0 - x1
            var a = xx * xx - d2
            var b = q * xx + d2 * x0
            var c = q * q - d2 * r0
            if abs(a) < local_small_epsilon:
                if abs(b) > local_small_epsilon:
                    inter[0] = -c / b
                    n_inter = 1
            else:
                var det = b * b - a * c
                if det > local_small_epsilon * local_small_epsilon:
                    det = sqrt(det)
                    if a > 0.0:
                        inter[0] = (-b - det) / a
                        inter[1] = (-b + det) / a
                    else:
                        inter[0] = (-b + det) / a
                        inter[1] = (-b - det) / a
                    if inter[1] - inter[0] > local_small_epsilon:
                        n_inter = 2
                    else:
                        n_inter = 1
                elif det >= 0.0:
                    inter[0] = -b / a
                    n_inter = 1

        # the overlap, split at the crossings inside it
        var left = max(z.start, one.start)
        var right = min(z_stop, one.stop)
        var good_start = SIMD[.float64, 4](0.0)
        good_start[0] = left
        var n_good = 1
        for i in range(n_inter):
            var x = inter[i]
            if x > left + local_epsilon and x < right - local_epsilon:
                good_start[n_good] = x
                n_good += 1
        good_start[n_good] = right
        n_good += 1

        var mid_new = SIMD[.bool, 4](fill=False)
        for i in range(n_good - 1):
            var mid = (good_start[i] + good_start[i + 1]) * 0.5
            mid_new[i] = not (z.signal(mid) <= one.signal(mid))

        if z.start < left - local_epsilon:
            # an extra piece of the old interval
            if not mid_new[0]:
                good_start[0] = z.start
            else:
                new[n] = False
                start[n] = z.start
                n += 1
        for i in range(n_good - 1):
            var current = mid_new[i]
            if n == 0 or new[n - 1] != current:
                new[n] = current
                start[n] = good_start[i]
                n += 1
        if z_stop > one.stop + local_epsilon:
            if n == 0 or new[n - 1]:
                new[n] = False
                start[n] = one.stop
                n += 1
        # so that the epsilons do not damage anything
        start[0] = z.start
        return _Intersection(n, start, new)

    def _alloc(mut self) -> Int:
        """Returns a free pool index, growing the pool if none is free."""
        if len(self._free) > 0:
            return self._free.pop()
        self._pool.append(_Interval.empty(Edge(), 0.0))
        self._queued.append(False)
        self._stamp.append(0)
        return len(self._pool) - 1

    def _append(mut self, edge: Edge, last: Int, interval: _Interval) -> Int:
        """Stores an interval after `last` in an edge's list (as its
        first if `last` is `_NONE`) and returns its index."""
        var p = self._alloc()
        self._pool[p] = interval
        self._pool[p].next = _NONE
        if last == _NONE:
            self._first[edge] = p
        else:
            self._pool[last].next = p
        return p

    def _stop(self, p: Int) -> Float64:
        """Returns where a stored interval stops: where the next one
        starts, or at the edge's end."""
        var nxt = self._pool[p].next
        if nxt != _NONE:
            return self._pool[nxt].start
        return self._pool[p].edge_length

    def _insert(mut self, p: Int):
        """Queues an interval (again, if it is queued: its older entry goes
        stale)."""
        if self._queued[p]:
            self._n_queued -= 1
        self._stamp[p] += 1
        self._queued[p] = True
        self._n_queued += 1
        ref iv = self._pool[p]
        self._heap.append(
            _Key(iv.min, iv.start, iv.edge.index(), p, self._stamp[p])
        )
        # sift up
        var i = len(self._heap) - 1
        while i > 0:
            var parent = (i - 1) // 2
            if not _before(self._heap[i], self._heap[parent]):
                break
            self._heap.swap_elements(i, parent)
            i = parent

    def _erase(mut self, p: Int) -> Bool:
        """Takes an interval off the queue; returns whether it was on
        it."""
        if self._pool[p].min < GEODESIC_INF / 10.0 and self._queued[p]:
            self._queued[p] = False
            self._stamp[p] += 1
            self._n_queued -= 1
            return True
        return False

    def _pop_heap(mut self):
        """Removes the heap's top entry."""
        var last = self._heap.pop()
        if len(self._heap) == 0:
            return
        self._heap[0] = last
        var i = 0
        var n = len(self._heap)
        while True:
            var l = 2 * i + 1
            if l >= n:
                break
            var c = l
            if l + 1 < n and _before(self._heap[l + 1], self._heap[l]):
                c = l + 1
            if not _before(self._heap[c], self._heap[i]):
                break
            self._heap.swap_elements(i, c)
            i = c

    def _clean_top(mut self):
        """Drops stale entries from the top of the heap."""
        while len(self._heap) > 0:
            ref top = self._heap[0]
            if self._queued[top.slot] and self._stamp[top.slot] == top.stamp:
                return
            self._pop_heap()

    def _queue_empty(mut self) -> Bool:
        """Returns whether no interval is queued."""
        self._clean_top()
        return len(self._heap) == 0

    def _peek_min(mut self) -> Float64:
        """Returns the smallest distance in the queue."""
        self._clean_top()
        return self._heap[0].min

    def _pop(mut self) -> Int:
        """Takes the nearest interval off the queue and returns its pool
        index."""
        self._clean_top()
        var p = self._heap[0].slot
        self._pop_heap()
        self._queued[p] = False
        self._n_queued -= 1
        return p

    def _covering_interval(self, e: Edge, offset: Float64) -> Int:
        """Returns the interval of an edge that covers a position (the
        first that stops at or after it), or `_NONE`."""
        var p = self._first[e]
        while p != _NONE and self._stop(p) < offset:
            p = self._pool[p].next
        return p

    def _signal(self, e: Edge, x: Float64) -> Float64:
        """Returns the distance at a position along an edge
        (`GEODESIC_INF` if no interval covers it)."""
        var p = self._covering_interval(e, x)
        return self._pool[p].signal(x) if p != _NONE else GEODESIC_INF

    def _edge_frame(self, mesh: ManifoldSurfaceMesh, hf: Halfedge) -> Vector2:
        """Returns where the third vertex of `hf`'s face lies in the frame
        with `hf`'s tail at the origin and its tip at `(length, 0)`."""
        var l = self._lengths[mesh.edge(hf)]
        var b = self._lengths[mesh.edge(mesh.next(hf))]
        var c = self._lengths[mesh.edge(mesh.next(mesh.next(hf)))]
        var w = (l * l + c * c - b * b) / (2.0 * l)
        return Vector2(w, _height(l, b, c))

    def _local_coordinates(
        self, mesh: ManifoldSurfaceMesh, e: Edge, point: SurfacePoint
    ) raises GeometryError -> Vector2:
        """Returns a point's coordinates in an edge's frame (its first
        halfedge's tail at the origin, its tip at `(length, 0)`), above the
        axis; the point must share a face with the edge."""
        var f = shared_face(mesh, point, SurfacePoint(e, 0.5))
        if f == Face():
            raise GeometryError(
                .index,
                (
                    t"GeodesicAlgorithmExact: point {point} is not next to"
                    t" edge {e}"
                ),
            )
        var bary = point.in_face(mesh, f).face_coords
        var he = mesh.halfedge(e)
        var hf = he if mesh.face(he) == f else mesh.twin(he)
        var tail = mesh.tail_vertex(he)
        var tip = mesh.tip_vertex(he)
        var b_tip = 0.0
        var b_opp = 0.0
        var h = mesh.halfedge(f)
        for i in range(3):
            var v = mesh.vertex(h)
            if v == tip:
                b_tip = bary[i]
            elif v != tail:
                b_opp = bary[i]
            h = mesh.next(h)
        var opp = self._edge_frame(mesh, hf)
        var length = self._lengths[e]
        if hf != he:
            # the frame of the twin, flipped
            opp.x = length - opp.x
        return Vector2(b_tip * length + b_opp * opp.x, b_opp * opp.y)

    def _surface_distance(
        self, mesh: ManifoldSurfaceMesh, a: SurfacePoint, b: SurfacePoint
    ) raises GeometryError -> Float64:
        """Returns the straight distance between two points of one
        face."""
        var f = shared_face(mesh, a, b)
        if f == Face():
            raise GeometryError(
                .index,
                t"GeodesicAlgorithmExact: points {a} and {b} share no face",
            )
        var disp = (
            a.in_face(mesh, f).face_coords - b.in_face(mesh, f).face_coords
        )
        var hf = mesh.halfedge(f)
        var c2 = self._edge_frame(mesh, hf)
        var c1 = Vector2(self._lengths[mesh.edge(hf)], 0.0)
        return (c1 * disp.y + c2 * disp.z).norm()

    def _find_closest_point(
        self, mesh: ManifoldSurfaceMesh, e: Edge, point: SurfacePoint
    ) raises GeometryError -> _Best:
        """Returns the interval of an edge through which a point (sharing
        a face with it) is nearest a source
        (`IntervalList::find_closest_point`)."""
        var xy = self._local_coordinates(mesh, e, point)
        var best = _Best(_NONE, GEODESIC_INF, 0.0, -1)
        var p = self._first[e]
        while p != _NONE:
            if self._pool[p].min < GEODESIC_INF:
                var c = self._pool[p].find_closest_point(
                    self._stop(p), xy.x, xy.y
                )
                if c.distance < best.distance:
                    best = _Best(
                        p, c.distance, c.offset, self._pool[p].source_index
                    )
            p = self._pool[p].next
        return best

    def _best_point_on_edges(
        self, mesh: ManifoldSurfaceMesh, point: SurfacePoint
    ) raises GeometryError -> _Best:
        """Returns the nearest-source interval among the edges a shortest
        path to `point` can last cross (`possible_traceback_edges` and
        `best_point_on_the_edge_set`)."""
        var best = _Best(_NONE, GEODESIC_INF, 0.0, -1)
        for e in _traceback_edges(mesh, point):
            var c = self._find_closest_point(mesh, e, point)
            if c.distance < best.distance:
                best = c
        return best

    def _best_first_interval(
        self, mesh: ManifoldSurfaceMesh, point: SurfacePoint
    ) raises GeometryError -> _Best:
        """Returns the interval that gives a point its distance."""
        var best = _Best(_NONE, GEODESIC_INF, 0.0, -1)
        match point.type:
            case .VERTEX:
                for he in mesh.outgoing_halfedges(point.vertex):
                    var e = mesh.edge(he)
                    var position = 0.0 if mesh.orientation(
                        he
                    ) else self._lengths[e]
                    var p = self._covering_interval(e, position)
                    if p != _NONE:
                        var distance = self._pool[p].signal(position)
                        if distance < best.distance:
                            best = _Best(
                                p,
                                distance,
                                position,
                                self._pool[p].source_index,
                            )
            case .EDGE:
                var e = point.edge
                var position = point.t_edge * self._lengths[e]
                var p = self._covering_interval(e, position)
                if p != _NONE:
                    best = _Best(
                        p,
                        self._pool[p].signal(position),
                        position,
                        self._pool[p].source_index,
                    )
            case _:
                for e in mesh.adjacent_edges(point.face):
                    var c = self._find_closest_point(mesh, e, point)
                    if c.interval != _NONE and c.distance < best.distance:
                        best = c
                # sources inside this face
                for i in range(len(self._sources)):
                    ref s = self._sources[i]
                    if s.type == SurfacePointType.FACE and s.face == point.face:
                        var distance = self._surface_distance(mesh, point, s)
                        if distance < best.distance:
                            best = _Best(_NONE, distance, 0.0, i)
        if best.distance > self._stopped_at:
            # beyond where the propagation stopped: unreliable
            return _Best(_NONE, GEODESIC_INF, 0.0, -1)
        return best

    def _point_on(
        self, mesh: ManifoldSurfaceMesh, interval: Int, position: Float64
    ) -> SurfacePoint:
        """Returns the point at a position along an interval's edge,
        snapped to the edge's ends within `SMALLEST_INTERVAL_RATIO` of its
        length."""
        var e = self._pool[interval].edge
        var he = mesh.halfedge(e)
        var length = self._lengths[e]
        var local_epsilon = SMALLEST_INTERVAL_RATIO * length
        if position < local_epsilon:
            return SurfacePoint(mesh.tail_vertex(he))
        if position > length - local_epsilon:
            return SurfacePoint(mesh.tip_vertex(he))
        return SurfacePoint(e, position / length)

    def _step(
        self, mesh: ManifoldSurfaceMesh, point: SurfacePoint
    ) raises GeometryError -> _Best:
        """Returns the last stretch of the shortest path to a point: the
        interval (and the position along its edge) through which it last
        crosses an edge, or `_NONE` and the source if it comes straight
        from a source sharing a face with the point."""
        var via = self._best_point_on_edges(mesh, point)
        var direct = _Best(_NONE, GEODESIC_INF, 0.0, -1)
        for i in range(len(self._sources)):
            ref s = self._sources[i]
            if shared_face(mesh, point, s) != Face():
                var d = self._surface_distance(mesh, point, s)
                if d < direct.distance:
                    direct = _Best(_NONE, d, 0.0, i)
        # straight to the source unless a path through an edge is shorter
        # by more than rounding (a window seeing the source through a face
        # gives the same distance)
        if direct.source >= 0 and direct.distance <= via.distance * (
            1.0 + 1e-12
        ):
            return direct
        if via.interval == _NONE:
            raise GeometryError(
                .internal, "GeodesicAlgorithmExact: lost the path to the source"
            )
        return via


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


def _compute_positive_intersection(
    start: Float64,
    pseudo_x: Float64,
    pseudo_y: Float64,
    sin_alpha: Float64,
    cos_alpha: Float64,
) -> Float64:
    """Returns where the line from the pseudo-source through `start` meets
    the next edge, rotated by the corner angle `alpha`: a distance along
    the next edge, 0 if it passes through the corner, or -1 if it misses
    the edge."""
    var denominator = sin_alpha * (pseudo_x - start) - cos_alpha * pseudo_y
    if denominator < 0.0:
        return -1.0
    var numerator = -pseudo_y * start
    if numerator < 1e-30:
        return 0.0
    if denominator < 1e-30:
        return -1.0
    return numerator / denominator


def _compute_propagated_parameters(
    pseudo_x: Float64,
    pseudo_y: Float64,
    d: Float64,
    begin: Float64,
    end: Float64,
    alpha: Float64,
    length: Float64,
    first_interval: Bool,
    last_interval: Bool,
    turn_left: Bool,
    turn_right: Bool,
    mut candidates: List[_Interval],
) -> Int:
    """Computes the windows an interval casts on the next edge of a face
    (whose corner with the interval's edge has angle `alpha`), in that
    edge's frame: none, one, or two (the second from the interval's end
    vertex, if paths may bend there). Returns how many."""
    # the pseudo-source is on the edge
    if abs(pseudo_y) <= 1e-30:
        if first_interval and pseudo_x <= 0.0:
            candidates[0].start = 0.0
            candidates[0].stop = length
            candidates[0].d = d - pseudo_x
            candidates[0].pseudo_x = 0.0
            candidates[0].pseudo_y = 0.0
            return 1
        elif last_interval and pseudo_x >= end:
            candidates[0].start = 0.0
            candidates[0].stop = length
            candidates[0].d = d + pseudo_x - end
            candidates[0].pseudo_x = end * cos(alpha)
            candidates[0].pseudo_y = -end * sin(alpha)
            return 1
        elif pseudo_x >= begin and pseudo_x <= end:
            candidates[0].start = 0.0
            candidates[0].stop = length
            candidates[0].d = d
            candidates[0].pseudo_x = pseudo_x * cos(alpha)
            candidates[0].pseudo_y = -pseudo_x * sin(alpha)
            return 1
        return 0

    var sin_alpha = sin(alpha)
    var cos_alpha = cos(alpha)

    # for the first interval, this is zero only if the new edge is visible
    # from the source; if it can be covered only by turning around the
    # vertex, it is negative
    var l1 = _compute_positive_intersection(
        begin, pseudo_x, pseudo_y, sin_alpha, cos_alpha
    )
    if l1 < 0.0 or l1 >= length:
        if first_interval and turn_left:
            candidates[0].start = 0.0
            candidates[0].stop = length
            candidates[0].d = d + sqrt(
                pseudo_x * pseudo_x + pseudo_y * pseudo_y
            )
            candidates[0].pseudo_y = 0.0
            candidates[0].pseudo_x = 0.0
            return 1
        return 0

    var l2 = _compute_positive_intersection(
        end, pseudo_x, pseudo_y, sin_alpha, cos_alpha
    )
    if l2 < 0.0 or l2 >= length:
        candidates[0].start = l1
        candidates[0].stop = length
        candidates[0].d = d
        candidates[0].pseudo_x = cos_alpha * pseudo_x + sin_alpha * pseudo_y
        candidates[0].pseudo_y = -sin_alpha * pseudo_x + cos_alpha * pseudo_y
        return 1

    candidates[0].start = l1
    candidates[0].stop = l2
    candidates[0].d = d
    candidates[0].pseudo_x = cos_alpha * pseudo_x + sin_alpha * pseudo_y
    candidates[0].pseudo_y = -sin_alpha * pseudo_x + cos_alpha * pseudo_y
    if not (last_interval and turn_right):
        return 1
    candidates[1].start = l2
    candidates[1].stop = length
    var dx = pseudo_x - end
    candidates[1].d = d + sqrt(dx * dx + pseudo_y * pseudo_y)
    candidates[1].pseudo_x = end * cos_alpha
    candidates[1].pseudo_y = -end * sin_alpha
    return 2


def _edges_visible_from_source(
    mesh: ManifoldSurfaceMesh, source: SurfacePoint
) -> List[Edge]:
    """Returns the edges a source sees directly: a vertex's edges, an edge
    point's edge, a face point's face's edges."""
    var out = List[Edge]()
    match source.type:
        case .VERTEX:
            for e in mesh.adjacent_edges(source.vertex):
                out.append(e)
        case .EDGE:
            out.append(source.edge)
        case _:
            for e in mesh.adjacent_edges(source.face):
                out.append(e)
    return out^


def _traceback_edges(
    mesh: ManifoldSurfaceMesh, point: SurfacePoint
) -> List[Edge]:
    """Returns the edges a shortest path to a point can last cross: those
    opposite a vertex, the other edges of an edge's faces, a face's
    edges."""
    var out = List[Edge]()
    match point.type:
        case .VERTEX:
            for he in mesh.outgoing_halfedges(point.vertex):
                if not mesh.is_interior(he):
                    continue
                out.append(mesh.edge(mesh.next(he)))
        case .EDGE:
            for he in mesh.adjacent_halfedges(point.edge):
                if mesh.is_interior(he):
                    out.append(mesh.edge(mesh.next(he)))
                    out.append(mesh.edge(mesh.next(mesh.next(he))))
        case _:
            for e in mesh.adjacent_edges(point.face):
                out.append(e)
    return out^


def _closest_vertices(
    mesh: ManifoldSurfaceMesh, point: SurfacePoint
) -> List[Vertex]:
    """Returns the vertices nearest a point: the vertex itself, an edge
    point's ends and opposite vertices, or a face point's face's
    vertices."""
    var out = List[Vertex]()
    match point.type:
        case .VERTEX:
            out.append(point.vertex)
        case .EDGE:
            var he = mesh.halfedge(point.edge)
            out.append(mesh.tail_vertex(he))
            out.append(mesh.tip_vertex(he))
            if mesh.is_interior(he):
                out.append(mesh.tip_vertex(mesh.next(he)))
            var tw = mesh.twin(he)
            if mesh.is_interior(tw):
                out.append(mesh.tip_vertex(mesh.next(tw)))
        case _:
            for v in mesh.adjacent_vertices(point.face):
                out.append(v)
    return out^


def _face_vector(
    geom: Some[IntrinsicGeometry], f: Face, disp: Vector3
) -> Vector2:
    """Returns a barycentric displacement in face `f` as a vector in the
    face's tangent basis (`HALFEDGE_VECTORS_IN_FACE` must be required)."""
    ref mesh = geom.mesh()
    ref hv = geom.halfedge_vectors_in_face()
    var h = mesh.halfedge(f)
    return barycentric_displacement_to_cartesian(
        Vector2.zero(), hv[h], -hv[mesh.next(mesh.next(h))], disp
    )


def _to_point_frame(
    geom: Some[IntrinsicGeometry], v: Vector2, f: Face, p: SurfacePoint
) raises GeometryError -> Vector2:
    """Returns a vector in face `f`'s tangent basis in the basis of a
    point of the face: its vertex's, its edge's (along the edge's first
    halfedge), or the face's (`transform_to_coordinate_system`;
    `HALFEDGE_VECTORS_IN_FACE` and `HALFEDGE_VECTORS_IN_VERTEX` must be
    required)."""
    ref mesh = geom.mesh()
    if p.type == SurfacePointType.VERTEX:
        for h in mesh.adjacent_halfedges(f):
            if mesh.vertex(h) == p.vertex:
                return (
                    v
                    / geom.halfedge_vectors_in_face()[h]
                    * geom.halfedge_vectors_in_vertex()[h]
                )
        raise GeometryError(
            .index, "GeodesicAlgorithmExact: vertex not in face"
        )
    if p.type == SurfacePointType.EDGE:
        for h in mesh.adjacent_halfedges(p.edge):
            if mesh.is_interior(h) and mesh.face(h) == f:
                var r = v / geom.halfedge_vectors_in_face()[h]
                if not mesh.orientation(h):
                    r = -r
                return r
        raise GeometryError(.index, "GeodesicAlgorithmExact: edge not in face")
    return v


def _require_frames(mut geom: Some[IntrinsicGeometry]) raises GeometryError:
    """Requires the halfedge vectors in faces and in vertices."""
    geom.require[Quantity.HALFEDGE_VECTORS_IN_FACE]()
    geom.require[Quantity.HALFEDGE_VECTORS_IN_VERTEX]()


def _unrequire_frames(mut geom: Some[IntrinsicGeometry]) raises GeometryError:
    """Unrequires the halfedge vectors in vertices and in faces."""
    geom.unrequire[Quantity.HALFEDGE_VECTORS_IN_VERTEX]()
    geom.unrequire[Quantity.HALFEDGE_VECTORS_IN_FACE]()


def exact_geodesic_distance(
    mut geom: Some[IntrinsicGeometry], v: Vertex
) raises GeometryError -> VertexData[Float64]:
    """Returns the exact geodesic distance from a vertex to every
    vertex.

    Args:
        geom: The geometry (a triangle mesh).
        v: The source.

    Returns:
        The distance at each vertex (`inf` where unreached).

    Raises:
        GeometryError: If a face is not a triangle, or `v` is not a vertex of
            the mesh (out of range or deleted).
    """
    var mmp = GeodesicAlgorithmExact(geom)
    mmp.propagate(geom, v)
    return mmp.distance_function(geom)
