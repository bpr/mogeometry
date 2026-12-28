# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# flip_geodesics.h and src/surface/flip_geodesics.cpp (commit 019669d, MIT
# License, Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Straightens paths along edges into geodesics by flipping edges
(FlipOut).

A path along the edges of a triangle mesh is shortened by flipping the
edges inside its sharpest bend until the path can take a straighter route
along the new edges, on an intrinsic triangulation of the mesh (Sharp and
Crane, "You Can Find Geodesic Paths in Triangle Meshes by Just Flipping
Edges", SIGGRAPH Asia 2020). Repeating at the sharpest bend left
(`iterative_shorten()`) ends with a geodesic: at every vertex the path
makes an angle of at least `pi` on both sides. Paths ending at the same
or different vertices, closed loops, and networks of paths meeting at
vertices are all straightened, each staying in its class (the paths never
cross each other or move across their endpoints).

`FlipEdgeNetwork` holds the paths on a `SignpostIntrinsicTriangulation`
(`tri`) of the input mesh. A path is a list of intrinsic halfedges
(`FlipEdgePath`, each segment with an id); paths along the same edge are
stacked on it (`paths_at_edge`). Build a network from a shortest path
along edges between two vertices (`construct_from_dijkstra_path()`),
through several vertices (`construct_from_piecewise_dijkstra_path()`), or
from a set of edges (`construct_from_edge_set()`). After straightening,
`make_delaunay()` and `delaunay_refine()` improve the triangulation away
from the paths, `bezier_subdivide()` turns a path into a Bezier curve of
geodesic segments (de Casteljau), and `get_path_polyline()` traces the
paths across the input mesh.

*Differences from geometry-central:*

- A bend's queue entry is stale unless the angle on its own side is
  unchanged. geometry-central compares every entry with the smaller
  side's angle, so the larger side's entry is always dropped, and a bend
  whose smaller side is blocked by another path is never straightened on
  its clear side: on a hexagonal bipyramid, a bend of 86 degrees stayed
  (length 4.0968; 4.0899 around the clear side).
- A closed path's bend at its first vertex is queued (geometry-central
  queues each segment's bend before the path is closed, so the first
  segment's waits until a neighbor changes).
- `make_delaunay()` and `delaunay_refine()` unmark the path edges they fix
  when done. geometry-central leaves them marked, so shortening a path
  afterward cannot flip the edges the path then left: on spot, a path
  shortened after `makeDelaunay()` stopped at length 0.963 with a bend of
  164 degrees (0.955, straight, without).
- `min_angle_isotopy()` skips a bend for its own vertex being marked
  (geometry-central tests the next vertex), and counts a bend's larger
  side when only its smaller side is blocked.
- A closed piecewise path whose pieces cancel out gives no network
  (geometry-central builds a path of no halfedges, and crashes); an empty
  path raises.
- A closed path's halfedges are listed from its segment of smallest id
  (geometry-central starts where its `std::unordered_map` iteration
  happens to); the queue breaks ties by path index rather than by address.
- The network owns its triangulation (as geometry-central's does) and the
  input is copied into it; a refinement's splits reach the paths through
  a `SplitObserver` instead of a callback.
- The OBJ and PLY writers are not ported; `path_to_3d()` takes the
  positions (geometry-central's `posGeom` member); `halfedgeInPath` and
  `validateHalfedgesOnly` are not ported.

The triangulation's own differences (`signpost_intrinsic_triangulation`)
carry over.

Examples:

```mojo
var found = FlipEdgeNetwork.construct_from_dijkstra_path(geom, a, b)
var net = found.take()  # None if a and b are not connected
net.iterative_shorten()
var lines = net.get_path_polyline()  # one list of SurfacePoints per path
print(net.length(), net.min_angle())  # a geodesic: min angle >= pi - eps
```
"""

from std.math import inf, nan

from mogeometry.errors import GeometryError
from mogeometry.surface.halfedge_element_types import (
    Edge,
    EdgeData,
    Halfedge,
    HalfedgeData,
    Vertex,
    VertexData,
)
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.intrinsic_triangulation import (
    AngleCircumradiusPredicate,
    IntrinsicTriangulation,
    SplitObserver,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.mesh_graph_algorithms import shortest_edge_path
from mogeometry.surface.signpost_intrinsic_triangulation import (
    SignpostIntrinsicTriangulation,
)
from mogeometry.surface.surface_point import SurfacePoint, on_same_element
from mogeometry.utilities.element import _check_element
from mogeometry.utilities.utilities import PI
from mogeometry.utilities.vector3 import Vector3

comptime _NONE = -1
"""A missing segment id."""


struct SegmentAngleType(Equatable, ImplicitlyCopyable, Writable):
    """Selects which way the smaller angle of a path's bend points."""

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime SHORTEST = SegmentAngleType(0)
    """Straight: both angles at least `pi`."""
    comptime LEFT_TURN = SegmentAngleType(1)
    """The smaller angle is on the left."""
    comptime RIGHT_TURN = SegmentAngleType(2)
    """The smaller angle is on the right."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _code: UInt8
    """The member's code."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, code: UInt8):
        """Makes a type from its code; use the named members instead.

        Args:
            code: 0, 1, or 2.
        """
        self._code = code

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __eq__(self, other: Self) -> Bool:
        """Returns whether two types are the same.

        Args:
            other: The other type.

        Returns:
            True if they are.
        """
        return self._code == other._code

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the type's name.

        Args:
            writer: The writer.
        """
        match self._code:
            case 0:
                writer.write("SHORTEST")
            case 1:
                writer.write("LEFT_TURN")
            case _:
                writer.write("RIGHT_TURN")


@fieldwise_init
struct FlipPathSegment(Equatable, ImplicitlyCopyable, Writable):
    """Refers to one segment of a path: the path's index in the network and
    the segment's id."""

    var path: Int
    """The path's index in the network, -1 for none."""
    var id: Int
    """The segment's id (unique in the network), -1 for none."""

    @staticmethod
    def none() -> Self:
        """Returns the null segment.

        Returns:
            `(-1, -1)`.
        """
        return Self(_NONE, _NONE)

    def __eq__(self, other: Self) -> Bool:
        """Returns whether two references name the same segment.

        Args:
            other: The other reference.

        Returns:
            True if they do.
        """
        return self.path == other.path and self.id == other.id

    def write_to(self, mut writer: Some[Writer]):
        """Writes the reference.

        Args:
            writer: The writer.
        """
        writer.write("(", self.path, ", ", self.id, ")")


@fieldwise_init
struct _SegmentInfo(ImplicitlyCopyable):
    """A segment's halfedge and its neighbors along the path."""

    var halfedge: Halfedge
    """The halfedge."""
    var prev: Int
    """The previous segment's id, or -1 at an open path's start."""
    var next: Int
    """The next segment's id, or -1 at an open path's end."""


struct FlipEdgePath(Copyable, Movable):
    """Represents one path of a network: a list of segments (open, or
    closed), geometry-central's `FlipEdgePath`."""

    var is_closed: Bool
    """Whether the path is a loop."""
    var segments: Dict[Int, _SegmentInfo]
    """Each segment by id: its halfedge, and its neighbors' ids."""

    def __init__(out self, is_closed: Bool):
        """Makes an empty path.

        Args:
            is_closed: Whether it is a loop.
        """
        self.is_closed = is_closed
        self.segments = Dict[Int, _SegmentInfo]()

    def size(self) -> Int:
        """Returns the number of segments.

        Returns:
            The count.
        """
        return len(self.segments)

    def _segment(self, id: Int) raises GeometryError -> _SegmentInfo:
        """Returns a segment by id."""
        guard case .some(segment) = self.segments.get(id) else:
            raise GeometryError(.index, t"FlipEdgePath: no segment {id}")
        return segment

    def _set_prev(mut self, id: Int, prev: Int) raises GeometryError:
        """Sets the id of the segment before `id`."""
        var segment = self._segment(id)
        segment.prev = prev
        self.segments[id] = segment

    def _set_next(mut self, id: Int, next: Int) raises GeometryError:
        """Sets the id of the segment after `id`."""
        var segment = self._segment(id)
        segment.next = next
        self.segments[id] = segment

    def _pop_segment(mut self, id: Int) raises GeometryError -> _SegmentInfo:
        """Removes a segment by id, and returns it."""
        try:
            return self.segments.pop(id)
        except:
            raise GeometryError(.index, t"FlipEdgePath: no segment {id}")

    def get_halfedge_list(self) raises GeometryError -> List[Halfedge]:
        """Returns the path's halfedges in order (a loop from its segment
        of smallest id).

        Returns:
            The halfedges.

        Raises:
            GeometryError: If the path is empty.
        """
        var first = _NONE
        if self.is_closed:
            for item in self.segments.items():
                if first == _NONE or item.key < first:
                    first = item.key
        else:
            for item in self.segments.items():
                if item.value.prev == _NONE:
                    first = item.key
        if first == _NONE:
            raise GeometryError(.state, "get_halfedge_list: an empty path")
        var out = List[Halfedge]()
        var cur = first
        while cur != _NONE:
            var s = self._segment(cur)
            out.append(s.halfedge)
            cur = s.next
            if cur == first:
                break
        return out^


@fieldwise_init
struct _Wedge(ImplicitlyCopyable):
    """A bend in the queue: its angle, which way, and its segment."""

    var angle: Float64
    """The bend's smaller angle."""
    var type: UInt8
    """Its `SegmentAngleType` code."""
    var path: Int
    """The segment's path."""
    var id: Int
    """The segment (the one after the bend)."""


def _before(a: _Wedge, b: _Wedge) -> Bool:
    """Returns whether `a` comes off the queue before `b` (smallest
    first)."""
    if a.angle != b.angle:
        return a.angle < b.angle
    if a.type != b.type:
        return a.type < b.type
    if a.path != b.path:
        return a.path < b.path
    return a.id < b.id


@fieldwise_init
struct _Rewind(ImplicitlyCopyable):
    """What undoing a flip needs."""

    var edge: Edge
    """The flipped edge."""
    var length: Float64
    """Its length before."""
    var angle_a: Float64
    """Its first halfedge's signpost before."""
    var angle_b: Float64
    """The twin's."""
    var is_original: Bool
    """Whether it was an input edge."""


@fieldwise_init
struct _BothAngles(ImplicitlyCopyable):
    """Both sides of a bend, the smaller first."""

    var min_type: SegmentAngleType
    """The smaller side's classification."""
    var min_angle: Float64
    """The smaller angle."""
    var max_type: SegmentAngleType
    """The larger side's classification."""
    var max_angle: Float64
    """The larger angle."""


# ===----------------------------------------------------------------------=== #
# The paths' state
# ===----------------------------------------------------------------------=== #


struct _PathState(Movable, SplitObserver):
    """The paths, their stacks on the edges, the marked vertices, and the
    queue of bends: everything of a network but its triangulation."""

    var paths: List[FlipEdgePath]
    """The paths."""
    var paths_at_edge: EdgeData[List[FlipPathSegment]]
    """The segments along each edge, from the side of its first halfedge
    (front) to its twin's (back)."""
    var is_marked_vertex: VertexData[Bool]
    """Path endpoints and other vertices paths may not slide off."""
    var queue: List[_Wedge]
    """The bends to straighten, the smallest angle first (a heap)."""
    var pending: List[FlipPathSegment]
    """Segments whose bends a split changed, to queue."""
    var next_id: Int
    """The next segment id."""
    var straighten_around_marked_vertices: Bool
    """Whether bends at marked vertices are straightened too."""
    var eps_angle: Float64
    """A bend within this of `pi` is straight."""
    var n_flips: Int
    """The flips made."""
    var n_shorten_iters: Int
    """The bends straightened."""
    var support_rewinding: Bool
    """Whether flips are recorded for `rewind()`."""
    var rewind_record: List[_Rewind]
    """The flips, if recorded."""

    def __init__(out self, mesh: ManifoldSurfaceMesh):
        """Makes an empty state on a mesh."""
        self.paths = List[FlipEdgePath]()
        self.paths_at_edge = EdgeData[List[FlipPathSegment]](
            mesh, List[FlipPathSegment]()
        )
        self.is_marked_vertex = VertexData[Bool](mesh, False)
        self.queue = List[_Wedge]()
        self.pending = List[FlipPathSegment]()
        self.next_id = 0
        self.straighten_around_marked_vertices = True
        self.eps_angle = 1e-5
        self.n_flips = 0
        self.n_shorten_iters = 0
        self.support_rewinding = False
        self.rewind_record = List[_Rewind]()

    # Segments.

    def info(self, seg: FlipPathSegment) raises GeometryError -> _SegmentInfo:
        """Returns a segment's halfedge and neighbors."""
        return self.paths[seg.path]._segment(seg.id)

    def exists(self, seg: FlipPathSegment) -> Bool:
        """Returns whether a segment still exists."""
        return seg.id in self.paths[seg.path].segments

    def is_endpoint(self, seg: FlipPathSegment) raises GeometryError -> Bool:
        """Returns whether a segment starts or ends an open path."""
        var s = self.info(seg)
        return s.prev == _NONE or s.next == _NONE

    def new_id(mut self) -> Int:
        """Returns a fresh segment id."""
        var i = self.next_id
        self.next_id += 1
        return i

    # Stacks on the edges.

    def get_outside_segment(
        self, mesh: ManifoldSurfaceMesh, he: Halfedge
    ) -> FlipPathSegment:
        """Returns the outermost segment on an edge from a halfedge's side,
        or the null segment."""
        var e = mesh.edge(he)
        ref stack = self.paths_at_edge[e]
        if len(stack) == 0:
            return FlipPathSegment.none()
        if he == mesh.halfedge(e):
            return stack[0]
        return stack[len(stack) - 1]

    def pop_outside_segment(mut self, mesh: ManifoldSurfaceMesh, he: Halfedge):
        """Removes the outermost segment on an edge from a halfedge's
        side."""
        var e = mesh.edge(he)
        if he == mesh.halfedge(e):
            _ = self.paths_at_edge[e].pop(0)
        else:
            _ = self.paths_at_edge[e].pop()

    def push_outside_segment(
        mut self, mesh: ManifoldSurfaceMesh, he: Halfedge, seg: FlipPathSegment
    ):
        """Adds a segment outermost on an edge from a halfedge's side."""
        var e = mesh.edge(he)
        if he == mesh.halfedge(e):
            self.paths_at_edge[e].insert(0, seg)
        else:
            self.paths_at_edge[e].append(seg)

    def edge_in_path(self, e: Edge) -> Bool:
        """Returns whether a path runs along an edge."""
        return len(self.paths_at_edge[e]) > 0

    # Building paths.

    def add_path(
        mut self,
        tri: SignpostIntrinsicTriangulation,
        halfedges: List[Halfedge],
        is_closed: Bool,
    ) raises GeometryError:
        """Adds a path along intrinsic halfedges (geometry-central's
        `FlipEdgePath` constructor)."""
        if len(halfedges) == 0:
            raise GeometryError(
                .state, "tried to create a path from an empty halfedge list"
            )
        ref mesh = tri.mesh()
        var p = len(self.paths)
        self.paths.append(FlipEdgePath(is_closed))
        var prev = _NONE
        var first = _NONE
        for he in halfedges:
            var id = self.new_id()
            self.paths[p].segments[id] = _SegmentInfo(he, prev, _NONE)
            self.push_outside_segment(mesh, he, FlipPathSegment(p, id))
            if first == _NONE:
                first = id
            if prev != _NONE:
                self.paths[p]._set_next(prev, id)
            self.add_to_queue(tri, FlipPathSegment(p, id))
            prev = id
        var last = prev
        var first_vert = mesh.vertex(halfedges[0])
        var last_vert = mesh.tip_vertex(halfedges[len(halfedges) - 1])
        if is_closed:
            if last_vert != first_vert:
                raise GeometryError(
                    .state,
                    (
                        "tried to construct a closed path, but the halfedges do"
                        " not form a loop"
                    ),
                )
            self.paths[p]._set_prev(first, last)
            self.paths[p]._set_next(last, first)
            # the bend at the first vertex (geometry-central never queues it)
            self.add_to_queue(tri, FlipPathSegment(p, first))
        else:
            self.is_marked_vertex[first_vert] = True
            self.is_marked_vertex[last_vert] = True

    def replace_path_segment(
        mut self,
        tri: SignpostIntrinsicTriangulation,
        p: Int,
        next_id: Int,
        angle_type: SegmentAngleType,
        new_halfedges: List[Halfedge],
    ) raises GeometryError:
        """Replaces the bend before segment `next_id` (its segment and the
        previous one) with a list of halfedges, on the bend's outside."""
        ref mesh = tri.mesh()
        var next_info = self.paths[p]._segment(next_id)
        var prev_id = next_info.prev
        var next_next_id = next_info.next
        if prev_id == _NONE:
            raise GeometryError(
                .state,
                (
                    "tried to replace a segment whose next is the first of the"
                    " path"
                ),
            )
        var prev_info = self.paths[p]._segment(prev_id)
        var he_next = next_info.halfedge
        var he_prev = prev_info.halfedge
        var prev_prev_id = prev_info.prev
        var left = angle_type == SegmentAngleType.LEFT_TURN
        if left:
            self.pop_outside_segment(mesh, he_prev)
            self.pop_outside_segment(mesh, he_next)
        else:
            self.pop_outside_segment(mesh, mesh.twin(he_prev))
            self.pop_outside_segment(mesh, mesh.twin(he_next))
        _ = self.paths[p]._pop_segment(prev_id)
        _ = self.paths[p]._pop_segment(next_id)
        var replaced_loop_of_2 = False
        if prev_prev_id == next_id:
            replaced_loop_of_2 = True
            prev_prev_id = _NONE
            next_next_id = _NONE
        var loop_prev = prev_prev_id
        var first_added = _NONE
        for he in new_halfedges:
            var id = self.new_id()
            self.paths[p].segments[id] = _SegmentInfo(he, loop_prev, _NONE)
            if left:
                self.push_outside_segment(
                    mesh, mesh.twin(he), FlipPathSegment(p, id)
                )
            else:
                self.push_outside_segment(mesh, he, FlipPathSegment(p, id))
            if loop_prev != _NONE:
                self.paths[p]._set_next(loop_prev, id)
            self.add_to_queue(tri, FlipPathSegment(p, id))
            if first_added == _NONE:
                first_added = id
            loop_prev = id
        if loop_prev != _NONE:
            self.paths[p]._set_next(loop_prev, next_next_id)
        if next_next_id != _NONE:
            self.paths[p]._set_prev(next_next_id, loop_prev)
            self.add_to_queue(tri, FlipPathSegment(p, next_next_id))
        if replaced_loop_of_2:
            self.paths[p]._set_prev(first_added, loop_prev)
            self.paths[p]._set_next(loop_prev, first_added)
            self.add_to_queue(tri, FlipPathSegment(p, first_added))
        # outside segments sharing the edges may be unblocked now
        if left:
            self.add_to_queue(tri, self.get_outside_segment(mesh, he_next))
            self.add_to_queue(tri, self.get_outside_segment(mesh, he_prev))
        else:
            self.add_to_queue(
                tri, self.get_outside_segment(mesh, mesh.twin(he_next))
            )
            self.add_to_queue(
                tri, self.get_outside_segment(mesh, mesh.twin(he_prev))
            )

    # Angles.

    def measure_side_angles(
        self,
        tri: SignpostIntrinsicTriangulation,
        he_prev: Halfedge,
        he_next: Halfedge,
    ) -> Tuple[Float64, Float64]:
        """Returns the angles of a bend on its left and right (infinity on
        the side beyond the boundary)."""
        ref mesh = tri.mesh()
        var v = mesh.vertex(he_next)
        var s = tri.vertex_angle_sums()[v]
        var angle_in = tri.signpost_angles()[mesh.twin(he_prev)]
        var angle_out = tri.signpost_angles()[he_next]
        var boundary = mesh.is_boundary(v)
        var right: Float64
        if angle_in < angle_out:
            right = angle_out - angle_in
        elif boundary:
            right = inf[.float64]()
        else:
            right = (s - angle_in) + angle_out
        var left: Float64
        if angle_out < angle_in:
            left = angle_in - angle_out
        elif boundary:
            left = inf[.float64]()
        else:
            left = (s - angle_out) + angle_in
        return (left, right)

    def classify(
        self,
        tri: SignpostIntrinsicTriangulation,
        he_prev: Halfedge,
        he_next: Halfedge,
    ) -> _BothAngles:
        """Classifies both sides of a bend (geometry-central's
        `locallyShortestTestWithBoth`)."""
        if he_prev == Halfedge():
            return _BothAngles(
                SegmentAngleType.SHORTEST,
                inf[.float64](),
                SegmentAngleType.SHORTEST,
                inf[.float64](),
            )
        var a = self.measure_side_angles(tri, he_prev, he_next)
        var left = a[0]
        var right = a[1]
        var straight = PI - self.eps_angle
        if left < right:
            return _BothAngles(
                SegmentAngleType.SHORTEST if left
                > straight else SegmentAngleType.LEFT_TURN,
                left,
                SegmentAngleType.SHORTEST if right
                > straight else SegmentAngleType.RIGHT_TURN,
                right,
            )
        return _BothAngles(
            SegmentAngleType.SHORTEST if right
            > straight else SegmentAngleType.RIGHT_TURN,
            right,
            SegmentAngleType.SHORTEST if left
            > straight else SegmentAngleType.LEFT_TURN,
            left,
        )

    def min_wedge_angle(
        self, tri: SignpostIntrinsicTriangulation, seg: FlipPathSegment
    ) raises GeometryError -> Float64:
        """Returns the smaller angle of the bend before a segment (`pi` at
        an open path's start)."""
        var s = self.info(seg)
        if s.prev == _NONE:
            return PI
        var prev = self.paths[seg.path]._segment(s.prev)
        return self.classify(tri, prev.halfedge, s.halfedge).min_angle

    def side_angle(
        self,
        tri: SignpostIntrinsicTriangulation,
        seg: FlipPathSegment,
        angle_type: SegmentAngleType,
    ) raises GeometryError -> Float64:
        """Returns the angle on one side of the bend before a segment, or
        NaN if that side is now straight (or there is no bend)."""
        var s = self.info(seg)
        if s.prev == _NONE:
            return nan[.float64]()
        var prev = self.paths[seg.path]._segment(s.prev)
        var r = self.classify(tri, prev.halfedge, s.halfedge)
        if r.min_type == angle_type:
            return r.min_angle
        if r.max_type == angle_type:
            return r.max_angle
        return nan[.float64]()

    # The queue.

    def push_wedge(mut self, w: _Wedge):
        """Queues a bend."""
        self.queue.append(w)
        var hole = len(self.queue) - 1
        while hole > 0:
            var parent = (hole - 1) // 2
            if not _before(w, self.queue[parent]):
                break
            self.queue[hole] = self.queue[parent]
            hole = parent
        self.queue[hole] = w

    def pop_wedge(mut self) -> _Wedge:
        """Takes the smallest bend."""
        var top = self.queue[0]
        var last = self.queue.pop()
        var n = len(self.queue)
        if n > 0:
            var hole = 0
            while True:
                var child = 2 * hole + 1
                if child >= n:
                    break
                if child + 1 < n and _before(
                    self.queue[child + 1], self.queue[child]
                ):
                    child += 1
                if not _before(self.queue[child], last):
                    break
                self.queue[hole] = self.queue[child]
                hole = child
            self.queue[hole] = last
        return top

    def add_to_queue(
        mut self, tri: SignpostIntrinsicTriangulation, seg: FlipPathSegment
    ) raises GeometryError:
        """Queues both sides of the bend before a segment, unless
        straight (geometry-central's `addToWedgeAngleQueue`; whether the
        wedge is clear is checked when it comes off)."""
        if seg.path == _NONE:
            return
        var s = self.info(seg)
        if s.prev == _NONE:
            return
        var prev = self.paths[seg.path]._segment(s.prev)
        var r = self.classify(tri, prev.halfedge, s.halfedge)
        if r.min_type == SegmentAngleType.SHORTEST:
            return
        self.push_wedge(_Wedge(r.min_angle, r.min_type._code, seg.path, seg.id))
        if r.max_type == SegmentAngleType.SHORTEST:
            return
        self.push_wedge(_Wedge(r.max_angle, r.max_type._code, seg.path, seg.id))

    def add_all_to_queue(
        mut self, tri: SignpostIntrinsicTriangulation
    ) raises GeometryError:
        """Queues every bend."""
        for p in range(len(self.paths)):
            var ids = List[Int]()
            for item in self.paths[p].segments.items():
                if item.value.prev != _NONE:
                    ids.append(item.key)
            for id in ids:
                self.add_to_queue(tri, FlipPathSegment(p, id))

    def flush_pending(
        mut self, tri: SignpostIntrinsicTriangulation
    ) raises GeometryError:
        """Queues the segments a split changed."""
        var pending = self.pending.copy()
        self.pending.clear()
        for seg in pending:
            if self.exists(seg):
                self.add_to_queue(tri, seg)

    # Straightening.

    def wedge_is_clear(
        self,
        tri: SignpostIntrinsicTriangulation,
        seg: FlipPathSegment,
        angle_type: SegmentAngleType,
        endpoints_only: Bool,
    ) raises GeometryError -> Bool:
        """Returns whether no other path is inside a bend's wedge (with
        `endpoints_only`, whether no path endpoint is)."""
        ref mesh = tri.mesh()
        var s = self.info(seg)
        if s.prev == _NONE:
            raise GeometryError(
                .state, "wedge_is_clear: called at the start of an open path"
            )
        var he_next = s.halfedge
        var he_prev = self.paths[seg.path]._segment(s.prev).halfedge
        var seg_prev = FlipPathSegment(seg.path, s.prev)
        if (
            not endpoints_only
            and not self.straighten_around_marked_vertices
            and self.is_marked_vertex[mesh.vertex(he_next)]
        ):
            return False
        if angle_type == SegmentAngleType.SHORTEST:
            raise GeometryError(
                .state, "wedge_is_clear: called on a straight bend"
            )
        var bound_prev: Halfedge
        var bound_next: Halfedge
        if angle_type == SegmentAngleType.LEFT_TURN:
            bound_prev = he_prev
            bound_next = he_next
        else:
            bound_prev = mesh.twin(he_prev)
            bound_next = mesh.twin(he_next)
        var op = self.get_outside_segment(mesh, bound_prev)
        var on = self.get_outside_segment(mesh, bound_next)
        if endpoints_only:
            if op != seg_prev and op.path != _NONE and self.is_endpoint(op):
                return False
            if on != seg and on.path != _NONE and self.is_endpoint(on):
                return False
        else:
            if op != seg_prev or on != seg:
                return False
        # the edges inside the wedge
        var cur: Halfedge
        if angle_type == SegmentAngleType.LEFT_TURN:
            cur = mesh.next(he_prev)
        else:
            cur = mesh.twin(mesh.next(mesh.next(mesh.twin(he_prev))))
        while cur != he_next:
            ref stack = self.paths_at_edge[mesh.edge(cur)]
            if endpoints_only:
                for p in stack:
                    if self.is_endpoint(p):
                        return False
            elif len(stack) > 0:
                return False
            if angle_type == SegmentAngleType.LEFT_TURN:
                cur = mesh.next(mesh.twin(cur))
            else:
                cur = mesh.twin(mesh.next(mesh.next(cur)))
        return True

    def locally_shorten_at(
        mut self,
        mut tri: SignpostIntrinsicTriangulation,
        seg: FlipPathSegment,
        angle_type: SegmentAngleType,
    ) raises GeometryError:
        """Straightens a bend: flips the edges inside its wedge until the
        path can go around the far side, and takes that route if
        shorter."""
        var s = self.info(seg)
        if s.prev == _NONE or angle_type == SegmentAngleType.SHORTEST:
            return
        self.n_shorten_iters += 1
        if s.prev == seg.id:
            self.process_single_edge_loop(tri, seg, angle_type)
            return
        var he_next = s.halfedge
        var he_prev = self.paths[seg.path]._segment(s.prev).halfedge
        var init_length = tri.edge_lengths()[tri.mesh().edge(he_prev)] + (
            tri.edge_lengths()[tri.mesh().edge(he_next)]
        )
        # the straightening walks clockwise: reverse a right turn
        var s_prev: Halfedge
        var s_next: Halfedge
        var reversed = angle_type != SegmentAngleType.LEFT_TURN
        if not reversed:
            s_prev = he_prev
            s_next = he_next
        else:
            s_prev = tri.mesh().twin(he_next)
            s_next = tri.mesh().twin(he_prev)
        var cur = tri.mesh().next(s_prev)
        var s_prev_twin = tri.mesh().twin(s_prev)
        while cur != s_next:
            if cur == s_prev_twin:
                cur = tri.mesh().next(tri.mesh().twin(cur))
                continue
            var e = tri.mesh().edge(cur)
            var old_length = tri.edge_lengths()[e]
            var old_a = tri.signpost_angles()[tri.mesh().halfedge(e)]
            var old_b = tri.signpost_angles()[
                tri.mesh().twin(tri.mesh().halfedge(e))
            ]
            var old_original = tri.edge_is_original()[e]
            if tri.flip_edge_if_possible(e):
                self.n_flips += 1
                if self.support_rewinding:
                    self.rewind_record.append(
                        _Rewind(e, old_length, old_a, old_b, old_original)
                    )
                cur = tri.mesh().twin(tri.mesh().next(tri.mesh().twin(cur)))
            else:
                cur = tri.mesh().next(tri.mesh().twin(cur))
        # the new route and its length
        var new_length = 0.0
        var new_path = List[Halfedge]()
        cur = tri.mesh().next(s_prev)
        while True:
            var nh = tri.mesh().next(cur)
            new_path.append(tri.mesh().twin(nh))
            new_length += tri.edge_lengths()[tri.mesh().edge(nh)]
            if cur == s_next:
                break
            cur = tri.mesh().next(tri.mesh().twin(cur))
        # rounding can leave an edge unflippable: keep the old route
        if new_length > init_length:
            return
        if reversed:
            new_path.reverse()
            for i in range(len(new_path)):
                new_path[i] = tri.mesh().twin(new_path[i])
        self.replace_path_segment(tri, seg.path, seg.id, angle_type, new_path)

    def process_single_edge_loop(
        mut self,
        tri: SignpostIntrinsicTriangulation,
        seg: FlipPathSegment,
        angle_type: SegmentAngleType,
    ) raises GeometryError:
        """Replaces a loop of one edge with the other two edges of the
        triangle on the bend's side."""
        ref mesh = tri.mesh()
        var he = self.info(seg).halfedge
        var p = seg.path
        if angle_type == SegmentAngleType.SHORTEST:
            return
        var first_he: Halfedge
        var second_he: Halfedge
        var left = angle_type == SegmentAngleType.LEFT_TURN
        if left:
            first_he = mesh.twin(mesh.next(mesh.next(he)))
            second_he = mesh.twin(mesh.next(he))
        else:
            first_he = mesh.next(mesh.twin(he))
            second_he = mesh.next(mesh.next(mesh.twin(he)))
        var first_id = self.new_id()
        var second_id = self.new_id()
        _ = self.paths[p]._pop_segment(seg.id)
        self.pop_outside_segment(mesh, he if left else mesh.twin(he))
        self.paths[p].segments[first_id] = _SegmentInfo(
            first_he, second_id, second_id
        )
        self.paths[p].segments[second_id] = _SegmentInfo(
            second_he, first_id, first_id
        )
        if left:
            self.push_outside_segment(
                mesh, mesh.twin(first_he), FlipPathSegment(p, first_id)
            )
            self.push_outside_segment(
                mesh, mesh.twin(second_he), FlipPathSegment(p, second_id)
            )
        else:
            self.push_outside_segment(
                mesh, first_he, FlipPathSegment(p, first_id)
            )
            self.push_outside_segment(
                mesh, second_he, FlipPathSegment(p, second_id)
            )
        self.add_to_queue(tri, FlipPathSegment(p, first_id))
        self.add_to_queue(tri, FlipPathSegment(p, second_id))

    def iterative_shorten(
        mut self,
        mut tri: SignpostIntrinsicTriangulation,
        max_iterations: Int,
        max_relative_length_decrease: Float64,
    ) raises GeometryError:
        """Straightens the sharpest bend until none is left (or a limit)."""
        var check_length = max_relative_length_decrease != 0
        var init_length = self.length(tri) if check_length else -777.0
        var n = 0
        while len(self.queue) > 0 and (
            max_iterations < 0 or n < max_iterations
        ):
            var w = self.pop_wedge()
            var seg = FlipPathSegment(w.path, w.id)
            if not self.exists(seg):
                continue
            var angle_type = SegmentAngleType(w.type)
            # stale unless that side's angle is unchanged (geometry-central
            # compares with the smaller side, so a bend whose smaller side
            # is blocked never straightens on its larger one)
            if self.side_angle(tri, seg, angle_type) != w.angle:
                continue
            if not self.wedge_is_clear(tri, seg, angle_type, False):
                continue
            self.locally_shorten_at(tri, seg, angle_type)
            n += 1
            if n % 1000 == 0:
                self.purge_stale(tri)
            if check_length:
                if (
                    self.length(tri)
                    < max_relative_length_decrease * init_length
                ):
                    break

    def purge_stale(
        mut self, tri: SignpostIntrinsicTriangulation
    ) raises GeometryError:
        """Rebuilds the queue from the current bends."""
        self.queue.clear()
        self.add_all_to_queue(tri)

    # Queries.

    def length(self, tri: SignpostIntrinsicTriangulation) -> Float64:
        """Returns the total length of the paths."""
        var total = 0.0
        ref mesh = tri.mesh()
        for p in range(len(self.paths)):
            for item in self.paths[p].segments.items():
                total += tri.edge_lengths()[mesh.edge(item.value.halfedge)]
        return total

    # Splits.

    def update_path_after_edge_split(
        mut self, mesh: ManifoldSurfaceMesh, orig_he: Halfedge, front: Halfedge
    ) raises GeometryError:
        """Splits the path segment on a split edge in two (queueing both
        bends as pending)."""
        self.paths_at_edge.sync(mesh)
        self.is_marked_vertex.sync(mesh)
        var e = mesh.edge(orig_he)
        if len(self.paths_at_edge[e]) == 0:
            return
        if len(self.paths_at_edge[e]) != 1:
            raise GeometryError(
                .state,
                "update_path_after_edge_split: more than one path on the edge",
            )
        var seg = self.paths_at_edge[e][0]
        var p = seg.path
        var s = self.paths[p]._segment(seg.id)
        var he = s.halfedge
        var next_id = s.next
        var new_back = mesh.prev_orbit_face(
            mesh.twin(mesh.prev_orbit_face(front))
        )
        var forward = he == mesh.halfedge(mesh.edge(he))
        var new_id = self.new_id()
        var new_he: Halfedge
        if forward:
            he = new_back
            new_he = front
        else:
            he = mesh.twin(front)
            new_he = mesh.twin(new_back)
        self.paths[p].segments[seg.id] = _SegmentInfo(he, s.prev, new_id)
        if next_id != _NONE:
            self.paths[p]._set_prev(next_id, new_id)
        self.paths[p].segments[new_id] = _SegmentInfo(new_he, seg.id, next_id)
        var new_seg = FlipPathSegment(p, new_id)
        self.pop_outside_segment(mesh, orig_he)
        self.push_outside_segment(mesh, he, seg)
        self.push_outside_segment(mesh, new_he, new_seg)
        self.pending.append(seg)
        self.pending.append(new_seg)

    def on_split[
        T: IntrinsicTriangulation
    ](
        mut self, tri: T, old_edge: Edge, front: Halfedge, back: Halfedge
    ) raises GeometryError:
        """Updates the paths after refinement split an edge.

        Parameters:
            T: The triangulation's type.

        Args:
            tri: The triangulation.
            old_edge: The split edge.
            front: The halfedge from the new vertex toward the old tip.
            back: The halfedge toward the old tail.

        Raises:
            GeometryError: If more than one path runs along the edge.
        """
        self.update_path_after_edge_split(
            tri.mesh(), tri.mesh().halfedge(old_edge), front
        )


# ===----------------------------------------------------------------------=== #
# FlipEdgeNetwork
# ===----------------------------------------------------------------------=== #


struct FlipEdgeNetwork(Movable):
    """Holds paths on an intrinsic triangulation and straightens them into
    geodesics by flipping edges: geometry-central's `FlipEdgeNetwork`.

    See the module doc string.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var tri: SignpostIntrinsicTriangulation
    """The triangulation the paths are on."""
    var _s: _PathState
    """The paths and their bookkeeping."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self,
        mut input: Some[IntrinsicGeometry],
        paths: List[List[Halfedge]],
        extra_marked_vertices: Optional[VertexData[Bool]] = None,
    ) raises GeometryError:
        """Creates a network of paths along edges of an input mesh.

        A path is closed if it ends where it starts.

        Args:
            input: The input geometry (a compressed triangle mesh).
            paths: Each path as halfedges of the input mesh, in order.
            extra_marked_vertices: More vertices the paths may not slide
                off (defaults to none; path endpoints always are).

        Raises:
            GeometryError: If a path is empty or not connected, or a halfedge is
                not one of the input mesh (out of range or deleted).
        """
        for ref path in paths:
            for he in path:
                _check_element(input.mesh(), he, "FlipEdgeNetwork")
        if case .some(ref extra) = extra_marked_vertices:
            extra._check_size(input.mesh(), "FlipEdgeNetwork")
        self.tri = SignpostIntrinsicTriangulation(input)
        self._s = _PathState(self.tri.mesh())
        for path in paths:
            if len(path) == 0:
                raise GeometryError(
                    .state, "tried to create a path from an empty halfedge list"
                )
            var first = path[0]
            var last = path[len(path) - 1]
            var closed = self.tri.input_mesh().vertex(
                first
            ) == self.tri.input_mesh().tip_vertex(last)
            var intrinsic = List[Halfedge]()
            for he in path:
                intrinsic.append(self.tri.mesh().halfedge(he.index()))
            self._s.add_path(self.tri, intrinsic, closed)
        if case .some(ref extra) = extra_marked_vertices:
            for v in self.tri.mesh().vertices():
                if extra[self.tri.input_mesh().vertex(v.index())]:
                    self._s.is_marked_vertex[v] = True
        self.validate()

    @staticmethod
    def construct_from_dijkstra_path(
        mut geom: Some[IntrinsicGeometry], start: Vertex, end: Vertex
    ) raises GeometryError -> Optional[FlipEdgeNetwork]:
        """Returns a network of one path: a shortest path along edges
        between two vertices.

        Args:
            geom: The input geometry.
            start: The first vertex.
            end: The last vertex.

        Returns:
            The network, or None if the vertices are the same or not
            connected.

        Raises:
            GeometryError: If building the network fails.
        """
        var path = shortest_edge_path(geom, start, end)
        if len(path) == 0:
            return None
        return FlipEdgeNetwork(geom, [path^])

    @staticmethod
    def construct_from_piecewise_dijkstra_path(
        mut geom: Some[IntrinsicGeometry],
        points: List[Vertex],
        closed: Bool = False,
        mark_interior: Bool = False,
    ) raises GeometryError -> Optional[FlipEdgeNetwork]:
        """Returns a network of one path through several vertices: shortest
        paths along edges between consecutive ones.

        Unless `mark_interior`, a stretch that runs back along the edge
        before it is dropped (FlipOut cannot undo such a fold).

        Args:
            geom: The input geometry.
            points: The vertices, in order.
            closed: Whether to join the last back to the first (defaults to
                False).
            mark_interior: Whether the path may not slide off the inner
                vertices (defaults to False).

        Returns:
            The network, or None if two consecutive vertices are the same
            or not connected, or the pieces cancel out.

        Raises:
            GeometryError: If building the network fails.
        """
        var halfedges = List[Halfedge]()
        var extra = VertexData[Bool](geom.mesh(), False)
        var n = len(points) if closed else len(points) - 1
        for i in range(n):
            var a = points[i]
            var b = points[(i + 1) % len(points)]
            var piece = shortest_edge_path(geom, a, b)
            if mark_interior:
                extra[a] = True
                extra[b] = True
            if len(piece) == 0:
                return None
            for he in piece:
                halfedges.append(he)
        if len(halfedges) == 0:
            return None
        if mark_interior:
            return FlipEdgeNetwork(geom, [halfedges^], extra^)
        var clean = List[Halfedge]()
        for he in halfedges:
            if len(clean) > 0 and clean[len(clean) - 1] == geom.mesh().twin(he):
                _ = clean.pop()
            else:
                clean.append(he)
        # pieces that cancel out (a closed path back along itself) leave
        # no path (geometry-central builds an empty one, and crashes)
        if len(clean) == 0:
            return None
        return FlipEdgeNetwork(geom, [clean^], extra^)

    @staticmethod
    def construct_from_edge_set(
        mut geom: Some[IntrinsicGeometry],
        in_path: EdgeData[Bool],
        extra_marked_vertices: VertexData[Bool],
    ) raises GeometryError -> FlipEdgeNetwork:
        """Returns a network of the paths a set of edges forms: paths
        between vertices where other than two of the edges meet (or that
        are marked), and closed loops of the rest.

        Args:
            geom: The input geometry.
            in_path: True at the edges in the paths.
            extra_marked_vertices: More vertices to end paths at.

        Returns:
            The network.

        Raises:
            GeometryError: If building it fails.
        """
        ref mesh = geom.mesh()
        var count = VertexData[Int](mesh, 0)
        for e in mesh.edges():
            if in_path[e]:
                var h = mesh.halfedge(e)
                count[mesh.vertex(h)] += 1
                count[mesh.tip_vertex(h)] += 1
        var is_endpoint = VertexData[Bool](mesh, False)
        for v in mesh.vertices():
            if extra_marked_vertices[v] or (count[v] != 0 and count[v] != 2):
                is_endpoint[v] = True
        var all = List[List[Halfedge]]()
        var walked = EdgeData[Bool](mesh, False)
        for start in mesh.halfedges():
            var e = mesh.edge(start)
            if (
                not in_path[e]
                or walked[e]
                or not is_endpoint[mesh.vertex(start)]
            ):
                continue
            var path = List[Halfedge]()
            var cur = start
            while True:
                walked[mesh.edge(cur)] = True
                path.append(cur)
                if is_endpoint[mesh.tip_vertex(cur)]:
                    break
                for other in mesh.outgoing_halfedges(mesh.tip_vertex(cur)):
                    if other != mesh.twin(cur) and in_path[mesh.edge(other)]:
                        cur = other
                        break
            all.append(path^)
        for start in mesh.halfedges():
            var e = mesh.edge(start)
            if not in_path[e] or walked[e]:
                continue
            var path = List[Halfedge]()
            var cur = start
            while True:
                walked[mesh.edge(cur)] = True
                path.append(cur)
                for other in mesh.outgoing_halfedges(mesh.tip_vertex(cur)):
                    if other != mesh.twin(cur) and in_path[mesh.edge(other)]:
                        cur = other
                        break
                if cur == start:
                    break
            all.append(path^)
        return FlipEdgeNetwork(geom, all)

    # ===------------------------------------------------------------------=== #
    # Accessors and options
    # ===------------------------------------------------------------------=== #

    def paths(self) -> ref[self._s.paths] List[FlipEdgePath]:
        """Returns the paths.

        Returns:
            A reference to them.
        """
        return self._s.paths

    def is_marked_vertex(
        self,
    ) -> ref[self._s.is_marked_vertex] VertexData[Bool]:
        """Returns the vertices the paths may not slide off (on the
        triangulation's mesh).

        Returns:
            A reference to the flags.
        """
        return self._s.is_marked_vertex

    def set_marked_vertex(
        mut self, v: Vertex, marked: Bool
    ) raises GeometryError:
        """Marks or unmarks a vertex of the triangulation.

        Args:
            v: The vertex.
            marked: Whether paths may not slide off it.

        Raises:
            GeometryError: If `MeshData.sync()` does.
        """
        self._s.is_marked_vertex.sync(self.tri.mesh())
        self._s.is_marked_vertex[v] = marked

    def paths_at_edge(self, e: Edge) -> List[FlipPathSegment]:
        """Returns the segments along an edge, from its first halfedge's
        side to its twin's.

        Args:
            e: An edge of the triangulation.

        Returns:
            The segments.
        """
        return self._s.paths_at_edge[e].copy()

    def segment_halfedge(
        self, seg: FlipPathSegment
    ) raises GeometryError -> Halfedge:
        """Returns a segment's halfedge.

        Args:
            seg: A segment.

        Returns:
            Its halfedge of the triangulation.

        Raises:
            GeometryError: If the segment does not exist.
        """
        return self._s.info(seg).halfedge

    def eps_angle(self) -> Float64:
        """Returns the tolerance of straightness: a bend within it of `pi`
        is straight (1e-5 unless set).

        Returns:
            The tolerance.
        """
        return self._s.eps_angle

    def set_eps_angle(mut self, eps: Float64):
        """Sets the tolerance of straightness.

        Args:
            eps: The tolerance, in radians.
        """
        self._s.eps_angle = eps

    def set_straighten_around_marked_vertices(mut self, value: Bool):
        """Sets whether bends at marked vertices are straightened (they
        are by default).

        Args:
            value: Whether to.
        """
        self._s.straighten_around_marked_vertices = value

    def set_support_rewinding(mut self, value: Bool):
        """Sets whether flips are recorded so `rewind()` can undo them.

        Args:
            value: Whether to.
        """
        self._s.support_rewinding = value

    def n_flips(self) -> Int:
        """Returns the number of flips made.

        Returns:
            The count.
        """
        return self._s.n_flips

    def n_shorten_iters(self) -> Int:
        """Returns the number of bends straightened.

        Returns:
            The count.
        """
        return self._s.n_shorten_iters

    # ===------------------------------------------------------------------=== #
    # Queries
    # ===------------------------------------------------------------------=== #

    def edge_in_path(self, e: Edge) -> Bool:
        """Returns whether a path runs along an edge.

        Args:
            e: An edge of the triangulation.

        Returns:
            True if one does.
        """
        return self._s.edge_in_path(e)

    def length(self) -> Float64:
        """Returns the total length of the paths.

        Returns:
            The length.
        """
        return self._s.length(self.tri)

    def min_angle(self) raises GeometryError -> Float64:
        """Returns the smallest angle at any bend of any path.

        Returns:
            The angle (infinity if there is no bend).

        Raises:
            GeometryError: If the paths are inconsistent.
        """
        var smallest = inf[.float64]()
        for p in range(len(self._s.paths)):
            for item in self._s.paths[p].segments.items():
                if item.value.prev == _NONE:
                    continue
                var prev = self._s.paths[p]._segment(item.value.prev)
                smallest = min(
                    smallest,
                    self._s.classify(
                        self.tri, prev.halfedge, item.value.halfedge
                    ).min_angle,
                )
        return smallest

    def min_angle_isotopy(self) raises GeometryError -> Float64:
        """Returns the smallest angle at any bend not blocked by a path
        endpoint (nor at a marked vertex when those are not straightened).

        Returns:
            The angle (infinity if there is none).

        Raises:
            GeometryError: If the paths are inconsistent.
        """
        var smallest = inf[.float64]()
        for p in range(len(self._s.paths)):
            for item in self._s.paths[p].segments.items():
                if item.value.prev == _NONE:
                    continue
                var prev = self._s.paths[p]._segment(item.value.prev)
                if (
                    not self._s.straighten_around_marked_vertices
                    and self._s.is_marked_vertex[
                        self.tri.mesh().vertex(item.value.halfedge)
                    ]
                ):
                    continue
                var r = self._s.classify(
                    self.tri, prev.halfedge, item.value.halfedge
                )
                var seg = FlipPathSegment(p, item.key)
                if r.min_type == SegmentAngleType.SHORTEST:
                    smallest = min(smallest, r.min_angle)
                elif self._s.wedge_is_clear(self.tri, seg, r.min_type, True):
                    smallest = min(smallest, r.min_angle)
                elif (
                    r.max_type != SegmentAngleType.SHORTEST
                    and self._s.wedge_is_clear(self.tri, seg, r.max_type, True)
                ):
                    smallest = min(smallest, r.max_angle)
        return smallest

    def get_first(self) raises GeometryError -> FlipPathSegment:
        """Returns the first segment of an open path (any, if several).

        Returns:
            The segment.

        Raises:
            GeometryError: If every path is closed.
        """
        for p in range(len(self._s.paths)):
            for item in self._s.paths[p].segments.items():
                if item.value.prev == _NONE:
                    return FlipPathSegment(p, item.key)
        raise GeometryError(.state, "could not find a first segment")

    def get_last(self) raises GeometryError -> FlipPathSegment:
        """Returns the last segment of an open path (any, if several).

        Returns:
            The segment.

        Raises:
            GeometryError: If every path is closed.
        """
        for p in range(len(self._s.paths)):
            for item in self._s.paths[p].segments.items():
                if item.value.next == _NONE:
                    return FlipPathSegment(p, item.key)
        raise GeometryError(.state, "could not find a last segment")

    def get_path_polyline(
        mut self,
    ) raises GeometryError -> List[List[SurfacePoint]]:
        """Returns each path traced across the input mesh.

        Returns:
            One list of points per path, consecutive traces joined.

        Raises:
            GeometryError: If a trace fails.
        """
        return self._polyline()[0].copy()

    def get_path_polyline_was_perfect(mut self) raises GeometryError -> Bool:
        """Returns whether every traced segment of the paths ends at its
        tip's location.

        Returns:
            True if every trace ends on the element of its tip.

        Raises:
            GeometryError: If a trace fails.
        """
        return self._polyline()[1]

    def get_all_edge_polyline(
        mut self,
    ) raises GeometryError -> List[List[SurfacePoint]]:
        """Returns every edge of the triangulation traced across the input
        mesh.

        Returns:
            One list of points per edge.

        Raises:
            GeometryError: If a trace fails.
        """
        var out = List[List[SurfacePoint]]()
        var edges = List[Edge]()
        for e in self.tri.mesh().edges():
            edges.append(e)
        for e in edges:
            out.append(
                self.tri.trace_intrinsic_halfedge_along_input(
                    self.tri.mesh().halfedge(e)
                )
            )
        return out^

    def path_to_3d(
        self,
        points: List[List[SurfacePoint]],
        positions: VertexData[Vector3],
    ) -> List[List[Vector3]]:
        """Returns polylines of points on the input mesh in space.

        Args:
            points: Polylines on the input mesh.
            positions: The input's vertex positions.

        Returns:
            The polylines' positions.
        """
        var out = List[List[Vector3]]()
        for line in points:
            var l = List[Vector3]()
            for p in line:
                l.append(p.interpolate(self.tri.input_mesh(), positions))
            out.append(l^)
        return out^

    def intrinsic_tri_is_original(self) -> Bool:
        """Returns whether every edge of the triangulation is an input edge.

        Returns:
            True if none was flipped or split.
        """
        for e in self.tri.mesh().edges():
            if not self.tri.edge_is_original()[e]:
                return False
        return True

    def validate(self) raises GeometryError:
        """Checks the paths' consistency: connected, endpoints marked,
        stacked on their edges.

        Raises:
            GeometryError: Naming the first inconsistency found.
        """
        ref mesh = self.tri.mesh()
        var seen = HalfedgeData[Bool](mesh, False)
        for p in range(len(self._s.paths)):
            ref path = self._s.paths[p]
            var n_first = 0
            var n_last = 0
            for item in path.segments.items():
                var s = item.value
                if s.prev == _NONE:
                    if path.is_closed or n_first > 0:
                        raise GeometryError(
                            .internal, "too many missing prev ids"
                        )
                    if not self._s.is_marked_vertex[mesh.vertex(s.halfedge)]:
                        raise GeometryError(
                            .internal, "a path's start isn't a marked vertex"
                        )
                    n_first += 1
                else:
                    var prev = path._segment(s.prev)
                    if prev.next != item.key:
                        raise GeometryError(
                            .internal, "prev's next is not the segment"
                        )
                    if mesh.tip_vertex(prev.halfedge) != mesh.vertex(
                        s.halfedge
                    ):
                        raise GeometryError(
                            .internal, "prev is not connected to the segment"
                        )
                if s.next == _NONE:
                    if path.is_closed or n_last > 0:
                        raise GeometryError(
                            .internal, "too many missing next ids"
                        )
                    if not self._s.is_marked_vertex[
                        mesh.tip_vertex(s.halfedge)
                    ]:
                        raise GeometryError(
                            .internal, "a path's end isn't a marked vertex"
                        )
                    n_last += 1
                else:
                    var next = path._segment(s.next)
                    if next.prev != item.key:
                        raise GeometryError(
                            .internal, "next's prev is not the segment"
                        )
                if not self._s.edge_in_path(mesh.edge(s.halfedge)):
                    raise GeometryError(
                        .internal, "a path halfedge is not on its edge's stack"
                    )
                seen[s.halfedge] = True
            if not path.is_closed and (n_first != 1 or n_last != 1):
                raise GeometryError(
                    .internal, "an open path without one start and one end"
                )
        for e in mesh.edges():
            var h = mesh.halfedge(e)
            if self._s.edge_in_path(e) and not (seen[h] or seen[mesh.twin(h)]):
                raise GeometryError(
                    .internal, "an edge has segments but no path runs along it"
                )

    # ===------------------------------------------------------------------=== #
    # Mutators
    # ===------------------------------------------------------------------=== #

    def add_path(mut self, halfedges: List[Halfedge]) raises GeometryError:
        """Adds a path along halfedges of the triangulation (closed if it
        ends where it starts); it must not lie along other paths.

        Args:
            halfedges: The halfedges, in order.

        Raises:
            GeometryError: If the list is empty, or a halfedge is not one of the
                mesh (out of range or deleted).
        """
        if len(halfedges) == 0:
            raise GeometryError(
                .state, "tried to create a path from an empty halfedge list"
            )
        for he in halfedges:
            _check_element(self.tri.mesh(), he, "FlipEdgeNetwork.add_path")
        var closed = self.tri.mesh().vertex(
            halfedges[0]
        ) == self.tri.mesh().tip_vertex(halfedges[len(halfedges) - 1])
        self._s.add_path(self.tri, halfedges, closed)

    def locally_shorten_at(
        mut self, seg: FlipPathSegment, angle_type: SegmentAngleType
    ) raises GeometryError:
        """Straightens one bend (the one before a segment), on the given
        side.

        Args:
            seg: The segment after the bend.
            angle_type: Which side to straighten.

        Raises:
            GeometryError: If the paths are inconsistent.
        """
        self._s.locally_shorten_at(self.tri, seg, angle_type)

    def iterative_shorten(
        mut self,
        max_iterations: Int = -1,
        max_relative_length_decrease: Float64 = 0.0,
    ) raises GeometryError:
        """Straightens the sharpest bend left, again and again, until the
        paths are geodesics.

        Args:
            max_iterations: Stop after this many bends, or -1 for no limit
                (defaults to -1).
            max_relative_length_decrease: Stop once the length falls below
                this fraction of where it started, or 0 never (defaults to
                0).

        Raises:
            GeometryError: If the paths are inconsistent.
        """
        # one refresh of the triangulation's quantities, not one per flip
        var was_deferring = self.tri._begin_deferral()
        try:
            self._s.iterative_shorten(
                self.tri, max_iterations, max_relative_length_decrease
            )
        except err:
            self.tri._abandon_deferral(was_deferring)
            raise err^
        self.tri._end_deferral(was_deferring)

    def make_delaunay(mut self) raises GeometryError:
        """Flips the triangulation to Delaunay away from the paths (their
        edges are fixed meanwhile, and unmarked after).

        Raises:
            GeometryError: If a flip's update does.
        """
        self.tri.set_marked_edges(self._path_edges())
        _ = self.tri.flip_to_delaunay()
        self.tri.clear_marked_edges()

    def delaunay_refine(
        mut self,
        circumradius_thresh: Float64 = inf[.float64](),
        max_insertions: Int = -1,
        angle_bound: Float64 = 25.0,
    ) raises GeometryError:
        """Refines the triangulation away from the paths (their edges are
        fixed meanwhile, split ones staying in the paths, and unmarked
        after).

        Args:
            circumradius_thresh: The largest circumradius allowed
                (geometry-central calls it `areaThresh`; defaults to
                infinity).
            max_insertions: Stop after this many insertions, or -1 for no
                limit (defaults to -1).
            angle_bound: The smallest angle allowed, in degrees (defaults
                to 25).

        Raises:
            GeometryError: If refinement or a path update fails.
        """
        self.tri.set_marked_edges(self._path_edges())
        _ = self.tri.delaunay_refine_observed(
            AngleCircumradiusPredicate(angle_bound, circumradius_thresh),
            max_insertions,
            self._s,
        )
        self.tri.clear_marked_edges()
        self._s.paths_at_edge.sync(self.tri.mesh())
        self._s.is_marked_vertex.sync(self.tri.mesh())
        self._s.flush_pending(self.tri)

    def bezier_subdivide(mut self, n_rounds: Int) raises GeometryError:
        """Turns the network's curve into a Bezier curve of geodesic pieces
        with its marked vertices as control points, by `n_rounds` rounds of
        de Casteljau subdivision.

        The network must be one open curve.

        Args:
            n_rounds: The number of rounds.

        Raises:
            GeometryError: If the network is not a simple open curve.
        """
        var old = self._s.straighten_around_marked_vertices
        self._s.straighten_around_marked_vertices = False
        self.iterative_shorten()
        var first = self.tri.mesh().vertex(
            self._s.info(self.get_first()).halfedge
        )
        var last = self.tri.mesh().tip_vertex(
            self._s.info(self.get_last()).halfedge
        )
        self._bezier_recursive(n_rounds, first, last)
        self._s.straighten_around_marked_vertices = old

    def rewind(mut self) raises GeometryError:
        """Undoes every recorded flip and removes the paths.

        Raises:
            GeometryError: If rewinding was not enabled, or a flip cannot be
                undone.
        """
        if not self._s.support_rewinding:
            raise GeometryError(
                .state,
                "rewind() needs set_support_rewinding(True) before the flips",
            )
        for p in range(len(self._s.paths)):
            for item in self._s.paths[p].segments.items():
                self._s.paths_at_edge[
                    self.tri.mesh().edge(item.value.halfedge)
                ].clear()
        self._s.paths.clear()
        self._s.queue.clear()
        var was_deferring = self.tri._begin_deferral()
        try:
            while len(self._s.rewind_record) > 0:
                var r = self._s.rewind_record.pop()
                self.tri.flip_edge_manual(
                    r.edge, r.length, r.angle_a, r.angle_b, r.is_original, True
                )
        except err:
            self.tri._abandon_deferral(was_deferring)
            raise err^
        self.tri._end_deferral(was_deferring)

    def reinitialize_path(
        mut self, paths: List[List[Halfedge]]
    ) raises GeometryError:
        """Rewinds, then adds new paths along input halfedges.

        Args:
            paths: Each path as halfedges of the input mesh.

        Raises:
            GeometryError: As `rewind()`, if a path is empty, or a halfedge is
                not one of the input mesh (out of range or deleted).
        """
        for ref path in paths:
            for he in path:
                _check_element(
                    self.tri.input_mesh(),
                    he,
                    "FlipEdgeNetwork.reinitialize_path",
                )
        self.rewind()
        for path in paths:
            if len(path) == 0:
                raise GeometryError(
                    .state, "tried to create a path from an empty halfedge list"
                )
            var closed = self.tri.input_mesh().vertex(
                path[0]
            ) == self.tri.input_mesh().tip_vertex(path[len(path) - 1])
            var intrinsic = List[Halfedge]()
            for he in path:
                intrinsic.append(self.tri.mesh().halfedge(he.index()))
            self._s.add_path(self.tri, intrinsic, closed)

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _path_edges(self) -> EdgeData[Bool]:
        """Returns which edges a path runs along."""
        var out = EdgeData[Bool](self.tri.mesh(), False)
        for e in self.tri.mesh().edges():
            out[e] = self._s.edge_in_path(e)
        return out^

    def _polyline(
        mut self,
    ) raises GeometryError -> Tuple[List[List[SurfacePoint]], Bool]:
        """Traces the paths; whether each trace ended at its tip."""
        var out = List[List[SurfacePoint]]()
        var perfect = True
        for p in range(len(self._s.paths)):
            var hes = self._s.paths[p].get_halfedge_list()
            var line = List[SurfacePoint]()
            for he in hes:
                var trace = self.tri.trace_intrinsic_halfedge_along_input(he)
                var tip = self.tri.vertex_locations()[
                    self.tri.mesh().tip_vertex(he)
                ]
                perfect = perfect and on_same_element(
                    trace[len(trace) - 1], tip
                )
                if len(line) > 0 and on_same_element(
                    line[len(line) - 1], trace[0]
                ):
                    _ = line.pop()
                for q in trace:
                    line.append(q)
            out.append(line^)
        return (out^, perfect)

    def _segment_after(self, v: Vertex) raises GeometryError -> FlipPathSegment:
        """Returns the segment leaving a vertex (the null segment if none),
        for a simple curve."""
        ref mesh = self.tri.mesh()
        var found = FlipPathSegment.none()
        for he in mesh.outgoing_halfedges(v):
            ref stack = self._s.paths_at_edge[mesh.edge(he)]
            if len(stack) > 0:
                var s = stack[0]
                if self._s.info(s).halfedge == he:
                    if found.id != _NONE:
                        raise GeometryError(
                            .state, "multiple paths at a vertex in bezier"
                        )
                    found = s
        return found

    def _segment_before(
        self, v: Vertex
    ) raises GeometryError -> FlipPathSegment:
        """Returns the segment arriving at a vertex (the null segment if
        none), for a simple curve."""
        ref mesh = self.tri.mesh()
        var found = FlipPathSegment.none()
        for he in mesh.outgoing_halfedges(v):
            ref stack = self._s.paths_at_edge[mesh.edge(he)]
            if len(stack) > 0:
                var s = stack[0]
                if mesh.twin(self._s.info(s).halfedge) == he:
                    if found.id != _NONE:
                        raise GeometryError(
                            .state, "multiple paths at a vertex in bezier"
                        )
                    found = s
        return found

    def _bezier_recursive(
        mut self, n_rounds: Int, first_control: Vertex, last_control: Vertex
    ) raises GeometryError:
        """One round of de Casteljau subdivision between two control
        points, then each half (geometry-central's
        `bezierSubdivideRecursive`)."""
        if n_rounds == 0:
            return
        var first_active = first_control
        var last_active = last_control
        var new_midpoint: Vertex
        while True:
            var first_seg = self._segment_after(first_active)
            var last_seg = self._segment_before(last_active)
            # the regions between consecutive control points
            var starts = List[FlipPathSegment]()
            var ends = List[FlipPathSegment]()
            var lengths = List[Float64]()
            var cur = first_seg
            var region_start = cur
            var length = 0.0
            while True:
                var he = self._s.info(cur).halfedge
                length += self.tri.edge_lengths()[self.tri.mesh().edge(he)]
                if self._s.is_marked_vertex[self.tri.mesh().tip_vertex(he)]:
                    starts.append(region_start)
                    ends.append(cur)
                    lengths.append(length)
                    if cur == last_seg:
                        break
                    cur = FlipPathSegment(cur.path, self._s.info(cur).next)
                    region_start = cur
                    length = 0.0
                else:
                    cur = FlipPathSegment(cur.path, self._s.info(cur).next)
            var is_last = len(starts) == 1
            # unmark the old control points inside the active region
            if not is_last:
                for r in range(len(starts)):
                    var c = starts[r]
                    while True:
                        if c != first_seg:
                            var before = self.tri.mesh().vertex(
                                self._s.info(c).halfedge
                            )
                            self._s.is_marked_vertex[before] = False
                            var s = self._segment_after(before)
                            if s.id != _NONE:
                                self._s.add_to_queue(self.tri, s)
                        if c == ends[r]:
                            break
                        c = FlipPathSegment(c.path, self._s.info(c).next)
            # insert each region's midpoint, marked
            var new_controls = List[Vertex]()
            var use_vertex_eps = 1e-4
            for r in range(len(starts)):
                var c = starts[r]
                var half = lengths[r] * 0.5
                var running = 0.0
                while True:
                    var next_len = (
                        running
                        + self.tri.edge_lengths()[
                            self.tri.mesh().edge(self._s.info(c).halfedge)
                        ]
                    )
                    if (1.0 + use_vertex_eps) * next_len > half:
                        break
                    if c == ends[r]:
                        raise GeometryError(
                            .state, "couldn't find the segment to split"
                        )
                    running = next_len
                    c = FlipPathSegment(c.path, self._s.info(c).next)
                var he = self._s.info(c).halfedge
                var t = (half - running) / self.tri.edge_lengths()[
                    self.tri.mesh().edge(he)
                ]
                if t > 1.0 - use_vertex_eps:
                    var existing = self.tri.mesh().tip_vertex(he)
                    self._s.is_marked_vertex[existing] = True
                    new_controls.append(existing)
                else:
                    var front = self.tri.split_edge(he, t)
                    self._s.update_path_after_edge_split(
                        self.tri.mesh(), he, front
                    )
                    self._s.flush_pending(self.tri)
                    var new_control = self.tri.mesh().tip_vertex(
                        self._s.info(c).halfedge
                    )
                    self._s.is_marked_vertex[new_control] = True
                    new_controls.append(new_control)
            first_active = new_controls[0]
            last_active = new_controls[len(new_controls) - 1]
            self.iterative_shorten()
            if is_last:
                new_midpoint = new_controls[0]
                break
        self._bezier_recursive(n_rounds - 1, first_control, new_midpoint)
        self._bezier_recursive(n_rounds - 1, new_midpoint, last_control)
