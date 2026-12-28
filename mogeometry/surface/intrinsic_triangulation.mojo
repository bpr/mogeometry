# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# intrinsic_triangulation.h and .ipp, and src/surface/
# intrinsic_triangulation.cpp (commit 019669d, MIT License, Copyright (c)
# 2017-2019 Nicholas Sharp and the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Defines what every intrinsic triangulation does, and the algorithms
built on that alone.

An intrinsic triangulation is a second triangulation of the same surface
as an input mesh: its vertices are points of the input surface (at first
the input's vertices), its edges are straight paths (geodesics) across the
input's faces, and its geometry is its edge lengths. Flipping its edges
and inserting vertices changes it without moving the surface: its
intrinsic Delaunay triangulation (`flip_to_delaunay()`) gives a cotan
Laplacian with non-negative weights, and Delaunay refinement
(`delaunay_refine()`) bounds its angles from below, on any input mesh.

`IntrinsicTriangulation` is the trait both data structures conform to:
`SignpostIntrinsicTriangulation` (directions at vertices) and
`IntegerCoordinatesIntrinsicTriangulation` (how many input edges cross
each edge). A realization provides the mutations (flips, insertions,
removal), the tracing of edges between the two meshes, and the mapping of
points; the trait's default methods provide the rest: flipping to
Delaunay, refinement, circumcenter and barycenter insertion, the Delaunay
and angle queries, marked edges, sampling data between the meshes. Each
realization is an `IntrinsicGeometry` of its own mesh, and keeps its
vertex angle sums and halfedge vectors in faces and in vertices up to
date through every mutation (the other quantities are recomputed after a
mutation when required). A vertex's angle sum is fixed when the vertex is
made (the input's at an input vertex, `2 pi` or `pi` at an inserted one).

Edges on the boundary, and the marked edges (`set_marked_edges()`), are
fixed: never flipped, and a split one stays marked in both halves.

*Differences from geometry-central:*

- A triangulation copies its input into an `EdgeLengthGeometry` (the
  input mesh and its edge lengths) and works on that, so the input
  geometry need not outlive it.
- Refinement takes faces of equal area (the halves of a face split at an
  edge's midpoint) in index order: its queue compares areas truncated to
  32 bits. geometry-central's takes them in an order the last bits
  decide, so two codes diverged on a wavy grid. It removes the inserted
  vertices near a split edge in order of distance (truncated alike), then
  index; geometry-central visits them in the order of a
  `std::unordered_map`, which no other code reproduces.
- A circumcenter on an edge of its face (a right triangle's, on its
  hypotenuse: refinement makes them when it splits an isosceles face's base
  at its midpoint) is inserted on that edge, and only splitting a fixed
  edge removes the inserted vertices near it. geometry-central inserts it
  in the face, making a triangle of no area, whose layout by Heron's
  formula is off by `sqrt(eps)` of its size: on a jittered torus, edge
  lengths 1.2e-9 off after 37 insertions, and two codes then refined
  differently.
- `flip_to_delaunay()` returns the number of flips; `delaunay_refine()`
  returns the number of insertions. User callbacks on flips, insertions,
  and splits are not ported (refinement reads a log of the mutations
  instead, and `delaunay_refine_observed()` tells a `SplitObserver` of
  each split); a refinement criterion is a `RefinementPredicate` instead
  of a `std::function`.
- `min_angle_degrees_at_valid_faces()` computes the angles itself
  (geometry-central reads the corner angle cache, which it never
  requires).

Refinement keeps geometry-central's rule for small input angles: a face
with exactly one vertex between fixed edges less than 60 degrees apart is
not refined, slivers included.

Examples:

```mojo
var tri = SignpostIntrinsicTriangulation(geom)
_ = tri.flip_to_delaunay()
tri.require[Quantity.COTAN_LAPLACIAN]()
ref l = tri.cotan_laplacian()  # the intrinsic Delaunay Laplacian
_ = tri.delaunay_refine(25.0)  # no angle under 25 degrees
```
"""

from std.math import acos, inf, sqrt
from std.memory import bitcast

from mogeometry.errors import GeometryError
from mogeometry.surface.barycentric_coordinate_helpers import (
    displacement_length,
    normalize_barycentric,
)
from mogeometry.surface.base_geometry_interface import (
    GeometryLevel,
    Quantity,
    depends,
    unsafe_widen,
)
from mogeometry.surface.common_subdivision import CommonSubdivision
from mogeometry.surface.edge_length_geometry import EdgeLengthGeometry
from mogeometry.surface.halfedge_element_types import (
    Corner,
    Edge,
    EdgeData,
    Face,
    Halfedge,
    HalfedgeData,
    Vertex,
    VertexData,
)
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.mesh_graph_algorithms import (
    vertex_dijkstra_distance_within_radius,
)
from mogeometry.surface.surface_point import (
    SurfacePoint,
    SurfacePointType,
    shared_face,
)
from mogeometry.surface.trace_geodesic import (
    TraceGeodesicResult,
    TraceOptions,
    trace_geodesic,
)
from mogeometry.utilities.elementary_geometry import layout_triangle_vertex
from mogeometry.utilities.utilities import PI, clamp
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3

comptime _MAX_RECHECK_COUNT = 5
"""How many times refinement rescans the whole mesh once its queues are
empty."""


# ===----------------------------------------------------------------------=== #
# Refinement criteria
# ===----------------------------------------------------------------------=== #


trait RefinementPredicate(ImplicitlyCopyable):
    """Decides which faces Delaunay refinement splits."""

    def should_refine[
        T: IntrinsicTriangulation
    ](self, tri: T, f: Face) raises GeometryError -> Bool:
        """Returns whether a face should get its circumcenter inserted.

        Refinement ends when it is false at every face, so it must become
        false once faces are small or well shaped enough.

        Parameters:
            T: The triangulation's type.

        Args:
            tri: The triangulation.
            f: A face of it.

        Returns:
            True to refine the face.

        Raises:
            GeometryError: On failure.
        """
        ...


@fieldwise_init
struct AngleCircumradiusPredicate(RefinementPredicate):
    """Selects faces with an angle below a threshold or a circumradius
    above one: geometry-central's default refinement criterion.

    A face is left alone where it cannot get better: an angle at a vertex
    of degree one, or between two fixed edges; a face with exactly one
    needle vertex (whose angle between fixed edges is under 60 degrees);
    and a face inside an input face with an angle sum under 60 degrees.
    """

    var angle_thresh_degrees: Float64
    """The smallest angle allowed, in degrees (over 30 may not
    terminate)."""
    var circumradius_thresh: Float64
    """The largest circumradius allowed."""

    def should_refine[
        T: IntrinsicTriangulation
    ](self, tri: T, f: Face) raises GeometryError -> Bool:
        """Returns whether a face has a small angle or a large circumradius
        that refinement can improve.

        Parameters:
            T: The triangulation's type.

        Args:
            tri: The triangulation.
            f: A face of it.

        Returns:
            True to refine the face.

        Raises:
            GeometryError: If the input geometry's angle sums are missing.
        """
        ref mesh = tri.mesh()
        var n_needle = 0
        for he in mesh.adjacent_halfedges(f):
            var angle_sum = 0.0
            var cur = he
            while True:
                angle_sum += tri.corner_angle(mesh.corner(cur))
                cur = mesh.twin(mesh.next(mesh.next(cur)))
                if cur == he or tri.is_fixed(mesh.edge(cur)):
                    break
            if cur != he and not tri.is_fixed(mesh.edge(he)):
                cur = he
                while True:
                    cur = mesh.next(mesh.twin(cur))
                    angle_sum += tri.corner_angle(mesh.corner(cur))
                    if tri.is_fixed(mesh.edge(cur)):
                        break
            if angle_sum < PI / 3.0:
                n_needle += 1
        if n_needle == 1:
            return False

        var input_face = tri.get_parent_face(f)
        if input_face != Face():
            ref input = tri.input_geometry()
            ref input_mesh = input.mesh()
            for v in input_mesh.adjacent_vertices(input_face):
                if input.vertex_angle_sums()[v] < PI / 3.0:
                    return False

        var needs_length = tri.face_circumradius(f) > self.circumradius_thresh
        var angle_thresh = self.angle_thresh_degrees * PI / 180.0
        var needs_angle = False
        for he in mesh.adjacent_halfedges(f):
            if tri.corner_angle(mesh.corner(he)) < angle_thresh:
                # a vertex of degree one: nothing makes its angle larger
                if mesh.next(mesh.next(he)) == mesh.twin(he):
                    continue
                # a corner between fixed edges stays
                if tri.is_fixed(mesh.edge(he)) and tri.is_fixed(
                    mesh.edge(mesh.prev_orbit_face(he))
                ):
                    continue
                needs_angle = True
        return needs_angle or needs_length


trait SplitObserver:
    """Is told of each edge refinement splits, right after the split
    (geometry-central's edge split callbacks)."""

    def on_split[
        T: IntrinsicTriangulation
    ](
        mut self, tri: T, old_edge: Edge, front: Halfedge, back: Halfedge
    ) raises GeometryError:
        """Handles a split.

        Parameters:
            T: The triangulation's type.

        Args:
            tri: The triangulation, just after the split.
            old_edge: The split edge (its index is now one of the halves).
            front: The halfedge from the new vertex toward the tip of the
                old edge's first halfedge.
            back: The halfedge from the new vertex toward its tail.

        Raises:
            GeometryError: On failure.
        """
        ...


@fieldwise_init
struct _NoObserver(SplitObserver):
    """Ignores splits."""

    def on_split[
        T: IntrinsicTriangulation
    ](
        mut self, tri: T, old_edge: Edge, front: Halfedge, back: Halfedge
    ) raises GeometryError:
        """Does nothing."""
        pass


@fieldwise_init
struct _NoRefinement(RefinementPredicate):
    """Refines nothing (for mutations outside refinement)."""

    def should_refine[
        T: IntrinsicTriangulation
    ](self, tri: T, f: Face) raises GeometryError -> Bool:
        """Returns False."""
        return False


# ===----------------------------------------------------------------------=== #
# Refinement queues
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _Entry(ImplicitlyCopyable):
    """A face queued for refinement: geometry-central's tuple (weight,
    area, face), the largest first, the weight and area truncated
    (`_key()`)."""

    var weight: Float64
    """Infinity for a face with a fixed edge, else its area (truncated)."""
    var key: Float64
    """Its area, truncated."""
    var face: Int
    """Its index."""
    var area: Float64
    """Its area when queued (stale if the face changed since)."""


def _key(x: Float64) -> Float64:
    """Returns a non-negative value with its 20 low mantissa bits cleared
    (a relative granularity of 2^-32), so values equal but for rounding
    order as equal (40 bits were too fine: after a hundred dependent
    insertions two codes' areas differ by 1.4e-12, and the halves of a
    split face fell in different buckets)."""
    var b = bitcast[.uint64](x)
    return bitcast[.float64](b & ~UInt64(0xFFFFF))


def _pops_before(a: _Entry, b: _Entry) -> Bool:
    """Returns whether `a` is larger than `b` (lexicographically)."""
    if a.weight != b.weight:
        return a.weight > b.weight
    if a.key != b.key:
        return a.key > b.key
    return a.face > b.face


struct _RefineQueues(Movable):
    """Holds refinement's queues: edges to test for the Delaunay
    criterion (first in, first out) and faces to refine (a heap, the
    largest first)."""

    var edges: List[Edge]
    """The edge queue; entries before `head` are done."""
    var head: Int
    """The next edge to take."""
    var in_queue: EdgeData[Bool]
    """Whether each edge is in the edge queue."""
    var heap: List[_Entry]
    """The face heap."""
    var n_flips: Int
    """The flips made."""

    def __init__(out self, mesh: ManifoldSurfaceMesh):
        """Makes empty queues for a mesh."""
        self.edges = List[Edge]()
        self.head = 0
        self.in_queue = EdgeData[Bool](mesh, False)
        self.heap = List[_Entry]()
        self.n_flips = 0

    def has_edges(self) -> Bool:
        """Returns whether the edge queue has entries."""
        return self.head < len(self.edges)

    def push_edge(
        mut self, mesh: ManifoldSurfaceMesh, e: Edge
    ) raises GeometryError:
        """Queues an edge unless it is queued."""
        self.in_queue.sync(mesh)
        if not self.in_queue[e]:
            self.edges.append(e)
            self.in_queue[e] = True

    def pop_edge(mut self) -> Edge:
        """Takes the next edge (the caller clears its flag)."""
        var e = self.edges[self.head]
        self.head += 1
        if self.head == len(self.edges):
            self.edges.clear()
            self.head = 0
        return e

    def push_face(mut self, entry: _Entry):
        """Queues a face."""
        self.heap.append(entry)
        var hole = len(self.heap) - 1
        while hole > 0:
            var parent = (hole - 1) // 2
            if not _pops_before(entry, self.heap[parent]):
                break
            self.heap[hole] = self.heap[parent]
            hole = parent
        self.heap[hole] = entry

    def pop_face(mut self) -> _Entry:
        """Takes the largest face."""
        var top = self.heap[0]
        var last = self.heap.pop()
        var n = len(self.heap)
        if n > 0:
            var hole = 0
            while True:
                var child = 2 * hole + 1
                if child >= n:
                    break
                if child + 1 < n and _pops_before(
                    self.heap[child + 1], self.heap[child]
                ):
                    child += 1
                if not _pops_before(self.heap[child], last):
                    break
                self.heap[hole] = self.heap[child]
                hole = child
            self.heap[hole] = last
        return top


@fieldwise_init
struct _Diamond(ImplicitlyCopyable):
    """The four vertices of the two triangles beside an edge, laid out in
    the plane (geometry-central's `layoutDiamond`): the edge's halfedge
    runs from `p2` to `p0`, the others counterclockwise, `p3` at the
    origin and `p0` on the x axis."""

    var p0: Vector2
    """The halfedge's tip."""
    var p1: Vector2
    """The vertex opposite in the halfedge's face."""
    var p2: Vector2
    """The halfedge's tail."""
    var p3: Vector2
    """The vertex opposite in the twin's face."""


@fieldwise_init
struct _Corners(ImplicitlyCopyable):
    """A triangle's three vertices in the plane."""

    var a: Vector2
    """The first."""
    var b: Vector2
    """The second."""
    var c: Vector2
    """The third."""

    def __getitem__(self, i: Int) -> Vector2:
        """Returns vertex `i` (0, 1, or 2)."""
        if i == 0:
            return self.a
        if i == 1:
            return self.b
        return self.c


@fieldwise_init
struct _Split(ImplicitlyCopyable):
    """The two halves of a split edge, as halfedges leaving the new
    vertex."""

    var front: Halfedge
    """Toward the old halfedge's tip."""
    var back: Halfedge
    """Toward its tail."""


# ===----------------------------------------------------------------------=== #
# Shared state
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _Event(Copyable, Movable):
    """A mutation, logged for refinement: a flip (with the two faces and
    the four edges around the edge just after it) or a split (the two
    halves)."""

    var is_split: Bool
    """A split rather than a flip."""
    var faces: List[Face]
    """A flip's two faces."""
    var edges: List[Edge]
    """The four edges around a flipped edge."""
    var front: Halfedge
    """A split's halfedge from the new vertex toward the old tip."""
    var back: Halfedge
    """Toward the old tail."""
    var edge: Edge
    """The split edge (its index is now one of the halves)."""


struct _TriangulationCore(Copyable, Movable):
    """Holds what every intrinsic triangulation keeps beside its mesh and
    geometry cache."""

    var input: EdgeLengthGeometry
    """A copy of the input mesh and its edge lengths, with its vertex angle
    sums and halfedge vectors required."""
    var vertex_locations: VertexData[SurfacePoint]
    """Each vertex's location on the input mesh."""
    var marked_edges: Optional[EdgeData[Bool]]
    """The marked edges, if any were set."""
    var triangle_test_eps: Float64
    """The tolerance of the Delaunay test (on cotan weights) and of the
    flip test (relative to the diamond's area)."""
    var events: Optional[List[_Event]]
    """The mutations since the last look, while refinement logs them."""
    var deferring: Bool
    """Whether a batch of mutations is running: until it ends, a mutation
    drops the quantities it does not maintain without recomputing them."""

    def __init__(
        out self, var input: EdgeLengthGeometry, mesh: ManifoldSurfaceMesh
    ):
        """Starts the state of a triangulation that copies its input."""
        self.input = input^
        self.vertex_locations = VertexData[SurfacePoint](mesh, SurfacePoint())
        self.marked_edges = None
        self.triangle_test_eps = 1e-6
        self.events = None
        self.deferring = False


# ===----------------------------------------------------------------------=== #
# IntrinsicTriangulation
# ===----------------------------------------------------------------------=== #


trait IntrinsicTriangulation(IntrinsicGeometry):
    """Represents an intrinsic triangulation atop an input mesh:
    geometry-central's `IntrinsicTriangulation`.

    A realization implements the `IntrinsicGeometry` methods, `_core()`,
    the mutations, the tracing, and the point mapping; the default methods
    do the rest (see the module doc string).
    """

    # ===------------------------------------------------------------------=== #
    # Implemented by each realization
    # ===------------------------------------------------------------------=== #

    def _core(ref self) -> ref[self] _TriangulationCore:
        """Returns the shared state.

        Returns:
            A reference to it.
        """
        ...

    def _sync_all(mut self) raises GeometryError:
        """Syncs every container to the mesh after it grew.

        Raises:
            GeometryError: If `MeshData.sync()` does.
        """
        ...

    def common_subdivision_copy(
        mut self,
    ) raises GeometryError -> CommonSubdivision:
        """Returns a copy of the common subdivision of the input mesh (`A`)
        and the triangulation (`B`) (each realization's
        `common_subdivision()` returns a reference to it).

        Returns:
            The subdivision.

        Raises:
            GeometryError: If building it fails.
        """
        ...

    def check_edge_original(self, e: Edge) -> Bool:
        """Returns whether an edge is an input edge, unflipped and unsplit.

        Args:
            e: An edge.

        Returns:
            True if the triangulation knows it is.
        """
        ...

    def flip_edge_if_not_delaunay(
        mut self, e: Edge
    ) raises GeometryError -> Bool:
        """Flips an edge if it is not intrinsically Delaunay.

        Args:
            e: An edge.

        Returns:
            Whether it was flipped (not if it is fixed or Delaunay, or the
            flip is not possible).

        Raises:
            GeometryError: If updating the triangulation does.
        """
        ...

    def flip_edge_if_possible(mut self, e: Edge) raises GeometryError -> Bool:
        """Flips an edge if the two triangles beside it form a convex
        quadrilateral.

        Args:
            e: An edge.

        Returns:
            Whether it was flipped.

        Raises:
            GeometryError: If updating the triangulation does.
        """
        ...

    def insert_vertex(
        mut self, point: SurfacePoint
    ) raises GeometryError -> Vertex:
        """Inserts a vertex at a point of the triangulation, in a face or
        on an edge.

        Args:
            point: The point.

        Returns:
            The new vertex.

        Raises:
            GeometryError: If the point is at a vertex, or placing it fails.
        """
        ...

    def split_edge(
        mut self, he: Halfedge, t: Float64
    ) raises GeometryError -> Halfedge:
        """Splits an edge at a point along a halfedge.

        Args:
            he: A halfedge.
            t: Where along it, from 0 at its tail to 1 at its tip.

        Returns:
            The halfedge leaving the new vertex toward the tip of the
            edge's first halfedge.

        Raises:
            GeometryError: If placing the vertex fails.
        """
        ...

    def remove_inserted_vertex(
        mut self, v: Vertex
    ) raises GeometryError -> Face:
        """Removes an inserted vertex, flipping edges at it until it has
        three, then merging its faces.

        Args:
            v: A vertex.

        Returns:
            The merged face, or the null `Face()` if it was not removed.

        Raises:
            GeometryError: If updating the triangulation does.
        """
        ...

    def trace_intrinsic_halfedge_along_input(
        mut self, he: Halfedge, trim_end: Bool = True
    ) raises GeometryError -> List[SurfacePoint]:
        """Traces a halfedge of the triangulation across the input mesh.

        Args:
            he: A halfedge of the triangulation.
            trim_end: Whether to end exactly at an input vertex tip
                (defaults to True).

        Returns:
            The path on the input mesh: the start, each edge crossing,
            the end.

        Raises:
            GeometryError: If the trace does.
        """
        ...

    def trace_input_halfedge_along_intrinsic(
        mut self, input_he: Halfedge, trim_end: Bool = True
    ) raises GeometryError -> List[SurfacePoint]:
        """Traces a halfedge of the input mesh across the triangulation.

        Args:
            input_he: A halfedge of the input mesh.
            trim_end: Whether to end exactly at the tip (defaults to
                True).

        Returns:
            The path on the triangulation.

        Raises:
            GeometryError: If the trace does.
        """
        ...

    def equivalent_point_on_input(
        mut self, point_on_intrinsic: SurfacePoint
    ) raises GeometryError -> SurfacePoint:
        """Returns the point of the input at a point of the triangulation.

        Args:
            point_on_intrinsic: A point of the triangulation.

        Returns:
            The same point of the surface, on the input mesh.

        Raises:
            GeometryError: If finding it fails.
        """
        ...

    # ===------------------------------------------------------------------=== #
    # Accessors
    # ===------------------------------------------------------------------=== #

    def input_geometry[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] EdgeLengthGeometry:
        """Returns the input: a copy of the input mesh and its edge
        lengths, with its vertex angle sums and halfedge vectors required.

        Parameters:
            origin: The triangulation's origin.

        Returns:
            A reference to it.
        """
        return unsafe_widen[origin](self._core().input)

    def input_mesh[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] ManifoldSurfaceMesh:
        """Returns the input mesh.

        Parameters:
            origin: The triangulation's origin.

        Returns:
            A reference to it.
        """
        return unsafe_widen[origin](self._core().input.mesh())

    def vertex_locations[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] VertexData[SurfacePoint]:
        """Returns each vertex's location on the input mesh.

        Parameters:
            origin: The triangulation's origin.

        Returns:
            A reference to the locations.
        """
        return unsafe_widen[origin](self._core().vertex_locations)

    def triangle_test_eps(self) -> Float64:
        """Returns the tolerance of the Delaunay test (on cotan weights) and
        of the flip test (relative to the diamond's area): 1e-6 unless set.

        Returns:
            The tolerance.
        """
        return self._core().triangle_test_eps

    def set_triangle_test_eps(mut self, eps: Float64):
        """Sets the tolerance of the Delaunay and flip tests.

        Args:
            eps: The tolerance.
        """
        self._core().triangle_test_eps = eps

    # ===------------------------------------------------------------------=== #
    # Marked edges, immediates, and queries
    # ===------------------------------------------------------------------=== #

    def set_marked_edges(mut self, marked: EdgeData[Bool]) raises GeometryError:
        """Marks edges, which are then fixed: never flipped, and split into
        two marked halves.

        Args:
            marked: True at each edge to mark (built on `mesh()`).

        Raises:
            GeometryError: If `marked` belongs to another mesh.
        """
        var m = marked.copy()
        m.sync(self.mesh())
        m.set_default(False)
        self._core().marked_edges = m^

    def clear_marked_edges(mut self):
        """Unmarks every edge."""
        self._core().marked_edges = None

    def has_marked_edges(self) -> Bool:
        """Returns whether marked edges were set.

        Returns:
            True after `set_marked_edges()`.
        """
        return Bool(self._core().marked_edges)

    def marked_edges(self) raises GeometryError -> EdgeData[Bool]:
        """Returns the marked edges (all false if none were set).

        Returns:
            A copy of the flags.

        Raises:
            GeometryError: If `MeshData.sync()` does.
        """
        if case .some(ref marked) = self._core().marked_edges:
            return marked.copy()
        return EdgeData[Bool](self.mesh(), False)

    def is_fixed(self, e: Edge) -> Bool:
        """Returns whether an edge is fixed: on the boundary or marked.

        Args:
            e: An edge.

        Returns:
            True if it may not be flipped.
        """
        if self.mesh().is_boundary(e):
            return True
        if case .some(ref marked) = self._core().marked_edges:
            return marked[e]
        return False

    def is_on_fixed_edge(self, v: Vertex) -> Bool:
        """Returns whether a vertex is on a fixed edge.

        Args:
            v: A vertex.

        Returns:
            True if an edge at it is on the boundary or marked.
        """
        for e in self.mesh().adjacent_edges(v):
            if self.is_fixed(e):
                return True
        return False

    # ===------------------------------------------------------------------=== #
    # Immediates
    # ===------------------------------------------------------------------=== #

    def face_area(self, f: Face) -> Float64:
        """Returns a face's area from its edge lengths (Heron's formula).

        Args:
            f: A face.

        Returns:
            Its area.
        """
        var he = self.mesh().halfedge(f)
        var a = self._length(he)
        he = self.mesh().next(he)
        var b = self._length(he)
        he = self.mesh().next(he)
        var c = self._length(he)
        var s = (a + b + c) / 2.0
        var arg = s * (s - a) * (s - b) * (s - c)
        return sqrt(arg if 0.0 < arg else 0.0)

    def corner_angle(self, c: Corner) -> Float64:
        """Returns a corner's angle from the edge lengths.

        This is also geometry-central's `getCornerAngle`.

        Args:
            c: A corner.

        Returns:
            Its angle, in radians.
        """
        var he_a = self.mesh().halfedge(c)
        var he_opp = self.mesh().next(he_a)
        var he_b = self.mesh().next(he_opp)
        var l_opp = self._length(he_opp)
        var l_a = self._length(he_a)
        var l_b = self._length(he_b)
        var q = (l_a * l_a + l_b * l_b - l_opp * l_opp) / (2.0 * l_a * l_b)
        return acos(clamp(q, -1.0, 1.0))

    def halfedge_cotan_weight(self, h: Halfedge) -> Float64:
        """Returns half the cotangent of the angle opposite a halfedge.

        Args:
            h: A halfedge.

        Returns:
            Its cotan weight, zero if it is exterior.
        """
        if not self.mesh().is_interior(h):
            return 0.0
        var he = h
        var l_ij = self._length(he)
        he = self.mesh().next(he)
        var l_jk = self._length(he)
        he = self.mesh().next(he)
        var l_ki = self._length(he)
        he = self.mesh().next(he)
        var area = self.face_area(self.mesh().face(he))
        var cot = (-l_ij * l_ij + l_jk * l_jk + l_ki * l_ki) / (4.0 * area)
        return cot / 2

    def edge_cotan_weight(self, e: Edge) -> Float64:
        """Returns the sum of an edge's halfedge cotan weights.

        Args:
            e: An edge.

        Returns:
            Its cotan weight.
        """
        var s = 0.0
        for h in self.mesh().adjacent_interior_halfedges(e):
            s += self.halfedge_cotan_weight(h)
        return s

    def face_circumradius(self, f: Face) -> Float64:
        """Returns the radius of a face's circumscribed circle.

        Args:
            f: A face.

        Returns:
            Its circumradius.
        """
        var he = self.mesh().halfedge(f)
        var a = self._length(he)
        he = self.mesh().next(he)
        var b = self._length(he)
        he = self.mesh().next(he)
        var c = self._length(he)
        return a * b * c / (4.0 * self.face_area(f))

    def shortest_edge(self, f: Face) -> Float64:
        """Returns the length of a face's shortest edge.

        Args:
            f: A face.

        Returns:
            The smallest of its three edge lengths.
        """
        var he = self.mesh().halfedge(f)
        var a = self._length(he)
        he = self.mesh().next(he)
        var b = self._length(he)
        he = self.mesh().next(he)
        var c = self._length(he)
        return min(min(a, b), c)

    # ===------------------------------------------------------------------=== #
    # Queries
    # ===------------------------------------------------------------------=== #

    def is_delaunay(self) -> Bool:
        """Returns whether every edge is intrinsically Delaunay (fixed
        edges count as Delaunay).

        Returns:
            True if no edge's cotan weight is below `-triangle_test_eps`.
        """
        for e in self.mesh().edges():
            if not self.is_delaunay(e):
                return False
        return True

    def is_delaunay(self, e: Edge) -> Bool:
        """Returns whether an edge is intrinsically Delaunay.

        Args:
            e: An edge.

        Returns:
            True if it is fixed or its cotan weight is at least
            `-triangle_test_eps`.
        """
        return self.is_fixed(e) or not (
            self.edge_cotan_weight(e) < -self._core().triangle_test_eps
        )

    def min_angle_degrees(self) -> Float64:
        """Returns the smallest corner angle.

        Returns:
            The angle, in degrees.
        """
        var smallest = inf[.float64]()
        for c in self.mesh().corners():
            smallest = min(smallest, self.corner_angle(c))
        return smallest * 180.0 / PI

    def min_angle_degrees_at_valid_faces(
        self, min_angle_sum: Float64
    ) raises GeometryError -> Float64:
        """Returns the smallest corner angle among the faces refinement can
        improve: those whose vertices' angle sums, and whose input face's
        vertices' angle sums (if the face is inside one), are all at least
        `min_angle_sum` degrees.

        Args:
            min_angle_sum: The smallest angle sum, in degrees.

        Returns:
            The angle, in degrees (`10 * 180 / pi` if no face counts).

        Raises:
            GeometryError: If the input's angle sums are missing.
        """
        var smallest = 10.0
        ref sums = self.vertex_angle_sums()
        ref input_mesh = self._core().input.mesh()
        ref input_sums = self._core().input.vertex_angle_sums()
        for f in self.mesh().faces():
            var valid = True
            for v in self.mesh().adjacent_vertices(f):
                if sums[v] * 180.0 < PI * min_angle_sum:
                    valid = False
            var parent = self.get_parent_face(f)
            if valid and parent != Face():
                for v in input_mesh.adjacent_vertices(parent):
                    if input_sums[v] * 180.0 < PI * min_angle_sum:
                        valid = False
            if not valid:
                continue
            for c in self.mesh().adjacent_corners(f):
                smallest = min(smallest, self.corner_angle(c))
        return smallest * 180.0 / PI

    def get_parent_face(self, f: Face) -> Face:
        """Returns the input face a face lies in, if it is sure to: found
        from a vertex located in a face, or else on an edge.

        Args:
            f: A face of the triangulation.

        Returns:
            The input face, or the null `Face()` if no vertex of `f` is
            inside an input face or edge, or the others are not on it.
        """
        ref input_mesh = self._core().input.mesh()
        # a vertex inside an input face
        for v in self.mesh().adjacent_vertices(f):
            ref p = self._core().vertex_locations[v]
            if p.type == SurfacePointType.FACE:
                for w in self.mesh().adjacent_vertices(f):
                    if not _compatible(
                        input_mesh, self._core().vertex_locations[w], p.face
                    ):
                        return Face()
                return p.face
        # a vertex on an input edge
        for v in self.mesh().adjacent_vertices(f):
            ref p = self._core().vertex_locations[v]
            if p.type == SurfacePointType.EDGE:
                var h = input_mesh.halfedge(p.edge)
                var f1 = input_mesh.face(h)
                var f2 = input_mesh.face(input_mesh.twin(h))
                var ok1 = input_mesh.is_interior(h)
                var ok2 = input_mesh.is_interior(input_mesh.twin(h))
                for w in self.mesh().adjacent_vertices(f):
                    ok1 = ok1 and _compatible(
                        input_mesh, self._core().vertex_locations[w], f1
                    )
                    ok2 = ok2 and _compatible(
                        input_mesh, self._core().vertex_locations[w], f2
                    )
                return f1 if ok1 else (f2 if ok2 else Face())
        return Face()

    def trace_all_intrinsic_edges_along_input(
        mut self,
    ) raises GeometryError -> EdgeData[List[SurfacePoint]]:
        """Traces every edge of the triangulation across the input mesh,
        along its first halfedge (`trace_intrinsic_halfedge_along_input()`).

        Returns:
            Each edge's path.

        Raises:
            GeometryError: If a trace does.
        """
        var out = EdgeData[List[SurfacePoint]](
            self.mesh(), List[SurfacePoint]()
        )
        for e in self.mesh().edges():
            out[e] = self.trace_intrinsic_halfedge_along_input(
                self.mesh().halfedge(e)
            )
        return out^

    def trace_all_input_edges_along_intrinsic(
        mut self,
    ) raises GeometryError -> EdgeData[List[SurfacePoint]]:
        """Traces every input edge across the triangulation, along its
        first halfedge (`trace_input_halfedge_along_intrinsic()`).

        Returns:
            Each input edge's path (on the input mesh's edges).

        Raises:
            GeometryError: If a trace does.
        """
        var out = EdgeData[List[SurfacePoint]](
            self._core().input.mesh(), List[SurfacePoint]()
        )
        var edges = List[Edge]()
        for e in self._core().input.mesh().edges():
            edges.append(e)
        for e in edges:
            out[e] = self.trace_input_halfedge_along_intrinsic(
                self._core().input.mesh().halfedge(e)
            )
        return out^

    def recover_trace_t_values(
        self, trace: List[SurfacePoint]
    ) raises GeometryError -> List[Float64]:
        """Returns where each point of a path on the input mesh is along
        it, from 0 at the start to 1 at the end, by length.

        Args:
            trace: A path on the input mesh, consecutive points in a
                common face (as traced).

        Returns:
            Each point's fraction of the path's length.

        Raises:
            GeometryError: If two consecutive points share no face.
        """
        ref input_mesh = self._core().input.mesh()
        ref lengths = self._core().input.edge_lengths()
        var t = List[Float64](length=len(trace), fill=0.0)
        for i in range(len(trace) - 1):
            var f = shared_face(input_mesh, trace[i], trace[i + 1])
            if f == Face():
                raise GeometryError(
                    .index, "recover_trace_t_values: points share no face"
                )
            var prev = trace[i].in_face(input_mesh, f)
            var next = trace[i + 1].in_face(input_mesh, f)
            var h = input_mesh.halfedge(f)
            var triangle_lengths = Vector3(
                lengths[input_mesh.edge(input_mesh.next(h))],
                lengths[input_mesh.edge(input_mesh.next(input_mesh.next(h)))],
                lengths[input_mesh.edge(h)],
            )
            var disp = next.face_coords - prev.face_coords
            t[i + 1] = t[i] + displacement_length(disp, triangle_lengths)
        var total = t[len(t) - 1]
        for i in range(len(t)):
            t[i] /= total
        return t^

    # Points and data on both meshes.

    def sample_from_input(
        self, data_on_input: VertexData[Float64]
    ) -> VertexData[Float64]:
        """Interpolates values at the input's vertices to the
        triangulation's vertices.

        Args:
            data_on_input: A value at each input vertex.

        Returns:
            The value at each vertex of the triangulation.
        """
        var out = VertexData[Float64](self.mesh(), 0.0)
        for v in self.mesh().vertices():
            out[v] = (
                self._core()
                .vertex_locations[v]
                .interpolate(self._core().input.mesh(), data_on_input)
            )
        return out^

    def sample_from_input(
        self, data_on_input: VertexData[Vector3]
    ) -> VertexData[Vector3]:
        """Interpolates vectors at the input's vertices (positions, say) to
        the triangulation's vertices.

        Args:
            data_on_input: A vector at each input vertex.

        Returns:
            The vector at each vertex of the triangulation.
        """
        var out = VertexData[Vector3](self.mesh(), Vector3.zero())
        for v in self.mesh().vertices():
            out[v] = (
                self._core()
                .vertex_locations[v]
                .interpolate(self._core().input.mesh(), data_on_input)
            )
        return out^

    def restrict_to_input[
        T: Copyable & Deinitable
    ](self, data_on_intrinsic: VertexData[T], fill: T) -> VertexData[T]:
        """Returns the values at the vertices that are input vertices, on
        the input mesh.

        Parameters:
            T: The value type.

        Args:
            data_on_intrinsic: A value at each vertex of the
                triangulation.
            fill: The value at input vertices the triangulation lacks
                (none: input vertices are never removed).

        Returns:
            The value at each input vertex.
        """
        var out = VertexData[T](self._core().input.mesh(), fill)
        for v in self.mesh().vertices():
            ref p = self._core().vertex_locations[v]
            if p.type == SurfacePointType.VERTEX:
                out[p.vertex] = data_on_intrinsic[v].copy()
        return out^

    # ===------------------------------------------------------------------=== #
    # High-level mutators
    # ===------------------------------------------------------------------=== #

    # ===------------------------------------------------------------------=== #
    # High-level mutators
    # ===------------------------------------------------------------------=== #

    def flip_to_delaunay(mut self) raises GeometryError -> Int:
        """Flips edges until every edge is intrinsically Delaunay.

        Returns:
            The number of flips.

        Raises:
            GeometryError: If a flip's update does.
        """
        var q = _RefineQueues(self.mesh())
        for e in self.mesh().edges():
            q.push_edge(self.mesh(), e)
        var n_flips = 0
        var was_deferring = self._begin_deferral()
        try:
            while q.has_edges():
                var e = q.pop_edge()
                q.in_queue[e] = False
                if not self.flip_edge_if_not_delaunay(e):
                    continue
                n_flips += 1
                self._queue_neighbor_edges(e, q)
        except err:
            self._abandon_deferral(was_deferring)
            raise err^
        self._end_deferral(was_deferring)
        return n_flips

    def delaunay_refine(
        mut self,
        angle_thresh_degrees: Float64 = 25.0,
        circumradius_thresh: Float64 = inf[.float64](),
        max_insertions: Int = -1,
    ) raises GeometryError -> Int:
        """Inserts circumcenters and flips until the triangulation is
        Delaunay, with no angle under a threshold and no circumradius over
        one (Chew's second algorithm, intrinsically).

        Angles that cannot improve are allowed (see
        `AngleCircumradiusPredicate`).

        Args:
            angle_thresh_degrees: The smallest angle allowed, in degrees
                (defaults to 25; over 30 may not terminate).
            circumradius_thresh: The largest circumradius allowed
                (defaults to infinity).
            max_insertions: Stop after this many insertions, or -1 for no
                limit (defaults to -1).

        Returns:
            The number of insertions.

        Raises:
            GeometryError: If an insertion's trace fails.
        """
        return self.delaunay_refine(
            AngleCircumradiusPredicate(
                angle_thresh_degrees, circumradius_thresh
            ),
            max_insertions,
        )

    def delaunay_refine(
        mut self,
        should_refine: Some[RefinementPredicate],
        max_insertions: Int = -1,
    ) raises GeometryError -> Int:
        """Inserts circumcenters and flips until the triangulation is
        Delaunay and no face satisfies a predicate.

        The largest faces are refined first (those with a fixed edge
        before any). A circumcenter beyond a fixed edge is replaced by the
        edge's midpoint, and inserted vertices near it (within twice the
        larger half, along edges) are removed.

        Args:
            should_refine: Which faces to refine; it must eventually be
                false everywhere, or `max_insertions` must stop it.
            max_insertions: Stop after this many insertions, or -1 for no
                limit (defaults to -1).

        Returns:
            The number of insertions.

        Raises:
            GeometryError: If an insertion's trace fails.
        """
        var observer = _NoObserver()
        return self.delaunay_refine_observed(
            should_refine, max_insertions, observer
        )

    def delaunay_refine_observed(
        mut self,
        should_refine: Some[RefinementPredicate],
        max_insertions: Int,
        mut observer: Some[SplitObserver],
    ) raises GeometryError -> Int:
        """Refines as `delaunay_refine()`, telling an observer of each edge
        split right after it (before the vertices near it are removed).

        Args:
            should_refine: Which faces to refine.
            max_insertions: Stop after this many insertions, or -1 for no
                limit.
            observer: Told of each split.

        Returns:
            The number of insertions.

        Raises:
            GeometryError: If an insertion's trace, or the observer, fails.
        """
        var q = _RefineQueues(self.mesh())
        for e in self.mesh().edges():
            q.push_edge(self.mesh(), e)
        for f in self.mesh().faces():
            if should_refine.should_refine(self, f):
                q.push_face(self._entry(f))
        self._core().events = List[_Event]()
        var n_insertions: Int
        var was_deferring = self._begin_deferral()
        try:
            n_insertions = self._refine(
                q, should_refine, max_insertions, observer
            )
        except err:
            self._core().events = None
            self._abandon_deferral(was_deferring)
            raise err^
        self._core().events = None
        self._end_deferral(was_deferring)
        return n_insertions

    def _refine(
        mut self,
        mut q: _RefineQueues,
        should_refine: Some[RefinementPredicate],
        max_insertions: Int,
        mut observer: Some[SplitObserver],
    ) raises GeometryError -> Int:
        """Runs refinement from its initial queues."""
        var recheck = 0
        var n_insertions = 0
        while True:
            self._flip_from_queue(q, should_refine)
            if max_insertions >= 0 and n_insertions == max_insertions:
                break
            if len(q.heap) > 0:
                var top = q.pop_face()
                var f = self.mesh().face(top.face)
                # skip faces changed since they were queued, or now fine
                if (
                    not self.mesh().is_dead(f)
                    and top.area == self.face_area(f)
                    and should_refine.should_refine(self, f)
                ):
                    var new_vertex = self._insert_circumcenter_refining(
                        f, q, should_refine, observer
                    )
                    n_insertions += 1
                    var faces = List[Face]()
                    for nf in self.mesh().adjacent_faces(new_vertex):
                        faces.append(nf)
                    for nf in faces:
                        if should_refine.should_refine(self, nf):
                            q.push_face(self._entry(nf))
                        for ne in self.mesh().adjacent_edges(nf):
                            q.push_edge(self.mesh(), ne)
            elif recheck < _MAX_RECHECK_COUNT:
                # rounding may have hidden a face or edge: rescan
                recheck += 1
                var any_found = False
                if not q.has_edges() and len(q.heap) == 0:
                    for f in self.mesh().faces():
                        if should_refine.should_refine(self, f):
                            q.push_face(self._entry(f))
                            any_found = True
                    for e in self.mesh().edges():
                        if not self.is_delaunay(e):
                            q.in_queue.sync(self.mesh())
                            q.edges.append(e)
                            q.in_queue[e] = True
                            any_found = True
                if not any_found:
                    break
            if not (
                q.has_edges() or len(q.heap) > 0 or recheck < _MAX_RECHECK_COUNT
            ):
                break
        return n_insertions

    def insert_circumcenter(mut self, f: Face) raises GeometryError -> Vertex:
        """Inserts a vertex at a face's circumcenter, traced from its
        barycenter; if a fixed edge is in the way, at that edge's midpoint
        instead.

        Args:
            f: A face.

        Returns:
            The new vertex.

        Raises:
            GeometryError: If the trace or the insertion does.
        """
        return self.insert_vertex(self._circumcenter_target(f))

    def insert_barycenter(mut self, f: Face) raises GeometryError -> Vertex:
        """Inserts a vertex at a face's barycenter.

        Args:
            f: A face.

        Returns:
            The new vertex.

        Raises:
            GeometryError: If the insertion does.
        """
        return self.insert_vertex(SurfacePoint(f, Vector3.constant(1.0 / 3.0)))

    # ===------------------------------------------------------------------=== #
    # Helpers for realizations
    # ===------------------------------------------------------------------=== #

    def _length(self, h: Halfedge) -> Float64:
        """Returns the length of a halfedge's edge."""
        # SAFETY: The constructors store the edge lengths, the input, and
        # nothing drops them.
        return self._cache().edge_lengths.unsafe_value()[self.mesh().edge(h)]

    def _lengths(ref self) -> ref[self] EdgeData[Float64]:
        """Returns the edge lengths, to set."""
        # SAFETY: The constructors store the edge lengths, the input, and
        # nothing drops them. The cache is part of `self`, so the reference may
        # have its origin.
        return Pointer(
            to=self._cache().edge_lengths.unsafe_value()
        ).unsafe_origin_cast[origin_of(self)]()[]

    def _angle_sums(ref self) -> ref[self] VertexData[Float64]:
        """Returns the maintained vertex angle sums, to set."""
        # SAFETY: The constructors require this quantity, which `unrequire()`
        # does not undo (`_held()`), so `purge()` keeps it, and so do mutations
        # (`_mark_fresh()` drops only the others). The cache is part of `self`,
        # so the reference may have its origin.
        return Pointer(
            to=self._cache().vertex_angle_sums.unsafe_value()
        ).unsafe_origin_cast[origin_of(self)]()[]

    def _vectors_in_face(ref self) -> ref[self] HalfedgeData[Vector2]:
        """Returns the maintained halfedge vectors in faces, to set."""
        # SAFETY: As in `_angle_sums()`: required, and part of `self`.
        return Pointer(
            to=self._cache().halfedge_vectors_in_face.unsafe_value()
        ).unsafe_origin_cast[origin_of(self)]()[]

    def _vectors_in_vertex(ref self) -> ref[self] HalfedgeData[Vector2]:
        """Returns the maintained halfedge vectors in vertices, to set."""
        # SAFETY: As in `_angle_sums()`: required, and part of `self`.
        return Pointer(
            to=self._cache().halfedge_vectors_in_vertex.unsafe_value()
        ).unsafe_origin_cast[origin_of(self)]()[]

    def _mark_fresh(mut self) raises GeometryError:
        """Records that the maintained quantities match the mutated mesh:
        drops the others, and recomputes those still required (unless a
        batch of mutations is running: see `_begin_deferral()`)."""
        comptime for quantity in range(Quantity.COUNT):
            comptime if not _maintained(quantity):
                self._cache().drop(quantity)
        self._cache().tick = self.mesh().modification_tick()
        self._cache().input_changed = False
        if not self._core().deferring:
            self._ensure_required()

    def _begin_deferral(mut self) -> Bool:
        """Starts a batch of mutations: until `_end_deferral()`, each
        mutation drops the quantities it does not maintain without
        recomputing the required ones, so a batch of `n` mutations costs
        one recomputation, not `n` (geometry-central refreshes once, at the
        end of `flipToDelaunay()` and `delaunayRefine()`). The batch must
        not read those quantities.

        Returns:
            Whether a batch was already running (pass it to
            `_end_deferral()`).
        """
        var was_deferring = self._core().deferring
        self._core().deferring = True
        return was_deferring

    def _end_deferral(mut self, was_deferring: Bool) raises GeometryError:
        """Ends a batch of mutations, recomputing the required quantities
        unless an enclosing batch is still running.

        Args:
            was_deferring: What `_begin_deferral()` returned.

        Raises:
            GeometryError: If a computation does.
        """
        self._core().deferring = was_deferring
        if not was_deferring:
            self._ensure_required()

    def _abandon_deferral(mut self, was_deferring: Bool):
        """Ends a batch of mutations that raised. The required quantities
        it dropped are recomputed by the next `require()`."""
        self._core().deferring = was_deferring

    def _ensure_required(mut self) raises GeometryError:
        """Computes the required quantities that are not stored."""
        comptime for quantity in range(Quantity.COUNT):
            comptime if Quantity.level(quantity) <= GeometryLevel.INTRINSIC:
                comptime if not _maintained(quantity):
                    if self._cache().counts[quantity] > 0:
                        self._ensure[quantity]()

    def _layout_diamond(self, he: Halfedge) -> _Diamond:
        """Lays out the two triangles beside a halfedge's edge."""
        var he_a1 = self.mesh().next(he)
        var he_a2 = self.mesh().next(he_a1)
        var he_b0 = self.mesh().twin(he)
        var he_b1 = self.mesh().next(he_b0)
        var he_b2 = self.mesh().next(he_b1)
        var l01 = self._length(he_a1)
        var l12 = self._length(he_a2)
        var l23 = self._length(he_b1)
        var l30 = self._length(he_b2)
        var l02 = self._length(he)
        var p3 = Vector2(0.0, 0.0)
        var p0 = Vector2(l30, 0.0)
        var p2 = layout_triangle_vertex(p3, p0, l02, l23)
        var p1 = layout_triangle_vertex(p2, p0, l01, l12)
        return _Diamond(p0, p1, p2, p3)

    def _vertex_coordinates_in_triangle(self, f: Face) -> _Corners:
        """Returns a face's vertices laid out in its tangent space (its
        first vertex at the origin)."""
        # SAFETY: As in `_angle_sums()`: the constructors require the quantity.
        ref in_face = self._cache().halfedge_vectors_in_face.unsafe_value()
        var h = self.mesh().halfedge(f)
        return _Corners(
            Vector2(0.0, 0.0),
            in_face[h],
            -in_face[self.mesh().next(self.mesh().next(h))],
        )

    def _update_face_basis(mut self, f: Face):
        """Recomputes a face's halfedge vectors, as
        `compute_halfedge_vectors_in_face()` does."""
        var he_ab = self.mesh().halfedge(f)
        var he_bc = self.mesh().next(he_ab)
        var he_ca = self.mesh().next(he_bc)
        var l_ab = self._length(he_ab)
        var l_bc = self._length(he_bc)
        var l_ca = self._length(he_ca)
        var p_b = Vector2(l_ab, 0.0)
        var h = 2.0 * self.face_area(f) / l_ab
        var w = (l_ab * l_ab - l_bc * l_bc + l_ca * l_ca) / (2.0 * l_ab)
        var p_c = Vector2(w, h)
        self._vectors_in_face()[he_ab] = p_b
        self._vectors_in_face()[he_bc] = p_c - p_b
        self._vectors_in_face()[he_ca] = -p_c

    def _circumcenter_target(
        mut self, f: Face
    ) raises GeometryError -> SurfacePoint:
        """Returns where `insert_circumcenter()` inserts: the circumcenter,
        traced from the barycenter, or the midpoint of a fixed edge in the
        way."""
        var he0 = self.mesh().halfedge(f)
        var a = self._length(self.mesh().next(he0))
        var b = self._length(self.mesh().next(self.mesh().next(he0)))
        var c = self._length(he0)
        var a2 = a * a
        var b2 = b * b
        var c2 = c * c
        var circumcenter = normalize_barycentric(
            Vector3(
                a2 * (b2 + c2 - a2), b2 * (c2 + a2 - b2), c2 * (a2 + b2 - c2)
            )
        )
        var barycenter = Vector3.constant(1.0 / 3.0)
        var options = TraceOptions()
        if self._core().marked_edges:
            # lend the marks to the trace rather than copying them
            options.barrier_edges = self._core().marked_edges.take()
        var result: TraceGeodesicResult
        try:
            result = trace_geodesic(
                self, f, barycenter, circumcenter - barycenter, options
            )
        except err:
            if options.barrier_edges:
                self._core().marked_edges = options.barrier_edges.take()
            raise err^
        if options.barrier_edges:
            self._core().marked_edges = options.barrier_edges.take()
        var point = result.end_point
        if point.type == SurfacePointType.EDGE:
            point.t_edge = 0.5
        elif point.type == SurfacePointType.FACE:
            # a circumcenter on an edge of its face (a right triangle's, on
            # the hypotenuse; within 1e-9 in barycentric coordinates, the
            # tracer's tolerance) goes on that edge: in the face it would
            # make a triangle of (almost) no area, whose layout by Heron's
            # formula is off by up to sqrt(eps) of its size
            # (geometry-central inserts it there)
            var b = point.face_coords
            var k = 0
            if b[1] < b[k]:
                k = 1
            if b[2] < b[k]:
                k = 2
            if b[k] < 1e-9:
                var h = self.mesh().halfedge(point.face)
                var hs = [
                    h,
                    self.mesh().next(h),
                    self.mesh().next(self.mesh().next(h)),
                ]
                var a = b[(k + 1) % 3]
                var c = b[(k + 2) % 3]
                return SurfacePoint.along_halfedge(
                    self.mesh(), hs[(k + 1) % 3], c / (a + c)
                )
        return point

    def _entry(self, f: Face) -> _Entry:
        """Returns a face's refinement queue entry: faces with a fixed edge
        first, then by area (truncated: faces of equal area, as the halves
        of a face split at an edge's midpoint, go in index order whatever
        the rounding)."""
        var area = self.face_area(f)
        var weight = area
        for e in self.mesh().adjacent_edges(f):
            if self.is_fixed(e):
                weight = inf[.float64]()
        return _Entry(_key(weight), _key(area), f.index(), area)

    def _queue_neighbor_edges(
        self, e: Edge, mut q: _RefineQueues
    ) raises GeometryError:
        """Queues the four edges around a flipped edge."""
        var he = self.mesh().halfedge(e)
        var he_n = self.mesh().next(he)
        var he_tn = self.mesh().next(self.mesh().twin(he))
        q.push_edge(self.mesh(), self.mesh().edge(he_n))
        q.push_edge(self.mesh(), self.mesh().edge(self.mesh().next(he_n)))
        q.push_edge(self.mesh(), self.mesh().edge(he_tn))
        q.push_edge(self.mesh(), self.mesh().edge(self.mesh().next(he_tn)))

    def _record_flip(mut self, e: Edge):
        """Logs a flip, if refinement is logging."""
        if not self._core().events:
            return
        var he = self.mesh().halfedge(e)
        var he_n = self.mesh().next(he)
        var he_tn = self.mesh().next(self.mesh().twin(he))
        var faces: List[Face] = [
            self.mesh().face(he),
            self.mesh().face(self.mesh().twin(he)),
        ]
        var edges: List[Edge] = [
            self.mesh().edge(he_n),
            self.mesh().edge(self.mesh().next(he_n)),
            self.mesh().edge(he_tn),
            self.mesh().edge(self.mesh().next(he_tn)),
        ]
        if case .some(ref events) = self._core().events:
            events.append(
                _Event(False, faces^, edges^, Halfedge(), Halfedge(), e)
            )

    def _record_split(mut self, e: Edge, front: Halfedge, back: Halfedge):
        """Logs a split, if refinement is logging."""
        if case .some(ref events) = self._core().events:
            events.append(
                _Event(True, List[Face](), List[Edge](), front, back, e)
            )

    def _take_events(mut self) -> List[_Event]:
        """Returns the logged mutations, emptying the log."""
        if not self._core().events:
            return List[_Event]()
        var events = self._core().events.take()
        self._core().events = List[_Event]()
        return events^

    def _drain_flips(
        mut self, mut q: _RefineQueues, should_refine: Some[RefinementPredicate]
    ) raises GeometryError:
        """Queues what each logged flip may have broken: its two faces (if
        still alive), and the four edges around it."""
        var events = self._take_events()
        for ev in events:
            if ev.is_split:
                continue
            q.n_flips += 1
            for nf in ev.faces:
                if not self.mesh().is_dead(nf) and should_refine.should_refine(
                    self, nf
                ):
                    q.push_face(self._entry(nf))
            for ne in ev.edges:
                q.push_edge(self.mesh(), ne)

    def _flip_from_queue(
        mut self, mut q: _RefineQueues, should_refine: Some[RefinementPredicate]
    ) raises GeometryError:
        """Flips the queued edges that are not Delaunay, queueing what each
        flip affects."""
        while q.has_edges():
            var e = q.pop_edge()
            if self.mesh().is_dead(e):
                continue
            q.in_queue[e] = False
            if self.flip_edge_if_not_delaunay(e):
                self._drain_flips(q, should_refine)

    def _insert_circumcenter_refining(
        mut self,
        f: Face,
        mut q: _RefineQueues,
        should_refine: Some[RefinementPredicate],
        mut observer: Some[SplitObserver],
    ) raises GeometryError -> Vertex:
        """Inserts a face's circumcenter during refinement; if that splits
        a fixed edge, flips to Delaunay and removes the inserted vertices
        near the split (geometry-central's split callback)."""
        var new_v = self.insert_vertex(self._circumcenter_target(f))
        var events = self._take_events()
        var split = -1
        for i in range(len(events)):
            if events[i].is_split:
                split = i
        if split < 0:
            return new_v
        observer.on_split(
            self, events[split].edge, events[split].front, events[split].back
        )
        # only splitting a fixed edge clears the vertices near it (Chew's
        # algorithm); a free edge is split only where a circumcenter lies on
        # it
        if not self.is_fixed(self.mesh().edge(events[split].front)):
            return new_v
        var radius = max(
            self._length(events[split].front), self._length(events[split].back)
        )
        self._flip_from_queue(q, should_refine)
        # Dijkstra's distance on a Delaunay triangulation is at most twice
        # the geodesic one (Xia 2013), so this ball holds the diametral one
        var near = vertex_dijkstra_distance_within_radius(
            self, new_v, 2.0 * radius
        )
        var order = List[_Near]()
        for item in near.items():
            order.append(_Near(_key(item.value), item.key.index()))
        _sort_near(order)
        for n in order:
            var v = self.mesh().vertex(n.index)
            if (
                v == new_v
                or self.is_on_fixed_edge(v)
                or self._core().vertex_locations[v].type
                == SurfacePointType.VERTEX
            ):
                continue
            var merged = self.remove_inserted_vertex(v)
            self._drain_flips(q, should_refine)
            if merged != Face():
                for ne in self.mesh().adjacent_edges(merged):
                    q.push_edge(self.mesh(), ne)
                if should_refine.should_refine(self, merged):
                    q.push_face(self._entry(merged))
        return new_v


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


comptime _MAINTAINED = depends(
    Quantity.EDGE_LENGTHS,
    Quantity.VERTEX_ANGLE_SUMS,
    Quantity.HALFEDGE_VECTORS_IN_FACE,
    Quantity.HALFEDGE_VECTORS_IN_VERTEX,
)
"""The quantities every mutation keeps up to date."""


def _maintained(quantity: Int) -> Bool:
    """Returns whether mutations keep a quantity up to date."""
    return (_MAINTAINED >> UInt64(quantity)) & 1 == 1


@fieldwise_init
struct _Near(ImplicitlyCopyable):
    """A vertex near a split, with its distance along edges."""

    var distance: Float64
    """Its distance."""
    var index: Int
    """Its index."""


def _near_before(a: _Near, b: _Near) -> Bool:
    """Orders by distance, then index."""
    if a.distance != b.distance:
        return a.distance < b.distance
    return a.index < b.index


def _sort_near(mut items: List[_Near]):
    """Sorts by distance, then index (insertion sort: the lists are short)."""
    for i in range(1, len(items)):
        var x = items[i]
        var j = i
        while j > 0 and _near_before(x, items[j - 1]):
            items[j] = items[j - 1]
            j -= 1
        items[j] = x


def _compatible(mesh: ManifoldSurfaceMesh, p: SurfacePoint, f: Face) -> Bool:
    """Returns whether a point of the input is in or on a face of it."""
    if p.type == SurfacePointType.VERTEX:
        for v in mesh.adjacent_vertices(f):
            if v == p.vertex:
                return True
        return False
    if p.type == SurfacePointType.EDGE:
        for e in mesh.adjacent_edges(f):
            if e == p.edge:
                return True
        return False
    return p.face == f
