# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# signpost_intrinsic_triangulation.h and .ipp, src/surface/
# signpost_intrinsic_triangulation.cpp, and the shared part of
# intrinsic_triangulation.h, .ipp, and .cpp (commit 019669d, MIT License,
# Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Maintains an intrinsic triangulation of a surface with signposts.

An intrinsic triangulation is a second triangulation of the same surface
as an input mesh: its vertices are points of the input surface (at first
the input's vertices), its edges are straight paths (geodesics) across the
input's faces, and its geometry is its edge lengths. Flipping its edges
and inserting vertices changes it without moving the surface: its
intrinsic Delaunay triangulation (`flip_to_delaunay()`) gives a cotan
Laplacian with non-negative weights, and Delaunay refinement
(`delaunay_refine()`) bounds its angles from below, on any input mesh.

`SignpostIntrinsicTriangulation` is the signpost data structure (Sharp,
Soliman, and Crane, "Navigating Intrinsic Triangulations", SIGGRAPH 2019):
each halfedge stores its direction at its tail vertex, an angle
counterclockwise from the vertex's first halfedge (`signpost_angles()`),
and each vertex its location on the input (`vertex_locations()`). From a
vertex's location, a signpost, and an edge length, the edge can be traced
across the input (`trace_intrinsic_halfedge_along_input()`); the other way,
an input edge is traced across the triangulation
(`trace_input_halfedge_along_intrinsic()`), and points map both ways
(`equivalent_point_on_input()`, `equivalent_point_on_intrinsic()`).

The triangulation is an `IntrinsicGeometry` of its own mesh, so every
intrinsic quantity and operator (`require[Quantity.COTAN_LAPLACIAN]()`)
and every algorithm on an intrinsic geometry (`trace_geodesic()`, the
heat method) works on it. Its vertex angle sums and its halfedge vectors
in faces and in vertices (the last from the signposts) are kept up to
date by every mutation, as geometry-central keeps them; the other
quantities are recomputed after a mutation when required. A vertex's
angle sum is fixed when the vertex is made (the input's at an input
vertex, `2 pi` or `pi` at an inserted one), not recomputed from the
corner angles.

Edges on the boundary, and the marked edges (`set_marked_edges()`), are
fixed: never flipped, and a split one stays marked in both halves.
Inserted vertices on the boundary stay on the input's boundary edges.

*Differences from geometry-central:*

- The triangulation copies its input into an `EdgeLengthGeometry` (the
  input mesh and its edge lengths) and works on that, so the input
  geometry need not outlive it; geometry-central holds references to the
  input mesh and geometry and uses the input's own quantities (a
  `VertexPositionGeometry`'s angles come from positions, so they can
  differ from the lengths' in the last bits).
- Each edge records the input edge it lies along: an input edge, or a
  piece of one split (flipping clears it). A vertex inserted on such an
  edge is placed on the input edge by interpolation, its first signpost
  along it, as geometry-central does on the boundary only; elsewhere it
  traces to the point from a neighbor, landing in either face beside the
  edge (its vertices on the marked edges of a refined wavy grid were in a
  face, 1.1e-9 off the edge). Such a piece is traced as its two ends, and
  an input edge still covered by pieces as the vertices along it.
  geometry-central traces them along the edge, the tracer's worst case:
  the halves of a split boundary edge 0.2 long ended 2.3e-10 off their
  tips, their paths crossing an interior edge.
- Otherwise a new vertex is placed by tracing from the neighbor the
  stated priority prefers: an input vertex, else another vertex, the
  nearest first. geometry-central scores the current best neighbor's
  location instead of the candidate's: inserting 300 barycenters into a
  grid, it traced from an input vertex 91 times of the 285 it could have
  (the placements agreed to 1e-9 either way).
- Signpost angles stay in `[0, angle sum)`: geometry-central's
  `std::fmod` leaves a new vertex's first angle negative when its
  incoming direction is (39 of the signposts after refining a grid).
- An input edge is reported as itself only if the triangulation has it,
  found by its vertices. geometry-central checks the edge of the same
  index, which names another edge once its common subdivision has
  compressed the mesh: 29 of the 206 input edges of a refined grid came
  back as edges the triangulation did not have.
- Refinement takes faces of equal area (the halves of a face split at an
  edge's midpoint) in index order: its queue compares areas truncated to
  40 bits. geometry-central's takes them in an order the last bits
  decide, so the two codes diverged on a wavy grid. It removes the
  inserted vertices near a split edge in order of distance (truncated
  alike), then index; geometry-central visits them in the order of a
  `std::unordered_map`, which no other code reproduces.
- Removing a vertex whose last three neighbors are not distinct returns
  the null `Face()` (geometry-central updates the null face's basis).
- `flip_to_delaunay()` returns the number of flips; `delaunay_refine()`
  returns the number of insertions. User callbacks on flips, insertions,
  and splits are not ported, nor the common subdivision (to come, with
  the integer coordinates triangulation); a refinement criterion is a
  `RefinementPredicate` instead of a `std::function`.
- `min_angle_degrees_at_valid_faces()` computes the angles itself
  (geometry-central reads the corner angle cache, which it never
  requires).

The tracer's own difference (`trace_geodesic`: a trace ending within
rounding of an edge ends on it) matters here: points on edges, as
equivalent points of input edges often are, come out on them.

Examples:

```mojo
var tri = SignpostIntrinsicTriangulation(geom)
_ = tri.flip_to_delaunay()
tri.require[Quantity.COTAN_LAPLACIAN]()
ref l = tri.cotan_laplacian()  # the intrinsic Delaunay Laplacian
_ = tri.delaunay_refine(25.0)  # no angle under 25 degrees
var path = tri.trace_intrinsic_halfedge_along_input(h)
```
"""

from std.math import acos, inf, isfinite, sqrt
from std.memory import bitcast

from mogeometry.surface.barycentric_coordinate_helpers import (
    displacement_length,
    halfedge_index_in_triangle,
    normalize_barycentric,
)
from mogeometry.surface.base_geometry_interface import (
    GeometryCache,
    GeometryLevel,
    Quantity,
    depends,
    widen,
)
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
from mogeometry.surface.intrinsic_geometry_interface import (
    IntrinsicGeometry,
    intrinsic_dependencies,
)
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
    trim_trace_result,
)
from mogeometry.utilities.elementary_geometry import layout_triangle_vertex
from mogeometry.utilities.utilities import PI, clamp, libm_fmod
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

    def should_refine(
        self, tri: SignpostIntrinsicTriangulation, f: Face
    ) raises -> Bool:
        """Returns whether a face should get its circumcenter inserted.

        Refinement ends when it is false at every face, so it must become
        false once faces are small or well shaped enough.

        Args:
            tri: The triangulation.
            f: A face of it.

        Returns:
            True to refine the face.

        Raises:
            Error: On failure.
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

    def should_refine(
        self, tri: SignpostIntrinsicTriangulation, f: Face
    ) raises -> Bool:
        """Returns whether a face has a small angle or a large circumradius
        that refinement can improve.

        Args:
            tri: The triangulation.
            f: A face of it.

        Returns:
            True to refine the face.

        Raises:
            Error: If the input geometry's angle sums are missing.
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


@fieldwise_init
struct _NoRefinement(RefinementPredicate):
    """Refines nothing (for mutations outside refinement)."""

    def should_refine(
        self, tri: SignpostIntrinsicTriangulation, f: Face
    ) raises -> Bool:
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
    """Returns a non-negative value with its 12 low mantissa bits cleared
    (a relative granularity of 2^-40), so values equal but for rounding
    order as equal."""
    var b = bitcast[DType.uint64](x)
    return bitcast[DType.float64](b & ~UInt64(0xFFF))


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

    def push_edge(mut self, mesh: ManifoldSurfaceMesh, e: Edge) raises:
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
struct _Along(ImplicitlyCopyable):
    """A split edge lying along an input edge: what placing the new vertex
    on that input edge needs."""

    var edge: Int
    """The input edge's index, or -1 if the split edge is not along one."""
    var prev: Vertex
    """The split halfedge's tail."""
    var next: Vertex
    """Its tip."""
    var front: Halfedge
    """The new halfedge toward `next`."""
    var back: Halfedge
    """The new halfedge toward `prev`."""

    @staticmethod
    def none() -> Self:
        """Returns the value for an insertion not along an input edge."""
        return Self(-1, Vertex(), Vertex(), Halfedge(), Halfedge())


@fieldwise_init
struct _Split(ImplicitlyCopyable):
    """The two halves of a split edge, as halfedges leaving the new
    vertex."""

    var front: Halfedge
    """Toward the old halfedge's tip."""
    var back: Halfedge
    """Toward its tail."""


# ===----------------------------------------------------------------------=== #
# SignpostIntrinsicTriangulation
# ===----------------------------------------------------------------------=== #


struct SignpostIntrinsicTriangulation(IntrinsicGeometry):
    """Represents an intrinsic triangulation atop an input mesh by its
    edge lengths, signposts, and vertex locations: geometry-central's
    `SignpostIntrinsicTriangulation`.

    It conforms to `IntrinsicGeometry` (of its own mesh, `mesh()`); see
    the module doc string.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _mesh: ManifoldSurfaceMesh
    """The triangulation's connectivity."""
    var _c: GeometryCache
    """The computed quantities; the edge lengths are the input."""
    var _input_geom: EdgeLengthGeometry
    """A copy of the input mesh and its edge lengths."""
    var _vertex_locations: VertexData[SurfacePoint]
    """Each vertex's location on the input mesh."""
    var _signpost_angle: HalfedgeData[Float64]
    """Each halfedge's direction at its tail, in radians from the vertex's
    first halfedge, in `[0, angle sum)` (not scaled to `2 pi`)."""
    var _edge_is_original: EdgeData[Bool]
    """Whether each edge is an input edge never flipped or split."""
    var _input_edge: EdgeData[Int]
    """The index of the input edge each edge lies along (an input edge, or
    a piece of one split), or -1."""
    var _marked_edges: Optional[EdgeData[Bool]]
    """The marked edges, if any were set."""
    var triangle_test_eps: Float64
    """The tolerance of the Delaunay test (on cotan weights) and of the
    flip test (relative to the diamond's area); geometry-central's
    `triangleTestEPS`, 1e-6."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, mut input: Some[IntrinsicGeometry]) raises:
        """Creates the triangulation of an input mesh, a copy of it at
        first.

        Args:
            input: The input geometry: a compressed triangle mesh and its
                edge lengths (copied; it is not changed but for its
                required quantities).

        Raises:
            Error: If the input mesh is not compressed or not a
                triangle mesh.
        """
        if not input.mesh().is_compressed():
            raise Error(
                "SignpostIntrinsicTriangulation: the input mesh must be"
                " compressed (call compress())"
            )
        if not input.mesh().is_triangular():
            raise Error(
                "SignpostIntrinsicTriangulation: the input must be a"
                " triangle mesh"
            )
        input.require[Quantity.EDGE_LENGTHS]()
        var input_lengths = EdgeData[Float64](copy=input.edge_lengths())
        input.unrequire[Quantity.EDGE_LENGTHS]()
        var lengths = EdgeData[Float64](copy=input_lengths)
        self._input_geom = EdgeLengthGeometry(
            ManifoldSurfaceMesh(copy=input.mesh()), input_lengths^
        )
        self._mesh = ManifoldSurfaceMesh(copy=input.mesh())
        lengths.sync(self._mesh)
        self._c = GeometryCache(self._mesh.modification_tick())
        self._c.edge_lengths = lengths^
        self._c.computed |= UInt64(1) << UInt64(Quantity.EDGE_LENGTHS)
        self._c.counts[Quantity.EDGE_LENGTHS] = 1
        self._vertex_locations = VertexData[SurfacePoint](
            self._mesh, SurfacePoint()
        )
        self._signpost_angle = HalfedgeData[Float64](self._mesh, 0.0)
        self._edge_is_original = EdgeData[Bool](self._mesh, True)
        self._input_edge = EdgeData[Int](self._mesh, -1)
        self._marked_edges = None
        self.triangle_test_eps = 1e-6

        self._input_geom.require[Quantity.VERTEX_ANGLE_SUMS]()
        self._input_geom.require[Quantity.HALFEDGE_VECTORS_IN_VERTEX]()
        self._input_geom.require[Quantity.HALFEDGE_VECTORS_IN_FACE]()

        for v in self._mesh.vertices():
            self._vertex_locations[v] = SurfacePoint(
                self._input_geom.mesh().vertex(v.index())
            )
        # new edges are not original
        self._edge_is_original.set_default(False)
        for e in self._mesh.edges():
            self._input_edge[e] = e.index()

        # the maintained quantities
        self.require[Quantity.VERTEX_ANGLE_SUMS]()
        self.require[Quantity.HALFEDGE_VECTORS_IN_FACE]()

        # walk around each vertex, accumulating the corner angles
        for v in self._mesh.vertices():
            var running = 0.0
            var first = self._mesh.halfedge(v)
            var cur = first
            while True:
                self._signpost_angle[cur] = running
                if not self._mesh.is_interior(cur):
                    break
                running += self.corner_angle(self._mesh.corner(cur))
                cur = self._mesh.twin(self._mesh.next(self._mesh.next(cur)))
                if cur == first:
                    break
        self.require[Quantity.HALFEDGE_VECTORS_IN_VERTEX]()

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def mesh[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] ManifoldSurfaceMesh:
        """Returns the triangulation's mesh.

        Parameters:
            origin: The triangulation's origin.

        Returns:
            A reference to it.
        """
        return widen[origin](self._mesh)

    def _cache(ref self) -> ref[self] GeometryCache:
        """Returns the stored quantities.

        Returns:
            A reference to the cache.
        """
        return Pointer(to=self._c).unsafe_origin_cast[origin_of(self)]()[]

    def _sync_input(mut self) raises:
        """Syncs the edge lengths to the mesh.

        Raises:
            Error: If `MeshData.sync()` does.
        """
        self._c.edge_lengths.unsafe_value().sync(self._mesh)

    def _compute[quantity: Int](mut self) raises:
        """Computes a quantity: the halfedge vectors in vertices from the
        signposts, the rest from the edge lengths.

        Parameters:
            quantity: The quantity.

        Raises:
            Error: If a face is not a triangle.
        """
        comptime if quantity == Quantity.HALFEDGE_VECTORS_IN_VERTEX:
            var vecs = HalfedgeData[Vector2](self._mesh, Vector2.zero())
            for h in self._mesh.halfedges():
                vecs[h] = self.halfedge_vector(h)
            self._c.halfedge_vectors_in_vertex = vecs^
        else:
            self._compute_intrinsic[quantity]()

    @staticmethod
    def _input() -> Int:
        """Returns the input, `Quantity.EDGE_LENGTHS`.

        Returns:
            The quantity.
        """
        return Quantity.EDGE_LENGTHS

    @staticmethod
    def _level() -> Int:
        """Returns the geometry's level, `GeometryLevel.INTRINSIC`.

        Returns:
            The level.
        """
        return GeometryLevel.INTRINSIC

    @staticmethod
    def _dependencies(quantity: Int) -> UInt64:
        """Returns the intrinsic dependencies, but the halfedge vectors in
        vertices depend on the edge lengths and angle sums (and the
        signposts).

        Args:
            quantity: The quantity.

        Returns:
            Their bit mask.
        """
        if quantity == Quantity.HALFEDGE_VECTORS_IN_VERTEX:
            return depends(Quantity.EDGE_LENGTHS, Quantity.VERTEX_ANGLE_SUMS)
        return intrinsic_dependencies(quantity)

    # ===------------------------------------------------------------------=== #
    # Accessors
    # ===------------------------------------------------------------------=== #

    def input_geometry(self) -> ref[self._input_geom] EdgeLengthGeometry:
        """Returns the input: a copy of the input mesh and its edge
        lengths, with its vertex angle sums and halfedge vectors required.

        Returns:
            A reference to it.
        """
        return self._input_geom

    def input_mesh(self) -> ref[self._input_geom] ManifoldSurfaceMesh:
        """Returns the input mesh.

        Returns:
            A reference to it.
        """
        return self._input_geom.mesh()

    def vertex_locations(
        self,
    ) -> ref[self._vertex_locations] VertexData[SurfacePoint]:
        """Returns each vertex's location on the input mesh.

        Returns:
            A reference to the locations.
        """
        return self._vertex_locations

    def signpost_angles(
        self,
    ) -> ref[self._signpost_angle] HalfedgeData[Float64]:
        """Returns each halfedge's signpost: its direction at its tail
        vertex, in radians counterclockwise from the vertex's first
        halfedge, in `[0, angle sum)` (not scaled to `2 pi`).

        Returns:
            A reference to the angles.
        """
        return self._signpost_angle

    def edge_is_original(self) -> ref[self._edge_is_original] EdgeData[Bool]:
        """Returns whether each edge is an input edge never flipped or
        split (an optimization: an edge flipped back is not marked
        original again).

        Returns:
            A reference to the flags.
        """
        return self._edge_is_original

    def check_edge_original(self, e: Edge) -> Bool:
        """Returns whether an edge is an input edge never flipped or split.

        Args:
            e: An edge.

        Returns:
            Its `edge_is_original()` flag.
        """
        return self._edge_is_original[e]

    # Marked edges.

    def set_marked_edges(mut self, marked: EdgeData[Bool]) raises:
        """Marks edges, which are then fixed: never flipped, and split into
        two marked halves.

        Args:
            marked: True at each edge to mark (built on `mesh()`).

        Raises:
            Error: If `marked` belongs to another mesh.
        """
        var m = EdgeData[Bool](copy=marked)
        m.sync(self._mesh)
        m.set_default(False)
        self._marked_edges = m^

    def clear_marked_edges(mut self):
        """Unmarks every edge."""
        self._marked_edges = None

    def has_marked_edges(self) -> Bool:
        """Returns whether marked edges were set.

        Returns:
            True after `set_marked_edges()`.
        """
        return Bool(self._marked_edges)

    def marked_edges(self) raises -> EdgeData[Bool]:
        """Returns the marked edges (all false if none were set).

        Returns:
            A copy of the flags.

        Raises:
            Error: If `MeshData.sync()` does.
        """
        if self._marked_edges:
            return EdgeData[Bool](copy=self._marked_edges.value())
        return EdgeData[Bool](self._mesh, False)

    def is_fixed(self, e: Edge) -> Bool:
        """Returns whether an edge is fixed: on the boundary or marked.

        Args:
            e: An edge.

        Returns:
            True if it may not be flipped.
        """
        if self._mesh.is_boundary(e):
            return True
        if self._marked_edges and self._marked_edges.value()[e]:
            return True
        return False

    def is_on_fixed_edge(self, v: Vertex) -> Bool:
        """Returns whether a vertex is on a fixed edge.

        Args:
            v: A vertex.

        Returns:
            True if an edge at it is on the boundary or marked.
        """
        for e in self._mesh.adjacent_edges(v):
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
        var he = self._mesh.halfedge(f)
        var a = self._length(he)
        he = self._mesh.next(he)
        var b = self._length(he)
        he = self._mesh.next(he)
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
        var he_a = self._mesh.halfedge(c)
        var he_opp = self._mesh.next(he_a)
        var he_b = self._mesh.next(he_opp)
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
        if not self._mesh.is_interior(h):
            return 0.0
        var he = h
        var l_ij = self._length(he)
        he = self._mesh.next(he)
        var l_jk = self._length(he)
        he = self._mesh.next(he)
        var l_ki = self._length(he)
        he = self._mesh.next(he)
        var area = self.face_area(self._mesh.face(he))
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
        for h in self._mesh.adjacent_interior_halfedges(e):
            s += self.halfedge_cotan_weight(h)
        return s

    def face_circumradius(self, f: Face) -> Float64:
        """Returns the radius of a face's circumscribed circle.

        Args:
            f: A face.

        Returns:
            Its circumradius.
        """
        var he = self._mesh.halfedge(f)
        var a = self._length(he)
        he = self._mesh.next(he)
        var b = self._length(he)
        he = self._mesh.next(he)
        var c = self._length(he)
        return a * b * c / (4.0 * self.face_area(f))

    def shortest_edge(self, f: Face) -> Float64:
        """Returns the length of a face's shortest edge.

        Args:
            f: A face.

        Returns:
            The smallest of its three edge lengths.
        """
        var he = self._mesh.halfedge(f)
        var a = self._length(he)
        he = self._mesh.next(he)
        var b = self._length(he)
        he = self._mesh.next(he)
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
        for e in self._mesh.edges():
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
            self.edge_cotan_weight(e) < -self.triangle_test_eps
        )

    def min_angle_degrees(self) -> Float64:
        """Returns the smallest corner angle.

        Returns:
            The angle, in degrees.
        """
        var smallest = inf[DType.float64]()
        for c in self._mesh.corners():
            smallest = min(smallest, self.corner_angle(c))
        return smallest * 180.0 / PI

    def min_angle_degrees_at_valid_faces(
        self, min_angle_sum: Float64
    ) raises -> Float64:
        """Returns the smallest corner angle among the faces refinement can
        improve: those whose vertices' angle sums, and whose input face's
        vertices' angle sums (if the face is inside one), are all at least
        `min_angle_sum` degrees.

        Args:
            min_angle_sum: The smallest angle sum, in degrees.

        Returns:
            The angle, in degrees (`10 * 180 / pi` if no face counts).

        Raises:
            Error: If the input's angle sums are missing.
        """
        var smallest = 10.0
        ref sums = self.vertex_angle_sums()
        ref input_mesh = self._input_geom.mesh()
        ref input_sums = self._input_geom.vertex_angle_sums()
        for f in self._mesh.faces():
            var valid = True
            for v in self._mesh.adjacent_vertices(f):
                if sums[v] * 180.0 < PI * min_angle_sum:
                    valid = False
            var parent = self.get_parent_face(f)
            if valid and parent != Face():
                for v in input_mesh.adjacent_vertices(parent):
                    if input_sums[v] * 180.0 < PI * min_angle_sum:
                        valid = False
            if not valid:
                continue
            for c in self._mesh.adjacent_corners(f):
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
        ref input_mesh = self._input_geom.mesh()
        # a vertex inside an input face
        for v in self._mesh.adjacent_vertices(f):
            ref p = self._vertex_locations[v]
            if p.type == SurfacePointType.FACE:
                for w in self._mesh.adjacent_vertices(f):
                    if not _compatible(
                        input_mesh, self._vertex_locations[w], p.face
                    ):
                        return Face()
                return p.face
        # a vertex on an input edge
        for v in self._mesh.adjacent_vertices(f):
            ref p = self._vertex_locations[v]
            if p.type == SurfacePointType.EDGE:
                var h = input_mesh.halfedge(p.edge)
                var f1 = input_mesh.face(h)
                var f2 = input_mesh.face(input_mesh.twin(h))
                var ok1 = input_mesh.is_interior(h)
                var ok2 = input_mesh.is_interior(input_mesh.twin(h))
                for w in self._mesh.adjacent_vertices(f):
                    ok1 = ok1 and _compatible(
                        input_mesh, self._vertex_locations[w], f1
                    )
                    ok2 = ok2 and _compatible(
                        input_mesh, self._vertex_locations[w], f2
                    )
                return f1 if ok1 else (f2 if ok2 else Face())
        return Face()

    # Tracing.

    def trace_intrinsic_halfedge_along_input(
        mut self, he: Halfedge, trim_end: Bool = True
    ) raises -> List[SurfacePoint]:
        """Traces a halfedge of the triangulation across the input mesh.

        An input edge, or a piece of one (split, unflipped), is returned
        as its two ends' locations. Otherwise the path is traced from the
        tail's location along its signpost;
        with `trim_end`, if the tip is an input vertex, the path's last
        points near it are replaced by it (geometry-central's
        `trimTraceResult`), unless the trace missed its one-ring.

        Args:
            he: A halfedge of the triangulation.
            trim_end: Whether to end exactly at an input vertex (defaults
                to True).

        Returns:
            The path on the input mesh: the start, each edge crossing,
            the end.

        Raises:
            Error: If the trace does.
        """
        var tail = self._mesh.vertex(he)
        var tip = self._mesh.tip_vertex(he)
        if self._edge_is_original[self._mesh.edge(he)]:
            if (
                self._vertex_locations[tail].type != SurfacePointType.VERTEX
                or self._vertex_locations[tip].type != SurfacePointType.VERTEX
            ):
                raise Error("the original edge flags are out of date")
            return [self._vertex_locations[tail], self._vertex_locations[tip]]
        # so is a piece of an input edge, by its ends' locations
        if self._input_edge[self._mesh.edge(he)] >= 0:
            return [self._vertex_locations[tail], self._vertex_locations[tip]]
        var options = TraceOptions(
            include_path=True, max_iters=self._mesh.n_faces() * 10
        )
        var result = trace_geodesic(
            self._input_geom,
            self._vertex_locations[tail],
            self.halfedge_vector(he),
            options,
        )
        ref end = self._vertex_locations[tip]
        if trim_end and end.type == SurfacePointType.VERTEX:
            var trimmed = result.copy()
            if trim_trace_result(self._input_geom.mesh(), trimmed, end.vertex):
                trimmed.path_points.append(end)
                return trimmed.path_points.copy()
        return result.path_points.copy()

    def trace_input_halfedge_along_intrinsic(
        mut self, input_he: Halfedge, trim_end: Bool = True
    ) raises -> List[SurfacePoint]:
        """Traces a halfedge of the input mesh across the triangulation.

        An input edge the triangulation still has, whole or in pieces (split,
        unflipped), is returned as the vertices along it. Otherwise the
        path is traced from the tail along the input halfedge's direction;
        with `trim_end`,
        its last points near the tip are replaced by it, unless the trace
        missed its one-ring.

        Args:
            input_he: A halfedge of the input mesh.
            trim_end: Whether to end exactly at the tip (defaults to
                True).

        Returns:
            The path on the triangulation: the start, each edge crossing,
            the end.

        Raises:
            Error: If the trace does.
        """
        ref input_mesh = self._input_geom.mesh()
        var tail = self._mesh.vertex(input_mesh.vertex(input_he).index())
        var tip = self._mesh.vertex(input_mesh.tip_vertex(input_he).index())
        var chain = self._chain_along(input_he, tail, tip)
        if chain:
            return chain.take()
        var options = TraceOptions(
            include_path=True, max_iters=input_mesh.n_faces() * 10
        )
        var vec = self._input_geom.halfedge_vectors_in_vertex()[input_he]
        var result = trace_geodesic(self, SurfacePoint(tail), vec, options)
        if trim_end:
            var trimmed = result.copy()
            if trim_trace_result(self._mesh, trimmed, tip):
                trimmed.path_points.append(SurfacePoint(tip))
                return trimmed.path_points.copy()
        return result.path_points.copy()

    def _chain_along(
        self, input_he: Halfedge, tail: Vertex, tip: Vertex
    ) -> Optional[List[SurfacePoint]]:
        """Returns the vertices along an input halfedge, from `tail` to
        `tip`, if edges along it (unflipped) still cover it."""
        ref input_mesh = self._input_geom.mesh()
        var input_edge = input_mesh.edge(input_he)
        var forward = input_he == input_mesh.halfedge(input_edge)
        var input_tail = input_mesh.vertex(input_he)
        var u = tail
        var t_u = 0.0
        var chain: List[SurfacePoint] = [SurfacePoint(u)]
        while u != tip:
            var found = False
            for h in self._mesh.outgoing_halfedges(u):
                if self._input_edge[self._mesh.edge(h)] != input_edge.index():
                    continue
                var w = self._mesh.tip_vertex(h)
                ref p = self._vertex_locations[w]
                var t_w: Float64
                if p.type == SurfacePointType.VERTEX:
                    t_w = 0.0 if p.vertex == input_tail else 1.0
                else:
                    t_w = p.t_edge if forward else 1.0 - p.t_edge
                if t_w > t_u:
                    u = w
                    t_u = t_w
                    chain.append(SurfacePoint(u))
                    found = True
                    break
            if not found:
                return None
        return chain^

    def trace_all_intrinsic_edges_along_input(
        mut self,
    ) raises -> EdgeData[List[SurfacePoint]]:
        """Traces every edge of the triangulation across the input mesh,
        along its first halfedge (`trace_intrinsic_halfedge_along_input()`).

        Returns:
            Each edge's path.

        Raises:
            Error: If a trace does.
        """
        var out = EdgeData[List[SurfacePoint]](self._mesh, List[SurfacePoint]())
        for e in self._mesh.edges():
            out[e] = self.trace_intrinsic_halfedge_along_input(
                self._mesh.halfedge(e)
            )
        return out^

    def trace_all_input_edges_along_intrinsic(
        mut self,
    ) raises -> EdgeData[List[SurfacePoint]]:
        """Traces every input edge across the triangulation, along its
        first halfedge (`trace_input_halfedge_along_intrinsic()`).

        Returns:
            Each input edge's path (on the input mesh's edges).

        Raises:
            Error: If a trace does.
        """
        var out = EdgeData[List[SurfacePoint]](
            self._input_geom.mesh(), List[SurfacePoint]()
        )
        var edges = List[Edge]()
        for e in self._input_geom.mesh().edges():
            edges.append(e)
        for e in edges:
            out[e] = self.trace_input_halfedge_along_intrinsic(
                self._input_geom.mesh().halfedge(e)
            )
        return out^

    def recover_trace_t_values(
        self, trace: List[SurfacePoint]
    ) raises -> List[Float64]:
        """Returns where each point of a path on the input mesh is along
        it, from 0 at the start to 1 at the end, by length.

        Args:
            trace: A path on the input mesh, consecutive points in a
                common face (as traced).

        Returns:
            Each point's fraction of the path's length.

        Raises:
            Error: If two consecutive points share no face.
        """
        ref input_mesh = self._input_geom.mesh()
        ref lengths = self._input_geom.edge_lengths()
        var t = List[Float64](length=len(trace), fill=0.0)
        for i in range(len(trace) - 1):
            var f = shared_face(input_mesh, trace[i], trace[i + 1])
            if f == Face():
                raise Error("recover_trace_t_values: points share no face")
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

    def equivalent_point_on_intrinsic(
        mut self, point_on_input: SurfacePoint
    ) raises -> SurfacePoint:
        """Returns the point of the triangulation at a point of the input.

        An input vertex is its vertex; any other point is found by
        tracing from the vertex of its input face it is farthest from (the
        smallest barycentric coordinate).

        Args:
            point_on_input: A point of the input mesh.

        Returns:
            The same point of the surface, on the triangulation.

        Raises:
            Error: If the trace does.
        """
        ref input_mesh = self._input_geom.mesh()
        if point_on_input.type == SurfacePointType.VERTEX:
            return SurfacePoint(
                self._mesh.vertex(point_on_input.vertex.index())
            )
        var fp = point_on_input.in_some_face(input_mesh)
        var bary = fp.face_coords
        var trace_i = 0
        var trace_he = Halfedge()
        var smallest = 999.0
        var test_he = input_mesh.halfedge(fp.face)
        for i in range(3):
            if bary[i] < smallest:
                smallest = bary[i]
                trace_i = i
                trace_he = test_he
            test_he = input_mesh.next(test_he)
        var trace_vertex = input_mesh.vertex(trace_he)
        ref in_face = self._input_geom.halfedge_vectors_in_face()
        var h0 = input_mesh.halfedge(fp.face)
        var coords = _Corners(
            Vector2.zero(),
            in_face[h0],
            -in_face[input_mesh.next(input_mesh.next(h0))],
        )
        var vert_pos = coords[trace_i]
        var point_pos = (
            coords[0] * bary[0] + coords[1] * bary[1] + coords[2] * bary[2]
        )
        var vec = point_pos - vert_pos
        var relative = vec.angle(in_face[trace_he])
        var total = PI if input_mesh.is_boundary(trace_vertex) else 2 * PI
        var scaled = relative * (
            total / self._input_geom.vertex_angle_sums()[trace_vertex]
        )
        var dir = self._input_geom.halfedge_vectors_in_vertex()[
            trace_he
        ].unit() * Vector2.from_angle(scaled)
        var trace_vec = dir * vec.norm()
        var start = SurfacePoint(self._mesh.vertex(trace_vertex.index()))
        return trace_geodesic(self, start, trace_vec).end_point

    def equivalent_point_on_input(
        mut self, point_on_intrinsic: SurfacePoint
    ) raises -> SurfacePoint:
        """Returns the point of the input at a point of the triangulation.

        A vertex is its location; any other point is found by tracing from
        the vertex of its face it is farthest from (the smallest
        barycentric coordinate).

        Args:
            point_on_intrinsic: A point of the triangulation.

        Returns:
            The same point of the surface, on the input mesh.

        Raises:
            Error: If the trace does.
        """
        if point_on_intrinsic.type == SurfacePointType.VERTEX:
            return self._vertex_locations[point_on_intrinsic.vertex]
        var fp = point_on_intrinsic.in_some_face(self._mesh)
        var bary = fp.face_coords
        var trace_i = 0
        var trace_he = Halfedge()
        var smallest = 999.0
        var test_he = self._mesh.halfedge(fp.face)
        for i in range(3):
            if bary[i] < smallest:
                smallest = bary[i]
                trace_i = i
                trace_he = test_he
            test_he = self._mesh.next(test_he)
        var trace_vertex = self._mesh.vertex(trace_he)
        var coords = self._vertex_coordinates_in_triangle(fp.face)
        var vert_pos = coords[trace_i]
        var point_pos = (
            coords[0] * bary[0] + coords[1] * bary[1] + coords[2] * bary[2]
        )
        var vec = point_pos - vert_pos
        var relative = vec.angle(self.halfedge_vectors_in_face()[trace_he])
        if relative < 0:
            relative += 2 * PI
        var vertex_angle = self._standardize_angle(
            trace_vertex, self._signpost_angle[trace_he] + relative
        )
        var trace_vec = self._rescaled_vertex_vector(
            trace_vertex, vertex_angle, vec.norm()
        )
        return trace_geodesic(
            self._input_geom, self._vertex_locations[trace_vertex], trace_vec
        ).end_point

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
        var out = VertexData[Float64](self._mesh, 0.0)
        for v in self._mesh.vertices():
            out[v] = self._vertex_locations[v].interpolate(
                self._input_geom.mesh(), data_on_input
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
        var out = VertexData[Vector3](self._mesh, Vector3.zero())
        for v in self._mesh.vertices():
            out[v] = self._vertex_locations[v].interpolate(
                self._input_geom.mesh(), data_on_input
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
        var out = VertexData[T](self._input_geom.mesh(), fill)
        for v in self._mesh.vertices():
            ref p = self._vertex_locations[v]
            if p.type == SurfacePointType.VERTEX:
                out[p.vertex] = data_on_intrinsic[v].copy()
        return out^

    # ===------------------------------------------------------------------=== #
    # High-level mutators
    # ===------------------------------------------------------------------=== #

    def flip_to_delaunay(mut self) raises -> Int:
        """Flips edges until every edge is intrinsically Delaunay.

        Returns:
            The number of flips.

        Raises:
            Error: If a flip's update does.
        """
        var q = _RefineQueues(self._mesh)
        for e in self._mesh.edges():
            q.push_edge(self._mesh, e)
        var n_flips = 0
        while q.has_edges():
            var e = q.pop_edge()
            q.in_queue[e] = False
            if not self.flip_edge_if_not_delaunay(e):
                continue
            n_flips += 1
            self._queue_neighbor_edges(e, q)
        return n_flips

    def delaunay_refine(
        mut self,
        angle_thresh_degrees: Float64 = 25.0,
        circumradius_thresh: Float64 = inf[DType.float64](),
        max_insertions: Int = -1,
    ) raises -> Int:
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
            Error: If an insertion's trace fails.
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
    ) raises -> Int:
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
            Error: If an insertion's trace fails.
        """
        var q = _RefineQueues(self._mesh)
        for e in self._mesh.edges():
            q.push_edge(self._mesh, e)
        for f in self._mesh.faces():
            if should_refine.should_refine(self, f):
                q.push_face(self._entry(f))

        var recheck = 0
        var n_insertions = 0
        while True:
            self._flip_from_queue(q, should_refine)
            if max_insertions >= 0 and n_insertions == max_insertions:
                break
            if len(q.heap) > 0:
                var top = q.pop_face()
                var f = self._mesh.face(top.face)
                # skip faces changed since they were queued, or now fine
                if (
                    not self._mesh.is_dead(f)
                    and top.area == self.face_area(f)
                    and should_refine.should_refine(self, f)
                ):
                    var new_vertex = self._insert_circumcenter_refining(
                        f, q, should_refine
                    )
                    n_insertions += 1
                    var faces = List[Face]()
                    for nf in self._mesh.adjacent_faces(new_vertex):
                        faces.append(nf)
                    for nf in faces:
                        if should_refine.should_refine(self, nf):
                            q.push_face(self._entry(nf))
                        for ne in self._mesh.adjacent_edges(nf):
                            q.push_edge(self._mesh, ne)
            elif recheck < _MAX_RECHECK_COUNT:
                # rounding may have hidden a face or edge: rescan
                recheck += 1
                var any_found = False
                if not q.has_edges() and len(q.heap) == 0:
                    for f in self._mesh.faces():
                        if should_refine.should_refine(self, f):
                            q.push_face(self._entry(f))
                            any_found = True
                    for e in self._mesh.edges():
                        if not self.is_delaunay(e):
                            q.in_queue.sync(self._mesh)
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

    # ===------------------------------------------------------------------=== #
    # Low-level mutators
    # ===------------------------------------------------------------------=== #

    def flip_edge_if_not_delaunay(mut self, e: Edge) raises -> Bool:
        """Flips an edge if it is not intrinsically Delaunay.

        Args:
            e: An edge.

        Returns:
            Whether it was flipped (not if it is fixed or Delaunay, or the
            flip is not possible).

        Raises:
            Error: If updating the geometry does.
        """
        if self.is_fixed(e):
            return False
        if self.edge_cotan_weight(e) > -self.triangle_test_eps:
            return False
        var d = self._layout_diamond(self._mesh.halfedge(e))
        return self._flip(e, (d.p1 - d.p3).norm())

    def flip_edge_if_possible(mut self, e: Edge) raises -> Bool:
        """Flips an edge if the two triangles beside it form a convex
        quadrilateral.

        Args:
            e: An edge.

        Returns:
            Whether it was flipped (not if it is fixed, the new triangles
            would have areas under `triangle_test_eps` of the
            quadrilateral's, or the flip is not possible).

        Raises:
            Error: If updating the geometry does.
        """
        if self.is_fixed(e):
            return False
        var d = self._layout_diamond(self._mesh.halfedge(e))
        var a1 = (d.p1 - d.p0).cross(d.p3 - d.p0)
        var a2 = (d.p3 - d.p2).cross(d.p1 - d.p2)
        var area_eps = self.triangle_test_eps * (a1 + a2)
        if a1 < area_eps or a2 < area_eps:
            return False
        return self._flip(e, (d.p1 - d.p3).norm())

    def flip_edge_manual(
        mut self,
        e: Edge,
        new_length: Float64,
        forward_angle: Float64,
        reverse_angle: Float64,
        is_original: Bool,
        reverse_flip: Bool = False,
    ) raises:
        """Flips an edge with its new length and signposts given (for
        experts).

        Args:
            e: An edge that can be flipped.
            new_length: Its length after the flip.
            forward_angle: Its first halfedge's signpost after the flip.
            reverse_angle: The other halfedge's signpost.
            is_original: Whether it is then an input edge.
            reverse_flip: Flip clockwise (three flips) instead of
                counterclockwise (defaults to False).

        Raises:
            Error: If the edge cannot be flipped.
        """
        for _ in range(3 if reverse_flip else 1):
            if not self._mesh.flip(e, False):
                raise Error("flip_edge_manual: could not flip the edge")
        self._lengths()[e] = new_length
        var he = self._mesh.halfedge(e)
        self._signpost_angle[he] = forward_angle
        self._signpost_angle[self._mesh.twin(he)] = reverse_angle
        self._vectors_in_vertex()[he] = self.halfedge_vector(he)
        self._vectors_in_vertex()[self._mesh.twin(he)] = self.halfedge_vector(
            self._mesh.twin(he)
        )
        self._update_face_basis(self._mesh.face(he))
        self._update_face_basis(self._mesh.face(self._mesh.twin(he)))
        self._edge_is_original[e] = is_original
        self._input_edge[e] = e.index() if is_original else -1
        self._mark_fresh()

    def insert_vertex(mut self, point: SurfacePoint) raises -> Vertex:
        """Inserts a vertex at a point of the triangulation: in a face,
        splitting it in three, or on an edge, splitting it and the faces
        beside it.

        Args:
            point: A point of the triangulation, in a face or on an edge.

        Returns:
            The new vertex.

        Raises:
            Error: If the point is at a vertex, or placing the vertex on
                the input fails.
        """
        if point.type == SurfacePointType.VERTEX:
            raise Error("insert_vertex: cannot insert a vertex at a vertex")
        if point.type == SurfacePointType.EDGE:
            return self._mesh.vertex(self._insert_vertex_edge(point).front)
        return self._insert_vertex_face(point)

    def insert_circumcenter(mut self, f: Face) raises -> Vertex:
        """Inserts a vertex at a face's circumcenter, traced from its
        barycenter; if a fixed edge is in the way, at that edge's midpoint
        instead.

        Args:
            f: A face.

        Returns:
            The new vertex.

        Raises:
            Error: If the trace or the insertion does.
        """
        return self.insert_vertex(self._circumcenter_target(f))

    def insert_barycenter(mut self, f: Face) raises -> Vertex:
        """Inserts a vertex at a face's barycenter.

        Args:
            f: A face.

        Returns:
            The new vertex.

        Raises:
            Error: If the insertion does.
        """
        return self.insert_vertex(SurfacePoint(f, Vector3.constant(1.0 / 3.0)))

    def split_edge(mut self, he: Halfedge, t: Float64) raises -> Halfedge:
        """Splits an edge at a point along a halfedge.

        Args:
            he: A halfedge.
            t: Where along it, from 0 at its tail to 1 at its tip.

        Returns:
            The halfedge leaving the new vertex toward the tip of the
            edge's first halfedge.

        Raises:
            Error: If placing the vertex on the input fails.
        """
        return self._insert_vertex_edge(
            SurfacePoint.along_halfedge(self._mesh, he, t)
        ).front

    def remove_inserted_vertex(mut self, v: Vertex) raises -> Face:
        """Removes an inserted vertex: flips edges at it until it has
        three, then merges its three faces.

        Input vertices and vertices on fixed edges are not removed.

        Args:
            v: A vertex.

        Returns:
            The merged face, or the null `Face()` if the vertex was not
            removed (an input vertex, on a fixed edge, or no flip could
            bring it to degree three).

        Raises:
            Error: If updating the geometry does.
        """
        var q = _RefineQueues(self._mesh)
        return self._remove_inserted_vertex[False](v, q, _NoRefinement())

    # ===------------------------------------------------------------------=== #
    # Geometry helpers
    # ===------------------------------------------------------------------=== #

    def halfedge_vector(self, he: Halfedge) -> Vector2:
        """Returns a halfedge as a vector in its tail vertex's tangent
        space: its signpost scaled to `2 pi` (`pi` on the boundary), and
        its length.

        Args:
            he: A halfedge.

        Returns:
            The vector.
        """
        var scale = 1.0 / self._vertex_angle_scaling(self._mesh.vertex(he))
        return Vector2.from_angle(
            self._signpost_angle[he] * scale
        ) * self._length(he)

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    @always_inline
    def _length(self, h: Halfedge) -> Float64:
        """Returns the length of a halfedge's edge."""
        return self._c.edge_lengths.unsafe_value()[self._mesh.edge(h)]

    def _lengths(mut self) -> ref[self] EdgeData[Float64]:
        """Returns the edge lengths, to set."""
        return Pointer(
            to=self._c.edge_lengths.unsafe_value()
        ).unsafe_origin_cast[origin_of(self)]()[]

    def _angle_sums(mut self) -> ref[self] VertexData[Float64]:
        """Returns the maintained vertex angle sums, to set."""
        return Pointer(
            to=self._c.vertex_angle_sums.unsafe_value()
        ).unsafe_origin_cast[origin_of(self)]()[]

    def _vectors_in_face(mut self) -> ref[self] HalfedgeData[Vector2]:
        """Returns the maintained halfedge vectors in faces, to set."""
        return Pointer(
            to=self._c.halfedge_vectors_in_face.unsafe_value()
        ).unsafe_origin_cast[origin_of(self)]()[]

    def _vectors_in_vertex(mut self) -> ref[self] HalfedgeData[Vector2]:
        """Returns the maintained halfedge vectors in vertices, to set."""
        return Pointer(
            to=self._c.halfedge_vectors_in_vertex.unsafe_value()
        ).unsafe_origin_cast[origin_of(self)]()[]

    def _sync_all(mut self) raises:
        """Syncs every container to the mesh after it grew."""
        self._c.edge_lengths.unsafe_value().sync(self._mesh)
        self._c.vertex_angle_sums.unsafe_value().sync(self._mesh)
        self._c.halfedge_vectors_in_face.unsafe_value().sync(self._mesh)
        self._c.halfedge_vectors_in_vertex.unsafe_value().sync(self._mesh)
        self._vertex_locations.sync(self._mesh)
        self._signpost_angle.sync(self._mesh)
        self._edge_is_original.sync(self._mesh)
        self._input_edge.sync(self._mesh)
        if self._marked_edges:
            self._marked_edges.value().sync(self._mesh)

    def _mark_fresh(mut self) raises:
        """Records that the maintained quantities match the mutated mesh:
        drops the others, and recomputes those still required."""
        comptime for quantity in range(Quantity.COUNT):
            comptime if not _maintained(quantity):
                self._c.drop(quantity)
        self._c.tick = self._mesh.modification_tick()
        self._c.input_changed = False
        comptime for quantity in range(Quantity.COUNT):
            comptime if Quantity.level(quantity) <= GeometryLevel.INTRINSIC:
                comptime if not _maintained(quantity):
                    if self._c.counts[quantity] > 0:
                        self._ensure[quantity]()

    def _vertex_angle_scaling(self, v: Vertex) -> Float64:
        """Returns a vertex's angle sum over `2 pi` (`pi` on the boundary)."""
        var total = PI if self._mesh.is_boundary(v) else 2.0 * PI
        return self._c.vertex_angle_sums.unsafe_value()[v] / total

    def _standardize_angle(self, v: Vertex, angle: Float64) -> Float64:
        """Maps an angle at a vertex into `[0, angle sum)` (unchanged on the
        boundary, where angles do not wrap around)."""
        if self._mesh.is_boundary(v):
            return angle
        var total = self._c.vertex_angle_sums.unsafe_value()[v]
        var a = libm_fmod(angle, total)
        if a < 0:
            a += total
        return a

    def _rescaled_vertex_vector(
        self, v: Vertex, angle: Float64, length: Float64
    ) -> Vector2:
        """Returns a vector at a vertex from its signpost angle and length."""
        var scale = 1.0 / self._vertex_angle_scaling(v)
        return Vector2.from_angle(angle * scale) * length

    def _layout_diamond(self, he: Halfedge) -> _Diamond:
        """Lays out the two triangles beside a halfedge's edge."""
        var he_a1 = self._mesh.next(he)
        var he_a2 = self._mesh.next(he_a1)
        var he_b0 = self._mesh.twin(he)
        var he_b1 = self._mesh.next(he_b0)
        var he_b2 = self._mesh.next(he_b1)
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
        ref in_face = self._c.halfedge_vectors_in_face.unsafe_value()
        var h = self._mesh.halfedge(f)
        return _Corners(
            Vector2(0.0, 0.0),
            in_face[h],
            -in_face[self._mesh.next(self._mesh.next(h))],
        )

    def _update_face_basis(mut self, f: Face):
        """Recomputes a face's halfedge vectors, as
        `compute_halfedge_vectors_in_face()` does."""
        var he_ab = self._mesh.halfedge(f)
        var he_bc = self._mesh.next(he_ab)
        var he_ca = self._mesh.next(he_bc)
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

    def _update_angle_from_cw_neighbor(mut self, he: Halfedge):
        """Sets a halfedge's signpost from its clockwise neighbor's and the
        corner angle between them (first or last in a boundary wedge)."""
        if not self._mesh.is_interior(he):
            self._signpost_angle[he] = self._c.vertex_angle_sums.unsafe_value()[
                self._mesh.vertex(he)
            ]
        elif not self._mesh.is_interior(self._mesh.twin(he)):
            self._signpost_angle[he] = 0.0
        else:
            var cw = self._mesh.next(self._mesh.twin(he))
            var angle = self._signpost_angle[cw] + self.corner_angle(
                self._mesh.corner(cw)
            )
            self._signpost_angle[he] = self._standardize_angle(
                self._mesh.vertex(he), angle
            )
        self._vectors_in_vertex()[he] = self.halfedge_vector(he)

    def _flip(mut self, e: Edge, new_length: Float64) raises -> Bool:
        """Flips an edge to a new length, updating the signposts and face
        bases; false if the length is not finite or the flip impossible."""
        if not isfinite(new_length):
            return False
        if not self._mesh.flip(e, False):
            return False
        self._lengths()[e] = new_length
        var he = self._mesh.halfedge(e)
        self._update_angle_from_cw_neighbor(he)
        self._update_angle_from_cw_neighbor(self._mesh.twin(he))
        self._update_face_basis(self._mesh.face(he))
        self._update_face_basis(self._mesh.face(self._mesh.twin(he)))
        self._edge_is_original[e] = False
        self._input_edge[e] = -1
        self._mark_fresh()
        return True

    def _insert_vertex_edge(mut self, point: SurfacePoint) raises -> _Split:
        """Inserts a vertex on an edge: geometry-central's
        `insertVertex_edge`."""
        var e = point.edge
        var t = point.t_edge
        var he = self._mesh.halfedge(e)
        var fa = self._mesh.face(he)
        var fb = self._mesh.face(self._mesh.twin(he))
        var on_boundary = self._mesh.is_boundary_loop(fb)

        var back_len = t * self._length(he)
        var front_len = (1.0 - t) * self._length(he)
        var ia = halfedge_index_in_triangle(self._mesh, he)
        var ca = self._vertex_coordinates_in_triangle(fa)
        var pos_a = (1.0 - t) * ca[ia] + t * ca[(ia + 1) % 3]
        var a_len = (pos_a - ca[(ia + 2) % 3]).norm()
        var b_len = -777.0
        if not on_boundary:
            var ib = halfedge_index_in_triangle(self._mesh, self._mesh.twin(he))
            var cb = self._vertex_coordinates_in_triangle(fb)
            var pos_b = t * cb[ib] + (1.0 - t) * cb[(ib + 1) % 3]
            b_len = (pos_b - cb[(ib + 2) % 3]).norm()

        var along = self._input_edge[e]
        var prev = self._mesh.vertex(he)
        var next = self._mesh.tip_vertex(he)
        var front = self._mesh.split_edge_triangular(e)
        self._sync_all()
        self._edge_is_original[e] = False
        var new_v = self._mesh.vertex(front)
        self._angle_sums()[new_v] = PI if on_boundary else 2.0 * PI

        var lens = SIMD[DType.float64, 4](front_len, a_len, back_len, b_len)
        var cur = front
        var back = Halfedge()
        for i in range(3 if on_boundary else 4):
            self._lengths()[self._mesh.edge(cur)] = lens[i]
            if i == 2:
                back = cur
            cur = self._mesh.twin(self._mesh.next(self._mesh.next(cur)))

        # both halves lie along the split edge's input edge, if any
        self._input_edge[self._mesh.edge(front)] = along
        self._input_edge[self._mesh.edge(back)] = along
        self._resolve_new_vertex(
            new_v, point, _Along(along, prev, next, front, back)
        )
        # a marked edge's halves stay marked
        if self._marked_edges and self._marked_edges.value()[e]:
            self._marked_edges.value()[self._mesh.edge(front)] = True
            self._marked_edges.value()[self._mesh.edge(back)] = True
        self._mark_fresh()
        return _Split(front, back)

    def _insert_vertex_face(mut self, point: SurfacePoint) raises -> Vertex:
        """Inserts a vertex in a face: geometry-central's
        `insertVertex_face`."""
        var f = point.face
        var coords = self._vertex_coordinates_in_triangle(f)
        var new_coord = (
            point.face_coords[1] * coords[1] + point.face_coords[2] * coords[2]
        )
        var new_lengths = SIMD[DType.float64, 4](0.0)
        var old_halfedges = List[Halfedge](length=3, fill=Halfedge())
        var i = 0
        for he in self._mesh.adjacent_halfedges(f):
            new_lengths[i] = (new_coord - coords[i]).norm()
            if not isfinite(new_lengths[i]):
                raise Error("insert_vertex: a new edge length is not finite")
            old_halfedges[i] = he
            i += 1

        var new_v = self._mesh.insert_vertex(f)
        self._sync_all()
        self._angle_sums()[new_v] = 2.0 * PI
        for j in range(3):
            for he in self._mesh.outgoing_halfedges(new_v):
                if self._mesh.next(he) == old_halfedges[j]:
                    self._lengths()[self._mesh.edge(he)] = new_lengths[j]

        self._resolve_new_vertex(new_v, point, _Along.none())
        self._mark_fresh()
        return new_v

    def _resolve_new_vertex(
        mut self, new_v: Vertex, point: SurfacePoint, along: _Along
    ) raises:
        """Gives a new vertex its signposts, its faces' bases, and its
        location on the input (interpolated along the input edge the split
        edge lies along, else traced from a neighbor): geometry-central's
        `resolveNewVertex`."""
        var incoming = List[Halfedge]()
        for he in self._mesh.incoming_halfedges(new_v):
            incoming.append(he)
        for he in incoming:
            self._update_angle_from_cw_neighbor(he)
        var faces = List[Face]()
        for f in self._mesh.adjacent_faces(new_v):
            faces.append(f)
        for f in faces:
            self._update_face_basis(f)

        # trace from an input vertex if one is a neighbor, else another
        # vertex, not along the boundary; the nearest first
        var input_trace_he = self._mesh.twin(self._mesh.halfedge(new_v))
        var best_score = 9999
        var best_length = 0.0
        for he in incoming:
            var length = self._length(he)
            var score = 2
            if (
                self._vertex_locations[self._mesh.vertex(he)].type
                == SurfacePointType.VERTEX
            ):
                score = 1
            if self._mesh.is_boundary(self._mesh.edge(he)):
                score = 3
            if score < best_score or (
                score == best_score and length < best_length
            ):
                best_score = score
                best_length = length
                input_trace_he = he

        var position: SurfacePoint
        var outgoing: Vector2
        if point.type == SurfacePointType.EDGE and along.edge >= 0:
            # on an input edge: interpolate between the neighbors along it,
            # the first signpost along its halfedge (geometry-central does
            # so on the boundary only)
            ref input_mesh = self._input_geom.mesh()
            var orig_edge = input_mesh.edge(along.edge)
            var t_prev = self._t_along(orig_edge, along.prev)
            var t_next = self._t_along(orig_edge, along.next)
            var t = point.t_edge
            position = SurfacePoint(orig_edge, (1.0 - t) * t_prev + t * t_next)
            var first = along.front if t_next > t_prev else along.back
            input_trace_he = self._mesh.twin(first)
            outgoing = Vector2(1.0, 0.0)
        else:
            var result = trace_geodesic(
                self._input_geom,
                self._vertex_locations[self._mesh.vertex(input_trace_he)],
                self.halfedge_vector(input_trace_he),
            )
            position = result.end_point
            outgoing = -result.ending_dir

        self._vertex_locations[new_v] = position
        # align the new vertex's tangent space with the input's there
        var incoming_angle = self._standardize_angle(new_v, outgoing.arg())
        if not self._mesh.is_interior(input_trace_he):
            incoming_angle = 0.0
        var first = self._mesh.twin(input_trace_he)
        self._signpost_angle[first] = incoming_angle
        self._vectors_in_vertex()[first] = self.halfedge_vector(first)
        var cur = self._mesh.twin(self._mesh.next(self._mesh.next(first)))
        while True:
            self._update_angle_from_cw_neighbor(cur)
            if not self._mesh.is_interior(cur):
                break
            cur = self._mesh.twin(self._mesh.next(self._mesh.next(cur)))
            if cur == first:
                break

    def _t_along(self, input_edge: Edge, v: Vertex) raises -> Float64:
        """Returns where a vertex located on an input edge is along it."""
        ref input_mesh = self._input_geom.mesh()
        ref p = self._vertex_locations[v]
        var h = input_mesh.halfedge(input_edge)
        if p.type == SurfacePointType.VERTEX:
            if p.vertex == input_mesh.vertex(h):
                return 0.0
            if p.vertex == input_mesh.tip_vertex(h):
                return 1.0
        elif p.type == SurfacePointType.EDGE and p.edge == input_edge:
            return p.t_edge
        raise Error(
            "split_edge: a neighbor of a vertex on an input edge is not on it"
        )

    def _circumcenter_target(mut self, f: Face) raises -> SurfacePoint:
        """Returns where `insert_circumcenter()` inserts: the circumcenter,
        traced from the barycenter, or the midpoint of a fixed edge in the
        way."""
        var he0 = self._mesh.halfedge(f)
        var a = self._length(self._mesh.next(he0))
        var b = self._length(self._mesh.next(self._mesh.next(he0)))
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
        if self._marked_edges:
            # lend the marks to the trace rather than copying them
            options.barrier_edges = self._marked_edges.take()
        var result: TraceGeodesicResult
        try:
            result = trace_geodesic(
                self, f, barycenter, circumcenter - barycenter, options
            )
        except err:
            if options.barrier_edges:
                self._marked_edges = options.barrier_edges.take()
            raise err^
        if options.barrier_edges:
            self._marked_edges = options.barrier_edges.take()
        var point = result.end_point
        if point.type == SurfacePointType.EDGE:
            point.t_edge = 0.5
        return point

    def _entry(self, f: Face) -> _Entry:
        """Returns a face's refinement queue entry: faces with a fixed edge
        first, then by area (truncated: faces of equal area, as the halves
        of a face split at an edge's midpoint, go in index order whatever
        the rounding)."""
        var area = self.face_area(f)
        var weight = area
        for e in self._mesh.adjacent_edges(f):
            if self.is_fixed(e):
                weight = inf[DType.float64]()
        return _Entry(_key(weight), _key(area), f.index(), area)

    def _queue_neighbor_edges(self, e: Edge, mut q: _RefineQueues) raises:
        """Queues the four edges around a flipped edge."""
        var he = self._mesh.halfedge(e)
        var he_n = self._mesh.next(he)
        var he_tn = self._mesh.next(self._mesh.twin(he))
        q.push_edge(self._mesh, self._mesh.edge(he_n))
        q.push_edge(self._mesh, self._mesh.edge(self._mesh.next(he_n)))
        q.push_edge(self._mesh, self._mesh.edge(he_tn))
        q.push_edge(self._mesh, self._mesh.edge(self._mesh.next(he_tn)))

    def _after_refine_flip(
        self,
        e: Edge,
        mut q: _RefineQueues,
        should_refine: Some[RefinementPredicate],
    ) raises:
        """Queues what a flip during refinement may have broken: its two
        faces, and the four edges around it."""
        q.n_flips += 1
        var he = self._mesh.halfedge(e)
        for nf in [self._mesh.face(he), self._mesh.face(self._mesh.twin(he))]:
            if should_refine.should_refine(self, nf):
                q.push_face(self._entry(nf))
        self._queue_neighbor_edges(e, q)

    def _flip_from_queue(
        mut self, mut q: _RefineQueues, should_refine: Some[RefinementPredicate]
    ) raises:
        """Flips the queued edges that are not Delaunay, queueing what each
        flip affects."""
        while q.has_edges():
            var e = q.pop_edge()
            if self._mesh.is_dead(e):
                continue
            q.in_queue[e] = False
            if self.flip_edge_if_not_delaunay(e):
                self._after_refine_flip(e, q, should_refine)

    def _insert_circumcenter_refining(
        mut self,
        f: Face,
        mut q: _RefineQueues,
        should_refine: Some[RefinementPredicate],
    ) raises -> Vertex:
        """Inserts a face's circumcenter during refinement; if that splits
        a fixed edge, flips to Delaunay and removes the inserted vertices
        near the split (geometry-central's split callback)."""
        var point = self._circumcenter_target(f)
        if point.type != SurfacePointType.EDGE:
            return self._insert_vertex_face(point)
        var split = self._insert_vertex_edge(point)
        var new_v = self._mesh.vertex(split.front)
        var radius = max(self._length(split.front), self._length(split.back))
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
            var v = self._mesh.vertex(n.index)
            if (
                v == new_v
                or self.is_on_fixed_edge(v)
                or self._vertex_locations[v].type == SurfacePointType.VERTEX
            ):
                continue
            var merged = self._remove_inserted_vertex[True](v, q, should_refine)
            if merged != Face():
                for ne in self._mesh.adjacent_edges(merged):
                    q.push_edge(self._mesh, ne)
                if should_refine.should_refine(self, merged):
                    q.push_face(self._entry(merged))
        return new_v

    def _remove_inserted_vertex[
        refining: Bool
    ](
        mut self,
        v: Vertex,
        mut q: _RefineQueues,
        should_refine: Some[RefinementPredicate],
    ) raises -> Face:
        """Removes an inserted vertex (`remove_inserted_vertex()`), queueing
        what each flip affects when refining."""
        if self._vertex_locations[v].type == SurfacePointType.VERTEX:
            return Face()
        if self.is_on_fixed_edge(v):
            return Face()
        var iterations = 0
        while self._mesh.degree(v) != 3:
            var edges = List[Edge]()
            for e in self._mesh.adjacent_edges(v):
                edges.append(e)
            var any_flipped = False
            for e in edges:
                if self.flip_edge_if_possible(e):
                    any_flipped = True
                    comptime if refining:
                        self._after_refine_flip(e, q, should_refine)
                    break
            if not any_flipped or iterations > 10 * self._mesh.degree(v):
                return Face()
            iterations += 1
        var merged = self._mesh.remove_vertex(v)
        if merged == Face():
            return Face()
        self._sync_all()
        self._update_face_basis(merged)
        self._mark_fresh()
        return merged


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
