# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# signpost_intrinsic_triangulation.h and .ipp, and src/surface/
# signpost_intrinsic_triangulation.cpp (commit 019669d, MIT License,
# Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Maintains an intrinsic triangulation of a surface with signposts.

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
Tracing every edge gives the common subdivision
(`common_subdivision()`).

It is an `IntrinsicTriangulation` (see `intrinsic_triangulation` for
flipping, refinement, and the shared queries), and so an
`IntrinsicGeometry` of its own mesh. Its halfedge vectors in vertices come
from the signposts. Inserted vertices on the boundary stay on the input's
boundary edges.

*Differences from geometry-central:*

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
- Removing a vertex whose last three neighbors are not distinct returns
  the null `Face()` (geometry-central updates the null face's basis).
- The common subdivision is built without compressing the mesh (handles
  held across it stay valid), and records an `EDGE_PARALLEL` marker for
  every edge along an input edge: geometry-central's loop stops before
  the last pair of points along each input edge, so it recorded none of
  the 85 for an unflipped grid (its integer coordinates subdivision
  records all 85).

The tracer's own difference (`trace_geodesic`: a trace ending within
rounding of an edge ends on it) matters here: points on edges, as
equivalent points of input edges often are, come out on them. The
differences shared with the integer coordinates triangulation are in
`intrinsic_triangulation`.

Examples:

```mojo
var tri = SignpostIntrinsicTriangulation(geom)
_ = tri.flip_to_delaunay()
var path = tri.trace_intrinsic_halfedge_along_input(h)
var p = tri.equivalent_point_on_intrinsic(SurfacePoint(f, bary))
```
"""

from std.math import isfinite

from mogeometry.errors import GeometryError
from mogeometry.surface.barycentric_coordinate_helpers import (
    halfedge_index_in_triangle,
)
from mogeometry.surface.base_geometry_interface import (
    GeometryCache,
    GeometryLevel,
    Quantity,
    depends,
    unsafe_widen,
)
from mogeometry.surface.common_subdivision import (
    CSIntersectionType,
    CommonSubdivision,
)
from mogeometry.surface.edge_length_geometry import EdgeLengthGeometry
from mogeometry.surface.halfedge_element_types import (
    Edge,
    EdgeData,
    Face,
    Halfedge,
    HalfedgeData,
    Vertex,
)
from mogeometry.surface.intrinsic_geometry_interface import (
    IntrinsicGeometry,
    intrinsic_dependencies,
)
from mogeometry.surface.intrinsic_triangulation import (
    IntrinsicTriangulation,
    _Corners,
    _Split,
    _TriangulationCore,
    _maintained,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.surface_point import SurfacePoint, SurfacePointType
from mogeometry.surface.trace_geodesic import (
    TraceOptions,
    trace_geodesic,
    trim_trace_result,
)
from mogeometry.utilities.utilities import PI, libm_fmod
from mogeometry.utilities.vector2 import Vector2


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


# ===----------------------------------------------------------------------=== #
# SignpostIntrinsicTriangulation
# ===----------------------------------------------------------------------=== #


struct SignpostIntrinsicTriangulation(IntrinsicTriangulation):
    """Represents an intrinsic triangulation atop an input mesh by its
    edge lengths, signposts, and vertex locations: geometry-central's
    `SignpostIntrinsicTriangulation`.

    It conforms to `IntrinsicTriangulation`, and so to `IntrinsicGeometry`
    (of its own mesh, `mesh()`); see the module doc string.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _mesh: ManifoldSurfaceMesh
    """The triangulation's connectivity."""
    var _c: GeometryCache
    """The computed quantities; the edge lengths are the input."""
    var _shared: _TriangulationCore
    """The input, the vertex locations, the marked edges, the event log."""
    var _signpost_angle: HalfedgeData[Float64]
    """Each halfedge's direction at its tail, in radians from the vertex's
    first halfedge, in `[0, angle sum)` (not scaled to `2 pi`)."""
    var _edge_is_original: EdgeData[Bool]
    """Whether each edge is an input edge never flipped or split."""
    var _input_edge: EdgeData[Int]
    """The index of the input edge each edge lies along (an input edge, or
    a piece of one split), or -1."""
    var _cs: Optional[CommonSubdivision]
    """The common subdivision, if built since the last mutation."""
    var _cs_tick: Int
    """The mesh's modification tick when it was built."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self, mut input: Some[IntrinsicGeometry]
    ) raises GeometryError:
        """Creates the triangulation of an input mesh, a copy of it at
        first.

        Args:
            input: The input geometry: a compressed triangle mesh and its
                edge lengths (copied; it is not changed but for its
                required quantities).

        Raises:
            GeometryError: If the input mesh is not compressed or not a
                triangle mesh.
        """
        if not input.mesh().is_compressed():
            raise GeometryError(
                .unsupported,
                (
                    "SignpostIntrinsicTriangulation: the input mesh must be"
                    " compressed (call compress())"
                ),
            )
        if not input.mesh().is_triangular():
            raise GeometryError(
                .unsupported,
                (
                    "SignpostIntrinsicTriangulation: the input must be a"
                    " triangle mesh"
                ),
            )
        input.require[Quantity.EDGE_LENGTHS]()
        var input_lengths = input.edge_lengths().copy()
        input.unrequire[Quantity.EDGE_LENGTHS]()
        var lengths = input_lengths.copy()
        self._mesh = input.mesh().copy()
        self._shared = _TriangulationCore(
            EdgeLengthGeometry(input.mesh().copy(), input_lengths^),
            self._mesh,
        )
        lengths.sync(self._mesh)
        self._c = GeometryCache(self._mesh.modification_tick())
        self._c.edge_lengths = lengths^
        self._c.computed |= UInt64(1) << UInt64(Quantity.EDGE_LENGTHS)
        self._c.counts[Quantity.EDGE_LENGTHS] = 1
        self._signpost_angle = HalfedgeData[Float64](self._mesh, 0.0)
        self._edge_is_original = EdgeData[Bool](self._mesh, True)
        self._input_edge = EdgeData[Int](self._mesh, -1)
        self._cs = None
        self._cs_tick = -1

        self._shared.input.require[Quantity.VERTEX_ANGLE_SUMS]()
        self._shared.input.require[Quantity.HALFEDGE_VECTORS_IN_VERTEX]()
        self._shared.input.require[Quantity.HALFEDGE_VECTORS_IN_FACE]()

        for v in self._mesh.vertices():
            self._shared.vertex_locations[v] = SurfacePoint(
                self._shared.input.mesh().vertex(v.index())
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
        return unsafe_widen[origin](self._mesh)

    def _core(ref self) -> ref[self] _TriangulationCore:
        """Returns the shared state.

        Returns:
            A reference to it.
        """
        # SAFETY: `_shared` is part of `self`, so it lives as long as the
        # reference's origin, `self`.
        return Pointer(to=self._shared).unsafe_origin_cast[origin_of(self)]()[]

    def _cache(ref self) -> ref[self] GeometryCache:
        """Returns the stored quantities.

        Returns:
            A reference to the cache.
        """
        # SAFETY: `_c` is part of `self`, so it lives as long as the reference's
        # origin, `self`.
        return Pointer(to=self._c).unsafe_origin_cast[origin_of(self)]()[]

    def _sync_input(mut self) raises GeometryError:
        """Syncs the edge lengths to the mesh.

        Raises:
            GeometryError: If `MeshData.sync()` does.
        """
        # SAFETY: the constructor sets the edge lengths, and nothing drops them:
        # they are the input.
        self._c.edge_lengths.unsafe_value().sync(self._mesh)

    def _compute[quantity: Int](mut self) raises GeometryError:
        """Computes a quantity: the halfedge vectors in vertices from the
        signposts, the rest from the edge lengths.

        Parameters:
            quantity: The quantity.

        Raises:
            GeometryError: If a face is not a triangle.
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

    @staticmethod
    def _held(quantity: Int) -> Int:
        """Returns 1 for the quantities the constructor requires, which
        mutations maintain.

        Args:
            quantity: The quantity.

        Returns:
            The count.
        """
        return 1 if _maintained(quantity) else 0

    # ===------------------------------------------------------------------=== #
    # Accessors
    # ===------------------------------------------------------------------=== #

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

    def common_subdivision(
        mut self,
    ) raises GeometryError -> ref[self] CommonSubdivision:
        """Returns the common subdivision of the input mesh (`A`) and the
        triangulation (`B`), building it (by tracing every edge) if the
        triangulation changed since.

        Every edge along an input edge gets its `EDGE_PARALLEL` marker
        (geometry-central's signpost subdivision records none).

        Returns:
            A reference to it (valid until the next mutation).

        Raises:
            GeometryError: If a trace is not a path of edge crossings.
        """
        if not self._cs or self._cs_tick != self._mesh.modification_tick():
            self._cs = self._build_common_subdivision()
            self._cs_tick = self._mesh.modification_tick()
        # SAFETY: `_cs` was just built, or found present, above. The subdivision
        # is part of `self`, so it lives as long as the reference's origin,
        # `self`.
        return Pointer(to=self._cs.unsafe_value()).unsafe_origin_cast[
            origin_of(self)
        ]()[]

    def common_subdivision_copy(
        mut self,
    ) raises GeometryError -> CommonSubdivision:
        """Returns a copy of the common subdivision (`common_subdivision()`).

        Returns:
            The subdivision.

        Raises:
            GeometryError: If building it fails.
        """
        return self.common_subdivision().copy()

    def check_edge_original(self, e: Edge) -> Bool:
        """Returns whether an edge is an input edge never flipped or split.

        Args:
            e: An edge.

        Returns:
            Its `edge_is_original()` flag.
        """
        return self._edge_is_original[e]

    # Marked edges.

    # ===------------------------------------------------------------------=== #
    # Immediates
    # ===------------------------------------------------------------------=== #

    # ===------------------------------------------------------------------=== #
    # Queries
    # ===------------------------------------------------------------------=== #

    def trace_intrinsic_halfedge_along_input(
        mut self, he: Halfedge, trim_end: Bool = True
    ) raises GeometryError -> List[SurfacePoint]:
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
            GeometryError: If the trace does.
        """
        var tail = self._mesh.vertex(he)
        var tip = self._mesh.tip_vertex(he)
        if self._edge_is_original[self._mesh.edge(he)]:
            if (
                self._shared.vertex_locations[tail].type
                != SurfacePointType.VERTEX
                or self._shared.vertex_locations[tip].type
                != SurfacePointType.VERTEX
            ):
                raise GeometryError(
                    .mismatch, "the original edge flags are out of date"
                )
            return [
                self._shared.vertex_locations[tail],
                self._shared.vertex_locations[tip],
            ]
        # so is a piece of an input edge, by its ends' locations
        if self._input_edge[self._mesh.edge(he)] >= 0:
            return [
                self._shared.vertex_locations[tail],
                self._shared.vertex_locations[tip],
            ]
        var options = TraceOptions(
            include_path=True, max_iters=self._mesh.n_faces() * 10
        )
        var result = trace_geodesic(
            self._shared.input,
            self._shared.vertex_locations[tail],
            self.halfedge_vector(he),
            options,
        )
        ref end = self._shared.vertex_locations[tip]
        if trim_end and end.type == SurfacePointType.VERTEX:
            var trimmed = result.copy()
            if trim_trace_result(
                self._shared.input.mesh(), trimmed, end.vertex
            ):
                trimmed.path_points.append(end)
                return trimmed.path_points.copy()
        return result.path_points.copy()

    def trace_input_halfedge_along_intrinsic(
        mut self, input_he: Halfedge, trim_end: Bool = True
    ) raises GeometryError -> List[SurfacePoint]:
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
            GeometryError: If the trace does.
        """
        ref input_mesh = self._shared.input.mesh()
        var tail = self._mesh.vertex(input_mesh.vertex(input_he).index())
        var tip = self._mesh.vertex(input_mesh.tip_vertex(input_he).index())
        var chain = self._chain_along(input_he, tail, tip)
        if chain:
            return chain.take()
        var options = TraceOptions(
            include_path=True, max_iters=input_mesh.n_faces() * 10
        )
        var vec = self._shared.input.halfedge_vectors_in_vertex()[input_he]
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
        ref input_mesh = self._shared.input.mesh()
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
                ref p = self._shared.vertex_locations[w]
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

    def equivalent_point_on_intrinsic(
        mut self, point_on_input: SurfacePoint
    ) raises GeometryError -> SurfacePoint:
        """Returns the point of the triangulation at a point of the input.

        An input vertex is its vertex; any other point is found by
        tracing from the vertex of its input face it is farthest from (the
        smallest barycentric coordinate).

        Args:
            point_on_input: A point of the input mesh.

        Returns:
            The same point of the surface, on the triangulation.

        Raises:
            GeometryError: If the trace does.
        """
        ref input_mesh = self._shared.input.mesh()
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
        ref in_face = self._shared.input.halfedge_vectors_in_face()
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
            total / self._shared.input.vertex_angle_sums()[trace_vertex]
        )
        var dir = self._shared.input.halfedge_vectors_in_vertex()[
            trace_he
        ].unit() * Vector2.from_angle(scaled)
        var trace_vec = dir * vec.norm()
        var start = SurfacePoint(self._mesh.vertex(trace_vertex.index()))
        return trace_geodesic(self, start, trace_vec).end_point

    def equivalent_point_on_input(
        mut self, point_on_intrinsic: SurfacePoint
    ) raises GeometryError -> SurfacePoint:
        """Returns the point of the input at a point of the triangulation.

        A vertex is its location; any other point is found by tracing from
        the vertex of its face it is farthest from (the smallest
        barycentric coordinate).

        Args:
            point_on_intrinsic: A point of the triangulation.

        Returns:
            The same point of the surface, on the input mesh.

        Raises:
            GeometryError: If the trace does.
        """
        if point_on_intrinsic.type == SurfacePointType.VERTEX:
            return self._shared.vertex_locations[point_on_intrinsic.vertex]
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
            self._shared.input,
            self._shared.vertex_locations[trace_vertex],
            trace_vec,
        ).end_point

    # ===------------------------------------------------------------------=== #
    # High-level mutators
    # ===------------------------------------------------------------------=== #

    # ===------------------------------------------------------------------=== #
    # Low-level mutators
    # ===------------------------------------------------------------------=== #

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
            GeometryError: If updating the geometry does.
        """
        if self.is_fixed(e):
            return False
        if self.edge_cotan_weight(e) > -self._shared.triangle_test_eps:
            return False
        var d = self._layout_diamond(self._mesh.halfedge(e))
        return self._flip(e, (d.p1 - d.p3).norm())

    def flip_edge_if_possible(mut self, e: Edge) raises GeometryError -> Bool:
        """Flips an edge if the two triangles beside it form a convex
        quadrilateral.

        Args:
            e: An edge.

        Returns:
            Whether it was flipped (not if it is fixed, the new triangles
            would have areas under `triangle_test_eps` of the
            quadrilateral's, or the flip is not possible).

        Raises:
            GeometryError: If updating the geometry does.
        """
        if self.is_fixed(e):
            return False
        var d = self._layout_diamond(self._mesh.halfedge(e))
        var a1 = (d.p1 - d.p0).cross(d.p3 - d.p0)
        var a2 = (d.p3 - d.p2).cross(d.p1 - d.p2)
        var area_eps = self._shared.triangle_test_eps * (a1 + a2)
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
    ) raises GeometryError:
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
            GeometryError: If the edge cannot be flipped.
        """
        for _ in range(3 if reverse_flip else 1):
            if not self._mesh.flip(e, False):
                raise GeometryError(
                    .unsupported, "flip_edge_manual: could not flip the edge"
                )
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
        self._record_flip(e)

    def insert_vertex(
        mut self, point: SurfacePoint
    ) raises GeometryError -> Vertex:
        """Inserts a vertex at a point of the triangulation: in a face,
        splitting it in three, or on an edge, splitting it and the faces
        beside it.

        Args:
            point: A point of the triangulation, in a face or on an edge.

        Returns:
            The new vertex.

        Raises:
            GeometryError: If the point is at a vertex, or placing the vertex on
                the input fails.
        """
        if point.type == SurfacePointType.VERTEX:
            raise GeometryError(
                .unsupported,
                "insert_vertex: cannot insert a vertex at a vertex",
            )
        if point.type == SurfacePointType.EDGE:
            return self._mesh.vertex(self._insert_vertex_edge(point).front)
        return self._insert_vertex_face(point)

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
            GeometryError: If placing the vertex on the input fails.
        """
        return self._insert_vertex_edge(
            SurfacePoint.along_halfedge(self._mesh, he, t)
        ).front

    def remove_inserted_vertex(
        mut self, v: Vertex
    ) raises GeometryError -> Face:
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
            GeometryError: If updating the geometry does.
        """
        if self._shared.vertex_locations[v].type == SurfacePointType.VERTEX:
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

    def _sync_all(mut self) raises GeometryError:
        """Syncs every container to the mesh after it grew."""
        # SAFETY: the constructor sets the edge lengths, the input, and requires
        # the other three, which mutations maintain. `purge()` keeps what is
        # required, `unrequire()` does not undo the constructor's requirements
        # (`_held()`), and `refresh()` computes them again (the mesh stays
        # triangular, so that cannot fail).
        self._c.edge_lengths.unsafe_value().sync(self._mesh)
        self._c.vertex_angle_sums.unsafe_value().sync(self._mesh)
        self._c.halfedge_vectors_in_face.unsafe_value().sync(self._mesh)
        self._c.halfedge_vectors_in_vertex.unsafe_value().sync(self._mesh)
        self._shared.vertex_locations.sync(self._mesh)
        if case .some(ref marked) = self._shared.marked_edges:
            marked.sync(self._mesh)
        self._signpost_angle.sync(self._mesh)
        self._edge_is_original.sync(self._mesh)
        self._input_edge.sync(self._mesh)

    def _vertex_angle_scaling(self, v: Vertex) -> Float64:
        """Returns a vertex's angle sum over `2 pi` (`pi` on the boundary)."""
        var total = PI if self._mesh.is_boundary(v) else 2.0 * PI
        # SAFETY: the constructor requires the angle sums, and mutations
        # maintain them (see `_sync_all()`).
        return self._c.vertex_angle_sums.unsafe_value()[v] / total

    def _standardize_angle(self, v: Vertex, angle: Float64) -> Float64:
        """Maps an angle at a vertex into `[0, angle sum)` (unchanged on the
        boundary, where angles do not wrap around)."""
        if self._mesh.is_boundary(v):
            return angle
        # SAFETY: the constructor requires the angle sums, and mutations
        # maintain them (see `_sync_all()`).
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

    def _update_angle_from_cw_neighbor(mut self, he: Halfedge):
        """Sets a halfedge's signpost from its clockwise neighbor's and the
        corner angle between them (first or last in a boundary wedge)."""
        if not self._mesh.is_interior(he):
            # SAFETY: the constructor requires the angle sums, and mutations
            # maintain them (see `_sync_all()`).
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

    def _flip(
        mut self, e: Edge, new_length: Float64
    ) raises GeometryError -> Bool:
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
        self._record_flip(e)
        return True

    def _insert_vertex_edge(
        mut self, point: SurfacePoint
    ) raises GeometryError -> _Split:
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

        var lens = SIMD[.float64, 4](front_len, a_len, back_len, b_len)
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
        if case .some(ref marked) = self._shared.marked_edges:
            if marked[e]:
                marked[self._mesh.edge(front)] = True
                marked[self._mesh.edge(back)] = True
        self._mark_fresh()
        self._record_split(e, front, back)
        return _Split(front, back)

    def _insert_vertex_face(
        mut self, point: SurfacePoint
    ) raises GeometryError -> Vertex:
        """Inserts a vertex in a face: geometry-central's
        `insertVertex_face`."""
        var f = point.face
        var coords = self._vertex_coordinates_in_triangle(f)
        var new_coord = (
            point.face_coords[1] * coords[1] + point.face_coords[2] * coords[2]
        )
        var new_lengths = SIMD[.float64, 4](0.0)
        var old_halfedges = List[Halfedge](length=3, fill=Halfedge())
        var i = 0
        for he in self._mesh.adjacent_halfedges(f):
            new_lengths[i] = (new_coord - coords[i]).norm()
            if not isfinite(new_lengths[i]):
                raise GeometryError(
                    .geometry, "insert_vertex: a new edge length is not finite"
                )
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
    ) raises GeometryError:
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
                self._shared.vertex_locations[self._mesh.vertex(he)].type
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
            ref input_mesh = self._shared.input.mesh()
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
                self._shared.input,
                self._shared.vertex_locations[
                    self._mesh.vertex(input_trace_he)
                ],
                self.halfedge_vector(input_trace_he),
            )
            position = result.end_point
            outgoing = -result.ending_dir

        self._shared.vertex_locations[new_v] = position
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

    def _build_common_subdivision(
        mut self,
    ) raises GeometryError -> CommonSubdivision:
        """Builds the common subdivision by tracing every edge:
        geometry-central's `constructCommonSubdivision`, with every
        parallel marker."""
        var traces = self.trace_all_intrinsic_edges_along_input()
        ref input_mesh = self._shared.input.mesh()
        var cs = CommonSubdivision(input_mesh, self._mesh)
        var a_vtx = List[Int](length=input_mesh.vertex_index_size(), fill=-1)
        var b_vtx = List[Int](length=self._mesh.vertex_index_size(), fill=-1)
        for v in self._mesh.vertices():
            var p = self._shared.vertex_locations[v]
            match p.type:
                case .VERTEX:
                    b_vtx[v.index()] = cs.add_point(
                        CSIntersectionType.VERTEX_VERTEX,
                        p,
                        SurfacePoint(v),
                        True,
                    )
                    a_vtx[p.vertex.index()] = b_vtx[v.index()]
                case .EDGE:
                    b_vtx[v.index()] = cs.add_point(
                        CSIntersectionType.EDGE_VERTEX, p, SurfacePoint(v), True
                    )
                    cs.points_along_a[p.edge].append(b_vtx[v.index()])
                case _:
                    b_vtx[v.index()] = cs.add_point(
                        CSIntersectionType.FACE_VERTEX, p, SurfacePoint(v), True
                    )
        for e in self._mesh.edges():
            var h = self._mesh.halfedge(e)
            var along = List[Int]()
            along.append(b_vtx[self._mesh.vertex(h).index()])
            ref trace = traces[e]
            if not (self._edge_is_original[e] or len(trace) == 2):
                var t = self.recover_trace_t_values(trace)
                for i in range(1, len(trace) - 1):
                    if trace[i].type != SurfacePointType.EDGE:
                        raise GeometryError(
                            .internal,
                            (
                                "common subdivision: an edge's trace must cross"
                                " only edges"
                            ),
                        )
                    var pid = cs.add_point(
                        CSIntersectionType.EDGE_TRANSVERSE,
                        trace[i],
                        SurfacePoint(e, t[i]),
                        False,
                    )
                    along.append(pid)
                    cs.points_along_a[trace[i].edge].append(pid)
            along.append(b_vtx[self._mesh.tip_vertex(h).index()])
            cs.points_along_b[e] = along^
        for ea in input_mesh.edges():
            var vec = cs.points_along_a[ea].copy()
            # by position along the input edge
            for i in range(1, len(vec)):
                var x = vec[i]
                var j = i
                while (
                    j > 0
                    and cs.points[x].pos_a.t_edge
                    < cs.points[vec[j - 1]].pos_a.t_edge
                ):
                    vec[j] = vec[j - 1]
                    j -= 1
                vec[j] = x
            var ha = input_mesh.halfedge(ea)
            var full = List[Int]()
            full.append(a_vtx[input_mesh.vertex(ha).index()])
            for x in vec:
                full.append(x)
            full.append(a_vtx[input_mesh.tip_vertex(ha).index()])
            # consecutive vertices of B along it: an edge of B along it
            var out = List[Int]()
            out.append(full[0])
            for k in range(1, len(full)):
                ref pb0 = cs.points[full[k - 1]].pos_b
                ref pb1 = cs.points[full[k]].pos_b
                if (
                    pb0.type == SurfacePointType.VERTEX
                    and pb1.type == SurfacePointType.VERTEX
                ):
                    var eb = Edge()
                    for hb in self._mesh.outgoing_halfedges(pb0.vertex):
                        if self._mesh.tip_vertex(hb) != pb1.vertex:
                            continue
                        var c = self._mesh.edge(hb)
                        if eb == Edge() or self._input_edge[c] == ea.index():
                            eb = c
                    if eb == Edge():
                        raise GeometryError(
                            .internal,
                            "common subdivision: no edge along an input edge",
                        )
                    var pid = cs.add_point(
                        CSIntersectionType.EDGE_PARALLEL,
                        SurfacePoint(ea, 0.5),
                        SurfacePoint(eb, 0.5),
                        False,
                    )
                    out.append(pid)
                    var ids = cs.points_along_b[eb].copy()
                    if len(ids) != 2:
                        raise GeometryError(
                            .internal,
                            (
                                "common subdivision: an edge along an input"
                                " edge is crossed"
                            ),
                        )
                    ids.insert(1, pid)
                    cs.points_along_b[eb] = ids^
                out.append(full[k])
            cs.points_along_a[ea] = out^
        return cs^

    def _t_along(
        self, input_edge: Edge, v: Vertex
    ) raises GeometryError -> Float64:
        """Returns where a vertex located on an input edge is along it."""
        ref input_mesh = self._shared.input.mesh()
        ref p = self._shared.vertex_locations[v]
        var h = input_mesh.halfedge(input_edge)
        if p.type == SurfacePointType.VERTEX:
            if p.vertex == input_mesh.vertex(h):
                return 0.0
            if p.vertex == input_mesh.tip_vertex(h):
                return 1.0
        elif p.type == SurfacePointType.EDGE and p.edge == input_edge:
            return p.t_edge
        raise GeometryError(
            .internal,
            "split_edge: a neighbor of a vertex on an input edge is not on it",
        )
