# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# integer_coordinates_intrinsic_triangulation.h and src/surface/
# integer_coordinates_intrinsic_triangulation.cpp (commit 019669d, MIT
# License, Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Maintains an intrinsic triangulation of a surface with integer
coordinates.

`IntegerCoordinatesIntrinsicTriangulation` stores, for each intrinsic
edge, how many input edges cross it (`normal_coordinates()`; -1 for an
edge along an input edge), with roundabouts that say which input edge
leaves a vertex where (Gillespie, Springborn, and Crane, "Integer
Coordinates for Intrinsic Geometry Processing", SIGGRAPH Asia 2021). The
counts are exact integers, so the correspondence between the two meshes
never drifts: an input edge is followed across the triangulation
combinatorially (`trace_input_halfedge()`), and laid out straight across
the triangles it crosses only to place its crossings. Every
`IntrinsicTriangulation` method works on it (flips, refinement,
insertion, removal); the common subdivision of the two meshes
(`common_subdivision()`) gives the tracing the other way and
interpolation between them.

The edge lengths are mollified at construction (each grown by the same
small amount if a triangle is nearly degenerate; see
`intrinsic_mollification`), as geometry-central does.

*Differences from geometry-central:*

- A crossing of an input edge is placed along the whole input edge,
  between the ends of the stretch it is on. Once a vertex inserted on an
  input edge has lost an edge along it (flipped away), the input edge
  crosses the triangulation in stretches from that vertex, and
  geometry-central places such a crossing by its place along the stretch
  as if along the whole edge (common subdivision points on a flat unit
  square were up to 0.19 off), and asserts that a stretch starts at an
  input vertex, so inserting a vertex in a face beside it fails ("edge
  must start at vertex").
- A vertex inserted on a boundary edge gets the angle sum `pi`;
  geometry-central gives it `2 pi` (its corners sum to `pi`), so the
  directions at it are squeezed into a quarter turn.
- The common subdivision is built without compressing the mesh, so
  handles held across a query stay valid. geometry-central compresses the
  intrinsic mesh first, renumbering it under the caller:
  `traceIntrinsicHalfedgeAlongInput(he)` of the last halfedge of a refined
  grid aborted on an index past the compressed mesh.
- Following an input edge through a vertex on it looks at every corner
  there (geometry-central's loop throws at the first corner it rejects; no
  test reached it), and finding an input halfedge around a boundary vertex
  stops at the boundary (geometry-central's orbit steps off it).
- Splitting from a boundary edge's exterior halfedge splits from its
  interior one (geometry-central reads the exterior halfedge's face).
- The lengths are mollified before any quantity is computed;
  geometry-central computes the angle sums and halfedge vectors first and
  leaves them stale until the next refresh.
- A vertex is placed by geometry-central's least-squares combination of
  the crossings near it, which extrapolates where they cluster (its own
  comment says so): on a flat grid after refinement, locations were off
  by 2.3e-9.
- `equivalent_point_on_intrinsic()` is not implemented (as in
  geometry-central: it raises); `interpolateTangentVectorsB` is not
  ported.

Examples:

```mojo
var tri = IntegerCoordinatesIntrinsicTriangulation(geom)
_ = tri.flip_to_delaunay()
var n = tri.normal_coordinates().edge_coords[e]  # input edges crossing e
var path = tri.trace_input_halfedge_along_intrinsic(h)
```
"""

from std.math import inf, isfinite

from mogeometry.errors import GeometryError
from mogeometry.surface.barycentric_coordinate_helpers import (
    displacement_length,
    halfedge_index_in_triangle,
)
from mogeometry.surface.base_geometry_interface import (
    GeometryCache,
    GeometryLevel,
    Quantity,
    unsafe_widen,
)
from mogeometry.surface.common_subdivision import (
    CSIntersectionType,
    CommonSubdivision,
)
from mogeometry.surface.edge_length_geometry import EdgeLengthGeometry
from mogeometry.surface.halfedge_element_types import (
    Corner,
    Edge,
    EdgeData,
    Face,
    Halfedge,
    Vertex,
)
from mogeometry.surface.intrinsic_geometry_interface import (
    IntrinsicGeometry,
    intrinsic_dependencies,
)
from mogeometry.surface.intrinsic_mollification import mollify_intrinsic
from mogeometry.surface.intrinsic_triangulation import (
    IntrinsicTriangulation,
    _TriangulationCore,
    _maintained,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.normal_coordinates import (
    NormalCoordinates,
    NormalCoordinatesCrossing,
    NormalCoordinatesCurve,
    compute_vertex_insertion_crossing_counts,
    generate_full_single_geodesic_geometry,
)
from mogeometry.surface.surface_point import (
    SurfacePoint,
    SurfacePointType,
    shared_face,
)
from mogeometry.surface.trace_geodesic import trace_geodesic
from mogeometry.utilities.utilities import PI, clamp
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


@inline(.always)
def _pos(x: Int) -> Int:
    """Returns `max(x, 0)`."""
    return x if x > 0 else 0


def _rotate(v: Vector3) -> Vector3:
    """Returns `(y, z, x)`."""
    return Vector3(v.y, v.z, v.x)


def _he_bary(
    mesh: ManifoldSurfaceMesh, he: Halfedge, t: Float64
) raises GeometryError -> Vector3:
    """Returns the barycentric coordinates, in its face, of the point `t`
    along a halfedge."""
    var i = halfedge_index_in_triangle(mesh, he)
    var b = Vector3.zero()
    b[i] = 1 - t
    b[(i + 1) % 3] = t
    return b


def _face_lengths(
    mesh: ManifoldSurfaceMesh, lengths: EdgeData[Float64], f: Face
) -> Vector3:
    """Returns a face's edge lengths, each opposite its vertex (from the
    face's first halfedge's tail)."""
    var h = mesh.halfedge(f)
    return Vector3(
        lengths[mesh.edge(mesh.next(h))],
        lengths[mesh.edge(mesh.next(mesh.next(h)))],
        lengths[mesh.edge(h)],
    )


@fieldwise_init
struct _Pair(Copyable, Movable):
    """A point of an intrinsic face (barycentric) and the same point on
    the input mesh."""

    var intrinsic: Vector3
    """The point in the intrinsic face."""
    var input: SurfacePoint
    """The point on the input mesh."""


@fieldwise_init
struct _EdgeSplitData(Copyable, Movable):
    """Where a point of an intrinsic edge is on the input, and which of
    the edge's segments between crossings holds it."""

    var point: SurfacePoint
    """The point on the input mesh."""
    var segment: Int
    """The segment, from 0 at the halfedge's tail."""


@fieldwise_init
struct _FaceSplitData(Copyable, Movable):
    """Where a point of an intrinsic face is on the input, and how many
    input edges the new edges to the face's corners cross."""

    var point: SurfacePoint
    """The point on the input mesh."""
    var counts: List[Int]
    """The crossing counts toward the face's three corners."""


def _solve3(a: List[Float64], rhs: Vector3) -> Vector3:
    """Solves a 3 by 3 system (row-major `a`) by Gaussian elimination with
    partial pivoting."""
    var m = a.copy()
    var b = List[Float64](length=3, fill=0.0)
    b[0] = rhs.x
    b[1] = rhs.y
    b[2] = rhs.z
    for col in range(3):
        var p = col
        for r in range(col + 1, 3):
            if abs(m[3 * r + col]) > abs(m[3 * p + col]):
                p = r
        if p != col:
            for c in range(3):
                var t = m[3 * col + c]
                m[3 * col + c] = m[3 * p + c]
                m[3 * p + c] = t
            var tb = b[col]
            b[col] = b[p]
            b[p] = tb
        for r in range(col + 1, 3):
            var f = m[3 * r + col] / m[3 * col + col]
            for c in range(col, 3):
                m[3 * r + c] -= f * m[3 * col + c]
            b[r] -= f * b[col]
    var x = List[Float64](length=3, fill=0.0)
    for r in range(2, -1, -1):
        var s = b[r]
        for c in range(r + 1, 3):
            s -= m[3 * r + c] * x[c]
        x[r] = s / m[3 * r + r]
    return Vector3(x[0], x[1], x[2])


struct IntegerCoordinatesIntrinsicTriangulation(IntrinsicTriangulation):
    """Represents an intrinsic triangulation atop an input mesh by its
    edge lengths and the integer coordinates of the input's edges:
    geometry-central's `IntegerCoordinatesIntrinsicTriangulation`.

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
    var _nc: NormalCoordinates
    """The normal coordinates of the input's edges, with roundabouts."""
    var _cs: Optional[CommonSubdivision]
    """The common subdivision, if built since the last mutation."""
    var _cs_tick: Int
    """The mesh's modification tick when it was built."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self,
        mut input: Some[IntrinsicGeometry],
        mollify_eps: Float64 = 1e-5,
    ) raises GeometryError:
        """Creates the triangulation of an input mesh, a copy of it at
        first.

        Args:
            input: The input geometry: a compressed triangle mesh and its
                edge lengths (copied).
            mollify_eps: The mollification margin, relative to the mean
                edge length; 0 for none (defaults to 1e-5).

        Raises:
            GeometryError: If the input mesh is not compressed or not a triangle
                mesh.
        """
        if not input.mesh().is_compressed():
            raise GeometryError(
                .unsupported,
                (
                    "IntegerCoordinatesIntrinsicTriangulation: the input mesh"
                    " must be compressed (call compress())"
                ),
            )
        if not input.mesh().is_triangular():
            raise GeometryError(
                .unsupported,
                (
                    "IntegerCoordinatesIntrinsicTriangulation: the input must"
                    " be a triangle mesh"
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
        if mollify_eps > 0:
            mollify_intrinsic(self._mesh, lengths, mollify_eps)
        self._c = GeometryCache(self._mesh.modification_tick())
        self._c.edge_lengths = lengths^
        self._c.computed |= UInt64(1) << UInt64(Quantity.EDGE_LENGTHS)
        self._c.counts[Quantity.EDGE_LENGTHS] = 1
        self._nc = NormalCoordinates(self._mesh)
        self._nc.set_curves_from_edges(self._mesh)
        self._cs = None
        self._cs_tick = -1

        self._shared.input.require[Quantity.VERTEX_ANGLE_SUMS]()
        self._shared.input.require[Quantity.HALFEDGE_VECTORS_IN_VERTEX]()
        self._shared.input.require[Quantity.HALFEDGE_VECTORS_IN_FACE]()
        for v in self._mesh.vertices():
            self._shared.vertex_locations[v] = SurfacePoint(
                self._shared.input.mesh().vertex(v.index())
            )
        # the maintained quantities
        self.require[Quantity.VERTEX_ANGLE_SUMS]()
        self.require[Quantity.HALFEDGE_VECTORS_IN_FACE]()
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
        """Computes a quantity from the edge lengths.

        Parameters:
            quantity: The quantity.

        Raises:
            GeometryError: If a face is not a triangle.
        """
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
        """Returns the intrinsic dependencies (`intrinsic_dependencies()`).

        Args:
            quantity: The quantity.

        Returns:
            Their bit mask.
        """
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

    def _sync_all(mut self) raises GeometryError:
        """Syncs every container to the mesh after it grew.

        Raises:
            GeometryError: If `MeshData.sync()` does.
        """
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
        self._nc.sync(self._mesh)

    # ===------------------------------------------------------------------=== #
    # Accessors
    # ===------------------------------------------------------------------=== #

    def normal_coordinates(self) -> ref[self._nc] NormalCoordinates:
        """Returns the normal coordinates of the input's edges on the
        triangulation, with their roundabouts.

        Returns:
            A reference to them.
        """
        return self._nc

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
        """Returns whether an edge lies along an input edge (its normal
        coordinate is -1).

        Args:
            e: An edge.

        Returns:
            True if it does.
        """
        return self._nc.edge_coords[e] == -1

    def n_subdivided_vertices(self) -> Int:
        """Returns the number of vertices of the common subdivision: the
        vertices plus every crossing.

        Returns:
            The count.
        """
        var n = 0
        for e in self._mesh.edges():
            n += _pos(self._nc.edge_coords[e])
        return self._mesh.n_vertices() + n

    def get_parent_face(self, f: Face) -> Face:
        """Returns the input face a face lies in, if it is sure to: found
        from a vertex located in a face, or on an edge, or, if all three
        vertices are input vertices, a face of the input with them.

        Args:
            f: A face of the triangulation.

        Returns:
            The input face, or the null `Face()`.
        """
        ref input_mesh = self._shared.input.mesh()
        ref locs = self._shared.vertex_locations
        for v in self._mesh.adjacent_vertices(f):
            ref p = locs[v]
            if p.type == SurfacePointType.FACE:
                for w in self._mesh.adjacent_vertices(f):
                    if not _compatible(input_mesh, locs[w], p.face):
                        return Face()
                return p.face
        for v in self._mesh.adjacent_vertices(f):
            ref p = locs[v]
            if p.type == SurfacePointType.EDGE:
                var h = input_mesh.halfedge(p.edge)
                var f1 = input_mesh.face(h)
                var f2 = input_mesh.face(input_mesh.twin(h))
                var ok1 = input_mesh.is_interior(h)
                var ok2 = input_mesh.is_interior(input_mesh.twin(h))
                for w in self._mesh.adjacent_vertices(f):
                    ok1 = ok1 and _compatible(input_mesh, locs[w], f1)
                    ok2 = ok2 and _compatible(input_mesh, locs[w], f2)
                return f1 if ok1 else (f2 if ok2 else Face())
        # all three are input vertices: a face of the input with them
        var h = self._mesh.halfedge(f)
        var u = locs[self._mesh.vertex(h)].vertex
        var v = locs[self._mesh.vertex(self._mesh.next(h))].vertex
        var w = locs[
            self._mesh.vertex(self._mesh.next(self._mesh.next(h)))
        ].vertex
        for g in input_mesh.adjacent_faces(u):
            var has_v = False
            var has_w = False
            for x in input_mesh.adjacent_vertices(g):
                if x == v:
                    has_v = True
                if x == w:
                    has_w = True
            if has_v and has_w:
                return g
        return Face()

    # ===------------------------------------------------------------------=== #
    # Mutators
    # ===------------------------------------------------------------------=== #

    def flip_edge_if_not_delaunay(
        mut self, e: Edge
    ) raises GeometryError -> Bool:
        """Flips an edge if it is not intrinsically Delaunay.

        Args:
            e: An edge.

        Returns:
            Whether it was flipped.

        Raises:
            GeometryError: If updating the triangulation does.
        """
        if self.is_fixed(e) or self.is_delaunay(e):
            return False
        var d = self._layout_diamond(self._mesh.halfedge(e))
        return self._flip(e, (d.p1 - d.p3).norm())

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
        if self.is_fixed(e):
            return False
        var d = self._layout_diamond(self._mesh.halfedge(e))
        var a1 = (d.p1 - d.p0).cross(d.p3 - d.p0)
        var a2 = (d.p3 - d.p2).cross(d.p1 - d.p2)
        var area_eps = self._shared.triangle_test_eps * (a1 + a2)
        if a1 < area_eps or a2 < area_eps:
            return False
        return self._flip(e, (d.p1 - d.p3).norm())

    def check_flip(self, e: Edge) -> Float64:
        """Returns how flippable an edge is: the smaller of the two new
        triangles' signed areas over their sum (positive if flippable),
        infinity for a fixed edge or one at a vertex of degree one.

        Args:
            e: An edge.

        Returns:
            The score.
        """
        if self.is_fixed(e):
            return inf[.float64]()
        var ha1 = self._mesh.halfedge(e)
        var ha2 = self._mesh.next(ha1)
        var hb1 = self._mesh.twin(ha1)
        var hb2 = self._mesh.next(hb1)
        if ha2 == hb1 or hb2 == ha1:
            return inf[.float64]()
        var d = self._layout_diamond(ha1)
        var a1 = (d.p1 - d.p0).cross(d.p3 - d.p0)
        var a2 = (d.p3 - d.p2).cross(d.p1 - d.p2)
        var s = a1 + a2
        return min(a1 / s, a2 / s)

    def insert_vertex(
        mut self, point: SurfacePoint
    ) raises GeometryError -> Vertex:
        """Inserts a vertex at a point of the triangulation, in a face or
        on an edge; a point at a vertex returns that vertex.

        Args:
            point: The point.

        Returns:
            The new vertex.

        Raises:
            GeometryError: If placing it on the input fails.
        """
        if point.type == SurfacePointType.VERTEX:
            return point.vertex
        if point.type == SurfacePointType.EDGE:
            var he = self._mesh.halfedge(point.edge)
            return self._mesh.vertex(self.split_edge(he, point.t_edge))
        return self.split_face(point.face, point.face_coords)

    def split_edge(
        mut self, he: Halfedge, t: Float64
    ) raises GeometryError -> Halfedge:
        """Splits an edge at a point along a halfedge.

        Args:
            he: A halfedge.
            t: Where along it, from 0 at its tail to 1 at its tip.

        Returns:
            The halfedge leaving the new vertex toward the tip of the
            edge's first halfedge (along the boundary, inside).

        Raises:
            GeometryError: If placing the vertex fails.
        """
        if self._mesh.is_boundary(self._mesh.edge(he)):
            var h = he
            var s = t
            if not self._mesh.is_interior(h):
                h = self._mesh.twin(h)
                s = 1 - s
            return self._split_boundary_edge(h, s)
        return self._split_interior_edge(he, t)

    def split_face(
        mut self, f: Face, bary: Vector3
    ) raises GeometryError -> Vertex:
        """Inserts a vertex in a face.

        Args:
            f: The face.
            bary: The point's barycentric coordinates in it.

        Returns:
            The new vertex.

        Raises:
            GeometryError: If placing it on the input fails.
        """
        # SAFETY: the constructor sets the edge lengths, and nothing drops them:
        # they are the input.
        var fl = _face_lengths(
            self._mesh, self._c.edge_lengths.unsafe_value(), f
        )
        var new_lengths = List[Float64](length=3, fill=0.0)
        new_lengths[0] = displacement_length(bary - Vector3(1, 0, 0), fl)
        new_lengths[1] = displacement_length(bary - Vector3(0, 1, 0), fl)
        new_lengths[2] = displacement_length(bary - Vector3(0, 0, 1), fl)
        var data = self._compute_face_split_data(f, bary)
        # in the order of the edges at the new vertex
        var t = new_lengths[1]
        new_lengths[1] = new_lengths[2]
        new_lengths[2] = t
        var counts: List[Int] = [data.counts[0], data.counts[2], data.counts[1]]

        var new_v = self._mesh.insert_vertex(f)
        self._sync_all()
        self._nc.apply_vertex_insertion_data(self._mesh, new_v, counts)
        self._shared.vertex_locations[new_v] = data.point
        var outgoing = List[Halfedge]()
        for h in self._mesh.outgoing_halfedges(new_v):
            outgoing.append(h)
        for i in range(len(outgoing)):
            var h = outgoing[i]
            self._lengths()[self._mesh.edge(h)] = new_lengths[i]
            self._nc.set_roundabout_from_prev_roundabout(
                self._mesh, self._mesh.twin(h)
            )
            self._nc.roundabouts[h] = 0
        self._nc.roundabout_degrees[new_v] = 0
        self._after_insertion(new_v, 2.0 * PI)
        self._mark_fresh()
        return new_v

    def remove_inserted_vertex(
        mut self, v: Vertex
    ) raises GeometryError -> Face:
        """Removes an inserted vertex: flips edges at it (the most
        flippable first, loops before others) until it has three, then
        merges its faces.

        Args:
            v: A vertex.

        Returns:
            The merged face, or the null `Face()` if the vertex was not
            removed (an input vertex, on a fixed edge, or no flip could
            bring it to degree three).

        Raises:
            GeometryError: If updating the triangulation does.
        """
        if self._shared.vertex_locations[v].type == SurfacePointType.VERTEX:
            return Face()
        if self.is_on_fixed_edge(v):
            return Face()
        var iterations = 0
        while self._mesh.degree(v) != 3 and iterations < 10 * self._mesh.degree(
            v
        ):
            var best = Edge()
            var best_score = -inf[.float64]()
            var best_is_loop = False
            var edges = List[Edge]()
            for e in self._mesh.adjacent_edges(v):
                edges.append(e)
            for e in edges:
                var score = self.check_flip(e)
                var h = self._mesh.halfedge(e)
                var is_loop = self._mesh.vertex(h) == self._mesh.tip_vertex(h)
                if is_loop:
                    if best_is_loop:
                        if score > best_score:
                            best_score = score
                            best = e
                    elif score > 0.0:
                        best_score = score
                        best = e
                    best_is_loop = True
                elif not best_is_loop and score > best_score:
                    best_score = score
                    best = e
                    best_is_loop = False
            if best == Edge():
                return Face()
            _ = self.flip_edge_if_possible(best)
            iterations += 1
        if self._mesh.degree(v) != 3:
            return Face()
        var merged = self._mesh.remove_vertex(v)
        if merged == Face():
            return Face()
        self._sync_all()
        self._update_face_basis(merged)
        var verts = List[Vertex]()
        for h in self._mesh.adjacent_halfedges(merged):
            verts.append(self._mesh.vertex(h))
        for w in verts:
            self._update_halfedge_vectors_in_vertex(w)
        self._mark_fresh()
        return merged

    def move_vertex(
        mut self, v: Vertex, vec: Vector2
    ) raises GeometryError -> Vertex:
        """Moves an inserted vertex along a tangent vector: inserts a vertex
        where it leads, then removes the old one.

        Args:
            v: An inserted vertex.
            vec: The displacement, in the vertex's tangent space.

        Returns:
            The new vertex.

        Raises:
            GeometryError: If the trace or the insertion fails.
        """
        var r = trace_geodesic(self, SurfacePoint(v), vec)
        var new_v = self.insert_vertex(r.end_point)
        _ = self.remove_inserted_vertex(v)
        return new_v

    # ===------------------------------------------------------------------=== #
    # Tracing and the common subdivision
    # ===------------------------------------------------------------------=== #

    def trace_input_halfedge(
        self, input_he: Halfedge
    ) raises GeometryError -> List[NormalCoordinatesCurve]:
        """Follows an input halfedge across the triangulation, as normal
        coordinate curves: one per stretch between vertices of the
        triangulation (a stretch along an intrinsic edge is the single
        crossing `(-1, halfedge)`).

        Args:
            input_he: A halfedge of the input mesh.

        Returns:
            The stretches, in order from the halfedge's tail.

        Raises:
            GeometryError: If the coordinates are inconsistent.
        """
        ref input_mesh = self._shared.input.mesh()
        var v_trace = input_mesh.vertex(input_he)
        var v = self._mesh.vertex(v_trace.index())
        var he = self._mesh.halfedge(v)
        while True:
            if not self._mesh.is_interior(he):
                break
            var i_start = self._nc.roundabouts[he]
            var em = self._nc.strict_degree(self._mesh, self._mesh.corner(he))
            var start_ind = -min(self._nc.edge_coords[self._mesh.edge(he)], 0)
            var end_ind = -min(
                self._nc.edge_coords[
                    self._mesh.edge(self._mesh.next(self._mesh.next(he)))
                ],
                0,
            )
            var width = em + start_ind + end_ind
            for i in range(width):
                if (
                    _vertex_halfedge(input_mesh, v_trace, i_start + i)
                    != input_he
                ):
                    continue
                var first: NormalCoordinatesCurve
                if i >= width - end_ind:
                    first = NormalCoordinatesCurve(
                        [
                            NormalCoordinatesCrossing(
                                -1,
                                self._mesh.twin(
                                    self._mesh.next(self._mesh.next(he))
                                ),
                            )
                        ]
                    )
                elif i < start_ind:
                    first = NormalCoordinatesCurve(
                        [NormalCoordinatesCrossing(-1, he)]
                    )
                else:
                    first = self._nc.topological_trace(
                        self._mesh,
                        self._mesh.next(he),
                        _pos(self._nc.edge_coords[self._mesh.edge(he)])
                        + i
                        - start_ind,
                    )
                var components = List[NormalCoordinatesCurve]()
                components.append(first^)
                while True:
                    var nxt = self._trace_next_curve(
                        components[len(components) - 1]
                    )
                    if not nxt:
                        break
                    components.append(nxt.take())
                return components^
            he = self._mesh.twin(self._mesh.next(self._mesh.next(he)))
            if he == self._mesh.halfedge(v):
                break
        raise GeometryError(
            .internal, "trace_input_halfedge: the input halfedge was not found"
        )

    def trace_input_halfedge_along_intrinsic(
        mut self, input_he: Halfedge, trim_end: Bool = True
    ) raises GeometryError -> List[SurfacePoint]:
        """Traces a halfedge of the input mesh across the triangulation:
        its tail, each crossing (laid out straight between vertices of
        the triangulation), the vertices it passes, its tip.

        Args:
            input_he: A halfedge of the input mesh.
            trim_end: Unused (the path ends exactly at the tip).

        Returns:
            The path on the triangulation.

        Raises:
            GeometryError: If the coordinates are inconsistent.
        """
        var components = self.trace_input_halfedge(input_he)
        ref input_mesh = self._shared.input.mesh()
        var out = List[SurfacePoint]()
        out.append(
            SurfacePoint(self._mesh.vertex(input_mesh.vertex(input_he).index()))
        )
        for curve in components:
            ref path = curve.crossings
            if len(path) == 1 and path[0].index < 0:
                out.append(
                    SurfacePoint(self._mesh.tip_vertex(path[0].halfedge))
                )
                continue
            # SAFETY: the constructor sets the edge lengths, and nothing drops
            # them: they are the input.
            var geo = generate_full_single_geodesic_geometry(
                self._mesh, self._c.edge_lengths.unsafe_value(), curve
            )
            for i in range(len(path)):
                out.append(geo[i + 1].point)
            var last = path[len(path) - 1].halfedge
            out.append(
                SurfacePoint(
                    self._mesh.tip_vertex(
                        self._mesh.next(self._mesh.twin(last))
                    )
                )
            )
        return out^

    def trace_intrinsic_halfedge_along_input(
        mut self, he: Halfedge, trim_end: Bool = True
    ) raises GeometryError -> List[SurfacePoint]:
        """Traces a halfedge of the triangulation across the input mesh,
        from the common subdivision: its tail's location, each crossing
        with an input edge, its tip's location.

        Args:
            he: A halfedge of the triangulation.
            trim_end: Unused (the path ends exactly at the tip).

        Returns:
            The path on the input mesh.

        Raises:
            GeometryError: If building the common subdivision does.
        """
        ref cs = self.common_subdivision()
        var e = self._mesh.edge(he)
        var ids = cs.points_along_b[e].copy()
        var out = List[SurfacePoint]()
        for k in range(len(ids)):
            var i = (
                ids[k] if he
                == self._mesh.halfedge(e) else ids[len(ids) - 1 - k]
            )
            if (
                cs.points[i].intersection_type
                != CSIntersectionType.EDGE_PARALLEL
            ):
                out.append(cs.points[i].pos_a)
        return out^

    def equivalent_point_on_input(
        mut self, point_on_intrinsic: SurfacePoint
    ) raises GeometryError -> SurfacePoint:
        """Returns the point of the input at a point of the triangulation.

        Args:
            point_on_intrinsic: A point of the triangulation.

        Returns:
            The same point of the surface, on the input mesh.

        Raises:
            GeometryError: If placing it fails.
        """
        if point_on_intrinsic.type == SurfacePointType.VERTEX:
            return self._shared.vertex_locations[point_on_intrinsic.vertex]
        if point_on_intrinsic.type == SurfacePointType.EDGE:
            return self._compute_edge_split_data(
                self._mesh.halfedge(point_on_intrinsic.edge),
                point_on_intrinsic.t_edge,
            ).point
        return self._compute_face_split_data(
            point_on_intrinsic.face, point_on_intrinsic.face_coords
        ).point

    def equivalent_point_on_intrinsic(
        mut self, point_on_input: SurfacePoint
    ) raises GeometryError -> SurfacePoint:
        """Not implemented, as in geometry-central.

        Args:
            point_on_input: A point of the input.

        Returns:
            Nothing.

        Raises:
            GeometryError: Always.
        """
        raise GeometryError(
            .unsupported, "equivalent_point_on_intrinsic is not implemented"
        )

    def common_subdivision(
        mut self,
    ) raises GeometryError -> ref[self] CommonSubdivision:
        """Returns the common subdivision of the input mesh (`A`) and the
        triangulation (`B`), building it if the triangulation changed
        since.

        Returns:
            A reference to it (valid until the next mutation).

        Raises:
            GeometryError: If the coordinates are inconsistent.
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

    def identify_input_edge(
        self, curve: NormalCoordinatesCurve
    ) raises GeometryError -> Halfedge:
        """Returns the input halfedge a curve of the coordinates belongs to
        (the inverse of `trace_input_halfedge()`).

        Args:
            curve: A curve from a vertex: a curve along an edge, or one
                crossing edges.

        Returns:
            The input halfedge, from the curve's start vertex.

        Raises:
            GeometryError: If the curve does not start at an input vertex.
        """
        ref input_mesh = self._shared.input.mesh()
        var first = curve.crossings[0]
        if first.index < 0:
            var he = first.halfedge
            var src = self._shared.vertex_locations[
                self._mesh.vertex(he)
            ].vertex
            return _vertex_halfedge(input_mesh, src, self._nc.roundabouts[he])
        var he = first.halfedge
        var p = first.index - self._nc.strict_corner_coord(
            self._mesh, self._mesh.corner(he)
        )
        if p < 0:
            raise GeometryError(
                .value, "identify_input_edge: a crossing with a negative index"
            )
        var prev = self._mesh.next(self._mesh.next(he))
        ref src = self._shared.vertex_locations[self._mesh.vertex(prev)]
        if src.type != SurfacePointType.VERTEX:
            raise GeometryError(
                .value, "identify_input_edge: the curve must start at a vertex"
            )
        var r = (
            p
            + self._nc.roundabouts[prev]
            - min(self._nc.edge_coords[self._mesh.edge(prev)], 0)
        )
        return _vertex_halfedge(input_mesh, src.vertex, r)

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _flip(
        mut self, e: Edge, new_length: Float64
    ) raises GeometryError -> Bool:
        """Flips an edge to a new length, updating its coordinates and the
        geometry."""
        if not isfinite(new_length):
            return False
        var data = self._nc.compute_flipped_data(self._mesh, e)
        if not self._mesh.flip(e, False):
            return False
        self._lengths()[e] = new_length
        self._nc.apply_flipped_data(self._mesh, e, data)
        var he = self._mesh.halfedge(e)
        var tw = self._mesh.twin(he)
        self._update_face_basis(self._mesh.face(he))
        self._update_face_basis(self._mesh.face(tw))
        var verts: List[Vertex] = [
            self._mesh.vertex(he),
            self._mesh.vertex(self._mesh.next(he)),
            self._mesh.vertex(self._mesh.next(self._mesh.next(he))),
            self._mesh.vertex(self._mesh.next(self._mesh.next(tw))),
        ]
        for v in verts:
            self._update_halfedge_vectors_in_vertex(v)
        self._mark_fresh()
        self._record_flip(e)
        return True

    def _update_halfedge_vectors_in_vertex(mut self, v: Vertex):
        """Recomputes the halfedge vectors at a vertex from its corner
        angles, scaled to its angle sum."""
        var total = PI if self._mesh.is_boundary(v) else 2.0 * PI
        # SAFETY: the constructor requires the angle sums, and mutations
        # maintain them (see `_sync_all()`).
        var scale = total / self._c.vertex_angle_sums.unsafe_value()[v]
        var coord = 0.0
        var first = self._mesh.halfedge(v)
        var cur = first
        while True:
            self._vectors_in_vertex()[cur] = Vector2.from_angle(
                coord
            ) * self._length(cur)
            if not self._mesh.is_interior(cur):
                break
            coord += scale * self.corner_angle(self._mesh.corner(cur))
            cur = self._mesh.twin(self._mesh.next(self._mesh.next(cur)))
            if cur == first:
                break

    def _after_insertion(mut self, new_v: Vertex, angle_sum: Float64):
        """Updates the face bases and halfedge vectors around a new
        vertex."""
        var faces = List[Face]()
        for f in self._mesh.adjacent_faces(new_v):
            faces.append(f)
        for f in faces:
            self._update_face_basis(f)
        var verts = List[Vertex]()
        for w in self._mesh.adjacent_vertices(new_v):
            verts.append(w)
        for w in verts:
            self._update_halfedge_vectors_in_vertex(w)
        self._angle_sums()[new_v] = angle_sum
        self._update_halfedge_vectors_in_vertex(new_v)

    def _shared_input_edge(self, he: Halfedge) raises GeometryError -> Edge:
        """Returns the input edge a halfedge along one lies on (from an
        end located on it, else by the roundabout at its tail)."""
        ref src = self._shared.vertex_locations[self._mesh.vertex(he)]
        ref dst = self._shared.vertex_locations[self._mesh.tip_vertex(he)]
        if src.type == SurfacePointType.EDGE:
            return src.edge
        if dst.type == SurfacePointType.EDGE:
            return dst.edge
        return self._shared.input.mesh().edge(self._get_shared_input_edge(he))

    def _get_shared_input_edge(
        self, he: Halfedge
    ) raises GeometryError -> Halfedge:
        """Returns the input halfedge along a halfedge from an input
        vertex, by its roundabout."""
        ref p = self._shared.vertex_locations[self._mesh.vertex(he)]
        if p.type != SurfacePointType.VERTEX:
            raise GeometryError(
                .unsupported,
                "only edges leaving input vertices can be identified",
            )
        var i = self._nc.roundabouts[he]
        while i < 0:
            i += self._nc.roundabout_degrees[self._mesh.vertex(he)]
        return _vertex_halfedge(self._shared.input.mesh(), p.vertex, i)

    def _split_boundary_edge(
        mut self, he: Halfedge, t: Float64
    ) raises GeometryError -> Halfedge:
        """Splits a boundary edge (its interior halfedge `he`) `t` along
        it."""
        var e = self._mesh.edge(he)
        if self._nc.edge_coords[e] >= 0:
            raise GeometryError(
                .unsupported,
                (
                    "split_edge: a boundary edge crossed by input edges (it"
                    " should lie along one)"
                ),
            )
        var input_edge = self._shared_input_edge(he)
        ref input_mesh = self._shared.input.mesh()
        var t_src = (
            self._shared.vertex_locations[self._mesh.vertex(he)]
            .in_edge(input_mesh, input_edge)
            .t_edge
        )
        var t_dst = (
            self._shared.vertex_locations[self._mesh.tip_vertex(he)]
            .in_edge(input_mesh, input_edge)
            .t_edge
        )
        var input_point = SurfacePoint(input_edge, (1 - t) * t_src + t * t_dst)
        # SAFETY: the constructor sets the edge lengths, and nothing drops them:
        # they are the input.
        var new_nc = self._nc.compute_boundary_edge_split_data_geodesic(
            self._mesh, self._c.edge_lengths.unsafe_value(), e, t
        )
        var old_len = self._length(he)
        var new_lengths: List[Float64] = [(1 - t) * old_len, 0.0, t * old_len]
        # SAFETY: the constructor sets the edge lengths, and nothing drops them:
        # they are the input.
        new_lengths[1] = displacement_length(
            _he_bary(self._mesh, he, t)
            - _he_bary(self._mesh, self._mesh.next(he), 1),
            _face_lengths(
                self._mesh,
                self._c.edge_lengths.unsafe_value(),
                self._mesh.face(he),
            ),
        )
        var front = self._mesh.split_edge_triangular(e)
        self._sync_all()
        var new_v = self._mesh.vertex(front)
        self._shared.vertex_locations[new_v] = input_point
        var i = 0
        var cur = front
        while True:
            self._lengths()[self._mesh.edge(cur)] = new_lengths[i]
            self._nc.edge_coords[self._mesh.edge(cur)] = new_nc[i]
            if not self._mesh.is_interior(cur):
                break
            cur = self._mesh.twin(self._mesh.next(self._mesh.next(cur)))
            i += 1
        var outgoing = List[Halfedge]()
        for h in self._mesh.outgoing_halfedges(new_v):
            outgoing.append(h)
        for h in outgoing:
            self._nc.set_roundabout_from_prev_roundabout(
                self._mesh, self._mesh.twin(h)
            )
            self._nc.roundabouts[h] = 0
        self._nc.roundabout_degrees[new_v] = 0
        self._after_insertion(new_v, PI)
        var back = self._mesh.twin(
            self._mesh.next(
                self._mesh.next(
                    self._mesh.twin(self._mesh.next(self._mesh.next(front)))
                )
            )
        )
        self._mark_split(e, front, back)
        return front

    def _split_interior_edge(
        mut self, he_in: Halfedge, t_in: Float64
    ) raises GeometryError -> Halfedge:
        """Splits an interior edge `t_in` along the halfedge `he_in`."""
        var e = self._mesh.edge(he_in)
        var input_point: SurfacePoint
        var i_seg = 0
        if self._nc.edge_coords[e] >= 0:
            var data = self._compute_edge_split_data(he_in, t_in)
            input_point = data.point
            i_seg = data.segment
        else:
            var input_edge = self._shared_input_edge(he_in)
            ref input_mesh = self._shared.input.mesh()
            var t_src = (
                self._shared.vertex_locations[self._mesh.vertex(he_in)]
                .in_edge(input_mesh, input_edge)
                .t_edge
            )
            var t_dst = (
                self._shared.vertex_locations[self._mesh.tip_vertex(he_in)]
                .in_edge(input_mesh, input_edge)
                .t_edge
            )
            input_point = SurfacePoint(
                input_edge, (1 - t_in) * t_src + t_in * t_dst
            )
        var t = t_in
        var he = self._mesh.halfedge(e)
        if he_in != he:
            t = 1 - t
            i_seg = self._nc.edge_coords[e] - i_seg
        var new_nc = self._nc.compute_interior_edge_split_data_combinatorial(
            self._mesh, e, i_seg
        )
        var old_len = self._length(he)
        var tw = self._mesh.twin(he)
        var new_lengths: List[Float64] = [
            0.0,
            (1 - t) * old_len,
            0.0,
            t * old_len,
        ]
        # SAFETY: the constructor sets the edge lengths, and nothing drops them:
        # they are the input.
        ref lengths = self._c.edge_lengths.unsafe_value()
        new_lengths[0] = displacement_length(
            _he_bary(self._mesh, tw, 1 - t)
            - _he_bary(self._mesh, self._mesh.next(tw), 1),
            _face_lengths(self._mesh, lengths, self._mesh.face(tw)),
        )
        new_lengths[2] = displacement_length(
            _he_bary(self._mesh, he, t)
            - _he_bary(self._mesh, self._mesh.next(he), 1),
            _face_lengths(self._mesh, lengths, self._mesh.face(he)),
        )
        var front = self._mesh.split_edge_triangular(e)
        self._sync_all()
        var new_v = self._mesh.vertex(front)
        self._shared.vertex_locations[new_v] = input_point
        var outgoing = List[Halfedge]()
        for h in self._mesh.outgoing_halfedges(new_v):
            outgoing.append(h)
        var i = 1
        for h in outgoing:
            self._lengths()[self._mesh.edge(h)] = new_lengths[i]
            self._nc.edge_coords[self._mesh.edge(h)] = new_nc[i]
            # the loop goes clockwise, the indices counterclockwise
            i = (i + 3) % 4
        for h in outgoing:
            self._nc.set_roundabout_from_prev_roundabout(
                self._mesh, self._mesh.twin(h)
            )
            self._nc.roundabouts[h] = 0
        self._nc.roundabout_degrees[new_v] = 0
        self._after_insertion(new_v, 2.0 * PI)
        var back = self._mesh.twin(
            self._mesh.next(
                self._mesh.next(
                    self._mesh.twin(self._mesh.next(self._mesh.next(front)))
                )
            )
        )
        self._mark_split(e, front, back)
        return front

    def _mark_split(
        mut self, e: Edge, front: Halfedge, back: Halfedge
    ) raises GeometryError:
        """Finishes a split: a marked edge's halves stay marked; the
        quantities are fresh; the split is logged."""
        if case .some(ref marked) = self._shared.marked_edges:
            if marked[e]:
                marked[self._mesh.edge(front)] = True
                marked[self._mesh.edge(back)] = True
        self._mark_fresh()
        self._record_split(e, front, back)

    def _crossing_curves(
        self, he: Halfedge
    ) raises GeometryError -> Tuple[
        List[NormalCoordinatesCurve], List[Float64], List[Float64]
    ]:
        """Returns, for each input edge crossing a halfedge: its curve (from
        vertex to vertex), where it crosses the halfedge (along it), and
        where along the curve (from its start vertex)."""
        var curves = List[NormalCoordinatesCurve]()
        var he_times = List[Float64]()
        var curve_times = List[Float64]()
        # SAFETY: the constructor sets the edge lengths, and nothing drops them:
        # they are the input.
        ref lengths = self._c.edge_lengths.unsafe_value()
        var e = self._mesh.edge(he)
        for ind in range(self._nc.edge_coords[e]):
            var r = self._nc.topological_trace_bidirectional(
                self._mesh, he, ind
            )
            var geo = generate_full_single_geodesic_geometry(
                self._mesh, lengths, r[0]
            )
            ref cross = geo[r[1] + 1]
            var t = cross.point.t_edge
            he_times.append(t if self._mesh.halfedge(e) == he else 1 - t)
            curve_times.append(cross.t)
            curves.append(r[0].copy())
        return (curves^, he_times^, curve_times^)

    def _compute_edge_split_data(
        self, he: Halfedge, t: Float64
    ) raises GeometryError -> _EdgeSplitData:
        """Returns where a point `t` along a halfedge is on the input, and
        which of its segments between crossings holds it."""
        ref input_mesh = self._shared.input.mesh()
        ref locs = self._shared.vertex_locations
        var e = self._mesh.edge(he)
        var n = self._nc.edge_coords[e]
        if n > 0:
            var cc = self._crossing_curves(he)
            ref curves = cc[0]
            ref he_times = cc[1]
            ref curve_times = cc[2]
            var segment = n
            for i in range(n):
                if he_times[i] > t:
                    segment = i
                    break
            var tail: SurfacePoint
            var t_tail: Float64
            if segment == 0:
                tail = locs[self._mesh.vertex(he)]
                t_tail = 0.0
            else:
                tail = self._point_on_input(
                    curves[segment - 1], curve_times[segment - 1]
                )
                t_tail = he_times[segment - 1]
            var tip: SurfacePoint
            var t_tip: Float64
            if segment == n:
                tip = locs[self._mesh.tip_vertex(he)]
                t_tip = 1.0
            else:
                tip = self._point_on_input(
                    curves[segment], curve_times[segment]
                )
                t_tip = he_times[segment]
            var s = (t - t_tail) / (t_tip - t_tail)
            var f = shared_face(input_mesh, tail, tip)
            var a = tail.in_face(input_mesh, f).face_coords
            var b = tip.in_face(input_mesh, f).face_coords
            return _EdgeSplitData(SurfacePoint(f, (1 - s) * a + s * b), segment)
        if n < 0:
            var input_edge = self._shared_input_edge(he)
            var t_tail = (
                locs[self._mesh.vertex(he)]
                .in_edge(input_mesh, input_edge)
                .t_edge
            )
            var t_tip = (
                locs[self._mesh.tip_vertex(he)]
                .in_edge(input_mesh, input_edge)
                .t_edge
            )
            return _EdgeSplitData(
                SurfacePoint(input_edge, (1 - t) * t_tail + t * t_tip), 0
            )
        # no crossings: both ends are in a common input face
        ref tail = locs[self._mesh.vertex(he)]
        ref tip = locs[self._mesh.tip_vertex(he)]
        var f = shared_face(input_mesh, tail, tip)
        if f == Face():
            raise GeometryError(
                .internal, "edge split: the ends share no input face"
            )
        var a = tail.in_face(input_mesh, f).face_coords
        var b = tip.in_face(input_mesh, f).face_coords
        return _EdgeSplitData(SurfacePoint(f, (1 - t) * a + t * b), 0)

    def _compute_face_split_data(
        self, f: Face, bary: Vector3
    ) raises GeometryError -> _FaceSplitData:
        """Returns where a point of a face is on the input, and the crossing
        counts of the edges a vertex there would have to the corners:
        geometry-central's `computeFaceSplitData`."""
        ref input_mesh = self._shared.input.mesh()
        ref locs = self._shared.vertex_locations
        var h0 = self._mesh.halfedge(f)
        var hs: List[Halfedge] = [
            h0,
            self._mesh.next(h0),
            self._mesh.next(self._mesh.next(h0)),
        ]
        var n0 = self._nc.edge_coords[self._mesh.edge(hs[0])]
        var n1 = self._nc.edge_coords[self._mesh.edge(hs[1])]
        var n2 = self._nc.edge_coords[self._mesh.edge(hs[2])]
        if n0 < 0 and n1 < 0 and n2 < 0:
            # every edge along an input edge: the face is an input face
            var input_he = self._get_shared_input_edge(h0)
            var input_face = input_mesh.face(input_he)
            var b = bary
            var ih0 = input_mesh.halfedge(input_face)
            if input_he == ih0:
                pass
            elif input_he == input_mesh.next(ih0):
                b = _rotate(_rotate(b))
            elif input_he == input_mesh.next(input_mesh.next(ih0)):
                b = _rotate(b)
            else:
                raise GeometryError(
                    .unsupported, "face split: the input face is not a triangle"
                )
            return _FaceSplitData(SurfacePoint(input_face, b), [0, 0, 0])
        if n0 <= 0 and n1 <= 0 and n2 <= 0:
            # no crossings: inside one input face
            var input_face = self.get_parent_face(f)
            var b = Vector3.zero()
            var i = 0
            for v in self._mesh.adjacent_vertices(f):
                b += (
                    bary[i]
                    * locs[v].in_face(input_mesh, input_face).face_coords
                )
                i += 1
            return _FaceSplitData(SurfacePoint(input_face, b), [0, 0, 0])

        # the crossings along each side
        var curves = List[List[NormalCoordinatesCurve]]()
        var boundary_crossings = List[List[Float64]]()
        var curve_times = List[List[Float64]]()
        for k in range(3):
            var cc = self._crossing_curves(hs[k])
            curves.append(cc[0].copy())
            boundary_crossings.append(cc[1].copy())
            curve_times.append(cc[2].copy())
        var counts = compute_vertex_insertion_crossing_counts(
            bary, boundary_crossings
        )
        var corners: List[Corner] = [
            self._mesh.corner(hs[0]),
            self._mesh.corner(hs[1]),
            self._mesh.corner(hs[2]),
        ]
        var input_face = Face()
        var pairs = List[_Pair]()
        var found = False

        # in a corner, or just past one
        for ic in range(3):
            if found:
                break
            var cc = self._nc.strict_corner_coord(self._mesh, corners[ic])
            if cc < 1 or counts[ic] > cc:
                continue
            var just_past = counts[ic] == cc
            var first_he = self._mesh.halfedge(corners[ic])
            var second_he = self._mesh.next(self._mesh.next(first_he))
            var first_index = counts[ic]
            if just_past:
                first_index -= 1
            var second_index = self._nc.edge_coords[
                self._mesh.edge(second_he)
            ] - (first_index + 1)
            var input_he = input_mesh.twin(
                self._curve_input_halfedge(
                    curves[self._index_in_face(first_he)][first_index]
                )
            )
            if just_past:
                input_he = input_mesh.twin(input_he)
            input_face = input_mesh.face(input_he)
            pairs.append(
                self._pair(
                    first_he,
                    first_index + 1,
                    curves,
                    boundary_crossings,
                    curve_times,
                )
            )
            pairs.append(
                self._pair(
                    second_he,
                    second_index + 1,
                    curves,
                    boundary_crossings,
                    curve_times,
                )
            )
            if just_past:
                pairs.append(
                    self._pair(
                        first_he,
                        first_index + 2,
                        curves,
                        boundary_crossings,
                        curve_times,
                    )
                )
                pairs.append(
                    self._pair(
                        second_he,
                        second_index,
                        curves,
                        boundary_crossings,
                        curve_times,
                    )
                )
            else:
                pairs.append(
                    self._pair(
                        first_he,
                        first_index,
                        curves,
                        boundary_crossings,
                        curve_times,
                    )
                )
                if first_index > 0:
                    pairs.append(
                        self._pair(
                            second_he,
                            second_index + 2,
                            curves,
                            boundary_crossings,
                            curve_times,
                        )
                    )
            found = True

        # in a corner with no arcs across it (a fan)
        for ic in range(3):
            if found:
                break
            if counts[ic] != 0:
                continue
            var first_he = self._nc.triangle_inequality_violation(self._mesh, f)
            if first_he == Halfedge():
                raise GeometryError(
                    .internal, "face split: expected a fan triangle"
                )
            var long_he = self._index_in_face(first_he)
            if ic == (long_he + 1) % 3 or ic == (long_he + 2) % 3:
                continue
            var input_he = input_mesh.twin(
                self._curve_input_halfedge(curves[long_he][0])
            )
            input_face = input_mesh.face(input_he)
            pairs.append(
                self._pair(first_he, 1, curves, boundary_crossings, curve_times)
            )
            pairs.append(
                self._pair(first_he, 0, curves, boundary_crossings, curve_times)
            )
            pairs.append(
                self._pair(
                    self._mesh.next(self._mesh.next(first_he)),
                    0,
                    curves,
                    boundary_crossings,
                    curve_times,
                )
            )
            found = True

        # in the middle of a fan
        if not found:
            var first_he = self._nc.triangle_inequality_violation(self._mesh, f)
            if first_he == Halfedge():
                raise GeometryError(
                    .internal, "face split: expected a fan triangle"
                )
            var long_he = self._index_in_face(first_he)
            var index = counts[long_he] - 1
            var input_he = self._curve_input_halfedge(curves[long_he][index])
            input_face = input_mesh.face(input_he)
            pairs.append(
                self._pair(
                    first_he, index + 1, curves, boundary_crossings, curve_times
                )
            )
            pairs.append(
                self._pair(
                    self._mesh.next(self._mesh.next(first_he)),
                    0,
                    curves,
                    boundary_crossings,
                    curve_times,
                )
            )
            pairs.append(
                self._pair(
                    first_he, index + 2, curves, boundary_crossings, curve_times
                )
            )

        # the minimal-norm combination of the intrinsic points giving bary,
        # applied to their input points: b = P^T (P P^T)^-1 bary
        var ppt = List[Float64](length=9, fill=0.0)
        for p in pairs:
            for r in range(3):
                for c in range(3):
                    ppt[3 * r + c] += p.intrinsic[r] * p.intrinsic[c]
        var lam = _solve3(ppt, bary)
        var insertion = Vector3.zero()
        for p in pairs:
            var coef = p.intrinsic.dot(lam)
            insertion += (
                coef * p.input.in_face(input_mesh, input_face).face_coords
            )

        # rarely rounding gives one large and one small coordinate: split
        # the excess evenly
        var tol = 0.5
        if (
            insertion.x < -tol
            or insertion.y < -tol
            or insertion.z < -tol
            or insertion.x > 1 + tol
            or insertion.y > 1 + tol
            or insertion.z > 1 + tol
        ):
            if insertion.x > 1 + tol:
                if insertion.y < 0:
                    var s = (1.0 - insertion.z) / 2.0
                    insertion.x = s
                    insertion.y = s
                elif insertion.z < 0:
                    var s = (1.0 - insertion.y) / 2.0
                    insertion.x = s
                    insertion.z = s
            elif insertion.y > 1 + tol:
                if insertion.x < 0:
                    var s = (1.0 - insertion.z) / 2.0
                    insertion.x = s
                    insertion.y = s
                elif insertion.z < 0:
                    var s = (1.0 - insertion.x) / 2.0
                    insertion.y = s
                    insertion.z = s
            elif insertion.z > 1 + tol:
                if insertion.x < 0:
                    var s = (1.0 - insertion.y) / 2.0
                    insertion.x = s
                    insertion.z = s
                elif insertion.y < 0:
                    var s = (1.0 - insertion.x) / 2.0
                    insertion.y = s
                    insertion.z = s
        insertion.x = clamp(insertion.x, 0.0, 1.0)
        insertion.y = clamp(insertion.y, 0.0, 1.0)
        insertion.z = clamp(insertion.z, 0.0, 1.0)
        insertion /= insertion.x + insertion.y + insertion.z
        return _FaceSplitData(SurfacePoint(input_face, insertion), counts^)

    def _curve_ends(
        self, curve: NormalCoordinatesCurve
    ) -> Tuple[Vertex, Vertex]:
        """Returns the vertices a curve crossing edges starts and ends at."""
        var first = curve.crossings[0].halfedge
        var last = curve.crossings[len(curve.crossings) - 1].halfedge
        return (
            self._mesh.vertex(self._mesh.next(self._mesh.next(first))),
            self._mesh.tip_vertex(self._mesh.next(self._mesh.twin(last))),
        )

    def _curve_input_halfedge(
        self, curve: NormalCoordinatesCurve
    ) raises GeometryError -> Halfedge:
        """Returns the input halfedge a stretch of an input edge between
        two vertices lies on, oriented along it (`identify_input_edge()`,
        but also for a stretch starting at a vertex on the input edge)."""
        var ends = self._curve_ends(curve)
        ref start = self._shared.vertex_locations[ends[0]]
        if start.type == SurfacePointType.VERTEX:
            return self.identify_input_edge(curve)
        ref input_mesh = self._shared.input.mesh()
        var e = start.edge
        var t1 = _t_on(input_mesh, e, self._shared.vertex_locations[ends[1]])
        var h = input_mesh.halfedge(e)
        return h if t1 > start.t_edge else input_mesh.twin(h)

    def _point_on_input(
        self, curve: NormalCoordinatesCurve, t: Float64
    ) raises GeometryError -> SurfacePoint:
        """Returns the input point `t` of the way along a stretch of an
        input edge, placed along the whole input edge."""
        ref input_mesh = self._shared.input.mesh()
        var ends = self._curve_ends(curve)
        var e = input_mesh.edge(self._curve_input_halfedge(curve))
        var t0 = _t_on(input_mesh, e, self._shared.vertex_locations[ends[0]])
        var t1 = _t_on(input_mesh, e, self._shared.vertex_locations[ends[1]])
        return SurfacePoint(e, t0 + (t1 - t0) * t)

    def _index_in_face(self, he: Halfedge) -> Int:
        """Returns a halfedge's position in its face (0, 1, or 2)."""
        var h = self._mesh.halfedge(self._mesh.face(he))
        if he == h:
            return 0
        if he == self._mesh.next(h):
            return 1
        return 2

    def _pair(
        self,
        he: Halfedge,
        pos: Int,
        curves: List[List[NormalCoordinatesCurve]],
        boundary_crossings: List[List[Float64]],
        curve_times: List[List[Float64]],
    ) raises GeometryError -> _Pair:
        """Returns the `pos`-th point along a side of a face (0 its tail,
        then the crossings, then its tip), in the face and on the input."""
        var k = self._index_in_face(he)
        if pos == 0:
            return _Pair(
                _he_bary(self._mesh, he, 0),
                self._shared.vertex_locations[self._mesh.vertex(he)],
            )
        if pos == _pos(self._nc.edge_coords[self._mesh.edge(he)]) + 1:
            return _Pair(
                _he_bary(self._mesh, he, 1),
                self._shared.vertex_locations[self._mesh.tip_vertex(he)],
            )
        return _Pair(
            _he_bary(self._mesh, he, boundary_crossings[k][pos - 1]),
            self._point_on_input(curves[k][pos - 1], curve_times[k][pos - 1]),
        )

    def _trace_next_curve(
        self, old: NormalCoordinatesCurve
    ) raises GeometryError -> Optional[NormalCoordinatesCurve]:
        """Returns the stretch of an input edge after one ending at a vertex
        of the triangulation that is on the input edge (located on it), or
        None if the input edge ends there."""
        var last = old.crossings[len(old.crossings) - 1]
        if last.index < 0:
            var v = self._mesh.tip_vertex(last.halfedge)
            if self._shared.vertex_locations[v].type != SurfacePointType.EDGE:
                return None
            for he in self._mesh.outgoing_halfedges(v):
                if (
                    he != self._mesh.twin(last.halfedge)
                    and self._nc.edge_coords[self._mesh.edge(he)] < 0
                ):
                    return NormalCoordinatesCurve(
                        [NormalCoordinatesCrossing(-1, he)]
                    )
            for c in self._mesh.adjacent_corners(v):
                if self._nc.strict_degree(self._mesh, c) > 0:
                    return self._nc.topological_trace(self._mesh, c, 0)
            raise GeometryError(
                .internal, "trace_input_halfedge: the input edge stops"
            )
        var incoming = self._mesh.corner(
            self._mesh.next(self._mesh.next(self._mesh.twin(last.halfedge)))
        )
        var v = self._mesh.vertex(incoming)
        if self._shared.vertex_locations[v].type != SurfacePointType.EDGE:
            return None
        for he in self._mesh.outgoing_halfedges(v):
            if self._nc.edge_coords[self._mesh.edge(he)] < 0:
                return NormalCoordinatesCurve(
                    [NormalCoordinatesCrossing(-1, he)]
                )
        for c in self._mesh.adjacent_corners(v):
            if self._nc.strict_degree(self._mesh, c) > 0 and c != incoming:
                return self._nc.topological_trace(self._mesh, c, 0)
        raise GeometryError(
            .internal, "trace_input_halfedge: the input edge stops"
        )

    def _build_common_subdivision(
        mut self,
    ) raises GeometryError -> CommonSubdivision:
        """Builds the common subdivision from the coordinates:
        geometry-central's `constructCommonSubdivision`, but placing a
        crossing along the whole input edge (see the module doc string)."""
        ref input_mesh = self._shared.input.mesh()
        ref locs = self._shared.vertex_locations
        var cs = CommonSubdivision(input_mesh, self._mesh)
        var a_vtx = List[Int](length=input_mesh.vertex_index_size(), fill=-1)
        var b_vtx = List[Int](length=self._mesh.vertex_index_size(), fill=-1)
        for v in self._mesh.vertices():
            ref p = locs[v]
            var kind = CSIntersectionType.FACE_VERTEX
            if p.type == SurfacePointType.VERTEX:
                kind = CSIntersectionType.VERTEX_VERTEX
                a_vtx[p.vertex.index()] = len(cs.points)
            elif p.type == SurfacePointType.EDGE:
                kind = CSIntersectionType.EDGE_VERTEX
            b_vtx[v.index()] = cs.add_point(kind, p, SurfacePoint(v), True)
        for e in self._mesh.edges():
            var n = _pos(self._nc.edge_coords[e])
            var ids = List[Int](length=n + 2, fill=-1)
            var h = self._mesh.halfedge(e)
            ids[0] = b_vtx[self._mesh.vertex(h).index()]
            ids[n + 1] = b_vtx[self._mesh.tip_vertex(h).index()]
            cs.points_along_b[e] = ids^

        # SAFETY: the constructor sets the edge lengths, and nothing drops them:
        # they are the input.
        ref lengths = self._c.edge_lengths.unsafe_value()
        for ea in input_mesh.edges():
            var ha = input_mesh.halfedge(ea)
            var components = self.trace_input_halfedge(ha)
            var along = List[Int]()
            along.append(a_vtx[input_mesh.vertex(ha).index()])
            for curve in components:
                ref path = curve.crossings
                if len(path) == 1 and path[0].index < 0:
                    # along an intrinsic edge
                    var hb = path[0].halfedge
                    var eb = self._mesh.edge(hb)
                    var positive = hb == self._mesh.halfedge(eb)
                    var pid = cs.add_point(
                        CSIntersectionType.EDGE_PARALLEL,
                        SurfacePoint(ea, 0.5),
                        SurfacePoint(eb, 0.5),
                        positive,
                    )
                    var ids = cs.points_along_b[eb].copy()
                    ids.append(ids[len(ids) - 1])
                    ids[1] = pid
                    cs.points_along_b[eb] = ids^
                    along.append(pid)
                    along.append(b_vtx[self._mesh.tip_vertex(hb).index()])
                    continue
                # crossing intrinsic edges: place each crossing along the
                # whole input edge, between the stretch's ends
                var start_v = self._mesh.vertex(
                    self._mesh.next(self._mesh.next(path[0].halfedge))
                )
                var last = path[len(path) - 1].halfedge
                var end_v = self._mesh.tip_vertex(
                    self._mesh.next(self._mesh.twin(last))
                )
                var t0 = _t_on(input_mesh, ea, locs[start_v])
                var t1 = _t_on(input_mesh, ea, locs[end_v])
                var geo = generate_full_single_geodesic_geometry(
                    self._mesh, lengths, curve
                )
                for i in range(len(path)):
                    var hb = path[i].halfedge
                    var eb = self._mesh.edge(hb)
                    var positive = hb == self._mesh.halfedge(eb)
                    var t_a = t0 + (t1 - t0) * geo[i + 1].t
                    var ib = path[i].index
                    if not positive:
                        ib = _pos(self._nc.edge_coords[eb]) - ib - 1
                    var pid = cs.add_point(
                        CSIntersectionType.EDGE_TRANSVERSE,
                        SurfacePoint(ea, t_a),
                        geo[i + 1].point,
                        positive,
                    )
                    along.append(pid)
                    cs.points_along_b[eb][ib + 1] = pid
                along.append(b_vtx[end_v.index()])
            cs.points_along_a[ea] = along^

        for e in self._mesh.edges():
            ref ids = cs.points_along_b[e]
            for i in range(len(ids)):
                if ids[i] < 0:
                    raise GeometryError(
                        .internal,
                        (
                            t"common subdivision: missed a crossing on edge"
                            t" {e.index()}"
                        ),
                    )
            for i in range(1, len(ids) - 1):
                if (
                    cs.points[ids[i]].intersection_type
                    == CSIntersectionType.VERTEX_VERTEX
                ):
                    raise GeometryError(
                        .internal,
                        "common subdivision: a vertex in the middle of an edge",
                    )
        return cs^


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


def _vertex_halfedge(mesh: ManifoldSurfaceMesh, v: Vertex, i: Int) -> Halfedge:
    """Returns the `i`-th halfedge counterclockwise from a vertex's first."""
    var he = mesh.halfedge(v)
    for _ in range(i):
        he = mesh.twin(mesh.next(mesh.next(he)))
    return he


def _t_on(
    mesh: ManifoldSurfaceMesh, e: Edge, p: SurfacePoint
) raises GeometryError -> Float64:
    """Returns where a point at an end of an edge or on it is along it."""
    if p.type == SurfacePointType.EDGE and p.edge == e:
        return p.t_edge
    if p.type == SurfacePointType.VERTEX:
        var h = mesh.halfedge(e)
        if p.vertex == mesh.vertex(h):
            return 0.0
        if p.vertex == mesh.tip_vertex(h):
            return 1.0
    raise GeometryError(
        .internal,
        "common subdivision: a stretch's end is not on its input edge",
    )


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
