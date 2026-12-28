# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Follows geometry-central's include/geometrycentral/surface/
# halfedge_element_types.h and .ipp, and utilities/element_iterators.h and
# .ipp (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp
# and the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Defines the handles of a surface mesh's elements, the containers of values
on them, and the iterators that walk the mesh.

The handles are `Vertex`, `Halfedge`, `Corner`, `Edge`, `Face`, and
`BoundaryLoop`; the containers are `VertexData[ValueType]` and its siblings
for the other kinds. The iterators are the ones `ManifoldSurfaceMesh`
returns: over all elements of a kind (`mesh.vertices()`) and around an
element (`mesh.outgoing_halfedges(v)`, `mesh.adjacent_faces(f)`).

*Differences from geometry-central:* navigation is on the mesh, not the
handle: `he.twin().vertex()` is `mesh.vertex(mesh.twin(he))`, and
`v.outgoing_halfedges()` is `mesh.outgoing_halfedges(v)` (see
`ManifoldSurfaceMesh`). One iterator type, `NavigationIterator[NavigatorType]`,
runs every navigator (geometry-central's `NavigationSetBase<N>`), and one,
`ElementRange`, every element range (its `RangeSetBase<F>`). The
boundary-loop navigators are the face ones started from the loop's
halfedge. These navigators are the manifold mesh's, so the vertex
navigators orbit by `twin().next()` alone; the general `SurfaceMesh` has
its own (`SurfaceNavigationIterator`, after geometry-central's
`VertexNeighborIteratorState` for its vertices). `Edge::diamond_boundary()`
returns a `DiamondBoundary` with named fields, and `Edge::adjacent_vertices()`
an `EdgeVertices`, instead of `std::array`s.
"""

from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.utilities.element import ElementHandle, ElementKind
from mogeometry.utilities.mesh_data import MeshData

comptime Vertex = ElementHandle[ElementKind.VERTEX]
"""A vertex of a surface mesh."""
comptime Halfedge = ElementHandle[ElementKind.HALFEDGE]
"""A halfedge: one side of an edge, directed, in one face or boundary
loop."""
comptime Corner = ElementHandle[ElementKind.CORNER]
"""A corner of a face, where an interior halfedge leaves its vertex (the
corner and the halfedge share an index)."""
comptime Edge = ElementHandle[ElementKind.EDGE]
"""An edge: a pair of twin halfedges."""
comptime Face = ElementHandle[ElementKind.FACE]
"""A face, or a boundary loop seen as a face (`mesh.is_boundary_loop(f)`;
such a face cannot index a `FaceData`)."""
comptime BoundaryLoop = ElementHandle[ElementKind.BOUNDARY_LOOP]
"""A boundary loop: a cycle of exterior halfedges, one per hole."""

comptime VertexData[ValueType: Copyable & Deinitable] = MeshData[
    Vertex, ValueType
]
"""A value of type `ValueType` on each vertex.

Parameters:
    ValueType: The value type.
"""
comptime HalfedgeData[ValueType: Copyable & Deinitable] = MeshData[
    Halfedge, ValueType
]
"""A value of type `ValueType` on each halfedge.

Parameters:
    ValueType: The value type.
"""
comptime CornerData[ValueType: Copyable & Deinitable] = MeshData[
    Corner, ValueType
]
"""A value of type `ValueType` on each corner (indexed like halfedges).

Parameters:
    ValueType: The value type.
"""
comptime EdgeData[ValueType: Copyable & Deinitable] = MeshData[Edge, ValueType]
"""A value of type `ValueType` on each edge.

Parameters:
    ValueType: The value type.
"""
comptime FaceData[ValueType: Copyable & Deinitable] = MeshData[Face, ValueType]
"""A value of type `ValueType` on each face.

Parameters:
    ValueType: The value type.
"""
comptime BoundaryLoopData[ValueType: Copyable & Deinitable] = MeshData[
    BoundaryLoop, ValueType
]
"""A value of type `ValueType` on each boundary loop.

Parameters:
    ValueType: The value type.
"""


@fieldwise_init
struct DiamondBoundary(TrivialRegisterPassable):
    """Holds the four halfedges around the two triangles of an interior
    edge, as `mesh.diamond_boundary(e)` returns them.

    For `h = halfedge(e)` and `t = twin(h)`, they are `next(h)`,
    `next(next(h))`, `next(t)`, and `next(next(t))`.
    """

    var next: Halfedge
    """`next(h)`."""
    var next_next: Halfedge
    """`next(next(h))`."""
    var twin_next: Halfedge
    """`next(t)`."""
    var twin_next_next: Halfedge
    """`next(next(t))`."""

    def __getitem__(self, i: Int) -> Halfedge:
        """Returns a halfedge by its position in geometry-central's order.

        Args:
            i: The position, 0 to 3.

        Returns:
            `next`, `next_next`, `twin_next`, or `twin_next_next`.

        Preconditions:
            `i` must be from 0 to 3.
        """
        debug_assert[assert_mode="safe"](
            0 <= i < 4,
            "expected a diamond boundary position from 0 to 3, found one out",
            " of range",
        )
        if i == 0:
            return self.next
        if i == 1:
            return self.next_next
        if i == 2:
            return self.twin_next
        return self.twin_next_next


@fieldwise_init
struct EdgeVertices(TrivialRegisterPassable):
    """Holds the two ends of an edge, as `mesh.adjacent_vertices(e)`
    returns them."""

    var first: Vertex
    """The tail of `halfedge(e)`."""
    var second: Vertex
    """The tip of `halfedge(e)`."""


# ===----------------------------------------------------------------------=== #
# Navigation around an element
# ===----------------------------------------------------------------------=== #


trait Navigator(TrivialRegisterPassable):
    """Describes the state of a walk around an element: how to step, which
    states to yield, and what to yield (geometry-central's navigator
    structs).
    """

    comptime Element: Copyable
    """What the walk yields."""

    def advance(mut self, mesh: ManifoldSurfaceMesh):
        """Steps to the next state.

        Args:
            mesh: The mesh walked on.
        """
        ...

    def is_valid(self, mesh: ManifoldSurfaceMesh) -> Bool:
        """Returns whether the current state yields an element.

        Args:
            mesh: The mesh walked on.

        Returns:
            True if the walk yields at this state.
        """
        ...

    def current(self, mesh: ManifoldSurfaceMesh) -> Self.Element:
        """Returns the element the current state yields.

        Args:
            mesh: The mesh walked on.

        Returns:
            The element.
        """
        ...

    def same(self, other: Self) -> Bool:
        """Returns whether two states are the same.

        The walk ends when it returns to its first valid state.

        Args:
            other: The state to compare with.

        Returns:
            True if the states are equal.
        """
        ...


struct NavigationIterator[NavigatorType: Navigator, origin: ImmOrigin](
    Copyable, Iterator
):
    """Walks a navigator from its first valid state around to it again,
    yielding at each valid state (geometry-central's `NavigationSetBase`).

    Parameters:
        NavigatorType: The navigator.
        origin: The origin of the mesh.
    """

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime Element = Self.NavigatorType.Element
    """What the walk yields."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _mesh: Pointer[ManifoldSurfaceMesh, Self.origin]
    """The mesh walked on."""
    var _state: Self.NavigatorType
    """The state to yield next."""
    var _first: Self.NavigatorType
    """The first valid state, where the walk stops."""
    var _done: Bool
    """Whether the walk is over."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self,
        mesh: Pointer[ManifoldSurfaceMesh, Self.origin],
        start: Self.NavigatorType,
    ):
        """Starts a walk from a state.

        Args:
            mesh: The mesh walked on.
            start: The initial state (the walk begins at the first valid
                state from it; if there is none, it yields nothing).
        """
        self._mesh = mesh
        self._done = False
        var state = start
        while not state.is_valid(mesh[]):
            state.advance(mesh[])
            if state.same(start):
                self._done = True
                break
        self._state = state
        self._first = state

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __iter__(ref self) -> Self:
        """Returns the iterator itself.

        Returns:
            A copy of the iterator.
        """
        return self.copy()

    def __next__(mut self) raises StopIteration -> Self.Element:
        """Returns the next element of the walk.

        Returns:
            The element.

        Raises:
            GeometryError: StopIteration: When the walk is back at its first
                state.
        """
        if self._done:
            raise StopIteration()
        var out = self._state.current(self._mesh[])
        self._state.advance(self._mesh[])
        while not self._state.is_valid(self._mesh[]):
            self._state.advance(self._mesh[])
        if self._state.same(self._first):
            self._done = True
        return out^


@fieldwise_init
struct VertexOutgoingHalfedgeNavigator(Navigator):
    """Walks the halfedges leaving a vertex, in order (`twin().next()`)."""

    comptime Element = Halfedge
    """Yields halfedges."""
    var he: Halfedge
    """The current outgoing halfedge."""

    def advance(mut self, mesh: ManifoldSurfaceMesh):
        """Steps to the next outgoing halfedge.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.next_outgoing_neighbor(self.he)

    def is_valid(self, mesh: ManifoldSurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: every outgoing
        halfedge does.

        Args:
            mesh: The mesh.

        Returns:
            True.
        """
        return True

    def current(self, mesh: ManifoldSurfaceMesh) -> Halfedge:
        """Returns the current halfedge.

        Args:
            mesh: The mesh.

        Returns:
            The current outgoing halfedge.
        """
        return self.he

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct VertexIncomingHalfedgeNavigator(Navigator):
    """Walks the halfedges arriving at a vertex, in order (`next().twin()`)."""

    comptime Element = Halfedge
    """Yields halfedges."""
    var he: Halfedge
    """The current incoming halfedge."""

    def advance(mut self, mesh: ManifoldSurfaceMesh):
        """Steps to the next incoming halfedge.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.next_incoming_neighbor(self.he)

    def is_valid(self, mesh: ManifoldSurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: every incoming
        halfedge does.

        Args:
            mesh: The mesh.

        Returns:
            True.
        """
        return True

    def current(self, mesh: ManifoldSurfaceMesh) -> Halfedge:
        """Returns the current halfedge.

        Args:
            mesh: The mesh.

        Returns:
            The current incoming halfedge.
        """
        return self.he

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct VertexAdjacentVertexNavigator(Navigator):
    """Walks the neighbors of a vertex: the tips of its outgoing halfedges."""

    comptime Element = Vertex
    """Yields vertices."""
    var he: Halfedge
    """The current outgoing halfedge."""

    def advance(mut self, mesh: ManifoldSurfaceMesh):
        """Steps to the next outgoing halfedge.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.next_outgoing_neighbor(self.he)

    def is_valid(self, mesh: ManifoldSurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: every outgoing
        halfedge does.

        Args:
            mesh: The mesh.

        Returns:
            True.
        """
        return True

    def current(self, mesh: ManifoldSurfaceMesh) -> Vertex:
        """Returns the current halfedge's tip.

        Args:
            mesh: The mesh.

        Returns:
            The neighbor.
        """
        return mesh.tip_vertex(self.he)

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct VertexAdjacentCornerNavigator(Navigator):
    """Walks the corners at a vertex: its interior outgoing halfedges'."""

    comptime Element = Corner
    """Yields corners."""
    var he: Halfedge
    """The current outgoing halfedge."""

    def advance(mut self, mesh: ManifoldSurfaceMesh):
        """Steps to the next outgoing halfedge.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.next_outgoing_neighbor(self.he)

    def is_valid(self, mesh: ManifoldSurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: only interior
        halfedges do.

        Args:
            mesh: The mesh.

        Returns:
            True if the halfedge is in a face.
        """
        return mesh.is_interior(self.he)

    def current(self, mesh: ManifoldSurfaceMesh) -> Corner:
        """Returns the current halfedge's corner.

        Args:
            mesh: The mesh.

        Returns:
            The corner.
        """
        return mesh.corner(self.he)

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct VertexAdjacentEdgeNavigator(Navigator):
    """Walks the edges at a vertex: its outgoing halfedges'."""

    comptime Element = Edge
    """Yields edges."""
    var he: Halfedge
    """The current outgoing halfedge."""

    def advance(mut self, mesh: ManifoldSurfaceMesh):
        """Steps to the next outgoing halfedge.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.next_outgoing_neighbor(self.he)

    def is_valid(self, mesh: ManifoldSurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: every outgoing
        halfedge does.

        Args:
            mesh: The mesh.

        Returns:
            True.
        """
        return True

    def current(self, mesh: ManifoldSurfaceMesh) -> Edge:
        """Returns the current halfedge's edge.

        Args:
            mesh: The mesh.

        Returns:
            The edge.
        """
        return mesh.edge(self.he)

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct VertexAdjacentFaceNavigator(Navigator):
    """Walks the faces at a vertex: its interior outgoing halfedges'."""

    comptime Element = Face
    """Yields faces."""
    var he: Halfedge
    """The current outgoing halfedge."""

    def advance(mut self, mesh: ManifoldSurfaceMesh):
        """Steps to the next outgoing halfedge.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.next_outgoing_neighbor(self.he)

    def is_valid(self, mesh: ManifoldSurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: only interior
        halfedges do.

        Args:
            mesh: The mesh.

        Returns:
            True if the halfedge is in a face.
        """
        return mesh.is_interior(self.he)

    def current(self, mesh: ManifoldSurfaceMesh) -> Face:
        """Returns the current halfedge's face.

        Args:
            mesh: The mesh.

        Returns:
            The face.
        """
        return mesh.face(self.he)

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct EdgeAdjacentHalfedgeNavigator(Navigator):
    """Walks the halfedges of an edge (`twin()`)."""

    comptime Element = Halfedge
    """Yields halfedges."""
    var he: Halfedge
    """The current halfedge."""

    def advance(mut self, mesh: ManifoldSurfaceMesh):
        """Steps to the twin.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.sibling(self.he)

    def is_valid(self, mesh: ManifoldSurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: both halfedges do.

        Args:
            mesh: The mesh.

        Returns:
            True.
        """
        return True

    def current(self, mesh: ManifoldSurfaceMesh) -> Halfedge:
        """Returns the current halfedge.

        Args:
            mesh: The mesh.

        Returns:
            The current halfedge.
        """
        return self.he

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct EdgeAdjacentInteriorHalfedgeNavigator(Navigator):
    """Walks the interior halfedges of an edge."""

    comptime Element = Halfedge
    """Yields halfedges."""
    var he: Halfedge
    """The current halfedge."""

    def advance(mut self, mesh: ManifoldSurfaceMesh):
        """Steps to the twin.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.sibling(self.he)

    def is_valid(self, mesh: ManifoldSurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: only interior
        halfedges do.

        Args:
            mesh: The mesh.

        Returns:
            True if the halfedge is in a face.
        """
        return mesh.is_interior(self.he)

    def current(self, mesh: ManifoldSurfaceMesh) -> Halfedge:
        """Returns the current halfedge.

        Args:
            mesh: The mesh.

        Returns:
            The current halfedge.
        """
        return self.he

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct EdgeAdjacentFaceNavigator(Navigator):
    """Walks the faces on either side of an edge."""

    comptime Element = Face
    """Yields faces."""
    var he: Halfedge
    """The current halfedge."""

    def advance(mut self, mesh: ManifoldSurfaceMesh):
        """Steps to the twin.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.sibling(self.he)

    def is_valid(self, mesh: ManifoldSurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: only interior
        halfedges do.

        Args:
            mesh: The mesh.

        Returns:
            True if the halfedge is in a face.
        """
        return mesh.is_interior(self.he)

    def current(self, mesh: ManifoldSurfaceMesh) -> Face:
        """Returns the current halfedge's face.

        Args:
            mesh: The mesh.

        Returns:
            The face.
        """
        return mesh.face(self.he)

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct FaceAdjacentHalfedgeNavigator(Navigator):
    """Walks the halfedges around a face or boundary loop (`next()`)."""

    comptime Element = Halfedge
    """Yields halfedges."""
    var he: Halfedge
    """The current halfedge."""

    def advance(mut self, mesh: ManifoldSurfaceMesh):
        """Steps to the next halfedge.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.next(self.he)

    def is_valid(self, mesh: ManifoldSurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: every halfedge does.

        Args:
            mesh: The mesh.

        Returns:
            True.
        """
        return True

    def current(self, mesh: ManifoldSurfaceMesh) -> Halfedge:
        """Returns the current halfedge.

        Args:
            mesh: The mesh.

        Returns:
            The current halfedge.
        """
        return self.he

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct FaceAdjacentVertexNavigator(Navigator):
    """Walks the vertices around a face or boundary loop: its halfedges'
    tails."""

    comptime Element = Vertex
    """Yields vertices."""
    var he: Halfedge
    """The current halfedge."""

    def advance(mut self, mesh: ManifoldSurfaceMesh):
        """Steps to the next halfedge.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.next(self.he)

    def is_valid(self, mesh: ManifoldSurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: every halfedge does.

        Args:
            mesh: The mesh.

        Returns:
            True.
        """
        return True

    def current(self, mesh: ManifoldSurfaceMesh) -> Vertex:
        """Returns the current halfedge's tail.

        Args:
            mesh: The mesh.

        Returns:
            The vertex.
        """
        return mesh.vertex(self.he)

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct FaceAdjacentCornerNavigator(Navigator):
    """Walks the corners of a face."""

    comptime Element = Corner
    """Yields corners."""
    var he: Halfedge
    """The current halfedge."""

    def advance(mut self, mesh: ManifoldSurfaceMesh):
        """Steps to the next halfedge.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.next(self.he)

    def is_valid(self, mesh: ManifoldSurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: every halfedge does.

        Args:
            mesh: The mesh.

        Returns:
            True.
        """
        return True

    def current(self, mesh: ManifoldSurfaceMesh) -> Corner:
        """Returns the current halfedge's corner.

        Args:
            mesh: The mesh.

        Returns:
            The corner.
        """
        return mesh.corner(self.he)

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct FaceAdjacentEdgeNavigator(Navigator):
    """Walks the edges around a face or boundary loop."""

    comptime Element = Edge
    """Yields edges."""
    var he: Halfedge
    """The current halfedge."""

    def advance(mut self, mesh: ManifoldSurfaceMesh):
        """Steps to the next halfedge.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.next(self.he)

    def is_valid(self, mesh: ManifoldSurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: every halfedge does.

        Args:
            mesh: The mesh.

        Returns:
            True.
        """
        return True

    def current(self, mesh: ManifoldSurfaceMesh) -> Edge:
        """Returns the current halfedge's edge.

        Args:
            mesh: The mesh.

        Returns:
            The edge.
        """
        return mesh.edge(self.he)

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct FaceAdjacentFaceNavigator(Navigator):
    """Walks the faces across the edges of a face (a face shows up once
    per edge it shares)."""

    comptime Element = Face
    """Yields faces."""
    var he: Halfedge
    """The current halfedge of this face."""
    var other: Halfedge
    """The current halfedge of the edge, possibly `he` itself."""

    def advance(mut self, mesh: ManifoldSurfaceMesh):
        """Steps to the twin, or to the next edge once back at `he`.

        Args:
            mesh: The mesh.
        """
        self.other = mesh.sibling(self.other)
        if self.he == self.other:
            self.he = mesh.next(self.he)
            self.other = self.he

    def is_valid(self, mesh: ManifoldSurfaceMesh) -> Bool:
        """Returns whether the current state yields: only interior
        halfedges across the edge do.

        Args:
            mesh: The mesh.

        Returns:
            True if `other` is not `he` and is in a face.
        """
        return self.he != self.other and mesh.is_interior(self.other)

    def current(self, mesh: ManifoldSurfaceMesh) -> Face:
        """Returns the face across the current edge.

        Args:
            mesh: The mesh.

        Returns:
            The face of `other`.
        """
        return mesh.face(self.other)

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same pair of halfedges.

        Args:
            other: The other state.

        Returns:
            True if both halfedges are equal.
        """
        return self.he == other.he and self.other == other.other


# ===----------------------------------------------------------------------=== #
# Ranges of elements
# ===----------------------------------------------------------------------=== #


struct RangeFilter:
    """Selects which elements of a kind an `ElementRange` yields."""

    comptime ALL = 0
    """Every live element."""
    comptime INTERIOR = 1
    """Live halfedges in faces."""
    comptime EXTERIOR = 2
    """Live halfedges in boundary loops."""


struct ElementRange[kind: Int, filter: Int, origin: ImmOrigin](
    Copyable, Iterator
):
    """Iterates over the live elements of a kind, by index
    (geometry-central's `RangeSetBase`).

    The mesh's element ranges return it: `mesh.vertices()`,
    `mesh.interior_halfedges()`, and the others.

    Parameters:
        kind: The `ElementKind`.
        filter: The `RangeFilter`.
        origin: The origin of the mesh.
    """

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime Element = ElementHandle[Self.kind]
    """Yields handles of this kind."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _mesh: Pointer[ManifoldSurfaceMesh, Self.origin]
    """The mesh."""
    var _i: Int
    """The next index to consider."""
    var _end: Int
    """One past the last index."""
    var _dense: Bool
    """Whether every index is a live element (a compressed mesh, and no
    filter), so none needs checking."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self, mesh: Pointer[ManifoldSurfaceMesh, Self.origin], end: Int
    ):
        """Initializes the range of indices `0 ..< end`.

        Args:
            mesh: The mesh.
            end: One past the last index (the mesh's index size).
        """
        self._mesh = mesh
        self._i = 0
        self._end = end
        self._dense = (
            Self.filter == RangeFilter.ALL
            and Self.kind != ElementKind.CORNER
            and mesh[].is_compressed()
        )

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __iter__(ref self) -> Self:
        """Returns the iterator itself.

        Returns:
            A copy of the iterator.
        """
        return self.copy()

    def __next__(mut self) raises StopIteration -> Self.Element:
        """Returns the next live element.

        Returns:
            Its handle.

        Raises:
            GeometryError: StopIteration: After the last one.
        """
        if not self._dense:
            while self._i < self._end and not self._mesh[]._element_okay[
                Self.kind, Self.filter
            ](self._i):
                self._i += 1
        if self._i >= self._end:
            raise StopIteration()
        var i = self._i
        self._i += 1
        return Self.Element(index=i, tag=self._mesh[].mesh_tag())
