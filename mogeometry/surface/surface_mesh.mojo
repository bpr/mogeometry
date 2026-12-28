# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# surface_mesh.h and .ipp, halfedge_element_types.ipp (the navigation of a
# general mesh), and src/surface/surface_mesh.cpp (commit 019669d, MIT
# License, Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Defines `SurfaceMesh`, geometry-central's general halfedge mesh: polygon
faces glued along edges in any way, so edges may have more than two faces
(non-manifold edges), vertices may join fans that touch only at them
(non-manifold vertices), and neighboring faces may disagree on orientation.

Its use is to read and repair what `ManifoldSurfaceMesh` rejects: a mesh file
with such defects is read into a `SurfaceMesh` (`read_surface_mesh`),
repaired (`separate_nonmanifold_edges()`, `greedily_orient_faces()`,
`separate_nonmanifold_vertices()`), and converted (`to_manifold_mesh()`).
`SurfaceMeshWithPositions.repair()` does all three, carrying the vertex
positions and texture coordinates along, with three changes (not in
geometry-central): it orients each sheet of faces first, by majority
(`orient_faces_by_majority()`), pairs the faces at a non-manifold edge by
their angles around it (`separate_nonmanifold_edges(positions)`), and
before splitting vertices cuts the edges no reorientation can fix
(`separate_unoriented_edges()`). Its result's connectivity then does not
depend on the order of the faces.

Each halfedge lies in a face (there are no boundary loops or exterior
halfedges) and has a sibling: the halfedges of an edge form a cycle under
`sibling()`, a boundary edge's one halfedge being its own sibling. Each
halfedge also has an orientation, whether it points the way its edge's
halfedge does (or the opposite way, with the opposite flag). Each vertex
keeps cyclic lists of its outgoing and incoming halfedges, which its
navigators walk. Navigation is on the mesh, with the same handles and method
names as `ManifoldSurfaceMesh` (`mesh.next(h)`, `mesh.adjacent_faces(v)`);
`twin(h)` is `sibling(h)`, as in geometry-central. Element indices are
geometry-central's exactly.

*Differences from geometry-central:* as for `ManifoldSurfaceMesh`,
navigation and element queries are mesh methods. No mutation of this mesh
deletes an element (none of geometry-central's does), so it is always
compressed: `compress()` does nothing, its generation stays 0, and there is
no `is_dead`. The constructor from a twin list (which throws "not
implemented" in geometry-central), boundary loops (a general mesh never has
any), `prev_orbit_vertex` (which does not end on a boundary edge), the
capacity queries, `copy`, and the Eigen matrix forms are not ported. A
`SurfaceMesh` is a type of its own, not a base of `ManifoldSurfaceMesh`; the
geometries and algorithms take only a `ManifoldSurfaceMesh` (convert with
`to_manifold_mesh()`).

*Where geometry-central is wrong:* its `n_connected_components` merges each
edge's tail with its sibling's tail, so an edge's two ends are joined only
when the sibling points the other way: a lone triangle has three components.
Here an edge's two ends are merged. Its `duplicate_face` does not count the
new face's halfedges as interior, so `n_interior_halfedges` and `n_corners`
come out short by them; here they count. Its `separate_nonmanifold_edges`
keeps an edge's halfedge glued to its sibling whatever their orientations.
Two faces glued pointing the same way agree only once one is inverted, and
where both belong to one oriented sheet no inversion makes the whole agree:
a strip glued to itself at a column turned over comes out a Mobius band,
which `to_manifold_mesh` rejects. Here an edge's halfedge is paired with the
first sibling pointing the other way, if there is one (else with its
sibling), and that strip comes out orientable.

Without positions, which faces stay glued at an edge of three or more is
decided by halfedge order and orientation alone; with them
(`separate_nonmanifold_edges(positions)`), by the faces' angles around the
edge and their orientations: two closed surfaces touching along an edge
come apart, two cavities are joined. A duplicated face (a face listed twice)
stays glued to its copy along its boundary edges, pointing the same way, which
no reorientation repairs (`separate_unoriented_edges()` would cut it off along
them): strip duplicate faces from the face list first
(`SimplePolygonMesh.strip_duplicate_faces()`, as the readers' `repair` option
does).

Examples:

```mojo
var faces: List[List[Int]] = [[0, 1, 2], [1, 0, 3], [0, 1, 4]]
var mesh = SurfaceMesh(faces)
print(mesh.is_edge_manifold())  # False: three faces at edge 0 -- 1
mesh.separate_nonmanifold_edges()
mesh.greedily_orient_faces()
_ = mesh.separate_nonmanifold_vertices()
var manifold = mesh.to_manifold_mesh()
```
"""

from mogeometry.errors import GeometryError
from mogeometry.surface.halfedge_element_types import (
    Corner,
    CornerData,
    DiamondBoundary,
    Edge,
    EdgeData,
    EdgeVertices,
    Face,
    FaceData,
    Halfedge,
    HalfedgeData,
    Vertex,
    VertexData,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from std.math import atan2

from mogeometry.utilities.disjoint_sets import DisjointSets
from mogeometry.utilities.element import (
    ElementHandle,
    ElementKind,
    ElementMesh,
    INVALID_IND,
    MESH_CHECKS,
    MESH_INDEX,
    MeshTag,
)
from mogeometry.utilities.vector3 import Vector3

comptime _Index = Scalar[MESH_INDEX]
"""A stored connectivity entry."""

comptime _MAX_INDEX = Int(_Index.max)
"""The largest index the storage holds."""


def _fnv1a(hash: UInt64, x: Int) -> UInt64:
    """Returns one step of 64-bit FNV-1a, over the eight bytes of `x`."""
    var h = hash
    var u = UInt64(x)
    for k in range(8):
        h = (h ^ ((u >> UInt64(8 * k)) & 0xFF)) * 0x100000001B3
    return h


@inline(.always)
def _as[
    other: Int, //, kind: Int
](e: ElementHandle[other]) -> ElementHandle[kind]:
    """Returns a handle as a handle of another kind (same index and tag),
    for navigators whose yield kind is a parameter."""
    return ElementHandle[kind](index=e.index(), tag=e.tag())


def _link_cycles(
    keys: List[Int],
    n_vertices: Int,
    mut next: List[_Index],
    mut prev: List[_Index],
    mut start: List[_Index],
):
    """Links the halfedges of each vertex (`keys[h]` is `h`'s vertex) into
    a cycle in index order, as geometry-central's
    `initializeHalfedgeNeighbors` does from its vertex iteration cache."""
    # one pass appending each halfedge to its vertex's list, then each
    # list closed into a cycle
    var last = List[Int](length=n_vertices, fill=INVALID_IND)
    for v in range(n_vertices):
        start[v] = _Index(INVALID_IND)
    for h in range(len(keys)):
        var v = keys[h]
        var l = last[v]
        if l == INVALID_IND:
            start[v] = _Index(h)
        else:
            next[l] = _Index(h)
            prev[h] = _Index(l)
        last[v] = h
    for v in range(n_vertices):
        var l = last[v]
        if l != INVALID_IND:
            var first = Int(start[v])
            next[l] = _Index(first)
            prev[first] = _Index(l)


# ===----------------------------------------------------------------------=== #
# Navigation around an element
# ===----------------------------------------------------------------------=== #


trait SurfaceNavigator(TrivialRegisterPassable):
    """Describes the state of a walk around an element of a `SurfaceMesh`
    (the general mesh's counterpart of `Navigator`)."""

    comptime Element: Copyable
    """What the walk yields."""

    def advance(mut self, mesh: SurfaceMesh):
        """Steps to the next state.

        Args:
            mesh: The mesh walked on.
        """
        ...

    def is_valid(self, mesh: SurfaceMesh) -> Bool:
        """Returns whether the current state yields an element.

        Args:
            mesh: The mesh walked on.

        Returns:
            True if the walk yields at this state.
        """
        ...

    def current(self, mesh: SurfaceMesh) -> Self.Element:
        """Returns the element the current state yields.

        Args:
            mesh: The mesh walked on.

        Returns:
            The element.
        """
        ...

    def same(self, other: Self) -> Bool:
        """Returns whether two states are the same (the walk ends back at
        its first valid state).

        Args:
            other: The state to compare with.

        Returns:
            True if the states are equal.
        """
        ...


struct SurfaceNavigationIterator[
    NavigatorType: SurfaceNavigator, origin: ImmOrigin
](Copyable, Iterator):
    """Walks a navigator from its first valid state around to it again,
    yielding at each valid state (geometry-central's `NavigationSetBase`, on
    a general mesh).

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

    var _mesh: Pointer[SurfaceMesh, Self.origin]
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
        mesh: Pointer[SurfaceMesh, Self.origin],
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
struct SurfaceVertexOutgoingNavigator[kind: Int](SurfaceNavigator):
    """Walks a vertex's list of outgoing halfedges, yielding each halfedge
    (`kind` `HALFEDGE`), its corner (`CORNER`), or its face (`FACE`).

    Parameters:
        kind: The `ElementKind` yielded.
    """

    comptime Element = ElementHandle[Self.kind]
    """Yields handles of `kind`."""
    var he: Halfedge
    """The current outgoing halfedge."""

    def advance(mut self, mesh: SurfaceMesh):
        """Steps to the next outgoing halfedge.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.next_outgoing_neighbor(self.he)

    def is_valid(self, mesh: SurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: every one does.

        Args:
            mesh: The mesh.

        Returns:
            True.
        """
        return True

    def current(self, mesh: SurfaceMesh) -> ElementHandle[Self.kind]:
        """Returns the halfedge, its corner, or its face.

        Args:
            mesh: The mesh.

        Returns:
            The element of `kind`.
        """
        comptime match Self.kind:
            case ElementKind.CORNER:
                return _as[Self.kind](mesh.corner(self.he))
            case ElementKind.FACE:
                return _as[Self.kind](mesh.face(self.he))
            case _:
                return _as[Self.kind](self.he)

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct SurfaceVertexIncomingNavigator(SurfaceNavigator):
    """Walks a vertex's list of incoming halfedges."""

    comptime Element = Halfedge
    """Yields halfedges."""
    var he: Halfedge
    """The current incoming halfedge."""

    def advance(mut self, mesh: SurfaceMesh):
        """Steps to the next incoming halfedge.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.next_incoming_neighbor(self.he)

    def is_valid(self, mesh: SurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: every one does.

        Args:
            mesh: The mesh.

        Returns:
            True.
        """
        return True

    def current(self, mesh: SurfaceMesh) -> Halfedge:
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
struct SurfaceVertexNeighborNavigator[kind: Int](SurfaceNavigator):
    """Walks a vertex's outgoing halfedges, then its incoming ones, yielding
    at each edge's own halfedge the edge (`kind` `EDGE`) or its other end
    (`VERTEX`), so each edge once (geometry-central's
    `VertexNeighborIteratorState`).

    Parameters:
        kind: The `ElementKind` yielded.
    """

    comptime Element = ElementHandle[Self.kind]
    """Yields handles of `kind`."""
    var he: Halfedge
    """The current halfedge."""
    var first: Halfedge
    """Where the current list (outgoing or incoming) started."""
    var incoming: Bool
    """Whether the walk is in the incoming list."""

    def advance(mut self, mesh: SurfaceMesh):
        """Steps along the current list, switching lists at its start.

        Args:
            mesh: The mesh.
        """
        if not self.incoming:
            self.he = mesh.next_outgoing_neighbor(self.he)
            if self.he == self.first:
                self.incoming = True
                self.he = mesh.prev_orbit_face(self.first)
                self.first = self.he
        else:
            self.he = mesh.next_incoming_neighbor(self.he)
            if self.he == self.first:
                self.incoming = False
                self.he = mesh.next(self.first)
                self.first = self.he

    def is_valid(self, mesh: SurfaceMesh) -> Bool:
        """Returns whether the current halfedge is its edge's halfedge.

        Args:
            mesh: The mesh.

        Returns:
            True if it is.
        """
        return self.he == mesh.halfedge(mesh.edge(self.he))

    def current(self, mesh: SurfaceMesh) -> ElementHandle[Self.kind]:
        """Returns the edge, or its end other than the vertex.

        Args:
            mesh: The mesh.

        Returns:
            The element of `kind`.
        """
        comptime if Self.kind == ElementKind.EDGE:
            return _as[Self.kind](mesh.edge(self.he))
        else:
            if self.incoming:
                return _as[Self.kind](mesh.vertex(self.he))
            return _as[Self.kind](mesh.tip_vertex(self.he))

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge in the same
        list.

        Args:
            other: The other state.

        Returns:
            True if they are.
        """
        return self.he == other.he and self.incoming == other.incoming


@fieldwise_init
struct SurfaceEdgeNavigator[kind: Int](SurfaceNavigator):
    """Walks the sibling cycle of an edge, yielding each halfedge (`kind`
    `HALFEDGE`) or its face (`FACE`).

    Parameters:
        kind: The `ElementKind` yielded.
    """

    comptime Element = ElementHandle[Self.kind]
    """Yields handles of `kind`."""
    var he: Halfedge
    """The current halfedge."""

    def advance(mut self, mesh: SurfaceMesh):
        """Steps to the sibling.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.sibling(self.he)

    def is_valid(self, mesh: SurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: every one does.

        Args:
            mesh: The mesh.

        Returns:
            True.
        """
        return True

    def current(self, mesh: SurfaceMesh) -> ElementHandle[Self.kind]:
        """Returns the halfedge or its face.

        Args:
            mesh: The mesh.

        Returns:
            The element of `kind`.
        """
        comptime if Self.kind == ElementKind.FACE:
            return _as[Self.kind](mesh.face(self.he))
        else:
            return _as[Self.kind](self.he)

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct SurfaceFaceNavigator[kind: Int](SurfaceNavigator):
    """Walks around a face, yielding each halfedge (`kind` `HALFEDGE`), its
    corner (`CORNER`), its edge (`EDGE`), or its tail (`VERTEX`).

    Parameters:
        kind: The `ElementKind` yielded.
    """

    comptime Element = ElementHandle[Self.kind]
    """Yields handles of `kind`."""
    var he: Halfedge
    """The current halfedge."""

    def advance(mut self, mesh: SurfaceMesh):
        """Steps to the next halfedge.

        Args:
            mesh: The mesh.
        """
        self.he = mesh.next(self.he)

    def is_valid(self, mesh: SurfaceMesh) -> Bool:
        """Returns whether the current halfedge yields: every one does.

        Args:
            mesh: The mesh.

        Returns:
            True.
        """
        return True

    def current(self, mesh: SurfaceMesh) -> ElementHandle[Self.kind]:
        """Returns the halfedge, its corner, its edge, or its tail.

        Args:
            mesh: The mesh.

        Returns:
            The element of `kind`.
        """
        comptime match Self.kind:
            case ElementKind.CORNER:
                return _as[Self.kind](mesh.corner(self.he))
            case ElementKind.EDGE:
                return _as[Self.kind](mesh.edge(self.he))
            case ElementKind.VERTEX:
                return _as[Self.kind](mesh.vertex(self.he))
            case _:
                return _as[Self.kind](self.he)

    def same(self, other: Self) -> Bool:
        """Returns whether two states are at the same halfedge.

        Args:
            other: The other state.

        Returns:
            True if the halfedges are equal.
        """
        return self.he == other.he


@fieldwise_init
struct SurfaceFaceFaceNavigator(SurfaceNavigator):
    """Walks the faces across the edges of a face: for each of its
    halfedges, the faces of the others around the edge."""

    comptime Element = Face
    """Yields faces."""
    var he: Halfedge
    """The current halfedge of the face."""
    var other: Halfedge
    """The current halfedge around its edge, possibly `he` itself."""

    def advance(mut self, mesh: SurfaceMesh):
        """Steps to the sibling, or to the next edge once back at `he`.

        Args:
            mesh: The mesh.
        """
        self.other = mesh.sibling(self.other)
        if self.he == self.other:
            self.he = mesh.next(self.he)
            self.other = self.he

    def is_valid(self, mesh: SurfaceMesh) -> Bool:
        """Returns whether the current state yields: every halfedge around
        the edge but `he`.

        Args:
            mesh: The mesh.

        Returns:
            True if `other` is not `he`.
        """
        return self.he != self.other

    def current(self, mesh: SurfaceMesh) -> Face:
        """Returns the face of `other`.

        Args:
            mesh: The mesh.

        Returns:
            The face.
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


struct SurfaceElementRange[kind: Int](Copyable, Iterator):
    """Iterates over the elements of a kind of a `SurfaceMesh`, by index
    (which are all live: the mesh never deletes).

    The range is fixed when it is made: elements added while iterating are
    not visited.

    Parameters:
        kind: The `ElementKind`.
    """

    comptime Element = ElementHandle[Self.kind]
    """Yields handles of this kind."""

    var _i: Int
    """The next index."""
    var _end: Int
    """One past the last index."""
    var _tag: Int
    """The mesh's tag, for the handles."""

    def __init__(out self, end: Int, tag: Int):
        """Initializes the range of indices `0 ..< end`.

        Args:
            end: One past the last index.
            tag: The mesh's tag.
        """
        self._i = 0
        self._end = end
        self._tag = tag

    def __iter__(ref self) -> Self:
        """Returns the iterator itself.

        Returns:
            A copy of the iterator.
        """
        return self.copy()

    def __next__(mut self) raises StopIteration -> Self.Element:
        """Returns the next element.

        Returns:
            Its handle.

        Raises:
            GeometryError: StopIteration: After the last one.
        """
        if self._i >= self._end:
            raise StopIteration()
        var i = self._i
        self._i += 1
        return Self.Element(index=i, tag=self._tag)


# ===----------------------------------------------------------------------=== #
# SurfaceMesh
# ===----------------------------------------------------------------------=== #


struct SurfaceMesh(Copyable, ElementMesh, Movable):
    """Holds a general halfedge mesh of polygons: edges with any number of
    faces, vertices with several fans, faces oriented either way.

    Built from faces as lists of vertex indices; see the module doc string
    for the structure and the repairs.

    Examples:

    ```mojo
    var faces: List[List[Int]] = [[0, 1, 2], [0, 3, 4]]  # a bow tie
    var mesh = SurfaceMesh(faces)
    print(mesh.is_manifold())  # False: vertex 0 joins two fans
    var parents = mesh.separate_nonmanifold_vertices()
    print(mesh.n_vertices())  # 6
    ```
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _he_next: List[_Index]
    """Each halfedge's next halfedge around its face."""
    var _he_vertex: List[_Index]
    """Each halfedge's tail."""
    var _he_face: List[_Index]
    """Each halfedge's face."""
    var _he_sibling: List[_Index]
    """Each halfedge's next halfedge around its edge (itself, if alone)."""
    var _he_edge: List[_Index]
    """Each halfedge's edge."""
    var _he_orient: List[Bool]
    """Whether each halfedge points the way its edge's halfedge does (given
    the edge's halfedge's own flag: two halfedges of an edge point the same
    way exactly when their flags are equal)."""
    var _he_in_next: List[_Index]
    """The next halfedge in the incoming list of each halfedge's tip."""
    var _he_in_prev: List[_Index]
    """The previous halfedge in that list."""
    var _he_out_next: List[_Index]
    """The next halfedge in the outgoing list of each halfedge's tail."""
    var _he_out_prev: List[_Index]
    """The previous halfedge in that list."""
    var _v_halfedge: List[_Index]
    """An outgoing halfedge of each vertex."""
    var _v_in_start: List[_Index]
    """A halfedge of each vertex's incoming list."""
    var _v_out_start: List[_Index]
    """A halfedge of each vertex's outgoing list."""
    var _e_halfedge: List[_Index]
    """A halfedge of each edge, which gives the edge its direction."""
    var _f_halfedge: List[_Index]
    """A halfedge of each face."""
    var _modification_tick: Int
    """A count that changes whenever the mesh does."""
    var _manifold_tick: Int
    """The modification tick at which every vertex and edge was last made
    manifold (by `separate_nonmanifold_vertices()`), or -1; while it is
    current, `is_manifold()` need not check."""
    var _tag: Int
    """The mesh's tag (`MeshTag`), on its handles in debug builds."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, polygons: List[List[Int]]) raises GeometryError:
        """Builds a mesh from faces, each a list of 0-based vertex indices.

        Vertex and face indices are kept, and halfedges numbered face by
        face; edge `e` is the `e`-th distinct pair of vertices met reading
        the faces in order, and its halfedge is the first side met along
        it. Around each edge, a halfedge's sibling is the previous one met
        (the first's is the last), as in geometry-central.

        Args:
            polygons: The faces (any orientation, any gluing).

        Raises:
            GeometryError: If a face has fewer than three vertices, an index is
                negative or unused, or the mesh has too many halfedges for
                `MESH_INDEX`.
        """
        var n_faces = len(polygons)
        var n_vertices = 0
        var n_slots = 0
        # seeded otherwise than ManifoldSurfaceMesh's, so the two kinds of
        # mesh built from the same faces get different ids
        var hash: UInt64 = 0x84222325CBF29CE5
        for f in range(n_faces):
            ref poly = polygons[f]
            if len(poly) < 3:
                raise GeometryError(
                    .connectivity,
                    (
                        t"SurfaceMesh: face {f} has degree {len(poly)}; faces"
                        t" must have degree >= 3"
                    ),
                )
            hash = _fnv1a(hash, len(poly))
            for v in poly:
                if v < 0:
                    raise GeometryError(
                        .connectivity, t"SurfaceMesh: negative vertex index {v}"
                    )
                n_vertices = max(n_vertices, v)
                hash = _fnv1a(hash, v)
            n_slots += len(poly)
        n_vertices += 1  # 0-based, so the count is the largest index + 1
        if (
            n_vertices > _MAX_INDEX
            or n_slots > _MAX_INDEX
            or n_faces > _MAX_INDEX
        ):
            raise GeometryError(.value, "SurfaceMesh: too large for MESH_INDEX")

        # == Halfedges, one per side of each face, in order
        var he_next = List[_Index](capacity=n_slots)
        var he_vertex = List[_Index](capacity=n_slots)
        var he_face = List[_Index](capacity=n_slots)
        var tip = List[Int](capacity=n_slots)
        var v_halfedge = List[_Index](length=n_vertices, fill=-1)
        var f_halfedge = List[_Index](capacity=n_faces)
        var used = List[Bool](length=n_vertices, fill=False)
        for f in range(n_faces):
            ref poly = polygons[f]
            var d = len(poly)
            var first = len(he_next)
            f_halfedge.append(_Index(first))
            for k in range(d):
                var h = len(he_next)
                he_next.append(_Index(first if k == d - 1 else h + 1))
                he_vertex.append(_Index(poly[k]))
                he_face.append(_Index(f))
                tip.append(poly[(k + 1) % d])
                v_halfedge[poly[k]] = _Index(h)
                used[poly[k]] = True
        for v in range(n_vertices):
            if not used[v]:
                raise GeometryError(
                    .connectivity, t"SurfaceMesh: unreferenced vertex {v}"
                )

        # == Edges: the halfedges sorted by (lower, higher) end, by two
        # stable counting sorts, so each edge's run is in halfedge order
        # (geometry-central uses a hash map; the result is the same)
        var lo = List[Int](capacity=n_slots)
        var hi = List[Int](capacity=n_slots)
        for h in range(n_slots):
            var a = Int(he_vertex[h])
            lo.append(min(a, tip[h]))
            hi.append(max(a, tip[h]))
        var count = List[Int](length=n_vertices + 1, fill=0)
        for h in range(n_slots):
            count[hi[h] + 1] += 1
        for v in range(n_vertices):
            count[v + 1] += count[v]
        var by_hi = List[Int](length=n_slots, fill=0)
        for h in range(n_slots):
            by_hi[count[hi[h]]] = h
            count[hi[h]] += 1
        count = List[Int](length=n_vertices + 1, fill=0)
        for h in range(n_slots):
            count[lo[h] + 1] += 1
        for v in range(n_vertices):
            count[v + 1] += count[v]
        var order = List[Int](length=n_slots, fill=0)
        for k in range(n_slots):
            var h = by_hi[k]
            order[count[lo[h]]] = h
            count[lo[h]] += 1
        var run_first = List[Int](length=n_slots, fill=0)
        var he_sibling = List[_Index](length=n_slots, fill=-1)
        var k = 0
        while k < n_slots:
            var end = k + 1
            while (
                end < n_slots
                and lo[order[end]] == lo[order[k]]
                and hi[order[end]] == hi[order[k]]
            ):
                end += 1
            # siblings: each halfedge's previous in the run, the first's
            # the last
            for j in range(k, end):
                run_first[order[j]] = order[k]
                he_sibling[order[j]] = _Index(
                    order[j - 1] if j > k else order[end - 1]
                )
            k = end
        var he_edge = List[_Index](length=n_slots, fill=-1)
        var he_orient = List[Bool](length=n_slots, fill=True)
        var e_halfedge = List[_Index]()
        for h in range(n_slots):
            var r = run_first[h]
            if r == h:
                he_edge[h] = _Index(len(e_halfedge))
                e_halfedge.append(_Index(h))
            else:
                he_edge[h] = he_edge[r]
                he_orient[h] = he_vertex[h] == he_vertex[r]

        self._he_next = he_next^
        self._he_vertex = he_vertex^
        self._he_face = he_face^
        self._he_sibling = he_sibling^
        self._he_edge = he_edge^
        self._he_orient = he_orient^
        self._he_in_next = List[_Index]()
        self._he_in_prev = List[_Index]()
        self._he_out_next = List[_Index]()
        self._he_out_prev = List[_Index]()
        self._v_halfedge = v_halfedge^
        self._v_in_start = List[_Index]()
        self._v_out_start = List[_Index]()
        self._e_halfedge = e_halfedge^
        self._f_halfedge = f_halfedge^
        self._modification_tick = 1
        self._manifold_tick = -1
        self._tag = MeshTag.make(MeshTag.id_from_hash(hash), 0)
        self._initialize_halfedge_neighbors()

    def __init__(
        out self,
        *,
        _raw_he_next: List[Int],
        _raw_he_vertex: List[Int],
        _raw_he_face: List[Int],
        _raw_he_sibling: List[Int],
        _raw_he_edge: List[Int],
        _raw_he_orient: List[Bool],
        _raw_v_halfedge: List[Int],
        _raw_e_halfedge: List[Int],
        _raw_f_halfedge: List[Int],
    ) raises GeometryError:
        """Builds a mesh from its raw arrays, as `RichSurfaceMeshData`
        stores them (geometry-central's array constructor, which trusts its
        input; this one checks every index and then the connectivity).

        Args:
            _raw_he_next: Each halfedge's next around its face.
            _raw_he_vertex: Each halfedge's tail.
            _raw_he_face: Each halfedge's face.
            _raw_he_sibling: Each halfedge's next around its edge.
            _raw_he_edge: Each halfedge's edge.
            _raw_he_orient: Whether each halfedge points along its edge.
            _raw_v_halfedge: Each vertex's halfedge.
            _raw_e_halfedge: Each edge's halfedge.
            _raw_f_halfedge: Each face's halfedge.

        Raises:
            GeometryError: If the arrays' lengths disagree, an index is out of
                range (the mesh has no deleted elements), or the
                connectivity is inconsistent.
        """
        var n_h = len(_raw_he_next)
        var n_v = len(_raw_v_halfedge)
        var n_e = len(_raw_e_halfedge)
        var n_f = len(_raw_f_halfedge)
        if (
            len(_raw_he_vertex) != n_h
            or len(_raw_he_face) != n_h
            or len(_raw_he_sibling) != n_h
            or len(_raw_he_edge) != n_h
            or len(_raw_he_orient) != n_h
        ):
            raise GeometryError(
                .connectivity, "SurfaceMesh: raw arrays of inconsistent lengths"
            )
        if (
            n_h > _MAX_INDEX
            or n_v > _MAX_INDEX
            or n_e > _MAX_INDEX
            or n_f > _MAX_INDEX
        ):
            raise GeometryError(.value, "SurfaceMesh: too large for MESH_INDEX")

        def checked(
            values: List[Int], size: Int, what: StaticString
        ) raises GeometryError -> List[_Index]:
            var out = List[_Index](capacity=len(values))
            for i in range(len(values)):
                var x = values[i]
                if x < 0 or x >= size:
                    raise GeometryError(
                        .connectivity,
                        (
                            t"SurfaceMesh: raw {what}[{i}] = {x} is out of"
                            t" range (a general mesh has no deleted elements)"
                        ),
                    )
                out.append(_Index(x))
            return out^

        self._he_next = checked(_raw_he_next, n_h, "he_next")
        self._he_vertex = checked(_raw_he_vertex, n_v, "he_vertex")
        self._he_face = checked(_raw_he_face, n_f, "he_face")
        self._he_sibling = checked(_raw_he_sibling, n_h, "he_sibling")
        self._he_edge = checked(_raw_he_edge, n_e, "he_edge")
        self._he_orient = _raw_he_orient.copy()
        self._he_in_next = List[_Index]()
        self._he_in_prev = List[_Index]()
        self._he_out_next = List[_Index]()
        self._he_out_prev = List[_Index]()
        self._v_halfedge = checked(_raw_v_halfedge, n_h, "v_halfedge")
        self._v_in_start = List[_Index]()
        self._v_out_start = List[_Index]()
        self._e_halfedge = checked(_raw_e_halfedge, n_h, "e_halfedge")
        self._f_halfedge = checked(_raw_f_halfedge, n_h, "f_halfedge")
        self._modification_tick = 1
        self._manifold_tick = -1
        var hash: UInt64 = 0x84222325CBF29CE5
        for i in range(n_h):
            hash = _fnv1a(hash, _raw_he_next[i])
            hash = _fnv1a(hash, _raw_he_vertex[i])
            hash = _fnv1a(hash, _raw_he_sibling[i])
        self._tag = MeshTag.make(MeshTag.id_from_hash(hash), 0)
        self._initialize_halfedge_neighbors()
        self.validate_connectivity()

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def element_capacity(self, kind: Int) -> Int:
        """Returns the number of elements of a kind a container must hold.

        Args:
            kind: An `ElementKind` value.

        Returns:
            The count for that kind (0 boundary loops).
        """
        if kind == ElementKind.VERTEX:
            return self.n_vertices()
        if kind == ElementKind.HALFEDGE or kind == ElementKind.CORNER:
            return self.n_halfedges()
        if kind == ElementKind.EDGE:
            return self.n_edges()
        if kind == ElementKind.FACE:
            return self.n_faces()
        return 0

    @inline(.always)
    def mesh_tag(self) -> Int:
        """Returns the mesh's tag (`MeshTag`), which its handles carry in
        debug builds.

        Returns:
            The tag.
        """
        return self._tag

    def mesh_generation(self) -> Int:
        """Returns how many times the mesh has been renumbered: never.

        Returns:
            0.
        """
        return 0

    def renumbering(
        self, kind: Int, generation: Int
    ) raises GeometryError -> List[Int]:
        """Returns a renumbering: there are none, as the mesh is never
        renumbered.

        Args:
            kind: An `ElementKind` value.
            generation: The generation.

        Returns:
            Nothing; it always raises.

        Raises:
            GeometryError: Always.
        """
        raise GeometryError(.state, "SurfaceMesh: never renumbered")

    def has_element(self, kind: Int, index: Int) -> Bool:
        """Returns whether an index holds an element of a kind (the mesh has
        no deleted elements, no exterior halfedges, and no boundary loops).

        Args:
            kind: An `ElementKind` value.
            index: An index.

        Returns:
            True if the index is in range for the kind.
        """
        return 0 <= index < self.element_capacity(kind)

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    # --- Element counts and index sizes ---

    def n_halfedges(self) -> Int:
        """Returns the number of halfedges (each in a face).

        Returns:
            The count.
        """
        return len(self._he_next)

    def n_interior_halfedges(self) -> Int:
        """Returns the number of halfedges in faces: all of them.

        Returns:
            The count.
        """
        return len(self._he_next)

    def n_exterior_halfedges(self) -> Int:
        """Returns the number of halfedges in boundary loops: none.

        Returns:
            0.
        """
        return 0

    def n_corners(self) -> Int:
        """Returns the number of corners (one per halfedge).

        Returns:
            The count.
        """
        return len(self._he_next)

    def n_vertices(self) -> Int:
        """Returns the number of vertices.

        Returns:
            The count.
        """
        return len(self._v_halfedge)

    def n_interior_vertices(self) -> Int:
        """Returns the number of vertices on no boundary edge (O(n)).

        Returns:
            The count.
        """
        var n = 0
        for v in self.vertices():
            if not self.is_boundary(v):
                n += 1
        return n

    def n_edges(self) -> Int:
        """Returns the number of edges.

        Returns:
            The count.
        """
        return len(self._e_halfedge)

    def n_faces(self) -> Int:
        """Returns the number of faces.

        Returns:
            The count.
        """
        return len(self._f_halfedge)

    def n_boundary_loops(self) -> Int:
        """Returns the number of boundary loops: a general mesh has none.

        Returns:
            0.
        """
        return 0

    def halfedge_index_size(self) -> Int:
        """Returns one past the largest halfedge index.

        Returns:
            The number of halfedges.
        """
        return self.n_halfedges()

    def corner_index_size(self) -> Int:
        """Returns one past the largest corner index.

        Returns:
            The number of halfedges.
        """
        return self.n_halfedges()

    def vertex_index_size(self) -> Int:
        """Returns one past the largest vertex index.

        Returns:
            The number of vertices.
        """
        return self.n_vertices()

    def edge_index_size(self) -> Int:
        """Returns one past the largest edge index.

        Returns:
            The number of edges.
        """
        return self.n_edges()

    def face_index_size(self) -> Int:
        """Returns one past the largest face index.

        Returns:
            The number of faces.
        """
        return self.n_faces()

    def is_compressed(self) -> Bool:
        """Returns whether indices are dense: always, as nothing is ever
        deleted.

        Returns:
            True.
        """
        return True

    def compress(mut self):
        """Does nothing: the mesh never has deleted elements to drop."""
        pass

    # --- Tags and checks ---

    def modification_tick(self) -> Int:
        """Returns a count that changes whenever the mesh does.

        Returns:
            The count.
        """
        return self._modification_tick

    def owns[kind: Int](self, e: ElementHandle[kind]) -> Bool:
        """Returns whether a handle can be used with this mesh: its index is
        in range and, in debug builds, it carries this mesh's tag or none.

        Parameters:
            kind: The `ElementKind` of the handle.

        Args:
            e: The handle.

        Returns:
            True if the handle is valid here.
        """
        var ok = 0 <= e.index() < self._index_size[kind]()
        comptime if MESH_CHECKS:
            ok = ok and (e.tag() == 0 or e.tag() == self._tag)
        return ok

    # --- Elements by index, and all elements of a kind ---

    def vertex(self, index: Int) -> Vertex:
        """Returns the vertex with an index.

        Args:
            index: The index.

        Returns:
            Its handle.
        """
        return self._vertex_at(self._check(Vertex(index)))

    def halfedge(self, index: Int) -> Halfedge:
        """Returns the halfedge with an index.

        Args:
            index: The index.

        Returns:
            Its handle.
        """
        return self._halfedge_at(self._check(Halfedge(index)))

    def corner(self, index: Int) -> Corner:
        """Returns the corner with an index (its halfedge's).

        Args:
            index: The index.

        Returns:
            Its handle.
        """
        return Corner(index=self._check(Corner(index)), tag=self._tag)

    def edge(self, index: Int) -> Edge:
        """Returns the edge with an index.

        Args:
            index: The index.

        Returns:
            Its handle.
        """
        return Edge(index=self._check(Edge(index)), tag=self._tag)

    def face(self, index: Int) -> Face:
        """Returns the face with an index.

        Args:
            index: The index.

        Returns:
            Its handle.
        """
        return self._face_at(self._check(Face(index)))

    def vertices(self) -> SurfaceElementRange[ElementKind.VERTEX]:
        """Returns every vertex, by index.

        Returns:
            An iterator over the vertices.
        """
        return SurfaceElementRange[ElementKind.VERTEX](
            self.n_vertices(), self._tag
        )

    def halfedges(self) -> SurfaceElementRange[ElementKind.HALFEDGE]:
        """Returns every halfedge, by index.

        Returns:
            An iterator over the halfedges.
        """
        return SurfaceElementRange[ElementKind.HALFEDGE](
            self.n_halfedges(), self._tag
        )

    def interior_halfedges(self) -> SurfaceElementRange[ElementKind.HALFEDGE]:
        """Returns every halfedge in a face: all of them.

        Returns:
            An iterator over the halfedges.
        """
        return self.halfedges()

    def corners(self) -> SurfaceElementRange[ElementKind.CORNER]:
        """Returns every corner, by index.

        Returns:
            An iterator over the corners.
        """
        return SurfaceElementRange[ElementKind.CORNER](
            self.n_halfedges(), self._tag
        )

    def edges(self) -> SurfaceElementRange[ElementKind.EDGE]:
        """Returns every edge, by index.

        Returns:
            An iterator over the edges.
        """
        return SurfaceElementRange[ElementKind.EDGE](self.n_edges(), self._tag)

    def faces(self) -> SurfaceElementRange[ElementKind.FACE]:
        """Returns every face, by index.

        Returns:
            An iterator over the faces.
        """
        return SurfaceElementRange[ElementKind.FACE](self.n_faces(), self._tag)

    # --- Halfedges ---

    @inline(.always)
    def sibling(self, h: Halfedge) -> Halfedge:
        """Returns the next halfedge around `h`'s edge (`h` itself on a
        boundary edge).

        Args:
            h: A halfedge.

        Returns:
            Its sibling.
        """
        return self._halfedge_at(Int(self._he_sibling[self._check(h)]))

    @inline(.always)
    def twin(self, h: Halfedge) -> Halfedge:
        """Returns `sibling(h)`, as geometry-central's `twin()` does on a
        general mesh.

        Args:
            h: A halfedge.

        Returns:
            Its sibling.
        """
        return self.sibling(h)

    @inline(.always)
    def next(self, h: Halfedge) -> Halfedge:
        """Returns the next halfedge around `h`'s face.

        Args:
            h: A halfedge.

        Returns:
            The next halfedge.
        """
        return self._halfedge_at(Int(self._he_next[self._check(h)]))

    @inline(.always)
    def vertex(self, h: Halfedge) -> Vertex:
        """Returns the vertex `h` leaves (its tail).

        Args:
            h: A halfedge.

        Returns:
            Its tail vertex.
        """
        return self._vertex_at(Int(self._he_vertex[self._check(h)]))

    @inline(.always)
    def tail_vertex(self, h: Halfedge) -> Vertex:
        """Returns the vertex `h` leaves.

        Args:
            h: A halfedge.

        Returns:
            Its tail vertex.
        """
        return self.vertex(h)

    @inline(.always)
    def tip_vertex(self, h: Halfedge) -> Vertex:
        """Returns the vertex `h` points to.

        Args:
            h: A halfedge.

        Returns:
            Its tip vertex (the tail of `next(h)`).
        """
        return self.vertex(self.next(h))

    @inline(.always)
    def next_outgoing_neighbor(self, h: Halfedge) -> Halfedge:
        """Returns the next halfedge in the outgoing list of `h`'s tail.

        Args:
            h: A halfedge.

        Returns:
            The next outgoing halfedge.
        """
        return self._halfedge_at(Int(self._he_out_next[self._check(h)]))

    @inline(.always)
    def next_incoming_neighbor(self, h: Halfedge) -> Halfedge:
        """Returns the next halfedge in the incoming list of `h`'s tip.

        Args:
            h: A halfedge.

        Returns:
            The next incoming halfedge.
        """
        return self._halfedge_at(Int(self._he_in_next[self._check(h)]))

    @inline(.always)
    def edge(self, h: Halfedge) -> Edge:
        """Returns `h`'s edge.

        Args:
            h: A halfedge.

        Returns:
            Its edge.
        """
        return Edge(index=Int(self._he_edge[self._check(h)]), tag=self._tag)

    @inline(.always)
    def face(self, h: Halfedge) -> Face:
        """Returns `h`'s face.

        Args:
            h: A halfedge.

        Returns:
            Its face.
        """
        return self._face_at(Int(self._he_face[self._check(h)]))

    @inline(.always)
    def corner(self, h: Halfedge) -> Corner:
        """Returns the corner where `h` leaves its tail (same index).

        Args:
            h: A halfedge.

        Returns:
            Its corner.
        """
        return Corner(index=self._check(h), tag=self._tag)

    def is_interior(self, h: Halfedge) -> Bool:
        """Returns whether `h` is in a face: always.

        Args:
            h: A halfedge.

        Returns:
            True.
        """
        _ = self._check(h)
        return True

    def orientation(self, h: Halfedge) -> Bool:
        """Returns `h`'s orientation flag: two halfedges of an edge point
        the same way exactly when their flags are equal.

        Args:
            h: A halfedge.

        Returns:
            The flag (True for an edge's halfedge as built).
        """
        return self._he_orient[self._check(h)]

    def prev_orbit_face(self, h: Halfedge) -> Halfedge:
        """Returns the halfedge before `h` in its face (O(degree)).

        Args:
            h: A halfedge.

        Returns:
            The halfedge whose next is `h`.
        """
        var cur = h
        while True:
            var n = self.next(cur)
            if n == h:
                return cur
            cur = n

    # --- Corners ---

    def halfedge(self, c: Corner) -> Halfedge:
        """Returns the halfedge leaving a corner (same index).

        Args:
            c: A corner.

        Returns:
            Its halfedge.
        """
        return self._halfedge_at(self._check(c))

    def vertex(self, c: Corner) -> Vertex:
        """Returns a corner's vertex.

        Args:
            c: A corner.

        Returns:
            Its vertex.
        """
        return self.vertex(self.halfedge(c))

    def face(self, c: Corner) -> Face:
        """Returns a corner's face.

        Args:
            c: A corner.

        Returns:
            Its face.
        """
        return self.face(self.halfedge(c))

    # --- Vertices ---

    @inline(.always)
    def halfedge(self, v: Vertex) -> Halfedge:
        """Returns an outgoing halfedge of `v`.

        Args:
            v: A vertex.

        Returns:
            Its halfedge.
        """
        return self._halfedge_at(Int(self._v_halfedge[self._check(v)]))

    def corner(self, v: Vertex) -> Corner:
        """Returns a corner at `v` (its halfedge's).

        Args:
            v: A vertex.

        Returns:
            The corner.
        """
        return self.corner(self.halfedge(v))

    def is_boundary(self, v: Vertex) -> Bool:
        """Returns whether `v` is on a boundary edge.

        Args:
            v: A vertex.

        Returns:
            True if one of its edges has one face.
        """
        for e in self.adjacent_edges(v):
            if self.is_boundary(e):
                return True
        return False

    def is_manifold(self, v: Vertex) -> Bool:
        """Returns whether `v`'s edges are manifold and its faces form one
        fan, connected across its edges.

        Args:
            v: A vertex.

        Returns:
            True if the mesh is manifold at `v`.
        """
        for e in self.adjacent_edges(v):
            if not self.is_manifold(e):
                return False
        var seen = List[Int]()
        var todo: List[Int] = [self.face(self.halfedge(v)).index()]
        while len(todo) > 0:
            var f = todo.pop()
            if f in seen:
                continue
            seen.append(f)
            for h in self.adjacent_halfedges(self._face_at(f)):
                if self.vertex(h) == v or self.tip_vertex(h) == v:
                    for g in self.adjacent_faces(self.edge(h)):
                        if not g.index() in seen:
                            todo.append(g.index())
        for f in self.adjacent_faces(v):
            if not f.index() in seen:
                return False
        return True

    def degree(self, v: Vertex) -> Int:
        """Returns the number of edges at `v`.

        Args:
            v: A vertex.

        Returns:
            The count.
        """
        var k = 0
        for _ in self.adjacent_edges(v):
            k += 1
        return k

    def face_degree(self, v: Vertex) -> Int:
        """Returns the number of corners at `v` (a face visiting it twice
        counts twice).

        Args:
            v: A vertex.

        Returns:
            The count.
        """
        var k = 0
        for _ in self.adjacent_faces(v):
            k += 1
        return k

    def outgoing_halfedges(
        ref self, v: Vertex
    ) -> SurfaceNavigationIterator[
        SurfaceVertexOutgoingNavigator[ElementKind.HALFEDGE], origin_of(self)
    ]:
        """Returns the halfedges leaving `v`, around its outgoing list from
        `halfedge(v)`.

        Args:
            v: A vertex.

        Returns:
            An iterator over the halfedges.
        """
        return SurfaceNavigationIterator(
            Pointer(to=self),
            SurfaceVertexOutgoingNavigator[ElementKind.HALFEDGE](
                self.halfedge(v)
            ),
        )

    def incoming_halfedges(
        ref self, v: Vertex
    ) -> SurfaceNavigationIterator[
        SurfaceVertexIncomingNavigator, origin_of(self)
    ]:
        """Returns the halfedges arriving at `v`, around its incoming list
        from the one before `halfedge(v)` in its face.

        Args:
            v: A vertex.

        Returns:
            An iterator over the halfedges.
        """
        return SurfaceNavigationIterator(
            Pointer(to=self),
            SurfaceVertexIncomingNavigator(
                self.prev_orbit_face(self.halfedge(v))
            ),
        )

    def adjacent_vertices(
        ref self, v: Vertex
    ) -> SurfaceNavigationIterator[
        SurfaceVertexNeighborNavigator[ElementKind.VERTEX], origin_of(self)
    ]:
        """Returns the other ends of `v`'s edges, one per edge.

        Args:
            v: A vertex.

        Returns:
            An iterator over the vertices.
        """
        var h = self.halfedge(v)
        return SurfaceNavigationIterator(
            Pointer(to=self),
            SurfaceVertexNeighborNavigator[ElementKind.VERTEX](h, h, False),
        )

    def adjacent_edges(
        ref self, v: Vertex
    ) -> SurfaceNavigationIterator[
        SurfaceVertexNeighborNavigator[ElementKind.EDGE], origin_of(self)
    ]:
        """Returns the edges at `v`, each once.

        Args:
            v: A vertex.

        Returns:
            An iterator over the edges.
        """
        var h = self.halfedge(v)
        return SurfaceNavigationIterator(
            Pointer(to=self),
            SurfaceVertexNeighborNavigator[ElementKind.EDGE](h, h, False),
        )

    def adjacent_corners(
        ref self, v: Vertex
    ) -> SurfaceNavigationIterator[
        SurfaceVertexOutgoingNavigator[ElementKind.CORNER], origin_of(self)
    ]:
        """Returns the corners at `v`.

        Args:
            v: A vertex.

        Returns:
            An iterator over the corners.
        """
        return SurfaceNavigationIterator(
            Pointer(to=self),
            SurfaceVertexOutgoingNavigator[ElementKind.CORNER](
                self.halfedge(v)
            ),
        )

    def adjacent_faces(
        ref self, v: Vertex
    ) -> SurfaceNavigationIterator[
        SurfaceVertexOutgoingNavigator[ElementKind.FACE], origin_of(self)
    ]:
        """Returns the faces at `v`, one per corner.

        Args:
            v: A vertex.

        Returns:
            An iterator over the faces.
        """
        return SurfaceNavigationIterator(
            Pointer(to=self),
            SurfaceVertexOutgoingNavigator[ElementKind.FACE](self.halfedge(v)),
        )

    # --- Edges ---

    @inline(.always)
    def halfedge(self, e: Edge) -> Halfedge:
        """Returns the halfedge that gives `e` its direction.

        Args:
            e: An edge.

        Returns:
            Its halfedge.
        """
        return self._halfedge_at(Int(self._e_halfedge[self._check(e)]))

    def other_vertex(self, e: Edge, v: Vertex) -> Vertex:
        """Returns the end of `e` other than `v`.

        Args:
            e: An edge.
            v: One of its ends.

        Returns:
            The other end.
        """
        var h = self.halfedge(e)
        if self.tail_vertex(h) == v:
            return self.tip_vertex(h)
        return self.tail_vertex(h)

    def first_vertex(self, e: Edge) -> Vertex:
        """Returns the tail of `halfedge(e)`.

        Args:
            e: An edge.

        Returns:
            Its first vertex.
        """
        return self.tail_vertex(self.halfedge(e))

    def second_vertex(self, e: Edge) -> Vertex:
        """Returns the tip of `halfedge(e)`.

        Args:
            e: An edge.

        Returns:
            Its second vertex.
        """
        return self.tip_vertex(self.halfedge(e))

    def adjacent_vertices(self, e: Edge) -> EdgeVertices:
        """Returns the two ends of `e`.

        Args:
            e: An edge.

        Returns:
            Its first and second vertices.
        """
        var h = self.halfedge(e)
        return EdgeVertices(self.tail_vertex(h), self.tip_vertex(h))

    def diamond_boundary(self, e: Edge) raises GeometryError -> DiamondBoundary:
        """Returns the four halfedges around the two triangles at `e`.

        Args:
            e: A manifold interior edge between two triangles.

        Returns:
            `next(h)`, `next(next(h))`, `next(t)`, `next(next(t))`, for
            `h = halfedge(e)` and `t = sibling(h)`.

        Raises:
            GeometryError: If `e` is on the boundary or not manifold, or a face
                beside it is not a triangle.
        """
        var h = self.halfedge(e)
        var hn = self.next(h)
        var hnn = self.next(hn)
        var ht = self.sibling(h)
        var htn = self.next(ht)
        var htnn = self.next(htn)
        if ht == h:
            raise GeometryError(
                .unsupported,
                "cannot construct diamond_boundary() of boundary edge",
            )
        if self.sibling(ht) != h:
            raise GeometryError(
                .unsupported,
                "cannot construct diamond_boundary() of nonmanifold edge",
            )
        if self.next(hnn) != h or self.next(htnn) != ht:
            raise GeometryError(
                .unsupported,
                "cannot construct diamond_boundary() for non-triangular face",
            )
        return DiamondBoundary(hn, hnn, htn, htnn)

    def is_boundary(self, e: Edge) -> Bool:
        """Returns whether `e` has one face.

        Args:
            e: An edge.

        Returns:
            True if its halfedge is its own sibling.
        """
        var h = self.halfedge(e)
        return self.sibling(h) == h

    def is_manifold(self, e: Edge) -> Bool:
        """Returns whether `e` has at most two faces.

        Args:
            e: An edge.

        Returns:
            True if it has one or two halfedges.
        """
        var h = self.halfedge(e)
        var s = self.sibling(h)
        return s == h or self.sibling(s) == h

    def is_oriented(self, e: Edge) -> Bool:
        """Returns whether `e` is a boundary edge or a manifold edge whose
        two halfedges point opposite ways.

        Args:
            e: An edge.

        Returns:
            True if its faces agree on their orientation.
        """
        var h = self.halfedge(e)
        var s = self.sibling(h)
        if s == h:
            return True
        if self.sibling(s) != h:
            return False
        return self.orientation(h) != self.orientation(s)

    def degree(self, e: Edge) -> Int:
        """Returns the number of faces at `e` (halfedges along it).

        Args:
            e: An edge.

        Returns:
            The count.
        """
        var k = 0
        for _ in self.adjacent_halfedges(e):
            k += 1
        return k

    def adjacent_halfedges(
        ref self, e: Edge
    ) -> SurfaceNavigationIterator[
        SurfaceEdgeNavigator[ElementKind.HALFEDGE], origin_of(self)
    ]:
        """Returns the halfedges along `e`, around its sibling cycle from
        `halfedge(e)`.

        Args:
            e: An edge.

        Returns:
            An iterator over the halfedges.
        """
        return SurfaceNavigationIterator(
            Pointer(to=self),
            SurfaceEdgeNavigator[ElementKind.HALFEDGE](self.halfedge(e)),
        )

    def adjacent_interior_halfedges(
        ref self, e: Edge
    ) -> SurfaceNavigationIterator[
        SurfaceEdgeNavigator[ElementKind.HALFEDGE], origin_of(self)
    ]:
        """Returns the halfedges along `e` in faces: all of them.

        Args:
            e: An edge.

        Returns:
            An iterator over the halfedges.
        """
        return self.adjacent_halfedges(e)

    def adjacent_faces(
        ref self, e: Edge
    ) -> SurfaceNavigationIterator[
        SurfaceEdgeNavigator[ElementKind.FACE], origin_of(self)
    ]:
        """Returns the faces at `e`, one per halfedge.

        Args:
            e: An edge.

        Returns:
            An iterator over the faces.
        """
        return SurfaceNavigationIterator(
            Pointer(to=self),
            SurfaceEdgeNavigator[ElementKind.FACE](self.halfedge(e)),
        )

    # --- Faces ---

    @inline(.always)
    def halfedge(self, f: Face) -> Halfedge:
        """Returns a halfedge of `f`.

        Args:
            f: A face.

        Returns:
            Its halfedge.
        """
        return self._halfedge_at(Int(self._f_halfedge[self._check(f)]))

    def is_triangle(self, f: Face) -> Bool:
        """Returns whether `f` has three sides.

        Args:
            f: A face.

        Returns:
            True for a triangle.
        """
        var h = self.halfedge(f)
        return h == self.next(self.next(self.next(h)))

    def degree(self, f: Face) -> Int:
        """Returns the number of sides of `f`.

        Args:
            f: A face.

        Returns:
            The count.
        """
        var k = 0
        for _ in self.adjacent_halfedges(f):
            k += 1
        return k

    def adjacent_halfedges(
        ref self, f: Face
    ) -> SurfaceNavigationIterator[
        SurfaceFaceNavigator[ElementKind.HALFEDGE], origin_of(self)
    ]:
        """Returns the halfedges of `f`, in order from `halfedge(f)`.

        Args:
            f: A face.

        Returns:
            An iterator over the halfedges.
        """
        return SurfaceNavigationIterator(
            Pointer(to=self),
            SurfaceFaceNavigator[ElementKind.HALFEDGE](self.halfedge(f)),
        )

    def adjacent_vertices(
        ref self, f: Face
    ) -> SurfaceNavigationIterator[
        SurfaceFaceNavigator[ElementKind.VERTEX], origin_of(self)
    ]:
        """Returns the vertices of `f`, in order from `halfedge(f)`'s tail.

        Args:
            f: A face.

        Returns:
            An iterator over the vertices.
        """
        return SurfaceNavigationIterator(
            Pointer(to=self),
            SurfaceFaceNavigator[ElementKind.VERTEX](self.halfedge(f)),
        )

    def adjacent_corners(
        ref self, f: Face
    ) -> SurfaceNavigationIterator[
        SurfaceFaceNavigator[ElementKind.CORNER], origin_of(self)
    ]:
        """Returns the corners of `f`, in order.

        Args:
            f: A face.

        Returns:
            An iterator over the corners.
        """
        return SurfaceNavigationIterator(
            Pointer(to=self),
            SurfaceFaceNavigator[ElementKind.CORNER](self.halfedge(f)),
        )

    def adjacent_edges(
        ref self, f: Face
    ) -> SurfaceNavigationIterator[
        SurfaceFaceNavigator[ElementKind.EDGE], origin_of(self)
    ]:
        """Returns the edges of `f`, in order.

        Args:
            f: A face.

        Returns:
            An iterator over the edges.
        """
        return SurfaceNavigationIterator(
            Pointer(to=self),
            SurfaceFaceNavigator[ElementKind.EDGE](self.halfedge(f)),
        )

    def adjacent_faces(
        ref self, f: Face
    ) -> SurfaceNavigationIterator[SurfaceFaceFaceNavigator, origin_of(self)]:
        """Returns the faces across `f`'s edges (a face once per halfedge
        it has along them).

        Args:
            f: A face.

        Returns:
            An iterator over the faces.
        """
        var h = self.halfedge(f)
        return SurfaceNavigationIterator(
            Pointer(to=self), SurfaceFaceFaceNavigator(h, h)
        )

    # --- Whole-mesh queries ---

    def has_boundary(self) -> Bool:
        """Returns whether some edge has one face.

        Returns:
            True if the mesh has a boundary edge.
        """
        for e in self.edges():
            if self.is_boundary(e):
                return True
        return False

    def is_triangular(self) -> Bool:
        """Returns whether every face is a triangle.

        Returns:
            True for a triangle mesh.
        """
        for f in self.faces():
            if not self.is_triangle(f):
                return False
        return True

    def is_manifold(self) -> Bool:
        """Returns whether every edge and every vertex is manifold.

        Returns:
            True if the mesh is manifold.
        """
        if self._manifold_tick == self._modification_tick:
            return True
        if not self.is_edge_manifold():
            return False
        # each vertex's corners must make one fan
        var sets = self._fan_sets()
        var fan = List[Int](length=self.n_vertices(), fill=INVALID_IND)
        for c in range(self.n_halfedges()):
            var v = Int(self._he_vertex[c])
            var root = sets.find(c)
            if fan[v] == INVALID_IND:
                fan[v] = root
            elif fan[v] != root:
                return False
        return True

    def is_edge_manifold(self) -> Bool:
        """Returns whether every edge has at most two faces.

        Returns:
            True if every edge is manifold.
        """
        for e in self.edges():
            if not self.is_manifold(e):
                return False
        return True

    def is_oriented(self) -> Bool:
        """Returns whether every edge is manifold and its faces agree on
        their orientation.

        Returns:
            True if the faces are consistently oriented.
        """
        for e in self.edges():
            if not self.is_oriented(e):
                return False
        return True

    def get_vertex_manifold_status(self) -> VertexData[Bool]:
        """Returns which vertices are manifold.

        Returns:
            `is_manifold(v)` for each vertex.
        """
        var out = VertexData[Bool](self, False)
        for v in self.vertices():
            out[v] = self.is_manifold(v)
        return out^

    def get_edge_manifold_status(self) -> EdgeData[Bool]:
        """Returns which edges are manifold.

        Returns:
            `is_manifold(e)` for each edge.
        """
        var out = EdgeData[Bool](self, False)
        for e in self.edges():
            out[e] = self.is_manifold(e)
        return out^

    def get_edge_oriented_status(self) -> EdgeData[Bool]:
        """Returns which edges are manifold and oriented.

        Returns:
            `is_oriented(e)` for each edge.
        """
        var out = EdgeData[Bool](self, False)
        for e in self.edges():
            out[e] = self.is_oriented(e)
        return out^

    def get_vertex_boundary_status(self) -> VertexData[Bool]:
        """Returns which vertices are on the boundary.

        Returns:
            `is_boundary(v)` for each vertex.
        """
        var out = VertexData[Bool](self, False)
        for v in self.vertices():
            out[v] = self.is_boundary(v)
        return out^

    def n_connected_components(self) -> Int:
        """Returns the number of connected components, joined through edges.

        Returns:
            The count.
        """
        var sets = DisjointSets(self.n_vertices())
        for e in self.edges():
            var h = self.halfedge(e)
            sets.merge(self.vertex(h).index(), self.tip_vertex(h).index())
        var n = 0
        for i in range(self.n_vertices()):
            if sets.find(i) == i:
                n += 1
        return n

    def connecting_edge(self, a: Vertex, b: Vertex) -> Edge:
        """Returns an edge between two vertices.

        Args:
            a: A vertex.
            b: Another vertex.

        Returns:
            The first edge from `a` to `b` around `a`, or the null `Edge()`.
        """
        for e in self.adjacent_edges(a):
            if self.other_vertex(e, a) == b:
                return e
        return Edge()

    def get_vertex_indices(self) -> VertexData[Int]:
        """Returns a dense numbering of the vertices: their indices.

        Returns:
            Each vertex's number.
        """
        var out = VertexData[Int](self, INVALID_IND)
        for v in self.vertices():
            out[v] = v.index()
        return out^

    def get_interior_vertex_indices(self) -> VertexData[Int]:
        """Returns a dense numbering of the interior vertices, in index
        order.

        Returns:
            Each interior vertex's number, and `INVALID_IND` for boundary
            vertices.
        """
        var out = VertexData[Int](self, INVALID_IND)
        var i = 0
        for v in self.vertices():
            if not self.is_boundary(v):
                out[v] = i
                i += 1
        return out^

    def get_halfedge_indices(self) -> HalfedgeData[Int]:
        """Returns a dense numbering of the halfedges: their indices.

        Returns:
            Each halfedge's number.
        """
        var out = HalfedgeData[Int](self, INVALID_IND)
        for h in self.halfedges():
            out[h] = h.index()
        return out^

    def get_corner_indices(self) -> CornerData[Int]:
        """Returns a dense numbering of the corners: their indices.

        Returns:
            Each corner's number.
        """
        var out = CornerData[Int](self, INVALID_IND)
        for c in self.corners():
            out[c] = c.index()
        return out^

    def get_edge_indices(self) -> EdgeData[Int]:
        """Returns a dense numbering of the edges: their indices.

        Returns:
            Each edge's number.
        """
        var out = EdgeData[Int](self, INVALID_IND)
        for e in self.edges():
            out[e] = e.index()
        return out^

    def get_face_indices(self) -> FaceData[Int]:
        """Returns a dense numbering of the faces: their indices.

        Returns:
            Each face's number.
        """
        var out = FaceData[Int](self, INVALID_IND)
        for f in self.faces():
            out[f] = f.index()
        return out^

    def get_face_vertex_list(self) -> List[List[Int]]:
        """Returns the faces as lists of vertex indices, the constructor's
        input.

        Returns:
            Each face's vertices, in order from its halfedge's tail.
        """
        var out = List[List[Int]](capacity=self.n_faces())
        for f in self.faces():
            var face = List[Int]()
            for v in self.adjacent_vertices(f):
                face.append(v.index())
            out.append(face^)
        return out^

    def to_manifold_mesh(self) raises GeometryError -> ManifoldSurfaceMesh:
        """Returns the mesh as a `ManifoldSurfaceMesh`, glued as this one
        is (`ManifoldSurfaceMesh(polygons, twins)`), so two faces may share
        several edges between the same vertices.

        Vertex and face indices are kept, and each face starts at its
        halfedge, so `get_face_vertex_list()` gives the faces of both.

        Returns:
            The manifold mesh.

        Raises:
            GeometryError: If the mesh is not manifold or not oriented (repair
                it first: `separate_nonmanifold_edges()`,
                `greedily_orient_faces()`, `separate_nonmanifold_vertices()`),
                or the manifold mesh rejects it.
        """
        if not self.is_manifold():
            raise GeometryError(
                .unsupported, "must be manifold to create manifold surface mesh"
            )
        if not self.is_oriented():
            raise GeometryError(
                .unsupported, "must be oriented to create manifold surface mesh"
            )
        # each halfedge's side, face by face from the face's halfedge
        var n_h = self.n_halfedges()
        var slot = List[Int](length=n_h, fill=INVALID_IND)
        var face_start = List[Int](capacity=self.n_faces() + 1)
        var slot_vertex = List[Int](capacity=n_h)
        for f in range(self.n_faces()):
            face_start.append(len(slot_vertex))
            var first = Int(self._f_halfedge[f])
            var h = first
            while True:
                slot[h] = len(slot_vertex)
                slot_vertex.append(Int(self._he_vertex[h]))
                h = Int(self._he_next[h])
                if h == first:
                    break
        face_start.append(len(slot_vertex))
        var slot_twin = List[Int](length=len(slot_vertex), fill=INVALID_IND)
        for h in range(n_h):
            var t = Int(self._he_sibling[h])
            if t != h:
                slot_twin[slot[h]] = slot[t]
        return ManifoldSurfaceMesh(
            _face_start=face_start^,
            _slot_vertex=slot_vertex^,
            _slot_twin=slot_twin^,
        )

    def print_statistics(self):
        """Prints the element counts, as geometry-central does."""
        print("Halfedge mesh with: ")
        print("    # verts =  ", self.n_vertices(), sep="")
        print("    # edges =  ", self.n_edges(), sep="")
        print("    # faces =  ", self.n_faces(), sep="")
        print(
            "    # halfedges =  ",
            self.n_halfedges(),
            "  (",
            self.n_interior_halfedges(),
            " interior, ",
            self.n_exterior_halfedges(),
            " exterior)",
            sep="",
        )
        print(
            "      and ",
            self.n_boundary_loops(),
            " boundary components. ",
            sep="",
        )

    # --- Mutation ---

    def invert_orientation(mut self, f: Face):
        """Reverses the orientation of a face: each halfedge then points
        the other way (and toggles its orientation flag).

        Args:
            f: A face.
        """
        var first = Int(self._f_halfedge[self._check(f)])
        var cur = first
        while True:
            self._remove_from_vertex_lists(cur)
            cur = Int(self._he_next[cur])
            if cur == first:
                break
        var first_vert = Int(self._he_vertex[first])
        var prev = INVALID_IND
        while True:
            var nxt = Int(self._he_next[cur])
            var next_vert = first_vert if nxt == first else Int(
                self._he_vertex[nxt]
            )
            self._he_vertex[cur] = _Index(next_vert)
            self._v_halfedge[next_vert] = _Index(cur)
            self._he_orient[cur] = not self._he_orient[cur]
            if prev != INVALID_IND:
                self._he_next[cur] = _Index(prev)
            prev = cur
            cur = nxt
            if cur == first:
                break
        self._he_next[first] = _Index(prev)
        cur = first
        while True:
            self._add_to_vertex_lists(cur)
            cur = Int(self._he_next[cur])
            if cur == first:
                break
        self._modification_tick += 1

    def duplicate_face(mut self, f: Face) raises GeometryError -> Face:
        """Adds a copy of a face, on the same vertices and edges, oriented
        as it is (each new halfedge follows its original around the edge).

        Args:
            f: A face.

        Returns:
            The new face.

        Raises:
            GeometryError: If the mesh would have too many halfedges for
                `MESH_INDEX`.
        """
        var old = List[Int]()
        for h in self.adjacent_halfedges(f):
            old.append(h.index())
        if self.n_halfedges() + len(old) > _MAX_INDEX:
            raise GeometryError(.value, "SurfaceMesh: too large for MESH_INDEX")
        var new_face = self.n_faces()
        var first_new = self.n_halfedges()
        self._f_halfedge.append(_Index(first_new))
        for k in range(len(old)):
            var o = old[k]
            var n = self.n_halfedges()
            self._he_next.append(
                _Index(first_new if k == len(old) - 1 else n + 1)
            )
            self._he_vertex.append(self._he_vertex[o])
            self._he_face.append(_Index(new_face))
            self._he_edge.append(self._he_edge[o])
            self._he_orient.append(self._he_orient[o])
            self._he_sibling.append(self._he_sibling[o])
            self._he_sibling[o] = _Index(n)
            self._he_in_next.append(_Index(INVALID_IND))
            self._he_in_prev.append(_Index(INVALID_IND))
            self._he_out_next.append(_Index(INVALID_IND))
            self._he_out_prev.append(_Index(INVALID_IND))
        for k in range(len(old)):
            self._add_to_vertex_lists(first_new + k)
        self._modification_tick += 1
        return self._face_at(new_face)

    def flip(mut self, e: Edge, prevent_self_edges: Bool = True) -> Bool:
        """Flips a manifold edge between two triangles: it then joins the
        two vertices opposite it. If the triangles disagree on their
        orientation, the first is inverted for the flip and the new face
        holding its halfedge inverted back, as geometry-central does.

        Args:
            e: An edge.
            prevent_self_edges: Whether to refuse a flip that would join
                two vertices already joined.

        Returns:
            True if the edge was flipped; False (and the mesh unchanged) if
            it is on the boundary or not manifold, a face beside it is not
            a triangle, an end has degree 1, or the flip was refused.
        """
        if self.is_boundary(e):
            return False
        var ha1 = self.halfedge(e)
        var ha2 = self.next(ha1)
        var ha3 = self.next(ha2)
        if self.next(ha3) != ha1:
            return False
        var hb1 = self.sibling(ha1)
        var hb2 = self.next(hb1)
        var hb3 = self.next(hb2)
        if self.next(hb3) != hb1:
            return False
        if self.sibling(hb1) != ha1:
            return False
        if ha2 == hb1 or hb2 == ha1:
            return False
        if self.orientation(ha1) == self.orientation(hb1):
            self.invert_orientation(self.face(ha1))
            var flipped = self.flip(e, prevent_self_edges)
            self.invert_orientation(self.face(ha1))
            return flipped

        var va = self.vertex(ha1)
        var vb = self.vertex(hb1)
        var vc = self.vertex(ha3)
        var vd = self.vertex(hb3)
        if prevent_self_edges:
            for v in self.adjacent_vertices(vc):
                if v == vd:
                    return False
        var fa = self.face(ha1)
        var fb = self.face(hb1)
        var a1 = ha1.index()
        var a2 = ha2.index()
        var a3 = ha3.index()
        var b1 = hb1.index()
        var b2 = hb2.index()
        var b3 = hb3.index()
        self._remove_from_vertex_lists(a1)
        self._remove_from_vertex_lists(b1)
        if self.halfedge(va) == ha1:
            self._v_halfedge[va.index()] = _Index(b2)
        if self.halfedge(vb) == hb1:
            self._v_halfedge[vb.index()] = _Index(a2)
        self._f_halfedge[fa.index()] = _Index(a1)
        self._f_halfedge[fb.index()] = _Index(b1)
        self._he_next[a1] = _Index(b3)
        self._he_next[b3] = _Index(a2)
        self._he_next[a2] = _Index(a1)
        self._he_next[b1] = _Index(a3)
        self._he_next[a3] = _Index(b2)
        self._he_next[b2] = _Index(b1)
        self._he_vertex[a1] = _Index(vc.index())
        self._he_vertex[b1] = _Index(vd.index())
        self._he_face[a3] = _Index(fb.index())
        self._he_face[b3] = _Index(fa.index())
        self._add_to_vertex_lists(a1)
        self._add_to_vertex_lists(b1)
        self._modification_tick += 1
        return True

    def separate_to_new_edge(
        mut self, a: Halfedge, b: Halfedge
    ) raises GeometryError -> Edge:
        """Splits two halfedges of an edge off into a new edge of their own,
        if the edge has more than two.

        Args:
            a: A halfedge.
            b: Another halfedge of the same edge.

        Returns:
            The new edge (its halfedge is `a`), or the edge itself if it
            has two halfedges or fewer.

        Raises:
            GeometryError: If `a` and `b` are on different edges or are the same
                halfedge.
        """
        var e = self.edge(a)
        if e != self.edge(b):
            raise GeometryError(
                .value, "halfedges must be incident on same edge"
            )
        if a == b:
            raise GeometryError(.value, "halfedges must be distinct")
        if self.degree(e) <= 2:
            return e
        var keep = self.halfedge(e)
        for h in self.adjacent_halfedges(e):
            if h != a and h != b:
                keep = h
                break
        var new_e = self.n_edges()
        self._e_halfedge.append(_Index(a.index()))
        self._e_halfedge[e.index()] = _Index(keep.index())
        self._remove_from_sibling_list(a.index())
        self._remove_from_sibling_list(b.index())
        self._he_edge[a.index()] = _Index(new_e)
        self._he_edge[b.index()] = _Index(new_e)
        self._he_sibling[a.index()] = _Index(b.index())
        self._he_sibling[b.index()] = _Index(a.index())
        self._modification_tick += 1
        return Edge(index=new_e, tag=self._tag)

    def separate_nonmanifold_edges(mut self) raises GeometryError:
        """Splits every edge with more than two faces into edges of two
        faces (and one of one, for an odd count).

        Pairs an edge's halfedge with the first sibling pointing the other
        way, so faces that agree on their orientation stay glued, and with
        its sibling if none does; repeats until the edge is manifold.
        geometry-central always takes the sibling (see the module doc
        string). Which faces stay glued depends on the order of the faces;
        with positions, `separate_nonmanifold_edges(positions)` pairs them
        by angle instead.

        Raises:
            GeometryError: If the mesh would have too many edges for
                `MESH_INDEX`.
        """
        var n = self.n_edges()
        for i in range(n):
            var e = Edge(index=i, tag=self._tag)
            while not self.is_manifold(e):
                var a = self.halfedge(e)
                var b = self.sibling(a)
                var s = b
                while s != a:
                    if self.orientation(s) != self.orientation(a):
                        b = s
                        break
                    s = self.sibling(s)
                _ = self.separate_to_new_edge(a, b)
        self._modification_tick += 1

    def separate_nonmanifold_edges(
        mut self, positions: VertexData[Vector3]
    ) raises GeometryError:
        """Splits every edge with more than two faces into edges of two
        faces (and of one), pairing the faces in their order around the
        edge (not in geometry-central).

        Orient the faces first (`orient_faces_by_majority()`): the pairing
        keeps their orientations. Around an edge `a -- b`, a face whose
        halfedge points from `a` to `b` faces counterclockwise (looking
        from `b` down the edge), so two neighboring faces agree on their
        orientation exactly when they face toward each other or away from
        each other. The faces are paired like parentheses, each facing
        clockwise with the first unpaired one counterclockwise from it
        facing counterclockwise, so that two faces facing away from each
        other (the inside of a closed surface between them) stay glued and
        no two pairs cross: two closed surfaces touching along an edge come
        apart, two cavities touching along one are joined. Faces left over
        (more pointing one way than the other) become boundary edges of
        their own. The pairing depends on the positions and orientations
        alone, not the order of the faces.

        A face's direction from the edge is to its first vertex after the
        edge that is off the edge's line; an edge of length zero (or not
        finite) is split as `separate_nonmanifold_edges()` splits it.

        Args:
            positions: The position of each vertex.

        Raises:
            GeometryError: If the mesh would have too many edges for
                `MESH_INDEX`.
        """
        var n = self.n_edges()
        for i in range(n):
            var e = Edge(index=i, tag=self._tag)
            if self.is_manifold(e):
                continue
            self._pair_faces_by_angle(e, positions)
        self._modification_tick += 1

    def _page_after(self, h: Int, g: Int) -> Bool:
        """Returns whether halfedge `h` comes after `g` among an edge's
        halfedges at one angle: by face, then halfedge index."""
        var fh = Int(self._he_face[h])
        var fg = Int(self._he_face[g])
        return fh > fg or (fh == fg and h > g)

    def _pair_faces_by_angle(
        mut self, e: Edge, positions: VertexData[Vector3]
    ) raises GeometryError:
        """Splits non-manifold edge `e` as
        `separate_nonmanifold_edges(positions)` describes."""
        var h0 = self.halfedge(e)
        # from the end with the lexicographically smaller position, so the
        # circle's sense does not depend on the numbering
        var a = self.vertex(h0)
        var b = self.tip_vertex(h0)
        var pa = positions[a]
        var pb = positions[b]
        if pb.x < pa.x or (
            pb.x == pa.x and (pb.y < pa.y or (pb.y == pa.y and pb.z < pa.z))
        ):
            a = b
            pa = pb
            pb = positions[self.vertex(h0)]
        var d = pb - pa
        var length = d.norm()
        if not (length > 0.0 and length < Float64.max):
            while not self.is_manifold(e):
                var g = self.halfedge(e)
                var t = self.sibling(g)
                var s = t
                while s != g:
                    if self.orientation(s) != self.orientation(g):
                        t = s
                        break
                    s = self.sibling(s)
                _ = self.separate_to_new_edge(g, t)
            return
        d = d / length
        # a frame across the edge, e1 x e2 = d
        var ax = abs(d.x)
        var ay = abs(d.y)
        var az = abs(d.z)
        var axis = Vector3(0.0, 0.0, 1.0)
        if ax <= ay and ax <= az:
            axis = Vector3(1.0, 0.0, 0.0)
        elif ay <= az:
            axis = Vector3(0.0, 1.0, 0.0)
        var e1 = (axis - d * axis.dot(d)).unit()
        var e2 = d.cross(e1)

        # == The faces by angle around the edge (ties by face index, which
        # inverting a face keeps, then halfedge index)
        var pages = List[Int]()
        var angle = List[Float64]()
        var h = h0
        while True:
            var theta = 0.0
            var g = self.next(h)
            while g != h:
                var u = positions[self.tip_vertex(g)] - pa
                var x = u.dot(e1)
                var y = u.dot(e2)
                if x != 0.0 or y != 0.0:
                    theta = atan2(y, x)
                    break
                g = self.next(g)
            var j = len(pages)
            pages.append(h.index())
            angle.append(theta)
            while j > 0 and (
                angle[j - 1] > theta
                or (
                    angle[j - 1] == theta
                    and self._page_after(pages[j - 1], h.index())
                )
            ):
                pages[j] = pages[j - 1]
                angle[j] = angle[j - 1]
                j -= 1
            pages[j] = h.index()
            angle[j] = theta
            h = self.sibling(h)
            if h == h0:
                break

        # == Pair like parentheses around the circle: a face facing
        # clockwise (pointing b to a) opens, one facing counterclockwise
        # closes; the second pass closes across the start
        var k = len(pages)
        var partner = List[Int](length=k, fill=-1)
        var stack = List[Int]()
        for sweep in range(2):
            for i in range(k):
                if partner[i] >= 0:
                    continue
                var opens = Int(self._he_vertex[pages[i]]) != a.index()
                if opens:
                    if sweep == 0:
                        stack.append(i)
                elif len(stack) > 0:
                    var o = stack.pop()
                    partner[o] = i
                    partner[i] = o

        # == Each pair or single face but the one with h0 to a new edge
        for i in range(k):
            if partner[i] >= 0 and partner[i] < i:
                continue
            var first = pages[i]
            var second = pages[partner[i]] if partner[i] >= 0 else first
            if first == h0.index() or second == h0.index():
                continue
            if self.n_edges() + 1 > _MAX_INDEX:
                raise GeometryError(
                    .value, "SurfaceMesh: too large for MESH_INDEX"
                )
            var new_e = self.n_edges()
            self._e_halfedge.append(_Index(first))
            self._remove_from_sibling_list(first)
            self._he_edge[first] = _Index(new_e)
            self._he_sibling[first] = _Index(first)
            if second != first:
                self._remove_from_sibling_list(second)
                self._he_edge[second] = _Index(new_e)
                self._he_sibling[first] = _Index(second)
                self._he_sibling[second] = _Index(first)

    def separate_unoriented_edges(mut self) raises GeometryError -> Int:
        """Cuts every edge of two faces that disagree on their orientation
        into two boundary edges (not in geometry-central).

        After `greedily_orient_faces()`, such edges are where no
        reorientation makes the faces agree (a Mobius band's seam, or two
        sheets touching along an edge, pointing the same way); cutting them
        leaves an orientable mesh. Edges of more than two faces are left
        alone (`separate_nonmanifold_edges()` first).

        Returns:
            The number of edges cut (each adds an edge, numbered after the
            others, whose halfedge is the second halfedge of the cut one).

        Raises:
            GeometryError: If the mesh would have too many edges for
                `MESH_INDEX`.
        """
        var n_cut = 0
        var n = self.n_edges()
        for i in range(n):
            var e = Edge(index=i, tag=self._tag)
            var a = self.halfedge(e)
            var b = self.sibling(a)
            if b == a or self.sibling(b) != a:
                continue
            if self.orientation(a) != self.orientation(b):
                continue
            if self.n_edges() + 1 > _MAX_INDEX:
                raise GeometryError(
                    .value, "SurfaceMesh: too large for MESH_INDEX"
                )
            self._he_edge[b.index()] = _Index(self.n_edges())
            self._e_halfedge.append(_Index(b.index()))
            self._he_sibling[a.index()] = _Index(a.index())
            self._he_sibling[b.index()] = _Index(b.index())
            n_cut += 1
        if n_cut > 0:
            self._modification_tick += 1
        return n_cut

    def separate_nonmanifold_vertices(
        mut self,
    ) raises GeometryError -> VertexData[Vertex]:
        """Splits every vertex whose faces form several fans (connected
        across its edges) into one vertex per fan.

        The fan with a vertex's first corner (by index) keeps the vertex;
        the others get new vertices, numbered in the order of their first
        corners.

        Returns:
            Each vertex's original vertex (itself, for the originals).

        Raises:
            GeometryError: If an edge is not manifold (call
                `separate_nonmanifold_edges()` first), or the mesh would
                have too many vertices for `MESH_INDEX`.
        """
        var n_h = self.n_halfedges()
        if not self.is_edge_manifold():
            raise GeometryError(
                .unsupported,
                (
                    "mesh must be edge-manifold for"
                    " separate_nonmanifold_vertices()"
                ),
            )
        var sets = self._fan_sets()
        var parent = List[Int](capacity=self.n_vertices())
        for _ in range(self.n_vertices()):
            parent.append(INVALID_IND)
        var entry = List[Int](length=n_h, fill=INVALID_IND)
        var used = List[Bool](length=self.n_vertices(), fill=False)
        for c in range(n_h):
            var comp = sets.find(c)
            var orig = Int(self._he_vertex[c])
            if entry[comp] == INVALID_IND:
                if used[orig]:
                    var nv = len(self._v_halfedge)
                    if nv + 1 > _MAX_INDEX:
                        raise GeometryError(
                            .value, "SurfaceMesh: too large for MESH_INDEX"
                        )
                    self._v_halfedge.append(_Index(INVALID_IND))
                    parent.append(orig)
                    entry[comp] = nv
                else:
                    parent[orig] = orig
                    entry[comp] = orig
                    used[orig] = True
            var target = entry[comp]
            self._he_vertex[c] = _Index(target)
            self._v_halfedge[target] = _Index(c)
        self._initialize_halfedge_neighbors()
        self._modification_tick += 1
        self._manifold_tick = self._modification_tick
        var handles = List[Vertex](capacity=len(parent))
        for p in parent:
            handles.append(self._vertex_at(p))
        return VertexData[Vertex](self, handles^, Vertex())

    def greedily_orient_faces(mut self):
        """Inverts faces so that neighbors agree on their orientation where
        they can: from the first face of each component (which keeps its
        orientation), across manifold edges, depth first.

        On a non-orientable component (a Mobius strip) some edges are left
        unoriented.
        """
        var processed = List[Bool](length=self.n_faces(), fill=False)
        var stack = List[Int]()
        for f in range(self.n_faces()):
            if processed[f]:
                continue
            stack.append(f)
            processed[f] = True
            while len(stack) > 0:
                var cur = stack.pop()
                # inverting a neighbor leaves this face's halfedges alone
                var first = Int(self._f_halfedge[cur])
                var h = first
                while True:
                    var t = Int(self._he_sibling[h])
                    # an edge of exactly two faces
                    if t != h and Int(self._he_sibling[t]) == h:
                        var fo = Int(self._he_face[t])
                        if not processed[fo]:
                            if self._he_orient[h] == self._he_orient[t]:
                                self.invert_orientation(self._face_at(fo))
                            stack.append(fo)
                            processed[fo] = True
                    h = Int(self._he_next[h])
                    if h == first:
                        break

    def orient_faces_by_majority(mut self):
        """Orients the faces as `greedily_orient_faces()` does, then inverts
        every sheet (faces connected across edges of two faces) in which
        more faces were inverted than kept (not in geometry-central).

        A sheet then keeps the orientation most of its faces had, whatever
        the order of the faces (its first face's in a tie). Edges of more
        than two faces are not crossed, so each sheet meeting at one keeps
        its own orientation (`separate_nonmanifold_edges(positions)` pairs
        them by it).
        """
        var n_f = self.n_faces()
        var before = List[Bool](capacity=n_f)
        for f in range(n_f):
            before.append(self._he_orient[Int(self._f_halfedge[f])])
        self.greedily_orient_faces()
        var processed = List[Bool](length=n_f, fill=False)
        var sheet = List[Int]()
        for f in range(n_f):
            if processed[f]:
                continue
            sheet.clear()
            sheet.append(f)
            processed[f] = True
            var inverted = 0
            var i = 0
            while i < len(sheet):
                var cur = sheet[i]
                i += 1
                var first = Int(self._f_halfedge[cur])
                if self._he_orient[first] != before[cur]:
                    inverted += 1
                var h = first
                while True:
                    var t = Int(self._he_sibling[h])
                    if t != h and Int(self._he_sibling[t]) == h:
                        var fo = Int(self._he_face[t])
                        if not processed[fo]:
                            processed[fo] = True
                            sheet.append(fo)
                    h = Int(self._he_next[h])
                    if h == first:
                        break
            if 2 * inverted > len(sheet):
                for g in sheet:
                    self.invert_orientation(self._face_at(g))

    # --- Validation ---

    def validate_connectivity(self) raises GeometryError:
        """Checks the halfedge structure for consistency (geometry-central's
        `validateConnectivity`, for a general mesh).

        Raises:
            GeometryError: Naming the first inconsistency found.
        """
        var n_h = self.n_halfedges()
        var n_v = self.n_vertices()
        var n_e = self.n_edges()
        var n_f = self.n_faces()
        if (
            len(self._he_vertex) != n_h
            or len(self._he_face) != n_h
            or len(self._he_sibling) != n_h
            or len(self._he_edge) != n_h
            or len(self._he_orient) != n_h
            or len(self._he_in_next) != n_h
            or len(self._he_in_prev) != n_h
            or len(self._he_out_next) != n_h
            or len(self._he_out_prev) != n_h
            or len(self._v_in_start) != n_v
            or len(self._v_out_start) != n_v
        ):
            raise GeometryError(.connectivity, "array sizes are inconsistent")
        for i in range(n_h):
            for x in [
                Int(self._he_sibling[i]),
                Int(self._he_next[i]),
                Int(self._he_in_next[i]),
                Int(self._he_in_prev[i]),
                Int(self._he_out_next[i]),
                Int(self._he_out_prev[i]),
            ]:
                if not 0 <= x < n_h:
                    raise GeometryError(.connectivity, "bad halfedge reference")
            if not 0 <= Int(self._he_vertex[i]) < n_v:
                raise GeometryError(
                    .connectivity, "he.vertex() - bad vertex reference"
                )
            if not 0 <= Int(self._he_edge[i]) < n_e:
                raise GeometryError(
                    .connectivity, "he.edge() - bad edge reference"
                )
            if not 0 <= Int(self._he_face[i]) < n_f:
                raise GeometryError(
                    .connectivity, "he.face() - bad face reference"
                )
        for i in range(n_v):
            for x in [
                Int(self._v_halfedge[i]),
                Int(self._v_in_start[i]),
                Int(self._v_out_start[i]),
            ]:
                if not 0 <= x < n_h:
                    raise GeometryError(
                        .connectivity, "bad vertex halfedge reference"
                    )
        for i in range(n_e):
            if not 0 <= Int(self._e_halfedge[i]) < n_h:
                raise GeometryError(
                    .connectivity, "e.halfedge() - bad halfedge reference"
                )
        for i in range(n_f):
            if not 0 <= Int(self._f_halfedge[i]) < n_h:
                raise GeometryError(
                    .connectivity, "f.halfedge() - bad halfedge reference"
                )

        # == Sibling cycles stay on their edge and close
        for h in self.halfedges():
            var cur = h
            var count = 0
            while True:
                if self.edge(cur) != self.edge(h):
                    raise GeometryError(
                        .connectivity,
                        (
                            "(he sibling) halfedge sibling doesn't have edge =="
                            " he.edge"
                        ),
                    )
                if count > n_h:
                    raise GeometryError(
                        .connectivity,
                        "(he sibling) halfedge sibling doesn't cycle back",
                    )
                cur = self.sibling(cur)
                count += 1
                if cur == h:
                    break
        for e in self.edges():
            for h in self.adjacent_halfedges(e):
                if self.edge(h) != e:
                    raise GeometryError(
                        .connectivity,
                        "edge.halfedge doesn't match halfedge.edge",
                    )

        # == Faces close
        for f in self.faces():
            if self.face(self.halfedge(f)) != f:
                raise GeometryError(
                    .connectivity, "f.halfedge().face() is not f"
                )
            var cur = self.halfedge(f)
            var count = 0
            while True:
                if self.face(cur) != f:
                    raise GeometryError(
                        .connectivity,
                        "face.halfedge doesn't match halfedge.face",
                    )
                cur = self.next(cur)
                count += 1
                if count > n_h:
                    raise GeometryError(
                        .connectivity, "next forms non-face loop"
                    )
                if cur == self.halfedge(f):
                    break
            if count < 2:
                raise GeometryError(.connectivity, "face of degree < 2")

        # == Vertex lists
        for h in self.halfedges():
            var i = h.index()
            var tail = self.vertex(h)
            var tip = self.tip_vertex(h)
            if (
                self.vertex(self._halfedge_at(Int(self._he_out_next[i])))
                != tail
            ):
                raise GeometryError(
                    .connectivity,
                    "heVertOutNextArr is not outgoing from same vert",
                )
            if (
                self.vertex(self._halfedge_at(Int(self._he_out_prev[i])))
                != tail
            ):
                raise GeometryError(
                    .connectivity,
                    "heVertOutPrevArr is not outgoing from same vert",
                )
            if (
                self.tip_vertex(self._halfedge_at(Int(self._he_in_next[i])))
                != tip
            ):
                raise GeometryError(
                    .connectivity,
                    "heVertInNextArr is not incoming from same vert",
                )
            if (
                self.tip_vertex(self._halfedge_at(Int(self._he_in_prev[i])))
                != tip
            ):
                raise GeometryError(
                    .connectivity,
                    "heVertInPrevArr is not incoming from same vert",
                )
            if Int(self._he_out_prev[Int(self._he_out_next[i])]) != i:
                raise GeometryError(
                    .connectivity, "heVertOutPrevArr is not the inverse of Next"
                )
            if Int(self._he_in_prev[Int(self._he_in_next[i])]) != i:
                raise GeometryError(
                    .connectivity, "heVertInPrevArr is not the inverse of Next"
                )
        for v in self.vertices():
            var i = v.index()
            if (
                self.tip_vertex(self._halfedge_at(Int(self._v_in_start[i])))
                != v
            ):
                raise GeometryError(
                    .connectivity,
                    "vHeInStartArr[v] is not incoming from this vertex",
                )
            if self.vertex(self._halfedge_at(Int(self._v_out_start[i]))) != v:
                raise GeometryError(
                    .connectivity,
                    "vHeOutStartArr[v] is not outgoing from this vertex",
                )
            if self.vertex(self.halfedge(v)) != v:
                raise GeometryError(
                    .connectivity,
                    "vertex.halfedge doesn't match halfedge.vertex",
                )

        # == Orientation flags agree with the ends
        for h in self.halfedges():
            var c = self.halfedge(self.edge(h))
            if self.orientation(h) == self.orientation(c):
                if self.tip_vertex(h) != self.tip_vertex(c) or self.tail_vertex(
                    h
                ) != self.tail_vertex(c):
                    raise GeometryError(
                        .connectivity,
                        "orientation is inconsistent with endpoints",
                    )
            else:
                if self.tip_vertex(h) != self.tail_vertex(
                    c
                ) or self.tail_vertex(h) != self.tip_vertex(c):
                    raise GeometryError(
                        .connectivity,
                        "orientation is inconsistent with endpoints",
                    )

        # == Each vertex list holds all of its vertex's halfedges
        var n_out = List[Int](length=n_v, fill=0)
        var n_in = List[Int](length=n_v, fill=0)
        for h in self.halfedges():
            n_out[self.vertex(h).index()] += 1
            n_in[self.tip_vertex(h).index()] += 1
        for v in self.vertices():
            var k = 0
            for _ in self.outgoing_halfedges(v):
                k += 1
                if k > n_h:
                    raise GeometryError(
                        .connectivity, "vertex outgoing halfedges has bad cycle"
                    )
            if k != n_out[v.index()]:
                raise GeometryError(
                    .connectivity,
                    (
                        "not enough halfedges in vertex outgoing loop, must be"
                        " disconnected component in heVertOutNextArr/Prev"
                    ),
                )
            k = 0
            for _ in self.incoming_halfedges(v):
                k += 1
                if k > n_h:
                    raise GeometryError(
                        .connectivity, "vertex incoming halfedges has bad cycle"
                    )
            if k != n_in[v.index()]:
                raise GeometryError(
                    .connectivity,
                    (
                        "not enough halfedges in vertex incoming loop, must be"
                        " disconnected component in heVertInNextArr/Prev"
                    ),
                )

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    @inline(.always)
    def _index_size[kind: Int](self) -> Int:
        """Returns one past the largest valid index of a kind of handle."""
        comptime match kind:
            case ElementKind.VERTEX:
                return len(self._v_halfedge)
            case ElementKind.HALFEDGE | ElementKind.CORNER:
                return len(self._he_next)
            case ElementKind.EDGE:
                return len(self._e_halfedge)
            case ElementKind.FACE:
                return len(self._f_halfedge)
            case _:
                return 0

    @inline(.always)
    def _check[kind: Int](self, e: ElementHandle[kind]) -> Int:
        """Returns the handle's index, asserting (in debug builds) that it
        belongs to this mesh."""
        comptime if MESH_CHECKS:
            debug_assert[assert_mode="safe"](
                e.tag() == 0 or e.tag() == self._tag,
                "expected a handle with this mesh's tag or none, found one",
                " from another mesh",
            )
            debug_assert[assert_mode="safe"](
                0 <= e.index() < self._index_size[kind](),
                "expected an element index below the index size, found one",
                " out of range",
            )
        return e.index()

    @inline(.always)
    def _halfedge_at(self, i: Int) -> Halfedge:
        """Returns the halfedge with index `i`, tagged with this mesh."""
        return Halfedge(index=i, tag=self._tag)

    @inline(.always)
    def _vertex_at(self, i: Int) -> Vertex:
        """Returns the vertex with index `i`, tagged with this mesh."""
        return Vertex(index=i, tag=self._tag)

    @inline(.always)
    def _face_at(self, i: Int) -> Face:
        """Returns the face with index `i`, tagged with this mesh."""
        return Face(index=i, tag=self._tag)

    def _initialize_halfedge_neighbors(mut self):
        """Rebuilds every vertex's incoming and outgoing lists, each in
        halfedge index order."""
        var n_h = self.n_halfedges()
        var n_v = self.n_vertices()
        self._he_in_next = List[_Index](length=n_h, fill=-1)
        self._he_in_prev = List[_Index](length=n_h, fill=-1)
        self._he_out_next = List[_Index](length=n_h, fill=-1)
        self._he_out_prev = List[_Index](length=n_h, fill=-1)
        self._v_in_start = List[_Index](length=n_v, fill=-1)
        self._v_out_start = List[_Index](length=n_v, fill=-1)
        var keys = List[Int](capacity=n_h)
        for h in range(n_h):
            keys.append(Int(self._he_vertex[Int(self._he_next[h])]))
        _link_cycles(
            keys, n_v, self._he_in_next, self._he_in_prev, self._v_in_start
        )
        for h in range(n_h):
            keys[h] = Int(self._he_vertex[h])
        _link_cycles(
            keys, n_v, self._he_out_next, self._he_out_prev, self._v_out_start
        )

    def _fan_sets(self) -> DisjointSets:
        """Returns the corners (by halfedge) merged across each edge of two
        faces into their vertices' fans (the mesh must be edge-manifold)."""
        var sets = DisjointSets(self.n_halfedges())
        for i in range(self.n_edges()):
            var a = Int(self._e_halfedge[i])
            var b = Int(self._he_sibling[a])
            if b == a:
                continue
            var an = Int(self._he_next[a])
            var bn = Int(self._he_next[b])
            if self._he_orient[a] == self._he_orient[b]:
                sets.merge(a, b)
                sets.merge(an, bn)
            else:
                sets.merge(an, b)
                sets.merge(a, bn)
        return sets^

    def _remove_from_vertex_lists(mut self, i: Int):
        """Takes halfedge `i` out of its tip's incoming list and its tail's
        outgoing list (before its next or vertex changes)."""
        var n = Int(self._he_in_next[i])
        var p = Int(self._he_in_prev[i])
        self._he_in_next[p] = _Index(n)
        self._he_in_prev[n] = _Index(p)
        self._he_in_next[i] = _Index(INVALID_IND)
        self._he_in_prev[i] = _Index(INVALID_IND)
        var tip = Int(self._he_vertex[Int(self._he_next[i])])
        self._v_in_start[tip] = _Index(INVALID_IND if p == i else p)
        n = Int(self._he_out_next[i])
        p = Int(self._he_out_prev[i])
        self._he_out_next[p] = _Index(n)
        self._he_out_prev[n] = _Index(p)
        self._he_out_next[i] = _Index(INVALID_IND)
        self._he_out_prev[i] = _Index(INVALID_IND)
        var tail = Int(self._he_vertex[i])
        self._v_out_start[tail] = _Index(INVALID_IND if p == i else p)

    def _add_to_vertex_lists(mut self, i: Int):
        """Puts halfedge `i` into its tip's incoming list and its tail's
        outgoing list, before each list's start."""
        var v = Int(self._he_vertex[Int(self._he_next[i])])
        var n = Int(self._v_in_start[v])
        if n == INVALID_IND:
            self._he_in_prev[i] = _Index(i)
            self._he_in_next[i] = _Index(i)
            self._v_in_start[v] = _Index(i)
        else:
            var p = Int(self._he_in_prev[n])
            self._he_in_next[p] = _Index(i)
            self._he_in_prev[i] = _Index(p)
            self._he_in_next[i] = _Index(n)
            self._he_in_prev[n] = _Index(i)
        v = Int(self._he_vertex[i])
        n = Int(self._v_out_start[v])
        if n == INVALID_IND:
            self._he_out_prev[i] = _Index(i)
            self._he_out_next[i] = _Index(i)
            self._v_out_start[v] = _Index(i)
        else:
            var p = Int(self._he_out_prev[n])
            self._he_out_next[p] = _Index(i)
            self._he_out_prev[i] = _Index(p)
            self._he_out_next[i] = _Index(n)
            self._he_out_prev[n] = _Index(i)

    def _remove_from_sibling_list(mut self, i: Int):
        """Takes halfedge `i` out of its edge's sibling cycle (leaving its
        own sibling as it was)."""
        var nxt = Int(self._he_sibling[i])
        var prev = nxt
        while Int(self._he_sibling[prev]) != i:
            prev = Int(self._he_sibling[prev])
        self._he_sibling[prev] = _Index(nxt)
