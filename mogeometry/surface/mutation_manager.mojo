# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# mutation_manager.h and .ipp and src/surface/mutation_manager.cpp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Mutates a triangle mesh subject to constraints, calling a policy before
and after each mutation.

`MutationManager` performs the low-level mutations of a triangle mesh
(flip, split and collapse an edge, split a face, move a vertex) on a
`VertexPositionGeometry`, placing new vertices, or on a bare
`ManifoldSurfaceMesh` (connectivity only). It refuses the mutations that
its constraints forbid (an edge that may not be split, a vertex that may
not move, ...), and it calls a policy before and after each mutation, so
that data the caller keeps on the mesh can follow it. geometry-central's
Loop subdivision (`loop_subdivide`), remeshing (`remesh` and its parts),
and simplification (`quadric_error_simplify`) take one, so that their
callers can constrain them and track their changes.

A policy is a struct conforming to `MutationPolicy`, whose methods do
nothing unless overridden; it keeps whatever state it needs, including
what a `before_*` method hands to the matching `after_*` one, and is
read back as `mm.policy`. `MutationPolicyPair` combines two.

The constraints are optional containers (`set_splittable_edges(data,
default)` ...); unset, everything is allowed. Elements a mutation adds
get the container's default, except that splitting an edge gives both
halves the edge's own constraints (geometry-central's constraint
callbacks): whether it could be split, flipped, and collapsed, the last
including its vertices' (an edge with an end that may not move gives
halves that may not be collapsed).

*Differences from geometry-central:*

- Policies are a type parameter (`MutationManager[PolicyType]`), fixed
  when the manager is made, not objects registered and removed at run
  time (`register_policy`, `remove_policy`, `MutationPolicyHandle`), and
  the `register_*_handlers` lambdas become a policy's methods. The calls
  are static, so a manager with no policy costs nothing. A policy's
  methods receive the mesh (handles are bare indices; geometry-central's
  callbacks reach the mesh through them).
- The manager holds neither the mesh nor the geometry: each mutation
  takes the one it changes (`mm.split_edge(geom, e, t)`), as
  geometry-central's algorithms take the mesh, the geometry, and the
  manager. Mutations that need positions take a geometry; on a bare mesh
  they do not exist (geometry-central asserts at run time).
- `collapse_edge(geom, e, position)` passes the policy the parameter of
  the point of `e` nearest `position`; geometry-central's declares a
  second `t_collapse` inside its `if`, so its callbacks always get -1.
- `split_face(geom, f, bary)` raises if `bary` does not have one weight
  per vertex of `f`. There is no `split_face(geom, f, position)`
  (geometry-central's throws "not implemented yet").
- As in geometry-central, `flip_edge` flips three times (a test flip,
  a second to undo it, the flip itself), calling the policy before the
  third. Two flips do not restore the mesh: the edge joins its first
  vertices again but with its halfedges reversed (and its faces
  swapped), so a single flip would leave the mesh labeled differently
  from geometry-central's, and the algorithms that use the manager
  would diverge from it.
- As in geometry-central, `before_edge_collapse` is called before the
  mesh decides whether the collapse is possible; when it is not, no
  `after_edge_collapse` follows.

Examples:

```mojo
var mm = MutationManager()
var he = mm.split_edge(geom, e, 0.5)  # new vertex at the midpoint
var v = mm.collapse_edge(geom, e2, Vector3(0, 0, 1))
var flipped = mm.flip_edge(geom, e3)
```

A policy that counts splits:

```mojo
struct CountSplits(MutationPolicy):
    var n: Int

    def __init__(out self):
        self.n = 0

    def after_edge_split(
        mut self,
        mesh: ManifoldSurfaceMesh,
        he1: Halfedge,
        he2: Halfedge,
        t: Float64,
    ) raises:
        self.n += 1

var mm = MutationManager(CountSplits())
```
"""

from std.collections import Optional

from mogeometry.errors import GeometryError
from mogeometry.surface.halfedge_element_types import (
    Edge,
    EdgeData,
    Face,
    FaceData,
    Halfedge,
    Vertex,
    VertexData,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.vertex_position_geometry import VertexPositionGeometry
from mogeometry.utilities.elementary_geometry import (
    point_line_segment_nearest_location,
)
from mogeometry.utilities.vector3 import Vector3


# ===----------------------------------------------------------------------=== #
# Policies
# ===----------------------------------------------------------------------=== #


trait MutationPolicy(Deinitable, Movable):
    """Defines the methods `MutationManager` calls before and after each
    mutation.

    The trait combines geometry-central's `VertexRepositionPolicy`,
    `EdgeFlipPolicy`, `EdgeSplitPolicy`, `EdgeCollapsePolicy`, and
    `FaceSplitPolicy` in one. Each method does nothing unless a policy
    overrides it.

    A policy's methods may raise anything: the manager's then raise a
    `GeometryError` of kind `external` with the same message. Declare them
    `raises`, as here, or not raising; Mojo takes a method with another error
    type, `raises GeometryError` included, for an overload, and it is never
    called.
    """

    def before_vertex_reposition(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, offset: Vector3
    ) raises:
        """Runs before `v` moves by `offset`.

        Args:
            mesh: The mesh.
            v: The vertex.
            offset: How far it moves.

        Raises:
            Error: If the policy does; the vertex then does not move.
        """
        pass

    def before_edge_flip(mut self, mesh: ManifoldSurfaceMesh, e: Edge) raises:
        """Runs before `e` is flipped (once the manager knows it can be).

        Args:
            mesh: The mesh.
            e: The edge.

        Raises:
            Error: If the policy does.
        """
        pass

    def after_edge_flip(mut self, mesh: ManifoldSurfaceMesh, e: Edge) raises:
        """Runs after `e` was flipped.

        Args:
            mesh: The mesh.
            e: The edge (the same handle, now joining the other two
                vertices).

        Raises:
            Error: If the policy does.
        """
        pass

    def before_edge_split(
        mut self, mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises:
        """Runs before `e` is split at parameter `t`.

        Args:
            mesh: The mesh.
            e: The edge.
            t: Where along `e` (0 at its halfedge's tail).

        Raises:
            Error: If the policy does.
        """
        pass

    def after_edge_split(
        mut self,
        mesh: ManifoldSurfaceMesh,
        he1: Halfedge,
        he2: Halfedge,
        t: Float64,
    ) raises:
        """Runs after an edge was split.

        Args:
            mesh: The mesh.
            he1: The half along the edge's halfedge, pointing away from
                the new vertex (its tail).
            he2: The other half, also pointing away from the new vertex.
            t: Where the edge was split.

        Raises:
            Error: If the policy does.
        """
        pass

    def before_edge_collapse(
        mut self, mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises:
        """Runs before `e` is collapsed to its point at parameter `t`
        (called even if the mesh then refuses the collapse).

        Args:
            mesh: The mesh.
            e: The edge.
            t: Where along `e` the new vertex goes.

        Raises:
            Error: If the policy does.
        """
        pass

    def after_edge_collapse(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, t: Float64
    ) raises:
        """Runs after an edge was collapsed to `v`.

        Args:
            mesh: The mesh.
            v: The surviving vertex.
            t: Where along the edge it went.

        Raises:
            Error: If the policy does.
        """
        pass

    def before_face_split(
        mut self, mesh: ManifoldSurfaceMesh, f: Face, bary: List[Float64]
    ) raises:
        """Runs before a vertex is inserted in `f`.

        Args:
            mesh: The mesh.
            f: The face.
            bary: The new vertex's weights, one per vertex of `f`.

        Raises:
            Error: If the policy does.
        """
        pass

    def after_face_split(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, bary: List[Float64]
    ) raises:
        """Runs after vertex `v` was inserted in a face.

        Args:
            mesh: The mesh.
            v: The new vertex.
            bary: Its weights in the face it split.

        Raises:
            Error: If the policy does.
        """
        pass


struct NoMutationPolicy(MutationPolicy):
    """Represents the policy that does nothing."""

    def __init__(out self):
        """Creates the policy."""
        pass


struct MutationPolicyPair[
    FirstPolicyType: MutationPolicy, SecondPolicyType: MutationPolicy
](MutationPolicy):
    """Combines two policies, called in order (`first`, then `second`).

    Parameters:
        FirstPolicyType: The first policy's type.
        SecondPolicyType: The second policy's type.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var first: Self.FirstPolicyType
    """The policy called first."""
    var second: Self.SecondPolicyType
    """The policy called second."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self,
        var first: Self.FirstPolicyType,
        var second: Self.SecondPolicyType,
    ):
        """Combines two policies.

        Args:
            first: The policy called first.
            second: The policy called second.
        """
        self.first = first^
        self.second = second^

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def before_vertex_reposition(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, offset: Vector3
    ) raises:
        """Calls both policies.

        Args:
            mesh: The mesh.
            v: The vertex.
            offset: How far it moves.

        Raises:
            Error: If either does.
        """
        self.first.before_vertex_reposition(mesh, v, offset)
        self.second.before_vertex_reposition(mesh, v, offset)

    def before_edge_flip(mut self, mesh: ManifoldSurfaceMesh, e: Edge) raises:
        """Calls both policies.

        Args:
            mesh: The mesh.
            e: The edge.

        Raises:
            Error: If either does.
        """
        self.first.before_edge_flip(mesh, e)
        self.second.before_edge_flip(mesh, e)

    def after_edge_flip(mut self, mesh: ManifoldSurfaceMesh, e: Edge) raises:
        """Calls both policies.

        Args:
            mesh: The mesh.
            e: The edge.

        Raises:
            Error: If either does.
        """
        self.first.after_edge_flip(mesh, e)
        self.second.after_edge_flip(mesh, e)

    def before_edge_split(
        mut self, mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises:
        """Calls both policies.

        Args:
            mesh: The mesh.
            e: The edge.
            t: Where along it.

        Raises:
            Error: If either does.
        """
        self.first.before_edge_split(mesh, e, t)
        self.second.before_edge_split(mesh, e, t)

    def after_edge_split(
        mut self,
        mesh: ManifoldSurfaceMesh,
        he1: Halfedge,
        he2: Halfedge,
        t: Float64,
    ) raises:
        """Calls both policies.

        Args:
            mesh: The mesh.
            he1: The half along the edge's halfedge.
            he2: The other half.
            t: Where the edge was split.

        Raises:
            Error: If either does.
        """
        self.first.after_edge_split(mesh, he1, he2, t)
        self.second.after_edge_split(mesh, he1, he2, t)

    def before_edge_collapse(
        mut self, mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises:
        """Calls both policies.

        Args:
            mesh: The mesh.
            e: The edge.
            t: Where along it.

        Raises:
            Error: If either does.
        """
        self.first.before_edge_collapse(mesh, e, t)
        self.second.before_edge_collapse(mesh, e, t)

    def after_edge_collapse(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, t: Float64
    ) raises:
        """Calls both policies.

        Args:
            mesh: The mesh.
            v: The surviving vertex.
            t: Where along the edge it went.

        Raises:
            Error: If either does.
        """
        self.first.after_edge_collapse(mesh, v, t)
        self.second.after_edge_collapse(mesh, v, t)

    def before_face_split(
        mut self, mesh: ManifoldSurfaceMesh, f: Face, bary: List[Float64]
    ) raises:
        """Calls both policies.

        Args:
            mesh: The mesh.
            f: The face.
            bary: The new vertex's weights.

        Raises:
            Error: If either does.
        """
        self.first.before_face_split(mesh, f, bary)
        self.second.before_face_split(mesh, f, bary)

    def after_face_split(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, bary: List[Float64]
    ) raises:
        """Calls both policies.

        Args:
            mesh: The mesh.
            v: The new vertex.
            bary: Its weights.

        Raises:
            Error: If either does.
        """
        self.first.after_face_split(mesh, v, bary)
        self.second.after_face_split(mesh, v, bary)


# ===----------------------------------------------------------------------=== #
# The manager
# ===----------------------------------------------------------------------=== #


struct MutationManager[PolicyType: MutationPolicy = NoMutationPolicy](Movable):
    """Mutates a triangle mesh (and its positions), subject to constraints,
    with a policy called around each mutation.

    Parameters:
        PolicyType: The policy's type.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var policy: Self.PolicyType
    """The policy."""
    var repositionable_vertices: Optional[VertexData[Bool]]
    """Which vertices may move (and so be collapsed away); `None`: all."""
    var splittable_edges: Optional[EdgeData[Bool]]
    """Which edges may be split; `None`: all."""
    var collapsible_edges: Optional[EdgeData[Bool]]
    """Which edges may be collapsed; `None`: all."""
    var flippable_edges: Optional[EdgeData[Bool]]
    """Which edges may be flipped; `None`: all."""
    var splittable_faces: Optional[FaceData[Bool]]
    """Which faces may be split; `None`: all."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self: MutationManager[NoMutationPolicy]):
        """Creates a manager with no policy and no constraints."""
        self = MutationManager[NoMutationPolicy](NoMutationPolicy())

    def __init__(out self, var policy: Self.PolicyType):
        """Creates a manager with a policy and no constraints.

        Args:
            policy: The policy.
        """
        self.policy = policy^
        self.repositionable_vertices = None
        self.splittable_edges = None
        self.collapsible_edges = None
        self.flippable_edges = None
        self.splittable_faces = None

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    # Constraints

    def set_repositionable_vertices(
        mut self, var data: VertexData[Bool], default: Bool = True
    ):
        """Constrains which vertices may move; new vertices get
        `default`. A vertex that may not move also keeps its edges from
        being collapsed.

        Args:
            data: True where a vertex may move.
            default: The value of vertices added later.
        """
        data.set_default(default)
        self.repositionable_vertices = data^

    def clear_repositionable_vertices(mut self):
        """Lets every vertex move."""
        self.repositionable_vertices = None

    def may_reposition_vertex(self, v: Vertex) -> Bool:
        """Returns whether `v` may move.

        Args:
            v: A vertex.

        Returns:
            True unless the constraint forbids it.
        """
        guard case .some(ref d) = self.repositionable_vertices else:
            return True
        if v.index() >= len(d.raw()):
            return d.default()
        return d[v]

    def set_splittable_edges(
        mut self, var data: EdgeData[Bool], default: Bool = True
    ):
        """Constrains which edges may be split; new edges get `default`
        (but the halves of a split edge get its own value).

        Args:
            data: True where an edge may be split.
            default: The value of edges added later.
        """
        data.set_default(default)
        self.splittable_edges = data^

    def clear_splittable_edges(mut self):
        """Lets every edge be split."""
        self.splittable_edges = None

    def may_split_edge(self, e: Edge) -> Bool:
        """Returns whether `e` may be split.

        Args:
            e: An edge.

        Returns:
            True unless the constraint forbids it.
        """
        return _edge_allowed(self.splittable_edges, e)

    def set_collapsible_edges(
        mut self, var data: EdgeData[Bool], default: Bool = True
    ):
        """Constrains which edges may be collapsed; new edges get
        `default` (but the halves of a split edge get its own value).

        Args:
            data: True where an edge may be collapsed.
            default: The value of edges added later.
        """
        data.set_default(default)
        self.collapsible_edges = data^

    def clear_collapsible_edges(mut self):
        """Lets every edge be collapsed (unless its vertices may not
        move)."""
        self.collapsible_edges = None

    def may_collapse_edge(self, mesh: ManifoldSurfaceMesh, e: Edge) -> Bool:
        """Returns whether `e` may be collapsed: the constraint allows it and
        both its vertices may move.

        Args:
            mesh: The mesh (for `e`'s vertices).
            e: An edge.

        Returns:
            True unless a constraint forbids it.
        """
        if not _edge_allowed(self.collapsible_edges, e):
            return False
        if self.repositionable_vertices:
            var he = mesh.halfedge(e)
            if not self.may_reposition_vertex(mesh.tail_vertex(he)):
                return False
            if not self.may_reposition_vertex(mesh.tip_vertex(he)):
                return False
        return True

    def set_flippable_edges(
        mut self, var data: EdgeData[Bool], default: Bool = True
    ):
        """Constrains which edges may be flipped; new edges get `default`
        (but the halves of a split edge get its own value).

        Args:
            data: True where an edge may be flipped.
            default: The value of edges added later.
        """
        data.set_default(default)
        self.flippable_edges = data^

    def clear_flippable_edges(mut self):
        """Lets every edge be flipped."""
        self.flippable_edges = None

    def may_flip_edge(self, e: Edge) -> Bool:
        """Returns whether `e` may be flipped.

        Args:
            e: An edge.

        Returns:
            True unless the constraint forbids it.
        """
        return _edge_allowed(self.flippable_edges, e)

    def set_splittable_faces(
        mut self, var data: FaceData[Bool], default: Bool = True
    ):
        """Constrains which faces may be split; new faces get `default`.

        Args:
            data: True where a face may be split.
            default: The value of faces added later.
        """
        data.set_default(default)
        self.splittable_faces = data^

    def clear_splittable_faces(mut self):
        """Lets every face be split."""
        self.splittable_faces = None

    def may_split_face(self, f: Face) -> Bool:
        """Returns whether `f` may be split.

        Args:
            f: A face.

        Returns:
            True unless the constraint forbids it.
        """
        guard case .some(ref d) = self.splittable_faces else:
            return True
        if f.index() >= len(d.raw()):
            return d.default()
        return d[f]

    def sync(mut self, mesh: ManifoldSurfaceMesh) raises GeometryError:
        """Syncs the constraint containers to the mesh (`MeshData.sync()`).

        The mutations do this themselves; call it after changing the mesh
        otherwise (a `compress()`, for example).

        Args:
            mesh: The mesh.

        Raises:
            GeometryError: If `MeshData.sync()` does (another mesh, too many
                compressions since the last sync).
        """
        if case .some(ref d) = self.repositionable_vertices:
            d.sync(mesh)
        if case .some(ref d) = self.splittable_edges:
            d.sync(mesh)
        if case .some(ref d) = self.collapsible_edges:
            d.sync(mesh)
        if case .some(ref d) = self.flippable_edges:
            d.sync(mesh)
        if case .some(ref d) = self.splittable_faces:
            d.sync(mesh)

    # Moving a vertex

    def reposition_vertex(
        mut self, mut geom: VertexPositionGeometry, v: Vertex, offset: Vector3
    ) raises GeometryError -> Bool:
        """Moves a vertex by `offset`.

        Args:
            geom: The geometry.
            v: The vertex.
            offset: How far to move it.

        Returns:
            Whether it moved (false if it may not).

        Raises:
            GeometryError: If the policy does.
        """
        if not self.may_reposition_vertex(v):
            return False
        try:
            self.policy.before_vertex_reposition(geom.mesh(), v, offset)
        except e:
            raise GeometryError(.external, e)
        geom.vertex_positions_mut()[v] += offset
        return True

    # Flipping an edge

    def flip_edge(
        mut self, mut mesh: ManifoldSurfaceMesh, e: Edge
    ) raises GeometryError -> Bool:
        """Flips an edge.

        The edge is flipped three times, as geometry-central does (see the
        module's doc string).

        Args:
            mesh: The mesh.
            e: The edge.

        Returns:
            Whether it was flipped (false if it may not be, or the mesh
            cannot flip it).

        Raises:
            GeometryError: If the policy does.
        """
        if not self.may_flip_edge(e):
            return False
        if not mesh.flip(e):
            return False
        _ = mesh.flip(e)  # undo the test flip
        try:
            self.policy.before_edge_flip(mesh, e)
        except e:
            raise GeometryError(.external, e)
        _ = mesh.flip(e)
        try:
            self.policy.after_edge_flip(mesh, e)
        except e:
            raise GeometryError(.external, e)
        return True

    def flip_edge(
        mut self, mut geom: VertexPositionGeometry, e: Edge
    ) raises GeometryError -> Bool:
        """Flips an edge of a geometry's mesh.

        Args:
            geom: The geometry.
            e: The edge.

        Returns:
            Whether it was flipped.

        Raises:
            GeometryError: If the policy does.
        """
        return self.flip_edge(geom.mesh_mut(), e)

    # Splitting an edge

    def split_edge(
        mut self, mut mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises GeometryError -> Halfedge:
        """Splits an edge of a bare mesh (connectivity only) at parameter
        `t`.

        Only the policy sees `t`.

        Args:
            mesh: The mesh.
            e: The edge (its faces triangles).
            t: Where along `e`, in `[0, 1]` (0 at its halfedge's tail).

        Returns:
            The new halfedge along `e`'s halfedge, pointing away from the
            new vertex; the null `Halfedge()` if `e` may not be split.

        Raises:
            GeometryError: If the mesh cannot split `e`, or the policy raises.
        """
        if not self.may_split_edge(e):
            return Halfedge()
        var kept = self._before_split(mesh, e, t)
        var front = mesh.split_edge_triangular(e)
        _ = self._after_split(mesh, front, t, kept)
        return front

    def split_edge(
        mut self, mut geom: VertexPositionGeometry, e: Edge, t: Float64
    ) raises GeometryError -> Halfedge:
        """Splits an edge at parameter `t`, the new vertex placed there.

        Args:
            geom: The geometry.
            e: The edge (its faces triangles).
            t: Where along `e`, in `[0, 1]` (0 at its halfedge's tail).

        Returns:
            The new halfedge along `e`'s halfedge, pointing away from the
            new vertex; the null `Halfedge()` if `e` may not be split.

        Raises:
            GeometryError: If the mesh cannot split `e`, or the policy raises.
        """
        if not self.may_split_edge(e):
            return Halfedge()
        var ends = _ends(geom, e)
        var p = (1.0 - t) * ends.tail + t * ends.tip
        return self.split_edge(geom, e, t, p)

    def split_edge(
        mut self, mut geom: VertexPositionGeometry, e: Edge, position: Vector3
    ) raises GeometryError -> Halfedge:
        """Splits an edge, the new vertex placed at `position`.

        The policy sees the parameter of the point of `e` nearest
        `position`.

        Args:
            geom: The geometry.
            e: The edge (its faces triangles).
            position: Where the new vertex goes.

        Returns:
            The new halfedge along `e`'s halfedge, pointing away from the
            new vertex; the null `Halfedge()` if `e` may not be split.

        Raises:
            GeometryError: If the mesh cannot split `e`, or the policy raises.
        """
        if not self.may_split_edge(e):
            return Halfedge()
        var ends = _ends(geom, e)
        var t = point_line_segment_nearest_location(
            position, ends.tail, ends.tip
        )
        return self.split_edge(geom, e, t, position)

    def split_edge(
        mut self,
        mut geom: VertexPositionGeometry,
        e: Edge,
        t: Float64,
        position: Vector3,
    ) raises GeometryError -> Halfedge:
        """Splits an edge, the new vertex placed at `position`.

        The policy sees `t`.

        Args:
            geom: The geometry.
            e: The edge (its faces triangles).
            t: The parameter to report.
            position: Where the new vertex goes.

        Returns:
            The new halfedge along `e`'s halfedge, pointing away from the
            new vertex; the null `Halfedge()` if `e` may not be split.

        Raises:
            GeometryError: If the mesh cannot split `e`, or the policy raises.
        """
        if not self.may_split_edge(e):
            return Halfedge()
        var kept = self._before_split(geom.mesh(), e, t)
        var front = geom.mesh_mut().split_edge_triangular(e)
        var v = geom.mesh().vertex(front)
        geom.vertex_positions_mut()[v] = position
        _ = self._after_split(geom.mesh(), front, t, kept)
        return front

    # Collapsing an edge

    def collapse_edge(
        mut self, mut mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises GeometryError -> Vertex:
        """Collapses an edge of a bare mesh (connectivity only).

        Only the policy sees `t`, where the new vertex would go.

        Args:
            mesh: The mesh.
            e: The edge (its faces triangles).
            t: Where along `e`, in `[0, 1]`.

        Returns:
            The surviving vertex; the null `Vertex()` if `e` may not be
            collapsed or the mesh refuses (`collapse_edge_triangular`).

        Raises:
            GeometryError: If a face beside `e` is not a triangle, or the policy
                raises.
        """
        if not self.may_collapse_edge(mesh, e):
            return Vertex()
        try:
            self.policy.before_edge_collapse(mesh, e, t)
        except e:
            raise GeometryError(.external, e)
        var v = mesh.collapse_edge_triangular(e)
        if v == Vertex():
            return v
        self.sync(mesh)
        try:
            self.policy.after_edge_collapse(mesh, v, t)
        except e:
            raise GeometryError(.external, e)
        return v

    def collapse_edge(
        mut self, mut geom: VertexPositionGeometry, e: Edge, t: Float64
    ) raises GeometryError -> Vertex:
        """Collapses an edge to its point at parameter `t`.

        Args:
            geom: The geometry.
            e: The edge (its faces triangles).
            t: Where along `e`, in `[0, 1]` (0 at its halfedge's tail).

        Returns:
            The surviving vertex; the null `Vertex()` if `e` may not be
            collapsed or the mesh refuses.

        Raises:
            GeometryError: If a face beside `e` is not a triangle, or the policy
                raises.
        """
        if not self.may_collapse_edge(geom.mesh(), e):
            return Vertex()
        var ends = _ends(geom, e)
        var p = (1.0 - t) * ends.tail + t * ends.tip
        return self.collapse_edge(geom, e, t, p)

    def collapse_edge(
        mut self, mut geom: VertexPositionGeometry, e: Edge, position: Vector3
    ) raises GeometryError -> Vertex:
        """Collapses an edge, the surviving vertex moved to `position`.

        The policy sees the parameter of the point of `e` nearest
        `position`.

        Args:
            geom: The geometry.
            e: The edge (its faces triangles).
            position: Where the vertex goes.

        Returns:
            The surviving vertex; the null `Vertex()` if `e` may not be
            collapsed or the mesh refuses.

        Raises:
            GeometryError: If a face beside `e` is not a triangle, or the policy
                raises.
        """
        if not self.may_collapse_edge(geom.mesh(), e):
            return Vertex()
        var ends = _ends(geom, e)
        var t = point_line_segment_nearest_location(
            position, ends.tail, ends.tip
        )
        return self.collapse_edge(geom, e, t, position)

    def collapse_edge(
        mut self,
        mut geom: VertexPositionGeometry,
        e: Edge,
        t: Float64,
        position: Vector3,
    ) raises GeometryError -> Vertex:
        """Collapses an edge, the surviving vertex moved to `position`.

        The policy sees `t`.

        Args:
            geom: The geometry.
            e: The edge (its faces triangles).
            t: The parameter to report.
            position: Where the vertex goes.

        Returns:
            The surviving vertex; the null `Vertex()` if `e` may not be
            collapsed or the mesh refuses.

        Raises:
            GeometryError: If a face beside `e` is not a triangle, or the policy
                raises.
        """
        if not self.may_collapse_edge(geom.mesh(), e):
            return Vertex()
        try:
            self.policy.before_edge_collapse(geom.mesh(), e, t)
        except e:
            raise GeometryError(.external, e)
        var v = geom.mesh_mut().collapse_edge_triangular(e)
        if v == Vertex():
            return v
        geom.vertex_positions_mut()[v] = position
        self.sync(geom.mesh())
        try:
            self.policy.after_edge_collapse(geom.mesh(), v, t)
        except e:
            raise GeometryError(.external, e)
        return v

    # Splitting a face

    def split_face(
        mut self, mut mesh: ManifoldSurfaceMesh, f: Face, bary: List[Float64]
    ) raises GeometryError -> Vertex:
        """Inserts a vertex in a face of a bare mesh (connectivity only),
        joined to each of its vertices.

        Only the policy sees `bary`.

        Args:
            mesh: The mesh.
            f: The face.
            bary: The new vertex's weights, one per vertex of `f`.

        Returns:
            The new vertex; the null `Vertex()` if `f` may not be split.

        Raises:
            GeometryError: If `bary` has the wrong length, or the policy raises.
        """
        if not self.may_split_face(f):
            return Vertex()
        _check_bary(mesh, f, bary)
        try:
            self.policy.before_face_split(mesh, f, bary)
        except e:
            raise GeometryError(.external, e)
        var v = mesh.insert_vertex(f)
        self.sync(mesh)
        try:
            self.policy.after_face_split(mesh, v, bary)
        except e:
            raise GeometryError(.external, e)
        return v

    def split_face(
        mut self,
        mut geom: VertexPositionGeometry,
        f: Face,
        bary: List[Float64],
    ) raises GeometryError -> Vertex:
        """Inserts a vertex in a face, at the point with weights `bary`.

        Args:
            geom: The geometry.
            f: The face.
            bary: The new vertex's weights, one per vertex of `f` (in the
                order of `adjacent_vertices(f)`).

        Returns:
            The new vertex; the null `Vertex()` if `f` may not be split.

        Raises:
            GeometryError: If `bary` has the wrong length, or the policy raises.
        """
        if not self.may_split_face(f):
            return Vertex()
        _check_bary(geom.mesh(), f, bary)
        var corners = List[Vertex](capacity=len(bary))
        for v in geom.mesh().adjacent_vertices(f):
            corners.append(v)
        ref pos = geom.vertex_positions_mut()
        var p = Vector3.zero()
        for i in range(len(corners)):
            p += bary[i] * pos[corners[i]]
        return self.split_face(geom, f, bary, p)

    def split_face(
        mut self,
        mut geom: VertexPositionGeometry,
        f: Face,
        bary: List[Float64],
        position: Vector3,
    ) raises GeometryError -> Vertex:
        """Inserts a vertex in a face, at `position`.

        The policy sees `bary`.

        Args:
            geom: The geometry.
            f: The face.
            bary: The weights to report, one per vertex of `f`.
            position: Where the new vertex goes.

        Returns:
            The new vertex; the null `Vertex()` if `f` may not be split.

        Raises:
            GeometryError: If `bary` has the wrong length, or the policy raises.
        """
        if not self.may_split_face(f):
            return Vertex()
        _check_bary(geom.mesh(), f, bary)
        try:
            self.policy.before_face_split(geom.mesh(), f, bary)
        except e:
            raise GeometryError(.external, e)
        var v = geom.mesh_mut().insert_vertex(f)
        geom.vertex_positions_mut()[v] = position
        self.sync(geom.mesh())
        try:
            self.policy.after_face_split(geom.mesh(), v, bary)
        except e:
            raise GeometryError(.external, e)
        return v

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _before_split(
        mut self, mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises GeometryError -> _EdgeConstraints:
        """Returns `e`'s constraints, to give the halves of the split, and
        calls the policy before the split."""
        var kept = _EdgeConstraints(
            self.may_split_edge(e),
            self.may_collapse_edge(mesh, e),
            self.may_flip_edge(e),
        )
        try:
            self.policy.before_edge_split(mesh, e, t)
        except e:
            raise GeometryError(.external, e)
        return kept

    def _after_split(
        mut self,
        mesh: ManifoldSurfaceMesh,
        front: Halfedge,
        t: Float64,
        kept: _EdgeConstraints,
    ) raises GeometryError -> Halfedge:
        """Updates the constraints and calls the policy after a split;
        returns the back half."""
        var back = mesh.twin(
            mesh.prev_orbit_face(mesh.twin(mesh.prev_orbit_face(front)))
        )
        self.sync(mesh)
        var e1 = mesh.edge(front)
        var e2 = mesh.edge(back)
        if case .some(ref d) = self.splittable_edges:
            d[e1] = kept.splittable
            d[e2] = kept.splittable
        if case .some(ref d) = self.collapsible_edges:
            d[e1] = kept.collapsible
            d[e2] = kept.collapsible
        if case .some(ref d) = self.flippable_edges:
            d[e1] = kept.flippable
            d[e2] = kept.flippable
        try:
            self.policy.after_edge_split(mesh, front, back, t)
        except e:
            raise GeometryError(.external, e)
        return back


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _EdgeConstraints(ImplicitlyCopyable):
    """Holds an edge's constraints, kept across its split."""

    var splittable: Bool
    """Whether the edge may be split."""
    var collapsible: Bool
    """Whether the edge may be collapsed (its vertices' constraints
    included)."""
    var flippable: Bool
    """Whether the edge may be flipped."""


@fieldwise_init
struct _Ends(ImplicitlyCopyable):
    """Holds the positions of an edge's ends."""

    var tail: Vector3
    """The position of the tail of the edge's halfedge."""
    var tip: Vector3
    """The position of the tip of the edge's halfedge."""


def _ends(
    mut geom: VertexPositionGeometry, e: Edge
) raises GeometryError -> _Ends:
    """Returns the positions of the tail and tip of `e`'s halfedge."""
    var he = geom.mesh().halfedge(e)
    var a = geom.mesh().tail_vertex(he)
    var b = geom.mesh().tip_vertex(he)
    ref pos = geom.vertex_positions_mut()
    return _Ends(pos[a], pos[b])


def _edge_allowed(data: Optional[EdgeData[Bool]], e: Edge) -> Bool:
    """Returns true if the constraint is unset, else its value at `e` (its
    default past the container's end)."""
    guard case .some(ref d) = data else:
        return True
    if e.index() >= len(d.raw()):
        return d.default()
    return d[e]


def _check_bary(
    mesh: ManifoldSurfaceMesh, f: Face, bary: List[Float64]
) raises GeometryError:
    """Raises unless `bary` has one weight per vertex of `f`."""
    if len(bary) != mesh.degree(f):
        raise GeometryError(
            .shape,
            (
                t"MutationManager.split_face: {len(bary)} weights for a face of"
                t" degree {mesh.degree(f)}"
            ),
        )
