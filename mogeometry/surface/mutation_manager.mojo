# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# mutation_manager.h and .ipp and src/surface/mutation_manager.cpp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""
Mesh mutation with constraints and callbacks (`mogeometry.surface.mutation_manager`)
====================================================================================
`MutationManager` performs the low-level mutations of a triangle mesh
(flip, split and collapse an edge, split a face, move a vertex) on a
`VertexPositionGeometry`, placing new vertices, or on a bare
`ManifoldSurfaceMesh` (connectivity only). It refuses the mutations that
its constraints forbid (an edge that may not be split, a vertex that may
not move, ...), and it calls a policy before and after each mutation, so
that data the caller keeps on the mesh can follow it. geometry-central's
remeshing, subdivision, and simplification take one (to be ported with
them), so that their callers can constrain them and track their changes.

```mojo
var mm = MutationManager()
var he = mm.split_edge(geom, e, 0.5)          # new vertex at the midpoint
var v = mm.collapse_edge(geom, e2, Vector3(0, 0, 1))
var flipped = mm.flip_edge(geom, e3)
```

A policy is a struct implementing `MutationPolicy`, whose methods do
nothing unless overridden; it keeps whatever state it needs, including
what a `before_*` method hands to the matching `after_*` one, and is
read back as `mm.policy`. `MutationPolicyPair` combines two.

```mojo
struct CountSplits(MutationPolicy):
    var n: Int
    def __init__(out self): self.n = 0
    def after_edge_split(mut self, mesh: ManifoldSurfaceMesh, he1: Halfedge,
                         he2: Halfedge, t: Float64) raises:
        self.n += 1

var mm = MutationManager(CountSplits())
```

The constraints are optional containers (`set_splittable_edges(data,
default)` ...); unset, everything is allowed. Elements a mutation adds
get the container's default, except that splitting an edge gives both
halves the edge's own constraints (geometry-central's constraint
callbacks): whether it could be split, flipped, and collapsed, the last
including its vertices' (an edge with an end that may not move gives
halves that may not be collapsed).

Differences from geometry-central:

- Policies are a type parameter (`MutationManager[P]`), fixed when the
  manager is made, not objects registered and removed at run time
  (`registerPolicy`, `removePolicy`, `MutationPolicyHandle`), and the
  `register*Handlers` lambdas become a policy's methods. The calls are
  static, so a manager with no policy costs nothing. A policy's methods
  receive the mesh (handles are bare indices; geometry-central's
  callbacks reach the mesh through them).
- The manager holds neither the mesh nor the geometry: each mutation
  takes the one it changes (`mm.split_edge(geom, e, t)`), as
  geometry-central's algorithms take the mesh, the geometry, and the
  manager. Mutations that need positions take a geometry; on a bare mesh
  they do not exist (geometry-central asserts at run time).
- `collapse_edge(geom, e, position)` passes the policy the parameter of
  the point of `e` nearest `position`; geometry-central's declares a
  second `tCollapse` inside its `if`, so its callbacks always get -1.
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
"""

from std.collections import Optional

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
from mogeometry.utilities.mesh_data import MeshData
from mogeometry.utilities.vector3 import Vector3


# ===------------------------------------------------------------------------=== #
# Policies
# ===------------------------------------------------------------------------=== #


trait MutationPolicy(Deinitable, Movable):
    """Methods `MutationManager` calls before and after each mutation
    (geometry-central's `VertexRepositionPolicy`, `EdgeFlipPolicy`,
    `EdgeSplitPolicy`, `EdgeCollapsePolicy`, and `FaceSplitPolicy` in
    one). Each does nothing unless a policy overrides it.
    """

    def before_vertex_reposition(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, offset: Vector3
    ) raises:
        """Before `v` moves by `offset`.

        Args:
            mesh: The mesh.
            v: The vertex.
            offset: How far it moves.

        Raises:
            If the policy does; the vertex then does not move.
        """
        pass

    def before_edge_flip(mut self, mesh: ManifoldSurfaceMesh, e: Edge) raises:
        """Before `e` is flipped (once the manager knows it can be).

        Args:
            mesh: The mesh.
            e: The edge.

        Raises:
            If the policy does.
        """
        pass

    def after_edge_flip(mut self, mesh: ManifoldSurfaceMesh, e: Edge) raises:
        """After `e` was flipped.

        Args:
            mesh: The mesh.
            e: The edge (the same handle, now joining the other two
                vertices).

        Raises:
            If the policy does.
        """
        pass

    def before_edge_split(
        mut self, mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises:
        """Before `e` is split at parameter `t`.

        Args:
            mesh: The mesh.
            e: The edge.
            t: Where along `e` (0 at its halfedge's tail).

        Raises:
            If the policy does.
        """
        pass

    def after_edge_split(
        mut self,
        mesh: ManifoldSurfaceMesh,
        he1: Halfedge,
        he2: Halfedge,
        t: Float64,
    ) raises:
        """After an edge was split.

        Args:
            mesh: The mesh.
            he1: The half along the edge's halfedge, pointing away from
                the new vertex (its tail).
            he2: The other half, also pointing away from the new vertex.
            t: Where the edge was split.

        Raises:
            If the policy does.
        """
        pass

    def before_edge_collapse(
        mut self, mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises:
        """Before `e` is collapsed to its point at parameter `t` (called
        even if the mesh then refuses the collapse).

        Args:
            mesh: The mesh.
            e: The edge.
            t: Where along `e` the new vertex goes.

        Raises:
            If the policy does.
        """
        pass

    def after_edge_collapse(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, t: Float64
    ) raises:
        """After an edge was collapsed to `v`.

        Args:
            mesh: The mesh.
            v: The surviving vertex.
            t: Where along the edge it went.

        Raises:
            If the policy does.
        """
        pass

    def before_face_split(
        mut self, mesh: ManifoldSurfaceMesh, f: Face, bary: List[Float64]
    ) raises:
        """Before a vertex is inserted in `f`.

        Args:
            mesh: The mesh.
            f: The face.
            bary: The new vertex's weights, one per vertex of `f`.

        Raises:
            If the policy does.
        """
        pass

    def after_face_split(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, bary: List[Float64]
    ) raises:
        """After vertex `v` was inserted in a face.

        Args:
            mesh: The mesh.
            v: The new vertex.
            bary: Its weights in the face it split.

        Raises:
            If the policy does.
        """
        pass


struct NoMutationPolicy(MutationPolicy):
    """The policy that does nothing."""

    def __init__(out self):
        """The policy."""
        pass


struct MutationPolicyPair[A: MutationPolicy, B: MutationPolicy](MutationPolicy):
    """Two policies, called in order (`first`, then `second`).

    Parameters:
        A: The first policy's type.
        B: The second policy's type.
    """

    var first: Self.A
    """The policy called first."""
    var second: Self.B
    """The policy called second."""

    def __init__(out self, var first: Self.A, var second: Self.B):
        """Combines two policies.

        Args:
            first: The policy called first.
            second: The policy called second.
        """
        self.first = first^
        self.second = second^

    def before_vertex_reposition(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, offset: Vector3
    ) raises:
        """Calls both policies.

        Args:
            mesh: The mesh.
            v: The vertex.
            offset: How far it moves.

        Raises:
            If either does.
        """
        self.first.before_vertex_reposition(mesh, v, offset)
        self.second.before_vertex_reposition(mesh, v, offset)

    def before_edge_flip(mut self, mesh: ManifoldSurfaceMesh, e: Edge) raises:
        """Calls both policies.

        Args:
            mesh: The mesh.
            e: The edge.

        Raises:
            If either does.
        """
        self.first.before_edge_flip(mesh, e)
        self.second.before_edge_flip(mesh, e)

    def after_edge_flip(mut self, mesh: ManifoldSurfaceMesh, e: Edge) raises:
        """Calls both policies.

        Args:
            mesh: The mesh.
            e: The edge.

        Raises:
            If either does.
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
            If either does.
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
            If either does.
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
            If either does.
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
            If either does.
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
            If either does.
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
            If either does.
        """
        self.first.after_face_split(mesh, v, bary)
        self.second.after_face_split(mesh, v, bary)


# ===------------------------------------------------------------------------=== #
# The manager
# ===------------------------------------------------------------------------=== #


struct MutationManager[P: MutationPolicy = NoMutationPolicy](Movable):
    """Mutations of a triangle mesh (and its positions), subject to
    constraints, with a policy called around each.

    Parameters:
        P: The policy's type.
    """

    var policy: Self.P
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

    def __init__(out self: MutationManager[NoMutationPolicy]):
        """A manager with no policy and no constraints."""
        self = MutationManager[NoMutationPolicy](NoMutationPolicy())

    def __init__(out self, var policy: Self.P):
        """A manager with a policy and no constraints.

        Args:
            policy: The policy.
        """
        self.policy = policy^
        self.repositionable_vertices = None
        self.splittable_edges = None
        self.collapsible_edges = None
        self.flippable_edges = None
        self.splittable_faces = None

    # === Constraints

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
        """Whether `v` may move.

        Args:
            v: A vertex.

        Returns:
            True unless the constraint forbids it.
        """
        if not self.repositionable_vertices:
            return True
        ref d = self.repositionable_vertices.value()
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
        """Whether `e` may be split.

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
        """Whether `e` may be collapsed: the constraint allows it and both
        its vertices may move.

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
        """Whether `e` may be flipped.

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
        """Whether `f` may be split.

        Args:
            f: A face.

        Returns:
            True unless the constraint forbids it.
        """
        if not self.splittable_faces:
            return True
        ref d = self.splittable_faces.value()
        if f.index() >= len(d.raw()):
            return d.default()
        return d[f]

    def sync(mut self, mesh: ManifoldSurfaceMesh) raises:
        """Syncs the constraint containers to the mesh (`MeshData.sync`).
        The mutations do this themselves; call it after changing the mesh
        otherwise (a `compress()`, say).

        Args:
            mesh: The mesh.

        Raises:
            If `MeshData.sync` does (another mesh, too many compressions
            since the last sync).
        """
        if self.repositionable_vertices:
            self.repositionable_vertices.value().sync(mesh)
        if self.splittable_edges:
            self.splittable_edges.value().sync(mesh)
        if self.collapsible_edges:
            self.collapsible_edges.value().sync(mesh)
        if self.flippable_edges:
            self.flippable_edges.value().sync(mesh)
        if self.splittable_faces:
            self.splittable_faces.value().sync(mesh)

    # === Moving a vertex

    def reposition_vertex(
        mut self, mut geom: VertexPositionGeometry, v: Vertex, offset: Vector3
    ) raises -> Bool:
        """Moves a vertex by `offset`.

        Args:
            geom: The geometry.
            v: The vertex.
            offset: How far to move it.

        Returns:
            Whether it moved (false if it may not).

        Raises:
            If the policy does.
        """
        if not self.may_reposition_vertex(v):
            return False
        self.policy.before_vertex_reposition(geom.mesh(), v, offset)
        geom.vertex_positions_mut()[v] += offset
        return True

    # === Flipping an edge

    def flip_edge(
        mut self, mut mesh: ManifoldSurfaceMesh, e: Edge
    ) raises -> Bool:
        """Flips an edge (three flips, as geometry-central does: see the
        module's doc string).

        Args:
            mesh: The mesh.
            e: The edge.

        Returns:
            Whether it was flipped (false if it may not be, or the mesh
            cannot flip it).

        Raises:
            If the policy does.
        """
        if not self.may_flip_edge(e):
            return False
        if not mesh.flip(e):
            return False
        _ = mesh.flip(e)  # undo the test flip
        self.policy.before_edge_flip(mesh, e)
        _ = mesh.flip(e)
        self.policy.after_edge_flip(mesh, e)
        return True

    def flip_edge(
        mut self, mut geom: VertexPositionGeometry, e: Edge
    ) raises -> Bool:
        """Flips an edge of a geometry's mesh.

        Args:
            geom: The geometry.
            e: The edge.

        Returns:
            Whether it was flipped.

        Raises:
            If the policy does.
        """
        return self.flip_edge(geom.mesh_mut(), e)

    # === Splitting an edge

    def _before_split(
        mut self, mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises -> _EdgeConstraints:
        var kept = _EdgeConstraints(
            self.may_split_edge(e),
            self.may_collapse_edge(mesh, e),
            self.may_flip_edge(e),
        )
        self.policy.before_edge_split(mesh, e, t)
        return kept

    def _after_split(
        mut self,
        mesh: ManifoldSurfaceMesh,
        front: Halfedge,
        t: Float64,
        kept: _EdgeConstraints,
    ) raises -> Halfedge:
        """The constraint updates and the policy after a split; returns
        the back half."""
        var back = mesh.twin(
            mesh.prev_orbit_face(mesh.twin(mesh.prev_orbit_face(front)))
        )
        self.sync(mesh)
        var e1 = mesh.edge(front)
        var e2 = mesh.edge(back)
        if self.splittable_edges:
            self.splittable_edges.value()[e1] = kept.splittable
            self.splittable_edges.value()[e2] = kept.splittable
        if self.collapsible_edges:
            self.collapsible_edges.value()[e1] = kept.collapsible
            self.collapsible_edges.value()[e2] = kept.collapsible
        if self.flippable_edges:
            self.flippable_edges.value()[e1] = kept.flippable
            self.flippable_edges.value()[e2] = kept.flippable
        self.policy.after_edge_split(mesh, front, back, t)
        return back

    def split_edge(
        mut self, mut mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises -> Halfedge:
        """Splits an edge of a bare mesh (connectivity only) at parameter
        `t`, which only the policy sees.

        Args:
            mesh: The mesh.
            e: The edge (its faces triangles).
            t: Where along `e`, in `[0, 1]` (0 at its halfedge's tail).

        Returns:
            The new halfedge along `e`'s halfedge, pointing away from the
            new vertex; the null `Halfedge()` if `e` may not be split.

        Raises:
            If the mesh cannot split `e`, or the policy raises.
        """
        if not self.may_split_edge(e):
            return Halfedge()
        var kept = self._before_split(mesh, e, t)
        var front = mesh.split_edge_triangular(e)
        _ = self._after_split(mesh, front, t, kept)
        return front

    def split_edge(
        mut self, mut geom: VertexPositionGeometry, e: Edge, t: Float64
    ) raises -> Halfedge:
        """Splits an edge at parameter `t`, the new vertex placed there.

        Args:
            geom: The geometry.
            e: The edge (its faces triangles).
            t: Where along `e`, in `[0, 1]` (0 at its halfedge's tail).

        Returns:
            The new halfedge along `e`'s halfedge, pointing away from the
            new vertex; the null `Halfedge()` if `e` may not be split.

        Raises:
            If the mesh cannot split `e`, or the policy raises.
        """
        if not self.may_split_edge(e):
            return Halfedge()
        var ends = _ends(geom, e)
        var p = (1.0 - t) * ends.tail + t * ends.tip
        return self.split_edge(geom, e, t, p)

    def split_edge(
        mut self, mut geom: VertexPositionGeometry, e: Edge, position: Vector3
    ) raises -> Halfedge:
        """Splits an edge, the new vertex placed at `position`; the policy
        sees the parameter of the point of `e` nearest it.

        Args:
            geom: The geometry.
            e: The edge (its faces triangles).
            position: Where the new vertex goes.

        Returns:
            The new halfedge along `e`'s halfedge, pointing away from the
            new vertex; the null `Halfedge()` if `e` may not be split.

        Raises:
            If the mesh cannot split `e`, or the policy raises.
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
    ) raises -> Halfedge:
        """Splits an edge, the new vertex placed at `position`; the policy
        sees `t`.

        Args:
            geom: The geometry.
            e: The edge (its faces triangles).
            t: The parameter to report.
            position: Where the new vertex goes.

        Returns:
            The new halfedge along `e`'s halfedge, pointing away from the
            new vertex; the null `Halfedge()` if `e` may not be split.

        Raises:
            If the mesh cannot split `e`, or the policy raises.
        """
        if not self.may_split_edge(e):
            return Halfedge()
        var kept = self._before_split(geom.mesh(), e, t)
        var front = geom.mesh_mut().split_edge_triangular(e)
        var v = geom.mesh().vertex(front)
        geom.vertex_positions_mut()[v] = position
        _ = self._after_split(geom.mesh(), front, t, kept)
        return front

    # === Collapsing an edge

    def collapse_edge(
        mut self, mut mesh: ManifoldSurfaceMesh, e: Edge, t: Float64
    ) raises -> Vertex:
        """Collapses an edge of a bare mesh (connectivity only); `t`, where
        the new vertex would go, only the policy sees.

        Args:
            mesh: The mesh.
            e: The edge (its faces triangles).
            t: Where along `e`, in `[0, 1]`.

        Returns:
            The surviving vertex; the null `Vertex()` if `e` may not be
            collapsed or the mesh refuses (`collapse_edge_triangular`).

        Raises:
            If a face beside `e` is not a triangle, or the policy raises.
        """
        if not self.may_collapse_edge(mesh, e):
            return Vertex()
        self.policy.before_edge_collapse(mesh, e, t)
        var v = mesh.collapse_edge_triangular(e)
        if v == Vertex():
            return v
        self.sync(mesh)
        self.policy.after_edge_collapse(mesh, v, t)
        return v

    def collapse_edge(
        mut self, mut geom: VertexPositionGeometry, e: Edge, t: Float64
    ) raises -> Vertex:
        """Collapses an edge to its point at parameter `t`.

        Args:
            geom: The geometry.
            e: The edge (its faces triangles).
            t: Where along `e`, in `[0, 1]` (0 at its halfedge's tail).

        Returns:
            The surviving vertex; the null `Vertex()` if `e` may not be
            collapsed or the mesh refuses.

        Raises:
            If a face beside `e` is not a triangle, or the policy raises.
        """
        if not self.may_collapse_edge(geom.mesh(), e):
            return Vertex()
        var ends = _ends(geom, e)
        var p = (1.0 - t) * ends.tail + t * ends.tip
        return self.collapse_edge(geom, e, t, p)

    def collapse_edge(
        mut self, mut geom: VertexPositionGeometry, e: Edge, position: Vector3
    ) raises -> Vertex:
        """Collapses an edge, the surviving vertex moved to `position`; the
        policy sees the parameter of the point of `e` nearest it.

        Args:
            geom: The geometry.
            e: The edge (its faces triangles).
            position: Where the vertex goes.

        Returns:
            The surviving vertex; the null `Vertex()` if `e` may not be
            collapsed or the mesh refuses.

        Raises:
            If a face beside `e` is not a triangle, or the policy raises.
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
    ) raises -> Vertex:
        """Collapses an edge, the surviving vertex moved to `position`; the
        policy sees `t`.

        Args:
            geom: The geometry.
            e: The edge (its faces triangles).
            t: The parameter to report.
            position: Where the vertex goes.

        Returns:
            The surviving vertex; the null `Vertex()` if `e` may not be
            collapsed or the mesh refuses.

        Raises:
            If a face beside `e` is not a triangle, or the policy raises.
        """
        if not self.may_collapse_edge(geom.mesh(), e):
            return Vertex()
        self.policy.before_edge_collapse(geom.mesh(), e, t)
        var v = geom.mesh_mut().collapse_edge_triangular(e)
        if v == Vertex():
            return v
        geom.vertex_positions_mut()[v] = position
        self.sync(geom.mesh())
        self.policy.after_edge_collapse(geom.mesh(), v, t)
        return v

    # === Splitting a face

    def split_face(
        mut self, mut mesh: ManifoldSurfaceMesh, f: Face, bary: List[Float64]
    ) raises -> Vertex:
        """Inserts a vertex in a face of a bare mesh (connectivity only),
        joined to each of its vertices; `bary` only the policy sees.

        Args:
            mesh: The mesh.
            f: The face.
            bary: The new vertex's weights, one per vertex of `f`.

        Returns:
            The new vertex; the null `Vertex()` if `f` may not be split.

        Raises:
            If `bary` has the wrong length, or the policy raises.
        """
        if not self.may_split_face(f):
            return Vertex()
        _check_bary(mesh, f, bary)
        self.policy.before_face_split(mesh, f, bary)
        var v = mesh.insert_vertex(f)
        self.sync(mesh)
        self.policy.after_face_split(mesh, v, bary)
        return v

    def split_face(
        mut self,
        mut geom: VertexPositionGeometry,
        f: Face,
        bary: List[Float64],
    ) raises -> Vertex:
        """Inserts a vertex in a face, at the point with weights `bary`.

        Args:
            geom: The geometry.
            f: The face.
            bary: The new vertex's weights, one per vertex of `f` (in the
                order of `adjacent_vertices(f)`).

        Returns:
            The new vertex; the null `Vertex()` if `f` may not be split.

        Raises:
            If `bary` has the wrong length, or the policy raises.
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
    ) raises -> Vertex:
        """Inserts a vertex in a face, at `position`; the policy sees
        `bary`.

        Args:
            geom: The geometry.
            f: The face.
            bary: The weights to report, one per vertex of `f`.
            position: Where the new vertex goes.

        Returns:
            The new vertex; the null `Vertex()` if `f` may not be split.

        Raises:
            If `bary` has the wrong length, or the policy raises.
        """
        if not self.may_split_face(f):
            return Vertex()
        _check_bary(geom.mesh(), f, bary)
        self.policy.before_face_split(geom.mesh(), f, bary)
        var v = geom.mesh_mut().insert_vertex(f)
        geom.vertex_positions_mut()[v] = position
        self.sync(geom.mesh())
        self.policy.after_face_split(geom.mesh(), v, bary)
        return v


# ===------------------------------------------------------------------------=== #
# Helpers
# ===------------------------------------------------------------------------=== #


@fieldwise_init
struct _EdgeConstraints(ImplicitlyCopyable):
    """An edge's constraints, kept across its split."""

    var splittable: Bool
    var collapsible: Bool
    var flippable: Bool


@fieldwise_init
struct _Ends(ImplicitlyCopyable):
    """The positions of an edge's ends."""

    var tail: Vector3
    var tip: Vector3


def _ends(mut geom: VertexPositionGeometry, e: Edge) raises -> _Ends:
    """The positions of the tail and tip of `e`'s halfedge."""
    var he = geom.mesh().halfedge(e)
    var a = geom.mesh().tail_vertex(he)
    var b = geom.mesh().tip_vertex(he)
    ref pos = geom.vertex_positions_mut()
    return _Ends(pos[a], pos[b])


def _edge_allowed(data: Optional[EdgeData[Bool]], e: Edge) -> Bool:
    """True if the constraint is unset, else its value at `e` (its
    default past the container's end)."""
    if not data:
        return True
    ref d = data.value()
    if e.index() >= len(d.raw()):
        return d.default()
    return d[e]


def _check_bary(mesh: ManifoldSurfaceMesh, f: Face, bary: List[Float64]) raises:
    if len(bary) != mesh.degree(f):
        raise Error(
            String(
                "MutationManager.split_face: ",
                len(bary),
                " weights for a face of degree ",
                mesh.degree(f),
            )
        )
