# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# vertex_position_geometry.h and .ipp, and src/surface/
# vertex_position_geometry.cpp (commit 019669d, MIT License, Copyright (c)
# 2017-2019 Nicholas Sharp and the geometry-central contributors); see
# NOTICE.
# ===----------------------------------------------------------------------=== #
"""
Geometry from vertex positions (`mogeometry.surface.vertex_position_geometry`)
=============================================================================
`VertexPositionGeometry`, a mesh it owns with a position in space for
each vertex: it computes every quantity (`EmbeddedGeometry`, and so
`ExtrinsicGeometry` and `IntrinsicGeometry`). The mesh file readers
return one.

```mojo
var geom = read_manifold_surface_mesh("spot.ply")
geom.require[Quantity.VERTEX_NORMALS]()
var n = geom.vertex_normals()[v]

var h = geom.mesh_mut().split_edge_triangular(e)
geom.vertex_positions_mut()[geom.mesh().vertex(h)] = midpoint
geom.refresh()                       # the normals are recomputed
```

The immediates (`face_area(f)`, `face_normal(f)`, ...) compute one value
from the positions, without the cache.

Differences from geometry-central: see `base_geometry_interface`; the
geometry owns its mesh, `inputVertexPositions` is
`vertex_positions_mut()`, and there is no Eigen matrix constructor (pass
a `VertexData[Vector3]`, or use `make_manifold_surface_mesh_and_geometry`).
"""

from std.math import acos, atan2, sqrt

from mogeometry.surface.base_geometry_interface import (
    GeometryCache,
    GeometryLevel,
    Quantity,
    widen,
)
from mogeometry.surface.embedded_geometry_interface import (
    EmbeddedGeometry,
    embedded_dependencies,
)
from mogeometry.surface.halfedge_element_types import (
    Corner,
    Edge,
    Face,
    Halfedge,
    Vertex,
    VertexData,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.utilities.utilities import PI, clamp
from mogeometry.utilities.vector3 import Vector3


struct VertexPositionGeometry(EmbeddedGeometry):
    """A mesh with a position for each vertex: geometry-central's
    `VertexPositionGeometry`."""

    var _mesh: ManifoldSurfaceMesh
    """The mesh."""
    var _c: GeometryCache
    """The computed quantities; the input positions are
    `vertex_positions`."""

    def __init__(out self, var mesh: ManifoldSurfaceMesh):
        """A geometry with every vertex at the origin (set the positions
        with `vertex_positions_mut()`).

        Args:
            mesh: The mesh.
        """
        var positions = VertexData[Vector3](mesh, Vector3.zero())
        self._c = GeometryCache(mesh.modification_tick())
        self._mesh = mesh^
        self._init_input(positions^)

    def __init__(
        out self,
        var mesh: ManifoldSurfaceMesh,
        var vertex_positions: VertexData[Vector3],
    ) raises:
        """A geometry with the given positions.

        Args:
            mesh: The mesh.
            vertex_positions: The position of each vertex (a container
                built on `mesh` or a copy of it).

        Raises:
            If `vertex_positions` belongs to another mesh.
        """
        vertex_positions.sync(mesh)
        self._c = GeometryCache(mesh.modification_tick())
        self._mesh = mesh^
        self._init_input(vertex_positions^)

    def _init_input(mut self, var positions: VertexData[Vector3]):
        self._c.vertex_positions = positions^
        self._c.computed |= UInt64(1) << UInt64(Quantity.VERTEX_POSITIONS)
        self._c.counts[Quantity.VERTEX_POSITIONS] = 1

    # === The mesh and the input

    def mesh[o: ImmOrigin](ref[o] self) -> ref[o] ManifoldSurfaceMesh:
        """The mesh.

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to it.
        """
        return widen[o](self._mesh)

    def mesh_mut(mut self) -> ref[self._mesh] ManifoldSurfaceMesh:
        """The mesh, to mutate. The next `require` or `refresh()` syncs
        the positions and recomputes the required quantities; give new
        vertices their positions with `vertex_positions_mut()` first.

        Returns:
            A mutable reference to it.
        """
        return self._mesh

    def vertex_positions_mut(
        mut self,
    ) raises -> ref[self] VertexData[Vector3]:
        """The positions, to change. Syncs them to the mesh first (new
        vertices are at the origin), and marks the computed quantities
        stale.

        Returns:
            A mutable reference to the positions.

        Raises:
            If `MeshData.sync` does.
        """
        self._c.vertex_positions.unsafe_value().sync(self._mesh)
        self._c.input_changed = True
        return Pointer(
            to=self._c.vertex_positions.unsafe_value()
        ).unsafe_origin_cast[origin_of(self)]()[]

    def into_mesh(deinit self) -> ManifoldSurfaceMesh:
        """Gives up the geometry and returns its mesh.

        Returns:
            The mesh.
        """
        return self._mesh^

    # === BaseGeometry

    def _cache(ref self) -> ref[self] GeometryCache:
        """The stored quantities.

        Returns:
            A reference to the cache.
        """
        return Pointer(to=self._c).unsafe_origin_cast[origin_of(self)]()[]

    def _sync_input(mut self) raises:
        """Syncs the positions to the mesh.

        Raises:
            If `MeshData.sync` does.
        """
        self._c.vertex_positions.unsafe_value().sync(self._mesh)

    def _compute[q: Int](mut self) raises:
        """Computes quantity `q` (from the positions where
        geometry-central does).

        Parameters:
            q: The quantity.

        Raises:
            If a face is not a triangle where that is needed.
        """
        self._compute_embedded[q]()

    @staticmethod
    def _input() -> Int:
        """The input, `Quantity.VERTEX_POSITIONS`.

        Returns:
            The quantity.
        """
        return Quantity.VERTEX_POSITIONS

    @staticmethod
    def _level() -> Int:
        """`GeometryLevel.EMBEDDED`.

        Returns:
            The level.
        """
        return GeometryLevel.EMBEDDED

    @staticmethod
    def _dependencies(q: Int) -> UInt64:
        """The embedded dependencies (`embedded_dependencies`).

        Args:
            q: The quantity.

        Returns:
            Their bit mask.
        """
        return embedded_dependencies(q)

    # === Immediates

    @always_inline
    def _p(self, v: Vertex) -> Vector3:
        return self._c.vertex_positions.unsafe_value()[v]

    def edge_length(self, e: Edge) -> Float64:
        """An edge's length.

        Args:
            e: The edge.

        Returns:
            Its length.
        """
        var he = self._mesh.halfedge(e)
        return (
            self._p(self._mesh.vertex(he))
            - self._p(self._mesh.vertex(self._mesh.next(he)))
        ).norm()

    def face_area(self, f: Face) -> Float64:
        """A triangle's area.

        Args:
            f: The face (a triangle).

        Returns:
            Its area.
        """
        var he = self._mesh.halfedge(f)
        var p_a = self._p(self._mesh.vertex(he))
        he = self._mesh.next(he)
        var p_b = self._p(self._mesh.vertex(he))
        he = self._mesh.next(he)
        var p_c = self._p(self._mesh.vertex(he))
        debug_assert[assert_mode="safe"](
            self._mesh.next(he) == self._mesh.halfedge(f),
            "face_area: faces must be triangular",
        )
        return 0.5 * (p_b - p_a).cross(p_c - p_a).norm()

    def vertex_dual_area(self, v: Vertex) -> Float64:
        """A third of the area of the faces around a vertex.

        Args:
            v: The vertex.

        Returns:
            Its barycentric dual area.
        """
        var area = 0.0
        for f in self._mesh.adjacent_faces(v):
            area += self.face_area(f)
        return area / 3.0

    def corner_angle(self, c: Corner) -> Float64:
        """A corner's angle.

        Args:
            c: The corner (of a triangle).

        Returns:
            Its angle, in radians.
        """
        var he = self._mesh.halfedge(c)
        var p_a = self._p(self._mesh.vertex(he))
        he = self._mesh.next(he)
        var p_b = self._p(self._mesh.vertex(he))
        he = self._mesh.next(he)
        var p_c = self._p(self._mesh.vertex(he))
        debug_assert[assert_mode="safe"](
            self._mesh.next(he) == self._mesh.halfedge(c),
            "corner_angle: faces must be triangular",
        )
        var q = (p_b - p_a).unit().dot((p_c - p_a).unit())
        return acos(clamp(q, -1.0, 1.0))

    def halfedge_cotan_weight(self, h: Halfedge) -> Float64:
        """Half the cotangent of the angle opposite a halfedge.

        Args:
            h: The halfedge.

        Returns:
            Its cotan weight, zero if it is exterior.
        """
        if not self._mesh.is_interior(h):
            return 0.0
        var he = h
        var p_b = self._p(self._mesh.vertex(he))
        he = self._mesh.next(he)
        var p_c = self._p(self._mesh.vertex(he))
        he = self._mesh.next(he)
        var p_a = self._p(self._mesh.vertex(he))
        debug_assert[assert_mode="safe"](
            self._mesh.next(he) == h,
            "halfedge_cotan_weight: faces must be triangular",
        )
        var vec_r = p_b - p_a
        var vec_l = p_c - p_a
        var cot = vec_r.dot(vec_l) / vec_r.cross(vec_l).norm()
        return cot / 2

    def edge_cotan_weight(self, e: Edge) -> Float64:
        """The sum of an edge's halfedge cotan weights.

        Args:
            e: The edge.

        Returns:
            Its cotan weight.
        """
        var s = 0.0
        for h in self._mesh.adjacent_interior_halfedges(e):
            s += self.halfedge_cotan_weight(h)
        return s

    def face_normal(self, f: Face) -> Vector3:
        """A face's unit normal (as `face_normals()` computes it).

        Args:
            f: The face.

        Returns:
            Its normal.
        """
        var s = Vector3.zero()
        for he_f in self._mesh.adjacent_halfedges(f):
            var he = he_f
            var p_a = self._p(self._mesh.vertex(he))
            he = self._mesh.next(he)
            var p_b = self._p(self._mesh.vertex(he))
            he = self._mesh.next(he)
            var p_c = self._p(self._mesh.vertex(he))
            s += (p_b - p_a).cross(p_c - p_a)
            if self._mesh.next(he) == he_f:
                break
        return s.unit()

    def halfedge_vector(self, h: Halfedge) -> Vector3:
        """A halfedge as a vector, from its tail to its tip.

        Args:
            h: The halfedge.

        Returns:
            The vector.
        """
        return self._p(self._mesh.tip_vertex(h)) - self._p(
            self._mesh.tail_vertex(h)
        )

    def edge_dihedral_angle(self, e: Edge) -> Float64:
        """The signed angle between the normals of the faces at an edge.

        Args:
            e: The edge.

        Returns:
            Its dihedral angle, zero on the boundary.
        """
        if self._mesh.is_boundary(e):
            return 0.0
        var he = self._mesh.halfedge(e)
        var n1 = self.face_normal(self._mesh.face(he))
        var n2 = self.face_normal(self._mesh.face(self._mesh.twin(he)))
        var p_tail = self._p(self._mesh.vertex(he))
        var p_tip = self._p(self._mesh.vertex(self._mesh.next(he)))
        var edge_dir = (p_tip - p_tail).unit()
        return atan2(edge_dir.dot(n1.cross(n2)), n1.dot(n2))

    def vertex_mean_curvature(self, v: Vertex) -> Float64:
        """A vertex's integrated mean curvature (Steiner approximation).

        Args:
            v: The vertex.

        Returns:
            Its mean curvature.
        """
        var mean = 0.0
        for he in self._mesh.outgoing_halfedges(v):
            var e = self._mesh.edge(he)
            var length = self.edge_length(e)
            var alpha = self.edge_dihedral_angle(e)
            mean += alpha * length / 2.0
        return mean / 2.0

    def vertex_gaussian_curvature(self, v: Vertex) -> Float64:
        """A vertex's angle defect, zero at the boundary.

        Args:
            v: The vertex.

        Returns:
            Its Gaussian curvature.
        """
        if self._mesh.is_boundary(v):
            return 0.0
        var k = 2.0 * PI
        for c in self._mesh.adjacent_corners(v):
            k -= self.corner_angle(c)
        return k

    def _principal_curvature[maximum: Bool](self, v: Vertex) -> Float64:
        var a = self.vertex_dual_area(v)
        var h = self.vertex_mean_curvature(v) / a
        var k = self.vertex_gaussian_curvature(v) / a
        var d = h * h - k
        var c = sqrt(d if 0.0 < d else 0.0)
        var k1 = h - c
        var k2 = h + c
        comptime if maximum:
            return k2 if k1 < k2 else k1
        else:
            return k2 if k2 < k1 else k1

    def vertex_min_principal_curvature(self, v: Vertex) -> Float64:
        """A vertex's smaller pointwise principal curvature.

        Args:
            v: The vertex.

        Returns:
            The curvature.
        """
        return self._principal_curvature[False](v)

    def vertex_max_principal_curvature(self, v: Vertex) -> Float64:
        """A vertex's larger pointwise principal curvature.

        Args:
            v: The vertex.

        Returns:
            The curvature.
        """
        return self._principal_curvature[True](v)

    def vertex_dual_mean_curvature_normal(self, v: Vertex) -> Vector3:
        """Half the cotan Laplacian of the positions at a vertex.

        Args:
            v: The vertex.

        Returns:
            Its mean curvature normal.
        """
        var hn = Vector3.zero()
        var p = self._p(v)
        for he in self._mesh.outgoing_halfedges(v):
            var w = self.edge_cotan_weight(self._mesh.edge(he))
            hn += w * (p - self._p(self._mesh.tip_vertex(he))) / 2.0
        return hn
