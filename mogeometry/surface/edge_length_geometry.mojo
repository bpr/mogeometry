# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# edge_length_geometry.h and .ipp, and src/surface/edge_length_geometry.cpp
# (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and
# the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""
Geometry from edge lengths (`mogeometry.surface.edge_length_geometry`)
=====================================================================
`EdgeLengthGeometry`, an intrinsic geometry given by the length of each
edge of a triangle mesh it owns: every `IntrinsicGeometry` quantity is
computed from the lengths.

```mojo
var geom = EdgeLengthGeometry(mesh^, lengths^)
geom.require[Quantity.CORNER_ANGLES]()
var theta = geom.corner_angles()[c]
geom.edge_lengths_mut()[e] = 2.0     # the quantities are now stale
geom.require[Quantity.FACE_AREAS]()  # refreshes, then computes
```

The immediates (`face_area(f)`, `corner_angle(c)`, ...) compute one
value from the lengths, without the cache.

Differences from geometry-central: see `base_geometry_interface`; the
geometry owns its mesh, and `copy()` and `reinterpretTo` are replaced by
Mojo's `copy()` (which keeps the computed quantities).
"""

from std.math import acos, sqrt

from mogeometry.surface.base_geometry_interface import (
    GeometryCache,
    GeometryLevel,
    Quantity,
    widen,
)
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
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.utilities.utilities import PI, clamp


struct EdgeLengthGeometry(IntrinsicGeometry):
    """A triangle mesh with a length for each edge: geometry-central's
    `EdgeLengthGeometry`."""

    var _mesh: ManifoldSurfaceMesh
    """The mesh."""
    var _c: GeometryCache
    """The computed quantities; the input lengths are `edge_lengths`."""

    def __init__(out self, var mesh: ManifoldSurfaceMesh):
        """A geometry whose edges all have length zero (set them with
        `edge_lengths_mut()`).

        Args:
            mesh: The mesh.
        """
        var lengths = EdgeData[Float64](mesh, 0.0)
        self._c = GeometryCache(mesh.modification_tick())
        self._mesh = mesh^
        self._init_input(lengths^)

    def __init__(
        out self,
        var mesh: ManifoldSurfaceMesh,
        var edge_lengths: EdgeData[Float64],
    ) raises:
        """A geometry with the given edge lengths.

        Args:
            mesh: The mesh.
            edge_lengths: The length of each edge (a container built on
                `mesh` or a copy of it).

        Raises:
            If `edge_lengths` belongs to another mesh.
        """
        edge_lengths.sync(mesh)
        self._c = GeometryCache(mesh.modification_tick())
        self._mesh = mesh^
        self._init_input(edge_lengths^)

    def _init_input(mut self, var lengths: EdgeData[Float64]):
        self._c.edge_lengths = lengths^
        self._c.computed |= UInt64(1) << UInt64(Quantity.EDGE_LENGTHS)
        self._c.counts[Quantity.EDGE_LENGTHS] = 1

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
        the edge lengths and recomputes the required quantities; give new
        edges their lengths with `edge_lengths_mut()` first.

        Returns:
            A mutable reference to it.
        """
        return self._mesh

    def edge_lengths_mut(mut self) raises -> ref[self] EdgeData[Float64]:
        """The edge lengths, to change. Syncs them to the mesh first (new
        edges get length zero), and marks the computed quantities stale.

        Returns:
            A mutable reference to the lengths.

        Raises:
            If `MeshData.sync` does.
        """
        self._c.edge_lengths.unsafe_value().sync(self._mesh)
        self._c.input_changed = True
        return Pointer(
            to=self._c.edge_lengths.unsafe_value()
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
        """Syncs the edge lengths to the mesh.

        Raises:
            If `MeshData.sync` does.
        """
        self._c.edge_lengths.unsafe_value().sync(self._mesh)

    def _compute[q: Int](mut self) raises:
        """Computes quantity `q` from the edge lengths.

        Parameters:
            q: The quantity.

        Raises:
            If a face is not a triangle.
        """
        self._compute_intrinsic[q]()

    @staticmethod
    def _input() -> Int:
        """The input, `Quantity.EDGE_LENGTHS`.

        Returns:
            The quantity.
        """
        return Quantity.EDGE_LENGTHS

    @staticmethod
    def _level() -> Int:
        """`GeometryLevel.INTRINSIC`.

        Returns:
            The level.
        """
        return GeometryLevel.INTRINSIC

    @staticmethod
    def _dependencies(q: Int) -> UInt64:
        """The intrinsic dependencies (`intrinsic_dependencies`).

        Args:
            q: The quantity.

        Returns:
            Their bit mask.
        """
        return intrinsic_dependencies(q)

    # === Immediates

    @always_inline
    def _length(self, h: Halfedge) -> Float64:
        return self._c.edge_lengths.unsafe_value()[self._mesh.edge(h)]

    def face_area(self, f: Face) -> Float64:
        """A face's area from its edge lengths (Heron's formula).

        Args:
            f: The face (a triangle).

        Returns:
            Its area.
        """
        var he = self._mesh.halfedge(f)
        var a = self._length(he)
        he = self._mesh.next(he)
        var b = self._length(he)
        he = self._mesh.next(he)
        var c = self._length(he)
        debug_assert[assert_mode="safe"](
            self._mesh.next(he) == self._mesh.halfedge(f),
            "face_area: faces must be triangular",
        )
        var s = (a + b + c) / 2.0
        var arg = s * (s - a) * (s - b) * (s - c)
        return sqrt(arg if 0.0 < arg else 0.0)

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
        """A corner's angle from the edge lengths.

        Args:
            c: The corner (of a triangle).

        Returns:
            Its angle, in radians.
        """
        var he_a = self._mesh.halfedge(c)
        var he_opp = self._mesh.next(he_a)
        var he_b = self._mesh.next(he_opp)
        debug_assert[assert_mode="safe"](
            self._mesh.next(he_b) == he_a,
            "corner_angle: faces must be triangular",
        )
        var l_opp = self._length(he_opp)
        var l_a = self._length(he_a)
        var l_b = self._length(he_b)
        var q = (l_a * l_a + l_b * l_b - l_opp * l_opp) / (2.0 * l_a * l_b)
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
        var l_ij = self._length(he)
        he = self._mesh.next(he)
        var l_jk = self._length(he)
        he = self._mesh.next(he)
        var l_ki = self._length(he)
        he = self._mesh.next(he)
        debug_assert[assert_mode="safe"](
            he == h, "halfedge_cotan_weight: faces must be triangular"
        )
        var area = self.face_area(self._mesh.face(he))
        var cot = (-l_ij * l_ij + l_jk * l_jk + l_ki * l_ki) / (4.0 * area)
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

    def face_circumradius(self, f: Face) -> Float64:
        """The radius of a face's circumscribed circle.

        Args:
            f: The face (a triangle).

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
