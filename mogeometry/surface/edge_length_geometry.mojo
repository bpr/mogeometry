# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# edge_length_geometry.h and .ipp, and src/surface/edge_length_geometry.cpp
# (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and
# the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Defines an intrinsic geometry given by the length of each edge of a
triangle mesh.

`EdgeLengthGeometry` owns its mesh and computes every `IntrinsicGeometry`
quantity from the lengths. The immediates (`face_area(f)`,
`corner_angle(c)`, ...) compute one value from the lengths, without the
cache.

*Differences from geometry-central:* see `base_geometry_interface`; the
geometry owns its mesh, and geometry-central's `copy()` and
`reinterpret_to` are replaced by Mojo's copy initializer
(`geom.copy()`, which keeps the computed quantities).

Examples:

```mojo
var geom = EdgeLengthGeometry(mesh^, lengths^)
geom.require[Quantity.CORNER_ANGLES]()
var theta = geom.corner_angles()[c]
geom.edge_lengths_mut()[e] = 2.0     # the quantities are now stale
geom.require[Quantity.FACE_AREAS]()  # refreshes, then computes
```
"""

from std.math import acos, sqrt

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import (
    GeometryCache,
    GeometryLevel,
    Quantity,
    unsafe_widen,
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
    """Represents a triangle mesh with a length for each edge:
    geometry-central's `EdgeLengthGeometry`.

    It conforms to `IntrinsicGeometry`; the edge lengths are its input.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _mesh: ManifoldSurfaceMesh
    """The mesh."""
    var _c: GeometryCache
    """The computed quantities; the input lengths are `edge_lengths`."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, var mesh: ManifoldSurfaceMesh):
        """Creates a geometry whose edges all have length zero (set them
        with `edge_lengths_mut()`).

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
    ) raises GeometryError:
        """Creates a geometry with the given edge lengths.

        Args:
            mesh: The mesh.
            edge_lengths: The length of each edge (a container built on
                `mesh` or a copy of it).

        Raises:
            GeometryError: If `edge_lengths` belongs to another mesh.
        """
        edge_lengths.sync(mesh)
        self._c = GeometryCache(mesh.modification_tick())
        self._mesh = mesh^
        self._init_input(edge_lengths^)

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def mesh[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] ManifoldSurfaceMesh:
        """Returns the mesh.

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to it.
        """
        return unsafe_widen[origin](self._mesh)

    def _cache(ref self) -> ref[self] GeometryCache:
        """Returns the stored quantities.

        Returns:
            A reference to the cache.
        """
        # SAFETY: `self._c` is a field of `self`, so it lives as long as `self`
        # does.
        return Pointer(to=self._c).unsafe_origin_cast[origin_of(self)]()[]

    def _sync_input(mut self) raises GeometryError:
        """Syncs the edge lengths to the mesh.

        Raises:
            GeometryError: If `MeshData.sync()` does.
        """
        # SAFETY: `_init_input()`, which every constructor calls, stores the
        # input, and `refresh()` and `purge()` never drop it.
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

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    # The mesh and the input.

    def mesh_mut(mut self) -> ref[self._mesh] ManifoldSurfaceMesh:
        """Returns the mesh, to mutate.

        The next `require()` or `refresh()` syncs the edge lengths and
        recomputes the required quantities; give new edges their lengths
        with `edge_lengths_mut()` first.

        Returns:
            A mutable reference to it.
        """
        return self._mesh

    def edge_lengths_mut(
        mut self,
    ) raises GeometryError -> ref[self] EdgeData[Float64]:
        """Returns the edge lengths, to change.

        Syncs them to the mesh first (new edges get length zero), and
        marks the computed quantities stale.

        Returns:
            A mutable reference to the lengths.

        Raises:
            GeometryError: If `MeshData.sync()` does.
        """
        # SAFETY: `_init_input()`, which every constructor calls, stores the
        # input, and `refresh()` and `purge()` never drop it. `self._c` is a
        # field of `self`, so the reference may have its origin.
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

    # Immediates.

    def face_area(self, f: Face) -> Float64:
        """Returns a face's area from its edge lengths (Heron's formula).

        Args:
            f: The face (a triangle).

        Returns:
            Its area.

        Preconditions:
            The face must be a triangle.
        """
        var he = self._mesh.halfedge(f)
        var a = self._length(he)
        he = self._mesh.next(he)
        var b = self._length(he)
        he = self._mesh.next(he)
        var c = self._length(he)
        debug_assert[assert_mode="safe"](
            self._mesh.next(he) == self._mesh.halfedge(f),
            "face_area: expected a triangle, found a face of another degree",
        )
        var s = (a + b + c) / 2.0
        var arg = s * (s - a) * (s - b) * (s - c)
        return sqrt(arg if 0.0 < arg else 0.0)

    def vertex_dual_area(self, v: Vertex) -> Float64:
        """Returns a third of the area of the faces around a vertex.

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
        """Returns a corner's angle from the edge lengths.

        Args:
            c: The corner (of a triangle).

        Returns:
            Its angle, in radians.

        Preconditions:
            The corner's face must be a triangle.
        """
        var he_a = self._mesh.halfedge(c)
        var he_opp = self._mesh.next(he_a)
        var he_b = self._mesh.next(he_opp)
        debug_assert[assert_mode="safe"](
            self._mesh.next(he_b) == he_a,
            "corner_angle: expected a triangle, found a face of another degree",
        )
        var l_opp = self._length(he_opp)
        var l_a = self._length(he_a)
        var l_b = self._length(he_b)
        var q = (l_a * l_a + l_b * l_b - l_opp * l_opp) / (2.0 * l_a * l_b)
        return acos(clamp(q, -1.0, 1.0))

    def halfedge_cotan_weight(self, h: Halfedge) -> Float64:
        """Returns half the cotangent of the angle opposite a halfedge.

        Args:
            h: The halfedge.

        Returns:
            Its cotan weight, zero if it is exterior.

        Preconditions:
            An interior halfedge's face must be a triangle.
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
            he == h,
            (
                "halfedge_cotan_weight: expected a triangle, found a face of"
                " another degree"
            ),
        )
        var area = self.face_area(self._mesh.face(he))
        var cot = (-l_ij * l_ij + l_jk * l_jk + l_ki * l_ki) / (4.0 * area)
        return cot / 2

    def edge_cotan_weight(self, e: Edge) -> Float64:
        """Returns the sum of an edge's halfedge cotan weights.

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
        """Returns a vertex's angle defect, zero at the boundary.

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
        """Returns the radius of a face's circumscribed circle.

        Args:
            f: The face (a triangle).

        Returns:
            Its circumradius.

        Preconditions:
            The face must be a triangle.
        """
        var he = self._mesh.halfedge(f)
        var a = self._length(he)
        he = self._mesh.next(he)
        var b = self._length(he)
        he = self._mesh.next(he)
        var c = self._length(he)
        return a * b * c / (4.0 * self.face_area(f))

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _init_input(mut self, var lengths: EdgeData[Float64]):
        """Stores the input lengths as a computed, required quantity."""
        self._c.edge_lengths = lengths^
        self._c.computed |= UInt64(1) << UInt64(Quantity.EDGE_LENGTHS)
        self._c.counts[Quantity.EDGE_LENGTHS] = 1

    @inline(.always)
    def _length(self, h: Halfedge) -> Float64:
        """Returns the length of a halfedge's edge."""
        # SAFETY: The constructors store the input (`_init_input()`), and
        # nothing drops it.
        return self._c.edge_lengths.unsafe_value()[self._mesh.edge(h)]
