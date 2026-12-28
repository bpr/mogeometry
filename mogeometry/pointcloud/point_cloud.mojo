# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/pointcloud/
# point_cloud.h, point_cloud.ipp, point_cloud_element_types.h and .ipp, and
# src/pointcloud/point_cloud.cpp (commit 019669d, MIT License, Copyright (c)
# 2017-2019 Nicholas Sharp and the geometry-central contributors); see
# NOTICE.
# ===----------------------------------------------------------------------=== #
"""Defines a point cloud: a set of points, with data stored on them.

A `PointCloud` is only its points, numbered `0 ..< n_points()`; their
positions and everything computed from them live in a geometry
(`PointPositionGeometry`). Points are `Point` handles, and
`PointData[T]` stores a value per point, as `VertexData[T]` does on a
mesh.

*Differences from geometry-central:* its `PointCloud` has the
scaffolding of mutation (new points, deletion, `compress()`), unfinished
and not public ("inserting/deleting points has not actually been fleshed
out and tested"); it is left out, so a cloud is always compressed and
its tag never changes. Debug builds tag points with their cloud, as
meshes tag their elements; a cloud's id is a hash of its size, so two
clouds of one size share it. `printStatistics()` is not ported; a cloud
prints as `PointCloud(N points)`.

Points are numbered in the order given, as geometry-central numbers
them. `reorder_points` sorts positions along a Z-order curve first
(`ElementOrder.SPATIAL`), so that points near each other are near each
other in memory, which a random cloud's order is not (not in
geometry-central). On 200,000 random points the cloud's stages took
about half as long (`docs/plan.md`, Performance experiments). It is
never done unless asked for, since point indices are visible, and it
changes more than the numbering: the tufted cover glues its triangles in
point order, so the cover and its Laplacian, mass, and heat method
differ (each is still the tufted construction of the same local
triangulations); ties between neighbors at equal distances may also
break otherwise. `read_point_cloud` and `SampledCloud.reorder` take an
order too.

Examples:

```mojo
var cloud = PointCloud(100)
var heights = PointData[Float64](cloud, 0.0)
for p in cloud.points():
    heights[p] = Float64(p.index())
```
"""

from mogeometry.errors import GeometryError
from mogeometry.utilities.element import (
    ElementHandle,
    ElementKind,
    ElementMesh,
    MESH_CHECKS,
    MeshTag,
)
from mogeometry.surface.element_order import ElementOrder, _morton_order
from mogeometry.utilities.mesh_data import MeshData
from mogeometry.utilities.vector3 import Vector3

comptime Point = ElementHandle[ElementKind.POINT]
"""A point of a point cloud."""

comptime PointData[ValueType: Copyable & Deinitable] = MeshData[
    Point, ValueType
]
"""A value of type `ValueType` on each point of a point cloud.

Parameters:
    ValueType: The value type.
"""


struct PointRange(Copyable, Iterator):
    """Iterates over the points of a cloud, in index order."""

    comptime Element = Point
    """Yields points."""

    var _i: Int
    """The next index."""
    var _end: Int
    """The number of points."""
    var _tag: Int
    """The cloud's tag."""

    def __init__(out self, end: Int, tag: Int):
        """Initializes the range of indices `0 ..< end`.

        Args:
            end: The number of points.
            tag: The cloud's tag, which the points carry.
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

    def __next__(mut self) raises StopIteration -> Point:
        """Returns the next point.

        Returns:
            Its handle.

        Raises:
            GeometryError: StopIteration: After the last one.
        """
        if self._i >= self._end:
            raise StopIteration()
        self._i += 1
        return Point(index=self._i - 1, tag=self._tag)


struct PointCloud(Copyable, ElementMesh, Movable, Writable):
    """Holds the points of a point cloud.

    This is geometry-central's `PointCloud`.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _n_points: Int
    """The number of points."""
    var _tag: Int
    """The cloud's tag (`MeshTag`), which its points carry in debug
    builds."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, n_points: Int) raises GeometryError:
        """Creates a cloud of `n_points` points.

        Args:
            n_points: The number of points.

        Raises:
            GeometryError: If `n_points` is negative.
        """
        if n_points < 0:
            raise GeometryError(
                .value, t"PointCloud: negative number of points {n_points}"
            )
        self._n_points = n_points
        # FNV-1a over the count's eight bytes, as meshes hash their faces
        var h: UInt64 = 0xCBF29CE484222325
        var u = UInt64(n_points)
        for k in range(8):
            h = (h ^ ((u >> UInt64(8 * k)) & 0xFF)) * 0x100000001B3
        self._tag = MeshTag.make(MeshTag.id_from_hash(h), 0)

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def element_capacity(self, kind: Int) -> Int:
        """Returns the number of points for `ElementKind.POINT`, else 0.

        Args:
            kind: An `ElementKind` value.

        Returns:
            The capacity.
        """
        return self._n_points if kind == ElementKind.POINT else 0

    def mesh_tag(self) -> Int:
        """Returns the cloud's tag, which its points carry in debug builds.

        Returns:
            The tag.
        """
        return self._tag

    def mesh_generation(self) -> Int:
        """Returns 0: a cloud is never renumbered.

        Returns:
            0.
        """
        return 0

    def renumbering(
        self, kind: Int, generation: Int
    ) raises GeometryError -> List[Int]:
        """Raises: a cloud is never renumbered.

        Args:
            kind: An `ElementKind` value.
            generation: A generation.

        Returns:
            Nothing; it always raises.

        Raises:
            GeometryError: Always.
        """
        raise GeometryError(
            .state, "PointCloud: a point cloud is never renumbered"
        )

    def has_element(self, kind: Int, index: Int) -> Bool:
        """Returns whether an index is a point (clouds have no other kind).

        Args:
            kind: An `ElementKind` value.
            index: An index.

        Returns:
            True for a point index in range.
        """
        return kind == ElementKind.POINT and 0 <= index < self._n_points

    def write_to(self, mut writer: Some[Writer]):
        """Writes `PointCloud(N points)`.

        Args:
            writer: The writer.
        """
        writer.write("PointCloud(", self._n_points, " points)")

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def n_points(self) -> Int:
        """Returns the number of points.

        Returns:
            The count.
        """
        return self._n_points

    def n_points_capacity(self) -> Int:
        """Returns the number of points a `PointData` holds (the number of
        points: a cloud has no deleted points).

        Returns:
            The capacity.
        """
        return self._n_points

    def points(self) -> PointRange:
        """Returns every point, by index.

        Returns:
            An iterator over the points.
        """
        return PointRange(self._n_points, self._tag)

    def point(self, index: Int) -> Point:
        """Returns the point with an index.

        Args:
            index: The index, in `0 ..< n_points()`.

        Returns:
            Its handle.
        """
        debug_assert[assert_mode="safe"](
            0 <= index < self._n_points,
            "PointCloud.point: expected an index in [0, ",
            self._n_points,
            "), found ",
            index,
        )
        return Point(index=index, tag=self._tag)

    def owns(self, p: Point) -> Bool:
        """Returns whether a point handle can be used with this cloud: its
        index is in range and, in debug builds, it carries this cloud's tag
        or none.

        Args:
            p: The handle.

        Returns:
            True if the handle is valid here.
        """
        var ok = 0 <= p.index() < self._n_points
        comptime if MESH_CHECKS:
            ok = ok and (p.tag() == 0 or p.tag() == self._tag)
        return ok

    def point_indices(self) -> PointData[Int]:
        """Returns a dense index for each point (its index: a cloud is
        always compressed).

        Returns:
            The indices.
        """
        var out = PointData[Int](self, 0)
        for i in range(self._n_points):
            out[i] = i
        return out^

    def is_compressed(self) -> Bool:
        """Returns True: a cloud's points are always numbered densely.

        Returns:
            True.
        """
        return True

    def validate_connectivity(self) raises GeometryError:
        """Checks the cloud's counts (geometry-central's sanity check).

        Raises:
            GeometryError: If the count is negative.
        """
        if self._n_points < 0:
            raise GeometryError(.value, "PointCloud: negative point count")


def reorder_points(
    mut positions: List[Vector3], order: ElementOrder
) raises GeometryError -> List[Int]:
    """Renumbers points so that points near each other are near each other
    in memory.

    With `ElementOrder.SPATIAL` the positions are sorted along a Z-order
    (Morton) curve, quantized to 21 bits per axis in their bounding cube,
    stably (equal keys keep their order; a position that is not finite
    goes first), as `SimplePolygonMesh.reorder` sorts a mesh's vertices.
    Move any other per-point data with the result:
    `new_values[new_point[i]] = values[i]`.

    Args:
        positions: The positions, sorted in place.
        order: `ElementOrder.SPATIAL`, or `ElementOrder.INPUT` to change
            nothing.

    Returns:
        Each old point's new index.

    Raises:
        GeometryError: If the order is `ElementOrder.RCM`, which orders a mesh
            by its edges (a cloud has none).
    """
    var n = len(positions)
    if order == ElementOrder.RCM:
        raise GeometryError(
            .value,
            (
                "reorder_points: RCM orders a mesh by its edges and a point"
                " cloud has none; use ElementOrder.SPATIAL"
            ),
        )
    var new_point = List[Int](capacity=n)
    if order == ElementOrder.INPUT:
        for i in range(n):
            new_point.append(i)
        return new_point^
    var old_point = _morton_order(positions)
    new_point.resize(n, 0)
    var sorted = List[Vector3](capacity=n)
    for i in range(n):
        new_point[old_point[i]] = i
        sorted.append(positions[old_point[i]])
    positions = sorted^
    return new_point^


struct PointLists[ValueType: Copyable & Deinitable](Copyable, Movable, Sized):
    """A list of values on each point of a cloud, all stored in one array.

    `lists[p]` is point `p`'s values, a `Span` into the array (writable
    through a mutable `PointLists`). This is how a geometry stores each
    point's neighbors, their tangent coordinates, and the transport to
    them: geometry-central uses
    a `PointData<std::vector<T>>`, one allocation per point, which cost
    a fifth of the tangent coordinates' time on 200,000 points.

    Parameters:
        ValueType: The value type.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _start: List[Int]
    """Where each point's values start in `_values`, and one past the
    last point's end."""
    var _values: List[Self.ValueType]
    """Every point's values, point after point."""
    var _tag: Int
    """The cloud's tag, which the points carry in debug builds."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, cloud: PointCloud):
        """Creates an empty list on every point.

        Args:
            cloud: The cloud.
        """
        self._start = List[Int](length=cloud.n_points() + 1, fill=0)
        self._values = List[Self.ValueType]()
        self._tag = cloud.mesh_tag()

    def __init__(
        out self,
        cloud: PointCloud,
        var start: List[Int],
        var values: List[Self.ValueType],
    ) raises GeometryError:
        """Creates the lists from their values, point after point.

        Args:
            cloud: The cloud.
            start: Where each point's values start in `values`, then
                `len(values)`: point `i`'s are `values[start[i]:start[i +
                1]]`.
            values: Every point's values.

        Raises:
            GeometryError: If `start` does not have one entry per point and one
                more, does not start at 0, decreases, or does not end at
                `len(values)`.
        """
        var n = cloud.n_points()
        if len(start) != n + 1:
            raise GeometryError(
                .shape,
                (
                    t"PointLists: expected {n + 1} starts (one per point, and"
                    t" the end), found {len(start)}"
                ),
            )
        if start[0] != 0 or start[n] != len(values):
            raise GeometryError(
                .shape,
                (
                    "PointLists: the starts must run from 0 to the number of"
                    " values"
                ),
            )
        for i in range(n):
            if start[i + 1] < start[i]:
                raise GeometryError(
                    .shape, t"PointLists: the starts decrease at point {i}"
                )
        self._start = start^
        self._values = values^
        self._tag = cloud.mesh_tag()

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    @inline(.always)
    def __getitem__(
        ref self, p: Point
    ) -> Span[
        Self.ValueType,
        List[Self.ValueType]._InteriorOrigin[origin_of(self._values)],
    ]:
        """Returns a point's values.

        Args:
            p: The point.

        Returns:
            A view of its values.

        Preconditions:
            The point must carry the cloud's tag or none (checked in debug
            builds), and its index must be in range.
        """
        comptime if MESH_CHECKS:
            debug_assert[assert_mode="safe"](
                p.tag() == 0 or p.tag() == self._tag,
                "PointLists: expected a point with tag 0 or ",
                self._tag,
                ", found tag ",
                p.tag(),
                " (a point of another cloud)",
            )
        return self[p.index()]

    @inline(.always)
    def __getitem__(
        ref self, i: Int
    ) -> Span[
        Self.ValueType,
        List[Self.ValueType]._InteriorOrigin[origin_of(self._values)],
    ]:
        """Returns the values of the point with an index.

        Args:
            i: The point's index.

        Returns:
            A view of its values.

        Preconditions:
            The index must be in range.
        """
        debug_assert[assert_mode="safe"](
            0 <= i < len(self._start) - 1,
            "PointLists: expected a point index in [0, ",
            len(self._start) - 1,
            "), found ",
            i,
        )
        # SAFETY: `i` is a point's index (the precondition, checked above unless
        # assertions are off), and `_start` has one entry more than there are
        # points.
        var sp = self._start.unsafe_ptr()
        var begin = sp.unsafe_offset(i)[]
        return Span(self._values)[begin : sp.unsafe_offset(i + 1)[]]

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def __len__(self) -> Int:
        """Returns the number of points.

        Returns:
            The count.
        """
        return len(self._start) - 1

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def values(ref self) -> ref[self._values] List[Self.ValueType]:
        """Returns every point's values, point after point.

        Returns:
            A reference to the array.
        """
        return self._values

    def starts(self) -> ref[self._start] List[Int]:
        """Returns where each point's values start in `values()`, then the
        number of values.

        Returns:
            A reference to the starts.
        """
        return self._start
