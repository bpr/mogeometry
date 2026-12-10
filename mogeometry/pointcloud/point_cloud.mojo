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

Examples:

```mojo
var cloud = PointCloud(100)
var heights = PointData[Float64](cloud, 0.0)
for p in cloud.points():
    heights[p] = Float64(p.index())
```
"""

from mogeometry.utilities.element import (
    ElementHandle,
    ElementKind,
    ElementMesh,
    MESH_CHECKS,
    MeshTag,
)
from mogeometry.utilities.mesh_data import MeshData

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
        return Self(copy=self)

    def __next__(mut self) raises StopIteration -> Point:
        """Returns the next point.

        Returns:
            Its handle.

        Raises:
            StopIteration: After the last one.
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

    def __init__(out self, n_points: Int) raises:
        """Creates a cloud of `n_points` points.

        Args:
            n_points: The number of points.

        Raises:
            Error: If `n_points` is negative.
        """
        if n_points < 0:
            raise Error(
                String("PointCloud: negative number of points ", n_points)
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

    def renumbering(self, kind: Int, generation: Int) raises -> List[Int]:
        """Raises: a cloud is never renumbered.

        Args:
            kind: An `ElementKind` value.
            generation: A generation.

        Returns:
            Nothing; it always raises.

        Raises:
            Error: Always.
        """
        raise Error("PointCloud: a point cloud is never renumbered")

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

    def validate_connectivity(self) raises:
        """Checks the cloud's counts (geometry-central's sanity check).

        Raises:
            Error: If the count is negative.
        """
        if self._n_points < 0:
            raise Error("PointCloud: negative point count")
