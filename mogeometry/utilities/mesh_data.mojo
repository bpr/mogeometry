# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Follows geometry-central's include/geometrycentral/utilities/mesh_data.h
# and mesh_data.ipp (commit 019669d, MIT License, Copyright (c) 2017-2019
# Nicholas Sharp and the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Stores a value for every element of one kind of a mesh, indexed by
handle.

`MeshData[ElementType, ValueType]` holds a value of type `ValueType` for
every element of kind `ElementType` (a vertex, a face, ...) of a mesh,
read and written as `data[v]`. The aliases `VertexData[T]`,
`FaceData[T]`, ... are in `mogeometry.surface`.

A container holds no reference to its mesh (AGENTS.md, Architecture).
It records the mesh's tag (`MeshTag`) and generation, and after the mesh
changes, `data.sync(mesh)` brings it up to date: it grows the container
for new elements and, if the mesh was compressed, moves each value to
its element's new index. In debug builds, `data[e]` checks that `e`
carries the same tag, so a handle from another mesh, or a container not
synced since the mesh was compressed, stops the program instead of
reading the wrong value.

*Differences from geometry-central:*

- No callbacks: geometry-central's containers register with their mesh,
  which resizes and permutes them as it changes. Here growth and
  renumbering wait for `sync()`, and a mesh keeps only its last few
  renumberings (`set_renumbering_history`), so a container must be
  synced before the mesh is compressed more times than that.
- The storage is a `List` (`raw()`), not an Eigen vector; there is no
  `to_vector`/`from_vector` (build from a `List` instead) and no
  `reinterpret_to`.
- A default value is always given (`VertexData[Float64](mesh, 0.0)`):
  Mojo has no `T()` for every `T`.
- No elementwise arithmetic operators (`A + B`, `A *= 2`) yet; loop over
  `raw()`.

Examples:

```mojo
var areas = FaceData[Float64](mesh, 0.0)
areas[f] = 1.5
print(areas[f])  # 1.5
mesh.flip(e)
areas.sync(mesh)  # grows or renumbers after mutations
```
"""

from mogeometry.utilities.element import (
    MESH_CHECKS,
    ElementMesh,
    MeshElement,
    MeshTag,
)


struct MeshData[ElementType: MeshElement, ValueType: Copyable & Deinitable](
    Copyable, Sized
):
    """Holds a value for each element of one kind of a mesh.

    Parameters:
        ElementType: The element handle type (`Vertex`, `Face`, ...).
        ValueType: The value type.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _data: List[Self.ValueType]
    """The values, by element index."""
    var _default: Self.ValueType
    """The value new elements get when `sync()` grows the container."""
    var _tag: Int
    """The tag of the mesh (and generation) the container matches."""
    var _generation: Int
    """The generation of the mesh the container matches (the tag holds
    it only modulo 128)."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, mesh: Some[ElementMesh], default: Self.ValueType):
        """Creates a container with every value set to `default`.

        Args:
            mesh: The mesh whose elements the values belong to.
            default: The initial value, also given to elements added later.
        """
        self._data = List[Self.ValueType](
            length=mesh.element_capacity(Self.ElementType.KIND), fill=default
        )
        self._default = Self.ValueType(copy=default)
        self._tag = mesh.mesh_tag()
        self._generation = mesh.mesh_generation()

    def __init__(
        out self,
        mesh: Some[ElementMesh],
        var values: List[Self.ValueType],
        default: Self.ValueType,
    ) raises:
        """Creates a container holding `values`, one per element index.

        Args:
            mesh: The mesh whose elements the values belong to.
            values: The values, by element index.
            default: The value given to elements added later.

        Raises:
            Error: If `values` does not have one value per element index.
        """
        var n = mesh.element_capacity(Self.ElementType.KIND)
        if len(values) != n:
            raise Error(
                String(
                    "MeshData: ", len(values), " values for ", n, " elements"
                )
            )
        self._data = values^
        self._default = Self.ValueType(copy=default)
        self._tag = mesh.mesh_tag()
        self._generation = mesh.mesh_generation()

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    @always_inline
    def __getitem__(
        ref self, e: Self.ElementType
    ) -> ref[self._data] Self.ValueType:
        """Returns the value of an element.

        Args:
            e: The element's handle.

        Returns:
            A reference to its value.

        Preconditions:
            The handle must carry the container's mesh tag or none (checked
            in debug builds), and its index must be in range.
        """
        comptime if MESH_CHECKS:
            debug_assert[assert_mode="safe"](
                e.tag() == 0 or e.tag() == self._tag,
                "MeshData: expected a handle with tag 0 or ",
                self._tag,
                ", found tag ",
                e.tag(),
                " (a handle from another mesh, or the container was not",
                " synced after the mesh was compressed)",
            )
        var i = e.index()
        debug_assert[assert_mode="safe"](
            0 <= i < len(self._data),
            "MeshData: expected an element index in [0, ",
            len(self._data),
            "), found ",
            i,
        )
        return self._data.unsafe_ptr()[unsafe_offset=i]

    @always_inline
    def __getitem__(ref self, i: Int) -> ref[self._data] Self.ValueType:
        """Returns the value at an element index.

        Args:
            i: The element's index.

        Returns:
            A reference to its value.

        Preconditions:
            The index must be in range.
        """
        debug_assert[assert_mode="safe"](
            0 <= i < len(self._data),
            "MeshData: expected an element index in [0, ",
            len(self._data),
            "), found ",
            i,
        )
        return self._data.unsafe_ptr()[unsafe_offset=i]

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def __len__(self) -> Int:
        """Returns the number of values (the mesh's capacity for
        `ElementType`, which is its element count unless it has deleted
        elements).

        Returns:
            The number of values.
        """
        return len(self._data)

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def raw(ref self) -> ref[self._data] List[Self.ValueType]:
        """Returns the values, by element index.

        Returns:
            A reference to the list of values.
        """
        return self._data

    def fill(mut self, value: Self.ValueType):
        """Sets every value.

        Args:
            value: The value.
        """
        for i in range(len(self._data)):
            self._data[i] = Self.ValueType(copy=value)

    def default(self) -> Self.ValueType:
        """Returns the value elements added to the mesh get.

        Returns:
            A copy of the default value.
        """
        return Self.ValueType(copy=self._default)

    def set_default(mut self, value: Self.ValueType):
        """Sets the value elements added to the mesh get.

        Args:
            value: The new default.
        """
        self._default = Self.ValueType(copy=value)

    def mesh_tag(self) -> Int:
        """Returns the tag of the mesh the container matches.

        Returns:
            The tag (`MeshTag`).
        """
        return self._tag

    def sync(mut self, mesh: Some[ElementMesh]) raises:
        """Brings the container up to date with its mesh: applies the
        renumberings of each `compress()` since it was last synced (a
        value follows its element to its new index; values of deleted
        elements are dropped), then resizes it to the mesh's capacity,
        filling new entries with the default value.

        Args:
            mesh: The mesh the container was built on, or a copy of it.

        Raises:
            Error: If `mesh` is a different mesh, is a copy from before
                compressions the container has seen, or was compressed
                more times since the last sync than it keeps renumberings
                for.
        """
        if MeshTag.id_of(mesh.mesh_tag()) != MeshTag.id_of(self._tag):
            raise Error(
                "MeshData.sync: not the mesh this container was built on"
            )
        var target = mesh.mesh_generation()
        if target < self._generation:
            raise Error(
                String(
                    "MeshData.sync: the container is at generation ",
                    self._generation,
                    " but the mesh at ",
                    target,
                    " (a copy from before a compress?)",
                )
            )
        while self._generation < target:
            var old_to = mesh.renumbering(
                Self.ElementType.KIND, self._generation + 1
            )
            var moved = List[Self.ValueType](capacity=len(old_to))
            for old in old_to:
                if old < len(self._data):
                    moved.append(Self.ValueType(copy=self._data[old]))
                else:
                    moved.append(Self.ValueType(copy=self._default))
            self._data = moved^
            self._generation += 1
        self._tag = mesh.mesh_tag()
        var n = mesh.element_capacity(Self.ElementType.KIND)
        if len(self._data) > n:
            self._data.resize(n, Self.ValueType(copy=self._default))
        while len(self._data) < n:
            self._data.append(Self.ValueType(copy=self._default))
