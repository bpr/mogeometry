# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Follows geometry-central's include/geometrycentral/utilities/element.h and
# element.ipp (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas
# Sharp and the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Defines the element handles, the typed indices of a mesh's elements.

`ElementHandle[kind]` is the handle type behind `Vertex`, `Halfedge`,
`Corner`, `Edge`, `Face`, `BoundaryLoop`, and a point cloud's `Point`:
the index of an element in its mesh, as a distinct type per kind of
element. The mesh navigates (`mesh.next(h)`, `mesh.vertex(h)`); a handle
holds no reference to it.

Debug builds tag handles with their mesh. A mesh returns handles whose
`Int` carries, above the index, the mesh's id and generation (see
`MeshTag`), and its methods check the tag of every handle they are given:
a handle from another mesh, or from before a `compress()`, stops the
program with an assertion. `index()` masks the tag off. A handle made
from a plain integer (`Vertex(5)`) has no tag and is not checked. Built
with `-D ASSERT=none`, handles are plain indices and nothing is checked.

The module also holds the traits `MeshElement` (what `MeshData` needs of
a handle) and `ElementMesh` (what it needs of a mesh), and `MESH_INDEX`,
the integer type meshes store their connectivity in.

*Differences from geometry-central:*

- A handle is an index only; geometry-central's `Element` also holds a
  pointer to its mesh, and navigates itself (`he.twin().vertex()`). See
  AGENTS.md (Architecture) for why.
- `get_index()` is `index()`; the null handle `Vertex()` has index
  `INVALID_IND`, which is -1 (geometry-central's is the largest
  `size_t`), and prints as `v_-1`.

Examples:

```mojo
var v = Vertex(5)
print(v)  # v_5
print(v.index())  # 5
print(Vertex().is_valid())  # False
```
"""

from std.hash import Hasher
from std.sys import get_defined_string

from mogeometry.errors import GeometryError

comptime MESH_INDEX = DType.int32
"""The integer type meshes store connectivity in (handles are `Int`). One
constant for every mesh; `DType.int64` lifts the limit of 2^31 halfedges
at the cost of twice the memory traffic (AGENTS.md, Architecture)."""

comptime INVALID_IND = -1
"""The index of no element (the null handle's), also stored in
connectivity arrays where there is no element."""

comptime MESH_CHECKS = get_defined_string["ASSERT", "safe"]() != "none"
"""Whether handles carry mesh tags and meshes check them: true unless
built with `-D ASSERT=none`."""

comptime INDEX_BITS = 32 if MESH_INDEX == DType.int32 else 44
"""The low bits of a tagged handle that hold its index."""

comptime INDEX_MASK = (1 << INDEX_BITS) - 1
"""Masks a tagged handle down to its index."""

comptime GENERATION_BITS = 7
"""The bits of a tag that hold the mesh's generation (its `compress()`
count, modulo 128)."""

comptime ID_BITS = 63 - INDEX_BITS - GENERATION_BITS
"""The bits of a tag that hold the mesh's id."""


struct ElementKind:
    """Enumerates the kinds of mesh element, as `ElementHandle`'s parameter."""

    comptime VERTEX = 0
    """A vertex (`Vertex`)."""
    comptime HALFEDGE = 1
    """A halfedge (`Halfedge`)."""
    comptime CORNER = 2
    """A corner of a face (`Corner`): the halfedge's index, interior only."""
    comptime EDGE = 3
    """An edge (`Edge`)."""
    comptime FACE = 4
    """A face (`Face`), or a boundary loop seen as a face."""
    comptime BOUNDARY_LOOP = 5
    """A boundary loop (`BoundaryLoop`)."""
    comptime POINT = 6
    """A point of a point cloud (`Point`)."""

    @staticmethod
    def short_name(kind: Int) -> StaticString:
        """Returns the prefix a handle of a kind prints with (`v` for
        `v_12`).

        Args:
            kind: An `ElementKind` value.

        Returns:
            The short name geometry-central gives the kind.
        """
        if kind == ElementKind.VERTEX:
            return "v"
        if kind == ElementKind.HALFEDGE:
            return "he"
        if kind == ElementKind.CORNER:
            return "c"
        if kind == ElementKind.EDGE:
            return "e"
        if kind == ElementKind.FACE:
            return "f"
        if kind == ElementKind.POINT:
            return "p"
        return "bl"


struct MeshTag:
    """Packs a mesh's id and generation into a tag, as debug builds store
    them above a handle's index.

    A tag is `id | generation << ID_BITS`, nonzero for every mesh (ids
    start at 1), and 0 on a handle made from a plain integer. A mesh's id
    is a hash of the input it was built from, so a copy keeps it (a copy
    has the same elements); two meshes built from the same input share
    it, harmlessly.
    """

    @staticmethod
    def make(id: Int, generation: Int) -> Int:
        """Returns the tag of a mesh.

        Args:
            id: The mesh's id, in `1 .. 2^ID_BITS - 1`.
            generation: The number of times the mesh has been compressed.

        Returns:
            The tag.
        """
        return id | ((generation % (1 << GENERATION_BITS)) << ID_BITS)

    @staticmethod
    def id_of(tag: Int) -> Int:
        """Returns the id part of a tag.

        Args:
            tag: A tag (`make`).

        Returns:
            The mesh id it holds.
        """
        return tag & ((1 << ID_BITS) - 1)

    @staticmethod
    def id_from_hash(hash: UInt64) -> Int:
        """Returns a mesh id made from a hash of its input.

        Args:
            hash: Any 64-bit hash.

        Returns:
            An id in `1 .. 2^ID_BITS - 1` (never 0, the untagged value).
        """
        return Int(hash % UInt64((1 << ID_BITS) - 1)) + 1


trait MeshElement(Equatable, TrivialRegisterPassable):
    """Describes a handle that `MeshData` can index by: an element's index,
    its kind, and the tag of the mesh it came from."""

    comptime KIND: Int
    """The `ElementKind` of the handle."""

    def index(self) -> Int:
        """Returns the element's index in its mesh.

        Returns:
            The index, or `INVALID_IND`.
        """
        ...

    def tag(self) -> Int:
        """Returns the tag of the mesh the handle came from.

        Returns:
            The tag, or 0 if the handle is untagged (made from an integer,
            or any handle in a build with `-D ASSERT=none`).
        """
        ...


trait ElementMesh:
    """Describes a mesh that `MeshData` can be built on: how many elements
    of each kind it has room for, and its tag."""

    def element_capacity(self, kind: Int) -> Int:
        """Returns the number of elements of a kind a container must hold.

        Args:
            kind: An `ElementKind` value.

        Returns:
            The capacity (geometry-central's `element_capacity<E>`).
        """
        ...

    def mesh_tag(self) -> Int:
        """Returns the mesh's tag (`MeshTag`), which its handles carry in
        debug builds.

        Returns:
            The tag.
        """
        ...

    def mesh_generation(self) -> Int:
        """Returns how many times the mesh has been compressed (renumbered).

        Returns:
            The generation, 0 for a mesh never compressed.
        """
        ...

    def renumbering(
        self, kind: Int, generation: Int
    ) raises GeometryError -> List[Int]:
        """Returns how the compression that started a generation renumbered
        the elements of a kind.

        Args:
            kind: An `ElementKind` value.
            generation: The generation the compression started (1 for the
                first compression).

        Returns:
            For each new index, the old index of its element.

        Raises:
            GeometryError: If the mesh no longer keeps that renumbering.
        """
        ...

    def has_element(self, kind: Int, index: Int) -> Bool:
        """Returns whether an index holds an element of a kind: in range,
        not deleted, and for a corner, a halfedge in a face.

        Args:
            kind: An `ElementKind` value.
            index: An index below `element_capacity(kind)`, or any.

        Returns:
            True if the index is an element of the mesh (one its element
            iterators visit).
        """
        ...


def _check_element[
    kind: Int, //
](
    mesh: Some[ElementMesh], e: ElementHandle[kind], caller: StaticString
) raises GeometryError:
    """Raises unless a handle refers to an element of a mesh, naming the
    function `caller`: its index is in range and not a deleted element's and,
    in debug builds, it carries the mesh's tag or none.

    For handles whose dense index is used unchecked: a deleted element's is
    -1."""
    var ok = mesh.has_element(kind, e.index())
    comptime if MESH_CHECKS:
        ok = ok and (e.tag() == 0 or e.tag() == mesh.mesh_tag())
    if not ok:
        raise GeometryError(
            .index,
            (
                t"{caller}: there is no element {e} (its index is out of range,"
                t" or it was deleted or is another mesh's)"
            ),
        )


struct ElementHandle[kind: Int](
    Comparable, Hashable, MeshElement, TrivialRegisterPassable, Writable
):
    """Represents a mesh element by its index, with the mesh's tag above it
    in debug builds.

    Use the aliases `Vertex`, `Halfedge`, `Corner`, `Edge`, `Face`, and
    `BoundaryLoop` (`mogeometry.surface`). Handles compare, order, and
    hash by index, so handles from different meshes, or a tagged and an
    untagged one, compare equal when their indices are.

    Parameters:
        kind: The `ElementKind` of the element.
    """

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime KIND = Self.kind
    """The `ElementKind` of the handle."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _raw: Int
    """The index, with the mesh tag above `INDEX_BITS` in debug builds;
    negative for the null handle."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    @inline(.always)
    def __init__(out self):
        """Creates the null handle, which refers to no element."""
        self._raw = INVALID_IND

    @inline(.always)
    def __init__(out self, index: Int):
        """Creates an untagged handle to the element with an index.

        Args:
            index: The element's index in its mesh.
        """
        self._raw = index

    @inline(.always)
    def __init__(out self, *, index: Int, tag: Int):
        """Creates a handle carrying a mesh tag (in debug builds; the tag
        is dropped in builds with `-D ASSERT=none`).

        Args:
            index: The element's index, or `INVALID_IND`.
            tag: The mesh's tag.
        """
        comptime if MESH_CHECKS:
            self._raw = index | (tag << INDEX_BITS) if index >= 0 else index
        else:
            self._raw = index

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        """Returns whether two handles have equal indices.

        Args:
            other: The handle to compare with.

        Returns:
            True if both handles have the same index.
        """
        return self.index() == other.index()

    @inline(.always)
    def __ne__(self, other: Self) -> Bool:
        """Returns whether two handles have different indices.

        Args:
            other: The handle to compare with.

        Returns:
            True if the handles have different indices.
        """
        return self.index() != other.index()

    @inline(.always)
    def __lt__(self, other: Self) -> Bool:
        """Returns whether this handle comes before another, by index.

        Args:
            other: The handle to compare with.

        Returns:
            True if this handle's index is smaller.
        """
        return self.index() < other.index()

    @inline(.always)
    def __le__(self, other: Self) -> Bool:
        """Returns whether this handle comes before another or equals it,
        by index.

        Args:
            other: The handle to compare with.

        Returns:
            True if this handle's index is smaller or equal.
        """
        return self.index() <= other.index()

    @inline(.always)
    def __gt__(self, other: Self) -> Bool:
        """Returns whether this handle comes after another, by index.

        Args:
            other: The handle to compare with.

        Returns:
            True if this handle's index is larger.
        """
        return self.index() > other.index()

    @inline(.always)
    def __ge__(self, other: Self) -> Bool:
        """Returns whether this handle comes after another or equals it, by
        index.

        Args:
            other: The handle to compare with.

        Returns:
            True if this handle's index is larger or equal.
        """
        return self.index() >= other.index()

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def __hash__(self, mut hasher: Some[Hasher]):
        """Hashes the index.

        Args:
            hasher: The hasher to update.
        """
        self.index().__hash__(hasher)

    def write_to(self, mut writer: Some[Writer]):
        """Writes the handle as geometry-central prints it: the kind's
        short name and the index, `v_12` or `he_3`.

        Args:
            writer: The writer to write to.
        """
        writer.write(ElementKind.short_name(Self.kind), "_", self.index())

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    @inline(.always)
    def index(self) -> Int:
        """Returns the element's index in its mesh.

        Returns:
            The index, or `INVALID_IND` for the null handle.
        """
        comptime if MESH_CHECKS:
            return self._raw & INDEX_MASK if self._raw >= 0 else self._raw
        else:
            return self._raw

    @inline(.always)
    def tag(self) -> Int:
        """Returns the tag of the mesh the handle came from.

        Returns:
            The tag, or 0 if the handle is untagged.
        """
        comptime if MESH_CHECKS:
            return self._raw >> INDEX_BITS if self._raw >= 0 else 0
        else:
            return 0

    @inline(.always)
    def is_valid(self) -> Bool:
        """Returns whether the handle refers to an element (is not the null
        handle).

        Returns:
            True unless the index is `INVALID_IND`.
        """
        return self._raw >= 0
