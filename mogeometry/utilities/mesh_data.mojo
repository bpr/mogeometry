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
- Arithmetic (`a + b`, `2.0 * a`, `-a`, `a %= 3`, `~mask`) applies an
  operator to every value, as geometry-central's does, but both operands
  have one value type: `+`, `-`, `*`, `/`, `//`, `%`, `&`, `|`, `^`, `<<`,
  `>>` between two containers, or a container and a value, on either
  side, and the compound assignments; unary `-`, `+`, `~`. A value type
  has an operator when it declares its trait (`Addable`, ...; see
  `mogeometry.utilities.arithmetic`), which the numbers, `Bool`, and the
  vectors do; a type without it is a compile error naming the trait.
  geometry-central's mixed types (`VertexData<double> +
  VertexData<float>`) need a conversion first, except scaling: vectors
  (`Scalable`) multiply and divide by a `Float64` or by a container of
  them (`areas * normals`). `!`, `&&`, and `||` are `~`, `&`, and `|`
  (Mojo cannot overload the logical operators). A compound assignment
  applies the binary operator (`a[e] = a[e] + b[e]`), not the value
  type's own `+=`. A result has the left container's default (the
  container's, with a value on the left). Two containers must be on one
  mesh and synced alike: a length mismatch stops the program, and in
  debug builds so do different mesh tags (geometry-central compares
  mesh pointers).

Examples:

```mojo
var areas = FaceData[Float64](mesh, 0.0)
areas[f] = 1.5
print(areas[f])  # 1.5
mesh.flip(e)
areas.sync(mesh)  # grows or renumbers after mutations
var doubled = 2.0 * areas  # elementwise arithmetic
```
"""

from mogeometry.errors import GeometryError
from mogeometry.utilities.arithmetic import (
    Addable,
    Andable,
    FloorDivable,
    Invertable,
    LeftShiftable,
    Modable,
    Multipliable,
    Negatable,
    Orable,
    RightShiftable,
    Scalable,
    Subtractable,
    TrueDivable,
    Xorable,
)
from mogeometry.utilities.element import (
    ElementKind,
    ElementMesh,
    MESH_CHECKS,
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
        self._default = default.copy()
        self._tag = mesh.mesh_tag()
        self._generation = mesh.mesh_generation()

    def __init__(
        out self,
        mesh: Some[ElementMesh],
        var values: List[Self.ValueType],
        default: Self.ValueType,
    ) raises GeometryError:
        """Creates a container holding `values`, one per element index.

        Args:
            mesh: The mesh whose elements the values belong to.
            values: The values, by element index.
            default: The value given to elements added later.

        Raises:
            GeometryError: If `values` does not have one value per element
                index.
        """
        var n = mesh.element_capacity(Self.ElementType.KIND)
        if len(values) != n:
            raise GeometryError(
                .shape, t"MeshData: {len(values)} values for {n} elements"
            )
        self._data = values^
        self._default = default.copy()
        self._tag = mesh.mesh_tag()
        self._generation = mesh.mesh_generation()

    def __init__(
        out self,
        mesh: Some[ElementMesh],
        *,
        var _filled: List[Self.ValueType],
        default: Self.ValueType,
    ):
        """Creates a container holding `_filled`, which has one value per
        element index (checked in debug builds), without raising: for
        values a loop has just written.

        Args:
            mesh: The mesh whose elements the values belong to.
            _filled: The values, by element index.
            default: The value given to elements added later.
        """
        debug_assert(
            len(_filled) == mesh.element_capacity(Self.ElementType.KIND),
            "MeshData: expected one value per element index",
        )
        self._data = _filled^
        self._default = default.copy()
        self._tag = mesh.mesh_tag()
        self._generation = mesh.mesh_generation()

    def __init__(
        out self,
        *,
        var _values: List[Self.ValueType],
        _like: Self,
    ):
        """Creates a container holding `_values`, with another's mesh and
        default.

        Args:
            _values: The values, by element index (as many as `_like` has).
            _like: The container whose mesh, generation, and default the
                new one takes.
        """
        self._data = _values^
        self._default = _like._default.copy()
        self._tag = _like._tag
        self._generation = _like._generation

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    @inline(.always)
    def __getitem__(
        ref self, e: Self.ElementType
    ) -> ref[
        List[Self.ValueType]._InteriorOrigin[origin_of(self._data)]
    ] Self.ValueType:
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
        # SAFETY: `i` is in range: the precondition, checked above unless
        # assertions are off.
        return self._data.unsafe_ptr().unsafe_offset(i)[]

    @inline(.always)
    def __getitem__(
        ref self, i: Int
    ) -> ref[
        List[Self.ValueType]._InteriorOrigin[origin_of(self._data)]
    ] Self.ValueType:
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
        # SAFETY: `i` is in range: the precondition, checked above unless
        # assertions are off.
        return self._data.unsafe_ptr().unsafe_offset(i)[]

    # ===------------------------------------------------------------------=== #
    # Arithmetic
    # ===------------------------------------------------------------------=== #

    def __pos__(self) -> Self:
        """Returns a copy (unary `+`).

        Returns:
            A copy of the container.
        """
        return self.copy()

    def __neg__(self) -> Self:
        """Returns the elementwise negation `-self[e]`.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Negatable
        ), "MeshData: `-` needs a ValueType that is Negatable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(-self._data[i])
        return self._like(out^)

    def __invert__(self) -> Self:
        """Returns the elementwise inversion `~self[e]`.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Invertable
        ), "MeshData: `~` needs a ValueType that is Invertable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(~self._data[i])
        return self._like(out^)

    def __add__(self, other: Self) -> Self:
        """Returns the elementwise sum `self[e] + other[e]`.

        Args:
            other: Values on the same mesh, synced alike.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Addable
        ), "MeshData: `+` needs a ValueType that is Addable"
        self._check_matches(other)
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] + other._data[i])
        return self._like(out^)

    def __add__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise sum `self[e] + value`.

        Args:
            value: The right operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Addable
        ), "MeshData: `+` needs a ValueType that is Addable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] + value)
        return self._like(out^)

    def __radd__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise sum `value + self[e]`.

        Args:
            value: The left operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Addable
        ), "MeshData: `+` needs a ValueType that is Addable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(value + self._data[i])
        return self._like(out^)

    def __iadd__(mut self, other: Self):
        """Sets each value to `self[e] + other[e]`.

        Args:
            other: Values on the same mesh, synced alike.
        """
        comptime assert conforms_to(
            Self.ValueType, Addable
        ), "MeshData: `+` needs a ValueType that is Addable"
        self._check_matches(other)
        for i in range(len(self._data)):
            self._data[i] = self._data[i] + other._data[i]

    def __iadd__(mut self, value: Self.ValueType):
        """Sets each value to `self[e] + value`.

        Args:
            value: The right operand for every element.
        """
        comptime assert conforms_to(
            Self.ValueType, Addable
        ), "MeshData: `+` needs a ValueType that is Addable"
        for i in range(len(self._data)):
            self._data[i] = self._data[i] + value

    def __sub__(self, other: Self) -> Self:
        """Returns the elementwise difference `self[e] - other[e]`.

        Args:
            other: Values on the same mesh, synced alike.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Subtractable
        ), "MeshData: `-` needs a ValueType that is Subtractable"
        self._check_matches(other)
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] - other._data[i])
        return self._like(out^)

    def __sub__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise difference `self[e] - value`.

        Args:
            value: The right operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Subtractable
        ), "MeshData: `-` needs a ValueType that is Subtractable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] - value)
        return self._like(out^)

    def __rsub__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise difference `value - self[e]`.

        Args:
            value: The left operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Subtractable
        ), "MeshData: `-` needs a ValueType that is Subtractable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(value - self._data[i])
        return self._like(out^)

    def __isub__(mut self, other: Self):
        """Sets each value to `self[e] - other[e]`.

        Args:
            other: Values on the same mesh, synced alike.
        """
        comptime assert conforms_to(
            Self.ValueType, Subtractable
        ), "MeshData: `-` needs a ValueType that is Subtractable"
        self._check_matches(other)
        for i in range(len(self._data)):
            self._data[i] = self._data[i] - other._data[i]

    def __isub__(mut self, value: Self.ValueType):
        """Sets each value to `self[e] - value`.

        Args:
            value: The right operand for every element.
        """
        comptime assert conforms_to(
            Self.ValueType, Subtractable
        ), "MeshData: `-` needs a ValueType that is Subtractable"
        for i in range(len(self._data)):
            self._data[i] = self._data[i] - value

    def __mul__(self, other: Self) -> Self:
        """Returns the elementwise product `self[e] * other[e]`.

        Args:
            other: Values on the same mesh, synced alike.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Multipliable
        ), "MeshData: `*` needs a ValueType that is Multipliable"
        self._check_matches(other)
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] * other._data[i])
        return self._like(out^)

    def __mul__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise product `self[e] * value`.

        Args:
            value: The right operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Multipliable
        ), "MeshData: `*` needs a ValueType that is Multipliable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] * value)
        return self._like(out^)

    def __rmul__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise product `value * self[e]`.

        Args:
            value: The left operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Multipliable
        ), "MeshData: `*` needs a ValueType that is Multipliable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(value * self._data[i])
        return self._like(out^)

    def __imul__(mut self, other: Self):
        """Sets each value to `self[e] * other[e]`.

        Args:
            other: Values on the same mesh, synced alike.
        """
        comptime assert conforms_to(
            Self.ValueType, Multipliable
        ), "MeshData: `*` needs a ValueType that is Multipliable"
        self._check_matches(other)
        for i in range(len(self._data)):
            self._data[i] = self._data[i] * other._data[i]

    def __imul__(mut self, value: Self.ValueType):
        """Sets each value to `self[e] * value`.

        Args:
            value: The right operand for every element.
        """
        comptime assert conforms_to(
            Self.ValueType, Multipliable
        ), "MeshData: `*` needs a ValueType that is Multipliable"
        for i in range(len(self._data)):
            self._data[i] = self._data[i] * value

    def __truediv__(self, other: Self) -> Self:
        """Returns the elementwise quotient `self[e] / other[e]`.

        Args:
            other: Values on the same mesh, synced alike.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, TrueDivable
        ), "MeshData: `/` needs a ValueType that is TrueDivable"
        self._check_matches(other)
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] / other._data[i])
        return self._like(out^)

    def __truediv__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise quotient `self[e] / value`.

        Args:
            value: The right operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, TrueDivable
        ), "MeshData: `/` needs a ValueType that is TrueDivable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] / value)
        return self._like(out^)

    def __rtruediv__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise quotient `value / self[e]`.

        Args:
            value: The left operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, TrueDivable
        ), "MeshData: `/` needs a ValueType that is TrueDivable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(value / self._data[i])
        return self._like(out^)

    def __itruediv__(mut self, other: Self):
        """Sets each value to `self[e] / other[e]`.

        Args:
            other: Values on the same mesh, synced alike.
        """
        comptime assert conforms_to(
            Self.ValueType, TrueDivable
        ), "MeshData: `/` needs a ValueType that is TrueDivable"
        self._check_matches(other)
        for i in range(len(self._data)):
            self._data[i] = self._data[i] / other._data[i]

    def __itruediv__(mut self, value: Self.ValueType):
        """Sets each value to `self[e] / value`.

        Args:
            value: The right operand for every element.
        """
        comptime assert conforms_to(
            Self.ValueType, TrueDivable
        ), "MeshData: `/` needs a ValueType that is TrueDivable"
        for i in range(len(self._data)):
            self._data[i] = self._data[i] / value

    def __floordiv__(self, other: Self) -> Self:
        """Returns the elementwise quotient rounded down `self[e] // other[e]`.

        Args:
            other: Values on the same mesh, synced alike.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, FloorDivable
        ), "MeshData: `//` needs a ValueType that is FloorDivable"
        self._check_matches(other)
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] // other._data[i])
        return self._like(out^)

    def __floordiv__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise quotient rounded down `self[e] // value`.

        Args:
            value: The right operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, FloorDivable
        ), "MeshData: `//` needs a ValueType that is FloorDivable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] // value)
        return self._like(out^)

    def __rfloordiv__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise quotient rounded down `value // self[e]`.

        Args:
            value: The left operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, FloorDivable
        ), "MeshData: `//` needs a ValueType that is FloorDivable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(value // self._data[i])
        return self._like(out^)

    def __ifloordiv__(mut self, other: Self):
        """Sets each value to `self[e] // other[e]`.

        Args:
            other: Values on the same mesh, synced alike.
        """
        comptime assert conforms_to(
            Self.ValueType, FloorDivable
        ), "MeshData: `//` needs a ValueType that is FloorDivable"
        self._check_matches(other)
        for i in range(len(self._data)):
            self._data[i] = self._data[i] // other._data[i]

    def __ifloordiv__(mut self, value: Self.ValueType):
        """Sets each value to `self[e] // value`.

        Args:
            value: The right operand for every element.
        """
        comptime assert conforms_to(
            Self.ValueType, FloorDivable
        ), "MeshData: `//` needs a ValueType that is FloorDivable"
        for i in range(len(self._data)):
            self._data[i] = self._data[i] // value

    def __mod__(self, other: Self) -> Self:
        """Returns the elementwise remainder `self[e] % other[e]`.

        Args:
            other: Values on the same mesh, synced alike.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Modable
        ), "MeshData: `%` needs a ValueType that is Modable"
        self._check_matches(other)
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] % other._data[i])
        return self._like(out^)

    def __mod__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise remainder `self[e] % value`.

        Args:
            value: The right operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Modable
        ), "MeshData: `%` needs a ValueType that is Modable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] % value)
        return self._like(out^)

    def __rmod__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise remainder `value % self[e]`.

        Args:
            value: The left operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Modable
        ), "MeshData: `%` needs a ValueType that is Modable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(value % self._data[i])
        return self._like(out^)

    def __imod__(mut self, other: Self):
        """Sets each value to `self[e] % other[e]`.

        Args:
            other: Values on the same mesh, synced alike.
        """
        comptime assert conforms_to(
            Self.ValueType, Modable
        ), "MeshData: `%` needs a ValueType that is Modable"
        self._check_matches(other)
        for i in range(len(self._data)):
            self._data[i] = self._data[i] % other._data[i]

    def __imod__(mut self, value: Self.ValueType):
        """Sets each value to `self[e] % value`.

        Args:
            value: The right operand for every element.
        """
        comptime assert conforms_to(
            Self.ValueType, Modable
        ), "MeshData: `%` needs a ValueType that is Modable"
        for i in range(len(self._data)):
            self._data[i] = self._data[i] % value

    def __and__(self, other: Self) -> Self:
        """Returns the elementwise conjunction `self[e] & other[e]`.

        Args:
            other: Values on the same mesh, synced alike.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Andable
        ), "MeshData: `&` needs a ValueType that is Andable"
        self._check_matches(other)
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] & other._data[i])
        return self._like(out^)

    def __and__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise conjunction `self[e] & value`.

        Args:
            value: The right operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Andable
        ), "MeshData: `&` needs a ValueType that is Andable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] & value)
        return self._like(out^)

    def __rand__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise conjunction `value & self[e]`.

        Args:
            value: The left operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Andable
        ), "MeshData: `&` needs a ValueType that is Andable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(value & self._data[i])
        return self._like(out^)

    def __iand__(mut self, other: Self):
        """Sets each value to `self[e] & other[e]`.

        Args:
            other: Values on the same mesh, synced alike.
        """
        comptime assert conforms_to(
            Self.ValueType, Andable
        ), "MeshData: `&` needs a ValueType that is Andable"
        self._check_matches(other)
        for i in range(len(self._data)):
            self._data[i] = self._data[i] & other._data[i]

    def __iand__(mut self, value: Self.ValueType):
        """Sets each value to `self[e] & value`.

        Args:
            value: The right operand for every element.
        """
        comptime assert conforms_to(
            Self.ValueType, Andable
        ), "MeshData: `&` needs a ValueType that is Andable"
        for i in range(len(self._data)):
            self._data[i] = self._data[i] & value

    def __or__(self, other: Self) -> Self:
        """Returns the elementwise disjunction `self[e] | other[e]`.

        Args:
            other: Values on the same mesh, synced alike.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Orable
        ), "MeshData: `|` needs a ValueType that is Orable"
        self._check_matches(other)
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] | other._data[i])
        return self._like(out^)

    def __or__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise disjunction `self[e] | value`.

        Args:
            value: The right operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Orable
        ), "MeshData: `|` needs a ValueType that is Orable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] | value)
        return self._like(out^)

    def __ror__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise disjunction `value | self[e]`.

        Args:
            value: The left operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Orable
        ), "MeshData: `|` needs a ValueType that is Orable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(value | self._data[i])
        return self._like(out^)

    def __ior__(mut self, other: Self):
        """Sets each value to `self[e] | other[e]`.

        Args:
            other: Values on the same mesh, synced alike.
        """
        comptime assert conforms_to(
            Self.ValueType, Orable
        ), "MeshData: `|` needs a ValueType that is Orable"
        self._check_matches(other)
        for i in range(len(self._data)):
            self._data[i] = self._data[i] | other._data[i]

    def __ior__(mut self, value: Self.ValueType):
        """Sets each value to `self[e] | value`.

        Args:
            value: The right operand for every element.
        """
        comptime assert conforms_to(
            Self.ValueType, Orable
        ), "MeshData: `|` needs a ValueType that is Orable"
        for i in range(len(self._data)):
            self._data[i] = self._data[i] | value

    def __xor__(self, other: Self) -> Self:
        """Returns the elementwise exclusive or `self[e] ^ other[e]`.

        Args:
            other: Values on the same mesh, synced alike.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Xorable
        ), "MeshData: `^` needs a ValueType that is Xorable"
        self._check_matches(other)
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] ^ other._data[i])
        return self._like(out^)

    def __xor__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise exclusive or `self[e] ^ value`.

        Args:
            value: The right operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Xorable
        ), "MeshData: `^` needs a ValueType that is Xorable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] ^ value)
        return self._like(out^)

    def __rxor__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise exclusive or `value ^ self[e]`.

        Args:
            value: The left operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, Xorable
        ), "MeshData: `^` needs a ValueType that is Xorable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(value ^ self._data[i])
        return self._like(out^)

    def __ixor__(mut self, other: Self):
        """Sets each value to `self[e] ^ other[e]`.

        Args:
            other: Values on the same mesh, synced alike.
        """
        comptime assert conforms_to(
            Self.ValueType, Xorable
        ), "MeshData: `^` needs a ValueType that is Xorable"
        self._check_matches(other)
        for i in range(len(self._data)):
            self._data[i] = self._data[i] ^ other._data[i]

    def __ixor__(mut self, value: Self.ValueType):
        """Sets each value to `self[e] ^ value`.

        Args:
            value: The right operand for every element.
        """
        comptime assert conforms_to(
            Self.ValueType, Xorable
        ), "MeshData: `^` needs a ValueType that is Xorable"
        for i in range(len(self._data)):
            self._data[i] = self._data[i] ^ value

    def __lshift__(self, other: Self) -> Self:
        """Returns the elementwise left shift `self[e] << other[e]`.

        Args:
            other: Values on the same mesh, synced alike.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, LeftShiftable
        ), "MeshData: `<<` needs a ValueType that is LeftShiftable"
        self._check_matches(other)
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] << other._data[i])
        return self._like(out^)

    def __lshift__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise left shift `self[e] << value`.

        Args:
            value: The right operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, LeftShiftable
        ), "MeshData: `<<` needs a ValueType that is LeftShiftable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] << value)
        return self._like(out^)

    def __rlshift__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise left shift `value << self[e]`.

        Args:
            value: The left operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, LeftShiftable
        ), "MeshData: `<<` needs a ValueType that is LeftShiftable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(value << self._data[i])
        return self._like(out^)

    def __ilshift__(mut self, other: Self):
        """Sets each value to `self[e] << other[e]`.

        Args:
            other: Values on the same mesh, synced alike.
        """
        comptime assert conforms_to(
            Self.ValueType, LeftShiftable
        ), "MeshData: `<<` needs a ValueType that is LeftShiftable"
        self._check_matches(other)
        for i in range(len(self._data)):
            self._data[i] = self._data[i] << other._data[i]

    def __ilshift__(mut self, value: Self.ValueType):
        """Sets each value to `self[e] << value`.

        Args:
            value: The right operand for every element.
        """
        comptime assert conforms_to(
            Self.ValueType, LeftShiftable
        ), "MeshData: `<<` needs a ValueType that is LeftShiftable"
        for i in range(len(self._data)):
            self._data[i] = self._data[i] << value

    def __rshift__(self, other: Self) -> Self:
        """Returns the elementwise right shift `self[e] >> other[e]`.

        Args:
            other: Values on the same mesh, synced alike.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, RightShiftable
        ), "MeshData: `>>` needs a ValueType that is RightShiftable"
        self._check_matches(other)
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] >> other._data[i])
        return self._like(out^)

    def __rshift__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise right shift `self[e] >> value`.

        Args:
            value: The right operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, RightShiftable
        ), "MeshData: `>>` needs a ValueType that is RightShiftable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] >> value)
        return self._like(out^)

    def __rrshift__(self, value: Self.ValueType) -> Self:
        """Returns the elementwise right shift `value >> self[e]`.

        Args:
            value: The left operand for every element.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        comptime assert conforms_to(
            Self.ValueType, RightShiftable
        ), "MeshData: `>>` needs a ValueType that is RightShiftable"
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(value >> self._data[i])
        return self._like(out^)

    def __irshift__(mut self, other: Self):
        """Sets each value to `self[e] >> other[e]`.

        Args:
            other: Values on the same mesh, synced alike.
        """
        comptime assert conforms_to(
            Self.ValueType, RightShiftable
        ), "MeshData: `>>` needs a ValueType that is RightShiftable"
        self._check_matches(other)
        for i in range(len(self._data)):
            self._data[i] = self._data[i] >> other._data[i]

    def __irshift__(mut self, value: Self.ValueType):
        """Sets each value to `self[e] >> value`.

        Args:
            value: The right operand for every element.
        """
        comptime assert conforms_to(
            Self.ValueType, RightShiftable
        ), "MeshData: `>>` needs a ValueType that is RightShiftable"
        for i in range(len(self._data)):
            self._data[i] = self._data[i] >> value

    def __mul__(
        self, s: Float64
    ) -> Self where conforms_to(Self.ValueType, Scalable):
        """Returns each value scaled by `s`.

        Args:
            s: The number.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] * s)
        return self._like(out^)

    def __mul__(
        self, scales: MeshData[Self.ElementType, Float64]
    ) -> Self where conforms_to(Self.ValueType, Scalable):
        """Returns each value scaled by its element's number,
        `self[e] * scales[e]`.

        Args:
            scales: Numbers on the same mesh, synced alike.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        self._check_matches(scales)
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] * scales._data[i])
        return self._like(out^)

    def __imul__(
        mut self, s: Float64
    ) where conforms_to(Self.ValueType, Scalable):
        """Sets each value to itself scaled by `s`.

        Args:
            s: The number.
        """
        for i in range(len(self._data)):
            self._data[i] = self._data[i] * s

    def __imul__(
        mut self, scales: MeshData[Self.ElementType, Float64]
    ) where conforms_to(Self.ValueType, Scalable):
        """Sets each value to itself scaled by its element's number.

        Args:
            scales: Numbers on the same mesh, synced alike.
        """
        self._check_matches(scales)
        for i in range(len(self._data)):
            self._data[i] = self._data[i] * scales._data[i]

    def __truediv__(
        self, s: Float64
    ) -> Self where conforms_to(Self.ValueType, Scalable):
        """Returns each value divided by `s`.

        Args:
            s: The number.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] / s)
        return self._like(out^)

    def __truediv__(
        self, scales: MeshData[Self.ElementType, Float64]
    ) -> Self where conforms_to(Self.ValueType, Scalable):
        """Returns each value divided by its element's number,
        `self[e] / scales[e]`.

        Args:
            scales: Numbers on the same mesh, synced alike.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        self._check_matches(scales)
        var out = List[Self.ValueType](capacity=len(self._data))
        for i in range(len(self._data)):
            out.append(self._data[i] / scales._data[i])
        return self._like(out^)

    def __itruediv__(
        mut self, s: Float64
    ) where conforms_to(Self.ValueType, Scalable):
        """Sets each value to itself divided by `s`.

        Args:
            s: The number.
        """
        for i in range(len(self._data)):
            self._data[i] = self._data[i] / s

    def __itruediv__(
        mut self, scales: MeshData[Self.ElementType, Float64]
    ) where conforms_to(Self.ValueType, Scalable):
        """Sets each value to itself divided by its element's number.

        Args:
            scales: Numbers on the same mesh, synced alike.
        """
        self._check_matches(scales)
        for i in range(len(self._data)):
            self._data[i] = self._data[i] / scales._data[i]

    def __rmul__(
        self, s: Float64
    ) -> Self where conforms_to(Self.ValueType, Scalable):
        """Returns each value scaled by `s` (`s * self`).

        Args:
            s: The number.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        return self * s

    def __rmul__(
        self, scales: MeshData[Self.ElementType, Float64]
    ) -> Self where conforms_to(Self.ValueType, Scalable):
        """Returns each value scaled by its element's number
        (`scales * self`).

        Args:
            scales: Numbers on the same mesh, synced alike.

        Returns:
            A container on the same mesh, with `self`'s default.
        """
        return self * scales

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
            self._data[i] = value.copy()

    def default(self) -> Self.ValueType:
        """Returns the value elements added to the mesh get.

        Returns:
            A copy of the default value.
        """
        return self._default.copy()

    def set_default(mut self, value: Self.ValueType):
        """Sets the value elements added to the mesh get.

        Args:
            value: The new default.
        """
        self._default = value.copy()

    def mesh_tag(self) -> Int:
        """Returns the tag of the mesh the container matches.

        Returns:
            The tag (`MeshTag`).
        """
        return self._tag

    def sync(mut self, mesh: Some[ElementMesh]) raises GeometryError:
        """Brings the container up to date with its mesh: applies the
        renumberings of each `compress()` since it was last synced (a
        value follows its element to its new index; values of deleted
        elements are dropped), then resizes it to the mesh's capacity,
        filling new entries with the default value.

        Args:
            mesh: The mesh the container was built on, or a copy of it.

        Raises:
            GeometryError: If `mesh` is a different mesh, is a copy from before
                compressions the container has seen, or was compressed
                more times since the last sync than it keeps renumberings
                for.
        """
        if MeshTag.id_of(mesh.mesh_tag()) != MeshTag.id_of(self._tag):
            raise GeometryError(
                .mismatch,
                "MeshData.sync: not the mesh this container was built on",
            )
        var target = mesh.mesh_generation()
        if target < self._generation:
            raise GeometryError(
                .mismatch,
                (
                    t"MeshData.sync: the container is at generation"
                    t" {self._generation} but the mesh at {target} (a copy from"
                    t" before a compress?)"
                ),
            )
        while self._generation < target:
            var old_to = mesh.renumbering(
                Self.ElementType.KIND, self._generation + 1
            )
            var moved = List[Self.ValueType](capacity=len(old_to))
            for old in old_to:
                if old < len(self._data):
                    moved.append(self._data[old].copy())
                else:
                    moved.append(self._default.copy())
            self._data = moved^
            self._generation += 1
        self._tag = mesh.mesh_tag()
        var n = mesh.element_capacity(Self.ElementType.KIND)
        if len(self._data) > n:
            self._data.resize(n, self._default.copy())
        while len(self._data) < n:
            self._data.append(self._default.copy())

    # ===------------------------------------------------------------------=== #
    # Private helpers
    # ===------------------------------------------------------------------=== #

    @inline(.always)
    def _like(self, var values: List[Self.ValueType]) -> Self:
        """Returns a container on `self`'s mesh holding `values`, with
        `self`'s default."""
        return Self(_values=values^, _like=self)

    def _check_size(
        self, mesh: Some[ElementMesh], caller: StaticString
    ) raises GeometryError:
        """Raises unless the container has a value for each element slot of
        `mesh` (in every build, unlike the preconditions of `[]`), naming the
        function `caller`."""
        var n = mesh.element_capacity(Self.ElementType.KIND)
        if len(self._data) != n:
            var kind = ElementKind.short_name(Self.ElementType.KIND)
            raise GeometryError(
                .shape,
                (
                    t"{caller}: expected a container of {n} values (one per"
                    t" {kind} index), found one of {len(self._data)} (of"
                    t" another mesh, or not synced)"
                ),
            )

    @inline(.always)
    def _check_matches[
        OtherValue: Copyable & Deinitable
    ](self, other: MeshData[Self.ElementType, OtherValue]):
        """Checks that `other` is on the same mesh and synced alike
        (stops the program otherwise; the tags only in debug builds)."""
        comptime if MESH_CHECKS:
            debug_assert[assert_mode="safe"](
                self._tag == other._tag,
                "MeshData: expected operands on one mesh, synced alike;",
                " found tags ",
                self._tag,
                " and ",
                other._tag,
            )
        debug_assert[assert_mode="safe"](
            len(self._data) == len(other._data),
            "MeshData: expected operands of equal length (synced alike);",
            " found ",
            len(self._data),
            " and ",
            len(other._data),
        )
