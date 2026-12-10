# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# No geometry-central counterpart: it stands in for the C++ operators that
# mesh_data.h applies through decltype (commit 019669d, MIT License,
# Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Names the arithmetic operators a type has, one trait per operator.

`MeshData` applies an operator to every element (`a + b`, `2.0 * a`,
`a &= mask`) when its value type has it. C++ checks that with
`decltype`; Mojo's standard library has no traits for the operators, so
they are declared here, and the numbers (`Float64`, `Int`, every
`Scalar`) and `Bool` are made to conform. `Vector2`, `Vector3`, and
`Quaternion` declare the traits of the operators they have. A value
type of your own gets `MeshData`'s operators by declaring the same
traits.

Each binary trait takes two values of the type and returns one, as
`MeshData` needs. `Scalable` is the exception: multiplying and dividing
by a `Float64`, for vectors (`positions * 2.0`).

Examples:

```mojo
@fieldwise_init
struct Heat(Addable, Copyable):
    var joules: Float64

    def __add__(self, other: Self) -> Self:
        return Self(self.joules + other.joules)

var total = VertexData[Heat](mesh, Heat(0.0)) + VertexData[Heat](mesh, Heat(1.0))
```
"""


trait Negatable:
    """A type with unary `-`."""

    def __neg__(self) -> Self:
        """Returns the negated value.

        Returns:
            `-self`.
        """
        ...


trait Invertable:
    """A type with unary `~` (bitwise inversion; logical not for `Bool`)."""

    def __invert__(self) -> Self:
        """Returns the inverted value.

        Returns:
            `~self`.
        """
        ...


trait Addable:
    """A type with `+`."""

    def __add__(self, other: Self) -> Self:
        """Returns the sum.

        Args:
            other: The value to add.

        Returns:
            `self + other`.
        """
        ...


trait Subtractable:
    """A type with binary `-`."""

    def __sub__(self, other: Self) -> Self:
        """Returns the difference.

        Args:
            other: The value to subtract.

        Returns:
            `self - other`.
        """
        ...


trait Multipliable:
    """A type with `*` between two of its values."""

    def __mul__(self, other: Self) -> Self:
        """Returns the product.

        Args:
            other: The value to multiply by.

        Returns:
            `self * other`.
        """
        ...


trait TrueDivable:
    """A type with `/` between two of its values."""

    def __truediv__(self, other: Self) -> Self:
        """Returns the quotient.

        Args:
            other: The divisor.

        Returns:
            `self / other`.
        """
        ...


trait FloorDivable:
    """A type with `//`."""

    def __floordiv__(self, other: Self) -> Self:
        """Returns the quotient rounded down.

        Args:
            other: The divisor.

        Returns:
            `self // other`.
        """
        ...


trait Modable:
    """A type with `%`."""

    def __mod__(self, other: Self) -> Self:
        """Returns the remainder.

        Args:
            other: The divisor.

        Returns:
            `self % other`.
        """
        ...


trait Andable:
    """A type with `&` (bitwise; logical for `Bool`)."""

    def __and__(self, other: Self) -> Self:
        """Returns the conjunction.

        Args:
            other: The other operand.

        Returns:
            `self & other`.
        """
        ...


trait Orable:
    """A type with `|` (bitwise; logical for `Bool`)."""

    def __or__(self, other: Self) -> Self:
        """Returns the disjunction.

        Args:
            other: The other operand.

        Returns:
            `self | other`.
        """
        ...


trait Xorable:
    """A type with `^` (bitwise; logical for `Bool`)."""

    def __xor__(self, other: Self) -> Self:
        """Returns the exclusive or.

        Args:
            other: The other operand.

        Returns:
            `self ^ other`.
        """
        ...


trait LeftShiftable:
    """A type with `<<`."""

    def __lshift__(self, other: Self) -> Self:
        """Returns the value shifted left.

        Args:
            other: The shift.

        Returns:
            `self << other`.
        """
        ...


trait RightShiftable:
    """A type with `>>`."""

    def __rshift__(self, other: Self) -> Self:
        """Returns the value shifted right.

        Args:
            other: The shift.

        Returns:
            `self >> other`.
        """
        ...


trait Scalable:
    """A type that multiplies and divides by a `Float64` (a vector)."""

    def __mul__(self, s: Float64) -> Self:
        """Returns the value scaled.

        Args:
            s: The factor.

        Returns:
            `self * s`.
        """
        ...

    def __truediv__(self, s: Float64) -> Self:
        """Returns the value divided by a number.

        Args:
            s: The divisor.

        Returns:
            `self / s`.
        """
        ...


# The numbers have every operator (SIMD rejects the bitwise ones on floats
# when they are used); Bool has the logical ones. `Int` is a `Scalar`.
__extension SIMD(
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
    Subtractable,
    TrueDivable,
    Xorable,
):
    pass


__extension Bool(Andable, Invertable, Orable, Xorable):
    pass
