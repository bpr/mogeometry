# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/utilities/vector3.h
# and vector3.ipp (commit 019669d, MIT License, Copyright (c) 2017-2019
# Nicholas Sharp and the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Represents points and directions in space.

`Vector3` is a point or direction in space, with the arithmetic, norms,
products, and angles that geometry code needs. It is stored as a
`SIMD[DType.float64, 4]`, `(x, y, z, 0)`, so sums, differences,
scaling, and the cross product are a few vector instructions; `v.x`,
`v.y`, `v.z` read and write the lanes. Dot products and norms multiply
as a vector but add `x + y + z` in order, as geometry-central does
(`reduce_add` would add in another order, a few roundoffs off).

*Differences from geometry-central:*

- Free functions are methods: `dot(u, v)` is `u.dot(v)`, `norm(v)` is
  `v.norm()`, `cross(u, v)` is `u.cross(v)`, `isfinite(v)` is
  `v.is_finite()`, `angle_in_plane(u, v, n)` is `u.angle_in_plane(v, n)`,
  `componentwise_min(u, v)` is `u.componentwise_min(v)`, and
  `clamp(v, lo, hi)` is `v.clamp(lo, hi)`. Mojo does not merge
  overloads imported from different modules, so a free `dot` for
  `Vector2` and one for `Vector3` could not both be imported.
- `build_tangent_basis()` returns a `TangentBasis` with named fields
  instead of a `std::array`.
- No stream input, `std::hash`, or `to_string`; `Vector3` is `Writable`
  and prints as geometry-central's `operator<<` does, `<x, y, z>`.
- The storage is a `SIMD[DType.float64, 4]` rather than three fields
  (AGENTS.md, Architecture, has the measurements): 32 bytes per vector
  instead of 24.

Examples:

```mojo
var u = Vector3(1.0, 0.0, 0.0)
var v = Vector3(0.0, 1.0, 0.0)
print(u.cross(v))  # <0.0, 0.0, 1.0>
print(Vector3(2.0, 3.0, 6.0).norm())  # 7.0
```
"""

from std.math import acos, atan2, cos, inf, isfinite, isnan, nan, sin, sqrt

from mogeometry.utilities.arithmetic import (
    Addable,
    Negatable,
    Scalable,
    Subtractable,
)
from mogeometry.utilities.utilities import clamp, fmax, fmin


@fieldwise_init
struct TangentBasis(TrivialRegisterPassable, Writable):
    """Holds two unit vectors that, with a given normal, form an orthonormal
    frame, as `Vector3.build_tangent_basis()` returns them."""

    var basis_x: Vector3
    """The first tangent direction."""
    var basis_y: Vector3
    """The second tangent direction: the normal crossed with `basis_x`."""

    def write_to(self, mut writer: Some[Writer]):
        """Writes the two vectors as `(<x>, <y>)`.

        Args:
            writer: The writer to write to.
        """
        writer.write("(", self.basis_x, ", ", self.basis_y, ")")


struct Vector3(
    Addable,
    Equatable,
    Negatable,
    Scalable,
    Subtractable,
    TrivialRegisterPassable,
    Writable,
):
    """Represents a vector in 3D, `(x, y, z)`.

    Arithmetic is componentwise; `*` and `/` take a scalar. Dividing by a
    scalar multiplies by its reciprocal, as geometry-central does, except
    for `/=`, which divides each component.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _v: SIMD[DType.float64, 4]
    """`(x, y, z, w)`. The last lane is never read into the others (sums
    take the first three lanes; the cross product's shuffles keep it in
    place); it starts at zero and becomes NaN after scaling by an
    infinity."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    @always_inline
    def __init__(out self, x: Float64, y: Float64, z: Float64):
        """Makes the vector `(x, y, z)`.

        Args:
            x: The first component.
            y: The second component.
            z: The third component.
        """
        self._v = SIMD[DType.float64, 4](x, y, z, 0.0)

    @always_inline
    def __init__(out self, *, simd: SIMD[DType.float64, 4]):
        """Makes the vector of the first three lanes of `simd` (the last is
        ignored).

        Args:
            simd: `(x, y, z, w)`.
        """
        self._v = simd

    # ===------------------------------------------------------------------=== #
    # Factory methods
    # ===------------------------------------------------------------------=== #

    @staticmethod
    def zero() -> Self:
        """Returns the zero vector.

        Returns:
            `(0, 0, 0)`.
        """
        return Self(0.0, 0.0, 0.0)

    @staticmethod
    def constant(c: Float64) -> Self:
        """Returns a vector with every component equal to `c`.

        Args:
            c: The value of each component.

        Returns:
            `(c, c, c)`.
        """
        return Self(c, c, c)

    @staticmethod
    def infinity() -> Self:
        """Returns the vector of positive infinities.

        Returns:
            `(inf, inf, inf)`.
        """
        var i = inf[DType.float64]()
        return Self(i, i, i)

    @staticmethod
    def undefined() -> Self:
        """Returns the vector of NaNs, which marks a value that was not
        computed.

        Returns:
            `(nan, nan, nan)`.
        """
        var n = nan[DType.float64]()
        return Self(n, n, n)

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    @always_inline
    def __getattr__(self, name: StringLiteral) -> Float64:
        """Returns a component: `v.x`, `v.y`, or `v.z` (one lane extract,
        once inlined).

        Args:
            name: `"x"`, `"y"`, or `"z"`.

        Returns:
            The component.
        """
        if name == "x":
            return self._v[0]
        elif name == "y":
            return self._v[1]
        return self._v[2]

    @always_inline
    def __setattr__(mut self, name: StringLiteral, value: Float64):
        """Sets a component: `v.x = ...` (one blend, once inlined).

        Args:
            name: `"x"`, `"y"`, or `"z"`.
            value: The new component.
        """
        if name == "x":
            self._v[0] = value
        elif name == "y":
            self._v[1] = value
        else:
            self._v[2] = value

    def __getitem__(self, index: Int) -> Float64:
        """Returns the component at `index`: 0 is `x`, 1 is `y`, 2 is `z`.

        Args:
            index: 0, 1, or 2.

        Returns:
            The component.

        Preconditions:
            `index` must be 0, 1, or 2.
        """
        debug_assert(
            0 <= index < 3, "expected a Vector3 index of 0 to 2, found ", index
        )
        if index == 0:
            return self.x
        if index == 1:
            return self.y
        return self.z

    def __setitem__(mut self, index: Int, value: Float64):
        """Sets the component at `index`: 0 is `x`, 1 is `y`, 2 is `z`.

        Args:
            index: 0, 1, or 2.
            value: The new component.

        Preconditions:
            `index` must be 0, 1, or 2.
        """
        debug_assert(
            0 <= index < 3, "expected a Vector3 index of 0 to 2, found ", index
        )
        if index == 0:
            self.x = value
        elif index == 1:
            self.y = value
        else:
            self.z = value

    def __add__(self, v: Self) -> Self:
        """Returns the componentwise sum of two vectors.

        Args:
            v: The vector to add.

        Returns:
            `self + v`.
        """
        return Self(simd=self._v + v._v)

    def __sub__(self, v: Self) -> Self:
        """Returns the componentwise difference of two vectors.

        Args:
            v: The vector to subtract.

        Returns:
            `self - v`.
        """
        return Self(simd=self._v - v._v)

    def __mul__(self, s: Float64) -> Self:
        """Returns the vector scaled by `s`.

        Args:
            s: The scale factor.

        Returns:
            `self * s`.
        """
        return Self(simd=self._v * s)

    def __rmul__(self, s: Float64) -> Self:
        """Returns the vector scaled by `s`, written `s * v`.

        Args:
            s: The scale factor.

        Returns:
            `s * self`.
        """
        return Self(simd=s * self._v)

    def __truediv__(self, s: Float64) -> Self:
        """Returns the vector divided by `s`, as a multiplication by `1 / s`.

        Args:
            s: The divisor.

        Returns:
            `self * (1 / s)`.
        """
        var r = 1.0 / s
        return Self(simd=self._v * r)

    def __neg__(self) -> Self:
        """Returns the negated vector.

        Returns:
            `-self`.
        """
        return Self(simd=-self._v)

    def __iadd__(mut self, v: Self):
        """Adds `v` in place.

        Args:
            v: The vector to add.
        """
        self._v += v._v

    def __isub__(mut self, v: Self):
        """Subtracts `v` in place.

        Args:
            v: The vector to subtract.
        """
        self._v -= v._v

    def __imul__(mut self, s: Float64):
        """Scales by `s` in place.

        Args:
            s: The scale factor.
        """
        self._v *= s

    def __itruediv__(mut self, s: Float64):
        """Divides each component by `s` in place (a true division, unlike
        `/`).

        Args:
            s: The divisor.
        """
        self._v /= SIMD[DType.float64, 4](s, s, s, 1.0)

    def __eq__(self, v: Self) -> Bool:
        """Returns whether every component is equal.

        Args:
            v: The vector to compare with.

        Returns:
            True if `self` and `v` are equal componentwise.
        """
        return self.x == v.x and self.y == v.y and self.z == v.z

    def __ne__(self, v: Self) -> Bool:
        """Returns whether some component differs.

        Args:
            v: The vector to compare with.

        Returns:
            True if `self` and `v` differ in some component.
        """
        return not (self == v)

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the vector as `<x, y, z>`.

        Args:
            writer: The writer to write to.
        """
        writer.write("<", self.x, ", ", self.y, ", ", self.z, ">")

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    @always_inline
    def simd(self) -> SIMD[DType.float64, 4]:
        """Returns the storage, `(x, y, z, w)` (`w` unspecified).

        Returns:
            The SIMD vector.
        """
        return self._v

    def norm(self) -> Float64:
        """Returns the Euclidean length.

        Returns:
            `|self|`.
        """
        return sqrt(Self._sum3(self._v * self._v))

    def norm2(self) -> Float64:
        """Returns the squared Euclidean length.

        Returns:
            `|self|^2`.
        """
        return Self._sum3(self._v * self._v)

    def normalize(self) -> Self:
        """Returns the unit vector in the same direction.

        The zero vector gives NaNs.

        Returns:
            `self / |self|`.
        """
        var r = 1.0 / sqrt(Self._sum3(self._v * self._v))
        return self * r

    def normalize_cutoff(self, mag: Float64 = 0.0) -> Self:
        """Returns the unit vector in the same direction, or `self` unchanged
        if its length is at most `mag`.

        Args:
            mag: Vectors no longer than this are returned unscaled (defaults
                to 0).

        Returns:
            `self / |self|`, or `self`.
        """
        var len = sqrt(Self._sum3(self._v * self._v))
        if len <= mag:
            len = 1.0
        var r = 1.0 / len
        return self * r

    def unit(self) -> Self:
        """Returns the unit vector in the same direction (`normalize()`).

        Returns:
            `self / |self|`.
        """
        return self.normalize()

    def dot(self, v: Self) -> Float64:
        """Returns the dot product with `v`.

        Args:
            v: The other vector.

        Returns:
            `self . v`.
        """
        return Self._sum3(self._v * v._v)

    def cross(self, v: Self) -> Self:
        """Returns the cross product with `v`.

        Args:
            v: The other vector.

        Returns:
            `self x v`.
        """
        var a = self._v
        var b = v._v
        return Self(
            simd=a.shuffle[1, 2, 0, 3]() * b.shuffle[2, 0, 1, 3]()
            - a.shuffle[2, 0, 1, 3]() * b.shuffle[1, 2, 0, 3]()
        )

    def sum(self) -> Float64:
        """Returns the sum of the components.

        Returns:
            `x + y + z`.
        """
        return Self._sum3(self._v)

    def angle(self, v: Self) -> Float64:
        """Returns the unsigned angle between `self` and `v`.

        Args:
            v: The other vector.

        Returns:
            The angle in `[0, pi]`.
        """
        return acos(fmax(-1.0, fmin(1.0, self.unit().dot(v.unit()))))

    def angle_in_plane(self, v: Self, normal: Self) -> Float64:
        """Returns the signed angle from `self` to `v`, measured
        counterclockwise about `normal` in the plane orthogonal to it.

        Args:
            v: The vector the angle is measured to.
            normal: The axis of the plane; need not be unit.

        Returns:
            The angle in `[-pi, pi]`.
        """
        # put self in the plane with the normal
        var n = normal.unit()
        var u_plane = (self - self.dot(n) * n).unit()
        var basis_y = normal.cross(u_plane).unit()
        var x_comp = v.dot(u_plane)
        var y_comp = v.dot(basis_y)
        return atan2(y_comp, x_comp)

    def rotate_around(self, axis: Self, theta: Float64) -> Self:
        """Returns the vector rotated counterclockwise by `theta` about
        `axis`.

        Args:
            axis: The axis of rotation; need not be unit.
            theta: The angle in radians.

        Returns:
            The rotated vector.
        """
        var axis_n = axis.normalize()
        var parallel_comp = axis_n * self.dot(axis_n)
        var tangent_comp = self - parallel_comp
        if tangent_comp.norm2() > 0.0:
            var basis_x = tangent_comp.normalize()
            var basis_y = axis_n.cross(basis_x)
            var tangent_mag = tangent_comp.norm()
            var rotated = tangent_mag * (
                cos(theta) * basis_x + sin(theta) * basis_y
            )
            return rotated + parallel_comp
        return parallel_comp

    def remove_component(self, unit_dir: Self) -> Self:
        """Returns the vector with its component along `unit_dir` removed.

        Args:
            unit_dir: A unit vector.

        Returns:
            `self - (unit_dir . self) unit_dir`.
        """
        return self - unit_dir * unit_dir.dot(self)

    def build_tangent_basis(self) -> TangentBasis:
        """Returns two unit vectors orthogonal to `self` and to each other.

        `self` need not be unit. With `n = self.unit()`, the result
        `(basis_x, basis_y)` satisfies `basis_x x basis_y = n`.

        Returns:
            The tangent basis.
        """
        var unit_dir = self.normalize()
        var test_vec = Self(1.0, 0.0, 0.0)
        if abs(test_vec.dot(unit_dir)) > 0.9:
            test_vec = Self(0.0, 1.0, 0.0)
        var basis_x = test_vec.cross(unit_dir).normalize()
        var basis_y = unit_dir.cross(basis_x).normalize()
        return TangentBasis(basis_x, basis_y)

    def is_finite(self) -> Bool:
        """Returns whether every component is finite.

        Returns:
            True if no component is infinite or NaN.
        """
        return isfinite(self.x) and isfinite(self.y) and isfinite(self.z)

    def is_defined(self) -> Bool:
        """Returns whether no component is NaN.

        Returns:
            True if no component is NaN.
        """
        return not isnan(self.x) and not isnan(self.y) and not isnan(self.z)

    def clamp(self, low: Self, high: Self) -> Self:
        """Returns the vector clamped componentwise to `[low, high]`.

        Args:
            low: The lower bounds.
            high: The upper bounds.

        Returns:
            Each component limited to its interval.
        """
        return Self(
            clamp(self.x, low.x, high.x),
            clamp(self.y, low.y, high.y),
            clamp(self.z, low.z, high.z),
        )

    def componentwise_min(self, v: Self) -> Self:
        """Returns the componentwise minimum, ignoring NaNs (C's `fmin`).

        Args:
            v: The other vector.

        Returns:
            The smaller of each pair of components.
        """
        return Self(fmin(self.x, v.x), fmin(self.y, v.y), fmin(self.z, v.z))

    def componentwise_max(self, v: Self) -> Self:
        """Returns the componentwise maximum, ignoring NaNs (C's `fmax`).

        Args:
            v: The other vector.

        Returns:
            The larger of each pair of components.
        """
        return Self(fmax(self.x, v.x), fmax(self.y, v.y), fmax(self.z, v.z))

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    @staticmethod
    @always_inline
    def _sum3(p: SIMD[DType.float64, 4]) -> Float64:
        """Returns `p[0] + p[1] + p[2]`, added in that order."""
        return p[0] + p[1] + p[2]
