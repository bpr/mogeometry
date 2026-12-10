# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/utilities/
# quaternion.h and src/utilities/quaternion.cpp (commit 019669d, MIT
# License, Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Represents quaternions, the four-dimensional numbers that rotate space.

`Quaternion` is `re + im.x i + im.y j + im.z k`: a real part and an
imaginary `Vector3`. It has the vector space operations, the Hamilton
product (`*` between two quaternions), conjugation, the inverse, norms,
and spherical linear interpolation (`slerp`). A unit quaternion
`(cos(theta / 2), sin(theta / 2) axis)` rotates a vector `v` by `theta`
counterclockwise about the unit `axis`: `q * Quaternion(v) * q.bar()` is
the rotated vector, as a quaternion with no real part.

*Differences from geometry-central:*

- The real and imaginary parts are the fields `re` and `im`
  (geometry-central's `re()` and `im()` return references to them).
- No default constructor and no assignment from a number or a vector:
  `Quaternion.zero()`, `Quaternion(s)`, and `Quaternion(v)` make them.
- The free `conjugate(q)` is the method `q.conjugate()`, like `q.bar()`.
- `to_matrix()` returns the matrix's rows (geometry-central fills a
  `double[4][4]`).
- `slerp` is a method, `q0.slerp(q1, t)` (geometry-central defines a free
  `slerp` in `quaternion.cpp` but does not declare it, so nothing can
  call it). Its angle comes from `atan2` rather than `acos` of a dot
  product, so it is accurate for nearby directions; it returns `q0`'s
  direction when the two directions are equal (geometry-central divides
  0 by 0), interpolates linearly when either quaternion is zero
  (geometry-central divides by 0), and returns NaNs when the directions
  are opposite, where no arc is singled out (geometry-central divides by
  `sin(pi)`, about `1e-16`).
- Indexing (`q[0]` is `re`, `q[1]` to `q[3]` are `im`'s components)
  checks its index in debug builds; geometry-central reads past the real
  part through a pointer.
- `==` and `!=` compare componentwise (geometry-central has neither).
- Printing writes `( re, <x, y, z> )`, as geometry-central's `operator<<`
  does.

Examples:

```mojo
from std.math import cos, sin
from mogeometry import Quaternion, Vector3

var i = Quaternion(0.0, 1.0, 0.0, 0.0)
var j = Quaternion(0.0, 0.0, 1.0, 0.0)
print(i * j)  # ( 0.0, <0.0, 0.0, 1.0> ): ij = k

# a quarter turn about z takes x to y
var theta = 0.5 * 3.141592653589793
var q = Quaternion(cos(theta / 2), sin(theta / 2) * Vector3(0.0, 0.0, 1.0))
print((q * Quaternion(Vector3(1.0, 0.0, 0.0)) * q.bar()).im)  # ~<0, 1, 0>
```
"""

from std.math import atan2, nan, sin, sqrt

from mogeometry.utilities.arithmetic import (
    Addable,
    Multipliable,
    Negatable,
    Scalable,
    Subtractable,
)
from mogeometry.utilities.vector3 import Vector3


struct Quaternion(
    Addable,
    Equatable,
    Multipliable,
    Negatable,
    Scalable,
    Subtractable,
    TrivialRegisterPassable,
    Writable,
):
    """Represents a quaternion `re + im.x i + im.y j + im.z k`.

    `+`, `-`, and scaling act on all four components; `*` between two
    quaternions is the Hamilton product, which is associative but not
    commutative. Dividing by a scalar divides the real part and multiplies
    the imaginary part by the reciprocal (a `Vector3` division), as
    geometry-central does, except for `/=`, which divides every component.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var re: Float64
    """The real (scalar) part."""
    var im: Vector3
    """The imaginary (vector) part: the coefficients of `i`, `j`, and `k`."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    @always_inline
    def __init__(out self, re: Float64, i: Float64, j: Float64, k: Float64):
        """Makes the quaternion `re + i i + j j + k k`.

        Args:
            re: The real part.
            i: The coefficient of `i`.
            j: The coefficient of `j`.
            k: The coefficient of `k`.
        """
        self.re = re
        self.im = Vector3(i, j, k)

    @always_inline
    def __init__(out self, re: Float64, im: Vector3):
        """Makes the quaternion with real part `re` and imaginary part `im`.

        Args:
            re: The real part.
            im: The imaginary part.
        """
        self.re = re
        self.im = im

    @always_inline
    def __init__(out self, re: Float64):
        """Makes a real quaternion (its imaginary part zero).

        Args:
            re: The real part.
        """
        self.re = re
        self.im = Vector3.zero()

    @always_inline
    def __init__(out self, im: Vector3):
        """Makes an imaginary quaternion (its real part zero), as a vector in
        space is written to be rotated.

        Args:
            im: The imaginary part.
        """
        self.re = 0.0
        self.im = im

    # ===------------------------------------------------------------------=== #
    # Factory methods
    # ===------------------------------------------------------------------=== #

    @staticmethod
    def zero() -> Self:
        """Returns the zero quaternion.

        Returns:
            `0`.
        """
        return Self(0.0, Vector3.zero())

    @staticmethod
    def identity() -> Self:
        """Returns the quaternion `1`, the identity of the Hamilton product
        (and the rotation by no angle).

        Returns:
            `1`.
        """
        return Self(1.0, Vector3.zero())

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __getitem__(self, index: Int) -> Float64:
        """Returns the component at `index`: 0 is the real part, 1 to 3 are
        the coefficients of `i`, `j`, and `k`.

        Args:
            index: 0, 1, 2, or 3.

        Returns:
            The component.

        Preconditions:
            `index` must be 0 to 3.
        """
        debug_assert(
            0 <= index < 4,
            "expected a Quaternion index of 0 to 3, found ",
            index,
        )
        if index == 0:
            return self.re
        return self.im[index - 1]

    def __setitem__(mut self, index: Int, value: Float64):
        """Sets the component at `index`: 0 is the real part, 1 to 3 are the
        coefficients of `i`, `j`, and `k`.

        Args:
            index: 0, 1, 2, or 3.
            value: The new component.

        Preconditions:
            `index` must be 0 to 3.
        """
        debug_assert(
            0 <= index < 4,
            "expected a Quaternion index of 0 to 3, found ",
            index,
        )
        if index == 0:
            self.re = value
        else:
            self.im[index - 1] = value

    def __add__(self, q: Self) -> Self:
        """Returns the componentwise sum.

        Args:
            q: The quaternion to add.

        Returns:
            `self + q`.
        """
        return Self(self.re + q.re, self.im + q.im)

    def __sub__(self, q: Self) -> Self:
        """Returns the componentwise difference.

        Args:
            q: The quaternion to subtract.

        Returns:
            `self - q`.
        """
        return Self(self.re - q.re, self.im - q.im)

    def __neg__(self) -> Self:
        """Returns the negated quaternion.

        Returns:
            `-self`.
        """
        return Self(-self.re, -self.im)

    def __mul__(self, c: Float64) -> Self:
        """Returns the quaternion scaled by `c`.

        Args:
            c: The scale factor.

        Returns:
            `self * c`.
        """
        return Self(self.re * c, self.im * c)

    def __rmul__(self, c: Float64) -> Self:
        """Returns the quaternion scaled by `c`, written `c * q`.

        Args:
            c: The scale factor.

        Returns:
            `self * c`.
        """
        return self * c

    def __mul__(self, q: Self) -> Self:
        """Returns the Hamilton product: for `self = (s1, v1)` and
        `q = (s2, v2)`, `(s1 s2 - v1 . v2, s1 v2 + s2 v1 + v1 x v2)`.

        Args:
            q: The right factor.

        Returns:
            `self q`.
        """
        return Self(
            self.re * q.re - self.im.dot(q.im),
            self.re * q.im + q.re * self.im + self.im.cross(q.im),
        )

    def __truediv__(self, c: Float64) -> Self:
        """Returns the quaternion divided by `c`: the real part divided, the
        imaginary part multiplied by `1 / c`.

        Args:
            c: The divisor.

        Returns:
            `self / c`.
        """
        return Self(self.re / c, self.im / c)

    def __iadd__(mut self, q: Self):
        """Adds `q` in place.

        Args:
            q: The quaternion to add.
        """
        self.re += q.re
        self.im += q.im

    def __iadd__(mut self, c: Float64):
        """Adds the real number `c` in place.

        Args:
            c: The number to add to the real part.
        """
        self.re += c

    def __isub__(mut self, q: Self):
        """Subtracts `q` in place.

        Args:
            q: The quaternion to subtract.
        """
        self.re -= q.re
        self.im -= q.im

    def __isub__(mut self, c: Float64):
        """Subtracts the real number `c` in place.

        Args:
            c: The number to subtract from the real part.
        """
        self.re -= c

    def __imul__(mut self, c: Float64):
        """Scales by `c` in place.

        Args:
            c: The scale factor.
        """
        self.re *= c
        self.im *= c

    def __imul__(mut self, q: Self):
        """Replaces `self` with the Hamilton product `self q`.

        Args:
            q: The right factor.
        """
        self = self * q

    def __itruediv__(mut self, c: Float64):
        """Divides every component by `c` in place (a true division, unlike
        `/`).

        Args:
            c: The divisor.
        """
        self.re /= c
        self.im /= c

    def __eq__(self, q: Self) -> Bool:
        """Returns whether every component is equal.

        Args:
            q: The quaternion to compare with.

        Returns:
            True if `self` and `q` are equal componentwise.
        """
        return self.re == q.re and self.im == q.im

    def __ne__(self, q: Self) -> Bool:
        """Returns whether some component differs.

        Args:
            q: The quaternion to compare with.

        Returns:
            True if `self` and `q` differ in some component.
        """
        return not (self == q)

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the quaternion as `( re, <x, y, z> )`.

        Args:
            writer: The writer to write to.
        """
        writer.write("( ", self.re, ", ", self.im, " )")

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def to_matrix(self) -> Array[SIMD[DType.float64, 4], 4]:
        """Returns the 4 x 4 matrix of multiplication by `self` on the left:
        applied to `q`'s components `(re, i, j, k)`, it gives those of
        `self * q`.

        Returns:
            The matrix's rows; `m[r][c]` is the entry in row `r`, column `c`.
        """
        var s = self.re
        var x = self.im.x
        var y = self.im.y
        var z = self.im.z
        var m: Array[SIMD[DType.float64, 4], 4] = [
            SIMD[DType.float64, 4](s, -x, -y, -z),
            SIMD[DType.float64, 4](x, s, -z, y),
            SIMD[DType.float64, 4](y, z, s, -x),
            SIMD[DType.float64, 4](z, -y, x, s),
        ]
        return m^

    def bar(self) -> Self:
        """Returns the conjugate, the imaginary part negated.

        Returns:
            `re - im`.
        """
        return Self(self.re, -self.im)

    def conjugate(self) -> Self:
        """Returns the conjugate (`bar()`).

        Returns:
            `re - im`.
        """
        return self.bar()

    def inv(self) -> Self:
        """Returns the inverse under the Hamilton product,
        `bar() / norm2()`.

        The zero quaternion gives infinities and NaNs.

        Returns:
            `self^-1`, with `self * self.inv()` equal to 1 up to rounding.
        """
        return self.bar() / self.norm2()

    def norm(self) -> Float64:
        """Returns the Euclidean length of the four components.

        Returns:
            `|self|`.
        """
        var v = self.im
        return sqrt(self.re * self.re + v.x * v.x + v.y * v.y + v.z * v.z)

    def norm2(self) -> Float64:
        """Returns the squared Euclidean length, `re^2 + im . im`.

        Returns:
            `|self|^2`.
        """
        return self.re * self.re + self.im.dot(self.im)

    def unit(self) -> Self:
        """Returns the unit quaternion in the same direction.

        The zero quaternion gives NaNs.

        Returns:
            `self / |self|`.
        """
        return self / self.norm()

    def normalize(mut self):
        """Divides every component by the length, in place.

        The zero quaternion becomes NaNs.
        """
        self /= self.norm()

    def slerp(self, q1: Self, t: Float64) -> Self:
        """Returns the spherical linear interpolation from `self` to `q1`.

        The length is interpolated linearly, and the direction along the
        great circle through the two directions (on the unit sphere in
        four dimensions), at constant speed. This interpolates quaternions,
        not rotations: `q1` and `-q1` are different end points.

        Args:
            q1: The end point (at `t = 1`).
            t: Where along the arc: 0 gives `self`, 1 gives `q1`; values
                outside `[0, 1]` extrapolate.

        Returns:
            The interpolated quaternion. If either end point is zero, the
            linear interpolation `(1 - t) self + t q1`; if their directions
            are equal, `self`'s direction; if they are opposite, NaNs (no
            arc is singled out).
        """
        var m0 = self.norm()
        var m1 = q1.norm()
        if m0 == 0.0 or m1 == 0.0:
            return self * (1.0 - t) + q1 * t
        var m = (1.0 - t) * m0 + t * m1
        var p0 = self / m0
        var p1 = q1 / m1
        # the angle between the directions from the chord lengths, accurate
        # at every angle (acos of the dot product loses half the digits of
        # a small angle and can leave [-1, 1] by rounding)
        var sum_len = (p0 + p1).norm()
        if sum_len == 0.0:
            var n = nan[DType.float64]()
            return Self(n, n, n, n)
        var theta = 2.0 * atan2((p0 - p1).norm(), sum_len)
        if theta == 0.0:
            return m * p0
        var p = (sin((1.0 - t) * theta) * p0 + sin(t * theta) * p1) / sin(theta)
        return m * p
