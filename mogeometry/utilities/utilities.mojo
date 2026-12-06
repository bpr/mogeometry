# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/utilities/utilities.h
# (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Provides the constants and scalar arithmetic of geometry-central's
`utilities.h` that the rest of the port uses.

These are `PI`, `clamp`, `regularize_angle`, C's `fmin` and `fmax` (which
geometry-central calls through `std::`), `libm_pow` and `libm_exp`, the C
library's `pow` and `exp`, which are more accurate than Mojo's, and
`libm_fmod`, the C library's `fmod` (exact, with the dividend's sign, as
geometry-central's `std::fmod`); and `RandomGenerator`, the random numbers
of geometry-central's `randomReal`, `randomIndex`, and `unitRand`, and of
`std::discrete_distribution`, drawn exactly as the C++ standard library
(libstdc++) draws them, so a seeded run gives geometry-central's numbers.

*Differences from geometry-central:* not ported are the memory,
type-name, and permutation helpers (C++ plumbing), `INVALID_IND` (handles
will say which index is invalid), `randomInt` and `randomNormal` (no
user yet). geometry-central's random helpers share one global generator
seeded from `std::random_device`; here each algorithm that draws takes a
`RandomGenerator` or a seed, so runs repeat.

Examples:

```mojo
print(clamp(1.5, 0.0, 1.0))  # 1.0
print(regularize_angle(-PI / 2) == 3 * PI / 2)  # True
print(libm_pow(2.0, 0.5))  # 1.4142135623730951
var rng = RandomGenerator(42)
print(rng.uniform_real(0.0, 1.0))  # std::uniform_real_distribution's draw
```
"""

from std.ffi import external_call
from std.math import floor, isnan

comptime PI: Float64 = 3.1415926535897932384
"""Pi, as geometry-central writes it (the nearest double)."""


def clamp(val: Float64, low: Float64, high: Float64) -> Float64:
    """Returns `val` limited to the interval `[low, high]`.

    A NaN `val` passes through unchanged.

    Args:
        val: The value to clamp.
        low: The lower bound.
        high: The upper bound.

    Returns:
        `high` if `val > high`, `low` if `val < low`, else `val`.
    """
    if val > high:
        return high
    if val < low:
        return low
    return val


def regularize_angle(theta: Float64) -> Float64:
    """Returns `theta` mapped into `[0, 2 pi)` by adding a multiple of
    `2 pi`.

    Args:
        theta: An angle in radians.

    Returns:
        The equivalent angle in `[0, 2 pi)`.
    """
    return theta - 2 * PI * floor(theta / (2 * PI))


def libm_pow(x: Float64, y: Float64) -> Float64:
    """Returns `x` to the power `y`, by the C library's `pow`.

    Mojo's `**` with a fractional exponent is off by up to ~5e-12
    relative (see AGENTS.md, Known toolchain bugs); this is correctly
    rounded to within an ulp, as geometry-central's `std::pow` is.

    Args:
        x: The base.
        y: The exponent.

    Returns:
        `x ** y`.
    """
    return external_call["pow", Float64](x, y)


def libm_exp(x: Float64) -> Float64:
    """Returns `e` to the power `x`, by the C library's `exp`.

    Mojo's `std.math.exp` on `Float64` is off by up to ~35,000 ulps
    (~8e-12 relative; see AGENTS.md, Known toolchain bugs); this is
    within an ulp, as geometry-central's `std::exp` is.

    Args:
        x: The exponent.

    Returns:
        `e ** x`.
    """
    return external_call["exp", Float64](x)


def fmin(a: Float64, b: Float64) -> Float64:
    """Returns the smaller of `a` and `b`, ignoring a NaN, as C's `fmin`.

    Args:
        a: A number.
        b: A number.

    Returns:
        The smaller argument; the other one if either is NaN.
    """
    if isnan(a):
        return b
    if isnan(b):
        return a
    return a if a < b else b


def fmax(a: Float64, b: Float64) -> Float64:
    """Returns the larger of `a` and `b`, ignoring a NaN, as C's `fmax`.

    Args:
        a: A number.
        b: A number.

    Returns:
        The larger argument; the other one if either is NaN.
    """
    if isnan(a):
        return b
    if isnan(b):
        return a
    return a if a > b else b


def libm_fmod(x: Float64, y: Float64) -> Float64:
    """Returns the remainder of `x / y` with the sign of `x`, by the C
    library's `fmod` (exact, as geometry-central's `std::fmod` is).

    Args:
        x: The dividend.
        y: The divisor.

    Returns:
        `x - n y` for the integer `n` that rounds `x / y` toward zero.
    """
    return external_call["fmod", Float64](x, y)


# ===----------------------------------------------------------------------=== #
# Random numbers
# ===----------------------------------------------------------------------=== #

comptime _MT_N = 624
comptime _MT_M = 397


struct RandomGenerator(Copyable, Movable):
    """Draws random numbers as the C++ standard library does: the
    Mersenne Twister `std::mt19937`, with libstdc++'s (GCC 15)
    `uniform_real_distribution<double>`, `uniform_int_distribution`, and
    `discrete_distribution`.

    geometry-central draws from a global `std::mt19937` through
    `randomReal`, `randomIndex`, and `unitRand`; a `RandomGenerator` seeded
    as that one is gives the same numbers.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _state: List[UInt32]
    """The 624 words of state."""
    var _i: Int
    """The next word to temper."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, seed: UInt32 = 5489):
        """Seeds the generator as `std::mt19937(seed)`.

        Args:
            seed: The seed (defaults to 5489, the standard's default).
        """
        self._state = List[UInt32](capacity=_MT_N)
        self._state.append(seed)
        for i in range(1, _MT_N):
            var prev = self._state[i - 1]
            self._state.append(
                UInt32(1812433253) * (prev ^ (prev >> 30)) + UInt32(i)
            )
        self._i = _MT_N

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def next_u32(mut self) -> UInt32:
        """Returns the next 32-bit output (`std::mt19937::operator()`).

        Returns:
            A uniformly random 32-bit word.
        """
        if self._i >= _MT_N:
            self._twist()
        var y = self._state[self._i]
        self._i += 1
        y ^= y >> 11
        y ^= (y << 7) & UInt32(0x9D2C5680)
        y ^= (y << 15) & UInt32(0xEFC60000)
        y ^= y >> 18
        return y

    def _twist(mut self):
        """Regenerates the state words."""
        for i in range(_MT_N):
            var y = (self._state[i] & UInt32(0x80000000)) | (
                self._state[(i + 1) % _MT_N] & UInt32(0x7FFFFFFF)
            )
            var x = self._state[(i + _MT_M) % _MT_N] ^ (y >> 1)
            if (y & 1) != 0:
                x ^= UInt32(0x9908B0DF)
            self._state[i] = x
        self._i = 0

    def canonical(mut self) -> Float64:
        """Returns a double uniform in `[0, 1)` from two outputs, as
        libstdc++'s `std::generate_canonical<double, 53>`.

        Returns:
            `(a + b 2^32) / 2^64` for the next two outputs `a`, `b`, or the
            largest double below 1 if that rounds to 1.
        """
        var lo = Float64(self.next_u32())
        var hi = Float64(self.next_u32())
        var r = (lo + hi * 4294967296.0) / 18446744073709551616.0
        if r >= 1.0:
            return 0.99999999999999989  # nextafter(1, 0)
        return r

    def uniform_real(mut self, low: Float64, high: Float64) -> Float64:
        """Returns a double uniform in `[low, high)`, as
        `std::uniform_real_distribution<double>(low, high)` (and
        geometry-central's `randomReal`).

        Args:
            low: The lower bound.
            high: The upper bound.

        Returns:
            `canonical() * (high - low) + low`.
        """
        var u = self.canonical()
        var prod = u * (high - low)
        return prod + low

    def unit_rand(mut self) -> Float64:
        """Returns a double uniform in `[0, 1)` (geometry-central's
        `unitRand`).

        Returns:
            `uniform_real(0, 1)`.
        """
        return self.uniform_real(0.0, 1.0)

    def random_index(mut self, size: Int) -> Int:
        """Returns an index uniform in `[0, size)`, as
        `std::uniform_int_distribution<size_t>(0, size - 1)` (and
        geometry-central's `randomIndex`): Lemire's multiply-and-reject on
        32-bit outputs.

        Args:
            size: The number of indices, in `1 .. 2^32`.

        Returns:
            The index.
        """
        debug_assert(
            1 <= size <= 4294967296,
            "random_index: expected a size in [1, 2^32], found ",
            size,
        )
        if size == 4294967296:
            return Int(self.next_u32())
        var range32 = UInt64(size)
        var product = UInt64(self.next_u32()) * range32
        var low = product & 0xFFFFFFFF
        if low < range32:
            # (-range) mod range, in 32 bits
            var threshold = (4294967296 - range32) % range32
            while low < threshold:
                product = UInt64(self.next_u32()) * range32
                low = product & 0xFFFFFFFF
        return Int(product >> 32)

    def discrete(mut self, cumulative: List[Float64]) -> Int:
        """Returns an index drawn with the probabilities whose running
        sums are `cumulative`, as `std::discrete_distribution`.

        Args:
            cumulative: The running sums `discrete_cumulative()` returns.

        Returns:
            The first index whose running sum is at least a uniform draw
            from `[0, 1)`; 0 for fewer than two weights.
        """
        if len(cumulative) == 0:
            return 0
        var p = self.canonical()
        # lower_bound
        var lo = 0
        var hi = len(cumulative)
        while lo < hi:
            var mid = (lo + hi) // 2
            if cumulative[mid] < p:
                lo = mid + 1
            else:
                hi = mid
        return lo


def discrete_cumulative(weights: List[Float64]) -> List[Float64]:
    """Returns the running sums of normalized weights that
    `std::discrete_distribution` draws from.

    Args:
        weights: Nonnegative weights, not all zero.

    Returns:
        Each weight divided by their sum, summed in order, with the last
        set to 1; empty for fewer than two weights (every draw is then 0).
    """
    var out = List[Float64]()
    if len(weights) < 2:
        return out^
    var total = 0.0
    for w in weights:
        total += w
    var run = 0.0
    for i in range(len(weights)):
        var p = weights[i] / total
        run = p if i == 0 else run + p
        out.append(run)
    out[len(out) - 1] = 1.0
    return out^
