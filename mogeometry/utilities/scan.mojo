# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Adapted from MojoDEC's mojodec/routines/io/scan.mojo
# (https://github.com/bpr/MojoDEC, MIT License, Copyright (c) 2026 Brian
# Rogoff): the byte reader, its number scanning, and `write_float`.
# ===----------------------------------------------------------------------=== #
"""Reads the bytes of a mesh file: ASCII numbers, binary values, and
lines.

`ByteReader` holds a whole file and a position in it. It parses ASCII
numbers in place, without a `String` per token, reads binary values of
either byte order, and can confine itself to one line at a time for
line-based formats (OBJ, OFF). `write_float` writes a double as text
that reads back exactly.

geometry-central reads files with C++ streams; this module has no
counterpart there. Decimal numbers are parsed correctly rounded, as C++'s
`>> double` does: Clinger's exact fast path, and Mojo's `atof` (also
correctly rounded) for the rest.

Examples:

```mojo
var r = ByteReader.open("mesh.obj", "read_obj")  # holds "v 1.5 -2"
while r.next_line():
    var key = r.token()  # "v"
    var x = r.float_()  # 1.5
    var y = r.int_()  # -2
```
"""

from std.bit import byte_swap
from std.memory import bitcast, unsafe_memcpy
from std.os import stat
from std.sys import Endian, size_of

from mogeometry.errors import GeometryError


struct ByteReader(Movable):
    """Reads the bytes of a file, from a cursor.

    Text methods stop at `end`: the end of the data, or, after
    `next_line`, the end of the current line.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var data: List[Byte]
    """The file's contents."""
    var pos: Int
    """The offset of the next byte to read."""
    var end: Int
    """Where reading stops: `len(data)`, or the end of the current line."""
    var _next_line: Int
    """Where the line after the current one starts."""
    var big_endian: Bool
    """Whether binary values are big-endian."""
    var context: String
    """Prefixes error messages, for example `"read_obj"`."""
    var suffix: String
    """Ends error messages, for example `" in mesh.obj"`."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self, var data: List[Byte], context: String, suffix: String = ""
    ):
        """Creates a reader at the start of `data`, for little-endian binary
        values.

        Args:
            data: The file's contents.
            context: Prefixes error messages.
            suffix: Ends error messages.
        """
        self.end = len(data)
        self.data = data^
        self.pos = 0
        self._next_line = 0
        self.big_endian = False
        self.context = context
        self.suffix = suffix

    # ===------------------------------------------------------------------=== #
    # Factory methods
    # ===------------------------------------------------------------------=== #

    @staticmethod
    def open(path: String, context: String) raises GeometryError -> Self:
        """Returns a reader over the contents of a file; error messages end
        with the file's name.

        Args:
            path: The file.
            context: Prefixes error messages.

        Returns:
            The reader, at offset 0.

        Raises:
            GeometryError: If the file cannot be read.
        """
        return Self(read_file_bytes(path), context, String(" in ", path))

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def err(self, message: String) -> GeometryError:
        """Returns an error with this reader's context.

        Args:
            message: What went wrong.

        Returns:
            `"<context>: <message><suffix>"`.
        """
        return GeometryError(.format, t"{self.context}: {message}{self.suffix}")

    # Lines

    def next_line(mut self) -> Bool:
        """Confines reading to the next line (without its line break or
        `\\r`); the first call gives the first line.

        Returns:
            False if no line is left.
        """
        var n = len(self.data)
        if self._next_line >= n:
            self.pos = n
            self.end = n
            return False
        # SAFETY: `i` is not negative (`_next_line` only grows from 0) and is
        # below `n`, the length of the data, at each read; the last is at
        # `i - 1 >= start`.
        var p = self.data.unsafe_ptr()
        var start = self._next_line
        var i = start
        while i < n and p.unsafe_offset(i)[] != Byte(ord("\n")):
            i += 1
        self._next_line = i + 1
        if i > start and p.unsafe_offset(i - 1)[] == Byte(ord("\r")):
            i -= 1
        self.pos = start
        self.end = i
        return True

    def whole(mut self):
        """Lifts the confinement to one line: reads on to the end of the
        data, from the start of the line after the current one."""
        self.pos = min(self._next_line, len(self.data))
        self.end = len(self.data)

    def line_text(self) -> String:
        """Returns the current line (all of it, wherever `pos` is), for
        error messages.

        Returns:
            The line's text.
        """
        var start = self.pos
        var p = self.data.unsafe_ptr()
        # SAFETY: `pos`, where `start` begins, is at most the length of the data
        # (the methods that move it see to that), so `start - 1` is in it.
        while start > 0 and p.unsafe_offset(start - 1)[] != Byte(ord("\n")):
            start -= 1
        return self._text(start, self.end)

    # Text

    def skip_space(mut self):
        """Moves past white space (to `end` at most)."""
        var p = self.data.unsafe_ptr()
        # SAFETY: `pos` is not negative and is below `end`, which is at most the
        # length of the data, at each read.
        while self.pos < self.end and is_space(p.unsafe_offset(self.pos)[]):
            self.pos += 1

    def more(mut self) -> Bool:
        """Returns whether anything but white space is left before `end`.

        Returns:
            True if a token follows.
        """
        self.skip_space()
        return self.pos < self.end

    def skip_line(mut self):
        """Moves past the next line break (ignores `end`)."""
        var p = self.data.unsafe_ptr()
        var n = len(self.data)
        # SAFETY: `pos` is not negative and is below `n`, the length of the
        # data, at each read.
        while self.pos < n and p.unsafe_offset(self.pos)[] != Byte(ord("\n")):
            self.pos += 1
        if self.pos < n:
            self.pos += 1

    def token_span(mut self) raises GeometryError -> Tuple[Int, Int]:
        """Returns the offsets of the next whitespace-delimited token, and
        moves past it.

        Returns:
            Its start and end.

        Raises:
            GeometryError: If only white space is left.
        """
        self.skip_space()
        var start = self.pos
        var p = self.data.unsafe_ptr()
        # SAFETY: `pos` is not negative and is below `end`, which is at most the
        # length of the data, at each read.
        while self.pos < self.end and not is_space(p.unsafe_offset(self.pos)[]):
            self.pos += 1
        if start == self.pos:
            if self.end == len(self.data):
                raise self.err("file ends early")
            raise self.err(String(t"line ends early: [{self.line_text()}]"))
        return (start, self.pos)

    def token(mut self) raises GeometryError -> String:
        """Returns the next whitespace-delimited token.

        Returns:
            The token.

        Raises:
            GeometryError: If only white space is left.
        """
        var r = self.token_span()
        return self._text(r[0], r[1])

    def is_text(self, start: Int, end: Int, word: StringLiteral) -> Bool:
        """Returns whether `data[start:end]` is `word`.

        Args:
            start: The first offset.
            end: The offset after the last.
            word: The text to compare with.

        Returns:
            True if the bytes are `word`'s; False if the offsets are not a
            range of the data.
        """
        var w = word.as_bytes()
        if not (0 <= start <= end <= len(self.data)) or end - start != len(w):
            return False
        var p = self.data.unsafe_ptr()
        for i in range(len(w)):
            # SAFETY: `start + i` is below `end`, which is at most the length of
            # the data.
            if p.unsafe_offset(start + i)[] != w[i]:
                return False
        return True

    def float_(mut self) raises GeometryError -> Float64:
        """Returns the next token, as a float, correctly rounded.

        A decimal with a significand of at most 2^53 and a power of ten
        within 10^±22 is read in one pass: the significand and the power
        are exact doubles, so one multiply or divide rounds correctly
        (Clinger's fast path). Anything else goes to `atof`.

        Returns:
            The value.

        Raises:
            GeometryError: If only white space is left, or the token is not a
                number.
        """
        self.skip_space()
        if self.pos < self.end:
            # SAFETY: `pos` is below `end`, which is at most the length of the
            # data, and the scan reads nothing from `end` on.
            var t = _scan_number(self.data.unsafe_ptr(), self.pos, self.end)
            if t[2] != _OTHER:
                self.pos = t[0]
                return _token_float(t[1], t[2])
        var r = self.token_span()
        try:
            # raises on bytes that are not UTF-8, as on any non-number
            return atof(StringSpan(from_utf8=Span(self.data)[r[0] : r[1]]))
        except:
            raise self.err(String(t"not a number: {self._text(r[0], r[1])}"))

    def int_(mut self) raises GeometryError -> Int:
        """Returns the next token, as an integer.

        Returns:
            The value.

        Raises:
            GeometryError: If only white space is left, or the token is not an
                integer of at most 18 digits.
        """
        var r = self.token_span()
        guard case .some(v) = self.digits(r[0], r[1]) else:
            raise self.err(String(t"not an integer: {self._text(r[0], r[1])}"))
        return v

    def digits(self, start: Int, end: Int) -> Optional[Int]:
        """Returns the integer in `data[start:end]` if it is an optional
        sign and 1 to 18 decimal digits, else None.

        Args:
            start: The first offset.
            end: The offset after the last.

        Returns:
            The value, or None (also if the offsets are not a range of the
            data).
        """
        if not (0 <= start <= end <= len(self.data)):
            return None
        var p = self.data.unsafe_ptr()
        var i = start
        var negative = False
        # SAFETY: `i` runs from `start` and is below `end`, at most the length
        # of the data, at each read.
        if i < end and (
            p.unsafe_offset(i)[] == Byte(ord("-"))
            or p.unsafe_offset(i)[] == Byte(ord("+"))
        ):
            negative = p.unsafe_offset(i)[] == Byte(ord("-"))
            i += 1
        if i == end or end - i > 18:
            return None
        var v = 0
        while i < end:
            var c = Int(p.unsafe_offset(i)[]) - ord("0")
            if c < 0 or c > 9:
                return None
            v = 10 * v + c
            i += 1
        return -v if negative else v

    # Binary

    def binary[dtype: DType](mut self) raises GeometryError -> Scalar[dtype]:
        """Returns the next binary value, in the reader's byte order.

        Parameters:
            dtype: The value's type.

        Returns:
            The value.

        Raises:
            GeometryError: If fewer than `size_of[dtype]()` bytes are left.
        """
        comptime size = size_of[dtype]()
        if self.pos + size > len(self.data):
            raise self.err("file ends early")
        var x = Scalar[dtype](0)
        # SAFETY: the data has `size` bytes from `pos` on (checked above), `x`
        # is `size` bytes of its own, and any bytes are a value of the integer
        # and float types read here.
        unsafe_memcpy(
            dest=Pointer(to=x).unsafe_bitcast[Byte](),
            src=self.data.unsafe_ptr().unsafe_offset(self.pos),
            count=size,
        )
        self.pos += size
        if self.big_endian != (Endian.native() == .big):
            return _swap(x)
        return x

    def require_items(self, count: Int, size: Int) raises GeometryError:
        """Checks that `count` items of at least `size` bytes each are
        left, before allocating room for them.

        It does not compute `count * size`, which can overflow for a count
        read from a file.

        Args:
            count: The number of items.
            size: The size of each, in bytes (positive).

        Raises:
            GeometryError: If fewer are left, or `count` is negative.
        """
        if count < 0 or count > (len(self.data) - self.pos) // size:
            raise self.err("file ends early")

    def skip(mut self, count: Int) raises GeometryError:
        """Moves past `count` bytes.

        Args:
            count: The number of bytes.

        Raises:
            GeometryError: If fewer than `count` bytes are left, or `count` is
                negative.
        """
        if count < 0 or count > len(self.data) - self.pos:
            raise self.err("file ends early")
        self.pos += count

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _text(self, start: Int, end: Int) -> String:
        """Returns `data[start:end]` as text.

        File bytes need not be UTF-8: invalid sequences become U+FFFD.
        """
        return String(from_utf8_lossy=Span(self.data)[start:end])


def read_file_bytes(path: String) raises GeometryError -> List[Byte]:
    """Returns the contents of a file.

    Args:
        path: The file.

    Returns:
        Its bytes.

    Raises:
        GeometryError: If the file cannot be read.
    """
    var data: List[Byte]
    with open(path, "r") as f:
        # with the size known, the bytes are read in one call (8x faster
        # than reading to the end); then anything the size did not count,
        # for files that are not regular
        data = f.read_bytes(stat(path).st_size)
        var rest = f.read_bytes()
        if rest:
            data.extend(Span(rest))
    return data^


def is_space(b: Byte) -> Bool:
    """Returns whether `b` is white space as C's `isspace` has it: space,
    tab, line feed, vertical tab, form feed, carriage return.

    Args:
        b: The byte.

    Returns:
        True for white space.
    """
    return b == Byte(ord(" ")) or (b >= Byte(9) and b <= Byte(13))


def write_float(mut s: Some[Writer], x: Float64):
    """Writes `x` as text that reads back as exactly `x`.

    Mojo's `String(Float64)` drops a digit for about one in five
    consecutive integral doubles between about 1.8e16 and 1e23 (for
    example, the double after 3e16 prints as `3.000000000000001e+16`,
    which is the double before it); those values are written as exact
    integers.

    Args:
        s: The destination.
        x: The value.
    """
    var text = String(x)
    var a = abs(x)
    if a >= 9007199254740992.0 and a < 1.0e38:  # 2^53: integral from here
        try:
            if atof(text) != x:
                s.write(Int128(x))
                return
        except:
            pass
    s.write(text)


# ===----------------------------------------------------------------------=== #
# Number scanning
# ===----------------------------------------------------------------------=== #

comptime _INT: UInt8 = 0
"""A token kind: an integer of magnitude at most 2^53."""
comptime _FLOAT: UInt8 = 1
"""A token kind: a decimal with a fraction or an exponent."""
comptime _MINUS_ZERO: UInt8 = 2
"""A token kind: an integer written as `-0`."""
comptime _OTHER: UInt8 = 3
"""A token kind: anything the fast scan does not take."""


def _token_float(v: UInt64, kind: UInt8) -> Float64:
    """Returns the value of a token `_scan_number` took."""
    if kind == _INT:
        return Float64(Int64(v))
    if kind == _MINUS_ZERO:
        return -0.0
    return bitcast[.float64](v)


def _ends_token(p: Pointer[Byte, _], j: Int, end: Int) -> Bool:
    """Returns whether a token ends at `j`: at `end` or white space."""
    # SAFETY: the caller's `j` is at most `end`, so where it is read it is below
    # `end`, up to which the caller can read.
    return j == end or is_space(p.unsafe_offset(j)[])


def _scan_number(
    p: Pointer[Byte, _], start: Int, end: Int
) -> Tuple[Int, UInt64, UInt8]:
    """Scans the token at `p[start]` (not white space), reading no further
    than `end`: returns the offset after it, its bits, and its kind
    (`_OTHER` when the slow path must judge it)."""
    # first the common forms, short integers and decimals without an
    # exponent
    # SAFETY: the caller has a byte at `start` (so `start < end`) and can read
    # up to `end`; every other read is at a `j` just checked to be below `end`.
    var c0 = p.unsafe_offset(start)[]
    var negative = c0 == Byte(ord("-"))
    var i = start + Int(negative or c0 == Byte(ord("+")))
    var j = i
    var m = UInt64(0)  # wraps past 19 digits; then not used
    while j < end:
        var c = UInt64(p.unsafe_offset(j)[]) - UInt64(ord("0"))
        if c > 9:
            break
        m = 10 * m + c
        j += 1
    var digits = j - i
    if j < end and p.unsafe_offset(j)[] == Byte(ord(".")):
        j += 1
        var f0 = j
        while j < end:
            var c = UInt64(p.unsafe_offset(j)[]) - UInt64(ord("0"))
            if c > 9:
                break
            m = 10 * m + c
            j += 1
        var f = j - f0
        digits += f
        if (
            digits > 0
            and digits <= 19
            and _ends_token(p, j, end)
            and m <= UInt64(1) << 53
            and f <= 22
        ):
            var x = Float64(m) / _pow10(f)
            return (j, bitcast[.uint64](-x if negative else x), _FLOAT)
    elif digits > 0 and digits <= 15 and _ends_token(p, j, end):  # under 2^53
        if not negative:
            return (j, m, _INT)
        if m == 0:
            return (j, UInt64(0), _MINUS_ZERO)
        return (j, UInt64(-Int64(m)), _INT)
    return _scan_decimal(p, start, end)


def _scan_decimal(
    p: Pointer[Byte, _], start: Int, end: Int
) -> Tuple[Int, UInt64, UInt8]:
    """Scans the forms `_scan_number` leaves to it."""
    var i = start
    var negative = False
    # SAFETY: as in `_scan_number`, there is a byte at `start`, and every other
    # read is at an `i` just checked to be below `end`.
    var c0 = p.unsafe_offset(i)[]
    if c0 == Byte(ord("-")) or c0 == Byte(ord("+")):
        negative = c0 == Byte(ord("-"))
        i += 1
    var m: UInt64 = 0
    var nd = 0
    var s = i
    _digit_run(p, i, end, m, nd)
    var ok = i > s
    var integral = True
    var frac = 0
    if i < end and p.unsafe_offset(i)[] == Byte(ord(".")):
        integral = False
        i += 1
        var f0 = i
        _digit_run(p, i, end, m, nd)
        frac = i - f0
        ok = ok or frac > 0
    var e = 0
    if i < end and (
        p.unsafe_offset(i)[] == Byte(ord("e"))
        or p.unsafe_offset(i)[] == Byte(ord("E"))
    ):
        integral = False
        i += 1
        var e_negative = False
        if i < end and (
            p.unsafe_offset(i)[] == Byte(ord("-"))
            or p.unsafe_offset(i)[] == Byte(ord("+"))
        ):
            e_negative = p.unsafe_offset(i)[] == Byte(ord("-"))
            i += 1
        var e_start = i
        while i < end and i - e_start < 4:
            var c = Int(p.unsafe_offset(i)[]) - ord("0")
            if c < 0 or c > 9:
                break
            e = 10 * e + c
            i += 1
        ok = ok and i > e_start
        e = -e if e_negative else e
    if not (ok and _ends_token(p, i, end)):
        return (i, UInt64(0), _OTHER)
    if integral:
        if nd > 19 or m > UInt64(1) << 53:
            return (i, UInt64(0), _OTHER)
        if negative and m == 0:
            return (i, UInt64(0), _MINUS_ZERO)
        var value = Int64(m)
        return (i, UInt64(-value if negative else value), _INT)
    var p10 = e - frac
    if nd == 0:  # every digit 0, whatever the exponent
        return (i, bitcast[.uint64](-0.0 if negative else 0.0), _FLOAT)
    if nd <= 19 and m <= UInt64(1) << 53 and -22 <= p10 and p10 <= 22:
        var x = Float64(m)
        x = x * _pow10(p10) if p10 >= 0 else x / _pow10(-p10)
        return (i, bitcast[.uint64](-x if negative else x), _FLOAT)
    return (i, UInt64(0), _OTHER)


@inline(.always)
def _digit_run(
    p: Pointer[Byte, _], mut i: Int, n: Int, mut m: UInt64, mut nd: Int
):
    """Moves `i` past the decimal digits at `p[i]` (reading no further
    than `n`), appending them to `m`; `nd` counts the digits from the first
    that is not zero. Past 19 of those, `m` may have wrapped."""
    # SAFETY: `i` is below `n`, up to which the caller can read.
    while i < n:
        var c = UInt64(p.unsafe_offset(i)[]) - UInt64(ord("0"))
        if c > 9:
            return
        m = 10 * m + c
        nd += Int(m != 0)
        i += 1


@inline(.always)
def _pow10(k: Int) -> Float64:
    """Returns 10^k, exactly, for k from 0 to 22."""
    # every partial product is a power of ten up to 10^22, so exact
    var a = 10.0 if k & 1 else 1.0
    var b = 100.0 if k & 2 else 1.0
    var c = 1.0e4 if k & 4 else 1.0
    var d = 1.0e8 if k & 8 else 1.0
    var e = 1.0e16 if k & 16 else 1.0
    return ((a * b) * (c * d)) * e


def _swap[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    """Returns `x` with its bytes in the opposite order.

    Constraints:
        The size of `dtype` is 1, 2, 4, or 8 bytes.
    """
    comptime size = size_of[dtype]()
    comptime match size:
        case 1:
            return x
        case 2:
            return bitcast[dtype](byte_swap(bitcast[.uint16](x)))
        case 4:
            return bitcast[dtype](byte_swap(bitcast[.uint32](x)))
        case _:
            comptime assert size == 8, "unsupported value size"
            return bitcast[dtype](byte_swap(bitcast[.uint64](x)))
