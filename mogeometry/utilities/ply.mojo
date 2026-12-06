# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Follows happly (https://github.com/nmwsharp/happly, MIT License, Copyright
# (c) 2018 Nick Sharp), the PLY reader geometry-central bundles: its
# `get_vertex_positions` and `get_face_indices`. The header parsing is adapted
# from MojoDEC's mojodec/routines/io/ply.mojo (MIT License, Copyright (c)
# 2026 Brian Rogoff).
# ===----------------------------------------------------------------------=== #
"""Reads a polygon mesh from a PLY file, ASCII or binary of either byte
order.

`read_ply()` returns the vertex positions (the `x`, `y`, `z` properties
of the `vertex` element) and the faces (the `vertex_indices` or
`vertex_index` list of the `face` element) as a `PlyMesh`. Other
elements and properties are skipped.

*Differences from happly, which geometry-central uses:*

- Coordinates may be of any numeric type (happly takes only `float` and
  `double`).
- ASCII `float` values are parsed as doubles and then rounded to
  `Float32`; happly parses them as floats directly. The two differ only
  for a decimal within a hair of halfway between two floats, which no
  program writing floats produces.

Examples:

```mojo
var ply = read_ply(data^, " in bunny.ply")
print(len(ply.positions), len(ply.faces))  # the vertex and face counts
```
"""

from mogeometry.utilities.scan import ByteReader
from mogeometry.utilities.vector3 import Vector3


struct PlyMesh(Movable):
    """Holds the vertex positions and faces of a PLY file."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var positions: List[Vector3]
    """The vertex positions, in the file's order."""
    var faces: List[List[Int]]
    """The faces, as lists of vertex indices (as in the file: not
    checked against the number of vertices)."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self):
        """Creates a mesh with no vertices and no faces."""
        self.positions = List[Vector3]()
        self.faces = List[List[Int]]()


def read_ply(
    var data: List[Byte], suffix: String = "", require_faces: Bool = True
) raises -> PlyMesh:
    """Reads the positions and faces of a PLY file.

    Args:
        data: The file's contents.
        suffix: Ends error messages (for example `" in bunny.ply"`).
        require_faces: Whether a file with no `face` element is an error
            (defaults to True; a point cloud has none, and then `faces` is
            empty).

    Returns:
        The positions and faces.

    Raises:
        Error: If the data does not start with `ply` or has no
            `end_header`; has a malformed header line, an unsupported
            format or property type, a negative element count, or a
            `property` line before any `element`; has no `vertex` element
            with `x`, `y`, and `z`, or (with `require_faces`) no `face`
            element with an integer `vertex_indices` (or `vertex_index`)
            list; or ends early.
    """
    var r = ByteReader(data^, "read_ply", suffix)
    var header = _Header(r)
    r.pos = header.data_start
    r.big_endian = header.format == _BIG_ENDIAN
    var ascii = header.format == _ASCII
    var out = PlyMesh()
    var have_vertices = False
    var have_faces = False
    for ref element in header.elements:
        if element.name == "vertex" and not have_vertices:
            _read_vertices(r, ascii, element, out.positions)
            have_vertices = True
        elif element.name == "face" and not have_faces:
            _read_faces(r, ascii, element, out.faces)
            have_faces = True
        else:
            for _ in range(element.count):
                for ref prop in element.properties:
                    _skip(r, ascii, prop)
    if not have_vertices:
        raise r.err("no vertex element")
    if not have_faces and require_faces:
        raise r.err("no face element")
    return out^


comptime _ASCII = 0
"""The `ascii` format."""
comptime _LITTLE_ENDIAN = 1
"""The `binary_little_endian` format."""
comptime _BIG_ENDIAN = 2
"""The `binary_big_endian` format."""

# scalar property types
comptime _INT8 = 0
"""The type code of `char` and `int8`."""
comptime _UINT8 = 1
"""The type code of `uchar` and `uint8`."""
comptime _INT16 = 2
"""The type code of `short` and `int16`."""
comptime _UINT16 = 3
"""The type code of `ushort` and `uint16`."""
comptime _INT32 = 4
"""The type code of `int` and `int32`."""
comptime _UINT32 = 5
"""The type code of `uint` and `uint32`."""
comptime _FLOAT32 = 6
"""The type code of `float` and `float32`."""
comptime _FLOAT64 = 7
"""The type code of `double` and `float64`."""


struct _Property(Copyable, Movable):
    """Describes a property of a PLY element: a scalar or a list."""

    var name: String
    """The property's name."""
    var type: Int
    """A scalar type code; the item type of a list."""
    var is_list: Bool
    """Whether the property is a list."""
    var count_type: Int
    """The type code of a list's length."""

    def __init__(
        out self,
        name: String,
        type: Int,
        is_list: Bool = False,
        count_type: Int = _UINT8,
    ):
        """Creates a property description.

        Args:
            name: The property's name.
            type: A scalar type code; the item type of a list.
            is_list: Whether the property is a list.
            count_type: The type code of a list's length.
        """
        self.name = name
        self.type = type
        self.is_list = is_list
        self.count_type = count_type


struct _Element(Copyable, Movable):
    """Describes an element of a PLY file: its name, count, and properties."""

    var name: String
    """The element's name (`vertex`, `face`, ...)."""
    var count: Int
    """How many of the element the file holds."""
    var properties: List[_Property]
    """The properties of each, in the file's order."""

    def __init__(out self, name: String, count: Int):
        """Creates an element description with no properties yet.

        Args:
            name: The element's name.
            count: How many of the element the file holds.
        """
        self.name = name
        self.count = count
        self.properties = List[_Property]()


struct _Header(Movable):
    """Holds what a PLY file's header declares."""

    var format: Int
    """The format (`_ASCII`, `_LITTLE_ENDIAN`, or `_BIG_ENDIAN`)."""
    var elements: List[_Element]
    """The elements, in the file's order."""
    var data_start: Int
    """The offset of the first byte after the header."""

    def __init__(out self, mut r: ByteReader) raises:
        """Parses the header of the file `r` reads.

        Args:
            r: The reader holding the file's contents.

        Raises:
            Error: If the header is missing, malformed, or unsupported.
        """
        var end = _find(r.data, "end_header")
        if not _starts_with(r.data, "ply") or end < 0:
            raise r.err("not a PLY file")
        # the data starts after the end_header line's newline
        var start = end
        while start < len(r.data) and r.data[start] != Byte(ord("\n")):
            start += 1
        self.data_start = start + 1
        # file bytes need not be UTF-8: invalid sequences become U+FFFD,
        # which no keyword matches
        var text = String(from_utf8_lossy=Span(r.data)[:end])
        var format = String()
        self.elements = List[_Element]()
        for line in text.splitlines():
            var words = line.split()
            if len(words) == 0:
                continue
            var key = words[0]
            # words a header line needs, past which it is malformed
            var need = 2 if key == "format" else 3
            if key == "property" and len(words) > 1 and words[1] == "list":
                need = 5
            if (
                key == "format" or key == "element" or key == "property"
            ) and len(words) < need:
                raise r.err(String("malformed header line [", line, "]"))
            if key == "format":
                format = String(words[1])
            elif key == "element":
                var count: Int
                try:
                    count = atol(words[2])
                except:
                    raise r.err(String("malformed header line [", line, "]"))
                if count < 0:
                    raise r.err("negative element count")
                self.elements.append(_Element(String(words[1]), count))
            elif key == "property":
                if len(self.elements) == 0:
                    raise r.err("property before any element")
                ref props = self.elements[len(self.elements) - 1].properties
                if words[1] == "list":
                    props.append(
                        _Property(
                            String(words[4]),
                            _type_code(r, String(words[3])),
                            True,
                            _type_code(r, String(words[2])),
                        )
                    )
                else:
                    props.append(
                        _Property(
                            String(words[2]), _type_code(r, String(words[1]))
                        )
                    )
        if format == "ascii":
            self.format = _ASCII
        elif format == "binary_little_endian":
            self.format = _LITTLE_ENDIAN
        elif format == "binary_big_endian":
            self.format = _BIG_ENDIAN
        else:
            raise r.err(String("unsupported format [", format, "]"))


def _type_code(r: ByteReader, t: String) raises -> Int:
    """Returns the code of a PLY scalar type name."""
    if t == "char" or t == "int8":
        return _INT8
    if t == "uchar" or t == "uint8":
        return _UINT8
    if t == "short" or t == "int16":
        return _INT16
    if t == "ushort" or t == "uint16":
        return _UINT16
    if t == "int" or t == "int32":
        return _INT32
    if t == "uint" or t == "uint32":
        return _UINT32
    if t == "float" or t == "float32":
        return _FLOAT32
    if t == "double" or t == "float64":
        return _FLOAT64
    raise r.err(String("unknown property type [", t, "]"))


def _type_size(t: Int) -> Int:
    """Returns the size in bytes of a scalar type code's values."""
    if t == _FLOAT64:
        return 8
    if t >= _INT32:
        return 4
    if t >= _INT16:
        return 2
    return 1


# ===----------------------------------------------------------------------=== #
# Data
# ===----------------------------------------------------------------------=== #


def _real(mut r: ByteReader, ascii: Bool, t: Int) raises -> Float64:
    """Reads one scalar of type `t`, as a double."""
    if ascii:
        var x = r.float_()
        if t == _FLOAT32:
            return Float64(Float32(x))
        return x
    if t == _FLOAT64:
        return r.binary[DType.float64]()
    if t == _FLOAT32:
        return Float64(r.binary[DType.float32]())
    return Float64(_int(r, ascii, t))


def _int(mut r: ByteReader, ascii: Bool, t: Int) raises -> Int:
    """Reads one scalar of integer type `t`."""
    if ascii:
        return r.int_()
    if t == _UINT8:
        return Int(r.binary[DType.uint8]())
    if t == _INT32:
        return Int(r.binary[DType.int32]())
    if t == _UINT32:
        return Int(r.binary[DType.uint32]())
    if t == _INT8:
        return Int(r.binary[DType.int8]())
    if t == _INT16:
        return Int(r.binary[DType.int16]())
    if t == _UINT16:
        return Int(r.binary[DType.uint16]())
    raise r.err("expected an integer property type")


def _count(mut r: ByteReader, ascii: Bool, t: Int) raises -> Int:
    """Reads a list's length, of integer type `t`.

    Binary counts are read as unsigned whatever their declared sign, as
    happly reads them."""
    if ascii:
        return r.int_()
    var size = _type_size(t)
    if size == 1:
        return Int(r.binary[DType.uint8]())
    if size == 2:
        return Int(r.binary[DType.uint16]())
    if size == 4 and t != _FLOAT32:
        return Int(r.binary[DType.uint32]())
    raise r.err("a list count must have an integer type")


def _skip(mut r: ByteReader, ascii: Bool, prop: _Property) raises:
    """Moves past one property's value, or all of a list's items."""
    var n = _count(r, ascii, prop.count_type) if prop.is_list else 1
    if ascii:
        for _ in range(n):
            _ = r.token_span()
    else:
        var size = _type_size(prop.type)
        r.require_items(n, size)
        r.skip(n * size)


def _read_vertices(
    mut r: ByteReader,
    ascii: Bool,
    element: _Element,
    mut positions: List[Vector3],
) raises:
    """Reads the vertex element's positions into `positions`."""
    # the coordinate (0, 1, 2) each property holds, or -1
    var axis = List[Int](length=len(element.properties), fill=-1)
    var found = 0
    var names: List[String] = ["x", "y", "z"]
    for k in range(3):
        for i in range(len(element.properties)):
            ref prop = element.properties[i]
            if prop.name == names[k] and not prop.is_list:
                axis[i] = k
                found += 1
                break
    if found < 3:
        raise r.err("vertices need x, y, and z properties")
    var n = element.count
    # a vertex takes at least one byte: check before allocating
    r.require_items(n, 1)
    positions.reserve(n)
    for _ in range(n):
        var p = Vector3.zero()
        for i in range(len(element.properties)):
            ref prop = element.properties[i]
            if axis[i] < 0:
                _skip(r, ascii, prop)
            else:
                p[axis[i]] = _real(r, ascii, prop.type)
        positions.append(p)


def _read_faces(
    mut r: ByteReader,
    ascii: Bool,
    element: _Element,
    mut faces: List[List[Int]],
) raises:
    """Reads the face element's vertex index lists into `faces`."""
    # happly looks for vertex_indices first, then vertex_index
    var index = -1
    for name in ["vertex_indices", "vertex_index"]:
        for i in range(len(element.properties)):
            ref prop = element.properties[i]
            if index < 0 and prop.is_list and prop.name == name:
                index = i
    if index < 0:
        raise r.err("faces need a vertex_indices list property")
    if element.properties[index].type >= _FLOAT32:
        raise r.err("face vertex indices must have an integer type")
    r.require_items(element.count, 1)
    faces.reserve(element.count)
    for _ in range(element.count):
        for i in range(len(element.properties)):
            ref prop = element.properties[i]
            if i != index:
                _skip(r, ascii, prop)
                continue
            var n = _count(r, ascii, prop.count_type)
            r.require_items(n, 1)
            var face = List[Int](capacity=n)
            for _ in range(n):
                face.append(_int(r, ascii, prop.type))
            faces.append(face^)


def _find(data: List[Byte], word: StringLiteral) -> Int:
    """Returns the offset of the first occurrence of `word` in `data`, or
    -1."""
    var w = word.as_bytes()
    for i in range(len(data) - len(w) + 1):
        var found = True
        for j in range(len(w)):
            if data[i + j] != w[j]:
                found = False
                break
        if found:
            return i
    return -1


def _starts_with(data: List[Byte], word: StringLiteral) -> Bool:
    """Returns whether `data` starts with `word`."""
    var w = word.as_bytes()
    if len(data) < len(w):
        return False
    for j in range(len(w)):
        if data[j] != w[j]:
            return False
    return True
