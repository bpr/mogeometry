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

from std.math import isfinite
from std.memory import bitcast
from std.sys import size_of

from mogeometry.errors import GeometryError
from mogeometry.utilities.scan import ByteReader, read_file_bytes, write_float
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
) raises GeometryError -> PlyMesh:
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
        GeometryError: If the data does not start with `ply` or has no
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


# ===----------------------------------------------------------------------=== #
# PLY data: every element and property (happly's PLYData)
# ===----------------------------------------------------------------------=== #


struct PlyFormat(Equatable, ImplicitlyCopyable, Writable):
    """Names the encoding of a PLY file's data."""

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime ASCII = PlyFormat(0)
    """Text, one element per line."""
    comptime BINARY = PlyFormat(1)
    """Binary, little-endian (`binary_little_endian`)."""
    comptime BINARY_BIG_ENDIAN = PlyFormat(2)
    """Binary, big-endian (`binary_big_endian`)."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _code: UInt8
    """The format's code: 0, 1, or 2."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, code: UInt8):
        """Makes a format from its code; use the named members instead.

        Args:
            code: 0, 1, or 2.
        """
        self._code = code

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __eq__(self, other: Self) -> Bool:
        """Returns whether two formats are the same.

        Args:
            other: The other format.

        Returns:
            True if they are equal.
        """
        return self._code == other._code

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the format's name in a PLY header.

        Args:
            writer: The writer.
        """
        match self._code:
            case 0:
                writer.write("ascii")
            case 1:
                writer.write("binary_little_endian")
            case _:
                writer.write("binary_big_endian")


struct PlyProperty(Copyable, Movable):
    """Holds one property of a PLY element: a value, or a list of values,
    for each element.

    Values of every type are held as `Float64`, which represents each of
    PLY's types exactly; `type` keeps the declared one.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var name: String
    """The property's name."""
    var type: Int
    """The values' type, as a code (see `type_name`)."""
    var is_list: Bool
    """Whether each element has a list of values."""
    var values: List[Float64]
    """The values; for a list property, all lists one after another."""
    var starts: List[Int]
    """For a list property, where each element's list starts in `values`,
    then the end (one more entry than elements); empty otherwise."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, name: String, type: Int, is_list: Bool):
        """Creates a property with no values yet.

        Args:
            name: The property's name.
            type: The values' type code.
            is_list: Whether each element has a list of values.
        """
        self.name = name
        self.type = type
        self.is_list = is_list
        self.values = List[Float64]()
        self.starts = List[Int]()
        if is_list:
            self.starts.append(0)

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def type_name(self) -> String:
        """Returns the name of the values' type, as a header writes it
        (`char`, `uchar`, `short`, `ushort`, `int`, `uint`, `float`,
        `double`).

        Returns:
            The name.
        """
        return _type_name(self.type)

    def size(self) -> Int:
        """Returns the number of elements the property has values for.

        Returns:
            The count.
        """
        return len(self.starts) - 1 if self.is_list else len(self.values)


struct PlyElement(Copyable, Movable):
    """Holds an element of a PLY file (`vertex`, `face`, ...): how many
    there are and their properties."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var name: String
    """The element's name."""
    var count: Int
    """How many of the element there are."""
    var properties: List[PlyProperty]
    """The properties, in the file's order."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, name: String, count: Int):
        """Creates an element with no properties.

        Args:
            name: The element's name.
            count: How many of the element there are.
        """
        self.name = name
        self.count = count
        self.properties = List[PlyProperty]()

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def has_property(self, name: String) -> Bool:
        """Returns whether the element has a property.

        Args:
            name: The property's name.

        Returns:
            True if it has one by that name.
        """
        for ref p in self.properties:
            if p.name == name:
                return True
        return False

    def property_names(self) -> List[String]:
        """Returns the names of the properties, in order.

        Returns:
            The names.
        """
        var out = List[String]()
        for ref p in self.properties:
            out.append(p.name)
        return out^

    def property(
        ref self, name: String
    ) raises GeometryError -> ref[
        List[PlyProperty]._InteriorOrigin[origin_of(self.properties)]
    ] PlyProperty:
        """Returns a property.

        Args:
            name: The property's name.

        Returns:
            A reference to it.

        Raises:
            GeometryError: If the element has no property by that name.
        """
        for i in range(len(self.properties)):
            if self.properties[i].name == name:
                # SAFETY: `i` is below the number of properties; the reference
                # has the list's origin, so it cannot outlive it.
                return self.properties.unsafe_ptr().unsafe_offset(i)[]
        raise GeometryError(
            .index, t"PLY: element {self.name} has no property {name}"
        )

    def add_property[
        dtype: DType
    ](mut self, name: String, values: List[Scalar[dtype]]) raises GeometryError:
        """Adds a property, replacing any of the same name.

        A 64-bit integer type (or `Int`) is written as `int` or `uint`
        (PLY has no 64-bit integers), so its values must fit in 32 bits.

        Parameters:
            dtype: The values' type: an integer type or `float32` or
                `float64`.

        Args:
            name: The property's name.
            values: One value for each element.

        Raises:
            GeometryError: If there is not one value per element, or a 64-bit
                value does not fit in 32 bits.
        """
        comptime code = _write_type[dtype]()
        if len(values) != self.count:
            raise GeometryError(
                .shape,
                (
                    t"PLY: property {name} has {len(values)} values for"
                    t" {self.count} elements of {self.name}"
                ),
            )
        var prop = PlyProperty(name, code, False)
        prop.values.reserve(len(values))
        for v in values:
            prop.values.append(_stored[dtype](v, name))
        self._replace(prop^)

    def add_list_property[
        dtype: DType
    ](
        mut self, name: String, values: List[List[Scalar[dtype]]]
    ) raises GeometryError:
        """Adds a list property, replacing any of the same name.

        Parameters:
            dtype: The values' type, as for `add_property`.

        Args:
            name: The property's name.
            values: One list for each element.

        Raises:
            GeometryError: If there is not one list per element, or a 64-bit
                value does not fit in 32 bits.
        """
        comptime code = _write_type[dtype]()
        if len(values) != self.count:
            raise GeometryError(
                .shape,
                (
                    t"PLY: list property {name} has {len(values)} lists for"
                    t" {self.count} elements of {self.name}"
                ),
            )
        var prop = PlyProperty(name, code, True)
        for ref l in values:
            for v in l:
                prop.values.append(_stored[dtype](v, name))
            prop.starts.append(len(prop.values))
        self._replace(prop^)

    def get_property[
        dtype: DType
    ](self, name: String) raises GeometryError -> List[Scalar[dtype]]:
        """Returns a property's values as a type that holds them exactly.

        As in happly, the property's type must be of the same kind as
        `dtype` (signed integers, unsigned integers, or floating point) and
        no wider: `float64` takes `float` and `double`, `int32` takes
        `char`, `short`, and `int`. 64-bit types (and `Int`) take the
        32-bit ones and narrower.

        Parameters:
            dtype: The type wanted.

        Args:
            name: The property's name.

        Returns:
            One value for each element.

        Raises:
            GeometryError: If there is no such scalar property, or its type is
                not one `dtype` holds.
        """
        ref prop = self.property(name)
        if prop.is_list:
            raise GeometryError(
                .format, t"PLY: property {name} is a list property"
            )
        _require_type[dtype](prop, False)
        var out = List[Scalar[dtype]](capacity=len(prop.values))
        for v in prop.values:
            out.append(_converted[dtype](v))
        return out^

    def get_list_property[
        dtype: DType
    ](self, name: String) raises GeometryError -> List[List[Scalar[dtype]]]:
        """Returns a list property's values as a type that holds them
        exactly (the types `get_property` accepts).

        Parameters:
            dtype: The type wanted.

        Args:
            name: The property's name.

        Returns:
            One list for each element.

        Raises:
            GeometryError: If there is no such list property, or its type is not
                one `dtype` holds.
        """
        ref prop = self.property(name)
        _require_list(prop)
        _require_type[dtype](prop, False)
        return _lists[dtype](prop)

    def get_list_property_any_sign[
        dtype: DType
    ](self, name: String) raises GeometryError -> List[List[Scalar[dtype]]]:
        """Returns a list property's values, accepting integers of either
        sign (no wider than `dtype`), converted as C does (`uint` 2^32 - 1
        becomes `int32` -1). For indices, which files store either way.

        Parameters:
            dtype: An integer type.

        Args:
            name: The property's name.

        Returns:
            One list for each element.

        Raises:
            GeometryError: If there is no such list property, or its type is not
                one `dtype` holds, of either sign.
        """
        ref prop = self.property(name)
        _require_list(prop)
        _require_type[dtype](prop, True)
        return _lists[dtype](prop)

    def _replace(mut self, var prop: PlyProperty):
        """Adds a property, removing any of the same name first."""
        var kept = List[PlyProperty]()
        for ref p in self.properties:
            if p.name != prop.name:
                kept.append(p.copy())
        kept.append(prop^)
        self.properties = kept^


struct PlyData(Copyable, Movable):
    """Holds a PLY file: its elements and their properties, and its
    comments (happly's `PLYData`).

    Read a file with `PlyData.read(path)` (or `PlyData(bytes)`); build one
    with `add_element` and the elements' `add_property`; write it with
    `write(path, format)` or `to_bytes(format)`.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var elements: List[PlyElement]
    """The elements, in the file's order."""
    var comments: List[String]
    """The `comment` lines, written after the format line."""
    var obj_info: List[String]
    """The `obj_info` lines, written after the comments."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self):
        """Creates data with no elements."""
        self.elements = List[PlyElement]()
        self.comments = List[String]()
        self.obj_info = List[String]()

    def __init__(
        out self, var data: List[Byte], suffix: String = ""
    ) raises GeometryError:
        """Reads the contents of a PLY file.

        Args:
            data: The file's bytes.
            suffix: Ends error messages (for example `" in bunny.ply"`).

        Raises:
            GeometryError: If the data is not a PLY file, its header is
                malformed or unsupported, a value does not fit its type, or it
                ends early.
        """
        var r = ByteReader(data^, "PlyData", suffix)
        var header = _Header(r)
        r.pos = header.data_start
        r.big_endian = header.format == _BIG_ENDIAN
        var ascii = header.format == _ASCII
        self.elements = List[PlyElement]()
        self.comments = header.comments.copy()
        self.obj_info = header.obj_info.copy()
        for ref e in header.elements:
            # each element takes at least a byte when it has properties
            if len(e.properties) > 0:
                r.require_items(e.count, 1)
            var element = PlyElement(e.name, e.count)
            for ref p in e.properties:
                element.properties.append(
                    PlyProperty(p.name, p.type, p.is_list)
                )
            for _ in range(e.count):
                for k in range(len(e.properties)):
                    ref decl = e.properties[k]
                    ref prop = element.properties[k]
                    if decl.is_list:
                        var n = _count(r, ascii, decl.count_type)
                        if n < 0:
                            raise r.err("negative list length")
                        r.require_items(n, 1)
                        for _ in range(n):
                            prop.values.append(_value(r, ascii, decl.type))
                        prop.starts.append(len(prop.values))
                    else:
                        prop.values.append(_value(r, ascii, decl.type))
            self.elements.append(element^)

    @staticmethod
    def read(path: String) raises GeometryError -> Self:
        """Reads a PLY file.

        Args:
            path: The file's path.

        Returns:
            Its contents.

        Raises:
            GeometryError: If the file cannot be read, or as `PlyData(bytes)`.
        """
        return Self(read_file_bytes(path), String(" in ", path))

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def has_element(self, name: String) -> Bool:
        """Returns whether there is an element.

        Args:
            name: The element's name.

        Returns:
            True if there is one by that name.
        """
        for ref e in self.elements:
            if e.name == name:
                return True
        return False

    def element_names(self) -> List[String]:
        """Returns the names of the elements, in order.

        Returns:
            The names.
        """
        var out = List[String]()
        for ref e in self.elements:
            out.append(e.name)
        return out^

    def element(
        ref self, name: String
    ) raises GeometryError -> ref[
        List[PlyElement]._InteriorOrigin[origin_of(self.elements)]
    ] PlyElement:
        """Returns an element.

        Args:
            name: The element's name.

        Returns:
            A reference to it.

        Raises:
            GeometryError: If there is no element by that name.
        """
        for i in range(len(self.elements)):
            if self.elements[i].name == name:
                # SAFETY: `i` is below the number of elements; the reference has
                # the list's origin, so it cannot outlive it.
                return self.elements.unsafe_ptr().unsafe_offset(i)[]
        raise GeometryError(.index, t"PLY: no element {name}")

    def add_element(mut self, name: String, count: Int) raises GeometryError:
        """Adds an element with no properties, after the others.

        Args:
            name: The element's name.
            count: How many of it there are.

        Raises:
            GeometryError: If there is already an element by that name, or the
                count is negative.
        """
        if self.has_element(name):
            raise GeometryError(.value, t"PLY: element {name} already exists")
        if count < 0:
            raise GeometryError(.format, "PLY: negative element count")
        self.elements.append(PlyElement(name, count))

    def get_vertex_positions(
        self, element: String = "vertex"
    ) raises GeometryError -> List[Vector3]:
        """Returns the positions held by an element's `x`, `y`, and `z`
        properties (`float` or `double`).

        Args:
            element: The element's name.

        Returns:
            One position for each element.

        Raises:
            GeometryError: If the element or a coordinate is missing or not of a
                floating-point type.
        """
        ref e = self.element(element)
        var x = e.get_property[.float64]("x")
        var y = e.get_property[.float64]("y")
        var z = e.get_property[.float64]("z")
        var out = List[Vector3](capacity=e.count)
        for i in range(e.count):
            out.append(Vector3(x[i], y[i], z[i]))
        return out^

    def add_vertex_positions(
        mut self, positions: List[Vector3]
    ) raises GeometryError:
        """Adds `double` properties `x`, `y`, and `z` to the `vertex`
        element, adding it if there is none.

        Args:
            positions: One position for each vertex.

        Raises:
            GeometryError: If the `vertex` element has another count.
        """
        if not self.has_element("vertex"):
            self.add_element("vertex", len(positions))
        var names: List[String] = ["x", "y", "z"]
        for c in range(3):
            var v = List[Float64](capacity=len(positions))
            for ref p in positions:
                v.append(p[c])
            self.element("vertex").add_property[.float64](names[c], v)

    def get_face_indices(self) raises GeometryError -> List[List[Int]]:
        """Returns the `face` element's vertex lists, from its
        `vertex_indices` or else `vertex_index` property, of any integer
        type and sign.

        Returns:
            One list of vertex indices for each face.

        Raises:
            GeometryError: If there is no such property.
        """
        if self.has_element("face"):
            ref f = self.element("face")
            for name in ["vertex_indices", "vertex_index"]:
                if f.has_property(name) and f.property(name).is_list:
                    try:
                        var lists = f.get_list_property_any_sign[.int](name)
                        var out = List[List[Int]](capacity=len(lists))
                        for ref l in lists:
                            var face = List[Int](capacity=len(l))
                            for v in l:
                                face.append(Int(v))
                            out.append(face^)
                        return out^
                    except:
                        pass
        raise GeometryError(
            .format,
            "PLY: no face vertex indices (vertex_indices or vertex_index)",
        )

    def add_face_indices(mut self, faces: List[List[Int]]) raises GeometryError:
        """Adds the `face` element's `vertex_indices` list property, as
        `int`, adding the element if there is none.

        Args:
            faces: Each face's vertex indices.

        Raises:
            GeometryError: If the `face` element has another count, or an index
                does not fit in 32 bits.
        """
        if not self.has_element("face"):
            self.add_element("face", len(faces))
        self.element("face").add_list_property[.int]("vertex_indices", faces)

    def to_bytes(self, format: PlyFormat) raises GeometryError -> List[Byte]:
        """Returns the contents of a PLY file holding the data.

        The header lists the comments, the `obj_info` lines, then each
        element and its properties. A list's length is written as a
        `uchar` (as happly writes it), or as a `uint` when some list of
        the property is longer than 255 (happly throws). ASCII values are
        written in the fewest digits that read back exactly.

        Args:
            format: The data's encoding.

        Returns:
            The file's bytes.

        Raises:
            GeometryError: If an element's property has values for a different
                number of elements.
        """
        var header = String("ply\nformat ", format, " 1.0\n")
        for ref c in self.comments:
            header += String("comment ", c, "\n")
        for ref c in self.obj_info:
            header += String("obj_info ", c, "\n")
        # each list property's count type: uchar, or uint if a list is long
        var count_types = List[List[Int]]()
        for ref e in self.elements:
            header += String("element ", e.name, " ", e.count, "\n")
            var types = List[Int]()
            for ref p in e.properties:
                if p.size() != e.count:
                    raise GeometryError(
                        .shape,
                        (
                            t"PLY: property {p.name} has values for {p.size()}"
                            t" elements of {e.name}, which has {e.count}"
                        ),
                    )
                if p.is_list:
                    var t = _UINT8
                    for i in range(e.count):
                        if p.starts[i + 1] - p.starts[i] > 255:
                            t = _UINT32
                    types.append(t)
                    header += String(
                        "property list ",
                        _type_name(t),
                        " ",
                        p.type_name(),
                        " ",
                        p.name,
                        "\n",
                    )
                else:
                    types.append(-1)
                    header += String(
                        "property ", p.type_name(), " ", p.name, "\n"
                    )
            count_types.append(types^)
        header += "end_header\n"
        var out = List[Byte](header.as_bytes())
        if format == PlyFormat.ASCII:
            var text = String()
            for ei in range(len(self.elements)):
                ref e = self.elements[ei]
                for i in range(e.count):
                    for k in range(len(e.properties)):
                        ref p = e.properties[k]
                        if k > 0:
                            text += " "
                        if p.is_list:
                            text += String(p.starts[i + 1] - p.starts[i])
                            for j in range(p.starts[i], p.starts[i + 1]):
                                text += " "
                                _write_ascii(text, p.values[j], p.type)
                        else:
                            _write_ascii(text, p.values[i], p.type)
                    text += "\n"
            out += List[Byte](text.as_bytes())
            return out^
        var big = format == PlyFormat.BINARY_BIG_ENDIAN
        for ei in range(len(self.elements)):
            ref e = self.elements[ei]
            for i in range(e.count):
                for k in range(len(e.properties)):
                    ref p = e.properties[k]
                    if p.is_list:
                        var n = p.starts[i + 1] - p.starts[i]
                        _write_binary(out, Float64(n), count_types[ei][k], big)
                        for j in range(p.starts[i], p.starts[i + 1]):
                            _write_binary(out, p.values[j], p.type, big)
                    else:
                        _write_binary(out, p.values[i], p.type, big)
        return out^

    def write(self, path: String, format: PlyFormat) raises GeometryError:
        """Writes the data to a PLY file.

        Args:
            path: The file's path.
            format: The data's encoding.

        Raises:
            GeometryError: As `to_bytes`, or if the file cannot be written.
        """
        var bytes = self.to_bytes(format)
        with open(path, "w") as f:
            f.write_bytes(bytes)


def _type_name(t: Int) -> String:
    """Returns the name happly writes for a type code."""
    if t == _INT8:
        return "char"
    if t == _UINT8:
        return "uchar"
    if t == _INT16:
        return "short"
    if t == _UINT16:
        return "ushort"
    if t == _INT32:
        return "int"
    if t == _UINT32:
        return "uint"
    if t == _FLOAT32:
        return "float"
    return "double"


def _write_type[dtype: DType]() -> Int:
    """Returns the type code a property of `dtype` values is written as."""
    comptime assert (
        dtype.is_integral() or dtype == DType.float32 or dtype == DType.float64
    ), "PLY: a property's type must be an integer type, float32, or float64"
    comptime if dtype == DType.float32:
        return _FLOAT32
    elif dtype == DType.float64:
        return _FLOAT64
    elif dtype.is_signed():
        comptime match size_of[dtype]():
            case 1:
                return _INT8
            case 2:
                return _INT16
            case _:
                return _INT32
    else:
        comptime match size_of[dtype]():
            case 1:
                return _UINT8
            case 2:
                return _UINT16
            case _:
                return _UINT32


def _stored[
    dtype: DType
](v: Scalar[dtype], name: String) raises GeometryError -> Float64:
    """Returns a value as stored, checking that a 64-bit integer fits the
    32-bit type it is written as."""
    comptime if dtype.is_floating_point():
        return Float64(v)
    else:
        comptime if size_of[dtype]() > 4:
            var i = Int(v)
            comptime if dtype.is_signed():
                if i < -(1 << 31) or i >= (1 << 31):
                    raise GeometryError(
                        .format,
                        (
                            t"PLY: value {i} of property {name} does not fit in"
                            t" a 32-bit int"
                        ),
                    )
            else:
                if v > Scalar[dtype](0xFFFFFFFF):
                    raise GeometryError(
                        .format,
                        (
                            t"PLY: value {v} of property {name} does not fit in"
                            t" a 32-bit uint"
                        ),
                    )
            return Float64(i)
        else:
            return Float64(Int(v))


def _converted[dtype: DType](v: Float64) -> Scalar[dtype]:
    """Returns a stored value as `dtype` (integers wrap, as C converts
    them, which matters only across signs)."""
    comptime if dtype.is_floating_point():
        return Scalar[dtype](v)
    else:
        return Scalar[dtype](Int(v))


def _require_type[
    dtype: DType
](prop: PlyProperty, any_sign: Bool) raises GeometryError:
    """Raises unless `dtype` holds the property's type: the same kind, no
    wider (either integer sign when `any_sign`)."""
    var t = prop.type
    var size = _type_size(t)
    var ok: Bool
    comptime if dtype.is_floating_point():
        ok = t >= _FLOAT32 and size <= size_of[dtype]()
    elif dtype.is_integral():
        var signed = t == _INT8 or t == _INT16 or t == _INT32
        comptime want_signed = dtype.is_signed()
        ok = (
            t < _FLOAT32
            and size <= size_of[dtype]()
            and (any_sign or signed == want_signed)
        )
    else:
        ok = False
    if not ok:
        raise GeometryError(
            .format,
            (
                t"PLY: property {prop.name} has type {prop.type_name()}, which"
                t" {dtype} does not hold"
            ),
        )


def _require_list(prop: PlyProperty) raises GeometryError:
    """Raises unless the property is a list property."""
    if not prop.is_list:
        raise GeometryError(
            .format, t"PLY: property {prop.name} is not a list property"
        )


def _lists[dtype: DType](prop: PlyProperty) -> List[List[Scalar[dtype]]]:
    """Returns a list property's lists, converted to `dtype`."""
    var n = len(prop.starts) - 1
    var out = List[List[Scalar[dtype]]](capacity=n)
    for i in range(n):
        var l = List[Scalar[dtype]](
            capacity=prop.starts[i + 1] - prop.starts[i]
        )
        for j in range(prop.starts[i], prop.starts[i + 1]):
            l.append(_converted[dtype](prop.values[j]))
        out.append(l^)
    return out^


def _value(
    mut r: ByteReader, ascii: Bool, t: Int
) raises GeometryError -> Float64:
    """Reads one value of type `t`, checking that an ASCII integer fits
    the type."""
    if t >= _FLOAT32:
        return _real(r, ascii, t)
    var v = _int(r, ascii, t)
    if ascii:
        var lo = 0
        var hi = (1 << 32) - 1
        match t:
            case == _INT8:
                lo = -128
                hi = 127
            case == _UINT8:
                hi = 255
            case == _INT16:
                lo = -32768
                hi = 32767
            case == _UINT16:
                hi = 65535
            case == _INT32:
                lo = -(1 << 31)
                hi = (1 << 31) - 1
            case _:
                pass
        if v < lo or v > hi:
            raise r.err(String(t"value {v} does not fit a {_type_name(t)}"))
    return Float64(v)


def _write_ascii(mut text: String, v: Float64, t: Int):
    """Writes a value of type `t` as text: an integer as one, a `double` in
    the fewest digits that read back as it, a `float` in the fewest that
    read back as the same `float` when Mojo's printing finds them (else as
    the double it is)."""
    if t == _FLOAT32 and isfinite(v):
        var short = String(Float32(v))
        try:
            if Float32(atof(short)) == Float32(v):
                text += short
                return
        except:
            pass
    if t >= _FLOAT32:
        write_float(text, v)
    else:
        text += String(Int(v))


def _write_binary(mut out: List[Byte], v: Float64, t: Int, big: Bool):
    """Appends a value as type `t`'s bytes, in either byte order."""
    var bits: UInt64
    var size = _type_size(t)
    match t:
        case == _FLOAT64:
            bits = bitcast[.uint64](v)
        case == _FLOAT32:
            bits = UInt64(bitcast[.uint32](Float32(v)))
        case _:
            # two's complement of the integer, truncated to the type's size
            bits = UInt64(Int64(Int(v)))
    for k in range(size):
        var shift = 8 * (size - 1 - k) if big else 8 * k
        out.append(Byte((bits >> UInt64(shift)) & 0xFF))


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
    var comments: List[String]
    """The `comment` lines' text, after `comment `."""
    var obj_info: List[String]
    """The `obj_info` lines' text, after `obj_info `."""

    def __init__(out self, mut r: ByteReader) raises GeometryError:
        """Parses the header of the file `r` reads.

        Args:
            r: The reader holding the file's contents.

        Raises:
            GeometryError: If the header is missing, malformed, or unsupported.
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
        self.comments = List[String]()
        self.obj_info = List[String]()
        for line in text.splitlines():
            var words = List(line.split())
            if len(words) == 0:
                continue
            var key = words[0]
            if key == "comment" or key == "obj_info":
                var rest = line.removeprefix(key)
                rest = rest.removeprefix(" ")
                if key == "comment":
                    self.comments.append(String(rest))
                else:
                    self.obj_info.append(String(rest))
                continue
            # words a header line needs, past which it is malformed
            var need = 2 if key == "format" else 3
            if key == "property" and len(words) > 1 and words[1] == "list":
                need = 5
            if (
                key == "format" or key == "element" or key == "property"
            ) and len(words) < need:
                raise r.err(String(t"malformed header line [{line}]"))
            match key:
                case "format":
                    format = String(words[1])
                case "element":
                    var count: Int
                    try:
                        count = atol(words[2])
                    except:
                        raise r.err(String(t"malformed header line [{line}]"))
                    if count < 0:
                        raise r.err("negative element count")
                    self.elements.append(_Element(String(words[1]), count))
                case "property":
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
                                String(words[2]),
                                _type_code(r, String(words[1])),
                            )
                        )
                case _:
                    pass
        match format:
            case "ascii":
                self.format = _ASCII
            case "binary_little_endian":
                self.format = _LITTLE_ENDIAN
            case "binary_big_endian":
                self.format = _BIG_ENDIAN
            case _:
                raise r.err(String(t"unsupported format [{format}]"))


def _type_code(r: ByteReader, t: String) raises GeometryError -> Int:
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
    raise r.err(String(t"unknown property type [{t}]"))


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


def _real(
    mut r: ByteReader, ascii: Bool, t: Int
) raises GeometryError -> Float64:
    """Reads one scalar of type `t`, as a double."""
    if ascii:
        var x = r.float_()
        if t == _FLOAT32:
            return Float64(Float32(x))
        return x
    if t == _FLOAT64:
        return r.binary[.float64]()
    if t == _FLOAT32:
        return Float64(r.binary[.float32]())
    return Float64(_int(r, ascii, t))


def _int(mut r: ByteReader, ascii: Bool, t: Int) raises GeometryError -> Int:
    """Reads one scalar of integer type `t`."""
    if ascii:
        return r.int_()
    if t == _UINT8:
        return Int(r.binary[.uint8]())
    if t == _INT32:
        return Int(r.binary[.int32]())
    if t == _UINT32:
        return Int(r.binary[.uint32]())
    if t == _INT8:
        return Int(r.binary[.int8]())
    if t == _INT16:
        return Int(r.binary[.int16]())
    if t == _UINT16:
        return Int(r.binary[.uint16]())
    raise r.err("expected an integer property type")


def _count(mut r: ByteReader, ascii: Bool, t: Int) raises GeometryError -> Int:
    """Reads a list's length, of integer type `t`.

    Binary counts are read as unsigned whatever their declared sign, as
    happly reads them."""
    if ascii:
        return r.int_()
    var size = _type_size(t)
    if size == 1:
        return Int(r.binary[.uint8]())
    if size == 2:
        return Int(r.binary[.uint16]())
    if size == 4 and t != _FLOAT32:
        return Int(r.binary[.uint32]())
    raise r.err("a list count must have an integer type")


def _skip(mut r: ByteReader, ascii: Bool, prop: _Property) raises GeometryError:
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
) raises GeometryError:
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
) raises GeometryError:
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
