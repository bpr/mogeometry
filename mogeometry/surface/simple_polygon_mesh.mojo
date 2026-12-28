# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# simple_polygon_mesh.h and src/surface/simple_polygon_mesh.cpp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Holds a mesh as plain lists, a polygon soup, and reads and writes mesh
files.

`SimplePolygonMesh` is a mesh as plain lists: faces as lists of vertex
indices, vertex positions, and optional texture coordinates at each face
corner. It reads OBJ, PLY, STL (ASCII or binary), and OFF files, writes
OBJ, and has the clean-ups a soup read from a file may need before it
becomes a `ManifoldSurfaceMesh` (merging duplicate vertices, dropping
unused vertices and bad or duplicate faces, triangulating, orienting
faces consistently), and two methods not in geometry-central:
`strip_repeated_faces`, which drops repeated faces keeping the others'
order, and `reorder`, which renumbers its elements for memory locality. `meshio`
builds meshes from it.

The readers produce what geometry-central's do: the same faces, the
same vertex order, and the same doubles (decimals are parsed correctly
rounded, as C++'s `>> double` does).

*Differences from geometry-central:*

- File types are a `MeshFileType` (`MeshFileType.OBJ`), not a string.
- Reading raises where geometry-central's stream parsing would leave
  zeros or garbage: a malformed number, a missing coordinate, a face
  index that is 0 or not a number (OBJ), a texture coordinate index out
  of range (geometry-central drops it), an OFF or binary STL file that
  ends early. A reader that raises leaves the mesh unchanged.
- OBJ: negative (relative) indices are resolved as the OBJ format has
  them (geometry-central does not take them). If some face corners have
  texture coordinates and others do not, all are dropped
  (geometry-central keeps lists that no longer line up with the faces).
- OFF: the counts may follow `OFF` on its line (`OFF 8 6 12`);
  geometry-central reads them only from the next line.
- `strip_duplicate_faces` keeps the first of each set of duplicates
  (geometry-central's unstable sort keeps one of them, which one being
  up to the C++ library).
- `triangulate` clips ears (`triangulate_polygon`), so a face that is
  not convex is covered once; geometry-central fans every face from its
  first vertex, which covers part of a non-convex face twice. Faces
  whose fan is a triangulation (strictly convex ones, for example) are
  split as geometry-central splits them. It splits the texture
  coordinates with the faces (geometry-central leaves them as they were,
  no longer lining up).
- `consistently_orient_faces(outward_orient=True)` decides outward by
  the even-odd rule along rays from deterministic points, and a patch's
  faces vote only where the two sides' parities differ.
  geometry-central's rays start from random points, and each votes for
  the side whose ray goes farther before it hits the mesh (inward when
  both escape). So it reverses a flat patch, and can turn a closed one
  inside out: a thick pipe whose bore (a tenth of its outer radius) has
  more faces than its outside, since across the bore is nearer than
  through the wall (every run of geometry-central's turned an outward
  pipe inward). And it builds its ray tracer from the polygons as they
  are, so it raises for any mesh that is not all triangles. The port traces each
  polygon's triangles (as `triangulate` makes them), and casts rays from at most
  256 faces of a patch (geometry-central from all of them).
- `read_mesh_from_file` returns the file type it used
  (geometry-central's overload with an output argument).
- Not ported: reading from a C++ stream (use `from_bytes`).

Examples:

```mojo
var soup = SimplePolygonMesh("bunny.obj")
_ = soup.strip_unused_vertices()
var mesh = ManifoldSurfaceMesh(soup.polygons)
```
"""

from std.collections import Dict
from std.hash import Hasher
from std.math import floor, sqrt
from std.memory import bitcast

from mogeometry.errors import GeometryError
from mogeometry.surface.element_order import (
    ElementOrder,
    ElementRenumbering,
    element_renumbering,
)
from mogeometry.surface.mesh_ray_tracer import MeshRayTracer
from mogeometry.utilities.element import INVALID_IND
from mogeometry.utilities.ply import read_ply
from mogeometry.utilities.polygon_triangulation import triangulate_polygon
from mogeometry.utilities.scan import ByteReader, read_file_bytes, write_float
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


struct MeshFileType(Equatable, ImplicitlyCopyable, Writable):
    """Names a mesh file format, or `DETECT` for the one a file name's
    extension gives."""

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime DETECT = MeshFileType(0)
    """The format named by the file's extension (`.obj`, `.ply`, `.stl`,
    `.off`, in any case)."""
    comptime OBJ = MeshFileType(1)
    """Wavefront OBJ."""
    comptime PLY = MeshFileType(2)
    """Stanford PLY, ASCII or binary."""
    comptime STL = MeshFileType(3)
    """STL, ASCII or binary."""
    comptime OFF = MeshFileType(4)
    """Object File Format."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _code: UInt8
    """The format's code, 0 to 4."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, code: UInt8):
        """Makes a file type from its code; use the named members instead.

        Args:
            code: 0 to 4.
        """
        self._code = code

    # ===------------------------------------------------------------------=== #
    # Factory methods
    # ===------------------------------------------------------------------=== #

    @staticmethod
    def from_name(name: String) raises GeometryError -> Self:
        """Returns the file type named `name`, in any case: `"obj"`,
        `"ply"`, `"stl"`, or `"off"`.

        Args:
            name: The name.

        Returns:
            The file type.

        Raises:
            GeometryError: If `name` is not one of the four.
        """
        var lower = name.lower()
        if lower == "obj":
            return Self.OBJ
        if lower == "ply":
            return Self.PLY
        if lower == "stl":
            return Self.STL
        if lower == "off":
            return Self.OFF
        raise GeometryError(.format, t"mesh file type {name} is not supported")

    @staticmethod
    def from_extension(filename: String) raises GeometryError -> Self:
        """Returns the file type a file name's extension gives
        (geometry-central's `detect_file_type`).

        Args:
            filename: The file name.

        Returns:
            The file type.

        Raises:
            GeometryError: If the name has no extension, or not a supported one.
        """
        guard case .some(dot) = filename.rfind(".") else:
            raise GeometryError(
                .format,
                (
                    t"could not auto-detect the file type of {filename} (no"
                    t" extension)"
                ),
            )
        var extension = String(filename[byte = dot + 1 :])
        try:
            return Self.from_name(extension)
        except:
            raise GeometryError(
                .format,
                (
                    t"detected file type {extension} for {filename}, which is"
                    t" not a supported mesh file type"
                ),
            )

    @staticmethod
    def resolve(filename: String, type: Self) raises GeometryError -> Self:
        """Returns `type`, or for `DETECT` the type `filename`'s extension
        gives.

        Args:
            filename: The file name.
            type: The type asked for.

        Returns:
            The file type.

        Raises:
            GeometryError: If `type` is `DETECT` and the extension is not
                supported.
        """
        if type == Self.DETECT:
            return Self.from_extension(filename)
        return type

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __eq__(self, other: Self) -> Bool:
        """Returns whether two file types are the same.

        Args:
            other: The other type.

        Returns:
            True if they are equal.
        """
        return self._code == other._code

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the type's name: `obj`, `ply`, `stl`, `off`, or `detect`.

        Args:
            writer: The destination.
        """
        match self:
            case Self.OBJ:
                writer.write("obj")
            case Self.PLY:
                writer.write("ply")
            case Self.STL:
                writer.write("stl")
            case Self.OFF:
                writer.write("off")
            case _:
                writer.write("detect")


struct SimplePolygonMesh(Copyable, Movable):
    """Holds a polygon mesh as plain lists, with no connectivity: a polygon
    soup."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var polygons: List[List[Int]]
    """The faces, each a list of vertex indices."""
    var vertex_coordinates: List[Vector3]
    """The vertex positions."""
    var param_coordinates: List[List[Vector2]]
    """Optional texture coordinates: empty, or one list per face, with a
    coordinate per corner in the face's vertex order."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self):
        """Makes an empty mesh."""
        self.polygons = List[List[Int]]()
        self.vertex_coordinates = List[Vector3]()
        self.param_coordinates = List[List[Vector2]]()

    def __init__(
        out self, filename: String, type: MeshFileType = MeshFileType.DETECT
    ) raises GeometryError:
        """Reads the mesh in a file.

        Args:
            filename: The file.
            type: Its format; by default, the one its extension names.

        Raises:
            GeometryError: If the type cannot be detected, or the file cannot be
                read or parsed.
        """
        self = Self()
        _ = self.read_mesh_from_file(filename, type)

    def __init__(
        out self,
        var polygons: List[List[Int]],
        var vertex_coordinates: List[Vector3],
    ):
        """Makes a mesh from its faces and vertex positions.

        Args:
            polygons: The faces, each a list of vertex indices.
            vertex_coordinates: The vertex positions.
        """
        self.polygons = polygons^
        self.vertex_coordinates = vertex_coordinates^
        self.param_coordinates = List[List[Vector2]]()

    def __init__(
        out self,
        var polygons: List[List[Int]],
        var vertex_coordinates: List[Vector3],
        var param_coordinates: List[List[Vector2]],
    ):
        """Makes a mesh from its faces, vertex positions, and texture
        coordinates.

        Args:
            polygons: The faces, each a list of vertex indices.
            vertex_coordinates: The vertex positions.
            param_coordinates: The texture coordinates of each face's
                corners.
        """
        self.polygons = polygons^
        self.vertex_coordinates = vertex_coordinates^
        self.param_coordinates = param_coordinates^

    # ===------------------------------------------------------------------=== #
    # Factory methods
    # ===------------------------------------------------------------------=== #

    @staticmethod
    def from_bytes(
        var data: List[Byte], type: MeshFileType
    ) raises GeometryError -> Self:
        """Reads the mesh in a file's contents.

        Args:
            data: The contents.
            type: Their format (not `DETECT`).

        Returns:
            The mesh.

        Raises:
            GeometryError: If `type` is `DETECT`, or the data cannot be parsed.
        """
        var mesh = Self()
        mesh.read_mesh_from_bytes(data^, type)
        return mesh^

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def n_faces(self) -> Int:
        """Returns the number of faces.

        Returns:
            `len(polygons)`.
        """
        return len(self.polygons)

    def n_vertices(self) -> Int:
        """Returns the number of vertices.

        Returns:
            `len(vertex_coordinates)`.
        """
        return len(self.vertex_coordinates)

    def has_parameterization(self) -> Bool:
        """Returns whether the mesh has texture coordinates.

        Returns:
            True if `param_coordinates` is not empty.
        """
        return len(self.param_coordinates) > 0

    def clear(mut self):
        """Empties every list."""
        self.polygons.clear()
        self.vertex_coordinates.clear()
        self.param_coordinates.clear()

    def merge_identical_vertices(mut self):
        """Merges the vertices with identical positions, keeping each
        position's first vertex, in order.

        Positions are compared with `==`, so `-0.0` and `0.0` are
        identical and a NaN is like nothing. STL files need it: they list
        each triangle's corners separately.
        """
        var merged = List[Vector3]()
        var new_index = List[Int](capacity=len(self.vertex_coordinates))
        var first = Dict[_PositionKey, Int]()
        for i in range(len(self.vertex_coordinates)):
            var p = self.vertex_coordinates[i]
            if p != p:  # a NaN coordinate: equal to nothing
                new_index.append(len(merged))
                merged.append(p)
                continue
            var key = _PositionKey(p)
            if case .some(index) = first.get(key):
                new_index.append(index)
            else:
                first[key^] = len(merged)
                new_index.append(len(merged))
                merged.append(p)
        self.vertex_coordinates = merged^
        for ref face in self.polygons:
            for ref i in face:
                i = new_index[i]

    def strip_unused_vertices(mut self) raises GeometryError -> List[Int]:
        """Removes the vertices no face uses, renumbering the rest in
        order.

        Returns:
            Each old vertex's new index, or `INVALID_IND` (-1) for a
            removed one.

        Raises:
            GeometryError: If a face has an index out of range (the mesh is
                unchanged).
        """
        var n = len(self.vertex_coordinates)
        var used = List[Bool](length=n, fill=False)
        for ref face in self.polygons:
            for i in face:
                if i < 0 or i >= n:
                    if i >= 0:
                        raise GeometryError(
                            .connectivity,
                            t"polygon list has index {i} >= num vertices {n}",
                        )
                    raise GeometryError(
                        .connectivity, t"polygon list has negative index {i}"
                    )
                used[i] = True
        var new_index = List[Int](length=n, fill=INVALID_IND)
        var kept = List[Vector3]()
        for i in range(n):
            if used[i]:
                new_index[i] = len(kept)
                kept.append(self.vertex_coordinates[i])
        self.vertex_coordinates = kept^
        for ref face in self.polygons:
            for ref i in face:
                i = new_index[i]
        return new_index^

    def reorder(
        mut self, order: ElementOrder
    ) raises GeometryError -> ElementRenumbering:
        """Renumbers the vertices and faces so that elements near each other
        on the surface are near each other in memory (texture coordinates
        move with their faces).

        A `ManifoldSurfaceMesh` built from the result has the new order,
        its edges and halfedges included. The `element_order` module
        describes the orders and what they save.

        Args:
            order: The order (`ElementOrder.INPUT` changes nothing).

        Returns:
            Each old vertex's and face's new index.

        Raises:
            GeometryError: If a face has a vertex index out of range (the mesh
                is unchanged).
        """
        var r = element_renumbering(
            self.polygons, self.vertex_coordinates, order
        )
        if order == ElementOrder.INPUT:
            return r^
        var nv = len(self.vertex_coordinates)
        var nf = len(self.polygons)
        var positions = List[Vector3](length=nv, fill=Vector3.zero())
        for i in range(nv):
            positions[r.new_vertex[i]] = self.vertex_coordinates[i]
        var polygons = List[List[Int]](length=nf, fill=List[Int]())
        for f in range(nf):
            ref poly = self.polygons[f]
            var face = List[Int](capacity=len(poly))
            for v in poly:
                face.append(r.new_vertex[v])
            polygons[r.new_face[f]] = face^
        if self.has_parameterization():
            var params = List[List[Vector2]](length=nf, fill=List[Vector2]())
            for f in range(nf):
                params[r.new_face[f]] = List[Vector2](
                    copy=self.param_coordinates[f]
                )
            self.param_coordinates = params^
        self.vertex_coordinates = positions^
        self.polygons = polygons^
        return r^

    def strip_faces_with_duplicate_vertices(mut self):
        """Removes every face that lists a vertex twice."""
        self._strip_invalid_faces(False, True)

    def strip_invalid_faces(mut self):
        """Removes every face with fewer than 3 vertices, a vertex index
        out of range, or a vertex listed twice."""
        self._strip_invalid_faces(True, True)

    def strip_duplicate_faces(mut self):
        """Removes every face with the same set of vertices as another,
        keeping the first.

        The faces left are sorted by their sorted vertex lists (as
        geometry-central leaves them).
        """
        var keys = List[List[Int]](capacity=len(self.polygons))
        for ref face in self.polygons:
            var k = face.copy()
            sort(k)
            keys.append(k^)
        var order = _stable_order(len(keys), _LexicographicLess(keys.copy()))
        var faces = List[List[Int]]()
        var params = List[List[Vector2]]()
        var i = 0
        while i < len(order):
            var keep = order[i]
            faces.append(self.polygons[keep].copy())
            if self.has_parameterization():
                params.append(self.param_coordinates[keep].copy())
            var start = i
            i += 1
            while i < len(order) and keys[order[start]] == keys[order[i]]:
                i += 1
        self.polygons = faces^
        self.param_coordinates = params^

    def strip_repeated_faces(mut self):
        """Removes every face with the same vertices (as a multiset) as an
        earlier one, keeping the order of the rest (not in
        geometry-central: `strip_duplicate_faces()` sorts the faces, as
        geometry-central's does).

        Faces are compared within groups of the same lowest vertex, so the
        work is linear unless many faces share their lowest vertex.
        """
        var nf = len(self.polygons)
        var nv = len(self.vertex_coordinates)
        var n_buckets = nv + 3
        # bucket 0: empty faces; 1: a negative index; 2 + v: lowest vertex
        # v; nv + 2: lowest index out of range
        var bucket = List[Int](capacity=nf)
        for ref face in self.polygons:
            if len(face) == 0:
                bucket.append(0)
                continue
            var low = face[0]
            for v in face:
                low = min(low, v)
            if low < 0:
                bucket.append(1)
            elif low >= nv:
                bucket.append(nv + 2)
            else:
                bucket.append(low + 2)
        var start = List[Int](length=n_buckets + 1, fill=0)
        for b in bucket:
            start[b + 1] += 1
        for b in range(n_buckets):
            start[b + 1] += start[b]
        var fill = start.copy()
        var order = List[Int](length=nf, fill=0)
        for f in range(nf):
            order[fill[bucket[f]]] = f
            fill[bucket[f]] += 1
        var keep = List[Bool](length=nf, fill=True)
        for b in range(n_buckets):
            for i in range(start[b], start[b + 1]):
                var f = order[i]
                for j in range(start[b], i):
                    var g = order[j]
                    if keep[g] and _same_vertices(
                        self.polygons[f], self.polygons[g]
                    ):
                        keep[f] = False
                        break
        self._keep_faces(keep)

    def triangulate(mut self) raises GeometryError:
        """Splits each face into triangles by ear clipping (and its texture
        coordinates with it).

        Each face is triangulated by `triangulate_polygon`, so the
        triangles of a face that is a simple polygon (after projection onto
        the coordinate plane most nearly perpendicular to its area vector)
        cover it exactly, turning its way. A strictly convex face, and any
        face whose fan from its first vertex is a triangulation of it, gets
        that fan, as in geometry-central; geometry-central fans every face,
        so a non-convex face's triangles overlap.

        Raises:
            GeometryError: If a face has fewer than 3 vertices or a vertex index
                of a face of more than 3 is out of range (the mesh is
                unchanged).
        """
        var faces = List[List[Int]]()
        var params = List[List[Vector2]]()
        for f in range(len(self.polygons)):
            ref poly = self.polygons[f]
            if len(poly) <= 2:
                raise GeometryError(
                    .connectivity, "SimplePolygonMesh has degree < 3 polygon"
                )
            if len(poly) == 3:
                faces.append(poly.copy())
                if self.has_parameterization():
                    params.append(self.param_coordinates[f].copy())
                continue
            var corners = triangulate_polygon(self.vertex_coordinates, poly)
            for t in range(0, len(corners), 3):
                var i = corners[t]
                var j = corners[t + 1]
                var k = corners[t + 2]
                faces.append([poly[i], poly[j], poly[k]])
                if self.has_parameterization():
                    ref uv = self.param_coordinates[f]
                    params.append([uv[i], uv[j], uv[k]])
        self.polygons = faces^
        if self.has_parameterization():
            self.param_coordinates = params^

    def consistently_orient_faces(
        mut self, outward_orient: Bool = True
    ) raises GeometryError:
        """Reverses faces so that each patch of faces joined by manifold
        edges is consistently oriented, and, by default, faces outward.

        The patches are oriented greedily from each one's first face. A
        non-orientable patch is left with a seam where neighbors disagree.
        Then, with `outward_orient`, each patch is reversed if its faces
        point into the solid the mesh bounds: rays are cast both ways from
        points on (up to 256 of) its faces, and a face votes for the side
        whose ray crosses the mesh an even number of times (the outside, by
        the even-odd rule) when the other side's crosses it an odd number;
        the patch follows the majority. A closed patch inside another (a
        cavity) thus faces inward, out of the solid between them. A patch
        that gets no majority (a flat or open patch both sides of which
        see the outside) keeps its first face's orientation. Texture
        coordinates are reversed with their faces.

        Args:
            outward_orient: Whether to orient the patches outward.

        Raises:
            GeometryError: With `outward_orient`, if a vertex index is out of
                range or a vertex a face uses is not finite.
        """
        # each face side: its edge's vertices in order, its face, and its
        # place in the face
        var lo = List[Int]()
        var hi = List[Int]()
        var side_face = List[Int]()
        var side_local = List[Int]()
        var canonical = List[Bool]()
        for f in range(len(self.polygons)):
            ref face = self.polygons[f]
            var d = len(face)
            for j in range(d):
                var a = face[j]
                var b = face[(j + 1) % d]
                lo.append(min(a, b))
                hi.append(max(a, b))
                side_face.append(f)
                side_local.append(j)
                canonical.append(a < b)
        var order = _stable_order(len(lo), _PairLess(lo.copy(), hi.copy()))
        # each face side's neighbor across a manifold edge (or -1), and
        # whether the two faces agree there as they are
        var start_of = List[Int](capacity=len(self.polygons) + 1)
        start_of.append(0)
        for ref face in self.polygons:
            start_of.append(start_of[len(start_of) - 1] + len(face))
        var neighbor = List[Int](length=len(lo), fill=-1)
        var same = List[Bool](length=len(lo), fill=True)
        var i = 0
        while i < len(order):
            var s = order[i]
            var j = i + 1
            while (
                j < len(order)
                and lo[order[j]] == lo[s]
                and hi[order[j]] == hi[s]
            ):
                j += 1
            if j - i == 2:  # exactly two sides: a manifold edge
                var t = order[i + 1]
                var agree = canonical[s] != canonical[t]
                var a = start_of[side_face[s]] + side_local[s]
                var b = start_of[side_face[t]] + side_local[t]
                neighbor[a] = side_face[t]
                same[a] = agree
                neighbor[b] = side_face[s]
                same[b] = agree
            i = j
        # breadth first over each patch, flipping as needed
        var processed = List[Bool](length=len(self.polygons), fill=False)
        var patch = List[Int](length=len(self.polygons), fill=0)
        var n_patches = 0
        var queue_face = List[Int]()
        var queue_flip = List[Bool]()
        for first in range(len(self.polygons)):
            if processed[first]:
                continue
            n_patches += 1
            queue_face.clear()
            queue_flip.clear()
            queue_face.append(first)
            queue_flip.append(False)
            var head = 0
            while head < len(queue_face):
                var f = queue_face[head]
                var flip = queue_flip[head]
                head += 1
                if processed[f]:
                    continue
                processed[f] = True
                patch[f] = n_patches - 1
                if flip:
                    self.polygons[f].reverse()
                    if self.has_parameterization():
                        self.param_coordinates[f].reverse()
                for k in range(start_of[f], start_of[f + 1]):
                    var g = neighbor[k]
                    if g < 0 or processed[g]:
                        continue
                    queue_face.append(g)
                    queue_flip.append(same[k] == flip)
        if not outward_orient:
            return
        var votes = _outward_votes(self, patch, n_patches)
        for f in range(len(self.polygons)):
            if votes[patch[f]] < 0:
                self.polygons[f].reverse()
                if self.has_parameterization():
                    self.param_coordinates[f].reverse()

    def read_mesh_from_file(
        mut self, filename: String, type: MeshFileType = MeshFileType.DETECT
    ) raises GeometryError -> MeshFileType:
        """Replaces this mesh with the one in a file.

        Args:
            filename: The file.
            type: Its format; by default, the one its extension names.

        Returns:
            The format read (the detected one, for `DETECT`).

        Raises:
            GeometryError: If the type cannot be detected, or the file cannot be
                read or parsed (the mesh is then unchanged).
        """
        var t = MeshFileType.resolve(filename, type)
        var data: List[Byte]
        try:
            data = read_file_bytes(filename)
        except e:
            raise GeometryError(.file, t"couldn't open file {filename}: {e}")
        self._read(data^, t, String(" in ", filename))
        return t

    def read_mesh_from_bytes(
        mut self, var data: List[Byte], type: MeshFileType
    ) raises GeometryError:
        """Replaces this mesh with the one in a file's contents.

        Args:
            data: The contents.
            type: Their format (not `DETECT`).

        Raises:
            GeometryError: If `type` is `DETECT`, or the data cannot be parsed
                (the mesh is then unchanged).
        """
        if type == MeshFileType.DETECT:
            raise GeometryError(
                .value, "read_mesh_from_bytes: the file type must be given"
            )
        self._read(data^, type, "")

    def write_mesh(
        self, filename: String, type: MeshFileType = MeshFileType.DETECT
    ) raises GeometryError:
        """Writes the mesh to a file.

        Only OBJ is supported, as in geometry-central; numbers are written
        so that they read back exactly.

        Args:
            filename: The file.
            type: Its format; by default, the one its extension names.

        Raises:
            GeometryError: If the type is not OBJ, or the file cannot be
                written.
        """
        var t = MeshFileType.resolve(filename, type)
        var text = String()
        self.write_mesh_to(text, t)
        try:
            with open(filename, "w") as f:
                f.write(text)
        except e:
            raise GeometryError(
                .file, t"couldn't open output file {filename}: {e}"
            )

    def write_mesh_to(
        self, mut out: Some[Writer], type: MeshFileType
    ) raises GeometryError:
        """Writes the mesh as the text of a file.

        Args:
            out: The destination.
            type: The format: only OBJ is supported.

        Raises:
            GeometryError: If the type is not OBJ.
        """
        if type != MeshFileType.OBJ:
            raise GeometryError(
                .format, t"write mesh file type {type} not supported"
            )
        out.write("# Mesh exported from mogeometry\n")
        out.write("#  vertices: ", len(self.vertex_coordinates), "\n")
        out.write("#     faces: ", len(self.polygons), "\n\n")
        for p in self.vertex_coordinates:
            out.write("v ")
            write_float(out, p.x)
            out.write(" ")
            write_float(out, p.y)
            out.write(" ")
            write_float(out, p.z)
            out.write("\n")
        for ref coords in self.param_coordinates:
            for c in coords:
                out.write("vt ")
                write_float(out, c.x)
                out.write(" ")
                write_float(out, c.y)
                out.write("\n")
        var corner = 0
        for ref face in self.polygons:
            out.write("f")
            for i in face:
                out.write(" ", i + 1)
                if self.has_parameterization():
                    corner += 1
                    out.write("/", corner)
            out.write("\n")

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _strip_invalid_faces(
        mut self, remove_with_bad_indices: Bool, remove_with_repeats: Bool
    ):
        """Removes the faces with bad indices or fewer than 3 vertices,
        and the faces that list a vertex twice, as the flags ask.

        This is geometry-central's `strip_invalid_face_worker`; its
        separate flag for low degree is unused (it tests the bad-index
        flag).
        """
        var n = len(self.vertex_coordinates)
        var keep = List[Bool](capacity=len(self.polygons))
        for ref face in self.polygons:
            var cull = False
            if remove_with_bad_indices:
                if len(face) < 3:
                    cull = True
                for i in face:
                    if i < 0 or i >= n:
                        cull = True
            if remove_with_repeats and not cull:
                cull = _has_repeat(face)
            keep.append(not cull)
        self._keep_faces(keep)

    def _keep_faces(mut self, keep: List[Bool]):
        """Removes the faces whose `keep` is False (and their texture
        coordinates), in place, keeping the order of the rest."""
        var has_param = self.has_parameterization()
        var w = 0
        for f in range(len(self.polygons)):
            if not keep[f]:
                continue
            if w != f:
                self.polygons.swap_elements(w, f)
                if has_param:
                    self.param_coordinates.swap_elements(w, f)
            w += 1
        while len(self.polygons) > w:
            _ = self.polygons.pop()
        if has_param:
            while len(self.param_coordinates) > w:
                _ = self.param_coordinates.pop()

    def _read(
        mut self, var data: List[Byte], type: MeshFileType, suffix: String
    ) raises GeometryError:
        """Replaces this mesh with the one in a file's contents, `suffix`
        added to error messages."""
        match type:
            case MeshFileType.OBJ:
                self = _read_obj(ByteReader(data^, "read_obj", suffix))
            case MeshFileType.PLY:
                var ply = read_ply(data^, suffix)
                var faces = List[List[Int]]()
                var positions = List[Vector3]()
                swap(faces, ply.faces)
                swap(positions, ply.positions)
                self = Self(faces^, positions^)
            case MeshFileType.STL:
                self = _read_stl(ByteReader(data^, "read_stl", suffix))
            case MeshFileType.OFF:
                self = _read_off(ByteReader(data^, "read_off", suffix))
            case _:
                raise GeometryError(
                    .format, t"did not recognize mesh file type {type}"
                )


def union_meshes(meshes: List[SimplePolygonMesh]) -> SimplePolygonMesh:
    """Returns the meshes side by side in one: their vertices in order, and
    their faces renumbered to match.

    Texture coordinates are kept if every mesh has them.

    Args:
        meshes: The meshes.

    Returns:
        Their union.
    """
    var keep_coords = True
    for ref m in meshes:
        if not m.has_parameterization():
            keep_coords = False
    var out = SimplePolygonMesh()
    for ref m in meshes:
        var offset = len(out.vertex_coordinates)
        for p in m.vertex_coordinates:
            out.vertex_coordinates.append(p)
        for ref face in m.polygons:
            var f = List[Int](capacity=len(face))
            for i in face:
                f.append(i + offset)
            out.polygons.append(f^)
        if keep_coords:
            for ref c in m.param_coordinates:
                out.param_coordinates.append(c.copy())
    return out^


# ===----------------------------------------------------------------------=== #
# Readers
# ===----------------------------------------------------------------------=== #


def _read_obj(var r: ByteReader) raises GeometryError -> SimplePolygonMesh:
    """Reads an OBJ file's vertices, faces, and texture coordinates."""
    var mesh = SimplePolygonMesh()
    var coords = List[Vector2]()
    # each face's corners' texture coordinate indices
    var corner_coords = List[List[Int]]()
    var all_have_coords = True
    while r.next_line():
        if not r.more():
            continue
        var t = r.token_span()
        if r.is_text(t[0], t[1], "v"):
            var x = r.float_()
            var y = r.float_()
            var z = r.float_()
            mesh.vertex_coordinates.append(Vector3(x, y, z))
        elif r.is_text(t[0], t[1], "vt"):
            var u = r.float_()
            var v = r.float_() if r.more() else 0.0
            coords.append(Vector2(u, v))
        elif r.is_text(t[0], t[1], "f"):
            var face = List[Int]()
            var face_coords = List[Int]()
            while r.more():
                var c = r.token_span()
                var ind = _obj_corner(r, c[0], c[1])
                var position = _obj_index(
                    r, ind[0], len(mesh.vertex_coordinates), c
                )
                face.append(position)
                if ind[1] != 0:
                    face_coords.append(_obj_index(r, ind[1], len(coords), c))
                else:
                    all_have_coords = False
            mesh.polygons.append(face^)
            corner_coords.append(face_coords^)
    if all_have_coords and len(corner_coords) > 0:
        for ref fc in corner_coords:
            var uv = List[Vector2](capacity=len(fc))
            for i in fc:
                if i >= len(coords):
                    raise r.err(
                        String(
                            t"texture coordinate index {i + 1} out of range"
                            t" ({len(coords)} coordinates)"
                        )
                    )
                uv.append(coords[i])
            mesh.param_coordinates.append(uv^)
    return mesh^


def _obj_corner(
    r: ByteReader, start: Int, end: Int
) raises GeometryError -> Tuple[Int, Int]:
    """Returns the position and texture coordinate indices of a face
    corner `v`, `v/vt`, `v/vt/vn`, or `v//vn`, as written (1-based,
    negative for relative; 0 for an absent texture coordinate)."""
    var parts = List[Int]()
    var s = start
    var p = r.data.unsafe_ptr()
    for i in range(start, end + 1):
        # SAFETY: `i` is read only below `end`, and the callers pass the offsets
        # of a token, which are in the data.
        if i == end or p.unsafe_offset(i)[] == Byte(ord("/")):
            if i == s:
                parts.append(0)  # empty: absent
            else:
                match r.digits(s, i):
                    case .some(v) if v != 0:
                        parts.append(v)
                    case _:
                        raise r.err(
                            String(t"bad face index [{r._text(start, end)}]")
                        )
            s = i + 1
    if len(parts) > 3 or parts[0] == 0:
        raise r.err(String(t"bad face index [{r._text(start, end)}]"))
    return (parts[0], parts[1] if len(parts) > 1 else 0)


def _obj_index(
    r: ByteReader, written: Int, count: Int, token: Tuple[Int, Int]
) raises GeometryError -> Int:
    """Returns the 0-based index of an OBJ index as written: 1-based, or
    negative to count back from the last of the `count` so far."""
    if written > 0:
        return written - 1
    var i = count + written
    if i < 0:
        raise r.err(
            String(
                t"relative face index [{r._text(token[0], token[1])}] before"
                t" the start"
            )
        )
    return i


def _read_off(var r: ByteReader) raises GeometryError -> SimplePolygonMesh:
    """Reads an OFF file's vertices and faces."""
    var mesh = SimplePolygonMesh()
    # the header, and the counts after it on its line, if any
    if not _next_content_line(r):
        raise r.err("ran out of lines while parsing off file")
    var h = r.token_span()
    var p = r.data.unsafe_ptr()
    # SAFETY: the token's offsets are in the data, and it has at least three
    # bytes where they are read.
    if not (
        h[1] - h[0] >= 3
        and p.unsafe_offset(h[0])[] == Byte(ord("O"))
        and p.unsafe_offset(h[0] + 1)[] == Byte(ord("F"))
        and p.unsafe_offset(h[0] + 2)[] == Byte(ord("F"))
    ):
        raise r.err("does not seem to be valid OFF file")
    if not r.more():
        if not _next_content_line(r):
            raise r.err("ran out of lines while parsing off file")
    var n_vertices = r.int_()
    var n_faces = r.int_()
    # each vertex and face takes a line: check before allocating
    r.require_items(n_vertices, 2)
    r.require_items(n_faces, 2)
    mesh.vertex_coordinates.reserve(n_vertices)
    for _ in range(n_vertices):
        if not _next_content_line(r):
            raise r.err("ran out of lines while parsing off file")
        var x = r.float_()
        var y = r.float_()
        var z = r.float_()
        mesh.vertex_coordinates.append(Vector3(x, y, z))
    mesh.polygons.reserve(n_faces)
    for _ in range(n_faces):
        if not _next_content_line(r):
            raise r.err("ran out of lines while parsing off file")
        var degree = r.int_()
        r.require_items(degree, 1)
        var face = List[Int](capacity=degree)
        for _ in range(degree):
            face.append(r.int_())
        mesh.polygons.append(face^)
    return mesh^


def _next_content_line(mut r: ByteReader) -> Bool:
    """Moves to the next line that is not blank or a `#` comment."""
    while r.next_line():
        if r.more() and r.data[r.pos] != Byte(ord("#")):
            return True
    return False


def _read_stl(var r: ByteReader) raises GeometryError -> SimplePolygonMesh:
    """Reads an ASCII or binary STL file."""
    # ASCII if the first 5 bytes are "solid", in any case
    var ascii = len(r.data) >= 5
    var solid = "solid".as_bytes()
    for i in range(min(5, len(r.data))):
        var c = r.data[i]
        if c >= Byte(ord("A")) and c <= Byte(ord("Z")):
            c += 32
        if c != solid[i]:
            ascii = False
    if ascii:
        return _read_ascii_stl(r^)
    return _read_binary_stl(r^)


def _read_ascii_stl(
    var r: ByteReader,
) raises GeometryError -> SimplePolygonMesh:
    """Reads an ASCII STL file, each facet's corners as new vertices."""
    var mesh = SimplePolygonMesh()
    r.skip_line()  # the header
    while r.more():
        var t = r.token_span()
        if r.is_text(t[0], t[1], "endsolid"):
            break
        _expect(r, t, "facet")
        _expect(r, r.token_span(), "normal")
        var nx = r.float_()
        var ny = r.float_()
        var nz = r.float_()
        _expect(r, r.token_span(), "outer")
        _expect(r, r.token_span(), "loop")
        var face = List[Int]()
        while True:
            var u = r.token_span()
            if r.is_text(u[0], u[1], "endloop"):
                break
            _expect(r, u, "vertex")
            var x = r.float_()
            var y = r.float_()
            var z = r.float_()
            mesh.vertex_coordinates.append(Vector3(x, y, z))
            face.append(len(mesh.vertex_coordinates) - 1)
        _expect(r, r.token_span(), "endfacet")
        if len(face) < 3:
            raise r.err("a facet has fewer than 3 vertices")
        _orient(mesh, face, Vector3(nx, ny, nz))
        mesh.polygons.append(face^)
    return mesh^


def _expect(
    r: ByteReader, token: Tuple[Int, Int], word: StringLiteral
) raises GeometryError:
    """Raises unless the token is `word`."""
    if not r.is_text(token[0], token[1], word):
        raise r.err(
            String(
                t'failed to parse ASCII stl file: expected "{word}" but found'
                t' "{r._text(token[0], token[1])}"'
            )
        )


def _read_binary_stl(
    var r: ByteReader,
) raises GeometryError -> SimplePolygonMesh:
    """Reads a binary STL file, each facet's corners as new vertices."""
    var mesh = SimplePolygonMesh()
    r.skip(80)  # the header
    r.big_endian = False
    var n = Int(r.binary[.uint32]())
    r.require_items(n, 50)
    mesh.vertex_coordinates.reserve(3 * n)
    mesh.polygons.reserve(n)
    for _ in range(n):
        var normal = _binary_vector(r)
        var face = List[Int](capacity=3)
        for _ in range(3):
            mesh.vertex_coordinates.append(_binary_vector(r))
            face.append(len(mesh.vertex_coordinates) - 1)
        _orient(mesh, face, normal)
        mesh.polygons.append(face^)
        r.skip(2)  # the attribute byte count
    return mesh^


def _binary_vector(mut r: ByteReader) raises GeometryError -> Vector3:
    """Reads three little-endian `float32`s as a vector."""
    var x = Float64(r.binary[.float32]())
    var y = Float64(r.binary[.float32]())
    var z = Float64(r.binary[.float32]())
    return Vector3(x, y, z)


comptime _SAMPLED_FACES = 256
"""How many faces of a patch `consistently_orient_faces` casts rays from,
at most."""
comptime _RAYS_PER_FACE = 4
"""How many points of each such face it casts rays from (geometry-central's
number)."""


def _outward_votes(
    mesh: SimplePolygonMesh, patch: List[Int], n_patches: Int
) raises GeometryError -> List[Int]:
    """Returns each patch's votes for facing outward as it is (positive) or
    reversed (negative), by the even-odd rule along rays cast both ways from
    points on its faces (`consistently_orient_faces`).

    The points are a low-discrepancy sequence (Roberts' R2) over each face's
    triangles (by ear clipping, as `triangulate` makes them), so the result is
    deterministic; the rays go along the polygon's area vector. A point whose
    rays cross a triangle exactly on an edge or vertex does not vote.
    """
    ref polygons = mesh.polygons
    ref coords = mesh.vertex_coordinates
    var vertices = List[Int]()
    var faces = List[Int]()
    # each face's triangles, as corners of the face, from first_triangle[f]
    var corners = List[Int]()
    var first_triangle = List[Int](capacity=len(polygons) + 1)
    first_triangle.append(0)
    for f in range(len(polygons)):
        ref poly = polygons[f]
        if len(poly) >= 3:
            var triangles = triangulate_polygon(coords, poly)
            for t in range(0, len(triangles), 3):
                for k in range(t, t + 3):
                    corners.append(triangles[k])
                    vertices.append(poly[triangles[k]])
                faces.append(f)
        first_triangle.append(len(corners) // 3)
    var tracer = MeshRayTracer(coords.copy(), vertices^, faces^)
    var votes = List[Int](length=n_patches, fill=0)
    var size = List[Int](length=n_patches, fill=0)
    for f in range(len(polygons)):
        size[patch[f]] += 1
    var seen = List[Int](length=n_patches, fill=0)
    var sample = 0
    for f in range(len(polygons)):
        var p = patch[f]
        var stride = (size[p] + _SAMPLED_FACES - 1) // _SAMPLED_FACES
        seen[p] += 1
        if (seen[p] - 1) % stride != 0:
            continue
        ref poly = polygons[f]
        var d = len(poly)
        if d < 3:
            continue
        var p0 = coords[poly[0]]
        var normal = Vector3.zero()
        for i in range(2, d):
            normal += (coords[poly[i - 1]] - p0).cross(coords[poly[i]] - p0)
        if normal == Vector3.zero():
            continue
        for s in range(_RAYS_PER_FACE):
            var t = 3 * (first_triangle[f] + s % (d - 2))
            var q0 = coords[poly[corners[t]]]
            var q1 = coords[poly[corners[t + 1]]]
            var q2 = coords[poly[corners[t + 2]]]
            # a triangle turned against the polygon (where ear clipping
            # gave up: not a simple polygon) gives no points
            if (q1 - q0).cross(q2 - q0).dot(normal) <= 0.0:
                continue
            var n = Float64(sample)
            sample += 1
            var r1 = 0.5 + n * 0.7548776662466927
            var r2 = 0.5 + n * 0.5698402909980532
            r1 -= floor(r1)
            r2 -= floor(r2)
            var root = (
                (1.0 - sqrt(r1)) * q0
                + (sqrt(r1) * (1.0 - r2)) * q1
                + (sqrt(r1) * r2) * q2
            )
            var up = tracer._count_crossings(root, normal, f)
            var down = tracer._count_crossings(root, -normal, f)
            if up.ambiguous or down.ambiguous:
                continue
            if up.count % 2 == 0 and down.count % 2 == 1:
                votes[p] += 1
            elif up.count % 2 == 1 and down.count % 2 == 0:
                votes[p] -= 1
    return votes^


def _orient(mesh: SimplePolygonMesh, mut face: List[Int], normal: Vector3):
    """Reverses `face` if its first corner's normal opposes the facet's
    `normal`."""
    ref p = mesh.vertex_coordinates
    var face_normal = (p[face[1]] - p[face[0]]).cross(p[face[2]] - p[face[0]])
    if face_normal.dot(normal) < 0:
        face.reverse()


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


struct _PositionKey(Copyable, Equatable, Hashable):
    """Holds a position's bits, with `-0.0` as `0.0`, so that equal keys
    are equal (`==`) positions."""

    var x: UInt64
    """The bits of the x coordinate."""
    var y: UInt64
    """The bits of the y coordinate."""
    var z: UInt64
    """The bits of the z coordinate."""

    def __init__(out self, p: Vector3):
        """Makes the key of a position."""
        # adding 0.0 turns -0.0 into 0.0 and changes nothing else
        self.x = bitcast[.uint64](p.x + 0.0)
        self.y = bitcast[.uint64](p.y + 0.0)
        self.z = bitcast[.uint64](p.z + 0.0)

    def __eq__(self, other: Self) -> Bool:
        """Returns whether the keys' bits are equal."""
        return self.x == other.x and self.y == other.y and self.z == other.z

    def __hash__(self, mut hasher: Some[Hasher]):
        """Hashes the bits."""
        self.x.__hash__(hasher)
        self.y.__hash__(hasher)
        self.z.__hash__(hasher)


def _same_vertices(a: List[Int], b: List[Int]) -> Bool:
    """Returns whether two faces list the same vertices, each as many
    times."""
    var d = len(a)
    if len(b) != d:
        return False
    if d < 8:
        for x in a:
            var in_a = 0
            var in_b = 0
            for k in range(d):
                if a[k] == x:
                    in_a += 1
                if b[k] == x:
                    in_b += 1
            if in_a != in_b:
                return False
        return True
    var sa = a.copy()
    var sb = b.copy()
    sort(sa)
    sort(sb)
    return sa == sb


def _has_repeat(face: List[Int]) -> Bool:
    """Returns whether `face` lists an index twice."""
    var d = len(face)
    if d < 8:
        for i in range(d):
            for j in range(i + 1, d):
                if face[i] == face[j]:
                    return True
        return False
    var sorted = face.copy()
    sort(sorted)
    for i in range(1, d):
        if sorted[i] == sorted[i - 1]:
            return True
    return False


trait _Less:
    """Orders indices."""

    def less(self, a: Int, b: Int) -> Bool:
        """Returns whether index `a` comes before index `b`."""
        ...


struct _PairLess(_Less):
    """Orders indices by `(lo[i], hi[i])`."""

    var lo: List[Int]
    """The first key of each index."""
    var hi: List[Int]
    """The second key of each index."""

    def __init__(out self, var lo: List[Int], var hi: List[Int]):
        """Orders by the given keys."""
        self.lo = lo^
        self.hi = hi^

    def less(self, a: Int, b: Int) -> Bool:
        """Returns whether `(lo[a], hi[a])` comes before `(lo[b], hi[b])`."""
        if self.lo[a] != self.lo[b]:
            return self.lo[a] < self.lo[b]
        return self.hi[a] < self.hi[b]


struct _LexicographicLess(_Less):
    """Orders indices by `keys[i]`, lexicographically (as C++ compares
    vectors)."""

    var keys: List[List[Int]]
    """The key of each index."""

    def __init__(out self, var keys: List[List[Int]]):
        """Orders by the given keys."""
        self.keys = keys^

    def less(self, a: Int, b: Int) -> Bool:
        """Returns whether `keys[a]` comes before `keys[b]`."""
        ref x = self.keys[a]
        ref y = self.keys[b]
        for i in range(min(len(x), len(y))):
            if x[i] != y[i]:
                return x[i] < y[i]
        return len(x) < len(y)


def _stable_order(n: Int, less: Some[_Less]) -> List[Int]:
    """Returns the indices `0 ..< n` sorted by `less`, equal ones in index
    order, by a merge sort."""
    var a = List[Int](capacity=n)
    for i in range(n):
        a.append(i)
    var b = List[Int](length=n, fill=0)
    var width = 1
    while width < n:
        var lo = 0
        while lo < n:
            var mid = min(lo + width, n)
            var hi = min(lo + 2 * width, n)
            var i = lo
            var j = mid
            var k = lo
            while i < mid and j < hi:
                if less.less(a[j], a[i]):
                    b[k] = a[j]
                    j += 1
                else:
                    b[k] = a[i]
                    i += 1
                k += 1
            while i < mid:
                b[k] = a[i]
                i += 1
                k += 1
            while j < hi:
                b[k] = a[j]
                j += 1
                k += 1
            lo = hi
        swap(a, b)
        width *= 2
    return a^
