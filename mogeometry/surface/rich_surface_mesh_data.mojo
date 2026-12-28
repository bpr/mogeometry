# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Follows geometry-central's
# include/geometrycentral/surface/rich_surface_mesh_data.h, .ipp, and
# src/surface/rich_surface_mesh_data.cpp (commit 019669d, MIT License,
# Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Stores a mesh, its geometry, and data on its elements in a PLY file.

`RichSurfaceMeshData` wraps a `PlyData` (`mogeometry.utilities.ply`) and
moves `MeshData` containers in and out of it: a property of the `vertex`
element holds one value per vertex, in the order the mesh's iterators
visit them (deleted elements skipped), and likewise `halfedge`, `corner`,
`edge`, `face`, and `boundaryloop`. `add_mesh_connectivity` stores the
faces as `vertex_indices` and the mesh's raw halfedge arrays (in
`gc_internal_*` elements), from which `read_manifold_mesh_and_data` and
`read_mesh_and_data` rebuild the same mesh, element for element, so the
data comes back on the right elements. Files are geometry-central's:
either library reads the other's.

*Differences from geometry-central:*

- No mesh pointer: the data records the tag of the mesh it was made
  for (`MeshTag`), each method that maps elements takes the mesh, and a
  different mesh, or the same one compressed since, raises.
  geometry-central's documentation says no operation is valid after the
  mesh changes; here flips and splits are fine as long as the element
  counts match what the file holds (a property of the wrong length
  raises, as there).
- Property types are a `DType` parameter (`get_vertex_property[DType.
  float64](mesh, "u")`), with happly's rules (`PlyElement.get_property`):
  a request takes the stored type when it is of the same kind and no
  wider. `Int` data is written as `int`, and must fit in 32 bits
  (geometry-central writes `size_t` data with an `unknown` type).
- An uncompressed mesh with boundary whose face arrays have grown keeps
  its boundary loops at the end of a longer face array; geometry-central
  stores the boundary halfedges' faces relative to that array but only
  the used part of it, so the mesh it reads back is broken. The port
  stores them relative to what it stores.
- Reading checks the stored arrays (indices in range, then
  `validate_connectivity`); geometry-central trusts them.
- `read_mesh_and_data` returns the general `SurfaceMesh` only for a file
  written from one; a file written from a `ManifoldSurfaceMesh` (whose
  halfedges include the boundary's, which the general mesh has none of)
  is read with `read_manifold_mesh_and_data`. geometry-central returns
  the manifold mesh behind its base class.
- The geometries own their mesh, so `get_geometry` and
  `get_intrinsic_geometry` take it (`data.get_geometry(mesh^)`).
- Reading and writing bytes (`PlyData(bytes)`, `to_bytes`) stand in for
  geometry-central's streams.

Examples:

```mojo
var data = RichSurfaceMeshData(geom.mesh())
data.add_mesh_connectivity(geom.mesh())
data.add_geometry(geom)
data.add_vertex_property(geom.mesh(), "heat", heat)  # a VertexData[Float64]
data.write("bunny_heat.ply")

var back = read_manifold_mesh_and_data("bunny_heat.ply")
var heat2 = back.data.get_vertex_property[.float64](back.mesh, "heat")
```
"""

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.edge_length_geometry import EdgeLengthGeometry
from mogeometry.surface.embedded_geometry_interface import EmbeddedGeometry
from mogeometry.surface.halfedge_element_types import (
    BoundaryLoop,
    Corner,
    Edge,
    Face,
    Halfedge,
    Vertex,
)
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.surface_mesh import SurfaceMesh
from mogeometry.surface.vertex_position_geometry import VertexPositionGeometry
from mogeometry.utilities.element import (
    ElementKind,
    ElementMesh,
    INVALID_IND,
    MESH_INDEX,
    MeshElement,
)
from mogeometry.utilities.mesh_data import MeshData
from mogeometry.utilities.ply import PlyData, PlyFormat
from mogeometry.utilities.scan import read_file_bytes
from mogeometry.utilities.vector3 import Vector3

comptime _NO_INDEX: UInt32 = 0xFFFFFFFF
"""How the stored arrays write `INVALID_IND` (PLY has no 64-bit type)."""


struct RichSurfaceMeshData(Copyable, Movable):
    """Holds PLY data for a mesh, with its elements' data as properties."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var ply: PlyData
    """The file's contents."""
    var output_format: PlyFormat
    """The encoding `write` and `to_bytes` use (default binary
    little-endian, as geometry-central's)."""
    var _tag: Int
    """The tag of the mesh the data is for."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, mesh: Some[ElementMesh]):
        """Creates empty data for a mesh (add its connectivity with
        `add_mesh_connectivity`).

        Args:
            mesh: The mesh.
        """
        self.ply = PlyData()
        self.output_format = PlyFormat.BINARY
        self._tag = mesh.mesh_tag()

    def __init__(out self, mesh: Some[ElementMesh], var ply: PlyData):
        """Wraps data read from a file, whose properties are taken to be on
        `mesh`'s elements.

        Args:
            mesh: The mesh.
            ply: The file's contents.
        """
        self.ply = ply^
        self.output_format = PlyFormat.BINARY
        self._tag = mesh.mesh_tag()

    @staticmethod
    def read(
        mesh: Some[ElementMesh], path: String
    ) raises GeometryError -> Self:
        """Reads a PLY file whose properties are on `mesh`'s elements (to
        read the mesh too, use `read_manifold_mesh_and_data`).

        Args:
            mesh: The mesh.
            path: The file's path.

        Returns:
            The data.

        Raises:
            GeometryError: If the file cannot be read or is not a valid PLY
                file.
        """
        return Self(mesh, PlyData.read(path))

    # ===------------------------------------------------------------------=== #
    # Getting properties
    # ===------------------------------------------------------------------=== #

    def get_element_property[
        ElementType: MeshElement, dtype: DType
    ](
        self, mesh: Some[ElementMesh], name: String
    ) raises GeometryError -> MeshData[ElementType, Scalar[dtype]]:
        """Returns a property of the elements of a kind as a container.

        Parameters:
            ElementType: The element handle type (`Vertex`, `Face`, ...).
            dtype: The value type wanted (see `PlyElement.get_property`
                for the stored types it takes).

        Args:
            mesh: The mesh the data is for.
            name: The property's name.

        Returns:
            The values (0 at deleted elements' indices).

        Raises:
            GeometryError: If `mesh` is not the data's mesh, the element or
                property is missing or of a type `dtype` does not hold, or
                it has not one value per element.
        """
        self._check(mesh)
        comptime kind = ElementType.KIND
        var element = _element_name(kind)
        var raw = self.ply.element(element).get_property[dtype](name)
        var n = _count(mesh, kind)
        if len(raw) != n:
            raise GeometryError(
                .format,
                (
                    t"RichSurfaceMeshData: property {name} has"
                    t" {len(raw)} values for {n} elements of {element}"
                ),
            )
        var out = MeshData[ElementType, Scalar[dtype]](mesh, Scalar[dtype](0))
        var k = 0
        for i in range(mesh.element_capacity(kind)):
            if mesh.has_element(kind, i):
                out[i] = raw[k]
                k += 1
        return out^

    def get_vertex_property[
        dtype: DType
    ](
        self, mesh: Some[ElementMesh], name: String
    ) raises GeometryError -> MeshData[Vertex, Scalar[dtype]]:
        """Returns a property of the vertices (`get_element_property`).

        Parameters:
            dtype: The value type wanted.

        Args:
            mesh: The mesh the data is for.
            name: The property's name.

        Returns:
            The values.

        Raises:
            GeometryError: As `get_element_property`.
        """
        return self.get_element_property[Vertex, dtype](mesh, name)

    def get_halfedge_property[
        dtype: DType
    ](
        self, mesh: Some[ElementMesh], name: String
    ) raises GeometryError -> MeshData[Halfedge, Scalar[dtype]]:
        """Returns a property of the halfedges (`get_element_property`).

        Parameters:
            dtype: The value type wanted.

        Args:
            mesh: The mesh the data is for.
            name: The property's name.

        Returns:
            The values.

        Raises:
            GeometryError: As `get_element_property`.
        """
        return self.get_element_property[Halfedge, dtype](mesh, name)

    def get_corner_property[
        dtype: DType
    ](
        self, mesh: Some[ElementMesh], name: String
    ) raises GeometryError -> MeshData[Corner, Scalar[dtype]]:
        """Returns a property of the corners (`get_element_property`).

        Parameters:
            dtype: The value type wanted.

        Args:
            mesh: The mesh the data is for.
            name: The property's name.

        Returns:
            The values.

        Raises:
            GeometryError: As `get_element_property`.
        """
        return self.get_element_property[Corner, dtype](mesh, name)

    def get_edge_property[
        dtype: DType
    ](
        self, mesh: Some[ElementMesh], name: String
    ) raises GeometryError -> MeshData[Edge, Scalar[dtype]]:
        """Returns a property of the edges (`get_element_property`).

        Parameters:
            dtype: The value type wanted.

        Args:
            mesh: The mesh the data is for.
            name: The property's name.

        Returns:
            The values.

        Raises:
            GeometryError: As `get_element_property`.
        """
        return self.get_element_property[Edge, dtype](mesh, name)

    def get_face_property[
        dtype: DType
    ](
        self, mesh: Some[ElementMesh], name: String
    ) raises GeometryError -> MeshData[Face, Scalar[dtype]]:
        """Returns a property of the faces (`get_element_property`).

        Parameters:
            dtype: The value type wanted.

        Args:
            mesh: The mesh the data is for.
            name: The property's name.

        Returns:
            The values.

        Raises:
            GeometryError: As `get_element_property`.
        """
        return self.get_element_property[Face, dtype](mesh, name)

    def get_boundary_loop_property[
        dtype: DType
    ](
        self, mesh: Some[ElementMesh], name: String
    ) raises GeometryError -> MeshData[BoundaryLoop, Scalar[dtype]]:
        """Returns a property of the boundary loops
        (`get_element_property`).

        Parameters:
            dtype: The value type wanted.

        Args:
            mesh: The mesh the data is for.
            name: The property's name.

        Returns:
            The values.

        Raises:
            GeometryError: As `get_element_property`.
        """
        return self.get_element_property[BoundaryLoop, dtype](mesh, name)

    def get_geometry(
        self, var mesh: ManifoldSurfaceMesh
    ) raises GeometryError -> VertexPositionGeometry:
        """Returns a geometry with the vertex positions the `vertex`
        element's `x`, `y`, and `z` properties hold.

        Args:
            mesh: The mesh the data is for (the geometry owns it).

        Returns:
            The geometry.

        Raises:
            GeometryError: If `mesh` is not the data's mesh, or a coordinate is
                missing or not `float` or `double`.
        """
        var x = self.get_vertex_property[.float64](mesh, "x")
        var y = self.get_vertex_property[.float64](mesh, "y")
        var z = self.get_vertex_property[.float64](mesh, "z")
        var positions = MeshData[Vertex, Vector3](mesh, Vector3.zero())
        for v in mesh.vertices():
            positions[v] = Vector3(x[v], y[v], z[v])
        return VertexPositionGeometry(mesh^, positions^)

    def get_intrinsic_geometry(
        self, var mesh: ManifoldSurfaceMesh
    ) raises GeometryError -> EdgeLengthGeometry:
        """Returns a geometry with the edge lengths the `edge` element's
        `intrinsic_edge_lengths` property holds.

        Args:
            mesh: The mesh the data is for (the geometry owns it).

        Returns:
            The geometry.

        Raises:
            GeometryError: If `mesh` is not the data's mesh, or the property is
                missing or not `float` or `double`.
        """
        var lengths = self.get_edge_property[.float64](
            mesh, "intrinsic_edge_lengths"
        )
        return EdgeLengthGeometry(mesh^, lengths^)

    def get_vertex_colors(
        self, mesh: Some[ElementMesh]
    ) raises GeometryError -> MeshData[Vertex, Vector3]:
        """Returns the vertex colors the `vertex` element's `red`,
        `green`, and `blue` properties hold, in [0, 1]: `uchar`s divided
        by 255, or else `float`s or `double`s as they are.

        Args:
            mesh: The mesh the data is for.

        Returns:
            Each vertex's (red, green, blue).

        Raises:
            GeometryError: If `mesh` is not the data's mesh, or the colors are
                missing or of another type.
        """
        self._check(mesh)
        var colors = MeshData[Vertex, Vector3](mesh, Vector3.zero())
        var names: List[String] = ["red", "green", "blue"]
        try:
            for c in range(3):
                var channel = self.get_vertex_property[.uint8](mesh, names[c])
                for i in range(len(colors)):
                    colors[i][c] = Float64(channel[i]) / 255.0
            return colors^
        except:
            pass
        try:
            for c in range(3):
                var channel = self.get_vertex_property[.float64](mesh, names[c])
                for i in range(len(colors)):
                    colors[i][c] = channel[i]
            return colors^
        except:
            raise GeometryError(
                .format,
                (
                    "RichSurfaceMeshData: could not find vertex colors in PLY"
                    " file, as uchar or float"
                ),
            )

    # ===------------------------------------------------------------------=== #
    # Adding properties
    # ===------------------------------------------------------------------=== #

    def add_element_property[
        ElementType: MeshElement, dtype: DType
    ](
        mut self,
        mesh: Some[ElementMesh],
        name: String,
        data: MeshData[ElementType, Scalar[dtype]],
    ) raises GeometryError:
        """Adds a container as a property of the elements of its kind
        (adding the element if there is none), replacing any property of
        the same name.

        Parameters:
            ElementType: The element handle type.
            dtype: The value type: an integer type, `float32`, or
                `float64` (64-bit integers are written as 32-bit).

        Args:
            mesh: The mesh the data is for.
            name: The property's name.
            data: The values, on `mesh`.

        Raises:
            GeometryError: If `mesh` is not the data's mesh, the element holds a
                different count, or a 64-bit value does not fit in 32
                bits.
        """
        self._check(mesh)
        comptime kind = ElementType.KIND
        var element = _element_name(kind)
        var n = _count(mesh, kind)
        if not self.ply.has_element(element):
            self.ply.add_element(element, n)
        var values = List[Scalar[dtype]](capacity=n)
        for i in range(mesh.element_capacity(kind)):
            if mesh.has_element(kind, i):
                values.append(data[i])
        self.ply.element(element).add_property[dtype](name, values)

    def add_vertex_property[
        dtype: DType
    ](
        mut self,
        mesh: Some[ElementMesh],
        name: String,
        data: MeshData[Vertex, Scalar[dtype]],
    ) raises GeometryError:
        """Adds a property of the vertices (`add_element_property`).

        Parameters:
            dtype: The value type.

        Args:
            mesh: The mesh the data is for.
            name: The property's name.
            data: The values.

        Raises:
            GeometryError: As `add_element_property`.
        """
        self.add_element_property(mesh, name, data)

    def add_halfedge_property[
        dtype: DType
    ](
        mut self,
        mesh: Some[ElementMesh],
        name: String,
        data: MeshData[Halfedge, Scalar[dtype]],
    ) raises GeometryError:
        """Adds a property of the halfedges (`add_element_property`).

        Parameters:
            dtype: The value type.

        Args:
            mesh: The mesh the data is for.
            name: The property's name.
            data: The values.

        Raises:
            GeometryError: As `add_element_property`.
        """
        self.add_element_property(mesh, name, data)

    def add_corner_property[
        dtype: DType
    ](
        mut self,
        mesh: Some[ElementMesh],
        name: String,
        data: MeshData[Corner, Scalar[dtype]],
    ) raises GeometryError:
        """Adds a property of the corners (`add_element_property`).

        Parameters:
            dtype: The value type.

        Args:
            mesh: The mesh the data is for.
            name: The property's name.
            data: The values.

        Raises:
            GeometryError: As `add_element_property`.
        """
        self.add_element_property(mesh, name, data)

    def add_edge_property[
        dtype: DType
    ](
        mut self,
        mesh: Some[ElementMesh],
        name: String,
        data: MeshData[Edge, Scalar[dtype]],
    ) raises GeometryError:
        """Adds a property of the edges (`add_element_property`).

        Parameters:
            dtype: The value type.

        Args:
            mesh: The mesh the data is for.
            name: The property's name.
            data: The values.

        Raises:
            GeometryError: As `add_element_property`.
        """
        self.add_element_property(mesh, name, data)

    def add_face_property[
        dtype: DType
    ](
        mut self,
        mesh: Some[ElementMesh],
        name: String,
        data: MeshData[Face, Scalar[dtype]],
    ) raises GeometryError:
        """Adds a property of the faces (`add_element_property`).

        Parameters:
            dtype: The value type.

        Args:
            mesh: The mesh the data is for.
            name: The property's name.
            data: The values.

        Raises:
            GeometryError: As `add_element_property`.
        """
        self.add_element_property(mesh, name, data)

    def add_boundary_loop_property[
        dtype: DType
    ](
        mut self,
        mesh: Some[ElementMesh],
        name: String,
        data: MeshData[BoundaryLoop, Scalar[dtype]],
    ) raises GeometryError:
        """Adds a property of the boundary loops (`add_element_property`).

        Parameters:
            dtype: The value type.

        Args:
            mesh: The mesh the data is for.
            name: The property's name.
            data: The values.

        Raises:
            GeometryError: As `add_element_property`.
        """
        self.add_element_property(mesh, name, data)

    def add_mesh_connectivity(
        mut self, mesh: ManifoldSurfaceMesh
    ) raises GeometryError:
        """Adds the mesh's faces (the `face` element's `vertex_indices`,
        by dense vertex index) and its raw arrays, from which the readers
        rebuild it element for element.

        Args:
            mesh: The mesh the data is for.

        Raises:
            GeometryError: If `mesh` is not the data's mesh, the connectivity
                was added already, or the `face` element holds a different
                count.
        """
        self._check(mesh)
        self._add_face_indices(mesh.get_face_vertex_list())
        var n_he = mesh._n_halfedges_fill_count
        var n_f = mesh._n_faces_fill_count
        var n_bl = mesh._n_boundary_loops_fill_count
        var cap_f = mesh._n_faces_capacity_count
        # boundary loops are stored after the faces, so a loop's face index
        # moves down by the unused slots between them
        var gap = cap_f - n_f - n_bl
        var he_next = List[Int](capacity=n_he)
        var he_vertex = List[Int](capacity=n_he)
        var he_face = List[Int](capacity=n_he)
        for i in range(n_he):
            he_next.append(Int(mesh._he_next_arr[i]))
            he_vertex.append(Int(mesh._he_vertex_arr[i]))
            var f = Int(mesh._he_face_arr[i])
            if f != INVALID_IND and f >= n_f:
                f -= gap
            he_face.append(f)
        var v_halfedge = List[Int](capacity=mesh._n_vertices_fill_count)
        for i in range(mesh._n_vertices_fill_count):
            v_halfedge.append(Int(mesh._v_halfedge_arr[i]))
        var f_halfedge = List[Int](capacity=n_f)
        for i in range(n_f):
            f_halfedge.append(Int(mesh._f_halfedge_arr[i]))
        var bl_halfedge = List[Int](capacity=n_bl)
        for i in range(cap_f - n_bl, cap_f):
            bl_halfedge.append(Int(mesh._f_halfedge_arr[i]))
        self._add_internal_elements(
            len(v_halfedge), n_he, mesh._n_edges_fill_count, n_f, n_bl
        )
        ref he = self.ply.element("gc_internal_halfedge")
        he.add_property("gc_internal_heNextArr", _stored(he_next))
        he.add_property("gc_internal_heFaceArr", _stored(he_face))
        he.add_property("gc_internal_heVertexArr", _stored(he_vertex))
        self._add_vertex_face_loop_arrays(v_halfedge, f_halfedge, bl_halfedge)

    def add_mesh_connectivity(mut self, mesh: SurfaceMesh) raises GeometryError:
        """Adds a general mesh's faces and raw arrays (with its sibling,
        edge, and orientation arrays).

        Args:
            mesh: The mesh the data is for.

        Raises:
            GeometryError: As for a `ManifoldSurfaceMesh`.
        """
        self._check(mesh)
        self._add_face_indices(mesh.get_face_vertex_list())
        var n_he = len(mesh._he_next)
        var n_e = len(mesh._e_halfedge)

        def ints(values: List[Scalar[MESH_INDEX]]) -> List[Int]:
            var out = List[Int](capacity=len(values))
            for v in values:
                out.append(Int(v))
            return out^

        self._add_internal_elements(
            len(mesh._v_halfedge), n_he, n_e, len(mesh._f_halfedge), 0
        )
        ref he = self.ply.element("gc_internal_halfedge")
        he.add_property("gc_internal_heNextArr", _stored(ints(mesh._he_next)))
        he.add_property("gc_internal_heFaceArr", _stored(ints(mesh._he_face)))
        he.add_property(
            "gc_internal_heVertexArr", _stored(ints(mesh._he_vertex))
        )
        he.add_property(
            "gc_internal_heSiblingArr", _stored(ints(mesh._he_sibling))
        )
        he.add_property("gc_internal_heEdgeArr", _stored(ints(mesh._he_edge)))
        var orient = List[Int8](capacity=n_he)
        for o in mesh._he_orient:
            orient.append(Int8(1) if o else Int8(0))
        he.add_property("gc_internal_heOrientArr", orient)
        self.ply.element("gc_internal_edge").add_property(
            "gc_internal_eHalfedgeArr", _stored(ints(mesh._e_halfedge))
        )
        self._add_vertex_face_loop_arrays(
            ints(mesh._v_halfedge), ints(mesh._f_halfedge), List[Int]()
        )

    def add_geometry(
        mut self, mut geometry: Some[EmbeddedGeometry]
    ) raises GeometryError:
        """Adds the vertex positions, as the `vertex` element's `double`
        properties `x`, `y`, and `z`.

        Args:
            geometry: A geometry on the data's mesh.

        Raises:
            GeometryError: If the geometry's mesh is not the data's mesh, or the
                `vertex` element holds a different count.
        """
        geometry.require[Quantity.VERTEX_POSITIONS]()
        ref mesh = geometry.mesh()
        ref positions = geometry.vertex_positions()
        var names: List[String] = ["x", "y", "z"]
        for c in range(3):
            var coordinate = MeshData[Vertex, Float64](mesh, 0.0)
            for v in mesh.vertices():
                coordinate[v] = positions[v][c]
            self.add_vertex_property(mesh, names[c], coordinate)
        geometry.unrequire[Quantity.VERTEX_POSITIONS]()

    def add_intrinsic_geometry(
        mut self, mut geometry: Some[IntrinsicGeometry]
    ) raises GeometryError:
        """Adds the edge lengths, as the `edge` element's `double` property
        `intrinsic_edge_lengths`.

        Args:
            geometry: A geometry on the data's mesh.

        Raises:
            GeometryError: If the geometry's mesh is not the data's mesh, or the
                `edge` element holds a different count.
        """
        geometry.require[Quantity.EDGE_LENGTHS]()
        self.add_edge_property(
            geometry.mesh(), "intrinsic_edge_lengths", geometry.edge_lengths()
        )
        geometry.unrequire[Quantity.EDGE_LENGTHS]()

    # ===------------------------------------------------------------------=== #
    # Writing
    # ===------------------------------------------------------------------=== #

    def to_bytes(self) raises GeometryError -> List[Byte]:
        """Returns the contents of the PLY file, in `output_format`.

        Returns:
            The file's bytes.

        Raises:
            GeometryError: As `PlyData.to_bytes`.
        """
        return self.ply.to_bytes(self.output_format)

    def write(self, path: String) raises GeometryError:
        """Writes the PLY file, in `output_format`.

        Args:
            path: The file's path.

        Raises:
            GeometryError: As `PlyData.write`.
        """
        self.ply.write(path, self.output_format)

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _check(self, mesh: Some[ElementMesh]) raises GeometryError:
        """Raises unless `mesh` is the mesh the data is for, in the same
        generation."""
        if mesh.mesh_tag() != self._tag:
            raise GeometryError(
                .mismatch,
                (
                    "RichSurfaceMeshData: not the mesh the data was made for"
                    " (or it was compressed since)"
                ),
            )

    def _add_face_indices(
        mut self, faces: List[List[Int]]
    ) raises GeometryError:
        """Adds `vertex_indices` to the `face` element, as `uint` (as
        geometry-central's `size_t` indices go through happly)."""
        if not self.ply.has_element("face"):
            self.ply.add_element("face", len(faces))
        var lists = List[List[UInt32]](capacity=len(faces))
        for ref f in faces:
            var l = List[UInt32](capacity=len(f))
            for v in f:
                l.append(UInt32(v))
            lists.append(l^)
        self.ply.element("face").add_list_property("vertex_indices", lists)

    def _add_internal_elements(
        mut self, n_v: Int, n_he: Int, n_e: Int, n_f: Int, n_bl: Int
    ) raises GeometryError:
        """Adds the `gc_internal_*` elements, in geometry-central's order."""
        if self.ply.has_element("gc_internal_halfedge"):
            raise GeometryError(
                .state,
                "RichSurfaceMeshData: the mesh connectivity was added already",
            )
        self.ply.add_element("gc_internal_vertex", n_v)
        self.ply.add_element("gc_internal_halfedge", n_he)
        self.ply.add_element("gc_internal_edge", n_e)
        self.ply.add_element("gc_internal_face", n_f)
        self.ply.add_element("gc_internal_bl", n_bl)

    def _add_vertex_face_loop_arrays(
        mut self,
        v_halfedge: List[Int],
        f_halfedge: List[Int],
        bl_halfedge: List[Int],
    ) raises GeometryError:
        """Adds the vertices', faces', and boundary loops' halfedges."""
        self.ply.element("gc_internal_vertex").add_property(
            "gc_internal_vHalfedgeArr", _stored(v_halfedge)
        )
        self.ply.element("gc_internal_face").add_property(
            "gc_internal_fHalfedgeArr", _stored(f_halfedge)
        )
        self.ply.element("gc_internal_bl").add_property(
            "gc_internal_blHalfedgeArr", _stored(bl_halfedge)
        )


struct ManifoldMeshAndData(Movable):
    """Holds a manifold mesh read from a PLY file, and the file's data."""

    var mesh: ManifoldSurfaceMesh
    """The mesh."""
    var data: RichSurfaceMeshData
    """The file's data, on the mesh."""

    def __init__(
        out self, var mesh: ManifoldSurfaceMesh, var data: RichSurfaceMeshData
    ):
        """Pairs a mesh with its data.

        Args:
            mesh: The mesh.
            data: The data.
        """
        self.mesh = mesh^
        self.data = data^


struct SurfaceMeshAndData(Movable):
    """Holds a general mesh read from a PLY file, and the file's data."""

    var mesh: SurfaceMesh
    """The mesh."""
    var data: RichSurfaceMeshData
    """The file's data, on the mesh."""

    def __init__(
        out self, var mesh: SurfaceMesh, var data: RichSurfaceMeshData
    ):
        """Pairs a mesh with its data.

        Args:
            mesh: The mesh.
            data: The data.
        """
        self.mesh = mesh^
        self.data = data^


def read_manifold_mesh_and_data(
    path: String,
) raises GeometryError -> ManifoldMeshAndData:
    """Reads a mesh stored with `add_mesh_connectivity` from a
    `ManifoldSurfaceMesh`, and the file's data on it.

    Args:
        path: The file's path.

    Returns:
        The mesh, element for element as it was written, and the data.

    Raises:
        GeometryError: If the file cannot be read, holds no connectivity, was
            written from a general mesh, or its arrays are not a valid
            mesh.
    """
    return read_manifold_mesh_and_data(
        read_file_bytes(path), String(" in ", path)
    )


def read_manifold_mesh_and_data(
    var data: List[Byte], suffix: String = ""
) raises GeometryError -> ManifoldMeshAndData:
    """Reads a mesh and its data from a PLY file's bytes
    (`read_manifold_mesh_and_data(path)`).

    Args:
        data: The file's bytes.
        suffix: Ends error messages.

    Returns:
        The mesh and the data.

    Raises:
        GeometryError: As `read_manifold_mesh_and_data(path)`.
    """
    var ply = PlyData(data^, suffix)
    _require_connectivity(ply)
    if ply.element("gc_internal_halfedge").has_property(
        "gc_internal_heSiblingArr"
    ):
        raise GeometryError(
            .format,
            (
                t"RichSurfaceMeshData: tried to read a ManifoldSurfaceMesh, but"
                t" the file was written from a general SurfaceMesh{suffix}"
            ),
        )
    var bl = _array(ply, "gc_internal_bl", "gc_internal_blHalfedgeArr")
    var f_halfedge = _array(ply, "gc_internal_face", "gc_internal_fHalfedgeArr")
    f_halfedge += bl.copy()
    var mesh = ManifoldSurfaceMesh(
        _raw_he_next=_array(
            ply, "gc_internal_halfedge", "gc_internal_heNextArr"
        ),
        _raw_he_vertex=_array(
            ply, "gc_internal_halfedge", "gc_internal_heVertexArr"
        ),
        _raw_he_face=_array(
            ply, "gc_internal_halfedge", "gc_internal_heFaceArr"
        ),
        _raw_v_halfedge=_array(
            ply, "gc_internal_vertex", "gc_internal_vHalfedgeArr"
        ),
        _raw_f_halfedge=f_halfedge,
        _raw_n_boundary_loops=len(bl),
    )
    var rich = RichSurfaceMeshData(mesh, ply^)
    return ManifoldMeshAndData(mesh^, rich^)


def read_mesh_and_data(path: String) raises GeometryError -> SurfaceMeshAndData:
    """Reads a general mesh stored with `add_mesh_connectivity` from a
    `SurfaceMesh`, and the file's data on it.

    Args:
        path: The file's path.

    Returns:
        The mesh, element for element as it was written, and the data.

    Raises:
        GeometryError: If the file cannot be read, holds no connectivity, was
            written from a `ManifoldSurfaceMesh` (read it with
            `read_manifold_mesh_and_data`), or its arrays are not a valid
            mesh without deleted elements.
    """
    return read_mesh_and_data(read_file_bytes(path), String(" in ", path))


def read_mesh_and_data(
    var data: List[Byte], suffix: String = ""
) raises GeometryError -> SurfaceMeshAndData:
    """Reads a general mesh and its data from a PLY file's bytes
    (`read_mesh_and_data(path)`).

    Args:
        data: The file's bytes.
        suffix: Ends error messages.

    Returns:
        The mesh and the data.

    Raises:
        GeometryError: As `read_mesh_and_data(path)`.
    """
    var ply = PlyData(data^, suffix)
    _require_connectivity(ply)
    if not ply.element("gc_internal_halfedge").has_property(
        "gc_internal_heSiblingArr"
    ):
        raise GeometryError(
            .format,
            (
                t"RichSurfaceMeshData: the file was written from a"
                t" ManifoldSurfaceMesh; read it with"
                t" read_manifold_mesh_and_data{suffix}"
            ),
        )
    var bl = _array(ply, "gc_internal_bl", "gc_internal_blHalfedgeArr")
    if len(bl) != 0:
        raise GeometryError(
            .format,
            (
                t"RichSurfaceMeshData: a general mesh has no boundary"
                t" loops{suffix}"
            ),
        )
    var orient_raw = ply.element("gc_internal_halfedge").get_property[
        DType.int8
    ]("gc_internal_heOrientArr")
    var orient = List[Bool](capacity=len(orient_raw))
    for o in orient_raw:
        orient.append(o != 0)
    var mesh = SurfaceMesh(
        _raw_he_next=_array(
            ply, "gc_internal_halfedge", "gc_internal_heNextArr"
        ),
        _raw_he_vertex=_array(
            ply, "gc_internal_halfedge", "gc_internal_heVertexArr"
        ),
        _raw_he_face=_array(
            ply, "gc_internal_halfedge", "gc_internal_heFaceArr"
        ),
        _raw_he_sibling=_array(
            ply, "gc_internal_halfedge", "gc_internal_heSiblingArr"
        ),
        _raw_he_edge=_array(
            ply, "gc_internal_halfedge", "gc_internal_heEdgeArr"
        ),
        _raw_he_orient=orient,
        _raw_v_halfedge=_array(
            ply, "gc_internal_vertex", "gc_internal_vHalfedgeArr"
        ),
        _raw_e_halfedge=_array(
            ply, "gc_internal_edge", "gc_internal_eHalfedgeArr"
        ),
        _raw_f_halfedge=_array(
            ply, "gc_internal_face", "gc_internal_fHalfedgeArr"
        ),
    )
    var rich = RichSurfaceMeshData(mesh, ply^)
    return SurfaceMeshAndData(mesh^, rich^)


def _element_name(kind: Int) -> String:
    """Returns the PLY element name of an element kind."""
    if kind == ElementKind.VERTEX:
        return "vertex"
    if kind == ElementKind.HALFEDGE:
        return "halfedge"
    if kind == ElementKind.CORNER:
        return "corner"
    if kind == ElementKind.EDGE:
        return "edge"
    if kind == ElementKind.FACE:
        return "face"
    return "boundaryloop"


def _count(mesh: Some[ElementMesh], kind: Int) -> Int:
    """Returns how many elements of a kind the mesh has."""
    var n = 0
    for i in range(mesh.element_capacity(kind)):
        if mesh.has_element(kind, i):
            n += 1
    return n


def _stored(values: List[Int]) -> List[UInt32]:
    """Returns indices as stored: `uint`, with `INVALID_IND` as 2^32 - 1
    (the arrays' indices are below 2^31, `MESH_INDEX`'s limit)."""
    var out = List[UInt32](capacity=len(values))
    for v in values:
        out.append(_NO_INDEX if v == INVALID_IND else UInt32(v))
    return out^


def _array(
    ply: PlyData, element: String, name: String
) raises GeometryError -> List[Int]:
    """Returns a stored index array, with 2^32 - 1 as `INVALID_IND`."""
    var raw = ply.element(element).get_property[.uint32](name)
    var out = List[Int](capacity=len(raw))
    for v in raw:
        out.append(INVALID_IND if v == _NO_INDEX else Int(v))
    return out^


def _require_connectivity(ply: PlyData) raises GeometryError:
    """Raises unless the file holds a mesh's raw arrays."""
    if not ply.has_element("gc_internal_halfedge"):
        raise GeometryError(
            .format,
            (
                "RichSurfaceMeshData: cannot load mesh from file, file was"
                " saved without connectivity (call add_mesh_connectivity()"
                " before saving)"
            ),
        )
