# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# common_subdivision.h and .ipp, and src/surface/common_subdivision.cpp
# (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Represents the common subdivision of two triangulations of the same
surface.

Laying two triangulations of one surface on top of each other (an input
mesh `A` and an intrinsic triangulation `B` of it) cuts the surface into
the faces of both at once: the common subdivision. Its vertices are the
vertices of either mesh and the points where an edge of one crosses an
edge of the other (`CommonSubdivisionPoint`, each located on both
meshes); along each edge of either mesh lie its crossings, in order
(`points_along_a`, `points_along_b`). An intrinsic triangulation builds
it (`common_subdivision()`); `construct_mesh()` then makes it a mesh of
its own, each face knowing the face of `A` and of `B` it lies in, so that
data on either mesh carries over exactly: values at vertices
interpolate linearly (`interpolate_across_a()`, `interpolation_matrix_a()`),
values on faces copy (`copy_from_a()`), and the lengths of either mesh
give the subdivision's (`interpolate_edge_lengths_a()`).

An edge of `A` running along an edge of `B` is recorded as a single
`EDGE_PARALLEL` point between its ends, located at the middle of each
(this says which edge of `B` it is, since two vertices can be joined by
several edges).

*Differences from geometry-central:* the subdivision copies both meshes
(it does not hold references to them); points are stored in a list and
referred to by index; `construct_mesh()` picks the face of `A` a face
lies in from all its points (geometry-central compares the first point
with the last only, an equivalent search); the debugging helpers
(`getIndex`, `getOrderAlongEdge`) and `writeToFile` are not ported.

Examples:

```mojo
ref cs = tri.common_subdivision()
cs.construct_mesh()
var on_cs = cs.interpolate_across_a(positions)  # VertexData on cs.mesh()
```
"""

from molina import CSRMatrix

from mogeometry.errors import GeometryError
from mogeometry.surface.barycentric_coordinate_helpers import (
    displacement_length,
)
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.edge_length_geometry import EdgeLengthGeometry
from mogeometry.surface.halfedge_element_types import (
    Edge,
    EdgeData,
    Face,
    FaceData,
    Halfedge,
    VertexData,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.normal_coordinates import (
    strict_corner_coord,
    strict_degree,
)
from mogeometry.surface.simple_polygon_mesh import SimplePolygonMesh
from mogeometry.surface.surface_point import (
    SurfacePoint,
    SurfacePointType,
    check_adjacent,
    shared_face,
)
from mogeometry.surface.vertex_position_geometry import VertexPositionGeometry
from mogeometry.utilities.vector3 import Vector3

comptime _NO_MESH: StaticString = (
    "the common subdivision mesh has not been constructed: call"
    " construct_mesh()"
)
"""The error of reading the subdivision mesh before it is built."""


struct CSIntersectionType(Equatable, ImplicitlyCopyable, Writable):
    """Selects what kind of point of the common subdivision a point is."""

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime VERTEX_VERTEX = CSIntersectionType(0)
    """A vertex of both meshes."""
    comptime EDGE_TRANSVERSE = CSIntersectionType(1)
    """An edge of `A` crossing an edge of `B`."""
    comptime EDGE_PARALLEL = CSIntersectionType(2)
    """An edge of `A` along an edge of `B` (a marker at their middles)."""
    comptime FACE_VERTEX = CSIntersectionType(3)
    """A vertex of `B` inside a face of `A`."""
    comptime EDGE_VERTEX = CSIntersectionType(4)
    """A vertex of `B` on an edge of `A`."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _code: UInt8
    """The member's code."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, code: UInt8):
        """Makes a type from its code; use the named members instead.

        Args:
            code: 0 to 4.
        """
        self._code = code

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __eq__(self, other: Self) -> Bool:
        """Returns whether two types are the same.

        Args:
            other: The other type.

        Returns:
            True if they are.
        """
        return self._code == other._code

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the type's name.

        Args:
            writer: The writer.
        """
        var names: List[String] = [
            "VERTEX_VERTEX",
            "EDGE_TRANSVERSE",
            "EDGE_PARALLEL",
            "FACE_VERTEX",
            "EDGE_VERTEX",
        ]
        writer.write(names[Int(self._code)])


@fieldwise_init
struct CommonSubdivisionPoint(ImplicitlyCopyable, Writable):
    """Represents a vertex of the common subdivision, located on both
    meshes."""

    var intersection_type: CSIntersectionType
    """What kind of point it is."""
    var pos_a: SurfacePoint
    """Where it is on mesh `A`."""
    var pos_b: SurfacePoint
    """Where it is on mesh `B`."""
    var orientation: Bool
    """For a crossing, whether the crossed halfedge of `B` is its edge's
    first (signpost triangulations leave it False)."""

    def write_to(self, mut writer: Some[Writer]):
        """Writes the point.

        Args:
            writer: The writer.
        """
        writer.write(
            "CommonSubdivisionPoint{",
            self.intersection_type,
            ", A: ",
            self.pos_a,
            ", B: ",
            self.pos_b,
            ", ",
            self.orientation,
            "}",
        )


struct CommonSubdivision(Copyable, Movable):
    """Holds the common subdivision of two triangulations `A` and `B` of a
    surface: geometry-central's `CommonSubdivision`.

    See the module doc string.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var mesh_a: ManifoldSurfaceMesh
    """A copy of mesh `A` (the input)."""
    var mesh_b: ManifoldSurfaceMesh
    """A copy of mesh `B` (the intrinsic triangulation)."""
    var points: List[CommonSubdivisionPoint]
    """Every point (vertices of either mesh, crossings, and the
    `EDGE_PARALLEL` markers)."""
    var points_along_a: EdgeData[List[Int]]
    """The points along each edge of `A`, from the tail of its first
    halfedge to its tip, ends included (indices into `points`)."""
    var points_along_b: EdgeData[List[Int]]
    """The same along each edge of `B`."""
    var _mesh: Optional[ManifoldSurfaceMesh]
    """The subdivision as a mesh, once `construct_mesh()` built it."""
    var source_points: List[Int]
    """For each vertex of the subdivision mesh (by index), its point."""
    var source_face_a: List[Face]
    """For each face of the subdivision mesh (by index), the face of `A`
    it lies in."""
    var source_face_b: List[Face]
    """The same for `B`."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self, mesh_a: ManifoldSurfaceMesh, mesh_b: ManifoldSurfaceMesh
    ):
        """Starts an empty subdivision of two meshes (copied).

        Args:
            mesh_a: Mesh `A`.
            mesh_b: Mesh `B`.
        """
        self.mesh_a = mesh_a.copy()
        self.mesh_b = mesh_b.copy()
        self.points = List[CommonSubdivisionPoint]()
        self.points_along_a = EdgeData[List[Int]](mesh_a, List[Int]())
        self.points_along_b = EdgeData[List[Int]](mesh_b, List[Int]())
        self._mesh = None
        self.source_points = List[Int]()
        self.source_face_a = List[Face]()
        self.source_face_b = List[Face]()

    # ===------------------------------------------------------------------=== #
    # Building
    # ===------------------------------------------------------------------=== #

    def add_point(
        mut self,
        intersection_type: CSIntersectionType,
        pos_a: SurfacePoint,
        pos_b: SurfacePoint,
        orientation: Bool,
    ) -> Int:
        """Adds a point.

        Args:
            intersection_type: What kind of point.
            pos_a: Where it is on `A`.
            pos_b: Where it is on `B`.
            orientation: The crossing's orientation.

        Returns:
            Its index in `points`.
        """
        self.points.append(
            CommonSubdivisionPoint(intersection_type, pos_a, pos_b, orientation)
        )
        return len(self.points) - 1

    # ===------------------------------------------------------------------=== #
    # Queries
    # ===------------------------------------------------------------------=== #

    def get_halfedge_path_a_on_b(self, he_a: Halfedge) -> List[SurfacePoint]:
        """Returns the points along a halfedge of `A`, located on `B` (an
        `EDGE_PARALLEL` marker as the middle of its edge of `B`).

        Args:
            he_a: A halfedge of `A`.

        Returns:
            The points, from its tail to its tip.
        """
        var e = self.mesh_a.edge(he_a)
        ref ids = self.points_along_a[e]
        var out = List[SurfacePoint]()
        for k in range(len(ids)):
            var i = (
                ids[k] if he_a
                == self.mesh_a.halfedge(e) else ids[len(ids) - 1 - k]
            )
            out.append(self.points[i].pos_b)
        return out^

    def get_halfedge_path_b_on_a(self, he_b: Halfedge) -> List[SurfacePoint]:
        """Returns the points along a halfedge of `B`, located on `A`.

        Args:
            he_b: A halfedge of `B`.

        Returns:
            The points, from its tail to its tip.
        """
        var e = self.mesh_b.edge(he_b)
        ref ids = self.points_along_b[e]
        var out = List[SurfacePoint]()
        for k in range(len(ids)):
            var i = (
                ids[k] if he_b
                == self.mesh_b.halfedge(e) else ids[len(ids) - 1 - k]
            )
            out.append(self.points[i].pos_a)
        return out^

    def intersections_a(self, e: Edge) -> Int:
        """Returns how many edges of `B` cross an edge of `A` (0 if it runs
        along one).

        Args:
            e: An edge of `A`.

        Returns:
            The count.
        """
        return self._intersections(self.points_along_a[e])

    def intersections_b(self, e: Edge) -> Int:
        """Returns how many edges of `A` cross an edge of `B`.

        Args:
            e: An edge of `B`.

        Returns:
            The count.
        """
        return self._intersections(self.points_along_b[e])

    def n_vertices(self) -> Int:
        """Returns the number of vertices of the subdivision (counted, not
        built).

        Returns:
            The count.
        """
        return self.element_counts()[0]

    def n_edges(self) -> Int:
        """Returns the number of edges of the subdivision.

        Returns:
            The count.
        """
        return self.element_counts()[1]

    def n_faces(self) -> Int:
        """Returns the number of faces of the subdivision.

        Returns:
            The count.
        """
        return self.element_counts()[2]

    def element_counts(self) -> Tuple[Int, Int, Int]:
        """Returns the numbers of vertices, edges, and faces of the
        subdivision, from the crossings along `B`'s edges.

        Returns:
            The three counts.
        """
        var nv = self.mesh_b.n_vertices()
        var ne = 0
        var nf = 0
        for e in self.mesh_b.edges():
            var n = self.intersections_b(e)
            nv += n
            ne += n + 1
        for f in self.mesh_b.faces():
            var h = self.mesh_b.halfedge(f)
            var nij = self.intersections_b(self.mesh_b.edge(h))
            var njk = self.intersections_b(
                self.mesh_b.edge(self.mesh_b.next(h))
            )
            var nki = self.intersections_b(
                self.mesh_b.edge(self.mesh_b.next(self.mesh_b.next(h)))
            )
            var c = (
                strict_corner_coord(njk, nki, nij)
                + strict_corner_coord(nki, nij, njk)
                + strict_corner_coord(nij, njk, nki)
            )
            var d = (
                strict_degree(njk, nki, nij)
                + strict_degree(nki, nij, njk)
                + strict_degree(nij, njk, nki)
            )
            ne += c + d
            nf += c + d + 1
        return (nv, ne, nf)

    # ===------------------------------------------------------------------=== #
    # The subdivision as a mesh
    # ===------------------------------------------------------------------=== #

    def has_mesh(self) -> Bool:
        """Returns whether `construct_mesh()` built the mesh.

        Returns:
            True if it did.
        """
        return Bool(self._mesh)

    def mesh(ref self) raises GeometryError -> ref[self] ManifoldSurfaceMesh:
        """Returns the subdivision as a mesh.

        Returns:
            A reference to it.

        Raises:
            GeometryError: If `construct_mesh()` has not built it.
        """
        guard case .some(ref mesh) = self._mesh else:
            raise GeometryError(.state, _NO_MESH)
        # SAFETY: the mesh is part of `self`, so it lives as long as the
        # reference's origin, `self`.
        return Pointer(to=mesh).unsafe_origin_cast[origin_of(self)]()[]

    def construct_mesh(
        mut self, triangulate: Bool = True, skip_if_built: Bool = True
    ) raises GeometryError:
        """Builds the subdivision as a mesh, with each vertex's point and
        each face's faces of `A` and `B`.

        Args:
            triangulate: Whether to triangulate its faces (fans; defaults
                to True).
            skip_if_built: Whether to keep a mesh already built (defaults
                to True).

        Raises:
            GeometryError: If the crossings do not make a manifold mesh.
        """
        if self._mesh and skip_if_built:
            return
        var data = self._mesh_data()
        var mesh = ManifoldSurfaceMesh(data.faces)
        self.source_points = data.parents.copy()
        self.source_face_a = data.face_a.copy()
        self.source_face_b = data.face_b.copy()
        self._mesh = mesh^
        if triangulate:
            self.triangulate_mesh()

    def triangulate_mesh(mut self) raises GeometryError:
        """Triangulates the subdivision mesh's faces (each a fan), keeping
        their faces of `A` and `B`, then compresses it.

        Raises:
            GeometryError: If the mesh was not built.
        """
        guard case .some(ref mesh) = self._mesh else:
            raise GeometryError(.state, _NO_MESH)
        var face_a = FaceData[Face](mesh, Face())
        var face_b = FaceData[Face](mesh, Face())
        var faces = List[Face]()
        for f in mesh.faces():
            faces.append(f)
            face_a[f] = self.source_face_a[f.index()]
            face_b[f] = self.source_face_b[f.index()]
        for f in faces:
            var new_faces = mesh.triangulate(f)
            face_a.sync(mesh)
            face_b.sync(mesh)
            for g in new_faces:
                face_a[g] = face_a[f]
                face_b[g] = face_b[f]
        mesh.compress()
        face_a.sync(mesh)
        face_b.sync(mesh)
        self.source_face_a = List[Face]()
        self.source_face_b = List[Face]()
        for f in mesh.faces():
            self.source_face_a.append(face_a[f])
            self.source_face_b.append(face_b[f])

    def build_simple_mesh(self) raises GeometryError -> SimplePolygonMesh:
        """Returns the subdivision as a polygon mesh (with zero positions),
        which needs no manifold structure.

        Returns:
            The faces, over vertices in `points` order but for the
            `EDGE_PARALLEL` markers.

        Raises:
            GeometryError: If the crossings are inconsistent.
        """
        var data = self._mesh_data()
        var positions = List[Vector3](
            length=len(data.parents), fill=Vector3.zero()
        )
        return SimplePolygonMesh(data.faces.copy(), positions^)

    # ===------------------------------------------------------------------=== #
    # Data on the subdivision
    # ===------------------------------------------------------------------=== #

    def interpolate_across_a(
        self, data_a: VertexData[Float64]
    ) raises GeometryError -> VertexData[Float64]:
        """Interpolates values at `A`'s vertices to the subdivision's.

        Args:
            data_a: A value at each vertex of `A`.

        Returns:
            The value at each vertex of the subdivision mesh.

        Raises:
            GeometryError: If the mesh was not built.
        """
        ref mesh = self.mesh()
        var out = VertexData[Float64](mesh, 0.0)
        for v in mesh.vertices():
            out[v] = self.points[
                self.source_points[v.index()]
            ].pos_a.interpolate(self.mesh_a, data_a)
        return out^

    def interpolate_across_a(
        self, data_a: VertexData[Vector3]
    ) raises GeometryError -> VertexData[Vector3]:
        """Interpolates vectors at `A`'s vertices (positions, say) to the
        subdivision's.

        Args:
            data_a: A vector at each vertex of `A`.

        Returns:
            The vector at each vertex of the subdivision mesh.

        Raises:
            GeometryError: If the mesh was not built.
        """
        ref mesh = self.mesh()
        var out = VertexData[Vector3](mesh, Vector3.zero())
        for v in mesh.vertices():
            out[v] = self.points[
                self.source_points[v.index()]
            ].pos_a.interpolate(self.mesh_a, data_a)
        return out^

    def interpolate_across_b(
        self, data_b: VertexData[Float64]
    ) raises GeometryError -> VertexData[Float64]:
        """Interpolates values at `B`'s vertices to the subdivision's.

        Args:
            data_b: A value at each vertex of `B`.

        Returns:
            The value at each vertex of the subdivision mesh.

        Raises:
            GeometryError: If the mesh was not built.
        """
        ref mesh = self.mesh()
        var out = VertexData[Float64](mesh, 0.0)
        for v in mesh.vertices():
            out[v] = self.points[
                self.source_points[v.index()]
            ].pos_b.interpolate(self.mesh_b, data_b)
        return out^

    def interpolate_across_b(
        self, data_b: VertexData[Vector3]
    ) raises GeometryError -> VertexData[Vector3]:
        """Interpolates vectors at `B`'s vertices to the subdivision's.

        Args:
            data_b: A vector at each vertex of `B`.

        Returns:
            The vector at each vertex of the subdivision mesh.

        Raises:
            GeometryError: If the mesh was not built.
        """
        ref mesh = self.mesh()
        var out = VertexData[Vector3](mesh, Vector3.zero())
        for v in mesh.vertices():
            out[v] = self.points[
                self.source_points[v.index()]
            ].pos_b.interpolate(self.mesh_b, data_b)
        return out^

    def copy_from_a[
        T: Copyable & Deinitable
    ](self, data_a: FaceData[T], fill: T) raises GeometryError -> FaceData[T]:
        """Copies values on `A`'s faces to the subdivision's faces in them.

        Parameters:
            T: The value type.

        Args:
            data_a: A value on each face of `A`.
            fill: The containers' default value.

        Returns:
            The value on each face of the subdivision mesh.

        Raises:
            GeometryError: If the mesh was not built.
        """
        ref mesh = self.mesh()
        var out = FaceData[T](mesh, fill)
        for f in mesh.faces():
            out[f] = data_a[self.source_face_a[f.index()]].copy()
        return out^

    def copy_from_b[
        T: Copyable & Deinitable
    ](self, data_b: FaceData[T], fill: T) raises GeometryError -> FaceData[T]:
        """Copies values on `B`'s faces to the subdivision's faces in them.

        Parameters:
            T: The value type.

        Args:
            data_b: A value on each face of `B`.
            fill: The containers' default value.

        Returns:
            The value on each face of the subdivision mesh.

        Raises:
            GeometryError: If the mesh was not built.
        """
        ref mesh = self.mesh()
        var out = FaceData[T](mesh, fill)
        for f in mesh.faces():
            out[f] = data_b[self.source_face_b[f.index()]].copy()
        return out^

    def interpolation_matrix_a(self) raises GeometryError -> CSRMatrix:
        """Returns the matrix taking values at `A`'s vertices (by dense
        index) to the subdivision's: each row the point's barycentric
        weights.

        Returns:
            The `n_vertices(subdivision) x n_vertices(A)` matrix.

        Raises:
            GeometryError: If the mesh was not built.
        """
        return self._interpolation_matrix(True)

    def interpolation_matrix_b(self) raises GeometryError -> CSRMatrix:
        """Returns the matrix taking values at `B`'s vertices (by dense
        index) to the subdivision's.

        Returns:
            The `n_vertices(subdivision) x n_vertices(B)` matrix.

        Raises:
            GeometryError: If the mesh was not built.
        """
        return self._interpolation_matrix(False)

    def interpolate_edge_lengths_a(
        self, lengths_a: EdgeData[Float64]
    ) raises GeometryError -> EdgeData[Float64]:
        """Returns the subdivision's edge lengths measured in `A`'s faces.

        Args:
            lengths_a: The edge lengths of `A`.

        Returns:
            The length of each edge of the subdivision mesh.

        Raises:
            GeometryError: If the mesh was not built, or an edge is in no face
                of `A`.
        """
        return self._interpolate_edge_lengths(True, lengths_a)

    def interpolate_edge_lengths_b(
        self, lengths_b: EdgeData[Float64]
    ) raises GeometryError -> EdgeData[Float64]:
        """Returns the subdivision's edge lengths measured in `B`'s faces
        (equal to `A`'s up to rounding when `B` is an intrinsic
        triangulation of `A`).

        Args:
            lengths_b: The edge lengths of `B`.

        Returns:
            The length of each edge of the subdivision mesh.

        Raises:
            GeometryError: If the mesh was not built, or an edge is in no face
                of `B`.
        """
        return self._interpolate_edge_lengths(False, lengths_b)

    def vertex_galerkin_mass_matrix_from_positions_a(
        self, positions_a: VertexData[Vector3]
    ) raises GeometryError -> CSRMatrix:
        """Returns the subdivision's Galerkin mass matrix, its vertices
        placed by `A`'s positions.

        Args:
            positions_a: The positions of `A`'s vertices.

        Returns:
            The matrix.

        Raises:
            GeometryError: If the mesh was not built.
        """
        var geom = VertexPositionGeometry(
            self.mesh().copy(),
            self.interpolate_across_a(positions_a),
        )
        geom.require[Quantity.VERTEX_GALERKIN_MASS_MATRIX]()
        return geom.vertex_galerkin_mass_matrix().copy()

    def vertex_galerkin_mass_matrix_from_positions_b(
        self, positions_b: VertexData[Vector3]
    ) raises GeometryError -> CSRMatrix:
        """Returns the subdivision's Galerkin mass matrix, its vertices
        placed by `B`'s positions.

        Args:
            positions_b: The positions of `B`'s vertices.

        Returns:
            The matrix.

        Raises:
            GeometryError: If the mesh was not built.
        """
        var geom = VertexPositionGeometry(
            self.mesh().copy(),
            self.interpolate_across_b(positions_b),
        )
        geom.require[Quantity.VERTEX_GALERKIN_MASS_MATRIX]()
        return geom.vertex_galerkin_mass_matrix().copy()

    def vertex_galerkin_mass_matrix_from_lengths_a(
        self, lengths_a: EdgeData[Float64]
    ) raises GeometryError -> CSRMatrix:
        """Returns the subdivision's Galerkin mass matrix from `A`'s edge
        lengths.

        Args:
            lengths_a: The edge lengths of `A`.

        Returns:
            The matrix.

        Raises:
            GeometryError: If the mesh was not built.
        """
        var geom = EdgeLengthGeometry(
            self.mesh().copy(),
            self.interpolate_edge_lengths_a(lengths_a),
        )
        geom.require[Quantity.VERTEX_GALERKIN_MASS_MATRIX]()
        return geom.vertex_galerkin_mass_matrix().copy()

    def vertex_galerkin_mass_matrix_from_lengths_b(
        self, lengths_b: EdgeData[Float64]
    ) raises GeometryError -> CSRMatrix:
        """Returns the subdivision's Galerkin mass matrix from `B`'s edge
        lengths.

        Args:
            lengths_b: The edge lengths of `B`.

        Returns:
            The matrix.

        Raises:
            GeometryError: If the mesh was not built.
        """
        var geom = EdgeLengthGeometry(
            self.mesh().copy(),
            self.interpolate_edge_lengths_b(lengths_b),
        )
        geom.require[Quantity.VERTEX_GALERKIN_MASS_MATRIX]()
        return geom.vertex_galerkin_mass_matrix().copy()

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _intersections(self, ids: List[Int]) -> Int:
        """Returns the crossings along an edge, 0 for an edge along one."""
        if (
            len(ids) == 3
            and self.points[ids[1]].intersection_type
            == CSIntersectionType.EDGE_PARALLEL
        ):
            return 0
        return len(ids) - 2

    def _interpolation_matrix(
        self, on_a: Bool
    ) raises GeometryError -> CSRMatrix:
        """Returns `interpolation_matrix_a()` or `_b()`."""
        ref mesh = self.mesh()
        ref src = self.mesh_a if on_a else self.mesh_b
        var cs_index = mesh.get_vertex_indices()
        var src_index = src.get_vertex_indices()
        var rows = List[Int]()
        var cols = List[Int]()
        var vals = List[Float64]()
        for v in mesh.vertices():
            ref point = self.points[self.source_points[v.index()]]
            var p = point.pos_a if on_a else point.pos_b
            var i = cs_index[v]
            match p.type:
                case .VERTEX:
                    rows.append(i)
                    cols.append(src_index[p.vertex])
                    vals.append(1.0)
                case .EDGE:
                    var he = src.halfedge(p.edge)
                    rows.append(i)
                    cols.append(src_index[src.vertex(he)])
                    vals.append(1.0 - p.t_edge)
                    rows.append(i)
                    cols.append(src_index[src.tip_vertex(he)])
                    vals.append(p.t_edge)
                case _:
                    var he = src.halfedge(p.face)
                    for k in range(3):
                        rows.append(i)
                        cols.append(src_index[src.vertex(he)])
                        vals.append(p.face_coords[k])
                        he = src.next(he)
        return CSRMatrix.from_coo(
            mesh.n_vertices(), src.n_vertices(), rows, cols, vals
        )

    def _interpolate_edge_lengths(
        self, on_a: Bool, lengths: EdgeData[Float64]
    ) raises GeometryError -> EdgeData[Float64]:
        """Returns `interpolate_edge_lengths_a()` or `_b()`."""
        ref mesh = self.mesh()
        ref src = self.mesh_a if on_a else self.mesh_b
        var out = EdgeData[Float64](mesh, 0.0)
        for e in mesh.edges():
            var h = mesh.halfedge(e)
            ref pt = self.points[self.source_points[mesh.vertex(h).index()]]
            ref pp = self.points[self.source_points[mesh.tip_vertex(h).index()]]
            var tail = pt.pos_a if on_a else pt.pos_b
            var tip = pp.pos_a if on_a else pp.pos_b
            var f = shared_face(src, tail, tip)
            if f == Face():
                raise GeometryError(
                    .index,
                    "a common subdivision edge is in no face of its mesh",
                )
            var a = tail.in_face(src, f).face_coords
            var b = tip.in_face(src, f).face_coords
            var fh = src.halfedge(f)
            var fl = Vector3(
                lengths[src.edge(src.next(fh))],
                lengths[src.edge(src.next(src.next(fh)))],
                lengths[src.edge(fh)],
            )
            out[e] = displacement_length(b - a, fl)
        return out^

    def _mesh_data(self) raises GeometryError -> _MeshData:
        """Returns the subdivision's faces (over the non-marker points), and
        each face's faces of `A` and `B`: geometry-central's
        `constructMeshData`."""
        var ids = List[Int](length=len(self.points), fill=-1)
        var parents = List[Int]()
        for i in range(len(self.points)):
            if (
                self.points[i].intersection_type
                != CSIntersectionType.EDGE_PARALLEL
            ):
                ids[i] = len(parents)
                parents.append(i)
        var crossings = EdgeData[List[Int]](self.mesh_b, List[Int]())
        for e in self.mesh_b.edges():
            ref along = self.points_along_b[e]
            var c = List[Int]()
            c.append(ids[along[0]])
            for k in range(1, len(along) - 1):
                ref p = self.points[along[k]]
                if p.intersection_type != CSIntersectionType.EDGE_PARALLEL:
                    c.append(ids[along[k]])
                if p.intersection_type == CSIntersectionType.VERTEX_VERTEX:
                    raise GeometryError(
                        .internal,
                        "common subdivision: a vertex in the middle of an edge",
                    )
            c.append(ids[along[len(along) - 1]])
            crossings[e] = c^
        var faces = List[List[Int]]()
        var face_a = List[Face]()
        var face_b = List[Face]()
        for f in self.mesh_b.faces():
            var hs = List[Halfedge]()
            var h = self.mesh_b.halfedge(f)
            for _ in range(3):
                hs.append(h)
                h = self.mesh_b.next(h)
            var sides = List[List[Int]]()
            for k in range(3):
                var e = self.mesh_b.edge(hs[k])
                var side = crossings[e].copy()
                if hs[k] != self.mesh_b.halfedge(e):
                    side.reverse()
                sides.append(side^)
            for new_f in slice_face(sides[0], sides[1], sides[2]):
                if len(new_f) <= 2:
                    # a degenerate (two-sided) face: skipped
                    continue
                face_a.append(self._source_face_a(new_f, parents))
                faces.append(new_f.copy())
                face_b.append(f)
        return _MeshData(faces^, parents^, face_a^, face_b^)

    def _source_face_a(
        self, new_f: List[Int], parents: List[Int]
    ) raises GeometryError -> Face:
        """Returns the face of `A` a face of the subdivision lies in: the
        face of `A` beside its first face or edge point (else vertex) that
        all its points are in or on."""
        var search = self.points[parents[new_f[0]]].pos_a
        var best = 0
        for k in range(len(new_f)):
            var p = self.points[parents[new_f[k]]].pos_a
            if (
                p.type == SurfacePointType.FACE
                and search.type != SurfacePointType.FACE
            ):
                search = p
                best = k
            elif (
                p.type == SurfacePointType.EDGE
                and search.type == SurfacePointType.VERTEX
            ):
                search = p
                best = k
        var candidates = List[Face]()
        match search.type:
            case .VERTEX:
                for g in self.mesh_a.adjacent_faces(search.vertex):
                    candidates.append(g)
            case .EDGE:
                var h = self.mesh_a.halfedge(search.edge)
                if self.mesh_a.is_interior(h):
                    candidates.append(self.mesh_a.face(h))
                if self.mesh_a.is_interior(self.mesh_a.twin(h)):
                    candidates.append(self.mesh_a.face(self.mesh_a.twin(h)))
            case _:
                candidates.append(search.face)
        for g in candidates:
            var good = True
            var test = SurfacePoint(g, Vector3.zero())
            for k in range(len(new_f)):
                if k == best:
                    continue
                if not check_adjacent(
                    self.mesh_a, test, self.points[parents[new_f[k]]].pos_a
                ):
                    good = False
                    break
            if good:
                return g
        raise GeometryError(
            .internal, "common subdivision: could not find a face of A"
        )


@fieldwise_init
struct _MeshData(Movable):
    """The subdivision's faces and their sources."""

    var faces: List[List[Int]]
    """The faces, over the vertex numbering of `parents`."""
    var parents: List[Int]
    """Each vertex's point."""
    var face_a: List[Face]
    """Each face's face of `A`."""
    var face_b: List[Face]
    """Each face's face of `B`."""


# ===----------------------------------------------------------------------=== #
# Slicing a face of B
# ===----------------------------------------------------------------------=== #


def slice_face(
    pij: List[Int], pjk: List[Int], pki: List[Int]
) raises GeometryError -> List[List[Int]]:
    """Cuts a triangle of `B` into the faces of the subdivision, from the
    points along its three sides (each from its tail to its tip, ends
    included).

    Args:
        pij: The points along the first side.
        pjk: Along the second.
        pki: Along the third.

    Returns:
        The faces, as lists of points.

    Raises:
        GeometryError: If the crossing counts are inconsistent.
    """
    if len(pij) >= len(pjk) and len(pij) >= len(pki):
        return slice_nicely_ordered_face(pij, pjk, pki)
    if len(pjk) >= len(pki) and len(pjk) >= len(pij):
        return slice_nicely_ordered_face(pjk, pki, pij)
    return slice_nicely_ordered_face(pki, pij, pjk)


def _drop_adjacent_duplicates(var v: List[Int]) -> List[Int]:
    """Removes each entry equal to the next (cyclically)."""
    var i = 0
    while i < len(v):
        if v[i] == v[(i + 1) % len(v)]:
            _ = v.pop(i)
        else:
            i += 1
    return v^


def slice_nicely_ordered_face(
    pij: List[Int], pjk: List[Int], pki: List[Int]
) raises GeometryError -> List[List[Int]]:
    """Cuts a triangle whose first side has the most crossings
    (`slice_face()`).

    Args:
        pij: The points along the first side (the longest list).
        pjk: Along the second.
        pki: Along the third.

    Returns:
        The faces.

    Raises:
        GeometryError: If the crossing counts are inconsistent.
    """
    var nij = len(pij) - 2
    var njk = len(pjk) - 2
    var nki = len(pki) - 2
    var faces = List[List[Int]]()
    if nij > njk + nki:
        # a fan: curves leave vertex k
        var ci = nki
        var cj = njk
        var ek = nij - njk - nki
        for ic in range(ci + 1):
            faces.append(
                _drop_adjacent_duplicates(
                    [pij[ic], pij[ic + 1], _rev(pki, ic + 1), _rev(pki, ic)]
                )
            )
        for ic in range(cj + 1):
            faces.append(
                _drop_adjacent_duplicates(
                    [pjk[ic], pjk[ic + 1], _rev(pij, ic + 1), _rev(pij, ic)]
                )
            )
        for ie in range(ek - 1):
            faces.append(
                _drop_adjacent_duplicates(
                    [pki[0], pij[ci + 1 + ie], pij[ci + 2 + ie]]
                )
            )
        return faces^
    # three corners and a middle
    if (nij + njk + nki) % 2 != 0:
        raise GeometryError(
            .value,
            (
                "slice_face: crossing counts obeying the triangle inequality"
                " must sum to an even number"
            ),
        )
    var ci = (nij - njk + nki) // 2
    var cj = (njk - nki + nij) // 2
    var ck = (nki - nij + njk) // 2
    for ic in range(ci):
        faces.append(
            _drop_adjacent_duplicates(
                [pij[ic], pij[ic + 1], _rev(pki, ic + 1), _rev(pki, ic)]
            )
        )
    for ic in range(cj):
        faces.append(
            _drop_adjacent_duplicates(
                [pjk[ic], pjk[ic + 1], _rev(pij, ic + 1), _rev(pij, ic)]
            )
        )
    for ic in range(ck):
        faces.append(
            _drop_adjacent_duplicates(
                [pki[ic], pki[ic + 1], _rev(pjk, ic + 1), _rev(pjk, ic)]
            )
        )
    faces.append(
        _drop_adjacent_duplicates(
            [
                _rev(pki, ci),
                pij[ci],
                _rev(pij, cj),
                pjk[cj],
                _rev(pjk, ck),
                pki[ck],
            ]
        )
    )
    return faces^


@inline(.always)
def _rev(p: List[Int], a: Int) -> Int:
    """Returns the `a`-th point from a side's end."""
    return p[len(p) - 1 - a]
