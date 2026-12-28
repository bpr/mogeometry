# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# barycentric_vector.h, barycentric_vector.ipp, and
# src/surface/barycentric_vector.cpp (commit 019669d, MIT License,
# Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Represents tangent vectors on a triangle mesh in barycentric coordinates.

A `BarycentricVector` is the difference of two points (`SurfacePoint`s),
in barycentric coordinates: in a face, three coordinates that sum to
zero; along an edge, two; at a vertex, the zero vector. Lengths, inner
products, and rotations need only the edge lengths, so they work on any
intrinsic geometry.

*Differences from geometry-central:* the operations that navigate take
the mesh (`v.in_face(mesh, f)`, `u.add(mesh, w)`); geometry-central's
`+` and `-` become `add()` and `sub()`, and its free `shared_face`,
`shared_edge`, and `dot` become methods. Those that measure take the
geometry, or the mesh and the edge lengths. A vector whose points share
no face, a halfedge not in the face given, and a conversion to an
element the vector is not on raise.

*Where geometry-central is wrong:* `between(a, b)` along an edge is
`b - a`, as in a face; geometry-central's is `a - b` there (it writes
the edge coordinates `(t_b - t_a, t_a - t_b)`, the negation of the
barycentric difference `(t_a - t_b, t_b - t_a)`), which its signed heat
method never notices, since it takes only such a segment's length.

Examples:

```mojo
var v = BarycentricVector.between(mesh, a, b)  # b - a
var length = v.norm(geom)
var w = v.rotate90(geom)  # a quarter turn, in v's face
var c = v.dot(geom, w)  # 0.0
```
"""

from std.math import cos, sin, sqrt

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.halfedge_element_types import (
    Edge,
    EdgeData,
    Face,
    Halfedge,
    Vertex,
)
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.surface_point import (
    SurfacePoint,
    SurfacePointType,
    shared_edge,
    shared_face,
)
from mogeometry.utilities.utilities import PI, regularize_angle
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


struct BarycentricVectorType(Equatable, ImplicitlyCopyable, Writable):
    """Represents the kind of element a `BarycentricVector` lies in."""

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime FACE = BarycentricVectorType(0)
    """In a face: three coordinates."""
    comptime EDGE = BarycentricVectorType(1)
    """Along an edge: two coordinates."""
    comptime VERTEX = BarycentricVectorType(2)
    """At a vertex: the zero vector."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _code: UInt8
    """The kind's code: 0 for a face, 1 for an edge, 2 for a vertex."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, code: UInt8):
        """Creates a type from its code; use the named members instead.

        Args:
            code: 0, 1, or 2.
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
            True if they are equal.
        """
        return self._code == other._code

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the type's name.

        Args:
            writer: The destination.
        """
        match self._code:
            case 0:
                writer.write("Face")
            case 1:
                writer.write("Edge")
            case _:
                writer.write("Vertex")


def _lengths(
    mesh: ManifoldSurfaceMesh, lengths: EdgeData[Float64], f: Face
) -> Tuple[Float64, Float64, Float64]:
    """Returns the lengths of `f`'s edges `ij`, `jk`, `ki`, from its
    halfedge."""
    var he = mesh.halfedge(f)
    var l_ij = lengths[mesh.edge(he)]
    he = mesh.next(he)
    var l_jk = lengths[mesh.edge(he)]
    he = mesh.next(he)
    return (l_ij, l_jk, lengths[mesh.edge(he)])


struct BarycentricVector(Equatable, ImplicitlyCopyable, Writable):
    """Represents a tangent vector of a triangle mesh in barycentric
    coordinates (geometry-central's `BarycentricVector`).

    Only the fields of its `type` are meaningful.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var type: BarycentricVectorType
    """The kind of element the vector lies in."""
    var face: Face
    """The face, if `type` is `FACE`."""
    var face_coords: Vector3
    """The coordinates in `face`, summing to zero, in the order of its
    halfedges' tail vertices starting from `mesh.halfedge(face)`."""
    var edge: Edge
    """The edge, if `type` is `EDGE`."""
    var edge_coords: Vector2
    """The coordinates along `edge`, summing to zero: its first vertex's,
    then its second's."""
    var vertex: Vertex
    """The vertex, if `type` is `VERTEX`."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self):
        """Creates an invalid vector: type `FACE` with the null face."""
        self.type = BarycentricVectorType.FACE
        self.face = Face()
        self.face_coords = Vector3.undefined()
        self.edge = Edge()
        self.edge_coords = Vector2.undefined()
        self.vertex = Vertex()

    def __init__(out self, f: Face):
        """Creates the zero vector in a face.

        Args:
            f: The face.
        """
        self = Self(f, Vector3.zero())

    def __init__(out self, f: Face, face_coords: Vector3):
        """Creates a vector in a face.

        Args:
            f: The face.
            face_coords: Its coordinates (summing to zero).
        """
        self = Self()
        self.face = f
        self.face_coords = face_coords

    def __init__(out self, e: Edge, edge_coords: Vector2):
        """Creates a vector along an edge.

        Args:
            e: The edge.
            edge_coords: Its coordinates (summing to zero).
        """
        self = Self()
        self.type = BarycentricVectorType.EDGE
        self.edge = e
        self.edge_coords = edge_coords

    def __init__(out self, v: Vertex):
        """Creates the zero vector at a vertex.

        Args:
            v: The vertex.
        """
        self = Self()
        self.type = BarycentricVectorType.VERTEX
        self.vertex = v

    # ===------------------------------------------------------------------=== #
    # Factory methods
    # ===------------------------------------------------------------------=== #

    @staticmethod
    def between(
        mesh: ManifoldSurfaceMesh, a: SurfacePoint, b: SurfacePoint
    ) raises GeometryError -> Self:
        """Returns the vector from `a` to `b`: at the vertex if both are
        the same vertex, along their shared edge if they have one, else in
        their shared face.

        This is geometry-central's `BarycentricVector(p_a, p_b)`.

        Args:
            mesh: The mesh.
            a: The start.
            b: The end.

        Returns:
            `b - a`.

        Raises:
            GeometryError: If the points share no face.
        """
        if (
            a.type == SurfacePointType.VERTEX
            and b.type == SurfacePointType.VERTEX
            and a.vertex == b.vertex
        ):
            return Self(a.vertex)
        var e = shared_edge(mesh, a, b)
        if e != Edge():
            # a point at t has edge coordinates (1 - t, t)
            var s = a.in_edge(mesh, e).t_edge
            var t = b.in_edge(mesh, e).t_edge
            return Self(e, Vector2(s - t, t - s))
        var f = shared_face(mesh, a, b)
        if f == Face():
            raise GeometryError(
                .index,
                t"BarycentricVector: the points {a} and {b} share no face",
            )
        return Self(
            f, b.in_face(mesh, f).face_coords - a.in_face(mesh, f).face_coords
        )

    @staticmethod
    def along_halfedge(
        mesh: ManifoldSurfaceMesh, he: Halfedge, f: Face
    ) raises GeometryError -> Self:
        """Returns the vector along a halfedge, tail to tip, in a face of
        its edge (geometry-central's `BarycentricVector(he, f)`).

        Args:
            mesh: The mesh.
            he: The halfedge (of `f`, or its twin).
            f: The face.

        Returns:
            The face vector, -1 at the tail and 1 at the tip.

        Raises:
            GeometryError: If `he`'s edge is not an edge of `f`.
        """
        var e = mesh.edge(he)
        var k = 0
        for h in mesh.adjacent_halfedges(f):
            if mesh.edge(h) == e:
                var sign = 1.0 if h == he else -1.0
                var coords = Vector3.zero()
                coords[(k + 1) % 3] = 1.0
                coords[k] = -1.0
                return Self(f, coords * sign)
            k += 1
        raise GeometryError(
            .index, t"BarycentricVector: the halfedge {he} is not in {f}"
        )

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __mul__(self, s: Float64) -> Self:
        """Returns the vector scaled.

        Args:
            s: The factor.

        Returns:
            `s` times the vector.
        """
        comptime T = BarycentricVectorType
        if self.type == T.FACE:
            return Self(self.face, self.face_coords * s)
        if self.type == T.EDGE:
            return Self(self.edge, self.edge_coords * s)
        return self

    def __rmul__(self, s: Float64) -> Self:
        """Returns the vector scaled.

        Args:
            s: The factor.

        Returns:
            `s` times the vector.
        """
        return self * s

    def __truediv__(self, s: Float64) -> Self:
        """Returns the vector divided by a scalar.

        Args:
            s: The divisor.

        Returns:
            The vector over `s`.
        """
        comptime T = BarycentricVectorType
        if self.type == T.FACE:
            return Self(self.face, self.face_coords / s)
        if self.type == T.EDGE:
            return Self(self.edge, self.edge_coords / s)
        return self

    def __neg__(self) -> Self:
        """Returns the opposite vector.

        Returns:
            `-self`.
        """
        comptime T = BarycentricVectorType
        if self.type == T.FACE:
            return Self(self.face, -self.face_coords)
        if self.type == T.EDGE:
            return Self(self.edge, -self.edge_coords)
        return self

    def __imul__(mut self, s: Float64):
        """Scales the vector in place.

        Args:
            s: The factor.
        """
        self = self * s

    def __itruediv__(mut self, s: Float64):
        """Divides the vector by a scalar in place.

        Args:
            s: The divisor.
        """
        self = self / s

    def __eq__(self, other: Self) -> Bool:
        """Returns whether two vectors have the same type, element, and
        coordinates (exactly).

        Args:
            other: The other vector.

        Returns:
            True if they are equal.
        """
        if self.type != other.type:
            return False
        comptime T = BarycentricVectorType
        if self.type == T.FACE:
            return (
                self.face == other.face
                and self.face_coords == other.face_coords
            )
        if self.type == T.EDGE:
            return (
                self.edge == other.edge
                and self.edge_coords == other.edge_coords
            )
        return self.vertex == other.vertex

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the vector in geometry-central's format, with the
        coordinate fields' names in snake_case.

        Args:
            writer: The destination.
        """
        match self.type:
            case .FACE:
                writer.write(
                    "[BarycentricVector: type=Face, face= ",
                    self.face,
                    " face_coords= ",
                    self.face_coords,
                    "]",
                )
            case .EDGE:
                writer.write(
                    "[BarycentricVector: type=Edge, edge= ",
                    self.edge,
                    " edge_coords= ",
                    self.edge_coords,
                    "]",
                )
            case _:
                writer.write(
                    "[BarycentricVector: type=Vertex, vertex= ",
                    self.vertex,
                    "]",
                )

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def in_some_face(self, mesh: ManifoldSurfaceMesh) -> Self:
        """Returns the same vector as a face vector, in a face it is in or
        on (any, for an edge or vertex vector).

        Args:
            mesh: The mesh.

        Returns:
            The face vector (a copy, for a face vector).
        """
        comptime T = BarycentricVectorType
        if self.type == T.FACE:
            return self
        if self.type == T.EDGE:
            var target = mesh.halfedge(self.edge)
            var f = mesh.face(target)
            var he = mesh.halfedge(f)
            var c = self.edge_coords
            if target == he:
                return Self(f, Vector3(c.x, c.y, 0.0))
            he = mesh.next(he)
            if target == he:
                return Self(f, Vector3(0.0, c.x, c.y))
            return Self(f, Vector3(c.y, 0.0, c.x))
        return Self(mesh.face(mesh.halfedge(self.vertex)), Vector3.zero())

    def in_face(
        self, mesh: ManifoldSurfaceMesh, f: Face
    ) raises GeometryError -> Self:
        """Returns the same vector as a face vector in `f`.

        Args:
            mesh: The mesh.
            f: The face (the vector's own, or one it is on).

        Returns:
            The face vector.

        Raises:
            GeometryError: If the vector is not in or on `f`.
        """
        match self.type:
            case .FACE:
                if self.face == f:
                    return self
            case .EDGE:
                var c = self.edge_coords
                var he = mesh.halfedge(f)
                if self.edge == mesh.edge(he):
                    if mesh.orientation(he):
                        return Self(f, Vector3(c.x, c.y, 0.0))
                    return Self(f, Vector3(c.y, c.x, 0.0))
                he = mesh.next(he)
                if self.edge == mesh.edge(he):
                    if mesh.orientation(he):
                        return Self(f, Vector3(0.0, c.x, c.y))
                    return Self(f, Vector3(0.0, c.y, c.x))
                he = mesh.next(he)
                if self.edge == mesh.edge(he):
                    if mesh.orientation(he):
                        return Self(f, Vector3(c.y, 0.0, c.x))
                    return Self(f, Vector3(c.x, 0.0, c.y))
            case _:
                for v in mesh.adjacent_vertices(f):
                    if v == self.vertex:
                        return Self(f, Vector3.zero())
        raise GeometryError(.index, t"BarycentricVector {self} is not on {f}")

    def in_edge(
        self, mesh: ManifoldSurfaceMesh, e: Edge
    ) raises GeometryError -> Self:
        """Returns the same vector as an edge vector along `e`.

        Args:
            mesh: The mesh.
            e: The edge (the vector's own, or one at its vertex).

        Returns:
            The edge vector.

        Raises:
            GeometryError: If the vector is not on `e` or one of its vertices.
        """
        comptime T = BarycentricVectorType
        if self.type == T.EDGE:
            if self.edge == e:
                return self
        elif self.type == T.VERTEX:
            if (
                mesh.first_vertex(e) == self.vertex
                or mesh.second_vertex(e) == self.vertex
            ):
                return Self(e, Vector2.zero())
        raise GeometryError(.index, t"BarycentricVector {self} is not on {e}")

    def validate(self) raises GeometryError:
        """Checks that the vector has an element and finite coordinates
        that sum to zero (within `1e-5`).

        Raises:
            GeometryError: If it does not.
        """
        match self.type:
            case .FACE:
                if self.face == Face():
                    raise GeometryError(
                        .index, "BarycentricVector: a face vector with no face"
                    )
                if not self.face_coords.is_finite():
                    raise GeometryError(
                        .geometry,
                        (
                            "BarycentricVector: a face vector with non-finite"
                            " coords"
                        ),
                    )
                if abs(self.face_coords.sum()) > 1e-5:
                    raise GeometryError(
                        .value,
                        (
                            t"BarycentricVector: face coords"
                            t" {self.face_coords} do not sum to 0"
                        ),
                    )
            case .EDGE:
                if self.edge == Edge():
                    raise GeometryError(
                        .index, "BarycentricVector: an edge vector with no edge"
                    )
                if not self.edge_coords.is_finite():
                    raise GeometryError(
                        .geometry,
                        (
                            "BarycentricVector: an edge vector with non-finite"
                            " coords"
                        ),
                    )
                if abs(self.edge_coords.sum()) > 1e-5:
                    raise GeometryError(
                        .value,
                        (
                            t"BarycentricVector: edge coords"
                            t" {self.edge_coords} do not sum to 0"
                        ),
                    )
            case _:
                if self.vertex == Vertex():
                    raise GeometryError(
                        .index,
                        "BarycentricVector: a vertex vector with no vertex",
                    )

    def normalized_displacement(self) -> Self:
        """Returns the vector with its coordinates shifted to sum to zero.

        Returns:
            The shifted vector (a copy, for a vertex vector).
        """
        comptime T = BarycentricVectorType
        if self.type == T.FACE:
            return Self(
                self.face,
                self.face_coords
                - Vector3.constant(self.face_coords.sum() / 3.0),
            )
        if self.type == T.EDGE:
            return Self(
                self.edge,
                self.edge_coords
                - Vector2.constant(self.edge_coords.sum() / 2.0),
            )
        return self

    def normalize_displacement(mut self):
        """Shifts the coordinates to sum to zero, in place."""
        self = self.normalized_displacement()

    def norm2(
        self, mesh: ManifoldSurfaceMesh, lengths: EdgeData[Float64]
    ) -> Float64:
        """Returns the squared length.

        Args:
            mesh: The mesh.
            lengths: The edge lengths.

        Returns:
            `-(l_ij^2 u_i u_j + l_jk^2 u_j u_k + l_ki^2 u_k u_i)` in a
            face, `-l^2 u_0 u_1` along an edge, 0 at a vertex.
        """
        comptime T = BarycentricVectorType
        if self.type == T.FACE:
            var u = self.face_coords
            var l = _lengths(mesh, lengths, self.face)
            return -(
                (l[0] * l[0] * u.x * u.y)
                + (l[1] * l[1] * u.y * u.z)
                + (l[2] * l[2] * u.z * u.x)
            )
        if self.type == T.EDGE:
            var l = lengths[self.edge]
            return -l * l * self.edge_coords.x * self.edge_coords.y
        return 0.0

    def norm(
        self, mesh: ManifoldSurfaceMesh, lengths: EdgeData[Float64]
    ) -> Float64:
        """Returns the length.

        Args:
            mesh: The mesh.
            lengths: The edge lengths.

        Returns:
            The square root of `norm2`.
        """
        if self.type == BarycentricVectorType.VERTEX:
            return 0.0
        return sqrt(self.norm2(mesh, lengths))

    def norm(
        self, mut geom: Some[IntrinsicGeometry]
    ) raises GeometryError -> Float64:
        """Returns the length, in a geometry's edge lengths.

        Args:
            geom: The geometry (its edge lengths are required).

        Returns:
            The length.

        Raises:
            GeometryError: If the edge lengths cannot be computed.
        """
        geom.require[Quantity.EDGE_LENGTHS]()
        var out = self.norm(geom.mesh(), geom.edge_lengths())
        geom.unrequire[Quantity.EDGE_LENGTHS]()
        return out

    def norm2(
        self, mut geom: Some[IntrinsicGeometry]
    ) raises GeometryError -> Float64:
        """Returns the squared length, in a geometry's edge lengths.

        Args:
            geom: The geometry (its edge lengths are required).

        Returns:
            The squared length.

        Raises:
            GeometryError: If the edge lengths cannot be computed.
        """
        geom.require[Quantity.EDGE_LENGTHS]()
        var out = self.norm2(geom.mesh(), geom.edge_lengths())
        geom.unrequire[Quantity.EDGE_LENGTHS]()
        return out

    def dot(
        self,
        mesh: ManifoldSurfaceMesh,
        lengths: EdgeData[Float64],
        other: Self,
    ) raises GeometryError -> Float64:
        """Returns the inner product with another vector, in a face they
        share.

        Args:
            mesh: The mesh.
            lengths: The edge lengths.
            other: The other vector.

        Returns:
            The inner product.

        Raises:
            GeometryError: If the vectors share no face.
        """
        var f = self.shared_face(mesh, other)
        if f == Face():
            raise GeometryError(
                .index,
                t"BarycentricVector.dot: {self} and {other} share no face",
            )
        var u = self.in_face(mesh, f).face_coords
        var v = other.in_face(mesh, f).face_coords
        var l = _lengths(mesh, lengths, f)
        var term1 = (u.y * v.x + u.x * v.y) * l[0] * l[0]
        var term2 = (u.z * v.y + u.y * v.z) * l[1] * l[1]
        var term3 = (u.z * v.x + u.x * v.z) * l[2] * l[2]
        return -0.5 * (term1 + term2 + term3)

    def dot(
        self, mut geom: Some[IntrinsicGeometry], other: Self
    ) raises GeometryError -> Float64:
        """Returns the inner product with another vector, in a geometry's
        edge lengths.

        Args:
            geom: The geometry (its edge lengths are required).
            other: The other vector.

        Returns:
            The inner product.

        Raises:
            GeometryError: If the vectors share no face.
        """
        geom.require[Quantity.EDGE_LENGTHS]()
        var out = self.dot(geom.mesh(), geom.edge_lengths(), other)
        geom.unrequire[Quantity.EDGE_LENGTHS]()
        return out

    def rotate90(
        self, mesh: ManifoldSurfaceMesh, lengths: EdgeData[Float64]
    ) raises GeometryError -> Self:
        """Returns the vector turned a quarter turn counterclockwise in
        its face.

        An edge vector turns in the face on its left, or on the boundary in
        its only face.

        Args:
            mesh: The mesh.
            lengths: The edge lengths.

        Returns:
            The rotated face vector (a vertex vector unchanged).

        Raises:
            GeometryError: If the face cannot be found (a malformed vector).
        """
        comptime T = BarycentricVectorType
        if self.type == T.VERTEX:
            return self
        var w = self
        if self.type == T.EDGE:
            var he = mesh.halfedge(self.edge)
            if self.edge_coords.x >= 0.0:
                he = mesh.twin(he)
            if not mesh.is_interior(he):
                he = mesh.twin(he)
            w = self.in_face(mesh, mesh.face(he))
        var u = w.face_coords
        var l = _lengths(mesh, lengths, w.face)
        var l_ij = l[0]
        var l_jk = l[1]
        var l_ki = l[2]
        var ai = l_ij * l_ij - l_jk * l_jk + l_ki * l_ki
        var aj = l_jk * l_jk - l_ki * l_ki + l_ij * l_ij
        var ak = l_ki * l_ki - l_ij * l_ij + l_jk * l_jk
        var s = 0.5 * (l_ij + l_jk + l_ki)
        var area = sqrt(s * (s - l_ij) * (s - l_jk) * (s - l_ki))
        var coords = Vector3(
            ak * u.z - aj * u.y, ai * u.x - ak * u.z, aj * u.y - ai * u.x
        )
        coords /= 4.0 * area
        return Self(w.face, coords)

    def rotate90(
        self, mut geom: Some[IntrinsicGeometry]
    ) raises GeometryError -> Self:
        """Returns the vector turned a quarter turn counterclockwise, in a
        geometry's edge lengths.

        Args:
            geom: The geometry (its edge lengths are required).

        Returns:
            The rotated vector.

        Raises:
            GeometryError: If the face cannot be found (a malformed vector).
        """
        geom.require[Quantity.EDGE_LENGTHS]()
        var out = self.rotate90(geom.mesh(), geom.edge_lengths())
        geom.unrequire[Quantity.EDGE_LENGTHS]()
        return out

    def rotate(
        self,
        mesh: ManifoldSurfaceMesh,
        lengths: EdgeData[Float64],
        angle: Float64,
    ) raises GeometryError -> Self:
        """Returns the vector turned counterclockwise by `angle` in its
        face.

        An edge vector turns in the face it turns into; turned by a half
        turn, it stays an edge vector.

        Args:
            mesh: The mesh.
            lengths: The edge lengths.
            angle: The angle, in radians.

        Returns:
            The rotated vector (a vertex vector unchanged).

        Raises:
            GeometryError: If the face cannot be found (a malformed vector).
        """
        comptime T = BarycentricVectorType
        if self.type == T.VERTEX:
            return self
        var w = self
        if self.type == T.EDGE:
            var theta = regularize_angle(angle)
            if theta == PI or theta == -PI:
                return Self(self.edge, -self.edge_coords)
            w = self._face_for_rotation(mesh, angle)
        var u = w.face_coords
        var l = _lengths(mesh, lengths, w.face)
        var l_ij = l[0]
        var l_jk = l[1]
        var l_ki = l[2]
        var lij2 = l_ij * l_ij
        var ljk2 = l_jk * l_jk
        var lki2 = l_ki * l_ki
        var a2 = (
            -(l_ij - l_jk - l_ki)
            * (l_ij + l_jk - l_ki)
            * (l_ij - l_jk + l_ki)
            * (l_ij + l_jk + l_ki)
            / 16.0
        )
        var b_a = 2.0 * sqrt(a2)
        var q_a2 = 4.0 * a2
        var ai2 = 0.5 * (lij2 - ljk2 + lki2)
        var aj2 = 0.5 * (ljk2 - lki2 + lij2)
        var ak2 = 0.5 * (lki2 - lij2 + ljk2)
        var c = cos(angle)
        var s = sin(angle)
        var one_minus_cos = 1.0 - c
        var aj2ak2 = aj2 * ak2
        var ai2ak2 = ai2 * ak2
        var ai2aj2 = ai2 * aj2
        var xi = (q_a2 * c + one_minus_cos * aj2ak2) * u.x
        var xj = (one_minus_cos * aj2ak2 - b_a * s * aj2) * u.y
        var xk = (one_minus_cos * aj2ak2 + b_a * s * ak2) * u.z
        var yi = (one_minus_cos * ai2ak2 + b_a * s * ai2) * u.x
        var yj = (q_a2 * c + one_minus_cos * ai2ak2) * u.y
        var yk = (one_minus_cos * ai2ak2 - b_a * s * ak2) * u.z
        var zi = (one_minus_cos * ai2aj2 - b_a * s * ai2) * u.x
        var zj = (one_minus_cos * ai2aj2 + b_a * s * aj2) * u.y
        var zk = (q_a2 * c + one_minus_cos * ai2aj2) * u.z
        var coords = Vector3(xi + xj + xk, yi + yj + yk, zi + zj + zk)
        coords /= q_a2
        return Self(w.face, coords)

    def rotate(
        self, mut geom: Some[IntrinsicGeometry], angle: Float64
    ) raises GeometryError -> Self:
        """Returns the vector turned counterclockwise by `angle`, in a
        geometry's edge lengths.

        Args:
            geom: The geometry (its edge lengths are required).
            angle: The angle, in radians.

        Returns:
            The rotated vector.

        Raises:
            GeometryError: If the face cannot be found (a malformed vector).
        """
        geom.require[Quantity.EDGE_LENGTHS]()
        var out = self.rotate(geom.mesh(), geom.edge_lengths(), angle)
        geom.unrequire[Quantity.EDGE_LENGTHS]()
        return out

    def shared_face(self, mesh: ManifoldSurfaceMesh, other: Self) -> Face:
        """Returns a face both vectors are in or on.

        Args:
            mesh: The mesh.
            other: The other vector.

        Returns:
            The face (the first found), or the null `Face()`.
        """
        match self.type:
            case .FACE:
                match other.type:
                    case .FACE:
                        if self.face == other.face:
                            return self.face
                    case .EDGE:
                        for e in mesh.adjacent_edges(self.face):
                            if e == other.edge:
                                return self.face
                    case _:
                        for v in mesh.adjacent_vertices(self.face):
                            if v == other.vertex:
                                return self.face
            case .EDGE:
                match other.type:
                    case .FACE:
                        for e in mesh.adjacent_edges(other.face):
                            if e == self.edge:
                                return other.face
                    case .EDGE:
                        for f in mesh.adjacent_faces(self.edge):
                            for e in mesh.adjacent_edges(f):
                                if e == other.edge:
                                    return f
                    case _:
                        for f in mesh.adjacent_faces(self.edge):
                            for v in mesh.adjacent_vertices(f):
                                if v == other.vertex:
                                    return f
            case _:
                match other.type:
                    case .FACE:
                        for v in mesh.adjacent_vertices(other.face):
                            if v == self.vertex:
                                return other.face
                    case .EDGE:
                        for f in mesh.adjacent_faces(other.edge):
                            for v in mesh.adjacent_vertices(f):
                                if v == self.vertex:
                                    return f
                    case _:
                        for f in mesh.adjacent_faces(self.vertex):
                            for v in mesh.adjacent_vertices(f):
                                if v == other.vertex:
                                    return f
        return Face()

    def shared_edge(self, mesh: ManifoldSurfaceMesh, other: Self) -> Edge:
        """Returns the edge both vectors are on (neither may be a face
        vector).

        Args:
            mesh: The mesh.
            other: The other vector.

        Returns:
            The edge, or the null `Edge()`.
        """
        comptime T = BarycentricVectorType
        if self.type == T.FACE or other.type == T.FACE:
            return Edge()
        if self.type == T.EDGE:
            var e = self.edge
            if other.type == T.EDGE:
                if e == other.edge:
                    return e
            elif (
                mesh.first_vertex(e) == other.vertex
                or mesh.second_vertex(e) == other.vertex
            ):
                return e
        elif other.type == T.EDGE:
            var e = other.edge
            if (
                mesh.first_vertex(e) == self.vertex
                or mesh.second_vertex(e) == self.vertex
            ):
                return e
        else:
            for he in mesh.outgoing_halfedges(self.vertex):
                if mesh.tip_vertex(he) == other.vertex:
                    return mesh.edge(he)
        return Edge()

    def add(
        self, mesh: ManifoldSurfaceMesh, other: Self
    ) raises GeometryError -> Self:
        """Returns the sum, on the edge or in the face the vectors share
        (geometry-central's `+`).

        Args:
            mesh: The mesh.
            other: The other vector.

        Returns:
            `self + other`.

        Raises:
            GeometryError: If the vectors share no face.
        """
        return self._combine(mesh, other, 1.0)

    def sub(
        self, mesh: ManifoldSurfaceMesh, other: Self
    ) raises GeometryError -> Self:
        """Returns the difference, on the edge or in the face the vectors
        share (geometry-central's `-`).

        Args:
            mesh: The mesh.
            other: The other vector.

        Returns:
            `self - other`.

        Raises:
            GeometryError: If the vectors share no face.
        """
        return self._combine(mesh, other, -1.0)

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _face_for_rotation(
        self, mesh: ManifoldSurfaceMesh, angle: Float64
    ) raises GeometryError -> Self:
        """Returns an edge vector as a face vector in the face it turns
        into (geometry-central's choice of face in `rotate`)."""
        var c0 = self.edge_coords.x
        var he = mesh.halfedge(self.edge)
        if c0 >= 0.0:
            he = mesh.twin(he)
        var theta = regularize_angle(angle)
        if not mesh.is_interior(he) and theta < PI:
            he = mesh.halfedge(self.edge)
        elif (
            mesh.is_boundary(self.edge)
            and mesh.is_interior(he)
            and (theta > PI)
        ):
            he = mesh.halfedge(self.edge)
        elif theta > PI:
            he = mesh.twin(he)
        return self.in_face(mesh, mesh.face(he))

    def _combine(
        self, mesh: ManifoldSurfaceMesh, other: Self, sign: Float64
    ) raises GeometryError -> Self:
        """Returns the sum (`sign > 0`) or the difference of two vectors,
        on the edge or in the face they share."""
        comptime T = BarycentricVectorType
        if (
            self.type == T.VERTEX
            and other.type == T.VERTEX
            and self.vertex == other.vertex
        ):
            return self
        var e = self.shared_edge(mesh, other)
        if e != Edge():
            var u = self.in_edge(mesh, e).edge_coords
            var w = other.in_edge(mesh, e).edge_coords
            return Self(e, u + w if sign > 0 else u - w)
        var f = self.shared_face(mesh, other)
        if f != Face():
            var u = self.in_face(mesh, f).face_coords
            var w = other.in_face(mesh, f).face_coords
            return Self(f, u + w if sign > 0 else u - w)
        raise GeometryError(
            .index, t"BarycentricVector: {self} and {other} share no face"
        )
