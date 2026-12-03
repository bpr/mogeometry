# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# surface_point.h and .ipp and src/surface/surface_point.cpp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""
Points on a surface (`mogeometry.surface.surface_point`)
========================================================
`SurfacePoint`, a point on a triangle mesh given by the element it lies
in: a vertex, a point along an edge (`t_edge` from the edge's first
halfedge's tail, 0, to its tip, 1), or a point inside a face (barycentric
`face_coords`, in the order of the face's halfedges from
`mesh.halfedge(f)`). Algorithms take and return them: sources of the
heat method, geodesic paths, level sets.

```mojo
var p = SurfacePoint(f, Vector3(0.2, 0.3, 0.5))
var q = SurfacePoint(v).in_some_face(mesh)    # a face point at v
var x = p.interpolate(mesh, values)           # linear interpolation
```

Differences from geometry-central: the methods that navigate take the
mesh (`p.in_some_face(mesh)`, `p.nearest_vertex(mesh)`, and the
constructor from a halfedge, `SurfacePoint.along_halfedge(mesh, he,
t)`), since handles are bare indices; the free functions
`checkAdjacent`, `onSameElement`, `sharedFace`, and `sharedEdge` are
`check_adjacent(mesh, a, b)`, ...; errors raise instead of throwing
`std::logic_error`. Like geometry-central's, the face methods assume
triangles without checking.
"""

from std.math import isfinite, nan

from mogeometry.surface.halfedge_element_types import (
    Edge,
    Face,
    Halfedge,
    Vertex,
    VertexData,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.utilities.vector3 import Vector3


struct SurfacePointType(Equatable, ImplicitlyCopyable, Writable):
    """Which kind of element a `SurfacePoint` lies in."""

    var _code: UInt8

    comptime VERTEX = SurfacePointType(0)
    """At a vertex."""
    comptime EDGE = SurfacePointType(1)
    """Along an edge."""
    comptime FACE = SurfacePointType(2)
    """Inside a face."""

    def __init__(out self, code: UInt8):
        """A type from its code; use the named members instead.

        Args:
            code: 0, 1, or 2.
        """
        self._code = code

    def __eq__(self, other: Self) -> Bool:
        """Whether two types are the same.

        Args:
            other: The other type.

        Returns:
            True if they are equal.
        """
        return self._code == other._code

    def write_to(self, mut writer: Some[Writer]):
        """Writes the type's name.

        Args:
            writer: The destination.
        """
        if self._code == 0:
            writer.write("Vertex")
        elif self._code == 1:
            writer.write("Edge")
        else:
            writer.write("Face")


struct SurfacePoint(Equatable, ImplicitlyCopyable, Writable):
    """A point on a triangle mesh: at a vertex, along an edge, or inside
    a face. Only the fields of its `type` are meaningful."""

    var type: SurfacePointType
    """The kind of element the point lies in."""
    var vertex: Vertex
    """The vertex, if `type` is `VERTEX`."""
    var edge: Edge
    """The edge, if `type` is `EDGE`."""
    var t_edge: Float64
    """Where along `edge`: 0 at the tail of its first halfedge, 1 at its
    tip."""
    var face: Face
    """The face, if `type` is `FACE`."""
    var face_coords: Vector3
    """The barycentric coordinates in `face`, in the order of its
    halfedges' tail vertices starting from `mesh.halfedge(face)`."""

    def __init__(out self):
        """An invalid point: type `VERTEX` with the null vertex."""
        self.type = SurfacePointType.VERTEX
        self.vertex = Vertex()
        self.edge = Edge()
        self.t_edge = nan[DType.float64]()
        self.face = Face()
        self.face_coords = Vector3.undefined()

    def __init__(out self, v: Vertex):
        """The point at a vertex.

        Args:
            v: The vertex.
        """
        self = Self()
        self.vertex = v

    def __init__(out self, e: Edge, t_edge: Float64):
        """A point along an edge.

        Args:
            e: The edge.
            t_edge: Where along it, from 0 at the tail of its first
                halfedge to 1 at the tip.
        """
        self = Self()
        self.type = SurfacePointType.EDGE
        self.edge = e
        self.t_edge = t_edge

    def __init__(out self, f: Face, face_coords: Vector3):
        """A point inside a face.

        Args:
            f: The face.
            face_coords: Its barycentric coordinates.
        """
        self = Self()
        self.type = SurfacePointType.FACE
        self.face = f
        self.face_coords = face_coords

    @staticmethod
    def along_halfedge(
        mesh: ManifoldSurfaceMesh, he: Halfedge, t: Float64
    ) -> Self:
        """A point along a halfedge's edge, `t` from its tail (0) to its
        tip (1); geometry-central's `SurfacePoint(Halfedge, double)`.

        Args:
            mesh: The mesh.
            he: The halfedge.
            t: Where along it.

        Returns:
            The edge point.
        """
        var e = mesh.edge(he)
        return Self(e, t if he == mesh.halfedge(e) else 1.0 - t)

    # === Conversions

    def in_some_face(self, mesh: ManifoldSurfaceMesh) -> Self:
        """The same point as a point in a face: a face point itself, or
        one in the face of a vertex's or edge's first halfedge (an
        interior one, on a manifold mesh).

        Args:
            mesh: The mesh.

        Returns:
            The face point.
        """
        if self.type == SurfacePointType.VERTEX:
            var he = mesh.halfedge(self.vertex)
            var f = mesh.face(he)
            var target = mesh.halfedge(f)
            if he == target:
                return Self(f, Vector3(1.0, 0.0, 0.0))
            if mesh.next(he) == target:
                return Self(f, Vector3(0.0, 0.0, 1.0))
            return Self(f, Vector3(0.0, 1.0, 0.0))
        elif self.type == SurfacePointType.EDGE:
            var he = mesh.halfedge(self.edge)
            var f = mesh.face(he)
            var target = mesh.halfedge(f)
            var t = self.t_edge
            if he == target:
                return Self(f, Vector3(1.0 - t, t, 0.0))
            if mesh.next(he) == target:
                return Self(f, Vector3(t, 0.0, 1.0 - t))
            return Self(f, Vector3(0.0, 1.0 - t, t))
        return self

    def in_face(self, mesh: ManifoldSurfaceMesh, f: Face) raises -> Self:
        """The same point as a point in face `f`.

        Args:
            mesh: The mesh.
            f: A face the point is in or on the boundary of.

        Returns:
            The face point.

        Raises:
            If the point is not in or on `f`.
        """
        if self.type == SurfacePointType.VERTEX:
            var he = mesh.halfedge(f)
            for i in range(3):
                if mesh.vertex(he) == self.vertex:
                    var bary = Vector3.zero()
                    bary[i] = 1.0
                    return Self(f, bary)
                he = mesh.next(he)
        elif self.type == SurfacePointType.EDGE:
            var t = self.t_edge
            for target in mesh.adjacent_halfedges(self.edge):
                var i = 0
                for he in mesh.adjacent_halfedges(f):
                    if he == target:
                        var bary = Vector3.zero()
                        bary[i] = 1.0 - t
                        bary[(i + 1) % 3] = t
                        return Self(f, bary)
                    i += 1
                # along the other halfedge
                t = 1.0 - t
        elif self.face == f:
            return self
        raise Error(
            String("SurfacePoint ", self, " not adjacent to target face ", f)
        )

    def in_edge(self, mesh: ManifoldSurfaceMesh, e: Edge) raises -> Self:
        """The same point as a point along edge `e`.

        Args:
            mesh: The mesh.
            e: An edge the point is on, or one of whose ends it is.

        Returns:
            The edge point.

        Raises:
            If the point is not on `e` or at one of its ends.
        """
        if self.type == SurfacePointType.VERTEX:
            var he = mesh.halfedge(e)
            if self.vertex == mesh.tail_vertex(he):
                return Self(e, 0.0)
            elif self.vertex == mesh.tip_vertex(he):
                return Self(e, 1.0)
        elif self.type == SurfacePointType.EDGE and self.edge == e:
            return self
        raise Error(
            String("SurfacePoint ", self, " not adjacent to target edge ", e)
        )

    def nearest_vertex(self, mesh: ManifoldSurfaceMesh) -> Vertex:
        """The vertex nearest the point, by its coordinates (ties go to
        the first vertex).

        Args:
            mesh: The mesh.

        Returns:
            The vertex.
        """
        if self.type == SurfacePointType.VERTEX:
            return self.vertex
        elif self.type == SurfacePointType.EDGE:
            var he = mesh.halfedge(self.edge)
            if self.t_edge < 0.5:
                return mesh.vertex(he)
            return mesh.vertex(mesh.twin(he))
        var c = self.face_coords
        var he = mesh.halfedge(self.face)
        if c.x >= c.y and c.x >= c.z:
            return mesh.vertex(he)
        if c.y >= c.x and c.y >= c.z:
            return mesh.vertex(mesh.next(he))
        return mesh.vertex(mesh.next(mesh.next(he)))

    def interpolate(
        self, mesh: ManifoldSurfaceMesh, data: VertexData[Float64]
    ) -> Float64:
        """Linear interpolation of values at the vertices to the point.

        Args:
            mesh: The mesh.
            data: A value at each vertex.

        Returns:
            The interpolated value.
        """
        if self.type == SurfacePointType.VERTEX:
            return data[self.vertex]
        elif self.type == SurfacePointType.EDGE:
            var he = mesh.halfedge(self.edge)
            var tail = data[mesh.vertex(he)]
            var tip = data[mesh.vertex(mesh.twin(he))]
            return (1.0 - self.t_edge) * tail + self.t_edge * tip
        var he = mesh.halfedge(self.face)
        var a = data[mesh.vertex(he)]
        var b = data[mesh.vertex(mesh.next(he))]
        var c = data[mesh.vertex(mesh.next(mesh.next(he)))]
        var w = self.face_coords
        return (w.x * a) + (w.y * b) + (w.z * c)

    def interpolate(
        self, mesh: ManifoldSurfaceMesh, data: VertexData[Vector3]
    ) -> Vector3:
        """Linear interpolation of vectors at the vertices to the point
        (positions, say).

        Args:
            mesh: The mesh.
            data: A vector at each vertex.

        Returns:
            The interpolated vector.
        """
        if self.type == SurfacePointType.VERTEX:
            return data[self.vertex]
        elif self.type == SurfacePointType.EDGE:
            var he = mesh.halfedge(self.edge)
            var tail = data[mesh.vertex(he)]
            var tip = data[mesh.vertex(mesh.twin(he))]
            return (1.0 - self.t_edge) * tail + self.t_edge * tip
        var he = mesh.halfedge(self.face)
        var a = data[mesh.vertex(he)]
        var b = data[mesh.vertex(mesh.next(he))]
        var c = data[mesh.vertex(mesh.next(mesh.next(he)))]
        var w = self.face_coords
        return (w.x * a) + (w.y * b) + (w.z * c)

    def validate(self) raises:
        """Checks the point: a valid element, and finite coordinates
        within 1e-4 of `[0, 1]` (an edge parameter) or of the triangle
        (barycentric coordinates).

        Raises:
            If the point is invalid.
        """
        comptime EPS = 1e-4
        if self.type == SurfacePointType.VERTEX:
            if not self.vertex.is_valid():
                raise Error(
                    "surface point with Type::Vertex has invalid vertex ref"
                )
        elif self.type == SurfacePointType.EDGE:
            if not self.edge.is_valid():
                raise Error(
                    "surface point with Type::Edge has invalid edge ref"
                )
            if not isfinite(self.t_edge):
                raise Error(
                    "surface point with Type::Edge has non-finite tEdge"
                )
            if self.t_edge < -EPS or self.t_edge > 1.0 + EPS:
                raise Error(
                    String(
                        "surface point with Type::Edge has tEdge outside of",
                        " [0,1] = ",
                        self.t_edge,
                    )
                )
        else:
            var c = self.face_coords
            if not self.face.is_valid():
                raise Error(
                    "surface point with Type::Face has invalid face ref"
                )
            if not c.is_finite():
                raise Error(
                    "surface point with Type::Face has non-finite face coords"
                )
            if c.x < -EPS or c.y < -EPS or c.z < -EPS:
                raise Error(
                    String(
                        "surface point with Type::Face has negative bary",
                        " coord ",
                        c,
                    )
                )
            if c.x + c.y + c.z > 1.0 + EPS:
                raise Error(
                    String(
                        "surface point with Type::Face has bary coord that",
                        " sum to > 1 ",
                        c,
                    )
                )

    # === Comparison and printing

    def __eq__(self, other: Self) -> Bool:
        """Whether two points are the same element with the same
        coordinates (exactly).

        Args:
            other: The other point.

        Returns:
            True if they are equal.
        """
        if self.type != other.type:
            return False
        if self.type == SurfacePointType.VERTEX:
            return self.vertex == other.vertex
        elif self.type == SurfacePointType.EDGE:
            return self.edge == other.edge and self.t_edge == other.t_edge
        return self.face == other.face and self.face_coords == other.face_coords

    def write_to(self, mut writer: Some[Writer]):
        """Writes the point as geometry-central prints it.

        Args:
            writer: The destination.
        """
        if self.type == SurfacePointType.VERTEX:
            writer.write(
                "[SurfacePoint: type=Vertex, vertex= ", self.vertex, "]"
            )
        elif self.type == SurfacePointType.EDGE:
            writer.write(
                "[SurfacePoint: type=Edge, edge= ",
                self.edge,
                " tEdge= ",
                self.t_edge,
                "]",
            )
        else:
            writer.write(
                "[SurfacePoint: type=Face, face= ",
                self.face,
                " faceCoords= ",
                self.face_coords,
                "]",
            )


# ===----------------------------------------------------------------------=== #
# Adjacency
# ===----------------------------------------------------------------------=== #


def _vertex_vertex(mesh: ManifoldSurfaceMesh, a: Vertex, b: Vertex) -> Bool:
    for n in mesh.adjacent_vertices(a):
        if n == b:
            return True
    return False


def _vertex_edge(mesh: ManifoldSurfaceMesh, a: Vertex, b: Edge) -> Bool:
    for he in mesh.outgoing_halfedges(a):
        if b == mesh.edge(mesh.next(he)) or b == mesh.edge(he):
            return True
    return False


def _vertex_face(mesh: ManifoldSurfaceMesh, a: Vertex, b: Face) -> Bool:
    for f in mesh.adjacent_faces(a):
        if f == b:
            return True
    return False


def _edge_edge(mesh: ManifoldSurfaceMesh, a: Edge, b: Edge) -> Bool:
    var ha = mesh.halfedge(a)
    var hb = mesh.halfedge(b)
    var fa = mesh.face(ha)
    var ta = mesh.face(mesh.twin(ha))
    var fb = mesh.face(hb)
    var tb = mesh.face(mesh.twin(hb))
    return fa == fb or ta == fb or fa == tb or ta == tb


def _edge_face(mesh: ManifoldSurfaceMesh, a: Edge, b: Face) -> Bool:
    for e in mesh.adjacent_edges(b):
        if e == a:
            return True
    return False


def check_adjacent(
    mesh: ManifoldSurfaceMesh, a: SurfacePoint, b: SurfacePoint
) -> Bool:
    """Whether two points lie in adjacent elements: neighboring
    vertices, a vertex and an edge of a face around it (or one of its own
    edges), a vertex and a face around it, two edges sharing a face, an
    edge and a face it bounds, or the same face. Two points at the same
    vertex are not adjacent, as in geometry-central.

    Args:
        mesh: The mesh.
        a: A point.
        b: Another point.

    Returns:
        True if they are adjacent.
    """
    comptime T = SurfacePointType
    if a.type == T.VERTEX:
        if b.type == T.VERTEX:
            return _vertex_vertex(mesh, a.vertex, b.vertex)
        elif b.type == T.EDGE:
            return _vertex_edge(mesh, a.vertex, b.edge)
        return _vertex_face(mesh, a.vertex, b.face)
    elif a.type == T.EDGE:
        if b.type == T.VERTEX:
            return _vertex_edge(mesh, b.vertex, a.edge)
        elif b.type == T.EDGE:
            return _edge_edge(mesh, a.edge, b.edge)
        return _edge_face(mesh, a.edge, b.face)
    if b.type == T.VERTEX:
        return _vertex_face(mesh, b.vertex, a.face)
    elif b.type == T.EDGE:
        return _edge_face(mesh, b.edge, a.face)
    return a.face == b.face


def on_same_element(a: SurfacePoint, b: SurfacePoint) -> Bool:
    """Whether two points lie in the same vertex, edge, or face
    (whatever their coordinates).

    Args:
        a: A point.
        b: Another point.

    Returns:
        True if their types and elements agree.
    """
    if a.type != b.type:
        return False
    if a.type == SurfacePointType.VERTEX:
        return a.vertex == b.vertex
    elif a.type == SurfacePointType.EDGE:
        return a.edge == b.edge
    return a.face == b.face


def shared_face(
    mesh: ManifoldSurfaceMesh, a: SurfacePoint, b: SurfacePoint
) -> Face:
    """A face both points are in or on (the first found around `a`).

    Args:
        mesh: The mesh.
        a: A point.
        b: Another point.

    Returns:
        The face, or the null `Face()` if there is none.
    """
    if a.type == SurfacePointType.VERTEX:
        for f in mesh.adjacent_faces(a.vertex):
            if check_adjacent(mesh, SurfacePoint(f, Vector3.zero()), b):
                return f
    elif a.type == SurfacePointType.EDGE:
        for f in mesh.adjacent_faces(a.edge):
            if check_adjacent(mesh, SurfacePoint(f, Vector3.zero()), b):
                return f
    elif check_adjacent(mesh, a, b):
        return a.face
    return Face()


def shared_edge(
    mesh: ManifoldSurfaceMesh, a: SurfacePoint, b: SurfacePoint
) -> Edge:
    """The edge both points are on or at the ends of (neither may be a
    face point).

    Args:
        mesh: The mesh.
        a: A point.
        b: Another point.

    Returns:
        The edge, or the null `Edge()` if there is none.
    """
    comptime T = SurfacePointType
    if a.type == T.FACE or b.type == T.FACE:
        return Edge()
    if a.type == T.VERTEX:
        if b.type == T.VERTEX:
            for he in mesh.outgoing_halfedges(a.vertex):
                if mesh.tip_vertex(he) == b.vertex:
                    return mesh.edge(he)
        else:
            for e in mesh.adjacent_edges(a.vertex):
                if e == b.edge:
                    return e
    elif b.type == T.VERTEX:
        for e in mesh.adjacent_edges(b.vertex):
            if e == a.edge:
                return e
    elif a.edge == b.edge:
        return a.edge
    return Edge()
