# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# embedded_geometry_interface.h and src/surface/
# embedded_geometry_interface.cpp (commit 019669d, MIT License, Copyright
# (c) 2017-2019 Nicholas Sharp and the geometry-central contributors); see
# NOTICE.
# ===----------------------------------------------------------------------=== #
"""
Embedded geometry (`mogeometry.surface.embedded_geometry_interface`)
===================================================================
The quantities of a surface with vertex positions in space: face
centroids, face and vertex normals, tangent bases, and dual mean
curvature normals, plus the dihedral angles. `EmbeddedGeometry` is
geometry-central's `EmbeddedGeometryInterface`; `VertexPositionGeometry`
realizes it.

As in geometry-central, an embedded geometry computes edge lengths, face
areas, corner angles, and cotan weights from the positions directly, not
from edge lengths, so its values differ from an `EdgeLengthGeometry`'s
in the last bits. Face areas, centroids, normals, and corner angles work
on polygons; the rest need triangles.

Differences from geometry-central: see `base_geometry_interface`. The
polygon operators (Bunge et al.'s virtual refinement Laplacian and its
relatives) are not ported yet.
"""

from std.math import acos, atan2

from mogeometry.surface.base_geometry_interface import (
    Quantity,
    depends,
    widen,
)
from mogeometry.surface.extrinsic_geometry_interface import (
    ExtrinsicGeometry,
    extrinsic_dependencies,
)
from mogeometry.surface.halfedge_element_types import (
    CornerData,
    EdgeData,
    FaceData,
    Halfedge,
    HalfedgeData,
    VertexData,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.utilities.utilities import clamp
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import TangentBasis, Vector3


# ===------------------------------------------------------------------------=== #
# The computations
# ===------------------------------------------------------------------------=== #


def compute_edge_lengths_from_positions(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3]
) -> EdgeData[Float64]:
    """The length of each edge.

    Args:
        mesh: The mesh.
        positions: The position of each vertex.

    Returns:
        The length of each edge.
    """
    var lengths = EdgeData[Float64](mesh, 0.0)
    for e in mesh.edges():
        var he = mesh.halfedge(e)
        lengths[e] = (
            positions[mesh.vertex(he)] - positions[mesh.vertex(mesh.next(he))]
        ).norm()
    return lengths^


def compute_edge_dihedral_angles(
    mesh: ManifoldSurfaceMesh,
    positions: VertexData[Vector3],
    face_normals: FaceData[Vector3],
) -> EdgeData[Float64]:
    """The signed angle between the normals of the two faces at each
    edge, positive where the surface is convex; zero on boundary edges.

    Args:
        mesh: The mesh.
        positions: The position of each vertex.
        face_normals: The unit normal of each face.

    Returns:
        The dihedral angle at each edge.
    """
    var angles = EdgeData[Float64](mesh, 0.0)
    for e in mesh.edges():
        if mesh.is_boundary(e):
            continue
        var he = mesh.halfedge(e)
        var n1 = face_normals[mesh.face(he)]
        var n2 = face_normals[mesh.face(mesh.twin(he))]
        var p_tail = positions[mesh.vertex(he)]
        var p_tip = positions[mesh.vertex(mesh.next(he))]
        var edge_dir = (p_tip - p_tail).unit()
        angles[e] = atan2(edge_dir.dot(n1.cross(n2)), n1.dot(n2))
    return angles^


def compute_face_centroids(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3]
) -> FaceData[Vector3]:
    """The mean of each face's vertex positions.

    Args:
        mesh: The mesh.
        positions: The position of each vertex.

    Returns:
        The centroid of each face.
    """
    var centroids = FaceData[Vector3](mesh, Vector3.zero())
    for f in mesh.faces():
        var c = Vector3.zero()
        var n = 0
        for v in mesh.adjacent_vertices(f):
            c += positions[v]
            n += 1
        c /= Float64(n)
        centroids[f] = c
    return centroids^


def compute_face_normals(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3]
) -> FaceData[Vector3]:
    """Each face's unit normal: of the cross product at one corner of a
    triangle, of the sum of the cross products at every corner of a
    polygon.

    Args:
        mesh: The mesh.
        positions: The position of each vertex.

    Returns:
        The normal of each face.
    """
    var normals = FaceData[Vector3](mesh, Vector3.zero())
    for f in mesh.faces():
        var s = Vector3.zero()
        for he_f in mesh.adjacent_halfedges(f):
            var he = he_f
            var p_a = positions[mesh.vertex(he)]
            he = mesh.next(he)
            var p_b = positions[mesh.vertex(he)]
            he = mesh.next(he)
            var p_c = positions[mesh.vertex(he)]
            s += (p_b - p_a).cross(p_c - p_a)
            if mesh.next(he) == he_f:
                break
        normals[f] = s.unit()
    return normals^


def compute_vertex_normals(
    mesh: ManifoldSurfaceMesh,
    face_normals: FaceData[Vector3],
    corner_angles: CornerData[Float64],
) -> VertexData[Vector3]:
    """Each vertex's unit normal: the mean of the normals of the faces
    around it, weighted by the corner angles.

    Args:
        mesh: The mesh.
        face_normals: The unit normal of each face.
        corner_angles: The angle at each corner.

    Returns:
        The normal of each vertex.
    """
    var normals = VertexData[Vector3](mesh, Vector3.zero())
    for v in mesh.vertices():
        var s = Vector3.zero()
        for c in mesh.adjacent_corners(v):
            s += corner_angles[c] * face_normals[mesh.face(c)]
        normals[v] = s.unit()
    return normals^


def compute_face_tangent_basis(
    mesh: ManifoldSurfaceMesh,
    positions: VertexData[Vector3],
    face_normals: FaceData[Vector3],
    halfedge_vectors_in_face: HalfedgeData[Vector2],
) -> FaceData[TangentBasis]:
    """An orthonormal tangent basis for each face, whose x axis is the
    one of `halfedge_vectors_in_face`.

    Args:
        mesh: The mesh.
        positions: The position of each vertex.
        face_normals: The unit normal of each face.
        halfedge_vectors_in_face: The vector of each halfedge in its
            face.

    Returns:
        The basis of each face.
    """
    var bases = FaceData[TangentBasis](
        mesh, TangentBasis(Vector3.zero(), Vector3.zero())
    )
    for f in mesh.faces():
        var sum_x = Vector3.zero()
        var n = face_normals[f]
        var triangle = mesh.is_triangle(f)
        for he in mesh.adjacent_halfedges(f):
            var e_vec = (
                positions[mesh.vertex(mesh.next(he))]
                - positions[mesh.vertex(he)]
            ).remove_component(n)
            var angle = halfedge_vectors_in_face[he].arg()
            sum_x += e_vec.rotate_around(n, -angle)
            if triangle:
                break
        var basis_x = sum_x.unit()
        bases[f] = TangentBasis(basis_x, n.cross(basis_x))
    return bases^


def compute_vertex_tangent_basis(
    mesh: ManifoldSurfaceMesh,
    positions: VertexData[Vector3],
    vertex_normals: VertexData[Vector3],
    halfedge_vectors_in_vertex: HalfedgeData[Vector2],
) -> VertexData[TangentBasis]:
    """An orthonormal tangent basis at each vertex, whose x axis is the
    one of `halfedge_vectors_in_vertex`.

    Args:
        mesh: The mesh.
        positions: The position of each vertex.
        vertex_normals: The unit normal of each vertex.
        halfedge_vectors_in_vertex: The vector of each halfedge at its
            tail vertex.

    Returns:
        The basis at each vertex.
    """
    var bases = VertexData[TangentBasis](
        mesh, TangentBasis(Vector3.zero(), Vector3.zero())
    )
    for v in mesh.vertices():
        var sum_x = Vector3.zero()
        var n = vertex_normals[v]
        for he in mesh.outgoing_halfedges(v):
            var e_vec = (
                positions[mesh.vertex(mesh.next(he))]
                - positions[mesh.vertex(he)]
            ).remove_component(n)
            var angle = halfedge_vectors_in_vertex[he].arg()
            sum_x += e_vec.rotate_around(n, -angle)
        var basis_x = sum_x.unit()
        bases[v] = TangentBasis(basis_x, n.cross(basis_x))
    return bases^


def compute_vertex_dual_mean_curvature_normals(
    mesh: ManifoldSurfaceMesh,
    positions: VertexData[Vector3],
    edge_cotan_weights: EdgeData[Float64],
) -> VertexData[Vector3]:
    """Half the cotan Laplacian of the positions at each vertex: the
    integrated mean curvature normal (its norm is not
    `vertex_mean_curvatures`, which uses dihedral angles).

    Args:
        mesh: The mesh.
        positions: The position of each vertex.
        edge_cotan_weights: The cotan weight of each edge.

    Returns:
        The mean curvature normal at each vertex.
    """
    var hn = VertexData[Vector3](mesh, Vector3.zero())
    for e in mesh.edges():
        var w = edge_cotan_weights[e]
        var he = mesh.halfedge(e)
        var v_tail = mesh.tail_vertex(he)
        var v_tip = mesh.tip_vertex(he)
        var p_tail = positions[v_tail]
        var p_tip = positions[v_tip]
        hn[v_tail] += w * (p_tail - p_tip) / 2
        hn[v_tip] += w * (p_tip - p_tail) / 2
    return hn^


def compute_face_areas_from_positions(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3]
) -> FaceData[Float64]:
    """Each face's area from the positions (half the norm of the sum of
    the cross products of consecutive positions; also for polygons).

    Args:
        mesh: The mesh.
        positions: The position of each vertex.

    Returns:
        The area of each face.
    """
    var areas = FaceData[Float64](mesh, 0.0)
    for f in mesh.faces():
        var n = Vector3.zero()
        for he in mesh.adjacent_halfedges(f):
            var p_a = positions[mesh.vertex(he)]
            var p_b = positions[mesh.vertex(mesh.next(he))]
            n += p_a.cross(p_b)
        areas[f] = 0.5 * n.norm()
    return areas^


def compute_corner_angles_from_positions(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3]
) -> CornerData[Float64]:
    """Each corner's angle from the positions (also for polygons).

    Args:
        mesh: The mesh.
        positions: The position of each vertex.

    Returns:
        The angle at each corner, in radians.
    """
    var angles = CornerData[Float64](mesh, 0.0)
    for f in mesh.faces():
        for he in mesh.adjacent_halfedges(f):
            var p_a = positions[mesh.vertex(he)]
            var he_next = mesh.next(he)
            var p_b = positions[mesh.vertex(he_next)]
            var p_c = positions[mesh.vertex(mesh.next(he_next))]
            var q = (p_c - p_b).unit().dot((p_a - p_b).unit())
            angles[mesh.corner(he_next)] = acos(clamp(q, -1.0, 1.0))
    return angles^


@always_inline
def _halfedge_cotan_from_positions(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3], h: Halfedge
) raises -> Float64:
    """Half the cotangent of the angle opposite interior halfedge `h`."""
    var he = h
    var p_b = positions[mesh.vertex(he)]
    he = mesh.next(he)
    var p_c = positions[mesh.vertex(he)]
    he = mesh.next(he)
    var p_a = positions[mesh.vertex(he)]
    if mesh.next(he) != h:
        raise Error("cotan weights: faces must be triangular")
    var vec_r = p_b - p_a
    var vec_l = p_c - p_a
    var cot = vec_r.dot(vec_l) / vec_r.cross(vec_l).norm()
    return cot / 2


def compute_halfedge_cotan_weights_from_positions(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3]
) raises -> HalfedgeData[Float64]:
    """Half the cotangent of the angle opposite each interior halfedge,
    from the positions; zero for exterior halfedges.

    Args:
        mesh: The mesh (triangles).
        positions: The position of each vertex.

    Returns:
        The cotan weight of each halfedge.

    Raises:
        If a face is not a triangle.
    """
    var w = HalfedgeData[Float64](mesh, 0.0)
    for h in mesh.interior_halfedges():
        w[h] = _halfedge_cotan_from_positions(mesh, positions, h)
    return w^


def compute_edge_cotan_weights_from_positions(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3]
) raises -> EdgeData[Float64]:
    """The sum of each edge's halfedge cotan weights, from the
    positions.

    Args:
        mesh: The mesh (triangles).
        positions: The position of each vertex.

    Returns:
        The cotan weight of each edge.

    Raises:
        If a face is not a triangle.
    """
    var w = EdgeData[Float64](mesh, 0.0)
    for e in mesh.edges():
        var s = 0.0
        for h in mesh.adjacent_interior_halfedges(e):
            s += _halfedge_cotan_from_positions(mesh, positions, h)
        w[e] = s
    return w^


def embedded_dependencies(q: Int) -> UInt64:
    """What each quantity of an embedded geometry is computed from: the
    embedded quantities, and the intrinsic ones it computes from
    positions.

    Args:
        q: The quantity.

    Returns:
        The bit mask of its dependencies.
    """
    comptime Q = Quantity
    if q == Q.VERTEX_POSITIONS:
        return 0
    if (
        q == Q.EDGE_LENGTHS
        or q == Q.FACE_AREAS
        or q == Q.CORNER_ANGLES
        or q == Q.HALFEDGE_COTAN_WEIGHTS
        or q == Q.EDGE_COTAN_WEIGHTS
        or q == Q.FACE_CENTROIDS
        or q == Q.FACE_NORMALS
    ):
        return depends(Q.VERTEX_POSITIONS)
    if q == Q.EDGE_DIHEDRAL_ANGLES:
        return depends(Q.VERTEX_POSITIONS, Q.FACE_NORMALS)
    if q == Q.VERTEX_NORMALS:
        return depends(Q.FACE_NORMALS, Q.CORNER_ANGLES)
    if q == Q.FACE_TANGENT_BASIS:
        return depends(
            Q.VERTEX_POSITIONS, Q.FACE_NORMALS, Q.HALFEDGE_VECTORS_IN_FACE
        )
    if q == Q.VERTEX_TANGENT_BASIS:
        return depends(
            Q.VERTEX_POSITIONS, Q.VERTEX_NORMALS, Q.HALFEDGE_VECTORS_IN_VERTEX
        )
    if q == Q.VERTEX_DUAL_MEAN_CURVATURE_NORMALS:
        return depends(Q.EDGE_COTAN_WEIGHTS, Q.VERTEX_POSITIONS)
    return extrinsic_dependencies(q)


# ===------------------------------------------------------------------------=== #
# The interface
# ===------------------------------------------------------------------------=== #


trait EmbeddedGeometry(ExtrinsicGeometry):
    """A geometry with vertex positions in space: geometry-central's
    `EmbeddedGeometryInterface`. A realization provides the positions.
    """

    def _compute_embedded[q: Int](mut self) raises:
        """Computes any quantity, the intrinsic ones from positions where
        geometry-central does.

        Parameters:
            q: The quantity.

        Raises:
            If a face is not a triangle (where that is needed), or `q` is
            the positions (which a realization provides).
        """
        comptime Q = Quantity
        comptime if q == Q.VERTEX_POSITIONS:
            raise Error("vertex positions are given by the realization")
        elif q == Q.EDGE_LENGTHS:
            var r = compute_edge_lengths_from_positions(
                self.mesh(), self._cache().vertex_positions.unsafe_value()
            )
            self._cache().edge_lengths = r^
        elif q == Q.FACE_AREAS:
            var r = compute_face_areas_from_positions(
                self.mesh(), self._cache().vertex_positions.unsafe_value()
            )
            self._cache().face_areas = r^
        elif q == Q.CORNER_ANGLES:
            var r = compute_corner_angles_from_positions(
                self.mesh(), self._cache().vertex_positions.unsafe_value()
            )
            self._cache().corner_angles = r^
        elif q == Q.HALFEDGE_COTAN_WEIGHTS:
            var r = compute_halfedge_cotan_weights_from_positions(
                self.mesh(), self._cache().vertex_positions.unsafe_value()
            )
            self._cache().halfedge_cotan_weights = r^
        elif q == Q.EDGE_COTAN_WEIGHTS:
            var r = compute_edge_cotan_weights_from_positions(
                self.mesh(), self._cache().vertex_positions.unsafe_value()
            )
            self._cache().edge_cotan_weights = r^
        elif q == Q.EDGE_DIHEDRAL_ANGLES:
            var r = compute_edge_dihedral_angles(
                self.mesh(),
                self._cache().vertex_positions.unsafe_value(),
                self._cache().face_normals.unsafe_value(),
            )
            self._cache().edge_dihedral_angles = r^
        elif q == Q.FACE_CENTROIDS:
            var r = compute_face_centroids(
                self.mesh(), self._cache().vertex_positions.unsafe_value()
            )
            self._cache().face_centroids = r^
        elif q == Q.FACE_NORMALS:
            var r = compute_face_normals(
                self.mesh(), self._cache().vertex_positions.unsafe_value()
            )
            self._cache().face_normals = r^
        elif q == Q.VERTEX_NORMALS:
            var r = compute_vertex_normals(
                self.mesh(),
                self._cache().face_normals.unsafe_value(),
                self._cache().corner_angles.unsafe_value(),
            )
            self._cache().vertex_normals = r^
        elif q == Q.FACE_TANGENT_BASIS:
            var r = compute_face_tangent_basis(
                self.mesh(),
                self._cache().vertex_positions.unsafe_value(),
                self._cache().face_normals.unsafe_value(),
                self._cache().halfedge_vectors_in_face.unsafe_value(),
            )
            self._cache().face_tangent_basis = r^
        elif q == Q.VERTEX_TANGENT_BASIS:
            var r = compute_vertex_tangent_basis(
                self.mesh(),
                self._cache().vertex_positions.unsafe_value(),
                self._cache().vertex_normals.unsafe_value(),
                self._cache().halfedge_vectors_in_vertex.unsafe_value(),
            )
            self._cache().vertex_tangent_basis = r^
        elif q == Q.VERTEX_DUAL_MEAN_CURVATURE_NORMALS:
            var r = compute_vertex_dual_mean_curvature_normals(
                self.mesh(),
                self._cache().vertex_positions.unsafe_value(),
                self._cache().edge_cotan_weights.unsafe_value(),
            )
            self._cache().vertex_dual_mean_curvature_normals = r^
        else:
            self._compute_extrinsic[q]()

    # === Quantities

    def vertex_positions[
        o: ImmOrigin
    ](ref[o] self) -> ref[o] VertexData[Vector3]:
        """The position of each vertex (`Quantity.VERTEX_POSITIONS`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the positions.
        """
        self._check[Quantity.VERTEX_POSITIONS]()
        return widen[o](self._cache().vertex_positions.unsafe_value())

    def face_centroids[o: ImmOrigin](ref[o] self) -> ref[o] FaceData[Vector3]:
        """The mean of each face's vertex positions
        (`Quantity.FACE_CENTROIDS`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the centroids.
        """
        self._check[Quantity.FACE_CENTROIDS]()
        return widen[o](self._cache().face_centroids.unsafe_value())

    def face_normals[o: ImmOrigin](ref[o] self) -> ref[o] FaceData[Vector3]:
        """The unit normal of each face (`Quantity.FACE_NORMALS`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the normals.
        """
        self._check[Quantity.FACE_NORMALS]()
        return widen[o](self._cache().face_normals.unsafe_value())

    def vertex_normals[o: ImmOrigin](ref[o] self) -> ref[o] VertexData[Vector3]:
        """The angle-weighted unit normal of each vertex
        (`Quantity.VERTEX_NORMALS`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the normals.
        """
        self._check[Quantity.VERTEX_NORMALS]()
        return widen[o](self._cache().vertex_normals.unsafe_value())

    def face_tangent_basis[
        o: ImmOrigin
    ](ref[o] self) -> ref[o] FaceData[TangentBasis]:
        """An orthonormal tangent basis for each face
        (`Quantity.FACE_TANGENT_BASIS`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the bases.
        """
        self._check[Quantity.FACE_TANGENT_BASIS]()
        return widen[o](self._cache().face_tangent_basis.unsafe_value())

    def vertex_tangent_basis[
        o: ImmOrigin
    ](ref[o] self) -> ref[o] VertexData[TangentBasis]:
        """An orthonormal tangent basis at each vertex
        (`Quantity.VERTEX_TANGENT_BASIS`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the bases.
        """
        self._check[Quantity.VERTEX_TANGENT_BASIS]()
        return widen[o](self._cache().vertex_tangent_basis.unsafe_value())

    def vertex_dual_mean_curvature_normals[
        o: ImmOrigin
    ](ref[o] self) -> ref[o] VertexData[Vector3]:
        """Half the cotan Laplacian of the positions at each vertex
        (`Quantity.VERTEX_DUAL_MEAN_CURVATURE_NORMALS`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the normals.
        """
        self._check[Quantity.VERTEX_DUAL_MEAN_CURVATURE_NORMALS]()
        return widen[o](
            self._cache().vertex_dual_mean_curvature_normals.unsafe_value()
        )
