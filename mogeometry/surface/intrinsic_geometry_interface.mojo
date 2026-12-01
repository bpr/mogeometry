# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# intrinsic_geometry_interface.h and src/surface/
# intrinsic_geometry_interface.cpp (commit 019669d, MIT License, Copyright
# (c) 2017-2019 Nicholas Sharp and the geometry-central contributors); see
# NOTICE.
# ===----------------------------------------------------------------------=== #
"""
Intrinsic geometry (`mogeometry.surface.intrinsic_geometry_interface`)
=====================================================================
The quantities a surface's metric determines: edge lengths, face areas,
vertex dual areas, corner angles, angle sums and scaled angles, Gaussian
curvatures, cotan weights, length scales, and the tangent-space vectors
and transport. `IntrinsicGeometry` is the trait (geometry-central's
`IntrinsicGeometryInterface`); `EdgeLengthGeometry` and
`VertexPositionGeometry` realize it.

Each quantity is also a function of the quantities it is computed from
(`compute_face_areas(mesh, edge_lengths)`), with geometry-central's
formulas and order of operations. Faces must be triangles; the functions
raise otherwise (geometry-central's `GC_SAFETY_ASSERT`).

Differences from geometry-central: see `base_geometry_interface`. The
operators (`cotanLaplacian`, the mass matrices, the connection
Laplacians, the Crouzeix-Raviart operators, the DEC operators) are not
ported yet.
"""

from std.math import acos, sqrt

from mogeometry.surface.base_geometry_interface import (
    BaseGeometry,
    Quantity,
    base_dependencies,
    depends,
    widen,
)
from mogeometry.surface.halfedge_element_types import (
    CornerData,
    EdgeData,
    Face,
    FaceData,
    Halfedge,
    HalfedgeData,
    VertexData,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.utilities.utilities import PI, clamp
from mogeometry.utilities.vector2 import Vector2


# ===------------------------------------------------------------------------=== #
# The computations
# ===------------------------------------------------------------------------=== #


@always_inline
def _max0(x: Float64) -> Float64:
    """`std::max(0., x)`: 0 for NaN."""
    return x if 0.0 < x else 0.0


def _triangles_only(context: StaticString) -> Error:
    return Error(String(context, ": faces must be triangular"))


def compute_face_areas(
    mesh: ManifoldSurfaceMesh, edge_lengths: EdgeData[Float64]
) raises -> FaceData[Float64]:
    """Each face's area from its edge lengths (Heron's formula).

    Args:
        mesh: The mesh (triangles).
        edge_lengths: The length of each edge.

    Returns:
        The area of each face.

    Raises:
        If a face is not a triangle.
    """
    var areas = FaceData[Float64](mesh, 0.0)
    for f in mesh.faces():
        var he = mesh.halfedge(f)
        var a = edge_lengths[mesh.edge(he)]
        he = mesh.next(he)
        var b = edge_lengths[mesh.edge(he)]
        he = mesh.next(he)
        var c = edge_lengths[mesh.edge(he)]
        if mesh.next(he) != mesh.halfedge(f):
            raise _triangles_only("compute_face_areas")
        var s = (a + b + c) / 2.0
        var arg = s * (s - a) * (s - b) * (s - c)
        areas[f] = sqrt(_max0(arg))
    return areas^


def compute_vertex_dual_areas(
    mesh: ManifoldSurfaceMesh, face_areas: FaceData[Float64]
) -> VertexData[Float64]:
    """Each vertex's barycentric dual area: a third of the area of each
    face around it.

    Args:
        mesh: The mesh.
        face_areas: The area of each face.

    Returns:
        The dual area of each vertex.
    """
    var dual = VertexData[Float64](mesh, 0.0)
    for f in mesh.faces():
        var a = face_areas[f]
        for v in mesh.adjacent_vertices(f):
            dual[v] += a / 3.0
    return dual^


def compute_corner_angles(
    mesh: ManifoldSurfaceMesh, edge_lengths: EdgeData[Float64]
) raises -> CornerData[Float64]:
    """Each corner's angle from the edge lengths (the law of cosines).

    Args:
        mesh: The mesh (triangles).
        edge_lengths: The length of each edge.

    Returns:
        The angle at each corner, in radians.

    Raises:
        If a face is not a triangle.
    """
    var angles = CornerData[Float64](mesh, 0.0)
    for c in mesh.corners():
        var he_a = mesh.halfedge(c)
        var he_opp = mesh.next(he_a)
        var he_b = mesh.next(he_opp)
        if mesh.next(he_b) != he_a:
            raise _triangles_only("compute_corner_angles")
        var l_opp = edge_lengths[mesh.edge(he_opp)]
        var l_a = edge_lengths[mesh.edge(he_a)]
        var l_b = edge_lengths[mesh.edge(he_b)]
        var q = (l_a * l_a + l_b * l_b - l_opp * l_opp) / (2.0 * l_a * l_b)
        angles[c] = acos(clamp(q, -1.0, 1.0))
    return angles^


def compute_vertex_angle_sums(
    mesh: ManifoldSurfaceMesh, corner_angles: CornerData[Float64]
) -> VertexData[Float64]:
    """The sum of the corner angles at each vertex.

    Args:
        mesh: The mesh.
        corner_angles: The angle at each corner.

    Returns:
        The angle sum at each vertex.
    """
    var sums = VertexData[Float64](mesh, 0.0)
    for c in mesh.corners():
        sums[mesh.vertex(c)] += corner_angles[c]
    return sums^


def compute_corner_scaled_angles(
    mesh: ManifoldSurfaceMesh,
    corner_angles: CornerData[Float64],
    vertex_angle_sums: VertexData[Float64],
) -> CornerData[Float64]:
    """The corner angles scaled so that they sum to 2 pi around each
    interior vertex, and to pi around each boundary vertex.

    Args:
        mesh: The mesh.
        corner_angles: The angle at each corner.
        vertex_angle_sums: The angle sum at each vertex.

    Returns:
        The scaled angle at each corner.
    """
    var scaled = CornerData[Float64](mesh, 0.0)
    for c in mesh.corners():
        var v = mesh.vertex(c)
        if mesh.is_boundary(v):
            var s = PI / vertex_angle_sums[v]
            scaled[c] = s * corner_angles[c]
        else:
            var s = 2.0 * PI / vertex_angle_sums[v]
            scaled[c] = s * corner_angles[c]
    return scaled^


def compute_vertex_gaussian_curvatures(
    mesh: ManifoldSurfaceMesh, vertex_angle_sums: VertexData[Float64]
) -> VertexData[Float64]:
    """Each vertex's angle defect, 2 pi minus its angle sum (an
    integrated Gaussian curvature); zero at boundary vertices.

    Args:
        mesh: The mesh.
        vertex_angle_sums: The angle sum at each vertex.

    Returns:
        The Gaussian curvature at each vertex.
    """
    var k = VertexData[Float64](mesh, 0.0)
    for v in mesh.vertices():
        if not mesh.is_boundary(v):
            k[v] = 2.0 * PI - vertex_angle_sums[v]
    return k^


def compute_face_gaussian_curvatures(
    mesh: ManifoldSurfaceMesh, corner_scaled_angles: CornerData[Float64]
) raises -> FaceData[Float64]:
    """Each face's sum of scaled angles minus pi (the Gaussian curvature
    of the face in the flattened metric).

    Args:
        mesh: The mesh (triangles).
        corner_scaled_angles: The scaled angle at each corner.

    Returns:
        The Gaussian curvature of each face.

    Raises:
        If a face is not a triangle.
    """
    var k = FaceData[Float64](mesh, 0.0)
    for f in mesh.faces():
        var defect = -PI
        var he = mesh.halfedge(f)
        for _ in range(3):
            defect += corner_scaled_angles[mesh.corner(he)]
            he = mesh.next(he)
        if he != mesh.halfedge(f):
            raise _triangles_only("compute_face_gaussian_curvatures")
        k[f] = defect
    return k^


@always_inline
def _halfedge_cotan(
    mesh: ManifoldSurfaceMesh,
    edge_lengths: EdgeData[Float64],
    face_areas: FaceData[Float64],
    h: Halfedge,
) raises -> Float64:
    """Half the cotangent of the angle opposite interior halfedge `h`."""
    var he = h
    var l_ij = edge_lengths[mesh.edge(he)]
    he = mesh.next(he)
    var l_jk = edge_lengths[mesh.edge(he)]
    he = mesh.next(he)
    var l_ki = edge_lengths[mesh.edge(he)]
    he = mesh.next(he)
    if he != h:
        raise _triangles_only("cotan weights")
    var area = face_areas[mesh.face(he)]
    var cot = (-l_ij * l_ij + l_jk * l_jk + l_ki * l_ki) / (4.0 * area)
    return cot / 2


def compute_halfedge_cotan_weights(
    mesh: ManifoldSurfaceMesh,
    edge_lengths: EdgeData[Float64],
    face_areas: FaceData[Float64],
) raises -> HalfedgeData[Float64]:
    """Half the cotangent of the angle opposite each interior halfedge;
    zero for exterior halfedges.

    Args:
        mesh: The mesh (triangles).
        edge_lengths: The length of each edge.
        face_areas: The area of each face.

    Returns:
        The cotan weight of each halfedge.

    Raises:
        If a face is not a triangle.
    """
    var w = HalfedgeData[Float64](mesh, 0.0)
    for h in mesh.interior_halfedges():
        w[h] = _halfedge_cotan(mesh, edge_lengths, face_areas, h)
    return w^


def compute_edge_cotan_weights(
    mesh: ManifoldSurfaceMesh,
    edge_lengths: EdgeData[Float64],
    face_areas: FaceData[Float64],
) raises -> EdgeData[Float64]:
    """The sum of the halfedge cotan weights of each edge (the cotan
    Laplacian's off-diagonal weights).

    Args:
        mesh: The mesh (triangles).
        edge_lengths: The length of each edge.
        face_areas: The area of each face.

    Returns:
        The cotan weight of each edge.

    Raises:
        If a face is not a triangle.
    """
    var w = EdgeData[Float64](mesh, 0.0)
    for e in mesh.edges():
        var s = 0.0
        for h in mesh.adjacent_interior_halfedges(e):
            s += _halfedge_cotan(mesh, edge_lengths, face_areas, h)
        w[e] = s
    return w^


def compute_shape_length_scale(
    mesh: ManifoldSurfaceMesh, face_areas: FaceData[Float64]
) -> Float64:
    """The square root of the total area, a length scale of the shape.

    Args:
        mesh: The mesh.
        face_areas: The area of each face.

    Returns:
        The length scale.
    """
    var total = 0.0
    for f in mesh.faces():
        total += face_areas[f]
    return sqrt(total)


def compute_mesh_length_scale(
    mesh: ManifoldSurfaceMesh, edge_lengths: EdgeData[Float64]
) -> Float64:
    """The mean edge length, a length scale of the mesh.

    Args:
        mesh: The mesh.
        edge_lengths: The length of each edge.

    Returns:
        The length scale.
    """
    var total = 0.0
    for e in mesh.edges():
        total += edge_lengths[e]
    return total / Float64(mesh.n_edges())


def compute_halfedge_vectors_in_face(
    mesh: ManifoldSurfaceMesh,
    edge_lengths: EdgeData[Float64],
    face_areas: FaceData[Float64],
) raises -> HalfedgeData[Vector2]:
    """Each interior halfedge as a vector in its face's tangent plane,
    where the face's first halfedge points along the x axis; undefined
    (NaN) for exterior halfedges.

    Args:
        mesh: The mesh (triangles).
        edge_lengths: The length of each edge.
        face_areas: The area of each face.

    Returns:
        The vector of each halfedge.

    Raises:
        If a face is not a triangle.
    """
    var vecs = HalfedgeData[Vector2](mesh, Vector2.zero())
    for f in mesh.faces():
        var he_ab = mesh.halfedge(f)
        var he_bc = mesh.next(he_ab)
        var he_ca = mesh.next(he_bc)
        if mesh.next(he_ca) != he_ab:
            raise _triangles_only("compute_halfedge_vectors_in_face")
        var l_ab = edge_lengths[mesh.edge(he_ab)]
        var l_bc = edge_lengths[mesh.edge(he_bc)]
        var l_ca = edge_lengths[mesh.edge(he_ca)]
        var p_b = Vector2(l_ab, 0.0)
        # The altitude from C, and the offset of its foot from A.
        var h = 2.0 * face_areas[f] / l_ab
        var w = sqrt(_max0(l_ca * l_ca - h * h))
        if l_bc * l_bc > (l_ab * l_ab + l_ca * l_ca):
            w *= -1.0
        var p_c = Vector2(w, h)
        vecs[he_ab] = p_b
        vecs[he_bc] = p_c - p_b
        vecs[he_ca] = -p_c
    for h in mesh.exterior_halfedges():
        vecs[h] = Vector2.undefined()
    return vecs^


def compute_transport_vectors_across_halfedge(
    mesh: ManifoldSurfaceMesh, halfedge_vectors_in_face: HalfedgeData[Vector2]
) -> HalfedgeData[Vector2]:
    """The rotation (a unit complex number) taking a tangent vector of
    each halfedge's face to the face across it; undefined (NaN) on
    boundary edges.

    Args:
        mesh: The mesh.
        halfedge_vectors_in_face: The vector of each halfedge in its
            face.

    Returns:
        The transport rotation of each halfedge.
    """
    var t = HalfedgeData[Vector2](mesh, Vector2.undefined())
    for e in mesh.edges():
        if mesh.is_boundary(e):
            continue
        var he_a = mesh.halfedge(e)
        var he_b = mesh.twin(he_a)
        var vec_a = halfedge_vectors_in_face[he_a]
        var vec_b = halfedge_vectors_in_face[he_b]
        var rot = (-vec_b / vec_a).unit()
        t[he_a] = rot
        t[he_b] = rot.inv()
    return t^


def compute_halfedge_vectors_in_vertex(
    mesh: ManifoldSurfaceMesh,
    edge_lengths: EdgeData[Float64],
    corner_scaled_angles: CornerData[Float64],
) -> HalfedgeData[Vector2]:
    """Each halfedge as a vector in its tail vertex's tangent plane,
    where the vertex's first halfedge points along the x axis and angles
    are the scaled corner angles.

    Args:
        mesh: The mesh (triangles).
        edge_lengths: The length of each edge.
        corner_scaled_angles: The scaled angle at each corner.

    Returns:
        The vector of each halfedge.
    """
    var vecs = HalfedgeData[Vector2](mesh, Vector2.zero())
    for v in mesh.vertices():
        var coord_sum = 0.0
        var first = mesh.halfedge(v)
        var cur = first
        while True:
            vecs[cur] = (
                Vector2.from_angle(coord_sum) * edge_lengths[mesh.edge(cur)]
            )
            if not mesh.is_interior(cur):
                break
            coord_sum += corner_scaled_angles[mesh.corner(cur)]
            cur = mesh.twin(mesh.next(mesh.next(cur)))
            if cur == first:
                break
    return vecs^


def compute_transport_vectors_along_halfedge(
    mesh: ManifoldSurfaceMesh,
    halfedge_vectors_in_vertex: HalfedgeData[Vector2],
) -> HalfedgeData[Vector2]:
    """The rotation (a unit complex number) taking a tangent vector at
    each halfedge's tail vertex to its tip vertex.

    Args:
        mesh: The mesh.
        halfedge_vectors_in_vertex: The vector of each halfedge at its
            tail vertex.

    Returns:
        The transport rotation of each halfedge.
    """
    var t = HalfedgeData[Vector2](mesh, Vector2.zero())
    for e in mesh.edges():
        var he_a = mesh.halfedge(e)
        var he_b = mesh.twin(he_a)
        var vec_a = halfedge_vectors_in_vertex[he_a]
        var vec_b = halfedge_vectors_in_vertex[he_b]
        var rot = (-vec_b / vec_a).unit()
        t[he_a] = rot
        t[he_b] = rot.inv()
    return t^


def intrinsic_dependencies(q: Int) -> UInt64:
    """What each intrinsic quantity is computed from, as geometry-central
    computes it from edge lengths (realizations may override).

    Args:
        q: The quantity.

    Returns:
        The bit mask of its dependencies.
    """
    comptime Q = Quantity
    if q == Q.FACE_AREAS:
        return depends(Q.EDGE_LENGTHS)
    if q == Q.VERTEX_DUAL_AREAS:
        return depends(Q.FACE_AREAS)
    if q == Q.CORNER_ANGLES:
        return depends(Q.EDGE_LENGTHS)
    if q == Q.VERTEX_ANGLE_SUMS:
        return depends(Q.CORNER_ANGLES)
    if q == Q.CORNER_SCALED_ANGLES:
        return depends(Q.CORNER_ANGLES, Q.VERTEX_ANGLE_SUMS)
    if q == Q.VERTEX_GAUSSIAN_CURVATURES:
        return depends(Q.VERTEX_ANGLE_SUMS)
    if q == Q.FACE_GAUSSIAN_CURVATURES:
        return depends(Q.CORNER_SCALED_ANGLES)
    if q == Q.HALFEDGE_COTAN_WEIGHTS or q == Q.EDGE_COTAN_WEIGHTS:
        return depends(Q.EDGE_LENGTHS, Q.FACE_AREAS)
    if q == Q.SHAPE_LENGTH_SCALE:
        return depends(Q.FACE_AREAS)
    if q == Q.MESH_LENGTH_SCALE:
        return depends(Q.EDGE_LENGTHS)
    if q == Q.HALFEDGE_VECTORS_IN_FACE:
        return depends(Q.EDGE_LENGTHS, Q.FACE_AREAS)
    if q == Q.TRANSPORT_VECTORS_ACROSS_HALFEDGE:
        return depends(Q.HALFEDGE_VECTORS_IN_FACE)
    if q == Q.HALFEDGE_VECTORS_IN_VERTEX:
        return depends(Q.EDGE_LENGTHS, Q.CORNER_SCALED_ANGLES)
    if q == Q.TRANSPORT_VECTORS_ALONG_HALFEDGE:
        return depends(Q.HALFEDGE_VECTORS_IN_VERTEX)
    return base_dependencies(q)


# ===------------------------------------------------------------------------=== #
# The interface
# ===------------------------------------------------------------------------=== #


trait IntrinsicGeometry(BaseGeometry):
    """A geometry that knows lengths, areas, and angles (all of whose
    faces must be triangles): geometry-central's
    `IntrinsicGeometryInterface`. Algorithms that need only the metric
    take `[G: IntrinsicGeometry]`.
    """

    def _compute_intrinsic[q: Int](mut self) raises:
        """Computes an intrinsic (or base) quantity from edge lengths.

        Parameters:
            q: The quantity.

        Raises:
            If a face is not a triangle, or `q` is the edge lengths
            (which a realization provides).
        """
        comptime Q = Quantity
        comptime if q == Q.EDGE_LENGTHS:
            raise Error("edge lengths are given by the realization")
        elif q == Q.FACE_AREAS:
            var r = compute_face_areas(
                self.mesh(), self._cache().edge_lengths.unsafe_value()
            )
            self._cache().face_areas = r^
        elif q == Q.VERTEX_DUAL_AREAS:
            var r = compute_vertex_dual_areas(
                self.mesh(), self._cache().face_areas.unsafe_value()
            )
            self._cache().vertex_dual_areas = r^
        elif q == Q.CORNER_ANGLES:
            var r = compute_corner_angles(
                self.mesh(), self._cache().edge_lengths.unsafe_value()
            )
            self._cache().corner_angles = r^
        elif q == Q.VERTEX_ANGLE_SUMS:
            var r = compute_vertex_angle_sums(
                self.mesh(), self._cache().corner_angles.unsafe_value()
            )
            self._cache().vertex_angle_sums = r^
        elif q == Q.CORNER_SCALED_ANGLES:
            var r = compute_corner_scaled_angles(
                self.mesh(),
                self._cache().corner_angles.unsafe_value(),
                self._cache().vertex_angle_sums.unsafe_value(),
            )
            self._cache().corner_scaled_angles = r^
        elif q == Q.VERTEX_GAUSSIAN_CURVATURES:
            var r = compute_vertex_gaussian_curvatures(
                self.mesh(), self._cache().vertex_angle_sums.unsafe_value()
            )
            self._cache().vertex_gaussian_curvatures = r^
        elif q == Q.FACE_GAUSSIAN_CURVATURES:
            var r = compute_face_gaussian_curvatures(
                self.mesh(), self._cache().corner_scaled_angles.unsafe_value()
            )
            self._cache().face_gaussian_curvatures = r^
        elif q == Q.HALFEDGE_COTAN_WEIGHTS:
            var r = compute_halfedge_cotan_weights(
                self.mesh(),
                self._cache().edge_lengths.unsafe_value(),
                self._cache().face_areas.unsafe_value(),
            )
            self._cache().halfedge_cotan_weights = r^
        elif q == Q.EDGE_COTAN_WEIGHTS:
            var r = compute_edge_cotan_weights(
                self.mesh(),
                self._cache().edge_lengths.unsafe_value(),
                self._cache().face_areas.unsafe_value(),
            )
            self._cache().edge_cotan_weights = r^
        elif q == Q.SHAPE_LENGTH_SCALE:
            var r = compute_shape_length_scale(
                self.mesh(), self._cache().face_areas.unsafe_value()
            )
            self._cache().shape_length_scale = r
        elif q == Q.MESH_LENGTH_SCALE:
            var r = compute_mesh_length_scale(
                self.mesh(), self._cache().edge_lengths.unsafe_value()
            )
            self._cache().mesh_length_scale = r
        elif q == Q.HALFEDGE_VECTORS_IN_FACE:
            var r = compute_halfedge_vectors_in_face(
                self.mesh(),
                self._cache().edge_lengths.unsafe_value(),
                self._cache().face_areas.unsafe_value(),
            )
            self._cache().halfedge_vectors_in_face = r^
        elif q == Q.TRANSPORT_VECTORS_ACROSS_HALFEDGE:
            var r = compute_transport_vectors_across_halfedge(
                self.mesh(),
                self._cache().halfedge_vectors_in_face.unsafe_value(),
            )
            self._cache().transport_vectors_across_halfedge = r^
        elif q == Q.HALFEDGE_VECTORS_IN_VERTEX:
            var r = compute_halfedge_vectors_in_vertex(
                self.mesh(),
                self._cache().edge_lengths.unsafe_value(),
                self._cache().corner_scaled_angles.unsafe_value(),
            )
            self._cache().halfedge_vectors_in_vertex = r^
        elif q == Q.TRANSPORT_VECTORS_ALONG_HALFEDGE:
            var r = compute_transport_vectors_along_halfedge(
                self.mesh(),
                self._cache().halfedge_vectors_in_vertex.unsafe_value(),
            )
            self._cache().transport_vectors_along_halfedge = r^
        else:
            self._compute_base[q]()

    # === Quantities

    def edge_lengths[o: ImmOrigin](ref[o] self) -> ref[o] EdgeData[Float64]:
        """The length of each edge (`Quantity.EDGE_LENGTHS`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the lengths.
        """
        self._check[Quantity.EDGE_LENGTHS]()
        return widen[o](self._cache().edge_lengths.unsafe_value())

    def face_areas[o: ImmOrigin](ref[o] self) -> ref[o] FaceData[Float64]:
        """The area of each face (`Quantity.FACE_AREAS`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the areas.
        """
        self._check[Quantity.FACE_AREAS]()
        return widen[o](self._cache().face_areas.unsafe_value())

    def vertex_dual_areas[
        o: ImmOrigin
    ](ref[o] self) -> ref[o] VertexData[Float64]:
        """The barycentric dual area of each vertex
        (`Quantity.VERTEX_DUAL_AREAS`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the areas.
        """
        self._check[Quantity.VERTEX_DUAL_AREAS]()
        return widen[o](self._cache().vertex_dual_areas.unsafe_value())

    def corner_angles[o: ImmOrigin](ref[o] self) -> ref[o] CornerData[Float64]:
        """The angle at each corner, in radians
        (`Quantity.CORNER_ANGLES`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the angles.
        """
        self._check[Quantity.CORNER_ANGLES]()
        return widen[o](self._cache().corner_angles.unsafe_value())

    def vertex_angle_sums[
        o: ImmOrigin
    ](ref[o] self) -> ref[o] VertexData[Float64]:
        """The sum of the corner angles at each vertex
        (`Quantity.VERTEX_ANGLE_SUMS`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the sums.
        """
        self._check[Quantity.VERTEX_ANGLE_SUMS]()
        return widen[o](self._cache().vertex_angle_sums.unsafe_value())

    def corner_scaled_angles[
        o: ImmOrigin
    ](ref[o] self) -> ref[o] CornerData[Float64]:
        """The corner angles scaled to sum to 2 pi at interior vertices
        and pi at boundary vertices (`Quantity.CORNER_SCALED_ANGLES`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the angles.
        """
        self._check[Quantity.CORNER_SCALED_ANGLES]()
        return widen[o](self._cache().corner_scaled_angles.unsafe_value())

    def vertex_gaussian_curvatures[
        o: ImmOrigin
    ](ref[o] self) -> ref[o] VertexData[Float64]:
        """The angle defect at each vertex, zero at boundary vertices
        (`Quantity.VERTEX_GAUSSIAN_CURVATURES`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the curvatures.
        """
        self._check[Quantity.VERTEX_GAUSSIAN_CURVATURES]()
        return widen[o](self._cache().vertex_gaussian_curvatures.unsafe_value())

    def face_gaussian_curvatures[
        o: ImmOrigin
    ](ref[o] self) -> ref[o] FaceData[Float64]:
        """The sum of each face's scaled angles minus pi
        (`Quantity.FACE_GAUSSIAN_CURVATURES`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the curvatures.
        """
        self._check[Quantity.FACE_GAUSSIAN_CURVATURES]()
        return widen[o](self._cache().face_gaussian_curvatures.unsafe_value())

    def halfedge_cotan_weights[
        o: ImmOrigin
    ](ref[o] self) -> ref[o] HalfedgeData[Float64]:
        """Half the cotangent of the angle opposite each interior
        halfedge, zero for exterior ones
        (`Quantity.HALFEDGE_COTAN_WEIGHTS`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the weights.
        """
        self._check[Quantity.HALFEDGE_COTAN_WEIGHTS]()
        return widen[o](self._cache().halfedge_cotan_weights.unsafe_value())

    def edge_cotan_weights[
        o: ImmOrigin
    ](ref[o] self) -> ref[o] EdgeData[Float64]:
        """The sum of each edge's halfedge cotan weights
        (`Quantity.EDGE_COTAN_WEIGHTS`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the weights.
        """
        self._check[Quantity.EDGE_COTAN_WEIGHTS]()
        return widen[o](self._cache().edge_cotan_weights.unsafe_value())

    def shape_length_scale(self) -> Float64:
        """The square root of the total area
        (`Quantity.SHAPE_LENGTH_SCALE`).

        Returns:
            The length scale.
        """
        self._check[Quantity.SHAPE_LENGTH_SCALE]()
        return self._cache().shape_length_scale

    def mesh_length_scale(self) -> Float64:
        """The mean edge length (`Quantity.MESH_LENGTH_SCALE`).

        Returns:
            The length scale.
        """
        self._check[Quantity.MESH_LENGTH_SCALE]()
        return self._cache().mesh_length_scale

    def halfedge_vectors_in_face[
        o: ImmOrigin
    ](ref[o] self) -> ref[o] HalfedgeData[Vector2]:
        """Each interior halfedge as a vector in its face's tangent
        plane; NaN for exterior halfedges
        (`Quantity.HALFEDGE_VECTORS_IN_FACE`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the vectors.
        """
        self._check[Quantity.HALFEDGE_VECTORS_IN_FACE]()
        return widen[o](self._cache().halfedge_vectors_in_face.unsafe_value())

    def transport_vectors_across_halfedge[
        o: ImmOrigin
    ](ref[o] self) -> ref[o] HalfedgeData[Vector2]:
        """The rotation taking a tangent vector of each halfedge's face to
        the face across it; NaN on boundary edges
        (`Quantity.TRANSPORT_VECTORS_ACROSS_HALFEDGE`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the rotations.
        """
        self._check[Quantity.TRANSPORT_VECTORS_ACROSS_HALFEDGE]()
        return widen[o](
            self._cache().transport_vectors_across_halfedge.unsafe_value()
        )

    def halfedge_vectors_in_vertex[
        o: ImmOrigin
    ](ref[o] self) -> ref[o] HalfedgeData[Vector2]:
        """Each halfedge as a vector in its tail vertex's tangent plane
        (`Quantity.HALFEDGE_VECTORS_IN_VERTEX`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the vectors.
        """
        self._check[Quantity.HALFEDGE_VECTORS_IN_VERTEX]()
        return widen[o](self._cache().halfedge_vectors_in_vertex.unsafe_value())

    def transport_vectors_along_halfedge[
        o: ImmOrigin
    ](ref[o] self) -> ref[o] HalfedgeData[Vector2]:
        """The rotation taking a tangent vector at each halfedge's tail
        vertex to its tip vertex
        (`Quantity.TRANSPORT_VECTORS_ALONG_HALFEDGE`).

        Parameters:
            o: The geometry's origin.

        Returns:
            A reference to the rotations.
        """
        self._check[Quantity.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
        return widen[o](
            self._cache().transport_vectors_along_halfedge.unsafe_value()
        )
