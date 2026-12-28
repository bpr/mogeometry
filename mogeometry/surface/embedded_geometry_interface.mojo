# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# embedded_geometry_interface.h and src/surface/
# embedded_geometry_interface.cpp (commit 019669d, MIT License, Copyright
# (c) 2017-2019 Nicholas Sharp and the geometry-central contributors); see
# NOTICE.
# ===----------------------------------------------------------------------=== #
"""Computes the quantities of a surface with vertex positions in space.

These are face centroids, face and vertex normals, tangent bases, and
dual mean curvature normals, plus the dihedral angles and the polygon
operators. `EmbeddedGeometry` is geometry-central's
`EmbeddedGeometryInterface`; `VertexPositionGeometry` conforms to it.

As in geometry-central, an embedded geometry computes edge lengths, face
areas, corner angles, and cotan weights from the positions directly, not
from edge lengths, so its values differ from an `EdgeLengthGeometry`'s
in the last bits. Face areas, centroids, normals, corner angles, and the
vertex tangent bases work on polygons; the face tangent bases and the
cotan weights need triangles. Face areas and cotan weights run in
parallel (molina's `parallel_ranges`), element by element, with the
serial loops' results bit for bit.

The polygon operators work on any polygons: Bunge, Herholz, Kazhdan, and
Botsch, "Polygon Laplacian Made Simple" (Eurographics 2020), whose code
(https://github.com/mbotsch/polygon-laplacian, MIT, Copyright (C) 2020
Astrid Bunge, Philipp Herholz, Misha Kazhdan, Mario Botsch)
geometry-central adapted. Each face gets a virtual vertex, the point
minimizing the squared areas of the triangle fan it spans with the
face's edges, written as an affine combination of the face's vertices
(`virtual_refinement_area_weights()`, solved with molina's
`CompleteOrthogonalDecomposition`, as geometry-central uses Eigen's);
the Laplacian (`simple_polygon_laplacian()`), mass matrices, gradient,
and divergence are the fan's piecewise-linear ones with the virtual
vertex eliminated through those weights (the prolongation,
`simple_polygon_prolongation_matrix()`). On triangles they equal the
cotan Laplacian and the mass matrices. The weights' system is built from
cross products with the absolute positions, as geometry-central builds
it, so they lose precision as a face gets small relative to its
distance from the origin (on spot.ply, whose smallest faces have area
2.5e-5 at distance 1, a triangle's weights are within 6.4e-9 of 1/3).

*Differences from geometry-central:* see `base_geometry_interface`.

*Where geometry-central is wrong:*

- The polygon vertex connection Laplacian has a rotation for every pair
  of a face's vertices; geometry-central's drops the pairs across a
  diagonal (see `compute_simple_polygon_vertex_connection_laplacian()`).
- The polygon mass and stiffness matrices take a fan triangle's Heron
  argument as 0 when roundoff makes it negative (a degenerate face, such
  as one with collinear vertices); geometry-central's square root then
  gives NaN, which spreads through the vertex's row.
- The polygon gradient reads the positions of the vertices themselves;
  geometry-central's reads `vertex_positions[vertex_indices[v]]`, the
  wrong vertex on a mesh with deleted elements (not compressed).
"""

from std.math import acos, atan2, sqrt

from molina import (
    CSRMatrix,
    CompleteOrthogonalDecomposition,
    real_array,
    real_vector,
)
from molina.parallel import num_chunks, parallel_ranges

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import (
    Quantity,
    depends,
    unsafe_widen,
)
from mogeometry.surface.extrinsic_geometry_interface import (
    ExtrinsicGeometry,
    extrinsic_dependencies,
)
from mogeometry.surface.halfedge_element_types import (
    CornerData,
    Edge,
    EdgeData,
    Face,
    FaceData,
    Halfedge,
    HalfedgeData,
    Vertex,
    VertexData,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.utilities.linear_algebra_utilities import ComplexTriplets
from mogeometry.utilities.parallel_utilities import (
    any_true,
    imm_ptr,
    imm_ptr_to,
    mut_ptr,
)
from mogeometry.utilities.utilities import clamp
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import TangentBasis, Vector3


# ===----------------------------------------------------------------------=== #
# The computations
# ===----------------------------------------------------------------------=== #


def compute_edge_lengths_from_positions(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3]
) -> EdgeData[Float64]:
    """Computes the length of each edge from the positions.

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
    """Computes the signed angle between the normals of the two faces at
    each edge, positive where the surface is convex; zero on boundary
    edges.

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
    """Computes the mean of each face's vertex positions.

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
    """Computes each face's unit normal: of the cross product at one
    corner of a triangle, of the sum of the cross products at every corner
    of a polygon.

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
    """Computes each vertex's unit normal: the mean of the normals of the
    faces around it, weighted by the corner angles.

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
    """Computes an orthonormal tangent basis for each face, whose x axis
    is the one of `halfedge_vectors_in_face`.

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
    """Computes an orthonormal tangent basis at each vertex, whose x axis
    is the one of `halfedge_vectors_in_vertex`.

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
    """Computes half the cotan Laplacian of the positions at each vertex:
    the integrated mean curvature normal (its norm is not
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
) raises GeometryError -> FaceData[Float64]:
    """Computes each face's area from the positions (half the norm of the
    sum of the cross products of consecutive positions; also for
    polygons).

    Args:
        mesh: The mesh.
        positions: The position of each vertex.

    Returns:
        The area of each face.

    Raises:
        GeometryError: If `positions` does not have a value per element of the
            mesh.
    """
    positions._check_size(mesh, "compute_face_areas_from_positions")
    var n = mesh.face_index_size()
    var n_slots = mesh.n_faces_capacity()
    # SAFETY: `faces()` writes every slot of `areas` before it is read.
    var areas = List[Float64](unsafe_uninit_length=n_slots)
    var mp = imm_ptr_to(mesh)
    var pp = imm_ptr(positions.raw())
    var ap = mut_ptr(areas)

    def faces(chunk: Int, lo: Int, hi: Int) {mp, pp, ap, n}:
        # SAFETY: Each chunk writes its own slots of `ap`; the list, the mesh,
        # and the positions outlive the loop. `pp` has a value for each of the
        # mesh's vertex indices: `_check_size()` compared their number with the
        # mesh's.
        for i in range(lo, hi):
            ap.unsafe_offset(i)[] = 0.0
            if i >= n or mp[].is_dead(Face(i)):
                continue
            var nrm = Vector3.zero()
            for he in mp[].adjacent_halfedges(Face(i)):
                var p_a = pp.unsafe_offset(mp[].vertex(he).index())[]
                var p_b = pp.unsafe_offset(mp[].vertex(mp[].next(he)).index())[]
                nrm += p_a.cross(p_b)
            ap.unsafe_offset(i)[] = 0.5 * nrm.norm()

    parallel_ranges(n_slots, _PARALLEL_ELEMENTS, faces)
    return FaceData[Float64](mesh, _filled=areas^, default=0.0)


def compute_corner_angles_from_positions(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3]
) -> CornerData[Float64]:
    """Computes each corner's angle from the positions (also for
    polygons).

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


comptime _PARALLEL_ELEMENTS = 16_384
"""The per-element loops (faces, halfedges, edges) run in parallel from
this many elements (a few hundred microseconds serially)."""


@inline(.always)
def _halfedge_cotan_from_positions(
    mesh: ManifoldSurfaceMesh,
    positions: Pointer[Vector3, ImmUnsafeUntrackedOrigin],
    h: Halfedge,
    mut triangle: Bool,
) -> Float64:
    """Returns half the cotangent of the angle opposite interior halfedge
    `h`, from the positions (indexed by vertex index); clears `triangle`
    if `h`'s face is not a triangle."""
    # SAFETY: The callers pass a live interior halfedge, so its face's vertices
    # have valid indices, and storage with a value for each vertex index of
    # `mesh`.
    var he = h
    var p_b = positions.unsafe_offset(mesh.vertex(he).index())[]
    he = mesh.next(he)
    var p_c = positions.unsafe_offset(mesh.vertex(he).index())[]
    he = mesh.next(he)
    var p_a = positions.unsafe_offset(mesh.vertex(he).index())[]
    if mesh.next(he) != h:
        triangle = False
    var vec_r = p_b - p_a
    var vec_l = p_c - p_a
    var cot = vec_r.dot(vec_l) / vec_r.cross(vec_l).norm()
    return cot / 2


def _not_triangular() -> GeometryError:
    """Returns the cotan weights' error for a face that is not a
    triangle."""
    return GeometryError(
        .unsupported, "cotan weights: faces must be triangular"
    )


def compute_halfedge_cotan_weights_from_positions(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3]
) raises GeometryError -> HalfedgeData[Float64]:
    """Computes half the cotangent of the angle opposite each interior
    halfedge, from the positions; zero for exterior halfedges.

    Args:
        mesh: The mesh (triangles).
        positions: The position of each vertex.

    Returns:
        The cotan weight of each halfedge.

    Raises:
        GeometryError: If a face is not a triangle, or `positions` does not have
            a value per element of the mesh.
    """
    positions._check_size(mesh, "compute_halfedge_cotan_weights_from_positions")
    var n = mesh.halfedge_index_size()
    var n_slots = mesh.n_halfedges_capacity()
    # SAFETY: `halfedges()` writes every slot of `w` before it is read.
    var w = List[Float64](unsafe_uninit_length=n_slots)
    var not_triangles = List[Bool](
        length=num_chunks(n_slots, _PARALLEL_ELEMENTS), fill=False
    )
    var mp = imm_ptr_to(mesh)
    var pp = imm_ptr(positions.raw())
    var wp = mut_ptr(w)
    var bad = mut_ptr(not_triangles)

    def halfedges(chunk: Int, lo: Int, hi: Int) {mp, pp, wp, bad, n}:
        # SAFETY: Each chunk writes its own slots of `wp` and its own flag in
        # `bad`; the lists, the mesh, and the positions outlive the loop. `pp`
        # has a value for each of the mesh's vertex indices: `_check_size()`
        # compared their number with the mesh's.
        var triangle = True
        for i in range(lo, hi):
            var h = Halfedge(i)
            if i >= n or mp[].is_dead(h) or not mp[].is_interior(h):
                wp.unsafe_offset(i)[] = 0.0
                continue
            wp.unsafe_offset(i)[] = _halfedge_cotan_from_positions(
                mp[], pp, h, triangle
            )
        bad.unsafe_offset(chunk)[] = not triangle

    parallel_ranges(n_slots, _PARALLEL_ELEMENTS, halfedges)
    if any_true(not_triangles):
        raise _not_triangular()
    return HalfedgeData[Float64](mesh, _filled=w^, default=0.0)


def compute_edge_cotan_weights_from_positions(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3]
) raises GeometryError -> EdgeData[Float64]:
    """Computes the sum of each edge's halfedge cotan weights, from the
    positions.

    Args:
        mesh: The mesh (triangles).
        positions: The position of each vertex.

    Returns:
        The cotan weight of each edge.

    Raises:
        GeometryError: If a face is not a triangle, or `positions` does not have
            a value per element of the mesh.
    """
    positions._check_size(mesh, "compute_edge_cotan_weights_from_positions")
    var n = mesh.edge_index_size()
    var n_slots = mesh.n_edges_capacity()
    # SAFETY: `edges()` writes every slot of `w` before it is read.
    var w = List[Float64](unsafe_uninit_length=n_slots)
    var not_triangles = List[Bool](
        length=num_chunks(n_slots, _PARALLEL_ELEMENTS), fill=False
    )
    var mp = imm_ptr_to(mesh)
    var pp = imm_ptr(positions.raw())
    var wp = mut_ptr(w)
    var bad = mut_ptr(not_triangles)

    def edges(chunk: Int, lo: Int, hi: Int) {mp, pp, wp, bad, n}:
        # SAFETY: Each chunk writes its own slots of `wp` and its own flag in
        # `bad`; the lists, the mesh, and the positions outlive the loop. `pp`
        # has a value for each of the mesh's vertex indices: `_check_size()`
        # compared their number with the mesh's.
        var triangle = True
        for i in range(lo, hi):
            var s = 0.0
            if i < n and not mp[].is_dead(Edge(i)):
                for h in mp[].adjacent_interior_halfedges(Edge(i)):
                    s += _halfedge_cotan_from_positions(mp[], pp, h, triangle)
            wp.unsafe_offset(i)[] = s
        bad.unsafe_offset(chunk)[] = not triangle

    parallel_ranges(n_slots, _PARALLEL_ELEMENTS, edges)
    if any_true(not_triangles):
        raise _not_triangular()
    return EdgeData[Float64](mesh, _filled=w^, default=0.0)


# ===----------------------------------------------------------------------=== #
# The polygon operators
# ===----------------------------------------------------------------------=== #


def _face_positions(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3], f: Face
) -> List[Vector3]:
    """Returns the positions of a face's vertices, in order
    (geometry-central's `polygon_position_matrix`, one row per vertex)."""
    var poly = List[Vector3](capacity=mesh.degree(f))
    for v in mesh.adjacent_vertices(f):
        poly.append(positions[v])
    return poly^


def _virtual_vertex_weights(
    poly: List[Vector3],
) raises GeometryError -> List[Float64]:
    """Returns the affine weights of a polygon's virtual vertex.

    The virtual vertex is the point that minimizes the sum of the squared
    areas of the triangle fan it spans with the polygon's edges, as the
    minimum-norm affine combination of the vertices (geometry-central's
    `simple_polygon_virtual_vertex`: an `(n + 1) x n` least-squares
    system, the gradient conditions and the affine one, solved by a
    complete orthogonal decomposition).
    """
    var n = len(poly)
    var a = real_array(n + 1, n)
    var b = real_vector(n + 1)
    # SAFETY: `a` has `(n + 1) n` entries and `b` has `n + 1`, and `i` and `k`
    # are below `n` in the loops that write them.
    for i in range(n):
        var pk = poly[i]
        var bk1_d2 = 0.0
        var bk1_d1 = 0.0
        var bk2_d0 = 0.0
        var bk2_d2 = 0.0
        var bk3_d0 = 0.0
        var bk3_d1 = 0.0
        var cbk = 0.0
        for j in range(n):
            var p_i = poly[j]
            var p_j = poly[(j + 1) % n]
            var d = p_i - p_j

            var bik1 = d.y * pk.z - d.z * pk.y
            var bik2 = d.z * pk.x - d.x * pk.z
            var bik3 = d.x * pk.y - d.y * pk.x

            var ci1 = d.y * p_i.z - d.z * p_i.y
            var ci2 = d.z * p_i.x - d.x * p_i.z
            var ci3 = d.x * p_i.y - d.y * p_i.x

            bk1_d1 += d.y * bik1
            bk1_d2 += d.z * bik1

            bk2_d0 += d.x * bik2
            bk2_d2 += d.z * bik2

            bk3_d0 += d.x * bik3
            bk3_d1 += d.y * bik3

            cbk += ci1 * bik1 + ci2 * bik2 + ci3 * bik3
        for k in range(n):
            var xj = poly[k]
            var jik = 0.5 * (
                xj.z * bk1_d1
                - xj.y * bk1_d2
                + xj.x * bk2_d2
                - xj.z * bk2_d0
                + xj.y * bk3_d0
                - xj.x * bk3_d1
            )
            a.unsafe_set(i * n + k, 4.0 * jik)
        b.unsafe_set(i, 4.0 * (0.5 * cbk))
    for k in range(n):
        a.unsafe_set(n * n + k, 1.0)
    b.unsafe_set(n, 1.0)
    var x = CompleteOrthogonalDecomposition(a).solve(b)
    var weights = List[Float64](capacity=n)
    for i in range(n):
        # SAFETY: The solution of an `(n + 1) x n` system has `n` entries.
        weights.append(x.unsafe_get(i))
    return weights^


def compute_virtual_refinement_area_weights(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3]
) raises GeometryError -> HalfedgeData[Float64]:
    """Computes the affine weights of each face's virtual vertex (Bunge
    et al.'s virtual refinement): the point minimizing the sum of the squared
    areas of the triangles it forms with the face's edges, written as the
    minimum-norm affine combination of the face's vertices.

    Args:
        mesh: The mesh (any polygons).
        positions: The position of each vertex.

    Returns:
        For each interior halfedge, the weight of its tail vertex in its
        face's virtual vertex (0 on boundary halfedges).

    Raises:
        GeometryError: If molina cannot allocate the per-face systems, or
            `positions` does not have a value per element of the mesh.
    """
    positions._check_size(mesh, "compute_virtual_refinement_area_weights")
    var weights = HalfedgeData[Float64](mesh, 0.0)
    for f in mesh.faces():
        var w = _virtual_vertex_weights(_face_positions(mesh, positions, f))
        var i = 0
        for he in mesh.adjacent_halfedges(f):
            weights[he] = w[i]
            i += 1
    return weights^


def compute_virtual_refinement_area_points(
    mesh: ManifoldSurfaceMesh,
    positions: VertexData[Vector3],
    virtual_refinement_area_weights: HalfedgeData[Float64],
) -> FaceData[Vector3]:
    """Computes each face's virtual vertex: its vertices combined with the
    weights of `compute_virtual_refinement_area_weights()`.

    Args:
        mesh: The mesh.
        positions: The position of each vertex.
        virtual_refinement_area_weights: The weight of each halfedge's
            tail vertex in its face.

    Returns:
        The virtual vertex of each face.
    """
    var points = FaceData[Vector3](mesh, Vector3.zero())
    for f in mesh.faces():
        var p = Vector3.zero()
        for he in mesh.adjacent_halfedges(f):
            p += (
                virtual_refinement_area_weights[he] * positions[mesh.vertex(he)]
            )
        points[f] = p
    return points^


def _face_weights(
    mesh: ManifoldSurfaceMesh, weights: HalfedgeData[Float64], f: Face
) -> List[Float64]:
    """Returns a face's virtual vertex weights, in the order of its
    vertices."""
    var w = List[Float64](capacity=mesh.degree(f))
    for he in mesh.adjacent_halfedges(f):
        w.append(weights[he])
    return w^


def _prolongate(
    mut m: List[Float64], w: List[Float64], ln: List[Float64], n: Int
):
    """Eliminates the virtual vertex from a fan's `(n + 1) x (n + 1)`
    matrix, given its `n x n` block `m` and its last row `ln`: adds
    `w_i ln_j + w_j ln_i + w_i w_j ln_n` to `m[i, j]` (the virtual vertex
    is `sum_i w_i p_i`)."""
    for j in range(n):
        for i in range(n):
            m[i * n + j] += w[i] * ln[j] + w[j] * ln[i] + w[i] * w[j] * ln[n]


def _simple_polygon_mass_matrix(
    poly: List[Vector3], w: List[Float64], virtual_vertex: Vector3
) -> List[Float64]:
    """Returns a polygon's Galerkin mass matrix (`n x n`, row-major): the
    triangle fan's around its virtual vertex, with the virtual vertex
    eliminated (geometry-central's `simple_polygon_mass_matrix`)."""
    var n = len(poly)
    var m = List[Float64](length=n * n, fill=0.0)
    var ln = List[Float64](length=n + 1, fill=0.0)
    for i in range(n):
        var i1 = (i + 1) % n
        var l2_2 = (poly[i] - poly[i1]).norm2()
        var l2_0 = (poly[i1] - virtual_vertex).norm2()
        var l2_1 = (poly[i] - virtual_vertex).norm2()
        var l0 = sqrt(l2_0)
        var l1 = sqrt(l2_1)
        var l2 = sqrt(l2_2)
        var arg = (
            (l0 + (l1 + l2))
            * (l2 - (l0 - l1))
            * (l2 + (l0 - l1))
            * (l0 + (l1 - l2))
        )
        var area = 0.25 * sqrt(max(arg, 0.0))
        var sixth = 1.0 / 6.0 * area
        var twelfth = 1.0 / 12.0 * area
        m[i1 * n + i1] += sixth
        m[i * n + i] += sixth
        m[i1 * n + i] += twelfth
        m[i * n + i1] += twelfth
        ln[i1] += twelfth
        ln[i] += twelfth
        ln[n] += sixth
    _prolongate(m, w, ln, n)
    return m^


def _simple_polygon_stiffness_matrix(
    poly: List[Vector3], w: List[Float64], virtual_vertex: Vector3
) -> List[Float64]:
    """Returns a polygon's stiffness matrix (`n x n`, row-major): the
    triangle fan's cotan Laplacian around its virtual vertex, with the
    virtual vertex eliminated.

    Fan triangles of (twice the) area under `1e-7` are skipped
    (geometry-central's `simple_polygon_stiffness_matrix`).
    """
    var n = len(poly)
    var s = List[Float64](length=n * n, fill=0.0)
    var ln = List[Float64](length=n + 1, fill=0.0)
    for i in range(n):
        var i1 = (i + 1) % n
        var l2_2 = (poly[i] - poly[i1]).norm2()
        var l2_0 = (poly[i1] - virtual_vertex).norm2()
        var l2_1 = (poly[i] - virtual_vertex).norm2()
        var l0 = sqrt(l2_0)
        var l1 = sqrt(l2_1)
        var l2 = sqrt(l2_2)
        var arg = (
            (l0 + (l1 + l2))
            * (l2 - (l0 - l1))
            * (l2 + (l0 - l1))
            * (l0 + (l1 - l2))
        )
        var area = 0.5 * sqrt(max(arg, 0.0))
        if area > 1e-7:
            var c0 = 0.25 * (l2_1 + l2_2 - l2_0) / area
            var c1 = 0.25 * (l2_2 + l2_0 - l2_1) / area
            var c2 = 0.25 * (l2_0 + l2_1 - l2_2) / area

            s[i1 * n + i1] += c0
            s[i * n + i] += c1
            s[i1 * n + i] -= c2
            s[i * n + i1] -= c2
            s[i * n + i] += c2
            s[i1 * n + i1] += c2

            ln[i1] -= c0
            ln[i] -= c1
            ln[n] += c0 + c1
    _prolongate(s, w, ln, n)
    return s^


comptime _GALERKIN = 0
"""Assemble the Galerkin mass matrix."""
comptime _LUMPED = 1
"""Assemble the lumped mass matrix."""
comptime _STIFFNESS = 2
"""Assemble the stiffness matrix."""


def _assemble_polygon_matrices[
    kind: Int
](
    mesh: ManifoldSurfaceMesh,
    vertex_indices: VertexData[Int],
    positions: VertexData[Vector3],
    weights: HalfedgeData[Float64],
    points: FaceData[Vector3],
) raises GeometryError -> CSRMatrix:
    """Sums the per-face matrices into a `V x V` one: the mass matrices
    entry by entry or, lumped, each row onto the diagonal; the stiffness
    matrices entry by entry."""
    var nv = mesh.n_vertices()
    var rows = List[Int]()
    var cols = List[Int]()
    var vals = List[Float64]()
    for f in mesh.faces():
        var idx = List[Int](capacity=mesh.degree(f))
        for v in mesh.adjacent_vertices(f):
            idx.append(vertex_indices[v])
        var n = len(idx)
        var poly = _face_positions(mesh, positions, f)
        var w = _face_weights(mesh, weights, f)
        var m: List[Float64]
        comptime if kind == _STIFFNESS:
            m = _simple_polygon_stiffness_matrix(poly, w, points[f])
        else:
            m = _simple_polygon_mass_matrix(poly, w, points[f])
        for j in range(n):
            for i in range(n):
                rows.append(idx[i])
                comptime if kind == _LUMPED:
                    cols.append(idx[i])
                else:
                    cols.append(idx[j])
                vals.append(m[i * n + j])
    return CSRMatrix.from_coo(nv, nv, rows, cols, vals)


def compute_simple_polygon_laplacian(
    mesh: ManifoldSurfaceMesh,
    vertex_indices: VertexData[Int],
    positions: VertexData[Vector3],
    virtual_refinement_area_weights: HalfedgeData[Float64],
    virtual_refinement_area_points: FaceData[Vector3],
) raises GeometryError -> CSRMatrix:
    """Builds the polygon Laplacian of Bunge et al., "Polygon Laplacian
    Made Simple" (2020).

    On each face, it is the cotan Laplacian of the triangle fan
    around its virtual vertex, with the virtual vertex eliminated through
    its weights. It is positive semidefinite, like `cotan_laplacian`,
    which it equals on triangles.

    Args:
        mesh: The mesh (any polygons).
        vertex_indices: The dense index of each vertex.
        positions: The position of each vertex.
        virtual_refinement_area_weights: The virtual vertex weights.
        virtual_refinement_area_points: The virtual vertices.

    Returns:
        The `V x V` Laplacian.

    Raises:
        GeometryError: If molina cannot build the matrix, or a container does
            not have a value per element of the mesh.
    """
    vertex_indices._check_size(mesh, "compute_simple_polygon_laplacian")
    positions._check_size(mesh, "compute_simple_polygon_laplacian")
    virtual_refinement_area_weights._check_size(
        mesh, "compute_simple_polygon_laplacian"
    )
    virtual_refinement_area_points._check_size(
        mesh, "compute_simple_polygon_laplacian"
    )
    return _assemble_polygon_matrices[_STIFFNESS](
        mesh,
        vertex_indices,
        positions,
        virtual_refinement_area_weights,
        virtual_refinement_area_points,
    )


def compute_simple_polygon_vertex_galerkin_mass_matrix(
    mesh: ManifoldSurfaceMesh,
    vertex_indices: VertexData[Int],
    positions: VertexData[Vector3],
    virtual_refinement_area_weights: HalfedgeData[Float64],
    virtual_refinement_area_points: FaceData[Vector3],
) raises GeometryError -> CSRMatrix:
    """Builds the polygon Galerkin mass matrix.

    On each face, it is the triangle fan's piecewise-linear mass matrix
    with the virtual vertex eliminated. It equals
    `vertex_galerkin_mass_matrix` on triangles.

    Args:
        mesh: The mesh (any polygons).
        vertex_indices: The dense index of each vertex.
        positions: The position of each vertex.
        virtual_refinement_area_weights: The virtual vertex weights.
        virtual_refinement_area_points: The virtual vertices.

    Returns:
        The `V x V` mass matrix.

    Raises:
        GeometryError: If molina cannot build the matrix, or a container does
            not have a value per element of the mesh.
    """
    vertex_indices._check_size(
        mesh, "compute_simple_polygon_vertex_galerkin_mass_matrix"
    )
    positions._check_size(
        mesh, "compute_simple_polygon_vertex_galerkin_mass_matrix"
    )
    virtual_refinement_area_weights._check_size(
        mesh, "compute_simple_polygon_vertex_galerkin_mass_matrix"
    )
    virtual_refinement_area_points._check_size(
        mesh, "compute_simple_polygon_vertex_galerkin_mass_matrix"
    )
    return _assemble_polygon_matrices[_GALERKIN](
        mesh,
        vertex_indices,
        positions,
        virtual_refinement_area_weights,
        virtual_refinement_area_points,
    )


def compute_simple_polygon_vertex_lumped_mass_matrix(
    mesh: ManifoldSurfaceMesh,
    vertex_indices: VertexData[Int],
    positions: VertexData[Vector3],
    virtual_refinement_area_weights: HalfedgeData[Float64],
    virtual_refinement_area_points: FaceData[Vector3],
) raises GeometryError -> CSRMatrix:
    """Builds the polygon lumped mass matrix: the diagonal of the
    Galerkin one's row sums.

    It equals `vertex_lumped_mass_matrix` on triangles.

    Args:
        mesh: The mesh (any polygons).
        vertex_indices: The dense index of each vertex.
        positions: The position of each vertex.
        virtual_refinement_area_weights: The virtual vertex weights.
        virtual_refinement_area_points: The virtual vertices.

    Returns:
        The `V x V` diagonal mass matrix.

    Raises:
        GeometryError: If molina cannot build the matrix, or a container does
            not have a value per element of the mesh.
    """
    vertex_indices._check_size(
        mesh, "compute_simple_polygon_vertex_lumped_mass_matrix"
    )
    positions._check_size(
        mesh, "compute_simple_polygon_vertex_lumped_mass_matrix"
    )
    virtual_refinement_area_weights._check_size(
        mesh, "compute_simple_polygon_vertex_lumped_mass_matrix"
    )
    virtual_refinement_area_points._check_size(
        mesh, "compute_simple_polygon_vertex_lumped_mass_matrix"
    )
    return _assemble_polygon_matrices[_LUMPED](
        mesh,
        vertex_indices,
        positions,
        virtual_refinement_area_weights,
        virtual_refinement_area_points,
    )


def compute_simple_polygon_prolongation_matrix(
    mesh: ManifoldSurfaceMesh,
    vertex_indices: VertexData[Int],
    face_indices: FaceData[Int],
    virtual_refinement_area_weights: HalfedgeData[Float64],
) raises GeometryError -> CSRMatrix:
    """Builds the prolongation from the vertices to the vertices and the
    virtual vertices: the identity on the first `V` rows, then row `V + f`
    holds face `f`'s virtual vertex weights.

    Args:
        mesh: The mesh.
        vertex_indices: The dense index of each vertex.
        face_indices: The dense index of each face.
        virtual_refinement_area_weights: The virtual vertex weights.

    Returns:
        The `(V + F) x V` prolongation.

    Raises:
        GeometryError: If molina cannot build the matrix, or a container does
            not have a value per element of the mesh.
    """
    vertex_indices._check_size(
        mesh, "compute_simple_polygon_prolongation_matrix"
    )
    face_indices._check_size(mesh, "compute_simple_polygon_prolongation_matrix")
    virtual_refinement_area_weights._check_size(
        mesh, "compute_simple_polygon_prolongation_matrix"
    )
    var nv = mesh.n_vertices()
    var nf = mesh.n_faces()
    var rows = List[Int](capacity=nv + mesh.n_halfedges())
    var cols = List[Int](capacity=nv + mesh.n_halfedges())
    var vals = List[Float64](capacity=nv + mesh.n_halfedges())
    for i in range(nv):
        rows.append(i)
        cols.append(i)
        vals.append(1.0)
    for f in mesh.faces():
        var j = face_indices[f]
        for he in mesh.adjacent_halfedges(f):
            rows.append(nv + j)
            cols.append(vertex_indices[mesh.vertex(he)])
            vals.append(virtual_refinement_area_weights[he])
    return CSRMatrix.from_coo(nv + nf, nv, rows, cols, vals)


def _divide(v: Vector3, s: Float64) -> Vector3:
    """Returns `v` divided by `s` component by component (as Eigen
    divides; `Vector3`'s `/` multiplies by `1 / s`)."""
    return Vector3(v.x / s, v.y / s, v.z / s)


def _gradient_hat_function(a: Vector3, b: Vector3, c: Vector3) -> Vector3:
    """Returns the gradient, in triangle `abc`, of the linear function
    that is 1 at `a` and 0 at `b` and `c` (geometry-central's
    `gradient_hat_function`)."""
    var site = a - b
    var base = c - b
    var area = 0.5 * site.cross(base).norm()
    var base_norm = base.norm()
    var grad = site - _divide((site.dot(base) / base_norm) * base, base_norm)
    grad = _divide(base_norm * grad, grad.norm())
    return _divide(grad, 2.0 * area)


def compute_simple_polygon_gradient_matrix(
    mesh: ManifoldSurfaceMesh,
    vertex_indices: VertexData[Int],
    face_indices: FaceData[Int],
    positions: VertexData[Vector3],
    virtual_refinement_area_points: FaceData[Vector3],
    simple_polygon_prolongation_matrix: CSRMatrix,
) raises GeometryError -> CSRMatrix:
    """Builds the gradient of a function on the vertices, on each
    triangle of the faces' fans: the fans' piecewise-linear gradient
    after the prolongation.

    Args:
        mesh: The mesh (any polygons).
        vertex_indices: The dense index of each vertex.
        face_indices: The dense index of each face.
        positions: The position of each vertex.
        virtual_refinement_area_points: The virtual vertices.
        simple_polygon_prolongation_matrix: The prolongation.

    Returns:
        The `3T x V` gradient, `T` the number of fan triangles (one per
        interior halfedge, face by face in order, each halfedge's in
        rows `3k, 3k + 1, 3k + 2`).

    Raises:
        GeometryError: If molina cannot build the matrix, or a container does
            not have a value per element of the mesh.
    """
    vertex_indices._check_size(mesh, "compute_simple_polygon_gradient_matrix")
    face_indices._check_size(mesh, "compute_simple_polygon_gradient_matrix")
    positions._check_size(mesh, "compute_simple_polygon_gradient_matrix")
    virtual_refinement_area_points._check_size(
        mesh, "compute_simple_polygon_gradient_matrix"
    )
    var nv = mesh.n_vertices()
    var nf = mesh.n_faces()
    var rows = List[Int]()
    var cols = List[Int]()
    var vals = List[Float64]()
    var k = 0
    for f in mesh.faces():
        var fi = face_indices[f]
        var p = virtual_refinement_area_points[f]
        for he in mesh.adjacent_halfedges(f):
            var tail = mesh.tail_vertex(he)
            var tip = mesh.tip_vertex(he)
            var v0 = vertex_indices[tail]
            var v1 = vertex_indices[tip]
            var p0 = positions[tail]
            var p1 = positions[tip]
            var grad_p = _gradient_hat_function(p, p0, p1)
            var grad_p0 = _gradient_hat_function(p0, p1, p)
            var grad_p1 = _gradient_hat_function(p1, p, p0)
            for j in range(3):
                rows.append(3 * k + j)
                cols.append(nv + fi)
                vals.append(grad_p[j])
                rows.append(3 * k + j)
                cols.append(v0)
                vals.append(grad_p0[j])
                rows.append(3 * k + j)
                cols.append(v1)
                vals.append(grad_p1[j])
            k += 1
    var g = CSRMatrix.from_coo(3 * k, nv + nf, rows, cols, vals)
    return g @ simple_polygon_prolongation_matrix


def compute_simple_polygon_divergence_matrix(
    mesh: ManifoldSurfaceMesh,
    positions: VertexData[Vector3],
    virtual_refinement_area_points: FaceData[Vector3],
    simple_polygon_gradient_matrix: CSRMatrix,
) raises GeometryError -> CSRMatrix:
    """Builds the divergence of a vector field on the fan triangles:
    minus the gradient's transpose, weighted by the triangles' areas
    (`-G^T M`, `M` the gradient mass matrix, each fan triangle's area
    three times).

    Args:
        mesh: The mesh (any polygons).
        positions: The position of each vertex.
        virtual_refinement_area_points: The virtual vertices.
        simple_polygon_gradient_matrix: The gradient.

    Returns:
        The `V x 3T` divergence.

    Raises:
        GeometryError: If the gradient is not this mesh's, molina cannot build
            the matrix, or a container does not have a value per element of the
            mesh.
    """
    positions._check_size(mesh, "compute_simple_polygon_divergence_matrix")
    virtual_refinement_area_points._check_size(
        mesh, "compute_simple_polygon_divergence_matrix"
    )
    var areas = List[Float64](capacity=simple_polygon_gradient_matrix.nrows)
    for f in mesh.faces():
        var ap = virtual_refinement_area_points[f]
        for he in mesh.adjacent_halfedges(f):
            var p0 = positions[mesh.tail_vertex(he)]
            var p1 = positions[mesh.tip_vertex(he)]
            var area = 0.5 * (p0 - ap).cross(p1 - ap).norm()
            for _ in range(3):
                areas.append(area)
    if len(areas) != simple_polygon_gradient_matrix.nrows:
        raise GeometryError(
            .mismatch,
            (
                "compute_simple_polygon_divergence_matrix: the gradient is"
                " not this mesh's"
            ),
        )
    var d = simple_polygon_gradient_matrix.transpose()
    for p in range(len(d.data)):
        d.data[p] = -d.data[p] * areas[d.indices[p]]
    return d^


def _find_entry(a: CSRMatrix, i: Int, j: Int) raises GeometryError -> Int:
    """Returns the position of stored entry `(i, j)` in `a.data`."""
    for p in range(a.indptr[i], a.indptr[i + 1]):
        if a.indices[p] == j:
            return p
    raise GeometryError(.index, "no stored entry")


def _rotation_between(
    ni: Vector3, nj: Vector3, ei: Vector3, ej: Vector3
) -> Vector2:
    """Returns the rotation (a unit complex number) from the tangent plane
    with normal `ni` and x axis `ei` to the one with normal `nj` and x
    axis `ej`: rotate `ei` by the rotation taking `ni` to `nj`, then
    measure its angle to `ej` about `nj`."""
    var axis = ni.cross(nj)
    var r_ei = ei
    if axis.norm() > 1e-8:
        var angle = ni.angle_in_plane(nj, axis)
        r_ei = ei.rotate_around(axis, angle)
    return Vector2.from_angle(r_ei.angle_in_plane(ej, nj))


def _record_rotation(
    mut rot: List[Vector2],
    mut have: List[Bool],
    lap: CSRMatrix,
    vertex_indices: VertexData[Int],
    vertex_normals: VertexData[Vector3],
    vertex_tangent_basis: VertexData[TangentBasis],
    vi: Vertex,
    vj: Vertex,
    only_new: Bool,
) raises GeometryError:
    """Stores the rotation from `vi` to `vj` at `lap`'s entry for the
    pair with the lower index first, and its conjugate at the other
    (geometry-central's `rotations[(min, max)]`, last write wins); with
    `only_new`, only if the pair has none yet."""
    var i = vertex_indices[vi]
    var j = vertex_indices[vj]
    if only_new and have[_find_entry(lap, i, j)]:
        return
    var r = _rotation_between(
        vertex_normals[vi],
        vertex_normals[vj],
        vertex_tangent_basis[vi].basis_x,
        vertex_tangent_basis[vj].basis_x,
    )
    var lo = i
    var hi = j
    if i > j:
        r = r.conj()
        lo = j
        hi = i
    var at = _find_entry(lap, lo, hi)
    rot[at] = r
    have[at] = True
    var back = _find_entry(lap, hi, lo)
    rot[back] = r.conj()
    have[back] = True


def compute_simple_polygon_vertex_connection_laplacian(
    mesh: ManifoldSurfaceMesh,
    vertex_indices: VertexData[Int],
    simple_polygon_laplacian: CSRMatrix,
    vertex_normals: VertexData[Vector3],
    vertex_tangent_basis: VertexData[TangentBasis],
) raises GeometryError -> CSRMatrix:
    """Builds the polygon vertex connection Laplacian: each off-diagonal
    entry of `simple_polygon_laplacian` times the rotation between the two
    vertices' tangent planes (the extrinsic one: the rotation about
    `ni x nj` taking one normal to the other, then the angle between the
    bases' x axes).

    The polygon Laplacian couples every pair of a face's vertices, not
    only the neighbors along an edge, so this needs a rotation for every
    pair. geometry-central computes them along the halfedges only, and
    takes the missing ones as 0 (`std::map::operator[]`), dropping the
    couplings across the diagonals of quads and larger faces; this port
    computes them all (each pair once, from the lower index to the
    higher, the halfedges' first, as geometry-central does). On
    triangles the two agree.

    Args:
        mesh: The mesh (any polygons).
        vertex_indices: The dense index of each vertex.
        simple_polygon_laplacian: The polygon Laplacian.
        vertex_normals: The unit normal of each vertex.
        vertex_tangent_basis: The tangent basis at each vertex.

    Returns:
        The `2V x 2V` real form of the complex `V x V` Laplacian
        (`ComplexTriplets.to_real`).

    Raises:
        GeometryError: If the Laplacian is not this mesh's, or a container does
            not have a value per element of the mesh.
    """
    vertex_indices._check_size(
        mesh, "compute_simple_polygon_vertex_connection_laplacian"
    )
    vertex_normals._check_size(
        mesh, "compute_simple_polygon_vertex_connection_laplacian"
    )
    vertex_tangent_basis._check_size(
        mesh, "compute_simple_polygon_vertex_connection_laplacian"
    )
    ref lap = simple_polygon_laplacian
    # The rotation for each stored entry: entry (i, j) holds r_ij, the
    # rotation from i to j, for i < j; entry (j, i) its conjugate.
    var rot = List[Vector2](length=len(lap.data), fill=Vector2(0.0, 0.0))
    var have = List[Bool](length=len(lap.data), fill=False)
    for f in mesh.faces():
        for he in mesh.adjacent_halfedges(f):
            _record_rotation(
                rot,
                have,
                lap,
                vertex_indices,
                vertex_normals,
                vertex_tangent_basis,
                mesh.tail_vertex(he),
                mesh.tip_vertex(he),
                False,
            )
    for f in mesh.faces():
        if mesh.is_triangle(f):
            continue
        var vs = List[Vertex](capacity=mesh.degree(f))
        for v in mesh.adjacent_vertices(f):
            vs.append(v)
        var n = len(vs)
        for a in range(n):
            for b in range(a + 2, n):
                if a == 0 and b == n - 1:
                    continue
                _record_rotation(
                    rot,
                    have,
                    lap,
                    vertex_indices,
                    vertex_normals,
                    vertex_tangent_basis,
                    vs[a],
                    vs[b],
                    True,
                )

    var t = ComplexTriplets(capacity=len(lap.data))
    for i in range(lap.nrows):
        for p in range(lap.indptr[i], lap.indptr[i + 1]):
            var j = lap.indices[p]
            if i == j:
                t.add(i, j, lap.data[p])
            else:
                t.add(i, j, rot[p] * lap.data[p])
    return t.to_real(lap.nrows, lap.ncols)


def embedded_dependencies(quantity: Int) -> UInt64:
    """Returns what each quantity of an embedded geometry is computed
    from: the embedded quantities, and the intrinsic ones it computes from
    positions.

    Args:
        quantity: The quantity.

    Returns:
        The bit mask of its dependencies.
    """
    if quantity == Quantity.VERTEX_POSITIONS:
        return 0
    if (
        quantity == Quantity.EDGE_LENGTHS
        or quantity == Quantity.FACE_AREAS
        or quantity == Quantity.CORNER_ANGLES
        or quantity == Quantity.HALFEDGE_COTAN_WEIGHTS
        or quantity == Quantity.EDGE_COTAN_WEIGHTS
        or quantity == Quantity.FACE_CENTROIDS
        or quantity == Quantity.FACE_NORMALS
    ):
        return depends(Quantity.VERTEX_POSITIONS)
    if quantity == Quantity.EDGE_DIHEDRAL_ANGLES:
        return depends(Quantity.VERTEX_POSITIONS, Quantity.FACE_NORMALS)
    if quantity == Quantity.VERTEX_NORMALS:
        return depends(Quantity.FACE_NORMALS, Quantity.CORNER_ANGLES)
    if quantity == Quantity.FACE_TANGENT_BASIS:
        return depends(
            Quantity.VERTEX_POSITIONS,
            Quantity.FACE_NORMALS,
            Quantity.HALFEDGE_VECTORS_IN_FACE,
        )
    if quantity == Quantity.VERTEX_TANGENT_BASIS:
        return depends(
            Quantity.VERTEX_POSITIONS,
            Quantity.VERTEX_NORMALS,
            Quantity.HALFEDGE_VECTORS_IN_VERTEX,
        )
    if quantity == Quantity.VERTEX_DUAL_MEAN_CURVATURE_NORMALS:
        return depends(Quantity.EDGE_COTAN_WEIGHTS, Quantity.VERTEX_POSITIONS)
    if quantity == Quantity.VIRTUAL_REFINEMENT_AREA_WEIGHTS:
        return depends(Quantity.VERTEX_POSITIONS)
    if quantity == Quantity.VIRTUAL_REFINEMENT_AREA_POINTS:
        return depends(
            Quantity.VERTEX_POSITIONS, Quantity.VIRTUAL_REFINEMENT_AREA_WEIGHTS
        )
    if (
        quantity == Quantity.SIMPLE_POLYGON_LAPLACIAN
        or quantity == Quantity.SIMPLE_POLYGON_VERTEX_GALERKIN_MASS_MATRIX
        or quantity == Quantity.SIMPLE_POLYGON_VERTEX_LUMPED_MASS_MATRIX
    ):
        return depends(
            Quantity.VERTEX_INDICES,
            Quantity.VERTEX_POSITIONS,
            Quantity.VIRTUAL_REFINEMENT_AREA_WEIGHTS,
            Quantity.VIRTUAL_REFINEMENT_AREA_POINTS,
        )
    if quantity == Quantity.SIMPLE_POLYGON_PROLONGATION_MATRIX:
        return depends(
            Quantity.VERTEX_INDICES,
            Quantity.FACE_INDICES,
            Quantity.VIRTUAL_REFINEMENT_AREA_WEIGHTS,
        )
    if quantity == Quantity.SIMPLE_POLYGON_GRADIENT_MATRIX:
        return depends(
            Quantity.VERTEX_INDICES,
            Quantity.FACE_INDICES,
            Quantity.VERTEX_POSITIONS,
            Quantity.VIRTUAL_REFINEMENT_AREA_POINTS,
            Quantity.SIMPLE_POLYGON_PROLONGATION_MATRIX,
        )
    if quantity == Quantity.SIMPLE_POLYGON_DIVERGENCE_MATRIX:
        return depends(
            Quantity.VERTEX_POSITIONS,
            Quantity.VIRTUAL_REFINEMENT_AREA_POINTS,
            Quantity.SIMPLE_POLYGON_GRADIENT_MATRIX,
        )
    if quantity == Quantity.SIMPLE_POLYGON_VERTEX_CONNECTION_LAPLACIAN:
        return depends(
            Quantity.VERTEX_INDICES,
            Quantity.SIMPLE_POLYGON_LAPLACIAN,
            Quantity.VERTEX_NORMALS,
            Quantity.VERTEX_TANGENT_BASIS,
        )
    return extrinsic_dependencies(quantity)


# ===----------------------------------------------------------------------=== #
# The interface
# ===----------------------------------------------------------------------=== #


trait EmbeddedGeometry(ExtrinsicGeometry):
    """Represents a geometry with vertex positions in space:
    geometry-central's `EmbeddedGeometryInterface`.

    It refines `ExtrinsicGeometry`. A realization provides the positions.
    """

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def vertex_positions[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] VertexData[Vector3]:
        """Returns the position of each vertex (`Quantity.VERTEX_POSITIONS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the positions.
        """
        self._check[Quantity.VERTEX_POSITIONS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().vertex_positions.unsafe_value()
        )

    def face_centroids[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] FaceData[Vector3]:
        """Returns the mean of each face's vertex positions
        (`Quantity.FACE_CENTROIDS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the centroids.
        """
        self._check[Quantity.FACE_CENTROIDS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](self._cache().face_centroids.unsafe_value())

    def face_normals[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] FaceData[Vector3]:
        """Returns the unit normal of each face (`Quantity.FACE_NORMALS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the normals.
        """
        self._check[Quantity.FACE_NORMALS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](self._cache().face_normals.unsafe_value())

    def vertex_normals[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] VertexData[Vector3]:
        """Returns the angle-weighted unit normal of each vertex
        (`Quantity.VERTEX_NORMALS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the normals.
        """
        self._check[Quantity.VERTEX_NORMALS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](self._cache().vertex_normals.unsafe_value())

    def face_tangent_basis[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] FaceData[TangentBasis]:
        """Returns an orthonormal tangent basis for each face
        (`Quantity.FACE_TANGENT_BASIS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the bases.
        """
        self._check[Quantity.FACE_TANGENT_BASIS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().face_tangent_basis.unsafe_value()
        )

    def vertex_tangent_basis[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] VertexData[TangentBasis]:
        """Returns an orthonormal tangent basis at each vertex
        (`Quantity.VERTEX_TANGENT_BASIS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the bases.
        """
        self._check[Quantity.VERTEX_TANGENT_BASIS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().vertex_tangent_basis.unsafe_value()
        )

    def vertex_dual_mean_curvature_normals[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] VertexData[Vector3]:
        """Returns half the cotan Laplacian of the positions at each vertex
        (`Quantity.VERTEX_DUAL_MEAN_CURVATURE_NORMALS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the normals.
        """
        self._check[Quantity.VERTEX_DUAL_MEAN_CURVATURE_NORMALS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().vertex_dual_mean_curvature_normals.unsafe_value()
        )

    def virtual_refinement_area_weights[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] HalfedgeData[Float64]:
        """Returns the weight of each interior halfedge's tail vertex in its
        face's virtual vertex (`Quantity.VIRTUAL_REFINEMENT_AREA_WEIGHTS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the weights.
        """
        self._check[Quantity.VIRTUAL_REFINEMENT_AREA_WEIGHTS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().virtual_refinement_area_weights.unsafe_value()
        )

    def virtual_refinement_area_points[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] FaceData[Vector3]:
        """Returns each face's virtual vertex
        (`Quantity.VIRTUAL_REFINEMENT_AREA_POINTS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the points.
        """
        self._check[Quantity.VIRTUAL_REFINEMENT_AREA_POINTS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().virtual_refinement_area_points.unsafe_value()
        )

    def simple_polygon_laplacian[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the polygon Laplacian, `V x V`
        (`Quantity.SIMPLE_POLYGON_LAPLACIAN`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.SIMPLE_POLYGON_LAPLACIAN]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().simple_polygon_laplacian.unsafe_value()
        )

    def simple_polygon_vertex_galerkin_mass_matrix[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the polygon Galerkin mass matrix, `V x V`
        (`Quantity.SIMPLE_POLYGON_VERTEX_GALERKIN_MASS_MATRIX`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.SIMPLE_POLYGON_VERTEX_GALERKIN_MASS_MATRIX]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().simple_polygon_vertex_galerkin_mass_matrix.unsafe_value()
        )

    def simple_polygon_vertex_lumped_mass_matrix[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the polygon lumped mass matrix, `V x V`
        (`Quantity.SIMPLE_POLYGON_VERTEX_LUMPED_MASS_MATRIX`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.SIMPLE_POLYGON_VERTEX_LUMPED_MASS_MATRIX]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().simple_polygon_vertex_lumped_mass_matrix.unsafe_value()
        )

    def simple_polygon_prolongation_matrix[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the prolongation to the virtual vertices, `(V + F) x V`
        (`Quantity.SIMPLE_POLYGON_PROLONGATION_MATRIX`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.SIMPLE_POLYGON_PROLONGATION_MATRIX]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().simple_polygon_prolongation_matrix.unsafe_value()
        )

    def simple_polygon_gradient_matrix[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the gradient on the fan triangles, `3T x V`
        (`Quantity.SIMPLE_POLYGON_GRADIENT_MATRIX`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.SIMPLE_POLYGON_GRADIENT_MATRIX]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().simple_polygon_gradient_matrix.unsafe_value()
        )

    def simple_polygon_divergence_matrix[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the divergence from the fan triangles, `V x 3T`
        (`Quantity.SIMPLE_POLYGON_DIVERGENCE_MATRIX`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.SIMPLE_POLYGON_DIVERGENCE_MATRIX]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().simple_polygon_divergence_matrix.unsafe_value()
        )

    def simple_polygon_vertex_connection_laplacian[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the polygon vertex connection Laplacian, in real form
        (`2V x 2V`)
        (`Quantity.SIMPLE_POLYGON_VERTEX_CONNECTION_LAPLACIAN`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.SIMPLE_POLYGON_VERTEX_CONNECTION_LAPLACIAN]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().simple_polygon_vertex_connection_laplacian.unsafe_value()
        )

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _compute_embedded[quantity: Int](mut self) raises GeometryError:
        """Computes any quantity, the intrinsic ones from positions where
        geometry-central does.

        Parameters:
            quantity: The quantity.

        Raises:
            GeometryError: If a face is not a triangle (where that is needed),
                or the quantity is the positions (which a realization provides).
        """
        # SAFETY: `_ensure()` stores every quantity `_dependencies()` names
        # before it calls `_compute()`, and each case below reads only those
        # `embedded_dependencies()` names for it, so no `Optional` is empty.
        comptime match quantity:
            case Quantity.VERTEX_POSITIONS:
                raise GeometryError(
                    .state, "vertex positions are given by the realization"
                )
            case Quantity.EDGE_LENGTHS:
                var r = compute_edge_lengths_from_positions(
                    self.mesh(), self._cache().vertex_positions.unsafe_value()
                )
                self._cache().edge_lengths = r^
            case Quantity.FACE_AREAS:
                var r = compute_face_areas_from_positions(
                    self.mesh(), self._cache().vertex_positions.unsafe_value()
                )
                self._cache().face_areas = r^
            case Quantity.CORNER_ANGLES:
                var r = compute_corner_angles_from_positions(
                    self.mesh(), self._cache().vertex_positions.unsafe_value()
                )
                self._cache().corner_angles = r^
            case Quantity.HALFEDGE_COTAN_WEIGHTS:
                var r = compute_halfedge_cotan_weights_from_positions(
                    self.mesh(), self._cache().vertex_positions.unsafe_value()
                )
                self._cache().halfedge_cotan_weights = r^
            case Quantity.EDGE_COTAN_WEIGHTS:
                var r = compute_edge_cotan_weights_from_positions(
                    self.mesh(), self._cache().vertex_positions.unsafe_value()
                )
                self._cache().edge_cotan_weights = r^
            case Quantity.EDGE_DIHEDRAL_ANGLES:
                var r = compute_edge_dihedral_angles(
                    self.mesh(),
                    self._cache().vertex_positions.unsafe_value(),
                    self._cache().face_normals.unsafe_value(),
                )
                self._cache().edge_dihedral_angles = r^
            case Quantity.FACE_CENTROIDS:
                var r = compute_face_centroids(
                    self.mesh(), self._cache().vertex_positions.unsafe_value()
                )
                self._cache().face_centroids = r^
            case Quantity.FACE_NORMALS:
                var r = compute_face_normals(
                    self.mesh(), self._cache().vertex_positions.unsafe_value()
                )
                self._cache().face_normals = r^
            case Quantity.VERTEX_NORMALS:
                var r = compute_vertex_normals(
                    self.mesh(),
                    self._cache().face_normals.unsafe_value(),
                    self._cache().corner_angles.unsafe_value(),
                )
                self._cache().vertex_normals = r^
            case Quantity.FACE_TANGENT_BASIS:
                var r = compute_face_tangent_basis(
                    self.mesh(),
                    self._cache().vertex_positions.unsafe_value(),
                    self._cache().face_normals.unsafe_value(),
                    self._cache().halfedge_vectors_in_face.unsafe_value(),
                )
                self._cache().face_tangent_basis = r^
            case Quantity.VERTEX_TANGENT_BASIS:
                var r = compute_vertex_tangent_basis(
                    self.mesh(),
                    self._cache().vertex_positions.unsafe_value(),
                    self._cache().vertex_normals.unsafe_value(),
                    self._cache().halfedge_vectors_in_vertex.unsafe_value(),
                )
                self._cache().vertex_tangent_basis = r^
            case Quantity.VERTEX_DUAL_MEAN_CURVATURE_NORMALS:
                var r = compute_vertex_dual_mean_curvature_normals(
                    self.mesh(),
                    self._cache().vertex_positions.unsafe_value(),
                    self._cache().edge_cotan_weights.unsafe_value(),
                )
                self._cache().vertex_dual_mean_curvature_normals = r^
            case Quantity.VIRTUAL_REFINEMENT_AREA_WEIGHTS:
                var r = compute_virtual_refinement_area_weights(
                    self.mesh(), self._cache().vertex_positions.unsafe_value()
                )
                self._cache().virtual_refinement_area_weights = r^
            case Quantity.VIRTUAL_REFINEMENT_AREA_POINTS:
                var r = compute_virtual_refinement_area_points(
                    self.mesh(),
                    self._cache().vertex_positions.unsafe_value(),
                    self._cache().virtual_refinement_area_weights.unsafe_value(),
                )
                self._cache().virtual_refinement_area_points = r^
            case Quantity.SIMPLE_POLYGON_LAPLACIAN:
                var r = compute_simple_polygon_laplacian(
                    self.mesh(),
                    self._cache().vertex_indices.unsafe_value(),
                    self._cache().vertex_positions.unsafe_value(),
                    self._cache().virtual_refinement_area_weights.unsafe_value(),
                    self._cache().virtual_refinement_area_points.unsafe_value(),
                )
                self._cache().simple_polygon_laplacian = r^
            case Quantity.SIMPLE_POLYGON_VERTEX_GALERKIN_MASS_MATRIX:
                var r = compute_simple_polygon_vertex_galerkin_mass_matrix(
                    self.mesh(),
                    self._cache().vertex_indices.unsafe_value(),
                    self._cache().vertex_positions.unsafe_value(),
                    self._cache().virtual_refinement_area_weights.unsafe_value(),
                    self._cache().virtual_refinement_area_points.unsafe_value(),
                )
                self._cache().simple_polygon_vertex_galerkin_mass_matrix = r^
            case Quantity.SIMPLE_POLYGON_VERTEX_LUMPED_MASS_MATRIX:
                var r = compute_simple_polygon_vertex_lumped_mass_matrix(
                    self.mesh(),
                    self._cache().vertex_indices.unsafe_value(),
                    self._cache().vertex_positions.unsafe_value(),
                    self._cache().virtual_refinement_area_weights.unsafe_value(),
                    self._cache().virtual_refinement_area_points.unsafe_value(),
                )
                self._cache().simple_polygon_vertex_lumped_mass_matrix = r^
            case Quantity.SIMPLE_POLYGON_PROLONGATION_MATRIX:
                var r = compute_simple_polygon_prolongation_matrix(
                    self.mesh(),
                    self._cache().vertex_indices.unsafe_value(),
                    self._cache().face_indices.unsafe_value(),
                    self._cache().virtual_refinement_area_weights.unsafe_value(),
                )
                self._cache().simple_polygon_prolongation_matrix = r^
            case Quantity.SIMPLE_POLYGON_GRADIENT_MATRIX:
                var r = compute_simple_polygon_gradient_matrix(
                    self.mesh(),
                    self._cache().vertex_indices.unsafe_value(),
                    self._cache().face_indices.unsafe_value(),
                    self._cache().vertex_positions.unsafe_value(),
                    self._cache().virtual_refinement_area_points.unsafe_value(),
                    self._cache().simple_polygon_prolongation_matrix.unsafe_value(),
                )
                self._cache().simple_polygon_gradient_matrix = r^
            case Quantity.SIMPLE_POLYGON_DIVERGENCE_MATRIX:
                var r = compute_simple_polygon_divergence_matrix(
                    self.mesh(),
                    self._cache().vertex_positions.unsafe_value(),
                    self._cache().virtual_refinement_area_points.unsafe_value(),
                    self._cache().simple_polygon_gradient_matrix.unsafe_value(),
                )
                self._cache().simple_polygon_divergence_matrix = r^
            case Quantity.SIMPLE_POLYGON_VERTEX_CONNECTION_LAPLACIAN:
                var r = compute_simple_polygon_vertex_connection_laplacian(
                    self.mesh(),
                    self._cache().vertex_indices.unsafe_value(),
                    self._cache().simple_polygon_laplacian.unsafe_value(),
                    self._cache().vertex_normals.unsafe_value(),
                    self._cache().vertex_tangent_basis.unsafe_value(),
                )
                self._cache().simple_polygon_vertex_connection_laplacian = r^
            case _:
                self._compute_extrinsic[quantity]()
