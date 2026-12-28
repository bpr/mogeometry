# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# intrinsic_geometry_interface.h and src/surface/
# intrinsic_geometry_interface.cpp (commit 019669d, MIT License, Copyright
# (c) 2017-2019 Nicholas Sharp and the geometry-central contributors); see
# NOTICE.
# ===----------------------------------------------------------------------=== #
"""Computes the quantities a surface's metric determines.

These are edge lengths, face areas, vertex dual areas, corner angles,
angle sums and scaled angles, Gaussian curvatures, cotan weights, length
scales, the tangent-space vectors and transport, the cotan Laplacian and
mass matrices, the DEC operators (`d0`, `d1`, the Hodge stars), the
connection Laplacians, and the Crouzeix-Raviart operators (molina
`CSRMatrix`es, rows and columns by the dense `vertex_indices()`,
`edge_indices()`, or `face_indices()`; the connection Laplacians,
complex in geometry-central, in real form, two rows and columns per
element: see `mogeometry.utilities.linear_algebra_utilities`).
`IntrinsicGeometry` is the trait (geometry-central's
`IntrinsicGeometryInterface`); `EdgeLengthGeometry` and
`VertexPositionGeometry` conform to it.

Each quantity is also a function of the quantities it is computed from
(`compute_face_areas(mesh, edge_lengths)`), with geometry-central's
formulas and order of operations. Faces must be triangles; the functions
raise otherwise (geometry-central's `GC_SAFETY_ASSERT`). Face areas,
dual areas, cotan weights, and halfedge vectors in faces run in parallel
(molina's `parallel_ranges`), element by element, with geometry-central's
results bit for bit: edge cotan weights edge by edge, as its loop goes,
and dual areas vertex by vertex, adding the faces around each vertex in
increasing order, as its face by face loop adds them.

*Differences from geometry-central:* see `base_geometry_interface`; and
`compute_halfedge_vectors_in_face()` places each face's third vertex at
the law of cosines' offset, `(l_ab^2 - l_bc^2 + l_ca^2) / (2 l_ab)`, not
geometry-central's `sqrt(l_ca^2 - h^2)`, which loses half its digits
near a right angle at the first vertex (and, with fused multiply-adds,
put the vertices of an axis-aligned grid's right triangles 1e-9 off the
axis).

*Where geometry-central is wrong:* `compute_halfedge_vectors_in_vertex()`
orbits a vertex through the halfedge before each one in its face, so it
works on polygons (with the scaled corner angles of a
`VertexPositionGeometry`). geometry-central's steps two halfedges ahead,
which is the previous one only in a triangle, so on polygons it walks
across faces instead of around the vertex, and its vectors, and the
vertex tangent bases built from them, are wrong. On triangles the two
agree.
"""

from std.math import acos, sqrt
from std.memory import unsafe_memcpy

from molina import CSRMatrix
from molina.parallel import chunk_scratch, num_chunks, parallel_ranges

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import (
    BaseGeometry,
    DECOperators,
    Quantity,
    base_dependencies,
    depends,
    unsafe_widen,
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
from mogeometry.utilities.linear_algebra_utilities import (
    ComplexTriplets,
    _csr_from_row_runs,
)
from mogeometry.utilities.parallel_utilities import (
    any_true,
    imm_ptr,
    imm_ptr_to,
    mut_ptr,
)
from mogeometry.utilities.utilities import PI, clamp
from mogeometry.utilities.vector2 import Vector2


# ===----------------------------------------------------------------------=== #
# The computations
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _max0(x: Float64) -> Float64:
    """Returns `std::max(0., x)`: 0 for NaN."""
    return x if 0.0 < x else 0.0


def _triangles_only(context: StaticString) -> GeometryError:
    """Returns the error for a face that is not a triangle."""
    return GeometryError(.unsupported, t"{context}: faces must be triangular")


comptime _PARALLEL_ELEMENTS = 16_384
"""The per-element loops (faces, edges, vertices) run in parallel from
this many elements (a few hundred microseconds serially)."""


@inline(.always)
def _sort_small(mut values: List[Int]):
    """Sorts a short list in increasing order (insertion sort)."""
    for i in range(1, len(values)):
        var x = values[i]
        var j = i
        while j > 0 and values[j - 1] > x:
            values[j] = values[j - 1]
            j -= 1
        values[j] = x


def compute_face_areas(
    mesh: ManifoldSurfaceMesh, edge_lengths: EdgeData[Float64]
) raises GeometryError -> FaceData[Float64]:
    """Computes each face's area from its edge lengths (Heron's formula).

    Args:
        mesh: The mesh (triangles).
        edge_lengths: The length of each edge.

    Returns:
        The area of each face.

    Raises:
        GeometryError: If a face is not a triangle, or `edge_lengths` does not
            have a value per element of the mesh.
    """
    edge_lengths._check_size(mesh, "compute_face_areas")
    var n = mesh.face_index_size()
    var n_slots = mesh.n_faces_capacity()
    # SAFETY: `faces()` writes every slot of `areas` before it is read.
    var areas = List[Float64](unsafe_uninit_length=n_slots)
    var not_triangles = List[Bool](
        length=num_chunks(n_slots, _PARALLEL_ELEMENTS), fill=False
    )
    var mp = imm_ptr_to(mesh)
    var lp = imm_ptr(edge_lengths.raw())
    var ap = mut_ptr(areas)
    var bad = mut_ptr(not_triangles)

    def faces(chunk: Int, lo: Int, hi: Int) {mp, lp, ap, bad, n}:
        # SAFETY: Each chunk writes its own slots of `ap` and its own flag in
        # `bad`; the lists, the mesh, and the lengths outlive the loop. `lp` has
        # a value for each of the mesh's edge indices: `_check_size()` compared
        # their number with the mesh's.
        for i in range(lo, hi):
            ap.unsafe_offset(i)[] = 0.0
            if i >= n or mp[].is_dead(Face(i)):
                continue
            var h0 = mp[].halfedge(Face(i))
            var h1 = mp[].next(h0)
            var h2 = mp[].next(h1)
            if mp[].next(h2) != h0:
                bad.unsafe_offset(chunk)[] = True
                continue
            var a = lp.unsafe_offset(mp[].edge(h0).index())[]
            var b = lp.unsafe_offset(mp[].edge(h1).index())[]
            var c = lp.unsafe_offset(mp[].edge(h2).index())[]
            var s = (a + b + c) / 2.0
            var arg = s * (s - a) * (s - b) * (s - c)
            ap.unsafe_offset(i)[] = sqrt(_max0(arg))

    parallel_ranges(n_slots, _PARALLEL_ELEMENTS, faces)
    if any_true(not_triangles):
        raise _triangles_only("compute_face_areas")
    return FaceData[Float64](mesh, _filled=areas^, default=0.0)


def compute_vertex_dual_areas(
    mesh: ManifoldSurfaceMesh, face_areas: FaceData[Float64]
) raises GeometryError -> VertexData[Float64]:
    """Computes each vertex's barycentric dual area: a third of the area
    of each face around it.

    Args:
        mesh: The mesh.
        face_areas: The area of each face.

    Returns:
        The dual area of each vertex.

    Raises:
        GeometryError: If `face_areas` does not have a value per element of the
            mesh.
    """
    face_areas._check_size(mesh, "compute_vertex_dual_areas")
    # Vertex by vertex, adding the faces around each in increasing order:
    # the sums of geometry-central's face by face loop, bit for bit.
    var n = mesh.vertex_index_size()
    var n_slots = mesh.n_vertices_capacity()
    # SAFETY: `vertices()` writes every slot of `dual` before it is read.
    var dual = List[Float64](unsafe_uninit_length=n_slots)
    var mp = imm_ptr_to(mesh)
    var ap = imm_ptr(face_areas.raw())
    var dp = mut_ptr(dual)

    def vertices(chunk: Int, lo: Int, hi: Int) {mp, ap, dp, n}:
        var faces = chunk_scratch(0, 0)
        # SAFETY: Each chunk writes its own slots of `dp`; the list, the mesh,
        # and the areas outlive the loop. `faces` holds faces of `mesh`, for
        # which `ap` has values: `_check_size()` compared their number with the
        # mesh's.
        for i in range(lo, hi):
            dp.unsafe_offset(i)[] = 0.0
            if i >= n or mp[].is_dead(Vertex(i)):
                continue
            faces.clear()
            for h in mp[].outgoing_halfedges(Vertex(i)):
                if mp[].is_interior(h):
                    faces.append(mp[].face(h).index())
            _sort_small(faces)
            var a = 0.0
            for f in faces:
                a += ap.unsafe_offset(f)[] / 3.0
            dp.unsafe_offset(i)[] = a

    parallel_ranges(n_slots, _PARALLEL_ELEMENTS, vertices)
    return VertexData[Float64](mesh, _filled=dual^, default=0.0)


def compute_corner_angles(
    mesh: ManifoldSurfaceMesh, edge_lengths: EdgeData[Float64]
) raises GeometryError -> CornerData[Float64]:
    """Computes each corner's angle from the edge lengths (the law of
    cosines).

    Args:
        mesh: The mesh (triangles).
        edge_lengths: The length of each edge.

    Returns:
        The angle at each corner, in radians.

    Raises:
        GeometryError: If a face is not a triangle, or `edge_lengths` does not
            have a value per element of the mesh.
    """
    edge_lengths._check_size(mesh, "compute_corner_angles")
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
    """Computes the sum of the corner angles at each vertex.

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
    """Computes the corner angles scaled so that they sum to 2 pi around
    each interior vertex, and to pi around each boundary vertex.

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
    """Computes each vertex's angle defect, 2 pi minus its angle sum (an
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
) raises GeometryError -> FaceData[Float64]:
    """Computes each face's sum of scaled angles minus pi (the Gaussian
    curvature of the face in the flattened metric).

    Args:
        mesh: The mesh (triangles).
        corner_scaled_angles: The scaled angle at each corner.

    Returns:
        The Gaussian curvature of each face.

    Raises:
        GeometryError: If a face is not a triangle, or `corner_scaled_angles`
            does not have a value per element of the mesh.
    """
    corner_scaled_angles._check_size(mesh, "compute_face_gaussian_curvatures")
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


@inline(.never)
def _half_cotan(
    l_ij: Float64, l_jk: Float64, l_ki: Float64, area: Float64
) -> Float64:
    """Returns half the cotangent of the angle opposite side `ij` of a
    triangle with side lengths `l_ij`, `l_jk`, `l_ki` and area `area`.

    Not inlined: inlined three times over a face, the squares are shared
    and LLVM contracts the sums into other fused multiply-adds, which
    changes the last bits."""
    var cot = (-l_ij * l_ij + l_jk * l_jk + l_ki * l_ki) / (4.0 * area)
    return cot / 2


@inline(.always)
def _halfedge_cotan(
    mesh: ManifoldSurfaceMesh,
    edge_lengths: Pointer[Float64, ImmUnsafeUntrackedOrigin],
    face_areas: Pointer[Float64, ImmUnsafeUntrackedOrigin],
    h: Halfedge,
    mut triangle: Bool,
) -> Float64:
    """Returns half the cotangent of the angle opposite interior halfedge
    `h` (lengths by edge index, areas by face index); clears `triangle` if
    `h`'s face is not a triangle."""
    var h1 = mesh.next(h)
    var h2 = mesh.next(h1)
    if mesh.next(h2) != h:
        triangle = False
    # SAFETY: The callers pass a live interior halfedge, so its edges and face
    # have valid indices, and storage with a value for each edge and face index
    # of `mesh`.
    return _half_cotan(
        edge_lengths.unsafe_offset(mesh.edge(h).index())[],
        edge_lengths.unsafe_offset(mesh.edge(h1).index())[],
        edge_lengths.unsafe_offset(mesh.edge(h2).index())[],
        face_areas.unsafe_offset(mesh.face(h).index())[],
    )


def compute_halfedge_cotan_weights(
    mesh: ManifoldSurfaceMesh,
    edge_lengths: EdgeData[Float64],
    face_areas: FaceData[Float64],
) raises GeometryError -> HalfedgeData[Float64]:
    """Computes half the cotangent of the angle opposite each interior
    halfedge; zero for exterior halfedges.

    Args:
        mesh: The mesh (triangles).
        edge_lengths: The length of each edge.
        face_areas: The area of each face.

    Returns:
        The cotan weight of each halfedge.

    Raises:
        GeometryError: If a face is not a triangle, or a container does not have
            a value per element of the mesh.
    """
    edge_lengths._check_size(mesh, "compute_halfedge_cotan_weights")
    face_areas._check_size(mesh, "compute_halfedge_cotan_weights")
    # Halfedge by halfedge, each from its face's lengths (the helper is
    # one compiled function, so a face's three agree with the face by face
    # loop's bit for bit).
    var n = mesh.halfedge_index_size()
    var n_slots = mesh.n_halfedges_capacity()
    # SAFETY: `halfedges()` writes every slot of `w` before it is read.
    var w = List[Float64](unsafe_uninit_length=n_slots)
    var not_triangles = List[Bool](
        length=num_chunks(n_slots, _PARALLEL_ELEMENTS), fill=False
    )
    var mp = imm_ptr_to(mesh)
    var lp = imm_ptr(edge_lengths.raw())
    var ap = imm_ptr(face_areas.raw())
    var wp = mut_ptr(w)
    var bad = mut_ptr(not_triangles)

    def halfedges(chunk: Int, lo: Int, hi: Int) {mp, lp, ap, wp, bad, n}:
        # SAFETY: Each chunk writes its own slots of `wp` and its own flag in
        # `bad`; the lists, the mesh, and the arguments outlive the loop. `lp`
        # and `ap` have a value for each edge and face index: `_check_size()`
        # compared their sizes with the mesh's.
        for i in range(lo, hi):
            var h = Halfedge(i)
            if i >= n or mp[].is_dead(h) or not mp[].is_interior(h):
                wp.unsafe_offset(i)[] = 0.0
                continue
            var ok = True
            wp.unsafe_offset(i)[] = _halfedge_cotan(mp[], lp, ap, h, ok)
            if not ok:
                bad.unsafe_offset(chunk)[] = True

    parallel_ranges(n_slots, _PARALLEL_ELEMENTS, halfedges)
    if any_true(not_triangles):
        raise _triangles_only("cotan weights")
    return HalfedgeData[Float64](mesh, _filled=w^, default=0.0)


def compute_edge_cotan_weights(
    mesh: ManifoldSurfaceMesh,
    edge_lengths: EdgeData[Float64],
    face_areas: FaceData[Float64],
) raises GeometryError -> EdgeData[Float64]:
    """Computes the sum of the halfedge cotan weights of each edge (the
    cotan Laplacian's off-diagonal weights).

    Args:
        mesh: The mesh (triangles).
        edge_lengths: The length of each edge.
        face_areas: The area of each face.

    Returns:
        The cotan weight of each edge.

    Raises:
        GeometryError: If a face is not a triangle, or a container does not have
            a value per element of the mesh.
    """
    edge_lengths._check_size(mesh, "compute_edge_cotan_weights")
    face_areas._check_size(mesh, "compute_edge_cotan_weights")
    # Edge by edge, as geometry-central's loop: each edge's sum from 0 of
    # its interior halfedges' weights, each as
    # compute_halfedge_cotan_weights() computes it.
    var n = mesh.edge_index_size()
    var n_slots = mesh.n_edges_capacity()
    # SAFETY: `edges()` writes every slot of `w` before it is read.
    var w = List[Float64](unsafe_uninit_length=n_slots)
    var not_triangles = List[Bool](
        length=num_chunks(n_slots, _PARALLEL_ELEMENTS), fill=False
    )
    var mp = imm_ptr_to(mesh)
    var lp = imm_ptr(edge_lengths.raw())
    var ap = imm_ptr(face_areas.raw())
    var wp = mut_ptr(w)
    var bad = mut_ptr(not_triangles)

    def edges(chunk: Int, lo: Int, hi: Int) {mp, lp, ap, wp, bad, n}:
        # SAFETY: Each chunk writes its own slots of `wp` and its own flag in
        # `bad`; the lists, the mesh, and the arguments outlive the loop. `lp`
        # and `ap` have a value for each edge and face index: `_check_size()`
        # compared their sizes with the mesh's.
        var ok = True
        for i in range(lo, hi):
            var sum = 0.0
            if i < n and not mp[].is_dead(Edge(i)):
                var h = mp[].halfedge(Edge(i))
                for _ in range(2):
                    if mp[].is_interior(h):
                        sum = sum + _halfedge_cotan(mp[], lp, ap, h, ok)
                    h = mp[].twin(h)
            wp.unsafe_offset(i)[] = sum
        bad.unsafe_offset(chunk)[] = not ok

    parallel_ranges(n_slots, _PARALLEL_ELEMENTS, edges)
    if any_true(not_triangles):
        raise _triangles_only("cotan weights")
    return EdgeData[Float64](mesh, _filled=w^, default=0.0)


def compute_shape_length_scale(
    mesh: ManifoldSurfaceMesh, face_areas: FaceData[Float64]
) -> Float64:
    """Computes the square root of the total area, a length scale of the
    shape.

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
    """Computes the mean edge length, a length scale of the mesh.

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
) raises GeometryError -> HalfedgeData[Vector2]:
    """Computes each interior halfedge as a vector in its face's tangent
    plane, where the face's first halfedge points along the x axis;
    undefined (NaN) for exterior halfedges.

    Args:
        mesh: The mesh (triangles).
        edge_lengths: The length of each edge.
        face_areas: The area of each face.

    Returns:
        The vector of each halfedge.

    Raises:
        GeometryError: If a face is not a triangle, or a container does not have
            a value per element of the mesh.
    """
    edge_lengths._check_size(mesh, "compute_halfedge_vectors_in_face")
    face_areas._check_size(mesh, "compute_halfedge_vectors_in_face")
    # First every halfedge's default (undefined if exterior), then each
    # face's three.
    var n_he = mesh.halfedge_index_size()
    var n_he_slots = mesh.n_halfedges_capacity()
    var n = mesh.face_index_size()
    # SAFETY: `defaults()` writes every slot of `vecs` before `faces()` runs or
    # anything reads it.
    var vecs = List[Vector2](unsafe_uninit_length=n_he_slots)
    var not_triangles = List[Bool](
        length=num_chunks(n, _PARALLEL_ELEMENTS), fill=False
    )
    var mp = imm_ptr_to(mesh)
    var lp = imm_ptr(edge_lengths.raw())
    var ap = imm_ptr(face_areas.raw())
    var vp = mut_ptr(vecs)
    var bad = mut_ptr(not_triangles)

    def defaults(chunk: Int, lo: Int, hi: Int) {mp, vp, n_he}:
        # SAFETY: `vp` has a slot for each `i`, each chunk writes its own, and
        # the list and the mesh outlive the loop.
        for i in range(lo, hi):
            var h = Halfedge(i)
            if i < n_he and not mp[].is_dead(h) and not mp[].is_interior(h):
                vp.unsafe_offset(i)[] = Vector2.undefined()
            else:
                vp.unsafe_offset(i)[] = Vector2.zero()

    def faces(chunk: Int, lo: Int, hi: Int) {mp, lp, ap, vp, bad}:
        # SAFETY: A halfedge is in one face, so no two chunks write one slot of
        # `vp`, and each has its own flag in `bad`; the lists, the mesh, and the
        # arguments outlive the loop. `lp` and `ap` have a value for each edge
        # and face index: `_check_size()` compared their sizes with the mesh's.
        for i in range(lo, hi):
            var f = Face(i)
            if mp[].is_dead(f):
                continue
            var he_ab = mp[].halfedge(f)
            var he_bc = mp[].next(he_ab)
            var he_ca = mp[].next(he_bc)
            if mp[].next(he_ca) != he_ab:
                bad.unsafe_offset(chunk)[] = True
                continue
            var l_ab = lp.unsafe_offset(mp[].edge(he_ab).index())[]
            var l_bc = lp.unsafe_offset(mp[].edge(he_bc).index())[]
            var l_ca = lp.unsafe_offset(mp[].edge(he_ca).index())[]
            var p_b = Vector2(l_ab, 0.0)
            # The altitude from C, and the offset of its foot from A.
            var h = 2.0 * ap.unsafe_offset(i)[] / l_ab
            # the offset of the foot by the law of cosines, signed, as
            # geometry-central's layout_triangle_vertex: its
            # sqrt(l_ca^2 - h^2) loses half the digits near a right angle
            # at A (a vertex 1e-9 off the axis in a grid of right
            # triangles)
            var w = (l_ab * l_ab - l_bc * l_bc + l_ca * l_ca) / (2.0 * l_ab)
            var p_c = Vector2(w, h)
            vp.unsafe_offset(he_ab.index())[] = p_b
            vp.unsafe_offset(he_bc.index())[] = p_c - p_b
            vp.unsafe_offset(he_ca.index())[] = -p_c

    parallel_ranges(n_he_slots, _PARALLEL_ELEMENTS, defaults)
    parallel_ranges(n, _PARALLEL_ELEMENTS, faces)
    if any_true(not_triangles):
        raise _triangles_only("compute_halfedge_vectors_in_face")
    return HalfedgeData[Vector2](mesh, _filled=vecs^, default=Vector2.zero())


def compute_transport_vectors_across_halfedge(
    mesh: ManifoldSurfaceMesh, halfedge_vectors_in_face: HalfedgeData[Vector2]
) -> HalfedgeData[Vector2]:
    """Computes the rotation (a unit complex number) taking a tangent
    vector of each halfedge's face to the face across it; undefined (NaN)
    on boundary edges.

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
    """Computes each halfedge as a vector in its tail vertex's tangent
    plane, where the vertex's first halfedge points along the x axis and
    angles are the scaled corner angles.

    Args:
        mesh: The mesh.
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
            var prev = mesh.next(mesh.next(cur))
            if mesh.next(prev) != cur:
                prev = mesh.prev_orbit_face(cur)
            cur = mesh.twin(prev)
            if cur == first:
                break
    return vecs^


def compute_transport_vectors_along_halfedge(
    mesh: ManifoldSurfaceMesh,
    halfedge_vectors_in_vertex: HalfedgeData[Vector2],
) -> HalfedgeData[Vector2]:
    """Computes the rotation (a unit complex number) taking a tangent
    vector at each halfedge's tail vertex to its tip vertex.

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


def compute_cotan_laplacian(
    mesh: ManifoldSurfaceMesh,
    vertex_indices: VertexData[Int],
    edge_cotan_weights: EdgeData[Float64],
) raises GeometryError -> CSRMatrix:
    """Builds the cotan Laplacian.

    It is the `n_vertices x n_vertices` matrix with `-w` at `(i, j)` and
    `w` added to `(i, i)` and `(j, j)` for each edge `ij` of cotan weight
    `w`: positive semidefinite (where the weights are positive), the sign
    of geometry-central's (and of `d0^T star1 d0`).

    Args:
        mesh: The mesh.
        vertex_indices: A dense index for each vertex.
        edge_cotan_weights: The cotan weight of each edge.

    Returns:
        The Laplacian.

    Raises:
        GeometryError: If a vertex index is out of range, or a container does
            not have a value per element of the mesh.
    """
    vertex_indices._check_size(mesh, "compute_cotan_laplacian")
    edge_cotan_weights._check_size(mesh, "compute_cotan_laplacian")
    var n = mesh.n_vertices()
    var ends = List[Int](capacity=2 * mesh.n_edges())
    var weights = List[Float64](capacity=mesh.n_edges())
    for e in mesh.edges():
        var he = mesh.halfedge(e)
        ends.append(vertex_indices[mesh.vertex(he)])
        ends.append(vertex_indices[mesh.vertex(mesh.twin(he))])
        weights.append(edge_cotan_weights[e])
    return _laplacian_from_edges(n, ends, weights)


def _laplacian_from_edges(
    n: Int, ends: List[Int], weights: List[Float64]
) raises GeometryError -> CSRMatrix:
    """Builds the `n x n` Laplacian of edges with ends `ends[2k]`,
    `ends[2k + 1]` and weights `weights[k]`: for each, `w` added to both
    ends' diagonal entries and `-w` to the two entries between them.

    It is, bit for bit, `CSRMatrix.from_coo` of each edge's four triplets
    in edge order (`(a, a, w)`, `(b, b, w)`, `(a, b, -w)`, `(b, a, -w)`),
    without sorting them: each row holds its diagonal (summed here in
    edge order, from -0, which adds exactly), then its off-diagonal
    triplets in edge order. An edge with `a == b` adds `w + w - w - w`
    to the diagonal.

    Raises:
        GeometryError: If an end is outside `[0, n)`.
    """
    var m = len(weights)
    var diagonal = List[Float64](length=n, fill=-0.0)
    var has_diagonal = List[Bool](length=n, fill=False)
    var row_start = List[Int](length=n + 1, fill=0)
    # raw pointers: indexing the lists here took four times as long
    var ep = ends.unsafe_ptr()
    var wp = weights.unsafe_ptr()
    var dp = diagonal.unsafe_ptr()
    var hp = has_diagonal.unsafe_ptr()
    var rp = row_start.unsafe_ptr()
    # SAFETY: The lists outlive their pointers and are not resized. `ends` has
    # two entries per weight (the callers append them together), and both ends
    # are checked to be in `[0, n)` before they index the per-vertex lists, of
    # `n` entries, and `row_start`, of `n + 1`.
    for k in range(m):
        var a = ep.unsafe_offset(2 * k)[]
        var b = ep.unsafe_offset(2 * k + 1)[]
        if a < 0 or a >= n or b < 0 or b >= n:
            raise GeometryError(.index, "Laplacian: vertex index out of range")
        var w = wp.unsafe_offset(k)[]
        hp.unsafe_offset(a)[] = True
        hp.unsafe_offset(b)[] = True
        if a == b:
            # a loop: all four triplets fall on the diagonal
            dp.unsafe_offset(a)[] = dp.unsafe_offset(a)[] + w + w - w - w
        else:
            dp.unsafe_offset(a)[] += w
            dp.unsafe_offset(b)[] += w
            rp.unsafe_offset(a + 1)[] += 1
            rp.unsafe_offset(b + 1)[] += 1
    for i in range(n):
        rp.unsafe_offset(i + 1)[] += rp.unsafe_offset(i)[] + Int(
            hp.unsafe_offset(i)[]
        )
    var fill = List[Int](length=n, fill=0)
    var cols = List[Int](length=row_start[n], fill=0)
    var vals = List[Float64](length=row_start[n], fill=0.0)
    var fp = fill.unsafe_ptr()
    var cp = cols.unsafe_ptr()
    var vp = vals.unsafe_ptr()
    # SAFETY: The loop above checked every end and counted each row's entries:
    # its diagonal, if it has one, and one for each time it is an end of an
    # edge that is no loop. Row `i` gets exactly those, from `row_start[i]` on,
    # so `at` stays below `row_start[i + 1]`.
    for i in range(n):
        var at = rp.unsafe_offset(i)[]
        if hp.unsafe_offset(i)[]:
            cp.unsafe_offset(at)[] = i
            vp.unsafe_offset(at)[] = dp.unsafe_offset(i)[]
            at += 1
        fp.unsafe_offset(i)[] = at
    for k in range(m):
        var a = ep.unsafe_offset(2 * k)[]
        var b = ep.unsafe_offset(2 * k + 1)[]
        if a == b:
            continue
        var w = -wp.unsafe_offset(k)[]
        var at = fp.unsafe_offset(a)[]
        cp.unsafe_offset(at)[] = b
        vp.unsafe_offset(at)[] = w
        fp.unsafe_offset(a)[] = at + 1
        at = fp.unsafe_offset(b)[]
        cp.unsafe_offset(at)[] = a
        vp.unsafe_offset(at)[] = w
        fp.unsafe_offset(b)[] = at + 1
    return _csr_from_row_runs(n, n, row_start, cols, vals)


def compute_vertex_lumped_mass_matrix(
    mesh: ManifoldSurfaceMesh, vertex_dual_areas: VertexData[Float64]
) raises GeometryError -> CSRMatrix:
    """Builds the diagonal matrix of the vertex dual areas, in the order
    of `vertex_indices()`.

    Args:
        mesh: The mesh.
        vertex_dual_areas: The dual area of each vertex.

    Returns:
        The lumped mass matrix.

    Raises:
        GeometryError: If `vertex_dual_areas` does not have a value per element
            of the mesh.
    """
    vertex_dual_areas._check_size(mesh, "compute_vertex_lumped_mass_matrix")
    # The diagonal written straight into the matrix's storage: on a
    # compressed mesh the dense indices are the indices, so it is the
    # dual areas' first `n_vertices()` values.
    var n = mesh.n_vertices()
    # SAFETY: Either branch writes all `n` values: the loop visits the `n` live
    # vertices once each, and the copy, between two buffers, takes the first `n`
    # dual areas. They exist: `_check_size()` found a value per vertex slot.
    var d = List[Float64](unsafe_uninit_length=n)
    var dp = d.unsafe_ptr()
    if mesh.is_compressed():
        unsafe_memcpy(
            dest=dp, src=vertex_dual_areas.raw().unsafe_ptr(), count=n
        )
    else:
        var k = 0
        for v in mesh.vertices():
            dp.unsafe_offset(k)[] = vertex_dual_areas[v]
            k += 1
    return CSRMatrix(diagonal=d^)


def compute_vertex_galerkin_mass_matrix(
    mesh: ManifoldSurfaceMesh,
    vertex_indices: VertexData[Int],
    face_areas: FaceData[Float64],
) raises GeometryError -> CSRMatrix:
    """Builds the mass matrix of piecewise linear functions on vertices.

    Each triangle of area `A` adds `A / 6` to its vertices' diagonal
    entries and `A / 12` to the entries between them.

    Args:
        mesh: The mesh (triangles).
        vertex_indices: A dense index for each vertex.
        face_areas: The area of each face.

    Returns:
        The Galerkin mass matrix.

    Raises:
        GeometryError: If a face is not a triangle, or a container does not have
            a value per element of the mesh.
    """
    vertex_indices._check_size(mesh, "compute_vertex_galerkin_mass_matrix")
    face_areas._check_size(mesh, "compute_vertex_galerkin_mass_matrix")
    var n = mesh.n_vertices()
    var m = 9 * mesh.n_faces()
    var rows = List[Int](capacity=m)
    var cols = List[Int](capacity=m)
    var vals = List[Float64](capacity=m)
    for f in mesh.faces():
        var area = face_areas[f]
        var he = mesh.halfedge(f)
        var a = vertex_indices[mesh.vertex(he)]
        he = mesh.next(he)
        var b = vertex_indices[mesh.vertex(he)]
        he = mesh.next(he)
        var c = vertex_indices[mesh.vertex(he)]
        if mesh.next(he) != mesh.halfedge(f):
            raise _triangles_only("compute_vertex_galerkin_mass_matrix")
        var idx = [a, b, c]
        for root in range(3):
            var i = idx[root]
            var j = idx[(root + 1) % 3]
            var k = idx[(root + 2) % 3]
            rows.append(i)
            cols.append(i)
            vals.append(area / 6.0)
            rows.append(i)
            cols.append(j)
            vals.append(area / 12.0)
            rows.append(i)
            cols.append(k)
            vals.append(area / 12.0)
    return CSRMatrix.from_coo(n, n, rows, cols, vals)


def compute_face_galerkin_mass_matrix(
    mesh: ManifoldSurfaceMesh,
    face_indices: FaceData[Int],
    face_areas: FaceData[Float64],
) raises GeometryError -> CSRMatrix:
    """Builds the mass matrix of piecewise constant functions on faces:
    the diagonal matrix of the face areas.

    Args:
        mesh: The mesh.
        face_indices: A dense index for each face.
        face_areas: The area of each face.

    Returns:
        The Galerkin mass matrix on faces.

    Raises:
        GeometryError: If molina's `CSRMatrix.from_coo()` does (an index out of
            range), or a container does not have a value per element of the
            mesh.
    """
    face_indices._check_size(mesh, "compute_face_galerkin_mass_matrix")
    face_areas._check_size(mesh, "compute_face_galerkin_mass_matrix")
    var n = mesh.n_faces()
    var rows = List[Int](capacity=n)
    var vals = List[Float64](capacity=n)
    for f in mesh.faces():
        rows.append(face_indices[f])
        vals.append(face_areas[f])
    return CSRMatrix.from_coo(n, n, rows, rows, vals)


def _inverses(values: List[Float64]) -> List[Float64]:
    """Returns one over each of `values`."""
    var out = List[Float64](capacity=len(values))
    for x in values:
        out.append(1.0 / x)
    return out^


def compute_dec_operators(
    mesh: ManifoldSurfaceMesh,
    vertex_indices: VertexData[Int],
    edge_indices: EdgeData[Int],
    face_indices: FaceData[Int],
    vertex_dual_areas: VertexData[Float64],
    edge_cotan_weights: EdgeData[Float64],
    face_areas: FaceData[Float64],
) raises GeometryError -> DECOperators:
    """Builds the DEC operators (see `DECOperators`): `d0`, `d1`, and the
    diagonal Hodge stars from the dual areas, cotan weights, and face
    areas, with their inverses.

    Args:
        mesh: The mesh.
        vertex_indices: A dense index for each vertex.
        edge_indices: A dense index for each edge.
        face_indices: A dense index for each face.
        vertex_dual_areas: The dual area of each vertex.
        edge_cotan_weights: The cotan weight of each edge.
        face_areas: The area of each face.

    Returns:
        The operators.

    Raises:
        GeometryError: If molina's `CSRMatrix.from_coo()` does (an index out of
            range), or a container does not have a value per element of the
            mesh.
    """
    vertex_indices._check_size(mesh, "compute_dec_operators")
    edge_indices._check_size(mesh, "compute_dec_operators")
    face_indices._check_size(mesh, "compute_dec_operators")
    vertex_dual_areas._check_size(mesh, "compute_dec_operators")
    edge_cotan_weights._check_size(mesh, "compute_dec_operators")
    face_areas._check_size(mesh, "compute_dec_operators")
    var n_v = mesh.n_vertices()
    var n_e = mesh.n_edges()
    var n_f = mesh.n_faces()
    # The stars, by dense index; an inverse is one over the star's entry,
    # as Eigen inverts a diagonal.
    var h0 = List[Float64](length=n_v, fill=0.0)
    for v in mesh.vertices():
        h0[vertex_indices[v]] = vertex_dual_areas[v] / 1.0
    var h1 = List[Float64](length=n_e, fill=0.0)
    for e in mesh.edges():
        h1[edge_indices[e]] = edge_cotan_weights[e]
    var h2 = List[Float64](length=n_f, fill=0.0)
    for f in mesh.faces():
        h2[face_indices[f]] = 1.0 / face_areas[f]
    # d0: each edge's head minus its tail
    var rows = List[Int](capacity=2 * n_e)
    var cols = List[Int](capacity=2 * n_e)
    var vals = List[Float64](capacity=2 * n_e)
    for e in mesh.edges():
        var i = edge_indices[e]
        var he = mesh.halfedge(e)
        rows.append(i)
        cols.append(vertex_indices[mesh.vertex(mesh.next(he))])
        vals.append(1.0)
        rows.append(i)
        cols.append(vertex_indices[mesh.vertex(he)])
        vals.append(-1.0)
    var d0 = CSRMatrix.from_coo(n_e, n_v, rows, cols, vals)
    # d1: each face's edges, signed by orientation
    rows = List[Int](capacity=3 * n_f)
    cols = List[Int](capacity=3 * n_f)
    vals = List[Float64](capacity=3 * n_f)
    for f in mesh.faces():
        var i = face_indices[f]
        for he in mesh.adjacent_halfedges(f):
            var e = mesh.edge(he)
            rows.append(i)
            cols.append(edge_indices[e])
            vals.append(1.0 if he == mesh.halfedge(e) else -1.0)
    var d1 = CSRMatrix.from_coo(n_f, n_e, rows, cols, vals)
    var h0_inv = _inverses(h0)
    var h1_inv = _inverses(h1)
    var h2_inv = _inverses(h2)
    return DECOperators(
        CSRMatrix(diagonal=h0^),
        CSRMatrix(diagonal=h0_inv^),
        CSRMatrix(diagonal=h1^),
        CSRMatrix(diagonal=h1_inv^),
        CSRMatrix(diagonal=h2^),
        CSRMatrix(diagonal=h2_inv^),
        d0^,
        d1^,
    )


def compute_vertex_connection_laplacian(
    mesh: ManifoldSurfaceMesh,
    vertex_indices: VertexData[Int],
    edge_cotan_weights: EdgeData[Float64],
    transport_vectors_along_halfedge: HalfedgeData[Vector2],
) raises GeometryError -> CSRMatrix:
    """Builds the connection Laplacian on vertex tangent vectors, in real
    form.

    It is the complex `n_vertices x n_vertices` matrix with the cotan
    weight `w` of each edge `ij` added to `(i, i)` and `(j, j)`, and
    `-w r` at `(i, j)`, where `r` is the transport from `j`'s tangent
    space to `i`'s (along the halfedge `ji`). It is Hermitian positive
    semidefinite (where the weights are positive); its real form,
    `2 n_vertices` square, is symmetric.

    Args:
        mesh: The mesh.
        vertex_indices: A dense index for each vertex.
        edge_cotan_weights: The cotan weight of each edge.
        transport_vectors_along_halfedge: The rotation from each
            halfedge's tail's tangent space to its tip's.

    Returns:
        The Laplacian in real form (`ComplexTriplets.to_real`).

    Raises:
        GeometryError: If molina's `CSRMatrix.from_coo()` does (an index out of
            range), or a container does not have a value per element of the
            mesh.
    """
    vertex_indices._check_size(mesh, "compute_vertex_connection_laplacian")
    edge_cotan_weights._check_size(mesh, "compute_vertex_connection_laplacian")
    transport_vectors_along_halfedge._check_size(
        mesh, "compute_vertex_connection_laplacian"
    )
    var t = ComplexTriplets(capacity=2 * mesh.n_halfedges())
    for he in mesh.halfedges():
        var i_tail = vertex_indices[mesh.vertex(he)]
        var i_tip = vertex_indices[mesh.vertex(mesh.next(he))]
        var w = edge_cotan_weights[mesh.edge(he)]
        var rot = transport_vectors_along_halfedge[mesh.twin(he)]
        t.add(i_tail, i_tail, w)
        t.add(i_tail, i_tip, rot * -w)
    var n = mesh.n_vertices()
    return t.to_real(n, n)


def compute_face_connection_laplacian(
    mesh: ManifoldSurfaceMesh,
    face_indices: FaceData[Int],
    transport_vectors_across_halfedge: HalfedgeData[Vector2],
) raises GeometryError -> CSRMatrix:
    """Builds the connection Laplacian on face tangent vectors, in real
    form.

    It is the complex `n_faces x n_faces` matrix with, for each face `i`,
    its number of interior neighbors at `(i, i)` and `-r` at `(i, j)` for
    each neighbor `j`, where `r` is the transport from `j`'s tangent
    space to `i`'s. Every weight is 1, as in geometry-central (whose code
    marks them as still to be worked out).

    Args:
        mesh: The mesh.
        face_indices: A dense index for each face.
        transport_vectors_across_halfedge: The rotation from each
            halfedge's face's tangent space to its twin's face's.

    Returns:
        The Laplacian in real form (`ComplexTriplets.to_real`).

    Raises:
        GeometryError: If molina's `CSRMatrix.from_coo()` does (an index out of
            range), or a container does not have a value per element of the
            mesh.
    """
    face_indices._check_size(mesh, "compute_face_connection_laplacian")
    transport_vectors_across_halfedge._check_size(
        mesh, "compute_face_connection_laplacian"
    )
    var t = ComplexTriplets(capacity=4 * mesh.n_faces())
    for f in mesh.faces():
        var i = face_indices[f]
        var weight_sum = 0.0
        for he in mesh.adjacent_halfedges(f):
            var twin = mesh.twin(he)
            if not mesh.is_interior(twin):
                continue
            var j = face_indices[mesh.face(twin)]
            var rot = transport_vectors_across_halfedge[twin]
            var weight = 1.0
            t.add(i, j, rot * -weight)
            weight_sum += weight
        t.add(i, i, weight_sum)
    var n = mesh.n_faces()
    return t.to_real(n, n)


def compute_crouzeix_raviart_laplacian(
    mesh: ManifoldSurfaceMesh,
    edge_indices: EdgeData[Int],
    halfedge_cotan_weights: HalfedgeData[Float64],
) raises GeometryError -> CSRMatrix:
    """Builds the Laplacian of Crouzeix-Raviart (nonconforming,
    edge-midpoint) elements.

    It is `n_edges x n_edges`: in each triangle, for the two edges beside
    the corner opposite halfedge `h` (`next(h)` and `next(next(h))`),
    `-4 w` at the pair and `4 w` added to each diagonal, with `w` the
    halfedge cotan weight of `h` (half the cotangent of the angle between
    them). Positive semidefinite, as the cotan Laplacian.

    Args:
        mesh: The mesh (triangles).
        edge_indices: A dense index for each edge.
        halfedge_cotan_weights: The cotan weight of each halfedge.

    Returns:
        The Laplacian.

    Raises:
        GeometryError: If a face is not a triangle, molina's
            `CSRMatrix.from_coo()` raises, or a container does not have a value
            per element of the mesh.
    """
    edge_indices._check_size(mesh, "compute_crouzeix_raviart_laplacian")
    halfedge_cotan_weights._check_size(
        mesh, "compute_crouzeix_raviart_laplacian"
    )
    var m = 4 * mesh.n_interior_halfedges()
    var rows = List[Int](capacity=m)
    var cols = List[Int](capacity=m)
    var vals = List[Float64](capacity=m)
    for f in mesh.faces():
        for he in mesh.adjacent_halfedges(f):
            var he_a = mesh.next(he)
            var he_b = mesh.next(he_a)
            if mesh.next(he_b) != he:
                raise _triangles_only("compute_crouzeix_raviart_laplacian")
            var i = edge_indices[mesh.edge(he_a)]
            var j = edge_indices[mesh.edge(he_b)]
            var w = 4.0 * halfedge_cotan_weights[he]
            rows.append(i)
            cols.append(j)
            vals.append(-w)
            rows.append(j)
            cols.append(i)
            vals.append(-w)
            rows.append(i)
            cols.append(i)
            vals.append(w)
            rows.append(j)
            cols.append(j)
            vals.append(w)
    var n = mesh.n_edges()
    return CSRMatrix.from_coo(n, n, rows, cols, vals)


def compute_crouzeix_raviart_mass_matrix(
    mesh: ManifoldSurfaceMesh,
    edge_indices: EdgeData[Int],
    face_areas: FaceData[Float64],
) raises GeometryError -> CSRMatrix:
    """Builds the lumped mass matrix of Crouzeix-Raviart elements: the
    diagonal `n_edges x n_edges` matrix of a third of the area of each
    edge's faces (one or two).

    Args:
        mesh: The mesh.
        edge_indices: A dense index for each edge.
        face_areas: The area of each face.

    Returns:
        The mass matrix.

    Raises:
        GeometryError: If molina's `CSRMatrix.from_coo()` does (an index out of
            range), or a container does not have a value per element of the
            mesh.
    """
    edge_indices._check_size(mesh, "compute_crouzeix_raviart_mass_matrix")
    face_areas._check_size(mesh, "compute_crouzeix_raviart_mass_matrix")
    var m = 2 * mesh.n_edges()
    var rows = List[Int](capacity=m)
    var vals = List[Float64](capacity=m)
    for e in mesh.edges():
        var i = edge_indices[e]
        for f in mesh.adjacent_faces(e):
            rows.append(i)
            vals.append(face_areas[f] / 3.0)
    var n = mesh.n_edges()
    return CSRMatrix.from_coo(n, n, rows, rows, vals)


def compute_crouzeix_raviart_connection_laplacian(
    mesh: ManifoldSurfaceMesh,
    edge_indices: EdgeData[Int],
    halfedge_cotan_weights: HalfedgeData[Float64],
    face_areas: FaceData[Float64],
    edge_lengths: EdgeData[Float64],
) raises GeometryError -> CSRMatrix:
    """Builds the connection Laplacian of Crouzeix-Raviart elements, on
    tangent vectors at edge midpoints, in real form.

    It is as `compute_crouzeix_raviart_laplacian()`, with the off-diagonal
    entry of each pair of edges `i`, `j` in a triangle multiplied by the
    rotation between their tangent spaces, `s (-cos t + i sin t)` (`t` the
    angle between the edges, `s` -1 where their halfedges point opposite
    ways around the face), and its conjugate at `(j, i)`. Hermitian; its
    real form, `2 n_edges` square, is symmetric.

    This is geometry-central's `crouzeix_raviart_connection_laplacian`,
    the complex version; its signed heat method builds a real one in
    another layout.

    Args:
        mesh: The mesh (triangles).
        edge_indices: A dense index for each edge.
        halfedge_cotan_weights: The cotan weight of each halfedge.
        face_areas: The area of each face.
        edge_lengths: The length of each edge.

    Returns:
        The Laplacian in real form (`ComplexTriplets.to_real`).

    Raises:
        GeometryError: If a face is not a triangle, molina's
            `CSRMatrix.from_coo()` raises, or a container does not have a value
            per element of the mesh.
    """
    edge_indices._check_size(
        mesh, "compute_crouzeix_raviart_connection_laplacian"
    )
    halfedge_cotan_weights._check_size(
        mesh, "compute_crouzeix_raviart_connection_laplacian"
    )
    face_areas._check_size(
        mesh, "compute_crouzeix_raviart_connection_laplacian"
    )
    edge_lengths._check_size(
        mesh, "compute_crouzeix_raviart_connection_laplacian"
    )
    var t = ComplexTriplets(capacity=4 * mesh.n_interior_halfedges())
    for f in mesh.faces():
        for he in mesh.adjacent_halfedges(f):
            var he_a = mesh.next(he)
            var he_b = mesh.next(he_a)
            if mesh.next(he_b) != he:
                raise _triangles_only(
                    "compute_crouzeix_raviart_connection_laplacian"
                )
            var i = edge_indices[mesh.edge(he_a)]
            var j = edge_indices[mesh.edge(he_b)]
            var w = 4.0 * halfedge_cotan_weights[he]
            var s = (
                1.0 if mesh.orientation(he_a)
                == mesh.orientation(he_b) else -1.0
            )
            var l_opp = edge_lengths[mesh.edge(he)]
            var l_a = edge_lengths[mesh.edge(he_b)]
            var l_b = edge_lengths[mesh.edge(he_a)]
            var cos_theta = (l_a * l_a + l_b * l_b - l_opp * l_opp) / (
                2.0 * l_a * l_b
            )
            var sin_theta = 2.0 * face_areas[f] / (l_a * l_b)
            var rot = Vector2(-cos_theta, sin_theta)
            t.add(i, i, w)
            t.add(j, j, w)
            t.add(i, j, rot * -w * s)
            t.add(j, i, rot.conj() * -w * s)
    var n = mesh.n_edges()
    return t.to_real(n, n)


def intrinsic_dependencies(quantity: Int) -> UInt64:
    """Returns what each intrinsic quantity is computed from, as
    geometry-central computes it from edge lengths (realizations may
    override).

    Args:
        quantity: The quantity.

    Returns:
        The bit mask of its dependencies.
    """
    if quantity == Quantity.FACE_AREAS:
        return depends(Quantity.EDGE_LENGTHS)
    if quantity == Quantity.VERTEX_DUAL_AREAS:
        return depends(Quantity.FACE_AREAS)
    if quantity == Quantity.CORNER_ANGLES:
        return depends(Quantity.EDGE_LENGTHS)
    if quantity == Quantity.VERTEX_ANGLE_SUMS:
        return depends(Quantity.CORNER_ANGLES)
    if quantity == Quantity.CORNER_SCALED_ANGLES:
        return depends(Quantity.CORNER_ANGLES, Quantity.VERTEX_ANGLE_SUMS)
    if quantity == Quantity.VERTEX_GAUSSIAN_CURVATURES:
        return depends(Quantity.VERTEX_ANGLE_SUMS)
    if quantity == Quantity.FACE_GAUSSIAN_CURVATURES:
        return depends(Quantity.CORNER_SCALED_ANGLES)
    if (
        quantity == Quantity.HALFEDGE_COTAN_WEIGHTS
        or quantity == Quantity.EDGE_COTAN_WEIGHTS
    ):
        return depends(Quantity.EDGE_LENGTHS, Quantity.FACE_AREAS)
    if quantity == Quantity.SHAPE_LENGTH_SCALE:
        return depends(Quantity.FACE_AREAS)
    if quantity == Quantity.MESH_LENGTH_SCALE:
        return depends(Quantity.EDGE_LENGTHS)
    if quantity == Quantity.HALFEDGE_VECTORS_IN_FACE:
        return depends(Quantity.EDGE_LENGTHS, Quantity.FACE_AREAS)
    if quantity == Quantity.TRANSPORT_VECTORS_ACROSS_HALFEDGE:
        return depends(Quantity.HALFEDGE_VECTORS_IN_FACE)
    if quantity == Quantity.HALFEDGE_VECTORS_IN_VERTEX:
        return depends(Quantity.EDGE_LENGTHS, Quantity.CORNER_SCALED_ANGLES)
    if quantity == Quantity.TRANSPORT_VECTORS_ALONG_HALFEDGE:
        return depends(Quantity.HALFEDGE_VECTORS_IN_VERTEX)
    if quantity == Quantity.COTAN_LAPLACIAN:
        return depends(Quantity.VERTEX_INDICES, Quantity.EDGE_COTAN_WEIGHTS)
    if quantity == Quantity.VERTEX_LUMPED_MASS_MATRIX:
        return depends(Quantity.VERTEX_DUAL_AREAS)
    if quantity == Quantity.VERTEX_GALERKIN_MASS_MATRIX:
        return depends(Quantity.VERTEX_INDICES, Quantity.FACE_AREAS)
    if quantity == Quantity.FACE_GALERKIN_MASS_MATRIX:
        return depends(Quantity.FACE_INDICES, Quantity.FACE_AREAS)
    if quantity == Quantity.DEC_OPERATORS:
        return depends(
            Quantity.VERTEX_INDICES,
            Quantity.EDGE_INDICES,
            Quantity.FACE_INDICES,
            Quantity.VERTEX_DUAL_AREAS,
            Quantity.EDGE_COTAN_WEIGHTS,
            Quantity.FACE_AREAS,
        )
    if quantity == Quantity.VERTEX_CONNECTION_LAPLACIAN:
        return depends(
            Quantity.VERTEX_INDICES,
            Quantity.EDGE_COTAN_WEIGHTS,
            Quantity.TRANSPORT_VECTORS_ALONG_HALFEDGE,
        )
    if quantity == Quantity.FACE_CONNECTION_LAPLACIAN:
        return depends(
            Quantity.FACE_INDICES, Quantity.TRANSPORT_VECTORS_ACROSS_HALFEDGE
        )
    if quantity == Quantity.CROUZEIX_RAVIART_LAPLACIAN:
        return depends(Quantity.EDGE_INDICES, Quantity.HALFEDGE_COTAN_WEIGHTS)
    if quantity == Quantity.CROUZEIX_RAVIART_MASS_MATRIX:
        return depends(Quantity.EDGE_INDICES, Quantity.FACE_AREAS)
    if quantity == Quantity.CROUZEIX_RAVIART_CONNECTION_LAPLACIAN:
        return depends(
            Quantity.EDGE_INDICES,
            Quantity.HALFEDGE_COTAN_WEIGHTS,
            Quantity.FACE_AREAS,
            Quantity.EDGE_LENGTHS,
        )
    return base_dependencies(quantity)


# ===----------------------------------------------------------------------=== #
# The interface
# ===----------------------------------------------------------------------=== #


trait IntrinsicGeometry(BaseGeometry):
    """Represents a geometry that knows lengths, areas, and angles (all
    of whose faces must be triangles): geometry-central's
    `IntrinsicGeometryInterface`.

    It refines `BaseGeometry`. Algorithms that need only the metric take
    a `Some[IntrinsicGeometry]` (or a `[GeometryType: IntrinsicGeometry]`
    parameter where the type is used again).
    """

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def edge_lengths[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] EdgeData[Float64]:
        """Returns the length of each edge (`Quantity.EDGE_LENGTHS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the lengths.
        """
        self._check[Quantity.EDGE_LENGTHS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](self._cache().edge_lengths.unsafe_value())

    def face_areas[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] FaceData[Float64]:
        """Returns the area of each face (`Quantity.FACE_AREAS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the areas.
        """
        self._check[Quantity.FACE_AREAS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](self._cache().face_areas.unsafe_value())

    def vertex_dual_areas[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] VertexData[Float64]:
        """Returns the barycentric dual area of each vertex
        (`Quantity.VERTEX_DUAL_AREAS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the areas.
        """
        self._check[Quantity.VERTEX_DUAL_AREAS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().vertex_dual_areas.unsafe_value()
        )

    def corner_angles[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CornerData[Float64]:
        """Returns the angle at each corner, in radians
        (`Quantity.CORNER_ANGLES`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the angles.
        """
        self._check[Quantity.CORNER_ANGLES]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](self._cache().corner_angles.unsafe_value())

    def vertex_angle_sums[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] VertexData[Float64]:
        """Returns the sum of the corner angles at each vertex
        (`Quantity.VERTEX_ANGLE_SUMS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the sums.
        """
        self._check[Quantity.VERTEX_ANGLE_SUMS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().vertex_angle_sums.unsafe_value()
        )

    def corner_scaled_angles[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CornerData[Float64]:
        """Returns the corner angles scaled to sum to 2 pi at interior vertices
        and pi at boundary vertices (`Quantity.CORNER_SCALED_ANGLES`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the angles.
        """
        self._check[Quantity.CORNER_SCALED_ANGLES]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().corner_scaled_angles.unsafe_value()
        )

    def vertex_gaussian_curvatures[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] VertexData[Float64]:
        """Returns the angle defect at each vertex, zero at boundary vertices
        (`Quantity.VERTEX_GAUSSIAN_CURVATURES`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the curvatures.
        """
        self._check[Quantity.VERTEX_GAUSSIAN_CURVATURES]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().vertex_gaussian_curvatures.unsafe_value()
        )

    def face_gaussian_curvatures[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] FaceData[Float64]:
        """Returns the sum of each face's scaled angles minus pi
        (`Quantity.FACE_GAUSSIAN_CURVATURES`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the curvatures.
        """
        self._check[Quantity.FACE_GAUSSIAN_CURVATURES]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().face_gaussian_curvatures.unsafe_value()
        )

    def halfedge_cotan_weights[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] HalfedgeData[Float64]:
        """Returns half the cotangent of the angle opposite each interior
        halfedge, zero for exterior ones
        (`Quantity.HALFEDGE_COTAN_WEIGHTS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the weights.
        """
        self._check[Quantity.HALFEDGE_COTAN_WEIGHTS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().halfedge_cotan_weights.unsafe_value()
        )

    def edge_cotan_weights[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] EdgeData[Float64]:
        """Returns the sum of each edge's halfedge cotan weights
        (`Quantity.EDGE_COTAN_WEIGHTS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the weights.
        """
        self._check[Quantity.EDGE_COTAN_WEIGHTS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().edge_cotan_weights.unsafe_value()
        )

    def shape_length_scale(self) -> Float64:
        """Returns the square root of the total area
        (`Quantity.SHAPE_LENGTH_SCALE`).

        Returns:
            The length scale.
        """
        self._check[Quantity.SHAPE_LENGTH_SCALE]()
        return self._cache().shape_length_scale

    def mesh_length_scale(self) -> Float64:
        """Returns the mean edge length (`Quantity.MESH_LENGTH_SCALE`).

        Returns:
            The length scale.
        """
        self._check[Quantity.MESH_LENGTH_SCALE]()
        return self._cache().mesh_length_scale

    def halfedge_vectors_in_face[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] HalfedgeData[Vector2]:
        """Returns each interior halfedge as a vector in its face's tangent
        plane; NaN for exterior halfedges
        (`Quantity.HALFEDGE_VECTORS_IN_FACE`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the vectors.
        """
        self._check[Quantity.HALFEDGE_VECTORS_IN_FACE]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().halfedge_vectors_in_face.unsafe_value()
        )

    def transport_vectors_across_halfedge[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] HalfedgeData[Vector2]:
        """Returns the rotation taking a tangent vector of each halfedge's
        face to the face across it; NaN on boundary edges
        (`Quantity.TRANSPORT_VECTORS_ACROSS_HALFEDGE`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the rotations.
        """
        self._check[Quantity.TRANSPORT_VECTORS_ACROSS_HALFEDGE]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().transport_vectors_across_halfedge.unsafe_value()
        )

    def halfedge_vectors_in_vertex[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] HalfedgeData[Vector2]:
        """Returns each halfedge as a vector in its tail vertex's tangent plane
        (`Quantity.HALFEDGE_VECTORS_IN_VERTEX`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the vectors.
        """
        self._check[Quantity.HALFEDGE_VECTORS_IN_VERTEX]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().halfedge_vectors_in_vertex.unsafe_value()
        )

    def transport_vectors_along_halfedge[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] HalfedgeData[Vector2]:
        """Returns the rotation taking a tangent vector at each halfedge's tail
        vertex to its tip vertex
        (`Quantity.TRANSPORT_VECTORS_ALONG_HALFEDGE`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the rotations.
        """
        self._check[Quantity.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().transport_vectors_along_halfedge.unsafe_value()
        )

    # Operators.

    def cotan_laplacian[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the cotan Laplacian, rows and columns by `vertex_indices()`
        (`Quantity.COTAN_LAPLACIAN`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.COTAN_LAPLACIAN]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().cotan_laplacian.unsafe_value()
        )

    def vertex_lumped_mass_matrix[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the diagonal matrix of the vertex dual areas
        (`Quantity.VERTEX_LUMPED_MASS_MATRIX`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.VERTEX_LUMPED_MASS_MATRIX]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().vertex_lumped_mass_matrix.unsafe_value()
        )

    def vertex_galerkin_mass_matrix[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the mass matrix of piecewise linear functions on vertices
        (`Quantity.VERTEX_GALERKIN_MASS_MATRIX`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.VERTEX_GALERKIN_MASS_MATRIX]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().vertex_galerkin_mass_matrix.unsafe_value()
        )

    def face_galerkin_mass_matrix[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the diagonal matrix of the face areas, rows and columns by
        `face_indices()` (`Quantity.FACE_GALERKIN_MASS_MATRIX`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.FACE_GALERKIN_MASS_MATRIX]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().face_galerkin_mass_matrix.unsafe_value()
        )

    def dec_operators[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] DECOperators:
        """Returns all eight DEC operators (`Quantity.DEC_OPERATORS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to them.
        """
        self._check[Quantity.DEC_OPERATORS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](self._cache().dec_operators.unsafe_value())

    def hodge0[origin: ImmOrigin](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the vertex Hodge star: the barycentric dual areas
        (`Quantity.DEC_OPERATORS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.DEC_OPERATORS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().dec_operators.unsafe_value().hodge0
        )

    def hodge0_inverse[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns one over `hodge0()`'s entries (`Quantity.DEC_OPERATORS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.DEC_OPERATORS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().dec_operators.unsafe_value().hodge0_inverse
        )

    def hodge1[origin: ImmOrigin](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the edge Hodge star: the cotan weights
        (`Quantity.DEC_OPERATORS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.DEC_OPERATORS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().dec_operators.unsafe_value().hodge1
        )

    def hodge1_inverse[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns one over `hodge1()`'s entries (`Quantity.DEC_OPERATORS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.DEC_OPERATORS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().dec_operators.unsafe_value().hodge1_inverse
        )

    def hodge2[origin: ImmOrigin](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the face Hodge star: one over the face areas
        (`Quantity.DEC_OPERATORS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.DEC_OPERATORS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().dec_operators.unsafe_value().hodge2
        )

    def hodge2_inverse[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns one over `hodge2()`'s entries (`Quantity.DEC_OPERATORS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.DEC_OPERATORS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().dec_operators.unsafe_value().hodge2_inverse
        )

    def d0[origin: ImmOrigin](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the coboundary on vertices, edges x vertices
        (`Quantity.DEC_OPERATORS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.DEC_OPERATORS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().dec_operators.unsafe_value().d0
        )

    def d1[origin: ImmOrigin](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the coboundary on edges, faces x edges
        (`Quantity.DEC_OPERATORS`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.DEC_OPERATORS]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().dec_operators.unsafe_value().d1
        )

    def vertex_connection_laplacian[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the connection Laplacian on vertex tangent vectors, in real
        form: rows and columns `2i` (real part) and `2i + 1` (imaginary
        part) for the vertex of index `i`
        (`Quantity.VERTEX_CONNECTION_LAPLACIAN`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.VERTEX_CONNECTION_LAPLACIAN]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().vertex_connection_laplacian.unsafe_value()
        )

    def face_connection_laplacian[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the connection Laplacian on face tangent vectors, in real
        form: rows and columns `2i` and `2i + 1` for the face of index `i`
        (`Quantity.FACE_CONNECTION_LAPLACIAN`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.FACE_CONNECTION_LAPLACIAN]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().face_connection_laplacian.unsafe_value()
        )

    def crouzeix_raviart_laplacian[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the Crouzeix-Raviart Laplacian, rows and columns by
        `edge_indices()` (`Quantity.CROUZEIX_RAVIART_LAPLACIAN`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.CROUZEIX_RAVIART_LAPLACIAN]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().crouzeix_raviart_laplacian.unsafe_value()
        )

    def crouzeix_raviart_mass_matrix[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the Crouzeix-Raviart (lumped) mass matrix, rows and
        columns by `edge_indices()` (`Quantity.CROUZEIX_RAVIART_MASS_MATRIX`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.CROUZEIX_RAVIART_MASS_MATRIX]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().crouzeix_raviart_mass_matrix.unsafe_value()
        )

    def crouzeix_raviart_connection_laplacian[
        origin: ImmOrigin
    ](ref[origin] self) -> ref[origin] CSRMatrix:
        """Returns the Crouzeix-Raviart connection Laplacian, in real form: rows
        and columns `2i` and `2i + 1` for the edge of index `i`
        (`Quantity.CROUZEIX_RAVIART_CONNECTION_LAPLACIAN`).

        Parameters:
            origin: The geometry's origin.

        Returns:
            A reference to the matrix.
        """
        self._check[Quantity.CROUZEIX_RAVIART_CONNECTION_LAPLACIAN]()
        # SAFETY: `_check()` stops the program if the quantity is not stored,
        # and the quantity is part of `self`.
        return unsafe_widen[origin](
            self._cache().crouzeix_raviart_connection_laplacian.unsafe_value()
        )

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _compute_intrinsic[quantity: Int](mut self) raises GeometryError:
        """Computes an intrinsic (or base) quantity from edge lengths.

        Parameters:
            quantity: The quantity.

        Raises:
            GeometryError: If a face is not a triangle, or the quantity is the
                edge lengths (which a realization provides).
        """
        # SAFETY: `_ensure()` stores every quantity `_dependencies()` names
        # before it calls `_compute()`, and each case below reads only those
        # `intrinsic_dependencies()` names for it, so no `Optional` is empty.
        comptime match quantity:
            case Quantity.EDGE_LENGTHS:
                raise GeometryError(
                    .state, "edge lengths are given by the realization"
                )
            case Quantity.FACE_AREAS:
                var r = compute_face_areas(
                    self.mesh(), self._cache().edge_lengths.unsafe_value()
                )
                self._cache().face_areas = r^
            case Quantity.VERTEX_DUAL_AREAS:
                var r = compute_vertex_dual_areas(
                    self.mesh(), self._cache().face_areas.unsafe_value()
                )
                self._cache().vertex_dual_areas = r^
            case Quantity.CORNER_ANGLES:
                var r = compute_corner_angles(
                    self.mesh(), self._cache().edge_lengths.unsafe_value()
                )
                self._cache().corner_angles = r^
            case Quantity.VERTEX_ANGLE_SUMS:
                var r = compute_vertex_angle_sums(
                    self.mesh(), self._cache().corner_angles.unsafe_value()
                )
                self._cache().vertex_angle_sums = r^
            case Quantity.CORNER_SCALED_ANGLES:
                var r = compute_corner_scaled_angles(
                    self.mesh(),
                    self._cache().corner_angles.unsafe_value(),
                    self._cache().vertex_angle_sums.unsafe_value(),
                )
                self._cache().corner_scaled_angles = r^
            case Quantity.VERTEX_GAUSSIAN_CURVATURES:
                var r = compute_vertex_gaussian_curvatures(
                    self.mesh(), self._cache().vertex_angle_sums.unsafe_value()
                )
                self._cache().vertex_gaussian_curvatures = r^
            case Quantity.FACE_GAUSSIAN_CURVATURES:
                var r = compute_face_gaussian_curvatures(
                    self.mesh(),
                    self._cache().corner_scaled_angles.unsafe_value(),
                )
                self._cache().face_gaussian_curvatures = r^
            case Quantity.HALFEDGE_COTAN_WEIGHTS:
                var r = compute_halfedge_cotan_weights(
                    self.mesh(),
                    self._cache().edge_lengths.unsafe_value(),
                    self._cache().face_areas.unsafe_value(),
                )
                self._cache().halfedge_cotan_weights = r^
            case Quantity.EDGE_COTAN_WEIGHTS:
                var r = compute_edge_cotan_weights(
                    self.mesh(),
                    self._cache().edge_lengths.unsafe_value(),
                    self._cache().face_areas.unsafe_value(),
                )
                self._cache().edge_cotan_weights = r^
            case Quantity.SHAPE_LENGTH_SCALE:
                var r = compute_shape_length_scale(
                    self.mesh(), self._cache().face_areas.unsafe_value()
                )
                self._cache().shape_length_scale = r
            case Quantity.MESH_LENGTH_SCALE:
                var r = compute_mesh_length_scale(
                    self.mesh(), self._cache().edge_lengths.unsafe_value()
                )
                self._cache().mesh_length_scale = r
            case Quantity.HALFEDGE_VECTORS_IN_FACE:
                var r = compute_halfedge_vectors_in_face(
                    self.mesh(),
                    self._cache().edge_lengths.unsafe_value(),
                    self._cache().face_areas.unsafe_value(),
                )
                self._cache().halfedge_vectors_in_face = r^
            case Quantity.TRANSPORT_VECTORS_ACROSS_HALFEDGE:
                var r = compute_transport_vectors_across_halfedge(
                    self.mesh(),
                    self._cache().halfedge_vectors_in_face.unsafe_value(),
                )
                self._cache().transport_vectors_across_halfedge = r^
            case Quantity.HALFEDGE_VECTORS_IN_VERTEX:
                var r = compute_halfedge_vectors_in_vertex(
                    self.mesh(),
                    self._cache().edge_lengths.unsafe_value(),
                    self._cache().corner_scaled_angles.unsafe_value(),
                )
                self._cache().halfedge_vectors_in_vertex = r^
            case Quantity.TRANSPORT_VECTORS_ALONG_HALFEDGE:
                var r = compute_transport_vectors_along_halfedge(
                    self.mesh(),
                    self._cache().halfedge_vectors_in_vertex.unsafe_value(),
                )
                self._cache().transport_vectors_along_halfedge = r^
            case Quantity.COTAN_LAPLACIAN:
                var r = compute_cotan_laplacian(
                    self.mesh(),
                    self._cache().vertex_indices.unsafe_value(),
                    self._cache().edge_cotan_weights.unsafe_value(),
                )
                self._cache().cotan_laplacian = r^
            case Quantity.VERTEX_LUMPED_MASS_MATRIX:
                var r = compute_vertex_lumped_mass_matrix(
                    self.mesh(), self._cache().vertex_dual_areas.unsafe_value()
                )
                self._cache().vertex_lumped_mass_matrix = r^
            case Quantity.VERTEX_GALERKIN_MASS_MATRIX:
                var r = compute_vertex_galerkin_mass_matrix(
                    self.mesh(),
                    self._cache().vertex_indices.unsafe_value(),
                    self._cache().face_areas.unsafe_value(),
                )
                self._cache().vertex_galerkin_mass_matrix = r^
            case Quantity.FACE_GALERKIN_MASS_MATRIX:
                var r = compute_face_galerkin_mass_matrix(
                    self.mesh(),
                    self._cache().face_indices.unsafe_value(),
                    self._cache().face_areas.unsafe_value(),
                )
                self._cache().face_galerkin_mass_matrix = r^
            case Quantity.DEC_OPERATORS:
                var r = compute_dec_operators(
                    self.mesh(),
                    self._cache().vertex_indices.unsafe_value(),
                    self._cache().edge_indices.unsafe_value(),
                    self._cache().face_indices.unsafe_value(),
                    self._cache().vertex_dual_areas.unsafe_value(),
                    self._cache().edge_cotan_weights.unsafe_value(),
                    self._cache().face_areas.unsafe_value(),
                )
                self._cache().dec_operators = r^
            case Quantity.VERTEX_CONNECTION_LAPLACIAN:
                var r = compute_vertex_connection_laplacian(
                    self.mesh(),
                    self._cache().vertex_indices.unsafe_value(),
                    self._cache().edge_cotan_weights.unsafe_value(),
                    self._cache().transport_vectors_along_halfedge.unsafe_value(),
                )
                self._cache().vertex_connection_laplacian = r^
            case Quantity.FACE_CONNECTION_LAPLACIAN:
                var r = compute_face_connection_laplacian(
                    self.mesh(),
                    self._cache().face_indices.unsafe_value(),
                    self._cache().transport_vectors_across_halfedge.unsafe_value(),
                )
                self._cache().face_connection_laplacian = r^
            case Quantity.CROUZEIX_RAVIART_LAPLACIAN:
                var r = compute_crouzeix_raviart_laplacian(
                    self.mesh(),
                    self._cache().edge_indices.unsafe_value(),
                    self._cache().halfedge_cotan_weights.unsafe_value(),
                )
                self._cache().crouzeix_raviart_laplacian = r^
            case Quantity.CROUZEIX_RAVIART_MASS_MATRIX:
                var r = compute_crouzeix_raviart_mass_matrix(
                    self.mesh(),
                    self._cache().edge_indices.unsafe_value(),
                    self._cache().face_areas.unsafe_value(),
                )
                self._cache().crouzeix_raviart_mass_matrix = r^
            case Quantity.CROUZEIX_RAVIART_CONNECTION_LAPLACIAN:
                var r = compute_crouzeix_raviart_connection_laplacian(
                    self.mesh(),
                    self._cache().edge_indices.unsafe_value(),
                    self._cache().halfedge_cotan_weights.unsafe_value(),
                    self._cache().face_areas.unsafe_value(),
                    self._cache().edge_lengths.unsafe_value(),
                )
                self._cache().crouzeix_raviart_connection_laplacian = r^
            case _:
                self._compute_base[quantity]()
