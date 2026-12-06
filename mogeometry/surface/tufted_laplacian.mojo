# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# tufted_laplacian.h and src/surface/tufted_laplacian.cpp (commit 019669d,
# MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Builds the tufted Laplacian of a triangle soup: a Laplacian for
non-manifold meshes and point clouds.

Sharp and Crane, "A Laplacian for Nonmanifold Triangle Meshes" (2020):
take two copies of every triangle, a front and a back; around each edge,
glue each face's front to the next face's back, so the soup becomes a
closed, oriented surface, the *tufted cover*, with every edge between
exactly two triangles; flip that cover's edges to an intrinsic Delaunay
triangulation; its cotan Laplacian, folded back onto the soup's
vertices, is the tufted Laplacian. It is positive semidefinite with
nonnegative off-diagonal weights however bad the input is (non-manifold
edges and vertices, repeated faces, inconsistent orientation).

`build_intrinsic_tufted_cover()` returns the cover as a `TuftedCover`:
an `EdgeLengthGeometry` on a `ManifoldSurfaceMesh`, and the soup vertex
each of its vertices copies. `build_tufted_laplacian()` returns the
Laplacian and lumped mass matrix on the soup's vertices, halved (the
cover has every triangle twice).

*Differences from geometry-central:* geometry-central builds the cover
in its general `SurfaceMesh`, whose vertices may be non-manifold
(pinched: several fans of triangles meeting at a point); its
`ManifoldSurfaceMesh` cannot hold those, and mogeometry has no general
mesh. So the cover here gives each fan of a pinched vertex a vertex of
its own (`vertex_parents` maps them back), and matrices on the soup's
vertices sum those copies' rows and columns. Edge flips and cotan
weights depend only on edge lengths and on which triangles meet at each
edge, so the Delaunay cover and its matrices are geometry-central's; the
heat method and the other algorithms on the cover that need values per
soup vertex read them through `vertex_parents`. The cover's faces are
numbered as geometry-central's (the fronts, then the backs) and glued in
the same order (around each edge, the faces in geometry-central's
sibling order, or sorted by angle when positions are given), but its
edges are numbered in the order their faces list them, so ties between
edges whose Delaunay test is within `1e-6` can be broken otherwise.
Input is a list of triangles (geometry-central takes any `SurfaceMesh`,
whose non-triangular faces its `flipToDelaunay` cannot handle anyway);
`build_tufted_laplacian` takes the soup and positions, or a
`VertexPositionGeometry`.

Examples:

```mojo
var lap = build_tufted_laplacian(triangles, positions)
var l = lap.laplacian  # n_vertices x n_vertices
var cover = build_intrinsic_tufted_cover(triangles, positions, 1e-5)
print(cover.geometry.mesh().n_faces())  # 2 * len(triangles)
```
"""

from std.math import atan2

from molina import CSRMatrix

from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.edge_length_geometry import EdgeLengthGeometry
from mogeometry.surface.halfedge_element_types import EdgeData
from mogeometry.surface.manifold_surface_mesh import (
    FaceSide,
    ManifoldSurfaceMesh,
)
from mogeometry.surface.simple_idt import flip_to_delaunay
from mogeometry.surface.vertex_position_geometry import (
    VertexPositionGeometry,
)
from mogeometry.utilities.disjoint_sets import DisjointSets
from mogeometry.utilities.vector3 import Vector3


struct TuftedLaplacian(Movable):
    """Holds the tufted Laplacian and lumped mass matrix of a soup."""

    var laplacian: CSRMatrix
    """The Laplacian, `n_vertices x n_vertices`, positive semidefinite."""
    var mass: CSRMatrix
    """The lumped mass matrix: each vertex's share (a third) of the area
    of its triangles."""

    def __init__(out self, var laplacian: CSRMatrix, var mass: CSRMatrix):
        """Initializes the pair.

        Args:
            laplacian: The Laplacian.
            mass: The mass matrix.
        """
        self.laplacian = laplacian^
        self.mass = mass^


struct TuftedCover(Movable):
    """Holds the intrinsic Delaunay tufted cover of a triangle soup."""

    var geometry: EdgeLengthGeometry
    """The cover's mesh and edge lengths, flipped to Delaunay."""
    var vertex_parents: List[Int]
    """The soup vertex each cover vertex copies: a soup vertex with
    several fans of triangles has a cover vertex per fan, the first with
    its own index, the rest after the soup's vertices."""
    var n_input_vertices: Int
    """The number of soup vertices."""

    def __init__(
        out self,
        var geometry: EdgeLengthGeometry,
        var vertex_parents: List[Int],
        n_input_vertices: Int,
    ):
        """Initializes the cover.

        Args:
            geometry: The cover.
            vertex_parents: The soup vertex of each cover vertex.
            n_input_vertices: The number of soup vertices.
        """
        self.geometry = geometry^
        self.vertex_parents = vertex_parents^
        self.n_input_vertices = n_input_vertices

    def fold(self, matrix: CSRMatrix) raises -> CSRMatrix:
        """Returns a matrix on the cover's vertices folded onto the soup's:
        each entry added at its rows' and columns' parents (`P^T A P`).

        Args:
            matrix: A square matrix indexed by cover vertex.

        Returns:
            The `n_input_vertices x n_input_vertices` matrix.

        Raises:
            Error: If `matrix` is not indexed by cover vertex.
        """
        var n = len(self.vertex_parents)
        var shape = matrix.shape()
        if shape[0] != n or shape[1] != n:
            raise Error(
                String(
                    "TuftedCover.fold: expected a ",
                    n,
                    " x ",
                    n,
                    " matrix, found ",
                    shape[0],
                    " x ",
                    shape[1],
                )
            )
        var coo = matrix.to_coo()
        for k in range(len(coo.rows)):
            coo.rows[k] = self.vertex_parents[coo.rows[k]]
            coo.cols[k] = self.vertex_parents[coo.cols[k]]
        return CSRMatrix.from_coo(
            self.n_input_vertices,
            self.n_input_vertices,
            coo.rows,
            coo.cols,
            coo.values,
        )

    def laplacian(mut self) raises -> CSRMatrix:
        """Returns the cover's cotan Laplacian folded onto the soup's
        vertices (not halved).

        Returns:
            The Laplacian.

        Raises:
            Error: If the cotan Laplacian cannot be built.
        """
        self.geometry.require[Quantity.COTAN_LAPLACIAN]()
        var out = self.fold(self.geometry.cotan_laplacian())
        self.geometry.unrequire[Quantity.COTAN_LAPLACIAN]()
        return out^

    def vertex_lumped_mass_matrix(mut self) raises -> CSRMatrix:
        """Returns the cover's lumped mass matrix folded onto the soup's
        vertices (not halved).

        Returns:
            The diagonal mass matrix.

        Raises:
            Error: If the mass matrix cannot be built.
        """
        self.geometry.require[Quantity.VERTEX_LUMPED_MASS_MATRIX]()
        var out = self.fold(self.geometry.vertex_lumped_mass_matrix())
        self.geometry.unrequire[Quantity.VERTEX_LUMPED_MASS_MATRIX]()
        return out^


def _edge_key(a: Int, b: Int, n: Int) -> Int:
    return min(a, b) * n + max(a, b)


def _tail(triangles: List[List[Int]], s: Int) -> Int:
    """Returns the tail of side `s` (face `s // 3`, side `s % 3`)."""
    return triangles[s // 3][s % 3]


def _tip(triangles: List[List[Int]], s: Int) -> Int:
    """Returns the tip of side `s`."""
    return triangles[s // 3][(s % 3 + 1) % 3]


def build_intrinsic_tufted_cover(
    triangles: List[List[Int]],
    positions: List[Vector3],
    relative_mollification_factor: Float64 = 0.0,
    sort_by_angle: Bool = False,
) raises -> TuftedCover:
    """Builds the intrinsic Delaunay tufted cover of a triangle soup.

    The soup's edges are the distinct vertex pairs its triangles use, each
    as long as the distance between its ends. If
    `relative_mollification_factor` is positive, the lengths are first
    mollified by it times their mean (`mollify_intrinsic`). Around each
    edge, the faces at it are glued in geometry-central's order: the
    order its general mesh lists the faces at an edge (the face that used
    the edge first, then the others latest first), or, with
    `sort_by_angle`, by the angle of each face's third vertex around the
    edge, so that geometrically neighboring faces are glued. The cover is
    then flipped to an intrinsic Delaunay triangulation.

    Args:
        triangles: The soup's triangles, by vertex index; every index from
            0 to the largest must be used.
        positions: The position of each vertex.
        relative_mollification_factor: The mollification, relative to the
            mean edge length (defaults to 0, none).
        sort_by_angle: Glue the faces at each edge in the order they sit
            around it (defaults to False: geometry-central's order).

    Returns:
        The cover.

    Raises:
        Error: If a face is not a triangle or repeats a vertex, a vertex
            is unused, or a position is missing.
    """
    var n_faces = len(triangles)
    var n_vertices = 0
    for f in range(n_faces):
        ref t = triangles[f]
        if len(t) != 3:
            raise Error(
                String(
                    "build_intrinsic_tufted_cover: face ",
                    f,
                    " has ",
                    len(t),
                    " vertices; expected a triangle",
                )
            )
        for k in range(3):
            if t[k] < 0:
                raise Error(
                    String(
                        "build_intrinsic_tufted_cover: negative vertex index ",
                        t[k],
                    )
                )
            n_vertices = max(n_vertices, t[k] + 1)
        if t[0] == t[1] or t[1] == t[2] or t[2] == t[0]:
            raise Error(
                String(
                    "build_intrinsic_tufted_cover: face ",
                    f,
                    " repeats a vertex",
                )
            )
    if len(positions) < n_vertices:
        raise Error(
            String(
                "build_intrinsic_tufted_cover: ",
                len(positions),
                " positions for ",
                n_vertices,
                " vertices",
            )
        )
    var used = List[Bool](length=n_vertices, fill=False)
    for t in triangles:
        for k in range(3):
            used[t[k]] = True
    for v in range(n_vertices):
        if not used[v]:
            raise Error(
                String("build_intrinsic_tufted_cover: unreferenced vertex ", v)
            )

    # == The soup's edges, numbered as first met; each side's edge, and
    # each edge's sides in the order they were met
    var n_slots = 3 * n_faces
    var slot_edge = List[Int](capacity=n_slots)
    var edge_of_key = Dict[Int, Int]()
    var edge_slots = List[List[Int]]()
    for f in range(n_faces):
        for k in range(3):
            var a = triangles[f][k]
            var b = triangles[f][(k + 1) % 3]
            var key = _edge_key(a, b, n_vertices)
            var e: Int
            if key in edge_of_key:
                e = edge_of_key[key]
            else:
                e = len(edge_slots)
                edge_of_key[key] = e
                edge_slots.append(List[Int]())
            slot_edge.append(e)
            edge_slots[e].append(3 * f + k)

    # == Lengths, from the first side's direction, then mollified
    var n_edges = len(edge_slots)
    var lengths = List[Float64](capacity=n_edges)
    for e in range(n_edges):
        var s0 = edge_slots[e][0]
        lengths.append(
            (
                positions[_tip(triangles, s0)] - positions[_tail(triangles, s0)]
            ).norm()
        )
    if relative_mollification_factor > 0.0:
        var total = 0.0
        for e in range(n_edges):
            total += lengths[e]
        var delta = total / Float64(n_edges) * relative_mollification_factor
        var eps = 0.0
        for f in range(n_faces):
            for k in range(3):
                var l_a = lengths[slot_edge[3 * f + k]]
                var l_b = lengths[slot_edge[3 * f + (k + 1) % 3]]
                var l_c = lengths[slot_edge[3 * f + (k + 2) % 3]]
                eps = max(eps, l_c - l_a - l_b + delta)
        for e in range(n_edges):
            lengths[e] += eps

    # == The cover's faces: fronts as given, then backs reversed. The back
    # of [a, b, c] is [b, a, c]: its sides 0, 1, 2 copy the front's sides
    # 0, 2, 1 (geometry-central's invertOrientation keeps each halfedge
    # and reverses the face)
    var cover_faces = List[List[Int]](capacity=2 * n_faces)
    for f in range(n_faces):
        ref t = triangles[f]
        cover_faces.append([t[0], t[1], t[2]])
    for f in range(n_faces):
        ref t = triangles[f]
        cover_faces.append([t[1], t[0], t[2]])
    var twins = List[List[FaceSide]](capacity=2 * n_faces)
    for _ in range(2 * n_faces):
        twins.append([FaceSide(), FaceSide(), FaceSide()])
    var back_side: List[Int] = [0, 2, 1]

    # == Around each edge, glue each face's side against the edge (its
    # "orientation" false) to the next face's side along it
    for e in range(n_edges):
        ref met = edge_slots[e]
        var k_faces = len(met)
        var order = List[Int](capacity=k_faces)
        # geometry-central's sibling cycle: the first, then latest first
        order.append(met[0])
        for i in range(k_faces - 1, 0, -1):
            order.append(met[i])
        if sort_by_angle and k_faces > 1:
            var p_tail = positions[_tail(triangles, met[0])]
            var p_tip = positions[_tip(triangles, met[0])]
            var basis = (p_tip - p_tail).build_tangent_basis()
            var angles = List[Float64](capacity=k_faces)
            for s in order:
                var third = triangles[s // 3][(s % 3 + 2) % 3]
                var out = (positions[third] - p_tail).unit()
                angles.append(
                    atan2(basis.basis_y.dot(out), basis.basis_x.dot(out))
                )
            # stable insertion sort, largest angle first
            for i in range(1, k_faces):
                var a = angles[i]
                var s = order[i]
                var j = i
                while j > 0 and angles[j - 1] < a:
                    angles[j] = angles[j - 1]
                    order[j] = order[j - 1]
                    j -= 1
                angles[j] = a
                order[j] = s
        var first_tail = _tail(triangles, met[0])
        for i in range(k_faces):
            var s = order[i]
            var n = order[(i + 1) % k_faces]
            # X: the copy of s against the edge's direction; Y: the copy
            # of n along it
            var x: FaceSide
            if _tail(triangles, s) == first_tail:
                x = FaceSide(n_faces + s // 3, back_side[s % 3])
            else:
                x = FaceSide(s // 3, s % 3)
            var y: FaceSide
            if _tail(triangles, n) == first_tail:
                y = FaceSide(n // 3, n % 3)
            else:
                y = FaceSide(n_faces + n // 3, back_side[n % 3])
            twins[x.face][x.side] = y
            twins[y.face][y.side] = x

    # == Give each fan of triangles at a vertex its own vertex: sides out
    # of one vertex are in one fan if they are joined by turning around it
    # (side k's previous side, then its twin)
    var dj = DisjointSets(6 * n_faces)
    for f in range(2 * n_faces):
        for k in range(3):
            var prev = twins[f][(k + 2) % 3]
            dj.merge(3 * f + k, 3 * prev.face + prev.side)
    var parents = List[Int]()
    for v in range(n_vertices):
        parents.append(v)
    var vertex_of_root = Dict[Int, Int]()
    var base_used = List[Bool](length=n_vertices, fill=False)
    var split_faces = List[List[Int]](capacity=2 * n_faces)
    for f in range(2 * n_faces):
        var face = List[Int](capacity=3)
        for k in range(3):
            var v = cover_faces[f][k]
            var root = dj.find(3 * f + k)
            var target: Int
            if root in vertex_of_root:
                target = vertex_of_root[root]
            elif not base_used[v]:
                base_used[v] = True
                target = v
                vertex_of_root[root] = v
            else:
                target = len(parents)
                parents.append(v)
                vertex_of_root[root] = target
            face.append(target)
        split_faces.append(face^)

    var mesh = ManifoldSurfaceMesh(split_faces, twins)
    var edge_lengths = EdgeData[Float64](mesh, 0.0)
    for f in range(2 * n_faces):
        var s = 0
        for he in mesh.adjacent_halfedges(mesh.face(f)):
            var side = s if f < n_faces else back_side[s]
            edge_lengths[mesh.edge(he)] = lengths[
                slot_edge[3 * (f % n_faces) + side]
            ]
            s += 1
    _ = flip_to_delaunay(mesh, edge_lengths)
    return TuftedCover(
        EdgeLengthGeometry(mesh^, edge_lengths^), parents^, n_vertices
    )


def build_tufted_laplacian(
    triangles: List[List[Int]],
    positions: List[Vector3],
    relative_mollification_factor: Float64 = 0.0,
) raises -> TuftedLaplacian:
    """Builds the tufted Laplacian and lumped mass matrix of a triangle
    soup.

    The cover is built with the faces at each edge glued in the order they
    sit around it (`build_intrinsic_tufted_cover` with `sort_by_angle`),
    and its matrices are halved, since it has every triangle twice.

    Args:
        triangles: The soup's triangles, by vertex index.
        positions: The position of each vertex.
        relative_mollification_factor: The mollification, relative to the
            mean edge length (defaults to 0, none).

    Returns:
        The Laplacian and mass matrix, on the soup's vertices.

    Raises:
        Error: If `build_intrinsic_tufted_cover` does.
    """
    var cover = build_intrinsic_tufted_cover(
        triangles, positions, relative_mollification_factor, True
    )
    var l = cover.laplacian() * 0.5
    var m = cover.vertex_lumped_mass_matrix() * 0.5
    return TuftedLaplacian(l^, m^)


def build_tufted_laplacian(
    mut geom: VertexPositionGeometry,
    relative_mollification_factor: Float64 = 0.0,
) raises -> TuftedLaplacian:
    """Builds the tufted Laplacian and lumped mass matrix of a triangle
    mesh with positions (geometry-central's `buildTuftedLaplacian`).

    Args:
        geom: The geometry; its mesh must be triangular and compressed.
        relative_mollification_factor: The mollification, relative to the
            mean edge length (defaults to 0, none).

    Returns:
        The Laplacian and mass matrix, in the mesh's vertex order.

    Raises:
        Error: If the mesh is not compressed or a face is not a triangle.
    """
    ref mesh = geom.mesh()
    if not mesh.is_compressed():
        raise Error("build_tufted_laplacian: the mesh must be compressed")
    var triangles = List[List[Int]](capacity=mesh.n_faces())
    for f in mesh.faces():
        var t = List[Int]()
        for v in mesh.adjacent_vertices(f):
            t.append(v.index())
        triangles.append(t^)
    var positions = List[Vector3](capacity=mesh.n_vertices())
    for v in mesh.vertices():
        positions.append(geom.vertex_positions()[v])
    return build_tufted_laplacian(
        triangles, positions, relative_mollification_factor
    )
