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
each of its vertices copies (`build_intrinsic_tufted_cover_flat()`
takes the triangles as one flat list of corners, as a point cloud's
local triangulations give them). `build_tufted_laplacian()` returns the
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
from mogeometry.surface.intrinsic_geometry_interface import (
    _laplacian_from_edges,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.simple_idt import flip_to_delaunay
from mogeometry.surface.vertex_position_geometry import (
    VertexPositionGeometry,
)
from mogeometry.utilities.linear_algebra_utilities import _csr_from_row_runs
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
            Error: If `matrix` is not indexed by cover vertex, or a vertex
                parent is out of range.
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
        # Summed bit for bit as `CSRMatrix.from_coo` sums the triplets of
        # `matrix.to_coo()` with their indices replaced by the parents:
        # each soup row holds the entries of its cover rows in row-major
        # order, each cover row copied as one run.
        var n_in = self.n_input_vertices
        var parents = self.vertex_parents.unsafe_ptr()
        var mp = matrix.indptr.unsafe_ptr()
        var mi = matrix.indices.unsafe_ptr()
        var md = matrix.data.unsafe_ptr()
        var row_start = List[Int](length=n_in + 1, fill=0)
        var rp = row_start.unsafe_ptr()
        for i in range(n):
            var p = parents[unsafe_offset=i]
            if p < 0 or p >= n_in:
                raise Error("TuftedCover.fold: a vertex parent is out of range")
            rp[unsafe_offset=p + 1] += (
                mp[unsafe_offset=i + 1] - mp[unsafe_offset=i]
            )
        for p in range(n_in):
            rp[unsafe_offset=p + 1] += rp[unsafe_offset=p]
        var fill = List[Int](copy=row_start)
        var cols = List[Int](length=row_start[n_in], fill=0)
        var vals = List[Float64](length=row_start[n_in], fill=0.0)
        var fp = fill.unsafe_ptr()
        var cp = cols.unsafe_ptr()
        var vp = vals.unsafe_ptr()
        for i in range(n):
            var p = parents[unsafe_offset=i]
            var at = fp[unsafe_offset=p]
            for k in range(mp[unsafe_offset=i], mp[unsafe_offset=i + 1]):
                cp[unsafe_offset=at] = parents[
                    unsafe_offset=mi[unsafe_offset=k]
                ]
                vp[unsafe_offset=at] = md[unsafe_offset=k]
                at += 1
            fp[unsafe_offset=p] = at
        return _csr_from_row_runs(n_in, n_in, row_start, cols, vals)

    def laplacian(mut self) raises -> CSRMatrix:
        """Returns the cover's cotan Laplacian folded onto the soup's
        vertices (not halved).

        It is `fold()` of the cover's Laplacian, assembled from the
        cover's edges with their ends replaced by their parents, without
        the cover's matrix: each soup row's entries are summed in edge
        order, so the last bits can differ from folding the matrix.

        Returns:
            The Laplacian.

        Raises:
            Error: If the cotan weights cannot be computed, or a vertex
                parent is out of range.
        """
        self.geometry.require[Quantity.EDGE_COTAN_WEIGHTS]()
        ref mesh = self.geometry.mesh()
        ref weights = self.geometry.edge_cotan_weights()
        var n = len(self.vertex_parents)
        if mesh.n_vertices() != n:
            raise Error(
                "TuftedCover.laplacian: a parent is needed for every vertex"
            )
        var ends = List[Int](capacity=2 * mesh.n_edges())
        var edge_weights = List[Float64](capacity=mesh.n_edges())
        for e in mesh.edges():
            var he = mesh.halfedge(e)
            ends.append(self.vertex_parents[mesh.vertex(he).index()])
            ends.append(self.vertex_parents[mesh.vertex(mesh.twin(he)).index()])
            edge_weights.append(weights[e])
        var out = _laplacian_from_edges(
            self.n_input_vertices, ends, edge_weights
        )
        self.geometry.unrequire[Quantity.EDGE_COTAN_WEIGHTS]()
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
    var corners = List[Int](capacity=3 * len(triangles))
    for f in range(len(triangles)):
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
        corners.append(t[0])
        corners.append(t[1])
        corners.append(t[2])
    return build_intrinsic_tufted_cover_flat(
        corners, positions, relative_mollification_factor, sort_by_angle
    )


def _next_side(s: Int) -> Int:
    """Returns the side after side `s` in its triangle (sides `3f`,
    `3f + 1`, `3f + 2` are triangle `f`'s, side `k` from corner `k` to
    corner `k + 1`)."""
    return s + 1 if s % 3 != 2 else s - 2


def _prev_side(s: Int) -> Int:
    """Returns the side before side `s` in its triangle."""
    return s - 1 if s % 3 != 0 else s + 2


def _counting_sort(keys: List[Int], order: List[Int], n_keys: Int) -> List[Int]:
    """Returns `order` stably sorted by `keys[order[i]]`, each in
    `0 .. n_keys - 1`."""
    var start = List[Int](length=n_keys + 1, fill=0)
    for i in order:
        start[keys[i] + 1] += 1
    for k in range(n_keys):
        start[k + 1] += start[k]
    var out = List[Int](length=len(order), fill=0)
    for i in order:
        out[start[keys[i]]] = i
        start[keys[i]] += 1
    return out^


def build_intrinsic_tufted_cover_flat(
    corners: List[Int],
    positions: List[Vector3],
    relative_mollification_factor: Float64 = 0.0,
    sort_by_angle: Bool = False,
) raises -> TuftedCover:
    """Builds the intrinsic Delaunay tufted cover of a triangle soup given
    as one flat list of corners: `build_intrinsic_tufted_cover` without a
    list per triangle.

    Args:
        corners: The soup's triangles' vertex indices, three per triangle;
            every index from 0 to the largest must be used.
        positions: The position of each vertex.
        relative_mollification_factor: The mollification, relative to the
            mean edge length (defaults to 0, none).
        sort_by_angle: Glue the faces at each edge in the order they sit
            around it (defaults to False: geometry-central's order).

    Returns:
        The cover.

    Raises:
        Error: If the list's length is not a multiple of three, a
            triangle repeats a vertex, a vertex is unused, or a position
            is missing.
    """
    if len(corners) % 3 != 0:
        raise Error(
            String(
                "build_intrinsic_tufted_cover: ",
                len(corners),
                " corners is not a whole number of triangles",
            )
        )
    var n_sides = len(corners)
    var n_faces = n_sides // 3
    var n_vertices = 0
    for s in range(n_sides):
        if corners[s] < 0:
            raise Error(
                String(
                    "build_intrinsic_tufted_cover: negative vertex index ",
                    corners[s],
                )
            )
        n_vertices = max(n_vertices, corners[s] + 1)
    for f in range(n_faces):
        var a = corners[3 * f]
        var b = corners[3 * f + 1]
        var c = corners[3 * f + 2]
        if a == b or b == c or c == a:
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
    for s in range(n_sides):
        used[corners[s]] = True
    for v in range(n_vertices):
        if not used[v]:
            raise Error(
                String("build_intrinsic_tufted_cover: unreferenced vertex ", v)
            )

    # == The soup's edges: the sides sorted by their ends (two stable
    # counting sorts, so each edge's sides stay in the order they are met),
    # each run of equal ends an edge; edges numbered as first met
    var lo = List[Int](capacity=n_sides)
    var hi = List[Int](capacity=n_sides)
    for s in range(n_sides):
        var a = corners[s]
        var b = corners[_next_side(s)]
        lo.append(min(a, b))
        hi.append(max(a, b))
    var by_ends = List[Int](capacity=n_sides)
    for s in range(n_sides):
        by_ends.append(s)
    by_ends = _counting_sort(hi, by_ends, n_vertices)
    by_ends = _counting_sort(lo, by_ends, n_vertices)
    var run_of_side = List[Int](length=n_sides, fill=0)
    var run_start = List[Int]()
    for i in range(n_sides):
        var s = by_ends[i]
        if i == 0 or lo[s] != lo[by_ends[i - 1]] or hi[s] != hi[by_ends[i - 1]]:
            run_start.append(i)
        run_of_side[s] = len(run_start) - 1
    var n_edges = len(run_start)
    run_start.append(n_sides)
    # edge e's sides are by_ends[edge_start[e] : edge_start[e + 1]]
    var edge_of_run = List[Int](length=n_edges, fill=-1)
    var side_edge = List[Int](capacity=n_sides)
    var edge_start = List[Int](capacity=n_edges + 1)
    var edge_end = List[Int](capacity=n_edges)
    for s in range(n_sides):
        var r = run_of_side[s]
        if edge_of_run[r] < 0:
            edge_of_run[r] = len(edge_start)
            edge_start.append(run_start[r])
            edge_end.append(run_start[r + 1])
        side_edge.append(edge_of_run[r])

    # == Lengths, from the first side's direction, then mollified
    var lengths = List[Float64](capacity=n_edges)
    for e in range(n_edges):
        var s0 = by_ends[edge_start[e]]
        lengths.append(
            (positions[corners[_next_side(s0)]] - positions[corners[s0]]).norm()
        )
    if relative_mollification_factor > 0.0:
        var total = 0.0
        for e in range(n_edges):
            total += lengths[e]
        var delta = total / Float64(n_edges) * relative_mollification_factor
        var eps = 0.0
        for f in range(n_faces):
            for k in range(3):
                var l_a = lengths[side_edge[3 * f + k]]
                var l_b = lengths[side_edge[3 * f + (k + 1) % 3]]
                var l_c = lengths[side_edge[3 * f + (k + 2) % 3]]
                eps = max(eps, l_c - l_a - l_b + delta)
        for e in range(n_edges):
            lengths[e] += eps

    # == The cover's faces: fronts as given, then backs reversed. The back
    # of [a, b, c] is [b, a, c]: its sides 0, 1, 2 copy the front's sides
    # 0, 2, 1 (geometry-central's invertOrientation keeps each halfedge
    # and reverses the face). Cover side 3f + k is face f's side k.
    var n_cover = 2 * n_sides
    var back_side: List[Int] = [0, 2, 1]
    var cover_vertex = List[Int](capacity=n_cover)
    for s in range(n_sides):
        cover_vertex.append(corners[s])
    for f in range(n_faces):
        cover_vertex.append(corners[3 * f + 1])
        cover_vertex.append(corners[3 * f])
        cover_vertex.append(corners[3 * f + 2])
    var twin = List[Int](length=n_cover, fill=-1)

    # == Around each edge, glue each face's side against the edge (its
    # "orientation" false) to the next face's side along it
    var order = List[Int]()
    var angles = List[Float64]()
    for e in range(n_edges):
        var e0 = edge_start[e]
        var k_faces = edge_end[e] - e0
        var first = by_ends[e0]
        order.clear()
        # geometry-central's sibling cycle: the first, then latest first
        order.append(first)
        for i in range(k_faces - 1, 0, -1):
            order.append(by_ends[e0 + i])
        if sort_by_angle and k_faces > 1:
            var p_tail = positions[corners[first]]
            var p_tip = positions[corners[_next_side(first)]]
            var basis = (p_tip - p_tail).build_tangent_basis()
            angles.clear()
            for s in order:
                var third = corners[_prev_side(s)]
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
        var first_tail = corners[first]
        for i in range(k_faces):
            var s = order[i]
            var n = order[(i + 1) % k_faces]
            # x: the copy of s against the edge's direction; y: the copy
            # of n along it
            var x: Int
            if corners[s] == first_tail:
                x = n_sides + 3 * (s // 3) + back_side[s % 3]
            else:
                x = s
            var y: Int
            if corners[n] == first_tail:
                y = n
            else:
                y = n_sides + 3 * (n // 3) + back_side[n % 3]
            twin[x] = y
            twin[y] = x

    # == Give each fan of triangles at a vertex its own vertex: the sides
    # out of a vertex in one fan are an orbit of turning around it (a
    # side's previous side, then its twin). Orbits get vertices in the
    # order they are first met; the first fan of a soup vertex keeps it.
    var parents = List[Int](capacity=n_vertices)
    for v in range(n_vertices):
        parents.append(v)
    var base_used = List[Bool](length=n_vertices, fill=False)
    var split_vertex = List[Int](length=n_cover, fill=-1)
    for c in range(n_cover):
        if split_vertex[c] >= 0:
            continue
        var v = cover_vertex[c]
        var target: Int
        if not base_used[v]:
            base_used[v] = True
            target = v
        else:
            target = len(parents)
            parents.append(v)
        var cur = c
        while True:
            split_vertex[cur] = target
            cur = twin[_prev_side(cur)]
            if cur == c:
                break

    # == The mesh, from flat arrays. It numbers edges in the order their
    # first side is met, reading the sides in order (halfedge 2e is that
    # side), so each cover side's edge, and its soup side, is known here
    var mesh_edge_side = List[Int](capacity=n_cover // 2)
    for c in range(n_cover):
        if twin[c] > c:
            var f = c // 3
            var soup_side = (
                c if f < n_faces else 3 * (f - n_faces) + back_side[c % 3]
            )
            mesh_edge_side.append(soup_side)
    var face_start = List[Int](capacity=2 * n_faces + 1)
    for f in range(2 * n_faces + 1):
        face_start.append(3 * f)
    var mesh = ManifoldSurfaceMesh(
        _face_start=face_start^,
        _slot_vertex=split_vertex^,
        _slot_twin=twin^,
    )
    var edge_length_values = List[Float64](capacity=len(mesh_edge_side))
    for side in mesh_edge_side:
        edge_length_values.append(lengths[side_edge[side]])
    var edge_lengths = EdgeData[Float64](mesh, edge_length_values^, 0.0)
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
