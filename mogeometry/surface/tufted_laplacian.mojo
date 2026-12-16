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
cover has every triangle twice). The cover is built in parallel (each
step's chunks writing their own entries, counted first where a step
numbers things in order), and is the serial loops' cover bit for bit.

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
from molina.parallel import chunk_scratch, num_chunks, parallel_ranges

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
from mogeometry.utilities.parallel_utilities import (
    exclusive_scan,
    imm_ptr,
    mut_ptr,
)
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

        It is `fold()` of the cover's lumped mass matrix, built from the
        cover's dual areas without that matrix: each soup vertex's are
        summed in cover vertex order, as `fold()` sums them, so the two
        agree bit for bit (a soup vertex in no triangle has no entry in
        either).

        Returns:
            The diagonal mass matrix.

        Raises:
            Error: If the dual areas cannot be computed, or a vertex
                parent is out of range.
        """
        self.geometry.require[Quantity.VERTEX_DUAL_AREAS]()
        ref mesh = self.geometry.mesh()
        ref dual = self.geometry.vertex_dual_areas()
        if mesh.n_vertices() != len(self.vertex_parents):
            raise Error(
                "TuftedCover.vertex_lumped_mass_matrix: a parent is needed"
                " for every vertex"
            )
        var n_in = self.n_input_vertices
        # -0 + x is x, bit for bit, so each sum starts at its first term
        var sums = List[Float64](length=n_in, fill=-0.0)
        var covered = List[Bool](length=n_in, fill=False)
        var n_covered = 0
        for v in mesh.vertices():
            var p = self.vertex_parents[v.index()]
            if p < 0 or p >= n_in:
                raise Error(
                    "TuftedCover.vertex_lumped_mass_matrix: a vertex parent"
                    " is out of range"
                )
            sums[p] += dual[v]
            if not covered[p]:
                covered[p] = True
                n_covered += 1
        self.geometry.unrequire[Quantity.VERTEX_DUAL_AREAS]()
        if n_covered == n_in:
            return CSRMatrix(diagonal=sums^)
        var out = CSRMatrix(n_in, n_in)
        out.indices = List[Int](capacity=n_covered)
        out.data = List[Float64](capacity=n_covered)
        for p in range(n_in):
            if covered[p]:
                out.indices.append(p)
                out.data.append(sums[p])
            out.indptr[p + 1] = len(out.indices)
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


comptime _PARALLEL_SIDES = 32_768
"""The cover's loops over fewer sides (or edges) run serially; each step is
the serial loop's, chunk by chunk, so the cover is the same."""

comptime _PARALLEL_VERTICES = 2_048
"""The cover's loops over fewer vertices run serially."""


struct _Groups(Movable):
    """Indices grouped by a key: group `k` is `order[start[k] :
    start[k + 1]]`, in increasing order."""

    var order: List[Int]
    """The indices, group by group."""
    var start: List[Int]
    """Where each group starts in `order`, then its length."""

    def __init__(out self, var order: List[Int], var start: List[Int]):
        self.order = order^
        self.start = start^


def _group_by_key(keys: List[Int], n_keys: Int) -> _Groups:
    """Returns the indices of `keys` grouped by their values, each in
    `0 .. n_keys - 1`: a stable counting sort, each chunk counting and
    placing its own indices."""
    var n = len(keys)
    var chunks = max(1, num_chunks(n, _PARALLEL_SIDES))
    var counts = List[Int](unsafe_uninit_length=chunks * n_keys)
    var start = List[Int](unsafe_uninit_length=n_keys + 1)
    var order = List[Int](unsafe_uninit_length=n)
    var kp = imm_ptr(keys)
    var cp = mut_ptr(counts)
    var sp = mut_ptr(start)
    var op = mut_ptr(order)

    def count(chunk: Int, lo: Int, hi: Int) {kp, cp, n_keys}:
        var row = chunk * n_keys
        for k in range(n_keys):
            cp[unsafe_offset=row + k] = 0
        for i in range(lo, hi):
            cp[unsafe_offset=row + kp[unsafe_offset=i]] += 1

    def totals(chunk: Int, lo: Int, hi: Int) {cp, sp, chunks, n_keys, n}:
        for k in range(lo, hi):
            var total = 0
            if n > 0:
                for c in range(chunks):
                    total += cp[unsafe_offset=c * n_keys + k]
            sp[unsafe_offset=k] = total

    def offsets(chunk: Int, lo: Int, hi: Int) {cp, sp, chunks, n_keys}:
        for k in range(lo, hi):
            var at = sp[unsafe_offset=k]
            for c in range(chunks):
                var here = cp[unsafe_offset=c * n_keys + k]
                cp[unsafe_offset=c * n_keys + k] = at
                at += here

    def place(chunk: Int, lo: Int, hi: Int) {kp, cp, op, n_keys}:
        var row = chunk * n_keys
        for i in range(lo, hi):
            var at = row + kp[unsafe_offset=i]
            op[unsafe_offset=cp[unsafe_offset=at]] = i
            cp[unsafe_offset=at] += 1

    parallel_ranges(n, _PARALLEL_SIDES, count)
    parallel_ranges(n_keys, _PARALLEL_SIDES, totals)
    start[n_keys] = 0
    _ = exclusive_scan(start)
    if n > 0:
        parallel_ranges(n_keys, _PARALLEL_SIDES, offsets)
        parallel_ranges(n, _PARALLEL_SIDES, place)
    _ = counts^  # read through pointers
    return _Groups(order^, start^)


def _check_soup_serial(corners: List[Int], positions: List[Vector3]) raises:
    """Raises `build_intrinsic_tufted_cover_flat`'s error for a bad soup, in
    the order the checks are documented (the parallel checks rerun
    serially for the message)."""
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
    var cp = imm_ptr(corners)
    var pp = imm_ptr(positions)

    # Every step runs in parallel, each chunk writing its own entries
    # (counts first where a later step numbers things in order), so the
    # cover is the one the serial loops built, bit for bit.

    # == Check the triangles; the number of vertices
    var n_face_chunks = max(1, num_chunks(n_faces, _PARALLEL_SIDES))
    var chunk_max = List[Int](length=n_face_chunks, fill=-1)
    var cmp = mut_ptr(chunk_max)

    def check(chunk: Int, lo: Int, hi: Int) {cp, cmp}:
        var largest = 0
        for f in range(lo, hi):
            var a = cp[unsafe_offset=3 * f]
            var b = cp[unsafe_offset=3 * f + 1]
            var c = cp[unsafe_offset=3 * f + 2]
            if a < 0 or b < 0 or c < 0 or a == b or b == c or c == a:
                return  # the chunk's entry stays -1
            largest = max(largest, max(a, max(b, c)))
        cmp[unsafe_offset=chunk] = largest

    parallel_ranges(n_faces, _PARALLEL_SIDES, check)
    var n_vertices = 0
    for c in range(n_face_chunks):
        if chunk_max[c] < 0 and n_faces > 0:
            _check_soup_serial(corners, positions)
            raise Error("build_intrinsic_tufted_cover: invalid triangles")
        n_vertices = max(n_vertices, chunk_max[c] + 1)
    if len(positions) < n_vertices:
        _check_soup_serial(corners, positions)

    # == The soup's edges: the sides grouped by their lower end, then by
    # their upper end (stably, so each edge's sides are in increasing
    # order), numbered as their first side comes
    var lo_end = List[Int](unsafe_uninit_length=n_sides)
    var hi_end = List[Int](unsafe_uninit_length=n_sides)
    var lop = mut_ptr(lo_end)
    var hip = mut_ptr(hi_end)

    def ends(chunk: Int, lo: Int, hi: Int) {cp, lop, hip}:
        for s in range(lo, hi):
            var a = cp[unsafe_offset=s]
            var b = cp[unsafe_offset=_next_side(s)]
            lop[unsafe_offset=s] = min(a, b)
            hip[unsafe_offset=s] = max(a, b)

    parallel_ranges(n_sides, _PARALLEL_SIDES, ends)
    var by_lo = _group_by_key(lo_end, n_vertices)
    # by_ends: each lower end's sides, grouped by upper end in the order
    # the upper ends first come; first_of: each side's edge's first side;
    # at an edge's first side, where its sides start in by_ends and how
    # many there are
    var by_ends = List[Int](unsafe_uninit_length=n_sides)
    var first_of = List[Int](unsafe_uninit_length=n_sides)
    var run_start = List[Int](unsafe_uninit_length=n_sides)
    var run_length = List[Int](unsafe_uninit_length=n_sides)
    var blo = imm_ptr(by_lo.order)
    var bst = imm_ptr(by_lo.start)
    var hii = imm_ptr(hi_end)
    var bep = mut_ptr(by_ends)
    var fop = mut_ptr(first_of)
    var rsp = mut_ptr(run_start)
    var rlp = mut_ptr(run_length)

    def group_by_upper(
        chunk: Int, lo: Int, hi: Int
    ) {blo, bst, hii, bep, fop, rsp, rlp, n_vertices}:
        var group_of_upper = chunk_scratch(n_vertices, -1)
        var group_first = List[Int]()
        var group_at = List[Int]()
        var group_of = List[Int]()
        for v in range(lo, hi):
            var b0 = bst[unsafe_offset=v]
            var b1 = bst[unsafe_offset=v + 1]
            group_first.clear()
            group_at.clear()
            group_of.clear()
            for i in range(b0, b1):
                var s = blo[unsafe_offset=i]
                var u = hii[unsafe_offset=s]
                var g = group_of_upper[u]
                if g < 0:
                    g = len(group_first)
                    group_of_upper[u] = g
                    group_first.append(s)
                    group_at.append(0)
                group_at[g] += 1
                group_of.append(g)
            var at = b0
            for g in range(len(group_first)):
                var here = group_at[g]
                rsp[unsafe_offset=group_first[g]] = at
                rlp[unsafe_offset=group_first[g]] = here
                group_at[g] = at
                at += here
            for i in range(b0, b1):
                var s = blo[unsafe_offset=i]
                var g = group_of[i - b0]
                bep[unsafe_offset=group_at[g]] = s
                group_at[g] += 1
                fop[unsafe_offset=s] = group_first[g]
                group_of_upper[hii[unsafe_offset=s]] = -1

    parallel_ranges(n_vertices, _PARALLEL_VERTICES, group_by_upper)
    _ = by_lo^
    _ = hi_end^
    _ = lo_end^

    var n_side_chunks = max(1, num_chunks(n_sides, _PARALLEL_SIDES))
    var firsts = List[Int](length=n_side_chunks, fill=0)
    var fsp = mut_ptr(firsts)
    var foi = imm_ptr(first_of)

    def count_edges(chunk: Int, lo: Int, hi: Int) {foi, fsp}:
        var count = 0
        for s in range(lo, hi):
            if foi[unsafe_offset=s] == s:
                count += 1
        fsp[unsafe_offset=chunk] = count

    parallel_ranges(n_sides, _PARALLEL_SIDES, count_edges)
    var n_edges = exclusive_scan(firsts)
    var edge_of_first = List[Int](unsafe_uninit_length=n_sides)
    var edge_start = List[Int](unsafe_uninit_length=n_edges)
    var edge_end = List[Int](unsafe_uninit_length=n_edges)
    var eofp = mut_ptr(edge_of_first)
    var esp = mut_ptr(edge_start)
    var eep = mut_ptr(edge_end)
    var fsi = imm_ptr(firsts)
    var rsi = imm_ptr(run_start)
    var rli = imm_ptr(run_length)

    def number_edges(
        chunk: Int, lo: Int, hi: Int
    ) {foi, fsi, rsi, rli, eofp, esp, eep}:
        var e = fsi[unsafe_offset=chunk]
        for s in range(lo, hi):
            if foi[unsafe_offset=s] == s:
                eofp[unsafe_offset=s] = e
                var at = rsi[unsafe_offset=s]
                esp[unsafe_offset=e] = at
                eep[unsafe_offset=e] = at + rli[unsafe_offset=s]
                e += 1

    parallel_ranges(n_sides, _PARALLEL_SIDES, number_edges)
    var side_edge = List[Int](unsafe_uninit_length=n_sides)
    var sep = mut_ptr(side_edge)
    var eofi = imm_ptr(edge_of_first)

    def edges_of_sides(chunk: Int, lo: Int, hi: Int) {foi, eofi, sep}:
        for s in range(lo, hi):
            sep[unsafe_offset=s] = eofi[unsafe_offset=foi[unsafe_offset=s]]

    parallel_ranges(n_sides, _PARALLEL_SIDES, edges_of_sides)
    _ = first_of^
    _ = edge_of_first^
    _ = run_start^
    _ = run_length^
    _ = firsts^

    # == Lengths, from the first side's direction, then mollified
    var lengths = List[Float64](unsafe_uninit_length=n_edges)
    var lp = mut_ptr(lengths)
    var bei = imm_ptr(by_ends)
    var esi = imm_ptr(edge_start)

    def soup_lengths(chunk: Int, lo: Int, hi: Int) {cp, pp, bei, esi, lp}:
        for e in range(lo, hi):
            var s0 = bei[unsafe_offset=esi[unsafe_offset=e]]
            lp[unsafe_offset=e] = (
                pp[unsafe_offset=cp[unsafe_offset=_next_side(s0)]]
                - pp[unsafe_offset=cp[unsafe_offset=s0]]
            ).norm()

    parallel_ranges(n_edges, _PARALLEL_SIDES, soup_lengths)
    if relative_mollification_factor > 0.0:
        var total = 0.0
        for e in range(n_edges):
            total += lengths[e]
        var delta = total / Float64(n_edges) * relative_mollification_factor
        var chunk_eps = List[Float64](length=n_face_chunks, fill=0.0)
        var cep = mut_ptr(chunk_eps)
        var sei = imm_ptr(side_edge)
        var li = imm_ptr(lengths)

        def violations(chunk: Int, lo: Int, hi: Int) {sei, li, cep, delta}:
            var eps = 0.0
            for f in range(lo, hi):
                for k in range(3):
                    var l_a = li[unsafe_offset=sei[unsafe_offset=3 * f + k]]
                    var l_b = li[
                        unsafe_offset=sei[unsafe_offset=3 * f + (k + 1) % 3]
                    ]
                    var l_c = li[
                        unsafe_offset=sei[unsafe_offset=3 * f + (k + 2) % 3]
                    ]
                    eps = max(eps, l_c - l_a - l_b + delta)
            cep[unsafe_offset=chunk] = eps

        parallel_ranges(n_faces, _PARALLEL_SIDES, violations)
        var eps = 0.0
        for c in range(n_face_chunks):
            eps = max(eps, chunk_eps[c])

        def mollify(chunk: Int, lo: Int, hi: Int) {lp, eps}:
            for e in range(lo, hi):
                lp[unsafe_offset=e] += eps

        parallel_ranges(n_edges, _PARALLEL_SIDES, mollify)

    # == The cover's faces: fronts as given, then backs reversed. The back
    # of [a, b, c] is [b, a, c]: its sides 0, 1, 2 copy the front's sides
    # 0, 2, 1 (geometry-central's invertOrientation keeps each halfedge
    # and reverses the face). Cover side 3f + k is face f's side k.
    var n_cover = 2 * n_sides
    var cover_vertex = List[Int](unsafe_uninit_length=n_cover)
    var cvp = mut_ptr(cover_vertex)

    def cover_faces(chunk: Int, lo: Int, hi: Int) {cp, cvp, n_sides}:
        for f in range(lo, hi):
            var a = cp[unsafe_offset=3 * f]
            var b = cp[unsafe_offset=3 * f + 1]
            var c = cp[unsafe_offset=3 * f + 2]
            cvp[unsafe_offset=3 * f] = a
            cvp[unsafe_offset=3 * f + 1] = b
            cvp[unsafe_offset=3 * f + 2] = c
            cvp[unsafe_offset=n_sides + 3 * f] = b
            cvp[unsafe_offset=n_sides + 3 * f + 1] = a
            cvp[unsafe_offset=n_sides + 3 * f + 2] = c

    parallel_ranges(n_faces, _PARALLEL_SIDES, cover_faces)

    # == Around each edge, glue each face's side against the edge (its
    # "orientation" false) to the next face's side along it
    var twin = List[Int](unsafe_uninit_length=n_cover)
    var tp = mut_ptr(twin)
    var eei = imm_ptr(edge_end)

    def glue(
        chunk: Int, lo: Int, hi: Int
    ) {cp, pp, bei, esi, eei, tp, n_sides, sort_by_angle}:
        var order = List[Int]()
        var angles = List[Float64]()
        for e in range(lo, hi):
            var e0 = esi[unsafe_offset=e]
            var k_faces = eei[unsafe_offset=e] - e0
            var first = bei[unsafe_offset=e0]
            order.clear()
            # geometry-central's sibling cycle: the first, then latest first
            order.append(first)
            for i in range(k_faces - 1, 0, -1):
                order.append(bei[unsafe_offset=e0 + i])
            if sort_by_angle and k_faces > 1:
                var p_tail = pp[unsafe_offset=cp[unsafe_offset=first]]
                var p_tip = pp[
                    unsafe_offset=cp[unsafe_offset=_next_side(first)]
                ]
                var basis = (p_tip - p_tail).build_tangent_basis()
                angles.clear()
                for s in order:
                    var third = cp[unsafe_offset=_prev_side(s)]
                    var out = (pp[unsafe_offset=third] - p_tail).unit()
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
            var first_tail = cp[unsafe_offset=first]
            for i in range(k_faces):
                var s = order[i]
                var n = order[(i + 1) % k_faces]
                # x: the copy of s against the edge's direction; y: the copy
                # of n along it
                var x: Int
                if cp[unsafe_offset=s] == first_tail:
                    x = n_sides + 3 * (s // 3) + _back_side(s % 3)
                else:
                    x = s
                var y: Int
                if cp[unsafe_offset=n] == first_tail:
                    y = n
                else:
                    y = n_sides + 3 * (n // 3) + _back_side(n % 3)
                tp[unsafe_offset=x] = y
                tp[unsafe_offset=y] = x

    parallel_ranges(n_edges, _PARALLEL_SIDES, glue)
    _ = by_ends^
    _ = edge_start^
    _ = edge_end^

    # == Give each fan of triangles at a vertex its own vertex: the sides
    # out of a vertex in one fan are an orbit of turning around it (a
    # side's previous side, then its twin). Orbits get vertices in the
    # order they are first met (at their smallest side); the first fan of a
    # soup vertex keeps it. Each vertex's orbits are found from its own
    # sides, then the new vertices numbered in order.
    var by_tail = _group_by_key(cover_vertex, n_vertices)
    for v in range(n_vertices):
        if by_tail.start[v + 1] == by_tail.start[v]:
            raise Error(
                String("build_intrinsic_tufted_cover: unreferenced vertex ", v)
            )
    var orbit_min = List[Int](unsafe_uninit_length=n_cover)
    var is_new = List[Bool](unsafe_uninit_length=n_cover)
    var omp = mut_ptr(orbit_min)
    var inp = mut_ptr(is_new)
    var bto = imm_ptr(by_tail.order)
    var bts = imm_ptr(by_tail.start)
    var ti = imm_ptr(twin)

    def find_orbits(chunk: Int, lo: Int, hi: Int) {bto, bts, ti, omp, inp}:
        for v in range(lo, hi):
            var b0 = bts[unsafe_offset=v]
            var b1 = bts[unsafe_offset=v + 1]
            for i in range(b0, b1):
                var c = bto[unsafe_offset=i]
                omp[unsafe_offset=c] = -1
                inp[unsafe_offset=c] = False
            for i in range(b0, b1):
                var c = bto[unsafe_offset=i]
                if omp[unsafe_offset=c] >= 0:
                    continue
                inp[unsafe_offset=c] = i > b0  # not the vertex's first fan
                var cur = c
                while True:
                    omp[unsafe_offset=cur] = c
                    cur = ti[unsafe_offset=_prev_side(cur)]
                    if cur == c:
                        break

    parallel_ranges(n_vertices, _PARALLEL_VERTICES, find_orbits)
    _ = by_tail^
    var n_cover_chunks = max(1, num_chunks(n_cover, _PARALLEL_SIDES))
    var new_vertices = List[Int](length=n_cover_chunks, fill=0)
    var nvp = mut_ptr(new_vertices)
    var ini = imm_ptr(is_new)

    def count_new(chunk: Int, lo: Int, hi: Int) {ini, nvp}:
        var count = 0
        for c in range(lo, hi):
            if ini[unsafe_offset=c]:
                count += 1
        nvp[unsafe_offset=chunk] = count

    parallel_ranges(n_cover, _PARALLEL_SIDES, count_new)
    var n_split = exclusive_scan(new_vertices)
    var parents = List[Int](unsafe_uninit_length=n_vertices + n_split)
    var orbit_vertex = List[Int](unsafe_uninit_length=n_cover)
    var pap = mut_ptr(parents)
    var ovp = mut_ptr(orbit_vertex)
    var nvi = imm_ptr(new_vertices)
    var omi = imm_ptr(orbit_min)
    var cvi = imm_ptr(cover_vertex)

    def number_vertices(
        chunk: Int, lo: Int, hi: Int
    ) {ini, nvi, omi, cvi, pap, ovp, n_vertices}:
        var next = n_vertices + nvi[unsafe_offset=chunk]
        for c in range(lo, hi):
            if omi[unsafe_offset=c] != c:
                continue
            var v = cvi[unsafe_offset=c]
            if ini[unsafe_offset=c]:
                pap[unsafe_offset=next] = v
                ovp[unsafe_offset=c] = next
                next += 1
            else:
                ovp[unsafe_offset=c] = v

    def soup_parents(chunk: Int, lo: Int, hi: Int) {pap}:
        for v in range(lo, hi):
            pap[unsafe_offset=v] = v

    parallel_ranges(n_cover, _PARALLEL_SIDES, number_vertices)
    parallel_ranges(n_vertices, _PARALLEL_VERTICES, soup_parents)
    var split_vertex = List[Int](unsafe_uninit_length=n_cover)
    var svp = mut_ptr(split_vertex)
    var ovi = imm_ptr(orbit_vertex)

    def split(chunk: Int, lo: Int, hi: Int) {omi, ovi, svp}:
        for c in range(lo, hi):
            svp[unsafe_offset=c] = ovi[unsafe_offset=omi[unsafe_offset=c]]

    parallel_ranges(n_cover, _PARALLEL_SIDES, split)
    _ = orbit_min^
    _ = is_new^
    _ = new_vertices^
    _ = orbit_vertex^
    _ = cover_vertex^

    # == The mesh, from flat arrays. It numbers edges in the order their
    # first side is met, reading the sides in order (halfedge 2e is that
    # side), so each cover side's edge, and its soup side, is known here
    var mesh_edges = List[Int](length=n_cover_chunks, fill=0)
    var mep = mut_ptr(mesh_edges)

    def count_mesh_edges(chunk: Int, lo: Int, hi: Int) {ti, mep}:
        var count = 0
        for c in range(lo, hi):
            if ti[unsafe_offset=c] > c:
                count += 1
        mep[unsafe_offset=chunk] = count

    parallel_ranges(n_cover, _PARALLEL_SIDES, count_mesh_edges)
    var n_mesh_edges = exclusive_scan(mesh_edges)
    var edge_length_values = List[Float64](unsafe_uninit_length=n_mesh_edges)
    var elp = mut_ptr(edge_length_values)
    var mei = imm_ptr(mesh_edges)
    var sei = imm_ptr(side_edge)
    var li = imm_ptr(lengths)

    def mesh_edge_lengths(
        chunk: Int, lo: Int, hi: Int
    ) {ti, mei, sei, li, elp, n_faces}:
        var at = mei[unsafe_offset=chunk]
        for c in range(lo, hi):
            if ti[unsafe_offset=c] > c:
                var f = c // 3
                var soup_side = c if f < n_faces else 3 * (
                    f - n_faces
                ) + _back_side(c % 3)
                elp[unsafe_offset=at] = li[
                    unsafe_offset=sei[unsafe_offset=soup_side]
                ]
                at += 1

    parallel_ranges(n_cover, _PARALLEL_SIDES, mesh_edge_lengths)
    _ = mesh_edges^
    _ = side_edge^
    _ = lengths^
    var face_start = List[Int](unsafe_uninit_length=2 * n_faces + 1)
    for f in range(2 * n_faces + 1):
        face_start[f] = 3 * f
    var mesh = ManifoldSurfaceMesh(
        _face_start=face_start^,
        _slot_vertex=split_vertex^,
        _slot_twin=twin^,
    )
    var edge_lengths = EdgeData[Float64](mesh, edge_length_values^, 0.0)
    _ = flip_to_delaunay(mesh, edge_lengths)
    return TuftedCover(
        EdgeLengthGeometry(mesh^, edge_lengths^), parents^, n_vertices
    )


@always_inline
def _back_side(k: Int) -> Int:
    """Returns which side of a back face copies side `k` of its front (the
    back of `[a, b, c]` is `[b, a, c]`: sides 0, 1, 2 copy 0, 2, 1)."""
    return k if k == 0 else 3 - k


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
