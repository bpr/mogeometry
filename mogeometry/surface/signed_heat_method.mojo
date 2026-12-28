# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# signed_heat_method.h and src/surface/signed_heat_method.cpp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Computes the signed and unsigned geodesic distance to curves and
points by the signed heat method.

The method is Feng and Crane's ("A Heat Method for Generalized Signed
Distance", 2024): the signed distance to curves on a surface (positive
on their left, negative on their right), and the unsigned distance to
curves and points, by diffusing the curves' normals as tangent vectors
for a short time, normalizing them, and integrating. A
`SignedHeatSolver` answers the queries; `SignedHeatOptions` says how it
integrates, and `Curve` holds a source curve.

The normals live on edges (Crouzeix-Raviart vectors, one complex number
per edge midpoint) and diffuse under `M + t L` for the Crouzeix-Raviart
mass `M` and connection Laplacian `L`, `t` the time coefficient times
the square of half the mean edge length (`SparseCholesky` if every edge
is Delaunay, else `SparseLU`). The diffused field, normalized in each
face, is integrated by a Poisson solve with the cotan Laplacian, with
the level set of the sources held as the options say
(`SignedHeatOptions.level_set_constraint`):

- `ZERO_SET` (the default): the distance is the same everywhere on the
  sources (pinned to zero at source vertices, when all the sources are
  vertices).
- `MULTIPLE`: the distance is the same along each curve, but may differ
  between curves.
- `NONE`: no constraint.

A positive `soft_level_set_weight` makes the constraints a penalty of
that weight instead; `preserve_source_normals` keeps the diffused field
normal to the curves (a constrained solve, by `SparseLU`). The result is
shifted so that its mean along the curves is zero (with points only:
its minimum).

Signed curves may pass through faces (nodes at vertices, on edges, or in
faces; consecutive nodes in one face); a curve whose consecutive nodes
share no face is split there. Unsigned curves run along edges (vertex
nodes); point sources are vertices.

*Differences from geometry-central:* queries take the geometry the
solver was built from (as the other solvers'; AGENTS.md, Architecture).
Where geometry-central's systems are singular (the Laplacian's constant
null space: the plain Poisson solve, the level-set solves, a component
with no source vertex), it hands them to a factorization whose last
pivot is roundoff; here one vertex per component (per group of
components the constraints tie together) is held at zero after the
right-hand side is projected onto the range, which changes only a
constant that the final shift removes. These raise instead of giving
undefined behavior: no sources, a curve of fewer than two nodes,
consecutive nodes that coincide, an unsigned curve's nodes not joined
by edges or its endpoint on the boundary (or an edge of it on the
boundary: its boundary side is skipped), point sources on edges or in
faces (as geometry-central), and curves with no segment in a face.

Examples:

```mojo
var solver = SignedHeatSolver(geom)
var loop: List[SurfacePoint] = [SurfacePoint(a), SurfacePoint(b), ...]
var phi = solver.compute_distance(geom, [Curve(loop^)])  # signed
var d = solver.compute_distance(geom, [SurfacePoint(v)])  # unsigned
```
"""

from std.math import hypot
from std.os import abort

from molina import (
    CSRMatrix,
    RealArray,
    SparseLU,
    real_vector,
)

from mogeometry.errors import GeometryError
from mogeometry.surface.barycentric_vector import BarycentricVector
from mogeometry.surface.base_geometry_interface import Quantity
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
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.surface_point import (
    SurfacePoint,
    SurfacePointType,
    _check_point,
    shared_edge,
    shared_face,
)
from mogeometry.surface.vector_heat_method import _Poisson, _vertex_components
from mogeometry.utilities.disjoint_sets import DisjointSets
from mogeometry.utilities.linear_algebra_utilities import (
    CholeskyOrLU,
    complexify,
)
from mogeometry.utilities.utilities import PI
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


# ===----------------------------------------------------------------------=== #
# Options and curves
# ===----------------------------------------------------------------------=== #


struct LevelSetConstraint(Equatable, ImplicitlyCopyable, Writable):
    """Selects the level sets of the distance the sources are held to."""

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime NONE = LevelSetConstraint(0)
    """No constraint: a plain Poisson solve."""
    comptime ZERO_SET = LevelSetConstraint(1)
    """All the sources on one level set."""
    comptime MULTIPLE = LevelSetConstraint(2)
    """Each curve on a level set of its own."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _code: UInt8
    """The constraint's code: 0, 1, or 2."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, code: UInt8):
        """Creates a constraint from its code; use the named members
        instead.

        Args:
            code: 0, 1, or 2.
        """
        self._code = code

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __eq__(self, other: Self) -> Bool:
        """Returns whether two constraints are the same.

        Args:
            other: The other constraint.

        Returns:
            True if they are equal.
        """
        return self._code == other._code

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the constraint's name.

        Args:
            writer: The destination.
        """
        match self._code:
            case 0:
                writer.write("none")
            case 1:
                writer.write("zero_set")
            case _:
                writer.write("multiple")


struct SignedHeatOptions(ImplicitlyCopyable, Movable):
    """Holds how `SignedHeatSolver.compute_distance()` integrates
    (geometry-central's `SignedHeatOptions`)."""

    var preserve_source_normals: Bool
    """Whether to constrain the diffused field to stay normal to the
    curves."""
    var level_set_constraint: LevelSetConstraint
    """Which level sets the sources are held to."""
    var soft_level_set_weight: Float64
    """If positive, the level-set constraints become a penalty of this
    weight."""

    def __init__(
        out self,
        *,
        preserve_source_normals: Bool = False,
        level_set_constraint: LevelSetConstraint = LevelSetConstraint.ZERO_SET,
        soft_level_set_weight: Float64 = -1.0,
    ):
        """Creates the options (geometry-central's defaults by default).

        Args:
            preserve_source_normals: Whether to keep the field normal to
                the curves (defaults to False).
            level_set_constraint: Which level sets the sources are held
                to (defaults to `ZERO_SET`).
            soft_level_set_weight: A penalty weight for the constraints,
                or negative for exact constraints (defaults to -1).
        """
        self.preserve_source_normals = preserve_source_normals
        self.level_set_constraint = level_set_constraint
        self.soft_level_set_weight = soft_level_set_weight


struct Curve(Copyable, Movable):
    """Represents a curve on the surface: a polyline of points
    (geometry-central's `Curve`).

    The curve is closed if its last node is its first.
    """

    var nodes: List[SurfacePoint]
    """The nodes; consecutive nodes share a face (signed curves) or an
    edge (unsigned curves: vertices)."""
    var is_signed: Bool
    """Whether the distance is signed across the curve (positive on its
    left)."""

    def __init__(
        out self, var nodes: List[SurfacePoint], is_signed: Bool = True
    ):
        """Creates a curve.

        Args:
            nodes: The nodes.
            is_signed: Whether the distance is signed across it (defaults
                to True).
        """
        self.nodes = nodes^
        self.is_signed = is_signed


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


def _halfedge_between(
    mesh: ManifoldSurfaceMesh, a: Vertex, b: Vertex
) raises GeometryError -> Halfedge:
    """Returns the halfedge from `a` to `b`, raising if there is
    none."""
    for he in mesh.outgoing_halfedges(a):
        if mesh.tip_vertex(he) == b:
            return he
    raise GeometryError(
        .value,
        (
            t"SignedHeatSolver: the nodes {a} and {b} of an unsigned curve are"
            t" not joined by an edge"
        ),
    )


def _segment(
    mesh: ManifoldSurfaceMesh, a: SurfacePoint, b: SurfacePoint
) raises GeometryError -> BarycentricVector:
    """Returns the vector from `a` to `b`, raising if they coincide."""
    if a == b:
        raise GeometryError(
            .geometry, t"SignedHeatSolver: consecutive nodes coincide at {a}"
        )
    return BarycentricVector.between(mesh, a, b)


def _mid_segment_point(
    mesh: ManifoldSurfaceMesh, a: SurfacePoint, b: SurfacePoint
) raises GeometryError -> SurfacePoint:
    """Returns the midpoint of a segment, as a point in a face it lies
    in."""
    var f = shared_face(mesh, a, b)
    var ca = a.in_face(mesh, f).face_coords
    var cb = b.in_face(mesh, f).face_coords
    return SurfacePoint(f, 0.5 * (ca + cb))


def _scalar_crouzeix_raviart(
    mesh: ManifoldSurfaceMesh, p: SurfacePoint, e: Edge
) raises GeometryError -> Float64:
    """Returns the value at `p` of the Crouzeix-Raviart basis function of
    `e` (1 at its midpoint, -1 at the opposite vertex), or 0 if `p` is not
    in a face of `e`."""
    comptime T = SurfacePointType
    if p.type == T.VERTEX:
        var found = False
        for f in mesh.adjacent_faces(e):
            for v in mesh.adjacent_vertices(f):
                if v == p.vertex:
                    found = True
        if not found:
            return 0.0
        if p.vertex == mesh.first_vertex(e) or p.vertex == mesh.second_vertex(
            e
        ):
            return 1.0
        return -1.0
    if p.type == T.EDGE:
        if p.edge == e:
            return 1.0
        var shared = Face()
        for f in mesh.adjacent_faces(e):
            for ep in mesh.adjacent_edges(f):
                if ep == p.edge:
                    shared = f
        if shared == Face():
            return 0.0
        var c = p.in_face(mesh, shared).face_coords
        var k = 0
        for he in mesh.adjacent_halfedges(shared):
            if mesh.edge(mesh.next(he)) == e:
                return 1.0 - 2.0 * c[k]
            k += 1
        raise GeometryError(.index, "SignedHeatSolver: an edge not in its face")
    var in_face = False
    for f in mesh.adjacent_faces(e):
        if f == p.face:
            in_face = True
    if not in_face:
        return 0.0
    var val = 0.0
    var k = 0
    for he in mesh.adjacent_halfedges(p.face):
        var tail = mesh.vertex(he)
        var vertex_value = 1.0 if (
            tail == mesh.first_vertex(e) or tail == mesh.second_vertex(e)
        ) else -1.0
        val += vertex_value * p.face_coords[k]
        k += 1
    return val


def _put(
    mut rows: List[Int],
    mut cols: List[Int],
    mut vals: List[Float64],
    i: Int,
    j: Int,
    v: Float64,
):
    """Appends the entry `v` at `(i, j)` to triplet lists."""
    rows.append(i)
    cols.append(j)
    vals.append(v)


def _sign(b: Bool) -> Float64:
    """Returns 1 for true, -1 for false."""
    return 1.0 if b else -1.0


def _add(mut x: List[Vector2], i: Int, z: Vector2):
    """Adds `z` to `x[i]`."""
    x[i] = x[i] + z


comptime _IM = Vector2(0.0, 1.0)
"""The imaginary unit, as a complex number."""


# ===----------------------------------------------------------------------=== #
# Grounded Poisson solves
# ===----------------------------------------------------------------------=== #


struct _Constraints(Movable):
    """Holds the rows of a sparse constraint matrix `A` (`A phi = 0`), as
    triplets, by dense vertex index."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var rows: List[Int]
    """The row of each entry."""
    var cols: List[Int]
    """The column (a dense vertex index) of each entry."""
    var vals: List[Float64]
    """The value of each entry."""
    var m: Int
    """The number of rows."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self):
        """Creates an empty constraint matrix."""
        self.rows = List[Int]()
        self.cols = List[Int]()
        self.vals = List[Float64]()
        self.m = 0

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def add(mut self, r: Int, c: Int, v: Float64):
        """Appends the entry `v` at row `r`, column `c`."""
        self.rows.append(r)
        self.cols.append(c)
        self.vals.append(v)


def _groups(
    mesh: ManifoldSurfaceMesh, index: VertexData[Int], a: _Constraints
) raises GeometryError -> List[Int]:
    """Returns the group of each vertex: the connected components,
    merged where a constraint ties them together."""
    var n = mesh.n_vertices()
    var sets = DisjointSets(n)
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        sets.merge(index[mesh.vertex(h)], index[mesh.tip_vertex(h)])
    var first = List[Int](length=a.m, fill=-1)
    for k in range(len(a.rows)):
        var r = a.rows[k]
        if first[r] < 0:
            first[r] = a.cols[k]
        else:
            sets.merge(first[r], a.cols[k])
    var label = List[Int](length=n + 1, fill=-1)
    var group = List[Int](capacity=n)
    var n_groups = 0
    for i in range(n):
        var root = sets.find(i)
        if label[root] < 0:
            label[root] = n_groups
            n_groups += 1
        group.append(label[root])
    return group^


def _ground(
    group: List[Int], b: RealArray
) raises GeometryError -> Tuple[List[Bool], RealArray]:
    """Returns the grounded vertex of each group (its first) and `b`
    projected onto the Laplacian's range (its mean removed per group),
    zero at the grounded vertices."""
    var n = len(group)
    var n_groups = 0
    for g in group:
        n_groups = max(n_groups, g + 1)
    var sums = List[Float64](length=n_groups, fill=0.0)
    var sizes = List[Int](length=n_groups, fill=0)
    var grounded = List[Bool](length=n, fill=False)
    var seen = List[Bool](length=n_groups, fill=False)
    for i in range(n):
        # SAFETY: `b` has an entry per vertex, as `group` does (the caller's
        # contract).
        sums[group[i]] += b.unsafe_get(i)
        sizes[group[i]] += 1
        if not seen[group[i]]:
            seen[group[i]] = True
            grounded[i] = True
    var out = real_vector(n)
    for i in range(n):
        var g = group[i]
        if not grounded[i]:
            # SAFETY: `b` (as above) and `out` have `n` entries.
            out.unsafe_set(i, b.unsafe_get(i) - sums[g] / Float64(sizes[g]))
    return (grounded^, out^)


def _solve_with_constraints(
    laplacian: CSRMatrix,
    rhs: RealArray,
    mesh: ManifoldSurfaceMesh,
    index: VertexData[Int],
    a: _Constraints,
    soft_weight: Float64,
) raises GeometryError -> RealArray:
    """Solves `L phi = rhs` with `A phi = 0` (a saddle system,
    `SparseLU`) or, for `soft_weight >= 0`, `(L + w A^T A) phi = rhs`
    (Cholesky), with one vertex per group grounded."""
    var n = mesh.n_vertices()
    var group = _groups(mesh, index, a)
    var gb = _ground(group, rhs)
    ref grounded = gb[0]
    ref b = gb[1]
    var rows = List[Int]()
    var cols = List[Int]()
    var vals = List[Float64]()
    for i in range(n):
        if grounded[i]:
            rows.append(i)
            cols.append(i)
            vals.append(1.0)
            continue
        for t in range(laplacian.indptr[i], laplacian.indptr[i + 1]):
            var j = laplacian.indices[t]
            if not grounded[j]:
                rows.append(i)
                cols.append(j)
                vals.append(laplacian.data[t])
    if soft_weight < 0:
        for k in range(len(a.rows)):
            var c = a.cols[k]
            if grounded[c]:
                continue
            rows.append(n + a.rows[k])
            cols.append(c)
            vals.append(a.vals[k])
            rows.append(c)
            cols.append(n + a.rows[k])
            vals.append(a.vals[k])
        var size = n + a.m
        var big = real_vector(size)
        for i in range(n):
            # SAFETY: `big` has `n + a.m` entries, and `b` has `n`
            # (`_ground()`).
            big.unsafe_set(i, b.unsafe_get(i))
        var lhs = CSRMatrix.from_coo(size, size, rows, cols, vals)
        var soln = SparseLU(lhs).solve(big)
        var phi = real_vector(n)
        for i in range(n):
            # SAFETY: `phi` has `n` entries, and `soln` has as many as `big`:
            # at least `n`.
            phi.unsafe_set(i, soln.unsafe_get(i))
        return phi^
    # w A^T A, row by row
    var start = 0
    while start < len(a.rows):
        var end = start
        while end < len(a.rows) and a.rows[end] == a.rows[start]:
            end += 1
        for k in range(start, end):
            for l in range(start, end):
                var ck = a.cols[k]
                var cl = a.cols[l]
                if grounded[ck] or grounded[cl]:
                    continue
                rows.append(ck)
                cols.append(cl)
                vals.append(soft_weight * a.vals[k] * a.vals[l])
        start = end
    var lhs = CSRMatrix.from_coo(n, n, rows, cols, vals)
    return CholeskyOrLU(lhs, try_cholesky=True).solve(b)


def _node_entries(
    mesh: ManifoldSurfaceMesh,
    index: VertexData[Int],
    p: SurfacePoint,
    scale: Float64,
    mut a: _Constraints,
    r: Int,
):
    """Adds `scale` times the interpolation weights of `p` at its
    vertices, in row `r`."""
    match p.type:
        case SurfacePointType.VERTEX:
            a.add(r, index[p.vertex], scale)
        case SurfacePointType.EDGE:
            a.add(r, index[mesh.first_vertex(p.edge)], scale * (1.0 - p.t_edge))
            a.add(r, index[mesh.second_vertex(p.edge)], scale * p.t_edge)
        case _:
            var k = 0
            for v in mesh.adjacent_vertices(p.face):
                a.add(r, index[v], scale * p.face_coords[k])
                k += 1


def _level_set_constraints(
    mesh: ManifoldSurfaceMesh,
    index: VertexData[Int],
    curves: List[Curve],
) -> _Constraints:
    """Returns the level-set constraints of curves: one row per node
    after each curve's first (and, if the curve is closed, before its
    last), saying that the distance there equals the distance at the
    first node."""
    var a = _Constraints()
    for curve in curves:
        var n = len(curve.nodes)
        var closed = curve.nodes[0] == curve.nodes[n - 1]
        var upper = n - 1 if closed else n
        for i in range(1, upper):
            # the node's entries, then the first node's (as
            # geometry-central orders them)
            _node_entries(mesh, index, curve.nodes[i], -1.0, a, a.m)
            _node_entries(mesh, index, curve.nodes[0], 1.0, a, a.m)
            a.m += 1
    return a^


# ===----------------------------------------------------------------------=== #
# The solver
# ===----------------------------------------------------------------------=== #


struct SignedHeatSolver(Movable):
    """Computes the signed and unsigned distance to curves and points by
    the signed heat method (geometry-central's `SignedHeatSolver`).

    Its systems are factored on first use and kept for repeated queries.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var short_time: Float64
    """The time heat flows for: the time coefficient times the square of
    half the mean edge length."""
    var mean_node_distance: Float64
    """Half the mean edge length."""
    var _n_vertices: Int
    """The mesh's vertex count, to check the geometry given."""
    var _n_edges: Int
    """The mesh's edge count, to check the geometry given."""
    var _mass: CSRMatrix
    """The Crouzeix-Raviart mass matrix."""
    var _double_mass: List[Float64]
    """Each edge's mass in the real two-block layout: a third of its
    faces' area."""
    var _double_laplacian: Optional[CSRMatrix]
    """The Crouzeix-Raviart connection Laplacian in the real two-block
    layout (parallel parts, then perpendicular), for
    `preserve_source_normals`."""
    var _vector_heat: Optional[CholeskyOrLU]
    """The vector heat system `M + t L`, factored on first use."""
    var _poisson: Optional[_Poisson]
    """The grounded cotan Laplacian, factored on first use, for
    `LevelSetConstraint.NONE`."""
    var _halfedge_vectors_in_vertex: Optional[HalfedgeData[Vector2]]
    """Each halfedge in its tail vertex's tangent basis, computed on first
    use, for unsigned curves."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self, mut geom: Some[IntrinsicGeometry], t_coef: Float64 = 1.0
    ) raises GeometryError:
        """Prepares the solver; the systems are built when first needed.

        Args:
            geom: The geometry of a triangle mesh (its quantities are
                required and unrequired; the solver keeps no reference).
            t_coef: The time step, as a multiple of the squared mean
                distance between edge midpoints (half the mean edge
                length; defaults to 1).

        Raises:
            GeometryError: If a face is not a triangle.
        """
        comptime Q = Quantity
        geom.require[Q.EDGE_LENGTHS]()
        geom.require[Q.CROUZEIX_RAVIART_MASS_MATRIX]()
        geom.require[Q.EDGE_INDICES]()
        geom.require[Q.FACE_AREAS]()
        ref mesh = geom.mesh()
        var mean_edge_length = 0.0
        for e in mesh.edges():
            mean_edge_length += geom.edge_lengths()[e]
        mean_edge_length /= Float64(mesh.n_edges())
        self.mean_node_distance = 0.5 * mean_edge_length
        self.short_time = (
            t_coef * self.mean_node_distance * self.mean_node_distance
        )
        self._n_vertices = mesh.n_vertices()
        self._n_edges = mesh.n_edges()
        self._mass = geom.crouzeix_raviart_mass_matrix().copy()
        self._double_mass = List[Float64](length=self._n_edges, fill=0.0)
        for e in mesh.edges():
            var area = 0.0
            for f in mesh.adjacent_faces(e):
                area += geom.face_areas()[f]
            self._double_mass[geom.edge_indices()[e]] = area / 3.0
        self._double_laplacian = None
        self._vector_heat = None
        self._poisson = None
        self._halfedge_vectors_in_vertex = None
        geom.unrequire[Q.EDGE_LENGTHS]()
        geom.unrequire[Q.CROUZEIX_RAVIART_MASS_MATRIX]()
        geom.unrequire[Q.EDGE_INDICES]()
        geom.unrequire[Q.FACE_AREAS]()

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def set_diffusion_time_coefficient(mut self, t_coef: Float64 = 1.0):
        """Changes the time step; the vector heat system is refactored on
        the next query.

        Args:
            t_coef: The time step, as a multiple of the squared mean
                distance between edge midpoints (defaults to 1).
        """
        self.short_time = (
            t_coef * self.mean_node_distance * self.mean_node_distance
        )
        self._vector_heat = None

    def compute_distance(
        mut self,
        mut geom: Some[IntrinsicGeometry],
        curves: List[Curve],
        points: List[SurfacePoint],
        options: SignedHeatOptions = SignedHeatOptions(),
    ) raises GeometryError -> VertexData[Float64]:
        """Returns the distance to curves and points: signed across the
        signed curves (positive on their left), unsigned elsewhere.

        Args:
            geom: The geometry the solver was built from.
            curves: The curves.
            points: The point sources (vertices).
            options: How to integrate (defaults to geometry-central's
                defaults).

        Returns:
            The distance at each vertex, shifted to mean zero along the
            curves (with no curves: minimum zero).

        Raises:
            GeometryError: If there are no sources, the geometry has another
                number of vertices or edges, a source is malformed (see the
                module doc string), or a source is at an element the mesh does
                not have (out of range or deleted).
        """
        self._check(geom)
        if len(curves) == 0 and len(points) == 0:
            raise GeometryError(
                .value, "SignedHeatSolver.compute_distance: no sources"
            )
        comptime CALLER = "SignedHeatSolver.compute_distance"
        for ref curve in curves:
            for ref node in curve.nodes:
                _check_point(geom.mesh(), node, CALLER)
        for ref p in points:
            _check_point(geom.mesh(), p, CALLER)
        var processed = self._preprocess_curves(geom.mesh(), curves)
        var xt = self._integrate_vector_heat_flow(
            geom, processed, points, options
        )
        return self._integrate_vector_field(
            geom, xt, processed, points, options
        )

    def compute_distance(
        mut self,
        mut geom: Some[IntrinsicGeometry],
        curves: List[Curve],
        options: SignedHeatOptions = SignedHeatOptions(),
    ) raises GeometryError -> VertexData[Float64]:
        """Returns the distance to curves.

        Args:
            geom: The geometry the solver was built from.
            curves: The curves.
            options: How to integrate (defaults to geometry-central's
                defaults).

        Returns:
            The distance at each vertex, shifted to mean zero along the
            curves.

        Raises:
            GeometryError: In the cases the general `compute_distance()` raises.
        """
        return self.compute_distance(
            geom, curves, List[SurfacePoint](), options
        )

    def compute_distance(
        mut self,
        mut geom: Some[IntrinsicGeometry],
        points: List[SurfacePoint],
        options: SignedHeatOptions = SignedHeatOptions(),
    ) raises GeometryError -> VertexData[Float64]:
        """Returns the unsigned distance to points.

        Args:
            geom: The geometry the solver was built from.
            points: The point sources (vertices).
            options: How to integrate (defaults to geometry-central's
                defaults).

        Returns:
            The distance at each vertex, shifted to minimum zero.

        Raises:
            GeometryError: In the cases the general `compute_distance()` raises.
        """
        return self.compute_distance(geom, List[Curve](), points, options)

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _check(self, mut geom: Some[IntrinsicGeometry]) raises GeometryError:
        """Raises unless `geom` has the vertex and edge counts of the
        geometry the solver was built from."""
        ref mesh = geom.mesh()
        if (
            mesh.n_vertices() != self._n_vertices
            or mesh.n_edges() != self._n_edges
        ):
            raise GeometryError(
                .mismatch,
                (
                    t"SignedHeatSolver: built on {self._n_vertices} vertices"
                    t" and {self._n_edges} edges, given a geometry with"
                    t" {mesh.n_vertices()} and {mesh.n_edges()}"
                ),
            )

    def _preprocess_curves(
        self, mesh: ManifoldSurfaceMesh, curves: List[Curve]
    ) raises GeometryError -> List[Curve]:
        """Returns the curves split wherever consecutive nodes share no
        face."""
        var out = List[Curve]()
        for curve in curves:
            var n = len(curve.nodes)
            if n < 2:
                raise GeometryError(
                    .value,
                    (
                        t"SignedHeatSolver: a curve of {n} nodes (at least two"
                        t" are needed)"
                    ),
                )
            var nodes = List[SurfacePoint]()
            for i in range(n - 1):
                var a = curve.nodes[i]
                nodes.append(a)
                if shared_face(mesh, a, curve.nodes[i + 1]) == Face():
                    out.append(Curve(nodes^, curve.is_signed))
                    nodes = List[SurfacePoint]()
            nodes.append(curve.nodes[n - 1])
            out.append(Curve(nodes^, curve.is_signed))
        return out^

    def _ensure_vector_heat(
        mut self, mut geom: Some[IntrinsicGeometry]
    ) raises GeometryError:
        """Builds and factors the vector heat system, unless it is
        already."""
        if self._vector_heat:
            return
        comptime Q = Quantity
        geom.require[Q.CROUZEIX_RAVIART_CONNECTION_LAPLACIAN]()
        var op = complexify(self._mass) + (
            geom.crouzeix_raviart_connection_laplacian() * self.short_time
        )
        geom.unrequire[Q.CROUZEIX_RAVIART_CONNECTION_LAPLACIAN]()
        geom.require[Q.EDGE_COTAN_WEIGHTS]()
        var is_delaunay = True
        for e in geom.mesh().edges():
            if geom.edge_cotan_weights()[e] < -1e-6:
                is_delaunay = False
                break
        geom.unrequire[Q.EDGE_COTAN_WEIGHTS]()
        self._vector_heat = CholeskyOrLU(op, try_cholesky=is_delaunay)

    def _ensure_double_laplacian(
        mut self, mut geom: Some[IntrinsicGeometry]
    ) raises GeometryError:
        """Builds the Crouzeix-Raviart connection Laplacian in the
        two-block layout, unless it is already.

        This is geometry-central's
        `crouzeix_raviart_double_connection_laplacian` (Stein et al.
        2020): parallel parts first, then perpendicular.
        """
        if self._double_laplacian:
            return
        comptime Q = Quantity
        geom.require[Q.EDGE_INDICES]()
        geom.require[Q.EDGE_LENGTHS]()
        geom.require[Q.HALFEDGE_COTAN_WEIGHTS]()
        geom.require[Q.FACE_AREAS]()
        ref mesh = geom.mesh()
        ref index = geom.edge_indices()
        ref lengths = geom.edge_lengths()
        var ne = self._n_edges
        var rows = List[Int]()
        var cols = List[Int]()
        var vals = List[Float64]()

        for f in mesh.faces():
            for he in mesh.adjacent_halfedges(f):
                var he_a = mesh.next(he)
                var he_b = mesh.next(he_a)
                var i = index[mesh.edge(he_a)]
                var j = index[mesh.edge(he_b)]
                var weight = 4.0 * geom.halfedge_cotan_weights()[he]
                var s_ij = (
                    1.0 if mesh.orientation(he_a)
                    == mesh.orientation(he_b) else -1.0
                )
                var l_opp = lengths[mesh.edge(he)]
                var l_a = lengths[mesh.edge(he_b)]
                var l_b = lengths[mesh.edge(he_a)]
                var cos_t = (l_a * l_a + l_b * l_b - l_opp * l_opp) / (
                    2.0 * l_a * l_b
                )
                var sin_t = 2.0 * geom.face_areas()[f] / (l_a * l_b)
                var a = weight * s_ij * cos_t
                var b = weight * s_ij * sin_t
                _put(rows, cols, vals, i, i, weight)
                _put(rows, cols, vals, j, j, weight)
                _put(rows, cols, vals, ne + i, ne + i, weight)
                _put(rows, cols, vals, ne + j, ne + j, weight)
                _put(rows, cols, vals, i, j, a)
                _put(rows, cols, vals, j, i, a)
                _put(rows, cols, vals, ne + i, ne + j, a)
                _put(rows, cols, vals, ne + j, ne + i, a)
                _put(rows, cols, vals, i, ne + j, b)
                _put(rows, cols, vals, ne + j, i, b)
                _put(rows, cols, vals, j, ne + i, -b)
                _put(rows, cols, vals, ne + i, j, -b)
        self._double_laplacian = CSRMatrix.from_coo(
            2 * ne, 2 * ne, rows, cols, vals
        )
        geom.unrequire[Q.EDGE_INDICES]()
        geom.unrequire[Q.EDGE_LENGTHS]()
        geom.unrequire[Q.HALFEDGE_COTAN_WEIGHTS]()
        geom.unrequire[Q.FACE_AREAS]()

    def _ensure_halfedge_vectors_in_vertex(
        mut self, mut geom: Some[IntrinsicGeometry]
    ) raises GeometryError:
        """Computes the halfedge vectors in their tail vertices' bases,
        unless they are already.

        These are geometry-central's solver-local
        `halfedge_vectors_in_vertex`: each outgoing halfedge at the angle
        of the scaled corner angles before it, counterclockwise from the
        vertex's halfedge, times its length.
        """
        if self._halfedge_vectors_in_vertex:
            return
        comptime Q = Quantity
        geom.require[Q.EDGE_LENGTHS]()
        geom.require[Q.CORNER_SCALED_ANGLES]()
        ref mesh = geom.mesh()
        var hv = HalfedgeData[Vector2](mesh, Vector2.zero())
        for v in mesh.vertices():
            var coord_sum = 0.0
            var first = mesh.halfedge(v)
            var curr = first
            while True:
                hv[curr] = (
                    Vector2.from_angle(coord_sum)
                    * geom.edge_lengths()[mesh.edge(curr)]
                )
                if not mesh.is_interior(curr):
                    break
                coord_sum += geom.corner_scaled_angles()[mesh.corner(curr)]
                curr = mesh.twin(mesh.next(mesh.next(curr)))
                if curr == first:
                    break
        self._halfedge_vectors_in_vertex = hv^
        geom.unrequire[Q.EDGE_LENGTHS]()
        geom.unrequire[Q.CORNER_SCALED_ANGLES]()

    def _integrate_vector_heat_flow(
        mut self,
        mut geom: Some[IntrinsicGeometry],
        curves: List[Curve],
        points: List[SurfacePoint],
        options: SignedHeatOptions,
    ) raises GeometryError -> List[Vector2]:
        """Returns the source normals diffused for the short time, one
        complex number per edge (by edge index)."""
        comptime Q = Quantity
        self._ensure_vector_heat(geom)
        for curve in curves:
            if not curve.is_signed:
                self._ensure_halfedge_vectors_in_vertex(geom)
                break
        if options.preserve_source_normals:
            self._ensure_double_laplacian(geom)
        geom.require[Q.EDGE_INDICES]()
        geom.require[Q.EDGE_LENGTHS]()
        geom.require[Q.CORNER_ANGLES]()
        geom.require[Q.CORNER_SCALED_ANGLES]()
        ref mesh = geom.mesh()
        ref index = geom.edge_indices()
        ref lengths = geom.edge_lengths()
        ref angles = geom.corner_angles()
        var ne = self._n_edges
        var x0 = List[Vector2](length=ne, fill=Vector2.zero())
        for curve in curves:
            if curve.is_signed:
                _signed_curve_source(mesh, index, lengths, curve, x0)
            else:
                guard case .some(ref in_vertex) = (
                    self._halfedge_vectors_in_vertex
                ) else:
                    abort("the vectors were computed above")
                _unsigned_curve_source(
                    mesh,
                    index,
                    lengths,
                    angles,
                    geom.corner_scaled_angles(),
                    in_vertex,
                    curve,
                    x0,
                )
        for p in points:
            _point_source(mesh, index, angles, p, x0)

        var xt = List[Vector2](length=ne, fill=Vector2.zero())
        if not options.preserve_source_normals:
            var b = real_vector(2 * ne)
            for i in range(ne):
                # SAFETY: `b` has `2 ne` entries.
                b.unsafe_set(2 * i, x0[i].x)
                b.unsafe_set(2 * i + 1, x0[i].y)
            guard case .some(ref vector_heat) = self._vector_heat else:
                abort("_ensure_vector_heat() built the system")
            var x = vector_heat.solve(b)
            for i in range(ne):
                # SAFETY: The solution has as many entries as `b`: `2 ne`.
                xt[i] = Vector2(x.unsafe_get(2 * i), x.unsafe_get(2 * i + 1))
        else:
            xt = self._solve_preserving_normals(
                mesh, index, lengths, curves, x0
            )
        geom.unrequire[Q.EDGE_INDICES]()
        geom.unrequire[Q.EDGE_LENGTHS]()
        geom.unrequire[Q.CORNER_ANGLES]()
        geom.unrequire[Q.CORNER_SCALED_ANGLES]()
        return xt^

    def _solve_preserving_normals(
        self,
        mesh: ManifoldSurfaceMesh,
        index: EdgeData[Int],
        lengths: EdgeData[Float64],
        curves: List[Curve],
        x0: List[Vector2],
    ) raises GeometryError -> List[Vector2]:
        """Returns the diffusion with each curve segment's tangential
        component held at zero: a saddle system in the two-block
        layout."""
        var ne = self._n_edges
        guard case .some(ref lap) = self._double_laplacian else:
            abort("the caller built the double Laplacian")
        var rows = List[Int]()
        var cols = List[Int]()
        var vals = List[Float64]()
        for i in range(2 * ne):
            for t in range(lap.indptr[i], lap.indptr[i + 1]):
                rows.append(i)
                cols.append(lap.indices[t])
                vals.append(lap.data[t] * self.short_time)
            rows.append(i)
            cols.append(i)
            vals.append(self._double_mass[i % ne])
        var m = 0
        for curve in curves:
            var n = len(curve.nodes)
            for i in range(n - 1):
                var a = curve.nodes[i]
                var b = curve.nodes[i + 1]
                var mid = _mid_segment_point(mesh, a, b)
                var e = shared_edge(mesh, a, b)
                if e != Edge():
                    # the parallel component must vanish
                    rows.append(2 * ne + m)
                    cols.append(index[e])
                    vals.append(1.0)
                    rows.append(index[e])
                    cols.append(2 * ne + m)
                    vals.append(1.0)
                    m += 1
                    continue
                var f = shared_face(mesh, a, b)
                var tangent = _segment(mesh, a, b)
                for ee in mesh.adjacent_edges(f):
                    var k = index[ee]
                    var w = _scalar_crouzeix_raviart(mesh, mid, ee)
                    var he_vec = BarycentricVector.along_halfedge(
                        mesh, mesh.halfedge(ee), f
                    )
                    he_vec /= he_vec.norm(mesh, lengths)
                    var he_vec_n = he_vec.rotate90(mesh, lengths)
                    var c1 = w * he_vec.dot(mesh, lengths, tangent)
                    var c2 = w * he_vec_n.dot(mesh, lengths, tangent)
                    rows.append(2 * ne + m)
                    cols.append(k)
                    vals.append(c1)
                    rows.append(k)
                    cols.append(2 * ne + m)
                    vals.append(c1)
                    rows.append(2 * ne + m)
                    cols.append(ne + k)
                    vals.append(c2)
                    rows.append(ne + k)
                    cols.append(2 * ne + m)
                    vals.append(c2)
                m += 1
        var size = 2 * ne + m
        var lhs = CSRMatrix.from_coo(size, size, rows, cols, vals)
        var rhs = real_vector(size)
        for i in range(ne):
            # SAFETY: `rhs` has `2 ne + m` entries.
            rhs.unsafe_set(i, x0[i].x)
            rhs.unsafe_set(ne + i, x0[i].y)
        var soln = SparseLU(lhs).solve(rhs)
        var xt = List[Vector2](capacity=ne)
        for i in range(ne):
            # SAFETY: The solution has as many entries as `rhs`, `2 ne + m`.
            xt.append(Vector2(soln.unsafe_get(i), soln.unsafe_get(ne + i)))
        return xt^

    def _integrate_vector_field(
        mut self,
        mut geom: Some[IntrinsicGeometry],
        xt: List[Vector2],
        curves: List[Curve],
        points: List[SurfacePoint],
        options: SignedHeatOptions,
    ) raises GeometryError -> VertexData[Float64]:
        """Returns the distance whose gradient best matches the normalized
        field: its divergence, then a Poisson solve under the level-set
        constraints, negated and shifted."""
        comptime Q = Quantity
        var y = _sample_at_face_barycenters(geom, xt)
        geom.require[Q.HALFEDGE_COTAN_WEIGHTS]()
        geom.require[Q.VERTEX_INDICES]()
        geom.require[Q.EDGE_LENGTHS]()
        var nv = self._n_vertices
        var div = real_vector(nv)
        ref mesh = geom.mesh()
        ref lengths = geom.edge_lengths()
        for v in mesh.vertices():
            var i = geom.vertex_indices()[v]
            for c in mesh.adjacent_corners(v):
                var f = mesh.face(c)
                var he_a = mesh.halfedge(c)
                var he_b = mesh.next(mesh.next(he_a))
                var yj = y[f]
                var e1 = BarycentricVector.along_halfedge(mesh, he_a, f)
                var e2 = -BarycentricVector.along_halfedge(mesh, he_b, f)
                var w1 = geom.halfedge_cotan_weights()[he_a] * e1.dot(
                    mesh, lengths, yj
                )
                var w2 = geom.halfedge_cotan_weights()[he_b] * e2.dot(
                    mesh, lengths, yj
                )
                # SAFETY: `div` has an entry per vertex (`_check()` compared
                # the counts), and `v` is live, so its dense index is below
                # `nv`.
                div.unsafe_set(i, div.unsafe_get(i) + w1)
                div.unsafe_set(i, div.unsafe_get(i) + w2)
        geom.unrequire[Q.HALFEDGE_COTAN_WEIGHTS]()

        var phi: RealArray
        var constraint = options.level_set_constraint
        match constraint:
            case LevelSetConstraint.NONE:
                self._ensure_poisson(geom)
                guard case .some(ref poisson) = self._poisson else:
                    abort("_ensure_poisson() built the system")
                phi = poisson.solve(div)
            case LevelSetConstraint.ZERO_SET:
                phi = _integrate_with_zero_set(
                    geom, div, curves, points, options
                )
            case _:
                phi = _integrate_with_level_sets(geom, div, curves, options)
        ref mesh2 = geom.mesh()
        var shift: Float64
        for i in range(nv):
            # SAFETY: `phi` has an entry per vertex: `nv`.
            phi.unsafe_set(i, -phi.unsafe_get(i))
        if len(curves) > 0:
            shift = _average_on_source(
                mesh2, geom.vertex_indices(), geom.edge_lengths(), phi, curves
            )
        else:
            # SAFETY: `phi` has `nv` entries, and `compute_distance()` requires
            # a source, so the mesh has a vertex.
            shift = phi.unsafe_get(0)
            for i in range(nv):
                shift = min(shift, phi.unsafe_get(i))
        var out = VertexData[Float64](mesh2, 0.0)
        for v in mesh2.vertices():
            # SAFETY: `phi` has `nv` entries, and `v` is live, so its dense
            # index is below `nv`.
            out[v] = phi.unsafe_get(geom.vertex_indices()[v]) - shift
        geom.unrequire[Q.VERTEX_INDICES]()
        geom.unrequire[Q.EDGE_LENGTHS]()
        return out^

    def _ensure_poisson(
        mut self, mut geom: Some[IntrinsicGeometry]
    ) raises GeometryError:
        """Builds and factors the grounded cotan Laplacian, unless it is
        already."""
        if self._poisson:
            return
        comptime Q = Quantity
        geom.require[Q.COTAN_LAPLACIAN]()
        geom.require[Q.VERTEX_INDICES]()
        var component = _vertex_components(geom.mesh(), geom.vertex_indices())
        self._poisson = _Poisson(geom.cotan_laplacian(), component^)
        geom.unrequire[Q.COTAN_LAPLACIAN]()
        geom.unrequire[Q.VERTEX_INDICES]()


# ===----------------------------------------------------------------------=== #
# Sources
# ===----------------------------------------------------------------------=== #


def _projected_normal(
    mesh: ManifoldSurfaceMesh,
    lengths: EdgeData[Float64],
    a: SurfacePoint,
    b: SurfacePoint,
    e: Edge,
) raises GeometryError -> Vector2:
    """Returns the normal of the segment `ab` (in a face) as a complex
    number in the basis of edge `e`, of the segment's length."""
    var segment = _segment(mesh, a, b)
    var normal = segment.rotate90(mesh, lengths)
    var f = segment.face
    var coords = Vector3.zero()
    var k = 0
    var orientation = True
    for he in mesh.adjacent_halfedges(f):
        if mesh.edge(he) == e:
            coords[k] = -1.0
            coords[(k + 1) % 3] = 1.0
            orientation = mesh.vertex(he) == mesh.first_vertex(e)
            break
        k += 1
    if not orientation:
        coords *= -1.0
    var edge_vec = BarycentricVector(f, coords)
    edge_vec /= lengths[e]
    # <tangent, edge> = sin(theta), <J tangent, edge> = cos(theta)
    var sin_t = segment.dot(mesh, lengths, edge_vec)
    var cos_t = normal.dot(mesh, lengths, edge_vec)
    return Vector2(cos_t, sin_t)


def _signed_curve_source(
    mesh: ManifoldSurfaceMesh,
    index: EdgeData[Int],
    lengths: EdgeData[Float64],
    curve: Curve,
    mut x0: List[Vector2],
) raises GeometryError:
    """Adds each segment's normal, times its length, to `x0`: on its
    edge, or on the edges of its face, each in the edge's basis."""
    var n = len(curve.nodes)
    for i in range(n - 1):
        var a = curve.nodes[i]
        var b = curve.nodes[i + 1]
        var e = shared_edge(mesh, a, b)
        if e != Edge():
            var inner = Vector2(0.0, 1.0)
            if a.vertex == mesh.second_vertex(e):
                inner = Vector2(0.0, -1.0)
            var length = _segment(mesh, a, b).norm(mesh, lengths)
            _add(x0, index[e], length * inner)
            continue
        var f = shared_face(mesh, a, b)
        if f == Face():
            raise GeometryError(
                .value,
                (
                    "SignedHeatSolver: each curve segment must be contained"
                    " within a single face"
                ),
            )
        for ee in mesh.adjacent_edges(f):
            _add(x0, index[ee], _projected_normal(mesh, lengths, a, b, ee))


def _tangent_halfedge(
    mesh: ManifoldSurfaceMesh,
    scaled: CornerData[Float64],
    v: Vertex,
    vec: Vector2,
) raises GeometryError -> Halfedge:
    """Returns the first outgoing halfedge, counterclockwise from the
    vertex's, at which the scaled angle sum reaches `arg(vec) + pi`
    (geometry-central's `vertex_tangent_vector_halfedge`)."""
    var theta = vec.arg() + PI
    var angle = 0.0
    var start = mesh.halfedge(v)
    var curr = start
    while True:
        if not mesh.is_interior(curr):
            raise GeometryError(
                .unsupported,
                (
                    t"SignedHeatSolver: an unsigned curve ends at the boundary"
                    t" vertex {v}"
                ),
            )
        angle += scaled[mesh.corner(curr)]
        if angle >= theta:
            return curr
        curr = mesh.twin(mesh.next(mesh.next(curr)))
        if curr == start:
            break
    raise GeometryError(
        .index, t"SignedHeatSolver: no halfedge at {v} for direction {vec}"
    )


def _corner_weights(
    mesh: ManifoldSurfaceMesh,
    index: EdgeData[Int],
    angles: CornerData[Float64],
    ij: Halfedge,
    w_ij: Vector2,
    mut x0: List[Vector2],
):
    """Adds an arc's contribution `w_ij` at the corner of halfedge `ij`
    to its face's three edges, each in its edge's basis."""
    var jk = mesh.next(ij)
    var ki = mesh.next(jk)
    var theta_i = angles[mesh.corner(ij)]
    var theta_j = angles[mesh.corner(jk)]
    var s_ij = _sign(mesh.orientation(ij))
    var s_jk = _sign(mesh.orientation(jk))
    var s_ki = _sign(mesh.orientation(ki))
    var r_jk_ij = -Vector2.from_angle(theta_j) * s_jk
    var r_ki_ij = -Vector2.from_angle(-theta_i) * s_ki
    _add(x0, index[mesh.edge(ij)], s_ij * w_ij)
    _add(x0, index[mesh.edge(jk)], r_jk_ij * w_ij)
    _add(x0, index[mesh.edge(ki)], r_ki_ij * w_ij)


def _point_source(
    mesh: ManifoldSurfaceMesh,
    index: EdgeData[Int],
    angles: CornerData[Float64],
    p: SurfacePoint,
    mut x0: List[Vector2],
) raises GeometryError:
    """Adds a vertex source to `x0`: the outward radial field around it,
    integrated over each corner's arc."""
    if p.type == SurfacePointType.EDGE:
        raise GeometryError(
            .unsupported,
            "SignedHeatSolver: point sources within edges are not supported",
        )
    if p.type == SurfacePointType.FACE:
        raise GeometryError(
            .unsupported,
            "SignedHeatSolver: point sources within faces are not supported",
        )
    var v = p.vertex
    var angle_sum = 0.0
    for c in mesh.adjacent_corners(v):
        angle_sum += angles[c]
    for c in mesh.adjacent_corners(v):
        var ij = mesh.halfedge(c)
        var exp_i = Vector2.from_angle(angles[c])
        var w_ij = _IM * (Vector2(1.0, 0.0) - exp_i) / angle_sum
        _corner_weights(mesh, index, angles, ij, w_ij, x0)


def _unsigned_curve_source(
    mesh: ManifoldSurfaceMesh,
    index: EdgeData[Int],
    lengths: EdgeData[Float64],
    angles: CornerData[Float64],
    scaled: CornerData[Float64],
    hv: HalfedgeData[Vector2],
    curve: Curve,
    mut x0: List[Vector2],
) raises GeometryError:
    """Adds an unsigned curve's source to `x0`: each edge's normals on
    both sides, spread to its faces' other edges (so they do not cancel),
    and at the two ends the radial field over the half disk beyond the
    curve."""
    var n = len(curve.nodes)
    if n < 2:
        raise GeometryError(
            .value,
            (
                "SignedHeatSolver: the nodes of an unsigned curve must be"
                " joined by edges"
            ),
        )
    for p in curve.nodes:
        if p.type != SurfacePointType.VERTEX:
            raise GeometryError(
                .unsupported,
                (
                    "SignedHeatSolver: unsigned curves not constrained to edges"
                    " are not supported"
                ),
            )
    for i in range(n - 1):
        var common = mesh.edge(
            _halfedge_between(
                mesh, curve.nodes[i].vertex, curve.nodes[i + 1].vertex
            )
        )
        var h0 = mesh.halfedge(common)
        for he in [h0, mesh.twin(h0)]:
            if not mesh.is_interior(he):
                continue
            var f = mesh.face(he)
            var segment = BarycentricVector.along_halfedge(mesh, he, f)
            var seg_normal = segment.rotate90(mesh, lengths)
            for e in mesh.adjacent_edges(f):
                if e == common:
                    continue
                var edge_vec = BarycentricVector.along_halfedge(
                    mesh, mesh.halfedge(e), f
                )
                edge_vec /= edge_vec.norm(mesh, lengths)
                var sin_t = segment.dot(mesh, lengths, edge_vec)
                var cos_t = seg_normal.dot(mesh, lengths, edge_vec)
                _add(x0, index[e], Vector2(cos_t, sin_t))

    # the arcs at the ends, perpendicular to the end segments
    var bounds_he = List[Halfedge]()
    var bounds = List[Float64]()
    for i in range(2):
        var v: Vertex
        var v_src: Vertex
        var v_dst: Vertex
        if i == 0:
            v = curve.nodes[0].vertex
            v_src = curve.nodes[0].vertex
            v_dst = curve.nodes[1].vertex
        else:
            v = curve.nodes[n - 1].vertex
            v_src = curve.nodes[n - 2].vertex
            v_dst = curve.nodes[n - 1].vertex
        var seg_he = _halfedge_between(mesh, v_src, v_dst)
        var tangent = hv[seg_he] if v_src == v else -hv[mesh.twin(seg_he)]
        var n1 = tangent.rotate90().normalize()
        var n2 = -n1
        var he_a = _tangent_halfedge(mesh, scaled, v, n1)
        var he_b = _tangent_halfedge(mesh, scaled, v, n2)
        var start: Halfedge
        var end: Halfedge
        var d1: Vector2
        var d2: Vector2
        if i == 0:
            start = he_b
            end = he_a
            d1 = n1
            d2 = n2
        else:
            start = he_a
            end = he_b
            d1 = n2
            d2 = n1
        var e1 = hv[start]
        var e2 = hv[end]
        e1 = e1 / hypot(e1.x, e1.y)
        e2 = e2 / hypot(e2.x, e2.y)
        bounds_he.append(start)
        bounds_he.append(end)
        bounds.append((d1 / e1).arg())
        bounds.append((d2 / e2).arg())

    var end_lengths: List[Float64] = [
        lengths[
            mesh.edge(
                _halfedge_between(
                    mesh, curve.nodes[0].vertex, curve.nodes[1].vertex
                )
            )
        ],
        lengths[
            mesh.edge(
                _halfedge_between(
                    mesh, curve.nodes[n - 2].vertex, curve.nodes[n - 1].vertex
                )
            )
        ],
    ]

    for i in range(2):
        var first = bounds_he[2 * i]
        var last = bounds_he[2 * i + 1]
        var bound0 = bounds[2 * i]
        var bound1 = bounds[2 * i + 1]
        var len_i = end_lengths[i]
        # the angle sum of the arc
        var angle_sum = 0.0
        var curr = mesh.twin(mesh.next(mesh.next(first)))
        while curr != last:
            if not mesh.is_interior(curr):
                raise GeometryError(
                    .unsupported,
                    "SignedHeatSolver: an unsigned curve ends at the boundary",
                )
            angle_sum += angles[mesh.corner(curr)]
            curr = mesh.twin(mesh.next(mesh.next(curr)))
        angle_sum += angles[mesh.corner(first)] - bound0
        angle_sum += bound1

        # the second half of the arc in the starting face, then the first
        # half in the ending face
        for part in range(2):
            var he_a = first if part == 0 else last
            var he_b = mesh.next(mesh.next(he_a))
            var he_c = mesh.next(he_a)
            var theta = angles[mesh.corner(he_a)]
            var theta_c = angles[mesh.corner(he_c)]
            var exp_a: Vector2
            var exp_b: Vector2
            if part == 0:
                exp_a = Vector2.from_angle(bound0)
                exp_b = Vector2.from_angle(theta)
            else:
                exp_a = Vector2.from_angle(0.0)
                exp_b = Vector2.from_angle(bound1)
            var w = -_IM * (exp_b - exp_a) / angle_sum * len_i
            var s_a = _sign(mesh.orientation(he_a))
            var s_b = _sign(mesh.orientation(he_b))
            var s_c = _sign(mesh.orientation(he_c))
            var rot_ab = -Vector2.from_angle(-theta) * s_b
            var rot_ac = -Vector2.from_angle(theta_c) * s_c
            _add(x0, index[mesh.edge(he_a)], s_a * w)
            _add(x0, index[mesh.edge(he_b)], rot_ab * w)
            _add(x0, index[mesh.edge(he_c)], rot_ac * w)

        # the corners in between, counterclockwise
        curr = mesh.twin(mesh.next(mesh.next(first)))
        while curr != last:
            var exp_i = Vector2.from_angle(angles[mesh.corner(curr)])
            var w_ij = _IM * (Vector2(1.0, 0.0) - exp_i) / angle_sum * len_i
            _corner_weights(mesh, index, angles, curr, w_ij, x0)
            curr = mesh.twin(mesh.next(mesh.next(curr)))


# ===----------------------------------------------------------------------=== #
# Integration
# ===----------------------------------------------------------------------=== #


def _sample_at_face_barycenters(
    mut geom: Some[IntrinsicGeometry], xt: List[Vector2]
) raises GeometryError -> FaceData[BarycentricVector]:
    """Returns the diffused field at each face's barycenter (the
    Crouzeix-Raviart interpolation of its edges' vectors), normalized."""
    comptime Q = Quantity
    geom.require[Q.EDGE_INDICES]()
    geom.require[Q.EDGE_LENGTHS]()
    ref mesh = geom.mesh()
    ref index = geom.edge_indices()
    ref lengths = geom.edge_lengths()
    var out = FaceData[BarycentricVector](mesh, BarycentricVector())
    for f in mesh.faces():
        var coords = Vector3.zero()
        for he in mesh.adjacent_halfedges(f):
            var x = xt[index[mesh.edge(he)]]
            var e1 = BarycentricVector.along_halfedge(mesh, he, f)
            if not mesh.orientation(he):
                e1 *= -1.0
            var e2 = e1.rotate90(mesh, lengths)
            e1 /= e1.norm(mesh, lengths)
            e2 /= e2.norm(mesh, lengths)
            coords += x.x * e1.face_coords
            coords += x.y * e2.face_coords
        var vec = BarycentricVector(f, coords)
        var magn = vec.norm(mesh, lengths)
        out[f] = (
            BarycentricVector(f, Vector3.zero()) if magn == 0 else vec / magn
        )
    geom.unrequire[Q.EDGE_INDICES]()
    geom.unrequire[Q.EDGE_LENGTHS]()
    return out^


def _all_vertices(curves: List[Curve], points: List[SurfacePoint]) -> Bool:
    """Returns whether every curve node and point is a vertex."""
    for curve in curves:
        for p in curve.nodes:
            if p.type != SurfacePointType.VERTEX:
                return False
    for p in points:
        if p.type != SurfacePointType.VERTEX:
            return False
    return True


def _integrate_with_zero_set(
    mut geom: Some[IntrinsicGeometry],
    rhs: RealArray,
    curves: List[Curve],
    points: List[SurfacePoint],
    options: SignedHeatOptions,
) raises GeometryError -> RealArray:
    """Solves the Poisson problem with all the sources on one level set:
    zero at the source vertices if every source is a vertex (and the
    constraint is exact), else the level-set solve with all the sources
    as one curve."""
    if not (
        _all_vertices(curves, points) and options.soft_level_set_weight < 0
    ):
        var nodes = List[SurfacePoint]()
        for curve in curves:
            for p in curve.nodes:
                nodes.append(p)
        for p in points:
            nodes.append(p)
        var merged = List[Curve]()
        merged.append(Curve(nodes^))
        return _integrate_with_level_sets(geom, rhs, merged, options)

    comptime Q = Quantity
    geom.require[Q.COTAN_LAPLACIAN]()
    geom.require[Q.VERTEX_INDICES]()
    ref mesh = geom.mesh()
    ref index = geom.vertex_indices()
    ref laplacian = geom.cotan_laplacian()
    var n = mesh.n_vertices()
    var fixed = List[Bool](length=n, fill=False)
    for curve in curves:
        for p in curve.nodes:
            fixed[index[p.vertex]] = True
    for p in points:
        fixed[index[p.vertex]] = True
    # a component with no source keeps L's null space: ground it
    var component = _vertex_components(mesh, index)
    var n_components = 0
    for c in component:
        n_components = max(n_components, c + 1)
    var has_source = List[Bool](length=n_components, fill=False)
    for i in range(n):
        if fixed[i]:
            has_source[component[i]] = True
    var group = List[Int](capacity=n)
    for i in range(n):
        group.append(component[i] if not has_source[component[i]] else -1)
    var grounded = List[Bool](length=n, fill=False)
    var b = real_vector(n)
    var sums = List[Float64](length=n_components, fill=0.0)
    var sizes = List[Int](length=n_components, fill=0)
    var seen = List[Bool](length=n_components, fill=False)
    for i in range(n):
        if group[i] >= 0:
            # SAFETY: The caller's `rhs` has an entry per vertex: `n`.
            sums[group[i]] += rhs.unsafe_get(i)
            sizes[group[i]] += 1
            if not seen[group[i]]:
                seen[group[i]] = True
                grounded[i] = True
    for i in range(n):
        if fixed[i] or grounded[i]:
            continue
        # SAFETY: `rhs` (as above) and `b` have `n` entries.
        var v = rhs.unsafe_get(i)
        if group[i] >= 0:
            v -= sums[group[i]] / Float64(sizes[group[i]])
        b.unsafe_set(i, v)
    var rows = List[Int]()
    var cols = List[Int]()
    var vals = List[Float64]()
    for i in range(n):
        if fixed[i]:
            continue
        if grounded[i]:
            rows.append(i)
            cols.append(i)
            vals.append(1.0)
            continue
        for t in range(laplacian.indptr[i], laplacian.indptr[i + 1]):
            var j = laplacian.indices[t]
            if not fixed[j] and not grounded[j]:
                rows.append(i)
                cols.append(j)
                vals.append(laplacian.data[t])
        # geometry-central shifts the diagonal by 1e-16
        rows.append(i)
        cols.append(i)
        vals.append(1e-16)
    for i in range(n):
        if fixed[i]:
            rows.append(i)
            cols.append(i)
            vals.append(1.0)
    var lhs = CSRMatrix.from_coo(n, n, rows, cols, vals)
    var phi = CholeskyOrLU(lhs, try_cholesky=True).solve(b)
    geom.unrequire[Q.COTAN_LAPLACIAN]()
    geom.unrequire[Q.VERTEX_INDICES]()
    return phi^


def _integrate_with_level_sets(
    mut geom: Some[IntrinsicGeometry],
    rhs: RealArray,
    curves: List[Curve],
    options: SignedHeatOptions,
) raises GeometryError -> RealArray:
    """Solves the Poisson problem with each curve on a level set (exactly,
    or as a penalty)."""
    comptime Q = Quantity
    geom.require[Q.COTAN_LAPLACIAN]()
    geom.require[Q.VERTEX_INDICES]()
    ref mesh = geom.mesh()
    ref index = geom.vertex_indices()
    var a = _level_set_constraints(mesh, index, curves)
    var phi = _solve_with_constraints(
        geom.cotan_laplacian(),
        rhs,
        mesh,
        index,
        a,
        options.soft_level_set_weight,
    )
    geom.unrequire[Q.COTAN_LAPLACIAN]()
    geom.unrequire[Q.VERTEX_INDICES]()
    return phi^


def _average_on_source(
    mesh: ManifoldSurfaceMesh,
    index: VertexData[Int],
    lengths: EdgeData[Float64],
    phi: RealArray,
    curves: List[Curve],
) raises GeometryError -> Float64:
    """Returns the mean of `phi` along the curves (midpoint rule per
    segment, exact for the piecewise linear `phi`)."""
    var shift = 0.0
    var normalization = 0.0
    for curve in curves:
        var n = len(curve.nodes)
        for i in range(n - 1):
            var a = curve.nodes[i]
            var b = curve.nodes[i + 1]
            var length = _segment(mesh, a, b).norm(mesh, lengths)
            var mid = _mid_segment_point(mesh, a, b)
            var k = 0
            for v in mesh.adjacent_vertices(mid.face):
                # SAFETY: `phi` has an entry per vertex, and the vertices of a
                # face are live, with dense indices below that.
                shift += mid.face_coords[k] * length * phi.unsafe_get(index[v])
                k += 1
            normalization += length
    if normalization == 0:
        raise GeometryError(
            .value,
            (
                "SignedHeatSolver: the curves have no segment (consecutive"
                " nodes must share a face)"
            ),
        )
    return shift / normalization
