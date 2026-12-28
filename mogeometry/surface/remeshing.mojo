# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/remeshing.h
# and src/surface/remeshing.cpp (commit 019669d, MIT License, Copyright (c)
# 2017-2019 Nicholas Sharp and the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Remeshes a triangle mesh toward a target edge length, by rounds of edge
splits and collapses, Delaunay flips, and smoothing.

`remesh(geom, options)` improves a `VertexPositionGeometry`'s triangle
mesh in place. Each round:

1. `adjust_edge_lengths` splits each edge longer than 1.5 times the
   target length at its midpoint, then collapses each edge shorter than
   half of it (unless the collapse would crease the surface: a new face
   would meet a neighbor at a dihedral angle under 2 radians). With
   `curvature_adaptation` `c > 0`, an edge's target is the flat target
   divided by `1 + c |H|`, `H` the mean of its ends' pointwise mean
   curvatures.
2. `fix_delaunay` flips the edges whose opposite angles sum to more than
   pi.
3. `smooth_by_circumcenter` (optimal Delaunay triangulation smoothing,
   after Chen and Holst 2011) or `smooth_by_laplacian` moves each vertex
   toward a weighted mean of its neighborhood, within the tangent plane.

Rounds stop after `max_iterations`, or once a round flips nothing and
moves the vertices by less than 1% of the target length on average; the
splits and collapses stop for good after a round that changes nothing.

Boundary vertices move as `RemeshBoundaryCondition` says: `FIXED` not at
all, `TANGENTIAL` along the boundary (the sum of its two edges'
directions; at a corner that is the bisector, so corners round off),
`FREE` within the surface's tangent plane. A collapse respects the same
condition: an edge with one end on the boundary collapses onto that end
(under `FIXED` and `TANGENTIAL`), and under `FIXED` no edge between two
boundary vertices collapses, so the boundary keeps its vertices (and
gains the midpoints of the boundary edges split).

Each function mutates through a `MutationManager` (an overload takes
one), so that a policy sees each change and the manager's constraints
apply; an edge that may not be flipped is not flipped, and a face beside
one is smoothed toward its centroid instead of its circumcenter.
`adjust_edge_lengths` and `remesh` compress the mesh, so containers on
it must be synced (`data.sync(geom.mesh())`) and handles from before are
invalid; they sync the manager's constraints.

*Differences from geometry-central:*

- Its collapses place the vertex at the edge's midpoint whatever the
  boundary condition, so under `FIXED` and `TANGENTIAL` they pull
  boundary vertices into the surface and cut corners off (remeshing a
  jittered square with a fixed boundary lost all four corners and 1.5%
  of the area). The port collapses as above.
- Its crease check before a collapse looks across every edge of the two
  ends' links, including those on the boundary, where it takes three
  consecutive boundary vertices for a face; the port skips them.
- Its Delaunay test compares the angle sum in single precision, so on a
  regular grid of right triangles (cocircular quads) it flips every
  diagonal; the port compares in double precision, with a slack of
  `1e-12` radians, so a cocircular quad is left alone.
- Its stopping test compares the mean movement with an absolute 0.01, so
  the number of rounds depends on the mesh's scale (a torus scaled by
  100 ran all 10 rounds, at scale 1 stopped after 5); the port compares
  with 1% of the target edge length.
- Its curvature adaptation reads cached curvatures that nothing refreshes
  between rounds: from the second round on they are stale, and zero
  over zero at the vertices the first round added, so most target
  lengths are NaN and nothing more is split or collapsed. The port
  computes them at the start of each `adjust_edge_lengths`.
- `adjust_edge_lengths` given a negative target (the default options)
  takes it relative to the mean edge length, as `remesh` does;
  geometry-central uses it as is and splits every edge.
- The port raises on a mesh that is not all triangles, and on a target
  length that is not positive and finite. A vertex whose normal or
  boundary tangent is zero (a degenerate neighborhood) does not move;
  geometry-central normalizes the zero vector and moves it to NaN.

Examples:

```mojo
var geom = read_manifold_surface_mesh("spot.obj")
remesh(geom)  # edges near the mean length
remesh(geom, RemeshOptions(target_edge_length=0.02))
```
"""

from std.collections import Optional
from std.math import isfinite

from mogeometry.errors import GeometryError
from mogeometry.surface.barycentric_coordinate_helpers import (
    normalize_barycentric,
)
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.halfedge_element_types import (
    Edge,
    EdgeData,
    Face,
    Halfedge,
    Vertex,
    VertexData,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.mutation_manager import (
    MutationManager,
    MutationPolicy,
)
from mogeometry.surface.vertex_position_geometry import VertexPositionGeometry
from mogeometry.utilities.utilities import PI
from mogeometry.utilities.vector3 import Vector3


comptime _DELAUNAY_SLACK = 1e-12
"""How far past pi (radians) an edge's opposite angles must sum for
`fix_delaunay` to flip it."""

comptime _STOP_MOVEMENT = 0.01
"""`remesh` stops when a round flips nothing and moves the vertices by
less than this fraction of the target length on average."""

comptime _CREASE_ANGLE = 2.0
"""A collapse is refused if a new face would meet a neighbor at a
dihedral angle (radians) under this."""


# ===----------------------------------------------------------------------=== #
# Options
# ===----------------------------------------------------------------------=== #


struct RemeshBoundaryCondition(Equatable, ImplicitlyCopyable, Writable):
    """Selects how remeshing may move boundary vertices."""

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime FIXED = RemeshBoundaryCondition(0)
    """Boundary vertices do not move, and are not collapsed away."""
    comptime TANGENTIAL = RemeshBoundaryCondition(1)
    """Boundary vertices move along the boundary's tangent."""
    comptime FREE = RemeshBoundaryCondition(2)
    """Boundary vertices move within the surface's tangent plane."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _code: UInt8
    """The member's code."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, code: UInt8):
        """Makes a boundary condition from its code; use the named members
        instead.

        Args:
            code: 0, 1, or 2.
        """
        self._code = code

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __eq__(self, other: Self) -> Bool:
        """Returns whether two boundary conditions are the same.

        Args:
            other: The other boundary condition.

        Returns:
            True if they are equal.
        """
        return self._code == other._code

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the boundary condition's name.

        Args:
            writer: The destination.
        """
        match self._code:
            case 0:
                writer.write("fixed")
            case 1:
                writer.write("tangential")
            case _:
                writer.write("free")


struct RemeshSmoothStyle(Equatable, ImplicitlyCopyable, Writable):
    """Selects how `remesh` smooths."""

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime CIRCUMCENTRIC = RemeshSmoothStyle(0)
    """Toward the area-weighted circumcenters of the faces around a vertex
    (`smooth_by_circumcenter`)."""
    comptime LAPLACIAN = RemeshSmoothStyle(1)
    """Toward the mean of a vertex's neighbors (`smooth_by_laplacian`)."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _code: UInt8
    """The member's code."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, code: UInt8):
        """Makes a smoothing style from its code; use the named members
        instead.

        Args:
            code: 0 or 1.
        """
        self._code = code

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __eq__(self, other: Self) -> Bool:
        """Returns whether two smoothing styles are the same.

        Args:
            other: The other smoothing style.

        Returns:
            True if they are equal.
        """
        return self._code == other._code

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the smoothing style's name.

        Args:
            writer: The destination.
        """
        writer.write("circumcentric" if self._code == 0 else "laplacian")


struct RemeshOptions(ImplicitlyCopyable):
    """Holds the options of `remesh` and `adjust_edge_lengths`."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var target_edge_length: Float64
    """The edge length to aim for in flat regions; if negative, `-t`
    times the mean edge length (the default, -1, is the mean length)."""
    var max_iterations: Int
    """The most rounds `remesh` runs."""
    var curvature_adaptation: Float64
    """How much curvature shortens the target length (0: not at all)."""
    var min_relative_length: Float64
    """Edges no longer than this times the target length are never
    split."""
    var smooth_style: RemeshSmoothStyle
    """How `remesh` smooths."""
    var boundary_condition: RemeshBoundaryCondition
    """How boundary vertices may move."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self,
        *,
        target_edge_length: Float64 = -1.0,
        max_iterations: Int = 10,
        curvature_adaptation: Float64 = 0.0,
        min_relative_length: Float64 = 0.05,
        smooth_style: RemeshSmoothStyle = RemeshSmoothStyle.CIRCUMCENTRIC,
        boundary_condition: RemeshBoundaryCondition = (
            RemeshBoundaryCondition.TANGENTIAL
        ),
    ):
        """Makes options, geometry-central's defaults unless given.

        Args:
            target_edge_length: The flat target length (negative: relative
                to the mean edge length).
            max_iterations: The most rounds.
            curvature_adaptation: How much curvature shortens the target.
            min_relative_length: The length, relative to the target, below
                which edges are not split.
            smooth_style: How to smooth.
            boundary_condition: How boundary vertices may move.
        """
        self.target_edge_length = target_edge_length
        self.max_iterations = max_iterations
        self.curvature_adaptation = curvature_adaptation
        self.min_relative_length = min_relative_length
        self.smooth_style = smooth_style
        self.boundary_condition = boundary_condition


# ===----------------------------------------------------------------------=== #
# Remeshing
# ===----------------------------------------------------------------------=== #


def remesh(
    mut geom: VertexPositionGeometry, options: RemeshOptions = RemeshOptions()
) raises GeometryError:
    """Remeshes a triangle mesh toward a target edge length.

    See the module's doc string for the rounds. The mesh is compressed.

    Args:
        geom: The geometry of a triangle mesh; remeshed in place.
        options: The target length, rounds, and boundary condition.

    Raises:
        GeometryError: If a face is not a triangle, or the target length is not
            positive and finite.
    """
    var mm = MutationManager()
    remesh(geom, mm, options)


def remesh[
    PolicyType: MutationPolicy
](
    mut geom: VertexPositionGeometry,
    mut mm: MutationManager[PolicyType],
    options: RemeshOptions = RemeshOptions(),
) raises GeometryError:
    """Remeshes a triangle mesh toward a target edge length, mutating
    through a manager.

    Parameters:
        PolicyType: The manager's policy.

    Args:
        geom: The geometry of a triangle mesh; remeshed in place.
        mm: The mutation manager.
        options: The target length, rounds, and boundary condition.

    Raises:
        GeometryError: If a face is not a triangle, the target length is not
            positive and finite, or the policy raises.
    """
    _check_triangular(geom.mesh(), "remesh")
    var opts = options
    opts.target_edge_length = _target_length(geom, options, "remesh")
    var change_connectivity = True
    for _ in range(opts.max_iterations):
        if change_connectivity:
            change_connectivity = adjust_edge_lengths(geom, mm, opts)
        var n_flips = fix_delaunay(geom, mm)
        var movement: Float64
        if opts.smooth_style == RemeshSmoothStyle.LAPLACIAN:
            movement = smooth_by_laplacian(
                geom, mm, 1.0, opts.boundary_condition
            )
        else:
            movement = smooth_by_circumcenter(
                geom, mm, 1.0, opts.boundary_condition
            )
        if n_flips == 0 and movement < _STOP_MOVEMENT * opts.target_edge_length:
            break
    geom.refresh()


# ===----------------------------------------------------------------------=== #
# Delaunay flips
# ===----------------------------------------------------------------------=== #


def fix_delaunay(mut geom: VertexPositionGeometry) raises GeometryError -> Int:
    """Flips edges until every interior edge is Delaunay (its opposite
    angles sum to at most pi), or `100` flips per vertex.

    Args:
        geom: The geometry of a triangle mesh; flipped in place.

    Returns:
        The number of flips.

    Raises:
        GeometryError: If a face is not a triangle.
    """
    var mm = MutationManager()
    return fix_delaunay(geom, mm)


def fix_delaunay[
    PolicyType: MutationPolicy
](
    mut geom: VertexPositionGeometry, mut mm: MutationManager[PolicyType]
) raises GeometryError -> Int:
    """Flips edges until every interior edge is Delaunay, through a
    manager.

    An edge the manager may not flip stays as it is.

    Parameters:
        PolicyType: The manager's policy.

    Args:
        geom: The geometry of a triangle mesh; flipped in place.
        mm: The mutation manager.

    Returns:
        The number of flips.

    Raises:
        GeometryError: If a face is not a triangle, or the policy raises.
    """
    _check_triangular(geom.mesh(), "fix_delaunay")
    var queue = List[Edge]()
    var in_queue = EdgeData[Bool](geom.mesh(), True)
    for e in geom.mesh().edges():
        queue.append(e)
    var flip_max = 100 * geom.mesh().n_vertices()
    var n_flips = 0
    var head = 0
    while head < len(queue) and n_flips < flip_max:
        var e = queue[head]
        head += 1
        in_queue[e] = False
        if geom.mesh().is_boundary(e) or _is_delaunay(geom, e):
            continue
        if not mm.flip_edge(geom, e):
            continue
        n_flips += 1
        ref mesh = geom.mesh()
        var he = mesh.halfedge(e)
        var he_t = mesh.twin(he)
        for n in [
            mesh.edge(mesh.next(he)),
            mesh.edge(mesh.next(mesh.next(he))),
            mesh.edge(mesh.next(he_t)),
            mesh.edge(mesh.next(mesh.next(he_t))),
        ]:
            if not in_queue[n]:
                queue.append(n)
                in_queue[n] = True
    return n_flips


def _is_delaunay(geom: VertexPositionGeometry, e: Edge) -> Bool:
    """Returns whether the angles opposite an interior edge sum to at most
    pi (and the slack)."""
    ref mesh = geom.mesh()
    var he = mesh.halfedge(e)
    var a1 = geom.corner_angle(mesh.corner(mesh.next(mesh.next(he))))
    var a2 = geom.corner_angle(mesh.corner(mesh.next(mesh.next(mesh.twin(he)))))
    return a1 + a2 <= PI + _DELAUNAY_SLACK


# ===----------------------------------------------------------------------=== #
# Smoothing
# ===----------------------------------------------------------------------=== #


def smooth_by_laplacian(
    mut geom: VertexPositionGeometry,
    step_size: Float64 = 1.0,
    boundary_condition: RemeshBoundaryCondition = (
        RemeshBoundaryCondition.TANGENTIAL
    ),
) raises GeometryError -> Float64:
    """Moves each vertex toward the mean of its neighbors, within its
    tangent plane (on the boundary, as the boundary condition allows).

    The moves are computed from the positions before any is made.

    Args:
        geom: The geometry of a triangle mesh; smoothed in place.
        step_size: The fraction of the way to move.
        boundary_condition: How boundary vertices may move.

    Returns:
        The mean distance the vertices moved.

    Raises:
        GeometryError: If a face is not a triangle.
    """
    var mm = MutationManager()
    return smooth_by_laplacian(geom, mm, step_size, boundary_condition)


def smooth_by_laplacian[
    PolicyType: MutationPolicy
](
    mut geom: VertexPositionGeometry,
    mut mm: MutationManager[PolicyType],
    step_size: Float64 = 1.0,
    boundary_condition: RemeshBoundaryCondition = (
        RemeshBoundaryCondition.TANGENTIAL
    ),
) raises GeometryError -> Float64:
    """Moves each vertex toward the mean of its neighbors, through a
    manager.

    A vertex the manager may not move stays (and counts as not moving).

    Parameters:
        PolicyType: The manager's policy.

    Args:
        geom: The geometry of a triangle mesh; smoothed in place.
        mm: The mutation manager.
        step_size: The fraction of the way to move.
        boundary_condition: How boundary vertices may move.

    Returns:
        The mean distance the vertices moved.

    Raises:
        GeometryError: If a face is not a triangle, or the policy raises.
    """
    _check_triangular(geom.mesh(), "smooth_by_laplacian")
    var moves = List[_Move]()
    geom.require[Quantity.VERTEX_POSITIONS]()
    ref mesh = geom.mesh()
    ref pos = geom.vertex_positions()
    for v in mesh.vertices():
        var mean = Vector3.zero()
        for j in mesh.adjacent_vertices(v):
            mean += pos[j]
        mean /= Float64(mesh.degree(v))
        var step = _allowed_step(
            geom, pos, v, mean - pos[v], boundary_condition
        )
        moves.append(_Move(v, step_size * step))
    geom.unrequire[Quantity.VERTEX_POSITIONS]()
    return _apply_moves(geom, mm, moves)


def smooth_by_circumcenter(
    mut geom: VertexPositionGeometry,
    step_size: Float64 = 1.0,
    boundary_condition: RemeshBoundaryCondition = (
        RemeshBoundaryCondition.TANGENTIAL
    ),
) raises GeometryError -> Float64:
    """Moves each vertex toward the area-weighted mean of its faces'
    circumcenters (optimal Delaunay triangulation smoothing), within its
    tangent plane (on the boundary, as the boundary condition allows).

    A face with an edge on the boundary contributes its centroid instead
    of its circumcenter. With `step_size` 1 a vertex moves half the way to
    that mean, as in geometry-central. The moves are computed from the
    positions before any is made.

    Args:
        geom: The geometry of a triangle mesh; smoothed in place.
        step_size: The fraction of the step to take.
        boundary_condition: How boundary vertices may move.

    Returns:
        The mean distance the vertices moved.

    Raises:
        GeometryError: If a face is not a triangle.
    """
    var mm = MutationManager()
    return smooth_by_circumcenter(geom, mm, step_size, boundary_condition)


def smooth_by_circumcenter[
    PolicyType: MutationPolicy
](
    mut geom: VertexPositionGeometry,
    mut mm: MutationManager[PolicyType],
    step_size: Float64 = 1.0,
    boundary_condition: RemeshBoundaryCondition = (
        RemeshBoundaryCondition.TANGENTIAL
    ),
) raises GeometryError -> Float64:
    """Moves each vertex toward the area-weighted mean of its faces'
    circumcenters, through a manager.

    A face with an edge the manager may not flip contributes its centroid,
    as on the boundary; a vertex the manager may not move stays.

    Parameters:
        PolicyType: The manager's policy.

    Args:
        geom: The geometry of a triangle mesh; smoothed in place.
        mm: The mutation manager.
        step_size: The fraction of the step to take.
        boundary_condition: How boundary vertices may move.

    Returns:
        The mean distance the vertices moved.

    Raises:
        GeometryError: If a face is not a triangle, or the policy raises.
    """
    _check_triangular(geom.mesh(), "smooth_by_circumcenter")
    var moves = List[_Move]()
    geom.require[Quantity.VERTEX_POSITIONS]()
    ref mesh = geom.mesh()
    ref pos = geom.vertex_positions()
    for v in mesh.vertices():
        var update = Vector3.zero()
        for f in mesh.adjacent_faces(v):
            var center = _odt_center(mesh, pos, mm, f)
            update += geom.face_area(f) * (center - pos[v])
        update /= 6.0 * geom.vertex_dual_area(v)
        var step = _allowed_step(geom, pos, v, update, boundary_condition)
        moves.append(_Move(v, step_size * step))
    geom.unrequire[Quantity.VERTEX_POSITIONS]()
    return _apply_moves(geom, mm, moves)


@fieldwise_init
struct _Move(ImplicitlyCopyable):
    """Holds a vertex and how far to move it."""

    var v: Vertex
    """The vertex."""
    var offset: Vector3
    """Its move."""


def _apply_moves[
    PolicyType: MutationPolicy
](
    mut geom: VertexPositionGeometry,
    mut mm: MutationManager[PolicyType],
    moves: List[_Move],
) raises GeometryError -> Float64:
    """Moves the vertices through the manager; returns the mean distance
    moved (over all vertices)."""
    var total = 0.0
    for m in moves:
        if mm.reposition_vertex(geom, m.v, m.offset):
            total += m.offset.norm()
    return total / Float64(geom.mesh().n_vertices())


def _allowed_step(
    geom: VertexPositionGeometry,
    pos: VertexData[Vector3],
    v: Vertex,
    update: Vector3,
    boundary_condition: RemeshBoundaryCondition,
) -> Vector3:
    """Returns the part of `update` that `v` may move by: within the
    tangent plane inside, as the boundary condition says on the
    boundary."""
    if geom.mesh().is_boundary(v):
        if boundary_condition == RemeshBoundaryCondition.FIXED:
            return Vector3.zero()
        if boundary_condition == RemeshBoundaryCondition.TANGENTIAL:
            var t = _boundary_tangent(geom.mesh(), pos, v)
            return t * t.dot(update)
    var n = _vertex_normal(geom, v)
    return update - n * n.dot(update)


def _vertex_normal(geom: VertexPositionGeometry, v: Vertex) -> Vector3:
    """Returns the angle-weighted normal at a vertex (zero if the weighted
    sum is zero)."""
    ref mesh = geom.mesh()
    var total = Vector3.zero()
    for c in mesh.adjacent_corners(v):
        total += geom.corner_angle(c) * geom.face_normal(mesh.face(c))
    return _unit_or_zero(total)


def _boundary_tangent(
    mesh: ManifoldSurfaceMesh, pos: VertexData[Vector3], v: Vertex
) -> Vector3:
    """Returns the boundary's direction at a boundary vertex: the sum of
    its two boundary edges' unit vectors along the boundary (zero if
    they cancel)."""
    var total = Vector3.zero()
    for e in mesh.adjacent_edges(v):
        if mesh.is_boundary(e):
            var he = mesh.halfedge(e)
            if not mesh.is_interior(he):
                he = mesh.twin(he)
            total += (
                pos[mesh.tip_vertex(he)] - pos[mesh.tail_vertex(he)]
            ).normalize()
    return _unit_or_zero(total)


def _unit_or_zero(v: Vector3) -> Vector3:
    """Returns `v` scaled to unit length, or zero if it is zero."""
    if v.norm2() == 0.0:
        return Vector3.zero()
    return v.normalize()


def _odt_center[
    PolicyType: MutationPolicy
](
    mesh: ManifoldSurfaceMesh,
    pos: VertexData[Vector3],
    mm: MutationManager[PolicyType],
    f: Face,
) -> Vector3:
    """Returns a triangle's circumcenter, or its centroid if an edge is on
    the boundary or may not be flipped."""
    var he = mesh.halfedge(f)
    var p0 = pos[mesh.tail_vertex(he)]
    var p1 = pos[mesh.tip_vertex(he)]
    var p2 = pos[mesh.tip_vertex(mesh.next(he))]
    for e in mesh.adjacent_edges(f):
        if mesh.is_boundary(e) or not mm.may_flip_edge(e):
            return (p0 + p1 + p2) / 3.0
    return _circumcenter(p0, p1, p2)


def _circumcenter(p1: Vector3, p2: Vector3, p3: Vector3) -> Vector3:
    """Returns a triangle's circumcenter, from its barycentric
    coordinates."""
    var a = (p3 - p2).norm()
    var b = (p3 - p1).norm()
    var c = (p2 - p1).norm()
    var a2 = a * a
    var b2 = b * b
    var c2 = c * c
    var loc = normalize_barycentric(
        Vector3(a2 * (b2 + c2 - a2), b2 * (c2 + a2 - b2), c2 * (a2 + b2 - c2))
    )
    return loc.x * p1 + loc.y * p2 + loc.z * p3


# ===----------------------------------------------------------------------=== #
# Splits and collapses
# ===----------------------------------------------------------------------=== #


def adjust_edge_lengths(
    mut geom: VertexPositionGeometry, options: RemeshOptions = RemeshOptions()
) raises GeometryError -> Bool:
    """Splits the edges longer than 1.5 times the target length and
    collapses those shorter than half of it.

    Each edge is checked once: a split edge's halves are not split again.
    Collapses respect the boundary condition and are refused where they
    would crease the surface (see the module's doc string). The mesh is
    compressed.

    Args:
        geom: The geometry of a triangle mesh; changed in place.
        options: The target length (negative: relative to the mean edge
            length), curvature adaptation, minimum length, and boundary
            condition.

    Returns:
        Whether any edge was split or collapsed.

    Raises:
        GeometryError: If a face is not a triangle, or the target length is not
            positive and finite.
    """
    var mm = MutationManager()
    return adjust_edge_lengths(geom, mm, options)


def adjust_edge_lengths[
    PolicyType: MutationPolicy
](
    mut geom: VertexPositionGeometry,
    mut mm: MutationManager[PolicyType],
    options: RemeshOptions = RemeshOptions(),
) raises GeometryError -> Bool:
    """Splits the long edges and collapses the short ones, through a
    manager.

    The manager's constraint containers are synced to the compressed mesh
    afterward.

    Parameters:
        PolicyType: The manager's policy.

    Args:
        geom: The geometry of a triangle mesh; changed in place.
        mm: The mutation manager.
        options: The target length, curvature adaptation, minimum length,
            and boundary condition.

    Returns:
        Whether any edge was split or collapsed.

    Raises:
        GeometryError: If a face is not a triangle, the target length is not
            positive and finite, or the policy raises.
    """
    _check_triangular(geom.mesh(), "adjust_edge_lengths")
    var flat_length = _target_length(geom, options, "adjust_edge_lengths")
    var adaptation = options.curvature_adaptation
    var min_length = options.min_relative_length * flat_length
    var bc = options.boundary_condition

    # pointwise mean curvature at the vertices as they are now; only these
    # vertices end the edges checked below (a split edge is not checked
    # again, and a collapse keeps one of its ends)
    var curvature = List[Float64]()
    if adaptation > 0.0:
        ref mesh = geom.mesh()
        curvature.resize(mesh.vertex_index_size(), 0.0)
        for v in mesh.vertices():
            curvature[v.index()] = geom.vertex_mean_curvature(
                v
            ) / geom.vertex_dual_area(v)

    var changed = False
    var to_split = List[Edge]()
    for e in geom.mesh().edges():
        to_split.append(e)
    var to_collapse = List[Edge]()
    while to_split:
        var e = to_split.pop()
        var length = geom.edge_length(e)
        var threshold = _edge_target(
            geom, curvature, e, flat_length, adaptation
        )
        if length > min_length and length > threshold * 1.5:
            var mid = _midpoint(geom, e)
            if mm.split_edge(geom, e, mid) != Halfedge():
                changed = True
        else:
            to_collapse.append(e)

    while to_collapse:
        var e = to_collapse.pop()
        if geom.mesh().is_dead(e):
            continue
        var threshold = _edge_target(
            geom, curvature, e, flat_length, adaptation
        )
        if geom.edge_length(e) < threshold * 0.5:
            guard case .some(p) = _collapse_position(geom, e, bc) else:
                continue
            if _should_collapse(geom, e, p):
                if mm.collapse_edge(geom, e, p) != Vertex():
                    changed = True

    geom.mesh_mut().compress()
    mm.sync(geom.mesh())
    geom.refresh()
    return changed


def _edge_target(
    geom: VertexPositionGeometry,
    curvature: List[Float64],
    e: Edge,
    flat_length: Float64,
    adaptation: Float64,
) -> Float64:
    """Returns an edge's target length: the flat one, shortened by the
    mean of its ends' pointwise mean curvatures."""
    if adaptation <= 0.0:
        return flat_length
    ref mesh = geom.mesh()
    var he = mesh.halfedge(e)
    var mean = 0.0
    for v in [mesh.tail_vertex(he), mesh.tip_vertex(he)]:
        if v.index() < len(curvature):
            mean += curvature[v.index()]
        else:
            mean += geom.vertex_mean_curvature(v) / geom.vertex_dual_area(v)
    mean /= 2.0
    return flat_length / (abs(mean) * adaptation + 1.0)


def _midpoint(
    mut geom: VertexPositionGeometry, e: Edge
) raises GeometryError -> Vector3:
    """Returns an edge's midpoint."""
    var he = geom.mesh().halfedge(e)
    var a = geom.mesh().tail_vertex(he)
    var b = geom.mesh().tip_vertex(he)
    ref pos = geom.vertex_positions_mut()
    return (pos[a] + pos[b]) / 2.0


def _collapse_position(
    mut geom: VertexPositionGeometry,
    e: Edge,
    boundary_condition: RemeshBoundaryCondition,
) raises GeometryError -> Optional[Vector3]:
    """Returns where collapsing `e` puts its vertex under the boundary
    condition, or None if it may not collapse."""
    var he = geom.mesh().halfedge(e)
    var a = geom.mesh().tail_vertex(he)
    var b = geom.mesh().tip_vertex(he)
    var a_boundary = geom.mesh().is_boundary(a)
    var b_boundary = geom.mesh().is_boundary(b)
    var edge_boundary = geom.mesh().is_boundary(e)
    ref pos = geom.vertex_positions_mut()
    var mid = (pos[a] + pos[b]) / 2.0
    if boundary_condition == RemeshBoundaryCondition.FREE or not (
        a_boundary or b_boundary
    ):
        return mid
    if a_boundary and b_boundary:
        if (
            boundary_condition == RemeshBoundaryCondition.TANGENTIAL
            and edge_boundary
        ):
            return mid
        return None
    return pos[a] if a_boundary else pos[b]


def _should_collapse(
    mut geom: VertexPositionGeometry, e: Edge, x: Vector3
) raises GeometryError -> Bool:
    """Returns false if collapsing `e` to `x` would make a face meet a
    neighbor across the ends' links at a dihedral angle under
    `_CREASE_ANGLE`."""
    var link = List[Halfedge]()
    var h = geom.mesh().halfedge(e)
    var v1 = geom.mesh().tail_vertex(h)
    var v2 = geom.mesh().tip_vertex(h)
    _add_link(geom.mesh(), v1, v2, link)
    _add_link(geom.mesh(), v2, v1, link)
    ref mesh = geom.mesh()
    ref pos = geom.vertex_positions_mut()
    for he0 in link:
        var het = mesh.twin(he0)
        if not mesh.is_interior(het):
            continue
        var a = pos[mesh.tail_vertex(het)]
        var b = pos[mesh.tip_vertex(het)]
        var c = pos[mesh.tip_vertex(mesh.next(het))]
        if _diamond_angle(a, b, c, x) < _CREASE_ANGLE:
            return False
    return True


def _add_link(
    mesh: ManifoldSurfaceMesh,
    v: Vertex,
    other: Vertex,
    mut link: List[Halfedge],
):
    """Appends the halfedges opposite `v` in its faces, but those touching
    `other`."""
    for he in mesh.outgoing_halfedges(v):
        if not mesh.is_interior(he):
            continue
        var n = mesh.next(he)
        if mesh.tail_vertex(n) != other and mesh.tip_vertex(n) != other:
            link.append(n)


def _diamond_angle(a: Vector3, b: Vector3, c: Vector3, d: Vector3) -> Float64:
    """Returns the dihedral angle at edge `a b` between triangles `a b c`
    and `d b a`."""
    var n1 = (b - a).cross(c - a)
    var n2 = (b - d).cross(a - d)
    return PI - n1.angle(n2)


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


def _check_triangular(
    mesh: ManifoldSurfaceMesh, name: StringLiteral
) raises GeometryError:
    """Raises if a face is not a triangle."""
    if not mesh.is_triangular():
        raise GeometryError(
            .unsupported, t"{name}: the mesh is not all triangles"
        )


def _target_length(
    geom: VertexPositionGeometry, options: RemeshOptions, name: StringLiteral
) raises GeometryError -> Float64:
    """Returns the flat target length: the option, or if it is negative,
    `-t` times the mean edge length."""
    var target = options.target_edge_length
    if target < 0.0:
        ref mesh = geom.mesh()
        var mean = 0.0
        for e in mesh.edges():
            mean += geom.edge_length(e)
        mean /= Float64(mesh.n_edges())
        target = abs(target * mean)
    if not (target > 0.0 and isfinite(target)):
        raise GeometryError(
            .value,
            (
                t"{name}: the target edge length must be positive and finite,"
                t" not {target}"
            ),
        )
    return target
