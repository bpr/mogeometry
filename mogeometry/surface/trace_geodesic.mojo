# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# trace_geodesic.h and src/surface/trace_geodesic.cpp (commit 019669d, MIT
# License, Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Traces straightest paths (geodesics) on a triangle mesh.

From a point and a tangent vector, `trace_geodesic()` walks straight
across each face and unfolds into the next until the vector's length is
used up (the discrete exponential map). Each face is crossed in
barycentric coordinates, which keeps the walk robust near edges and
vertices; the direction is carried between faces in the halfedges'
frames.

The vector is in the start point's tangent space: a vertex's
(`halfedge_vectors_in_vertex`, with its angle scaled to the vertex's
angle sum), an edge's (along its halfedge, rotated a quarter turn into
the face on its left), or a face's (`halfedge_vectors_in_face`). The
path ends in a face, or on an edge where it meets the boundary or a
barrier edge (`hit_boundary`), or after `max_iters` crossings.
`trim_trace_result()` cleans up the end of a path aimed at a vertex.

*Differences from geometry-central:* a zero vector ends at the start
point (geometry-central leaves the end point unset); a trace that stops
on the edge it starts from, at the boundary, keeps its whole length
unused (geometry-central subtracts an uninitialized value); a trace
whose end is within rounding (1e-9 of the step) of the edge it would
cross ends in its face, on that edge (geometry-central steps 1e-9 of the
length into the next face, so a trace aimed at an edge ends up to 1e-9
past it: the vertices its signpost triangulation inserted on marked edges
of a wavy grid landed 1.1e-9 off them); `max_iters` is -1 for no limit;
`trim_trace_result()` takes the mesh. The Cartesian to barycentric
conversions solve by Cramer's rule rather than Eigen's QR
(`barycentric_coordinate_helpers`), so results agree with
geometry-central's up to rounding.

Examples:

```mojo
var r = trace_geodesic(geom, SurfacePoint(v), Vector2(0.3, 0.1))
var end = r.end_point  # a point in a face (or on the boundary)
var opts = TraceOptions(include_path=True)
var r2 = trace_geodesic(geom, SurfacePoint(f, bary), dir, opts)
ref crossings = r2.path_points  # start, edge crossings, end
```
"""

from std.math import inf, isfinite

from mogeometry.errors import GeometryError
from mogeometry.surface.barycentric_coordinate_helpers import (
    barycentric_displacement_to_cartesian,
    cartesian_vector_to_barycentric,
    halfedge_index_in_triangle,
    is_inside_triangle,
    permute_barycentric_from_canonical,
    permute_barycentric_to_canonical,
    project_inside_triangle,
)
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.halfedge_element_types import (
    Edge,
    EdgeData,
    Face,
    Halfedge,
    Vertex,
)
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.surface_point import (
    SurfacePoint,
    SurfacePointType,
    _check_point,
)
from mogeometry.utilities.element import _check_element
from mogeometry.utilities.utilities import PI, clamp, fmax, fmin
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3

comptime _EPS_TIGHT = 1e-12
"""The tight tolerance of geometry-central's tracer."""
comptime _EPS_LOOSE = 1e-9
"""The loose tolerance of geometry-central's tracer."""


struct TraceGeodesicResult(Copyable, Movable):
    """Holds the outcome of `trace_geodesic()`.

    This is geometry-central's `TraceGeodesicResult`.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var end_point: SurfacePoint
    """Where the trace ended."""
    var path_points: List[SurfacePoint]
    """The start point, each edge crossing, and the end point (only if
    `TraceOptions.include_path`)."""
    var ending_dir: Vector2
    """The direction of arrival at the end point, in its tangent space
    (a face's, or an edge's)."""
    var hit_boundary: Bool
    """Whether the trace stopped early at the boundary or a barrier
    edge."""
    var has_path: Bool
    """Whether `path_points` was filled in."""
    var length: Float64
    """The length traced: the vector's, unless it stopped early."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self):
        """Makes an empty result."""
        self.end_point = SurfacePoint()
        self.path_points = List[SurfacePoint]()
        self.ending_dir = Vector2.zero()
        self.hit_boundary = False
        self.has_path = False
        self.length = 0.0


struct TraceOptions(Copyable, Movable):
    """Holds how `trace_geodesic()` traces.

    This is geometry-central's `TraceOptions`.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var include_path: Bool
    """Record the path's points."""
    var error_on_problem: Bool
    """Raise on numerical trouble instead of ending the trace there."""
    var barrier_edges: Optional[EdgeData[Bool]]
    """Edges the trace stops at, as at the boundary."""
    var max_iters: Int
    """The most edge crossings, or -1 for no limit."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self,
        *,
        include_path: Bool = False,
        error_on_problem: Bool = False,
        var barrier_edges: Optional[EdgeData[Bool]] = None,
        max_iters: Int = -1,
    ):
        """Makes the options (geometry-central's defaults by default).

        Args:
            include_path: Record the path's points (defaults to False).
            error_on_problem: Raise on numerical trouble (defaults to
                False).
            barrier_edges: Edges the trace stops at (defaults to none).
            max_iters: The most edge crossings, or -1 for no limit
                (defaults to -1).
        """
        self.include_path = include_path
        self.error_on_problem = error_on_problem
        self.barrier_edges = barrier_edges^
        self.max_iters = max_iters


# ===----------------------------------------------------------------------=== #
# Tracing in a face
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _Step(Copyable, Movable):
    """Holds the outcome of one step.

    Either the trace ended (`terminated`: at `end_point`, arriving along
    `incoming`), or it crossed `cross_he` at `t_cross` with `dir`,
    `length` left, measured against `cross_he`.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var terminated: Bool
    """Whether the trace ended in this step."""
    var cross_he: Halfedge
    """The halfedge crossed, if the trace goes on."""
    var t_cross: Float64
    """Where along `cross_he` it was crossed."""
    var dir: Vector2
    """The direction, in `cross_he`'s frame."""
    var length: Float64
    """The length left to trace."""
    var end_point: SurfacePoint
    """Where the trace ended, if it did."""
    var incoming: Vector2
    """The direction of arrival at `end_point`."""

    # ===------------------------------------------------------------------=== #
    # Factory methods
    # ===------------------------------------------------------------------=== #

    @staticmethod
    def ended(
        end_point: SurfacePoint, incoming: Vector2, length: Float64
    ) -> Self:
        """Returns the step of a trace that ended."""
        return Self(
            True, Halfedge(), 0.0, Vector2.zero(), length, end_point, incoming
        )


def _t_to_edge(mesh: ManifoldSurfaceMesh, he: Halfedge, t: Float64) -> Float64:
    """Returns a position along a halfedge as one along its edge."""
    return t if he == mesh.halfedge(mesh.edge(he)) else 1.0 - t


def _vec_to_edge(
    mesh: ManifoldSurfaceMesh, he: Halfedge, v: Vector2
) -> Vector2:
    """Returns a vector in a halfedge's frame in its edge's frame."""
    return v if he == mesh.halfedge(mesh.edge(he)) else -v


def _is_barrier(options: TraceOptions, e: Edge) -> Bool:
    """Returns whether an edge is a barrier edge."""
    if case .some(ref barrier_edges) = options.barrier_edges:
        return barrier_edges[e]
    return False


def _corners(
    geom: Some[IntrinsicGeometry], face: Face
) -> Tuple[Vector2, Vector2, Vector2]:
    """Returns the face's vertices in its plane: the first at the origin,
    the second along the x axis."""
    ref mesh = geom.mesh()
    ref vectors = geom.halfedge_vectors_in_face()
    var he = mesh.halfedge(face)
    return (
        Vector2(0.0, 0.0),
        vectors[he],
        -vectors[mesh.next(mesh.next(he))],
    )


def _corner(c: Tuple[Vector2, Vector2, Vector2], k: Int) -> Vector2:
    """Returns corner `k` of `_corners()`."""
    if k == 0:
        return c[0]
    if k == 1:
        return c[1]
    return c[2]


def _trace_in_face_barycentric(
    geom: Some[IntrinsicGeometry],
    face: Face,
    start: Vector3,
    vec_bary: Vector3,
    vec_dir: Vector2,
    vec_len: Float64,
    hittable: SIMD[.bool, 4],
    options: TraceOptions,
) raises GeometryError -> _Step:
    """Takes the general step: from `start` along `vec_bary` (the same
    vector as `vec_dir * vec_len` in the face's plane), ending in the face
    or crossing the first hittable edge it reaches."""
    ref mesh = geom.mesh()
    var c = _corners(geom, face)
    if start.sum() < 0.5 and options.error_on_problem:
        raise GeometryError(.value, "trace_geodesic: bad barycentric point")
    var end = start + vec_bary
    if is_inside_triangle(end):
        return _Step.ended(SurfacePoint(face, end), vec_dir, 0.0)

    # the nearest crossing of a hittable edge the vector points out of
    var t_ray = inf[.float64]()
    var cross_he = Halfedge()
    var i_opp = -777
    var curr = mesh.halfedge(face)
    for i in range(3):
        curr = mesh.next(curr)  # opposite vertex i
        var raw = -start[i] / vec_bary[i]
        if not hittable[(i + 1) % 3] or vec_bary[i] >= 0:
            continue
        if raw < t_ray:
            t_ray = raw
            cross_he = curr
            i_opp = i
    # the end is within rounding of the edge: end on it, in this face
    # (geometry-central steps a 1e-9 of the length into the next face)
    if cross_he != Halfedge() and t_ray >= 1.0 - _EPS_LOOSE:
        return _Step.ended(
            SurfacePoint(face, project_inside_triangle(end)), vec_dir, 0.0
        )
    t_ray = clamp(t_ray, 0.0, 1.0 - _EPS_LOOSE)

    if cross_he == Halfedge():
        if options.error_on_problem:
            raise GeometryError(
                .internal,
                "trace_geodesic: no halfedge intersection was selected",
            )
        return _Step.ended(SurfacePoint(face, start), vec_dir, 0.0)

    var on_edge = start + t_ray * vec_bary
    var t_cross = on_edge[(i_opp + 2) % 3] / (
        on_edge[(i_opp + 1) % 3] + on_edge[(i_opp + 2) % 3]
    )
    t_cross = clamp(t_cross, 0.0, 1.0)

    # the vector, shortened, in the frame of the crossed halfedge
    var remaining = (1.0 - t_ray) * vec_len
    var crossing = _corner(c, (i_opp + 2) % 3) - _corner(c, (i_opp + 1) % 3)
    var dir_in_he = vec_dir / crossing.normalize()
    if not (isfinite(dir_in_he.x) and isfinite(dir_in_he.y)):
        if options.error_on_problem:
            raise GeometryError(
                .internal,
                (
                    "trace_geodesic: bad value transforming to a new edge (a"
                    " zero-length edge?)"
                ),
            )

    # stop at the boundary or a barrier
    if not mesh.is_interior(mesh.twin(cross_he)) or _is_barrier(
        options, mesh.edge(cross_he)
    ):
        return _Step.ended(
            SurfacePoint(
                mesh.edge(cross_he), _t_to_edge(mesh, cross_he, t_cross)
            ),
            dir_in_he,
            remaining,
        )
    return _Step(
        False,
        cross_he,
        t_cross,
        dir_in_he,
        remaining,
        SurfacePoint(),
        Vector2.zero(),
    )


def _trace_towards_edge(
    geom: Some[IntrinsicGeometry],
    towards_he: Halfedge,
    vec_dir: Vector2,
    vec_len: Float64,
    options: TraceOptions,
) raises GeometryError -> _Step:
    """Takes a step from the vertex opposite `towards_he`, into its
    face."""
    ref mesh = geom.mesh()
    var face = mesh.face(towards_he)
    var root = mesh.next(mesh.next(towards_he))
    var c = _corners(geom, face)
    var canonical = (
        cartesian_vector_to_barycentric(c[0], c[1], c[2], vec_dir) * vec_len
    )
    var from_root = permute_barycentric_from_canonical(mesh, canonical, root)
    # project the vector into the wedge, keeping the sum 0
    from_root.x = fmin(from_root.x, _EPS_TIGHT)
    from_root.y = fmax(from_root.y, 0.0)
    from_root.z = fmax(from_root.z, 0.0)
    var diff = -from_root.sum()
    if diff > 0:
        from_root.y += diff / 2
        from_root.z += diff / 2
    else:
        from_root.x += diff
    var k = halfedge_index_in_triangle(mesh, root)
    var start = Vector3.zero()
    start[k] = 1.0
    var fixed = permute_barycentric_to_canonical(mesh, from_root, root)
    var hittable = SIMD[.bool, 4](fill=False)
    hittable[(k + 1) % 3] = True
    return _trace_in_face_barycentric(
        geom, face, start, fixed, vec_dir, vec_len, hittable, options
    )


def _trace_from_edge_into_face(
    geom: Some[IntrinsicGeometry],
    from_he: Halfedge,
    t_from: Float64,
    dir_in_he: Vector2,
    vec_len: Float64,
    options: TraceOptions,
) raises GeometryError -> _Step:
    """Takes a step into the face across `from_he`, from `t_from` along
    it, with the direction in `from_he`'s frame."""
    ref mesh = geom.mesh()
    var face_he = mesh.twin(from_he)
    var face = mesh.face(face_he)
    var c = _corners(geom, face)
    # make the direction point into the face
    var d = -dir_in_he
    d.y = fmax(d.y, _EPS_LOOSE)
    var he_dir = geom.halfedge_vectors_in_face()[face_he].normalize()
    var dir_in_face = he_dir * d
    var canonical = cartesian_vector_to_barycentric(
        c[0], c[1], c[2], dir_in_face
    )
    var from_edge = permute_barycentric_from_canonical(mesh, canonical, face_he)
    from_edge.z = fmax(from_edge.z, _EPS_TIGHT)
    var diff = -from_edge.sum()
    if diff > 0:
        from_edge.z += diff
    else:
        from_edge.x += diff / 3.0
        from_edge.y += diff / 3.0
        from_edge.z += diff / 3.0
    var t = clamp(t_from, 0.0, 1.0)
    var k = halfedge_index_in_triangle(mesh, face_he)
    var start = Vector3.zero()
    # t is along the twin, so the ends swap
    start[k] = t
    start[(k + 1) % 3] = 1.0 - t
    var fixed = permute_barycentric_to_canonical(mesh, from_edge, face_he)
    var hittable = SIMD[.bool, 4](fill=True)
    hittable[k] = False
    return _trace_in_face_barycentric(
        geom,
        face,
        start,
        fixed * vec_len,
        dir_in_face,
        vec_len,
        hittable,
        options,
    )


def _trace_from_edge(
    geom: Some[IntrinsicGeometry],
    e: Edge,
    t_edge: Float64,
    dir: Vector2,
    vec_len: Float64,
    options: TraceOptions,
) raises GeometryError -> _Step:
    """Takes the first step from a point on an edge, the direction in the
    edge's frame."""
    ref mesh = geom.mesh()
    var t = clamp(t_edge, 0.0, 1.0)
    var trace_he: Halfedge
    var he_dir: Vector2
    if dir.y >= 0.0:
        trace_he = mesh.twin(mesh.halfedge(e))
        he_dir = -dir
        t = 1.0 - t
    else:
        trace_he = mesh.halfedge(e)
        if not mesh.is_interior(mesh.twin(trace_he)) or _is_barrier(options, e):
            return _Step.ended(SurfacePoint(e, t), dir, vec_len)
        he_dir = dir
    return _trace_from_edge_into_face(
        geom, trace_he, t, he_dir, vec_len, options
    )


def _trace_from_face(
    geom: Some[IntrinsicGeometry],
    face: Face,
    bary: Vector3,
    dir: Vector2,
    vec_len: Float64,
    options: TraceOptions,
) raises GeometryError -> _Step:
    """Takes the first step from a point in a face."""
    var c = _corners(geom, face)
    var vec_bary = (
        cartesian_vector_to_barycentric(c[0], c[1], c[2], dir) * vec_len
    )
    return _trace_in_face_barycentric(
        geom,
        face,
        bary,
        vec_bary,
        dir,
        vec_len,
        SIMD[.bool, 4](fill=True),
        options,
    )


def _trace_from_vertex(
    geom: Some[IntrinsicGeometry],
    v: Vertex,
    dir: Vector2,
    vec_len: Float64,
    options: TraceOptions,
) raises GeometryError -> _Step:
    """Takes the first step from a vertex: into the wedge (corner) the
    direction points into, the angle unscaled from the vertex's tangent
    space to the face's."""
    ref mesh = geom.mesh()
    ref in_vertex = geom.halfedge_vectors_in_vertex()
    var wedge = Halfedge()
    var relative = Vector2.zero()
    # if rounding puts the direction in no wedge, follow the nearest edge
    var min_cross = inf[.float64]()
    var min_he = Halfedge()
    var min_dir = Vector2.zero()
    var curr = mesh.halfedge(v)
    while True:
        if not mesh.is_interior(curr):
            break
        var next_he = mesh.twin(mesh.next(mesh.next(curr)))
        var start = in_vertex[curr].normalize()
        var end = in_vertex[next_he].normalize()
        var cross_start = start.cross(dir)
        var cross_end = end.cross(dir)
        if cross_start > 0.0 and cross_end <= 0.0:
            wedge = curr
            relative = dir / start
            break
        if abs(cross_start) < min_cross:
            min_cross = abs(cross_start)
            min_he = curr
            min_dir = Vector2(1.0, _EPS_TIGHT)
        if abs(cross_end) < min_cross:
            min_cross = abs(cross_end)
            min_he = next_he
            min_dir = Vector2(1.0, -_EPS_TIGHT)
        curr = next_he
        if curr == mesh.halfedge(v):
            break

    if wedge == Halfedge():
        return _trace_from_edge(
            geom,
            mesh.edge(min_he),
            _t_to_edge(mesh, min_he, 0.0),
            _vec_to_edge(mesh, min_he, min_dir),
            vec_len,
            options,
        )
    var total = PI if mesh.is_boundary(v) else 2.0 * PI
    relative = relative.pow(geom.vertex_angle_sums()[v] / total).normalize()
    var start_dir = geom.halfedge_vectors_in_face()[wedge].normalize()
    return _trace_towards_edge(
        geom, mesh.next(wedge), relative * start_dir, vec_len, options
    )


def _trace_iterative(
    geom: Some[IntrinsicGeometry],
    mut result: TraceGeodesicResult,
    var step: _Step,
    options: TraceOptions,
) raises GeometryError:
    """Crosses faces until the trace ends, then fills in the result."""
    ref mesh = geom.mesh()
    var iter = 0
    while not step.terminated:
        if options.max_iters >= 0 and iter >= options.max_iters:
            result.end_point = SurfacePoint.along_halfedge(
                mesh, step.cross_he, step.t_cross
            )
            result.ending_dir = step.dir
            result.length -= step.length
            if options.include_path:
                result.path_points.append(result.end_point)
            return
        if options.include_path:
            result.path_points.append(
                SurfacePoint(
                    mesh.edge(step.cross_he),
                    _t_to_edge(mesh, step.cross_he, step.t_cross),
                )
            )
        step = _trace_from_edge_into_face(
            geom, step.cross_he, step.t_cross, step.dir, step.length, options
        )
        iter += 1
    if options.include_path:
        result.path_points.append(step.end_point)
    result.end_point = step.end_point
    result.ending_dir = step.incoming
    result.length -= step.length
    if step.end_point.type == SurfacePointType.EDGE:
        result.hit_boundary = True


def _require(mut geom: Some[IntrinsicGeometry]) raises GeometryError:
    """Requires the quantities a trace reads."""
    geom.require[Quantity.VERTEX_ANGLE_SUMS]()
    geom.require[Quantity.HALFEDGE_VECTORS_IN_VERTEX]()
    geom.require[Quantity.HALFEDGE_VECTORS_IN_FACE]()


def _unrequire(mut geom: Some[IntrinsicGeometry]) raises GeometryError:
    """Unrequires the quantities a trace reads."""
    geom.unrequire[Quantity.VERTEX_ANGLE_SUMS]()
    geom.unrequire[Quantity.HALFEDGE_VECTORS_IN_VERTEX]()
    geom.unrequire[Quantity.HALFEDGE_VECTORS_IN_FACE]()


# ===----------------------------------------------------------------------=== #
# Tracing
# ===----------------------------------------------------------------------=== #


def trace_geodesic(
    mut geom: Some[IntrinsicGeometry],
    start: SurfacePoint,
    trace_vec: Vector2,
    options: TraceOptions = TraceOptions(),
) raises GeometryError -> TraceGeodesicResult:
    """Traces the straightest path from a point along a tangent vector,
    for the vector's length.

    Args:
        geom: The geometry of a triangle mesh.
        start: The start point.
        trace_vec: The vector, in the start point's tangent space (see
            the module doc string).
        options: How to trace (defaults to `TraceOptions()`).

    Returns:
        The end point, the path if asked for, the arriving direction, and
        the length traced.

    Raises:
        GeometryError: If `options.error_on_problem` and the trace runs into
            numerical trouble, a face is not a triangle, or `start` is at an
            element the mesh does not have (out of range or deleted).
    """
    _check_point(geom.mesh(), start, "trace_geodesic")
    _require(geom)
    var result = TraceGeodesicResult()
    result.has_path = options.include_path
    if options.include_path:
        result.path_points.append(start)
    if trace_vec.norm2() == 0:
        _unrequire(geom)
        if options.error_on_problem:
            raise GeometryError(.geometry, "trace_geodesic: a zero vector")
        result.end_point = start
        return result^
    var length = trace_vec.norm()
    var dir = trace_vec.unit()
    result.length = length
    var step: _Step
    match start.type:
        case .VERTEX:
            step = _trace_from_vertex(geom, start.vertex, dir, length, options)
        case .EDGE:
            step = _trace_from_edge(
                geom, start.edge, start.t_edge, dir, length, options
            )
        case _:
            step = _trace_from_face(
                geom, start.face, start.face_coords, dir, length, options
            )
    _trace_iterative(geom, result, step^, options)
    _unrequire(geom)
    return result^


def trace_geodesic(
    mut geom: Some[IntrinsicGeometry],
    start_face: Face,
    start_bary: Vector3,
    trace_bary_vec: Vector3,
    options: TraceOptions = TraceOptions(),
) raises GeometryError -> TraceGeodesicResult:
    """Traces the straightest path from a point in a face along a
    barycentric displacement in it.

    This is geometry-central's overload with barycentric arguments.

    Args:
        geom: The geometry of a triangle mesh.
        start_face: The start face.
        start_bary: The start point's barycentric coordinates (projected
            into the face).
        trace_bary_vec: The displacement (shifted to sum to 0).
        options: How to trace (defaults to `TraceOptions()`).

    Returns:
        As the other `trace_geodesic()` overload.

    Raises:
        GeometryError: If `options.error_on_problem` and the trace runs into
            numerical trouble, a face is not a triangle, or `start_face` is not
            a face of the mesh (out of range or deleted).
    """
    _check_element(geom.mesh(), start_face, "trace_geodesic")
    _require(geom)
    var result = TraceGeodesicResult()
    result.has_path = options.include_path
    if options.include_path:
        result.path_points.append(SurfacePoint(start_face, start_bary))
    if trace_bary_vec.norm2() == 0:
        _unrequire(geom)
        if options.error_on_problem:
            raise GeometryError(.geometry, "trace_geodesic: a zero vector")
        result.end_point = SurfacePoint(start_face, start_bary)
        return result^
    var bary = project_inside_triangle(start_bary)
    var vec = trace_bary_vec - Vector3.constant(trace_bary_vec.sum() / 3)
    var c = _corners(geom, start_face)
    var cartesian = barycentric_displacement_to_cartesian(c[0], c[1], c[2], vec)
    result.length = cartesian.norm()
    var step = _trace_in_face_barycentric(
        geom,
        start_face,
        bary,
        vec,
        cartesian.unit(),
        cartesian.norm(),
        SIMD[.bool, 4](fill=True),
        options,
    )
    _trace_iterative(geom, result, step^, options)
    _unrequire(geom)
    return result^


def trim_trace_result(
    mesh: ManifoldSurfaceMesh, mut result: TraceGeodesicResult, target: Vertex
) -> Bool:
    """Cleans up the end of a path that was aimed at a vertex.

    Drops the trailing points in faces, at vertices, and on edges at the
    target (rounding noise once the path is in its one-ring), as
    geometry-central does. The ending direction becomes undefined if
    anything is dropped.

    Args:
        mesh: The mesh.
        result: A result with its path.
        target: The vertex the trace was aimed at.

    Returns:
        Whether the path now ends in the target's one-ring.
    """
    comptime T = SurfacePointType
    while len(result.path_points) > 1:
        var b = result.path_points[len(result.path_points) - 1]
        var drop = b.type != T.EDGE
        if b.type == T.EDGE:
            var h = mesh.halfedge(b.edge)
            drop = (
                mesh.vertex(h) == target or mesh.vertex(mesh.twin(h)) == target
            )
        if not drop:
            break
        _ = result.path_points.pop()
        result.ending_dir = Vector2.undefined()
    if len(result.path_points) == 0:
        return False
    var b = result.path_points[len(result.path_points) - 1]
    if b.type == T.VERTEX:
        if b.vertex == target:
            return True
        for n in mesh.adjacent_vertices(b.vertex):
            if n == target:
                return True
        return False
    if b.type == T.EDGE:
        var h = mesh.halfedge(b.edge)
        return (
            mesh.vertex(h) == target
            or mesh.vertex(mesh.twin(h)) == target
            or mesh.vertex(mesh.next(mesh.next(h))) == target
            or mesh.vertex(mesh.next(mesh.next(mesh.twin(h)))) == target
        )
    for v in mesh.adjacent_vertices(b.face):
        if v == target:
            return True
    return False
