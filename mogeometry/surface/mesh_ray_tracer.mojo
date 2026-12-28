# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# mesh_ray_tracer.h and src/surface/mesh_ray_tracer.cpp (commit 019669d,
# MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors), and the watertight ray-triangle test of
# nanort (https://github.com/lighttransport/nanort, MIT License, Copyright
# (c) 2015 - Present: Light Transport Entertainment Inc.), which
# geometry-central traces with; see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Traces rays against a triangle mesh.

`MeshRayTracer` builds a bounding volume hierarchy over a triangle mesh
(a geometry's mesh, or a `SimplePolygonMesh` of triangles) and finds
where a ray first meets it: `trace(origin, direction)` returns a
`RayHitResult` with the distance, the face, and the hit point's
barycentric coordinates in the face. `to_surface_point` turns a hit into
a `SurfacePoint`.

geometry-central traces with nanort's BVH; the port builds its own (a
binned surface area heuristic over the triangles' centroids), and tests
triangles with nanort's watertight test (Woop, Benthin, and Wald,
"Watertight Ray/Triangle Intersection", JCGT 2013): a ray that meets
the mesh where faces share an edge or a vertex hits at least one of
them, never slipping between.

*Differences from geometry-central:*

- `t` is the distance along the ray, as geometry-central's header says,
  whatever `direction`'s length. geometry-central's is in multiples of
  `direction` (nanort's ray parameter), so it is the distance only for a
  unit direction, and its minimum and maximum are compared in those
  multiples.
- No maximum distance by default. geometry-central's rays end at 10
  times the mesh's bounding box diagonal, so a ray from farther away
  misses. `trace` takes the minimum and maximum distances as optional
  arguments; the minimum defaults to geometry-central's, `1e-6` times
  the diagonal (so a ray from a point on the mesh does not hit the face
  it starts on).
- The diagonal is that of the vertices the triangles use (geometry-central
  takes every vertex, so an unused one far away changes it).
- When the ray meets several faces at exactly the same distance (through
  a shared edge or vertex), the face with the smallest index is reported,
  wherever the BVH puts them (geometry-central reports the last its
  traversal tests).
- The watertight test needs each edge function computed exactly
  negated for the two faces of an edge. nanort writes it as a difference
  of two products, which is antisymmetric only if neither is fused into
  a multiply-add; the port orders each edge's two vertices canonically
  and fuses explicitly, so the property holds whatever the compiler does.
- `face_coords` are the three edge functions over their sum, so none is
  negative (geometry-central's first is `1 - u - v`, which can come out
  slightly negative at an edge).
- Raises on a zero or non-finite direction, a non-finite origin, a
  vertex of a triangle that is not finite, or a face index out of range
  (geometry-central divides by zero, reads out of bounds, or misses).
- `face_index` of a hit on a geometry's mesh is the face's index, which
  is geometry-central's when the mesh is compressed.
- `to_surface_point(hit, mesh)` raises for a miss or a face not in the
  mesh, as geometry-central's raises for a miss.

Examples:

```mojo
var geom = read_manifold_surface_mesh("bunny.obj")
var tracer = MeshRayTracer(geom)
var hit = tracer.trace(Vector3(0, 0, -5), Vector3(0, 0, 1))
if hit.hit:
    var p = to_surface_point(hit, geom.mesh())
```
"""

from std.math import inf, isnan

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.embedded_geometry_interface import EmbeddedGeometry
from mogeometry.surface.halfedge_element_types import Face
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.simple_polygon_mesh import SimplePolygonMesh
from mogeometry.surface.surface_point import SurfacePoint
from mogeometry.utilities.element import INVALID_IND
from mogeometry.utilities.vector3 import Vector3


# ===----------------------------------------------------------------------=== #
# Results
# ===----------------------------------------------------------------------=== #


struct RayHitResult(ImplicitlyCopyable, Movable, Writable):
    """Holds where a ray first meets a mesh, or that it misses."""

    var hit: Bool
    """Whether the ray meets the mesh."""
    var t: Float64
    """The distance along the ray to the hit (infinity for a miss)."""
    var face_index: Int
    """The face hit (`INVALID_IND` for a miss): its index in the
    `SimplePolygonMesh`'s polygons, or the face's index in a geometry's
    mesh."""
    var face_coords: Vector3
    """The hit point's barycentric coordinates in the face, in the order of
    the face's vertices (zero for a miss)."""

    def __init__(out self):
        """Makes a miss."""
        self.hit = False
        self.t = inf[.float64]()
        self.face_index = INVALID_IND
        self.face_coords = Vector3.zero()

    def __init__(out self, t: Float64, face_index: Int, face_coords: Vector3):
        """Makes a hit.

        Args:
            t: The distance along the ray.
            face_index: The face hit.
            face_coords: The barycentric coordinates in the face.
        """
        self.hit = True
        self.t = t
        self.face_index = face_index
        self.face_coords = face_coords

    def write_to(self, mut writer: Some[Writer]):
        """Writes the result.

        Args:
            writer: The writer to write to.
        """
        if self.hit:
            writer.write(
                "RayHitResult(t=",
                self.t,
                ", face=",
                self.face_index,
                ", coords=",
                self.face_coords,
                ")",
            )
        else:
            writer.write("RayHitResult(miss)")


def to_surface_point(
    hit: RayHitResult, mesh: ManifoldSurfaceMesh
) raises GeometryError -> SurfacePoint:
    """Returns a hit as a point in its face.

    Args:
        hit: A hit from a tracer built from `mesh` (or its geometry).
        mesh: The mesh.

    Returns:
        The point in face `hit.face_index` with `hit.face_coords`.

    Raises:
        GeometryError: If `hit` is a miss, or its face is not a live face of
            `mesh`.
    """
    if not hit.hit:
        raise GeometryError(
            .state, "to_surface_point: the RayHitResult is not a hit"
        )
    if not (0 <= hit.face_index < mesh.face_index_size()) or mesh.is_dead(
        Face(hit.face_index)
    ):
        raise GeometryError(
            .index,
            t"to_surface_point: face {hit.face_index} is not in the mesh",
        )
    return SurfacePoint(Face(hit.face_index), hit.face_coords)


# ===----------------------------------------------------------------------=== #
# The tracer
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct _Node(ImplicitlyCopyable, Movable):
    """One BVH node: its box, and its triangles (a leaf, `count > 0`) or
    children (`first` and `first + 1`)."""

    var lower: Vector3
    var upper: Vector3
    var first: Int
    var count: Int
    var axis: Int


@fieldwise_init
struct _Ray(ImplicitlyCopyable, Movable):
    """A ray prepared for the watertight test: the shear that takes its
    direction to the `z` axis, and the inverse direction for the boxes."""

    var origin: Vector3
    var inverse: Vector3
    var kx: Int
    var ky: Int
    var kz: Int
    var sx: Float64
    var sy: Float64
    var sz: Float64


@fieldwise_init
struct _Crossing(ImplicitlyCopyable, Movable):
    """A triangle the ray meets: its ray parameter and unnormalized
    barycentric coordinates (`u + v + w` is `det`)."""

    var t: Float64
    var u: Float64
    var v: Float64
    var w: Float64
    var det: Float64


@fieldwise_init
struct _Crossings(ImplicitlyCopyable, Movable):
    """How many triangles a ray crosses, and whether one of the crossings
    is on a triangle's edge or vertex (where two triangles may count one
    crossing twice)."""

    var count: Int
    var ambiguous: Bool


struct MeshRayTracer(Movable):
    """Finds where rays first meet a triangle mesh, through a bounding
    volume hierarchy built once.
    """

    var _positions: List[Vector3]
    # the triangles in leaf order: three vertices each, and their faces
    var _vertices: List[Int]
    var _faces: List[Int]
    var _nodes: List[_Node]
    var _length_scale: Float64

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self, mut geom: Some[EmbeddedGeometry]
    ) raises GeometryError:
        """Builds a tracer for a geometry's mesh, at its vertex positions.

        Args:
            geom: The geometry; its mesh must be triangular.

        Raises:
            GeometryError: If a face is not a triangle, or a vertex position is
                not finite.
        """
        geom.require[Quantity.VERTEX_POSITIONS]()
        ref mesh = geom.mesh()
        ref position = geom.vertex_positions()
        var positions = List[Vector3](
            length=mesh.vertex_index_size(), fill=Vector3.zero()
        )
        for v in mesh.vertices():
            positions[v.index()] = position[v]
        var vertices = List[Int](capacity=3 * mesh.n_faces())
        var faces = List[Int](capacity=mesh.n_faces())
        for f in mesh.faces():
            if mesh.degree(f) != 3:
                geom.unrequire[Quantity.VERTEX_POSITIONS]()
                raise GeometryError(
                    .unsupported, "MeshRayTracer: mesh must be triangulated"
                )
            for v in mesh.adjacent_vertices(f):
                vertices.append(v.index())
            faces.append(f.index())
        geom.unrequire[Quantity.VERTEX_POSITIONS]()
        self = Self(positions^, vertices^, faces^)

    def __init__(out self, mesh: SimplePolygonMesh) raises GeometryError:
        """Builds a tracer for a polygon soup of triangles.

        Args:
            mesh: The soup; every polygon must be a triangle.

        Raises:
            GeometryError: If a polygon is not a triangle, a vertex index is out
                of range, or a vertex a triangle uses is not finite.
        """
        var vertices = List[Int](capacity=3 * len(mesh.polygons))
        var faces = List[Int](capacity=len(mesh.polygons))
        for f in range(len(mesh.polygons)):
            ref poly = mesh.polygons[f]
            if len(poly) != 3:
                raise GeometryError(
                    .unsupported, "MeshRayTracer: mesh must be triangulated"
                )
            for i in poly:
                vertices.append(i)
            faces.append(f)
        self = Self(mesh.vertex_coordinates.copy(), vertices^, faces^)

    def __init__(
        out self,
        var positions: List[Vector3],
        var vertices: List[Int],
        var faces: List[Int],
    ) raises GeometryError:
        """Builds a tracer for triangles given by their vertices.

        Args:
            positions: The vertex positions.
            vertices: Three vertex indices per triangle.
            faces: The face each triangle reports when hit.

        Raises:
            GeometryError: If a vertex index is out of range, or a vertex a
                triangle uses is not finite.
        """
        var n = len(faces)
        var lower = Vector3.constant(inf[.float64]())
        var upper = -lower
        for i in vertices:
            if not (0 <= i < len(positions)):
                raise GeometryError(
                    .index, t"MeshRayTracer: vertex index {i} out of range"
                )
            var p = positions[i]
            if not p.is_finite():
                raise GeometryError(
                    .geometry, t"MeshRayTracer: vertex {i} is not finite"
                )
            lower = lower.componentwise_min(p)
            upper = upper.componentwise_max(p)
        self._length_scale = (upper - lower).norm() if n > 0 else 0.0
        self._nodes = List[_Node]()
        var order = _build(positions, vertices, self._nodes)
        self._vertices = List[Int](capacity=3 * n)
        self._faces = List[Int](capacity=n)
        for k in order:
            for j in range(3):
                self._vertices.append(vertices[3 * k + j])
            self._faces.append(faces[k])
        self._positions = positions^

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def length_scale(self) -> Float64:
        """Returns the diagonal of the bounding box of the mesh's vertices,
        the scale of the default minimum distance.

        Returns:
            The diagonal (0 for a mesh without faces).
        """
        return self._length_scale

    def trace(
        self,
        origin: Vector3,
        direction: Vector3,
        min_distance: Optional[Float64] = None,
        max_distance: Float64 = inf[.float64](),
    ) raises GeometryError -> RayHitResult:
        """Finds where a ray first meets the mesh.

        Args:
            origin: Where the ray starts.
            direction: Its direction (need not be a unit vector).
            min_distance: Hits closer than this are ignored; by default
                `1e-6 * length_scale()`, so that a ray from a point on the
                mesh does not hit the face it starts in.
            max_distance: Hits farther than this are ignored.

        Returns:
            The hit nearest the origin, within the distances, or a miss.

        Raises:
            GeometryError: If `origin` is not finite, `direction` is zero or not
                finite, or the distances are NaN, negative, or out of order.
        """
        var lo = min_distance.or_else(1e-6 * self._length_scale)
        if not origin.is_finite():
            raise GeometryError(
                .geometry, "MeshRayTracer.trace: the origin is not finite"
            )
        if not direction.is_finite() or direction == Vector3.zero():
            raise GeometryError(
                .geometry,
                "MeshRayTracer.trace: the direction must be finite and nonzero",
            )
        if isnan(lo) or isnan(max_distance) or lo < 0.0 or lo > max_distance:
            raise GeometryError(
                .value,
                (
                    "MeshRayTracer.trace: the distances must satisfy"
                    " 0 <= min_distance <= max_distance"
                ),
            )
        if len(self._faces) == 0:
            return RayHitResult()
        var scale = direction.norm()
        var ray = _prepare(origin, direction)
        var t_min = lo / scale
        var best = max_distance / scale
        var best_tri = -1
        var best_hit = _Crossing(0.0, 0.0, 0.0, 0.0, 0.0)
        var stack = List[Int](capacity=64)
        stack.append(0)
        while len(stack) > 0:
            ref node = self._nodes[stack.pop()]
            var span = _box(ray, node.lower, node.upper)
            if span[0] > span[1] or span[0] > best or span[1] < t_min:
                continue
            if node.count == 0:
                # near child last, so it is tested first
                if direction[node.axis] < 0.0:
                    stack.append(node.first)
                    stack.append(node.first + 1)
                else:
                    stack.append(node.first + 1)
                    stack.append(node.first)
                continue
            for k in range(node.first, node.first + node.count):
                guard case .some(c) = self._intersect(ray, k) else:
                    continue
                if c.t < t_min or c.t > best:
                    continue
                if (
                    c.t == best
                    and best_tri >= 0
                    and self._faces[k] >= self._faces[best_tri]
                ):
                    continue
                best = c.t
                best_tri = k
                best_hit = c
        if best_tri < 0:
            return RayHitResult()
        var r = 1.0 / best_hit.det
        return RayHitResult(
            best * scale,
            self._faces[best_tri],
            Vector3(best_hit.u * r, best_hit.v * r, best_hit.w * r),
        )

    def _count_crossings(
        self, origin: Vector3, direction: Vector3, skip_face: Int
    ) -> _Crossings:
        """Counts the triangles a ray crosses beyond its origin, except
        those of face `skip_face`.

        A crossing exactly on a triangle's edge or vertex makes the count
        ambiguous (the triangles there may each count it).
        """
        var ray = _prepare(origin, direction)
        var count = 0
        var ambiguous = False
        var stack = List[Int](capacity=64)
        if len(self._faces) > 0:
            stack.append(0)
        while len(stack) > 0:
            ref node = self._nodes[stack.pop()]
            var span = _box(ray, node.lower, node.upper)
            if span[1] < 0.0 or span[0] > span[1]:
                continue
            if node.count == 0:
                stack.append(node.first)
                stack.append(node.first + 1)
                continue
            for k in range(node.first, node.first + node.count):
                if self._faces[k] == skip_face:
                    continue
                guard case .some(c) = self._intersect(ray, k) else:
                    continue
                if not (c.t > 0.0):
                    continue
                count += 1
                if c.u == 0.0 or c.v == 0.0 or c.w == 0.0:
                    ambiguous = True
        return _Crossings(count, ambiguous)

    def _intersect(self, ray: _Ray, k: Int) -> Optional[_Crossing]:
        """Tests the ray against triangle `k` (in leaf order), by nanort's
        watertight test."""
        var a = self._positions[self._vertices[3 * k]] - ray.origin
        var b = self._positions[self._vertices[3 * k + 1]] - ray.origin
        var c = self._positions[self._vertices[3 * k + 2]] - ray.origin
        var ax = (-ray.sx).fma(a[ray.kz], a[ray.kx])
        var ay = (-ray.sy).fma(a[ray.kz], a[ray.ky])
        var bx = (-ray.sx).fma(b[ray.kz], b[ray.kx])
        var by = (-ray.sy).fma(b[ray.kz], b[ray.ky])
        var cx = (-ray.sx).fma(c[ray.kz], c[ray.kx])
        var cy = (-ray.sy).fma(c[ray.kz], c[ray.ky])
        var u = _edge_function(cx, cy, bx, by)
        var v = _edge_function(ax, ay, cx, cy)
        var w = _edge_function(bx, by, ax, ay)
        if (u < 0.0 or v < 0.0 or w < 0.0) and (u > 0.0 or v > 0.0 or w > 0.0):
            return None
        var det = u + v + w
        if det == 0.0:
            return None
        var az = ray.sz * a[ray.kz]
        var bz = ray.sz * b[ray.kz]
        var cz = ray.sz * c[ray.kz]
        var d = u * az + v * bz + w * cz
        return _Crossing(d / det, u, v, w, det)


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


def _edge_function(
    px: Float64, py: Float64, qx: Float64, qy: Float64
) -> Float64:
    """Returns `px * qy - py * qx`, computed so that swapping the two points
    negates it exactly (the points are taken in a fixed order, with one
    explicit multiply-add)."""
    if px < qx or (px == qx and py < qy):
        return px.fma(qy, -(py * qx))
    if px == qx and py == qy:
        return 0.0
    return -(qx.fma(py, -(qy * px)))


def _prepare(origin: Vector3, direction: Vector3) -> _Ray:
    """Prepares a ray for the watertight test (nanort's
    `PrepareTraversal`)."""
    var kz = 0
    var largest = abs(direction[0])
    if largest < abs(direction[1]):
        kz = 1
        largest = abs(direction[1])
    if largest < abs(direction[2]):
        kz = 2
    var kx = (kz + 1) % 3
    var ky = (kx + 1) % 3
    # keep the triangles' winding
    if direction[kz] < 0.0:
        swap(kx, ky)
    var inverse = Vector3.zero()
    for i in range(3):
        inverse[i] = 1.0 / direction[i]
    return _Ray(
        origin,
        inverse,
        kx,
        ky,
        kz,
        direction[kx] / direction[kz],
        direction[ky] / direction[kz],
        1.0 / direction[kz],
    )


comptime _GAMMA3 = 3.0 * 1.1102230246251565e-16 / (
    1.0 - 3.0 * 1.1102230246251565e-16
)
"""Bounds the relative rounding error of three operations (Pharr, Jakob,
and Humphreys' `gamma(3)`)."""


def _box(ray: _Ray, lower: Vector3, upper: Vector3) -> Tuple[Float64, Float64]:
    """Returns the ray parameters where the ray enters and leaves a box,
    widened by their rounding error so that no box the ray meets is missed
    (entering after leaving means it misses)."""
    var near = -inf[.float64]()
    var far = inf[.float64]()
    for i in range(3):
        var o = ray.origin[i]
        if (
            ray.inverse[i] == inf[.float64]()
            or ray.inverse[i] == -inf[.float64]()
        ):
            # parallel to this axis' slabs
            if o < lower[i] or o > upper[i]:
                return (inf[.float64](), -inf[.float64]())
            continue
        var t0 = (lower[i] - o) * ray.inverse[i]
        var t1 = (upper[i] - o) * ray.inverse[i]
        if t0 > t1:
            swap(t0, t1)
        near = max(near, t0)
        far = min(far, t1)
    var pad = 2.0 * _GAMMA3
    return (near - pad * abs(near), far + pad * abs(far))


def _area(lower: Vector3, upper: Vector3) -> Float64:
    """Returns half a box's surface area (0 for an empty box)."""
    var d = upper - lower
    if d.x < 0.0:
        return 0.0
    return d.x * d.y + d.y * d.z + d.z * d.x


comptime _BINS = 16
comptime _LEAF_SIZE = 4
comptime _MAX_LEAF_SIZE = 16


def _build(
    positions: List[Vector3], vertices: List[Int], mut nodes: List[_Node]
) -> List[Int]:
    """Builds a BVH over the triangles by a binned surface area heuristic
    over their centroids, into `nodes` (the root first), and returns the
    triangles in leaf order."""
    var n = len(vertices) // 3
    var order = List[Int](capacity=n)
    var centroid = List[Vector3](capacity=n)
    var tri_lower = List[Vector3](capacity=n)
    var tri_upper = List[Vector3](capacity=n)
    for k in range(n):
        order.append(k)
        var a = positions[vertices[3 * k]]
        var b = positions[vertices[3 * k + 1]]
        var c = positions[vertices[3 * k + 2]]
        centroid.append((a + b + c) / 3.0)
        tri_lower.append(a.componentwise_min(b).componentwise_min(c))
        tri_upper.append(a.componentwise_max(b).componentwise_max(c))
    nodes = List[_Node]()
    if n == 0:
        return order^
    var big = Vector3.constant(inf[.float64]())
    nodes.append(_Node(big, -big, 0, n, 0))
    # nodes to split: their index (their range is first, count)
    var pending = List[Int]()
    pending.append(0)
    var bin_lower = List[Vector3](length=_BINS, fill=big)
    var bin_upper = List[Vector3](length=_BINS, fill=-big)
    var bin_count = List[Int](length=_BINS, fill=0)
    var bin_of = List[Int](length=n, fill=0)
    var right_area = List[Float64](length=_BINS, fill=0.0)
    var right_count = List[Int](length=_BINS, fill=0)
    while len(pending) > 0:
        var index = pending.pop()
        var start = nodes[index].first
        var count = nodes[index].count
        var end = start + count
        var lower = big
        var upper = -big
        var c_lower = big
        var c_upper = -big
        for i in range(start, end):
            var k = order[i]
            lower = lower.componentwise_min(tri_lower[k])
            upper = upper.componentwise_max(tri_upper[k])
            c_lower = c_lower.componentwise_min(centroid[k])
            c_upper = c_upper.componentwise_max(centroid[k])
        nodes[index].lower = lower
        nodes[index].upper = upper
        if count <= _LEAF_SIZE:
            continue
        var extent = c_upper - c_lower
        var axis = 0
        if extent[1] > extent[axis]:
            axis = 1
        if extent[2] > extent[axis]:
            axis = 2
        var mid = start + count // 2
        if extent[axis] > 0.0:
            # bin the centroids along the axis
            for b in range(_BINS):
                bin_lower[b] = big
                bin_upper[b] = -big
                bin_count[b] = 0
            var scale = Float64(_BINS) / extent[axis]
            for i in range(start, end):
                var k = order[i]
                var b = Int((centroid[k][axis] - c_lower[axis]) * scale)
                b = min(max(b, 0), _BINS - 1)
                bin_of[i] = b
                bin_count[b] += 1
                bin_lower[b] = bin_lower[b].componentwise_min(tri_lower[k])
                bin_upper[b] = bin_upper[b].componentwise_max(tri_upper[k])
            var rl = big
            var ru = -big
            var rc = 0
            for b in range(_BINS - 1, 0, -1):
                rl = rl.componentwise_min(bin_lower[b])
                ru = ru.componentwise_max(bin_upper[b])
                rc += bin_count[b]
                right_area[b] = _area(rl, ru)
                right_count[b] = rc
            # split before bin `split`: cost of traversal 1, of a test 1
            var ll = big
            var lu = -big
            var lc = 0
            var best_cost = inf[.float64]()
            var split = -1
            for b in range(1, _BINS):
                ll = ll.componentwise_min(bin_lower[b - 1])
                lu = lu.componentwise_max(bin_upper[b - 1])
                lc += bin_count[b - 1]
                if lc == 0 or right_count[b] == 0:
                    continue
                var cost = _area(ll, lu) * Float64(lc) + right_area[
                    b
                ] * Float64(right_count[b])
                if cost < best_cost:
                    best_cost = cost
                    split = b
            var node_area = _area(lower, upper)
            var leaf_cost = Float64(count) * node_area
            if (
                split > 0
                and count <= _MAX_LEAF_SIZE
                and node_area + best_cost >= leaf_cost
            ):
                continue
            if split > 0:
                # partition by bin, keeping each side's order
                var left = List[Int](capacity=count)
                var right = List[Int](capacity=count)
                for i in range(start, end):
                    if bin_of[i] < split:
                        left.append(order[i])
                    else:
                        right.append(order[i])
                mid = start + len(left)
                for i in range(len(left)):
                    order[start + i] = left[i]
                for i in range(len(right)):
                    order[mid + i] = right[i]
        nodes[index].first = len(nodes)
        nodes[index].count = 0
        nodes[index].axis = axis
        nodes.append(_Node(big, -big, start, mid - start, 0))
        nodes.append(_Node(big, -big, mid, end - mid, 0))
        pending.append(len(nodes) - 1)
        pending.append(len(nodes) - 2)
    return order^
