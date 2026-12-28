# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# quadric_error_simplification.h and src/surface/
# quadric_error_simplification.cpp (commit 019669d, MIT License, Copyright
# (c) 2017-2019 Nicholas Sharp and the geometry-central contributors); see
# NOTICE.
# ===----------------------------------------------------------------------=== #
"""Simplifies a triangle mesh by collapsing edges in order of their quadric
error (Garland and Heckbert 1997).

Each vertex carries a `Quadric`: the sum of the squared distances to the
planes of the faces around it (and, at an open boundary, to planes
through its boundary edges, perpendicular to their faces). Collapsing an
edge merges its ends' quadrics and puts the vertex where the sum is
least; that least sum is the collapse's cost. `quadric_error_simplify`
collapses edges cheapest first, re-costing the edges around each merged
vertex, until the cheapest costs more than `tol` (a squared distance:
`tol = 0.05` allows a vertex about `0.2` off the original faces, summed
over them). The mesh is compressed afterward, so containers on it must be
synced (`data.sync(geom.mesh())`) and handles from before are invalid.

Where the quadric does not pin the point down (a flat region, where any
point of the plane costs nothing; a crease, any point along it), the
vertex goes to the least-cost point nearest the edge's midpoint: the
quadric's matrix is inverted only on its eigenvectors whose eigenvalues
exceed `1e-6` of the largest (after Lindstrom 2000, whose threshold of
`1e-3` ignored real curvature on spot and creased it: its sharpest edge
went from a dihedral angle of 77 degrees to 117 at tolerance `1e-4`).
A collapse that would turn
a face over (its normal reversed or zero) is refused, as Garland and
Heckbert advise, and so is one the mesh refuses (a pinch) or the manager
forbids.

*Differences from geometry-central:*

- It solves for the point with a column-pivoting QR factorization, which
  on a singular matrix sets the free coordinates to zero: in a flat
  region or along a crease the vertex jumps toward the coordinate axes
  (a flat square at `[3, 4] x [2, 3]` simplified to one triangle reaching
  `(0, 0)`). The port solves as above.
- It has no boundary planes, so an open boundary costs nothing to move
  within the surface and erodes (a wavy unit sheet lost 6% of its width
  at tolerance `1e-4`). The port adds them, as Garland and Heckbert do,
  weighted like the faces.
- It skips a stale queue entry when its cost differs from the current
  one by more than an absolute `1e-8`, so it depends on the mesh's scale
  (spot scaled by `1e-3`, with the tolerance scaled by `1e-6`, simplified
  to 466 vertices; at scale 1 to 1180). The port marks each vertex with a
  version, bumped by each collapse, and skips an entry whose ends changed.
- It does not check for faces turned over: spot at tolerance `0.05` has
  a face at 166 degrees to its neighbor (spot's own sharpest edge is 77
  degrees; the port's at that tolerance, 128). The port refuses such
  collapses.
- The port computes the quadrics about the center of the mesh's bounding
  box, so that their costs do not cancel to roundoff far from the origin,
  breaks ties in cost by the edge's index (geometry-central's order is its
  heap's), and does not queue non-finite costs.
- It raises on a mesh that is not all triangles.

Examples:

```mojo
var geom = read_manifold_surface_mesh("spot.obj")
quadric_error_simplify(geom, 1e-4)
```
"""

from std.math import isfinite, sqrt

from mogeometry.errors import GeometryError
from mogeometry.surface.halfedge_element_types import Edge, Vertex
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.mutation_manager import (
    MutationManager,
    MutationPolicy,
)
from mogeometry.surface.vertex_position_geometry import VertexPositionGeometry
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.utilities.vector3 import Vector3


comptime _TRUNCATION = 1e-6
"""Eigenvalues of a quadric's matrix below this fraction of the largest
count as zero when solving for its least-cost point (planes whose normals
differ by less than about 1e-3 radians count as one)."""

comptime _MAX_SWEEPS = 50
"""The most sweeps of the Jacobi eigenvalue iteration."""


# ===----------------------------------------------------------------------=== #
# Quadric
# ===----------------------------------------------------------------------=== #


struct Quadric(ImplicitlyCopyable, Writable):
    """Represents a quadratic function of a point, `x . A x + 2 b . x + c`
    with `A` symmetric: a sum of squared distances to planes.

    Fields store the upper triangle of `A`.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var a_xx: Float64
    """`A[0, 0]`."""
    var a_xy: Float64
    """`A[0, 1]` and `A[1, 0]`."""
    var a_xz: Float64
    """`A[0, 2]` and `A[2, 0]`."""
    var a_yy: Float64
    """`A[1, 1]`."""
    var a_yz: Float64
    """`A[1, 2]` and `A[2, 1]`."""
    var a_zz: Float64
    """`A[2, 2]`."""
    var b: Vector3
    """The linear part."""
    var c: Float64
    """The constant."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self):
        """Makes the zero quadric."""
        self.a_xx = 0.0
        self.a_xy = 0.0
        self.a_xz = 0.0
        self.a_yy = 0.0
        self.a_yz = 0.0
        self.a_zz = 0.0
        self.b = Vector3.zero()
        self.c = 0.0

    def __init__(out self, normal: Vector3, offset: Float64):
        """Makes the squared distance to the plane `normal . x + offset =
        0`.

        Args:
            normal: The plane's unit normal.
            offset: Its offset: minus the normal's dot product with a point
                of the plane.
        """
        self.a_xx = normal.x * normal.x
        self.a_xy = normal.x * normal.y
        self.a_xz = normal.x * normal.z
        self.a_yy = normal.y * normal.y
        self.a_yz = normal.y * normal.z
        self.a_zz = normal.z * normal.z
        self.b = offset * normal
        self.c = offset * offset

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __add__(self, other: Self) -> Self:
        """Returns the sum of two quadrics.

        Args:
            other: The other quadric.

        Returns:
            The sum.
        """
        var out = self
        out += other
        return out

    def __iadd__(mut self, other: Self):
        """Adds a quadric to this one.

        Args:
            other: The other quadric.
        """
        self.a_xx += other.a_xx
        self.a_xy += other.a_xy
        self.a_xz += other.a_xz
        self.a_yy += other.a_yy
        self.a_yz += other.a_yz
        self.a_zz += other.a_zz
        self.b += other.b
        self.c += other.c

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the quadric's matrix, vector, and constant.

        Args:
            writer: The destination.
        """
        writer.write(
            "Quadric(A=[[",
            self.a_xx,
            ", ",
            self.a_xy,
            ", ",
            self.a_xz,
            "], [",
            self.a_xy,
            ", ",
            self.a_yy,
            ", ",
            self.a_yz,
            "], [",
            self.a_xz,
            ", ",
            self.a_yz,
            ", ",
            self.a_zz,
            "]], b=",
            self.b,
            ", c=",
            self.c,
            ")",
        )

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def apply(self, x: Vector3) -> Vector3:
        """Returns the matrix times a point.

        Args:
            x: The point.

        Returns:
            `A x`.
        """
        return Vector3(
            self.a_xx * x.x + self.a_xy * x.y + self.a_xz * x.z,
            self.a_xy * x.x + self.a_yy * x.y + self.a_yz * x.z,
            self.a_xz * x.x + self.a_yz * x.y + self.a_zz * x.z,
        )

    def cost(self, x: Vector3) -> Float64:
        """Returns the quadric's value at a point.

        Args:
            x: The point.

        Returns:
            `x . A x + 2 b . x + c`.
        """
        return x.dot(self.apply(x)) + 2.0 * self.b.dot(x) + self.c

    def optimal_point(self, near: Vector3) -> Vector3:
        """Returns the point of least value nearest a given point.

        The matrix is inverted on its eigenvectors with eigenvalues above
        `1e-6` of the largest; along the others the point stays level with
        `near`.

        Args:
            near: The point to stay near where the minimum is not unique.

        Returns:
            The point.
        """
        var e = _SymmetricEigen(self)
        var largest = max(e.values[0], e.values[1], e.values[2])
        var x = near
        if not (largest > 0.0):
            return x
        var g = self.apply(near) + self.b
        for i in range(3):
            if e.values[i] > _TRUNCATION * largest:
                var u = e.vector(i)
                x -= (u.dot(g) / e.values[i]) * u
        return x


struct _SymmetricEigen(Movable):
    """Holds the eigenvalues and eigenvectors of a quadric's matrix, by the
    cyclic Jacobi iteration."""

    var values: SIMD[.float64, 4]
    """The eigenvalues (the first three lanes)."""
    var vectors: SIMD[.float64, 16]
    """The eigenvectors, as the columns of a row-major 3 by 3 matrix (the
    first nine lanes)."""

    def __init__(out self, q: Quadric):
        """Diagonalizes the quadric's matrix."""
        var a = SIMD[.float64, 16](0.0)
        a[0] = q.a_xx
        a[1] = q.a_xy
        a[2] = q.a_xz
        a[3] = q.a_xy
        a[4] = q.a_yy
        a[5] = q.a_yz
        a[6] = q.a_xz
        a[7] = q.a_yz
        a[8] = q.a_zz
        self.vectors = SIMD[.float64, 16](0.0)
        self.vectors[0] = 1.0
        self.vectors[4] = 1.0
        self.vectors[8] = 1.0
        for _ in range(_MAX_SWEEPS):
            var off = a[1] * a[1] + a[2] * a[2] + a[5] * a[5]
            var diagonal = a[0] * a[0] + a[4] * a[4] + a[8] * a[8]
            if off <= 1e-32 * diagonal:
                break
            _rotate(a, self.vectors, 0, 1)
            _rotate(a, self.vectors, 0, 2)
            _rotate(a, self.vectors, 1, 2)
        self.values = SIMD[.float64, 4](0.0)
        self.values[0] = a[0]
        self.values[1] = a[4]
        self.values[2] = a[8]

    def vector(self, i: Int) -> Vector3:
        """Returns the `i`th eigenvector."""
        return Vector3(
            self.vectors[i], self.vectors[3 + i], self.vectors[6 + i]
        )


def _rotate(
    mut a: SIMD[.float64, 16],
    mut v: SIMD[.float64, 16],
    p: Int,
    q: Int,
):
    """Zeroes `a[p, q]` by a Jacobi rotation, accumulating it into `v`
    (Numerical Recipes' `jacobi`)."""
    var apq = a[3 * p + q]
    if apq == 0.0:
        return
    var theta = (a[3 * q + q] - a[3 * p + p]) / (2.0 * apq)
    var t = 1.0 / (abs(theta) + sqrt(theta * theta + 1.0))
    if theta < 0.0:
        t = -t
    var c = 1.0 / sqrt(t * t + 1.0)
    var s = t * c
    var tau = s / (1.0 + c)
    a[3 * p + p] -= t * apq
    a[3 * q + q] += t * apq
    a[3 * p + q] = 0.0
    a[3 * q + p] = 0.0
    var r = 3 - p - q
    var arp = a[3 * r + p]
    var arq = a[3 * r + q]
    var new_rp = arp - s * (arq + tau * arp)
    var new_rq = arq + s * (arp - tau * arq)
    a[3 * r + p] = new_rp
    a[3 * p + r] = new_rp
    a[3 * r + q] = new_rq
    a[3 * q + r] = new_rq
    for k in range(3):
        var vkp = v[3 * k + p]
        var vkq = v[3 * k + q]
        v[3 * k + p] = vkp - s * (vkq + tau * vkp)
        v[3 * k + q] = vkq + s * (vkp - tau * vkq)


# ===----------------------------------------------------------------------=== #
# Simplification
# ===----------------------------------------------------------------------=== #


def quadric_error_simplify(
    mut geom: VertexPositionGeometry, tol: Float64 = 0.05
) raises GeometryError:
    """Collapses edges, cheapest quadric error first, until the cheapest
    costs more than `tol`.

    See the module's doc string. The mesh is compressed.

    Args:
        geom: The geometry of a triangle mesh; simplified in place.
        tol: The largest cost of a collapse (a sum of squared distances).

    Raises:
        GeometryError: If a face is not a triangle.
    """
    var mm = MutationManager()
    quadric_error_simplify(geom, tol, mm)


def quadric_error_simplify[
    PolicyType: MutationPolicy
](
    mut geom: VertexPositionGeometry,
    tol: Float64,
    mut mm: MutationManager[PolicyType],
) raises GeometryError:
    """Collapses edges, cheapest quadric error first, through a mutation
    manager.

    An edge the manager may not collapse stays. The manager's constraint
    containers are synced to the compressed mesh afterward.

    Parameters:
        PolicyType: The manager's policy.

    Args:
        geom: The geometry of a triangle mesh; simplified in place.
        tol: The largest cost of a collapse (a sum of squared distances).
        mm: The mutation manager.

    Raises:
        GeometryError: If a face is not a triangle, or the policy raises.
    """
    if not geom.mesh().is_triangular():
        raise GeometryError(
            .unsupported,
            "quadric_error_simplify: the mesh is not all triangles",
        )
    var state = _State(geom)
    var queue = _Queue()
    for e in geom.mesh().edges():
        state.push(geom, queue, e)

    while queue:
        var best = queue.pop()
        if best.cost > tol:
            break
        var e = best.edge
        if geom.mesh().is_dead(e) or not state.current(geom.mesh(), best):
            continue
        var position = best.point + state.origin
        if _turns_a_face_over(geom, e, position):
            continue
        var v = mm.collapse_edge(geom, e, position)
        if v == Vertex():
            continue
        state.quadrics[v.index()] = (
            state.quadrics[best.a] + state.quadrics[best.b]
        )
        state.versions[v.index()] += 1
        var around = List[Edge]()
        for e2 in geom.mesh().adjacent_edges(v):
            around.append(e2)
        for e2 in around:
            state.push(geom, queue, e2)

    geom.mesh_mut().compress()
    mm.sync(geom.mesh())
    geom.refresh()


@fieldwise_init
struct _Candidate(ImplicitlyCopyable):
    """Holds a queued collapse."""

    var cost: Float64
    """Its cost."""
    var edge: Edge
    """The edge."""
    var a: Int
    """The index of the edge's halfedge's tail when queued."""
    var b: Int
    """The index of its tip."""
    var version_a: Int
    """`a`'s version when queued."""
    var version_b: Int
    """`b`'s version when queued."""
    var point: Vector3
    """Where the vertex goes (about the origin of the quadrics)."""


def _pops_after(left: _Candidate, right: _Candidate) -> Bool:
    """Returns whether `left` pops after `right`: by cost, then edge."""
    if left.cost != right.cost:
        return left.cost > right.cost
    return left.edge.index() > right.edge.index()


struct _Queue(Boolable, Movable):
    """Represents the queue of collapses as a binary heap, cheapest first."""

    var heap: List[_Candidate]
    """The heap."""

    def __init__(out self):
        """Makes an empty queue."""
        self.heap = List[_Candidate]()

    def __bool__(self) -> Bool:
        """Returns whether the queue has entries."""
        return len(self.heap) > 0

    def push(mut self, c: _Candidate):
        """Queues a collapse."""
        self.heap.append(c)
        var hole = len(self.heap) - 1
        while hole > 0:
            var parent = (hole - 1) // 2
            if not _pops_after(self.heap[parent], c):
                break
            self.heap[hole] = self.heap[parent]
            hole = parent
        self.heap[hole] = c

    def pop(mut self) -> _Candidate:
        """Removes and returns the cheapest collapse."""
        var top = self.heap[0]
        var last = self.heap.pop()
        var n = len(self.heap)
        if n > 0:
            var hole = 0
            while True:
                var child = 2 * hole + 1
                if child >= n:
                    break
                if child + 1 < n and _pops_after(
                    self.heap[child], self.heap[child + 1]
                ):
                    child += 1
                if not _pops_after(last, self.heap[child]):
                    break
                self.heap[hole] = self.heap[child]
                hole = child
            self.heap[hole] = last
        return top


struct _State(Movable):
    """Holds the vertices' quadrics and versions."""

    var origin: Vector3
    """The center of the mesh's bounding box, the quadrics' origin."""
    var quadrics: List[Quadric]
    """Each vertex's quadric, by index."""
    var versions: List[Int]
    """How many collapses each vertex has survived, by index."""

    def __init__(
        out self, mut geom: VertexPositionGeometry
    ) raises GeometryError:
        """Builds the quadrics from the faces and the boundary edges."""
        geom.require[Quantity.VERTEX_POSITIONS]()
        ref mesh = geom.mesh()
        ref pos = geom.vertex_positions()
        var lo = Vector3.constant(Float64.max)
        var hi = Vector3.constant(-Float64.max)
        for v in mesh.vertices():
            var p = pos[v]
            lo = Vector3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
            hi = Vector3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
        self.origin = (lo + hi) / 2.0
        var n = mesh.vertex_index_size()
        self.quadrics = List[Quadric](length=n, fill=Quadric())
        self.versions = List[Int](length=n, fill=0)
        for f in mesh.faces():
            var normal = geom.face_normal(f)
            for v in mesh.adjacent_vertices(f):
                var d = -normal.dot(pos[v] - self.origin)
                self.quadrics[v.index()] += Quadric(normal, d)
        for e in mesh.edges():
            if not mesh.is_boundary(e):
                continue
            var he = mesh.halfedge(e)
            if not mesh.is_interior(he):
                he = mesh.twin(he)
            var a = mesh.tail_vertex(he)
            var b = mesh.tip_vertex(he)
            var pa = pos[a] - self.origin
            var pb = pos[b] - self.origin
            var m = (pb - pa).cross(geom.face_normal(mesh.face(he)))
            if m.norm2() == 0.0:
                continue
            m = m.normalize()
            var plane = Quadric(m, -m.dot(pa))
            self.quadrics[a.index()] += plane
            self.quadrics[b.index()] += plane
        geom.unrequire[Quantity.VERTEX_POSITIONS]()

    def push(
        self, mut geom: VertexPositionGeometry, mut queue: _Queue, e: Edge
    ) raises GeometryError:
        """Queues the collapse of `e` at its cost now (unless that is not
        finite)."""
        var he = geom.mesh().halfedge(e)
        var a = geom.mesh().tail_vertex(he).index()
        var b = geom.mesh().tip_vertex(he).index()
        var q = self.quadrics[a] + self.quadrics[b]
        ref pos = geom.vertex_positions_mut()
        var mid = (
            (pos[Vertex(a)] - self.origin) + (pos[Vertex(b)] - self.origin)
        ) / 2.0
        var x = q.optimal_point(mid)
        var cost = q.cost(x)
        if not (
            isfinite(cost) and isfinite(x.x) and isfinite(x.y) and isfinite(x.z)
        ):
            return
        queue.push(
            _Candidate(cost, e, a, b, self.versions[a], self.versions[b], x)
        )

    def current(self, mesh: ManifoldSurfaceMesh, c: _Candidate) -> Bool:
        """Returns whether a queued collapse's edge still has the same ends,
        unchanged since."""
        var he = mesh.halfedge(c.edge)
        var a = mesh.tail_vertex(he).index()
        var b = mesh.tip_vertex(he).index()
        if not ((a == c.a and b == c.b) or (a == c.b and b == c.a)):
            return False
        return (
            self.versions[c.a] == c.version_a
            and self.versions[c.b] == c.version_b
        )


def _turns_a_face_over(
    mut geom: VertexPositionGeometry, e: Edge, x: Vector3
) raises GeometryError -> Bool:
    """Returns whether collapsing `e` to `x` would reverse or zero the
    normal of a face that survives it."""
    var he = geom.mesh().halfedge(e)
    var f1 = geom.mesh().face(he)
    var f2 = geom.mesh().face(geom.mesh().twin(he))
    var ends = [geom.mesh().tail_vertex(he), geom.mesh().tip_vertex(he)]
    ref mesh = geom.mesh()
    ref pos = geom.vertex_positions_mut()
    for w in ends:
        for h in mesh.outgoing_halfedges(w):
            if not mesh.is_interior(h):
                continue
            var f = mesh.face(h)
            if f == f1 or f == f2:
                continue
            var p_w = pos[w]
            var p1 = pos[mesh.tip_vertex(h)]
            var p2 = pos[mesh.tip_vertex(mesh.next(h))]
            var before = (p1 - p_w).cross(p2 - p_w)
            var after = (p1 - x).cross(p2 - x)
            if after.dot(before) < 0.0 or after.norm2() == 0.0:
                return True
    return False
