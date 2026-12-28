# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/pointcloud/
# point_position_geometry.h, point_position_normal_geometry.h,
# point_position_frame_geometry.h, and their src/pointcloud/*.cpp (commit
# 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Computes and caches the geometry of a point cloud: neighbors, normals,
tangent frames, and the Laplacian and other operators of the tufted
triangulation.

A `PointPositionGeometry` owns its `PointCloud` and the point positions,
and computes quantities on demand, as a mesh geometry does:
`geom.require[PointQuantity.NORMALS]()` computes the normals and what
they depend on, `geom.normals()[p]` reads them, `unrequire` and
`purge_quantities()` free them. The quantities:

- `POINT_INDICES`: a dense index per point.
- `NEIGHBORS`: each point's `k_neighbor_size` (30) nearest points.
- `NORMALS`: the unit normal of the plane fitting each neighborhood
  best (the smallest right singular vector of its offsets).
- `TANGENT_BASIS`: two tangent vectors per point (`build_tangent_basis`
  of the normal).
- `TANGENT_COORDINATES`: each neighbor projected to the point's tangent
  plane, in its basis.
- `TANGENT_TRANSPORT`: for each neighbor, the rotation (a unit complex
  number) taking the point's tangent vectors to the neighbor's.
- `TUFTED_TRIANGULATION`: the intrinsic Delaunay tufted cover of the
  union of the points' local Delaunay triangles, its lengths mollified
  by `1e-5` of their mean (Sharp and Crane, "A Laplacian for Nonmanifold
  Triangle Meshes", 2020).
- `LAPLACIAN`: its cotan Laplacian, on the points.
- `CONNECTION_LAPLACIAN`: the Laplacian with each off-diagonal entry
  turned by the transport between its points, in real form
  (`2n x 2n`); where two normals point apart, the neighbor's frame is
  mirrored, so the cloud needs no consistent orientation.
- `GRADIENT`: per point, the least-squares fit of a linear function on
  its tangent plane to the differences to its neighbors, as a complex
  `n x n` matrix in real form (`2n x 2n`).

Normals and frames can be given instead of computed
(`PointPositionGeometry.with_normals`, `.with_frames`: geometry-central's
`PointPositionNormalGeometry` and `PointPositionFrameGeometry`); they are
then never recomputed or freed.

*Differences from geometry-central:*

- A computed normal's sign is fixed: its largest component (the first
  of equal ones) is positive. geometry-central takes Eigen's SVD's
  sign, which is arbitrary (and decides the tangent basis, so the
  coordinates and transport too).
- The geometry owns its cloud and positions (`cloud()`,
  `positions_mut()`); after `positions_mut()`, the next `require`
  recomputes everything required (geometry-central's
  `refreshQuantities()`, which is also here), as it does after
  `k_neighbor_size` changes. Reading a quantity not computed or, in debug
  builds, stale stops the program.
- `require[q]()` with a `PointQuantity` replaces the named
  `requireNormals()` and the others; `tuftedMesh` and `tuftedGeom` are
  one `TuftedCover` (`tufted_cover()`), whose vertices are copies of the
  points (`vertex_parents`; see `tufted_laplacian`).
- The local triangulations are a method (`local_triangulations()`)
  rather than a free function taking the geometry.
- The gradient's least-squares fits are solved by Gram-Schmidt with
  column pivoting, not Eigen's Householder QR (the same solutions, up to
  rounding; a neighborhood on one line gets the basic solution, as
  Eigen's does).
- `reinterpret_to` is not ported.
- The neighbors, tangent coordinates, and tangent transport are
  `PointLists`, each quantity in one array, not a list per point
  (`neighbors().neighbors[p]`, `tangent_coordinates()[p]`, and
  `tangent_transport()[p]` are `Span`s).
- The loops over points (normals, tangent bases, coordinates, transport,
  the connection Laplacian's rows, the gradient) run in parallel with
  molina's `parallel_ranges` (geometry-central's are serial). Each point
  writes only its own entries, at offsets known before the loop, so the
  results are the serial loops' bit for bit.

Examples:

```mojo
var geom = PointPositionGeometry(cloud^, positions^)
geom.require[PointQuantity.NORMALS]()
print(geom.normals()[geom.cloud().point(0)])
geom.require[PointQuantity.LAPLACIAN]()
var l = geom.laplacian().copy()
```
"""

from std.math import sqrt
from std.os import abort
from std.sys.intrinsics import prefetch

from molina import CSRMatrix
from molina.parallel import chunk_scratch, parallel_ranges

from mogeometry.errors import GeometryError
from mogeometry.pointcloud.local_triangulation import (
    PointTriangle,
    build_local_triangulations,
)
from mogeometry.pointcloud.neighborhoods import Neighborhoods
from mogeometry.pointcloud.point_cloud import (
    Point,
    PointCloud,
    PointData,
    PointLists,
)
from mogeometry.surface.tufted_laplacian import (
    TuftedCover,
    build_intrinsic_tufted_cover_flat,
)
from mogeometry.utilities.element import MESH_CHECKS
from mogeometry.utilities.linear_algebra_utilities import ComplexTriplets
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import TangentBasis, Vector3


struct PointQuantity:
    """Enumerates the quantities a `PointPositionGeometry` computes."""

    comptime POINT_INDICES = 0
    """A dense index per point."""
    comptime NEIGHBORS = 1
    """Each point's nearest neighbors."""
    comptime NORMALS = 2
    """Each point's unit normal."""
    comptime TANGENT_BASIS = 3
    """Each point's tangent basis."""
    comptime TANGENT_COORDINATES = 4
    """Each neighbor in its point's tangent basis."""
    comptime TANGENT_TRANSPORT = 5
    """The rotation to each neighbor's tangent basis."""
    comptime TUFTED_TRIANGULATION = 6
    """The intrinsic Delaunay tufted cover."""
    comptime LAPLACIAN = 7
    """The tufted cover's Laplacian on the points."""
    comptime CONNECTION_LAPLACIAN = 8
    """The connection Laplacian, in real form."""
    comptime GRADIENT = 9
    """The gradient, a complex matrix in real form."""
    comptime COUNT = 10
    """How many quantities there are."""

    @staticmethod
    def name(q: Int) -> StaticString:
        """Returns a quantity's name, for messages.

        Args:
            q: A `PointQuantity` value.

        Returns:
            Its name.
        """
        if q == PointQuantity.POINT_INDICES:
            return "point indices"
        if q == PointQuantity.NEIGHBORS:
            return "neighbors"
        if q == PointQuantity.NORMALS:
            return "normals"
        if q == PointQuantity.TANGENT_BASIS:
            return "tangent basis"
        if q == PointQuantity.TANGENT_COORDINATES:
            return "tangent coordinates"
        if q == PointQuantity.TANGENT_TRANSPORT:
            return "tangent transport"
        if q == PointQuantity.TUFTED_TRIANGULATION:
            return "tufted triangulation"
        if q == PointQuantity.LAPLACIAN:
            return "laplacian"
        if q == PointQuantity.CONNECTION_LAPLACIAN:
            return "connection laplacian"
        return "gradient"

    @staticmethod
    def dependencies(q: Int) -> List[Int]:
        """Returns the quantities a quantity is computed from.

        Args:
            q: A `PointQuantity` value.

        Returns:
            Their values.
        """
        comptime Q = PointQuantity
        if q == Q.NORMALS:
            return [Q.NEIGHBORS]
        if q == Q.TANGENT_BASIS:
            return [Q.NORMALS]
        if q == Q.TANGENT_COORDINATES or q == Q.TANGENT_TRANSPORT:
            return [Q.NEIGHBORS, Q.NORMALS, Q.TANGENT_BASIS]
        if q == Q.TUFTED_TRIANGULATION:
            return [Q.NEIGHBORS, Q.TANGENT_COORDINATES]
        if q == Q.LAPLACIAN:
            return [Q.TUFTED_TRIANGULATION]
        if q == Q.CONNECTION_LAPLACIAN:
            return [Q.LAPLACIAN, Q.NORMALS, Q.TANGENT_BASIS]
        if q == Q.GRADIENT:
            return [Q.POINT_INDICES, Q.NEIGHBORS, Q.TANGENT_COORDINATES]
        return []


struct OrientedTransport(TrivialRegisterPassable):
    """Holds the rotation between two points' tangent bases, and whether
    the target's basis was mirrored to align their normals."""

    var rotation: Vector2
    """The rotation, a unit complex number."""
    var inverted: Bool
    """Whether the normals point apart (the target's basis mirrored)."""

    def __init__(out self, rotation: Vector2, inverted: Bool):
        """Initializes the pair.

        Args:
            rotation: The rotation.
            inverted: Whether the target was mirrored.
        """
        self.rotation = rotation
        self.inverted = inverted


def best_fit_normal(offsets: List[Vector3]) -> Vector3:
    """Returns the unit normal of the plane through the origin that fits
    `offsets` best: the right singular vector of their matrix for its
    smallest singular value, signed so its largest component (the first of
    equal ones) is positive.

    Householder reflections reduce the matrix to a 3 x 3 triangle with the
    same right singular vectors, and one-sided Jacobi rotations of the
    triangle's columns find them (both backward stable, so the normal is
    accurate to roundoff relative to the largest singular value, as an
    SVD's is).

    Args:
        offsets: The vectors (rows of the matrix).

    Returns:
        The normal; NaN if it is undefined (no offsets, or all zero).
    """
    var rows = offsets.copy()
    return _best_fit_normal_in_place(rows)


def _best_fit_normal_in_place(mut rows: List[Vector3]) -> Vector3:
    """Returns `best_fit_normal(rows)`, overwriting `rows`."""
    while len(rows) < 3:
        rows.append(Vector3.zero())
    var k = len(rows)
    # Householder QR: rows[j] becomes row j of the triangle R. Each
    # reflection works on all three columns at once (a row is one SIMD
    # value): w = v^T A, then A -= tau v w.
    comptime for j in range(2):
        var sigma = 0.0
        var partial = Vector3.zero()
        for i in range(j + 1, k):
            var x = rows[i][j]
            sigma += x * x
            partial += x * rows[i]
        if sigma == 0.0:
            continue
        var x0 = rows[j][j]
        var norm = sqrt(x0 * x0 + sigma)
        var alpha = -norm if x0 >= 0.0 else norm
        var head = x0 - alpha
        var tau = 2.0 / (head * head + sigma)
        var w = partial + head * rows[j]
        rows[j] -= (tau * head) * w
        rows[j][j] = alpha
        for i in range(j + 1, k):
            rows[i] -= (tau * rows[i][j]) * w
    var r22 = 0.0
    for i in range(2, k):
        r22 += rows[i][2] * rows[i][2]
    # the triangle's columns, and the rotations applied to them
    var c0 = Vector3(rows[0][0], 0.0, 0.0)
    var c1 = Vector3(rows[0][1], rows[1][1], 0.0)
    var c2 = Vector3(rows[0][2], rows[1][2], sqrt(r22))
    var v0 = Vector3(1.0, 0.0, 0.0)
    var v1 = Vector3(0.0, 1.0, 0.0)
    var v2 = Vector3(0.0, 0.0, 1.0)
    for _sweep in range(60):
        var rotated = _jacobi_rotate(c0, c1, v0, v1)
        rotated = _jacobi_rotate(c0, c2, v0, v2) or rotated
        rotated = _jacobi_rotate(c1, c2, v1, v2) or rotated
        if not rotated:
            break
    # the column of smallest norm is the smallest singular value's
    var n0 = c0.norm2()
    var n1 = c1.norm2()
    var n2 = c2.norm2()
    if not (max(n0, n1, n2) > 0.0):
        return Vector3.undefined()
    var best = v0
    var best_norm = n0
    if n1 < best_norm:
        best = v1
        best_norm = n1
    if n2 < best_norm:
        best = v2
    var n = best.unit()
    var big = 0
    for c in range(1, 3):
        if abs(n[c]) > abs(n[big]):
            big = c
    if n[big] < 0.0:
        n = -n
    return n


def _jacobi_rotate(
    mut xa: Vector3, mut xb: Vector3, mut va: Vector3, mut vb: Vector3
) -> Bool:
    """Rotates columns `xa` and `xb` to be orthogonal, and `va` and `vb`
    with them (one step of one-sided Jacobi); returns whether it rotated.
    """
    var alpha = xa.dot(xa)
    var beta = xb.dot(xb)
    var gamma = xa.dot(xb)
    # orthogonal to roundoff: Demmel and Veselic's test, 3 rows times eps
    # (square roots taken apart, so that neither overflows)
    if abs(gamma) <= 6.7e-16 * sqrt(alpha) * sqrt(beta) or gamma == 0.0:
        return False
    var zeta = (beta - alpha) / (2.0 * gamma)
    var size = abs(zeta)
    # tan of the angle, the smaller root of t^2 + 2 zeta t - 1
    var t = 0.5 / size if size > 1e150 else 1.0 / (
        size + sqrt(1.0 + zeta * zeta)
    )
    if zeta < 0.0:
        t = -t
    var c = 1.0 / sqrt(1.0 + t * t)
    var s = c * t
    var x = xa
    xa = c * x - s * xb
    xb = s * x + c * xb
    var u = va
    va = c * u - s * vb
    vb = s * u + c * vb
    return True


def _transport_between(
    source_n: Vector3,
    source_basis: TangentBasis,
    var target_n: Vector3,
    target_basis: TangentBasis,
    oriented: Bool,
) -> OrientedTransport:
    """Returns the rotation taking the source's basis to the target's
    (geometry-central's `transportBetween` and, with `oriented`,
    `transportBetweenOriented`)."""
    var target_x = target_basis.basis_x
    var target_y = target_basis.basis_y
    var inverted = False
    if oriented and source_n.dot(target_n) < 0.0:
        target_n = -target_n
        target_y = -target_y
        inverted = True
    # the rotation that aligns the normals: about their cross product by
    # the angle between them (Rodrigues' formula). geometry-central takes
    # the angle with atan2 and rotates by its cos and sin; those are the
    # normals' dot and cross product over their lengths, without the trig
    # (4x faster, and as accurate: no worse in 60-digit checks)
    var x_in_target3: Vector3
    var w = source_n.cross(target_n)
    var w_norm = w.norm()
    if w_norm > 1e-6:
        var axis = w / w_norm
        var d = source_n.dot(target_n)
        var r = sqrt(d * d + w_norm * w_norm)
        var cos_t = d / r
        var sin_t = w_norm / r
        var v = source_basis.basis_x
        x_in_target3 = (
            cos_t * v
            + sin_t * axis.cross(v)
            + ((1.0 - cos_t) * axis.dot(v)) * axis
        )
    else:
        # (nearly) parallel or opposite: geometry-central rotates about
        # basis_x, which leaves basis_x where it is
        var axis = source_basis.basis_x
        var angle = source_n.angle_in_plane(target_n, axis)
        x_in_target3 = source_basis.basis_x.rotate_around(axis, angle)
    return OrientedTransport(
        Vector2(x_in_target3.dot(target_x), x_in_target3.dot(target_y)),
        inverted,
    )


comptime _PARALLEL_POINTS = 512
"""Loops over fewer points run serially (a point's work takes about a
microsecond)."""


@inline(.always)
def _imm[
    T: Copyable & Deinitable
](list: List[T]) -> Pointer[T, ImmUnsafeUntrackedOrigin]:
    """Returns a list's storage, for the parallel loops to read."""
    # SAFETY: the untracked origin does not keep the list alive or stop it from
    # growing: the callers' lists outlive their loops, which do not resize them.
    return list.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()


@inline(.always)
def _mut[
    T: Copyable & Deinitable
](mut list: List[T]) -> Pointer[T, MutUnsafeUntrackedOrigin]:
    """Returns a list's storage, for the parallel loops to write (each
    chunk its own entries)."""
    # SAFETY: the untracked origin does not keep the list alive or stop it from
    # growing: the callers' lists outlive their loops, which do not resize them.
    return list.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()


def _max_length[T: Copyable & Deinitable](lists: PointLists[T]) -> Int:
    """Returns the length of the longest list."""
    ref starts = lists.starts()
    var longest = 0
    for i in range(len(starts) - 1):
        longest = max(longest, starts[i + 1] - starts[i])
    return longest


@inline(.always)
def _put_block(
    i: Int,
    j: Int,
    val: Vector2,
    conj: Bool,
    rows: Pointer[Int, MutUnsafeUntrackedOrigin],
    cols: Pointer[Int, MutUnsafeUntrackedOrigin],
    vals: Pointer[Float64, MutUnsafeUntrackedOrigin],
    at: Int,
):
    """Writes the 2x2 real block of the complex `val` at `(i, j)`, or with
    `conj`, of the map `z -> val * conj(z)`, at entries `at` to `at + 3`."""
    var c = -1.0 if conj else 1.0
    # SAFETY: the caller's lists have entries `at` to `at + 3`, which no other
    # thread writes.
    rows.unsafe_offset(at)[] = 2 * i
    cols.unsafe_offset(at)[] = 2 * j
    vals.unsafe_offset(at)[] = val.x
    rows.unsafe_offset(at + 1)[] = 2 * i
    cols.unsafe_offset(at + 1)[] = 2 * j + 1
    vals.unsafe_offset(at + 1)[] = -val.y * c
    rows.unsafe_offset(at + 2)[] = 2 * i + 1
    cols.unsafe_offset(at + 2)[] = 2 * j
    vals.unsafe_offset(at + 2)[] = val.y
    rows.unsafe_offset(at + 3)[] = 2 * i + 1
    cols.unsafe_offset(at + 3)[] = 2 * j + 1
    vals.unsafe_offset(at + 3)[] = val.x * c


struct PointPositionGeometry(Movable):
    """Holds a point cloud and its positions, and computes and caches its
    quantities (geometry-central's `PointPositionGeometry`,
    `PointPositionNormalGeometry`, and `PointPositionFrameGeometry`)."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _cloud: PointCloud
    """The cloud."""
    var _positions: PointData[Vector3]
    """The position of each point."""
    var k_neighbor_size: Int
    """How many neighbors each point gets (at least 1); after a change, the
    next `require` recomputes every quantity required."""
    var _k_computed: Int
    """The `k_neighbor_size` the computed quantities are for."""
    var _given: Int
    """0, or 1 if the normals were given, or 2 if the frames were."""
    var _count: List[Int]
    """How many times each quantity is required."""
    var _have: List[Bool]
    """Whether each quantity is computed."""
    var _input_changed: Bool
    """Whether the positions may have changed since the quantities were
    computed."""

    var _point_indices: PointData[Int]
    var _neighbors: Neighborhoods
    var _normals: PointData[Vector3]
    var _tangent_basis: PointData[TangentBasis]
    var _tangent_coordinates: PointLists[Vector2]
    var _tangent_transport: PointLists[Vector2]
    var _tufted: List[TuftedCover]
    """The tufted cover, or nothing."""
    var _laplacian: CSRMatrix
    var _connection_laplacian: CSRMatrix
    var _gradient: CSRMatrix

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self,
        var cloud: PointCloud,
        var positions: PointData[Vector3],
        k_neighbors: Int = 30,
    ) raises GeometryError:
        """Creates the geometry of a cloud.

        Args:
            cloud: The cloud.
            positions: The position of each point (built on `cloud`).
            k_neighbors: How many neighbors each point gets (defaults to
                30, geometry-central's `kNeighborSize`).

        Raises:
            GeometryError: If `positions` belongs to another cloud, or
                `k_neighbors` is not positive.
        """
        positions.sync(cloud)
        if k_neighbors < 1:
            raise GeometryError(
                .value,
                (
                    t"PointPositionGeometry: k_neighbors must be positive,"
                    t" found {k_neighbors}"
                ),
            )
        self._point_indices = PointData[Int](cloud, 0)
        self._neighbors = Neighborhoods(
            PointCloud(0), PointData[Vector3](PointCloud(0), Vector3.zero()), 0
        )
        self._normals = PointData[Vector3](cloud, Vector3.zero())
        self._tangent_basis = PointData[TangentBasis](
            cloud, TangentBasis(Vector3.zero(), Vector3.zero())
        )
        self._tangent_coordinates = PointLists[Vector2](cloud)
        self._tangent_transport = PointLists[Vector2](cloud)
        self._tufted = List[TuftedCover]()
        self._laplacian = CSRMatrix(0, 0)
        self._connection_laplacian = CSRMatrix(0, 0)
        self._gradient = CSRMatrix(0, 0)
        self._cloud = cloud^
        self._positions = positions^
        self.k_neighbor_size = k_neighbors
        self._k_computed = k_neighbors
        self._given = 0
        self._count = List[Int](length=PointQuantity.COUNT, fill=0)
        self._have = List[Bool](length=PointQuantity.COUNT, fill=False)
        self._input_changed = False

    @staticmethod
    def with_normals(
        var cloud: PointCloud,
        var positions: PointData[Vector3],
        normals: PointData[Vector3],
        k_neighbors: Int = 30,
    ) raises GeometryError -> Self:
        """Creates the geometry of a cloud with known normals
        (geometry-central's `PointPositionNormalGeometry`).

        Args:
            cloud: The cloud.
            positions: The position of each point.
            normals: The unit normal of each point; used as given.
            k_neighbors: How many neighbors each point gets (defaults to 30).

        Returns:
            The geometry.

        Raises:
            GeometryError: If a container belongs to another cloud.
        """
        var out = Self(cloud^, positions^, k_neighbors)
        out._normals = normals.copy()
        out._normals.sync(out._cloud)
        out._given = 1
        out._have[PointQuantity.NORMALS] = True
        return out^

    @staticmethod
    def with_frames(
        var cloud: PointCloud,
        var positions: PointData[Vector3],
        frames: PointData[List[Vector3]],
        k_neighbors: Int = 30,
    ) raises GeometryError -> Self:
        """Creates the geometry of a cloud with known frames
        (geometry-central's `PointPositionFrameGeometry`).

        Args:
            cloud: The cloud.
            positions: The position of each point.
            frames: Each point's frame `[basis_x, basis_y, normal]`, an
                orthonormal right-handed system; used as given.
            k_neighbors: How many neighbors each point gets (defaults to 30).

        Returns:
            The geometry.

        Raises:
            GeometryError: If a container belongs to another cloud or a frame
                does not have three vectors.
        """
        var out = Self(cloud^, positions^, k_neighbors)
        frames._check_size(out._cloud, "PointPositionGeometry.with_frames")
        for p in out._cloud.points():
            ref f = frames[p]
            if len(f) != 3:
                raise GeometryError(
                    .shape,
                    (
                        t"PointPositionGeometry.with_frames: frame of {p} has"
                        t" {len(f)} vectors; expected 3"
                    ),
                )
            out._tangent_basis[p] = TangentBasis(f[0], f[1])
            out._normals[p] = f[2]
        out._given = 2
        out._have[PointQuantity.NORMALS] = True
        out._have[PointQuantity.TANGENT_BASIS] = True
        return out^

    # ===------------------------------------------------------------------=== #
    # Input
    # ===------------------------------------------------------------------=== #

    def cloud(self) -> ref[self._cloud] PointCloud:
        """Returns the cloud.

        Returns:
            A reference to it.
        """
        return self._cloud

    def positions(self) -> ref[self._positions] PointData[Vector3]:
        """Returns the point positions.

        Returns:
            A reference to them.
        """
        return self._positions

    def positions_mut(
        mut self,
    ) -> ref[self._positions] PointData[Vector3]:
        """Returns the point positions, to change; the next `require`
        recomputes every quantity required (and raises if the container was
        replaced by another cloud's).

        Returns:
            A mutable reference to them.
        """
        self._input_changed = True
        return self._positions

    # ===------------------------------------------------------------------=== #
    # The cache
    # ===------------------------------------------------------------------=== #

    def require[q: Int](mut self) raises GeometryError:
        """Computes a quantity, and what it depends on, if it is not
        computed, and keeps it until it is unrequired as many times.

        Parameters:
            q: A `PointQuantity` value.

        Raises:
            GeometryError: If a computation fails (too few points for the
                neighborhoods, a degenerate tufted triangulation), or as
                `refresh_quantities()` does.
        """
        comptime assert 0 <= q < PointQuantity.COUNT, "not a PointQuantity"
        if self._is_stale():
            self.refresh_quantities()
        # counted once it is stored: a computation that raises keeps nothing
        self._ensure(q)
        self._count[q] += 1

    def unrequire[q: Int](mut self):
        """Releases one `require` of a quantity (it is freed by
        `purge_quantities()` once no longer required).

        Parameters:
            q: A `PointQuantity` value.
        """
        comptime assert 0 <= q < PointQuantity.COUNT, "not a PointQuantity"
        if self._count[q] > 0:
            self._count[q] -= 1

    def is_required(self, q: Int) -> Bool:
        """Returns whether a quantity is required.

        Args:
            q: A `PointQuantity` value.

        Returns:
            True if it was required more times than unrequired.
        """
        return self._count[q] > 0

    def refresh_quantities(mut self) raises GeometryError:
        """Recomputes every required quantity from the positions (and the
        given normals or frames), dropping the rest.

        Raises:
            GeometryError: If a computation fails, `k_neighbor_size` is not
                positive, or the positions were replaced by another cloud's.
        """
        if self.k_neighbor_size < 1:
            raise GeometryError(
                .value,
                (
                    t"PointPositionGeometry: k_neighbor_size must be positive,"
                    t" found {self.k_neighbor_size}"
                ),
            )
        self._positions.sync(self._cloud)
        self._input_changed = False
        self._k_computed = self.k_neighbor_size
        for q in range(PointQuantity.COUNT):
            if not self._is_given(q):
                self._have[q] = False
                self._clear(q)
        for q in range(PointQuantity.COUNT):
            if self._count[q] > 0:
                self._ensure(q)

    def purge_quantities(mut self):
        """Frees every computed quantity that is not required (given
        normals and frames are kept)."""
        for q in range(PointQuantity.COUNT):
            if self._count[q] == 0 and not self._is_given(q):
                self._have[q] = False
                self._clear(q)

    @inline(.always)
    def _is_stale(self) -> Bool:
        """Returns whether the positions or the neighborhoods' size may have
        changed since the quantities were computed."""
        return self._input_changed or self.k_neighbor_size != self._k_computed

    def _is_given(self, q: Int) -> Bool:
        return (q == PointQuantity.NORMALS and self._given >= 1) or (
            q == PointQuantity.TANGENT_BASIS and self._given == 2
        )

    def _ensure(mut self, q: Int) raises GeometryError:
        if self._have[q]:
            return
        for d in PointQuantity.dependencies(q):
            self._ensure(d)
        comptime Q = PointQuantity
        match q:
            case Q.POINT_INDICES:
                self._point_indices = self._cloud.point_indices()
            case Q.NEIGHBORS:
                self._neighbors = Neighborhoods(
                    self._cloud, self._positions, self.k_neighbor_size
                )
            case Q.NORMALS:
                self._compute_normals()
            case Q.TANGENT_BASIS:
                self._compute_tangent_basis()
            case Q.TANGENT_COORDINATES:
                self._compute_tangent_coordinates()
            case Q.TANGENT_TRANSPORT:
                self._compute_tangent_transport()
            case Q.TUFTED_TRIANGULATION:
                self._compute_tufted_triangulation()
            case Q.LAPLACIAN:
                self._laplacian = self._tufted[0].laplacian()
            case Q.CONNECTION_LAPLACIAN:
                self._compute_connection_laplacian()
            case _:
                self._compute_gradient()
        self._have[q] = True

    def _clear(mut self, q: Int):
        comptime Q = PointQuantity
        match q:
            case Q.NEIGHBORS:
                self._neighbors.neighbors = PointLists[Point](self._cloud)
            case Q.TANGENT_COORDINATES:
                self._tangent_coordinates = PointLists[Vector2](self._cloud)
            case Q.TANGENT_TRANSPORT:
                self._tangent_transport = PointLists[Vector2](self._cloud)
            case Q.TUFTED_TRIANGULATION:
                self._tufted.clear()
            case Q.LAPLACIAN:
                self._laplacian = CSRMatrix(0, 0)
            case Q.CONNECTION_LAPLACIAN:
                self._connection_laplacian = CSRMatrix(0, 0)
            case Q.GRADIENT:
                self._gradient = CSRMatrix(0, 0)
            case _:
                pass

    @inline(.always)
    def _check(self, q: Int):
        """Stops the program unless a quantity is computed and, in debug
        builds, not stale."""
        if not self._have[q]:
            abort(
                t"PointPositionGeometry: the {PointQuantity.name(q)} are not"
                t" computed (require them first)"
            )
        comptime if MESH_CHECKS:
            debug_assert[assert_mode="safe"](
                not self._is_stale(),
                "PointPositionGeometry: the ",
                PointQuantity.name(q),
                " are stale (require them again)",
            )

    # ===------------------------------------------------------------------=== #
    # Quantities
    # ===------------------------------------------------------------------=== #

    def point_indices(self) -> ref[self._point_indices] PointData[Int]:
        """Returns a dense index for each point (`POINT_INDICES`).

        Returns:
            A reference to the indices.
        """
        self._check(PointQuantity.POINT_INDICES)
        return self._point_indices

    def neighbors(self) -> ref[self._neighbors] Neighborhoods:
        """Returns each point's nearest neighbors (`NEIGHBORS`).

        Returns:
            A reference to the neighborhoods.
        """
        self._check(PointQuantity.NEIGHBORS)
        return self._neighbors

    def normals(self) -> ref[self._normals] PointData[Vector3]:
        """Returns each point's unit normal (`NORMALS`).

        Returns:
            A reference to the normals.
        """
        self._check(PointQuantity.NORMALS)
        return self._normals

    def tangent_basis(self) -> ref[self._tangent_basis] PointData[TangentBasis]:
        """Returns each point's tangent basis (`TANGENT_BASIS`).

        Returns:
            A reference to the bases.
        """
        self._check(PointQuantity.TANGENT_BASIS)
        return self._tangent_basis

    def tangent_coordinates(
        self,
    ) -> ref[self._tangent_coordinates] PointLists[Vector2]:
        """Returns each point's neighbors in its tangent basis, in the order
        of `neighbors()` (`TANGENT_COORDINATES`).

        Returns:
            A reference to the coordinates.
        """
        self._check(PointQuantity.TANGENT_COORDINATES)
        return self._tangent_coordinates

    def tangent_transport(
        self,
    ) -> ref[self._tangent_transport] PointLists[Vector2]:
        """Returns, for each point and neighbor, the rotation (a unit
        complex number) taking a vector in the point's tangent basis to the
        neighbor's (`TANGENT_TRANSPORT`).

        Returns:
            A reference to the rotations.
        """
        self._check(PointQuantity.TANGENT_TRANSPORT)
        return self._tangent_transport

    def tufted_cover(mut self) -> ref[self._tufted] TuftedCover:
        """Returns the intrinsic Delaunay tufted cover
        (`TUFTED_TRIANGULATION`): its vertices are copies of the points
        (`vertex_parents`), the first copy of point `i` being vertex `i`.

        Returns:
            A mutable reference to the cover (its geometry caches its own
            quantities).
        """
        self._check(PointQuantity.TUFTED_TRIANGULATION)
        # SAFETY: the element is part of the list, so it lives as long as the
        # reference's origin, `self._tufted`, unless the list changes, which
        # takes a mutable `self`.
        return Pointer(to=self._tufted[0]).unsafe_origin_cast[
            origin_of(self._tufted)
        ]()[]

    def laplacian(self) -> ref[self._laplacian] CSRMatrix:
        """Returns the tufted Laplacian on the points (`LAPLACIAN`; the
        cover's cotan Laplacian folded onto the points, not halved).

        Returns:
            A reference to the `n x n` matrix.
        """
        self._check(PointQuantity.LAPLACIAN)
        return self._laplacian

    def connection_laplacian(self) -> ref[self._connection_laplacian] CSRMatrix:
        """Returns the connection Laplacian in real form
        (`CONNECTION_LAPLACIAN`).

        Returns:
            A reference to the `2n x 2n` matrix.
        """
        self._check(PointQuantity.CONNECTION_LAPLACIAN)
        return self._connection_laplacian

    def gradient(self) -> ref[self._gradient] CSRMatrix:
        """Returns the gradient, a complex matrix taking values at points to
        tangent vectors, in real form (`GRADIENT`).

        Returns:
            A reference to the `2n x 2n` matrix.
        """
        self._check(PointQuantity.GRADIENT)
        return self._gradient

    def transport_between(self, source: Point, target: Point) -> Vector2:
        """Returns the rotation taking a vector in `source`'s tangent basis
        to `target`'s: the source's x axis, rotated about the normals'
        cross product until the normals align, in the target's basis
        (geometry-central's `transportBetween`).

        Args:
            source: A point.
            target: Another point.

        Returns:
            The rotation, a unit complex number.
        """
        self._check(PointQuantity.TANGENT_BASIS)
        return _transport_between(
            self._normals[source],
            self._tangent_basis[source],
            self._normals[target],
            self._tangent_basis[target],
            False,
        ).rotation

    def transport_between_oriented(
        self, source: Point, target: Point
    ) -> OrientedTransport:
        """Returns the rotation taking `source`'s tangent basis to
        `target`'s, after mirroring the target's (negating its normal and
        y axis) if the normals point apart (geometry-central's
        `transportBetweenOriented`).

        Args:
            source: A point.
            target: Another point.

        Returns:
            The rotation and whether the target was mirrored.
        """
        self._check(PointQuantity.TANGENT_BASIS)
        return _transport_between(
            self._normals[source],
            self._tangent_basis[source],
            self._normals[target],
            self._tangent_basis[target],
            True,
        )

    def local_triangulations(
        mut self, with_degeneracy_heuristic: Bool = True
    ) raises GeometryError -> PointData[List[PointTriangle]]:
        """Returns each point's triangles of its local Delaunay
        triangulation (geometry-central's `buildLocalTriangulations`).

        Args:
            with_degeneracy_heuristic: Perturb neighbors at the point and
                drop all but the nearest of neighbors in one direction
                (defaults to True).

        Returns:
            For each point, its triangles.

        Raises:
            GeometryError: If the neighborhoods cannot be computed.
        """
        self.require[PointQuantity.NEIGHBORS]()
        self.require[PointQuantity.TANGENT_COORDINATES]()
        var out = build_local_triangulations(
            self._cloud,
            self._neighbors,
            self._tangent_coordinates,
            with_degeneracy_heuristic,
        )
        self.unrequire[PointQuantity.NEIGHBORS]()
        self.unrequire[PointQuantity.TANGENT_COORDINATES]()
        return out^

    # ===------------------------------------------------------------------=== #
    # Computations
    # ===------------------------------------------------------------------=== #

    def _compute_normals(mut self):
        if self._given >= 1:
            return
        var n = self._cloud.n_points()
        var k_max = _max_length(self._neighbors.neighbors)
        var starts = _imm(self._neighbors.neighbors.starts())
        var nbr = _imm(self._neighbors.neighbors.values())
        var pos = _imm(self._positions.raw())
        var nrm = _mut(self._normals.raw())

        def points(chunk: Int, lo: Int, hi: Int) {starts, nbr, pos, nrm, k_max}:
            var offsets = chunk_scratch(k_max, Vector3.zero())
            # SAFETY: `i` is below `n`, the number of points, and `positions`
            # and `normals` have an entry per point, of which each chunk writes
            # its own. Each point's run of neighbors is bounded by the `n + 1`
            # starts, and the neighbors are points.
            for i in range(lo, hi):
                var center = pos.unsafe_offset(i)[]
                offsets.clear()
                for j in range(
                    starts.unsafe_offset(i)[], starts.unsafe_offset(i + 1)[]
                ):
                    offsets.append(
                        pos.unsafe_offset(nbr.unsafe_offset(j)[].index())[]
                        - center
                    )
                nrm.unsafe_offset(i)[] = _best_fit_normal_in_place(offsets)

        parallel_ranges(n, _PARALLEL_POINTS, points)

    def _compute_tangent_basis(mut self):
        var nrm = _imm(self._normals.raw())
        var basis = _mut(self._tangent_basis.raw())

        def points(chunk: Int, lo: Int, hi: Int) {nrm, basis}:
            # SAFETY: `i` is below the number of points, and `normals` and
            # `tangent_basis` have an entry per point, of which each chunk
            # writes its own.
            for i in range(lo, hi):
                basis.unsafe_offset(i)[] = nrm.unsafe_offset(
                    i
                )[].build_tangent_basis()

        parallel_ranges(self._cloud.n_points(), _PARALLEL_POINTS, points)

    def _compute_tangent_coordinates(mut self) raises GeometryError:
        var n = self._cloud.n_points()
        # SAFETY: the loop writes an entry per neighbor of every point, which is
        # all of them, before one is read.
        var coords = List[Vector2](
            unsafe_uninit_length=len(self._neighbors.neighbors.values())
        )
        var starts = _imm(self._neighbors.neighbors.starts())
        var nbr = _imm(self._neighbors.neighbors.values())
        var pos = _imm(self._positions.raw())
        var nrm = _imm(self._normals.raw())
        var bases = _imm(self._tangent_basis.raw())
        var out = _mut(coords)

        # each point writes its own neighbors' slots
        def points(
            chunk: Int, lo: Int, hi: Int
        ) {starts, nbr, pos, nrm, bases, out}:
            # SAFETY: `i` is below `n`, the number of points, and the positions,
            # normals, and bases have an entry per point. Each point's run of
            # neighbors is bounded by the `n + 1` starts, and the neighbors are
            # points. The runs are disjoint, so no two chunks write one entry of
            # `coords`, which has one per neighbor. The prefetch reads the
            # starts up to `i + 3 <= n`, as `i + 2 < hi`.
            for i in range(lo, hi):
                # the neighbors' positions are read at random: fetch those
                # of a point ahead while this one is computed (~15% faster)
                if i + 2 < hi:
                    for j in range(
                        starts.unsafe_offset(i + 2)[],
                        starts.unsafe_offset(i + 3)[],
                    ):
                        prefetch(
                            pos.unsafe_offset(
                                nbr.unsafe_offset(j)[].index()
                            ).unsafe_bitcast[Float64]()
                        )
                var center = pos.unsafe_offset(i)[]
                var normal = nrm.unsafe_offset(i)[]
                var basis = bases.unsafe_offset(i)[]
                for j in range(
                    starts.unsafe_offset(i)[], starts.unsafe_offset(i + 1)[]
                ):
                    var vec = (
                        pos.unsafe_offset(nbr.unsafe_offset(j)[].index())[]
                        - center
                    ).remove_component(normal)
                    out.unsafe_offset(j)[] = Vector2(
                        basis.basis_x.dot(vec), basis.basis_y.dot(vec)
                    )

        parallel_ranges(n, _PARALLEL_POINTS, points)
        # in the neighbors' order, so their starts are the same
        self._tangent_coordinates = PointLists[Vector2](
            self._cloud,
            self._neighbors.neighbors.starts().copy(),
            coords^,
        )

    def _compute_tangent_transport(mut self) raises GeometryError:
        var n = self._cloud.n_points()
        # SAFETY: the loop writes an entry per neighbor of every point, which is
        # all of them, before one is read.
        var rotations = List[Vector2](
            unsafe_uninit_length=len(self._neighbors.neighbors.values())
        )
        var starts = _imm(self._neighbors.neighbors.starts())
        var nbr = _imm(self._neighbors.neighbors.values())
        var nrm = _imm(self._normals.raw())
        var bases = _imm(self._tangent_basis.raw())
        var out = _mut(rotations)

        # each point writes its own neighbors' slots
        def points(chunk: Int, lo: Int, hi: Int) {starts, nbr, nrm, bases, out}:
            # SAFETY: `i` is below `n`, the number of points, and the normals
            # and bases have an entry per point. Each point's run of neighbors
            # is bounded by the `n + 1` starts, and the neighbors are points.
            # The runs are disjoint, so no two chunks write one entry of
            # `rotations`, which has one per neighbor. The prefetch reads the
            # starts up to `i + 3 <= n`, as `i + 2 < hi`.
            for i in range(lo, hi):
                # the neighbors' normals and bases are read at random: fetch
                # those of a point ahead while this one is computed
                if i + 2 < hi:
                    for j in range(
                        starts.unsafe_offset(i + 2)[],
                        starts.unsafe_offset(i + 3)[],
                    ):
                        var q = nbr.unsafe_offset(j)[].index()
                        prefetch(nrm.unsafe_offset(q).unsafe_bitcast[Float64]())
                        prefetch(
                            bases.unsafe_offset(q).unsafe_bitcast[Float64]()
                        )
                var normal = nrm.unsafe_offset(i)[]
                var basis = bases.unsafe_offset(i)[]
                for j in range(
                    starts.unsafe_offset(i)[], starts.unsafe_offset(i + 1)[]
                ):
                    var q = nbr.unsafe_offset(j)[].index()
                    out.unsafe_offset(j)[] = _transport_between(
                        normal,
                        basis,
                        nrm.unsafe_offset(q)[],
                        bases.unsafe_offset(q)[],
                        False,
                    ).rotation

        parallel_ranges(n, _PARALLEL_POINTS, points)
        # in the neighbors' order, so their starts are the same
        self._tangent_transport = PointLists[Vector2](
            self._cloud,
            self._neighbors.neighbors.starts().copy(),
            rotations^,
        )

    def _compute_tufted_triangulation(mut self) raises GeometryError:
        var local = build_local_triangulations(
            self._cloud, self._neighbors, self._tangent_coordinates, True
        )
        # each point's triangles start at a prefix sum, so points copy them
        # in parallel; a point's own triangles hold it, so only when some
        # point has none must every triangle be read to find the unused
        var n = self._cloud.n_points()
        var start = List[Int](capacity=n + 1)
        start.append(0)
        var any_empty = False
        for p in self._cloud.points():
            var k = len(local[p])
            any_empty = any_empty or k == 0
            start.append(start[p.index()] + 3 * k)
        if any_empty:
            var used = List[Bool](length=n, fill=False)
            for p in self._cloud.points():
                for t in local[p]:
                    used[t.a.index()] = True
                    used[t.b.index()] = True
                    used[t.c.index()] = True
            for i in range(n):
                if not used[i]:
                    raise GeometryError(
                        .geometry,
                        (
                            t"PointPositionGeometry: point {i} is in no local"
                            t" triangle (its neighborhood is degenerate: every"
                            t" neighbor at the point?)"
                        ),
                    )
        # SAFETY: `gather` writes three entries per triangle, `start[n]` in all,
        # before one is read.
        var corners = List[Int](unsafe_uninit_length=start[n])
        var cp = _mut(corners)
        var sp = _imm(start)
        var lp = _imm(local.raw())

        def gather(chunk: Int, lo: Int, hi: Int) {cp, sp, lp}:
            # SAFETY: `i` is below `n`, the number of points: `local` has a list
            # per point, and point `i`'s triangles fill `corners` from
            # `start[i]` to `start[i + 1]`, which no other point writes.
            for i in range(lo, hi):
                var at = sp.unsafe_offset(i)[]
                for t in lp.unsafe_offset(i)[]:
                    cp.unsafe_offset(at)[] = t.a.index()
                    cp.unsafe_offset(at + 1)[] = t.b.index()
                    cp.unsafe_offset(at + 2)[] = t.c.index()
                    at += 3

        parallel_ranges(n, _PARALLEL_POINTS, gather)
        _ = start^  # read through untracked pointers
        _ = local^
        var positions = List[Vector3](capacity=self._cloud.n_points())
        for p in self._cloud.points():
            positions.append(self._positions[p])
        self._tufted.clear()
        self._tufted.append(
            build_intrinsic_tufted_cover_flat(corners, positions, 1e-5, False)
        )

    def _compute_connection_laplacian(mut self) raises GeometryError:
        # each stored entry off the diagonal adds two blocks (8 entries), in
        # the Laplacian's row-major order; a row's start is a prefix sum,
        # so rows run in parallel
        var L = Pointer(to=self._laplacian)
        var n_rows = L[].nrows
        var at = List[Int](capacity=n_rows + 1)
        at.append(0)
        for i in range(n_rows):
            var off = 0
            for k in range(L[].indptr[i], L[].indptr[i + 1]):
                if L[].indices[k] != i:
                    off += 8
            at.append(at[i] + off)
        var total = at[n_rows]
        # SAFETY: `matrix_rows` writes eight entries per stored entry off the
        # diagonal, `total` in all, before one is read.
        var rows = List[Int](unsafe_uninit_length=total)
        var cols = List[Int](unsafe_uninit_length=total)
        var vals = List[Float64](unsafe_uninit_length=total)
        var atp = _imm(at)
        var indptr = _imm(L[].indptr)
        var indices = _imm(L[].indices)
        var data = _imm(L[].data)
        var nrm = _imm(self._normals.raw())
        var bases = _imm(self._tangent_basis.raw())
        var rp = _mut(rows)
        var cp = _mut(cols)
        var vp = _mut(vals)

        def matrix_rows(
            chunk: Int, lo: Int, hi: Int
        ) {atp, indptr, indices, data, nrm, bases, rp, cp, vp}:
            # SAFETY: `i` is a row of the Laplacian, which has a row and a
            # column per point, as the normals and bases have entries. Its
            # `indptr` bounds the row's run of `indices` and `data`, and row `i`
            # writes the entries from `at[i]` to `at[i + 1]`, which no other row
            # does.
            for i in range(lo, hi):
                var o = atp.unsafe_offset(i)[]
                for k in range(
                    indptr.unsafe_offset(i)[], indptr.unsafe_offset(i + 1)[]
                ):
                    var j = indices.unsafe_offset(k)[]
                    if j == i:
                        continue
                    var w = data.unsafe_offset(k)[]
                    var t = _transport_between(
                        nrm.unsafe_offset(j)[],
                        bases.unsafe_offset(j)[],
                        nrm.unsafe_offset(i)[],
                        bases.unsafe_offset(i)[],
                        True,
                    )
                    _put_block(i, j, t.rotation * w, t.inverted, rp, cp, vp, o)
                    _put_block(i, i, Vector2(-w, 0.0), False, rp, cp, vp, o + 4)
                    o += 8

        parallel_ranges(n_rows, _PARALLEL_POINTS, matrix_rows)
        _ = at^  # read through an untracked pointer
        var n = 2 * self._cloud.n_points()
        self._connection_laplacian = CSRMatrix.from_coo(n, n, rows, cols, vals)

    def _compute_gradient(mut self) raises GeometryError:
        # point i's triplets (its own, then one per neighbor) start at
        # starts[i] + i, so points run in parallel
        var n = self._cloud.n_points()
        var starts = _imm(self._neighbors.neighbors.starts())
        var total = len(self._neighbors.neighbors.values()) + n
        var triplets = ComplexTriplets()
        # SAFETY: the loop writes an entry per point and one per neighbor,
        # `total` in all, before one is read.
        triplets.rows = List[Int](unsafe_uninit_length=total)
        triplets.cols = List[Int](unsafe_uninit_length=total)
        triplets.values = List[Vector2](unsafe_uninit_length=total)
        var nbr = _imm(self._neighbors.neighbors.values())
        var coords = _imm(self._tangent_coordinates.values())
        var index = _imm(self._point_indices.raw())
        var rp = _mut(triplets.rows)
        var cp = _mut(triplets.cols)
        var vp = _mut(triplets.values)

        def points(
            chunk: Int, lo: Int, hi: Int
        ) {starts, nbr, coords, index, rp, cp, vp}:
            # SAFETY: `i` is below `n`, the number of points, and
            # `point_indices` has an entry per point. Each point's run of
            # neighbors is bounded by the `n + 1` starts, and the neighbors are
            # points. The tangent coordinates were computed with the same starts
            # (`refresh_quantities()` drops both when `k_neighbor_size`
            # changes). Point `i` writes the entries from `starts[i] + i` to
            # `starts[i + 1] + i`, which no other point does.
            for i in range(lo, hi):
                var begin = starts.unsafe_offset(i)[]
                var k = starts.unsafe_offset(i + 1)[] - begin
                var i_pt = index.unsafe_offset(i)[]
                var fit = _LeastSquares2(
                    Span(unsafe_ptr=coords.unsafe_offset(begin), length=k)
                )
                # the column of -1s, then one unit column per neighbor
                var ones = List[Float64](length=k, fill=-1.0)
                var o = begin + i
                rp.unsafe_offset(o)[] = i_pt
                cp.unsafe_offset(o)[] = i_pt
                vp.unsafe_offset(o)[] = fit.solve(ones)
                for i_n in range(k):
                    o += 1
                    rp.unsafe_offset(o)[] = i_pt
                    cp.unsafe_offset(o)[] = index.unsafe_offset(
                        nbr.unsafe_offset(begin + i_n)[].index()
                    )[]
                    vp.unsafe_offset(o)[] = fit.solve_unit(i_n)

        parallel_ranges(n, _PARALLEL_POINTS, points)
        self._gradient = triplets.to_real(n, n)


struct _LeastSquares2:
    """Solves least-squares problems with a `k x 2` matrix (rows the
    tangent coordinates), by Gram-Schmidt with column pivoting and one
    reorthogonalization; a rank-one matrix gets the basic solution (zero in
    the second pivot), as Eigen's `colPivHouseholderQr` gives."""

    var q0: List[Float64]
    var q1: List[Float64]
    var r00: Float64
    var r01: Float64
    var r11: Float64
    var first: Int
    """The column pivoted first (0 for x, 1 for y)."""
    var rank: Int

    def __init__(out self, coords: Span[Vector2, _]):
        var k = len(coords)
        var a = List[Float64](capacity=k)
        var b = List[Float64](capacity=k)
        var na = 0.0
        var nb = 0.0
        for c in coords:
            a.append(c.x)
            b.append(c.y)
            na += c.x * c.x
            nb += c.y * c.y
        self.first = 0
        if nb > na:
            self.first = 1
            var t = a^
            a = b^
            b = t^
            na = nb
        self.r00 = sqrt(na)
        self.q0 = List[Float64](length=k, fill=0.0)
        self.q1 = List[Float64](length=k, fill=0.0)
        self.r01 = 0.0
        self.r11 = 0.0
        self.rank = 0
        if self.r00 == 0.0:
            return
        self.rank = 1
        for i in range(k):
            self.q0[i] = a[i] / self.r00
        var w = b.copy()
        for _ in range(2):
            var proj = 0.0
            for i in range(k):
                proj += self.q0[i] * w[i]
            for i in range(k):
                w[i] -= proj * self.q0[i]
            self.r01 += proj
        var n2 = 0.0
        for i in range(k):
            n2 += w[i] * w[i]
        self.r11 = sqrt(n2)
        # Eigen's rank threshold: epsilon times the diagonal size (2) times
        # the largest pivot
        if self.r11 > 2.0 * 2.220446049250313e-16 * self.r00:
            self.rank = 2
            for i in range(k):
                self.q1[i] = w[i] / self.r11

    def _back(self, y0: Float64, y1: Float64) -> Vector2:
        var x1 = 0.0
        if self.rank == 2:
            x1 = y1 / self.r11
        var x0 = 0.0
        if self.rank >= 1:
            x0 = (y0 - self.r01 * x1) / self.r00
        if self.first == 0:
            return Vector2(x0, x1)
        return Vector2(x1, x0)

    def solve(self, rhs: List[Float64]) -> Vector2:
        var y0 = 0.0
        var y1 = 0.0
        for i in range(len(rhs)):
            y0 += self.q0[i] * rhs[i]
            y1 += self.q1[i] * rhs[i]
        return self._back(y0, y1)

    def solve_unit(self, i: Int) -> Vector2:
        return self._back(self.q0[i], self.q1[i])
