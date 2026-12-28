# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# stripe_patterns.h and src/surface/stripe_patterns.cpp (commit 019669d,
# MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the
# geometry-central contributors), which follows Keenan Crane's
# implementation of the paper; see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Computes stripe patterns on a triangle mesh, and draws their stripes as
polylines.

Knöppel, Crane, Pinkall, and Schröder's stripe patterns ("Stripe
Patterns on Surfaces", 2015): given a line field (a 2-direction field)
and a frequency at each vertex, a function on the surface, `2 pi`
periodic, whose level sets at the multiples of `2 pi` (the stripes)
run across the field (perpendicular to it) with the given number of
stripes per unit length.

- `compute_stripe_pattern()`: the function's value at each corner, with
  the stripes' singularities (`stripe_indices`, the faces around which
  the function winds) and the field's (`field_indices`).
- `extract_polylines_from_stripe_pattern()`: the stripes as points on
  edges joined by segments across faces; optionally connected across
  singular faces.
- `compute_stripe_pattern_polylines()`: both.

The function is the phase of the eigenvector of the smallest eigenvalue
of an energy (the connection Laplacian of the field's transport, rotated
along each edge by the phase the stripes should advance there) against
the lumped mass. The energy is real, of twice the size: where an edge's
two field directions point opposite ways (the line field's two *sheets*)
its block conjugates as well as rotates, so the problem is not complex
linear. The faces where the field is singular are left out of the
energy. Inside each face the phases are unwrapped from the face's first
corner, on that corner's sheet.

The field is given by its square at each vertex, in the vertex's tangent
basis (`halfedge_vectors_in_vertex`), as
`compute_smoothest_vertex_direction_field(geom, n_sym=2)` returns it.

*Differences from geometry-central:* the inverse iteration starts from
molina's `probe_vector` instead of a random vector, so a pattern is the
same on every run. A pattern is determined only up to shifting its
stripes: by half a period (the eigenvector's sign) or, where no edge
joins two sheets (or the sheets can be relabeled so that none does), by
any amount (its complex phase); geometry-central's random start picks
one at random, this port one fixed by `probe_vector`. Each connected
component is solved on its own (in one factorization, normalizing each
component's part of the vector separately): in geometry-central's one
vector, each other component's part shrinks at every step by the ratio
of the eigenvalues, so converged it would be rounding noise. The energy's shift
(to make it definite) is `1e-4` times the mass matrix scaled to unit mean (`1e-4
n / A` times the mass, for `n` vertices and total area `A`), not `1e-4` times
the identity; it is the same size on average, but a multiple of the mass leaves
the eigenvectors unchanged, and the identity does not (on bob_small, the unit
phases moved by up to `1.3e-3`). Invalid input
raises: a face that is not a triangle, a frequency that is not finite, a
field vector that is zero or not finite. The results are structs
(`StripePattern`, `StripePolylines` with `StripeSegment`s) instead of
tuples.

*Where geometry-central is wrong:*

- Its inverse iteration runs for 20 steps, far from converged: on
  bob_small (with its smoothest line field, stripes four edges apart) it
  takes about 185 to converge, and the 20-step phases are off by up to 0.43
  (as unit vectors). Here it runs until it converges (up to 20000
  steps), as for `compute_smoothest_vertex_direction_field()`.
- In a face where the field is singular, the sheets do not close up
  around the face, so the phase carried around it from the first corner
  comes back on the other sheet, and geometry-central's stripe index
  there (the rounded winding) is arbitrary. Here it is 0 in those faces.
- Its connection of the stripes across singular faces takes those
  arbitrary indices at their word: it counts crossings on the face's
  last edge with the face's own (inconsistent) values while indexing the
  crossings its neighbor recorded on that edge, so the two lists differ
  in length. On spot (with its smoothest line field and its own
  pattern, stripes three edges apart) it fails an assertion, and with assertions
  off it reads and writes out of bounds; at six edges apart it leaves points
  joined to nothing. Here a singular face takes each edge's crossings from the
  face that recorded them, and the removal of crossings (the stripes that end in
  the face) always leaves a set that can be joined without crossing
  (geometry-central's removal can leave one edge with more crossings than the
  other two together, and fail another assertion).
- It never joins the stripes across faces where the field is singular,
  leaving them broken there. Here, when connecting, such a face joins
  its crossings in pairs, dropping one when their number is odd (a
  stripe ending at the field's singularity), the one least aligned with
  the field, as at the stripes' own singularities; unless an edge's
  crossings are unknown (the face's last edge, if no regular face
  recorded it: the face's own values there are on the wrong sheet).

Examples:

```mojo
var field = compute_smoothest_vertex_direction_field(geom, n_sym=2)
var frequencies = VertexData[Float64](geom.mesh(), 10.0)
var pattern = compute_stripe_pattern(geom, frequencies, field)
var lines = extract_polylines_from_stripe_pattern(geom, pattern, field)
```
"""

from std.math import ceil, cos, isfinite, sqrt

from molina import CSRMatrix, RealArray, real_vector
from molina.utils import probe_vector

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.direction_fields import _turns, compute_face_index
from mogeometry.surface.embedded_geometry_interface import EmbeddedGeometry
from mogeometry.surface.halfedge_element_types import (
    CornerData,
    EdgeData,
    Face,
    FaceData,
    Halfedge,
    HalfedgeData,
    VertexData,
)
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.vector_heat_method import _vertex_components

from mogeometry.utilities.linear_algebra_utilities import CholeskyOrLU
from mogeometry.utilities.utilities import PI
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import TangentBasis, Vector3

comptime _SHIFT = 1e-4
"""The energy's shift, relative to the mass matrix scaled to unit mean."""
comptime _MAX_ITERATIONS = 20000
"""The most steps of inverse iteration."""


# ===----------------------------------------------------------------------=== #
# Results
# ===----------------------------------------------------------------------=== #


struct StripePattern(Movable):
    """A stripe pattern: a `2 pi` periodic function, given at the corners
    of each face, whose stripes are its level sets at the multiples of
    `2 pi`; and the singularities of the pattern and of its field."""

    var values: CornerData[Float64]
    """The function at each corner. Within a face the values are
    continuous (unwrapped from the face's first corner); across an edge
    they agree up to a multiple of `2 pi` and, where the two faces'
    first corners lie on different sheets of the field, a sign."""
    var stripe_indices: FaceData[Int]
    """The number of turns the function makes around each face: nonzero
    where stripes end (0 in faces where the field is singular)."""
    var field_indices: FaceData[Int]
    """The index of the line field in each face (`compute_face_index()`
    with `n_sym = 2`): nonzero where it is singular."""

    def __init__(
        out self,
        var values: CornerData[Float64],
        var stripe_indices: FaceData[Int],
        var field_indices: FaceData[Int],
    ):
        """Makes a pattern from its three parts.

        Args:
            values: The function at each corner.
            stripe_indices: The pattern's index in each face.
            field_indices: The field's index in each face.
        """
        self.values = values^
        self.stripe_indices = stripe_indices^
        self.field_indices = field_indices^


@fieldwise_init
struct StripeSegment(Equatable, ImplicitlyCopyable, Movable, Writable):
    """A segment of a stripe across a face, between two of the polylines'
    points (geometry-central's `std::array<size_t, 2>`)."""

    var first: Int
    """The index of one end in `StripePolylines.points`."""
    var second: Int
    """The index of the other end."""

    def write_to(self, mut writer: Some[Writer]):
        """Writes the segment as `(first, second)`.

        Args:
            writer: The writer to write to.
        """
        writer.write("(", self.first, ", ", self.second, ")")


struct StripePolylines(Movable):
    """The stripes of a pattern, as points on edges joined by segments."""

    var points: List[Vector3]
    """The points where stripes cross edges, each edge's in order along
    it."""
    var segments: List[StripeSegment]
    """The segments joining two points across a face."""

    def __init__(out self):
        """Makes an empty set of polylines."""
        self.points = List[Vector3]()
        self.segments = List[StripeSegment]()


# ===----------------------------------------------------------------------=== #
# The pattern
# ===----------------------------------------------------------------------=== #


def _root(z: Vector2) -> Vector2:
    """Returns the unit square root of a line field's square, at half its
    angle."""
    return Vector2.from_angle(z.arg() / 2)


def _check_input(
    mesh: ManifoldSurfaceMesh,
    frequencies: VertexData[Float64],
    field: VertexData[Vector2],
) raises GeometryError:
    """Raises unless the mesh is triangular, the frequencies finite, and
    the field's vectors finite and not zero."""
    if not mesh.is_triangular():
        raise GeometryError(
            .unsupported, "compute_stripe_pattern: the mesh must be triangular"
        )
    var k = 0
    for v in mesh.vertices():
        if not isfinite(frequencies[v]):
            raise GeometryError(
                .value,
                (
                    t"compute_stripe_pattern: the frequency at vertex {k} is"
                    t" not finite"
                ),
            )
        var z = field[v]
        if not isfinite(z.x) or not isfinite(z.y) or z.norm() == 0.0:
            raise GeometryError(
                .geometry,
                (
                    t"compute_stripe_pattern: the field at vertex {k} is zero"
                    t" or not finite"
                ),
            )
        k += 1


struct _EdgeForms(Movable):
    """The stripes' phase change along each edge (geometry-central's
    `computeOmega`) and whether its ends lie on different sheets."""

    var omega: EdgeData[Float64]
    """The phase change from the edge's first vertex to its second, on
    the first vertex's sheet."""
    var crosses: EdgeData[Bool]
    """Whether the field's roots at the two ends point opposite ways
    (after transport along the edge)."""

    def __init__(
        out self,
        mut geom: Some[IntrinsicGeometry],
        frequencies: VertexData[Float64],
        field: VertexData[Vector2],
    ) raises GeometryError:
        """Computes the forms from the field and the frequencies (in
        radians per unit length)."""
        comptime Q = Quantity
        geom.require[Q.EDGE_LENGTHS]()
        geom.require[Q.HALFEDGE_VECTORS_IN_VERTEX]()
        geom.require[Q.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
        ref mesh = geom.mesh()
        ref lengths = geom.edge_lengths()
        ref vectors = geom.halfedge_vectors_in_vertex()
        ref transport = geom.transport_vectors_along_halfedge()
        self.omega = EdgeData[Float64](mesh, 0.0)
        self.crosses = EdgeData[Bool](mesh, False)
        for e in mesh.edges():
            var h = mesh.halfedge(e)
            var a = mesh.first_vertex(e)
            var b = mesh.second_vertex(e)
            var xi = _root(field[a])
            var xj = _root(field[b])
            var rij = transport[h]
            var s = 1.0 if (rij * xi).dot(xj) > 0 else -1.0
            self.crosses[e] = s < 0
            var lij = lengths[e]
            var phi_i = xi.arg()
            var phi_j = (xj * s).arg()
            var theta_i = vectors[h].arg()
            var theta_j = theta_i + rij.arg()
            self.omega[e] = (lij / 2.0) * (
                frequencies[a] * cos(phi_i - theta_i)
                + frequencies[b] * cos(phi_j - theta_j)
            )
        geom.unrequire[Q.EDGE_LENGTHS]()
        geom.unrequire[Q.HALFEDGE_VECTORS_IN_VERTEX]()
        geom.unrequire[Q.TRANSPORT_VECTORS_ALONG_HALFEDGE]()


def _put(
    mut rows: List[Int],
    mut cols: List[Int],
    mut vals: List[Float64],
    r: Int,
    c: Int,
    x: Float64,
):
    """Appends the triplet `(r, c, x)`."""
    rows.append(r)
    cols.append(c)
    vals.append(x)


def _energy(
    mut geom: Some[IntrinsicGeometry],
    forms: _EdgeForms,
    field_indices: FaceData[Int],
    mass: List[Float64],
) raises GeometryError -> CSRMatrix:
    """Returns the real energy matrix (geometry-central's
    `buildVertexEnergyMatrix`), shifted by a multiple of the mass.

    For each edge `ij` with cotan weight `w` (each side's half, left out
    where the field is singular), `w` is on the four diagonal entries of
    `i` and `j`, and the block at `(i, j)` and its transpose rotate by the
    phase change, conjugating as well where the edge joins two sheets."""
    comptime Q = Quantity
    geom.require[Q.VERTEX_INDICES]()
    geom.require[Q.HALFEDGE_COTAN_WEIGHTS]()
    ref mesh = geom.mesh()
    ref index = geom.vertex_indices()
    ref cotan = geom.halfedge_cotan_weights()
    var n = mesh.n_vertices()
    var rows = List[Int](capacity=12 * mesh.n_edges() + 2 * n)
    var cols = List[Int](capacity=12 * mesh.n_edges() + 2 * n)
    var vals = List[Float64](capacity=12 * mesh.n_edges() + 2 * n)

    for e in mesh.edges():
        var h = mesh.halfedge(e)
        var w = 0.0
        if field_indices[mesh.face(h)] == 0:
            w += cotan[h]
        var t = mesh.twin(h)
        if not mesh.is_boundary(e) and field_indices[mesh.face(t)] == 0:
            w += cotan[t]
        var i = 2 * index[mesh.vertex(h)]
        var j = 2 * index[mesh.vertex(t)]
        _put(rows, cols, vals, i, i, w)
        _put(rows, cols, vals, i + 1, i + 1, w)
        _put(rows, cols, vals, j, j, w)
        _put(rows, cols, vals, j + 1, j + 1, w)
        var r = Vector2.from_angle(forms.omega[e]) * w
        _put(rows, cols, vals, i, j, -r.x)
        _put(rows, cols, vals, i + 1, j, r.y)
        _put(rows, cols, vals, j, i, -r.x)
        _put(rows, cols, vals, j, i + 1, r.y)
        if forms.crosses[e]:
            r = -r
        _put(rows, cols, vals, i, j + 1, -r.y)
        _put(rows, cols, vals, i + 1, j + 1, -r.x)
        _put(rows, cols, vals, j + 1, i, -r.y)
        _put(rows, cols, vals, j + 1, i + 1, -r.x)
    var area = 0.0
    for i in range(n):
        area += mass[i]
    var sigma = _SHIFT * Float64(n) / area
    for i in range(n):
        _put(rows, cols, vals, 2 * i, 2 * i, sigma * mass[i])
        _put(rows, cols, vals, 2 * i + 1, 2 * i + 1, sigma * mass[i])
    geom.unrequire[Q.VERTEX_INDICES]()
    geom.unrequire[Q.HALFEDGE_COTAN_WEIGHTS]()
    return CSRMatrix.from_coo(2 * n, 2 * n, rows, cols, vals)


def _normalize_components(
    mut x: RealArray,
    mass: List[Float64],
    component: List[Int],
    n_components: Int,
):
    """Scales each component's part of `x` to unit mass norm."""
    var s = List[Float64](length=n_components, fill=0.0)
    for i in range(len(mass)):
        # SAFETY: The callers pass an `x` with two entries for each of `mass`.
        var a = x.unsafe_get(2 * i)
        var b = x.unsafe_get(2 * i + 1)
        s[component[i]] += mass[i] * (a * a + b * b)
    for c in range(n_components):
        s[c] = sqrt(s[c])
    for i in range(len(mass)):
        var d = s[component[i]]
        if d > 0:
            # SAFETY: As above: `x` has two entries for each of `mass`.
            x.unsafe_set(2 * i, x.unsafe_get(2 * i) / d)
            x.unsafe_set(2 * i + 1, x.unsafe_get(2 * i + 1) / d)


def _smallest_eigenvectors(
    energy: CSRMatrix,
    mass: List[Float64],
    component: List[Int],
    n_components: Int,
) raises GeometryError -> RealArray:
    """Returns, on each component, the eigenvector of the smallest
    eigenvalue of `energy x = lambda mass x` (the mass diagonal, twice
    over), by inverse iteration until it converges.

    The components do not interact, so one solve per step serves them
    all; each component's part is normalized on its own, and it is done
    when its change between steps `d`, at the observed rate `r`, puts the
    error `d r / (1 - r)` below `1e-15`, or `d` stops shrinking below
    `1e-12` (as `_smallest_eigenvector` in `direction_fields`)."""
    var n = len(mass)
    var solver = CholeskyOrLU(energy, try_cholesky=True)
    var x = probe_vector(2 * n, 1)
    _normalize_components(x, mass, component, n_components)
    var previous = List[Float64](length=n_components, fill=Float64.max)
    var done = List[Bool](length=n_components, fill=False)
    var n_done = 0
    for _ in range(_MAX_ITERATIONS):
        var mx = real_vector(2 * n)
        for i in range(n):
            # SAFETY: `x` and `mx` have `2 n` entries.
            mx.unsafe_set(2 * i, mass[i] * x.unsafe_get(2 * i))
            mx.unsafe_set(2 * i + 1, mass[i] * x.unsafe_get(2 * i + 1))
        var y = solver.solve(mx)
        _normalize_components(y, mass, component, n_components)
        var change = List[Float64](length=n_components, fill=0.0)
        for i in range(n):
            # SAFETY: `x` has `2 n` entries, and so does `y`, as the solution
            # for a right-hand side of `2 n`.
            var a = y.unsafe_get(2 * i) - x.unsafe_get(2 * i)
            var b = y.unsafe_get(2 * i + 1) - x.unsafe_get(2 * i + 1)
            change[component[i]] += mass[i] * (a * a + b * b)
        x = y^
        for c in range(n_components):
            if done[c]:
                continue
            var d = sqrt(change[c])
            var stop = False
            if previous[c] < Float64.max:
                if d < previous[c]:
                    var r = d / previous[c]
                    stop = d * r / (1 - r) <= 1e-15
                else:
                    stop = d < 1e-12
            previous[c] = d
            if stop:
                done[c] = True
                n_done += 1
        if n_done == n_components:
            break
    return x^


def _crosses_sheets(
    mesh: ManifoldSurfaceMesh,
    transport: HalfedgeData[Vector2],
    field: VertexData[Vector2],
    h0: Halfedge,
    target: Halfedge,
) -> Bool:
    """Returns whether the field's root at the tail of `target` points
    against the root at the tail of `h0` carried along the face to it."""
    var h = h0
    var xi = _root(field[mesh.vertex(h0)])
    var xj = _root(field[mesh.vertex(target)])
    while h != target:
        xi = transport[h] * xi
        h = mesh.next(h)
    return xi.dot(xj) <= 0


def _parameterization(x: RealArray, n: Int) -> List[Vector2]:
    """Returns each vertex's entry of the eigenvector as a unit vector."""
    var out = List[Vector2](capacity=n)
    for i in range(n):
        # SAFETY: The caller passes an eigenvector `x` of `2 n` entries.
        out.append(
            Vector2(x.unsafe_get(2 * i), x.unsafe_get(2 * i + 1)).normalize()
        )
    return out^


def compute_stripe_pattern(
    mut geom: Some[IntrinsicGeometry],
    frequencies: VertexData[Float64],
    direction_field: VertexData[Vector2],
) raises GeometryError -> StripePattern:
    """Returns the stripe pattern of a line field with given frequencies.

    The stripes run perpendicular to the field, `frequencies[v]` of them
    per unit length near `v`: the pattern's function advances by `2 pi`
    per stripe along the field.

    Args:
        geom: The geometry of a triangle mesh.
        frequencies: The number of stripes per unit length at each vertex.
        direction_field: The line field's square at each vertex, in its
            tangent basis (`compute_smoothest_vertex_direction_field(geom,
            n_sym=2)`, for example).

    Returns:
        The function at each corner, the pattern's index in each face
        (nonzero where stripes end), and the field's.

    Raises:
        GeometryError: If a face is not a triangle, a frequency is not finite, a
            field vector is zero or not finite, or a container does not have a
            value per element of the mesh.
    """
    frequencies._check_size(geom.mesh(), "compute_stripe_pattern")
    direction_field._check_size(geom.mesh(), "compute_stripe_pattern")
    comptime Q = Quantity
    _check_input(geom.mesh(), frequencies, direction_field)
    var field_indices = compute_face_index(geom, direction_field, n_sym=2)
    var radians = VertexData[Float64](geom.mesh(), 0.0)
    for v in geom.mesh().vertices():
        radians[v] = 2 * PI * frequencies[v]
    var forms = _EdgeForms(geom, radians, direction_field)

    geom.require[Q.VERTEX_INDICES]()
    geom.require[Q.VERTEX_DUAL_AREAS]()
    var n = geom.mesh().n_vertices()
    var mass = List[Float64](length=n, fill=0.0)
    for v in geom.mesh().vertices():
        mass[geom.vertex_indices()[v]] = geom.vertex_dual_areas()[v]
    var component = _vertex_components(geom.mesh(), geom.vertex_indices())
    var n_components = 0
    for c in component:
        n_components = max(n_components, c + 1)
    var energy = _energy(geom, forms, field_indices, mass)
    var x = _smallest_eigenvectors(energy, mass, component, n_components)
    var unit = _parameterization(x, n)
    var psi = VertexData[Vector2](geom.mesh(), Vector2(0.0, 0.0))
    for v in geom.mesh().vertices():
        psi[v] = unit[geom.vertex_indices()[v]]
    geom.unrequire[Q.VERTEX_INDICES]()
    geom.unrequire[Q.VERTEX_DUAL_AREAS]()

    # unwrap the phases in each face from its first corner, on its sheet
    geom.require[Q.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
    ref mesh = geom.mesh()
    ref transport = geom.transport_vectors_along_halfedge()
    var values = CornerData[Float64](mesh, 0.0)
    var stripe_indices = FaceData[Int](mesh, 0)
    for f in mesh.faces():
        var h0 = mesh.halfedge(f)
        values[mesh.corner(h0)] = psi[mesh.vertex(h0)].arg()
        for he in mesh.adjacent_halfedges(f):
            var nx = mesh.next(he)
            var e = mesh.edge(he)
            var psi_i = psi[mesh.vertex(he)]
            var psi_j = psi[mesh.vertex(nx)]
            var c_ij = -1.0 if mesh.halfedge(e) != he else 1.0
            var omega_ij = c_ij * forms.omega[e]
            if _crosses_sheets(mesh, transport, direction_field, h0, he):
                psi_i = psi_i.conj()
                omega_ij *= -c_ij
            if _crosses_sheets(mesh, transport, direction_field, h0, nx):
                psi_j = psi_j.conj()
                omega_ij *= c_ij
            var r_ij = Vector2.from_angle(omega_ij)
            var next_value = (
                values[mesh.corner(he)]
                + omega_ij
                - (r_ij * psi_i / psi_j).arg()
            )
            if nx != h0:
                values[mesh.corner(nx)] = next_value
            elif field_indices[f] == 0:
                stripe_indices[f] = _turns(next_value - values[mesh.corner(nx)])
    geom.unrequire[Q.TRANSPORT_VECTORS_ALONG_HALFEDGE]()
    return StripePattern(values^, stripe_indices^, field_indices^)


# ===----------------------------------------------------------------------=== #
# Polylines
# ===----------------------------------------------------------------------=== #


def _crossings(val1: Float64, val2: Float64) -> List[Float64]:
    """Returns where the multiples of `2 pi` lie between two values, as
    barycentric coordinates of the first (geometry-central's
    `crossingsModulo2Pi`): in order from `val1` to `val2`, including the
    smaller value and excluding the larger."""
    var barys = List[Float64]()
    if val1 == val2:
        return barys^
    var max_crossings = Int(ceil(abs(val1 - val2) / (2 * PI)))
    if val1 < val2:
        for i in range(max_crossings):
            var k = ceil(val1 / (2 * PI)) + Float64(i)
            var iso = 2 * PI * k
            if iso < val2:
                barys.append((iso - val2) / (val1 - val2))
    else:
        for i in range(max_crossings - 1, -1, -1):
            var k = ceil(val2 / (2 * PI)) + Float64(i)
            var iso = 2 * PI * k
            if iso < val1:
                barys.append((iso - val2) / (val1 - val2))
    return barys^


def _joinable(a: Int, b: Int, c: Int) -> Bool:
    """Returns whether crossings this many on a triangle's three edges can
    be joined in pairs without crossing: an even total, none more than
    the other two together."""
    var largest = max(a, max(b, c))
    return (a + b + c) % 2 == 0 and 2 * largest <= a + b + c


def _can_finish(a: Int, b: Int, c: Int, r: Int) -> Bool:
    """Returns whether removing `r` more crossings from counts `a`, `b`,
    `c` can leave them joinable."""
    for x in range(min(a, r) + 1):
        for y in range(min(b, r - x) + 1):
            var z = r - x - y
            if z <= c and _joinable(a - x, b - y, c - z):
                return True
    return False


def _match(lists: List[List[Int]]) -> List[StripeSegment]:
    """Returns the segments joining a face's crossings without crossing
    (geometry-central's `matchCrossings`, after Sharp et al.'s
    "Navigating Intrinsic Triangulations").

    `lists` holds each edge's crossings in order around the face; their
    counts must be joinable. Around each corner, the crossings nearest it
    on its two edges are joined, nested."""
    var n0 = len(lists[0])
    var n1 = len(lists[1])
    var n2 = len(lists[2])
    var idx_ij = 2
    if n0 >= n1 and n0 >= n2:
        idx_ij = 0
    elif n1 >= n2 and n1 >= n0:
        idx_ij = 1
    ref ij = lists[idx_ij]
    ref jk = lists[(idx_ij + 1) % 3]
    ref ki = lists[(idx_ij + 2) % 3]
    var n_ij = len(ij)
    var n_jk = len(jk)
    var n_ki = len(ki)
    var out = List[StripeSegment]()
    if n_ij == n_jk + n_ki:
        for m in range(n_ki):
            out.append(StripeSegment(ij[m], ki[n_ki - m - 1]))
        for m in range(n_jk):
            out.append(StripeSegment(ij[n_ki + m], jk[n_jk - m - 1]))
    else:
        var remaining = (n_ij + n_jk + n_ki) // 2
        var m = 0
        while remaining > n_jk:
            out.append(StripeSegment(ij[m], ki[n_ki - m - 1]))
            m += 1
            remaining -= 1
        var l = 0
        while remaining > n_ki - m:
            out.append(StripeSegment(ij[n_ij - 1 - l], jk[l]))
            remaining -= 1
            l += 1
        var p = 0
        while remaining > 0:
            out.append(StripeSegment(jk[n_jk - 1 - p], ki[p]))
            p += 1
            remaining -= 1
    return out^


@fieldwise_init
struct _Candidate(ImplicitlyCopyable, Movable):
    """A crossing that may be removed, with how far it is (along the
    field) from the nearest crossing on another edge."""

    var score: Float64
    var edge: Int
    var position: Int


def _candidates(
    lists: List[List[Int]], points: List[Vector3], direction: Vector3
) -> List[_Candidate]:
    """Returns a face's crossings, least aligned with the field first:
    each scored by the smallest `|dot(p - q, direction)|` over crossings
    `q` on the face's other edges (geometry-central's `findMin`; the
    largest double where there are none), sorted by decreasing score,
    stably."""
    var out = List[_Candidate]()
    for i in range(3):
        for j in range(len(lists[i])):
            var p = points[lists[i][j]]
            var best = Float64.max
            for k in range(3):
                if k == i:
                    continue
                for q in lists[k]:
                    var d = abs((p - points[q]).dot(direction))
                    if d < best:
                        best = d
            out.append(_Candidate(best, i, j))
    # insertion sort, decreasing (the lists are short)
    for a in range(1, len(out)):
        var c = out[a]
        var b = a - 1
        while b >= 0 and out[b].score < c.score:
            out[b + 1] = out[b]
            b -= 1
        out[b + 1] = c
    return out^


def _remove_as_geometry_central(
    order: List[_Candidate], counts: List[Int], n_remove: Int
) -> Optional[List[List[Bool]]]:
    """Returns which crossings geometry-central's `removeCrossings` drops,
    or `None` where it fails (runs out of candidates or leaves counts that
    are not joinable)."""
    var removed = List[List[Bool]]()
    for i in range(3):
        removed.append(List[Bool](length=counts[i], fill=False))
    var idx_ij = 0
    if counts[1] >= counts[2] and counts[1] >= counts[0]:
        idx_ij = 1
    elif counts[2] >= counts[1] and counts[2] >= counts[0]:
        idx_ij = 2
    var m = counts[idx_ij] - counts[(idx_ij + 1) % 3] - counts[(idx_ij + 2) % 3]
    var n_removed = 0
    var i = 0
    var left = counts.copy()
    while n_removed < n_remove:
        if i >= len(order):
            return None
        var c = order[i]
        if c.edge == idx_ij:
            m -= 1
        else:
            if n_remove - n_removed <= m:
                i += 1
                continue
            m += 1
        removed[c.edge][c.position] = True
        left[c.edge] -= 1
        n_removed += 1
        i += 1
    if not _joinable(left[0], left[1], left[2]):
        return None
    return removed^


def _remove_joinably(
    order: List[_Candidate], counts: List[Int], n_remove: Int
) -> List[List[Bool]]:
    """Returns which crossings to drop: at least `n_remove` (more if
    needed, the fewest), taken in `order` as long as the rest can still
    be made joinable."""
    var total = counts[0] + counts[1] + counts[2]
    var target = min(n_remove, total)
    if (total - target) % 2 != 0:
        target += 1
    while True:
        var removed = List[List[Bool]]()
        for i in range(3):
            removed.append(List[Bool](length=counts[i], fill=False))
        var left = counts.copy()
        var r = target
        for c in order:
            if r == 0:
                break
            left[c.edge] -= 1
            if _can_finish(left[0], left[1], left[2], r - 1):
                removed[c.edge][c.position] = True
                r -= 1
            else:
                left[c.edge] += 1
        if r == 0 and _joinable(left[0], left[1], left[2]):
            return removed^
        target += 2


def _face_direction(
    mesh: ManifoldSurfaceMesh,
    f: Face,
    field: VertexData[Vector2],
    basis: VertexData[TangentBasis],
) -> Vector3:
    """Returns the mean of the field's roots at a face's vertices, in 3D,
    normalized (geometry-central's face vector field)."""
    var avg = Vector3(0.0, 0.0, 0.0)
    for v in mesh.adjacent_vertices(f):
        var z = field[v].pow(0.5)
        avg += (basis[v].basis_x * z.x + basis[v].basis_y * z.y).normalize()
    return avg.normalize()


struct _Extraction(Movable):
    """The polylines being built, with each edge's crossings."""

    var lines: StripePolylines
    """The points and segments so far."""
    var edge_points: EdgeData[List[Int]]
    """The indices of each edge's crossings, in the direction of the
    halfedge that recorded them."""
    var recorder: EdgeData[Int]
    """The index of the halfedge that recorded each edge's crossings, or
    -1."""

    def __init__(out self, mesh: ManifoldSurfaceMesh):
        """Starts with no points and no edge recorded."""
        self.lines = StripePolylines()
        self.edge_points = EdgeData[List[Int]](mesh, List[Int]())
        self.recorder = EdgeData[Int](mesh, -1)

    def into_lines(deinit self) -> StripePolylines:
        """Returns the polylines built."""
        return self.lines^

    def recorded(self, mesh: ManifoldSurfaceMesh, he: Halfedge) -> Bool:
        """Returns whether `he`'s edge has its crossings recorded."""
        return self.recorder[mesh.edge(he)] >= 0

    def record(
        mut self,
        mesh: ManifoldSurfaceMesh,
        positions: VertexData[Vector3],
        he: Halfedge,
        val1: Float64,
        val2: Float64,
    ):
        """Records the crossings of `he`'s edge, between the values at its
        tail and tip."""
        var e = mesh.edge(he)
        var tail = positions[mesh.vertex(he)]
        var tip = positions[mesh.tip_vertex(he)]
        for bary in _crossings(val1, val2):
            self.edge_points[e].append(len(self.lines.points))
            self.lines.points.append(tail * bary + tip * (1 - bary))
        self.recorder[e] = he.index()

    def along(self, mesh: ManifoldSurfaceMesh, he: Halfedge) -> List[Int]:
        """Returns the recorded crossings of `he`'s edge in `he`'s
        direction."""
        var e = mesh.edge(he)
        ref points = self.edge_points[e]
        if self.recorder[e] == he.index():
            return points.copy()
        var out = List[Int](capacity=len(points))
        for i in range(len(points) - 1, -1, -1):
            out.append(points[i])
        return out^

    def join(
        mut self,
        mesh: ManifoldSurfaceMesh,
        f: Face,
        lists: List[List[Int]],
        n_remove: Int,
        field: VertexData[Vector2],
        basis: VertexData[TangentBasis],
    ):
        """Joins a face's crossings, after removing at least `n_remove` of
        them (the stripes that end in the face): those geometry-central
        removes where its removal works, else the fewest needed, least
        aligned with the field first."""
        var counts: List[Int] = [len(lists[0]), len(lists[1]), len(lists[2])]
        if n_remove == 0 and _joinable(counts[0], counts[1], counts[2]):
            self.lines.segments.extend(_match(lists))
            return
        var direction = _face_direction(mesh, f, field, basis)
        var order = _candidates(lists, self.lines.points, direction)
        var removed: List[List[Bool]]
        var gc = _remove_as_geometry_central(order, counts, n_remove)
        if gc:
            removed = gc.take()
        else:
            removed = _remove_joinably(order, counts, n_remove)
        var kept = List[List[Int]]()
        for i in range(3):
            var l = List[Int]()
            for j in range(len(lists[i])):
                if not removed[i][j]:
                    l.append(lists[i][j])
            kept.append(l^)
        self.lines.segments.extend(_match(kept))


def extract_polylines_from_stripe_pattern(
    mut geom: Some[EmbeddedGeometry],
    pattern: StripePattern,
    direction_field: VertexData[Vector2],
    connect_on_singularities: Bool = True,
) raises GeometryError -> StripePolylines:
    """Returns the stripes of a pattern (its level sets at the multiples
    of `2 pi`) as polylines.

    Each stripe crossing an edge is a point on it (shared by the edge's
    two faces), and each face's crossings are joined in pairs without
    crossing. Faces where the pattern or its field is singular are left
    out, unless `connect_on_singularities`: then their crossings are
    joined too, less the stripes that end in them (as many as the
    pattern's index, or one where the field is singular and the count is
    odd), chosen as the ones least aligned with the field.

    Args:
        geom: The geometry the pattern was computed on.
        pattern: The pattern.
        direction_field: The line field it was computed from.
        connect_on_singularities: Whether to join the stripes across
            singular faces (defaults to true).

    Returns:
        The points and the segments joining them.

    Raises:
        GeometryError: If a face is not a triangle.
    """
    comptime Q = Quantity
    if not geom.mesh().is_triangular():
        raise GeometryError(
            .unsupported,
            (
                "extract_polylines_from_stripe_pattern: the mesh must be"
                " triangular"
            ),
        )
    geom.require[Q.VERTEX_TANGENT_BASIS]()
    ref mesh = geom.mesh()
    ref positions = geom.vertex_positions()
    ref basis = geom.vertex_tangent_basis()
    ref values = pattern.values
    var x = _Extraction(mesh)

    # regular faces
    for f in mesh.faces():
        if pattern.stripe_indices[f] != 0 or pattern.field_indices[f] != 0:
            continue
        var lists = List[List[Int]]()
        for he in mesh.adjacent_halfedges(f):
            if not x.recorded(mesh, he):
                x.record(
                    mesh,
                    positions,
                    he,
                    values[mesh.corner(he)],
                    values[mesh.corner(mesh.next(he))],
                )
            lists.append(x.along(mesh, he))
        x.join(mesh, f, lists, 0, direction_field, basis)

    if connect_on_singularities:
        # the stripes' singularities: the face's last edge closes up
        # after the index's turns
        for f in mesh.faces():
            var index = pattern.stripe_indices[f]
            if index == 0:
                continue
            var h0 = mesh.halfedge(f)
            var lists = List[List[Int]]()
            for he in mesh.adjacent_halfedges(f):
                if not x.recorded(mesh, he):
                    var nx = mesh.next(he)
                    var val2 = values[mesh.corner(nx)]
                    if nx == h0:
                        val2 = val2 + Float64(2 * index) * PI
                    x.record(mesh, positions, he, values[mesh.corner(he)], val2)
                lists.append(x.along(mesh, he))
            x.join(mesh, f, lists, abs(index), direction_field, basis)

        # the field's singularities: the face's last edge is on the
        # other sheet, so it must have been recorded by its other face
        for f in mesh.faces():
            if pattern.field_indices[f] == 0:
                continue
            var h0 = mesh.halfedge(f)
            var last = mesh.next(mesh.next(h0))
            if not x.recorded(mesh, last):
                continue
            var lists = List[List[Int]]()
            var total = 0
            for he in mesh.adjacent_halfedges(f):
                if not x.recorded(mesh, he):
                    x.record(
                        mesh,
                        positions,
                        he,
                        values[mesh.corner(he)],
                        values[mesh.corner(mesh.next(he))],
                    )
                lists.append(x.along(mesh, he))
                total += len(lists[len(lists) - 1])
            x.join(mesh, f, lists, total % 2, direction_field, basis)
    geom.unrequire[Q.VERTEX_TANGENT_BASIS]()
    return x^.into_lines()


def compute_stripe_pattern_polylines(
    mut geom: Some[EmbeddedGeometry],
    frequencies: VertexData[Float64],
    direction_field: VertexData[Vector2],
    connect_isolines_on_singularities: Bool = True,
) raises GeometryError -> StripePolylines:
    """Returns the stripes of the pattern of a line field with given
    frequencies, as polylines.

    `compute_stripe_pattern()` followed by
    `extract_polylines_from_stripe_pattern()`.

    Args:
        geom: The geometry of a triangle mesh.
        frequencies: The number of stripes per unit length at each vertex.
        direction_field: The line field's square at each vertex, in its
            tangent basis.
        connect_isolines_on_singularities: Whether to join the stripes
            across singular faces (defaults to true).

    Returns:
        The points and the segments joining them.

    Raises:
        GeometryError: If a face is not a triangle, a frequency is not finite, a
            field vector is zero or not finite, or a container does not have a
            value per element of the mesh.
    """
    frequencies._check_size(geom.mesh(), "compute_stripe_pattern_polylines")
    direction_field._check_size(geom.mesh(), "compute_stripe_pattern_polylines")
    var pattern = compute_stripe_pattern(geom, frequencies, direction_field)
    return extract_polylines_from_stripe_pattern(
        geom, pattern, direction_field, connect_isolines_on_singularities
    )
