# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# embed_convex.h and src/surface/embed_convex.cpp (commit 019669d, MIT
# License, Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Finds the convex polyhedron with given edge lengths (Alexandrov's
theorem), by Bobenko and Izmestiev's variational method.

A sphere's metric with no vertex of negative curvature (every angle sum at
most `2 pi`) is the surface of a unique convex polyhedron (Alexandrov).
Bobenko and Izmestiev ("Alexandrov's theorem, weighted Delaunay
triangulations, and mixed volumes", 2008) find it as a limit of
generalized convex polyhedra: a tetrahedron over each triangle with a
common apex, the radii `r` from the apex to the vertices the unknowns.
Where the dihedral angles around a radius sum to `2 pi` (no curvature
`kappa` there) the tetrahedra fit together in space. Each step lowers
every `kappa` by a fraction (`kappa* = (1 - tau) kappa`), solves
`kappa(r) = kappa*` by Newton's method on the Jacobian `dkappa/dr`, and
flips edges whose dihedral angles sum over `pi`, halving `tau` when Newton
fails; the steps stop when every `|kappa|` is under the tolerance.

`ConvexEmbedder` runs it on an `IntegerCoordinatesIntrinsicTriangulation`
of the input (whose flips keep track of the input's edges), and
`embed_convex()` returns the polyhedron as a `VertexPositionGeometry`: the
triangulation's mesh (the input's vertices, in their order; edges flipped
to the polyhedron's) with the vertex positions, averaged over the corners'
layouts where the tetrahedra do not quite fit. Its input is a geometry,
edge lengths, or texture coordinates (each edge's lengths on its two sides
averaged).

*Differences from geometry-central:*

- Newton's line search keeps the tetrahedra's triangle inequalities by a
  margin of 1e-3 of the mean edge length (geometry-central: 1e-3, so the
  method depends on the mesh's size: its embedding of a 162-vertex
  ellipsoid fails scaled by 1e-3, off by 2.9 times its size, where at
  scales 1e-2 to 1e3 it agrees to 7e-8). The initial radius is given up
  on at 1e16 mean edge lengths (geometry-central: 1e16).
- The triangulation is flipped to Delaunay by its own flips.
  geometry-central flips its mesh behind its back with simple IDT's
  `flipToDelaunay`, so its normal coordinates no longer describe it: on
  a flattened ellipsoid, all 88 edges flipped were still reported as
  input edges.
- A failure says why in `EmbedConvexResult.message` (geometry-central
  prints to standard error), and nothing is printed unless `verbose`.
- `cot` is `cos / sin` (geometry-central: `-tan(x + pi / 2)`).

Examples:

```mojo
var result = embed_convex(geom)  # a genus-0 metric of positive curvature
if result.success:
    if case .some(ref polyhedron) = result.geometry:
        var positions = polyhedron.vertex_positions().copy()
```
"""

from std.math import acos, cos, isinf, isnan, sin, sqrt

from molina import CSRMatrix, real_vector

from mogeometry.errors import GeometryError
from mogeometry.surface.edge_length_geometry import EdgeLengthGeometry
from mogeometry.surface.halfedge_element_types import (
    Corner,
    CornerData,
    Edge,
    EdgeData,
    Face,
    FaceData,
    Halfedge,
    Vertex,
    VertexData,
)
from mogeometry.surface.integer_coordinates_intrinsic_triangulation import (
    IntegerCoordinatesIntrinsicTriangulation,
)
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.vertex_position_geometry import VertexPositionGeometry
from mogeometry.utilities.elementary_geometry import (
    tet_fourth_point,
    triangle_area,
)
from mogeometry.utilities.linear_algebra_utilities import CholeskyOrLU
from mogeometry.utilities.utilities import PI
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


struct EmbedConvexOptions(Copyable, Movable):
    """Options for `embed_convex()` and `ConvexEmbedder`."""

    var initial_step_size: Float64
    """The first fraction `tau` of the curvature each step removes (1)."""
    var max_steps: Int
    """The most steps (20)."""
    var max_line_search_steps: Int
    """The most halvings of `tau` in a step (16)."""
    var embedding_tolerance: Float64
    """The largest curvature `|kappa|` left around any radius (1e-3)."""
    var max_newton_iterations: Int
    """The most Newton iterations per solve (20)."""
    var max_newton_line_search_steps: Int
    """The most halvings of a Newton step (32)."""
    var newton_tolerance: Float64
    """The Newton residual's norm that counts as converged (1e-4)."""
    var metric_convexity_tolerance: Float64
    """How negative an input vertex's curvature may be (1e-5)."""
    var edge_convexity_tolerance: Float64
    """How far over `pi` an edge's dihedral angles may sum (1e-3)."""
    var verbose: Bool
    """Whether to print diagnostics (False)."""

    def __init__(out self):
        """Makes geometry-central's default options."""
        self.initial_step_size = 1.0
        self.max_steps = 20
        self.max_line_search_steps = 16
        self.embedding_tolerance = 1e-3
        self.max_newton_iterations = 20
        self.max_newton_line_search_steps = 32
        self.newton_tolerance = 1e-4
        self.metric_convexity_tolerance = 1e-5
        self.edge_convexity_tolerance = 1e-3
        self.verbose = False


struct EmbedConvexResult(Movable):
    """The result of `embed_convex()`."""

    var geometry: Optional[VertexPositionGeometry]
    """The polyhedron: its mesh and vertex positions (None if the input
    cannot be embedded)."""
    var success: Bool
    """Whether the embedding met the tolerance."""
    var message: String
    """Why it failed, if it did."""

    def __init__(out self):
        """Makes an empty, failed result."""
        self.geometry = None
        self.success = False
        self.message = String()


def embed_convex(
    mut geom: Some[IntrinsicGeometry],
    options: EmbedConvexOptions = EmbedConvexOptions(),
) raises GeometryError -> EmbedConvexResult:
    """Returns the convex polyhedron with a geometry's edge lengths.

    Args:
        geom: The input: a genus-0 triangle mesh without boundary, every
            vertex's angle sum at most `2 pi`.
        options: The options (defaults to `EmbedConvexOptions()`).

    Returns:
        The polyhedron; without a geometry, and with a message, if the input
        cannot be embedded.

    Raises:
        GeometryError: If a solve fails.
    """
    var embedder = ConvexEmbedder(geom, options)
    return embedder.run()


def embed_convex(
    mesh: ManifoldSurfaceMesh,
    edge_lengths: EdgeData[Float64],
    options: EmbedConvexOptions = EmbedConvexOptions(),
) raises GeometryError -> EmbedConvexResult:
    """Returns the convex polyhedron with given edge lengths.

    Args:
        mesh: The mesh: genus 0, triangles, no boundary.
        edge_lengths: Each edge's length (every vertex's angle sum at most
            `2 pi`).
        options: The options (defaults to `EmbedConvexOptions()`).

    Returns:
        The polyhedron; without a geometry, and with a message, if the input
        cannot be embedded.

    Raises:
        GeometryError: If a solve fails.
    """
    var geom = EdgeLengthGeometry(mesh.copy(), edge_lengths.copy())
    return embed_convex(geom, options)


def embed_convex(
    mesh: ManifoldSurfaceMesh,
    texture_coordinates: CornerData[Vector2],
    options: EmbedConvexOptions = EmbedConvexOptions(),
) raises GeometryError -> EmbedConvexResult:
    """Returns the convex polyhedron with the edge lengths of a texture
    map: each edge's length on its two sides averaged (they differ across
    a seam).

    Args:
        mesh: The mesh: genus 0, triangles, no boundary.
        texture_coordinates: Each corner's coordinates.
        options: The options (defaults to `EmbedConvexOptions()`).

    Returns:
        The polyhedron; without a geometry, and with a message, if the input
        cannot be embedded.

    Raises:
        GeometryError: If a solve fails.
    """
    return embed_convex(
        mesh, texture_lengths(mesh, texture_coordinates), options
    )


def texture_lengths(
    mesh: ManifoldSurfaceMesh, texture_coordinates: CornerData[Vector2]
) -> EdgeData[Float64]:
    """Returns each edge's length in a texture map, its two sides averaged.

    Args:
        mesh: A triangle mesh without boundary.
        texture_coordinates: Each corner's coordinates.

    Returns:
        The lengths.
    """
    var lengths = EdgeData[Float64](mesh, 0.0)
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        var t = mesh.twin(h)
        var l_ij = (
            texture_coordinates[mesh.corner(h)]
            - texture_coordinates[mesh.corner(mesh.next(h))]
        ).norm()
        var l_ji = (
            texture_coordinates[mesh.corner(t)]
            - texture_coordinates[mesh.corner(mesh.next(t))]
        ).norm()
        lengths[e] = (l_ij + l_ji) / 2.0
    return lengths^


# ===----------------------------------------------------------------------=== #
# ConvexEmbedder
# ===----------------------------------------------------------------------=== #


struct ConvexEmbedder(Movable):
    """Embeds a convex metric as a polyhedron, step by step:
    geometry-central's `ConvexEmbedder` (see the module doc string).

    Call `init()`, then `embed()` (or `step_embedding()` repeatedly), then
    `refresh_vertex_coordinates()`.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var options: EmbedConvexOptions
    """The options."""
    var tri: IntegerCoordinatesIntrinsicTriangulation
    """The triangulation being embedded (its vertices the input's)."""
    var r: VertexData[Float64]
    """Each radius: from the apex to the vertex."""
    var local_layout: CornerData[Vector3]
    """Each corner's position in its tetrahedron's layout (the layouts
    disagree while curvature is left)."""
    var embedding: VertexData[Vector3]
    """Each vertex's position: its corners' average."""
    var apex: Vector3
    """The apex's position in the layout."""
    var message: String
    """Why `init()` or `embed()` failed, if it did."""
    var _length_scale: Float64
    """The input's mean edge length."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(
        out self,
        mut geom: Some[IntrinsicGeometry],
        options: EmbedConvexOptions = EmbedConvexOptions(),
    ) raises GeometryError:
        """Prepares to embed a geometry (copied into the triangulation).

        Args:
            geom: The input geometry (a compressed triangle mesh).
            options: The options (defaults to `EmbedConvexOptions()`).

        Raises:
            GeometryError: If the triangulation cannot be built.
        """
        self.options = options.copy()
        self.tri = IntegerCoordinatesIntrinsicTriangulation(geom)
        ref mesh = self.tri.mesh()
        self.r = VertexData[Float64](mesh, 0.0)
        self.local_layout = CornerData[Vector3](mesh, Vector3.zero())
        self.embedding = VertexData[Vector3](mesh, Vector3.zero())
        self.apex = Vector3.zero()
        self.message = String()
        var total = 0.0
        for e in mesh.edges():
            total += self.tri.edge_lengths()[e]
        self._length_scale = total / Float64(max(1, mesh.n_edges()))

    # ===------------------------------------------------------------------=== #
    # The method
    # ===------------------------------------------------------------------=== #

    def run(mut self) raises GeometryError -> EmbedConvexResult:
        """Initializes, embeds, and returns the result.

        Returns:
            The polyhedron, or a failed result with a message.

        Raises:
            GeometryError: If a solve fails.
        """
        var result = EmbedConvexResult()
        if not self.init():
            result.message = self.message
            return result^
        result.success = self.embed()
        result.message = self.message
        self.refresh_vertex_coordinates()
        result.geometry = VertexPositionGeometry(
            self.tri.mesh().copy(),
            self.embedding.copy(),
        )
        return result^

    def init(mut self) raises GeometryError -> Bool:
        """Checks the input and finds initial radii (after flipping the
        triangulation to Delaunay).

        Returns:
            False, with a message, if the input is not a convex metric on a
            sphere or no initial radii work.

        Raises:
            GeometryError: If a flip's update does.
        """
        if self.tri.mesh().has_boundary():
            self.message = "cannot embed surfaces with boundary"
            return False
        if not self.tri.mesh().is_triangular():
            self.message = "all faces of the input mesh must be triangles"
            return False
        if self.tri.mesh().genus() != 0:
            self.message = "the input mesh must have spherical topology"
            return False
        if not self._is_metric_convex():
            self.message = (
                "the input metric must have vertex angle sums <= 2 pi"
            )
            return False
        _ = self.tri.flip_to_delaunay()
        if not self._initialize_radii():
            self.message = "failed to initialize the embedding"
            return False
        return True

    def embed(mut self) raises GeometryError -> Bool:
        """Takes steps until the curvature around every radius is under the
        tolerance.

        Returns:
            Whether it converged within `max_steps`.

        Raises:
            GeometryError: If a solve fails.
        """
        for step in range(self.options.max_steps):
            self.step_embedding()
            if self._embedding_converged():
                if self.options.verbose:
                    print("ConvexEmbedder: converged after", step, "steps")
                return True
        self.message = String(
            t"failed to converge to a tolerance of"
            t" {self.options.embedding_tolerance} after"
            t" {self.options.max_steps} steps"
        )
        return False

    def step_embedding(mut self) raises GeometryError:
        """Takes one step: lowers every curvature by a fraction, solving for
        the radii by Newton's method (halving the fraction while that fails),
        then flips edges that are not convex.

        Raises:
            GeometryError: If a solve fails.
        """
        var r0 = self.r.copy()
        var tau = self.options.initial_step_size
        for _ in range(self.options.max_line_search_steps):
            var kappa_star = VertexData[Float64](self.tri.mesh(), 0.0)
            for v in self.tri.mesh().vertices():
                kappa_star[v] = (1.0 - tau) * self._kappa(v)
            if self._solve_newton(kappa_star):
                self._flip_to_convex()
                return
            self.r = r0.copy()
            tau *= 0.5

    def refresh_vertex_coordinates(mut self):
        """Lays out the tetrahedra one by one from the first face (each
        corner's position in `local_layout`), and averages each vertex's
        corners into `embedding`."""
        ref mesh = self.tri.mesh()
        self.local_layout = CornerData[Vector3](mesh, Vector3.zero())
        var f0 = mesh.face(0)
        var ij = mesh.halfedge(f0)
        var jk = mesh.next(ij)
        var ki = mesh.next(jk)
        var cos_i = _interior_angle_cosine(
            self._l(jk), self._l(ki), self._l(ij)
        )
        var sin_i = sqrt(1.0 - cos_i * cos_i)
        var ci = mesh.corner(ij)
        var cj = mesh.corner(jk)
        var ck = mesh.corner(ki)
        self.local_layout[ci] = Vector3(0.0, 0.0, 0.0)
        self.local_layout[cj] = Vector3(self._l(ij), 0.0, 0.0)
        self.local_layout[ck] = Vector3(
            self._l(ki) * cos_i, self._l(ki) * sin_i, 0.0
        )
        self.apex = tet_fourth_point(
            self.local_layout[ci],
            self.local_layout[cj],
            self.local_layout[ck],
            self.r[mesh.vertex(ij)],
            self.r[mesh.vertex(jk)],
            self.r[mesh.vertex(ki)],
        )
        # breadth first over the faces
        var visited = FaceData[Bool](mesh, False)
        visited[f0] = True
        var queue = List[Halfedge]()
        for h in [ij, jk, ki]:
            if not visited[mesh.face(mesh.twin(h))]:
                queue.append(mesh.twin(h))
                visited[mesh.face(mesh.twin(h))] = True
        var head = 0
        while head < len(queue):
            ij = queue[head]
            head += 1
            jk = mesh.next(ij)
            ki = mesh.next(jk)
            ci = mesh.corner(ij)
            cj = mesh.corner(jk)
            ck = mesh.corner(ki)
            self.local_layout[ci] = self.local_layout[
                mesh.corner(mesh.next(mesh.twin(ij)))
            ]
            self.local_layout[cj] = self.local_layout[
                mesh.corner(mesh.twin(ij))
            ]
            self.local_layout[ck] = tet_fourth_point(
                self.local_layout[ci],
                self.apex,
                self.local_layout[cj],
                self._l(ki),
                self.r[mesh.vertex(ki)],
                self._l(jk),
            )
            for h in [jk, ki]:
                if not visited[mesh.face(mesh.twin(h))]:
                    queue.append(mesh.twin(h))
                    visited[mesh.face(mesh.twin(h))] = True
        self.embedding = VertexData[Vector3](mesh, Vector3.zero())
        for v in mesh.vertices():
            var sum = Vector3.zero()
            for c in mesh.adjacent_corners(v):
                sum += self.local_layout[c]
            self.embedding[v] = sum / Float64(mesh.degree(v))

    # ===------------------------------------------------------------------=== #
    # Private methods
    # ===------------------------------------------------------------------=== #

    def _embedding_converged(self) -> Bool:
        """Returns whether every radius's curvature is under the
        tolerance."""
        for v in self.tri.mesh().vertices():
            if abs(self._kappa(v)) > self.options.embedding_tolerance:
                return False
        return True

    def _is_metric_convex(self) -> Bool:
        """Returns whether no vertex's curvature is negative (beyond the
        tolerance)."""
        for v in self.tri.mesh().vertices():
            if self._delta(v) < -self.options.metric_convexity_tolerance:
                return False
        return True

    def _is_embedding_convex(self) -> Bool:
        """Returns whether no edge's dihedral angles sum over `pi` (beyond
        the tolerance)."""
        for e in self.tri.mesh().edges():
            if PI - self._theta(e) < -self.options.edge_convexity_tolerance:
                return False
        return True

    def _initial_radius(self) -> Float64:
        """Returns the largest circumradius of a face (a smaller radius
        leaves that face no tetrahedron)."""
        var big = 0.0
        for f in self.tri.mesh().faces():
            big = max(big, self._circumradius(f))
        return big

    def _initialize_radii(mut self) -> Bool:
        """Sets every radius to the same value, growing it by half until the
        tetrahedra are valid and convex enough."""
        var big = self._initial_radius()
        while True:
            for v in self.tri.mesh().vertices():
                self.r[v] = big
            var valid = self._is_embedding_convex()
            if not valid and self.options.verbose:
                print("mean curvature is negative for radius", big)
            for v in self.tri.mesh().vertices():
                var k = self._kappa(v)
                if k < -1e-3 or self._delta(v) < k:
                    valid = False
                    break
            if valid:
                break
            if big > 1e16 * self._length_scale:
                if self.options.verbose:
                    print("could not find valid initial radii")
                return False
            big *= 1.5
        if self.options.verbose:
            print("setting initial radii to", big)
        return True

    def _solve_newton(
        mut self, kappa_star: VertexData[Float64]
    ) raises GeometryError -> Bool:
        """Solves `kappa(r) = kappa*` for the radii by Newton's method (the
        radii updated in place), keeping the triangle inequalities.

        Returns:
            Whether it converged.
        """
        ref mesh = self.tri.mesh()
        var n = mesh.n_vertices()
        for _ in range(self.options.max_newton_iterations):
            var u = List[Float64](length=n, fill=0.0)
            var norm2 = 0.0
            for v in mesh.vertices():
                var x = self._kappa(v) - kappa_star[v]
                u[v.index()] = x
                norm2 += x * x
            if sqrt(norm2) < self.options.newton_tolerance:
                return True
            var hessian = self._hessian()
            guard case .some(ref j) = hessian else:
                if self.options.verbose:
                    print("the Hessian has invalid entries")
                return False
            var solver = CholeskyOrLU(j, try_cholesky=False)
            var b = real_vector(n)
            for i in range(n):
                # SAFETY: `b` has `n` entries.
                b.unsafe_set(i, u[i])
            var step = solver.solve(b)
            var tau = 1.0
            var r0 = self.r.copy()
            for _ in range(self.options.max_newton_line_search_steps):
                for v in mesh.vertices():
                    # SAFETY: `step` has `n` entries, as `b` does, and vertex
                    # indices are below `n`: the triangulation's constructor
                    # takes only a compressed mesh, and embedding only flips
                    # its edges.
                    self.r[v] = r0[v] - tau * step.unsafe_get(v.index())
                # the tetrahedra's triangles must keep a margin
                if self._min_tri_slack() < 1e-3 * self._length_scale:
                    self.r = r0.copy()
                    tau *= 0.5
                else:
                    break
        if self.options.verbose:
            print(
                "Newton's method failed to converge to",
                self.options.newton_tolerance,
            )
        return False

    def _hessian(self) raises GeometryError -> Optional[CSRMatrix]:
        """Returns the Jacobian `dkappa/dr`, or None if an entry is not
        finite."""
        ref mesh = self.tri.mesh()
        var rows = List[Int]()
        var cols = List[Int]()
        var vals = List[Float64]()
        for h in mesh.halfedges():
            var i = mesh.tip_vertex(h).index()
            var j = mesh.vertex(h).index()
            if i != j:
                var x = self._hessian_off_diagonal(h)
                if isinf(x) or isnan(x):
                    return None
                rows.append(i)
                cols.append(j)
                vals.append(x)
        for v in mesh.vertices():
            var x = self._hessian_diagonal(v)
            if isinf(x) or isnan(x):
                return None
            rows.append(v.index())
            cols.append(v.index())
            vals.append(x)
        var n = mesh.n_vertices()
        return CSRMatrix.from_coo(n, n, rows, cols, vals)

    def _hessian_off_diagonal(self, ij: Halfedge) -> Float64:
        """Returns `dkappa_i / dr_j` for the edge of `ij`."""
        var ji = self.tri.mesh().twin(ij)
        return (_cot(self._alpha(ij)) + _cot(self._alpha(ji))) / (
            self._l(ij) * sin(self._rho(ij)) * sin(self._rho(ji))
        )

    def _hessian_diagonal(self, i: Vertex) -> Float64:
        """Returns `dkappa_i / dr_i`."""
        ref mesh = self.tri.mesh()
        var sum = 0.0
        for ji in mesh.incoming_halfedges(i):
            var j = mesh.vertex(ji)
            var ij = mesh.twin(ji)
            if j == i:
                var s = sin(self._rho(ji))
                sum += (
                    self._l(ji)
                    * (_cot(self._alpha(ji)) + _cot(self._alpha(ij)))
                    / (self.r[i] * self.r[i] * s * s)
                    / 2.0
                )
            else:
                sum += cos(self._phi(ij)) * self._hessian_off_diagonal(ij)
        return -sum

    def _min_tri_slack(self) -> Float64:
        """Returns the smallest slack of a triangle inequality of any
        tetrahedron's side triangle (negative where one fails)."""
        ref mesh = self.tri.mesh()
        var m = Float64.max
        for ij in mesh.halfedges():
            var i = mesh.vertex(ij)
            var j = mesh.vertex(mesh.next(ij))
            var l = self._l(ij)
            m = min(m, l + self.r[i] - self.r[j])
            m = min(m, self.r[i] + self.r[j] - l)
            m = min(m, self.r[j] + l - self.r[i])
        return m

    def _l(self, h: Halfedge) -> Float64:
        """Returns the length of a halfedge's edge."""
        return self.tri.edge_lengths()[self.tri.mesh().edge(h)]

    def _gamma(self, ijk: Corner) -> Float64:
        """Returns the angle of a face at a corner."""
        ref mesh = self.tri.mesh()
        var ij = mesh.halfedge(ijk)
        var jk = mesh.next(ij)
        var ki = mesh.next(jk)
        return _interior_angle(self._l(jk), self._l(ij), self._l(ki))

    def _cos_sin_gamma(self, ijk: Corner) -> Tuple[Float64, Float64]:
        """Returns the cosine and sine of `_gamma(ijk)`."""
        ref mesh = self.tri.mesh()
        var ij = mesh.halfedge(ijk)
        var jk = mesh.next(ij)
        var ki = mesh.next(jk)
        var c = max(
            -1.0,
            min(
                1.0,
                _interior_angle_cosine(self._l(jk), self._l(ij), self._l(ki)),
            ),
        )
        return (c, sqrt(max(0.0, 1.0 - c * c)))

    def _rho(self, ij: Halfedge) -> Float64:
        """Returns the angle between edge ij and the radius to j."""
        ref mesh = self.tri.mesh()
        var i = mesh.vertex(ij)
        var j = mesh.vertex(mesh.next(ij))
        return _interior_angle(self.r[i], self._l(ij), self.r[j])

    def _cos_rho(self, ij: Halfedge) -> Float64:
        """Returns the cosine of `_rho(ij)`."""
        ref mesh = self.tri.mesh()
        var i = mesh.vertex(ij)
        var j = mesh.vertex(mesh.next(ij))
        return _interior_angle_cosine(self.r[i], self._l(ij), self.r[j])

    def _cos_sin_rho(self, ij: Halfedge) -> Tuple[Float64, Float64]:
        """Returns the cosine and sine of `_rho(ij)`."""
        var c = max(-1.0, min(1.0, self._cos_rho(ij)))
        return (c, sqrt(max(0.0, 1.0 - c * c)))

    def _phi(self, ij: Halfedge) -> Float64:
        """Returns the angle at the apex of the tetrahedron's side over
        edge ij."""
        ref mesh = self.tri.mesh()
        var i = mesh.vertex(ij)
        var j = mesh.vertex(mesh.next(ij))
        return _interior_angle(self._l(ij), self.r[i], self.r[j])

    def _alpha(self, ij: Halfedge) -> Float64:
        """Returns the dihedral angle along edge ij, in its face's
        tetrahedron."""
        ref mesh = self.tri.mesh()
        var ji = mesh.twin(ij)
        var ki = mesh.next(mesh.next(ij))
        var c_rho_ki = self._cos_rho(ki)
        var rho_ji = self._cos_sin_rho(ji)
        var g = self._cos_sin_gamma(mesh.corner(ij))
        return _acos_clamp((c_rho_ki - rho_ji[0] * g[0]) / (rho_ji[1] * g[1]))

    def _beta(self, ijk: Corner) -> Float64:
        """Returns the dihedral angle along the radius to i, between j and
        k."""
        ref mesh = self.tri.mesh()
        var ij = mesh.halfedge(ijk)
        var ji = mesh.twin(ij)
        var ki = mesh.next(mesh.next(ij))
        var c_gamma = self._cos_sin_gamma(ijk)[0]
        var a = self._cos_sin_rho(ji)
        var b = self._cos_sin_rho(ki)
        return _acos_clamp((c_gamma - a[0] * b[0]) / (a[1] * b[1]))

    def _theta(self, e: Edge) -> Float64:
        """Returns the sum of the dihedral angles along an edge."""
        ref mesh = self.tri.mesh()
        var h = mesh.halfedge(e)
        return self._alpha(h) + self._alpha(mesh.twin(h))

    def _omega(self, i: Vertex) -> Float64:
        """Returns the sum of the dihedral angles around a radius."""
        var sum = 0.0
        for c in self.tri.mesh().adjacent_corners(i):
            sum += self._beta(c)
        return sum

    def _delta(self, i: Vertex) -> Float64:
        """Returns a vertex's angle defect on the surface."""
        var sum = 2.0 * PI
        for c in self.tri.mesh().adjacent_corners(i):
            sum -= self._gamma(c)
        return sum

    def _kappa(self, i: Vertex) -> Float64:
        """Returns the curvature around a radius."""
        return 2.0 * PI - self._omega(i)

    def _circumradius(self, f: Face) -> Float64:
        """Returns a face's circumradius."""
        ref mesh = self.tri.mesh()
        var ij = mesh.halfedge(f)
        var jk = mesh.next(ij)
        var ki = mesh.next(jk)
        var a = triangle_area(self._l(ij), self._l(jk), self._l(ki))
        return self._l(ij) * self._l(jk) * self._l(ki) / (4.0 * a)

    def _flip_to_convex(mut self) raises GeometryError:
        """Flips edges whose dihedral angles sum over `pi` until none is
        left (that can be flipped)."""
        var queue = List[Edge]()
        var in_queue = EdgeData[Bool](self.tri.mesh(), True)
        for e in self.tri.mesh().edges():
            queue.append(e)
        var head = 0
        var n_flips = 0
        while head < len(queue):
            var e = queue[head]
            head += 1
            in_queue[e] = False
            if self._theta(e) > PI + self.options.edge_convexity_tolerance:
                if self.tri.flip_edge_if_possible(e):
                    var h = self.tri.mesh().halfedge(e)
                    var t = self.tri.mesh().twin(h)
                    for ne in [
                        self.tri.mesh().edge(self.tri.mesh().next(h)),
                        self.tri.mesh().edge(
                            self.tri.mesh().next(self.tri.mesh().next(h))
                        ),
                        self.tri.mesh().edge(self.tri.mesh().next(t)),
                        self.tri.mesh().edge(
                            self.tri.mesh().next(self.tri.mesh().next(t))
                        ),
                    ]:
                        if ne != e and not in_queue[ne]:
                            queue.append(ne)
                            in_queue[ne] = True
                    n_flips += 1
                elif self.options.verbose:
                    print("failed to flip a nonconvex edge")
        if self.options.verbose:
            print("flipped", n_flips, "edges")


def _cot(angle: Float64) -> Float64:
    """Returns the cotangent."""
    return cos(angle) / sin(angle)


def _acos_clamp(x: Float64) -> Float64:
    """Returns `acos` of `x` clamped to `[-1, 1]`."""
    return acos(max(-1.0, min(1.0, x)))


def _interior_angle_cosine(a: Float64, b: Float64, c: Float64) -> Float64:
    """Returns the cosine of a triangle's angle opposite side `a`."""
    return (b * b + c * c - a * a) / (2.0 * b * c)


def _interior_angle(a: Float64, b: Float64, c: Float64) -> Float64:
    """Returns a triangle's angle opposite side `a`."""
    return _acos_clamp(_interior_angle_cosine(a, b, c))
