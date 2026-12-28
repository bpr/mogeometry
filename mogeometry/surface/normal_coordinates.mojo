# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# normal_coordinates.h and src/surface/normal_coordinates.cpp (commit 019669d,
# MIT License, Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Encodes curves on a triangle mesh by how many times they cross each
edge: normal coordinates.

A family of curves that do not cross each other (and may end at
vertices) is determined, up to sliding along the faces, by the number of
times it crosses each edge; an edge the curves run along gets a negative
count (-1 for one curve along it). `NormalCoordinates` holds these
counts, and, per halfedge, the roundabout: which of the curves leaving
the halfedge's tail vertex, counted counterclockwise from the vertex's
first one, comes just after the halfedge. The integer coordinates
intrinsic triangulation stores the input mesh's edges this way, on the
intrinsic mesh.

Within a triangle the counts determine everything: how many arcs cut
off each corner (`corner_coord`, `strict_corner_coord`) and how many
leave a corner for the opposite edge (`strict_degree`). From these, a
curve is followed from edge to edge (`topological_trace()`), and laid
out straight across its strip of triangles to find where it crosses each
edge (`generate_full_single_geodesic_geometry()`).

Curves always cross halfedges from right to left: walking along a curve,
the halfedges it crosses point to its left.

*Differences from geometry-central:* the methods take the mesh (the
coordinates do not hold a reference to it) and the edge lengths where
geometry-central takes an `IntrinsicGeometryInterface`; a curve is a
list of `NormalCoordinatesCrossing`s rather than pairs; `validate()`,
declared but never defined in geometry-central, is not ported.

Examples:

```mojo
var nc = NormalCoordinates(mesh)
nc.set_curves_from_edges(mesh)  # each edge carries one curve along it
var data = nc.compute_flipped_data(mesh, e)
_ = mesh.flip(e, False)
nc.apply_flipped_data(mesh, e, data)
```
"""

from std.math import acos, atan2, cos, sin

from mogeometry.errors import GeometryError
from mogeometry.surface.halfedge_element_types import (
    Corner,
    Edge,
    EdgeData,
    Face,
    Halfedge,
    HalfedgeData,
    Vertex,
    VertexData,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.surface_point import SurfacePoint
from mogeometry.utilities.elementary_geometry import (
    segment_segment_intersection,
)
from mogeometry.utilities.utilities import PI, clamp
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


@inline(.always)
def _pos(x: Int) -> Int:
    """Returns `max(x, 0)`."""
    return x if x > 0 else 0


@inline(.always)
def _neg(x: Int) -> Int:
    """Returns `min(x, 0)`."""
    return x if x < 0 else 0


@inline(.always)
def _ppf(x: Float64) -> Float64:
    """Returns `max(x, 0)`."""
    return max(x, 0.0)


@inline(.always)
def _nnf(x: Float64) -> Float64:
    """Returns `min(x, 0)`."""
    return min(x, 0.0)


# ===----------------------------------------------------------------------=== #
# Curves
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct NormalCoordinatesCrossing(Equatable, ImplicitlyCopyable, Writable):
    """Represents where a curve crosses an edge: the `index`-th crossing
    from the halfedge's tail (from 0), or, if negative, a curve along the
    halfedge's edge."""

    var index: Int
    """Which crossing along the halfedge, from its tail; negative for a
    curve along the edge."""
    var halfedge: Halfedge
    """The halfedge crossed, pointing to the curve's left."""

    def __eq__(self, other: Self) -> Bool:
        """Returns whether two crossings are the same.

        Args:
            other: The other crossing.

        Returns:
            True if the index and halfedge match.
        """
        return self.index == other.index and self.halfedge == other.halfedge

    def write_to(self, mut writer: Some[Writer]):
        """Writes the crossing.

        Args:
            writer: The writer.
        """
        writer.write("(", self.index, ", ", self.halfedge, ")")


struct NormalCoordinatesCurve(Copyable, Movable):
    """Represents a curve by the crossings along it (geometry-central's
    `NormalCoordinatesCurve`); a curve along an edge is the single
    crossing `(-n, halfedge)`."""

    var crossings: List[NormalCoordinatesCrossing]
    """The crossings, in order along the curve."""

    def __init__(out self):
        """Makes an empty curve."""
        self.crossings = List[NormalCoordinatesCrossing]()

    def __init__(out self, var crossings: List[NormalCoordinatesCrossing]):
        """Makes a curve from its crossings.

        Args:
            crossings: The crossings.
        """
        self.crossings = crossings^


@fieldwise_init
struct GeodesicCrossing(Copyable, Movable):
    """A point of a curve laid out straight, with how far along the
    crossed input edge it is."""

    var point: SurfacePoint
    """The point on the mesh: the start vertex, an edge crossing, or the
    end vertex."""
    var t: Float64
    """Where it is along the straight curve, from 0 at the start to 1 at
    the end."""


@fieldwise_init
struct FlipData(ImplicitlyCopyable):
    """What flipping an edge does to the normal coordinates: its new count
    and its halfedges' new roundabouts."""

    var n: Int
    """The flipped edge's coordinate."""
    var roundabout: Int
    """Its first halfedge's roundabout."""
    var twin_roundabout: Int
    """The twin's roundabout."""


# ===----------------------------------------------------------------------=== #
# Counting in a triangle
# ===----------------------------------------------------------------------=== #


def strict_degree(nij: Int, njk: Int, nki: Int) -> Int:
    """Returns how many arcs leave corner `k` of triangle `ijk` for the
    opposite edge (ignoring arcs along `jk` or `ki`).

    Args:
        nij: The coordinate of edge `ij` (opposite `k`).
        njk: That of edge `jk`.
        nki: That of edge `ki`.

    Returns:
        The count.
    """
    return _pos(_pos(nij) - _pos(njk) - _pos(nki))


def corner_coord(nij: Int, njk: Int, nki: Int) -> Int:
    """Returns how many arcs cut off corner `k` of triangle `ijk`, arcs
    leaving `k` counting -1/2 each (rounded down: geometry-central divides
    in unsigned arithmetic, since its strict degrees are `size_t`, which
    floors a negative quotient).

    Args:
        nij: The coordinate of edge `ij` (opposite `k`).
        njk: That of edge `jk`.
        nki: That of edge `ki`.

    Returns:
        The count.
    """
    var twice = (
        njk
        + nki
        - nij
        - strict_degree(njk, nki, nij)
        - strict_degree(nki, nij, njk)
    )
    return twice // 2


def strict_corner_coord(nij: Int, njk: Int, nki: Int) -> Int:
    """Returns how many arcs cut off corner `k` of triangle `ijk`, 0 if
    arcs leave it.

    Args:
        nij: The coordinate of edge `ij` (opposite `k`).
        njk: That of edge `jk`.
        nki: That of edge `ki`.

    Returns:
        The count.
    """
    return _pos(corner_coord(nij, njk, nki))


def flip_normal_coordinates(
    nij: Int, njk: Int, nki: Int, nil: Int, nlj: Int
) -> Int:
    """Returns the coordinate of edge `kl` after flipping edge `ij` of the
    diamond `i, j, k, l` (triangles `ijk` and `ilj`).

    The curves along edges other than `ij` cannot cross `kl`; those along
    `ij` all do. The rest follows CEPS (Gillespie, Springborn, Crane
    2021).

    Args:
        nij: The coordinate of the flipped edge.
        njk: That of edge `jk`.
        nki: That of edge `ki`.
        nil: That of edge `il`.
        nlj: That of edge `lj`.

    Returns:
        The coordinate of edge `kl`.
    """
    var jk = Float64(_pos(njk))
    var ki = Float64(_pos(nki))
    var il = Float64(_pos(nil))
    var lj = Float64(_pos(nlj))
    var along = -_neg(nij)
    var ij = Float64(_pos(nij))

    var e_ilj = _ppf(lj - ij - il)
    var e_jil = _ppf(il - lj - ij)
    var e_lji = _ppf(ij - il - lj)
    var e_ijk = _ppf(jk - ki - ij)
    var e_jki = _ppf(ki - ij - jk)
    var e_kij = _ppf(ij - jk - ki)
    var c_ilj = -(_nnf(lj - ij - il) + e_jil + e_lji) / 2.0
    var c_jil = -(_nnf(il - lj - ij) + e_ilj + e_lji) / 2.0
    var c_lji = -(_nnf(ij - il - lj) + e_ilj + e_jil) / 2.0
    var c_ijk = -(_nnf(jk - ki - ij) + e_jki + e_kij) / 2.0
    var c_jki = -(_nnf(ki - ij - jk) + e_ijk + e_kij) / 2.0
    var c_kij = -(_nnf(ij - jk - ki) + e_ijk + e_jki) / 2.0
    var doubled = (
        2 * c_lji
        + 2 * c_kij
        + abs(c_jil - c_jki)
        + abs(c_ilj - c_ijk)
        - e_lji
        - e_kij
        + 2 * e_ilj
        + 2 * e_ijk
        + 2 * e_jil
        + 2 * e_jki
    )
    # geometry-central truncates to an int, then divides as ints
    var d = Int(doubled)
    var half = abs(d) // 2
    return (half if d >= 0 else -half) + along


def flip_roundabouts(
    nij: Int,
    njk: Int,
    nki: Int,
    nil: Int,
    nlj: Int,
    nkl: Int,
    rki: Int,
    rlj: Int,
    dk: Int,
    dl: Int,
) -> Tuple[Int, Int]:
    """Returns the roundabouts of the halfedges `kl` and `lk` made by
    flipping edge `ij` (`flip_normal_coordinates()` names the rest).

    Args:
        nij: The coordinate of the flipped edge.
        njk: That of edge `jk`.
        nki: That of edge `ki`.
        nil: That of edge `il`.
        nlj: That of edge `lj`.
        nkl: That of the new edge `kl`.
        rki: The roundabout of halfedge `ki`.
        rlj: The roundabout of halfedge `lj`.
        dk: The number of curves at `k`.
        dl: The number at `l`.

    Returns:
        The roundabouts of `kl` and `lk`.
    """
    var delta_ki = -_neg(nki)
    var delta_lj = -_neg(nlj)
    var e_kil = strict_degree(nil, nki, nkl)
    var e_ljk = strict_degree(njk, nlj, nkl)
    var rkl = 0 if dk == 0 else (rki + delta_ki + e_kil) % dk
    var rlk = 0 if dl == 0 else (rlj + delta_lj + e_ljk) % dl
    return (rkl, rlk)


# ===----------------------------------------------------------------------=== #
# NormalCoordinates
# ===----------------------------------------------------------------------=== #


struct NormalCoordinates(Copyable, Movable):
    """Holds the normal coordinates of a family of curves on a triangle
    mesh, with their roundabouts: geometry-central's `NormalCoordinates`.

    See the module doc string.
    """

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var edge_coords: EdgeData[Int]
    """How many curves cross each edge; negative for curves along it."""
    var roundabouts: HalfedgeData[Int]
    """For each halfedge, the index (counterclockwise from the tail
    vertex's first curve) of the first curve leaving the tail after it."""
    var roundabout_degrees: VertexData[Int]
    """How many curves leave each vertex."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, mesh: ManifoldSurfaceMesh):
        """Makes empty coordinates (no curves) on a mesh.

        Args:
            mesh: The mesh.
        """
        self.edge_coords = EdgeData[Int](mesh, 0)
        self.roundabouts = HalfedgeData[Int](mesh, 0)
        self.roundabout_degrees = VertexData[Int](mesh, 0)

    # ===------------------------------------------------------------------=== #
    # Methods
    # ===------------------------------------------------------------------=== #

    def set_curves_from_edges(mut self, mesh: ManifoldSurfaceMesh):
        """Makes the curves the mesh's own edges: each edge -1, each
        halfedge's roundabout its position around its tail.

        Args:
            mesh: The mesh.
        """
        for e in mesh.edges():
            self.edge_coords[e] = -1
        for v in mesh.vertices():
            var i = 0
            var d = mesh.degree(v)
            self.roundabout_degrees[v] = d
            var he = mesh.halfedge(v)
            while True:
                self.roundabouts[he] = i
                if not mesh.is_interior(he):
                    break
                i = (i + 1) % d
                he = mesh.twin(mesh.next(mesh.next(he)))
                if he == mesh.halfedge(v):
                    break

    def sync(mut self, mesh: ManifoldSurfaceMesh) raises GeometryError:
        """Syncs the containers to the mesh after it grew.

        Args:
            mesh: The mesh.

        Raises:
            GeometryError: If `MeshData.sync()` does.
        """
        self.edge_coords.sync(mesh)
        self.roundabouts.sync(mesh)
        self.roundabout_degrees.sync(mesh)

    # Counting.

    def corner_coord(self, mesh: ManifoldSurfaceMesh, c: Corner) -> Int:
        """Returns how many arcs cut off a corner, arcs leaving it counting
        -1/2 (`corner_coord()`).

        Args:
            mesh: The mesh.
            c: A corner.

        Returns:
            The count.
        """
        var he = mesh.halfedge(c)
        return corner_coord(
            self.edge_coords[mesh.edge(mesh.next(he))],
            self.edge_coords[mesh.edge(mesh.next(mesh.next(he)))],
            self.edge_coords[mesh.edge(he)],
        )

    def strict_degree(self, mesh: ManifoldSurfaceMesh, c: Corner) -> Int:
        """Returns how many arcs leave a corner for the opposite edge.

        Args:
            mesh: The mesh.
            c: A corner.

        Returns:
            The count.
        """
        var he = mesh.halfedge(c)
        return strict_degree(
            self.edge_coords[mesh.edge(mesh.next(he))],
            self.edge_coords[mesh.edge(mesh.next(mesh.next(he)))],
            self.edge_coords[mesh.edge(he)],
        )

    def strict_corner_coord(self, mesh: ManifoldSurfaceMesh, c: Corner) -> Int:
        """Returns how many arcs cut off a corner, 0 if arcs leave it.

        Args:
            mesh: The mesh.
            c: A corner.

        Returns:
            The count.
        """
        var he = mesh.halfedge(c)
        return strict_corner_coord(
            self.edge_coords[mesh.edge(mesh.next(he))],
            self.edge_coords[mesh.edge(mesh.next(mesh.next(he)))],
            self.edge_coords[mesh.edge(he)],
        )

    def triangle_inequality_violation(
        self, mesh: ManifoldSurfaceMesh, f: Face
    ) -> Halfedge:
        """Returns the halfedge of a face whose coordinate exceeds the sum
        of the other two (curves leave the opposite corner), if any.

        Args:
            mesh: The mesh.
            f: A triangle.

        Returns:
            The long halfedge, or the null `Halfedge()`.
        """
        var ha = mesh.halfedge(f)
        var hb = mesh.next(ha)
        var hc = mesh.next(hb)
        var a = _pos(self.edge_coords[mesh.edge(ha)])
        var b = _pos(self.edge_coords[mesh.edge(hb)])
        var c = _pos(self.edge_coords[mesh.edge(hc)])
        if a > b + c:
            return ha
        if b > c + a:
            return hb
        if c > a + b:
            return hc
        return Halfedge()

    def is_encircled_by_loop_curve(
        self, mesh: ManifoldSurfaceMesh, v: Vertex
    ) -> Bool:
        """Returns whether a loop runs around a vertex (every corner cut).

        Args:
            mesh: The mesh.
            v: A vertex.

        Returns:
            True if every corner at it is cut off by an arc.
        """
        for c in mesh.adjacent_corners(v):
            if self.corner_coord(mesh, c) <= 0:
                return False
        return True

    def is_hooked_by_curve(self, mesh: ManifoldSurfaceMesh, v: Vertex) -> Bool:
        """Returns whether a curve hooks around a vertex, entering and
        leaving its one-ring through the same edge.

        Args:
            mesh: The mesh.
            v: A vertex.

        Returns:
            True if exactly one corner at it is not cut off.
        """
        var seen = False
        for c in mesh.adjacent_corners(v):
            if self.corner_coord(mesh, c) <= 0:
                if seen:
                    return False
                seen = True
        return seen

    # Flips.

    def compute_flipped_data(
        self, mesh: ManifoldSurfaceMesh, e: Edge
    ) -> FlipData:
        """Returns what flipping an edge will make of its coordinate and
        roundabouts; call before the mesh flips it.

        Args:
            mesh: The mesh.
            e: An edge between two triangles.

        Returns:
            The new values, for `apply_flipped_data()`.
        """
        var he = mesh.halfedge(e)
        var tw = mesh.twin(he)
        var nij = self.edge_coords[e]
        var njk = self.edge_coords[mesh.edge(mesh.next(he))]
        var nki = self.edge_coords[mesh.edge(mesh.next(mesh.next(he)))]
        var nil = self.edge_coords[mesh.edge(mesh.next(tw))]
        var nlj = self.edge_coords[mesh.edge(mesh.next(mesh.next(tw)))]
        var nkl = flip_normal_coordinates(nij, njk, nki, nil, nlj)
        var rki = self.roundabouts[mesh.next(mesh.next(he))]
        var rlj = self.roundabouts[mesh.next(mesh.next(tw))]
        var dk = self.roundabout_degrees[mesh.vertex(mesh.next(mesh.next(he)))]
        var dl = self.roundabout_degrees[mesh.vertex(mesh.next(mesh.next(tw)))]
        var r = flip_roundabouts(nij, njk, nki, nil, nlj, nkl, rki, rlj, dk, dl)
        return FlipData(nkl, r[0], r[1])

    def apply_flipped_data(
        mut self, mesh: ManifoldSurfaceMesh, e: Edge, data: FlipData
    ):
        """Stores a flipped edge's new coordinate and roundabouts; call
        after the mesh flipped it.

        Args:
            mesh: The mesh.
            e: The flipped edge.
            data: What `compute_flipped_data()` returned.
        """
        var he = mesh.halfedge(e)
        self.edge_coords[e] = data.n
        self.roundabouts[he] = data.roundabout
        self.roundabouts[mesh.twin(he)] = data.twin_roundabout

    # Insertions and splits.

    def apply_vertex_insertion_data(
        mut self, mesh: ManifoldSurfaceMesh, v: Vertex, counts: List[Int]
    ) raises GeometryError:
        """Stores the coordinates of a new vertex's three edges, in the
        order of `mesh.adjacent_edges(v)`.

        Args:
            mesh: The mesh.
            v: The new vertex (degree 3).
            counts: The three coordinates.

        Raises:
            GeometryError: If the vertex is not of degree 3, or a curve would
                touch it.
        """
        if mesh.degree(v) != 3:
            raise GeometryError(
                .value,
                "apply_vertex_insertion_data: the new vertex has degree "
                + String(mesh.degree(v)),
            )
        var i = 0
        for e in mesh.adjacent_edges(v):
            self.edge_coords[e] = counts[i]
            i += 1
        for c in mesh.adjacent_corners(v):
            if self.strict_degree(mesh, c) != 0:
                raise GeometryError(
                    .unsupported, "inserted vertices cannot touch curves"
                )

    def compute_interior_edge_split_data_combinatorial(
        self, mesh: ManifoldSurfaceMesh, e: Edge, i_seg: Int
    ) -> List[Int]:
        """Returns the coordinates of the four edges at a vertex inserted
        on an interior edge, in segment `i_seg` between its crossings
        (from 0 at the tail of its first halfedge).

        Args:
            mesh: The mesh.
            e: The edge.
            i_seg: The segment, `0 <= i_seg <= ` the edge's coordinate.

        Returns:
            The coordinates of the new edges toward `l`, `j`, `k`, and `i`
            (`i -> j` the first halfedge, `k` and `l` the opposite
            vertices of its face and its twin's).
        """
        var he = mesh.halfedge(e)
        var tw = mesh.twin(he)
        if self.edge_coords[e] > 0:
            var n2 = self.edge_coords[e] - i_seg
            var n4 = i_seg
            var ck = mesh.corner(mesh.next(mesh.next(he)))
            var cl = mesh.corner(mesh.next(mesh.next(tw)))
            var n1 = 0
            n1 += _pos(
                self.strict_corner_coord(mesh, mesh.corner(tw)) - _pos(n2)
            )
            n1 += _pos(
                self.strict_corner_coord(mesh, mesh.corner(mesh.next(tw)))
                - _pos(n4)
            )
            n1 += self.strict_corner_coord(mesh, cl)
            n1 += self.strict_degree(mesh, mesh.corner(tw))
            n1 += self.strict_degree(mesh, mesh.corner(mesh.next(tw)))
            var n3 = 0
            n3 += _pos(
                self.strict_corner_coord(mesh, mesh.corner(mesh.next(he)))
                - _pos(n2)
            )
            n3 += _pos(
                self.strict_corner_coord(mesh, mesh.corner(he)) - _pos(n4)
            )
            n3 += self.strict_corner_coord(mesh, ck)
            n3 += self.strict_degree(mesh, mesh.corner(he))
            n3 += self.strict_degree(mesh, mesh.corner(mesh.next(he)))
            return [n1, n2, n3, n4]
        var nil = self.edge_coords[mesh.edge(mesh.next(tw))]
        var nlj = self.edge_coords[mesh.edge(mesh.next(mesh.next(tw)))]
        var njk = self.edge_coords[mesh.edge(mesh.next(he))]
        var nki = self.edge_coords[mesh.edge(mesh.next(mesh.next(he)))]
        var n1 = max(nil, max(nlj, 0))
        var n3 = max(njk, max(nki, 0))
        return [n1, self.edge_coords[e], n3, self.edge_coords[e]]

    def compute_boundary_edge_split_data_geodesic(
        self,
        mesh: ManifoldSurfaceMesh,
        lengths: EdgeData[Float64],
        e: Edge,
        location: Float64,
    ) raises GeometryError -> List[Int]:
        """Returns the coordinates of the three edges at a vertex inserted
        on a boundary edge, `location` along its interior halfedge.

        Args:
            mesh: The mesh.
            lengths: The edge lengths.
            e: A boundary edge.
            location: Where along its first halfedge (flipped if that is
                exterior).

        Returns:
            The coordinates of the new edges toward `j`, `k`, and `i`.

        Raises:
            GeometryError: If `e` is not on the boundary.
        """
        if not mesh.is_boundary(e):
            raise GeometryError(
                .unsupported,
                (
                    "compute_boundary_edge_split_data_geodesic: not a boundary"
                    " edge"
                ),
            )
        var he = mesh.halfedge(e)
        var t = location
        if not mesh.is_interior(he):
            he = mesh.twin(he)
            t = 1 - t
        if self.edge_coords[e] > 0:
            var crossings = self.generate_geodesic_crossing_locations(
                mesh, lengths, he
            )
            var n2 = self.edge_coords[e]
            var n4 = 0
            for c in crossings:
                if t > c:
                    n2 -= 1
                    n4 += 1
            var ck = mesh.corner(mesh.next(mesh.next(he)))
            var n3 = 0
            n3 += _pos(
                self.strict_corner_coord(mesh, mesh.corner(mesh.next(he)))
                - _pos(n2)
            )
            n3 += _pos(
                self.strict_corner_coord(mesh, mesh.corner(he)) - _pos(n4)
            )
            n3 += self.strict_corner_coord(mesh, ck)
            n3 += self.strict_degree(mesh, mesh.corner(he))
            n3 += self.strict_degree(mesh, mesh.corner(mesh.next(he)))
            return [n2, n3, n4]
        var h0 = mesh.halfedge(e)
        var njk = self.edge_coords[mesh.edge(mesh.next(h0))]
        var nki = self.edge_coords[mesh.edge(mesh.next(mesh.next(h0)))]
        var n3 = max(njk, max(nki, 0))
        return [self.edge_coords[e], n3, self.edge_coords[e]]

    def set_roundabout_from_prev_roundabout(
        mut self, mesh: ManifoldSurfaceMesh, he: Halfedge
    ):
        """Sets a halfedge's roundabout from that of the halfedge before it
        (clockwise) at its tail.

        Args:
            mesh: The mesh.
            he: A halfedge.
        """
        var v = mesh.vertex(he)
        if not mesh.is_interior(he):
            # the last halfedge at a boundary vertex
            self.roundabouts[he] = self.roundabout_degrees[v] - 1
            return
        var prev = mesh.next(mesh.twin(he))
        var delta = -_neg(self.edge_coords[mesh.edge(prev)])
        var r_prev = self.roundabouts[prev]
        var em = self.strict_degree(mesh, mesh.corner(prev))
        var d = self.roundabout_degrees[v]
        self.roundabouts[he] = 0 if d == 0 else (r_prev + delta + em) % d

    # Tracing.

    def step_topological_curve(
        self, mesh: ManifoldSurfaceMesh, mut he: Halfedge, mut index: Int
    ) -> Bool:
        """Follows a curve across one face: from crossing `index` of `he`
        (whose twin's face it enters) to the next crossing.

        Args:
            mesh: The mesh.
            he: The crossed halfedge; set to the next one.
            index: The crossing's index; set to the next one's.

        Returns:
            True if the curve ends at the face's opposite vertex (then `he`
            and `index` are left at the twin), else False.
        """
        he = mesh.twin(he)
        var cikj = self.strict_corner_coord(mesh, mesh.corner(mesh.next(he)))
        var cjik = self.strict_corner_coord(mesh, mesh.corner(he))
        var nij = _pos(self.edge_coords[mesh.edge(he)])
        if index < cikj:
            he = mesh.next(he)
            return False
        if index >= nij - cjik:
            var nkj = _pos(
                self.edge_coords[mesh.edge(mesh.next(mesh.next(he)))]
            )
            he = mesh.next(mesh.next(he))
            index = nkj + index - nij
            return False
        return True

    def topological_trace(
        self, mesh: ManifoldSurfaceMesh, he_start: Halfedge, index_start: Int
    ) raises GeometryError -> NormalCoordinatesCurve:
        """Follows a curve forward from a crossing until it ends at a
        vertex, reaches the boundary, or closes.

        Args:
            mesh: The mesh.
            he_start: The crossed halfedge (pointing to the curve's left).
            index_start: Which crossing along it.

        Returns:
            The crossings from the start; a closed curve or one reaching
            the boundary repeats its last crossing.

        Raises:
            GeometryError: If an index is out of range (bad coordinates).
        """
        var he = he_start
        var index = index_start
        var path = NormalCoordinatesCurve()
        while True:
            var n = self.edge_coords[mesh.edge(he)]
            if index >= n:
                raise GeometryError(
                    .index, t"invalid tracing index: {index} of {n}"
                )
            path.crossings.append(NormalCoordinatesCrossing(index, he))
            if self.step_topological_curve(mesh, he, index):
                break
            if (he == he_start and index == index_start) or mesh.is_boundary(
                mesh.edge(he)
            ):
                path.crossings.append(NormalCoordinatesCrossing(index, he))
                break
        return path^

    def topological_trace(
        self, mesh: ManifoldSurfaceMesh, c: Corner, index: Int
    ) raises GeometryError -> NormalCoordinatesCurve:
        """Follows the `index`-th curve leaving a corner for the opposite
        edge.

        Args:
            mesh: The mesh.
            c: The corner.
            index: Which of its curves, from 0.

        Returns:
            Its crossings.

        Raises:
            GeometryError: If no curve leaves the corner.
        """
        var he = mesh.next(mesh.halfedge(c))
        if self.strict_degree(mesh, c) <= 0:
            raise GeometryError(
                .internal, "topological_trace: no curve leaves the corner"
            )
        var offset = _pos(self.edge_coords[mesh.edge(mesh.halfedge(c))])
        if mesh.is_boundary(mesh.edge(he)):
            return NormalCoordinatesCurve(
                [NormalCoordinatesCrossing(index + offset, he)]
            )
        return self.topological_trace(mesh, he, index + offset)

    def topological_trace_bidirectional(
        self, mesh: ManifoldSurfaceMesh, he: Halfedge, index: Int
    ) raises GeometryError -> Tuple[NormalCoordinatesCurve, Int]:
        """Follows a curve both ways from a crossing.

        Args:
            mesh: The mesh.
            he: The crossed halfedge.
            index: Which crossing along it.

        Returns:
            The curve's crossings, and the position of the given crossing
            in them.

        Raises:
            GeometryError: If the edge has no crossings, or the curve is a loop.
        """
        if self.edge_coords[mesh.edge(he)] <= 0:
            raise GeometryError(
                .state,
                "topological_trace_bidirectional: the edge has no crossings",
            )
        var forward = self.topological_trace(mesh, he, index)
        if (
            len(forward.crossings) > 1
            and forward.crossings[0].halfedge
            == forward.crossings[len(forward.crossings) - 1].halfedge
        ):
            raise GeometryError(
                .internal, "encountered a loop while tracing normal coordinates"
            )
        var backward = self.topological_trace(
            mesh, mesh.twin(he), self.edge_coords[mesh.edge(he)] - index - 1
        )
        var out = List[NormalCoordinatesCrossing]()
        for i in range(len(backward.crossings) - 1, -1, -1):
            var p = backward.crossings[i]
            out.append(
                NormalCoordinatesCrossing(
                    self.edge_coords[mesh.edge(p.halfedge)] - p.index - 1,
                    mesh.twin(p.halfedge),
                )
            )
        var origin = len(out) - 1
        for i in range(1, len(forward.crossings)):
            out.append(forward.crossings[i])
        return (NormalCoordinatesCurve(out^), origin)

    def topological_trace_all_curves(
        self, mesh: ManifoldSurfaceMesh
    ) raises GeometryError -> List[NormalCoordinatesCurve]:
        """Traces every curve: those leaving corners, the closed loops,
        and the curves along edges (as `(-n, halfedge)`).

        Args:
            mesh: The mesh.

        Returns:
            The curves.

        Raises:
            GeometryError: If the coordinates are invalid.
        """
        var curves = List[NormalCoordinatesCurve]()
        for c in mesh.corners():
            for i in range(self.strict_degree(mesh, c)):
                curves.append(self.topological_trace(mesh, c, i))
        var visited = EdgeData[List[Bool]](mesh, List[Bool]())
        for e in mesh.edges():
            visited[e] = List[Bool](
                length=_pos(self.edge_coords[e]), fill=False
            )
        for curve in curves:
            self._visit(mesh, curve, visited)
        var loops = List[NormalCoordinatesCurve]()
        for b in mesh.boundary_loops():
            for e in mesh.adjacent_edges(b):
                for i in range(self.edge_coords[e]):
                    if not visited[e][i]:
                        var curve = self.topological_trace(
                            mesh,
                            mesh.twin(mesh.halfedge(e)),
                            self.edge_coords[e] - i - 1,
                        )
                        self._visit(mesh, curve, visited)
                        loops.append(curve^)
        for e in mesh.edges():
            for i in range(self.edge_coords[e]):
                if not visited[e][i]:
                    var curve = self.topological_trace(
                        mesh, mesh.halfedge(e), i
                    )
                    self._visit(mesh, curve, visited)
                    loops.append(curve^)
        for curve in loops:
            curves.append(curve.copy())
        for e in mesh.edges():
            if self.edge_coords[e] < 0:
                curves.append(
                    NormalCoordinatesCurve(
                        [
                            NormalCoordinatesCrossing(
                                self.edge_coords[e], mesh.halfedge(e)
                            )
                        ]
                    )
                )
        return curves^

    def _visit(
        self,
        mesh: ManifoldSurfaceMesh,
        curve: NormalCoordinatesCurve,
        mut visited: EdgeData[List[Bool]],
    ) raises GeometryError:
        """Marks a curve's crossings visited."""
        for p in curve.crossings:
            var e = mesh.edge(p.halfedge)
            var i = p.index
            if i < 0 or i >= self.edge_coords[e]:
                raise GeometryError(.internal, "traced an invalid intersection")
            if p.halfedge != mesh.halfedge(e):
                i = self.edge_coords[e] - i - 1
            visited[e][i] = True

    # Geometry.

    def generate_geodesic_crossing_location(
        self,
        mesh: ManifoldSurfaceMesh,
        lengths: EdgeData[Float64],
        he: Halfedge,
        index: Int,
    ) raises GeometryError -> Float64:
        """Returns where along a halfedge its `index`-th curve crosses it,
        the curve laid out straight.

        Args:
            mesh: The mesh.
            lengths: The edge lengths.
            he: A halfedge.
            index: Which crossing.

        Returns:
            The crossing's place along `he`, from 0 at its tail.

        Raises:
            GeometryError: If tracing the curve fails.
        """
        var r = self.topological_trace_bidirectional(mesh, he, index)
        var points = generate_full_single_geodesic_geometry(mesh, lengths, r[0])
        ref p = points[r[1] + 1].point
        if mesh.halfedge(mesh.edge(he)) == he:
            return p.t_edge
        return 1.0 - p.t_edge

    def generate_geodesic_crossing_locations(
        self,
        mesh: ManifoldSurfaceMesh,
        lengths: EdgeData[Float64],
        he: Halfedge,
    ) raises GeometryError -> List[Float64]:
        """Returns where along a halfedge each curve crosses it.

        Args:
            mesh: The mesh.
            lengths: The edge lengths.
            he: A halfedge.

        Returns:
            The crossings' places along `he`, in order.

        Raises:
            GeometryError: If tracing a curve fails.
        """
        var out = List[Float64]()
        for i in range(self.edge_coords[mesh.edge(he)]):
            out.append(
                self.generate_geodesic_crossing_location(mesh, lengths, he, i)
            )
        return out^

    def generate_geodesic_geometry(
        self, mesh: ManifoldSurfaceMesh, lengths: EdgeData[Float64]
    ) raises GeometryError -> List[List[SurfacePoint]]:
        """Lays out every curve straight (`topological_trace_all_curves()`).

        Args:
            mesh: The mesh.
            lengths: The edge lengths.

        Returns:
            Each curve's points.

        Raises:
            GeometryError: If tracing fails.
        """
        var out = List[List[SurfacePoint]]()
        for curve in self.topological_trace_all_curves(mesh):
            out.append(_curve_points(mesh, lengths, curve))
        return out^


def _curve_points(
    mesh: ManifoldSurfaceMesh,
    lengths: EdgeData[Float64],
    curve: NormalCoordinatesCurve,
) raises GeometryError -> List[SurfacePoint]:
    """Returns a curve's points laid out straight; a curve along an edge
    is its two ends."""
    if curve.crossings[0].index < 0:
        var he = curve.crossings[0].halfedge
        return [
            SurfacePoint(mesh.vertex(he)),
            SurfacePoint(mesh.tip_vertex(he)),
        ]
    var out = List[SurfacePoint]()
    for p in generate_full_single_geodesic_geometry(mesh, lengths, curve):
        out.append(p.point)
    return out^


def _corner_angle(
    mesh: ManifoldSurfaceMesh, lengths: EdgeData[Float64], c: Corner
) -> Float64:
    """Returns a corner's angle from the edge lengths."""
    var he_a = mesh.halfedge(c)
    var he_opp = mesh.next(he_a)
    var he_b = mesh.next(he_opp)
    var l_opp = lengths[mesh.edge(he_opp)]
    var l_a = lengths[mesh.edge(he_a)]
    var l_b = lengths[mesh.edge(he_b)]
    var q = (l_a * l_a + l_b * l_b - l_opp * l_opp) / (2.0 * l_a * l_b)
    return acos(clamp(q, -1.0, 1.0))


def generate_full_single_geodesic_geometry(
    mesh: ManifoldSurfaceMesh,
    lengths: EdgeData[Float64],
    curve: NormalCoordinatesCurve,
) raises GeometryError -> List[GeodesicCrossing]:
    """Lays a curve out straight across the strip of triangles it crosses:
    from the vertex before its first crossing to the vertex after its
    last.

    Args:
        mesh: The mesh.
        lengths: The edge lengths.
        curve: A curve between two vertices (its crossings
            nonnegative).

    Returns:
        The start vertex, each crossing (an edge point, with its place
        along the straight segment), and the end vertex.

    Raises:
        GeometryError: If consecutive crossings are not in a common face.
    """
    var n = len(curve.crossings)
    var prev_he = curve.crossings[0].halfedge
    # the first face: prev_he from (0, 0) along x, its opposite vertex above
    var len0 = lengths[mesh.edge(prev_he)]
    var src = Vector2(0.0, 0.0)
    var dst = Vector2(len0, 0.0)
    var len2 = lengths[mesh.edge(mesh.next(mesh.next(prev_he)))]
    var angle0 = _corner_angle(mesh, lengths, mesh.corner(prev_he))
    var base = Vector2(len2 * cos(angle0), len2 * sin(angle0))
    var edge_src = List[Vector2]()
    var edge_dst = List[Vector2]()
    edge_src.append(src)
    edge_dst.append(dst)
    var start = base

    # the direction of each halfedge in the strip
    var angles = List[Float64]()
    var he_angle = 0.0
    for i in range(1, n):
        var he = curve.crossings[i].halfedge
        var tn = mesh.next(mesh.twin(prev_he))
        var a = _corner_angle(mesh, lengths, mesh.corner(tn))
        var theta = he_angle - a
        if tn == he:
            he_angle = theta
        elif mesh.next(tn) == he:
            var next_angle = _corner_angle(
                mesh, lengths, mesh.corner(mesh.next(tn))
            )
            he_angle = theta + PI - next_angle
        else:
            raise GeometryError(
                .state,
                (
                    "generate_full_single_geodesic_geometry: the path is"
                    " not connected"
                ),
            )
        angles.append(theta)
        prev_he = he

    prev_he = curve.crossings[0].halfedge
    for i in range(1, n):
        var he = curve.crossings[i].halfedge
        var tn = mesh.next(mesh.twin(prev_he))
        var l = lengths[mesh.edge(tn)]
        var theta = angles[i - 1]
        var new_pos = src + Vector2(l * cos(theta), l * sin(theta))
        if tn == he:
            base = dst
            dst = new_pos
        elif mesh.next(tn) == he:
            base = src
            src = new_pos
        else:
            raise GeometryError(
                .state,
                (
                    "generate_full_single_geodesic_geometry: the path is"
                    " not connected"
                ),
            )
        edge_src.append(src)
        edge_dst.append(dst)
        prev_he = he
    _ = base

    # the last face: the vertex after the last crossing
    var almost_last = curve.crossings[n - 1].halfedge
    var last_tn = mesh.next(mesh.twin(almost_last))
    var a_last = _corner_angle(mesh, lengths, mesh.corner(last_tn))
    var l_last = lengths[mesh.edge(last_tn)]
    var disp = dst - src
    var theta_last = atan2(disp.y, disp.x) - a_last
    var end = src + Vector2(l_last * cos(theta_last), l_last * sin(theta_last))

    var v_start = SurfacePoint(
        mesh.vertex(mesh.next(mesh.next(curve.crossings[0].halfedge)))
    )
    var v_end = SurfacePoint(
        mesh.vertex(mesh.next(mesh.next(mesh.twin(almost_last))))
    )
    var out = List[GeodesicCrossing]()
    out.append(GeodesicCrossing(v_start, 0.0))
    for i in range(n):
        var he = curve.crossings[i].halfedge
        var r = segment_segment_intersection(
            edge_src[i], edge_dst[i], start, end
        )
        var ta = clamp(r.t_a, 0.0, 1.0)
        var tb = clamp(r.t_b, 0.0, 1.0)
        out.append(
            GeodesicCrossing(SurfacePoint.along_halfedge(mesh, he, ta), tb)
        )
    out.append(GeodesicCrossing(v_end, 1.0))
    return out^


def _crossing_coord(
    bc: List[List[Float64]], i_src: Int, i_dst: Int, i_c: Int
) -> Float64:
    """Returns where the `i_c`-th crossing from corner `i_src` toward
    corner `i_dst` is along the face's halfedge between them."""
    if i_src == 0 and i_dst == 1:
        return bc[0][i_c]
    if i_src == 1 and i_dst == 2:
        return bc[1][i_c]
    if i_src == 2 and i_dst == 0:
        return bc[2][i_c]
    if i_src == 1 and i_dst == 0:
        return bc[0][len(bc[0]) - i_c - 1]
    if i_src == 2 and i_dst == 1:
        return bc[1][len(bc[1]) - i_c - 1]
    return bc[2][len(bc[2]) - i_c - 1]


def _outside(a: Vector2, b: Vector2, pt: Vector2) -> Bool:
    """Returns whether a point is left of the line from `a` to `b` (or the
    line is nearly a point)."""
    var line_dir = b - a
    if line_dir.norm2() < 1e-6:
        return True
    return (pt - a).cross(line_dir) <= 0


def _corner_section(
    bc: List[List[Float64]],
    positions: List[Vector2],
    cs: List[Int],
    i_corner: Int,
    pt: Vector2,
) -> Int:
    """Returns how many of the arcs cutting off a corner separate it from
    a point."""
    var crossings = 0
    var p_v = (i_corner + 2) % 3
    var n_v = (i_corner + 1) % 3
    while crossings < cs[i_corner]:
        var t_prev = _crossing_coord(bc, i_corner, p_v, crossings)
        var t_next = _crossing_coord(bc, i_corner, n_v, crossings)
        var src = (1 - t_prev) * positions[p_v] + t_prev * positions[i_corner]
        var dst = (1 - t_next) * positions[i_corner] + t_next * positions[n_v]
        if not _outside(src, dst, pt):
            break
        crossings += 1
    return crossings


def _fan_crossings(
    bc: List[List[Float64]],
    positions: List[Vector2],
    cs: List[Int],
    ns: List[Int],
    v_fan: Int,
    v_next: Int,
    v_prev: Int,
    pt: Vector2,
) -> List[Int]:
    """Returns the crossing counts in a fan triangle (curves leave
    `v_fan`), for the edges to `v_fan`, `v_next`, `v_prev`."""
    var fan_cr = 0
    var next_cr = _corner_section(bc, positions, cs, v_next, pt)
    var prev_cr = _corner_section(bc, positions, cs, v_prev, pt)
    var n_emanating = strict_degree(ns[v_fan], ns[v_next], ns[v_prev])
    if prev_cr < cs[v_prev]:
        var slack = cs[v_prev] - prev_cr
        next_cr += slack + n_emanating
        fan_cr += slack
    elif next_cr < cs[v_next]:
        var slack = cs[v_next] - next_cr
        fan_cr += slack
        prev_cr += slack + n_emanating
    else:
        var idx = 0
        while idx < n_emanating:
            var t_cross = bc[(v_fan + 1) % 3][cs[v_next] + idx]
            var p_cross = (1 - t_cross) * positions[
                v_next
            ] + t_cross * positions[v_prev]
            if _outside(positions[v_fan], p_cross, pt):
                idx += 1
            else:
                break
        next_cr += idx
        prev_cr += n_emanating - idx
    return [fan_cr, next_cr, prev_cr]


def compute_vertex_insertion_crossing_counts(
    bary: Vector3, boundary_crossings: List[List[Float64]]
) -> List[Int]:
    """Returns how many curves the new edges from a vertex inserted in a
    triangle to its corners cross.

    Args:
        bary: The new vertex's barycentric coordinates in the face.
        boundary_crossings: Where the curves cross each of the face's
            three halfedges (from its first), along it.

    Returns:
        The counts for the edges to corners `i`, `j`, `k` (the tails of
        the face's first, second, and third halfedges).
    """
    ref bc = boundary_crossings
    var vi = Vector2(0.0, 0.0)
    var vj = Vector2(1.0, 0.0)
    var vk = Vector2(0.0, 1.0)
    var positions: List[Vector2] = [vi, vj, vk]
    var nij = len(bc[0])
    var njk = len(bc[1])
    var nki = len(bc[2])
    var ns: List[Int] = [njk, nki, nij]
    var ci = corner_coord(njk, nki, nij)
    var cj = corner_coord(nki, nij, njk)
    var ck = corner_coord(nij, njk, nki)
    var cs: List[Int] = [ci, cj, ck]
    var pt = bary.x * vi + bary.y * vj + bary.z * vk

    if ci >= 0 and cj >= 0 and ck >= 0:
        # triforce
        var i_cr = _corner_section(bc, positions, cs, 0, pt)
        var j_cr = _corner_section(bc, positions, cs, 1, pt)
        var k_cr = _corner_section(bc, positions, cs, 2, pt)
        var i_slack = ci - i_cr
        var j_slack = cj - j_cr
        var k_slack = ck - k_cr
        # only one corner can have slack; on bad meshes rounding can give
        # several: take the biggest
        if i_slack >= j_slack and i_slack >= k_slack:
            j_cr = i_slack + cj
            k_cr = i_slack + ck
        elif j_slack >= k_slack and j_slack >= i_slack:
            k_cr = j_slack + ck
            i_cr = j_slack + ci
        elif k_slack >= i_slack and k_slack >= j_slack:
            i_cr = k_slack + ci
            j_cr = k_slack + cj
        return [i_cr, j_cr, k_cr]
    # fan: curves leave one corner
    if ci < 0:
        var r = _fan_crossings(bc, positions, cs, ns, 0, 1, 2, pt)
        return [r[0], r[1], r[2]]
    elif cj < 0:
        var r = _fan_crossings(bc, positions, cs, ns, 1, 2, 0, pt)
        return [r[2], r[0], r[1]]
    var r = _fan_crossings(bc, positions, cs, ns, 2, 0, 1, pt)
    return [r[1], r[2], r[0]]
