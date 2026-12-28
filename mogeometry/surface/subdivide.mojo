# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/subdivide.h
# and src/surface/subdivide.cpp (commit 019669d, MIT License, Copyright (c)
# 2017-2019 Nicholas Sharp and the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Subdivides a mesh: linear and Catmull-Clark subdivision into quads, Loop
subdivision of a triangle mesh.

Each function refines a `VertexPositionGeometry`'s mesh in place, by
the same mutations as geometry-central's, so the elements are numbered
as in geometry-central:

- `linear_subdivide` splits each face of degree `n` into `n` quads,
  around a new vertex at its centroid, through new vertices at the edge
  midpoints. The original vertices stay where they are.
- `catmull_clark_subdivide` refines the same way and moves the vertices
  by Catmull and Clark's rules: the face points are the centroids, an
  edge point is the mean of the edge's two ends and two face points, and
  an original vertex `S` of degree `n` moves to `(Q + 2R + (n - 3)S) /
  n`, where `Q` is the mean of its faces' points and `R` of its edges'
  midpoints. On a regular quad grid this is the bicubic B-spline's
  refinement.
- `loop_subdivide` splits each triangle into four (it splits every edge,
  then flips the new edges joining an old and a new vertex) and moves the
  vertices by Loop's rules, with Warren's weights: an edge point is
  `3/8` of each end plus `1/8` of each opposite vertex, and a vertex of
  degree `n` keeps `1 - n u` of itself and takes `u` of each neighbor,
  `u = 3/16` if `n = 3`, else `3 / (8n)`. It mutates through a
  `MutationManager`, so that a policy sees each split and flip.

On the boundary both smoothing schemes follow the boundary polygon alone,
by the cubic B-spline's rules: a boundary edge's point is its midpoint,
and a boundary vertex keeps `3/4` of itself and takes `1/8` of each of
its two boundary neighbors (a corner, a vertex with one face, too). The
boundary therefore becomes a cubic B-spline curve, and two meshes that
share a boundary loop still share it after subdivision.

Each function compresses the mesh at the end, so containers on it must
be synced (`data.sync(geom.mesh())`; new elements get the default), and
handles from before are invalid.

*Differences from geometry-central:*

- Its Catmull-Clark rules are not Catmull and Clark's: its edge point is
  the mean of the two face points, `(f1 + f2) / 2`, not `(f1 + f2 + v1 +
  v2) / 4`, and its vertex rule takes `R` as the mean of those edge
  points instead of the edge midpoints. On a regular quad grid its result
  is not the bicubic B-spline's (an edge point of a test grid at height
  1.625 instead of 1.3125). On a mesh with boundary it reads the face
  point of a boundary loop, past the end of its face data (a debug build
  aborts on Eigen's assertion). The port uses Catmull and Clark's rules,
  and the boundary rules above.
- Its Loop subdivision applies the interior vertex rule to boundary
  vertices too, so that they take from their interior neighbors and a
  straight boundary does not stay straight; the port uses the boundary
  rule.
- Its Loop subdivision flips the new edges on the mesh directly, so a
  `MutationManager`'s policy does not see the flips and its flip
  constraints do not apply; the port flips through the manager. The
  manager flips three times (see `mutation_manager`'s doc string), so the
  port's faces are labeled otherwise than geometry-central's, though the
  vertices, their positions, and the triangles are the same.
- The port raises where geometry-central goes wrong: Loop subdivision of
  a mesh that is not all triangles (geometry-central's safety assertion,
  compiled out in some builds), an edge the manager may not split or flip
  (geometry-central dereferences the null halfedge, or leaves the edge
  unflipped), and two faces that cannot be merged (geometry-central
  prints "merge was impossible?" and goes on).

Examples:

```mojo
var geom = read_manifold_surface_mesh("spot.obj")
loop_subdivide(geom)  # four times the triangles
catmull_clark_subdivide(geom)  # quads
```
"""

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.halfedge_element_types import (
    Edge,
    EdgeData,
    Face,
    FaceData,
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
from mogeometry.utilities.vector3 import Vector3


# ===----------------------------------------------------------------------=== #
# Linear and Catmull-Clark subdivision
# ===----------------------------------------------------------------------=== #


def linear_subdivide(mut geom: VertexPositionGeometry) raises GeometryError:
    """Splits each face of degree `n` into `n` quads, through its centroid
    and its edges' midpoints.

    The original vertices stay where they are; the mesh is compressed
    afterward.

    Args:
        geom: The geometry; its mesh is subdivided in place.

    Raises:
        GeometryError: If the mesh would outgrow its index type.
    """
    geom.require[Quantity.VERTEX_POSITIONS]()
    var points = _linear_points(geom.mesh(), geom.vertex_positions())
    geom.unrequire[Quantity.VERTEX_POSITIONS]()
    _quad_subdivide(geom, points^)


def catmull_clark_subdivide(
    mut geom: VertexPositionGeometry,
) raises GeometryError:
    """Splits each face of degree `n` into `n` quads and smooths, by
    Catmull and Clark's rules.

    See the module's doc string for the rules, on the boundary too. The
    mesh is compressed afterward.

    Args:
        geom: The geometry; its mesh is subdivided in place.

    Raises:
        GeometryError: If the mesh would outgrow its index type.
    """
    geom.require[Quantity.VERTEX_POSITIONS]()
    var points = _catmull_clark_points(geom.mesh(), geom.vertex_positions())
    geom.unrequire[Quantity.VERTEX_POSITIONS]()
    _quad_subdivide(geom, points^)


struct _QuadPoints(Movable):
    """Where the vertices of a quad subdivision go."""

    var vertex_points: List[Vector3]
    """Where each original vertex goes, by index."""
    var edge_points: EdgeData[Vector3]
    """Where each edge's new vertex goes."""
    var face_points: FaceData[Vector3]
    """Where each face's new vertex goes."""

    def __init__(out self, mesh: ManifoldSurfaceMesh, pos: VertexData[Vector3]):
        self.vertex_points = List[Vector3](
            length=mesh.vertex_index_size(), fill=Vector3.zero()
        )
        self.edge_points = EdgeData[Vector3](mesh, Vector3.zero())
        self.face_points = FaceData[Vector3](mesh, Vector3.zero())
        for f in mesh.faces():
            var d = Float64(mesh.degree(f))
            var s = Vector3.zero()
            for v in mesh.adjacent_vertices(f):
                s += pos[v] / d
            self.face_points[f] = s


def _linear_points(
    mesh: ManifoldSurfaceMesh, pos: VertexData[Vector3]
) -> _QuadPoints:
    """Returns linear subdivision's points: the vertices kept, the edge
    midpoints, the face centroids."""
    var out = _QuadPoints(mesh, pos)
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        out.edge_points[e] = (
            pos[mesh.tail_vertex(h)] + pos[mesh.tip_vertex(h)]
        ) / 2.0
    for v in mesh.vertices():
        out.vertex_points[v.index()] = pos[v]
    return out^


def _catmull_clark_points(
    mesh: ManifoldSurfaceMesh, pos: VertexData[Vector3]
) -> _QuadPoints:
    """Returns Catmull-Clark subdivision's points."""
    var out = _QuadPoints(mesh, pos)
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        var a = pos[mesh.tail_vertex(h)]
        var b = pos[mesh.tip_vertex(h)]
        if mesh.is_boundary(e):
            out.edge_points[e] = (a + b) / 2.0
        else:
            var f1 = out.face_points[mesh.face(h)]
            var f2 = out.face_points[mesh.face(mesh.twin(h))]
            out.edge_points[e] = (a + b + f1 + f2) / 4.0
    for v in mesh.vertices():
        if mesh.is_boundary(v):
            out.vertex_points[v.index()] = _boundary_rule(mesh, pos, v)
            continue
        var s = pos[v]
        var d = Float64(mesh.degree(v))
        var r = Vector3.zero()
        for h in mesh.outgoing_halfedges(v):
            r += ((s + pos[mesh.tip_vertex(h)]) / 2.0) / d
        var q = Vector3.zero()
        for f in mesh.adjacent_faces(v):
            q += out.face_points[f] / d
        out.vertex_points[v.index()] = (q + 2.0 * r + (d - 3.0) * s) / d
    return out^


def _boundary_rule(
    mesh: ManifoldSurfaceMesh, pos: VertexData[Vector3], v: Vertex
) -> Vector3:
    """Returns where a boundary vertex goes: `3/4` of it plus `1/8` of each
    of its two boundary neighbors."""
    var s = Vector3.zero()
    for h in mesh.outgoing_halfedges(v):
        if not mesh.is_interior(h) or not mesh.is_interior(mesh.twin(h)):
            s += pos[mesh.tip_vertex(h)]
    return 0.75 * pos[v] + 0.125 * s


def _put(mut points: List[Vector3], i: Int, p: Vector3):
    """Sets `points[i]`, growing the list as needed."""
    if i >= len(points):
        points.resize(i + 1, Vector3.zero())
    points[i] = p


def _quad_subdivide(
    mut geom: VertexPositionGeometry, var points: _QuadPoints
) raises GeometryError:
    """Splits every edge and then every face into quads, as
    geometry-central does, and places the vertices.

    Args:
        geom: The geometry.
        points: Where the vertices go.

    Raises:
        GeometryError: If the mesh would outgrow its index type, or two faces
            cannot be merged.
    """
    ref mesh = geom.mesh_mut()
    var n_original = mesh.vertex_index_size()
    var edges = List[Edge](capacity=mesh.n_edges())
    for e in mesh.edges():
        edges.append(e)
    var faces = List[Face](capacity=mesh.n_faces())
    for f in mesh.faces():
        faces.append(f)

    for e in edges:
        var h = mesh.insert_vertex_along_edge(e)
        _put(
            points.vertex_points, mesh.vertex(h).index(), points.edge_points[e]
        )

    var incoming = List[Halfedge]()
    for f in faces:
        var p = points.face_points[f]
        var center = mesh.insert_vertex(f)
        _put(points.vertex_points, center.index(), p)
        incoming.clear()
        for h in mesh.incoming_halfedges(center):
            incoming.append(h)
        for h in incoming:
            if mesh.vertex(h).index() < n_original:
                if mesh.remove_edge(mesh.edge(h)) == Face():
                    raise GeometryError(
                        .unsupported,
                        (
                            t"subdivide: cannot merge the faces beside edge"
                            t" {mesh.edge(h).index()}"
                        ),
                    )

    var positions = VertexData[Vector3](mesh, Vector3.zero())
    for v in mesh.vertices():
        positions[v] = points.vertex_points[v.index()]
    geom.vertex_positions_mut() = positions^
    geom.mesh_mut().compress()
    geom.refresh()


# ===----------------------------------------------------------------------=== #
# Loop subdivision
# ===----------------------------------------------------------------------=== #


def loop_subdivide(mut geom: VertexPositionGeometry) raises GeometryError:
    """Splits each triangle into four and smooths, by Loop's rules.

    See the module's doc string for the rules, on the boundary too. The
    mesh is compressed afterward.

    Args:
        geom: The geometry of a triangle mesh; subdivided in place.

    Raises:
        GeometryError: If a face is not a triangle, or the mesh would outgrow
            its index type.
    """
    var mm = MutationManager()
    loop_subdivide(geom, mm)


def loop_subdivide[
    PolicyType: MutationPolicy
](
    mut geom: VertexPositionGeometry, mut mm: MutationManager[PolicyType]
) raises GeometryError:
    """Splits each triangle into four and smooths, by Loop's rules,
    splitting and flipping through a mutation manager.

    The manager's policy sees each split (the new vertex placed at its
    edge point) and each flip, but not the original vertices' moves. Its
    constraint containers are synced to the compressed mesh afterward.

    Parameters:
        PolicyType: The manager's policy.

    Args:
        geom: The geometry of a triangle mesh; subdivided in place.
        mm: The mutation manager.

    Raises:
        GeometryError: If a face is not a triangle, the manager may not split an
            edge or flip a new one, the policy raises, or the mesh would
            outgrow its index type.
    """
    if not geom.mesh().is_triangular():
        raise GeometryError(
            .unsupported, "loop_subdivide: the mesh is not all triangles"
        )
    geom.require[Quantity.VERTEX_POSITIONS]()
    var points = _LoopPoints(geom.mesh(), geom.vertex_positions())
    geom.unrequire[Quantity.VERTEX_POSITIONS]()

    var n_original = geom.mesh().vertex_index_size()
    var to_flip = List[Edge]()
    for e in points.edges:
        var h = geom.mesh().halfedge(e)
        var old_a = geom.mesh().tip_vertex(h)
        var old_b = geom.mesh().tail_vertex(h)
        var front = mm.split_edge(geom, e, points.edge_points[e])
        if front == Halfedge():
            raise GeometryError(
                .unsupported,
                t"loop_subdivide: the manager may not split edge {e.index()}",
            )
        ref split = geom.mesh()
        var center = split.vertex(front)
        for e2 in split.adjacent_edges(center):
            var other = split.other_vertex(e2, center)
            if other.index() < n_original and other != old_a and other != old_b:
                to_flip.append(e2)

    for e in to_flip:
        if not mm.flip_edge(geom, e):
            raise GeometryError(
                .unsupported, t"loop_subdivide: cannot flip edge {e.index()}"
            )

    ref positions = geom.vertex_positions_mut()
    for i in range(len(points.vertices)):
        positions[points.vertices[i]] = points.vertex_points[i]
    geom.mesh_mut().compress()
    mm.sync(geom.mesh())
    geom.refresh()


struct _LoopPoints(Movable):
    """Where the vertices of a Loop subdivision go."""

    var vertices: List[Vertex]
    """The original vertices."""
    var vertex_points: List[Vector3]
    """Where each of `vertices` goes."""
    var edges: List[Edge]
    """The original edges."""
    var edge_points: EdgeData[Vector3]
    """Where each edge's new vertex goes."""

    def __init__(out self, mesh: ManifoldSurfaceMesh, pos: VertexData[Vector3]):
        self.vertices = List[Vertex](capacity=mesh.n_vertices())
        self.vertex_points = List[Vector3](capacity=mesh.n_vertices())
        for v in mesh.vertices():
            self.vertices.append(v)
            if mesh.is_boundary(v):
                self.vertex_points.append(_boundary_rule(mesh, pos, v))
                continue
            var n = Float64(mesh.degree(v))
            var u = 3.0 / 16.0 if n == 3.0 else 3.0 / (8.0 * n)
            var p = (1.0 - n * u) * pos[v]
            for w in mesh.adjacent_vertices(v):
                p += u * pos[w]
            self.vertex_points.append(p)

        self.edges = List[Edge](capacity=mesh.n_edges())
        self.edge_points = EdgeData[Vector3](mesh, Vector3.zero())
        for e in mesh.edges():
            self.edges.append(e)
            var h = mesh.halfedge(e)
            var a = pos[mesh.tail_vertex(h)]
            var b = pos[mesh.tip_vertex(h)]
            if mesh.is_boundary(e):
                self.edge_points[e] = (a + b) / 2.0
            else:
                var c = pos[mesh.vertex(mesh.next(mesh.next(h)))]
                var d = pos[mesh.vertex(mesh.next(mesh.next(mesh.twin(h))))]
                self.edge_points[e] = 3.0 / 8.0 * (a + b) + 1.0 / 8.0 * (c + d)
