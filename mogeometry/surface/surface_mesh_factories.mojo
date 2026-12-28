# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# surface_mesh_factories.h and src/surface/surface_mesh_factories.cpp
# (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and
# the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Builds a mesh with its geometry from face lists and position lists.

The result is a `VertexPositionGeometry` (a `ManifoldSurfaceMesh` with
its vertex positions), with texture coordinates in a `ParameterizedMesh`
where they are given; or, for faces that need not make a manifold, oriented
mesh, a `SurfaceMeshWithPositions` (a general `SurfaceMesh` with its
positions and texture coordinates), which can repair itself into a
`VertexPositionGeometry`.

*Differences from geometry-central:*

- geometry-central returns the mesh and the geometry; here the geometry
  owns the mesh (`geom.mesh()`), and the texture coordinates come with
  it in a `ParameterizedMesh`.
- Too few positions, or texture coordinates that do not match the faces
  (another number of lists than of faces, or of coordinates than a
  face's corners), raise; geometry-central reads past the end, or
  silently leaves the texture coordinates zero.
- The general `SurfaceMesh` versions return a `SurfaceMeshWithPositions`
  (geometries take only a `ManifoldSurfaceMesh`), whose `repair()` and
  `to_manifold_geometry()` are not in geometry-central.
- Not ported: the construction from a twin list, and the Eigen matrix
  versions.

Examples:

```mojo
var polygons: List[List[Int]] = [[0, 1, 2]]
var positions: List[Vector3] = [
    Vector3(0.0, 0.0, 0.0), Vector3(1.0, 0.0, 0.0), Vector3(0.0, 1.0, 0.0)
]
var geom = make_manifold_surface_mesh_and_geometry(polygons, positions)
print(geom.mesh().n_faces())  # 1
```
"""

from mogeometry.errors import GeometryError
from mogeometry.surface.halfedge_element_types import CornerData, VertexData
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.surface_mesh import SurfaceMesh
from mogeometry.surface.vertex_position_geometry import (
    VertexPositionGeometry,
)
from mogeometry.utilities.element import ElementKind, ElementMesh
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


struct ParameterizedMesh(Copyable, Movable):
    """Holds a mesh with its vertex positions (a `VertexPositionGeometry`),
    and texture coordinates at its corners (so they can be discontinuous
    across edges, at seams)."""

    var geometry: VertexPositionGeometry
    """The mesh and its positions."""
    var param: CornerData[Vector2]
    """The texture coordinates at each corner (zero if the input had
    none)."""

    def __init__(
        out self,
        var geometry: VertexPositionGeometry,
        var param: CornerData[Vector2],
    ):
        """Combines a geometry with texture coordinates.

        Args:
            geometry: The mesh and its positions.
            param: The texture coordinates at each corner of the mesh.
        """
        self.geometry = geometry^
        self.param = param^


struct SurfaceMeshWithPositions(Copyable, Movable):
    """Holds a general `SurfaceMesh` with its vertex positions and the
    texture coordinates at its corners, as the general readers return it.

    `repair()` makes the mesh manifold and oriented where it can, carrying
    the positions and coordinates along, and `to_manifold_geometry()` or
    `to_parameterized_manifold_mesh()` converts it for the geometries and
    algorithms.

    Examples:

    ```mojo
    var soup = read_surface_mesh("scan.ply")
    soup.repair()
    var geom = soup.to_manifold_geometry()
    ```
    """

    var mesh: SurfaceMesh
    """The mesh."""
    var positions: VertexData[Vector3]
    """The position of each vertex."""
    var param: CornerData[Vector2]
    """The texture coordinates at each corner (zero if the input had
    none)."""

    def __init__(
        out self,
        var mesh: SurfaceMesh,
        var positions: VertexData[Vector3],
        var param: CornerData[Vector2],
    ):
        """Combines a mesh with its positions and texture coordinates.

        Args:
            mesh: The mesh.
            positions: The position of each vertex.
            param: The texture coordinates at each corner.
        """
        self.mesh = mesh^
        self.positions = positions^
        self.param = param^

    def repair(mut self) raises GeometryError:
        """Makes the mesh manifold and oriented: orients each sheet of faces
        (`orient_faces_by_majority()`), splits the edges with more than two
        faces, pairing them in their order around the edge
        (`separate_nonmanifold_edges(positions)`), cuts the edges where the
        faces still disagree (`separate_unoriented_edges()`), and splits the
        vertices joining several fans (`separate_nonmanifold_vertices()`).

        The result's connectivity does not depend on the order of the faces
        (but for faces at exactly the same angle around an edge, and which
        orientation a sheet with as many faces each way keeps), only its
        numbering; and a repaired mesh written as a face list reads back,
        repaired, glued the same way. Two closed surfaces touching along an
        edge come apart there (see `separate_nonmanifold_edges(positions)`).
        A new vertex gets its original's position, and texture coordinates
        stay with their corners (rotated with a face that is inverted). A
        non-orientable surface (a Mobius band) is cut open where its
        orientation fails, and so is a face listed twice along its copy
        (strip repeated faces first: see `SurfaceMesh`).

        Raises:
            GeometryError: If the mesh would outgrow `MESH_INDEX`.
        """
        # == Orient, then move each inverted face's texture coordinates
        # with its vertices: halfedge h now leaves the vertex its
        # predecessor in the face (its old successor) left
        var n_h = self.mesh.n_halfedges()
        var orient_before = List[Bool](capacity=n_h)
        for h in self.mesh.halfedges():
            orient_before.append(self.mesh.orientation(h))
        self.mesh.orient_faces_by_majority()
        var param = self.param.copy()
        for f in self.mesh.faces():
            var h0 = self.mesh.halfedge(f)
            if self.mesh.orientation(h0) == orient_before[h0.index()]:
                continue
            for h in self.mesh.adjacent_halfedges(f):
                var p = self.mesh.prev_orbit_face(h)
                param[self.mesh.corner(h)] = self.param[self.mesh.corner(p)]
        self.param = param^

        self.mesh.separate_nonmanifold_edges(self.positions)
        _ = self.mesh.separate_unoriented_edges()
        var parents = self.mesh.separate_nonmanifold_vertices()
        self.positions.sync(self.mesh)
        for v in self.mesh.vertices():
            var p = parents[v]
            if p != v:
                self.positions[v] = self.positions[p]

    def to_manifold_geometry(
        self,
    ) raises GeometryError -> VertexPositionGeometry:
        """Returns the mesh as a `ManifoldSurfaceMesh` with its positions
        (vertex and face indices kept: `SurfaceMesh.to_manifold_mesh()`).

        Returns:
            The geometry.

        Raises:
            GeometryError: If the mesh is not manifold and oriented (`repair()`
                first), or `ManifoldSurfaceMesh` rejects it.
        """
        var mesh = self.mesh.to_manifold_mesh()
        var values = List[Vector3](capacity=self.mesh.n_vertices())
        for v in self.mesh.vertices():
            values.append(self.positions[v])
        var positions = _positions(mesh, values)
        return VertexPositionGeometry(mesh^, positions^)

    def to_parameterized_manifold_mesh(
        self,
    ) raises GeometryError -> ParameterizedMesh:
        """Returns the mesh as a `ManifoldSurfaceMesh` with its positions and
        texture coordinates.

        Returns:
            The geometry and the texture coordinates.

        Raises:
            GeometryError: If the mesh is not manifold and oriented (`repair()`
                first).
        """
        var geometry = self.to_manifold_geometry()
        ref m = geometry.mesh()
        var param = CornerData[Vector2](m, Vector2.zero())
        for f in self.mesh.faces():
            var h = self.mesh.halfedge(f)
            var g = m.halfedge(m.face(f.index()))
            for _ in range(self.mesh.degree(f)):
                param[m.corner(g)] = self.param[self.mesh.corner(h)]
                h = self.mesh.next(h)
                g = m.next(g)
        return ParameterizedMesh(geometry^, param^)


def make_surface_mesh_and_geometry(
    polygons: List[List[Int]], vertex_positions: List[Vector3]
) raises GeometryError -> SurfaceMeshWithPositions:
    """Builds a general mesh from its faces, with its vertex positions.

    Args:
        polygons: The faces, each a list of vertex indices (any gluing,
            any orientation).
        vertex_positions: The position of each vertex, by index (extra
            ones are ignored).

    Returns:
        The mesh with its positions (and zero texture coordinates).

    Raises:
        GeometryError: If the faces do not make a `SurfaceMesh` (a face of fewer
            than three vertices, an unused vertex), or there are fewer
            positions than vertices.
    """
    var empty = List[List[Vector2]]()
    return make_parameterized_surface_mesh_and_geometry(
        polygons, vertex_positions, empty
    )


def make_parameterized_surface_mesh_and_geometry(
    polygons: List[List[Int]],
    vertex_positions: List[Vector3],
    param_coordinates: List[List[Vector2]],
) raises GeometryError -> SurfaceMeshWithPositions:
    """Builds a general mesh from its faces, with its vertex positions and
    the texture coordinates of its corners.

    Args:
        polygons: The faces, each a list of vertex indices (any gluing,
            any orientation).
        vertex_positions: The position of each vertex, by index (extra
            ones are ignored).
        param_coordinates: Empty (the coordinates are then zero), or the
            texture coordinates of each face's corners, in the face's
            vertex order.

    Returns:
        The mesh with its positions and texture coordinates.

    Raises:
        GeometryError: If the faces do not make a `SurfaceMesh`, there are fewer
            positions than vertices, or the texture coordinates do not
            match the faces.
    """
    var mesh = SurfaceMesh(polygons)
    var positions = _positions(mesh, vertex_positions)
    var param = CornerData[Vector2](mesh, Vector2.zero())
    _check_param(param_coordinates, polygons)
    if len(param_coordinates) > 0:
        for i in range(mesh.n_faces()):
            var h = mesh.halfedge(mesh.face(i))
            for c in param_coordinates[i]:
                param[mesh.corner(h)] = c
                h = mesh.next(h)
    return SurfaceMeshWithPositions(mesh^, positions^, param^)


def make_manifold_surface_mesh_and_geometry(
    polygons: List[List[Int]], vertex_positions: List[Vector3]
) raises GeometryError -> VertexPositionGeometry:
    """Builds a manifold mesh from its faces, with its vertex positions.

    Args:
        polygons: The faces, each a list of vertex indices.
        vertex_positions: The position of each vertex, by index (extra
            ones are ignored).

    Returns:
        The geometry (which owns the mesh).

    Raises:
        GeometryError: If the faces do not make a manifold, oriented mesh (see
            `ManifoldSurfaceMesh`), or there are fewer positions than
            vertices.
    """
    var mesh = ManifoldSurfaceMesh(polygons)
    var positions = _positions(mesh, vertex_positions)
    return VertexPositionGeometry(mesh^, positions^)


def make_parameterized_manifold_surface_mesh_and_geometry(
    polygons: List[List[Int]],
    vertex_positions: List[Vector3],
    param_coordinates: List[List[Vector2]],
) raises GeometryError -> ParameterizedMesh:
    """Builds a manifold mesh from its faces, with its vertex positions and
    the texture coordinates of its corners.

    Args:
        polygons: The faces, each a list of vertex indices.
        vertex_positions: The position of each vertex, by index (extra
            ones are ignored).
        param_coordinates: Empty (the coordinates are then zero), or the
            texture coordinates of each face's corners, in the face's
            vertex order.

    Returns:
        The geometry (which owns the mesh) and the texture coordinates.

    Raises:
        GeometryError: If the faces do not make a manifold, oriented mesh (see
            `ManifoldSurfaceMesh`), there are fewer positions than
            vertices, or the texture coordinates do not match the faces.
    """
    var mesh = ManifoldSurfaceMesh(polygons)
    var positions = _positions(mesh, vertex_positions)
    var param = CornerData[Vector2](mesh, Vector2.zero())
    _check_param(param_coordinates, polygons)
    if len(param_coordinates) > 0:
        for i in range(mesh.n_faces()):
            var h = mesh.halfedge(mesh.face(i))
            for c in param_coordinates[i]:
                param[mesh.corner(h)] = c
                h = mesh.next(h)
    return ParameterizedMesh(VertexPositionGeometry(mesh^, positions^), param^)


def _check_param(
    param_coordinates: List[List[Vector2]], polygons: List[List[Int]]
) raises GeometryError:
    """Checks that texture coordinates are empty or one per face corner.

    Raises:
        GeometryError: If there is another number of lists than of faces, or of
            coordinates than a face's corners.
    """
    if len(param_coordinates) == 0:
        return
    if len(param_coordinates) != len(polygons):
        raise GeometryError(
            .shape,
            (
                t"{len(param_coordinates)} lists of texture coordinates for"
                t" {len(polygons)} faces"
            ),
        )
    for i in range(len(polygons)):
        if len(param_coordinates[i]) != len(polygons[i]):
            raise GeometryError(
                .shape,
                (
                    t"face {i} has {len(polygons[i])} corners and"
                    t" {len(param_coordinates[i])} texture coordinates"
                ),
            )


def _positions(
    mesh: Some[ElementMesh], vertex_positions: List[Vector3]
) raises GeometryError -> VertexData[Vector3]:
    """Returns the first `n_vertices()` positions as vertex data.

    Raises:
        GeometryError: If there are fewer positions than vertices.
    """
    var n = mesh.element_capacity(ElementKind.VERTEX)
    if len(vertex_positions) < n:
        raise GeometryError(
            .shape, t"{len(vertex_positions)} positions for {n} vertices"
        )
    var values = List[Vector3](capacity=n)
    for i in range(n):
        values.append(vertex_positions[i])
    return VertexData[Vector3](mesh, values^, Vector3.zero())
