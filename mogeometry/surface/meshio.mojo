# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/meshio.h
# and src/surface/meshio.cpp (commit 019669d, MIT License, Copyright (c)
# 2017-2019 Nicholas Sharp and the geometry-central contributors); see
# NOTICE.
# ===----------------------------------------------------------------------=== #
"""Reads and writes mesh files.

Reading gives a `VertexPositionGeometry` (a `ManifoldSurfaceMesh` with
its vertex positions), and texture coordinates, from an OBJ, PLY, STL, or
OFF file; writing takes the geometry to an OBJ file. The general readers
(`read_surface_mesh`) give a `SurfaceMeshWithPositions`, a general
`SurfaceMesh` that may have non-manifold edges and vertices and
inconsistent orientations, for files the manifold readers reject; and the
manifold readers' `repair=True` reads such a file through it.

As geometry-central does, reading drops the vertices no face uses, and
for STL files merges vertices with identical positions (STL lists each
triangle's corners separately). The mesh's vertices are then the file's
used vertices, in the file's order, and its faces are the file's, unless
an `order` other than `ElementOrder.INPUT` is given: then the vertices
and faces are renumbered for memory locality (not in geometry-central;
the `element_order` module has the orders and what they save).

With `repair=True`, a manifold reader drops the faces that list a vertex
twice and every repeat of a face (on the same vertices, either way round:
a face listed twice cannot be repaired after it is built), builds a
`SurfaceMesh`, and repairs it (`SurfaceMeshWithPositions.repair()`:
non-manifold edges and vertices split, faces oriented, and cut apart
along the edges where no orientation agrees), so a file with such
defects loads.

*Differences from geometry-central:* the readers return the geometry,
which owns the mesh, not the mesh and the geometry; the writers take the
geometry. The general readers return a `SurfaceMeshWithPositions`, and
`repair` is not in geometry-central. A face list names an edge only by its
two vertices, so a mesh with two edges between the same vertices (which a
repair can leave, where it joins two sheets at a non-manifold edge) reads
back as the same surface only with `repair=True` (which pairs the faces
there by angle again), or written with `RepeatedEdges.SPLIT`, without;
geometry-central writes the faces as they are, the default here too. Not
ported: the legacy `load_mesh`
and `WavefrontOBJ`, and the Polyscope helpers.

Examples:

```mojo
var geom = read_manifold_surface_mesh("spot.ply")
for v in geom.mesh().vertices():
    var p = geom.vertex_positions()[v]
write_surface_mesh(geom, "spot.obj")
```
"""


from std.collections import Dict

from mogeometry.errors import GeometryError
from mogeometry.surface.element_order import ElementOrder
from mogeometry.surface.halfedge_element_types import (
    CornerData,
    EdgeData,
    VertexData,
)
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.surface.simple_polygon_mesh import (
    MeshFileType,
    SimplePolygonMesh,
)
from mogeometry.surface.surface_mesh_factories import (
    ParameterizedMesh,
    SurfaceMeshWithPositions,
    make_manifold_surface_mesh_and_geometry,
    make_parameterized_manifold_surface_mesh_and_geometry,
    make_parameterized_surface_mesh_and_geometry,
)
from mogeometry.surface.vertex_position_geometry import (
    VertexPositionGeometry,
)
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


struct RepeatedEdges(Equatable, ImplicitlyCopyable, Writable):
    """Names what a writer does with two or more edges between the same two
    vertices.

    A face list names an edge by its two vertices, so it cannot say which
    faces such edges glue: a manifold reader rejects the file. A
    `ManifoldSurfaceMesh` built from a twin list
    (`SurfaceMesh.to_manifold_mesh()`, the readers' `repair=True`) can have
    such edges: a repair joins two cavities touching along an edge into one
    surface that passes the edge twice. Such a mesh, written as it is,
    reads back with `repair=True` glued the same way, since the repair pairs
    the faces at an edge by their positions and orientations
    (`SurfaceMesh.separate_nonmanifold_edges(positions)`); another program
    may read it otherwise.
    """

    # ===------------------------------------------------------------------=== #
    # Comptime members
    # ===------------------------------------------------------------------=== #

    comptime KEEP = RepeatedEdges(0)
    """Writes the faces as they are (as geometry-central does)."""
    comptime SPLIT = RepeatedEdges(1)
    """Splits every edge but the first (by index) between two vertices at
    its midpoint, so the file reads back, without repair (and in any
    program), as the same surface: a triangle with one split side becomes two
    triangles (the second written after every face), any other face takes the
    new vertex as a corner. New vertices are written after the mesh's; texture
    coordinates at a new corner are the mean of its side's two ends'."""

    # ===------------------------------------------------------------------=== #
    # Fields
    # ===------------------------------------------------------------------=== #

    var _code: UInt8
    """The choice's code, 0 or 1."""

    # ===------------------------------------------------------------------=== #
    # Life cycle methods
    # ===------------------------------------------------------------------=== #

    def __init__(out self, code: UInt8):
        """Makes a choice from its code; use the named members instead.

        Args:
            code: 0 or 1.
        """
        self._code = code

    # ===------------------------------------------------------------------=== #
    # Operator dunders
    # ===------------------------------------------------------------------=== #

    def __eq__(self, other: Self) -> Bool:
        """Compares two choices.

        Args:
            other: The other choice.

        Returns:
            True if they are equal.
        """
        return self._code == other._code

    # ===------------------------------------------------------------------=== #
    # Trait implementations
    # ===------------------------------------------------------------------=== #

    def write_to(self, mut writer: Some[Writer]):
        """Writes the choice's name: `keep` or `split`.

        Args:
            writer: The destination.
        """
        if self == Self.SPLIT:
            writer.write("split")
        else:
            writer.write("keep")


def read_manifold_surface_mesh(
    filename: String,
    type: MeshFileType = MeshFileType.DETECT,
    order: ElementOrder = ElementOrder.INPUT,
    repair: Bool = False,
) raises GeometryError -> VertexPositionGeometry:
    """Reads the manifold mesh in a file, with its vertex positions.

    Args:
        filename: The file.
        type: Its format; by default, the one its extension names.
        order: The order to number the elements in; by default, the
            file's (see `SimplePolygonMesh.reorder`).
        repair: Whether to repair non-manifold edges and vertices,
            inconsistent orientations, repeated faces, and faces that
            list a vertex twice (see the module doc string).

    Returns:
        The mesh with its positions.

    Raises:
        GeometryError: If the type cannot be detected, the file cannot be read
            or parsed, or its faces do not make a manifold, oriented mesh (with
            `repair`, if a face has fewer than three vertices).
    """
    var soup = SimplePolygonMesh()
    var t = soup.read_mesh_from_file(filename, type)
    _process_loaded_mesh(soup, t, order, repair)
    if repair:
        return _repaired(soup).to_manifold_geometry()
    return make_manifold_surface_mesh_and_geometry(
        soup.polygons, soup.vertex_coordinates
    )


def read_manifold_surface_mesh(
    var data: List[Byte],
    type: MeshFileType,
    order: ElementOrder = ElementOrder.INPUT,
    repair: Bool = False,
) raises GeometryError -> VertexPositionGeometry:
    """Reads the manifold mesh in a file's contents, with its vertex
    positions.

    Args:
        data: The contents.
        type: Their format (not `DETECT`).
        order: The order to number the elements in; by default, the
            file's (see `SimplePolygonMesh.reorder`).
        repair: Whether to repair non-manifold edges and vertices,
            inconsistent orientations, repeated faces, and faces that
            list a vertex twice (see the module doc string).

    Returns:
        The mesh with its positions.

    Raises:
        GeometryError: If `type` is `DETECT`, the data cannot be parsed, or its
            faces do not make a manifold, oriented mesh (with `repair`, if a
            face has fewer than three vertices).
    """
    var soup = SimplePolygonMesh.from_bytes(data^, type)
    _process_loaded_mesh(soup, type, order, repair)
    if repair:
        return _repaired(soup).to_manifold_geometry()
    return make_manifold_surface_mesh_and_geometry(
        soup.polygons, soup.vertex_coordinates
    )


def read_parameterized_manifold_surface_mesh(
    filename: String,
    type: MeshFileType = MeshFileType.DETECT,
    order: ElementOrder = ElementOrder.INPUT,
    repair: Bool = False,
) raises GeometryError -> ParameterizedMesh:
    """Reads the manifold mesh in a file, with its vertex positions and the
    texture coordinates at its corners (zero if the file has none).

    Args:
        filename: The file.
        type: Its format; by default, the one its extension names.
        order: The order to number the elements in; by default, the
            file's (see `SimplePolygonMesh.reorder`).
        repair: Whether to repair non-manifold edges and vertices,
            inconsistent orientations, repeated faces, and faces that
            list a vertex twice (see the module doc string).

    Returns:
        The mesh with its positions, and its texture coordinates.

    Raises:
        GeometryError: If the type cannot be detected, the file cannot be read
            or parsed, or its faces do not make a manifold, oriented mesh (with
            `repair`, if a face has fewer than three vertices).
    """
    var soup = SimplePolygonMesh()
    var t = soup.read_mesh_from_file(filename, type)
    _process_loaded_mesh(soup, t, order, repair)
    if repair:
        return _repaired(soup).to_parameterized_manifold_mesh()
    return make_parameterized_manifold_surface_mesh_and_geometry(
        soup.polygons, soup.vertex_coordinates, soup.param_coordinates
    )


def read_surface_mesh(
    filename: String,
    type: MeshFileType = MeshFileType.DETECT,
    order: ElementOrder = ElementOrder.INPUT,
) raises GeometryError -> SurfaceMeshWithPositions:
    """Reads the mesh in a file as a general `SurfaceMesh` (any gluing, any
    orientation), with its vertex positions and the texture coordinates at
    its corners (zero if the file has none).

    Args:
        filename: The file.
        type: Its format; by default, the one its extension names.
        order: The order to number the elements in; by default, the
            file's (see `SimplePolygonMesh.reorder`).

    Returns:
        The mesh with its positions and texture coordinates.

    Raises:
        GeometryError: If the type cannot be detected, the file cannot be read
            or parsed, or a face has fewer than three vertices.
    """
    var soup = SimplePolygonMesh()
    var t = soup.read_mesh_from_file(filename, type)
    _process_loaded_mesh(soup, t, order)
    return make_parameterized_surface_mesh_and_geometry(
        soup.polygons, soup.vertex_coordinates, soup.param_coordinates
    )


def read_surface_mesh(
    var data: List[Byte],
    type: MeshFileType,
    order: ElementOrder = ElementOrder.INPUT,
) raises GeometryError -> SurfaceMeshWithPositions:
    """Reads the mesh in a file's contents as a general `SurfaceMesh`, with
    its vertex positions and the texture coordinates at its corners.

    Args:
        data: The contents.
        type: Their format (not `DETECT`).
        order: The order to number the elements in; by default, the
            file's (see `SimplePolygonMesh.reorder`).

    Returns:
        The mesh with its positions and texture coordinates.

    Raises:
        GeometryError: If `type` is `DETECT`, the data cannot be parsed, or a
            face has fewer than three vertices.
    """
    var soup = SimplePolygonMesh.from_bytes(data^, type)
    _process_loaded_mesh(soup, type, order)
    return make_parameterized_surface_mesh_and_geometry(
        soup.polygons, soup.vertex_coordinates, soup.param_coordinates
    )


def write_surface_mesh(
    geometry: VertexPositionGeometry,
    filename: String,
    type: MeshFileType = MeshFileType.DETECT,
    repeated_edges: RepeatedEdges = RepeatedEdges.KEEP,
) raises GeometryError:
    """Writes a mesh and its vertex positions to a file (OBJ only, as in
    geometry-central).

    Numbers are written so that they read back exactly. A mesh with two
    edges between the same vertices reads back as the same surface with
    `repair=True`, or without if written with `RepeatedEdges.SPLIT` (see
    `RepeatedEdges`).

    Args:
        geometry: The mesh with its positions.
        filename: The file.
        type: Its format; by default, the one its extension names.
        repeated_edges: What to do with edges between the same vertices.

    Raises:
        GeometryError: If the type is not OBJ, or the file cannot be written.
    """
    var soup = _written_soup(geometry, List[List[Vector2]](), repeated_edges)
    soup.write_mesh(filename, type)


def write_surface_mesh(
    geometry: VertexPositionGeometry,
    tex_coords: CornerData[Vector2],
    filename: String,
    type: MeshFileType = MeshFileType.DETECT,
    repeated_edges: RepeatedEdges = RepeatedEdges.KEEP,
) raises GeometryError:
    """Writes a mesh, its vertex positions, and the texture coordinates at
    its corners to a file (OBJ only, as in geometry-central).

    A mesh with two edges between the same vertices reads back as the same
    surface with `repair=True`, or without if written with
    `RepeatedEdges.SPLIT` (see `RepeatedEdges`).

    Args:
        geometry: The mesh with its positions.
        tex_coords: The texture coordinates at each corner.
        filename: The file.
        type: Its format; by default, the one its extension names.
        repeated_edges: What to do with edges between the same vertices.

    Raises:
        GeometryError: If the type is not OBJ, or the file cannot be written.
    """
    ref mesh = geometry.mesh()
    var uv = List[List[Vector2]](capacity=mesh.n_faces())
    for f in mesh.faces():
        var face = List[Vector2]()
        for c in mesh.adjacent_corners(f):
            face.append(tex_coords[c])
        uv.append(face^)
    var soup = _written_soup(geometry, uv^, repeated_edges)
    soup.write_mesh(filename, type)


def pack_to_param(
    mesh: ManifoldSurfaceMesh, vals: VertexData[Float64]
) -> CornerData[Vector2]:
    """Returns texture coordinates `(vals[v], 0)` at each corner, `v` its
    vertex.

    This is a way to write a scalar function as an OBJ's texture
    coordinates.

    Args:
        mesh: The mesh.
        vals: A value at each vertex.

    Returns:
        The coordinates at each corner.
    """
    var out = CornerData[Vector2](mesh, Vector2.zero())
    for c in mesh.corners():
        out[c] = Vector2(vals[mesh.vertex(c)], 0.0)
    return out^


def pack_to_param(
    mesh: ManifoldSurfaceMesh,
    vals_x: VertexData[Float64],
    vals_y: VertexData[Float64],
) -> CornerData[Vector2]:
    """Returns texture coordinates `(vals_x[v], vals_y[v])` at each corner,
    `v` its vertex.

    Args:
        mesh: The mesh.
        vals_x: The first coordinate at each vertex.
        vals_y: The second coordinate at each vertex.

    Returns:
        The coordinates at each corner.
    """
    var out = CornerData[Vector2](mesh, Vector2.zero())
    for c in mesh.corners():
        var v = mesh.vertex(c)
        out[c] = Vector2(vals_x[v], vals_y[v])
    return out^


def _written_soup(
    geometry: VertexPositionGeometry,
    var uv: List[List[Vector2]],
    repeated_edges: RepeatedEdges,
) -> SimplePolygonMesh:
    """Returns the faces, positions, and texture coordinates (`uv`, a list
    per face, or none) to write, repeated edges split if asked."""
    ref mesh = geometry.mesh()
    var polygons = mesh.get_face_vertex_list()
    var positions = _position_list(mesh, geometry.vertex_positions())
    if repeated_edges == RepeatedEdges.SPLIT:
        _split_repeated_edges(mesh, polygons, positions, uv)
    if len(uv) == 0:
        return SimplePolygonMesh(polygons^, positions^)
    return SimplePolygonMesh(polygons^, positions^, uv^)


def _split_repeated_edges(
    mesh: ManifoldSurfaceMesh,
    mut polygons: List[List[Int]],
    mut positions: List[Vector3],
    mut uv: List[List[Vector2]],
):
    """Splits every edge but the first between two vertices at its midpoint
    in the face lists (`RepeatedEdges.SPLIT`); `polygons` and `uv` are the
    mesh's faces in order, `uv` empty for none."""
    var vertex_index = mesh.get_vertex_indices()
    var n_v = len(positions)
    # the vertex inserted on each split edge, or -1
    var mid = EdgeData[Int](mesh, -1)
    var seen = Dict[Int, Bool]()
    for e in mesh.edges():
        var h = mesh.halfedge(e)
        var a = vertex_index[mesh.vertex(h)]
        var b = vertex_index[mesh.tip_vertex(h)]
        var key = min(a, b) * n_v + max(a, b)
        if key in seen:
            mid[e] = len(positions)
            positions.append((positions[a] + positions[b]) * 0.5)
        else:
            seen[key] = True
    if len(positions) == n_v:
        return

    var has_uv = len(uv) > 0
    var extra = List[List[Int]]()
    var extra_uv = List[List[Vector2]]()
    var fi = 0
    for f in mesh.faces():
        var deg = len(polygons[fi])
        var poly = List[Int](capacity=deg + 1)
        var corners = List[Vector2](capacity=deg + 1)
        var n_split = 0
        var at = 0  # where the new vertex of a triangle went, less one
        var k = 0
        for h in mesh.adjacent_halfedges(f):
            poly.append(polygons[fi][k])
            if has_uv:
                corners.append(uv[fi][k])
            var m = mid[mesh.edge(h)]
            if m >= 0:
                at = len(poly) - 1
                poly.append(m)
                if has_uv:
                    corners.append((uv[fi][k] + uv[fi][(k + 1) % deg]) * 0.5)
                n_split += 1
            k += 1
        if n_split == 0:
            fi += 1
            continue
        if deg == 3 and n_split == 1:
            # [a, m, b, c], m on side a -- b: triangles a m c and m b c
            var a = at
            var m = (at + 1) % 4
            var b = (at + 2) % 4
            var c = (at + 3) % 4
            polygons[fi] = [poly[a], poly[m], poly[c]]
            extra.append([poly[m], poly[b], poly[c]])
            if has_uv:
                uv[fi] = [corners[a], corners[m], corners[c]]
                extra_uv.append([corners[m], corners[b], corners[c]])
        else:
            polygons[fi] = poly^
            if has_uv:
                uv[fi] = corners^
        fi += 1
    for i in range(len(extra)):
        polygons.append(extra[i].copy())
        if has_uv:
            uv.append(extra_uv[i].copy())


def _process_loaded_mesh(
    mut soup: SimplePolygonMesh,
    type: MeshFileType,
    order: ElementOrder,
    repair: Bool = False,
) raises GeometryError:
    """Drops the unused vertices, for STL merges identical ones, for
    `repair` drops the faces listing a vertex twice and the repeated faces
    (and the vertices left unused), and renumbers the elements in
    `order`."""
    _ = soup.strip_unused_vertices()
    if type == MeshFileType.STL:
        soup.merge_identical_vertices()
    if repair:
        soup.strip_faces_with_duplicate_vertices()
        soup.strip_repeated_faces()
        _ = soup.strip_unused_vertices()
    _ = soup.reorder(order)


def _repaired(
    mut soup: SimplePolygonMesh,
) raises GeometryError -> SurfaceMeshWithPositions:
    """Returns the faces built as a `SurfaceMesh`, repaired."""
    var out = make_parameterized_surface_mesh_and_geometry(
        soup.polygons, soup.vertex_coordinates, soup.param_coordinates
    )
    out.repair()
    return out^


def _position_list(
    mesh: ManifoldSurfaceMesh, positions: VertexData[Vector3]
) -> List[Vector3]:
    """Returns the vertex positions as a list, in vertex order."""
    var out = List[Vector3](capacity=mesh.n_vertices())
    for v in mesh.vertices():
        out.append(positions[v])
    return out^
