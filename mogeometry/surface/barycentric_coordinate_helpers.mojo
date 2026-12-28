# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# barycentric_coordinate_helpers.h and barycentric_coordinate_helpers.ipp
# (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and
# the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Provides arithmetic on barycentric coordinates in a triangle.

The coordinates are points (summing to 1) and displacements (summing to
0). The functions give their lengths from the triangle's edge lengths,
convert them to and from coordinates in the plane of the triangle, and
reorder them between a face's canonical vertex order (from its halfedge)
and the order from another of its halfedges.

*Differences from geometry-central:* the vertex coordinates are three
arguments instead of a `std::array`; `cartesian_vector_to_barycentric()`
solves its 3 x 3 system by Cramer's rule instead of Eigen's pivoted QR
(the same up to rounding); `halfedge_index_in_triangle()` and the
permutations take the mesh.
"""

from std.math import sqrt

from mogeometry.errors import GeometryError
from mogeometry.surface.halfedge_element_types import Halfedge
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh
from mogeometry.utilities.utilities import fmax
from mogeometry.utilities.vector2 import Vector2
from mogeometry.utilities.vector3 import Vector3


def displacement_length2(
    displacement: Vector3, triangle_lengths: Vector3
) -> Float64:
    """Returns the squared length of a barycentric displacement.

    Args:
        displacement: The displacement (summing to 0).
        triangle_lengths: The edge lengths, `l_i` the edge opposite
            vertex `i` (between vertices `i + 1` and `i + 2`).

    Returns:
        `-sum l_i^2 d_{i+1} d_{i+2}`.
    """
    var d = 0.0
    for i in range(3):
        d += (
            -triangle_lengths[i]
            * triangle_lengths[i]
            * displacement[(i + 1) % 3]
            * displacement[(i + 2) % 3]
        )
    return d


def displacement_length(
    displacement: Vector3, triangle_lengths: Vector3
) -> Float64:
    """Returns the length of a barycentric displacement.

    The length is 0 if rounding makes its square negative.

    Args:
        displacement: The displacement (summing to 0).
        triangle_lengths: The edge lengths, as `displacement_length2()`.

    Returns:
        The length.
    """
    return sqrt(fmax(displacement_length2(displacement, triangle_lengths), 0.0))


def barycentric_displacement_to_cartesian(
    c0: Vector2, c1: Vector2, c2: Vector2, bary: Vector3
) -> Vector2:
    """Returns a barycentric displacement (or point) as a vector in the plane.

    Args:
        c0: The first vertex's coordinates.
        c1: The second vertex's.
        c2: The third vertex's.
        bary: The barycentric coordinates.

    Returns:
        `c0 b0 + c1 b1 + c2 b2`.
    """
    return c0 * bary.x + c1 * bary.y + c2 * bary.z


def cartesian_vector_to_barycentric(
    c0: Vector2, c1: Vector2, c2: Vector2, v: Vector2
) -> Vector3:
    """Returns a vector in the plane as a barycentric displacement.

    The displacement is the solution of `c0 b0 + c1 b1 + c2 b2 = v`,
    `b0 + b1 + b2 = 0`, shifted to sum to 0 exactly.

    Args:
        c0: The first vertex's coordinates.
        c1: The second vertex's.
        c2: The third vertex's.
        v: The vector.

    Returns:
        The displacement.
    """
    # the system's matrix has rows (c.x), (c.y), (1, 1, 1)
    var det = c0.x * (c1.y - c2.y) - c1.x * (c0.y - c2.y) + c2.x * (c0.y - c1.y)
    var b0 = (v.x * (c1.y - c2.y) - c1.x * v.y + c2.x * v.y) / det
    var b1 = (c0.x * v.y - v.x * (c0.y - c2.y) - c2.x * v.y) / det
    var b2 = (c0.x * (-v.y) + c1.x * v.y + v.x * (c0.y - c1.y)) / det
    return normalize_barycentric_displacement(Vector3(b0, b1, b2))


def normalize_barycentric(bary: Vector3) -> Vector3:
    """Returns barycentric coordinates scaled to sum to 1.

    Args:
        bary: The coordinates (any sum).

    Returns:
        `bary / sum`, or the centroid if the sum is 0.
    """
    var s = bary.sum()
    if s == 0.0:
        return Vector3.constant(1.0 / 3.0)
    return bary / s


def normalize_barycentric_displacement(bary: Vector3) -> Vector3:
    """Returns a displacement shifted to sum to 0.

    Args:
        bary: The displacement.

    Returns:
        `bary` minus a third of its sum in each coordinate.
    """
    return bary - Vector3.constant(bary.sum() / 3.0)


def project_inside_triangle(bary: Vector3) -> Vector3:
    """Returns the nearest point inside the triangle, as geometry-central
    takes it.

    Negative coordinates are set to 0, then the coordinates are scaled to
    sum to 1.

    Args:
        bary: The coordinates (any sum).

    Returns:
        Coordinates in `[0, 1]` summing to 1.
    """
    var b = bary
    for i in range(3):
        b[i] = fmax(b[i], 0.0)
    return normalize_barycentric(b)


def is_inside_triangle(bary: Vector3) -> Bool:
    """Returns whether a point is inside the triangle or on its boundary.

    Args:
        bary: The coordinates.

    Returns:
        True if every coordinate is nonnegative.
    """
    return bary.x >= 0 and bary.y >= 0 and bary.z >= 0


def halfedge_index_in_triangle(
    mesh: ManifoldSurfaceMesh, he: Halfedge
) raises GeometryError -> Int:
    """Returns the position of a halfedge in its face, from the face's
    halfedge.

    Args:
        mesh: The mesh.
        he: An interior halfedge of a triangle.

    Returns:
        0, 1, or 2.

    Raises:
        GeometryError: If the face is not a triangle (`he` is not within two
            steps of the face's halfedge).
    """
    var h = mesh.halfedge(mesh.face(he))
    for i in range(3):
        if he == h:
            return i
        h = mesh.next(h)
    raise GeometryError(
        .unsupported,
        "halfedge_index_in_triangle: called on a face that is not a triangle",
    )


def permute_barycentric_to_canonical(
    mesh: ManifoldSurfaceMesh, bary: Vector3, ref_he: Halfedge
) raises GeometryError -> Vector3:
    """Reorders coordinates ordered from `ref_he`'s tail to start from the
    face's halfedge's tail.

    Args:
        mesh: The mesh.
        bary: The coordinates, the first at `ref_he`'s tail.
        ref_he: A halfedge of the triangle.

    Returns:
        The coordinates in the face's order.

    Raises:
        GeometryError: If the face is not a triangle.
    """
    var k = halfedge_index_in_triangle(mesh, ref_he)
    var out = Vector3.zero()
    for i in range(3):
        out[(i + k) % 3] = bary[i]
    return out


def permute_barycentric_from_canonical(
    mesh: ManifoldSurfaceMesh, bary: Vector3, ref_he: Halfedge
) raises GeometryError -> Vector3:
    """Reorders coordinates in the face's order to start from `ref_he`'s
    tail.

    This is the inverse of `permute_barycentric_to_canonical()`.

    Args:
        mesh: The mesh.
        bary: The coordinates in the face's order.
        ref_he: A halfedge of the triangle.

    Returns:
        The coordinates, the first at `ref_he`'s tail.

    Raises:
        GeometryError: If the face is not a triangle.
    """
    var k = halfedge_index_in_triangle(mesh, ref_he)
    var out = Vector3.zero()
    for i in range(3):
        out[i] = bary[(i + k) % 3]
    return out
