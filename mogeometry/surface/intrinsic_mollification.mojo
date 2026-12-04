# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# intrinsic_mollification.h and src/surface/intrinsic_mollification.cpp
# (commit 019669d, MIT License, Copyright (c) 2017-2019 Nicholas Sharp and
# the geometry-central contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Lengthens the edges of a triangle mesh so that no face is degenerate,
by intrinsic mollification.

Sharp and Crane's intrinsic mollification ("A Laplacian for Nonmanifold
Triangle Meshes", SGP 2020) adds the same small length `eps` to every
edge, the smallest that makes each triangle inequality hold with a
margin `delta`, so that no face is degenerate. Angles, areas, and cotan
weights computed from the new lengths are then finite.

Examples:

```mojo
var lengths = EdgeData[Float64](copy=geom.edge_lengths())
mollify_intrinsic(mesh, lengths)  # delta = 1e-6 * mean length
var robust = EdgeLengthGeometry(ManifoldSurfaceMesh(copy=mesh), lengths^)
```
"""

from std.math import max

from mogeometry.surface.halfedge_element_types import EdgeData
from mogeometry.surface.manifold_surface_mesh import ManifoldSurfaceMesh


def mollify_intrinsic(
    mesh: ManifoldSurfaceMesh,
    mut edge_lengths: EdgeData[Float64],
    relative_factor: Float64 = 1e-6,
):
    """Mollifies the lengths with a margin `relative_factor` times the
    mean edge length.

    Args:
        mesh: The triangle mesh.
        edge_lengths: The length of each edge; lengthened in place.
        relative_factor: The margin, relative to the mean edge length
            (defaults to 1e-6).
    """
    var edge_sum = 0.0
    for e in mesh.edges():
        edge_sum += edge_lengths[e]
    var mean_edge = edge_sum / Float64(mesh.n_edges())
    mollify_intrinsic_absolute(mesh, edge_lengths, mean_edge * relative_factor)


def mollify_intrinsic_absolute(
    mesh: ManifoldSurfaceMesh,
    mut edge_lengths: EdgeData[Float64],
    absolute_factor: Float64,
):
    """Mollifies the lengths with an absolute margin.

    Adds to every edge the smallest `eps >= 0` with
    `l_a + l_b >= l_c + absolute_factor` in every face, before the
    addition of `eps` to each.

    Args:
        mesh: The triangle mesh.
        edge_lengths: The length of each edge; lengthened in place.
        absolute_factor: The margin `delta`.
    """
    var eps = 0.0
    for he in mesh.interior_halfedges():
        var n = mesh.next(he)
        var l_a = edge_lengths[mesh.edge(he)]
        var l_b = edge_lengths[mesh.edge(n)]
        var l_c = edge_lengths[mesh.edge(mesh.next(n))]
        eps = max(eps, l_c - l_a - l_b + absolute_factor)
    for e in mesh.edges():
        edge_lengths[e] += eps
