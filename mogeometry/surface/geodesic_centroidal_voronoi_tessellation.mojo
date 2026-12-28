# ===----------------------------------------------------------------------=== #
# mogeometry: geometry processing on surface meshes and point clouds in Mojo.
# Ported from geometry-central's include/geometrycentral/surface/
# geodesic_centroidal_voronoi_tessellation.h and src/surface/
# geodesic_centroidal_voronoi_tessellation.cpp (commit 019669d, MIT
# License, Copyright (c) 2017-2019 Nicholas Sharp and the geometry-central
# contributors); see NOTICE.
# ===----------------------------------------------------------------------=== #
"""Spreads sites evenly over a surface: a geodesic centroidal Voronoi
tessellation, by soft cells and Karcher means.

Each iteration moves every site toward the center of its cell, Lloyd's
algorithm on a surface. The cells are soft (Sharp, Soliman, and Crane,
"The Vector Heat Method", 2019, section 7.4): heat diffused from one site,
divided by the heat diffused from all of them, is that site's share of
each vertex. A site steps toward its cell's geodesic center of mass (its
Karcher mean): along the mean of the vector heat log map from the site,
weighted by the share times the vertex's dual area, traced as a geodesic.

`compute_geodesic_centroidal_voronoi_tessellation()` runs on an intrinsic
Delaunay triangulation of the input by default (`use_delaunay`), mapping
the sites to it and back. `VoronoiResult` holds the sites and, if asked
for, each cell's share at every vertex (`site_distributions`).

*Differences from geometry-central:*

- A site steps by the weighted mean of its log map. geometry-central
  divides by the total weight twice, so its steps scale with the inverse
  of the cells' areas: the result depends on the mesh's size. From the
  same six sites on bob, it ends in different places at scales 0.1, 1,
  and 10 (the port in the same places, scaled).
- Without `initial_sites`, the sites start at vertices spread by farthest
  point sampling along edges (geometry-central picks random faces, with
  its global random generator).

Examples:

```mojo
var options = VoronoiOptions()
options.n_sites = 20
var result = compute_geodesic_centroidal_voronoi_tessellation(geom, options)
for site in result.site_locations:
    print(site)
```
"""

from std.math import inf

from mogeometry.errors import GeometryError
from mogeometry.surface.base_geometry_interface import Quantity
from mogeometry.surface.halfedge_element_types import Vertex, VertexData
from mogeometry.surface.intrinsic_geometry_interface import IntrinsicGeometry
from mogeometry.surface.mesh_graph_algorithms import (
    vertex_dijkstra_distance_within_radius,
)
from mogeometry.surface.signpost_intrinsic_triangulation import (
    SignpostIntrinsicTriangulation,
)
from mogeometry.surface.surface_point import SurfacePoint, _check_point
from mogeometry.surface.trace_geodesic import trace_geodesic
from mogeometry.surface.vector_heat_method import VectorHeatMethodSolver
from mogeometry.utilities.vector2 import Vector2


struct VoronoiOptions(Copyable, Movable):
    """Options for `compute_geodesic_centroidal_voronoi_tessellation()`."""

    var n_sites: Int
    """The number of sites to place, without `initial_sites` (10)."""
    var initial_sites: List[SurfacePoint]
    """Where the sites start, on the input; empty to spread `n_sites` by
    farthest point sampling."""
    var iterations: Int
    """The number of iterations (50)."""
    var step_size: Float64
    """How far toward its cell's center a site steps, as a fraction (1)."""
    var use_delaunay: Bool
    """Whether to work on an intrinsic Delaunay triangulation of the input
    (True)."""
    var compute_distributions: Bool
    """Whether to return each cell's share at every vertex (False)."""
    var t_coef: Float64
    """The diffusion time of the vector heat method, as a multiple of the
    mean edge length squared (1)."""
    var n_sub_iterations: Int
    """The steps toward each cell's Karcher mean per iteration (1)."""

    def __init__(out self):
        """Makes geometry-central's default options."""
        self.n_sites = 10
        self.initial_sites = List[SurfacePoint]()
        self.iterations = 50
        self.step_size = 1.0
        self.use_delaunay = True
        self.compute_distributions = False
        self.t_coef = 1.0
        self.n_sub_iterations = 1


struct VoronoiResult(Movable):
    """The result of `compute_geodesic_centroidal_voronoi_tessellation()`."""

    var site_locations: List[SurfacePoint]
    """The sites, at the centers of their cells, on the input."""
    var site_distributions: List[VertexData[Float64]]
    """Each cell's share of every vertex of the input, if asked for (they
    sum to 1 at each vertex)."""
    var has_distributions: Bool
    """Whether `site_distributions` is filled in."""

    def __init__(out self):
        """Makes an empty result."""
        self.site_locations = List[SurfacePoint]()
        self.site_distributions = List[VertexData[Float64]]()
        self.has_distributions = False


def compute_geodesic_centroidal_voronoi_tessellation(
    mut geom: Some[IntrinsicGeometry],
    options: VoronoiOptions = VoronoiOptions(),
) raises GeometryError -> VoronoiResult:
    """Moves sites to the centers of their geodesic Voronoi cells, by
    Lloyd's algorithm with soft cells (see the module doc string).

    Args:
        geom: The input geometry (a compressed triangle mesh).
        options: The options (defaults to `VoronoiOptions()`).

    Returns:
        The sites (and, if asked for, the cells' shares).

    Raises:
        GeometryError: If there are no sites, a solve or trace fails, or an
            initial site is at an element the mesh does not have (out of range
            or deleted).
    """
    for ref p in options.initial_sites:
        _check_point(
            geom.mesh(), p, "compute_geodesic_centroidal_voronoi_tessellation"
        )
    if not options.use_delaunay:
        return _voronoi(geom, options)
    var tri = SignpostIntrinsicTriangulation(geom)
    _ = tri.flip_to_delaunay()
    var inner = options.copy()
    for i in range(len(inner.initial_sites)):
        inner.initial_sites[i] = tri.equivalent_point_on_intrinsic(
            inner.initial_sites[i]
        )
    var result = _voronoi(tri, inner)
    for i in range(len(result.site_locations)):
        result.site_locations[i] = tri.equivalent_point_on_input(
            result.site_locations[i]
        )
    # the triangulation has the input's vertices, in the same order
    if result.has_distributions:
        var on_input = List[VertexData[Float64]]()
        for d in result.site_distributions:
            var x = VertexData[Float64](geom.mesh(), 0.0)
            for v in geom.mesh().vertices():
                x[v] = d[tri.mesh().vertex(v.index())]
            on_input.append(x^)
        result.site_distributions = on_input^
    return result^


def _rhs(
    geom: Some[IntrinsicGeometry], points: List[SurfacePoint]
) -> VertexData[Float64]:
    """Returns the points as heat at the vertices: each point's barycentric
    coordinates at its face's corners."""
    ref mesh = geom.mesh()
    var rhs = VertexData[Float64](mesh, 0.0)
    for p in points:
        var fp = p.in_some_face(mesh)
        var he = mesh.halfedge(fp.face)
        rhs[mesh.vertex(he)] += fp.face_coords.x
        rhs[mesh.vertex(mesh.next(he))] += fp.face_coords.y
        rhs[mesh.vertex(mesh.next(mesh.next(he)))] += fp.face_coords.z
    return rhs^


def _farthest_points(
    mut geom: Some[IntrinsicGeometry], n: Int
) raises GeometryError -> List[SurfacePoint]:
    """Returns `n` vertices spread by farthest point sampling along edges,
    starting at the vertex farthest from vertex 0."""
    ref mesh = geom.mesh()
    var nearest = VertexData[Float64](mesh, inf[.float64]())
    var sites = List[SurfacePoint]()
    var next = Vertex(0)
    var first = vertex_dijkstra_distance_within_radius(
        geom, Vertex(0), inf[.float64]()
    )
    var far = -1.0
    for item in first.items():
        if item.value > far:
            far = item.value
            next = item.key
    for _ in range(n):
        sites.append(SurfacePoint(next))
        var d = vertex_dijkstra_distance_within_radius(
            geom, next, inf[.float64]()
        )
        for item in d.items():
            nearest[item.key] = min(nearest[item.key], item.value)
        far = -1.0
        for v in geom.mesh().vertices():
            if nearest[v] > far:
                far = nearest[v]
                next = v
    return sites^


def _share(
    mut solver: VectorHeatMethodSolver,
    mut geom: Some[IntrinsicGeometry],
    site: SurfacePoint,
    norm: VertexData[Float64],
) raises GeometryError -> VertexData[Float64]:
    """Returns a site's share of each vertex: its diffused heat over
    everyone's."""
    var share = solver.scalar_diffuse(geom, _rhs(geom, [site]))
    for v in geom.mesh().vertices():
        share[v] /= norm[v]
    return share^


def _voronoi(
    mut geom: Some[IntrinsicGeometry], options: VoronoiOptions
) raises GeometryError -> VoronoiResult:
    """Runs the iterations on `geom` itself."""
    var solver = VectorHeatMethodSolver(geom, options.t_coef)
    var sites = options.initial_sites.copy()
    if len(sites) == 0:
        sites = _farthest_points(geom, options.n_sites)
    if len(sites) == 0:
        raise GeometryError(
            .value, "compute_geodesic_centroidal_voronoi_tessellation: no sites"
        )
    geom.require[Quantity.VERTEX_DUAL_AREAS]()
    for _ in range(options.iterations):
        var norm = solver.scalar_diffuse(geom, _rhs(geom, sites))
        var moved = List[SurfacePoint]()
        for i in range(len(sites)):
            var site = sites[i]
            var share = _share(solver, geom, site, norm)
            for _ in range(options.n_sub_iterations):
                var log_map = solver.compute_log_map(geom, site)
                var sum = Vector2.zero()
                var weight_sum = 0.0
                for v in geom.mesh().vertices():
                    var w = share[v] * geom.vertex_dual_areas()[v]
                    sum += w * log_map[v]
                    weight_sum += w
                # the weighted mean (geometry-central divides by the total
                # weight a second time)
                var update = sum / weight_sum
                site = trace_geodesic(
                    geom, site, options.step_size * update
                ).end_point
            moved.append(site)
        sites = moved^
    geom.unrequire[Quantity.VERTEX_DUAL_AREAS]()
    var result = VoronoiResult()
    if options.compute_distributions:
        var norm = solver.scalar_diffuse(geom, _rhs(geom, sites))
        for site in sites:
            result.site_distributions.append(_share(solver, geom, site, norm))
        result.has_distributions = True
    result.site_locations = sites^
    return result^
