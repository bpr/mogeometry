# Smoke test for the packaged mogeometry (run by conda.recipe/recipe.yaml):
# imports the installed mogeometry.mojoc (and molina.mojoc, from the molina
# package), builds a flat triangulated grid, and checks the heat method's
# geodesic distance from its center against the Euclidean one.

from std.math import sqrt
from std.testing import assert_equal, assert_true

from mogeometry import (
    HeatMethodDistanceSolver,
    Vector3,
    make_manifold_surface_mesh_and_geometry,
)


def main() raises:
    # a 21 x 21 grid of unit-square cells, each cut into two triangles
    comptime n = 21
    var h = 1.0 / Float64(n - 1)
    var faces = List[List[Int]]()
    var ps = List[Vector3]()
    for i in range(n):
        for j in range(n):
            ps.append(Vector3(Float64(i) * h, Float64(j) * h, 0.0))
    for i in range(n - 1):
        for j in range(n - 1):
            var a = i * n + j
            if (i + j) % 2 == 0:
                faces.append([a, a + n + 1, a + 1])
                faces.append([a, a + n, a + n + 1])
            else:
                faces.append([a, a + n, a + 1])
                faces.append([a + 1, a + n, a + n + 1])
    var geom = make_manifold_surface_mesh_and_geometry(faces, ps)
    ref mesh = geom.mesh()
    assert_equal(mesh.n_vertices(), n * n)
    assert_equal(mesh.n_faces(), 2 * (n - 1) * (n - 1))
    assert_equal(mesh.n_vertices() - mesh.n_edges() + mesh.n_faces(), 1)

    # the heat method (a sparse Cholesky solve in molina): first-order
    # accurate, so within a few percent beyond radius 0.25
    var center = mesh.vertex((n // 2) * n + n // 2)
    var d = HeatMethodDistanceSolver(geom).compute_distance(geom, center)
    assert_equal(d[center], 0.0)
    var worst = 0.0
    for v in mesh.vertices():
        var i = v.index() // n - n // 2
        var j = v.index() % n - n // 2
        var r = h * sqrt(Float64(i * i + j * j))
        if r > 0.25:
            worst = max(worst, abs(d[v] - r) / r)
    assert_true(worst < 0.1, String("worst relative error ", worst))
    print("mogeometry package OK")
