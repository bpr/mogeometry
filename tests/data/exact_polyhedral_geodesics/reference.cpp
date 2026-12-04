// Reference values for tests/test_exact_polyhedral_geodesics.mojo:
// geometry-central's vertexGeodesicDistanceWithinRadius on a few meshes,
// from a few centers at a few radii.
// Build and run with `pixi run -e ref ref-data exact_polyhedral_geodesics`
// (from the repository root, which has tests/meshes/).
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines
//   DEGREE V0 V1 ...                   and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   query CENTER RADIUS N V1 D1 ... VN DN
//                                     (the vertices within RADIUS of
//                                      vertex CENTER, by index, and their
//                                      distances)
//   end                               (after the mesh's last query)
//
// The wavy grid comes three times: as is, scaled by 1e-6, and by 1e6.
//
// Every double (RADIUS, D, the positions) is written as its bit pattern
// (a decimal int64), so the values are exactly geometry-central's.

#include "geometrycentral/surface/exact_polyhedral_geodesics.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;

using Polygons = std::vector<std::vector<size_t>>;

static void putBits(double x) {
  int64_t b;
  std::memcpy(&b, &x, 8);
  std::printf(" %lld", (long long)b);
}

static void putFaces(const Polygons& faces) {
  std::printf("faces %zu\n", faces.size());
  for (const auto& f : faces) {
    std::printf("%zu", f.size());
    for (size_t v : f) std::printf(" %zu", v);
    std::printf("\n");
  }
}

// A vertex away from the boundary: interior, with interior neighbors.
static Vertex deepVertex(ManifoldSurfaceMesh& mesh, size_t from) {
  for (size_t i = from; i < mesh.nVertices(); i++) {
    Vertex v = mesh.vertex(i);
    bool ok = !v.isBoundary();
    for (Vertex w : v.adjacentVertices()) ok = ok && !w.isBoundary();
    if (ok) return v;
  }
  throw std::runtime_error("no deep vertex");
}

static void emitQuery(VertexPositionGeometry& geom, Vertex center, double radius) {
  std::unordered_map<Vertex, double> d = vertexGeodesicDistanceWithinRadius(geom, center, radius);
  std::vector<std::pair<size_t, double>> sorted;
  for (const auto& e : d) sorted.emplace_back(e.first.getIndex(), e.second);
  std::sort(sorted.begin(), sorted.end());
  std::printf("query %zu", center.getIndex());
  putBits(radius);
  std::printf(" %zu", sorted.size());
  for (const auto& e : sorted) std::printf(" %zu", e.first), putBits(e.second);
  std::printf("\n");
}

// Radii in mean edge lengths
static const double RADII[] = {0.7, 1.5, 3.0, 5.0};

static void emitAll(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom) {
  geom.requireEdgeLengths();
  double mean = 0.;
  for (Edge e : mesh.edges()) mean += geom.edgeLengths[e];
  mean /= mesh.nEdges();
  std::vector<Vertex> centers{deepVertex(mesh, mesh.nVertices() / 3), deepVertex(mesh, 2 * mesh.nVertices() / 3)};
  if (mesh.nBoundaryLoops() > 0) centers.push_back(mesh.boundaryLoop(0).halfedge().vertex());
  for (Vertex c : centers)
    for (double r : RADII) emitQuery(geom, c, r * mean);
  std::printf("end\n");
}

static void emitGenerated(const std::string& name, const Polygons& faces, const std::vector<Vector3>& ps) {
  ManifoldSurfaceMesh mesh(faces);
  VertexData<Vector3> positions(mesh);
  for (size_t i = 0; i < mesh.nVertices(); i++) positions[mesh.vertex(i)] = ps[i];
  VertexPositionGeometry geom(mesh, positions);
  std::printf("mesh %s\n", name.c_str());
  putFaces(faces);
  std::printf("positions %zu", 3 * ps.size());
  for (Vector3 p : ps) putBits(p.x), putBits(p.y), putBits(p.z);
  std::printf("\n");
  emitAll(mesh, geom);
}

static void emitFile(const std::string& name, const std::string& path) {
  std::unique_ptr<ManifoldSurfaceMesh> mesh;
  std::unique_ptr<VertexPositionGeometry> geom;
  std::tie(mesh, geom) = readManifoldSurfaceMesh(path);
  std::printf("mesh %s\nfile %s\n", name.c_str(), path.c_str());
  emitAll(*mesh, *geom);
}

// === Meshes (as in tests/data/geometry/reference.cpp)

static Polygons grid(size_t n, size_t m) {
  Polygons f;
  for (size_t i = 0; i + 1 < n; i++)
    for (size_t j = 0; j + 1 < m; j++) {
      size_t a = i * m + j, b = a + 1, c = a + m + 1, d = a + m;
      if ((i + j) % 2 == 0)
        f.push_back({a, b, c}), f.push_back({a, c, d});
      else
        f.push_back({a, b, d}), f.push_back({b, c, d});
    }
  return f;
}

static Polygons torusFaces(size_t n, size_t m) {
  Polygons f;
  for (size_t i = 0; i < n; i++)
    for (size_t j = 0; j < m; j++) {
      size_t a = i * m + j, b = ((i + 1) % n) * m + j, c = ((i + 1) % n) * m + (j + 1) % m, d = i * m + (j + 1) % m;
      f.push_back({a, b, c}), f.push_back({a, c, d});
    }
  return f;
}

int main() {
  const double PI_ = 3.14159265358979323846;

  {
    size_t n = 9, m = 8;
    std::vector<Vector3> ps;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++) {
        double x = 2.0 * i / (n - 1) + 0.05 * std::sin(3.0 * j + i);
        double y = 1.5 * j / (m - 1) + 0.04 * std::cos(2.0 * i + j);
        double z = 0.3 * std::sin(1.3 * x) * std::cos(0.9 * y) + 0.1 * x * y;
        ps.push_back(Vector3{x, y, z});
      }
    emitGenerated("wavy_grid", grid(n, m), ps);
    // the same, scaled: geometry-central's line-side tolerance is not
    // scale invariant
    for (double scale : {1e-3, 1e6}) {
      std::vector<Vector3> qs;
      for (Vector3 p : ps) qs.push_back(scale * p);
      emitGenerated(scale < 1 ? "tiny_wavy_grid" : "huge_wavy_grid", grid(n, m), qs);
    }
  }

  // a torus sampled with jitter, so that some edges are not Delaunay
  {
    size_t n = 14, m = 9;
    std::vector<Vector3> ps;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++) {
        double u = 2 * PI_ * (i + 0.42 * std::sin(7.3 * i + 3.1 * j)) / n;
        double v = 2 * PI_ * (j + 0.42 * std::cos(5.1 * i + 2.3 * j)) / m;
        double R = 1.0, r = 0.4;
        ps.push_back(Vector3{(R + r * std::cos(v)) * std::cos(u), (R + r * std::cos(v)) * std::sin(u), r * std::sin(v)});
      }
    emitGenerated("jittered_torus", torusFaces(n, m), ps);
  }

  // a torus of revolution (saddles on the inside)
  {
    size_t n = 13, m = 7;
    std::vector<Vector3> ps;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++) {
        double u = 2 * PI_ * i / n, v = 2 * PI_ * j / m;
        double R = 1.0, r = 0.35;
        ps.push_back(Vector3{(R + r * std::cos(v)) * std::cos(u), (R + r * std::cos(v)) * std::sin(u), r * std::sin(v)});
      }
    emitGenerated("regular_torus", torusFaces(n, m), ps);
  }

  emitFile("bob_small", "tests/meshes/bob_small.ply");
  emitFile("spot", "tests/meshes/spot.ply");
  return 0;
}
