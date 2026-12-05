// Reference values for tests/test_surface_centers.mojo: geometry-central's
// findCenter on a few meshes: the center (p = 2, the Karcher mean) and the
// median (p = 1) of a cluster of vertices, of a smooth bump of weights, and
// of two clusters far apart, by the vector heat and the affine log maps.
// findCenter starts from a random vertex (its generator seeded from
// std::random_device); the driver reseeds the generator with 0 to 4 before
// each call, and writes each run's center, which shows how much the result
// depends on the start.
// Build and run with `pixi run -e ref ref-data surface_centers` (from the
// repository root, which has tests/meshes/).
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines
//   DEGREE V0 V1 ...                   and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   query NAME P STRATEGY             (STRATEGY: 0 vector heat, 1 affine
//                                      local)
//   weights K V1 W1 ... VK WK         (the nonzero weights, by vertex)
//   center SEED F A B C X Y Z         (the center, in face F at those
//                                      barycentric coordinates, and its
//                                      position), or center SEED threw MSG
//   end                               (after the mesh's last query)
//
// Every double is written as its bit pattern (a decimal int64).

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/surface_centers.h"
#include "geometrycentral/surface/vertex_position_geometry.h"
#include "geometrycentral/utilities/utilities.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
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

static void emitQuery(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, const char* name,
                      const VertexData<double>& w, int p, LogMapStrategy strategy) {
  std::printf("query %s %d %d\n", name, p, strategy == LogMapStrategy::VectorHeat ? 0 : 1);
  size_t k = 0;
  for (Vertex v : mesh.vertices()) k += w[v] != 0.;
  std::printf("weights %zu", k);
  for (Vertex v : mesh.vertices())
    if (w[v] != 0.) std::printf(" %zu", v.getIndex()), putBits(w[v]);
  std::printf("\n");
  VectorHeatMethodSolver solver(geom);
  for (int seed = 0; seed < 5; seed++) {
    util_mersenne_twister.seed(seed);
    std::printf("center %d", seed);
    try {
      SurfacePoint c = findCenter(mesh, geom, solver, w, p, strategy).inSomeFace();
      Vector3 x = c.interpolate(geom.vertexPositions);
      std::printf(" %zu", c.face.getIndex());
      putBits(c.faceCoords.x), putBits(c.faceCoords.y), putBits(c.faceCoords.z);
      putBits(x.x), putBits(x.y), putBits(x.z);
      std::printf("\n");
    } catch (const std::exception& e) {
      std::string m = e.what();
      for (char& ch : m)
        if (ch == '\n') ch = ' ';
      std::printf(" threw %s\n", m.c_str());
    }
  }
}

static void emitAll(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom) {
  Vertex c = deepVertex(mesh, mesh.nVertices() / 3);
  Vertex far = deepVertex(mesh, 2 * mesh.nVertices() / 3);

  // a cluster: the vertex and its neighbors' neighbors
  VertexData<double> cluster(mesh, 0.);
  for (Vertex a : c.adjacentVertices())
    for (Vertex b : a.adjacentVertices()) cluster[b] = 1.;

  // a smooth bump of weights around the vertex, by distance in space
  geom.requireEdgeLengths();
  double mean = 0.;
  for (Edge e : mesh.edges()) mean += geom.edgeLengths[e];
  mean /= mesh.nEdges();
  VertexData<double> bump(mesh, 0.);
  Vector3 x0 = geom.vertexPositions[c];
  for (Vertex v : mesh.vertices()) {
    double d2 = (geom.vertexPositions[v] - x0).norm2() / (mean * mean);
    if (d2 < 16.) bump[v] = std::exp(-d2 / 4.);
  }

  // two clusters apart, of unequal weight
  VertexData<double> two(mesh, 0.);
  two[c] = 2.;
  for (Vertex a : c.adjacentVertices()) two[a] = 2.;
  two[far] = 1.;
  for (Vertex a : far.adjacentVertices()) two[a] = 1.;

  for (int p : {2, 1}) {
    emitQuery(mesh, geom, "cluster", cluster, p, LogMapStrategy::VectorHeat);
    emitQuery(mesh, geom, "bump", bump, p, LogMapStrategy::VectorHeat);
    emitQuery(mesh, geom, "two", two, p, LogMapStrategy::VectorHeat);
  }
  emitQuery(mesh, geom, "cluster", cluster, 2, LogMapStrategy::AffineLocal);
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
