// Reference values for tests/test_uniformize.mojo: geometry-central's
// uniformizeDisk (a flat metric conformal to the input, with the boundary
// lengths kept) on the BFF disks, and whether uniformizeDisk with edge
// flips and parameterizeDisk run at all.
//
// geometry-central's flipToDelaunay throws on the first boundary edge it
// meets, so uniformizeDisk with flips, and parameterizeDisk (which flips),
// throw on every disk; the driver records that and the unflipped
// uniformization. uniformizeDisk prints a line per iteration to stdout;
// the driver captures it and writes the changes as an `iters` record.
//
// Build and run with `pixi run -e ref ref-data uniformize`.
//
// Output, one record per mesh:
//
//   mesh NAME
//   faces F                           (F face lines
//   DEGREE V0 V1 ...                   and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   query NAME
//   lengths N L0 L1 ...               (the edge lengths, by edge index), or
//   uv N X0 Y0 X1 Y1 ...              (a parameterization), or
//   threw MESSAGE
//   iters N C0 C1 ...                 (the largest relative length change
//                                      of each iteration)
//   end                               (after the mesh's last query)
//
// Every double is written as its bit pattern (a decimal int64), so the
// values are exactly geometry-central's.

#include "geometrycentral/surface/edge_length_geometry.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/parameterize.h"
#include "geometrycentral/surface/uniformize.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;

using Polygons = std::vector<std::vector<size_t>>;
const double PI_ = 3.14159265358979323846;

static void putBits(double x) {
  int64_t b;
  std::memcpy(&b, &x, 8);
  std::printf(" %lld", (long long)b);
}

static void putThrew(const std::exception& e) {
  std::string m = e.what();
  for (char& c : m)
    if (c == '\n') c = ' ';
  std::printf("threw %s\n", m.c_str());
}

// uniformizeDisk's "uniformize max change = X" lines
static void putIters(const std::string& log) {
  std::vector<double> xs;
  std::istringstream in(log);
  std::string line;
  while (std::getline(in, line)) {
    size_t at = line.find("= ");
    if (at != std::string::npos) xs.push_back(std::stod(line.substr(at + 2)));
  }
  std::printf("iters %zu", xs.size());
  for (double x : xs) putBits(x);
  std::printf("\n");
}

static void emitAll(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom) {
  for (bool flips : {false, true}) {
    std::printf("query %s\n", flips ? "uniformize_flips" : "uniformize");
    std::unique_ptr<ManifoldSurfaceMesh> copy = mesh.copy();
    geom.requireEdgeLengths();
    EdgeData<double> lengths = geom.edgeLengths.reinterpretTo(*copy);
    EdgeLengthGeometry g(*copy, lengths);
    std::stringstream log;
    std::streambuf* old = std::cout.rdbuf(log.rdbuf());
    try {
      EdgeData<double> u = uniformizeDisk(*copy, g, flips);
      std::cout.rdbuf(old);
      std::printf("lengths %zu", copy->nEdges());
      for (Edge e : copy->edges()) putBits(u[e]);
      std::printf("\n");
    } catch (const std::exception& e) {
      std::cout.rdbuf(old);
      putThrew(e);
    }
    putIters(log.str());
  }

  std::printf("query parameterize_disk\n");
  std::stringstream log;
  std::streambuf* old = std::cout.rdbuf(log.rdbuf());
  try {
    VertexData<Vector2> uv = parameterizeDisk(mesh, geom);
    std::cout.rdbuf(old);
    std::printf("uv %zu", 2 * mesh.nVertices());
    for (Vertex v : mesh.vertices()) putBits(uv[v].x), putBits(uv[v].y);
    std::printf("\n");
  } catch (const std::exception& e) {
    std::cout.rdbuf(old);
    putThrew(e);
  }
  std::printf("end\n");
}

static void emit(const std::string& name, const Polygons& faces, const std::vector<Vector3>& ps) {
  ManifoldSurfaceMesh mesh(faces);
  VertexData<Vector3> positions(mesh);
  for (size_t i = 0; i < mesh.nVertices(); i++) positions[mesh.vertex(i)] = ps[i];
  VertexPositionGeometry geom(mesh, positions);
  std::printf("mesh %s\n", name.c_str());
  std::printf("faces %zu\n", faces.size());
  for (const auto& f : faces) {
    std::printf("%zu", f.size());
    for (size_t v : f) std::printf(" %zu", v);
    std::printf("\n");
  }
  std::printf("positions %zu", 3 * ps.size());
  for (Vector3 p : ps) putBits(p.x), putBits(p.y), putBits(p.z);
  std::printf("\n");
  emitAll(mesh, geom);
}

// === Meshes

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

// A polar disk: a center vertex and `rings` rings of `n` vertices.
// Vertex 0 is the center, ring r (1-based) holds 1 + (r - 1) n ... r n.
static Polygons polarFaces(size_t rings, size_t n) {
  Polygons f;
  for (size_t j = 0; j < n; j++) f.push_back({0, 1 + j, 1 + (j + 1) % n});
  for (size_t r = 1; r < rings; r++)
    for (size_t j = 0; j < n; j++) {
      size_t a = 1 + (r - 1) * n + j, b = 1 + (r - 1) * n + (j + 1) % n;
      size_t c = 1 + r * n + j, d = 1 + r * n + (j + 1) % n;
      f.push_back({a, c, d}), f.push_back({a, d, b});
    }
  return f;
}

int main() {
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
    emit("wavy_grid", grid(n, m), ps);
  }

  // a spherical cap (positive curvature), jittered so that some edges
  // are not Delaunay
  {
    size_t rings = 6, n = 14;
    std::vector<Vector3> ps{Vector3{0., 0., 1.}};
    for (size_t r = 1; r <= rings; r++)
      for (size_t j = 0; j < n; j++) {
        double theta = 1.2 * (r + 0.25 * std::sin(3.7 * r + 2.9 * j)) / rings;
        double phi = 2 * PI_ * (j + 0.3 * std::cos(1.7 * r + 4.1 * j)) / n;
        if (r == rings) theta = 1.2;
        ps.push_back(Vector3{std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta)});
      }
    emit("spherical_cap", polarFaces(rings, n), ps);
  }

  // a saddle (negative curvature) over a polar disk
  {
    size_t rings = 5, n = 12;
    std::vector<Vector3> ps{Vector3{0., 0., 0.}};
    for (size_t r = 1; r <= rings; r++)
      for (size_t j = 0; j < n; j++) {
        double rho = (r + 0.2 * std::sin(1.3 * r + 2.1 * j)) / rings;
        if (r == rings) rho = 1.0;
        double phi = 2 * PI_ * (j + 0.5 * (r % 2)) / n;
        double x = rho * std::cos(phi), y = rho * std::sin(phi);
        ps.push_back(Vector3{x, y, 0.6 * (x * x - y * y)});
      }
    emit("saddle", polarFaces(rings, n), ps);
  }
  return 0;
}
