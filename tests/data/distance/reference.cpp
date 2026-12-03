// Reference distances for tests/test_distance.mojo: geometry-central's heat
// method distance, and the intrinsic mollification and Delaunay flips its
// robust Laplacian uses, on a few meshes. Build and run with
// `pixi run -e ref ref-data` (from the repository root, which has
// tests/meshes/).
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines
//   DEGREE V0 V1 ...                   and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   mollify FACTOR STRIDE N L0 ...    (edge lengths after mollifyIntrinsic)
//   idt TYPE NFLIPS                   (flipToDelaunay on a copy: the flip
//   flipped STRIDE F                   count, the faces after, and the
//   DEGREE V0 V1 ...                   edge lengths after), or
//   lengths STRIDE N L0 L1 ...
//   idt TYPE threw                    (geometry-central threw)
//   case TCOEF ROBUST K SOURCE...     (a distance: its options and its K
//   dist STRIDE N D0 D1 ...            sources, then every STRIDE-th
//                                      vertex's distance), or
//   case ... / threw                  (the solver threw)
//   end
//
// STRIDE: only every STRIDE-th element (edge, face, vertex, in mesh order,
// starting with the first) is written, to keep this file small (5 on
// spot, 1 elsewhere).
//
// A SOURCE is `v I` (vertex I), `e I T` (edge I at T), or `f I X Y Z`
// (face I at those barycentric coordinates); elements are by index.
// TYPE is `euclidean` or `hyperbolic`. Lengths are on the edges in mesh
// order. Every double (FACTOR, TCOEF, T, X, Y, Z, L, D, and the
// positions) is written as its bit pattern (a decimal int64), so the
// values are exactly geometry-central's; ROBUST is 0 or 1.

#include "geometrycentral/surface/edge_length_geometry.h"
#include "geometrycentral/surface/heat_method_distance.h"
#include "geometrycentral/surface/intrinsic_mollification.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/simple_idt.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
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

static size_t STRIDE = 1;

static void putLengths(ManifoldSurfaceMesh& mesh, const EdgeData<double>& l) {
  std::vector<double> xs;
  size_t k = 0;
  for (Edge e : mesh.edges())
    if (k++ % STRIDE == 0) xs.push_back(l[e]);
  std::printf(" %zu %zu", STRIDE, xs.size());
  for (double x : xs) putBits(x);
  std::printf("\n");
}

static void emitMollify(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, double factor) {
  geom.requireEdgeLengths();
  EdgeData<double> l = geom.edgeLengths;
  mollifyIntrinsic(mesh, l, factor);
  std::printf("mollify");
  putBits(factor);
  putLengths(mesh, l);
}

static void emitIdt(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, FlipType type) {
  const char* name = type == FlipType::Euclidean ? "euclidean" : "hyperbolic";
  geom.requireEdgeLengths();
  std::unique_ptr<ManifoldSurfaceMesh> copy = mesh.copy();
  EdgeData<double> l = geom.edgeLengths.reinterpretTo(*copy);
  size_t n;
  try {
    n = flipToDelaunay(*copy, l, type);
  } catch (const std::exception&) {
    std::printf("idt %s threw\n", name);
    return;
  }
  std::printf("idt %s %zu\n", name, n);
  Polygons faces = copy->getFaceVertexList();
  std::printf("flipped %zu %zu\n", STRIDE, (faces.size() + STRIDE - 1) / STRIDE);
  for (size_t k = 0; k < faces.size(); k += STRIDE) {
    std::printf("%zu", faces[k].size());
    for (size_t v : faces[k]) std::printf(" %zu", v);
    std::printf("\n");
  }
  std::printf("lengths");
  putLengths(*copy, l);
}

struct Source {
  char kind;
  size_t index;
  double x, y, z;
};

static void emitCase(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, double tCoef, bool robust,
                     const std::vector<Source>& sources) {
  std::printf("case");
  putBits(tCoef);
  std::printf(" %d %zu", robust ? 1 : 0, sources.size());
  std::vector<SurfacePoint> points;
  for (const Source& s : sources) {
    std::printf(" %c %zu", s.kind, s.index);
    if (s.kind == 'v') {
      points.emplace_back(mesh.vertex(s.index));
    } else if (s.kind == 'e') {
      putBits(s.x);
      points.emplace_back(mesh.edge(s.index), s.x);
    } else {
      putBits(s.x), putBits(s.y), putBits(s.z);
      points.emplace_back(mesh.face(s.index), Vector3{s.x, s.y, s.z});
    }
  }
  std::printf("\n");
  VertexData<double> d;
  try {
    HeatMethodDistanceSolver solver(geom, tCoef, robust);
    d = solver.computeDistance(points);
  } catch (const std::exception&) {
    std::printf("threw\n");
    return;
  }
  std::vector<double> xs;
  size_t k = 0;
  for (Vertex v : mesh.vertices())
    if (k++ % STRIDE == 0) xs.push_back(d[v]);
  std::printf("dist %zu %zu", STRIDE, xs.size());
  for (double x : xs) putBits(x);
  std::printf("\n");
}

static void emitAll(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, size_t stride) {
  STRIDE = stride;
  emitMollify(mesh, geom, 1e-5);
  emitMollify(mesh, geom, 0.3);
  emitIdt(mesh, geom, FlipType::Euclidean);
  emitIdt(mesh, geom, FlipType::Hyperbolic);
  size_t nv = mesh.nVertices(), ne = mesh.nEdges(), nf = mesh.nFaces();
  emitCase(mesh, geom, 1.0, false, {{'v', 0, 0, 0, 0}});
  emitCase(mesh, geom, 1.0, false, {{'v', nv / 3, 0, 0, 0}, {'v', nv / 2, 0, 0, 0}, {'v', nv - 1, 0, 0, 0}});
  emitCase(mesh, geom, 1.0, false, {{'e', ne / 2, 0.3, 0, 0}});
  emitCase(mesh, geom, 1.0, false, {{'f', nf / 3, 0.2, 0.3, 0.5}});
  emitCase(mesh, geom, 1.0, false, {{'v', nv / 4, 0, 0, 0}, {'f', (2 * nf) / 3, 0.6, 0.1, 0.3}});
  emitCase(mesh, geom, 0.5, false, {{'v', nv / 5, 0, 0, 0}});
  emitCase(mesh, geom, 4.0, false, {{'v', nv / 5, 0, 0, 0}});
  emitCase(mesh, geom, 1.0, true, {{'v', 0, 0, 0, 0}});
  emitCase(mesh, geom, 1.0, true, {{'e', ne / 2, 0.3, 0, 0}, {'f', nf / 3, 0.2, 0.3, 0.5}});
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
  emitAll(mesh, geom, 1);
}

static void emitFile(const std::string& name, const std::string& path, size_t stride) {
  std::unique_ptr<ManifoldSurfaceMesh> mesh;
  std::unique_ptr<VertexPositionGeometry> geom;
  std::tie(mesh, geom) = readManifoldSurfaceMesh(path);
  std::printf("mesh %s\nfile %s\n", name.c_str(), path.c_str());
  emitAll(*mesh, *geom, stride);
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

  emitFile("bob_small", "tests/meshes/bob_small.ply", 1);
  emitFile("spot", "tests/meshes/spot.ply", 5);
  return 0;
}
