// Reference values for tests/test_vector_heat.mojo: geometry-central's
// vector heat method (VectorHeatMethodSolver) on a few meshes: scalar
// extension, tangent vector transport, and the log map by each strategy.
// Build and run with `pixi run -e ref ref-data vector_heat` (from the
// repository root, which has tests/meshes/).
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines
//   DEGREE V0 V1 ...                   and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   delaunay D                        (1 if every edge cotan weight is
//                                      >= -1e-6: the vector heat system
//                                      is then factored as definite)
//   scalar TCOEF K SOURCE VALUE ...   (extendScalar from K sources)
//   transport TCOEF K SOURCE X Y ...  (transportTangentVectors)
//   logmap TCOEF STRATEGY SOURCE      (computeLogMap)
//   end
//
// After each query line comes its result, or `threw` if geometry-central
// threw: `vals STRIDE N V0 V1 ...` (scalars) or `vecs STRIDE N X0 Y0 X1
// Y1 ...` (tangent vectors), every STRIDE-th vertex in mesh order,
// starting with the first (10 on spot, 1 elsewhere).
//
// A SOURCE is `v I` (vertex I), `e I T` (edge I at T), or `f I X Y Z`
// (face I at those barycentric coordinates); elements are by index.
// STRATEGY is `vector_heat`, `affine_local`, or `affine_adaptive`. Every
// double (TCOEF, T, X, Y, Z, VALUE, and the results and positions) is
// written as its bit pattern (a decimal int64), so the values are
// exactly geometry-central's.

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/vector_heat_method.h"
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

struct Source {
  char kind;
  size_t index;
  double x, y, z;
};

static SurfacePoint putSource(ManifoldSurfaceMesh& mesh, const Source& s) {
  std::printf(" %c %zu", s.kind, s.index);
  if (s.kind == 'v') return SurfacePoint(mesh.vertex(s.index));
  if (s.kind == 'e') {
    putBits(s.x);
    return SurfacePoint(mesh.edge(s.index), s.x);
  }
  putBits(s.x), putBits(s.y), putBits(s.z);
  return SurfacePoint(mesh.face(s.index), Vector3{s.x, s.y, s.z});
}

static void putVals(ManifoldSurfaceMesh& mesh, const VertexData<double>& d) {
  std::vector<double> xs;
  size_t k = 0;
  for (Vertex v : mesh.vertices())
    if (k++ % STRIDE == 0) xs.push_back(d[v]);
  std::printf("vals %zu %zu", STRIDE, xs.size());
  for (double x : xs) putBits(x);
  std::printf("\n");
}

static void putVecs(ManifoldSurfaceMesh& mesh, const VertexData<Vector2>& d) {
  std::vector<Vector2> xs;
  size_t k = 0;
  for (Vertex v : mesh.vertices())
    if (k++ % STRIDE == 0) xs.push_back(d[v]);
  std::printf("vecs %zu %zu", STRIDE, xs.size());
  for (Vector2 x : xs) putBits(x.x), putBits(x.y);
  std::printf("\n");
}

static void emitScalar(ManifoldSurfaceMesh& mesh, VectorHeatMethodSolver& solver, double tCoef,
                       const std::vector<std::pair<Source, double>>& sources) {
  std::printf("scalar");
  putBits(tCoef);
  std::printf(" %zu", sources.size());
  std::vector<std::tuple<SurfacePoint, double>> points;
  for (const auto& s : sources) {
    SurfacePoint p = putSource(mesh, s.first);
    putBits(s.second);
    points.emplace_back(p, s.second);
  }
  std::printf("\n");
  try {
    putVals(mesh, solver.extendScalar(points));
  } catch (const std::exception&) {
    std::printf("threw\n");
  }
}

static void emitTransport(ManifoldSurfaceMesh& mesh, VectorHeatMethodSolver& solver, double tCoef,
                          const std::vector<std::pair<Source, Vector2>>& sources) {
  std::printf("transport");
  putBits(tCoef);
  std::printf(" %zu", sources.size());
  std::vector<std::tuple<SurfacePoint, Vector2>> points;
  for (const auto& s : sources) {
    SurfacePoint p = putSource(mesh, s.first);
    putBits(s.second.x), putBits(s.second.y);
    points.emplace_back(p, s.second);
  }
  std::printf("\n");
  try {
    putVecs(mesh, solver.transportTangentVectors(points));
  } catch (const std::exception&) {
    std::printf("threw\n");
  }
}

static void emitLogMap(ManifoldSurfaceMesh& mesh, VectorHeatMethodSolver& solver, double tCoef,
                       LogMapStrategy strategy, const Source& source) {
  const char* name = strategy == LogMapStrategy::VectorHeat    ? "vector_heat"
                     : strategy == LogMapStrategy::AffineLocal ? "affine_local"
                                                               : "affine_adaptive";
  std::printf("logmap");
  putBits(tCoef);
  std::printf(" %s", name);
  SurfacePoint p = putSource(mesh, source);
  std::printf("\n");
  try {
    putVecs(mesh, solver.computeLogMap(p, strategy));
  } catch (const std::exception&) {
    std::printf("threw\n");
  }
}

static void emitAll(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, size_t stride) {
  STRIDE = stride;
  geom.requireEdgeCotanWeights();
  bool delaunay = true;
  for (Edge e : mesh.edges())
    if (geom.edgeCotanWeights[e] < -1e-6) delaunay = false;
  std::printf("delaunay %d\n", delaunay ? 1 : 0);
  size_t nv = mesh.nVertices(), ne = mesh.nEdges(), nf = mesh.nFaces();
  Source v0{'v', 0, 0, 0, 0}, vHalf{'v', nv / 2, 0, 0, 0}, vThird{'v', nv / 3, 0, 0, 0},
      vQuarter{'v', nv / 4, 0, 0, 0}, vFifth{'v', nv / 5, 0, 0, 0}, eHalf{'e', ne / 2, 0.3, 0, 0},
      fThird{'f', nf / 3, 0.2, 0.3, 0.5};
  {
    double t = 1.0;
    VectorHeatMethodSolver solver(geom, t);
    emitScalar(mesh, solver, t, {{v0, 1.0}});
    emitScalar(mesh, solver, t, {{vThird, 2.0}, {vHalf, -1.0}, {eHalf, 0.5}, {fThird, 3.0}});
    emitTransport(mesh, solver, t, {{v0, Vector2{1.0, 0.0}}});
    emitTransport(mesh, solver, t, {{vQuarter, Vector2{0.3, 0.4}}});
    emitTransport(mesh, solver, t, {{eHalf, Vector2{0.0, -2.0}}});
    emitTransport(mesh, solver, t,
                  {{vThird, Vector2{1.0, 0.0}}, {vHalf, Vector2{0.0, 2.0}}, {fThird, Vector2{-1.0, 1.0}}});
    for (LogMapStrategy s : {LogMapStrategy::VectorHeat, LogMapStrategy::AffineLocal}) {
      emitLogMap(mesh, solver, t, s, v0);
      emitLogMap(mesh, solver, t, s, vHalf);
      emitLogMap(mesh, solver, t, s, eHalf);
      emitLogMap(mesh, solver, t, s, fThird);
    }
    emitLogMap(mesh, solver, t, LogMapStrategy::AffineAdaptive, v0);
    emitLogMap(mesh, solver, t, LogMapStrategy::AffineAdaptive, fThird);
  }
  {
    double t = 0.5;
    VectorHeatMethodSolver solver(geom, t);
    emitTransport(mesh, solver, t, {{vFifth, Vector2{1.0, 0.0}}});
    emitLogMap(mesh, solver, t, LogMapStrategy::VectorHeat, vFifth);
  }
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

  // a torus of revolution: its quads are isosceles trapezoids, so every
  // diagonal has cotan weight 0 and the mesh is Delaunay; odd sizes, so
  // that no vertex is exactly opposite another (there the radial field of
  // the log map cancels to roundoff, and its direction is noise)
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

  emitFile("bob_small", "tests/meshes/bob_small.ply", 1);
  emitFile("spot", "tests/meshes/spot.ply", 10);
  return 0;
}
