// Reference values for tests/test_trace_geodesic.mojo: geometry-central's
// traceGeodesic and trimTraceResult on a few meshes: traces from vertices,
// edge points, and face points in eight directions at three lengths, the
// barycentric form, the iteration limit, barrier edges, and traces along
// edges trimmed at their tips.
// Build and run with `pixi run -e ref ref-data trace_geodesic` (from the
// repository root, which has tests/meshes/).
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines
//   DEGREE V0 V1 ...                   and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   trace SOURCE X Y PATH MAXITERS BARRIER   (traceGeodesic from a point)
//   bary F X Y Z DX DY DZ PATH        (traceGeodesic, barycentric form)
//   trim SOURCE X Y TARGET            (a trace with its path, then
//                                      trimTraceResult at vertex TARGET)
//   end
//
// After each query line comes the result: `result HIT LENGTH DX DY SOURCE`
// (hitBoundary, length, endingDir, endPoint), then, if PATH is 1 (always
// for trim), `path K SOURCE ...`; for trim, first `trimmed OK`. MAXITERS
// is -1 for no limit; BARRIER is 1 if every fifth edge (by index) is a
// barrier. A SOURCE is `v I`, `e I T`, or `f I X Y Z`. Every double is
// written as its bit pattern (a decimal int64), so the values are exactly
// geometry-central's.

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/trace_geodesic.h"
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

static void putPoint(const SurfacePoint& p) {
  if (p.type == SurfacePointType::Vertex) {
    std::printf(" v %zu", p.vertex.getIndex());
  } else if (p.type == SurfacePointType::Edge) {
    std::printf(" e %zu", p.edge.getIndex());
    putBits(p.tEdge);
  } else {
    std::printf(" f %zu", p.face.getIndex());
    putBits(p.faceCoords.x), putBits(p.faceCoords.y), putBits(p.faceCoords.z);
  }
}

static void putResult(const TraceGeodesicResult& r, bool path) {
  std::printf("result %d", r.hitBoundary ? 1 : 0);
  putBits(r.length);
  putBits(r.endingDir.x), putBits(r.endingDir.y);
  putPoint(r.endPoint);
  std::printf("\n");
  if (path) {
    std::printf("path %zu", r.pathPoints.size());
    for (const SurfacePoint& p : r.pathPoints) putPoint(p);
    std::printf("\n");
  }
}

static void emitTrace(VertexPositionGeometry& geom, SurfacePoint start, Vector2 vec, bool path, size_t maxIters,
                      bool barrier) {
  SurfaceMesh& mesh = geom.mesh;
  std::printf("trace");
  putPoint(start);
  putBits(vec.x), putBits(vec.y);
  std::printf(" %d %lld %d\n", path ? 1 : 0, maxIters == INVALID_IND ? -1LL : (long long)maxIters, barrier ? 1 : 0);
  EdgeData<bool> barriers(mesh, false);
  for (Edge e : mesh.edges())
    if (e.getIndex() % 5 == 0) barriers[e] = true;
  TraceOptions options;
  options.includePath = path;
  options.maxIters = maxIters;
  if (barrier) options.barrierEdges = &barriers;
  putResult(traceGeodesic(geom, start, vec, options), path);
}

static void emitBary(VertexPositionGeometry& geom, Face f, Vector3 bary, Vector3 vec, bool path) {
  std::printf("bary %zu", f.getIndex());
  putBits(bary.x), putBits(bary.y), putBits(bary.z);
  putBits(vec.x), putBits(vec.y), putBits(vec.z);
  std::printf(" %d\n", path ? 1 : 0);
  TraceOptions options;
  options.includePath = path;
  putResult(traceGeodesic(geom, f, bary, vec, options), path);
}

static void emitAll(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom) {
  geom.requireEdgeLengths();
  geom.requireHalfedgeVectorsInVertex();
  double L = 0;
  for (Edge e : mesh.edges()) L += geom.edgeLengths[e];
  L /= mesh.nEdges();
  const double PI_ = 3.14159265358979323846;
  size_t nv = mesh.nVertices(), ne = mesh.nEdges(), nf = mesh.nFaces();
  std::vector<SurfacePoint> starts = {
      SurfacePoint(mesh.vertex(0)),
      SurfacePoint(mesh.vertex(nv / 3)),
      SurfacePoint(mesh.vertex(nv / 2)),
      SurfacePoint(mesh.edge(ne / 2), 0.3),
      SurfacePoint(mesh.edge(0), 0.7),
      SurfacePoint(mesh.face(nf / 3), Vector3{0.2, 0.3, 0.5}),
      SurfacePoint(mesh.face(0), Vector3{1. / 3., 1. / 3., 1. / 3.}),
  };
  for (const SurfacePoint& s : starts) {
    for (int k = 0; k < 8; k++) {
      double theta = 2 * PI_ * k / 8 + 0.1;
      for (double len : {0.5 * L, 3 * L, 15 * L}) {
        Vector2 vec = Vector2::fromAngle(theta) * len;
        emitTrace(geom, s, vec, len == 3 * L && k % 2 == 0, INVALID_IND, false);
      }
    }
  }
  // the iteration limit and barriers on long traces
  for (const SurfacePoint& s : {starts[1], starts[3], starts[5]}) {
    emitTrace(geom, s, Vector2{0.6, 0.8} * (20 * L), true, 3, false);
    emitTrace(geom, s, Vector2{-0.8, 0.6} * (20 * L), true, INVALID_IND, true);
  }
  // the barycentric form
  Face fb = mesh.face(nf / 3);
  emitBary(geom, fb, Vector3{0.2, 0.3, 0.5}, Vector3{0.5, -0.2, -0.3} * 4., true);
  emitBary(geom, fb, Vector3{0.2, 0.3, 0.5}, Vector3{-1.0, 3.0, -2.0} * 5., false);
  emitBary(geom, fb, Vector3{-0.1, 0.6, 0.6}, Vector3{0.3, 0.3, 0.3} + Vector3{2.0, -1.0, -1.0}, true);
  // along each edge of a vertex, trimmed at its tip
  Vertex vt = mesh.vertex(nv / 3);
  for (Halfedge he : vt.outgoingHalfedges()) {
    if (!he.isInterior()) continue;
    Vector2 vec = geom.halfedgeVectorsInVertex[he];
    std::printf("trim");
    putPoint(SurfacePoint(vt));
    putBits(vec.x), putBits(vec.y);
    std::printf(" %zu\n", he.tipVertex().getIndex());
    TraceOptions options;
    options.includePath = true;
    TraceGeodesicResult r = traceGeodesic(geom, SurfacePoint(vt), vec, options);
    bool ok = trimTraceResult(r, he.tipVertex());
    std::printf("trimmed %d\n", ok ? 1 : 0);
    putResult(r, true);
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
  emitAll(mesh, geom);
}

static void emitFile(const std::string& name, const std::string& path, size_t) {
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
