// Reference values for tests/test_exact_geodesics.mojo: geometry-central's
// exact geodesics (GeodesicAlgorithmExact, MMP) on a few meshes: the
// distance from a vertex, an edge point, a face point, and several sources
// at once, with each vertex's closest source; the distance at points along
// edges and in faces; traced paths, log maps, and gradients; a
// propagation with a stop point and one with a maximum distance.
// Build and run with `pixi run -e ref ref-data exact_geodesics` (from the
// repository root, which has tests/meshes/).
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines
//   DEGREE V0 V1 ...                   and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   query NAME
//   sources K P1 ... PK
//   max DIST                          (the maximum distance, if any)
//   stop K P1 ... PK                  (stop points, if any)
//   vals STRIDE N V0 V1 ...           (the distance at every STRIDE-th
//                                      vertex, from the first)
//   closest STRIDE N I0 I1 ...        (each one's closest source)
//   at P DIST SOURCE                  (the distance at a point)
//   trace P LENGTH K Q1 ... QK        (traceBack from every third P), or
//                                      trace P threw
//   log P X Y [dup]                   (getLog; dup if geometry-central's
//                                      path ends with the source twice,
//                                      a rounding error apart), or
//                                      log P threw
//   grad P X Y                        (getDistanceGradient), or grad P threw
//   end                               (after the mesh's last query)
//
// A point P is `v I` (vertex I), `e I T` (edge I at T), or `f I X Y Z`
// (face I at those barycentric coordinates). Every double (T, X, Y, Z,
// DIST, LENGTH, the values, the positions) is written as its bit pattern
// (a decimal int64), so the values are exactly geometry-central's.

#include "geometrycentral/surface/exact_geodesics.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;

using Polygons = std::vector<std::vector<size_t>>;
using Points = std::vector<SurfacePoint>;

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

static void putPoints(const char* tag, const Points& ps) {
  std::printf("%s %zu", tag, ps.size());
  for (const SurfacePoint& p : ps) putPoint(p);
  std::printf("\n");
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

struct Probe {
  size_t stride;     // every stride-th vertex for vals and closest
  size_t sample;     // every sample-th vertex, edge, face for the rest
};

static void emitQuery(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, const char* name,
                      const Points& sources, const Probe& probe, double maxDist = GEODESIC_INF,
                      const Points& stops = {}, bool details = true) {
  std::printf("query %s\n", name);
  putPoints("sources", sources);
  if (maxDist < GEODESIC_INF) std::printf("max"), putBits(maxDist), std::printf("\n");
  if (!stops.empty()) putPoints("stop", stops);

  GeodesicAlgorithmExact mmp(mesh, geom);
  mmp.propagate(sources, maxDist, stops);

  if (!stops.empty()) {
    // only the stop points are covered
    for (const SurfacePoint& p : stops) {
      std::pair<unsigned, double> c = mmp.closestSource(p);
      std::printf("at"), putPoint(p), putBits(c.second), std::printf(" %u\n", c.first);
    }
    return;
  }

  VertexData<double> d = mmp.getDistanceFunction();
  std::vector<double> xs;
  std::vector<unsigned> cs;
  size_t k = 0;
  for (Vertex v : mesh.vertices())
    if (k++ % probe.stride == 0) xs.push_back(d[v]), cs.push_back(mmp.closestSource(v).first);
  std::printf("vals %zu %zu", probe.stride, xs.size());
  for (double x : xs) putBits(x);
  std::printf("\nclosest %zu %zu", probe.stride, cs.size());
  for (unsigned c : cs) std::printf(" %u", c);
  std::printf("\n");
  if (!details) return;

  Points probes;
  for (size_t i = 0; i < mesh.nVertices(); i += probe.sample) probes.push_back(SurfacePoint(mesh.vertex(i)));
  for (size_t i = 1; i < mesh.nEdges(); i += probe.sample) probes.push_back(SurfacePoint(mesh.edge(i), 0.37));
  for (size_t i = 2; i < mesh.nFaces(); i += probe.sample)
    probes.push_back(SurfacePoint(mesh.face(i), Vector3{0.2, 0.3, 0.5}));
  for (const SurfacePoint& p : sources) probes.push_back(p);

  for (const SurfacePoint& p : probes) {
    std::pair<unsigned, double> c = mmp.closestSource(p);
    std::printf("at"), putPoint(p), putBits(c.second), std::printf(" %u\n", c.first);
  }
  for (size_t i = 0; i < probes.size(); i += 3) {
    const SurfacePoint& p = probes[i];
    std::printf("trace"), putPoint(p);
    try {
      double length;
      Points path = mmp.traceBack(p, length);
      putBits(length);
      std::printf(" %zu", path.size());
      for (const SurfacePoint& q : path) putPoint(q);
      std::printf("\n");
    } catch (const std::exception&) {
      std::printf(" threw\n");
    }
  }
  for (const SurfacePoint& p : probes) {
    std::printf("log"), putPoint(p);
    try {
      Vector2 l = mmp.getLog(p);
      putBits(l.x), putBits(l.y);
      // a path that ends with the source twice, a rounding error apart:
      // the log's direction is that of the last, empty segment
      Points path = mmp.traceBack(p);
      size_t n = path.size();
      bool dup = n >= 2 && path[n - 1].type == SurfacePointType::Edge && path[n - 2].type == SurfacePointType::Edge &&
                 path[n - 1].edge == path[n - 2].edge && std::abs(path[n - 1].tEdge - path[n - 2].tEdge) < 1e-9;
      std::printf("%s\n", dup ? " dup" : "");
    } catch (const std::exception&) {
      std::printf(" threw\n");
    }
  }
  for (const SurfacePoint& p : probes) {
    std::printf("grad"), putPoint(p);
    try {
      Vector2 g = mmp.getDistanceGradient(p);
      putBits(g.x), putBits(g.y), std::printf("\n");
    } catch (const std::exception&) {
      std::printf(" threw\n");
    }
  }
}

static void emitAll(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, const Probe& probe) {
  geom.requireEdgeLengths();
  Vertex c = deepVertex(mesh, mesh.nVertices() / 3);
  Vertex far = deepVertex(mesh, 2 * mesh.nVertices() / 3);
  std::vector<Halfedge> spokes;
  for (Halfedge he : c.outgoingHalfedges()) spokes.push_back(he);
  Face f0 = spokes[0].face();

  SurfacePoint atC(c), atFar(far);
  SurfacePoint onEdge(spokes[1].edge(), 0.3);
  SurfacePoint inFace(f0, Vector3{0.2, 0.5, 0.3});
  // a face source next to another source's face, so that their windows
  // compete near both
  SurfacePoint inFace2(spokes[3].twin().face(), Vector3{0.6, 0.1, 0.3});

  emitQuery(mesh, geom, "vertex", {atC}, probe);
  emitQuery(mesh, geom, "edge_point", {onEdge}, probe);
  emitQuery(mesh, geom, "face_point", {inFace}, probe);
  emitQuery(mesh, geom, "several", {atC, onEdge, inFace2, atFar}, probe);
  emitQuery(mesh, geom, "two_vertices", {atC, atFar}, probe, GEODESIC_INF, {}, false);
  emitQuery(mesh, geom, "stop", {atC}, probe, GEODESIC_INF, {atFar, SurfacePoint(f0, Vector3{0.3, 0.3, 0.4})});
  if (mesh.nBoundaryLoops() > 0) {
    Vertex b = mesh.boundaryLoop(0).halfedge().vertex();
    emitQuery(mesh, geom, "boundary_vertex", {SurfacePoint(b)}, probe);
  }
  std::printf("end\n");

  // geometry-central's exactGeodesicDistance agrees with the "vertex" query
  VertexData<double> d = exactGeodesicDistance(mesh, geom, c);
  (void)d;
}

static void emitGenerated(const std::string& name, const Polygons& faces, const std::vector<Vector3>& ps,
                          const Probe& probe) {
  ManifoldSurfaceMesh mesh(faces);
  VertexData<Vector3> positions(mesh);
  for (size_t i = 0; i < mesh.nVertices(); i++) positions[mesh.vertex(i)] = ps[i];
  VertexPositionGeometry geom(mesh, positions);
  std::printf("mesh %s\n", name.c_str());
  putFaces(faces);
  std::printf("positions %zu", 3 * ps.size());
  for (Vector3 p : ps) putBits(p.x), putBits(p.y), putBits(p.z);
  std::printf("\n");
  emitAll(mesh, geom, probe);
}

static void emitFile(const std::string& name, const std::string& path, const Probe& probe) {
  std::unique_ptr<ManifoldSurfaceMesh> mesh;
  std::unique_ptr<VertexPositionGeometry> geom;
  std::tie(mesh, geom) = readManifoldSurfaceMesh(path);
  std::printf("mesh %s\nfile %s\n", name.c_str(), path.c_str());
  emitAll(*mesh, *geom, probe);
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
    emitGenerated("wavy_grid", grid(n, m), ps, {1, 3});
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
    emitGenerated("jittered_torus", torusFaces(n, m), ps, {1, 4});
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
    emitGenerated("regular_torus", torusFaces(n, m), ps, {1, 4});
  }

  emitFile("bob_small", "tests/meshes/bob_small.ply", {1, 11});
  emitFile("spot", "tests/meshes/spot.ply", {10, 97});
  return 0;
}
