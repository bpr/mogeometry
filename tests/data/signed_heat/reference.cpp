// Reference values for tests/test_signed_heat.mojo: geometry-central's
// signed heat method (SignedHeatSolver) on a few meshes: signed distance to
// curves along edges and through faces, unsigned distance to curves and
// points, under each level-set constraint, with soft constraints, and with
// the source normals preserved.
// Build and run with `pixi run -e ref ref-data signed_heat` (from the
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
//                                      >= -1e-6)
//   query TCOEF PRESERVE CONSTRAINT SOFT NCURVES
//   curve SIGNED K SOURCE ...         (NCURVES lines)
//   points K SOURCE ...
//   end
//
// Queries run in order on one solver per mesh; TCOEF is the time
// coefficient (set by setDiffusionTimeCoefficient when it changes).
// PRESERVE is 0 or 1, CONSTRAINT `none`, `zero_set`, or `multiple`, SOFT
// the soft level-set weight. After each query comes its result, or
// `threw` if geometry-central threw: `vals STRIDE N V0 V1 ...`, every
// STRIDE-th vertex in mesh order, starting with the first (10 on spot, 1
// elsewhere). A SOURCE is `v I` (vertex I), `e I T` (edge I at T), or
// `f I X Y Z` (face I at those barycentric coordinates). Every double
// (TCOEF, SOFT, T, X, Y, Z, the results, the positions) is written as its
// bit pattern (a decimal int64), so the values are exactly
// geometry-central's.

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/signed_heat_method.h"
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

static void putVals(ManifoldSurfaceMesh& mesh, const VertexData<double>& d) {
  std::vector<double> xs;
  size_t k = 0;
  for (Vertex v : mesh.vertices())
    if (k++ % STRIDE == 0) xs.push_back(d[v]);
  std::printf("vals %zu %zu", STRIDE, xs.size());
  for (double x : xs) putBits(x);
  std::printf("\n");
}

static double T_COEF = 1.0;

static void emitQuery(ManifoldSurfaceMesh& mesh, SignedHeatSolver& solver, const std::vector<Curve>& curves,
                      const std::vector<SurfacePoint>& points, bool preserve, LevelSetConstraint constraint,
                      double soft) {
  const char* name = constraint == LevelSetConstraint::None      ? "none"
                     : constraint == LevelSetConstraint::ZeroSet ? "zero_set"
                                                                 : "multiple";
  std::printf("query");
  putBits(T_COEF);
  std::printf(" %d %s", preserve ? 1 : 0, name);
  putBits(soft);
  std::printf(" %zu\n", curves.size());
  for (const Curve& c : curves) {
    std::printf("curve %d %zu", c.isSigned ? 1 : 0, c.nodes.size());
    for (const SurfacePoint& p : c.nodes) putPoint(p);
    std::printf("\n");
  }
  std::printf("points %zu", points.size());
  for (const SurfacePoint& p : points) putPoint(p);
  std::printf("\n");
  SignedHeatOptions options;
  options.preserveSourceNormals = preserve;
  options.levelSetConstraint = constraint;
  options.softLevelSetWeight = soft;
  try {
    putVals(mesh, solver.computeDistance(curves, points, options));
  } catch (const std::exception&) {
    std::printf("threw\n");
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

static void emitAll(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, size_t stride) {
  STRIDE = stride;
  T_COEF = 1.0;
  geom.requireEdgeCotanWeights();
  bool delaunay = true;
  for (Edge e : mesh.edges())
    if (geom.edgeCotanWeights[e] < -1e-6) delaunay = false;
  std::printf("delaunay %d\n", delaunay ? 1 : 0);

  Vertex c = deepVertex(mesh, mesh.nVertices() / 3);
  Vertex far = deepVertex(mesh, 2 * mesh.nVertices() / 3);
  std::vector<Halfedge> spokes;
  for (Halfedge he : c.outgoingHalfedges()) spokes.push_back(he);
  size_t deg = spokes.size();

  // the ring of neighbors, closed
  Curve ring;
  for (Halfedge he : spokes) ring.nodes.push_back(SurfacePoint(he.tipVertex()));
  ring.nodes.push_back(ring.nodes[0]);

  // a closed loop through the spokes' midpoints and the faces between
  Curve fine;
  for (size_t k = 0; k < deg; k++) {
    Halfedge a = spokes[k], b = spokes[(k + 1) % deg];
    fine.nodes.push_back(SurfacePoint(a.edge(), 0.5));
    Face f = a.face();
    bool hasB = false;
    for (Edge e : f.adjacentEdges()) hasB = hasB || e == b.edge();
    if (!hasB) f = a.twin().face();
    fine.nodes.push_back(SurfacePoint(f, Vector3{0.25, 0.35, 0.4}));
  }
  fine.nodes.push_back(fine.nodes[0]);

  // an unsigned path along edges through c
  Curve path;
  path.isSigned = false;
  path.nodes = {SurfacePoint(spokes[0].tipVertex()), SurfacePoint(c), SurfacePoint(spokes[deg / 2].tipVertex())};

  // a signed curve with a gap: near c, then near far
  Curve gap;
  gap.nodes = {SurfacePoint(spokes[0].tipVertex()), SurfacePoint(spokes[1].tipVertex()),
               SurfacePoint(spokes[2].tipVertex()), SurfacePoint(far), SurfacePoint(far.halfedge().tipVertex())};

  // the ring of neighbors of far
  Curve farRing;
  for (Halfedge he : far.outgoingHalfedges()) farRing.nodes.push_back(SurfacePoint(he.tipVertex()));
  farRing.nodes.push_back(farRing.nodes[0]);

  std::vector<SurfacePoint> points = {SurfacePoint(c), SurfacePoint(far)};
  std::vector<SurfacePoint> none;
  using L = LevelSetConstraint;

  SignedHeatSolver solver(geom);
  emitQuery(mesh, solver, {ring}, none, false, L::ZeroSet, -1);
  emitQuery(mesh, solver, {ring}, none, false, L::None, -1);
  emitQuery(mesh, solver, {ring}, none, false, L::Multiple, -1);
  emitQuery(mesh, solver, {ring}, none, false, L::ZeroSet, 10);
  emitQuery(mesh, solver, {ring}, none, true, L::ZeroSet, -1);
  emitQuery(mesh, solver, {fine}, none, false, L::ZeroSet, -1);
  emitQuery(mesh, solver, {fine}, none, true, L::ZeroSet, -1);
  emitQuery(mesh, solver, {fine}, none, false, L::None, -1);
  emitQuery(mesh, solver, {fine}, none, false, L::ZeroSet, 5);
  emitQuery(mesh, solver, {path}, none, false, L::ZeroSet, -1);
  emitQuery(mesh, solver, {path}, none, false, L::None, -1);
  emitQuery(mesh, solver, {}, points, false, L::ZeroSet, -1);
  emitQuery(mesh, solver, {}, points, false, L::None, -1);
  emitQuery(mesh, solver, {}, points, false, L::Multiple, -1);
  emitQuery(mesh, solver, {ring, path}, {SurfacePoint(far)}, false, L::ZeroSet, -1);
  emitQuery(mesh, solver, {gap}, none, false, L::ZeroSet, -1);
  emitQuery(mesh, solver, {gap}, none, false, L::Multiple, -1);
  emitQuery(mesh, solver, {ring, farRing}, none, false, L::Multiple, -1);
  emitQuery(mesh, solver, {}, {SurfacePoint(spokes[0].edge(), 0.5)}, false, L::ZeroSet, -1);
  Curve bad;
  bad.isSigned = false;
  bad.nodes = {SurfacePoint(spokes[0].edge(), 0.5), SurfacePoint(c)};
  emitQuery(mesh, solver, {bad}, none, false, L::ZeroSet, -1);
  T_COEF = 0.5;
  solver.setDiffusionTimeCoefficient(T_COEF);
  emitQuery(mesh, solver, {ring}, none, false, L::ZeroSet, -1);
  emitQuery(mesh, solver, {fine}, none, true, L::ZeroSet, -1);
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
