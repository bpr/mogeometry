// Reference values for tests/test_fast_marching.mojo: geometry-central's
// fast marching method (FMMDistance) on a few meshes: unsigned distance from
// vertices, edge points, and face points, with zero and nonzero initial
// distances; signed distance to closed curves along edges and through
// faces, both ways round, one and two curves, and the boundary loop; both
// overloads; and a curve geometry-central rejects.
// Build and run with `pixi run -e ref ref-data fast_marching` (from the
// repository root, which has tests/meshes/).
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines
//   DEGREE V0 V1 ...                   and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   query NAME SIGNED VERTICES NCURVES
//   curve K SOURCE DIST ...           (NCURVES lines)
//   end
//
// SIGNED is 0 or 1; VERTICES is 1 if the query went through the overload
// taking (vertex, distance) pairs (one curve of vertices). After each
// query comes its result, or `threw` if geometry-central threw:
// `vals STRIDE N V0 V1 ...`, every STRIDE-th vertex in mesh order,
// starting with the first (10 on spot for unsigned queries, 1 elsewhere:
// a signed result is checked for its signs at every vertex). A SOURCE is `v I`
// (vertex I), `e I T` (edge I at T), or `f I X Y Z` (face I at those
// barycentric coordinates). Every double (T, X, Y, Z, DIST, the results,
// the positions) is written as its bit pattern (a decimal int64), so the
// values are exactly geometry-central's.

#include "geometrycentral/surface/fast_marching_method.h"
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
using Source = std::pair<SurfacePoint, double>;
using Sources = std::vector<Source>;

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

static void putVals(ManifoldSurfaceMesh& mesh, const VertexData<double>& d, bool sign) {
  size_t stride = sign ? 1 : STRIDE;
  std::vector<double> xs;
  size_t k = 0;
  for (Vertex v : mesh.vertices())
    if (k++ % stride == 0) xs.push_back(d[v]);
  std::printf("vals %zu %zu", stride, xs.size());
  for (double x : xs) putBits(x);
  std::printf("\n");
}

static void putHeader(const char* name, bool sign, bool vertices, const std::vector<Sources>& curves) {
  std::printf("query %s %d %d %zu\n", name, sign ? 1 : 0, vertices ? 1 : 0, curves.size());
  for (const Sources& c : curves) {
    std::printf("curve %zu", c.size());
    for (const Source& s : c) putPoint(s.first), putBits(s.second);
    std::printf("\n");
  }
}

static void emitQuery(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, const char* name,
                      const std::vector<Sources>& curves, bool sign) {
  putHeader(name, sign, false, curves);
  try {
    putVals(mesh, FMMDistance(geom, curves, sign), sign);
  } catch (const std::exception&) {
    std::printf("threw\n");
  }
}

static void emitVertexQuery(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, const char* name,
                            const std::vector<std::pair<Vertex, double>>& sources, bool sign) {
  Sources c;
  for (const auto& s : sources) c.emplace_back(SurfacePoint(s.first), s.second);
  putHeader(name, sign, true, {c});
  try {
    putVals(mesh, FMMDistance(geom, sources, sign), sign);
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

// A deep vertex at least 4 edges from c, so that the rings of the two
// are apart (curves that touch have no well-defined sides).
static Vertex farVertex(ManifoldSurfaceMesh& mesh, Vertex c, size_t from) {
  VertexData<int> hops(mesh, -1);
  std::vector<Vertex> queue = {c};
  hops[c] = 0;
  for (size_t i = 0; i < queue.size(); i++)
    for (Vertex w : queue[i].adjacentVertices())
      if (hops[w] < 0) hops[w] = hops[queue[i]] + 1, queue.push_back(w);
  for (size_t i = from; i < mesh.nVertices(); i++) {
    Vertex v = deepVertex(mesh, i);
    if (hops[v] >= 4) return v;
    i = v.getIndex();
  }
  throw std::runtime_error("no far vertex");
}

static Sources reversed(const Sources& c) { return Sources(c.rbegin(), c.rend()); }

static void emitAll(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, size_t stride) {
  STRIDE = stride;
  geom.requireEdgeLengths();
  double meanLength = 0;
  for (Edge e : mesh.edges()) meanLength += geom.edgeLengths[e];
  meanLength /= mesh.nEdges();

  Vertex c = deepVertex(mesh, mesh.nVertices() / 3);
  Vertex far = farVertex(mesh, c, 2 * mesh.nVertices() / 3);
  std::vector<Halfedge> spokes;
  for (Halfedge he : c.outgoingHalfedges()) spokes.push_back(he);
  size_t deg = spokes.size();
  Face f0 = spokes[0].face();

  // the ring of neighbors, closed
  Sources ring;
  for (Halfedge he : spokes) ring.emplace_back(SurfacePoint(he.tipVertex()), 0.);
  ring.push_back(ring[0]);

  // a closed loop through the spokes' midpoints and the faces between
  Sources fine;
  for (size_t k = 0; k < deg; k++) {
    Halfedge a = spokes[k], b = spokes[(k + 1) % deg];
    fine.emplace_back(SurfacePoint(a.edge(), 0.5), 0.);
    Face f = a.face();
    bool hasB = false;
    for (Edge e : f.adjacentEdges()) hasB = hasB || e == b.edge();
    if (!hasB) f = a.twin().face();
    fine.emplace_back(SurfacePoint(f, Vector3{0.25, 0.35, 0.4}), 0.);
  }
  fine.push_back(fine[0]);

  // a closed loop through points on the spokes only
  Sources spokeLoop;
  for (size_t k = 0; k < deg; k++) spokeLoop.emplace_back(SurfacePoint(spokes[k].edge(), 0.3 + 0.05 * (k % 3)), 0.);
  spokeLoop.push_back(spokeLoop[0]);

  // the ring of neighbors of far
  Sources farRing;
  for (Halfedge he : far.outgoingHalfedges()) farRing.emplace_back(SurfacePoint(he.tipVertex()), 0.);
  farRing.push_back(farRing[0]);

  // consecutive points with no common face
  Sources gap = {{SurfacePoint(spokes[0].tipVertex()), 0.}, {SurfacePoint(far), 0.}};

  Source atC{SurfacePoint(c), 0.};
  Source atFar{SurfacePoint(far), 0.};
  Source onEdge{SurfacePoint(spokes[1].edge(), 0.3), 0.};
  Source inFace{SurfacePoint(f0, Vector3{0.2, 0.5, 0.3}), 0.};

  emitQuery(mesh, geom, "vertex", {{atC}}, false);
  emitQuery(mesh, geom, "two_vertices", {{atC, atFar}}, false);
  emitQuery(mesh, geom, "two_lists", {{atC}, {atFar}}, false);
  emitQuery(mesh, geom, "offsets", {{atC, {SurfacePoint(far), 0.7 * meanLength}}}, false);
  emitQuery(mesh, geom, "edge_point", {{onEdge}}, false);
  emitQuery(mesh, geom, "face_point", {{inFace}}, false);
  emitQuery(mesh, geom, "mixed", {{onEdge, inFace, atFar}}, false);
  emitQuery(mesh, geom, "offset_face", {{{SurfacePoint(f0, Vector3{0.6, 0.1, 0.3}), 0.4 * meanLength}}}, false);
  emitQuery(mesh, geom, "ring", {ring}, false);
  emitVertexQuery(mesh, geom, "vertex_pairs", {{c, 0.}, {far, 0.25 * meanLength}}, false);
  emitQuery(mesh, geom, "signed_ring", {ring}, true);
  emitQuery(mesh, geom, "signed_ring_reversed", {reversed(ring)}, true);
  emitQuery(mesh, geom, "signed_fine", {fine}, true);
  emitQuery(mesh, geom, "signed_fine_reversed", {reversed(fine)}, true);
  emitQuery(mesh, geom, "signed_spokes", {spokeLoop}, true);
  emitQuery(mesh, geom, "signed_two_rings", {ring, farRing}, true);
  std::vector<std::pair<Vertex, double>> ringPairs;
  for (const Source& s : ring) ringPairs.emplace_back(s.first.vertex, 0.);
  emitVertexQuery(mesh, geom, "signed_vertex_pairs", ringPairs, true);
  emitQuery(mesh, geom, "signed_gap", {gap}, true);
  if (mesh.nBoundaryLoops() > 0) {
    Sources loop;
    for (Vertex v : mesh.boundaryLoop(0).adjacentVertices()) loop.emplace_back(SurfacePoint(v), 0.);
    loop.push_back(loop[0]);
    emitQuery(mesh, geom, "signed_boundary", {loop}, true);
    emitQuery(mesh, geom, "boundary", {loop}, false);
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
