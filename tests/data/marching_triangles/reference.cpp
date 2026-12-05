// Reference values for tests/test_marching_triangles.mojo:
// geometry-central's marchingTriangles on a few meshes, for smooth vertex
// functions and for quantized ones (values on a grid of quarters, so that
// whole vertices and edges lie exactly on the iso value), at several iso
// values; and two two-triangle cases with an edge on the iso value.
// Build and run with `pixi run -e ref ref-data marching_triangles` (from
// the repository root, which has tests/meshes/).
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines
//   DEGREE V0 V1 ...                   and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   function NAME N U0 U1 ...         (a function's value at each vertex:
//                                      smooth and quantized on the
//                                      generated and file meshes, given on
//                                      the hand-made ones)
//   query FUNCTION ISO
//   curves K                          (then K lines:)
//   N P1 ... PN                       (a curve's points)
//   end                               (after the mesh's last query)
//
// A point P is `v I` (vertex I) or `e I T` (edge I at T). Every double is
// written as its bit pattern (a decimal int64).

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/marching_triangles.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
  }
}

static void emitQuery(VertexPositionGeometry& geom, const char* name, const VertexData<double>& u, double iso) {
  std::printf("query %s", name);
  putBits(iso);
  std::printf("\n");
  std::vector<std::vector<SurfacePoint>> curves = marchingTriangles(geom, u, iso);
  std::printf("curves %zu\n", curves.size());
  for (const auto& c : curves) {
    std::printf("%zu", c.size());
    for (const SurfacePoint& p : c) putPoint(p);
    std::printf("\n");
  }
}

// The functions (the test computes them the same way, from the bits of the
// positions): smooth, and quantized to quarters.
static double smooth(Vector3 p, Vector3 center, double scale) {
  Vector3 q = (p - center) / scale;
  return std::sin(3.0 * q.x) + std::cos(2.0 * q.y) + 0.5 * q.z;
}

static void emitAll(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom) {
  // center and scale: the bounding box's center and largest extent
  Vector3 lo = geom.vertexPositions[mesh.vertex(0)], hi = lo;
  for (Vertex v : mesh.vertices()) {
    Vector3 p = geom.vertexPositions[v];
    lo = componentwiseMin(lo, p);
    hi = componentwiseMax(hi, p);
  }
  Vector3 center = 0.5 * (lo + hi);
  Vector3 ext = hi - lo;
  double scale = std::fmax(ext.x, std::fmax(ext.y, ext.z));
  VertexData<double> u(mesh), q(mesh);
  for (Vertex v : mesh.vertices()) {
    u[v] = smooth(geom.vertexPositions[v], center, scale);
    q[v] = std::round(4.0 * u[v]) / 4.0;
  }
  for (const char* name : {"smooth", "quantized"}) {
    const VertexData<double>& f = std::string(name) == "smooth" ? u : q;
    std::printf("function %s %zu", name, mesh.nVertices());
    for (Vertex v : mesh.vertices()) putBits(f[v]);
    std::printf("\n");
  }
  for (double iso : {-0.2, 0.6, 1.3}) emitQuery(geom, "smooth", u, iso);
  for (double iso : {0.0, 0.5, 1.25}) emitQuery(geom, "quantized", q, iso);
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

static void emitHand(const std::string& name, const Polygons& faces, const std::vector<Vector3>& ps,
                     const std::vector<double>& values) {
  ManifoldSurfaceMesh mesh(faces);
  VertexData<Vector3> positions(mesh);
  for (size_t i = 0; i < mesh.nVertices(); i++) positions[mesh.vertex(i)] = ps[i];
  VertexPositionGeometry geom(mesh, positions);
  std::printf("mesh %s\n", name.c_str());
  putFaces(faces);
  std::printf("positions %zu", 3 * ps.size());
  for (Vector3 p : ps) putBits(p.x), putBits(p.y), putBits(p.z);
  std::printf("\nfunction given %zu", values.size());
  for (double x : values) putBits(x);
  std::printf("\n");
  VertexData<double> u(mesh);
  for (size_t i = 0; i < values.size(); i++) u[mesh.vertex(i)] = values[i];
  emitQuery(geom, "given", u, 0.);
  std::printf("end\n");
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
  // two triangles whose shared edge has both ends at the iso value, the
  // other two vertices on opposite sides, then on the same side
  {
    Polygons faces{{0, 1, 2}, {0, 2, 3}};
    std::vector<Vector3> ps{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}};
    emitHand("iso_edge_opposite_sides", faces, ps, {0., -1., 0., 1.});
    emitHand("iso_edge_same_side", faces, ps, {0., 1., 0., 2.});
  }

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
