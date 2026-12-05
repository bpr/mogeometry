// Reference values for tests/test_mesh_ray_tracer.mojo: geometry-central's
// MeshRayTracer (nanort's BVH and watertight triangle test) on a few
// meshes, for rays of several kinds. Build and run with `pixi run -e ref
// ref-data mesh_ray_tracer` (from the repository root, which has
// tests/meshes/).
//
// The rays come from a fixed std::mt19937 stream and are written out, so
// the test needs no random numbers of its own. Kinds:
//
//   box      from a point in the bounding box (grown by half its size each
//            way) in a random unit direction
//   aim      from a point 3 diagonals from the center, toward a random point
//            of a random face (unit direction)
//   surface  from a random point of a random face along its normal or
//            against it (unit), so the minimum distance matters
//   scaled   as `box`, with the direction scaled by 1/4 or 4 (geometry-central's
//            t is then in multiples of the direction, and so are its
//            minimum and maximum)
//   far      from 20 diagonals away toward a random point of a random face
//            (beyond geometry-central's maximum of 10 diagonals: it misses)
//   vertex   from a point 2 diagonals away, toward a vertex
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines
//   DEGREE V0 V1 ...                   and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   ray KIND OX OY OZ DX DY DZ 0      (a miss), or
//   ray KIND OX OY OZ DX DY DZ 1 T FACE B0 B1 B2
//   end
//
// Every double is written as its bit pattern (a decimal int64), so the
// values are exactly geometry-central's.

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/mesh_ray_tracer.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;

using Polygons = std::vector<std::vector<size_t>>;

static std::string bits(double x) {
  int64_t b;
  std::memcpy(&b, &x, 8);
  return " " + std::to_string((long long)b);
}

static void putFaces(const Polygons& faces) {
  std::printf("faces %zu\n", faces.size());
  for (const auto& f : faces) {
    std::printf("%zu", f.size());
    for (size_t v : f) std::printf(" %zu", v);
    std::printf("\n");
  }
}

static std::mt19937 gen(20261204);
static double uniform() { return std::uniform_real_distribution<double>(0., 1.)(gen); }

static Vector3 unitVector() {
  // uniform on the sphere
  double z = 2 * uniform() - 1;
  double a = 2 * PI * uniform();
  double r = std::sqrt(std::max(0., 1 - z * z));
  return Vector3{r * std::cos(a), r * std::sin(a), z};
}

static Vector3 pointInFace(VertexPositionGeometry& geom, Face f) {
  double r1 = uniform(), r2 = uniform();
  Vector3 b{1. - std::sqrt(r1), std::sqrt(r1) * (1. - r2), std::sqrt(r1) * r2};
  Vector3 p{0., 0., 0.};
  int i = 0;
  for (Vertex v : f.adjacentVertices()) p += b[i++] * geom.vertexPositions[v];
  return p;
}

static void emitRay(MeshRayTracer& tracer, const char* kind, Vector3 o, Vector3 d) {
  RayHitResult r = tracer.trace(o, d);
  std::string s = std::string("ray ") + kind + bits(o.x) + bits(o.y) + bits(o.z) + bits(d.x) + bits(d.y) + bits(d.z);
  if (r.hit) {
    s += " 1" + bits(r.t) + " " + std::to_string(r.faceIndex) + bits(r.faceCoords.x) + bits(r.faceCoords.y) +
         bits(r.faceCoords.z);
  } else {
    s += " 0";
  }
  std::printf("%s\n", s.c_str());
}

static void emitRays(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom) {
  geom.requireVertexPositions();
  geom.requireFaceNormals();
  MeshRayTracer tracer(geom);
  double INF = std::numeric_limits<double>::infinity();
  Vector3 lo{INF, INF, INF}, hi{-INF, -INF, -INF};
  for (Vertex v : mesh.vertices()) {
    lo = componentwiseMin(lo, geom.vertexPositions[v]);
    hi = componentwiseMax(hi, geom.vertexPositions[v]);
  }
  Vector3 center = 0.5 * (lo + hi);
  double diag = norm(hi - lo);
  auto boxPoint = [&]() {
    Vector3 size = hi - lo;
    return Vector3{lo.x - 0.5 * size.x + 2 * size.x * uniform(), lo.y - 0.5 * size.y + 2 * size.y * uniform(),
                   lo.z - 0.5 * size.z + 2 * size.z * uniform()};
  };
  auto randomFace = [&]() { return mesh.face(std::min(mesh.nFaces() - 1, (size_t)(uniform() * mesh.nFaces()))); };

  for (int i = 0; i < 200; i++) emitRay(tracer, "box", boxPoint(), unitVector());
  for (int i = 0; i < 100; i++) {
    Vector3 o = center + 3 * diag * unitVector();
    Vector3 target = pointInFace(geom, randomFace());
    emitRay(tracer, "aim", o, unit(target - o));
  }
  for (int i = 0; i < 100; i++) {
    Face f = randomFace();
    Vector3 o = pointInFace(geom, f);
    Vector3 n = geom.faceNormals[f];
    emitRay(tracer, "surface", o, i % 2 == 0 ? n : -n);
  }
  for (int i = 0; i < 50; i++) emitRay(tracer, "scaled", boxPoint(), (i % 2 == 0 ? 0.25 : 4.0) * unitVector());
  for (int i = 0; i < 20; i++) {
    Vector3 o = center + 20 * diag * unitVector();
    Vector3 target = pointInFace(geom, randomFace());
    emitRay(tracer, "far", o, unit(target - o));
  }
  for (int i = 0; i < 30; i++) {
    Vertex v = mesh.vertex(std::min(mesh.nVertices() - 1, (size_t)(uniform() * mesh.nVertices())));
    Vector3 o = geom.vertexPositions[v] + 2 * diag * unitVector();
    emitRay(tracer, "vertex", o, unit(geom.vertexPositions[v] - o));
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
  std::string s = "positions " + std::to_string(3 * ps.size());
  for (Vector3 p : ps) s += bits(p.x) + bits(p.y) + bits(p.z);
  std::printf("%s\n", s.c_str());
  emitRays(mesh, geom);
}

static void emitFile(const std::string& name, const std::string& path) {
  std::unique_ptr<ManifoldSurfaceMesh> mesh;
  std::unique_ptr<VertexPositionGeometry> geom;
  std::tie(mesh, geom) = readManifoldSurfaceMesh(path);
  std::printf("mesh %s\nfile %s\n", name.c_str(), path.c_str());
  emitRays(*mesh, *geom);
}

// === Meshes (as in tests/data/direction_fields/reference.cpp)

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
  emitGenerated("triangle", {{0, 1, 2}}, {{0, 0, 0}, {2, 0, 0}, {0, 2, 0}});
  {
    size_t n = 17, m = 15;
    std::vector<Vector3> ps;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++) {
        double x = 2.0 * i / (n - 1) + 0.03 * std::sin(3.0 * j + i);
        double y = 1.5 * j / (m - 1) + 0.02 * std::cos(2.0 * i + j);
        double z = 0.3 * std::sin(1.3 * x) * std::cos(0.9 * y) + 0.1 * x * y;
        ps.push_back(Vector3{x, y, z});
      }
    emitGenerated("wavy_grid", grid(n, m), ps);
  }
  {
    size_t n = 28, m = 12;
    std::vector<Vector3> ps;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++) {
        double u = 2 * PI * (i + 0.3 * std::sin(7.3 * i + 3.1 * j)) / n;
        double v = 2 * PI * (j + 0.3 * std::cos(5.1 * i + 2.3 * j)) / m;
        double R = 1.0, r = 0.4;
        ps.push_back(Vector3{(R + r * std::cos(v)) * std::cos(u), (R + r * std::cos(v)) * std::sin(u), r * std::sin(v)});
      }
    emitGenerated("jittered_torus", torusFaces(n, m), ps);
  }
  emitFile("bob_small", "tests/meshes/bob_small.ply");
  emitFile("spot", "tests/meshes/spot.ply");
  return 0;
}
