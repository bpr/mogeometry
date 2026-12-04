// Reference values for tests/test_boundary_first_flattening.mojo:
// geometry-central's boundary first flattening (BFF) on a few disks:
// the flattening with zero scale factors (minimal area distortion), with
// given boundary scale factors, and with given exterior angles (a circle,
// a rectangle), and the Dirichlet-to-Neumann and Neumann-to-Dirichlet
// maps on their own.
//
// geometry-central's BFF is wrong in two ways the port fixes (see
// mogeometry/surface/boundary_first_flattening.mojo): its constructor
// shifts the Laplacian blocks by 1e-12 (a local L, meant for the
// Neumann-to-Dirichlet solve, shadows the member), and its
// Dirichlet-to-Neumann map takes u with the wrong sign. So most queries
// run on `Unshifted`, a subclass that rebuilds the blocks from the
// unshifted member L, and pass -u to dirichletToNeumann: geometry-central's
// own code with those two changes. The `_as_is` queries are
// geometry-central unchanged.
//
// Build and run with `pixi run -e ref ref-data bff`.
//
// Output, one record per mesh:
//
//   mesh NAME
//   faces F                           (F face lines
//   DEGREE V0 V1 ...                   and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   query NAME
//   input N A0 A1 ...                 (the boundary values given: scale
//                                      factors or exterior angles, at the
//                                      boundary vertices in index order)
//   uv N X0 Y0 X1 Y1 ...              (the flattening, every vertex), or
//   out N A0 A1 ...                   (a map's output, boundary vertices)
//   threw MESSAGE                     (instead of uv or out)
//   end                               (after the mesh's last query)
//
// Every double is written as its bit pattern (a decimal int64), so the
// values are exactly geometry-central's.

#include "geometrycentral/surface/boundary_first_flattening.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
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

static void putVector(const char* tag, const Vector<double>& x) {
  std::printf("%s %ld", tag, (long)x.size());
  for (long i = 0; i < x.size(); i++) putBits(x(i));
  std::printf("\n");
}

static void putUV(const VertexData<Vector2>& uv) {
  std::printf("uv %zu", 2 * uv.size());
  for (size_t i = 0; i < uv.size(); i++) putBits(uv[i].x), putBits(uv[i].y);
  std::printf("\n");
}

static void putThrew(const std::exception& e) {
  std::string m = e.what();
  for (char& c : m)
    if (c == '\n') c = ' ';
  std::printf("threw %s\n", m.c_str());
}

// boundary values (in boundary index order) as vertex data
static VertexData<double> onBoundary(ManifoldSurfaceMesh& mesh, const Vector<double>& x) {
  VertexData<double> d(mesh, 0.);
  size_t i = 0;
  for (Vertex v : mesh.vertices())
    if (v.isBoundary()) d[v] = x(i++);
  return d;
}

// geometry-central's BFF without the 1e-12 shift of its blocks
struct Unshifted : public BFF {
  Unshifted(ManifoldSurfaceMesh& mesh_, IntrinsicGeometryInterface& geo_) : BFF(mesh_, geo_) {
    Ldecomp = blockDecomposeSquare(L, isInterior);
    Lii = Ldecomp.AA;
    Lib = Ldecomp.AB;
    Lbb = Ldecomp.BB;
    Liisolver.reset(new PositiveDefiniteSolver<double>(Lii));
  }
};

static void emitAll(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom) {
  size_t nB = 0;
  for (Vertex v : mesh.vertices())
    if (v.isBoundary()) nB++;

  // scale factors: smooth along the boundary
  Vector<double> u(nB);
  {
    size_t i = 0;
    for (Vertex v : mesh.vertices())
      if (v.isBoundary()) {
        Vector3 p = geom.vertexPositions[v];
        u(i++) = 0.3 * std::sin(2.0 * p.x + 1.0) + 0.2 * std::cos(3.0 * p.y);
      }
  }

  // exterior angles: a circle (equal turns), and a rectangle (a quarter
  // turn at four vertices spread around the loop)
  Vector<double> circle(nB), rectangle(nB);
  {
    std::vector<size_t> loopOrder; // boundary index of each vertex, in loop order
    VertexData<size_t> bIdx(mesh);
    size_t i = 0;
    for (Vertex v : mesh.vertices())
      if (v.isBoundary()) bIdx[v] = i++;
    for (Halfedge he : mesh.boundaryLoop(0).adjacentHalfedges()) loopOrder.push_back(bIdx[he.vertex()]);
    for (size_t j = 0; j < nB; j++) circle(j) = 2 * PI_ / nB, rectangle(j) = 0.;
    for (size_t c = 0; c < 4; c++) rectangle(loopOrder[(c * nB) / 4]) = PI_ / 2;
  }

  BFF asIs(mesh, geom);
  Unshifted bff(mesh, geom);
  Vector<double> minusU = -u;

  std::printf("query flatten_as_is\n");
  try {
    putUV(asIs.flatten());
  } catch (const std::exception& e) {
    putThrew(e);
  }

  std::printf("query scale_factors_as_is\n");
  putVector("input", u);
  try {
    putUV(asIs.flattenFromScaleFactors(onBoundary(mesh, u)));
  } catch (const std::exception& e) {
    putThrew(e);
  }

  std::printf("query flatten\n");
  try {
    putUV(bff.flatten());
  } catch (const std::exception& e) {
    putThrew(e);
  }

  std::printf("query scale_factors\n");
  putVector("input", u);
  try {
    putUV(bff.flattenFromBoth(u, bff.dirichletToNeumann(minusU)));
  } catch (const std::exception& e) {
    putThrew(e);
  }

  std::printf("query dirichlet_to_neumann\n");
  putVector("input", u);
  try {
    putVector("out", bff.dirichletToNeumann(minusU));
  } catch (const std::exception& e) {
    putThrew(e);
  }

  for (const char* name : {"circle", "rectangle"}) {
    const Vector<double>& k = std::string(name) == "circle" ? circle : rectangle;
    std::printf("query %s\n", name);
    putVector("input", k);
    try {
      putUV(bff.flattenFromExteriorAngles(onBoundary(mesh, k)));
    } catch (const std::exception& e) {
      putThrew(e);
    }
    std::printf("query neumann_to_dirichlet_%s\n", name);
    putVector("input", k);
    try {
      putVector("out", bff.neumannToDirichlet(k));
    } catch (const std::exception& e) {
      putThrew(e);
    }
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
