// Reference values for tests/test_direction_fields.mojo: geometry-central's
// direction fields (direction_fields.cpp) on a few meshes: the smoothest
// fields at vertices and in faces, free, boundary aligned, and curvature
// aligned, and the indices of each field's singularities.
// Build and run with `pixi run -e ref ref-data direction_fields` (from
// the repository root, which has tests/meshes/).
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines
//   DEGREE V0 V1 ...                   and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   field KIND NSYM                   (a direction field)
//   end
//
// KIND is `smoothest`, `boundary`, or `curvature` (the field's
// alignment) followed by `_vertex` or `_face` (where it lives). After
// each field line comes its result, or `threw` if geometry-central threw:
// `vecs STRIDE N X0 Y0 X1 Y1 ...`, every STRIDE-th element in mesh order,
// starting with the first (10 on spot, 1 elsewhere); then `index K E0 I0
// E1 I1 ...`, the K elements where the field's index (computeFaceIndex of
// a vertex field, computeVertexIndex of a face field) is not zero, and
// the index there. Every double is written as its bit pattern (a decimal
// int64), so the values are exactly geometry-central's.
//
// The smoothest fields are eigenvectors, determined up to a global
// rotation only. geometry-central's computeSmoothest*DirectionField take 50
// steps of inverse iteration, which leaves them far from converged on most
// of these meshes (the two smallest eigenvalues are within 2 to 30% of
// each other), so this driver computes them as those functions do but with
// 4000 steps (smoothestVertexField, smoothestFaceField: the energies are
// geometry-central's, copied from its anonymous namespace). On
// regular_torus the face field for NSYM 4 has a double smallest eigenvalue
// (the torus's symmetry), so any field of its eigenspace is smoothest.

#include "geometrycentral/surface/direction_fields.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/vertex_position_geometry.h"
#include "geometrycentral/numerical/linear_solvers.h"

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

// === The smoothest fields, converged (direction_fields.cpp)

static const size_t ITERATIONS = 4000;

static SparseMatrix<std::complex<double>> computeVertexConnectionLaplacian(IntrinsicGeometryInterface& geometry,
                                                                           int nSym) {
  SurfaceMesh& mesh = geometry.mesh;
  geometry.requireVertexIndices();
  geometry.requireEdgeCotanWeights();
  geometry.requireTransportVectorsAlongHalfedge();
  std::vector<Eigen::Triplet<std::complex<double>>> triplets;
  for (Halfedge he : mesh.halfedges()) {
    size_t iTail = geometry.vertexIndices[he.vertex()];
    size_t iTip = geometry.vertexIndices[he.next().vertex()];
    Vector2 rot = geometry.transportVectorsAlongHalfedge[he.twin()].pow(nSym);
    double weight = geometry.edgeCotanWeights[he.edge()];
    triplets.emplace_back(iTail, iTail, weight);
    triplets.emplace_back(iTail, iTip, -weight * rot);
  }
  Eigen::SparseMatrix<std::complex<double>> L(mesh.nVertices(), mesh.nVertices());
  L.setFromTriplets(triplets.begin(), triplets.end());
  Eigen::SparseMatrix<std::complex<double>> eye(mesh.nVertices(), mesh.nVertices());
  eye.setIdentity();
  L += 1e-9 * eye;
  return L;
}

static SparseMatrix<std::complex<double>> computeFaceConnectionLaplacian(IntrinsicGeometryInterface& geometry,
                                                                         int nSym) {
  SurfaceMesh& mesh = geometry.mesh;
  geometry.requireFaceIndices();
  geometry.requireTransportVectorsAcrossHalfedge();
  std::vector<Eigen::Triplet<std::complex<double>>> triplets;
  for (Face f : mesh.faces()) {
    size_t i = geometry.faceIndices[f];
    std::complex<double> weightDiagSum = 0;
    for (Halfedge he : f.adjacentHalfedges()) {
      if (he.twin().isInterior()) {
        size_t j = geometry.faceIndices[he.twin().face()];
        Vector2 rot = geometry.transportVectorsAcrossHalfedge[he.twin()].pow(nSym);
        double weight = 1;
        triplets.emplace_back(i, j, -weight * rot);
        weightDiagSum += weight;
      }
    }
    triplets.emplace_back(i, i, weightDiagSum + 1e-9);
  }
  Eigen::SparseMatrix<std::complex<double>> L(mesh.nFaces(), mesh.nFaces());
  L.setFromTriplets(triplets.begin(), triplets.end());
  return L;
}

static VertexData<Vector2> smoothestVertexField(IntrinsicGeometryInterface& geometry, int nSym) {
  SurfaceMesh& mesh = geometry.mesh;
  geometry.requireVertexIndices();
  geometry.requireVertexGalerkinMassMatrix();
  SparseMatrix<std::complex<double>> massMatrix = geometry.vertexGalerkinMassMatrix.cast<std::complex<double>>();
  SparseMatrix<std::complex<double>> energyMatrix = computeVertexConnectionLaplacian(geometry, nSym);
  Vector<std::complex<double>> solution = smallestEigenvectorSquare(energyMatrix, massMatrix, ITERATIONS);
  VertexData<Vector2> toReturn(mesh);
  for (Vertex v : mesh.vertices()) {
    toReturn[v] = Vector2::fromComplex(solution(geometry.vertexIndices[v]));
    toReturn[v] = unit(toReturn[v]);
  }
  return toReturn;
}

static FaceData<Vector2> smoothestFaceField(IntrinsicGeometryInterface& geometry, int nSym) {
  SurfaceMesh& mesh = geometry.mesh;
  geometry.requireFaceIndices();
  geometry.requireFaceGalerkinMassMatrix();
  SparseMatrix<std::complex<double>> massMatrix = geometry.faceGalerkinMassMatrix.cast<std::complex<double>>();
  SparseMatrix<std::complex<double>> energyMatrix = computeFaceConnectionLaplacian(geometry, nSym);
  Vector<std::complex<double>> solution = smallestEigenvectorSquare(energyMatrix, massMatrix, ITERATIONS);
  FaceData<Vector2> toReturn(mesh);
  for (Face f : mesh.faces()) {
    toReturn[f] = Vector2::fromComplex(solution(geometry.faceIndices[f]));
    toReturn[f] = unit(toReturn[f]);
  }
  return toReturn;
}

// === Output

template <typename E, typename Range>
static void putVecs(Range elements, const MeshData<E, Vector2>& d) {
  std::vector<Vector2> xs;
  size_t k = 0;
  for (E e : elements)
    if (k++ % STRIDE == 0) xs.push_back(d[e]);
  std::printf("vecs %zu %zu", STRIDE, xs.size());
  for (Vector2 x : xs) putBits(x.x), putBits(x.y);
  std::printf("\n");
}

template <typename E, typename Range>
static void putIndex(Range elements, const MeshData<E, int>& d) {
  std::vector<std::pair<size_t, int>> xs;
  size_t k = 0;
  for (E e : elements) {
    if (d[e] != 0) xs.emplace_back(k, d[e]);
    k++;
  }
  std::printf("index %zu", xs.size());
  for (auto x : xs) std::printf(" %zu %d", x.first, x.second);
  std::printf("\n");
}

template <typename F>
static void emitVertexField(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, const char* kind, int nSym,
                            F compute) {
  std::printf("field %s_vertex %d\n", kind, nSym);
  VertexData<Vector2> field;
  try {
    field = compute(geom, nSym);
  } catch (const std::exception&) {
    std::printf("threw\n");
    return;
  }
  putVecs(mesh.vertices(), field);
  putIndex(mesh.faces(), computeFaceIndex(geom, field, nSym));
}

template <typename F>
static void emitFaceField(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, const char* kind, int nSym,
                          F compute) {
  std::printf("field %s_face %d\n", kind, nSym);
  FaceData<Vector2> field;
  try {
    field = compute(geom, nSym);
  } catch (const std::exception&) {
    std::printf("threw\n");
    return;
  }
  putVecs(mesh.faces(), field);
  putIndex(mesh.vertices(), computeVertexIndex(geom, field, nSym));
}

static void emitAll(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, size_t stride) {
  STRIDE = stride;
  for (int n : {1, 2, 4}) {
    emitVertexField(mesh, geom, "smoothest", n,
                    [](VertexPositionGeometry& g, int k) { return smoothestVertexField(g, k); });
    emitFaceField(mesh, geom, "smoothest", n,
                  [](VertexPositionGeometry& g, int k) { return smoothestFaceField(g, k); });
    emitVertexField(mesh, geom, "boundary", n, [](VertexPositionGeometry& g, int k) {
      return computeSmoothestBoundaryAlignedVertexDirectionField(g, k);
    });
    emitFaceField(mesh, geom, "boundary", n, [](VertexPositionGeometry& g, int k) {
      return computeSmoothestBoundaryAlignedFaceDirectionField(g, k);
    });
  }
  for (int n : {2, 4, 3}) {
    emitVertexField(mesh, geom, "curvature", n,
                    [](VertexPositionGeometry& g, int k) { return computeCurvatureAlignedVertexDirectionField(g, k); });
    emitFaceField(mesh, geom, "curvature", n,
                  [](VertexPositionGeometry& g, int k) { return computeCurvatureAlignedFaceDirectionField(g, k); });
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
