// Reference geometry for tests/test_geometry.mojo: geometry-central's
// VertexPositionGeometry and EdgeLengthGeometry quantities on a few meshes.
// Build and run with `pixi run -e ref ref-data` (from the repository root,
// which has tests/meshes/bob_small.ply).
//
// Output, one record per mesh:
//
//   mesh NAME
//   faces F
//   DEGREE V0 V1 ...                 (F lines)
//   positions N X0 Y0 Z0 X1 ...      (N = 3 * vertices)
//   split E X Y Z                    (mutations, in order: split edge E and
//   flip E                            put the new vertex at (X, Y, Z); flip
//   collapse E                        edge E; collapse edge E)
//   q GEOM.NAME STRIDE N X0 X1 ...   (a quantity, see below)
//   m GEOM.NAME STRIDE ROWS COLS N R0 C0 X0 R1 C1 X1 ...  (an operator)
//   c GEOM.NAME STRIDE ROWS COLS N R0 C0 RE0 IM0 ...      (a complex one)
//   end
//
// GEOM is `vpg` (the VertexPositionGeometry) or `elg` (an
// EdgeLengthGeometry built from the vpg's edge lengths), NAME the Mojo
// accessor's name. The values are the quantity on each live element in
// mesh order (vertices(), halfedges(), corners(), edges(), faces(),
// boundaryLoops()), a Vector2 as 2 values, a Vector3 as 3, a tangent basis
// as 6; a length scale is one value. On the larger meshes only every
// STRIDE-th element (in that order, starting with the first) is written,
// to keep this file small; the quantities are still computed in full.
// Mutations pick edges by index among the live ones, so the Mojo test can
// replay them. Indices are written as doubles, with
// INVALID_IND as -1. An operator (a sparse matrix) is written as its
// stored entries, row by row and by column within a row, each as its row,
// its column (decimal), and its value; only rows divisible by STRIDE are
// written. A complex operator (the connection Laplacians) is written the
// same way with two values per entry, its real and imaginary parts (the
// Mojo test checks its real form against them, which would take twice as
// much room). Every double is written as its bit pattern (a decimal int64),
// so the values are exactly geometry-central's.

#include "geometrycentral/surface/edge_length_geometry.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <array>
#include <complex>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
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

static void push(std::vector<double>& xs, double x) { xs.push_back(x); }
static void push(std::vector<double>& xs, size_t i) { xs.push_back(i == INVALID_IND ? -1.0 : (double)i); }
static void push(std::vector<double>& xs, Vector2 v) { xs.push_back(v.x), xs.push_back(v.y); }
static void push(std::vector<double>& xs, Vector3 v) { xs.push_back(v.x), xs.push_back(v.y), xs.push_back(v.z); }
static void push(std::vector<double>& xs, const std::array<Vector3, 2>& b) { push(xs, b[0]), push(xs, b[1]); }

static size_t STRIDE = 1;

static void putValues(const std::string& name, const std::vector<double>& xs) {
  std::printf("q %s %zu %zu", name.c_str(), STRIDE, xs.size());
  for (double x : xs) putBits(x);
  std::printf("\n");
}

template <typename R, typename D>
static void emitData(const std::string& name, R range, const D& data) {
  std::vector<double> xs;
  size_t k = 0;
  for (auto e : range)
    if (k++ % STRIDE == 0) push(xs, data[e]);
  putValues(name, xs);
}

static void emitScalar(const std::string& name, double x) { putValues(name, {x}); }

static void emitMatrix(const std::string& name, const Eigen::SparseMatrix<double>& A) {
  Eigen::SparseMatrix<double, Eigen::RowMajor> R = A;
  std::vector<long long> rows, cols;
  std::vector<double> xs;
  for (long r = 0; r < R.outerSize(); r += STRIDE)
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(R, r); it; ++it) {
      rows.push_back(r), cols.push_back(it.col()), xs.push_back(it.value());
    }
  std::printf("m %s %zu %ld %ld %zu", name.c_str(), STRIDE, (long)R.rows(), (long)R.cols(), xs.size());
  for (size_t k = 0; k < xs.size(); k++) {
    std::printf(" %lld %lld", rows[k], cols[k]);
    putBits(xs[k]);
  }
  std::printf("\n");
}

static void emitComplexMatrix(const std::string& name, const Eigen::SparseMatrix<std::complex<double>>& A) {
  Eigen::SparseMatrix<std::complex<double>, Eigen::RowMajor> R = A;
  std::vector<long long> rows, cols;
  std::vector<std::complex<double>> xs;
  for (long r = 0; r < R.outerSize(); r += STRIDE)
    for (Eigen::SparseMatrix<std::complex<double>, Eigen::RowMajor>::InnerIterator it(R, r); it; ++it) {
      rows.push_back(r), cols.push_back(it.col()), xs.push_back(it.value());
    }
  std::printf("c %s %zu %ld %ld %zu", name.c_str(), STRIDE, (long)R.rows(), (long)R.cols(), xs.size());
  for (size_t k = 0; k < xs.size(); k++) {
    std::printf(" %lld %lld", rows[k], cols[k]);
    putBits(xs[k].real());
    putBits(xs[k].imag());
  }
  std::printf("\n");
}

// Require a quantity and write it: Q(geometry, prefix, "mojo_name", GcName, gcField, range)
#define Q(G, P, NAME, REQ, FIELD, RANGE)                                                                               \
  do {                                                                                                                 \
    (G).require##REQ();                                                                                                \
    emitData(std::string(P) + "." + NAME, RANGE, (G).FIELD);                                                           \
  } while (0)
#define S(G, P, NAME, REQ, FIELD)                                                                                      \
  do {                                                                                                                 \
    (G).require##REQ();                                                                                                \
    emitScalar(std::string(P) + "." + NAME, (G).FIELD);                                                                \
  } while (0)

#define M(G, P, NAME, REQ, FIELD)                                                                                      \
  do {                                                                                                                 \
    (G).require##REQ();                                                                                                \
    emitMatrix(std::string(P) + "." + NAME, (G).FIELD);                                                                \
  } while (0)

#define MC(G, P, NAME, REQ, FIELD)                                                                                     \
  do {                                                                                                                 \
    (G).require##REQ();                                                                                                \
    emitComplexMatrix(std::string(P) + "." + NAME, (G).FIELD);                                                         \
  } while (0)

// The quantities defined on any polygon mesh (on either geometry).
template <typename G>
static void emitPolygonIntrinsic(G& g, const char* p, ManifoldSurfaceMesh& mesh) {
  Q(g, p, "vertex_indices", VertexIndices, vertexIndices, mesh.vertices());
  Q(g, p, "interior_vertex_indices", InteriorVertexIndices, interiorVertexIndices, mesh.vertices());
  Q(g, p, "edge_indices", EdgeIndices, edgeIndices, mesh.edges());
  Q(g, p, "halfedge_indices", HalfedgeIndices, halfedgeIndices, mesh.halfedges());
  Q(g, p, "corner_indices", CornerIndices, cornerIndices, mesh.corners());
  Q(g, p, "face_indices", FaceIndices, faceIndices, mesh.faces());
  Q(g, p, "boundary_loop_indices", BoundaryLoopIndices, boundaryLoopIndices, mesh.boundaryLoops());
  Q(g, p, "edge_lengths", EdgeLengths, edgeLengths, mesh.edges());
  S(g, p, "mesh_length_scale", MeshLengthScale, meshLengthScale);
}

// The intrinsic quantities that need triangles (on either geometry).
template <typename G>
static void emitTriangleIntrinsic(G& g, const char* p, ManifoldSurfaceMesh& mesh) {
  Q(g, p, "face_areas", FaceAreas, faceAreas, mesh.faces());
  Q(g, p, "vertex_dual_areas", VertexDualAreas, vertexDualAreas, mesh.vertices());
  Q(g, p, "corner_angles", CornerAngles, cornerAngles, mesh.corners());
  Q(g, p, "vertex_angle_sums", VertexAngleSums, vertexAngleSums, mesh.vertices());
  Q(g, p, "corner_scaled_angles", CornerScaledAngles, cornerScaledAngles, mesh.corners());
  Q(g, p, "vertex_gaussian_curvatures", VertexGaussianCurvatures, vertexGaussianCurvatures, mesh.vertices());
  Q(g, p, "face_gaussian_curvatures", FaceGaussianCurvatures, faceGaussianCurvatures, mesh.faces());
  Q(g, p, "halfedge_cotan_weights", HalfedgeCotanWeights, halfedgeCotanWeights, mesh.halfedges());
  Q(g, p, "edge_cotan_weights", EdgeCotanWeights, edgeCotanWeights, mesh.edges());
  S(g, p, "shape_length_scale", ShapeLengthScale, shapeLengthScale);
  Q(g, p, "halfedge_vectors_in_face", HalfedgeVectorsInFace, halfedgeVectorsInFace, mesh.halfedges());
  Q(g, p, "transport_vectors_across_halfedge", TransportVectorsAcrossHalfedge, transportVectorsAcrossHalfedge,
    mesh.halfedges());
  Q(g, p, "halfedge_vectors_in_vertex", HalfedgeVectorsInVertex, halfedgeVectorsInVertex, mesh.halfedges());
  Q(g, p, "transport_vectors_along_halfedge", TransportVectorsAlongHalfedge, transportVectorsAlongHalfedge,
    mesh.halfedges());
  M(g, p, "cotan_laplacian", CotanLaplacian, cotanLaplacian);
  M(g, p, "vertex_lumped_mass_matrix", VertexLumpedMassMatrix, vertexLumpedMassMatrix);
  M(g, p, "vertex_galerkin_mass_matrix", VertexGalerkinMassMatrix, vertexGalerkinMassMatrix);
  M(g, p, "face_galerkin_mass_matrix", FaceGalerkinMassMatrix, faceGalerkinMassMatrix);
  M(g, p, "hodge0", DECOperators, hodge0);
  M(g, p, "hodge0_inverse", DECOperators, hodge0Inverse);
  M(g, p, "hodge1", DECOperators, hodge1);
  M(g, p, "hodge1_inverse", DECOperators, hodge1Inverse);
  M(g, p, "hodge2", DECOperators, hodge2);
  M(g, p, "hodge2_inverse", DECOperators, hodge2Inverse);
  M(g, p, "d0", DECOperators, d0);
  M(g, p, "d1", DECOperators, d1);
  M(g, p, "crouzeix_raviart_laplacian", CrouzeixRaviartLaplacian, crouzeixRaviartLaplacian);
  M(g, p, "crouzeix_raviart_mass_matrix", CrouzeixRaviartMassMatrix, crouzeixRaviartMassMatrix);
}

// The complex operators, on the vpg only: the elg computes them with the same
// code from its own inputs, which are compared above, and they would take a
// third of the file.
static void emitComplexOperators(VertexPositionGeometry& g, const char* p) {
  MC(g, p, "vertex_connection_laplacian", VertexConnectionLaplacian, vertexConnectionLaplacian);
  MC(g, p, "face_connection_laplacian", FaceConnectionLaplacian, faceConnectionLaplacian);
  MC(g, p, "crouzeix_raviart_connection_laplacian", CrouzeixRaviartConnectionLaplacian,
     crouzeixRaviartConnectionLaplacian);
}

static bool hasNaN(const Eigen::SparseMatrix<double>& A) {
  for (int k = 0; k < A.outerSize(); ++k)
    for (Eigen::SparseMatrix<double>::InnerIterator it(A, k); it; ++it)
      if (std::isnan(it.value())) return true;
  return false;
}

// The virtual refinement's weights and points are protected; a member pointer
// taken in a derived class reads them from any geometry.
struct Peek : VertexPositionGeometry {
  static FaceData<Eigen::VectorXd>& weights(VertexPositionGeometry& g) {
    return g.*(&Peek::virtualRefinementAreaWeights);
  }
  static FaceData<Eigen::Vector3d>& points(VertexPositionGeometry& g) {
    return g.*(&Peek::virtualRefinementAreaPoints);
  }
};

// The polygon operators (on any polygons). The weights are written per
// halfedge, each the weight of its tail vertex in its face (0 on boundary
// halfedges), as the Mojo port stores them. The gradient and divergence
// (a third of the file if written for every mesh) only where `gradients`
// is set, which must be a compressed mesh: geometry-central's gradient
// reads vertexPositions[vertexIndices[v]], the wrong vertex when elements
// were deleted. The connection Laplacian only on triangle meshes: on polygons
// geometry-central's drops the couplings across diagonals, and its vertex
// tangent bases are wrong (see the Mojo port's doc strings).
static void emitPolygonOperators(VertexPositionGeometry& g, const char* p, ManifoldSurfaceMesh& mesh,
                                 bool triangles, bool gradients) {
  g.requireSimplePolygonProlongationMatrix(); // computes the weights and points
  HalfedgeData<double> w(mesh, 0.);
  for (Face f : mesh.faces()) {
    size_t i = 0;
    for (Halfedge he : f.adjacentHalfedges()) w[he] = Peek::weights(g)[f][i++];
  }
  FaceData<Vector3> pts(mesh);
  for (Face f : mesh.faces()) {
    const Eigen::Vector3d& x = Peek::points(g)[f];
    pts[f] = Vector3{x[0], x[1], x[2]};
  }
  emitData(std::string(p) + ".virtual_refinement_area_weights", mesh.halfedges(), w);
  emitData(std::string(p) + ".virtual_refinement_area_points", mesh.faces(), pts);
  M(g, p, "simple_polygon_laplacian", SimplePolygonLaplacian, simplePolygonLaplacian);
  // On a degenerate face (the mutated mesh has collinear triangles), a fan
  // triangle's Heron argument is a roundoff of either sign, and its square
  // root NaN or not by chance; the port takes it as 0, so a mass matrix with
  // NaN entries is not written.
  g.requireSimplePolygonVertexGalerkinMassMatrix();
  if (!hasNaN(g.simplePolygonVertexGalerkinMassMatrix))
    emitMatrix(std::string(p) + ".simple_polygon_vertex_galerkin_mass_matrix", g.simplePolygonVertexGalerkinMassMatrix);
  g.requireSimplePolygonVertexLumpedMassMatrix();
  if (!hasNaN(g.simplePolygonVertexLumpedMassMatrix))
    emitMatrix(std::string(p) + ".simple_polygon_vertex_lumped_mass_matrix", g.simplePolygonVertexLumpedMassMatrix);
  M(g, p, "simple_polygon_prolongation_matrix", SimplePolygonProlongationMatrix, simplePolygonProlongationMatrix);
  if (gradients) {
    if (!mesh.isCompressed()) throw std::runtime_error("polygon gradient on a mesh with deleted elements");
    M(g, p, "simple_polygon_gradient_matrix", SimplePolygonGradientMatrix, simplePolygonGradientMatrix);
    M(g, p, "simple_polygon_divergence_matrix", SimplePolygonDivergenceMatrix, simplePolygonDivergenceMatrix);
  }
  if (triangles)
    MC(g, p, "simple_polygon_vertex_connection_laplacian", SimplePolygonVertexConnectionLaplacian,
       simplePolygonVertexConnectionLaplacian);
}

static void emitPositionGeometry(VertexPositionGeometry& g, ManifoldSurfaceMesh& mesh, bool triangles,
                                 bool gradients) {
  const char* p = "vpg";
  emitPolygonIntrinsic(g, p, mesh);
  Q(g, p, "vertex_positions", VertexPositions, vertexPositions, mesh.vertices());
  Q(g, p, "face_centroids", FaceCentroids, faceCentroids, mesh.faces());
  Q(g, p, "face_normals", FaceNormals, faceNormals, mesh.faces());
  Q(g, p, "edge_dihedral_angles", EdgeDihedralAngles, edgeDihedralAngles, mesh.edges());
  if (triangles) {
    emitTriangleIntrinsic(g, p, mesh);
    emitComplexOperators(g, p);
  } else {
    // On polygons: areas, angles, and what they give (geometry-central does
    // not check for triangles here)
    Q(g, p, "face_areas", FaceAreas, faceAreas, mesh.faces());
    S(g, p, "shape_length_scale", ShapeLengthScale, shapeLengthScale);
    Q(g, p, "vertex_dual_areas", VertexDualAreas, vertexDualAreas, mesh.vertices());
    Q(g, p, "corner_angles", CornerAngles, cornerAngles, mesh.corners());
    Q(g, p, "vertex_angle_sums", VertexAngleSums, vertexAngleSums, mesh.vertices());
    Q(g, p, "corner_scaled_angles", CornerScaledAngles, cornerScaledAngles, mesh.corners());
    Q(g, p, "vertex_gaussian_curvatures", VertexGaussianCurvatures, vertexGaussianCurvatures, mesh.vertices());
  }
  Q(g, p, "vertex_normals", VertexNormals, vertexNormals, mesh.vertices());
  Q(g, p, "vertex_mean_curvatures", VertexMeanCurvatures, vertexMeanCurvatures, mesh.vertices());
  Q(g, p, "vertex_min_principal_curvatures", VertexMinPrincipalCurvatures, vertexMinPrincipalCurvatures,
    mesh.vertices());
  Q(g, p, "vertex_max_principal_curvatures", VertexMaxPrincipalCurvatures, vertexMaxPrincipalCurvatures,
    mesh.vertices());
  emitPolygonOperators(g, p, mesh, triangles, gradients);
  if (!triangles) return;
  Q(g, p, "vertex_principal_curvature_directions", VertexPrincipalCurvatureDirections,
    vertexPrincipalCurvatureDirections, mesh.vertices());
  Q(g, p, "face_principal_curvature_directions", FacePrincipalCurvatureDirections, facePrincipalCurvatureDirections,
    mesh.faces());
  Q(g, p, "face_tangent_basis", FaceTangentBasis, faceTangentBasis, mesh.faces());
  Q(g, p, "vertex_tangent_basis", VertexTangentBasis, vertexTangentBasis, mesh.vertices());
  Q(g, p, "vertex_dual_mean_curvature_normals", VertexDualMeanCurvatureNormals, vertexDualMeanCurvatureNormals,
    mesh.vertices());
}

static void putFaces(const Polygons& faces) {
  std::printf("faces %zu\n", faces.size());
  for (const auto& f : faces) {
    std::printf("%zu", f.size());
    for (size_t v : f) std::printf(" %zu", v);
    std::printf("\n");
  }
}

static void putPositions(const std::vector<Vector3>& ps) {
  std::printf("positions %zu", 3 * ps.size());
  for (Vector3 p : ps) putBits(p.x), putBits(p.y), putBits(p.z);
  std::printf("\n");
}

// Splits, flips, and collapses on a triangle mesh, written as they happen
// (only the ones geometry-central performs).
static std::vector<Edge> liveEdges(ManifoldSurfaceMesh& mesh, size_t start, size_t step) {
  std::vector<Edge> es;
  size_t k = 0;
  for (Edge e : mesh.edges())
    if (k++ % step == start) es.push_back(e);
  return es;
}

static void mutate(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom) {
  VertexData<Vector3>& pos = geom.vertexPositions;
  for (Edge e : liveEdges(mesh, 0, 9)) {
    size_t i = e.getIndex();
    Vector3 mid = 0.5 * (pos[e.halfedge().vertex()] + pos[e.halfedge().twin().vertex()]);
    Halfedge he = mesh.splitEdgeTriangular(e);
    pos[he.vertex()] = mid;
    std::printf("split %zu", i);
    putBits(mid.x), putBits(mid.y), putBits(mid.z);
    std::printf("\n");
  }
  for (Edge e : liveEdges(mesh, 1, 6)) {
    size_t i = e.getIndex();
    if (mesh.flip(e)) std::printf("flip %zu\n", i);
  }
  for (Edge e : liveEdges(mesh, 2, 23)) {
    if (e.isDead()) continue; // an earlier collapse removed it
    size_t i = e.getIndex();
    Vertex v;
    try {
      v = mesh.collapseEdgeTriangular(e);
    } catch (const std::exception&) {
      continue;
    }
    if (v != Vertex()) std::printf("collapse %zu\n", i);
  }
  mesh.validateConnectivity();
}

static void emitMesh(const std::string& name, const Polygons& faces, const std::vector<Vector3>& ps, bool withLengths,
                     bool mutated = false, size_t stride = 1, bool gradients = false) {
  STRIDE = stride;
  std::unique_ptr<ManifoldSurfaceMesh> mesh(new ManifoldSurfaceMesh(faces));
  VertexData<Vector3> positions(*mesh);
  for (size_t i = 0; i < mesh->nVertices(); i++) positions[mesh->vertex(i)] = ps[i];
  VertexPositionGeometry geom(*mesh, positions);
  std::printf("mesh %s\n", name.c_str());
  putFaces(faces);
  putPositions(ps);
  if (mutated) {
    mutate(*mesh, geom);
    geom.refreshQuantities();
  }
  bool triangles = mesh->isTriangular();
  emitPositionGeometry(geom, *mesh, triangles, gradients);
  if (withLengths && triangles) {
    geom.requireEdgeLengths();
    EdgeLengthGeometry lengths(*mesh, geom.edgeLengths);
    emitPolygonIntrinsic(lengths, "elg", *mesh);
    emitTriangleIntrinsic(lengths, "elg", *mesh);
  }
  std::printf("end\n");
}

// === Meshes

static Polygons grid(size_t n, size_t m, bool triangles) {
  Polygons f;
  for (size_t i = 0; i + 1 < n; i++)
    for (size_t j = 0; j + 1 < m; j++) {
      size_t a = i * m + j, b = a + 1, c = a + m + 1, d = a + m;
      if (!triangles)
        f.push_back({a, b, c, d});
      else if ((i + j) % 2 == 0)
        f.push_back({a, b, c}), f.push_back({a, c, d});
      else
        f.push_back({a, b, d}), f.push_back({b, c, d});
    }
  return f;
}

static std::vector<Vector3> wavy(size_t n, size_t m) {
  std::vector<Vector3> ps;
  for (size_t i = 0; i < n; i++)
    for (size_t j = 0; j < m; j++) {
      double x = 2.0 * i / (n - 1) + 0.05 * std::sin(3.0 * j + i);
      double y = 1.5 * j / (m - 1) + 0.04 * std::cos(2.0 * i + j);
      double z = 0.3 * std::sin(1.3 * x) * std::cos(0.9 * y) + 0.1 * x * y;
      ps.push_back(Vector3{x, y, z});
    }
  return ps;
}

// A grid of n x m vertices around (and, if `closed`, along) a tube.
static Polygons tube(size_t n, size_t m, bool closed) {
  Polygons f;
  size_t rows = closed ? m : m - 1;
  for (size_t i = 0; i < n; i++)
    for (size_t j = 0; j < rows; j++) {
      size_t a = i * m + j, b = ((i + 1) % n) * m + j, c = ((i + 1) % n) * m + (j + 1) % m, d = i * m + (j + 1) % m;
      f.push_back({a, b, c}), f.push_back({a, c, d});
    }
  return f;
}

int main() {
  const double PI_ = 3.14159265358979323846;

  emitMesh("tet", {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}},
           {{0.0, 0.0, 0.0}, {1.0, 0.1, 0.0}, {0.2, 1.0, 0.1}, {0.3, 0.2, 1.1}}, true, false, 1, true);

  emitMesh("wavy_grid", grid(7, 6, true), wavy(7, 6), true);

  {
    size_t n = 8, m = 5;
    std::vector<Vector3> ps;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++) {
        double u = 2 * PI_ * i / n + 0.05 * std::sin(1.0 * j), v = 2 * PI_ * j / m;
        double R = 1.0 + 0.1 * std::cos(3 * u), r = 0.35;
        ps.push_back(Vector3{(R + r * std::cos(v)) * std::cos(u), (R + r * std::cos(v)) * std::sin(u), r * std::sin(v)});
      }
    emitMesh("torus", tube(n, m, true), ps, true);
  }

  {
    size_t n = 8, m = 4;
    std::vector<Vector3> ps;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++) {
        double u = 2 * PI_ * i / n, z = 0.4 * j;
        double r = 0.5 + 0.1 * z * z;
        ps.push_back(Vector3{r * std::cos(u), r * std::sin(u), z});
      }
    emitMesh("open_tube", tube(n, m, false), ps, true);
  }

  emitMesh("wavy_quads", grid(6, 5, false), wavy(6, 5), false, false, 1, true);

  {
    std::unique_ptr<ManifoldSurfaceMesh> mesh;
    std::unique_ptr<VertexPositionGeometry> geom;
    std::tie(mesh, geom) = readManifoldSurfaceMesh("tests/meshes/bob_small.ply");
    Polygons faces = mesh->getFaceVertexList();
    std::vector<Vector3> ps;
    for (Vertex v : mesh->vertices()) ps.push_back(geom->vertexPositions[v]);
    emitMesh("bob_small", faces, ps, true, false, 5, true);
    emitMesh("bob_small_mutated", faces, ps, false, true, 5);
  }
  return 0;
}
