// Reference values for tests/test_point_cloud.mojo: geometry-central's
// point clouds (neighbors, normals, tangent frames and transport, local
// triangulations, the tufted Laplacian, connection Laplacian, gradient,
// and PointCloudHeatSolver), the tufted Laplacian of triangle soups,
// uniform sampling of a mesh, and Poisson disk sampling.
// Build and run with `pixi run -e ref ref-data point_cloud` (from the
// repository root, which has tests/meshes/).
//
// Output records:
//
//   cloud NAME N K                    a point cloud of N points, K neighbors
//   positions X0 Y0 Z0 X1 ...
//   neighbors I00 I01 ... I0K I10 ... (each point's K neighbors, in order)
//   normals X0 Y0 Z0 ...              (geometry-central's computed normals)
//   basis BX0 BY0 BZ0 CX0 CY0 CZ0 ... (each point's tangent basis)
//   coords S X Y ...                  (K tangent coordinates per point, of
//                                      points 0, S, 2S, ...)
//   transport S X Y ...               (K rotations per point, likewise)
//   localtri H C0 A B C ... C1 ...    (H the heuristic flag; per point its
//                                      count of triangles, then each)
//   m NAME STRIDE ROWS COLS N R C V ...  (a real matrix's entries in rows
//                                      0, STRIDE, ...; complex: `c`, with
//                                      R C RE IM)
//   distance K S0 ... -> vals V0 ...
//   extend K S0 X0 ... -> vals ...
//   transport1 K S0 X0 Y0 ... -> vecs X0 Y0 ...
//   logmap S -> vecs ...
//   signed CONSTRAINT SOFT PRESERVE NC (L P0 P1 ...)... -> vals ...
//   end
//
// Everything after `normals` is computed on a PointPositionNormalGeometry
// whose normals are geometry-central's, each negated if its largest
// component (the first of equal ones) is negative: the port fixes the
// normal's sign that way, where geometry-central's comes from Eigen's SVD.
// `signed` queries run a corrected copy of computeSignedDistance (the
// port's fixes: curve normals summed at nodes, every node held by the soft
// zero-set constraint, MULTIPLE and untouched components grounded and
// shifted); the others are geometry-central's own.
//
//   soup NAME FACTOR                  geometry-central's buildTuftedLaplacian
//   faces F A B C ...
//   positions X0 Y0 Z0 ...
//   m L ... / m M ...                 its two matrices
//   end
//
//   sample NAME SEED N                a copy of uniformlySamplePointsOnSurface
//   pts F B0 B1 B2 X Y Z ...           with std::mt19937 seeded SEED
//   end
//
//   cloudfile PATH TYPE N             the first cloud (cube), written by
//                                     writePointCloud to an ostream; the
//                                     istream reader read the same points
//
//   poisson NAME SEED R K AVOID       a corrected copy of PoissonDiskSampler
//   faces ... / positions ...          (the mesh; AVOID: 0 none, 1 3D, 2
//   avoid KIND IDX ... RADIUS           geodesic), geometry-central's global
//   pts T I C0 C1 C2 X Y Z ...          generator seeded SEED; each sample's
//   end                                 type (v, e, f), element, coordinates
//
// Every double is written as its bit pattern (a decimal int64).

#include "geometrycentral/numerical/linear_algebra_utilities.h"
#include "geometrycentral/numerical/linear_solvers.h"
#include "geometrycentral/pointcloud/point_cloud.h"
#include "geometrycentral/pointcloud/point_cloud_heat_solver.h"
#include "geometrycentral/pointcloud/point_cloud_io.h"
#include "geometrycentral/pointcloud/point_position_geometry.h"
#include "geometrycentral/pointcloud/point_position_normal_geometry.h"
#include "geometrycentral/pointcloud/local_triangulation.h"
#include "geometrycentral/surface/heat_method_distance.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/surface_mesh_factories.h"
#include "geometrycentral/surface/trace_geodesic.h"
#include "geometrycentral/surface/tufted_laplacian.h"
#include "geometrycentral/surface/vertex_position_geometry.h"
#include "geometrycentral/utilities/utilities.h"

#include <Eigen/SparseLU>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <map>
#include <stdexcept>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;
using namespace geometrycentral::pointcloud;

static void putBits(double x) {
  int64_t b;
  std::memcpy(&b, &x, 8);
  std::printf(" %lld", (long long)b);
}

static Vector3 canon(Vector3 n) {
  int big = 0;
  for (int c = 1; c < 3; c++)
    if (std::fabs(n[c]) > std::fabs(n[big])) big = c;
  return n[big] < 0 ? -n : n;
}

static void putMatrix(const char* name, SparseMatrix<double> m, size_t stride) {
  m.makeCompressed();
  Eigen::SparseMatrix<double, Eigen::RowMajor> r = m;
  std::vector<std::tuple<long, long, double>> es;
  for (long i = 0; i < r.outerSize(); i += stride)
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(r, i); it; ++it)
      es.emplace_back(it.row(), it.col(), it.value());
  std::printf("m %s %zu %ld %ld %zu", name, stride, (long)m.rows(), (long)m.cols(), es.size());
  for (auto& e : es) {
    std::printf(" %ld %ld", std::get<0>(e), std::get<1>(e));
    putBits(std::get<2>(e));
  }
  std::printf("\n");
}

static void putComplexMatrix(const char* name, SparseMatrix<std::complex<double>> m, size_t stride) {
  m.makeCompressed();
  Eigen::SparseMatrix<std::complex<double>, Eigen::RowMajor> r = m;
  std::vector<std::tuple<long, long, std::complex<double>>> es;
  for (long i = 0; i < r.outerSize(); i += stride)
    for (Eigen::SparseMatrix<std::complex<double>, Eigen::RowMajor>::InnerIterator it(r, i); it; ++it)
      es.emplace_back(it.row(), it.col(), it.value());
  std::printf("c %s %zu %ld %ld %zu", name, stride, (long)m.rows(), (long)m.cols(), es.size());
  for (auto& e : es) {
    std::printf(" %ld %ld", std::get<0>(e), std::get<1>(e));
    putBits(std::get<2>(e).real());
    putBits(std::get<2>(e).imag());
  }
  std::printf("\n");
}

static void putVals(const PointData<double>& d, size_t n) {
  std::printf(" -> vals");
  for (size_t i = 0; i < n; i++) putBits(d[i]);
  std::printf("\n");
}

static void putVecs(const PointData<Vector2>& d, size_t n) {
  std::printf(" -> vecs");
  for (size_t i = 0; i < n; i++) putBits(d[i].x), putBits(d[i].y);
  std::printf("\n");
}

// ===========================================================================
// The corrected signed distance (see the header)
// ===========================================================================

static Vector<double> groundedSolve(SparseMatrix<double> L, SparseMatrix<double> A, const Vector<double>& rhs,
                                    double soft, bool pins) {
  size_t n = L.rows();
  std::vector<size_t> parent(n);
  for (size_t i = 0; i < n; i++) parent[i] = i;
  std::function<size_t(size_t)> find = [&](size_t x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
  };
  for (int k = 0; k < L.outerSize(); ++k)
    for (SparseMatrix<double>::InnerIterator it(L, k); it; ++it)
      if (it.row() != it.col() && it.value() != 0.) {
        size_t a = find(it.row()), b = find(it.col());
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
      }
  std::vector<char> pinned(n, false);
  if (pins)
    for (int k = 0; k < A.outerSize(); ++k)
      for (SparseMatrix<double>::InnerIterator it(A, k); it; ++it) pinned[find(it.col())] = true;
  std::vector<char> grounded(n, false), seen(n, false);
  std::vector<double> sums(n, 0.);
  std::vector<size_t> counts(n, 0);
  for (size_t i = 0; i < n; i++) {
    size_t r = find(i);
    sums[r] += rhs[i];
    counts[r]++;
    if (!pinned[r] && !seen[r]) seen[r] = true, grounded[i] = true;
  }
  std::vector<long> keepOf(n, -1);
  std::vector<size_t> keep;
  for (size_t i = 0; i < n; i++)
    if (!grounded[i]) keepOf[i] = keep.size(), keep.push_back(i);
  size_t nk = keep.size(), m = A.rows();
  Vector<double> b(nk);
  for (size_t k = 0; k < nk; k++) {
    size_t r = find(keep[k]);
    b[k] = rhs[keep[k]] - (pinned[r] ? 0. : sums[r] / counts[r]);
  }
  std::vector<Eigen::Triplet<double>> tl, ta;
  for (int k = 0; k < L.outerSize(); ++k)
    for (SparseMatrix<double>::InnerIterator it(L, k); it; ++it)
      if (keepOf[it.row()] >= 0 && keepOf[it.col()] >= 0) tl.emplace_back(keepOf[it.row()], keepOf[it.col()], it.value());
  for (int k = 0; k < A.outerSize(); ++k)
    for (SparseMatrix<double>::InnerIterator it(A, k); it; ++it)
      if (keepOf[it.col()] >= 0) ta.emplace_back(it.row(), keepOf[it.col()], it.value());
  SparseMatrix<double> Lk(nk, nk), Ak(m, nk);
  Lk.setFromTriplets(tl.begin(), tl.end());
  Ak.setFromTriplets(ta.begin(), ta.end());
  Vector<double> sol;
  if (soft >= 0) {
    SparseMatrix<double> lhs = Lk + soft * Ak.transpose() * Ak;
    sol = solvePositiveDefinite(lhs, b);
  } else if (m == 0) {
    sol = solvePositiveDefinite(Lk, b);
  } else {
    SparseMatrix<double> Z(m, m);
    SparseMatrix<double> top = horizontalStack<double>({Lk, Ak.transpose()});
    SparseMatrix<double> bot = horizontalStack<double>({Ak, Z});
    SparseMatrix<double> lhs = verticalStack<double>({top, bot});
    Vector<double> full = Vector<double>::Zero(nk + m);
    full.head(nk) = b;
    sol = solveSquare(lhs, full).head(nk);
  }
  Vector<double> phi = Vector<double>::Zero(n);
  for (size_t k = 0; k < nk; k++) phi[keep[k]] = sol[k];
  return phi;
}

static void shiftToCurves(Vector<double>& phi, PointPositionGeometry& geom,
                          const std::vector<std::vector<Point>>& curves) {
  double shift = 0., total = 0.;
  for (const auto& curve : curves)
    for (size_t i = 0; i + 1 < curve.size(); i++) {
      double length = (geom.positions[curve[i + 1]] - geom.positions[curve[i]]).norm();
      shift += length * 0.5 * (phi[curve[i].getIndex()] + phi[curve[i + 1].getIndex()]);
      total += length;
    }
  if (!(total > 0)) return;
  shift /= total;
  phi -= shift * Vector<double>::Ones(phi.size());
}

static PointData<double> signedDistance(PointCloud& cloud, PointPositionGeometry& geom, double tCoef,
                                        const std::vector<std::vector<Point>>& curves,
                                        const PointData<Vector3>& cloudNormals, const SignedHeatOptions& options) {
  size_t N = cloud.nPoints();
  geom.requireTuftedTriangulation();
  geom.tuftedGeom->requireEdgeLengths();
  double mean = 0.;
  for (Edge e : geom.tuftedMesh->edges()) mean += geom.tuftedGeom->edgeLengths[e];
  mean /= geom.tuftedMesh->nEdges();
  double shortTime = tCoef * mean * mean;
  geom.requireConnectionLaplacian();
  geom.tuftedGeom->requireVertexLumpedMassMatrix();
  SparseMatrix<double> vectorOp =
      complexToReal(geom.tuftedGeom->vertexLumpedMassMatrix.cast<std::complex<double>>().eval()) +
      shortTime * geom.connectionLaplacian;

  geom.requireTangentBasis();
  Vector<double> X0 = Vector<double>::Zero(2 * N);
  std::vector<Eigen::Triplet<double>> triplets;
  std::vector<long> curveIndices(N, -1);
  size_t nConstraints = 0;
  for (const auto& curve : curves) {
    for (size_t i = 0; i + 1 < curve.size(); i++) {
      Point vA = curve[i], vB = curve[i + 1];
      Vector3 segment = 0.5 * (geom.positions[vB] - geom.positions[vA]);
      for (int end = 0; end < 2; end++) {
        Point v = end == 0 ? vA : vB;
        Vector3 normal = cloudNormals[v].normalize();
        Vector3 bx = geom.tangentBasis[v][0], by = geom.tangentBasis[v][1];
        Vector3 tangent = dot(bx, segment) * bx + dot(by, segment) * by;
        Vector3 inPlane = cross(normal, tangent);
        size_t k = v.getIndex();
        X0[2 * k] += dot(bx, inPlane); // the port sums; geometry-central assigns
        X0[2 * k + 1] += dot(by, inPlane);
        if (options.preserveSourceNormals) {
          if (curveIndices[k] < 0) curveIndices[k] = nConstraints++;
          triplets.emplace_back(curveIndices[k], 2 * k, dot(bx, tangent));
          triplets.emplace_back(curveIndices[k], 2 * k + 1, dot(by, tangent));
        }
      }
    }
  }
  Vector<double> Xt;
  if (!options.preserveSourceNormals || nConstraints == 0) {
    PositiveDefiniteSolver<double> solver(vectorOp);
    Xt = solver.solve(X0);
  } else {
    SparseMatrix<double> C(nConstraints, 2 * N);
    C.setFromTriplets(triplets.begin(), triplets.end());
    SparseMatrix<double> Z(nConstraints, nConstraints);
    SparseMatrix<double> top = horizontalStack<double>({vectorOp, C.transpose()});
    SparseMatrix<double> bot = horizontalStack<double>({C, Z});
    SparseMatrix<double> lhs = verticalStack<double>({top, bot});
    Vector<double> rhs = Vector<double>::Zero(2 * N + nConstraints);
    rhs.head(2 * N) = X0;
    Xt = solveSquare(lhs, rhs).head(2 * N);
  }

  geom.tuftedGeom->requireHalfedgeCotanWeights();
  geom.tuftedGeom->requireVertexIndices();
  Vector<double> div = Vector<double>::Zero(N);
  for (Face f : geom.tuftedMesh->faces()) {
    Vector3 grad{0, 0, 0};
    for (Vertex v : f.adjacentVertices()) {
      size_t k = geom.tuftedGeom->vertexIndices[v];
      grad += Xt[2 * k] * geom.tangentBasis[k][0] + Xt[2 * k + 1] * geom.tangentBasis[k][1];
    }
    if (!(norm2(grad) > 0.)) continue;
    grad = grad.normalize();
    for (Halfedge he : f.adjacentHalfedges()) {
      double cot = geom.tuftedGeom->halfedgeCotanWeights[he];
      size_t a = geom.tuftedGeom->vertexIndices[he.tailVertex()];
      size_t b = geom.tuftedGeom->vertexIndices[he.tipVertex()];
      double val = cot * dot(geom.positions[b] - geom.positions[a], grad);
      div[a] += val;
      div[b] -= val;
    }
  }
  geom.tuftedGeom->requireCotanLaplacian();
  SparseMatrix<double> L = geom.tuftedGeom->cotanLaplacian;

  Vector<double> phi;
  bool multiple = options.levelSetConstraint == LevelSetConstraint::Multiple;
  if (options.levelSetConstraint == LevelSetConstraint::None) {
    SparseMatrix<double> Ls = L + 1e-6 * identityMatrix<double>(N);
    PositiveDefiniteSolver<double> poisson(Ls);
    phi = poisson.solve(div);
    shiftToCurves(phi, geom, curves);
  } else if (options.levelSetConstraint == LevelSetConstraint::ZeroSet && options.softLevelSetWeight < 0) {
    Vector<bool> setA = Vector<bool>::Ones(N);
    for (const auto& curve : curves)
      for (Point p : curve) setA[p.getIndex()] = false;
    size_t nB = N - setA.cast<size_t>().sum();
    BlockDecompositionResult<double> decomp = blockDecomposeSquare(L, setA, true);
    Vector<double> rhsA, rhsB;
    decomposeVector(decomp, div, rhsA, rhsB);
    shiftDiagonal(decomp.AA, 1e-8);
    PositiveDefiniteSolver<double> solver(decomp.AA);
    Vector<double> resA = solver.solve(rhsA);
    phi = reassembleVector(decomp, resA, Vector<double>::Zero(nB).eval());
  } else {
    std::vector<Eigen::Triplet<double>> ta;
    size_t m = 0;
    for (const auto& curve : curves) {
      size_t nNodes = curve.size();
      if (nNodes == 0) continue;
      bool closed = nNodes > 1 && curve[0] == curve[nNodes - 1];
      size_t upper = closed ? nNodes - 1 : nNodes;
      for (size_t i = multiple ? 1 : 0; i < upper; i++) {
        ta.emplace_back(m, curve[i].getIndex(), multiple ? -1. : 1.);
        if (multiple) ta.emplace_back(m, curve[0].getIndex(), 1.);
        m++;
      }
    }
    SparseMatrix<double> A(m, N);
    A.setFromTriplets(ta.begin(), ta.end());
    phi = groundedSolve(L, A, div, options.softLevelSetWeight, !multiple);
    if (multiple) shiftToCurves(phi, geom, curves);
  }
  return PointData<double>(cloud, phi);
}

// ===========================================================================
// Clouds
// ===========================================================================

static std::mt19937 gen(20261206);
static double unif() { return std::uniform_real_distribution<double>(0., 1.)(gen); }

static void runCloud(const std::string& name, const std::vector<Vector3>& pts, size_t stride) {
  size_t N = pts.size();
  PointCloud cloud(N);
  PointData<Vector3> pos(cloud);
  for (size_t i = 0; i < N; i++) pos[i] = pts[i];
  PointPositionGeometry raw(cloud, pos);
  size_t K = raw.kNeighborSize;
  std::printf("cloud %s %zu %zu\n", name.c_str(), N, K);
  std::printf("positions");
  for (size_t i = 0; i < N; i++) putBits(pts[i].x), putBits(pts[i].y), putBits(pts[i].z);
  std::printf("\n");
  raw.requireNeighbors();
  std::printf("neighbors");
  for (size_t i = 0; i < N; i++)
    for (Point q : raw.neighbors->neighbors[i]) std::printf(" %zu", q.getIndex());
  std::printf("\n");
  raw.requireNormals();
  std::printf("normals");
  PointData<Vector3> normals(cloud);
  for (size_t i = 0; i < N; i++) {
    putBits(raw.normals[i].x), putBits(raw.normals[i].y), putBits(raw.normals[i].z);
    normals[i] = canon(raw.normals[i]);
  }
  std::printf("\n");

  PointPositionNormalGeometry geom(cloud, pos, normals);
  geom.requireTangentBasis();
  geom.requireTangentCoordinates();
  geom.requireTangentTransport();
  std::printf("basis");
  for (size_t i = 0; i < N; i++)
    for (int k = 0; k < 2; k++)
      putBits(geom.tangentBasis[i][k].x), putBits(geom.tangentBasis[i][k].y), putBits(geom.tangentBasis[i][k].z);
  std::printf("\ncoords %zu", stride);
  for (size_t i = 0; i < N; i += stride)
    for (Vector2 c : geom.tangentCoordinates[i]) putBits(c.x), putBits(c.y);
  std::printf("\ntransport %zu", stride);
  for (size_t i = 0; i < N; i += stride)
    for (Vector2 c : geom.tangentTransport[i]) putBits(c.x), putBits(c.y);
  std::printf("\n");
  for (int h = 1; h >= 0; h--) {
    PointData<std::vector<std::array<Point, 3>>> tris = buildLocalTriangulations(cloud, geom, h);
    std::printf("localtri %d", h);
    for (size_t i = 0; i < N; i++) {
      std::printf(" %zu", tris[i].size());
      for (auto& t : tris[i]) std::printf(" %zu %zu %zu", t[0].getIndex(), t[1].getIndex(), t[2].getIndex());
    }
    std::printf("\n");
  }
  geom.requireLaplacian();
  geom.requireConnectionLaplacian();
  geom.requireGradient();
  putMatrix("laplacian", geom.laplacian, stride);
  putMatrix("connection_laplacian", geom.connectionLaplacian, 2 * stride);
  putComplexMatrix("gradient", geom.gradient, stride);

  PointCloudHeatSolver solver(cloud, geom);
  std::vector<size_t> S{7, 12, 13};
  {
    std::printf("distance 1 7");
    putVals(solver.computeDistance(cloud.point(7)), N);
    std::printf("distance 3 7 12 13");
    putVals(solver.computeDistance(std::vector<Point>{cloud.point(7), cloud.point(12), cloud.point(13)}), N);
  }
  {
    std::vector<double> X{1., -12., 8.};
    std::vector<std::tuple<Point, double>> src;
    std::printf("extend 3");
    for (int i = 0; i < 3; i++) {
      src.emplace_back(cloud.point(S[i]), X[i]);
      std::printf(" %zu", S[i]);
      putBits(X[i]);
    }
    putVals(solver.extendScalars(src), N);
  }
  {
    std::printf("transport1 1 7");
    putBits(1.), putBits(0.);
    putVecs(solver.transportTangentVector(cloud.point(7), Vector2{1., 0.}), N);
    std::vector<Vector2> V{{1., 0.}, {2., 2.}, {0., 4.}};
    std::vector<std::tuple<Point, Vector2>> src;
    std::printf("transport1 3");
    for (int i = 0; i < 3; i++) {
      src.emplace_back(cloud.point(S[i]), V[i]);
      std::printf(" %zu", S[i]);
      putBits(V[i].x), putBits(V[i].y);
    }
    putVecs(solver.transportTangentVectors(src), N);
  }
  {
    std::printf("logmap 7");
    putVecs(solver.computeLogMap(cloud.point(7)), N);
  }
  {
    // a closed loop through 8 of point 7's neighbors, by angle around it,
    // and an open path through 4 of point 40's
    auto loopAround = [&](size_t c, size_t count, bool closed) {
      std::vector<std::pair<double, size_t>> byAngle;
      for (size_t i = 0; i < count; i++)
        byAngle.emplace_back(geom.tangentCoordinates[c][i + 4].arg(), geom.neighbors->neighbors[c][i + 4].getIndex());
      std::sort(byAngle.begin(), byAngle.end());
      std::vector<Point> curve;
      for (auto& a : byAngle) curve.push_back(cloud.point(a.second));
      if (closed) curve.push_back(curve.front());
      return curve;
    };
    std::vector<std::vector<Point>> curves{loopAround(7, 8, true), loopAround(40, 4, false)};
    struct Opt {
      LevelSetConstraint c;
      double soft;
      bool preserve;
    };
    std::vector<Opt> opts{{LevelSetConstraint::ZeroSet, -1., false}, {LevelSetConstraint::None, -1., false},
                          {LevelSetConstraint::Multiple, -1., false}, {LevelSetConstraint::ZeroSet, 10., false},
                          {LevelSetConstraint::Multiple, 10., false}, {LevelSetConstraint::ZeroSet, -1., true}};
    for (Opt o : opts) {
      SignedHeatOptions options;
      options.levelSetConstraint = o.c;
      options.softLevelSetWeight = o.soft;
      options.preserveSourceNormals = o.preserve;
      std::printf("signed %d", (int)o.c);
      putBits(o.soft);
      std::printf(" %d %zu", (int)o.preserve, curves.size());
      for (auto& c : curves) {
        std::printf(" %zu", c.size());
        for (Point p : c) std::printf(" %zu", p.getIndex());
      }
      putVals(signedDistance(cloud, geom, 1.0, curves, normals, options), N);
    }
  }
  std::printf("end\n");
}

// ===========================================================================
// Soups, sampling, Poisson disk sampling
// ===========================================================================

static void putFacesPositions(const std::vector<std::vector<size_t>>& faces, const std::vector<Vector3>& pos) {
  std::printf("faces %zu", faces.size());
  for (auto& f : faces) std::printf(" %zu %zu %zu", f[0], f[1], f[2]);
  std::printf("\npositions");
  for (auto& p : pos) putBits(p.x), putBits(p.y), putBits(p.z);
  std::printf("\n");
}

static void runSoup(const std::string& name, const std::vector<std::vector<size_t>>& faces,
                    const std::vector<Vector3>& pos, double factor, size_t stride) {
  std::printf("soup %s", name.c_str());
  putBits(factor);
  std::printf("\n");
  putFacesPositions(faces, pos);
  std::unique_ptr<SurfaceMesh> mesh;
  std::unique_ptr<VertexPositionGeometry> geom;
  std::tie(mesh, geom) = makeSurfaceMeshAndGeometry(faces, pos);
  SparseMatrix<double> L, M;
  std::tie(L, M) = buildTuftedLaplacian(*mesh, *geom, factor);
  putMatrix("L", L, stride);
  putMatrix("M", M, stride);
  std::printf("end\n");
}

static void runSample(const std::string& name, ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom,
                      unsigned seed, size_t nPts) {
  // uniformlySamplePointsOnSurface with its generator seeded
  geom.requireFaceAreas();
  std::mt19937 g(seed);
  std::vector<double> areas;
  std::vector<Face> faces;
  for (Face f : mesh.faces()) areas.push_back(geom.faceAreas[f]), faces.push_back(f);
  std::discrete_distribution<size_t> faceDist(areas.begin(), areas.end());
  std::uniform_real_distribution<double> realDist(0., 1.);
  std::printf("sample %s %u %zu\npts", name.c_str(), seed, nPts);
  for (size_t i = 0; i < nPts; i++) {
    Face f = faces[faceDist(g)];
    double r1 = realDist(g);
    double r2 = realDist(g);
    SurfacePoint p(f, Vector3{1. - std::sqrt(r1), std::sqrt(r1) * (1. - r2), std::sqrt(r1) * r2});
    Vector3 x = p.interpolate(geom.vertexPositions);
    std::printf(" %zu", f.getIndex());
    putBits(p.faceCoords.x), putBits(p.faceCoords.y), putBits(p.faceCoords.z);
    putBits(x.x), putBits(x.y), putBits(x.z);
  }
  std::printf("\nend\n");
}

// PoissonDiskSampler with the port's fixes: buckets within two, every point
// kept, 3D avoidance by distance, the grid centered on the bounding box
struct FixedPoisson {
  ManifoldSurfaceMesh& mesh;
  VertexPositionGeometry& geom;
  double r, side;
  Vector3 center;
  std::map<std::array<long long, 3>, std::vector<Vector3>> buckets;
  std::vector<Vector3> avoid;
  double avoidRadius = 0.;

  FixedPoisson(ManifoldSurfaceMesh& m, VertexPositionGeometry& g) : mesh(m), geom(g) {
    Vector3 lo = Vector3::constant(std::numeric_limits<double>::max()), hi = -lo;
    for (Vertex v : mesh.vertices()) lo = componentwiseMin(lo, geom.vertexPositions[v]), hi = componentwiseMax(hi, geom.vertexPositions[v]);
    center = 0.5 * (lo + hi);
  }
  std::array<long long, 3> key(Vector3 p) {
    Vector3 c = (p - center) / side;
    return {(long long)std::floor(c.x), (long long)std::floor(c.y), (long long)std::floor(c.z)};
  }
  void add(Vector3 p) { buckets[key(p)].push_back(p); }
  bool valid(Vector3 q) {
    auto k = key(q);
    for (int i = -2; i <= 2; i++)
      for (int j = -2; j <= 2; j++)
        for (int l = -2; l <= 2; l++) {
          auto it = buckets.find({k[0] + i, k[1] + j, k[2] + l});
          if (it == buckets.end()) continue;
          for (Vector3 p : it->second)
            if ((q - p).norm() < r) return false;
        }
    for (Vector3 a : avoid)
      if ((q - a).norm() < avoidRadius) return false;
    return true;
  }
  std::vector<SurfacePoint> sample(double minDist, int kCandidates, const std::vector<SurfacePoint>& toAvoid,
                                   double minDistAvoidance, bool use3D) {
    r = minDist;
    side = r / std::sqrt(3.);
    avoidRadius = std::max(minDistAvoidance, r);
    for (const SurfacePoint& pt : toAvoid) {
      Vector3 pos = pt.interpolate(geom.vertexPositions);
      if (use3D) {
        avoid.push_back(pos);
        continue;
      }
      add(pos);
      for (double radius = r; radius < minDistAvoidance; radius += r)
        for (double theta = 0.; theta <= 2. * PI; theta += r / radius / 2.)
          add(traceGeodesic(geom, pt, radius * Vector2::fromAngle(theta)).endPoint.interpolate(geom.vertexPositions));
    }
    std::vector<Face> firstFaces;
    FaceData<char> marked(mesh, false);
    for (Face f : mesh.faces()) {
      if (marked[f]) continue;
      marked[f] = true;
      firstFaces.push_back(f);
      std::vector<Face> stack{f};
      while (!stack.empty()) {
        Face g = stack.back();
        stack.pop_back();
        for (Face h : g.adjacentFaces())
          if (!marked[h]) marked[h] = true, stack.push_back(h);
      }
    }
    std::vector<SurfacePoint> samples;
    for (Face f : firstFaces) {
      SurfacePoint x0(f, Vector3{1. / 3., 1. / 3., 1. / 3.});
      std::vector<SurfacePoint> active{x0};
      samples.push_back(x0);
      add(x0.interpolate(geom.vertexPositions));
      while (!active.empty()) {
        size_t idx = randomIndex(active.size());
        SurfacePoint xi = active[idx];
        bool got = false;
        for (int i = 0; i < kCandidates; i++) {
          Vector2 dir = Vector2::fromAngle(randomReal(0., 2. * PI));
          double dist = randomReal(r, 2. * r);
          SurfacePoint c = traceGeodesic(geom, xi, dist * dir).endPoint;
          Vector3 q = c.interpolate(geom.vertexPositions);
          if (valid(q)) {
            samples.push_back(c);
            active.push_back(c);
            add(q);
            got = true;
            break;
          }
        }
        if (got) continue;
        active[idx] = active.back();
        active.pop_back();
      }
    }
    return samples;
  }
};

static void putPoint(const SurfacePoint& p) {
  if (p.type == SurfacePointType::Vertex) {
    std::printf(" v %zu", p.vertex.getIndex());
    putBits(0.), putBits(0.), putBits(0.);
  } else if (p.type == SurfacePointType::Edge) {
    std::printf(" e %zu", p.edge.getIndex());
    putBits(p.tEdge), putBits(0.), putBits(0.);
  } else {
    std::printf(" f %zu", p.face.getIndex());
    putBits(p.faceCoords.x), putBits(p.faceCoords.y), putBits(p.faceCoords.z);
  }
}

struct AvoidSpec {
  char kind; // 'v' or 'f'
  size_t index;
  Vector3 bary;
};

static void runPoisson(const std::string& name, const std::vector<std::vector<size_t>>& faces,
                       const std::vector<Vector3>& pos, unsigned seed, double r, int k,
                       const std::vector<AvoidSpec>& specs, double avoidR, int avoidKind) {
  std::unique_ptr<ManifoldSurfaceMesh> mesh;
  std::unique_ptr<VertexPositionGeometry> geom;
  std::tie(mesh, geom) = makeManifoldSurfaceMeshAndGeometry(faces, pos);
  geom->requireVertexPositions();
  std::vector<SurfacePoint> avoidPts;
  for (const AvoidSpec& a : specs)
    avoidPts.push_back(a.kind == 'v' ? SurfacePoint(mesh->vertex(a.index)) : SurfacePoint(mesh->face(a.index), a.bary));
  std::printf("poisson %s %u", name.c_str(), seed);
  putBits(r);
  std::printf(" %d %d\n", k, avoidKind);
  putFacesPositions(faces, pos);
  std::printf("avoid %zu", avoidPts.size());
  for (auto& p : avoidPts) putPoint(p);
  putBits(avoidR);
  std::printf("\n");
  util_mersenne_twister.seed(seed);
  FixedPoisson sampler(*mesh, *geom);
  std::vector<SurfacePoint> samples = sampler.sample(r, k, avoidPts, avoidR, avoidKind != 2);
  std::printf("pts %zu", samples.size());
  for (auto& s : samples) {
    putPoint(s);
    Vector3 x = s.interpolate(geom->vertexPositions);
    putBits(x.x), putBits(x.y), putBits(x.z);
  }
  std::printf("\nend\n");
}

// ===========================================================================
// Inputs
// ===========================================================================

static std::vector<Vector3> randomCube(size_t n) {
  // geometry-central's point_cloud_test generator: mt19937(42), x, y, z
  std::mt19937 mt(42);
  std::uniform_real_distribution<double> d(0., 1.);
  std::vector<Vector3> out;
  for (size_t i = 0; i < n; i++) {
    double x = d(mt), y = d(mt), z = d(mt);
    out.push_back({x, y, z});
  }
  return out;
}

static Vector3 wavy(double x, double y) {
  return {x, y, 0.1 * std::sin(2. * PI * x) * std::cos(2. * PI * y)};
}

int main(int argc, char** argv) {
  std::string meshes = "tests/meshes/";

  {
    std::vector<Vector3> cube = randomCube(256);
    runCloud("cube", cube, 3);
    // the stream forms of point_cloud_io
    PointCloud cloud(cube.size());
    PointPositionGeometry geom(cloud);
    for (size_t i = 0; i < cube.size(); i++) geom.positions[i] = cube[i];
    for (std::string type : {"ply", "obj"}) {
      std::string path = "tests/data/point_cloud/files/cube." + type;
      {
        std::ofstream out(path, std::ios::binary);
        writePointCloud(cloud, geom, out, type);
      }
      std::ifstream in(path, std::ios::binary);
      std::unique_ptr<PointCloud> backCloud;
      std::unique_ptr<PointPositionGeometry> backGeom;
      std::tie(backCloud, backGeom) = readPointCloud(in, type);
      if (backCloud->nPoints() != cube.size()) throw std::runtime_error("point count");
      // OBJ is written in decimal: equal to 1e-8, as geometry-central's tests ask
      for (size_t i = 0; i < cube.size(); i++)
        if (norm(backGeom->positions[i] - cube[i]) > (type == "ply" ? 0. : 1e-8))
          throw std::runtime_error("read back " + type);
      std::printf("cloudfile %s %s %zu\n", path.c_str(), type.c_str(), cube.size());
    }
  }
  {
    std::vector<Vector3> pts;
    for (int i = 0; i < 300; i++) {
      double u = 2. * PI * unif(), v = 2. * PI * unif();
      pts.push_back({(1. + 0.4 * std::cos(v)) * std::cos(u), (1. + 0.4 * std::cos(v)) * std::sin(u), 0.4 * std::sin(v)});
    }
    runCloud("torus", pts, 3);
  }
  {
    std::vector<Vector3> pts;
    std::normal_distribution<double> nd(0., 1.);
    for (int i = 0; i < 300; i++) {
      double x = nd(gen), y = nd(gen), z = nd(gen);
      pts.push_back(normalize(Vector3{x, y, z}));
    }
    runCloud("sphere", pts, 3);
  }
  {
    std::vector<Vector3> pts;
    for (int i = 0; i < 300; i++) {
      double x = unif(), y = unif();
      pts.push_back(wavy(x, y));
    }
    // ten points repeated 1e-9 away: nearly coincident neighbors, which the
    // degeneracy heuristic pushes out (exact repeats tie in distance from
    // every other point, and nanoflann orders ties by its traversal)
    for (int i = 0; i < 10; i++) {
      double a = unif(), b = unif(), c = unif();
      pts.push_back(pts[20 * i + 3] + 1e-9 * normalize(Vector3{a - .5, b - .5, c - .5}));
    }
    runCloud("wavy_near", pts, 3);
  }

  // === Soups
  {
    // a book: three triangles on edge 0-1, a fourth on 0-2, a bowtie at 2
    std::vector<std::vector<size_t>> f{{0, 1, 2}, {1, 0, 3}, {0, 1, 4}, {2, 0, 5}, {2, 6, 7}};
    std::vector<Vector3> p{{0, 0, 0}, {1, 0, 0}, {.5, 1, 0}, {.5, -1, 0.1}, {.5, .2, 1}, {-.4, .8, -.3}, {1, 2, 0}, {0, 2, .1}};
    runSoup("book", f, p, 0., 1);
    runSoup("book_mollified", f, p, 1e-3, 1);
  }
  {
    // repeated faces, both orientations, and a sliver
    std::vector<std::vector<size_t>> f{{0, 1, 2}, {0, 2, 1}, {0, 1, 2}, {1, 3, 2}, {2, 3, 4}, {3, 1, 4}, {0, 4, 1}};
    std::vector<Vector3> p{{0, 0, 0}, {1, 0, .1}, {0, 1, .2}, {1, 1, 0}, {2, .5, 1e-4}};
    runSoup("repeated", f, p, 1e-5, 1);
  }
  {
    std::unique_ptr<ManifoldSurfaceMesh> mesh;
    std::unique_ptr<VertexPositionGeometry> geom;
    std::tie(mesh, geom) = readManifoldSurfaceMesh(meshes + "bob_small.ply");
    std::vector<std::vector<size_t>> f = mesh->getFaceVertexList();
    std::vector<Vector3> p;
    for (Vertex v : mesh->vertices()) p.push_back(geom->vertexPositions[v]);
    runSoup("bob_small", f, p, 1e-5, 5);
    runSample("bob_small", *mesh, *geom, 7, 300);
    runPoisson("bob_small", f, p, 101, 0.08, 30, {}, 1., 0);
    std::vector<AvoidSpec> av{{'v', 10, {0, 0, 0}}, {'f', 30, {.2, .3, .5}}};
    runPoisson("bob_small_avoid3d", f, p, 102, 0.08, 30, av, 0.2, 1);
    runPoisson("bob_small_avoid", f, p, 103, 0.08, 30, av, 0.2, 2);
  }
  for (double width : {1., 100.}) {
    std::vector<std::vector<size_t>> f{{0, 1, 2}, {0, 2, 3}};
    std::vector<Vector3> p{{0, 0, 0}, {width, 0, 0}, {0, width, 0}, {width, width, 0}};
    runPoisson(width == 1. ? "square" : "square100", f, p, 101, 0.1 * width, 30, {}, 1., 0);
  }
  return 0;
}
