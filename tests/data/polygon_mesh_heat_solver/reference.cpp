// Reference values for tests/test_polygon_mesh_heat_solver.mojo:
// geometry-central's PolygonMeshHeatSolver (distance, scalar extension,
// vector transport, signed distance) on quad, mixed polygon, and triangle
// meshes. Build and run with `pixi run -e ref ref-data
// polygon_mesh_heat_solver` (from the repository root, which has
// tests/meshes/).
//
// geometry-central is wrong in two places the port fixes, so the driver
// runs a corrected copy of each (see the port's doc string):
//
// - Its polygon connection Laplacian drops the couplings across the
//   diagonals of quads and larger faces. The solver runs on `FixedGeometry`,
//   whose override couples every pair of a face's vertices, as the port's
//   `compute_simple_polygon_vertex_connection_laplacian` does (on triangles
//   the two are the same).
// - Its signed distance's NONE and MULTIPLE solves are singular (the
//   Laplacian's constants). `signedFixed` is its computeSignedDistance with
//   vertex 0 grounded (all the meshes are connected) after removing the
//   right-hand side's mean, and MULTIPLE given one constraint per vertex a
//   curve adds to its level set (a closed curve's last vertex adds none:
//   geometry-central's constraint row for it is zero). geometry-central's
//   own result is written after it (`raw`), or `raw threw`.
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines
//   DEGREE V0 V1 ...                   and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   distance TCOEF K I ...            (computeDistance from K vertices)
//   extend TCOEF K I VALUE ...        (extendScalars)
//   transport TCOEF K I X Y ...       (transportTangentVectors, then
//   bases X1 Y1 Z1 X2 Y2 Z2 ...        geometry-central's tangent basis at
//                                      each source, which the vectors are
//                                      in)
//   signed TCOEF CONSTRAINT C         (computeSignedDistance; C curves,
//   curve K I ...                      each on its own line)
//   end
//
// After each query line (and its curves) comes its result, or `threw`:
// `vals N V0 V1 ...` (scalars at every vertex) or `vec3s N X0 Y0 Z0 ...`
// (each transported vector in 3D, `x e1 + y e2` in geometry-central's
// tangent basis at the vertex, which differs from the port's on
// polygons). CONSTRAINT is `none`, `zero_set`, or `multiple`. Every
// double is written as its bit pattern (a decimal int64), so the values
// are exactly geometry-central's.

#include "geometrycentral/numerical/linear_algebra_utilities.h"
#include "geometrycentral/numerical/linear_solvers.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/polygon_mesh_heat_solver.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <queue>
#include <string>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;

using Polygons = std::vector<std::vector<size_t>>;
using Curves = std::vector<std::vector<Vertex>>;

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

static void putPositions(const std::vector<Vector3>& ps) {
  std::printf("positions %zu", ps.size());
  for (const Vector3& p : ps) putBits(p.x), putBits(p.y), putBits(p.z);
  std::printf("\n");
}

// === The corrected connection Laplacian

static std::complex<double> rotationBetween(VertexPositionGeometry& g, Vertex vi, Vertex vj) {
  Vector3 ni = g.vertexNormals[vi];
  Vector3 nj = g.vertexNormals[vj];
  Vector3 axis = cross(ni, nj);
  Vector3 ei = g.vertexTangentBasis[vi][0];
  Vector3 ej = g.vertexTangentBasis[vj][0];
  Vector3 R_ei = ei;
  if (axis.norm() > 1e-8) {
    double angle = angleInPlane(ni, nj, axis);
    R_ei = ei.rotateAround(axis, angle);
  }
  return std::complex<double>(Vector2::fromAngle(angleInPlane(R_ei, ej, nj)));
}

class FixedGeometry : public VertexPositionGeometry {
public:
  FixedGeometry(SurfaceMesh& mesh_, const VertexData<Vector3>& ps) : VertexPositionGeometry(mesh_, ps) {}

protected:
  // geometry-central's, but with a rotation for every pair of a face's
  // vertices: first along the halfedges (last write wins, as in
  // geometry-central), then across the diagonals of larger faces, where
  // the pair has none yet
  void computeSimplePolygonVertexConnectionLaplacian() override {
    simplePolygonLaplacianQ.ensureHave();
    vertexNormalsQ.ensureHave();
    vertexTangentBasisQ.ensureHave();
    vertexIndicesQ.ensureHave();

    std::map<std::pair<size_t, size_t>, std::complex<double>> rotations;
    auto record = [&](Vertex vi, Vertex vj, bool onlyNew) {
      size_t i = vertexIndices[vi], j = vertexIndices[vj];
      std::pair<size_t, size_t> key = i < j ? std::make_pair(i, j) : std::make_pair(j, i);
      if (onlyNew && rotations.count(key)) return;
      std::complex<double> r = rotationBetween(*this, vi, vj);
      if (i > j) r = std::conj(r);
      rotations[key] = r;
    };
    for (Face f : mesh.faces())
      for (Halfedge he : f.adjacentHalfedges()) record(he.tailVertex(), he.tipVertex(), false);
    for (Face f : mesh.faces()) {
      if (f.isTriangle()) continue;
      std::vector<Vertex> vs;
      for (Vertex v : f.adjacentVertices()) vs.push_back(v);
      size_t n = vs.size();
      for (size_t a = 0; a < n; a++)
        for (size_t b = a + 2; b < n; b++) {
          if (a == 0 && b == n - 1) continue;
          record(vs[a], vs[b], true);
        }
    }

    size_t V = mesh.nVertices();
    const SparseMatrix<double>& L = simplePolygonLaplacian;
    simplePolygonVertexConnectionLaplacian = Eigen::SparseMatrix<std::complex<double>>(V, V);
    std::vector<Eigen::Triplet<std::complex<double>>> triplets;
    for (int k = 0; k < L.outerSize(); ++k) {
      for (SparseMatrix<double>::InnerIterator it(L, k); it; ++it) {
        size_t i = it.row(), j = it.col();
        if (i == j) {
          triplets.emplace_back(i, j, it.value());
          continue;
        }
        bool sgn = i < j;
        std::pair<size_t, size_t> key = sgn ? std::make_pair(i, j) : std::make_pair(j, i);
        if (!rotations.count(key)) throw std::runtime_error("missing rotation");
        std::complex<double> rot = sgn ? rotations[key] : std::conj(rotations[key]);
        triplets.emplace_back(i, j, it.value() * rot);
      }
    }
    simplePolygonVertexConnectionLaplacian.setFromTriplets(triplets.begin(), triplets.end());
  }
};

// === The corrected signed distance

// geometry-central's, with grounded solves
static VertexData<double> signedFixed(ManifoldSurfaceMesh& mesh, FixedGeometry& geom, double tCoef,
                                      const Curves& curves, LevelSetConstraint constraint) {
  geom.requireEdgeLengths();
  double meanEdgeLength = 0.;
  for (Edge e : mesh.edges()) meanEdgeLength += geom.edgeLengths[e];
  meanEdgeLength /= mesh.nEdges();
  double shortTime = tCoef * meanEdgeLength * meanEdgeLength;
  geom.requireSimplePolygonVertexLumpedMassMatrix();
  geom.requireSimplePolygonLaplacian();
  geom.requireSimplePolygonVertexConnectionLaplacian();
  geom.requireVertexIndices();
  geom.requireVertexTangentBasis();
  geom.requireVertexNormals();
  SparseMatrix<double> massMat = geom.simplePolygonVertexLumpedMassMatrix;
  SparseMatrix<double> laplaceMat = geom.simplePolygonLaplacian;

  size_t V = mesh.nVertices();
  Vector<std::complex<double>> X0 = Vector<std::complex<double>>::Zero(V);
  for (const auto& curve : curves) {
    for (size_t i = 0; i + 1 < curve.size(); i++) {
      Vertex vA = curve[i], vB = curve[i + 1];
      size_t vIdxA = geom.vertexIndices[vA], vIdxB = geom.vertexIndices[vB];
      Vector3 tangent = geom.vertexPositions[vB] - geom.vertexPositions[vA];
      Vector3 xAxisA = geom.vertexTangentBasis[vA][0], yAxisA = geom.vertexTangentBasis[vA][1];
      Vector3 xAxisB = geom.vertexTangentBasis[vB][0], yAxisB = geom.vertexTangentBasis[vB][1];
      Vector3 tangentA = dot(xAxisA, tangent) * xAxisA + dot(yAxisA, tangent) * yAxisA;
      Vector3 tangentB = dot(xAxisB, tangent) * xAxisB + dot(yAxisB, tangent) * yAxisB;
      Vector3 normalA = cross(geom.vertexNormals[vA], tangentA);
      Vector3 normalB = cross(geom.vertexNormals[vB], tangentB);
      X0[vIdxA] += std::complex<double>(dot(xAxisA, normalA), dot(yAxisA, normalA));
      X0[vIdxB] += std::complex<double>(dot(xAxisB, normalB), dot(yAxisB, normalB));
    }
  }
  SparseMatrix<std::complex<double>> vectorOp =
      massMat.cast<std::complex<double>>() + shortTime * geom.simplePolygonVertexConnectionLaplacian;
  PositiveDefiniteSolver<std::complex<double>> vectorSolver(vectorOp);
  Vector<std::complex<double>> Xt = vectorSolver.solve(X0);

  Eigen::MatrixXd Yt(V, 3);
  for (size_t i = 0; i < V; i++) {
    Vector3 g = geom.vertexTangentBasis[i][0] * std::real(Xt[i]) + geom.vertexTangentBasis[i][1] * std::imag(Xt[i]);
    g / g.norm(); // as geometry-central: no effect
    for (int j = 0; j < 3; j++) Yt(i, j) = g[j];
  }
  geom.requireFaceIndices();
  geom.requireSimplePolygonDivergenceMatrix();
  geom.requireSimplePolygonProlongationMatrix();
  SparseMatrix<double> D = geom.simplePolygonDivergenceMatrix;
  SparseMatrix<double> P = geom.simplePolygonProlongationMatrix;
  Eigen::MatrixXd PY = P * Yt;
  Vector<double> Y(D.cols());
  int c = 0;
  for (Face f : mesh.faces()) {
    int i = 0;
    size_t fIdx = geom.faceIndices[f];
    Eigen::Vector3d valM = PY.row(V + fIdx);
    for (Halfedge he : f.adjacentHalfedges()) {
      Eigen::Vector3d val1 = PY.row(geom.vertexIndices[he.tailVertex()]);
      Eigen::Vector3d val2 = PY.row(geom.vertexIndices[he.tipVertex()]);
      Eigen::Vector3d avg = (valM + val1 + val2) / 3.;
      avg /= avg.norm();
      for (int j = 0; j < 3; j++) Y[c + 3 * i + j] = avg[j];
      i++;
    }
    c += f.degree() * 3;
  }
  Vector<double> divYt = D * Y;

  auto averageOnCurves = [&](const Vector<double>& u) {
    double shift = 0., totalLength = 0.;
    for (const auto& curve : curves)
      for (size_t i = 0; i + 1 < curve.size(); i++) {
        double length = (geom.vertexPositions[curve[i + 1]] - geom.vertexPositions[curve[i]]).norm();
        shift += 0.5 * length * (u[geom.vertexIndices[curve[i]]] + u[geom.vertexIndices[curve[i + 1]]]);
        totalLength += length;
      }
    return shift / totalLength;
  };
  // grounded at vertex 0, the right-hand side's mean removed
  auto groundedRhs = [&](const Vector<double>& b, size_t n) {
    Vector<double> out = Vector<double>::Zero(n);
    double mean = b.head(V).sum() / V;
    for (size_t i = 1; i < V; i++) out[i] = b[i] - mean;
    return out;
  };

  Vector<double> phi;
  if (constraint == LevelSetConstraint::None) {
    std::vector<Eigen::Triplet<double>> t;
    for (int k = 0; k < laplaceMat.outerSize(); ++k)
      for (SparseMatrix<double>::InnerIterator it(laplaceMat, k); it; ++it)
        if (it.row() != 0 && it.col() != 0) t.emplace_back(it.row(), it.col(), it.value());
    t.emplace_back(0, 0, 1.0);
    SparseMatrix<double> Lg(V, V);
    Lg.setFromTriplets(t.begin(), t.end());
    phi = solvePositiveDefinite(Lg, groundedRhs(divYt, V));
    phi -= averageOnCurves(phi) * Vector<double>::Ones(V);
  } else if (constraint == LevelSetConstraint::ZeroSet) {
    Vector<bool> setAMembership = Vector<bool>::Ones(V);
    for (const auto& curve : curves)
      for (const Vertex& v : curve) setAMembership[geom.vertexIndices[v]] = false;
    int nB = V - setAMembership.cast<int>().sum();
    Vector<double> bcVals = Vector<double>::Zero(nB);
    BlockDecompositionResult<double> decomp = blockDecomposeSquare(laplaceMat, setAMembership, true);
    Vector<double> rhsValsA, rhsValsB;
    decomposeVector(decomp, divYt, rhsValsA, rhsValsB);
    Vector<double> Aresult = solvePositiveDefinite(decomp.AA, rhsValsA);
    phi = reassembleVector(decomp, Aresult, bcVals);
  } else {
    // one row per vertex a curve adds to its level set, by union-find
    std::vector<size_t> parent(V);
    for (size_t i = 0; i < V; i++) parent[i] = i;
    std::function<size_t(size_t)> find = [&](size_t i) { return parent[i] == i ? i : parent[i] = find(parent[i]); };
    std::vector<Eigen::Triplet<double>> t;
    size_t m = 0;
    for (const auto& curve : curves) {
      if (curve.size() < 2) continue;
      size_t v0 = geom.vertexIndices[curve[0]];
      for (size_t i = 1; i < curve.size(); i++) {
        size_t vi = geom.vertexIndices[curve[i]];
        size_t a = find(v0), b = find(vi);
        if (a == b) continue;
        parent[a] = b;
        if (v0 != 0) t.emplace_back(V + m, v0, 1.0), t.emplace_back(v0, V + m, 1.0);
        if (vi != 0) t.emplace_back(V + m, vi, -1.0), t.emplace_back(vi, V + m, -1.0);
        m++;
      }
    }
    for (int k = 0; k < laplaceMat.outerSize(); ++k)
      for (SparseMatrix<double>::InnerIterator it(laplaceMat, k); it; ++it)
        if (it.row() != 0 && it.col() != 0) t.emplace_back(it.row(), it.col(), it.value());
    t.emplace_back(0, 0, 1.0);
    SparseMatrix<double> LHS(V + m, V + m);
    LHS.setFromTriplets(t.begin(), t.end());
    Vector<double> soln = solveSquare(LHS, groundedRhs(divYt, V + m));
    phi = soln.head(V);
    phi -= averageOnCurves(phi) * Vector<double>::Ones(V);
  }
  return VertexData<double>(mesh, phi);
}

// === Queries

static void putVals(ManifoldSurfaceMesh& mesh, const VertexData<double>& d) {
  std::printf("vals %zu", mesh.nVertices());
  for (Vertex v : mesh.vertices()) putBits(d[v]);
  std::printf("\n");
}

static void putVec3s(ManifoldSurfaceMesh& mesh, FixedGeometry& geom, const VertexData<Vector2>& d) {
  geom.requireVertexTangentBasis();
  std::printf("vec3s %zu", mesh.nVertices());
  for (Vertex v : mesh.vertices()) {
    Vector3 x = geom.vertexTangentBasis[v][0] * d[v].x + geom.vertexTangentBasis[v][1] * d[v].y;
    putBits(x.x), putBits(x.y), putBits(x.z);
  }
  std::printf("\n");
}

static void emitDistance(ManifoldSurfaceMesh& mesh, PolygonMeshHeatSolver& solver, double tCoef,
                         const std::vector<size_t>& sources) {
  std::printf("distance");
  putBits(tCoef);
  std::printf(" %zu", sources.size());
  std::vector<Vertex> vs;
  for (size_t i : sources) std::printf(" %zu", i), vs.push_back(mesh.vertex(i));
  std::printf("\n");
  try {
    putVals(mesh, solver.computeDistance(vs));
  } catch (const std::exception&) {
    std::printf("threw\n");
  }
}

static void emitExtend(ManifoldSurfaceMesh& mesh, PolygonMeshHeatSolver& solver, double tCoef,
                       const std::vector<std::pair<size_t, double>>& sources) {
  std::printf("extend");
  putBits(tCoef);
  std::printf(" %zu", sources.size());
  std::vector<std::tuple<Vertex, double>> vs;
  for (const auto& s : sources) {
    std::printf(" %zu", s.first);
    putBits(s.second);
    vs.emplace_back(mesh.vertex(s.first), s.second);
  }
  std::printf("\n");
  try {
    putVals(mesh, solver.extendScalars(vs));
  } catch (const std::exception&) {
    std::printf("threw\n");
  }
}

static void emitTransport(ManifoldSurfaceMesh& mesh, FixedGeometry& geom, PolygonMeshHeatSolver& solver,
                          double tCoef, const std::vector<std::pair<size_t, Vector2>>& sources) {
  std::printf("transport");
  putBits(tCoef);
  std::printf(" %zu", sources.size());
  std::vector<std::tuple<Vertex, Vector2>> vs;
  for (const auto& s : sources) {
    std::printf(" %zu", s.first);
    putBits(s.second.x), putBits(s.second.y);
    vs.emplace_back(mesh.vertex(s.first), s.second);
  }
  std::printf("\n");
  geom.requireVertexTangentBasis();
  std::printf("bases");
  for (const auto& s : sources)
    for (int k = 0; k < 2; k++) {
      Vector3 e = geom.vertexTangentBasis[mesh.vertex(s.first)][k];
      putBits(e.x), putBits(e.y), putBits(e.z);
    }
  std::printf("\n");
  try {
    putVec3s(mesh, geom, solver.transportTangentVectors(vs));
  } catch (const std::exception&) {
    std::printf("threw\n");
  }
}

static void emitSigned(ManifoldSurfaceMesh& mesh, FixedGeometry& geom, PolygonMeshHeatSolver& solver,
                       double tCoef, const Curves& curves, LevelSetConstraint constraint) {
  const char* name = constraint == LevelSetConstraint::None      ? "none"
                     : constraint == LevelSetConstraint::ZeroSet ? "zero_set"
                                                                 : "multiple";
  std::printf("signed");
  putBits(tCoef);
  std::printf(" %s %zu\n", name, curves.size());
  for (const auto& curve : curves) {
    std::printf("curve %zu", curve.size());
    for (Vertex v : curve) std::printf(" %zu", v.getIndex());
    std::printf("\n");
  }
  try {
    putVals(mesh, signedFixed(mesh, geom, tCoef, curves, constraint));
  } catch (const std::exception&) {
    std::printf("threw\n");
  }
  std::printf("raw ");
  try {
    VertexData<double> raw = solver.computeSignedDistance(curves, constraint);
    putVals(mesh, raw);
  } catch (const std::exception&) {
    std::printf("threw\n");
  }
}

// The boundary of the faces whose vertices are all within `rings` edges of
// `center`, counterclockwise around them (a closed curve: the first vertex
// again at the end)
static std::vector<Vertex> ringLoop(ManifoldSurfaceMesh& mesh, size_t center, size_t rings) {
  VertexData<int> depth(mesh, -1);
  std::queue<Vertex> q;
  depth[mesh.vertex(center)] = 0;
  q.push(mesh.vertex(center));
  while (!q.empty()) {
    Vertex v = q.front();
    q.pop();
    for (Vertex w : v.adjacentVertices())
      if (depth[w] < 0) depth[w] = depth[v] + 1, q.push(w);
  }
  FaceData<bool> in(mesh, false);
  for (Face f : mesh.faces()) {
    bool all = true;
    for (Vertex v : f.adjacentVertices())
      if (depth[v] < 0 || depth[v] > (int)rings) all = false;
    in[f] = all;
  }
  auto onBoundary = [&](Halfedge he) {
    return he.isInterior() && in[he.face()] && (!he.twin().isInterior() || !in[he.twin().face()]);
  };
  Halfedge start;
  for (Halfedge he : mesh.halfedges())
    if (onBoundary(he)) {
      start = he;
      break;
    }
  std::vector<Vertex> loop{start.tailVertex()};
  Halfedge he = start;
  do {
    loop.push_back(he.tipVertex());
    Halfedge next = Halfedge();
    for (Halfedge out : he.tipVertex().outgoingHalfedges())
      if (onBoundary(out)) next = out;
    he = next;
  } while (he != start);
  return loop;
}

static void emitAll(ManifoldSurfaceMesh& mesh, FixedGeometry& geom, const std::vector<size_t>& centers) {
  size_t nv = mesh.nVertices();
  {
    double t = 1.0;
    PolygonMeshHeatSolver solver(geom, t);
    emitDistance(mesh, solver, t, {centers[0]});
    emitDistance(mesh, solver, t, {0});
    emitDistance(mesh, solver, t, {nv / 3, nv / 2, centers[1]});
    emitExtend(mesh, solver, t, {{nv / 4, 1.0}, {nv / 2, -2.0}, {2 * nv / 3, 0.5}});
    emitExtend(mesh, solver, t, {{centers[0], 3.0}});
    emitTransport(mesh, geom, solver, t, {{centers[0], Vector2{1.0, 0.0}}});
    emitTransport(mesh, geom, solver, t, {{nv / 3, Vector2{0.3, 0.4}}});
    emitTransport(mesh, geom, solver, t, {{nv / 4, Vector2{0.3, 0.4}}, {2 * nv / 3, Vector2{-0.5, 0.0}}});
    emitTransport(mesh, geom, solver, t, {{nv / 4, Vector2{1.0, 0.0}}, {nv / 2, Vector2{0.0, 2.0}}});

    std::vector<Vertex> loop = ringLoop(mesh, centers[0], 3);
    std::vector<Vertex> other = ringLoop(mesh, centers[1], 2);
    std::vector<Vertex> open(loop.begin(), loop.begin() + loop.size() / 2 + 1);
    std::vector<Vertex> reversed(loop.rbegin(), loop.rend());
    for (LevelSetConstraint c : {LevelSetConstraint::ZeroSet, LevelSetConstraint::None, LevelSetConstraint::Multiple})
      emitSigned(mesh, geom, solver, t, {loop}, c);
    emitSigned(mesh, geom, solver, t, {reversed}, LevelSetConstraint::ZeroSet);
    emitSigned(mesh, geom, solver, t, {loop, other}, LevelSetConstraint::Multiple);
    emitSigned(mesh, geom, solver, t, {loop, other}, LevelSetConstraint::ZeroSet);
    emitSigned(mesh, geom, solver, t, {open}, LevelSetConstraint::None);
    emitSigned(mesh, geom, solver, t, {open}, LevelSetConstraint::ZeroSet);
  }
  {
    double t = 0.5;
    PolygonMeshHeatSolver solver(geom, t);
    emitDistance(mesh, solver, t, {centers[1]});
    emitTransport(mesh, geom, solver, t, {{centers[1], Vector2{0.0, 1.0}}});
    emitSigned(mesh, geom, solver, t, {ringLoop(mesh, centers[0], 3)}, LevelSetConstraint::ZeroSet);
  }
  std::printf("end\n");
}

static void emitGenerated(const char* name, const Polygons& faces, const std::vector<Vector3>& ps,
                          const std::vector<size_t>& centers) {
  std::printf("mesh %s\n", name);
  putFaces(faces);
  putPositions(ps);
  ManifoldSurfaceMesh mesh(faces);
  VertexData<Vector3> pos(mesh);
  for (Vertex v : mesh.vertices()) pos[v] = ps[v.getIndex()];
  FixedGeometry geom(mesh, pos);
  emitAll(mesh, geom, centers);
}

// === Meshes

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

static Polygons quads(size_t n, size_t m) {
  Polygons f;
  for (size_t i = 0; i + 1 < n; i++)
    for (size_t j = 0; j + 1 < m; j++) {
      size_t a = i * m + j;
      f.push_back({a, a + 1, a + m + 1, a + m});
    }
  return f;
}

// Rows of hexagons (two cells), triangles (a cell split), and quads, in turn
static Polygons mixed(size_t n, size_t m) {
  Polygons f;
  for (size_t i = 0; i + 1 < n; i++)
    for (size_t j = 0; j + 1 < m; j++) {
      size_t a = i * m + j, d = a + m;
      if (i % 3 == 0 && j % 2 == 0 && j + 2 < m)
        f.push_back({a, a + 1, a + 2, d + 2, d + 1, d});
      else if (i % 3 == 0 && j % 2 == 1)
        continue;
      else if (i % 3 == 1)
        f.push_back({a, a + 1, d + 1}), f.push_back({a, d + 1, d});
      else
        f.push_back({a, a + 1, d + 1, d});
    }
  return f;
}

int main() {
  const double PI_ = 3.14159265358979323846;

  emitGenerated("wavy_quads", quads(12, 10), wavy(12, 10), {6 * 10 + 5, 2 * 10 + 8});
  emitGenerated("mixed", mixed(12, 11), wavy(12, 11), {6 * 11 + 5, 2 * 11 + 9});

  {
    size_t n = 16, m = 8;
    std::vector<Vector3> ps;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++) {
        double u = 2 * PI_ * i / n + 0.05 * std::sin(1.0 * j), v = 2 * PI_ * j / m;
        double R = 1.0 + 0.1 * std::cos(3 * u), r = 0.35;
        ps.push_back(Vector3{(R + r * std::cos(v)) * std::cos(u), (R + r * std::cos(v)) * std::sin(u), r * std::sin(v)});
      }
    Polygons f;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++)
        f.push_back({i * m + j, ((i + 1) % n) * m + j, ((i + 1) % n) * m + (j + 1) % m, i * m + (j + 1) % m});
    emitGenerated("quad_torus", f, ps, {0 * m + 2, 9 * m + 5});
  }

  {
    std::unique_ptr<ManifoldSurfaceMesh> mesh;
    std::unique_ptr<VertexPositionGeometry> g;
    std::tie(mesh, g) = readManifoldSurfaceMesh("tests/meshes/bob_small.ply");
    std::printf("mesh bob_small\nfile tests/meshes/bob_small.ply\n");
    FixedGeometry geom(*mesh, g->vertexPositions);
    size_t nv = mesh->nVertices();
    emitAll(*mesh, geom, {nv / 2, nv / 5});
  }
  return 0;
}
