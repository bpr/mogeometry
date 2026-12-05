// Reference values for tests/test_stripe_patterns.mojo: geometry-central's
// stripe patterns (stripe_patterns.cpp) on a few meshes, and the polylines
// it extracts from them. Build and run with `pixi run -e ref ref-data
// stripe_patterns` (from the repository root, which has tests/meshes/).
//
// The pattern is computed by `stripePattern`, geometry-central's
// computeStripePattern copied from its anonymous namespace with two changes
// the port makes (see its doc string): the inverse iteration runs until it
// converges instead of 20 steps, and the energy's shift is a multiple of
// the mass matrix (1e-4 n / area times it) instead of 1e-4 times the
// identity. The eigenvector is determined up to its sign (or a phase), so
// the test compares the values up to that. The polylines are
// geometry-central's own extractPolylinesFromStripePattern of that
// pattern, without connecting singular faces, and with it where that is
// safe: where a face with the field's singularity has a nonzero stripe
// index its connection reads out of bounds (`connect unsafe`), and it may
// fail an assertion (`connect crashed`; it runs in a child process).
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines
//   DEGREE V0 V1 ...                   and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   query NAME
//   field N X0 Y0 X1 Y1 ...           (the input: the line field's square
//   frequencies N F0 F1 ...            and the frequencies at the vertices)
//   values N C0 C1 ...                (the pattern at every corner)
//   stripe K F0 I0 F1 I1 ...          (the faces with a nonzero stripe
//   branch K F0 I0 F1 I1 ...           or field index, and the index)
//   lines CONNECT P X0 Y0 Z0 ... S A0 B0 A1 B1 ...
//                                     (the polylines' P points and S
//                                     segments; CONNECT 0 or 1), or
//   lines 1 unsafe | lines 1 crashed
//   end
//
// Every double is written as its bit pattern (a decimal int64), so the
// values are exactly geometry-central's.

#include "geometrycentral/numerical/linear_solvers.h"
#include "geometrycentral/surface/direction_fields.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/stripe_patterns.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <Eigen/Sparse>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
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

// === The pattern (stripe_patterns.cpp, converged, shifted by the mass)

static double computeOmega(IntrinsicGeometryInterface& geometry, const VertexData<Vector2>& directionField,
                           const VertexData<double>& frequencies, const Edge& e, bool* crossesSheets = nullptr) {
  geometry.requireEdgeLengths();
  geometry.requireVertexIndices();
  geometry.requireHalfedgeVectorsInVertex();
  geometry.requireTransportVectorsAlongHalfedge();
  Vector2 Xi = Vector2::fromAngle(directionField[e.firstVertex()].arg() / 2);
  Vector2 Xj = Vector2::fromAngle(directionField[e.secondVertex()].arg() / 2);
  Vector2 rij = geometry.transportVectorsAlongHalfedge[e.halfedge()];
  double s = dot(rij * Xi, Xj) > 0 ? 1 : -1;
  if (crossesSheets) *crossesSheets = (s < 0);
  double lij = geometry.edgeLengths[e];
  double phiI = Xi.arg();
  double phiJ = (s * Xj).arg();
  double thetaI = geometry.halfedgeVectorsInVertex[e.halfedge()].arg();
  double thetaJ = thetaI + rij.arg();
  return (lij / 2.) * (frequencies[e.firstVertex()] * cos(phiI - thetaI) +
                       frequencies[e.secondVertex()] * cos(phiJ - thetaJ));
}

static VertexData<Vector2> computeParameterization(IntrinsicGeometryInterface& geometry,
                                                   const VertexData<Vector2>& directionField,
                                                   const FaceData<int>& branchIndices,
                                                   const VertexData<double>& frequencies) {
  SurfaceMesh& mesh = geometry.mesh;
  geometry.requireVertexIndices();
  geometry.requireHalfedgeCotanWeights();
  geometry.requireVertexDualAreas();
  size_t n = mesh.nVertices();
  std::vector<Eigen::Triplet<double>> triplets;
  for (Edge e : mesh.edges()) {
    bool crossesSheet;
    double omegaIJ = computeOmega(geometry, directionField, frequencies, e, &crossesSheet);
    double w = 0;
    if (branchIndices[e.halfedge().face()] == 0) w += geometry.halfedgeCotanWeights[e.halfedge()];
    if (!e.isBoundary() && branchIndices[e.halfedge().twin().face()] == 0)
      w += geometry.halfedgeCotanWeights[e.halfedge().twin()];
    int i = 2 * geometry.vertexIndices[e.halfedge().vertex()];
    int j = 2 * geometry.vertexIndices[e.halfedge().twin().vertex()];
    triplets.emplace_back(i + 0, i + 0, w);
    triplets.emplace_back(i + 1, i + 1, w);
    triplets.emplace_back(j + 0, j + 0, w);
    triplets.emplace_back(j + 1, j + 1, w);
    Vector2 rij = w * Vector2::fromAngle(omegaIJ);
    triplets.emplace_back(i + 0, j + 0, -rij.x);
    triplets.emplace_back(i + 1, j + 0, rij.y);
    triplets.emplace_back(j + 0, i + 0, -rij.x);
    triplets.emplace_back(j + 0, i + 1, rij.y);
    if (crossesSheet) rij *= -1;
    triplets.emplace_back(i + 0, j + 1, -rij.y);
    triplets.emplace_back(i + 1, j + 1, -rij.x);
    triplets.emplace_back(j + 1, i + 0, -rij.y);
    triplets.emplace_back(j + 1, i + 1, -rij.x);
  }
  // the shift: 1e-4 n / area times the mass (geometry-central: 1e-4 I)
  double area = 0;
  for (size_t i = 0; i < n; i++) area += geometry.vertexDualAreas[i];
  double sigma = 1e-4 * n / area;
  for (size_t i = 0; i < n; i++) {
    triplets.emplace_back(2 * i, 2 * i, sigma * geometry.vertexDualAreas[i]);
    triplets.emplace_back(2 * i + 1, 2 * i + 1, sigma * geometry.vertexDualAreas[i]);
  }
  SparseMatrix<double> A(2 * n, 2 * n);
  A.setFromTriplets(triplets.begin(), triplets.end());
  std::vector<Eigen::Triplet<double>> mt;
  for (size_t i = 0; i < n; i++) {
    mt.emplace_back(2 * i, 2 * i, geometry.vertexDualAreas[i]);
    mt.emplace_back(2 * i + 1, 2 * i + 1, geometry.vertexDualAreas[i]);
  }
  SparseMatrix<double> M(2 * n, 2 * n);
  M.setFromTriplets(mt.begin(), mt.end());

  // inverse iteration (smallestEigenvectorPositiveDefinite) until the
  // change stops shrinking or is below 1e-15 of the vector
  PositiveDefiniteSolver<double> solver(A);
  Vector<double> u(2 * n);
  for (size_t i = 0; i < 2 * n; i++) u[i] = std::sin(1.0 + 3.7 * i);
  u /= std::sqrt(u.dot(M * u));
  Vector<double> x = u;
  double previous = 1e300;
  int k = 0;
  for (; k < 20000; k++) {
    solver.solve(x, M * u);
    x /= std::sqrt(x.dot(M * x));
    Vector<double> d = x - u;
    double change = std::sqrt(d.dot(M * d));
    u = x;
    if (previous < 1e300) {
      if (change < previous) {
        double r = change / previous;
        if (change * r / (1 - r) <= 1e-15) break;
      } else if (change < 1e-12) {
        break;
      }
    }
    previous = change;
  }
  std::fprintf(stderr, "  converged in %d steps\n", k + 1);

  VertexData<Vector2> toReturn(mesh);
  for (size_t i = 0; i < n; ++i) {
    toReturn[i].x = x(2 * i);
    toReturn[i].y = x(2 * i + 1);
    toReturn[i] = toReturn[i].normalize();
  }
  return toReturn;
}

static std::tuple<CornerData<double>, FaceData<int>>
computeTextureCoordinates(IntrinsicGeometryInterface& geometry, const VertexData<Vector2>& directionField,
                          const VertexData<double>& frequencies, const VertexData<Vector2>& parameterization) {
  SurfaceMesh& mesh = geometry.mesh;
  CornerData<double> textureCoordinates(mesh);
  FaceData<int> paramIndices(mesh);
  geometry.requireTransportVectorsAlongHalfedge();
  for (Face f : mesh.faces()) {
    textureCoordinates[f.halfedge().corner()] = parameterization[f.halfedge().vertex()].arg();
    for (Halfedge he : f.adjacentHalfedges()) {
      Vector2 psiI = parameterization[he.vertex()];
      Vector2 psiJ = parameterization[he.next().vertex()];
      double cIJ = (he.edge().halfedge() != he ? -1 : 1);
      double omegaIJ = cIJ * computeOmega(geometry, directionField, frequencies, he.edge());
      auto crossesSheets = [&](Halfedge hTarget) {
        Halfedge h = f.halfedge();
        Vector2 Xi = Vector2::fromAngle(directionField[h.vertex()].arg() / 2);
        Vector2 Xj = Vector2::fromAngle(directionField[hTarget.vertex()].arg() / 2);
        while (h != hTarget) {
          Vector2 r = geometry.transportVectorsAlongHalfedge[h];
          Xi = r * Xi;
          h = h.next();
        }
        return dot(Xi, Xj) <= 0;
      };
      if (crossesSheets(he)) {
        psiI = psiI.conj();
        omegaIJ *= -cIJ;
      }
      if (crossesSheets(he.next())) {
        psiJ = psiJ.conj();
        omegaIJ *= cIJ;
      }
      Vector2 rij = Vector2::fromAngle(omegaIJ);
      if (he.next() != f.halfedge()) {
        textureCoordinates[he.next().corner()] = textureCoordinates[he.corner()] + omegaIJ - (rij * psiI / psiJ).arg();
      } else {
        double alpha = textureCoordinates[he.corner()] + omegaIJ - (rij * psiI / psiJ).arg();
        paramIndices[f] = std::round((alpha - textureCoordinates[he.next().corner()]) / (2 * PI));
      }
    }
  }
  return std::tie(textureCoordinates, paramIndices);
}

static std::tuple<CornerData<double>, FaceData<int>, FaceData<int>>
stripePattern(IntrinsicGeometryInterface& geometry, const VertexData<double>& frequencies,
              const VertexData<Vector2>& directionField) {
  FaceData<int> branchIndices = computeFaceIndex(geometry, directionField, 2);
  VertexData<Vector2> parameterization =
      computeParameterization(geometry, directionField, branchIndices, 2 * PI * frequencies);
  CornerData<double> textureCoordinates;
  FaceData<int> zeroIndices;
  std::tie(textureCoordinates, zeroIndices) =
      computeTextureCoordinates(geometry, directionField, 2 * PI * frequencies, parameterization);
  return std::tie(textureCoordinates, zeroIndices, branchIndices);
}

// === Output

static std::string linesText(const std::vector<Vector3>& points, const std::vector<std::array<size_t, 2>>& edges) {
  std::string s = std::to_string(points.size());
  for (Vector3 p : points) s += bits(p.x) + bits(p.y) + bits(p.z);
  s += " " + std::to_string(edges.size());
  for (auto e : edges) s += " " + std::to_string(e[0]) + " " + std::to_string(e[1]);
  return s;
}

static void emitQuery(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, const std::string& name,
                      const VertexData<Vector2>& field, const VertexData<double>& frequencies) {
  std::fprintf(stderr, "%s\n", name.c_str());
  std::printf("query %s\n", name.c_str());
  std::string s = "field " + std::to_string(2 * mesh.nVertices());
  for (Vertex v : mesh.vertices()) s += bits(field[v].x) + bits(field[v].y);
  std::printf("%s\n", s.c_str());
  s = "frequencies " + std::to_string(mesh.nVertices());
  for (Vertex v : mesh.vertices()) s += bits(frequencies[v]);
  std::printf("%s\n", s.c_str());

  CornerData<double> values;
  FaceData<int> stripe, branch;
  std::tie(values, stripe, branch) = stripePattern(geom, frequencies, field);
  s = "values " + std::to_string(mesh.nCorners());
  for (Corner c : mesh.corners()) s += bits(values[c]);
  std::printf("%s\n", s.c_str());
  bool unsafe = false;
  for (const char* kind : {"stripe", "branch"}) {
    const FaceData<int>& d = kind[0] == 's' ? stripe : branch;
    std::vector<std::pair<size_t, int>> xs;
    for (Face f : mesh.faces())
      if (d[f] != 0) xs.emplace_back(f.getIndex(), d[f]);
    std::printf("%s %zu", kind, xs.size());
    for (auto x : xs) std::printf(" %zu %d", x.first, x.second);
    std::printf("\n");
  }
  for (Face f : mesh.faces())
    if (stripe[f] != 0 && branch[f] != 0) unsafe = true;

  std::vector<Vector3> points;
  std::vector<std::array<size_t, 2>> edges;
  std::tie(points, edges) = extractPolylinesFromStripePattern(geom, values, stripe, branch, field, false);
  std::printf("lines 0 %s\n", linesText(points, edges).c_str());

  if (unsafe) {
    std::printf("lines 1 unsafe\n");
  } else {
    // in a child process, since it may fail an assertion
    int fds[2];
    if (pipe(fds) != 0) return;
    std::fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
      close(fds[0]);
      std::tie(points, edges) = extractPolylinesFromStripePattern(geom, values, stripe, branch, field, true);
      std::string t = linesText(points, edges);
      size_t done = 0;
      while (done < t.size()) {
        ssize_t w = write(fds[1], t.data() + done, t.size() - done);
        if (w <= 0) break;
        done += w;
      }
      close(fds[1]);
      _exit(0);
    }
    close(fds[1]);
    std::string t;
    char buf[65536];
    ssize_t r;
    while ((r = read(fds[0], buf, sizeof buf)) > 0) t.append(buf, r);
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0)
      std::printf("lines 1 %s\n", t.c_str());
    else
      std::printf("lines 1 crashed\n");
  }
}

static double meanEdgeLength(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom) {
  geom.requireEdgeLengths();
  double mean = 0;
  for (Edge e : mesh.edges()) mean += geom.edgeLengths[e];
  return mean / mesh.nEdges();
}

static void emitAll(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, bool curvature) {
  double mean = meanEdgeLength(mesh, geom);
  geom.requireVertexPositions();
  VertexData<Vector2> smoothest = computeSmoothestVertexDirectionField(geom, 2);
  for (double per : {6.0, 3.0}) {
    VertexData<double> frequencies(mesh, 1.0 / (per * mean));
    emitQuery(mesh, geom, "smoothest_" + std::to_string(int(per)), smoothest, frequencies);
  }
  {
    VertexData<double> frequencies(mesh);
    for (Vertex v : mesh.vertices())
      frequencies[v] = (1.0 + 0.5 * std::sin(3.0 * geom.vertexPositions[v].x / (10 * mean))) / (4 * mean);
    emitQuery(mesh, geom, "varying", smoothest, frequencies);
  }
  if (curvature) {
    VertexData<Vector2> field = computeCurvatureAlignedVertexDirectionField(geom, 2);
    VertexData<double> frequencies(mesh, 1.0 / (4 * mean));
    emitQuery(mesh, geom, "curvature", field, frequencies);
  }
  std::printf("end\n");
}

static void emitGenerated(const std::string& name, const Polygons& faces, const std::vector<Vector3>& ps,
                          bool curvature) {
  std::fprintf(stderr, "mesh %s\n", name.c_str());
  ManifoldSurfaceMesh mesh(faces);
  VertexData<Vector3> positions(mesh);
  for (size_t i = 0; i < mesh.nVertices(); i++) positions[mesh.vertex(i)] = ps[i];
  VertexPositionGeometry geom(mesh, positions);
  std::printf("mesh %s\n", name.c_str());
  putFaces(faces);
  std::string s = "positions " + std::to_string(3 * ps.size());
  for (Vector3 p : ps) s += bits(p.x) + bits(p.y) + bits(p.z);
  std::printf("%s\n", s.c_str());
  emitAll(mesh, geom, curvature);
}

static void emitFile(const std::string& name, const std::string& path, bool curvature) {
  std::fprintf(stderr, "mesh %s\n", name.c_str());
  std::unique_ptr<ManifoldSurfaceMesh> mesh;
  std::unique_ptr<VertexPositionGeometry> geom;
  std::tie(mesh, geom) = readManifoldSurfaceMesh(path);
  std::printf("mesh %s\nfile %s\n", name.c_str(), path.c_str());
  emitAll(*mesh, *geom, curvature);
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
  const double PI_ = 3.14159265358979323846;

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
    emitGenerated("wavy_grid", grid(n, m), ps, true);
  }

  {
    size_t n = 28, m = 12;
    std::vector<Vector3> ps;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++) {
        double u = 2 * PI_ * (i + 0.3 * std::sin(7.3 * i + 3.1 * j)) / n;
        double v = 2 * PI_ * (j + 0.3 * std::cos(5.1 * i + 2.3 * j)) / m;
        double R = 1.0, r = 0.4;
        ps.push_back(Vector3{(R + r * std::cos(v)) * std::cos(u), (R + r * std::cos(v)) * std::sin(u), r * std::sin(v)});
      }
    emitGenerated("jittered_torus", torusFaces(n, m), ps, false);
  }

  emitFile("bob_small", "tests/meshes/bob_small.ply", true);
  emitFile("spot", "tests/meshes/spot.ply", false);
  return 0;
}
