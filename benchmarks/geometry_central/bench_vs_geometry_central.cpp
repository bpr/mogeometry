// geometry-central's side of benchmarks/bench_vs_geometry_central.mojo:
// the same stages on the same inputs, timed the same way. Built and run by
// benchmarks/bench_vs_geometry_central.sh; see that script and the Mojo
// file's doc string for the stages and the arguments.
//
// Prints one line per stage: "<input>\t<stage>\t<milliseconds>".

#include "geometrycentral/pointcloud/point_cloud.h"
#include "geometrycentral/pointcloud/point_cloud_heat_solver.h"
#include "geometrycentral/pointcloud/point_position_geometry.h"
#include "geometrycentral/surface/exact_geodesics.h"
#include "geometrycentral/surface/fast_marching_method.h"
#include "geometrycentral/surface/heat_method_distance.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/surface_point.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;
using namespace geometrycentral::pointcloud;

using Clock = std::chrono::steady_clock;

static double ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static void row(const std::string& input, const std::string& stage, double t) {
  std::cout << input << "\t" << stage << "\t" << t << std::endl;
}

// A sink, so that no result is optimized away.
static double sink = 0.;

// The stages on a mesh, after it is built: geometry quantities, the cotan
// Laplacian, the heat method, fast marching, and (if exact) MMP, all from
// vertex 0.
static void surfaceStages(const std::string& label, ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom,
                          bool exact) {
  auto t0 = Clock::now();
  geom.requireEdgeLengths();
  row(label, "edge lengths", ms(t0));
  t0 = Clock::now();
  geom.requireFaceAreas();
  row(label, "face areas", ms(t0));
  t0 = Clock::now();
  geom.requireHalfedgeCotanWeights();
  row(label, "cotan weights", ms(t0));
  t0 = Clock::now();
  geom.requireVertexLumpedMassMatrix();
  row(label, "lumped mass matrix", ms(t0));
  t0 = Clock::now();
  geom.requireCotanLaplacian();
  row(label, "cotan Laplacian", ms(t0));

  t0 = Clock::now();
  HeatMethodDistanceSolver heat(geom);
  row(label, "heat method: factor", ms(t0));
  t0 = Clock::now();
  VertexData<double> d = heat.computeDistance(mesh.vertex(0));
  row(label, "heat method: distance", ms(t0));
  sink += d[mesh.vertex(1)];

  t0 = Clock::now();
  std::vector<std::pair<Vertex, double>> sources = {{mesh.vertex(0), 0.}};
  VertexData<double> f = FMMDistance(geom, sources);
  row(label, "fast marching", ms(t0));
  sink += f[mesh.vertex(1)];

  if (exact) {
    t0 = Clock::now();
    GeodesicAlgorithmExact mmp(mesh, geom);
    mmp.propagate(mesh.vertex(0));
    VertexData<double> e = mmp.getDistanceFunction();
    row(label, "exact geodesics", ms(t0));
    sink += e[mesh.vertex(1)];
  }
}

// A torus of about `nFaces` triangles: an n by m grid, n = 2m, each square
// split along the same diagonal.
static void torus(size_t nFaces, bool exact) {
  size_t m = static_cast<size_t>(std::round(std::sqrt(nFaces / 4.)));
  size_t n = 2 * m;
  std::string label = "torus " + std::to_string(2 * n * m);
  auto t0 = Clock::now();
  std::vector<Vector3> positions;
  positions.reserve(n * m);
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < m; j++) {
      double u = 2 * PI * i / n;
      double w = 2 * PI * j / m;
      positions.push_back(Vector3{(2 + std::cos(w)) * std::cos(u), (2 + std::cos(w)) * std::sin(u), std::sin(w)});
    }
  }
  std::vector<std::vector<size_t>> faces;
  faces.reserve(2 * n * m);
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < m; j++) {
      size_t a = i * m + j;
      size_t b = ((i + 1) % n) * m + j;
      size_t c = ((i + 1) % n) * m + (j + 1) % m;
      size_t d = i * m + (j + 1) % m;
      faces.push_back({a, b, c});
      faces.push_back({a, c, d});
    }
  }
  t0 = Clock::now();
  ManifoldSurfaceMesh mesh(faces);
  row(label, "build mesh", ms(t0));
  VertexData<Vector3> pos(mesh);
  for (size_t i = 0; i < positions.size(); i++) pos[i] = positions[i];
  VertexPositionGeometry geom(mesh, pos);
  surfaceStages(label, mesh, geom, exact);
}

static void meshFile(const std::string& path, bool exact) {
  std::string label = path.substr(path.find_last_of('/') + 1);
  auto t0 = Clock::now();
  std::unique_ptr<ManifoldSurfaceMesh> mesh;
  std::unique_ptr<VertexPositionGeometry> geom;
  std::tie(mesh, geom) = readManifoldSurfaceMesh(path);
  row(label, "read mesh", ms(t0));
  surfaceStages(label, *mesh, *geom, exact);
}

// `nPoints` points on the torus, their parameters drawn by std::mt19937
// (seed 1) and std::uniform_real_distribution, as RandomGenerator draws them.
static void cloud(size_t nPoints) {
  std::string label = "cloud " + std::to_string(nPoints);
  std::mt19937 gen(1);
  std::uniform_real_distribution<double> dist(0., 1.);
  PointCloud cloud(nPoints);
  PointData<Vector3> pos(cloud);
  for (size_t i = 0; i < nPoints; i++) {
    double u = 2 * PI * dist(gen);
    double w = 2 * PI * dist(gen);
    pos[i] = Vector3{(2 + std::cos(w)) * std::cos(u), (2 + std::cos(w)) * std::sin(u), std::sin(w)};
  }
  PointPositionGeometry geom(cloud, pos);
  auto t0 = Clock::now();
  geom.requireNeighbors();
  row(label, "neighbors", ms(t0));
  t0 = Clock::now();
  geom.requireNormals();
  row(label, "normals", ms(t0));
  t0 = Clock::now();
  geom.requireTangentCoordinates();
  row(label, "tangent coordinates", ms(t0));
  t0 = Clock::now();
  geom.requireTangentTransport();
  row(label, "tangent transport", ms(t0));
  t0 = Clock::now();
  geom.requireTuftedTriangulation();
  row(label, "tufted triangulation", ms(t0));
  t0 = Clock::now();
  geom.requireLaplacian();
  row(label, "Laplacian", ms(t0));
  t0 = Clock::now();
  PointCloudHeatSolver solver(cloud, geom);
  PointData<double> d = solver.computeDistance(cloud.point(0));
  row(label, "heat solver and distance", ms(t0));
  sink += d[1];
}

int main(int argc, char** argv) {
  size_t torusFaces = 1000000, exactFaces = 100000, points = 200000;
  std::vector<std::string> files;
  bool exactFiles = false;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--torus-faces" && i + 1 < argc) {
      torusFaces = std::stoul(argv[++i]);
    } else if (a == "--exact-faces" && i + 1 < argc) {
      exactFaces = std::stoul(argv[++i]);
    } else if (a == "--points" && i + 1 < argc) {
      points = std::stoul(argv[++i]);
    } else if (a == "--exact-files") {
      exactFiles = true;
    } else {
      files.push_back(a);
    }
  }
  if (torusFaces > 0) torus(torusFaces, exactFaces == torusFaces);
  if (exactFaces > 0 && exactFaces != torusFaces) torus(exactFaces, true);
  for (const std::string& f : files) meshFile(f, exactFiles);
  if (points > 0) cloud(points);
  std::cerr << "sink " << sink << std::endl;
  return 0;
}
