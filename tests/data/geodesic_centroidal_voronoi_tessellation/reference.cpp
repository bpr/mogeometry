// Reference values for tests/test_geodesic_centroidal_voronoi_tessellation.mojo:
// geometry-central's geodesic centroidal Voronoi tessellation on a few
// meshes. Build and run with `pixi run -e ref ref-data
// geodesic_centroidal_voronoi_tessellation` (from the repository root,
// which has tests/meshes/).
//
// The input geometry is an EdgeLengthGeometry (FixedEdgeLengthGeometry, FIX
// 10 of the signpost driver) of each mesh's edge lengths (written below as
// bit patterns), as in the port.
//
// geometry-central's computeGeodesicCentroidalVoronoiTessellation divides
// each step by the cell's total weight twice, so its result depends on the
// mesh's size (see the port's doc string). This driver records a copy of it
// with that fixed (FIX below), on the signpost driver's corrected
// triangulation (FixedSignpost, in fixed_signpost.h, and its tracer), with
// the initial sites given (geometry-central draws random ones).
//
// Output, one record per mesh:
//
//   mesh NAME
//   faces F                    (F lines: 3 V0 V1 V2)
//   lengths E L0 L1 ...        (bit patterns)
//   query NAME ITERATIONS STEP SUB DELAUNAY DISTRIBUTIONS
//   init N POINT...            (the initial sites)
//   sites N POINT...           (the result)
//   dist I V X...              (if DISTRIBUTIONS: site I's share at the V
//                              vertices, bit patterns)
//   done
//   end
//
// A POINT is `v I`, `e I T`, or `f I B0 B1 B2` (doubles as bit patterns).

#include "../signpost_intrinsic_triangulation/fixed_signpost.h"

#include "geometrycentral/surface/vector_heat_method.h"

using namespace geometrycentral;
using namespace geometrycentral::surface;

using Polygons = std::vector<std::vector<size_t>>;

static void putBits(double x) {
  int64_t b;
  std::memcpy(&b, &x, 8);
  std::printf(" %lld", (long long)b);
}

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

struct Options {
  std::vector<SurfacePoint> initialSites;
  size_t iterations = 50;
  double stepSize = 1;
  bool useDelaunay = true;
  bool computeDistributions = false;
  double tCoef = 1;
  size_t nSubIterations = 1;
};

struct Result {
  std::vector<SurfacePoint> siteLocations;
  std::vector<VertexData<double>> siteDistributions;
};

// geometry-central's computeGeodesicCentroidalVoronoiTessellation, with the
// FIX, on FixedSignpost, without random sites
static Result cvt(ManifoldSurfaceMesh& mesh, IntrinsicGeometryInterface& geom, Options options) {

  if (options.useDelaunay) {
    std::unique_ptr<FixedSignpost> intTri(new FixedSignpost(mesh, geom));
    intTri->flipToDelaunay();
    for (size_t iS = 0; iS < options.initialSites.size(); iS++) {
      options.initialSites[iS] = intTri->equivalentPointOnIntrinsic(options.initialSites[iS]);
    }
    options.useDelaunay = false;
    Result result = cvt(*intTri->intrinsicMesh, *intTri, options);
    for (size_t iS = 0; iS < result.siteLocations.size(); iS++) {
      result.siteLocations[iS] = intTri->equivalentPointOnInput(result.siteLocations[iS]);
    }
    return result;
  }

  VectorHeatMethodSolver vSolver(geom, options.tCoef);

  auto computeRHS = [&](const std::vector<SurfacePoint>& points) -> VertexData<double> {
    VertexData<double> rhs(mesh, 0);
    for (const SurfacePoint& point : points) {
      SurfacePoint facePoint = point.inSomeFace();
      Halfedge he = facePoint.face.halfedge();
      rhs[he.vertex()] += facePoint.faceCoords.x;
      rhs[he.next().vertex()] += facePoint.faceCoords.y;
      rhs[he.next().next().vertex()] += facePoint.faceCoords.z;
    }
    return rhs;
  };

  std::vector<SurfacePoint> siteLocations = options.initialSites;
  size_t nSites = siteLocations.size();
  geom.requireVertexDualAreas();

  for (size_t iIter = 0; iIter < options.iterations; iIter++) {
    VertexData<double> normRHS = computeRHS(siteLocations);
    VertexData<double> normD = vSolver.scalarDiffuse(normRHS);
    std::vector<SurfacePoint> newSiteLocations;
    for (size_t iSite = 0; iSite < nSites; iSite++) {
      SurfacePoint site = siteLocations[iSite];
      VertexData<double> unitRHS = computeRHS({site});
      VertexData<double> thisFracD = vSolver.scalarDiffuse(unitRHS);
      for (Vertex v : mesh.vertices()) {
        thisFracD[v] /= normD[v];
      }
      for (size_t iSubIter = 0; iSubIter < options.nSubIterations; iSubIter++) {
        VertexData<Vector2> logmap = vSolver.computeLogMap(site);
        Vector2 updateSum{0, 0};
        double updateWSum = 0.0;
        for (Vertex v : mesh.vertices()) {
          double weight = thisFracD[v] * geom.vertexDualAreas[v];
          updateSum += weight * logmap[v];
          updateWSum += weight;
        }
        // FIX: the weighted mean (geometry-central divides by updateWSum
        // twice: `updateSum /= updateWSum; update = updateSum / updateWSum`)
        Vector2 update = updateSum / updateWSum;
        TraceGeodesicResult traceResult = traceGeodesic(geom, site, options.stepSize * update);
        site = traceResult.endPoint;
      }
      newSiteLocations.push_back(site);
    }
    siteLocations = newSiteLocations;
  }

  geom.unrequireVertexDualAreas();

  Result result;
  result.siteLocations = siteLocations;
  if (options.computeDistributions) {
    VertexData<double> normRHS = computeRHS(siteLocations);
    VertexData<double> normD = vSolver.scalarDiffuse(normRHS);
    for (size_t iSite = 0; iSite < nSites; iSite++) {
      VertexData<double> unitRHS = computeRHS({siteLocations[iSite]});
      VertexData<double> thisFracD = vSolver.scalarDiffuse(unitRHS);
      for (Vertex v : mesh.vertices()) thisFracD[v] /= normD[v];
      result.siteDistributions.push_back(thisFracD);
    }
  }
  return result;
}

static void emit(const std::string& name, const Polygons& faces, const std::vector<Vector3>& ps, size_t nSites) {
  std::printf("mesh %s\n", name.c_str());
  std::unique_ptr<ManifoldSurfaceMesh> mesh;
  std::unique_ptr<FixedEdgeLengthGeometry> geom;
  {
    std::unique_ptr<VertexPositionGeometry> pg;
    std::tie(mesh, pg) = makeManifoldSurfaceMeshAndGeometry(faces, ps);
    pg->requireEdgeLengths();
    geom.reset(new FixedEdgeLengthGeometry(*mesh, pg->edgeLengths));
  }
  std::printf("faces %zu\n", faces.size());
  for (const auto& f : faces) std::printf("3 %zu %zu %zu\n", f[0], f[1], f[2]);
  std::printf("lengths %zu", mesh->nEdges());
  for (Edge e : mesh->edges()) putBits(geom->edgeLengths[e]);
  std::printf("\n");

  // initial sites in faces spread by index, at a fixed barycentric point
  std::vector<SurfacePoint> init;
  for (size_t k = 0; k < nSites; k++)
    init.push_back(SurfacePoint(mesh->face((k * mesh->nFaces()) / nSites + 3), Vector3{0.2, 0.3, 0.5}));

  auto query = [&](const char* q, size_t iterations, double step, size_t sub, bool delaunay, bool distributions) {
    std::printf("query %s %zu", q, iterations);
    putBits(step);
    std::printf(" %zu %d %d\n", sub, delaunay ? 1 : 0, distributions ? 1 : 0);
    Options opt;
    opt.initialSites = init;
    opt.iterations = iterations;
    opt.stepSize = step;
    opt.nSubIterations = sub;
    opt.useDelaunay = delaunay;
    opt.computeDistributions = distributions;
    Result r = cvt(*mesh, *geom, opt);
    std::printf("init %zu", init.size());
    for (auto& p : init) putPoint(p);
    std::printf("\nsites %zu", r.siteLocations.size());
    for (auto& p : r.siteLocations) putPoint(p);
    std::printf("\n");
    for (size_t i = 0; i < r.siteDistributions.size(); i++) {
      std::printf("dist %zu %zu", i, mesh->nVertices());
      // on the triangulation's vertices, which are the input's
      for (size_t v = 0; v < mesh->nVertices(); v++) putBits(r.siteDistributions[i][v]);
      std::printf("\n");
    }
    std::printf("done\n");
  };
  query("delaunay", 8, 1., 1, true, true);
  query("input", 5, 1., 1, false, false);
  query("half_steps", 5, 0.5, 2, true, false);
  std::printf("end\n");
}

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

int main(int argc, char** argv) {
  {
    // a wavy open sheet with uneven spacing
    size_t n = 12, m = 9;
    std::vector<Vector3> ps;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++) {
        double u = double(i) / (n - 1), w = double(j) / (m - 1);
        double x = 2.0 * u * u + 0.6 * u + 0.03 * std::sin(3.0 * j + i);
        double y = 1.5 * w + 0.4 * w * w + 0.02 * std::cos(2.0 * i + j);
        double z = 0.3 * std::sin(1.3 * x) * std::cos(0.9 * y) + 0.1 * x * y;
        ps.push_back(Vector3{x, y, z});
      }
    emit("wavy_grid", grid(n, m), ps, 4);
  }
  {
    // a jittered torus, cells of uneven size
    size_t n = 16, m = 10;
    Polygons f;
    std::vector<Vector3> ps;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++) {
        size_t a = i * m + j, b = ((i + 1) % n) * m + j, c = ((i + 1) % n) * m + (j + 1) % m, d = i * m + (j + 1) % m;
        f.push_back({a, b, c}), f.push_back({a, c, d});
        double u = 2 * PI * (i + 0.3 * std::sin(7.3 * i + 3.1 * j)) / n;
        double v = 2 * PI * (j + 0.3 * std::cos(5.1 * i + 2.3 * j)) / m;
        ps.push_back(Vector3{(1 + 0.4 * std::cos(v)) * std::cos(u), (1 + 0.4 * std::cos(v)) * std::sin(u),
                             0.4 * std::sin(v)});
      }
    emit("jittered_torus", f, ps, 5);
  }
  {
    // a spherical cap (curved boundary), rings of uneven width
    size_t rings = 6, k = 14;
    Polygons f;
    std::vector<Vector3> ps;
    ps.push_back(Vector3{0, 0, 1});
    for (size_t r = 1; r <= rings; r++)
      for (size_t j = 0; j < k; j++) {
        double th = 1.1 * std::pow(double(r) / rings, 1.3) + 0.02 * std::sin(3.0 * j + r);
        double ph = 2 * PI * (j + 0.2 * std::cos(2.0 * j + 1.7 * r)) / k;
        ps.push_back(Vector3{std::sin(th) * std::cos(ph), std::sin(th) * std::sin(ph), std::cos(th)});
      }
    for (size_t j = 0; j < k; j++) f.push_back({0, 1 + j, 1 + (j + 1) % k});
    for (size_t r = 1; r < rings; r++)
      for (size_t j = 0; j < k; j++) {
        size_t a = 1 + (r - 1) * k + j, b = 1 + (r - 1) * k + (j + 1) % k;
        size_t c = 1 + r * k + j, d = 1 + r * k + (j + 1) % k;
        f.push_back({a, c, d}), f.push_back({a, d, b});
      }
    emit("cap", f, ps, 4);
  }
  {
    std::unique_ptr<ManifoldSurfaceMesh> mesh;
    std::unique_ptr<VertexPositionGeometry> geom;
    std::tie(mesh, geom) = readManifoldSurfaceMesh("tests/meshes/bob_small.ply");
    Polygons f = mesh->getFaceVertexList();
    std::vector<Vector3> ps;
    for (Vertex v : mesh->vertices()) ps.push_back(geom->vertexPositions[v]);
    emit("bob_small", f, ps, 6);
  }
  return 0;
}
