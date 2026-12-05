// Reference values for tests/test_remeshing.mojo: geometry-central's
// remeshing (Delaunay flips, smoothing, edge length adjustment, remesh) on
// a few meshes. Build and run with `pixi run -e ref ref-data remeshing`
// (from the repository root, which has tests/meshes/).
//
// geometry-central's remeshing is wrong in places (see
// mogeometry/surface/remeshing.mojo's doc string), so this driver records a
// copy of its code (src/surface/remeshing.cpp) with the port's
// corrections:
//
//   - collapses respect the boundary condition: an edge with one boundary
//     end collapses onto it under Fixed and Tangential, and under Fixed no
//     edge between two boundary vertices collapses (geometry-central
//     collapses to the midpoint);
//   - the crease check skips link edges on the boundary;
//   - collapsing a boundary edge at an ear removes the ear (FixedMesh below);
//   - the Delaunay test is in double precision with a slack of 1e-12
//     (geometry-central's is in float);
//   - remesh stops when the mean movement is under 1% of the target length
//     (geometry-central: under 0.01);
//   - the curvature is computed at the start of each adjustEdgeLengths
//     (geometry-central's cache is never refreshed between rounds);
//   - a negative target length in adjustEdgeLengths is relative to the mean
//     edge length, as in remesh;
//   - a zero normal or boundary tangent gives no move (geometry-central
//     normalizes it to NaN).
//
// The driver checks that geometry-central's own smoothing equals the copy's
// bit for bit on every mesh, and its own fixDelaunay where the float test
// makes no difference (it fails otherwise).
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines
//   3 V0 V1 V2                         and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   result KIND                       (one per query, below)
//   value X                           (the flips, the mean movement, or
//                                      whether anything changed: bits)
//   faces F                           (each face from its halfedge's tail)
//   3 V0 V1 V2
//   edges N A0 B0 A1 B1 ...           (each edge's halfedge's tail and tip)
//   positions N X0 Y0 Z0 ...
//   done
//   end
//
// The queries: fix_delaunay; laplacian_BC and circumcenter_BC (BC fixed,
// tangential, free; step 1) and laplacian_half (step 0.5, tangential);
// adjust (default options), adjust_fine (target -0.6), adjust_curvature
// (target -1, curvature adaptation 0.1, free); remesh (default),
// remesh_laplacian_fixed (target -0.8), remesh_curvature (target -1.2,
// curvature adaptation 0.1, free boundary, 5 rounds). Each starts from the
// input mesh.
//
// Every double is written as its bit pattern (a decimal int64), so the
// values are exactly geometry-central's.

#include "geometrycentral/surface/barycentric_coordinate_helpers.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/mutation_manager.h"
#include "geometrycentral/surface/remeshing.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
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

static void fail(const char* what) {
  std::fprintf(stderr, "%s\n", what);
  std::exit(1);
}

static void putFaces(const Polygons& faces) {
  std::printf("faces %zu\n", faces.size());
  for (const auto& f : faces) {
    std::printf("%zu", f.size());
    for (size_t v : f) std::printf(" %zu", v);
    std::printf("\n");
  }
}

static void putResult(const char* kind, double value, ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom) {
  std::printf("result %s\n", kind);
  std::printf("value%s\n", bits(value).c_str());
  putFaces(mesh.getFaceVertexList());
  std::string s = "edges " + std::to_string(2 * mesh.nEdges());
  for (Edge e : mesh.edges()) {
    s += " " + std::to_string(e.halfedge().tailVertex().getIndex()) + " " +
         std::to_string(e.halfedge().tipVertex().getIndex());
  }
  std::printf("%s\n", s.c_str());
  s = "positions " + std::to_string(3 * mesh.nVertices());
  for (Vertex v : mesh.vertices()) {
    Vector3 p = geom.inputVertexPositions[v];
    s += bits(p.x) + bits(p.y) + bits(p.z);
  }
  std::printf("%s\n", s.c_str());
  std::printf("done\n");
}

// geometry-central's collapseEdgeTriangular, given a boundary edge whose
// interior halfedge's tail is an ear (one triangle), collapses the
// triangle's third edge instead, removing its third vertex and leaving the
// ear in its place, so the manager then moves the wrong vertex. The port
// removes the ear; FixedMesh does the same, and collapse() uses it there.
struct FixedMesh : public ManifoldSurfaceMesh {
  using ManifoldSurfaceMesh::ManifoldSurfaceMesh;

  Vertex removeEar(Halfedge heA0) {
    Halfedge heA1 = heA0.next(), heA2 = heA1.next();
    if (heA1.edge().isBoundary()) return Vertex();
    Vertex vA = heA0.vertex(), vB = heA1.vertex(), vC = heA2.vertex();
    Face fA = heA0.face();
    Halfedge extAB = heA0.twin(), extCA = heA2.twin();
    size_t loop = heFaceArr[extAB.getIndex()];
    Halfedge before = extAB.prevOrbitFace(), after = extCA.next();
    heNextArr[before.getIndex()] = heA1.getIndex();
    heNextArr[heA1.getIndex()] = after.getIndex();
    heFaceArr[heA1.getIndex()] = loop;
    nInteriorHalfedgesCount--;
    fHalfedgeArr[loop] = heA1.getIndex();
    vHalfedgeArr[vC.getIndex()] = heA1.twin().getIndex();
    deleteEdgeBundle(heA0.edge());
    deleteEdgeBundle(heA2.edge());
    deleteElement(vA);
    deleteElement(fA);
    ensureVertexHasBoundaryHalfedge(vB);
    ensureEdgeHasInteriorHalfedge(heA1.edge());
    modificationTick++;
    return vB;
  }
};

static Vertex collapse(FixedMesh& mesh, VertexPositionGeometry& geom, MutationManager& mm, Edge e, Vector3 position) {
  Halfedge he = e.halfedge();
  if (e.isBoundary() && he.vertex().degree() == 2) {
    if (!mm.mayCollapseEdge(e)) return Vertex();
    Vertex v = mesh.removeEar(he);
    if (v != Vertex()) geom.inputVertexPositions[v] = position;
    return v;
  }
  return mm.collapseEdge(e, position);
}

// === A corrected copy of geometry-central's code (src/surface/remeshing.cpp)

static Vector3 unitOrZero(Vector3 v) {
  if (norm2(v) == 0) return Vector3::zero();
  return v.normalize();
}

static Vector3 vertexNormal(VertexPositionGeometry& geom, Vertex v) {
  Vector3 totalNormal = Vector3::zero();
  for (Corner c : v.adjacentCorners()) {
    Vector3 cornerNormal = geom.cornerAngle(c) * geom.faceNormal(c.face());
    totalNormal += cornerNormal;
  }
  return unitOrZero(totalNormal);
}

static Vector3 boundaryVertexTangent(VertexPositionGeometry& geom, Vertex v) {
  Vector3 totalTangent = Vector3::zero();
  for (Edge e : v.adjacentEdges()) {
    if (e.isBoundary()) {
      Halfedge he = e.halfedge();
      if (!he.isInterior()) he = he.twin();
      totalTangent +=
          (geom.vertexPositions[he.tipVertex()] - geom.vertexPositions[he.tailVertex()]).normalize();
    }
  }
  return unitOrZero(totalTangent);
}

static inline Vector3 projectToPlane(Vector3 v, Vector3 norm) { return v - norm * dot(norm, v); }
static inline Vector3 projectToLine(Vector3 v, Vector3 tangent) { return tangent * dot(tangent, v); }

static Vector3 edgeMidpoint(VertexPositionGeometry& geom, Edge e) {
  Vector3 endPos1 = geom.vertexPositions[e.halfedge().tailVertex()];
  Vector3 endPos2 = geom.vertexPositions[e.halfedge().tipVertex()];
  return (endPos1 + endPos2) / 2;
}

static Vector3 findCircumcenter(Vector3 p1, Vector3 p2, Vector3 p3) {
  double a = (p3 - p2).norm();
  double b = (p3 - p1).norm();
  double c = (p2 - p1).norm();
  double a2 = a * a;
  double b2 = b * b;
  double c2 = c * c;
  Vector3 circumcenterLoc{a2 * (b2 + c2 - a2), b2 * (c2 + a2 - b2), c2 * (a2 + b2 - c2)};
  circumcenterLoc = normalizeBarycentric(circumcenterLoc);
  return circumcenterLoc[0] * p1 + circumcenterLoc[1] * p2 + circumcenterLoc[2] * p3;
}

static Vector3 findODTCenter(VertexPositionGeometry& geom, Face f, MutationManager& mm) {
  Vector3 p0 = geom.vertexPositions[f.halfedge().tailVertex()];
  Vector3 p1 = geom.vertexPositions[f.halfedge().tipVertex()];
  Vector3 p2 = geom.vertexPositions[f.halfedge().next().tipVertex()];
  for (Edge e : f.adjacentEdges()) {
    if (e.isBoundary() || !mm.mayFlipEdge(e)) return (p0 + p1 + p2) / 3.;
  }
  return findCircumcenter(p0, p1, p2);
}

static bool isDelaunay(VertexPositionGeometry& geom, Edge e) {
  double angle1 = geom.cornerAngle(e.halfedge().next().next().corner());
  double angle2 = geom.cornerAngle(e.halfedge().twin().next().next().corner());
  return angle1 + angle2 <= PI + 1e-12;
}

static inline double diamondAngle(Vector3 a, Vector3 b, Vector3 c, Vector3 d) {
  Vector3 n1 = cross(b - a, c - a);
  Vector3 n2 = cross(b - d, a - d);
  return PI - angle(n1, n2);
}

static bool shouldCollapse(VertexPositionGeometry& geom, Edge e, Vector3 x) {
  std::vector<Halfedge> edgesToCheck;
  Vertex v1 = e.halfedge().vertex();
  Vertex v2 = e.halfedge().twin().vertex();
  for (Halfedge he : v1.outgoingHalfedges()) {
    if (!he.isInterior()) continue;
    if (he.next().tailVertex() != v2 && he.next().tipVertex() != v2) edgesToCheck.push_back(he.next());
  }
  for (Halfedge he : v2.outgoingHalfedges()) {
    if (!he.isInterior()) continue;
    if (he.next().tailVertex() != v1 && he.next().tipVertex() != v1) edgesToCheck.push_back(he.next());
  }
  for (Halfedge he0 : edgesToCheck) {
    Halfedge heT = he0.twin();
    if (!heT.isInterior()) continue;
    Vector3 a = geom.vertexPositions[heT.tailVertex()];
    Vector3 b = geom.vertexPositions[heT.tipVertex()];
    Vector3 c = geom.vertexPositions[heT.next().tipVertex()];
    if (diamondAngle(a, b, c, x) < 2) return false;
  }
  return true;
}

// Where a collapse puts its vertex; false if it may not collapse.
static bool collapsePosition(VertexPositionGeometry& geom, Edge e, RemeshBoundaryCondition bc, Vector3& out) {
  Vertex a = e.halfedge().tailVertex(), b = e.halfedge().tipVertex();
  bool aB = a.isBoundary(), bB = b.isBoundary();
  Vector3 mid = edgeMidpoint(geom, e);
  if (bc == RemeshBoundaryCondition::Free || !(aB || bB)) {
    out = mid;
    return true;
  }
  if (aB && bB) {
    if (bc == RemeshBoundaryCondition::Tangential && e.isBoundary()) {
      out = mid;
      return true;
    }
    return false;
  }
  out = aB ? geom.vertexPositions[a] : geom.vertexPositions[b];
  return true;
}

static double targetLength(VertexPositionGeometry& geom, double target) {
  if (target < 0) {
    double meanLength = 0;
    for (Edge e : geom.mesh.edges()) meanLength += geom.edgeLength(e);
    meanLength /= geom.mesh.nEdges();
    target = std::fabs(target * meanLength);
  }
  return target;
}

static size_t fixDelaunayFixed(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, MutationManager& mm) {
  std::deque<Edge> edgesToCheck;
  EdgeData<bool> inQueue(mesh, true);
  for (Edge e : mesh.edges()) edgesToCheck.push_back(e);
  size_t flipMax = 100 * mesh.nVertices();
  size_t nFlips = 0;
  while (!edgesToCheck.empty() && nFlips < flipMax) {
    Edge e = edgesToCheck.front();
    edgesToCheck.pop_front();
    inQueue[e] = false;
    if (e.isBoundary() || isDelaunay(geom, e)) continue;
    if (!mm.flipEdge(e)) continue;
    nFlips++;
    Halfedge he = e.halfedge();
    std::array<Edge, 4> neighboringEdges{he.next().edge(), he.next().next().edge(), he.twin().next().edge(),
                                         he.twin().next().next().edge()};
    for (Edge nE : neighboringEdges) {
      if (!inQueue[nE]) {
        edgesToCheck.push_back(nE);
        inQueue[nE] = true;
      }
    }
  }
  return nFlips;
}

static Vector3 allowedStep(VertexPositionGeometry& geom, Vertex v, Vector3 updateDirection,
                           RemeshBoundaryCondition bc) {
  if (v.isBoundary()) {
    switch (bc) {
    case RemeshBoundaryCondition::Fixed:
      return Vector3::zero();
    case RemeshBoundaryCondition::Tangential:
      return projectToLine(updateDirection, boundaryVertexTangent(geom, v));
    case RemeshBoundaryCondition::Free:
      return projectToPlane(updateDirection, vertexNormal(geom, v));
    }
  }
  return projectToPlane(updateDirection, vertexNormal(geom, v));
}

static double applyMoves(ManifoldSurfaceMesh& mesh, MutationManager& mm, VertexData<Vector3>& vertexOffsets) {
  double totalMovement = 0;
  for (Vertex v : mesh.vertices()) {
    if (mm.repositionVertex(v, vertexOffsets[v])) totalMovement += vertexOffsets[v].norm();
  }
  return totalMovement / mesh.nVertices();
}

static double smoothByLaplacianFixed(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, MutationManager& mm,
                                     double stepSize, RemeshBoundaryCondition bc) {
  VertexData<Vector3> vertexOffsets(mesh);
  for (Vertex v : mesh.vertices()) {
    Vector3 avgNeighbor = Vector3::zero();
    for (Vertex j : v.adjacentVertices()) avgNeighbor += geom.vertexPositions[j];
    avgNeighbor /= v.degree();
    vertexOffsets[v] = stepSize * allowedStep(geom, v, avgNeighbor - geom.vertexPositions[v], bc);
  }
  return applyMoves(mesh, mm, vertexOffsets);
}

static double smoothByCircumcenterFixed(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, MutationManager& mm,
                                        double stepSize, RemeshBoundaryCondition bc) {
  VertexData<Vector3> vertexOffsets(mesh);
  for (Vertex v : mesh.vertices()) {
    Vector3 updateDirection = Vector3::zero();
    for (Face f : v.adjacentFaces()) {
      Vector3 circum = findODTCenter(geom, f, mm);
      updateDirection += geom.faceArea(f) * (circum - geom.vertexPositions[v]);
    }
    updateDirection /= (6 * geom.vertexDualArea(v));
    vertexOffsets[v] = stepSize * allowedStep(geom, v, updateDirection, bc);
  }
  return applyMoves(mesh, mm, vertexOffsets);
}

static bool adjustEdgeLengthsFixed(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, MutationManager& mm,
                                   RemeshOptions options) {
  double flatLength = targetLength(geom, options.targetEdgeLength);
  double curvatureAdaptation = options.curvatureAdaptation;
  bool useCurvatureAdaptation = curvatureAdaptation > 0;
  double minLength = options.minRelativeLength * flatLength;

  std::vector<double> curvature;
  if (useCurvatureAdaptation) {
    curvature.assign(mesh.nVerticesCapacity(), 0.);
    for (Vertex v : mesh.vertices())
      curvature[v.getIndex()] = geom.vertexMeanCurvature(v) / geom.vertexDualArea(v);
  }
  auto threshold = [&](Edge e) -> double {
    if (!useCurvatureAdaptation) return flatLength;
    double averageH = 0;
    for (Vertex v : e.adjacentVertices()) {
      if (v.getIndex() >= curvature.size()) fail("curvature of a new vertex");
      averageH += curvature[v.getIndex()];
    }
    averageH /= 2;
    return flatLength / (std::fabs(averageH) * curvatureAdaptation + 1);
  };

  bool didSplitOrCollapse = false;
  std::vector<Edge> toSplit;
  std::vector<Edge> toCollapse;
  for (Edge e : mesh.edges()) toSplit.push_back(e);

  while (!toSplit.empty()) {
    Edge e = toSplit.back();
    toSplit.pop_back();
    double length_e = geom.edgeLength(e);
    double t = threshold(e);
    if (length_e > minLength && length_e > t * 1.5) {
      Vector3 newPos = edgeMidpoint(geom, e);
      Halfedge he = mm.splitEdge(e, newPos);
      if (he != Halfedge()) didSplitOrCollapse = true;
    } else {
      toCollapse.push_back(e);
    }
  }

  while (!toCollapse.empty()) {
    Edge e = toCollapse.back();
    toCollapse.pop_back();
    if (e == Edge() || e.isDead()) continue;
    if (geom.edgeLength(e) < threshold(e) * 0.5) {
      Vector3 newPos;
      if (!collapsePosition(geom, e, options.boundaryCondition, newPos)) continue;
      if (shouldCollapse(geom, e, newPos)) {
        Vertex v = collapse(static_cast<FixedMesh&>(mesh), geom, mm, e, newPos);
        if (v != Vertex()) didSplitOrCollapse = true;
      }
    }
  }

  mesh.compress();
  return didSplitOrCollapse;
}

static void remeshFixed(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom, MutationManager& mm,
                        RemeshOptions options) {
  options.targetEdgeLength = targetLength(geom, options.targetEdgeLength);
  bool doConnectivityChanges = true;
  for (size_t iIt = 0; iIt < options.maxIterations; iIt++) {
    if (doConnectivityChanges) doConnectivityChanges = adjustEdgeLengthsFixed(mesh, geom, mm, options);
    size_t nFlips = fixDelaunayFixed(mesh, geom, mm);
    double flowDist;
    switch (options.smoothStyle) {
    case RemeshSmoothStyle::Circumcentric:
      flowDist = smoothByCircumcenterFixed(mesh, geom, mm, 1, options.boundaryCondition);
      break;
    case RemeshSmoothStyle::Laplacian:
      flowDist = smoothByLaplacianFixed(mesh, geom, mm, 1, options.boundaryCondition);
      break;
    }
    if ((nFlips == 0) && (flowDist < 0.01 * options.targetEdgeLength)) break;
  }
  geom.refreshQuantities();
}

// === Driving

struct Input {
  std::unique_ptr<FixedMesh> mesh;
  std::unique_ptr<VertexPositionGeometry> geom;
};

static Input make(const Polygons& faces, const std::vector<Vector3>& ps, const std::string& path) {
  Input in;
  Polygons f = faces;
  std::vector<Vector3> p = ps;
  if (!path.empty()) {
    std::unique_ptr<ManifoldSurfaceMesh> m;
    std::unique_ptr<VertexPositionGeometry> g;
    std::tie(m, g) = readManifoldSurfaceMesh(path);
    f = m->getFaceVertexList();
    p.clear();
    for (Vertex v : m->vertices()) p.push_back(g->inputVertexPositions[v]);
  }
  in.mesh.reset(new FixedMesh(f));
  VertexData<Vector3> positions(*in.mesh);
  for (size_t i = 0; i < in.mesh->nVertices(); i++) positions[in.mesh->vertex(i)] = p[i];
  in.geom.reset(new VertexPositionGeometry(*in.mesh, positions));
  return in;
}

static bool samePositions(Input& a, Input& b) {
  if (a.mesh->nVertices() != b.mesh->nVertices()) return false;
  for (size_t i = 0; i < a.mesh->nVertices(); i++) {
    Vector3 p = a.geom->inputVertexPositions[a.mesh->vertex(i)];
    Vector3 q = b.geom->inputVertexPositions[b.mesh->vertex(i)];
    if (std::memcmp(&p, &q, sizeof(Vector3)) != 0) return false;
  }
  return true;
}

static void emit(const std::string& name, const Polygons& faces, const std::vector<Vector3>& ps,
                 const std::string& path = "") {
  std::printf("mesh %s\n", name.c_str());
  if (path.empty()) {
    putFaces(faces);
    std::string s = "positions " + std::to_string(3 * ps.size());
    for (Vector3 p : ps) s += bits(p.x) + bits(p.y) + bits(p.z);
    std::printf("%s\n", s.c_str());
  } else {
    std::printf("file %s\n", path.c_str());
  }

  {
    Input in = make(faces, ps, path);
    MutationManager mm(*in.mesh, *in.geom);
    size_t n = fixDelaunayFixed(*in.mesh, *in.geom, mm);
    Input gc = make(faces, ps, path);
    size_t nGc = fixDelaunay(*gc.mesh, *gc.geom);
    if (n != nGc || in.mesh->getFaceVertexList() != gc.mesh->getFaceVertexList())
      fail("geometry-central's fixDelaunay differs");
    putResult("fix_delaunay", (double)n, *in.mesh, *in.geom);
  }

  const RemeshBoundaryCondition bcs[3] = {RemeshBoundaryCondition::Fixed, RemeshBoundaryCondition::Tangential,
                                          RemeshBoundaryCondition::Free};
  const char* bcNames[3] = {"fixed", "tangential", "free"};
  for (int k = 0; k < 3; k++) {
    for (int style = 0; style < 2; style++) {
      Input in = make(faces, ps, path);
      MutationManager mm(*in.mesh, *in.geom);
      Input gc = make(faces, ps, path);
      double moved, movedGc;
      if (style == 0) {
        moved = smoothByLaplacianFixed(*in.mesh, *in.geom, mm, 1, bcs[k]);
        movedGc = smoothByLaplacian(*gc.mesh, *gc.geom, 1, bcs[k]);
      } else {
        moved = smoothByCircumcenterFixed(*in.mesh, *in.geom, mm, 1, bcs[k]);
        movedGc = smoothByCircumcenter(*gc.mesh, *gc.geom, 1, bcs[k]);
      }
      if (moved != movedGc || !samePositions(in, gc)) fail("geometry-central's smoothing differs");
      std::string kind = std::string(style == 0 ? "laplacian_" : "circumcenter_") + bcNames[k];
      putResult(kind.c_str(), moved, *in.mesh, *in.geom);
    }
  }
  {
    Input in = make(faces, ps, path);
    MutationManager mm(*in.mesh, *in.geom);
    double moved = smoothByLaplacianFixed(*in.mesh, *in.geom, mm, 0.5, RemeshBoundaryCondition::Tangential);
    putResult("laplacian_half", moved, *in.mesh, *in.geom);
  }

  auto adjust = [&](const char* kind, RemeshOptions o) {
    Input in = make(faces, ps, path);
    MutationManager mm(*in.mesh, *in.geom);
    bool changed = adjustEdgeLengthsFixed(*in.mesh, *in.geom, mm, o);
    in.geom->refreshQuantities();
    putResult(kind, changed ? 1. : 0., *in.mesh, *in.geom);
  };
  adjust("adjust", RemeshOptions());
  {
    RemeshOptions o;
    o.targetEdgeLength = -0.6;
    adjust("adjust_fine", o);
  }
  {
    RemeshOptions o;
    o.curvatureAdaptation = 0.1;
    o.boundaryCondition = RemeshBoundaryCondition::Free;
    adjust("adjust_curvature", o);
  }

  auto doRemesh = [&](const char* kind, RemeshOptions o) {
    Input in = make(faces, ps, path);
    MutationManager mm(*in.mesh, *in.geom);
    remeshFixed(*in.mesh, *in.geom, mm, o);
    putResult(kind, 0., *in.mesh, *in.geom);
  };
  doRemesh("remesh", RemeshOptions());
  {
    RemeshOptions o;
    o.targetEdgeLength = -0.8;
    o.smoothStyle = RemeshSmoothStyle::Laplacian;
    o.boundaryCondition = RemeshBoundaryCondition::Fixed;
    doRemesh("remesh_laplacian_fixed", o);
  }
  {
    RemeshOptions o;
    o.targetEdgeLength = -1.2;
    o.curvatureAdaptation = 0.1;
    o.boundaryCondition = RemeshBoundaryCondition::Free;
    o.maxIterations = 5;
    doRemesh("remesh_curvature", o);
  }
  std::printf("end\n");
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

int main() {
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
    emit("wavy_grid", grid(n, m), ps);
  }
  {
    // a flat square with jittered interior and sides (corners exact)
    size_t n = 9;
    std::vector<Vector3> ps;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < n; j++) {
        double x = double(i) / (n - 1), y = double(j) / (n - 1);
        if (i != 0 && i != n - 1) x += 0.25 * std::sin(7.1 * i + 3.3 * j) / (n - 1);
        if (j != 0 && j != n - 1) y += 0.25 * std::cos(5.3 * i + 2.9 * j) / (n - 1);
        ps.push_back(Vector3{x, y, 0});
      }
    emit("square", grid(n, n), ps);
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
    emit("jittered_torus", f, ps);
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
    emit("cap", f, ps);
  }
  emit("bob_small", {}, {}, "tests/meshes/bob_small.ply");
  return 0;
}
