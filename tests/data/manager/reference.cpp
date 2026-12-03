// Reference MutationManager scripts for tests/test_mutation.mojo: geometry-
// central's MutationManager on a mesh with positions (or connectivity only),
// with constraints set and a policy that records every callback, running a
// script of flips, edge splits and collapses (by parameter, by position, by
// both), face splits, and vertex moves. Build and run with `pixi run -e ref
// ref-data`; the first argument is the geometry-central checkout.
//
// Output, one record per script:
//
//   script NAME KIND                   (KIND: geometry or connectivity)
//   faces F
//   DEGREE V0 V1 ...                   (F lines: the starting mesh)
//   positions N X0 Y0 Z0 ...           (geometry only; N = 3 * vertices)
//   op NAME INTS... ; DOUBLES... = RESULT   (RESULT: an element index, -1
//                                       for none, 0/1, or `threw`)
//   ev NAME INTS... ; DOUBLES...       (a callback, written as it happens:
//                                       before the line of its op)
//   state ... endstate                 (the mesh's raw arrays, as in
//                                       tests/data/mutation)
//   moved N V X Y Z ...                (geometry only: each live vertex's
//                                       index and position)
//   constraint NAME N X0 X1 ...        (each constraint over the live
//                                       elements, 0/1)
//   end
//
// Doubles are bit patterns (decimal int64). The constraints, set on the
// starting (compressed) mesh by element index: vertices with i % 9 == 4 may
// not move, edges with i % 7 == 3 may not be split, i % 5 == 1 collapsed,
// i % 6 == 2 flipped, faces with i % 8 == 5 split; new elements may, except
// that new edges may not be collapsed (that default is false).
//
// Each op picks its element among the live ones, the k-th op the one at
// (37 k + 11) mod count; the Mojo test reads the index from the op line.

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/mutation_manager.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;

using Polygons = std::vector<std::vector<size_t>>;

static long long ind(size_t i) { return i == INVALID_IND ? -1 : (long long)i; }

static long long bits(double x) {
  int64_t b;
  std::memcpy(&b, &x, 8);
  return (long long)b;
}

static void putLine(const char* kind, const std::string& name, const std::vector<long long>& ints,
                    const std::vector<double>& doubles) {
  std::printf("%s %s", kind, name.c_str());
  for (long long i : ints) std::printf(" %lld", i);
  std::printf(" ;");
  for (double x : doubles) std::printf(" %lld", bits(x));
}

static void putArray(const char* name, const std::vector<long long>& xs) {
  std::printf("%s %zu", name, xs.size());
  for (long long x : xs) std::printf(" %lld", x);
  std::printf("\n");
}

// The mesh's raw arrays, as tests/data/mutation/reference.cpp writes them
static void emitState(ManifoldSurfaceMesh& mesh) {
  mesh.validateConnectivity();
  long long nInterior = 0;
  for (Halfedge he : mesh.halfedges()) nInterior += he.isInterior();
  std::printf("state\n");
  putArray("counts", {(long long)mesh.nVertices(), (long long)mesh.nEdges(), (long long)mesh.nFaces(),
                      (long long)mesh.nHalfedges(), nInterior, (long long)mesh.nBoundaryLoops()});
  putArray("capacities", {(long long)mesh.nVerticesCapacity(), (long long)mesh.nHalfedgesCapacity(),
                          (long long)mesh.nEdgesCapacity(), (long long)mesh.nFacesCapacity(),
                          (long long)mesh.nBoundaryLoopsCapacity()});
  putArray("index_sizes", {(long long)mesh.vertexIndexSize(), (long long)mesh.halfedgeIndexSize(),
                           (long long)mesh.edgeIndexSize(), (long long)mesh.faceIndexSize(),
                           (long long)mesh.boundaryLoopIndexSize()});
  putArray("compressed", {(long long)mesh.isCompressed()});
  std::vector<long long> heNext, heVertex, heFace, vHalfedge, fHalfedge, blHalfedge;
  for (size_t i = 0; i < mesh.halfedgeIndexSize(); i++) {
    Halfedge he = mesh.halfedge(i);
    heNext.push_back(ind(he.next().getIndex()));
    heVertex.push_back(ind(he.vertex().getIndex()));
    heFace.push_back(ind(he.face().getIndex()));
  }
  for (size_t i = 0; i < mesh.vertexIndexSize(); i++) vHalfedge.push_back(ind(mesh.vertex(i).halfedge().getIndex()));
  for (size_t i = 0; i < mesh.faceIndexSize(); i++) fHalfedge.push_back(ind(mesh.face(i).halfedge().getIndex()));
  for (size_t i = 0; i < mesh.boundaryLoopIndexSize(); i++)
    blHalfedge.push_back(ind(mesh.boundaryLoop(i).halfedge().getIndex()));
  putArray("he_next", heNext);
  putArray("he_vertex", heVertex);
  putArray("he_face", heFace);
  putArray("v_halfedge", vHalfedge);
  putArray("f_halfedge", fHalfedge);
  putArray("bl_halfedge", blHalfedge);
  std::printf("endstate\n");
}

// A policy that writes every callback
struct Recorder : public VertexRepositionPolicy,
                  public EdgeFlipPolicy,
                  public EdgeSplitPolicy,
                  public EdgeCollapsePolicy,
                  public FaceSplitPolicy {
  static void ev(const char* name, const std::vector<long long>& ints, const std::vector<double>& doubles) {
    putLine("ev", name, ints, doubles);
    std::printf("\n");
  }
  void beforeVertexReposition(const Vertex& v, const Vector3& o) override {
    ev("before_reposition", {ind(v.getIndex())}, {o.x, o.y, o.z});
  }
  void beforeEdgeFlip(const Edge& e) override { ev("before_flip", {ind(e.getIndex())}, {}); }
  void afterEdgeFlip(const Edge& e) override { ev("after_flip", {ind(e.getIndex())}, {}); }
  void beforeEdgeSplit(const Edge& e, const double& t) override { ev("before_split", {ind(e.getIndex())}, {t}); }
  void afterEdgeSplit(const Halfedge& he1, const Halfedge& he2, const double& t) override {
    ev("after_split", {ind(he1.getIndex()), ind(he2.getIndex())}, {t});
  }
  void beforeEdgeCollapse(const Edge& e, const double& t) override {
    ev("before_collapse", {ind(e.getIndex())}, {t});
  }
  void afterEdgeCollapse(const Vertex& v, const double& t) override { ev("after_collapse", {ind(v.getIndex())}, {t}); }
  void beforeFaceSplit(const Face& f, const std::vector<double>& b) override {
    ev("before_face_split", {ind(f.getIndex())}, b);
  }
  void afterFaceSplit(const Vertex& v, const std::vector<double>& b) override {
    ev("after_face_split", {ind(v.getIndex())}, b);
  }
};

template <typename E, typename R>
static E pick(R range, size_t k) {
  std::vector<E> live;
  for (E e : range) live.push_back(e);
  return live[(37 * k + 11) % live.size()];
}

// Run one op: its callbacks print as it runs, then its line
static void op(const std::string& name, const std::vector<long long>& ints, const std::vector<double>& doubles,
               std::function<long long()> f) {
  long long r = 0;
  bool threw = false;
  try {
    r = f();
  } catch (const std::exception&) {
    threw = true;
  }
  putLine("op", name, ints, doubles);
  if (threw)
    std::printf(" = threw\n");
  else
    std::printf(" = %lld\n", r);
}

static void setConstraints(MutationManager& mm, ManifoldSurfaceMesh& mesh) {
  VertexData<bool> rep(mesh, true);
  for (Vertex v : mesh.vertices()) rep[v] = v.getIndex() % 9 != 4;
  mm.setRepositionableVertices(rep, true);
  EdgeData<bool> split(mesh, true), collapse(mesh, true), flip(mesh, true);
  for (Edge e : mesh.edges()) {
    split[e] = e.getIndex() % 7 != 3;
    collapse[e] = e.getIndex() % 5 != 1;
    flip[e] = e.getIndex() % 6 != 2;
  }
  mm.setSplittableEdges(split, true);
  mm.setCollapsibleEdges(collapse, false);
  mm.setFlippableEdges(flip, true);
  FaceData<bool> faceSplit(mesh, true);
  for (Face f : mesh.faces()) faceSplit[f] = f.getIndex() % 8 != 5;
  mm.setSplittableFaces(faceSplit, true);
}

static void emitConstraints(MutationManager& mm, ManifoldSurfaceMesh& mesh) {
  std::vector<long long> rep, split, collapse, flip, faceSplit;
  for (Vertex v : mesh.vertices()) rep.push_back(mm.repositionableVertices[v]);
  for (Edge e : mesh.edges()) {
    split.push_back(mm.splittableEdges[e]);
    collapse.push_back(mm.collapsibleEdges[e]);
    flip.push_back(mm.flippableEdges[e]);
  }
  for (Face f : mesh.faces()) faceSplit.push_back(mm.splittableFaces[f]);
  putArray("constraint repositionable_vertices", rep);
  putArray("constraint splittable_edges", split);
  putArray("constraint collapsible_edges", collapse);
  putArray("constraint flippable_edges", flip);
  putArray("constraint splittable_faces", faceSplit);
}

static void putFaces(const Polygons& faces) {
  std::printf("faces %zu\n", faces.size());
  for (const auto& f : faces) {
    std::printf("%zu", f.size());
    for (size_t v : f) std::printf(" %zu", v);
    std::printf("\n");
  }
}

// A script on a mesh with positions
static void geometryScript(const std::string& name, const Polygons& faces, const std::vector<Vector3>& ps,
                           size_t nOps) {
  ManifoldSurfaceMesh mesh(faces);
  VertexData<Vector3> positions(mesh);
  for (size_t i = 0; i < mesh.nVertices(); i++) positions[mesh.vertex(i)] = ps[i];
  VertexPositionGeometry geom(mesh, positions);
  std::printf("script %s geometry\n", name.c_str());
  putFaces(faces);
  std::printf("positions %zu", 3 * ps.size());
  for (Vector3 p : ps) std::printf(" %lld %lld %lld", bits(p.x), bits(p.y), bits(p.z));
  std::printf("\n");

  MutationManager mm(mesh, geom);
  setConstraints(mm, mesh);
  mm.registerPolicy(new Recorder());
  VertexData<Vector3>& pos = geom.vertexPositions;

  for (size_t k = 0; k < nOps; k++) {
    switch (k % 8) {
    case 0: {
      Edge e = pick<Edge>(mesh.edges(), k);
      op("split_t", {ind(e.getIndex())}, {0.3}, [&]() { return ind(mm.splitEdge(e, 0.3).getIndex()); });
      break;
    }
    case 1: {
      Edge e = pick<Edge>(mesh.edges(), k);
      Vector3 p = 0.3 * pos[e.halfedge().tailVertex()] + 0.7 * pos[e.halfedge().tipVertex()] +
                  Vector3{0.001, 0.002, -0.001};
      op("split_p", {ind(e.getIndex())}, {p.x, p.y, p.z}, [&]() { return ind(mm.splitEdge(e, p).getIndex()); });
      break;
    }
    case 2: {
      Edge e = pick<Edge>(mesh.edges(), k);
      Vector3 p = 0.55 * pos[e.halfedge().tailVertex()] + 0.45 * pos[e.halfedge().tipVertex()];
      op("split_tp", {ind(e.getIndex())}, {0.4, p.x, p.y, p.z},
         [&]() { return ind(mm.splitEdge(e, 0.4, p).getIndex()); });
      break;
    }
    case 3: {
      Edge e = pick<Edge>(mesh.edges(), k);
      op("flip", {ind(e.getIndex())}, {}, [&]() { return (long long)mm.flipEdge(e); });
      break;
    }
    case 4: {
      Edge e = pick<Edge>(mesh.edges(), k);
      op("collapse_t", {ind(e.getIndex())}, {0.5}, [&]() { return ind(mm.collapseEdge(e, 0.5).getIndex()); });
      break;
    }
    case 5: {
      Edge e = pick<Edge>(mesh.edges(), k);
      Vector3 p = 0.5 * (pos[e.halfedge().tailVertex()] + pos[e.halfedge().tipVertex()]) + Vector3{0., 0., 0.001};
      op("collapse_p", {ind(e.getIndex())}, {p.x, p.y, p.z},
         [&]() { return ind(mm.collapseEdge(e, p).getIndex()); });
      break;
    }
    case 6: {
      Face f = pick<Face>(mesh.faces(), k);
      std::vector<double> b{0.2, 0.3, 0.5};
      op("split_face", {ind(f.getIndex())}, b, [&]() { return ind(mm.splitFace(f, b).getIndex()); });
      break;
    }
    case 7: {
      Vertex v = pick<Vertex>(mesh.vertices(), k);
      Vector3 o{0.001 * (k % 3), -0.002, 0.0005};
      op("reposition", {ind(v.getIndex())}, {o.x, o.y, o.z}, [&]() { return (long long)mm.repositionVertex(v, o); });
      break;
    }
    }
  }
  emitState(mesh);
  std::vector<long long> moved;
  for (Vertex v : mesh.vertices()) {
    moved.push_back(ind(v.getIndex()));
    moved.push_back(bits(pos[v].x));
    moved.push_back(bits(pos[v].y));
    moved.push_back(bits(pos[v].z));
  }
  putArray("moved", moved);
  emitConstraints(mm, mesh);
  std::printf("end\n");
}

// A script on connectivity alone (a manager without a geometry)
static void connectivityScript(const std::string& name, const Polygons& faces, size_t nOps) {
  ManifoldSurfaceMesh mesh(faces);
  std::printf("script %s connectivity\n", name.c_str());
  putFaces(faces);
  MutationManager mm(mesh);
  setConstraints(mm, mesh);
  mm.registerPolicy(new Recorder());
  for (size_t k = 0; k < nOps; k++) {
    switch (k % 4) {
    case 0: {
      Edge e = pick<Edge>(mesh.edges(), k);
      op("split_t", {ind(e.getIndex())}, {0.3}, [&]() { return ind(mm.splitEdge(e, 0.3).getIndex()); });
      break;
    }
    case 1: {
      Edge e = pick<Edge>(mesh.edges(), k);
      op("flip", {ind(e.getIndex())}, {}, [&]() { return (long long)mm.flipEdge(e); });
      break;
    }
    case 2: {
      Edge e = pick<Edge>(mesh.edges(), k);
      op("collapse_t", {ind(e.getIndex())}, {0.5}, [&]() { return ind(mm.collapseEdge(e, 0.5).getIndex()); });
      break;
    }
    case 3: {
      Face f = pick<Face>(mesh.faces(), k);
      std::vector<double> b{0.2, 0.3, 0.5};
      op("split_face", {ind(f.getIndex())}, b, [&]() { return ind(mm.splitFace(f, b).getIndex()); });
      break;
    }
    }
  }
  emitState(mesh);
  emitConstraints(mm, mesh);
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

static Polygons torus(size_t n, size_t m) {
  Polygons f;
  for (size_t i = 0; i < n; i++)
    for (size_t j = 0; j < m; j++) {
      size_t a = i * m + j, b = ((i + 1) % n) * m + j, c = ((i + 1) % n) * m + (j + 1) % m, d = i * m + (j + 1) % m;
      f.push_back({a, b, c}), f.push_back({a, c, d});
    }
  return f;
}

int main(int argc, char** argv) {
  geometryScript("wavy_grid", grid(8, 7), wavy(8, 7), 120);
  {
    std::unique_ptr<ManifoldSurfaceMesh> mesh;
    std::unique_ptr<VertexPositionGeometry> geom;
    std::tie(mesh, geom) = readManifoldSurfaceMesh("tests/meshes/bob_small.ply");
    std::vector<Vector3> ps;
    for (Vertex v : mesh->vertices()) ps.push_back(geom->vertexPositions[v]);
    geometryScript("bob_small", mesh->getFaceVertexList(), ps, 400);
  }
  connectivityScript("torus", torus(9, 7), 120);
  return 0;
}
