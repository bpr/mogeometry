// Reference values for tests/test_subdivide.mojo: geometry-central's
// subdivision (linear, Catmull-Clark, Loop) on a few meshes. Build and run
// with `pixi run -e ref ref-data subdivide` (from the repository root,
// which has tests/meshes/).
//
// geometry-central's Catmull-Clark and Loop are wrong in places (see
// mogeometry/surface/subdivide.mojo's doc string), so besides its own
// results this driver writes those of two copies of its code with the
// port's corrections:
//
//   linear         linearSubdivide as is
//   catmull_clark  catmullClarkSubdivide with the Catmull-Clark edge points
//                  ((f1 + f2 + v1 + v2) / 4, not (f1 + f2) / 2) and vertex
//                  rule (R the mean of the edge midpoints, not of the edge
//                  points), and the boundary rules (midpoints on boundary
//                  edges; 3/4 a boundary vertex plus 1/8 each of its two
//                  boundary neighbors)
//   loop           loopSubdivide with Loop's boundary vertex rule (as above;
//                  geometry-central applies the interior one) and its flips
//                  through the MutationManager (geometry-central flips the
//                  mesh directly, so a policy does not see them)
//   loop_gc        loopSubdivide as is, on closed meshes (where the rules
//                  agree): its faces only, since the driver checks that its
//                  positions equal `loop`'s bit for bit (its single flips
//                  label the faces otherwise than the manager's triple ones)
//
// The Catmull-Clark copy's connectivity is linearSubdivide's (the same
// mutations), which the driver checks.
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines
//   DEGREE V0 V1 ...                   and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   result KIND                       (one per subdivision)
//   faces F                           (each face from its halfedge's tail)
//   DEGREE V0 V1 ...
//   edges N A0 B0 A1 B1 ...           (each edge's halfedge's tail and tip;
//                                      not for loop_gc)
//   positions N X0 Y0 Z0 ...          (not for loop_gc)
//   done
//   end
//
// Every double is written as its bit pattern (a decimal int64), so the
// values are exactly geometry-central's.

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/mutation_manager.h"
#include "geometrycentral/surface/subdivide.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static void putFaces(const Polygons& faces) {
  std::printf("faces %zu\n", faces.size());
  for (const auto& f : faces) {
    std::printf("%zu", f.size());
    for (size_t v : f) std::printf(" %zu", v);
    std::printf("\n");
  }
}

static void putPositions(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom) {
  std::string s = "positions " + std::to_string(3 * mesh.nVertices());
  for (Vertex v : mesh.vertices()) {
    Vector3 p = geom.inputVertexPositions[v];
    s += bits(p.x) + bits(p.y) + bits(p.z);
  }
  std::printf("%s\n", s.c_str());
}

static void putResult(const char* kind, ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom) {
  std::printf("result %s\n", kind);
  putFaces(mesh.getFaceVertexList());
  std::string s = "edges " + std::to_string(2 * mesh.nEdges());
  for (Edge e : mesh.edges()) {
    s += " " + std::to_string(e.halfedge().tailVertex().getIndex()) + " " +
         std::to_string(e.halfedge().tipVertex().getIndex());
  }
  std::printf("%s\n", s.c_str());
  putPositions(mesh, geom);
  std::printf("done\n");
}

static void fail(const char* what) {
  std::fprintf(stderr, "%s\n", what);
  std::exit(1);
}

// The two boundary neighbors of a boundary vertex.
static Vector3 boundaryNeighborSum(VertexData<Vector3>& pos, Vertex v) {
  Vector3 s = Vector3::zero();
  for (Halfedge h : v.outgoingHalfedges()) {
    if (!h.isInterior() || !h.twin().isInterior()) s += pos[h.tipVertex()];
  }
  return s;
}

// === Corrected copies of geometry-central's code (src/surface/subdivide.cpp)

static void catmullClarkFixed(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geo) {
  VertexData<Vector3>& pos = geo.inputVertexPositions;
  VertexData<Vector3> newPositions(mesh);

  FaceData<Vector3> splitFacePositions(mesh);
  for (Face f : mesh.faces()) {
    double D = (double)f.degree();
    splitFacePositions[f] = Vector3::zero();
    for (Vertex v : f.adjacentVertices()) {
      splitFacePositions[f] += geo.inputVertexPositions[v] / D;
    }
  }

  EdgeData<Vector3> splitEdgePositions(mesh);
  for (Edge e : mesh.edges()) {
    Vector3 a = pos[e.halfedge().tailVertex()], b = pos[e.halfedge().tipVertex()];
    if (e.isBoundary()) {
      splitEdgePositions[e] = (a + b) / 2.;
    } else {
      splitEdgePositions[e] =
          (a + b + splitFacePositions[e.halfedge().face()] + splitFacePositions[e.halfedge().twin().face()]) / 4.;
    }
  }

  for (Vertex v : mesh.vertices()) {
    Vector3 S = pos[v];
    if (v.isBoundary()) {
      newPositions[v] = 0.75 * S + 0.125 * boundaryNeighborSum(pos, v);
      continue;
    }
    double D = (double)v.degree();
    Vector3 R = Vector3::zero();
    for (Halfedge h : v.outgoingHalfedges()) {
      R += ((S + pos[h.tipVertex()]) / 2.) / D;
    }
    Vector3 Q = Vector3::zero();
    for (Face f : v.adjacentFaces()) {
      Q += splitFacePositions[f] / D;
    }
    newPositions[v] = (Q + 2 * R + (D - 3) * S) / D;
  }

  // From here on, geometry-central's code as is
  VertexData<bool> isOrigVert(mesh, true);
  EdgeData<bool> isOrigEdge(mesh, true);
  for (Edge e : mesh.edges()) {
    if (!isOrigEdge[e]) continue;
    Vector3 newPos = splitEdgePositions[e];
    Halfedge newHe = mesh.insertVertexAlongEdge(e);
    Vertex newV = newHe.vertex();
    isOrigVert[newV] = false;
    isOrigEdge[newHe.edge()] = false;
    isOrigEdge[newHe.twin().next().edge()] = false;
    newPositions[newV] = newPos;
  }

  FaceData<bool> isOrigFace(mesh, true);
  for (Face f : mesh.faces()) {
    if (!isOrigFace[f]) continue;
    Vector3 newPos = splitFacePositions[f];
    Vertex newV = mesh.insertVertex(f);
    isOrigVert[newV] = false;
    newPositions[newV] = newPos;
    for (Face f : newV.adjacentFaces()) {
      isOrigFace[f] = false;
    }
    std::vector<Halfedge> incomingHalfedges;
    for (Halfedge he : newV.incomingHalfedges()) {
      incomingHalfedges.push_back(he);
    }
    for (Halfedge he : incomingHalfedges) {
      if (isOrigVert[he.vertex()]) {
        Face mergedF = mesh.removeEdge(he.edge());
        if (mergedF == Face()) fail("merge was impossible?");
        isOrigFace[mergedF] = false;
      }
    }
  }

  mesh.compress();
  geo.inputVertexPositions = newPositions;
  geo.refreshQuantities();
}

static void loopFixed(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geo) {
  MutationManager mm(mesh, geo);
  VertexData<Vector3>& pos = geo.inputVertexPositions;
  VertexData<bool> isOrigVert(mesh, true);
  EdgeData<bool> isOrigEdge(mesh, true);

  VertexData<Vector3> newPositions(mesh);
  for (Vertex v : mesh.vertices()) {
    if (v.isBoundary()) {
      newPositions[v] = 0.75 * pos[v] + 0.125 * boundaryNeighborSum(pos, v);
      continue;
    }
    double n = (double)v.degree();
    double u = (n == 3) ? 3. / 16. : 3. / (8. * n);
    newPositions[v] = (1 - n * u) * pos[v];
    for (Vertex w : v.adjacentVertices()) {
      newPositions[v] += u * pos[w];
    }
  }

  EdgeData<Vector3> splitVertexPositions(mesh);
  for (Edge e : mesh.edges()) {
    if (e.isBoundary()) {
      splitVertexPositions[e] = (pos[e.halfedge().tailVertex()] + pos[e.halfedge().tipVertex()]) / 2.;
    } else {
      std::array<Vertex, 2> ends{e.halfedge().tailVertex(), e.halfedge().tipVertex()};
      std::array<Vertex, 2> sides{e.halfedge().next().next().vertex(), e.halfedge().twin().next().next().vertex()};
      splitVertexPositions[e] = 3. / 8. * (pos[ends[0]] + pos[ends[1]]) + 1. / 8. * (pos[sides[0]] + pos[sides[1]]);
    }
  }

  std::vector<Edge> toFlip;
  for (Edge e : mesh.edges()) {
    if (!isOrigEdge[e]) continue;
    Vertex oldA = e.halfedge().tipVertex();
    Vertex oldB = e.halfedge().tailVertex();
    Vector3 newPos = splitVertexPositions[e];
    Vertex newV = mm.splitEdge(e, newPos).vertex();
    isOrigVert[newV] = false;
    newPositions[newV] = newPos;
    for (Edge e : newV.adjacentEdges()) {
      isOrigEdge[e] = false;
      Vertex otherV = e.otherVertex(newV);
      if (isOrigVert[otherV] && otherV != oldA && otherV != oldB) {
        toFlip.push_back(e);
      }
    }
  }

  for (Edge e : toFlip) {
    if (!mm.flipEdge(e)) fail("flip failed");
  }

  mesh.compress();
  geo.inputVertexPositions = newPositions;
  geo.refreshQuantities();
}

// === Driving

struct Input {
  std::unique_ptr<ManifoldSurfaceMesh> mesh;
  std::unique_ptr<VertexPositionGeometry> geom;
};

static Input make(const Polygons& faces, const std::vector<Vector3>& ps, const std::string& path) {
  Input in;
  if (!path.empty()) {
    std::tie(in.mesh, in.geom) = readManifoldSurfaceMesh(path);
    return in;
  }
  in.mesh.reset(new ManifoldSurfaceMesh(faces));
  VertexData<Vector3> positions(*in.mesh);
  for (size_t i = 0; i < in.mesh->nVertices(); i++) positions[in.mesh->vertex(i)] = ps[i];
  in.geom.reset(new VertexPositionGeometry(*in.mesh, positions));
  return in;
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

  Input linear = make(faces, ps, path);
  bool triangular = linear.mesh->isTriangular();
  bool closed = !linear.mesh->hasBoundary();
  linearSubdivide(*linear.mesh, *linear.geom);
  putResult("linear", *linear.mesh, *linear.geom);

  Input cc = make(faces, ps, path);
  catmullClarkFixed(*cc.mesh, *cc.geom);
  if (cc.mesh->getFaceVertexList() != linear.mesh->getFaceVertexList()) fail("Catmull-Clark connectivity differs");
  putResult("catmull_clark", *cc.mesh, *cc.geom);

  if (triangular) {
    Input loop = make(faces, ps, path);
    loopFixed(*loop.mesh, *loop.geom);
    putResult("loop", *loop.mesh, *loop.geom);
    if (closed) {
      Input gc = make(faces, ps, path);
      loopSubdivide(*gc.mesh, *gc.geom);
      if (gc.mesh->nVertices() != loop.mesh->nVertices()) fail("Loop vertex counts differ");
      for (size_t i = 0; i < gc.mesh->nVertices(); i++) {
        Vector3 a = gc.geom->inputVertexPositions[gc.mesh->vertex(i)];
        Vector3 b = loop.geom->inputVertexPositions[loop.mesh->vertex(i)];
        if (std::memcmp(&a, &b, sizeof(Vector3)) != 0) fail("Loop positions differ");
      }
      std::printf("result loop_gc\n");
      putFaces(gc.mesh->getFaceVertexList());
      std::printf("done\n");
    }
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

static std::vector<Vector3> torusPositions(size_t n, size_t m) {
  std::vector<Vector3> ps;
  for (size_t i = 0; i < n; i++)
    for (size_t j = 0; j < m; j++) {
      double u = 2 * PI * (i + 0.3 * std::sin(7.3 * i + 3.1 * j)) / n;
      double v = 2 * PI * (j + 0.3 * std::cos(5.1 * i + 2.3 * j)) / m;
      double R = 1.0, r = 0.4;
      ps.push_back(Vector3{(R + r * std::cos(v)) * std::cos(u), (R + r * std::cos(v)) * std::sin(u), r * std::sin(v)});
    }
  return ps;
}

int main() {
  emit("octahedron", {{0, 1, 2}, {0, 2, 3}, {0, 3, 4}, {0, 4, 1}, {5, 2, 1}, {5, 3, 2}, {5, 4, 3}, {5, 1, 4}},
       {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}, {-1, 0, 0}, {0, -1, 0}, {0, 0, -1}});
  {
    size_t n = 7, m = 6;
    std::vector<Vector3> ps;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++) {
        double x = 2.0 * i / (n - 1) + 0.03 * std::sin(3.0 * j + i);
        double y = 1.5 * j / (m - 1) + 0.02 * std::cos(2.0 * i + j);
        double z = 0.3 * std::sin(1.3 * x) * std::cos(0.9 * y) + 0.1 * x * y;
        ps.push_back(Vector3{x, y, z});
      }
    emit("wavy_grid", grid(n, m), ps);
  }
  {
    size_t n = 10, m = 6;
    Polygons f;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++) {
        size_t a = i * m + j, b = ((i + 1) % n) * m + j, c = ((i + 1) % n) * m + (j + 1) % m, d = i * m + (j + 1) % m;
        f.push_back({a, b, c}), f.push_back({a, c, d});
      }
    emit("jittered_torus", f, torusPositions(n, m));
  }
  emit("bob_small", {}, {}, "tests/meshes/bob_small.ply");
  emit("cube", {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}},
       {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}});
  {
    // A pentagon, a ring of quads around it, and a triangle on each quad's
    // outer edge: an open disk with corners, faces of three degrees
    Polygons f;
    std::vector<Vector3> ps;
    for (size_t k = 0; k < 5; k++) {
      double a = 2 * PI * k / 5;
      ps.push_back(Vector3{std::cos(a), std::sin(a), 0.1 * std::cos(3 * a)});
    }
    for (size_t k = 0; k < 5; k++) {
      double a = 2 * PI * k / 5 + 0.1;
      ps.push_back(Vector3{2.2 * std::cos(a), 2 * std::sin(a), 0.3 * std::sin(2 * a)});
    }
    for (size_t k = 0; k < 5; k++) {
      double a = 2 * PI * (k + 0.5) / 5;
      ps.push_back(Vector3{3.2 * std::cos(a), 3 * std::sin(a), -0.2});
    }
    f.push_back({0, 1, 2, 3, 4});
    for (size_t k = 0; k < 5; k++) {
      size_t k1 = (k + 1) % 5;
      f.push_back({k, 5 + k, 5 + k1, k1});
      f.push_back({5 + k, 10 + k, 5 + k1});
    }
    emit("flower", f, ps);
  }
  {
    size_t n = 8, m = 5;
    Polygons f;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++) {
        size_t a = i * m + j, b = ((i + 1) % n) * m + j, c = ((i + 1) % n) * m + (j + 1) % m, d = i * m + (j + 1) % m;
        f.push_back({a, b, c, d});
      }
    emit("quad_torus", f, torusPositions(n, m));
  }
  return 0;
}
