// Reference values for tests/test_surgery.mojo: geometry-central's
// cutAlongEdges on trees of edges inside a few meshes, the cuts it handles
// (its separateEdge throws on an edge whose ends are both on the boundary,
// so the tree may not touch the boundary or close a cycle). Build and run
// with `pixi run -e ref ref-data surgery` (from the repository root, which
// has tests/meshes/).
//
// Each tree is the breadth-first tree of the edges within a few rings of a
// vertex (each vertex's first edge reached), so it is connected and has no
// cycle. The driver checks that geometry-central cut every edge of it (each
// a boundary edge afterward) and, since it clears the parent of every
// exterior halfedge, writes the parents of the interior halfedges only (the
// port keeps the input's boundary halfedges' parents).
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines)
//   3 V0 V1 V2
//   cut N E0 E1 ...                   (one per cut: the edges, in index order)
//   faces F                           (the cut mesh, each face from its
//   3 V0 V1 V2                         halfedge's tail)
//   edges N A0 B0 A1 B1 ...           (each edge's halfedge's tail and tip)
//   loops L                           (its number of boundary loops)
//   parents N P0 P1 ...               (each halfedge's parent's index, -1 for
//                                      an exterior halfedge)
//   done
//   end

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/surgery.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <algorithm>
#include <queue>
#include <string>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;

using Polygons = std::vector<std::vector<size_t>>;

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

// The breadth-first tree of the edges within `rings` rings of `center`.
static std::vector<size_t> tree(ManifoldSurfaceMesh& mesh, size_t center, int rings) {
  VertexData<int> depth(mesh, -1);
  std::vector<size_t> edges;
  std::queue<Vertex> q;
  depth[mesh.vertex(center)] = 0;
  q.push(mesh.vertex(center));
  while (!q.empty()) {
    Vertex v = q.front();
    q.pop();
    if (depth[v] == rings) continue;
    for (Halfedge h : v.outgoingHalfedges()) {
      Vertex w = h.tipVertex();
      if (depth[w] >= 0) continue;
      depth[w] = depth[v] + 1;
      edges.push_back(h.edge().getIndex());
      q.push(w);
    }
  }
  std::sort(edges.begin(), edges.end());
  return edges;
}

static void emitCut(ManifoldSurfaceMesh& mesh, const std::vector<size_t>& edges) {
  std::printf("cut %zu", edges.size());
  for (size_t e : edges) std::printf(" %zu", e);
  std::printf("\n");
  EdgeData<char> cut(mesh, false);
  for (size_t e : edges) {
    if (mesh.edge(e).isBoundary()) fail("a cut edge on the boundary");
    cut[mesh.edge(e)] = true;
  }
  std::unique_ptr<ManifoldSurfaceMesh> out;
  HalfedgeData<Halfedge> parents;
  std::tie(out, parents) = cutAlongEdges(mesh, cut);
  for (size_t e : edges) {
    if (!out->edge(e).isBoundary()) fail("geometry-central left a cut edge uncut");
  }
  putFaces(out->getFaceVertexList());
  std::string s = "edges " + std::to_string(2 * out->nEdges());
  for (Edge e : out->edges()) {
    s += " " + std::to_string(e.halfedge().tailVertex().getIndex()) + " " +
         std::to_string(e.halfedge().tipVertex().getIndex());
  }
  std::printf("%s\n", s.c_str());
  std::printf("loops %zu\n", out->nBoundaryLoops());
  s = "parents " + std::to_string(out->nHalfedges());
  for (Halfedge h : out->halfedges()) {
    long long p = h.isInterior() ? (long long)parents[h].getIndex() : -1;
    s += " " + std::to_string(p);
  }
  std::printf("%s\n", s.c_str());
  std::printf("done\n");
}

static void emit(const std::string& name, const Polygons& faces, const std::string& path,
                 const std::vector<std::pair<size_t, int>>& trees) {
  std::printf("mesh %s\n", name.c_str());
  std::unique_ptr<ManifoldSurfaceMesh> mesh;
  if (path.empty()) {
    putFaces(faces);
    mesh.reset(new ManifoldSurfaceMesh(faces));
  } else {
    std::printf("file %s\n", path.c_str());
    std::unique_ptr<VertexPositionGeometry> geom;
    std::tie(mesh, geom) = readManifoldSurfaceMesh(path);
  }
  for (auto t : trees) emitCut(*mesh, tree(*mesh, t.first, t.second));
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

static Polygons torus(size_t n, size_t m) {
  Polygons f;
  for (size_t i = 0; i < n; i++)
    for (size_t j = 0; j < m; j++) {
      size_t a = i * m + j, b = ((i + 1) % n) * m + j, c = ((i + 1) % n) * m + (j + 1) % m, d = i * m + (j + 1) % m;
      f.push_back({a, b, c}), f.push_back({a, c, d});
    }
  return f;
}

int main() {
  // a grid: trees around its middle, not reaching the boundary
  emit("grid", grid(11, 11), "", {{60, 1}, {60, 2}, {59, 3}, {60, 4}});
  emit("torus", torus(10, 8), "", {{0, 1}, {0, 2}, {37, 3}, {11, 4}});
  emit("bob_small", {}, "tests/meshes/bob_small.ply", {{0, 1}, {17, 2}, {100, 3}, {200, 5}});
  return 0;
}
