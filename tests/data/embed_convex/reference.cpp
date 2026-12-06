// Reference values for tests/test_embed_convex.mojo: geometry-central's
// convex embedding (Bobenko and Izmestiev's method) of a few convex metrics.
// Build and run with `pixi run -e ref ref-data embed_convex`.
//
// Each metric is given by its faces and edge lengths (bit patterns), the
// input of an EdgeLengthGeometry, as in the port.
//
// geometry-central's ConvexEmbedder is wrong in places (see the port's doc
// string), so this driver records a copy of it (fixed_embed_convex.h) with
// the port's corrections, marked FIX:
//
//   1. the margins are relative to the mean edge length: Newton's line
//      search keeps the triangle inequalities by 1e-3 of it, and the
//      initial radius is given up on at 1e16 of it (geometry-central: 1e-3
//      and 1e16, so it fails on a small mesh);
//   2. the triangulation is flipped to Delaunay by its own flips
//      (geometry-central flips its mesh behind its back with simple IDT,
//      leaving its normal coordinates stale);
//
// and with the port's cotangent (cos / sin; geometry-central's is
// -tan(x + pi / 2)). The integer coordinates triangulation is
// geometry-central's own (the embedding uses only its flips).
//
// Output, one record per mesh:
//
//   mesh NAME
//   faces F                    (F lines: 3 V0 V1 V2)
//   lengths E L0 L1 ...        (bit patterns)
//   query NAME SCALE TOLERANCE (the lengths multiplied by SCALE; the
//                              embedding tolerance)
//   success 0|1
//   result F                   (the embedded mesh's faces, F lines 3 A B C)
//   r V R...                   (the radii, bit patterns)
//   x V X Y Z ...              (the vertex positions, bit patterns)
//   done
//   end

#include "fixed_embed_convex.h"

#include "geometrycentral/surface/surface_mesh_factories.h"

#include <cstdio>
#include <cstring>
#include <map>

using namespace geometrycentral;
using namespace geometrycentral::surface;

using Polygons = std::vector<std::vector<size_t>>;

static void putBits(double x) {
  int64_t b;
  std::memcpy(&b, &x, 8);
  std::printf(" %lld", (long long)b);
}

static void icosphere(int levels, std::vector<Vector3>& ps, Polygons& fs) {
  double t = (1 + std::sqrt(5.)) / 2;
  ps = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
        {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
  for (auto& p : ps) p = p.normalize();
  fs = {{0, 11, 5}, {0, 5, 1},  {0, 1, 7},  {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
        {11, 10, 2}, {10, 7, 6}, {7, 1, 8},  {3, 9, 4},  {3, 4, 2},   {3, 2, 6}, {3, 6, 8},
        {3, 8, 9},  {4, 9, 5},  {2, 4, 11}, {6, 2, 10}, {8, 6, 7},   {9, 8, 1}};
  for (int l = 0; l < levels; l++) {
    std::map<std::pair<size_t, size_t>, size_t> mid;
    Polygons nf;
    auto m = [&](size_t a, size_t b) {
      auto k = std::make_pair(std::min(a, b), std::max(a, b));
      auto it = mid.find(k);
      if (it != mid.end()) return it->second;
      ps.push_back(((ps[a] + ps[b]) / 2).normalize());
      mid[k] = ps.size() - 1;
      return ps.size() - 1;
    };
    for (auto& f : fs) {
      size_t a = m(f[0], f[1]), b = m(f[1], f[2]), c = m(f[2], f[0]);
      nf.push_back({f[0], a, c});
      nf.push_back({f[1], b, a});
      nf.push_back({f[2], c, b});
      nf.push_back({a, b, c});
    }
    fs = nf;
  }
}

static void emit(const std::string& name, const Polygons& faces, const std::vector<Vector3>& ps) {
  std::printf("mesh %s\n", name.c_str());
  std::unique_ptr<ManifoldSurfaceMesh> mesh;
  std::unique_ptr<VertexPositionGeometry> pg;
  std::tie(mesh, pg) = makeManifoldSurfaceMeshAndGeometry(faces, ps);
  pg->requireEdgeLengths();
  EdgeData<double> lengths = pg->edgeLengths;
  std::printf("faces %zu\n", faces.size());
  for (const auto& f : faces) std::printf("3 %zu %zu %zu\n", f[0], f[1], f[2]);
  std::printf("lengths %zu", mesh->nEdges());
  for (Edge e : mesh->edges()) putBits(lengths[e]);
  std::printf("\n");

  auto query = [&](const char* q, double scale, double tolerance) {
    std::printf("query %s", q);
    putBits(scale), putBits(tolerance);
    std::printf("\n");
    EdgeData<double> l(*mesh);
    for (Edge e : mesh->edges()) l[e] = scale * lengths[e];
    FixedEmbedConvexOptions options;
    options.embeddingTolerance = tolerance;
    FixedConvexEmbedder embedder(*mesh, l, options);
    if (!embedder.init()) {
      std::printf("success 0\ninit_failed\ndone\n");
      return;
    }
    bool success = embedder.embed();
    embedder.refreshVertexCoordinates();
    ManifoldSurfaceMesh& m = *embedder.currentMesh;
    std::printf("success %d\nresult %zu\n", success ? 1 : 0, m.nFaces());
    for (Face f : m.faces()) {
      Halfedge h = f.halfedge();
      std::printf("3 %zu %zu %zu\n", h.vertex().getIndex(), h.next().vertex().getIndex(),
                  h.next().next().vertex().getIndex());
    }
    std::printf("r %zu", m.nVertices());
    for (Vertex v : m.vertices()) putBits(embedder.r[v]);
    std::printf("\nx %zu", m.nVertices());
    for (Vertex v : m.vertices()) putBits(embedder.embedding[v].x), putBits(embedder.embedding[v].y), putBits(embedder.embedding[v].z);
    std::printf("\ndone\n");
  };
  query("embed", 1., 1e-3);
  query("tight", 1., 1e-6);
  query("small", 1e-3, 1e-3);
  std::printf("end\n");
}

int main() {
  {
    // an icosphere squashed into an ellipsoid
    std::vector<Vector3> ps;
    Polygons fs;
    icosphere(1, ps, fs);
    for (auto& p : ps) p = Vector3{p.x, 0.8 * p.y, 0.6 * p.z};
    emit("ellipsoid", fs, ps);
  }
  {
    // a flatter ellipsoid, finer: its triangulation is far from Delaunay
    std::vector<Vector3> ps;
    Polygons fs;
    icosphere(2, ps, fs);
    for (auto& p : ps) p = Vector3{p.x, 0.4 * p.y, 0.25 * p.z};
    emit("flat_ellipsoid", fs, ps);
  }
  {
    // a box: flat faces, cut along diagonals
    std::vector<Vector3> ps;
    for (int i = 0; i < 8; i++) ps.push_back(Vector3{double(i & 1) * 1.5, double((i >> 1) & 1), double((i >> 2) & 1) * 0.7});
    Polygons fs = {{0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6}, {0, 1, 5}, {0, 5, 4},
                   {2, 6, 7}, {2, 7, 3}, {0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5}};
    emit("box", fs, ps);
  }
  {
    // a lopsided octahedron
    std::vector<Vector3> ps = {{1.2, 0, 0}, {-0.8, 0.1, 0}, {0, 1, 0.1}, {0.1, -0.9, 0}, {0, 0, 1.3}, {0.1, 0, -0.7}};
    Polygons fs = {{0, 2, 4}, {2, 1, 4}, {1, 3, 4}, {3, 0, 4}, {2, 0, 5}, {1, 2, 5}, {3, 1, 5}, {0, 3, 5}};
    emit("octahedron", fs, ps);
  }
  return 0;
}
