// Reference values for tests/test_flip_geodesics.mojo: geometry-central's
// FlipEdgeNetwork (FlipOut) on a few meshes. Build and run with
// `pixi run -e ref ref-data flip_geodesics` (from the repository root,
// which has tests/meshes/).
//
// The input geometry is an EdgeLengthGeometry (FixedEdgeLengthGeometry, FIX
// 10 of the signpost driver) of each mesh's edge lengths
// (written below as bit patterns), as in the port, which copies its input
// into one.
//
// geometry-central's network is wrong in places (see
// mogeometry/surface/flip_geodesics.mojo's doc string), so this driver
// records a copy of its code (fixed_flip_geodesics.h, FixedFlipEdgeNetwork),
// on the signpost driver's corrected triangulation (FixedSignpost), with
// the port's corrections, marked FIX:
//
//   1. a bend's queue entry is stale unless the angle on its own side is
//      unchanged (geometry-central compares it with the smaller side's
//      angle, so a bend whose smaller side is blocked by another path was
//      never straightened on its larger side);
//   2. a closed path's bend at its first vertex is queued (its first
//      segment had no previous one when queued);
//   3. makeDelaunay() and delaunayRefine() unmark the path edges when done
//      (geometry-central leaves them marked, so later shortening cannot
//      flip the edges the paths then leave);
//   4. a closed path's halfedges are listed from its segment of smallest id
//      (geometry-central starts where std::unordered_map iteration does);
//   5. minAngleIsotopy() skips a bend when its own vertex is marked (not
//      the next one), and counts a bend's larger side when only its smaller
//      side is blocked;
//   6. the queue breaks ties by path index rather than by address;
//   7. a closed piecewise path whose pieces cancel out returns no network
//      (geometry-central builds a path of no halfedges, and crashes).
//
// The driver checks that geometry-central's own network shortens the
// Dijkstra paths to the same result where no fix applies.
//
// Output, one record per mesh:
//
//   mesh NAME
//   faces F                    (F lines: 3 V0 V1 V2)
//   lengths E L0 L1 ...        (input edge lengths, bit patterns)
//   query NAME ARGS...         (then the query's lines, then:)
//   done
//   end
//
// Query lines:
//
//   input P                    (then P lines: in CLOSED N H... , the input
//                              halfedges of each path as constructed)
//   null                       (instead of `input`: no network)
//   result                     (the network's state, then:)
//   length BITS
//   min_angle BITS
//   isotopy BITS
//   counts FLIPS ITERS NV
//   paths P                    (then each: path CLOSED N, and N lines
//                              `he TAIL TIP LENGTH` in path order)
//   polyline P PERFECT         (then each: line K POINT...)
//   original 0|1               (after a rewind)
//
// A POINT is `v I`, `e I T`, or `f I B0 B1 B2` (doubles as bit patterns).
//
// Queries (each on a new network):
//   dijkstra A B               constructFromDijkstraPath, iterativeShorten
//   piecewise MARK CLOSED N P... constructFromPiecewiseDijkstraPath,
//                              iterativeShorten
//   edge_set N P...            the edges of Dijkstra paths from the first
//                              vertex to each other one, constructFromEdgeSet,
//                              iterativeShorten
//   limit A B ITERS FRACTION   iterativeShorten(ITERS, FRACTION)
//   delaunay A B               shorten, makeDelaunay, result; shorten, result
//   refine A B MAX             shorten, delaunayRefine(inf, MAX), result;
//                              shorten, result
//   bezier ROUNDS N P...       piecewise with marked interior through points
//                              whose path is simple, bezierSubdivide
//   rewind A B C D             shorten A-B with rewinding, rewind (original),
//                              reinitializePath(C-D), shorten

#include "fixed_flip_geodesics.h"

#include "geometrycentral/surface/flip_geodesics.h"

using namespace geometrycentral;
using namespace geometrycentral::surface;

using Polygons = std::vector<std::vector<size_t>>;

static void fail(const char* what) {
  std::fprintf(stderr, "%s\n", what);
  std::exit(1);
}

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

static void putInput(FixedFlipEdgeNetwork& net) {
  std::printf("input %zu\n", net.paths.size());
  for (auto& p : net.paths) {
    std::vector<Halfedge> hes = p->getHalfedgeList();
    std::printf("in %d %zu", p->isClosed ? 1 : 0, hes.size());
    for (Halfedge h : hes) std::printf(" %zu", h.getIndex());
    std::printf("\n");
  }
}

static void putResult(FixedFlipEdgeNetwork& net, bool polyline) {
  std::printf("result\nlength");
  putBits(net.length());
  std::printf("\nmin_angle");
  putBits(net.minAngle());
  std::printf("\nisotopy");
  putBits(net.minAngleIsotopy());
  std::printf("\ncounts %lld %lld %zu\n", net.nFlips, net.nShortenIters, net.tri->mesh.nVertices());
  std::printf("paths %zu\n", net.paths.size());
  for (auto& p : net.paths) {
    std::vector<Halfedge> hes = p->getHalfedgeList();
    std::printf("path %d %zu\n", p->isClosed ? 1 : 0, hes.size());
    for (Halfedge h : hes) {
      std::printf("he %zu %zu", h.vertex().getIndex(), h.twin().vertex().getIndex());
      putBits(net.tri->edgeLengths[h.edge()]);
      std::printf("\n");
    }
  }
  if (!polyline) return;
  bool perfect;
  std::vector<std::vector<SurfacePoint>> lines = net.getPathPolyline(perfect);
  std::printf("polyline %zu %d\n", lines.size(), perfect ? 1 : 0);
  for (auto& l : lines) {
    std::printf("line %zu", l.size());
    for (auto& q : l) putPoint(q);
    std::printf("\n");
  }
}

static void putList(const std::vector<size_t>& v) {
  std::printf(" %zu", v.size());
  for (size_t x : v) std::printf(" %zu", x);
}

static void emit(const std::string& name, const Polygons& faces, const std::vector<Vector3>& ps,
                 const std::vector<std::vector<size_t>>& loops, bool full) {
  std::printf("mesh %s\n", name.c_str());
  std::unique_ptr<ManifoldSurfaceMesh> meshPtr;
  std::unique_ptr<EdgeLengthGeometry> geomPtr;
  {
    std::unique_ptr<VertexPositionGeometry> pg;
    std::tie(meshPtr, pg) = makeManifoldSurfaceMeshAndGeometry(faces, ps);
    pg->requireEdgeLengths();
    geomPtr.reset(new FixedEdgeLengthGeometry(*meshPtr, pg->edgeLengths));
  }
  ManifoldSurfaceMesh& mesh = *meshPtr;
  EdgeLengthGeometry& geom = *geomPtr;
  std::printf("faces %zu\n", faces.size());
  for (const auto& f : faces) std::printf("3 %zu %zu %zu\n", f[0], f[1], f[2]);
  std::printf("lengths %zu", mesh.nEdges());
  for (Edge e : mesh.edges()) putBits(geom.edgeLengths[e]);
  std::printf("\n");
  size_t nV = mesh.nVertices();
  auto V = [&](size_t i) { return mesh.vertex(i % nV); };

  // == shortest paths between pairs of vertices
  std::vector<std::pair<size_t, size_t>> pairs = {{0, nV / 2}, {nV / 5, (4 * nV) / 5}, {(2 * nV) / 7, nV - 1}};
  for (auto pr : pairs) {
    std::printf("query dijkstra %zu %zu\n", pr.first, pr.second);
    auto net = FixedFlipEdgeNetwork::constructFromDijkstraPath(mesh, geom, V(pr.first), V(pr.second));
    if (!net) fail("no Dijkstra path");
    putInput(*net);
    net->iterativeShorten();
    putResult(*net, true);
    std::printf("done\n");

    // geometry-central's own network agrees where no fix applies
    auto own = FlipEdgeNetwork::constructFromDijkstraPath(mesh, geom, V(pr.first), V(pr.second));
    own->iterativeShorten();
    std::vector<Halfedge> a = net->paths[0]->getHalfedgeList(), b = own->paths[0]->getHalfedgeList();
    if (a.size() != b.size()) fail("geometry-central's own shortening differs (size)");
    for (size_t k = 0; k < a.size(); k++)
      if (a[k].getIndex() != b[k].getIndex() || net->tri->edgeLengths[a[k].edge()] != own->tri->edgeLengths[b[k].edge()])
        fail("geometry-central's own shortening differs");
  }
  if (!full) {
    std::printf("end\n");
    return;
  }

  // == piecewise paths: open, open with marked interior, closed
  auto piecewise = [&](bool mark, bool closed, std::vector<size_t> pts) {
    std::printf("query piecewise %d %d", mark ? 1 : 0, closed ? 1 : 0);
    putList(pts);
    std::printf("\n");
    std::vector<Vertex> vs;
    for (size_t i : pts) vs.push_back(V(i));
    auto net = FixedFlipEdgeNetwork::constructFromPiecewiseDijkstraPath(mesh, geom, vs, closed, mark);
    if (!net) {
      std::printf("null\ndone\n");
      return;
    }
    putInput(*net);
    net->iterativeShorten();
    putResult(*net, true);
    std::printf("done\n");
  };
  piecewise(false, false, {0, nV / 3, (2 * nV) / 3});
  piecewise(true, false, {0, nV / 3, (2 * nV) / 3});
  piecewise(false, true, {0, nV / 3, (2 * nV) / 3});
  for (auto& l : loops) piecewise(false, true, l);

  // == a network: Dijkstra paths from a center to three vertices
  {
    std::vector<size_t> pts = {nV / 2 + 3, 1, nV / 3, (5 * nV) / 6};
    std::printf("query edge_set");
    putList(pts);
    std::printf("\n");
    EdgeData<bool> inPath(mesh, false);
    for (size_t k = 1; k < pts.size(); k++)
      for (Halfedge h : shortestEdgePath(geom, V(pts[0]), V(pts[k]))) inPath[h.edge()] = true;
    auto net = FixedFlipEdgeNetwork::constructFromEdgeSet(mesh, geom, inPath, VertexData<bool>(mesh, false));
    putInput(*net);
    net->iterativeShorten();
    putResult(*net, true);
    std::printf("done\n");
  }

  // == stopping early
  for (auto lim : std::vector<std::pair<size_t, double>>{{3, 0.}, {INVALID_IND, 0.995}}) {
    std::printf("query limit 0 %zu %lld", nV / 2, lim.first == INVALID_IND ? -1LL : (long long)lim.first);
    putBits(lim.second);
    std::printf("\n");
    auto net = FixedFlipEdgeNetwork::constructFromDijkstraPath(mesh, geom, V(0), V(nV / 2));
    putInput(*net);
    net->iterativeShorten(lim.first, lim.second);
    putResult(*net, false);
    std::printf("done\n");
  }

  // == improving the triangulation around the paths
  {
    std::printf("query delaunay %zu %zu\n", nV / 5, (4 * nV) / 5);
    auto net = FixedFlipEdgeNetwork::constructFromDijkstraPath(mesh, geom, V(nV / 5), V((4 * nV) / 5));
    putInput(*net);
    net->iterativeShorten();
    net->makeDelaunay();
    putResult(*net, true);
    net->iterativeShorten();
    putResult(*net, false);
    std::printf("done\n");
  }
  for (size_t maxIns : {INVALID_IND, (size_t)15}) {
    std::printf("query refine %zu %zu %lld\n", nV / 5, (4 * nV) / 5,
                maxIns == INVALID_IND ? -1LL : (long long)maxIns);
    auto net = FixedFlipEdgeNetwork::constructFromDijkstraPath(mesh, geom, V(nV / 5), V((4 * nV) / 5));
    putInput(*net);
    net->iterativeShorten();
    net->delaunayRefine(std::numeric_limits<double>::infinity(), maxIns);
    putResult(*net, true);
    net->iterativeShorten();
    putResult(*net, false);
    std::printf("done\n");
  }

  // == Bezier curves
  // control points whose piecewise path is simple (geometry-central's Bezier
  // subdivision assumes it is)
  std::vector<size_t> bezierPts;
  for (size_t k = 0; k < 4 * nV && bezierPts.empty(); k++) {
    size_t shift = k % nV, step = nV / (4 + 3 * (k / nV));
    std::vector<size_t> pts = {shift, shift + step, shift + 2 * step, shift + 3 * step};
    std::vector<int> used(mesh.nEdges(), 0), seen(nV, 0);
    bool simple = true;
    seen[pts[0] % nV] = 1;
    for (size_t k = 0; k + 1 < pts.size() && simple; k++)
      for (Halfedge h : shortestEdgePath(geom, V(pts[k]), V(pts[k + 1]))) {
        if (used[h.edge().getIndex()]++ || seen[h.tipVertex().getIndex()]++) simple = false;
      }
    if (simple) {
      for (size_t& p : pts) p %= nV;
      bezierPts = pts;
    }
  }
  if (bezierPts.empty()) fail("no simple control polygon");
  for (size_t rounds : {1, 3}) {
    std::vector<size_t> pts = bezierPts;
    std::printf("query bezier %zu", rounds);
    putList(pts);
    std::printf("\n");
    std::vector<Vertex> vs;
    for (size_t i : pts) vs.push_back(V(i));
    auto net = FixedFlipEdgeNetwork::constructFromPiecewiseDijkstraPath(mesh, geom, vs, false, true);
    putInput(*net);
    net->bezierSubdivide(rounds);
    putResult(*net, true);
    std::printf("done\n");
  }

  // == rewinding
  {
    std::printf("query rewind 0 %zu %zu %zu\n", nV / 2, nV / 5, (4 * nV) / 5);
    auto net = FixedFlipEdgeNetwork::constructFromDijkstraPath(mesh, geom, V(0), V(nV / 2));
    net->supportRewinding = true;
    putInput(*net);
    net->iterativeShorten();
    net->rewind();
    std::printf("original %d\n", net->intrinsicTriIsOriginal() ? 1 : 0);
    net->reinitializePath({shortestEdgePath(geom, V(nV / 5), V((4 * nV) / 5))});
    net->iterativeShorten();
    putResult(*net, true);
    std::printf("done\n");
  }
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
    emit("wavy_grid", grid(n, m), ps, {}, true);
  }
  {
    // a jittered torus, cells of uneven size; loops around the tube and
    // around the hole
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
    std::vector<size_t> tube = {3 * m + 1, 4 * m + 4, 3 * m + 7};
    std::vector<size_t> hole = {0 * m + 2, 5 * m + 3, 10 * m + 1};
    emit("jittered_torus", f, ps, {tube, hole}, true);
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
    emit("cap", f, ps, {}, true);
  }
  for (const char* name : {"bob_small", "spot"}) {
    std::unique_ptr<ManifoldSurfaceMesh> mesh;
    std::unique_ptr<VertexPositionGeometry> geom;
    std::tie(mesh, geom) = readManifoldSurfaceMesh(std::string("tests/meshes/") + name + ".ply");
    Polygons f = mesh->getFaceVertexList();
    std::vector<Vector3> ps;
    for (Vertex v : mesh->vertices()) ps.push_back(geom->vertexPositions[v]);
    emit(name, f, ps, {}, std::string(name) == "bob_small");
  }
  return 0;
}
