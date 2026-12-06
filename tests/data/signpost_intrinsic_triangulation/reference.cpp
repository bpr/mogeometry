// Reference values for tests/test_signpost_intrinsic_triangulation.mojo:
// geometry-central's signpost intrinsic triangulation on a few meshes. Build
// and run with `pixi run -e ref ref-data signpost_intrinsic_triangulation`
// (from the repository root, which has tests/meshes/).
//
// The input geometry is an EdgeLengthGeometry (FixedEdgeLengthGeometry, FIX
// 10 of the signpost driver) of each mesh's edge lengths
// (written below as bit patterns), as in the port, which copies its input
// into one.
//
// geometry-central's signpost triangulation is wrong in places (see
// mogeometry/surface/signpost_intrinsic_triangulation.mojo's doc string),
// so this driver records a copy of its code (FixedSignpost: its
// signpost_intrinsic_triangulation.{h,ipp,cpp} and the delaunayRefine of
// intrinsic_triangulation.cpp) with the port's corrections, marked FIX:
//
//   1. a new vertex is placed by tracing from the neighbor its stated
//      priority prefers (geometry-central scores the current best's vertex
//      instead of the candidate's, so it seldom picks an original vertex);
//   2. signpost angles are kept in [0, angle sum) (std::fmod leaves the
//      negative angle of a new vertex's first halfedge negative);
//   3. an input edge is reported unchanged only if the triangulation has it
//      (geometry-central checks the edge of the same index, which after a
//      compress() can be another edge): see 8;
//   4. refinement removes the inserted vertices near a split in order of
//      their distance, then index (geometry-central iterates an
//      unordered_map, in an order no other code can reproduce);
//   5. a trace whose end is within rounding of an edge ends there, in its
//      face (geometry-central's tracer steps 1e-9 of the trace's length
//      into the next face): a copy of src/surface/trace_geodesic.cpp,
//      linked in place of the original;
//   6. a vertex inserted on an edge that lies along an input edge (an
//      original edge or a piece of one) is placed on that input edge by
//      interpolation, as geometry-central does on the boundary only
//      (elsewhere it traces, landing in either face beside the edge, up to
//      1e-9 off it); each edge records the input edge it lies along;
//   7. refinement orders its faces by area (and the vertices it removes by
//      distance) with the keys truncated to 32 bits, then by index, so equal
//      areas (the two halves of a face split at an edge's midpoint) do not
//      come out in an order decided by rounding;
//   8. an edge along an input edge (a piece of one split) is reported as its
//      ends' locations, and an input edge still covered by such edges as the
//      chain of vertices along it (geometry-central traces both along an
//      edge, the tracer's worst case: they end 1e-9 off);
//   9. the common subdivision is built without compressing the mesh, with an
//      EDGE_PARALLEL marker for every edge along an input edge (geometry-
//      central's loop stops before the last pair along each input edge, so
//      it records none for an unsplit edge), each the edge known to lie along
//      the input edge.
//  10. faces are laid out by the law of cosines, the input's
//      (FixedEdgeLengthGeometry) and the triangulation's at the start, as
//      geometry-central does after a flip (its computeHalfedgeVectorsInFace
//      places the third vertex at sqrt(l^2 - h^2), which loses half the
//      digits near a right angle);
//  11. a circumcenter on an edge of its face (a right triangle's, on its
//      hypotenuse) is inserted on that edge, and only splitting a fixed
//      edge removes the inserted vertices near it (geometry-central inserts
//      it in the face, making a triangle of no area, whose layout by Heron's
//      formula is off by sqrt(eps) of its size).
//
// The copy is in fixed_signpost.h, which the flip geodesics driver shares.
//
// The driver checks that geometry-central's own flipToDelaunay equals the
// copy's bit for bit (no fix touches it).
//
// Output, one record per mesh:
//
//   mesh NAME
//   faces F                    (F lines: 3 V0 V1 V2)
//   lengths E L0 L1 ...        (input edge lengths, bit patterns)
//   query NAME                 (then the query's lines, then:)
//   done
//   end
//
// A state of the triangulation (dead elements skipped, raw indices):
//
//   state V E F H              (H: 0, or the number of halfedge lines)
//   v I POINT                  (each vertex's location on the input)
//   e I TAIL TIP LENGTH ORIG   (each edge's halfedge's tail and tip)
//   f I A B C                  (each face's vertices from its halfedge)
//   h I ANGLE                  (each halfedge's signpost angle, if H > 0)
//
// A POINT is `v I`, `e I T`, or `f I B0 B1 B2` (doubles as bit patterns).
// A path is `path K POINT...`. A common subdivision is written as in the
// integer coordinates driver (`cs`, `p`, `a`, `b`, `counts`, `csmesh`, `mv`,
// `mf` lines).
//
// Queries: `init` (a new triangulation's state); `delaunay` (after
// flipToDelaunay: state, min_angle, delaunay, each intrinsic edge traced
// along the input, each input edge along the triangulation, and
// `equivalent` points: an input point, its point on the triangulation, and
// that point back on the input; then the common subdivision); `insert` (a
// script of `op` lines, each with its arguments and result, then the state,
// traces, and the subdivision); `refine*`
// (`params ANGLE RADIUS MAX`, the `marked_input` edges if any, then after
// delaunayRefine the state without signposts, min_angle, delaunay, each
// face's parent input face or -1, and the `marked` edges).

#include "fixed_signpost.h"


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

static void putPath(const std::vector<SurfacePoint>& path) {
  std::printf("path %zu", path.size());
  for (const SurfacePoint& p : path) putPoint(p);
  std::printf("\n");
}

static void putState(FixedSignpost& tri, bool signposts) {
  ManifoldSurfaceMesh& m = *tri.intrinsicMesh;
  std::printf("state %zu %zu %zu %zu\n", m.nVertices(), m.nEdges(), m.nFaces(), signposts ? m.nHalfedges() : 0);
  for (Vertex v : m.vertices()) {
    std::printf("v %zu", v.getIndex());
    putPoint(tri.vertexLocations[v]);
    std::printf("\n");
  }
  for (Edge e : m.edges()) {
    std::printf("e %zu %zu %zu", e.getIndex(), e.halfedge().tailVertex().getIndex(),
                e.halfedge().tipVertex().getIndex());
    putBits(tri.edgeLengths[e]);
    std::printf(" %d\n", tri.edgeIsOriginal[e] ? 1 : 0);
  }
  for (Face f : m.faces()) {
    Halfedge h = f.halfedge();
    std::printf("f %zu %zu %zu %zu\n", f.getIndex(), h.vertex().getIndex(), h.next().vertex().getIndex(),
                h.next().next().vertex().getIndex());
  }
  if (signposts) {
    for (Halfedge h : m.halfedges()) {
      std::printf("h %zu", h.getIndex());
      putBits(tri.signpostAngle[h]);
      std::printf("\n");
    }
  }
}

static void putSummary(FixedSignpost& tri) {
  std::printf("min_angle");
  putBits(tri.minAngleDegrees());
  std::printf("\ndelaunay %d\n", tri.isDelaunay() ? 1 : 0);
}


static void putSubdivision(FixedSignpost& tri, bool withMesh) {
  CommonSubdivision& cs = tri.getCommonSubdivision();
  std::map<const CommonSubdivisionPoint*, size_t> id;
  for (size_t i = 0; i < cs.subdivisionPoints.size(); i++) id[&cs.subdivisionPoints[i]] = i;
  std::printf("cs %zu\n", cs.subdivisionPoints.size());
  for (const CommonSubdivisionPoint& p : cs.subdivisionPoints) {
    std::printf("p %d", (int)p.intersectionType);
    putPoint(p.posA), putPoint(p.posB);
    std::printf(" %d\n", p.orientation ? 1 : 0);
  }
  for (Edge e : tri.inputMesh.edges()) {
    std::printf("a %zu %zu", e.getIndex(), cs.pointsAlongA[e].size());
    for (auto q : cs.pointsAlongA[e]) std::printf(" %zu", id[q]);
    std::printf("\n");
  }
  for (Edge e : tri.intrinsicMesh->edges()) {
    std::printf("b %zu %zu", e.getIndex(), cs.pointsAlongB[e].size());
    for (auto q : cs.pointsAlongB[e]) std::printf(" %zu", id[q]);
    std::printf("\n");
  }
  size_t nV, nE, nF;
  std::tie(nV, nE, nF) = cs.elementCounts();
  std::printf("counts %zu %zu %zu\n", nV, nE, nF);
  if (!withMesh) return;
  cs.constructMesh(true);
  std::printf("csmesh %zu %zu\n", cs.mesh->nVertices(), cs.mesh->nFaces());
  for (Vertex v : cs.mesh->vertices()) std::printf("mv %zu %zu\n", v.getIndex(), id[cs.sourcePoints[v]]);
  for (Face f : cs.mesh->faces()) {
    Halfedge h = f.halfedge();
    std::printf("mf %zu %zu %zu %zu %zu\n", h.vertex().getIndex(), h.next().vertex().getIndex(),
                h.next().next().vertex().getIndex(), cs.sourceFaceA[f].getIndex(), cs.sourceFaceB[f].getIndex());
  }
}

struct Input {
  std::unique_ptr<ManifoldSurfaceMesh> mesh;
  std::unique_ptr<EdgeLengthGeometry> geom;
};

// the first live element at or after index i satisfying pred
template <typename E, typename P>
static E firstFrom(size_t i, size_t n, std::function<E(size_t)> get, P pred) {
  for (size_t k = i; k < n; k++) {
    E x = get(k);
    if (!x.isDead() && pred(x)) return x;
  }
  for (size_t k = 0; k < n; k++) {
    E x = get(k);
    if (!x.isDead() && pred(x)) return x;
  }
  return E();
}

static void emit(const std::string& name, const Polygons& faces, const std::vector<Vector3>& ps,
                 const std::vector<std::vector<size_t>>& markedPath, bool variants) {
  std::printf("mesh %s\n", name.c_str());
  Input in;
  {
    std::unique_ptr<VertexPositionGeometry> pg;
    std::tie(in.mesh, pg) = makeManifoldSurfaceMeshAndGeometry(faces, ps);
    pg->requireEdgeLengths();
    in.geom.reset(new FixedEdgeLengthGeometry(*in.mesh, pg->edgeLengths));
  }
  ManifoldSurfaceMesh& mesh = *in.mesh;
  EdgeLengthGeometry& geom = *in.geom;
  std::printf("faces %zu\n", faces.size());
  for (const auto& f : faces) std::printf("3 %zu %zu %zu\n", f[0], f[1], f[2]);
  std::printf("lengths %zu", mesh.nEdges());
  for (Edge e : mesh.edges()) putBits(geom.edgeLengths[e]);
  std::printf("\n");

  // == the signposts of a new triangulation
  {
    FixedSignpost tri(mesh, geom);
    std::printf("query init\n");
    putState(tri, true);
    std::printf("done\n");
  }

  // == flipped to Delaunay: the state, traces both ways, equivalent points
  {
    FixedSignpost tri(mesh, geom);
    SignpostIntrinsicTriangulation own(mesh, geom);
    tri.flipToDelaunay();
    own.flipToDelaunay();
    for (Edge e : tri.mesh.edges()) {
      Edge o = own.mesh.edge(e.getIndex());
      if (tri.edgeLengths[e] != own.edgeLengths[o] || e.halfedge().vertex().getIndex() != o.halfedge().vertex().getIndex())
        fail("geometry-central's own flipToDelaunay differs from the copy");
    }
    for (Halfedge h : tri.mesh.halfedges())
      if (tri.signpostAngle[h] != own.signpostAngle[own.mesh.halfedge(h.getIndex())])
        fail("geometry-central's own flipToDelaunay differs from the copy (signposts)");
    std::printf("query delaunay\n");
    putState(tri, true);
    putSummary(tri);
    std::printf("intrinsic_traces %zu\n", tri.mesh.nEdges());
    for (Edge e : tri.mesh.edges()) putPath(tri.traceIntrinsicHalfedgeAlongInput(e.halfedge()));
    std::printf("input_traces %zu\n", mesh.nEdges());
    for (Edge e : mesh.edges()) putPath(tri.traceInputHalfedgeAlongIntrinsic(e.halfedge()));
    // equivalent points: a face point in every 7th face, edge points, vertices
    std::vector<SurfacePoint> pts;
    for (size_t i = 0; i < mesh.nFaces(); i += 7) {
      double a = 0.1 + 0.7 * std::fmod(0.37 * i, 1.0), b = (1 - a) * (0.2 + 0.6 * std::fmod(0.61 * i, 1.0));
      pts.push_back(SurfacePoint(mesh.face(i), Vector3{a, b, 1 - a - b}));
    }
    for (size_t i = 3; i < mesh.nEdges(); i += 23) pts.push_back(SurfacePoint(mesh.edge(i), 0.3));
    for (size_t i = 5; i < mesh.nVertices(); i += 31) pts.push_back(SurfacePoint(mesh.vertex(i)));
    std::printf("equivalent %zu\n", pts.size());
    for (const SurfacePoint& p : pts) {
      SurfacePoint q = tri.equivalentPointOnIntrinsic(p);
      SurfacePoint r = tri.equivalentPointOnInput(q);
      std::printf("pt");
      putPoint(p), putPoint(q), putPoint(r);
      std::printf("\n");
    }
    putSubdivision(tri, true);
    std::printf("done\n");
  }

  // == a script of insertions and a removal
  {
    FixedSignpost tri(mesh, geom);
    ManifoldSurfaceMesh& m = *tri.intrinsicMesh;
    std::printf("query insert\n");
    auto faceAt = [&](size_t i) { return m.face(i); };
    auto edgeAt = [&](size_t i) { return m.edge(i); };
    Vertex a = tri.insertBarycenter(m.face(0));
    std::printf("op barycenter 0 %zu\n", a.getIndex());
    Face f5 = firstFrom<Face>(5, m.nFacesCapacity(), faceAt, [](Face) { return true; });
    Vector3 bary{0.2, 0.5, 0.3};
    Vertex b = tri.insertVertex(SurfacePoint(f5, bary));
    std::printf("op face %zu", f5.getIndex());
    putBits(bary.x), putBits(bary.y), putBits(bary.z);
    std::printf(" %zu\n", b.getIndex());
    Edge e7 = firstFrom<Edge>(7, m.nEdgesCapacity(), edgeAt, [](Edge e) { return !e.isBoundary(); });
    Halfedge hc = tri.splitEdge(e7.halfedge(), 0.35);
    std::printf("op split %zu", e7.getIndex());
    putBits(0.35);
    std::printf(" %zu\n", hc.getIndex());
    Edge eb = firstFrom<Edge>(0, m.nEdgesCapacity(), edgeAt, [](Edge e) { return e.isBoundary(); });
    if (eb != Edge()) {
      Halfedge hd = tri.splitEdge(eb.halfedge(), 0.6);
      std::printf("op split %zu", eb.getIndex());
      putBits(0.6);
      std::printf(" %zu\n", hd.getIndex());
    }
    Face f9 = firstFrom<Face>(9, m.nFacesCapacity(), faceAt, [](Face) { return true; });
    Vertex c = tri.insertCircumcenter(f9);
    std::printf("op circumcenter %zu %zu\n", f9.getIndex(), c.getIndex());
    Edge e20 = firstFrom<Edge>(20, m.nEdgesCapacity(), edgeAt, [](Edge e) { return !e.isBoundary(); });
    Vertex d = tri.insertVertex(SurfacePoint(e20, 0.25));
    std::printf("op edge %zu", e20.getIndex());
    putBits(0.25);
    std::printf(" %zu\n", d.getIndex());
    tri.flipToDelaunay();
    std::printf("op delaunay\n");
    Face g = tri.removeInsertedVertex(b);
    std::printf("op remove %zu %lld\n", b.getIndex(), g == Face() ? -1LL : (long long)g.getIndex());
    putState(tri, true);
    putSummary(tri);
    std::printf("intrinsic_traces %zu\n", m.nEdges());
    for (Edge e : m.edges()) putPath(tri.traceIntrinsicHalfedgeAlongInput(e.halfedge()));
    putSubdivision(tri, true);
    std::printf("done\n");
  }

  // == Delaunay refinement
  auto refine = [&](const char* q, double angle, double radius, size_t maxIns, bool marked) {
    FixedSignpost tri(mesh, geom);
    std::printf("query %s\nparams", q);
    putBits(angle), putBits(radius);
    std::printf(" %lld\n", maxIns == INVALID_IND ? -1LL : (long long)maxIns);
    if (marked) {
      EdgeData<bool> mk(tri.mesh, false);
      for (const auto& p : markedPath)
        for (size_t k = 0; k + 1 < p.size(); k++) {
          Vertex u = tri.mesh.vertex(p[k]), w = tri.mesh.vertex(p[k + 1]);
          bool found = false;
          for (Halfedge h : u.outgoingHalfedges())
            if (h.tipVertex() == w) mk[h.edge()] = true, found = true;
          if (!found) fail("marked path is not along edges");
        }
      tri.setMarkedEdges(mk);
      std::printf("marked_input");
      for (Edge e : tri.mesh.edges())
        if (mk[e]) std::printf(" %zu", e.getIndex());
      std::printf("\n");
    }
    tri.delaunayRefine(angle, radius, maxIns);
    putState(tri, false);
    putSummary(tri);
    std::printf("parents");
    for (Face f : tri.mesh.faces()) {
      Face p = tri.getParentFace(f);
      std::printf(" %lld", p == Face() ? -1LL : (long long)p.getIndex());
    }
    std::printf("\n");
    if (marked) {
      std::printf("marked");
      for (Edge e : tri.mesh.edges())
        if (tri.markedEdges[e]) std::printf(" %zu", e.getIndex());
      std::printf("\n");
    }
    std::printf("done\n");
  };
  double inf = std::numeric_limits<double>::infinity();
  refine("refine", 25., inf, INVALID_IND, false);
  if (variants) {
    double mean = 0;
    for (Edge e : mesh.edges()) mean += geom.edgeLengths[e];
    mean /= mesh.nEdges();
    refine("refine_30", 30., inf, INVALID_IND, false);
    refine("refine_radius", 25., 0.5 * mean, INVALID_IND, false);
    refine("refine_max", 25., 0.5 * mean, 12, false);
    if (!markedPath.empty()) refine("refine_marked", 25., inf, INVALID_IND, true);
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
    // a wavy open sheet with uneven spacing; a marked diagonal across it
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
    std::vector<size_t> path;
    for (size_t k = 0; k < m; k++) path.push_back(k * m + k);
    emit("wavy_grid", grid(n, m), ps, {path}, true);
  }
  {
    // a jittered torus, cells of uneven size; a marked diagonal path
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
    std::vector<size_t> path;
    for (size_t k = 0; k <= 12; k++) path.push_back(k * m + k % m);
    emit("jittered_torus", f, ps, {path}, true);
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
  {
    std::unique_ptr<ManifoldSurfaceMesh> mesh;
    std::unique_ptr<VertexPositionGeometry> geom;
    std::tie(mesh, geom) = readManifoldSurfaceMesh("tests/meshes/bob_small.ply");
    Polygons f = mesh->getFaceVertexList();
    std::vector<Vector3> ps;
    for (Vertex v : mesh->vertices()) ps.push_back(geom->vertexPositions[v]);
    emit("bob_small", f, ps, {}, false);
  }
  return 0;
}
