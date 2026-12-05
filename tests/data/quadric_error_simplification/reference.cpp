// Reference values for tests/test_quadric_error_simplification.mojo:
// geometry-central's quadric error simplification on a few meshes. Build and
// run with `pixi run -e ref ref-data quadric_error_simplification` (from the
// repository root, which has tests/meshes/).
//
// geometry-central's simplification is wrong in places (see
// mogeometry/surface/quadric_error_simplification.mojo's doc string), so
// this driver records a copy of its code
// (src/surface/quadric_error_simplification.cpp) with the port's
// corrections:
//
//   - the optimal point inverts the quadric's matrix only on eigenvalues
//     above 1e-6 of the largest, staying level with the edge's midpoint
//     along the others (geometry-central's column-pivoting QR sets the free
//     coordinates to zero); the eigenvectors by the cyclic Jacobi iteration,
//     as in the port;
//   - planes through the boundary edges, perpendicular to their faces, are
//     added to their ends' quadrics (geometry-central has none);
//   - a queued collapse is stale when an end has collapsed since (a version
//     per vertex; geometry-central compares the cost with an absolute 1e-8);
//   - a collapse that would reverse or zero a surviving face's normal is
//     refused;
//   - collapsing a boundary edge at an ear removes the ear (FixedMesh below);
//   - the quadrics are about the center of the bounding box, ties in cost
//     go to the smaller edge index, and non-finite costs are not queued.
//
// Output, one record per mesh:
//
//   mesh NAME
//   file PATH                         (a mesh file the test reads), or
//   faces F                           (a generated mesh: F face lines
//   3 V0 V1 V2                         and the vertex positions)
//   positions N X0 Y0 Z0 X1 ...
//   result TOL                        (one per tolerance; TOL as bits)
//   faces F                           (each face from its halfedge's tail)
//   3 V0 V1 V2
//   edges N A0 B0 A1 B1 ...           (each edge's halfedge's tail and tip)
//   positions N X0 Y0 Z0 ...
//   done
//   end
//
// The meshes are not symmetric: on a symmetric one (spot) mirror edges cost
// the same in exact arithmetic, so roundoff orders their collapses, and the
// port's order differs from the driver's.
//
// Every double is written as its bit pattern (a decimal int64), so the
// values are exactly geometry-central's.

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/mutation_manager.h"
#include "geometrycentral/surface/subdivide.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <queue>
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

static void putResult(double tol, ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geom) {
  std::printf("result%s\n", bits(tol).c_str());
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

// === A corrected copy of geometry-central's code
// (src/surface/quadric_error_simplification.cpp), written as the port is

struct Quadric {
  double axx = 0, axy = 0, axz = 0, ayy = 0, ayz = 0, azz = 0;
  Vector3 b = Vector3::zero();
  double c = 0;

  Quadric() {}
  Quadric(Vector3 n, double d) {
    axx = n.x * n.x;
    axy = n.x * n.y;
    axz = n.x * n.z;
    ayy = n.y * n.y;
    ayz = n.y * n.z;
    azz = n.z * n.z;
    b = d * n;
    c = d * d;
  }
  Quadric& operator+=(const Quadric& o) {
    axx += o.axx;
    axy += o.axy;
    axz += o.axz;
    ayy += o.ayy;
    ayz += o.ayz;
    azz += o.azz;
    b += o.b;
    c += o.c;
    return *this;
  }
  Quadric operator+(const Quadric& o) const {
    Quadric r = *this;
    r += o;
    return r;
  }
  Vector3 apply(Vector3 x) const {
    return Vector3{axx * x.x + axy * x.y + axz * x.z, axy * x.x + ayy * x.y + ayz * x.z,
                   axz * x.x + ayz * x.y + azz * x.z};
  }
  double cost(Vector3 x) const { return dot(x, apply(x)) + 2.0 * dot(b, x) + c; }
};

// Numerical Recipes' Jacobi rotation zeroing a[p][q]
static void rotate(double a[9], double v[9], int p, int q) {
  double apq = a[3 * p + q];
  if (apq == 0.0) return;
  double theta = (a[3 * q + q] - a[3 * p + p]) / (2.0 * apq);
  double t = 1.0 / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
  if (theta < 0.0) t = -t;
  double c = 1.0 / std::sqrt(t * t + 1.0);
  double s = t * c;
  double tau = s / (1.0 + c);
  a[3 * p + p] -= t * apq;
  a[3 * q + q] += t * apq;
  a[3 * p + q] = 0.0;
  a[3 * q + p] = 0.0;
  int r = 3 - p - q;
  double arp = a[3 * r + p], arq = a[3 * r + q];
  double newRp = arp - s * (arq + tau * arp);
  double newRq = arq + s * (arp - tau * arq);
  a[3 * r + p] = newRp;
  a[3 * p + r] = newRp;
  a[3 * r + q] = newRq;
  a[3 * q + r] = newRq;
  for (int k = 0; k < 3; k++) {
    double vkp = v[3 * k + p], vkq = v[3 * k + q];
    v[3 * k + p] = vkp - s * (vkq + tau * vkp);
    v[3 * k + q] = vkq + s * (vkp - tau * vkq);
  }
}

static Vector3 optimalPoint(const Quadric& q, Vector3 near) {
  double a[9] = {q.axx, q.axy, q.axz, q.axy, q.ayy, q.ayz, q.axz, q.ayz, q.azz};
  double v[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  for (int sweep = 0; sweep < 50; sweep++) {
    double off = a[1] * a[1] + a[2] * a[2] + a[5] * a[5];
    double diagonal = a[0] * a[0] + a[4] * a[4] + a[8] * a[8];
    if (off <= 1e-32 * diagonal) break;
    rotate(a, v, 0, 1);
    rotate(a, v, 0, 2);
    rotate(a, v, 1, 2);
  }
  double values[3] = {a[0], a[4], a[8]};
  double largest = std::max(std::max(values[0], values[1]), values[2]);
  Vector3 x = near;
  if (!(largest > 0.0)) return x;
  Vector3 g = q.apply(near) + q.b;
  for (int i = 0; i < 3; i++) {
    if (values[i] > 1e-6 * largest) {
      Vector3 u{v[i], v[3 + i], v[6 + i]};
      x -= (dot(u, g) / values[i]) * u;
    }
  }
  return x;
}

struct Candidate {
  double cost;
  Edge edge;
  size_t a, b;
  int versionA, versionB;
  Vector3 point;
};

struct PopsAfter {
  bool operator()(const Candidate& l, const Candidate& r) const {
    if (l.cost != r.cost) return l.cost > r.cost;
    return l.edge.getIndex() > r.edge.getIndex();
  }
};

static void simplifyFixed(ManifoldSurfaceMesh& mesh, VertexPositionGeometry& geo, double tol, MutationManager& mm) {
  VertexData<Vector3>& pos = geo.inputVertexPositions;
  Vector3 lo{DBL_MAX, DBL_MAX, DBL_MAX}, hi{-DBL_MAX, -DBL_MAX, -DBL_MAX};
  for (Vertex v : mesh.vertices()) {
    Vector3 p = pos[v];
    lo = Vector3{std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
    hi = Vector3{std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
  }
  Vector3 origin = (lo + hi) / 2.0;
  std::vector<Quadric> Q(mesh.nVerticesCapacity());
  std::vector<int> version(mesh.nVerticesCapacity(), 0);
  for (Face f : mesh.faces()) {
    Vector3 n = geo.faceNormal(f);
    for (Vertex v : f.adjacentVertices()) {
      double d = -dot(n, pos[v] - origin);
      Q[v.getIndex()] += Quadric(n, d);
    }
  }
  for (Edge e : mesh.edges()) {
    if (!e.isBoundary()) continue;
    Halfedge he = e.halfedge();
    if (!he.isInterior()) he = he.twin();
    Vertex a = he.tailVertex(), b = he.tipVertex();
    Vector3 pa = pos[a] - origin, pb = pos[b] - origin;
    Vector3 m = cross(pb - pa, geo.faceNormal(he.face()));
    if (norm2(m) == 0.0) continue;
    m = m.normalize();
    Quadric plane(m, -dot(m, pa));
    Q[a.getIndex()] += plane;
    Q[b.getIndex()] += plane;
  }

  std::priority_queue<Candidate, std::vector<Candidate>, PopsAfter> queue;
  auto push = [&](Edge e) {
    Halfedge he = e.halfedge();
    size_t a = he.tailVertex().getIndex(), b = he.tipVertex().getIndex();
    Quadric q = Q[a] + Q[b];
    Vector3 mid = ((pos[mesh.vertex(a)] - origin) + (pos[mesh.vertex(b)] - origin)) / 2.0;
    Vector3 x = optimalPoint(q, mid);
    double cost = q.cost(x);
    if (!(std::isfinite(cost) && std::isfinite(x.x) && std::isfinite(x.y) && std::isfinite(x.z))) return;
    queue.push(Candidate{cost, e, a, b, version[a], version[b], x});
  };
  for (Edge e : mesh.edges()) push(e);

  auto turnsAFaceOver = [&](Edge e, Vector3 x) -> bool {
    Halfedge he = e.halfedge();
    Face f1 = he.face(), f2 = he.twin().face();
    for (Vertex w : {he.tailVertex(), he.tipVertex()}) {
      for (Halfedge h : w.outgoingHalfedges()) {
        if (!h.isInterior()) continue;
        Face f = h.face();
        if (f == f1 || f == f2) continue;
        Vector3 pw = pos[w], p1 = pos[h.tipVertex()], p2 = pos[h.next().tipVertex()];
        Vector3 before = cross(p1 - pw, p2 - pw);
        Vector3 after = cross(p1 - x, p2 - x);
        if (dot(after, before) < 0.0 || norm2(after) == 0.0) return true;
      }
    }
    return false;
  };

  while (!queue.empty()) {
    Candidate best = queue.top();
    queue.pop();
    if (best.cost > tol) break;
    Edge e = best.edge;
    if (e.isDead()) continue;
    size_t a = e.halfedge().tailVertex().getIndex(), b = e.halfedge().tipVertex().getIndex();
    if (!((a == best.a && b == best.b) || (a == best.b && b == best.a))) continue;
    if (version[best.a] != best.versionA || version[best.b] != best.versionB) continue;
    Vector3 position = best.point + origin;
    if (turnsAFaceOver(e, position)) continue;
    Vertex v = collapse(static_cast<FixedMesh&>(mesh), geo, mm, e, position);
    if (v == Vertex()) continue;
    Q[v.getIndex()] = Q[best.a] + Q[best.b];
    version[v.getIndex()] += 1;
    std::vector<Edge> around;
    for (Edge e2 : v.adjacentEdges()) around.push_back(e2);
    for (Edge e2 : around) push(e2);
  }
  mesh.compress();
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

static void emit(const std::string& name, const Polygons& faces, const std::vector<Vector3>& ps,
                 const std::vector<double>& tols, const std::string& path = "") {
  std::printf("mesh %s\n", name.c_str());
  if (path.empty()) {
    putFaces(faces);
    std::string s = "positions " + std::to_string(3 * ps.size());
    for (Vector3 p : ps) s += bits(p.x) + bits(p.y) + bits(p.z);
    std::printf("%s\n", s.c_str());
  } else {
    std::printf("file %s\n", path.c_str());
  }
  for (double tol : tols) {
    Input in = make(faces, ps, path);
    MutationManager mm(*in.mesh, *in.geom);
    simplifyFixed(*in.mesh, *in.geom, tol, mm);
    in.geom->refreshQuantities();
    putResult(tol, *in.mesh, *in.geom);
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
    size_t n = 14, m = 11;
    std::vector<Vector3> ps;
    for (size_t i = 0; i < n; i++)
      for (size_t j = 0; j < m; j++) {
        double u = double(i) / (n - 1), w = double(j) / (m - 1);
        double x = 2.0 * u * u + 0.6 * u + 0.03 * std::sin(3.0 * j + i);
        double y = 1.5 * w + 0.4 * w * w + 0.02 * std::cos(2.0 * i + j);
        double z = 0.3 * std::sin(1.3 * x) * std::cos(0.9 * y) + 0.1 * x * y;
        ps.push_back(Vector3{x, y, z});
      }
    emit("wavy_grid", grid(n, m), ps, {1e-5, 1e-4, 1e-3});
  }
  {
    // a jittered torus, cells of uneven size
    size_t n = 24, m = 14;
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
    emit("jittered_torus", f, ps, {1e-4, 1e-3});
  }
  {
    // a spherical cap (curved boundary), rings of uneven width
    size_t rings = 8, k = 18;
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
    emit("cap", f, ps, {1e-4, 1e-3});
  }
  emit("bob_small", {}, {}, {1e-4, 1e-3, 1e-2}, "tests/meshes/bob_small.ply");
  {
    // bob_small after one Loop subdivision (geometry-central's): a larger
    // curved mesh without symmetry (on a symmetric one, such as spot, mirror
    // edges cost the same in exact arithmetic, so roundoff orders them)
    Input in = make({}, {}, "tests/meshes/bob_small.ply");
    loopSubdivide(*in.mesh, *in.geom);
    std::vector<Vector3> ps;
    for (Vertex v : in.mesh->vertices()) ps.push_back(in.geom->inputVertexPositions[v]);
    emit("bob_loop", in.mesh->getFaceVertexList(), ps, {1e-5, 1e-4, 1e-3});
  }
  return 0;
}
