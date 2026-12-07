// Reference connectivity for tests/test_general_surface_mesh.mojo:
// geometry-central's general SurfaceMesh built from face lists with
// non-manifold edges, non-manifold vertices, and inconsistent orientations,
// through scripts of its mutations and repairs, with its connectivity and
// element queries after each step. Build and run with
// `pixi run -e ref ref-data general_surface_mesh`; the first argument is the
// geometry-central checkout (for its CC0 test mesh bob_small).
//
// Output, one record per script:
//
//   case NAME
//   faces F
//   DEGREE V0 V1 ...                  (F lines)
//   op build                          (then the state's arrays)
//   op flip E PREVENT RESULT
//   op invert F
//   op duplicate F NEW_FACE
//   op separate_to_new_edge HA HB NEW_EDGE
//   op separate_edges                 (the corrected pairing, but
//                                     geometry-central's own in cases
//                                     named *_gc; see below)
//   op orient                         (greedilyOrientFaces)
//   op separate_vertices              (then `parents N ...` and the arrays)
//   op to_manifold THREW              (then the manifold mesh's arrays, m_*)
//   end
//
// Each op line is followed by `NAME N X0 X1 ...` array lines (see `putState`).
// The per-vertex lists (v_adj_vertices, ...) are flattened, each vertex's
// list preceded by its length. Every number is a decimal integer.
//
// geometry-central's separateNonmanifoldEdges pairs an edge's halfedge with
// its sibling whatever their orientations; the port pairs it with the first
// sibling pointing the other way, if any (mogeometry/surface/surface_mesh.mojo
// explains why), so the driver records that pairing, made through the public
// separateToNewEdge. It reports on stderr how often the two differ. Its
// nConnectedComponents and its interior halfedge count after duplicateFace
// are wrong (the same doc string), so neither is recorded.

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/surface_mesh.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;

using Polygons = std::vector<std::vector<size_t>>;

static long long ind(size_t i) { return i == INVALID_IND ? -1 : (long long)i; }

static void putFaces(const Polygons& faces) {
  std::printf("faces %zu\n", faces.size());
  for (const auto& f : faces) {
    std::printf("%zu", f.size());
    for (size_t v : f) std::printf(" %zu", v);
    std::printf("\n");
  }
}

static void putArray(const char* name, const std::vector<long long>& xs) {
  std::printf("%s %zu", name, xs.size());
  for (long long x : xs) std::printf(" %lld", x);
  std::printf("\n");
}

template <typename Range>
static void appendList(std::vector<long long>& out, Range range) {
  std::vector<long long> items;
  for (auto x : range) items.push_back(ind(x.getIndex()));
  out.push_back(items.size());
  out.insert(out.end(), items.begin(), items.end());
}

static void putState(SurfaceMesh& mesh) {
  mesh.validateConnectivity();
  putArray("counts", {(long long)mesh.nVertices(), (long long)mesh.nEdges(), (long long)mesh.nFaces(),
                      (long long)mesh.nHalfedges()});
  putArray("flags", {mesh.isManifold(), mesh.isEdgeManifold(), mesh.isOriented(), mesh.hasBoundary(),
                     mesh.isTriangular(), (long long)mesh.nInteriorVertices()});

  std::vector<long long> heNext, heVertex, heFace, heSibling, heEdge, heOrient, heOutNext, heInNext;
  for (size_t i = 0; i < mesh.nHalfedges(); i++) {
    Halfedge he = mesh.halfedge(i);
    heNext.push_back(ind(he.next().getIndex()));
    heVertex.push_back(ind(he.vertex().getIndex()));
    heFace.push_back(ind(he.face().getIndex()));
    heSibling.push_back(ind(he.sibling().getIndex()));
    heEdge.push_back(ind(he.edge().getIndex()));
    heOrient.push_back(he.orientation());
    heOutNext.push_back(ind(he.nextOutgoingNeighbor().getIndex()));
    heInNext.push_back(ind(he.nextIncomingNeighbor().getIndex()));
  }
  putArray("he_next", heNext);
  putArray("he_vertex", heVertex);
  putArray("he_face", heFace);
  putArray("he_sibling", heSibling);
  putArray("he_edge", heEdge);
  putArray("he_orient", heOrient);
  putArray("he_out_next", heOutNext);
  putArray("he_in_next", heInNext);

  std::vector<long long> vHalfedge, vDegree, vFaceDegree, vBoundary, vManifold;
  std::vector<long long> vAdjVertices, vAdjEdges, vAdjFaces, vAdjCorners, vOutgoing, vIncoming;
  for (size_t i = 0; i < mesh.nVertices(); i++) {
    Vertex v = mesh.vertex(i);
    vHalfedge.push_back(ind(v.halfedge().getIndex()));
    vDegree.push_back(v.degree());
    vFaceDegree.push_back(v.faceDegree());
    vBoundary.push_back(v.isBoundary());
    vManifold.push_back(v.isManifold());
    appendList(vAdjVertices, v.adjacentVertices());
    appendList(vAdjEdges, v.adjacentEdges());
    appendList(vAdjFaces, v.adjacentFaces());
    appendList(vAdjCorners, v.adjacentCorners());
    appendList(vOutgoing, v.outgoingHalfedges());
    appendList(vIncoming, v.incomingHalfedges());
  }
  putArray("v_halfedge", vHalfedge);
  putArray("v_degree", vDegree);
  putArray("v_face_degree", vFaceDegree);
  putArray("v_boundary", vBoundary);
  putArray("v_manifold", vManifold);
  putArray("v_adj_vertices", vAdjVertices);
  putArray("v_adj_edges", vAdjEdges);
  putArray("v_adj_faces", vAdjFaces);
  putArray("v_adj_corners", vAdjCorners);
  putArray("v_outgoing", vOutgoing);
  putArray("v_incoming", vIncoming);

  std::vector<long long> eHalfedge, eDegree, eBoundary, eManifold, eOriented, eAdjFaces;
  for (size_t i = 0; i < mesh.nEdges(); i++) {
    Edge e = mesh.edge(i);
    eHalfedge.push_back(ind(e.halfedge().getIndex()));
    eDegree.push_back(e.degree());
    eBoundary.push_back(e.isBoundary());
    eManifold.push_back(e.isManifold());
    eOriented.push_back(e.isOriented());
    appendList(eAdjFaces, e.adjacentFaces());
  }
  putArray("e_halfedge", eHalfedge);
  putArray("e_degree", eDegree);
  putArray("e_boundary", eBoundary);
  putArray("e_manifold", eManifold);
  putArray("e_oriented", eOriented);
  putArray("e_adj_faces", eAdjFaces);

  std::vector<long long> fHalfedge, fDegree, fAdjFaces;
  for (size_t i = 0; i < mesh.nFaces(); i++) {
    Face f = mesh.face(i);
    fHalfedge.push_back(ind(f.halfedge().getIndex()));
    fDegree.push_back(f.degree());
    appendList(fAdjFaces, f.adjacentFaces());
  }
  putArray("f_halfedge", fHalfedge);
  putArray("f_degree", fDegree);
  putArray("f_adj_faces", fAdjFaces);
}

static void putManifold(ManifoldSurfaceMesh& mesh) {
  mesh.validateConnectivity();
  putArray("m_counts", {(long long)mesh.nVertices(), (long long)mesh.nEdges(), (long long)mesh.nFaces(),
                        (long long)mesh.nHalfedges(), (long long)mesh.nBoundaryLoops()});
  std::vector<long long> heNext, heVertex, heFace;
  for (size_t i = 0; i < mesh.nHalfedges(); i++) {
    Halfedge he = mesh.halfedge(i);
    heNext.push_back(ind(he.next().getIndex()));
    heVertex.push_back(ind(he.vertex().getIndex()));
    heFace.push_back(ind(he.face().getIndex()));
  }
  putArray("m_he_next", heNext);
  putArray("m_he_vertex", heVertex);
  putArray("m_he_face", heFace);
  std::vector<long long> vHalfedge, fHalfedge;
  for (size_t i = 0; i < mesh.nVertices(); i++) vHalfedge.push_back(ind(mesh.vertex(i).halfedge().getIndex()));
  for (size_t i = 0; i < mesh.nFaces(); i++) fHalfedge.push_back(ind(mesh.face(i).halfedge().getIndex()));
  putArray("m_v_halfedge", vHalfedge);
  putArray("m_f_halfedge", fHalfedge);
}

static size_t nPairingsDiffering = 0;

// separateNonmanifoldEdges, pairing an edge's halfedge with the first
// sibling pointing the other way (the port's rule)
static void separateEdgesCorrected(SurfaceMesh& mesh) {
  size_t n = mesh.nEdges();
  for (size_t i = 0; i < n; i++) {
    Edge e = mesh.edge(i);
    while (!e.isManifold()) {
      Halfedge a = e.halfedge();
      Halfedge b = a.sibling();
      for (Halfedge s = b; s != a; s = s.sibling()) {
        if (s.orientation() != a.orientation()) {
          b = s;
          break;
        }
      }
      if (b != a.sibling()) nPairingsDiffering++;
      mesh.separateToNewEdge(a, b);
    }
  }
}

static void repair(SurfaceMesh& mesh, bool gcPairing = false) {
  std::printf("op separate_edges\n");
  if (gcPairing) mesh.separateNonmanifoldEdges();
  else separateEdgesCorrected(mesh);
  putState(mesh);

  std::printf("op orient\n");
  mesh.greedilyOrientFaces();
  putState(mesh);

  std::printf("op separate_vertices\n");
  VertexData<Vertex> parents = mesh.separateNonmanifoldVertices();
  std::vector<long long> p;
  for (Vertex v : mesh.vertices()) p.push_back(ind(parents[v].getIndex()));
  putArray("parents", p);
  putState(mesh);

  std::unique_ptr<ManifoldSurfaceMesh> manifold;
  bool threw = false;
  try {
    manifold = mesh.toManifoldMesh();
  } catch (const std::exception&) {
    threw = true;
  }
  std::printf("op to_manifold %d\n", threw ? 1 : 0);
  if (!threw) putManifold(*manifold);
}

static void flip(SurfaceMesh& mesh, size_t e, bool prevent) {
  bool r = mesh.flip(mesh.edge(e), prevent);
  std::printf("op flip %zu %d %d\n", e, prevent ? 1 : 0, r ? 1 : 0);
  putState(mesh);
}

static void invert(SurfaceMesh& mesh, size_t f) {
  mesh.invertOrientation(mesh.face(f));
  std::printf("op invert %zu\n", f);
  putState(mesh);
}

static Face duplicate(SurfaceMesh& mesh, size_t f) {
  Face g = mesh.duplicateFace(mesh.face(f));
  std::printf("op duplicate %zu %zu\n", f, g.getIndex());
  putState(mesh);
  return g;
}

static void separateToNewEdge(SurfaceMesh& mesh, size_t a, size_t b) {
  Edge e = mesh.separateToNewEdge(mesh.halfedge(a), mesh.halfedge(b));
  std::printf("op separate_to_new_edge %zu %zu %zu\n", a, b, e.getIndex());
  putState(mesh);
}

// Builds the mesh and runs the repairs
static void repairCase(const std::string& name, const Polygons& faces, bool gcPairing = false) {
  std::printf("case %s\n", name.c_str());
  putFaces(faces);
  SurfaceMesh mesh(faces);
  std::printf("op build\n");
  putState(mesh);
  repair(mesh, gcPairing);
  std::printf("end\n");
}

// Builds the mesh, runs mutations on it, then the repairs
static void mutationCase(const std::string& name, const Polygons& faces) {
  std::printf("case %s\n", name.c_str());
  putFaces(faces);
  SurfaceMesh mesh(faces);
  std::printf("op build\n");
  putState(mesh);

  // flips: a few edges between faces that agree, a few between faces that
  // disagree (geometry-central inverts one face for the flip), with and
  // without preventing self edges
  size_t nAgree = 0, nDisagree = 0;
  for (size_t i = 0; i < mesh.nEdges() && (nAgree < 3 || nDisagree < 3); i += 3) {
    Edge e = mesh.edge(i);
    if (e.isBoundary() || !e.isManifold()) continue;
    bool agree = e.isOriented();
    if (agree && nAgree < 3) {
      flip(mesh, i, nAgree != 1);
      nAgree++;
    } else if (!agree && nDisagree < 3) {
      flip(mesh, i, nDisagree != 1);
      nDisagree++;
    }
  }
  flip(mesh, 0, true); // perhaps a boundary edge, or flipped already

  invert(mesh, 0);
  invert(mesh, mesh.nFaces() / 2);

  // a duplicated face makes its edges non-manifold; split two halfedges of
  // one of them off, then flip a non-manifold edge (refused)
  Face g = duplicate(mesh, 1);
  Halfedge h = g.halfedge().next();
  std::vector<Halfedge> around;
  for (Halfedge s : h.edge().adjacentHalfedges()) around.push_back(s);
  if (around.size() >= 3) separateToNewEdge(mesh, around[0].getIndex(), around[2].getIndex());
  flip(mesh, g.halfedge().edge().getIndex(), true);
  duplicate(mesh, mesh.nFaces() / 3);

  repair(mesh);
  std::printf("end\n");
}

// === Meshes from geometry-central's test assets (Keenan Crane's models, CC0)

// The face lists of a binary little-endian PLY with `property list uchar int`
// faces (the format of geometry-central's bob_small.ply)
static Polygons readPlyFaces(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::string line;
  size_t nVertices = 0, nFaces = 0, vertexBytes = 0;
  std::string element;
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    std::string word;
    ss >> word;
    if (word == "element") {
      ss >> element;
      if (element == "vertex") ss >> nVertices;
      if (element == "face") ss >> nFaces;
    } else if (word == "property" && element == "vertex") {
      std::string type;
      ss >> type;
      if (type == "float" || type == "int" || type == "uint") vertexBytes += 4;
      else if (type == "double") vertexBytes += 8;
      else if (type == "uchar" || type == "char") vertexBytes += 1;
      else throw std::runtime_error("unexpected vertex property type " + type);
    } else if (word == "end_header") {
      break;
    }
  }
  in.seekg(nVertices * vertexBytes, std::ios::cur);
  Polygons faces(nFaces);
  for (size_t i = 0; i < nFaces; i++) {
    unsigned char degree;
    in.read(reinterpret_cast<char*>(&degree), 1);
    for (unsigned k = 0; k < degree; k++) {
      int32_t v;
      in.read(reinterpret_cast<char*>(&v), 4);
      faces[i].push_back(v);
    }
  }
  if (!in) throw std::runtime_error("truncated " + path);
  return faces;
}

// === Generated meshes

// An n x m grid of vertices, triangulated
static Polygons grid(size_t n, size_t m) {
  Polygons f;
  for (size_t i = 0; i + 1 < n; i++) {
    for (size_t j = 0; j + 1 < m; j++) {
      size_t a = i * m + j, b = a + 1, c = a + m + 1, d = a + m;
      f.push_back({a, b, c});
      f.push_back({a, c, d});
    }
  }
  return f;
}

// An n x m torus, triangulated: closed, genus 1
static Polygons torus(size_t n, size_t m) {
  Polygons f;
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < m; j++) {
      size_t a = i * m + j, b = i * m + (j + 1) % m;
      size_t c = ((i + 1) % n) * m + (j + 1) % m, d = ((i + 1) % n) * m + j;
      f.push_back({a, b, c});
      f.push_back({a, c, d});
    }
  }
  return f;
}

// A cube of quads on vertices base .. base + 7, but with the vertex `shared`
// in place of its vertex `which` (and `shared2` of `which2`, if given)
static Polygons cube(size_t base, size_t which = 8, size_t shared = 0, size_t which2 = 8, size_t shared2 = 0) {
  Polygons f = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}};
  for (auto& q : f) {
    for (auto& v : q) {
      if (v == which) v = shared;
      else if (v == which2) v = shared2;
      else v += base;
    }
  }
  return f;
}

static Polygons concat(Polygons a, const Polygons& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// Renumbers the vertices densely in order of first use
static Polygons compact(Polygons f) {
  std::vector<long long> map;
  size_t next = 0;
  for (auto& q : f) {
    for (auto& v : q) {
      if (v >= map.size()) map.resize(v + 1, -1);
      if (map[v] < 0) map[v] = next++;
      v = map[v];
    }
  }
  return f;
}

// A Mobius strip of n quads around, each cut into two triangles
static Polygons mobius(size_t n) {
  // vertices 2i (one edge) and 2i + 1 (the other); after a turn they swap
  Polygons f;
  for (size_t i = 0; i < n; i++) {
    size_t a = 2 * i, b = 2 * i + 1;
    size_t c, d;
    if (i + 1 < n) {
      c = 2 * (i + 1);
      d = 2 * (i + 1) + 1;
    } else {
      c = 1;
      d = 0;
    }
    f.push_back({a, c, d});
    f.push_back({a, d, b});
  }
  return f;
}

// A strip of n quads (columns 0 .. n), each cut into two triangles, whose
// column `twist` is column `at` turned over (its top vertex column `at`'s
// bottom and vice versa): four faces at that column's edge, the strip
// between the two columns glued to itself with a half twist unless the
// faces are paired as they point
static Polygons twistedStrip(size_t n, size_t at, size_t twist) {
  auto top = [&](size_t c) { return c == twist ? 2 * at + 1 : 2 * c; };
  auto bottom = [&](size_t c) { return c == twist ? 2 * at : 2 * c + 1; };
  Polygons f;
  for (size_t c = 0; c < n; c++) {
    f.push_back({bottom(c), bottom(c + 1), top(c + 1)});
    f.push_back({bottom(c), top(c + 1), top(c)});
  }
  return compact(f);
}

// Reverses each face with probability p
static Polygons scramble(Polygons f, double p, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (auto& q : f) {
    if (u(rng) < p) std::reverse(q.begin(), q.end());
  }
  return f;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s GEOMETRY_CENTRAL_PATH\n", argv[0]);
    return 1;
  }
  std::string assets = std::string(argv[1]) + "/test/assets/";

  // non-manifold edges: books of three and four pages
  repairCase("book3", {{0, 1, 2}, {1, 0, 3}, {0, 1, 4}});
  repairCase("book4", {{0, 1, 2}, {1, 0, 3}, {0, 1, 4}, {1, 0, 5}});
  repairCase("book4_same", {{0, 1, 2}, {0, 1, 3}, {0, 1, 4}, {1, 0, 5}});
  // non-manifold vertices
  repairCase("bowtie", {{0, 1, 2}, {0, 3, 4}});
  repairCase("cubes_vertex", compact(concat(cube(0), cube(8, 0, 6))));
  // two cubes sharing an edge: four quads at it
  repairCase("cubes_edge", compact(concat(cube(0), cube(8, 0, 6, 1, 7))));
  // orientation
  repairCase("flipped_grid", scramble(grid(6, 7), 0.3, 1));
  repairCase("flipped_torus", scramble(torus(8, 6), 0.25, 2));
  repairCase("mobius", mobius(8));
  // geometry-central's own pairing glues the twisted strip into a Mobius
  // band (toManifoldMesh throws); the corrected pairing does not
  repairCase("twisted_strip", twistedStrip(8, 2, 6));
  repairCase("twisted_strip_gc", twistedStrip(8, 2, 6), true);
  // a sheet with a fin and a duplicated face; polygons meeting at a vertex
  {
    Polygons f = grid(5, 5);
    f.push_back({6, 7, 25});      // a fin along an interior edge
    f.push_back(f[9]);            // a duplicate face
    f.push_back({12, 26, 27, 28}); // a quad touching the sheet at vertex 12
    repairCase("fin_sheet", f);
  }
  repairCase("mixed_polys", {{0, 1, 2, 3, 4}, {0, 5, 6, 7}, {0, 4, 8}, {5, 0, 9, 10, 11, 12}, {3, 2, 13, 14}});
  {
    Polygons bob = readPlyFaces(assets + "bob_small.ply");
    Polygons f = scramble(bob, 0.1, 3);
    for (size_t i = 0; i < 5; i++) f.push_back(bob[i * 37]);
    repairCase("bob_messy", f);
  }

  mutationCase("mut_grid", scramble(grid(6, 6), 0.3, 4));
  mutationCase("mut_torus", scramble(torus(7, 5), 0.3, 5));
  mutationCase("mut_book", {{0, 1, 2}, {1, 0, 3}, {0, 1, 4}, {2, 1, 5}, {3, 0, 6}});

  std::fprintf(stderr, "pairings differing from geometry-central's: %zu\n", nPairingsDiffering);
  return 0;
}
