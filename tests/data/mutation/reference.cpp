// Reference mutations for tests/test_mutation.mojo: scripts of
// geometry-central's ManifoldSurfaceMesh mutations (flip, split, collapse,
// ...) and compress(), with the result of each operation and the mesh's
// raw arrays after it. Build and run with `pixi run -e ref ref-data`; the
// first argument is the geometry-central checkout (for bob_small.ply, CC0).
//
// Output, one record per script:
//
//   script NAME
//   faces F
//   DEGREE V0 V1 ...                  (F lines: the starting mesh)
//   op NAME ARG... = RESULT...         (an operation; RESULT is `threw` if
//                                       geometry-central threw)
//   state                              (the mesh after the operations so far)
//   ARRAY N X0 X1 ...                  (see emitState)
//   endstate
//   labels                             (the containers made by `op label`)
//   ARRAY N X0 X1 ...                  (each container over the live elements)
//   endlabels
//   end
//
// Arguments and results are element indices (-1 is INVALID_IND) or 0/1.

#include "geometrycentral/surface/manifold_surface_mesh.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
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

static void putArray(const char* name, const std::vector<long long>& xs) {
  std::printf("%s %zu", name, xs.size());
  for (long long x : xs) std::printf(" %lld", x);
  std::printf("\n");
}

// === The state of a mesh: counts, capacities, index sizes, and the raw
// connectivity over every index in use (dead elements read -1)

static void emitState(ManifoldSurfaceMesh& mesh) {
  mesh.validateConnectivity();
  // the interior halfedges, counted (geometry-central's own count drifts
  // in separateEdge and removeFaceAlongBoundary)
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
  std::vector<long long> heNext, heVertex, heFace;
  for (size_t i = 0; i < mesh.halfedgeIndexSize(); i++) {
    Halfedge he = mesh.halfedge(i);
    heNext.push_back(ind(he.next().getIndex()));
    heVertex.push_back(ind(he.vertex().getIndex()));
    heFace.push_back(ind(he.face().getIndex()));
  }
  std::vector<long long> vHalfedge, fHalfedge, blHalfedge;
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

// === A script: the mesh, the containers `op label` made, and the operations

struct Script {
  ManifoldSurfaceMesh mesh;
  std::unique_ptr<VertexData<long long>> vData;
  std::unique_ptr<HalfedgeData<long long>> heData;
  std::unique_ptr<CornerData<long long>> cData;
  std::unique_ptr<EdgeData<long long>> eData;
  std::unique_ptr<FaceData<long long>> fData;

  Script(const std::string& name, const Polygons& faces) : mesh(faces) {
    std::printf("script %s\nfaces %zu\n", name.c_str(), faces.size());
    for (const auto& f : faces) {
      std::printf("%zu", f.size());
      for (size_t v : f) std::printf(" %zu", v);
      std::printf("\n");
    }
  }
  ~Script() { std::printf("end\n"); }

  // Run one operation, printing it and its result
  void op(const std::string& name, std::vector<long long> args, std::function<std::vector<long long>()> f) {
    std::printf("op %s", name.c_str());
    for (long long a : args) std::printf(" %lld", a);
    std::printf(" =");
    try {
      for (long long r : f()) std::printf(" %lld", r);
    } catch (const std::exception& e) {
      std::printf(" threw");
    }
    std::printf("\n");
  }

  long long flip(Edge e) {
    long long r;
    op("flip", {ind(e.getIndex())}, [&]() { return std::vector<long long>{r = mesh.flip(e)}; });
    return r;
  }
  void insertAlong(Edge e) {
    op("insert_along", {ind(e.getIndex())},
       [&]() { return std::vector<long long>{ind(mesh.insertVertexAlongEdge(e).getIndex())}; });
  }
  void split(Edge e) {
    op("split", {ind(e.getIndex())},
       [&]() { return std::vector<long long>{ind(mesh.splitEdgeTriangular(e).getIndex())}; });
  }
  void connect(Halfedge a, Halfedge b) {
    op("connect", {ind(a.getIndex()), ind(b.getIndex())},
       [&]() { return std::vector<long long>{ind(mesh.connectVertices(a, b).getIndex())}; });
  }
  void insertVertex(Face f) {
    op("insert_vertex", {ind(f.getIndex())},
       [&]() { return std::vector<long long>{ind(mesh.insertVertex(f).getIndex())}; });
  }
  void collapse(Edge e) {
    op("collapse", {ind(e.getIndex())},
       [&]() { return std::vector<long long>{ind(mesh.collapseEdgeTriangular(e).getIndex())}; });
  }
  void removeVertex(Vertex v) {
    op("remove_vertex", {ind(v.getIndex())},
       [&]() { return std::vector<long long>{ind(mesh.removeVertex(v).getIndex())}; });
  }
  void removeEdge(Edge e) {
    op("remove_edge", {ind(e.getIndex())},
       [&]() { return std::vector<long long>{ind(mesh.removeEdge(e).getIndex())}; });
  }
  void removeFace(Face f) {
    op("remove_face", {ind(f.getIndex())},
       [&]() { return std::vector<long long>{mesh.removeFaceAlongBoundary(f)}; });
  }
  void triangulate(Face f) {
    op("triangulate", {ind(f.getIndex())}, [&]() {
      std::vector<long long> out;
      for (Face g : mesh.triangulate(f)) out.push_back(ind(g.getIndex()));
      return out;
    });
  }
  void switchSides(Edge e) {
    op("switch", {ind(e.getIndex())},
       [&]() { return std::vector<long long>{ind(mesh.switchHalfedgeSides(e).getIndex())}; });
  }
  void separate(Edge e) {
    op("separate", {ind(e.getIndex())}, [&]() {
      auto r = mesh.separateEdge(e);
      return std::vector<long long>{ind(std::get<0>(r).getIndex()), ind(std::get<1>(r).getIndex())};
    });
  }
  void compress() {
    op("compress", {}, [&]() {
      mesh.compress();
      return std::vector<long long>{};
    });
  }
  void state() { emitState(mesh); }

  // Containers holding each live element's index; new elements get -1
  void label() {
    op("label", {}, [&]() {
      vData.reset(new VertexData<long long>(mesh, -1));
      heData.reset(new HalfedgeData<long long>(mesh, -1));
      cData.reset(new CornerData<long long>(mesh, -1));
      eData.reset(new EdgeData<long long>(mesh, -1));
      fData.reset(new FaceData<long long>(mesh, -1));
      for (Vertex v : mesh.vertices()) (*vData)[v] = v.getIndex();
      for (Halfedge h : mesh.halfedges()) (*heData)[h] = h.getIndex();
      for (Corner c : mesh.corners()) (*cData)[c] = c.getIndex();
      for (Edge e : mesh.edges()) (*eData)[e] = e.getIndex();
      for (Face f : mesh.faces()) (*fData)[f] = f.getIndex();
      return std::vector<long long>{};
    });
  }
  void labels() {
    std::vector<long long> v, h, c, e, f;
    for (Vertex x : mesh.vertices()) v.push_back((*vData)[x]);
    for (Halfedge x : mesh.halfedges()) h.push_back((*heData)[x]);
    for (Corner x : mesh.corners()) c.push_back((*cData)[x]);
    for (Edge x : mesh.edges()) e.push_back((*eData)[x]);
    for (Face x : mesh.faces()) f.push_back((*fData)[x]);
    std::printf("labels\n");
    putArray("vertex", v);
    putArray("halfedge", h);
    putArray("corner", c);
    putArray("edge", e);
    putArray("face", f);
    std::printf("endlabels\n");
  }

  // The first live edge (face, vertex) at or after index i, cyclically
  Edge liveEdge(size_t i) {
    size_t n = mesh.edgeIndexSize();
    for (size_t k = 0; k < n; k++) {
      Edge e = mesh.edge((i + k) % n);
      if (!e.isDead()) return e;
    }
    throw std::runtime_error("no live edge");
  }
  Face liveFace(size_t i) {
    size_t n = mesh.faceIndexSize();
    for (size_t k = 0; k < n; k++) {
      Face f = mesh.face((i + k) % n);
      if (!f.isDead()) return f;
    }
    throw std::runtime_error("no live face");
  }
  Vertex liveVertex(size_t i) {
    size_t n = mesh.vertexIndexSize();
    for (size_t k = 0; k < n; k++) {
      Vertex v = mesh.vertex((i + k) % n);
      if (!v.isDead()) return v;
    }
    throw std::runtime_error("no live vertex");
  }
};

// === Meshes (as in tests/data/surface/reference.cpp)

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

static Polygons tet() { return {{0, 1, 2}, {0, 2, 3}, {0, 3, 1}, {1, 3, 2}}; }

static Polygons dodecahedron() {
  Polygons f = {{4, 1, 2, 3, 5},     {8, 6, 7, 3, 2},     {12, 9, 10, 11, 13}, {16, 14, 15, 11, 10},
                {18, 17, 13, 11, 15}, {17, 18, 5, 3, 7},   {20, 19, 8, 2, 1},   {19, 20, 16, 10, 9},
                {19, 9, 12, 6, 8},    {6, 12, 13, 17, 7},  {14, 4, 5, 18, 15},  {4, 14, 16, 20, 1}};
  for (auto& p : f)
    for (auto& v : p) v -= 1;
  return f;
}

static Polygons grid(size_t n, size_t m, bool triangles) {
  Polygons f;
  for (size_t i = 0; i + 1 < n; i++) {
    for (size_t j = 0; j + 1 < m; j++) {
      size_t a = i * m + j, b = a + 1, c = a + m + 1, d = a + m;
      if (!triangles) {
        f.push_back({a, b, c, d});
      } else if ((i + j) % 2 == 0) {
        f.push_back({a, b, c});
        f.push_back({a, c, d});
      } else {
        f.push_back({a, b, d});
        f.push_back({b, c, d});
      }
    }
  }
  return f;
}

static Polygons annulus(size_t k, size_t r) {
  Polygons f;
  for (size_t i = 0; i < r; i++) {
    for (size_t j = 0; j < k; j++) {
      size_t a = i * k + j, b = i * k + (j + 1) % k;
      f.push_back({a, b, b + k, a + k});
    }
  }
  return f;
}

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

static Polygons bipyramid(size_t k) {
  Polygons f;
  size_t top = k, bottom = k + 1;
  for (size_t j = 0; j < k; j++) {
    size_t a = j, b = (j + 1) % k;
    f.push_back({a, b, top});
    f.push_back({b, a, bottom});
  }
  return f;
}

static Polygons fan(size_t k) {
  Polygons f;
  for (size_t j = 1; j <= k; j++) f.push_back({0, j, j % k + 1});
  return f;
}

// === Scripts, after geometry-central's test/src/halfedge_mutation_test.cpp

struct Named {
  std::string name;
  Polygons faces;
  bool triangular;
};

static size_t stride(size_t n, size_t count) { return (size_t)std::ceil(n / (double)count); }

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s GEOMETRY_CENTRAL_PATH\n", argv[0]);
    return 1;
  }
  std::string assets = std::string(argv[1]) + "/test/assets/";
  Polygons bob = readPlyFaces(assets + "bob_small.ply");

  std::vector<Named> meshes = {
      {"tet", tet(), true},
      {"dodecahedron", dodecahedron(), false},
      {"grid_triangles", grid(6, 5, true), true},
      {"grid_quads", grid(5, 4, false), false},
      {"annulus", annulus(9, 3), false},
      {"torus", torus(8, 6), true},
      {"bipyramid", bipyramid(8), true},
      {"fan", fan(8), true},
      {"bob_small", bob, true},
  };

  for (const Named& m : meshes) {
    { // EdgeFlipTest
      Script s(m.name + "/flip", m.faces);
      size_t inc = stride(s.mesh.nVertices(), 10), k = 0;
      for (int i = 0; i < 10; i++) {
        s.flip(s.mesh.edge(k));
        k = (k + inc) % s.mesh.nVertices();
      }
      s.state();
    }
    { // InsertVertexAlongEdgeTest
      Script s(m.name + "/insert_along", m.faces);
      size_t inc = stride(s.mesh.nVertices(), 10), k = 0;
      for (int i = 0; i < 10; i++) {
        s.insertAlong(s.mesh.edge(k));
        k = (k + inc) % s.mesh.nVertices();
      }
      s.state();
    }
    bool small = m.name != "bob_small"; // whole-mesh subdivisions of bob are 400 KB each
    if (small) { // InsertVertexAndTriangulateSubdivideTest, with containers
      Script s(m.name + "/insert_triangulate", m.faces);
      s.label();
      std::vector<Edge> edges;
      for (Edge e : s.mesh.edges()) edges.push_back(e);
      for (Edge e : edges) s.insertAlong(e);
      s.state();
      std::vector<Face> faces;
      for (Face f : s.mesh.faces()) faces.push_back(f);
      for (Face f : faces) s.triangulate(f);
      s.state();
      s.labels();
      s.compress();
      s.state();
      s.labels();
    }
    { // a vertex in every third face
      Script s(m.name + "/insert_vertex", m.faces);
      size_t n = s.mesh.nFaces();
      for (size_t i = 0; i < n; i += 3) s.insertVertex(s.mesh.face(i));
      s.state();
    }
    if (!m.triangular) { // connect two vertices across faces
      Script s(m.name + "/connect", m.faces);
      size_t n = s.mesh.nFaces();
      for (size_t i = 0; i < n; i += 2) {
        Halfedge a = s.mesh.face(i).halfedge();
        s.connect(a, a.next().next());
      }
      s.connect(s.mesh.face(1).halfedge(), s.mesh.face(1).halfedge().next()); // adjacent: throws
      s.connect(s.mesh.face(1).halfedge(), s.mesh.face(3).halfedge());        // different faces: throws
      s.state();
    }
    if (m.triangular) {
      if (small) { // SplitFlipSubdivide, with containers through a compress
        Script s(m.name + "/split_flip", m.faces);
        size_t nOld = s.mesh.nVertices();
        s.label();
        std::vector<Edge> edges;
        for (Edge e : s.mesh.edges()) edges.push_back(e);
        for (Edge e : edges) s.split(e);
        s.state();
        size_t nE = s.mesh.edgeIndexSize();
        for (size_t i = 0; i < nE; i++) {
          Edge e = s.mesh.edge(i);
          bool aNew = e.halfedge().vertex().getIndex() >= nOld;
          bool bNew = e.halfedge().twin().vertex().getIndex() >= nOld;
          if (aNew != bNew) s.flip(e);
        }
        s.state();
        s.compress();
        s.state();
        s.labels();
      }
      { // EdgeSplitTest
        Script s(m.name + "/split", m.faces);
        size_t inc = stride(s.mesh.nVertices(), 10), k = 0;
        for (int i = 0; i < 10; i++) {
          s.split(s.mesh.edge(k));
          k = (k + inc) % s.mesh.nVertices();
        }
        s.state();
      }
      { // EdgeFlipClosedManyTest (and on meshes with boundary)
        Script s(m.name + "/flip_many", m.faces);
        size_t k = 0;
        for (int i = 0; i < 1000; i++) {
          s.flip(s.mesh.edge(k));
          k = (k + 1) % s.mesh.nVertices();
        }
        s.state();
      }
      { // collapses until a third of the edges are gone, then compress
        Script s(m.name + "/collapse", m.faces);
        s.label();
        std::mt19937_64 rng(m.faces.size());
        size_t target = s.mesh.nEdges() * 2 / 3;
        for (int i = 0; i < 400 && s.mesh.nEdges() > target && s.mesh.nFaces() > 2; i++) {
          s.collapse(s.liveEdge(rng() % s.mesh.edgeIndexSize()));
        }
        s.state();
        s.labels();
        s.compress();
        s.state();
        s.labels();
        s.flip(s.mesh.edge(0));
        s.split(s.mesh.edge(1));
        s.state();
      }
      { // boundary collapses
        Script s(m.name + "/collapse_boundary", m.faces);
        std::vector<Edge> boundary;
        for (Edge e : s.mesh.edges())
          if (e.isBoundary()) boundary.push_back(e);
        for (size_t i = 0; i < boundary.size(); i += 2)
          if (!boundary[i].isDead()) s.collapse(boundary[i]);
        s.state();
        s.compress();
        s.state();
      }
    }
    { // vertex removal, with containers through a compress
      Script s(m.name + "/remove_vertex", m.faces);
      s.label();
      std::mt19937_64 rng(m.faces.size() + 1);
      for (int i = 0; i < 12; i++) {
        Vertex v = s.liveVertex(rng() % s.mesh.vertexIndexSize());
        if (v.isBoundary()) continue;
        if (s.mesh.nFaces() < 4) break;
        s.removeVertex(v);
      }
      s.state();
      s.compress();
      s.state();
      s.labels();
    }
    { // edge removal
      Script s(m.name + "/remove_edge", m.faces);
      std::mt19937_64 rng(m.faces.size() + 2);
      for (int i = 0; i < 12 && s.mesh.nFaces() > 2; i++) {
        Edge e = s.liveEdge(rng() % s.mesh.edgeIndexSize());
        s.removeEdge(e);
      }
      s.state();
      s.compress();
      s.state();
    }
    if (m.triangular) { // removing faces along the boundary (geometry-central's handles triangles)
      Script s(m.name + "/remove_face", m.faces);
      size_t n = s.mesh.nFaces();
      for (size_t i = 0; i < n; i += 2) {
        Face f = s.mesh.face(i);
        if (f.isDead()) continue;
        s.removeFace(f);
      }
      s.state();
      s.compress();
      s.state();
    }
    { // switching halfedge sides, interior and boundary
      Script s(m.name + "/switch", m.faces);
      size_t n = s.mesh.nEdges();
      for (size_t i = 0; i < n; i += 3) {
        bool boundary = s.mesh.edge(i).isBoundary();
        s.switchSides(s.mesh.edge(i));
        if (boundary) s.switchSides(s.mesh.edge(i)); // back: e.halfedge() must be interior
      }
      s.state();
    }
    if (m.triangular) { // separating edges (geometry-central's walks triangles)
      Script s(m.name + "/separate", m.faces);
      size_t n = s.mesh.nEdges();
      for (size_t i = 0; i < n; i += 5) s.separate(s.mesh.edge(i));
      s.state();
      s.compress();
      s.state();
    }
  }

  { // RemoveVertex, RemoveVertexAndCompress, CollapseEdge (bob_small)
    Script s("bob_small/gc_tests", bob);
    s.removeVertex(s.mesh.vertex(7));
    s.removeVertex(s.mesh.vertex(12));
    s.removeVertex(s.mesh.vertex(44));
    s.collapse(s.mesh.edge(7));
    s.state();
    s.compress();
    s.state();
  }
  return 0;
}
