// Reference results for tests/test_meshio.mojo: geometry-central reading mesh
// files with SimplePolygonMesh and readManifoldSurfaceMesh, and its
// SimplePolygonMesh clean-ups. Build and run with `pixi run -e ref ref-data`
// from the repository root; the first argument is the geometry-central
// checkout.
//
// The driver first writes the test files to tests/data/meshio/files/:
// some with geometry-central's own OBJ writer, the rest by hand here, in
// every format and variant the readers take (PLY ASCII and binary of both
// byte orders, ASCII and binary STL, OFF and OBJ with comments, CRLF line
// ends, texture coordinates, ...). Then it reads those, the CC0 meshes in
// tests/meshes/, and every mesh in geometry-central's test/assets/, and
// writes one line per result:
//
//   simple PATH TYPE F V P HPOLY HCOORD HPARAM     SimplePolygonMesh(PATH)
//   manifold PATH TYPE NV NF HFACES HPOS HPARAM    readParameterizedManifoldSurfaceMesh
//   op PATH OPERATION F V P HPOLY HCOORD HPARAM HEXTRA   a clean-up after reading
//   union PATH PATH F V P HPOLY HCOORD HPARAM      unionMeshes of the two
//
// or `simple PATH TYPE threw` / `manifold PATH TYPE threw` where
// geometry-central throws. PATH is relative to the repository root, or
// `gc:` and a path in the geometry-central checkout (those files are not
// copied: most carry no license). TYPE is `-` (from the extension) or
// the type passed. F, V, P count faces, vertices, and texture coordinate
// lists (NV, NF the mesh's vertices and faces). The H fields are hashes
// (`hashWords` below, printed as signed 64-bit integers) of:
//
//   HPOLY   each face's degree, then its vertex indices
//   HCOORD  each vertex's x, y, z as IEEE 754 bit patterns
//   HPARAM  each texture coordinate list's length, then its u, v bits
//           (P and HPARAM count no lists where every list is empty; see
//           normalParams)
//   HFACES  the mesh's getFaceVertexList, as HPOLY
//   HPOS    the mesh's vertex positions, as HCOORD
//   HPARAM (manifold)  for each corner of mesh.corners(): its index, u, v
//   HEXTRA  stripUnusedVertices's index map (INVALID_IND as -1), else 0
//
// Hashing keeps the data small and keeps the unlicensed meshes out of
// this repository; a mismatch says which part differs.

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/simple_polygon_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace geometrycentral;
using namespace geometrycentral::surface;

static std::string GC;
static const std::string FILES = "tests/data/meshio/files/";

// === Hashing: FNV-1a over 64-bit words

struct Hash {
  uint64_t h = 14695981039346656037ull;
  void word(uint64_t w) {
    h ^= w;
    h *= 1099511628211ull;
  }
  void real(double x) {
    uint64_t w;
    std::memcpy(&w, &x, 8);
    word(w);
  }
  long long value() const { return (long long)h; }
};

static long long hashPolygons(const std::vector<std::vector<size_t>>& polys) {
  Hash h;
  for (const auto& f : polys) {
    h.word(f.size());
    for (size_t i : f) h.word(i == INVALID_IND ? (uint64_t)-1 : i);
  }
  return h.value();
}

static long long hashCoords(const std::vector<Vector3>& ps) {
  Hash h;
  for (const Vector3& p : ps) {
    h.real(p.x);
    h.real(p.y);
    h.real(p.z);
  }
  return h.value();
}

static long long hashParams(const std::vector<std::vector<Vector2>>& uv) {
  Hash h;
  for (const auto& f : uv) {
    h.word(f.size());
    for (Vector2 c : f) {
      h.real(c.x);
      h.real(c.y);
    }
  }
  return h.value();
}

static std::string resolve(const std::string& path) {
  if (path.rfind("gc:", 0) == 0) return GC + "/" + path.substr(3);
  return path;
}

// geometry-central's OBJ reader gives a file with no texture coordinates an
// empty list for each face (a corner with no `vt` index reads as index 0,
// then is dropped as out of range); mogeometry gives it none. Lists that
// are all empty are recorded as none.
static std::vector<std::vector<Vector2>> normalParams(const SimplePolygonMesh& m) {
  for (const auto& f : m.paramCoordinates) {
    if (!f.empty()) return m.paramCoordinates;
  }
  return {};
}

static void putSimple(const char* tag, const SimplePolygonMesh& m) {
  std::vector<std::vector<Vector2>> uv = normalParams(m);
  std::printf("%s %zu %zu %zu %lld %lld %lld", tag, m.nFaces(), m.nVertices(), uv.size(), hashPolygons(m.polygons),
              hashCoords(m.vertexCoordinates), hashParams(uv));
}

// === Records

static void emitSimple(const std::string& path, const std::string& type = "") {
  std::printf("simple %s %s", path.c_str(), type.empty() ? "-" : type.c_str());
  try {
    SimplePolygonMesh m(resolve(path), type);
    putSimple("", m);
    std::printf("\n");
  } catch (const std::exception& e) {
    std::printf(" threw\n");
  }
}

static void emitManifold(const std::string& path, const std::string& type = "") {
  std::printf("manifold %s %s", path.c_str(), type.empty() ? "-" : type.c_str());
  try {
    std::unique_ptr<ManifoldSurfaceMesh> mesh;
    std::unique_ptr<VertexPositionGeometry> geom;
    std::unique_ptr<CornerData<Vector2>> param;
    if (type.empty()) {
      std::tie(mesh, geom, param) = readParameterizedManifoldSurfaceMesh(resolve(path));
    } else {
      std::tie(mesh, geom, param) = readParameterizedManifoldSurfaceMesh(resolve(path), type);
    }
    std::vector<Vector3> pos;
    for (Vertex v : mesh->vertices()) pos.push_back(geom->vertexPositions[v]);
    Hash hp;
    for (Corner c : mesh->corners()) {
      hp.word(c.getIndex());
      hp.real((*param)[c].x);
      hp.real((*param)[c].y);
    }
    std::printf(" %zu %zu %lld %lld %lld\n", mesh->nVertices(), mesh->nFaces(),
                hashPolygons(mesh->getFaceVertexList()), hashCoords(pos), hp.value());
  } catch (const std::exception& e) {
    std::printf(" threw\n");
  }
}

static void emitOp(const std::string& path, const std::string& op) {
  SimplePolygonMesh m(resolve(path));
  long long extra = 0;
  if (op == "merge_identical_vertices") {
    m.mergeIdenticalVertices();
  } else if (op == "strip_unused_vertices") {
    std::vector<size_t> map = m.stripUnusedVertices();
    Hash h;
    for (size_t i : map) h.word(i == INVALID_IND ? (uint64_t)-1 : i);
    extra = h.value();
  } else if (op == "strip_faces_with_duplicate_vertices") {
    m.stripFacesWithDuplicateVertices();
  } else if (op == "strip_invalid_faces") {
    m.stripInvalidFaces();
  } else if (op == "strip_duplicate_faces") {
    m.stripDuplicateFaces();
  } else if (op == "triangulate") {
    m.triangulate();
  } else if (op == "consistently_orient_faces") {
    m.consistentlyOrientFaces(false);
  } else {
    throw std::runtime_error("unknown op " + op);
  }
  std::printf("op %s %s", path.c_str(), op.c_str());
  putSimple("", m);
  std::printf(" %lld\n", extra);
}

static void emitUnion(const std::string& a, const std::string& b) {
  std::vector<SimplePolygonMesh> ms;
  ms.emplace_back(resolve(a));
  ms.emplace_back(resolve(b));
  std::unique_ptr<SimplePolygonMesh> u = unionMeshes(ms);
  std::printf("union %s %s", a.c_str(), b.c_str());
  putSimple("", *u);
  std::printf("\n");
}

// === Writing the test files

static void writeText(const std::string& name, const std::string& text) {
  std::ofstream out(FILES + name, std::ios::binary);
  out << text;
}

static void writeBytes(const std::string& name, const std::vector<char>& bytes) {
  std::ofstream out(FILES + name, std::ios::binary);
  out.write(bytes.data(), bytes.size());
}

// Doubles that stress parsing and printing: tiny, huge, negative zero,
// integral above 2^53, halfway-looking decimals, random bits
static std::vector<double> trickyDoubles(std::mt19937_64& rng, size_t n) {
  std::vector<double> xs = {0.1,        1.0 / 3.0, -0.0,     1e300,  -2.5e-300, 123456789.123456789,
                            3e16 + 4.0, 1e22,      1e23,     0.30000000000000004, 2.2250738585072014e-308,
                            -1.5,       7.0,       1e-5,     6.02214076e23,       -9007199254740993.0};
  std::uniform_real_distribution<double> unit(-10.0, 10.0);
  std::uniform_int_distribution<int> expo(-30, 30);
  while (xs.size() < n) {
    double x = unit(rng);
    if (xs.size() % 3 == 0) x = std::ldexp(x, expo(rng));
    xs.push_back(x);
  }
  xs.resize(n);
  return xs;
}

// A grid of nx by ny quads, vertices row by row
static std::vector<std::vector<size_t>> gridQuads(size_t nx, size_t ny) {
  std::vector<std::vector<size_t>> faces;
  for (size_t j = 0; j < ny; j++) {
    for (size_t i = 0; i < nx; i++) {
      size_t a = j * (nx + 1) + i;
      faces.push_back({a, a + 1, a + nx + 2, a + nx + 1});
    }
  }
  return faces;
}

static std::vector<Vector3> gridPositions(size_t nx, size_t ny, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> jitter(-0.1, 0.1);
  std::vector<Vector3> ps;
  for (size_t j = 0; j <= ny; j++) {
    for (size_t i = 0; i <= nx; i++) {
      ps.push_back(Vector3{i + jitter(rng), j + jitter(rng), jitter(rng)});
    }
  }
  return ps;
}

// A floating-point value in the PLY's format
template <typename T>
static void putBinary(std::vector<char>& out, T x, bool bigEndian) {
  char b[sizeof(T)];
  std::memcpy(b, &x, sizeof(T));
  if (bigEndian) std::reverse(b, b + sizeof(T));
  out.insert(out.end(), b, b + sizeof(T));
}

static std::string fmt17(double x) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.17g", x);
  return buf;
}

static std::string fmt9(float x) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.9g", x);
  return buf;
}

static void writeFiles() {
  std::mt19937_64 rng(20261130);

  // geometry-central's OBJ writer: a tetrahedron with tricky coordinates
  {
    std::vector<double> xs = trickyDoubles(rng, 12);
    std::vector<Vector3> ps;
    for (size_t i = 0; i < 4; i++) ps.push_back(Vector3{xs[3 * i], xs[3 * i + 1], xs[3 * i + 2]});
    SimplePolygonMesh m({{0, 1, 2}, {0, 3, 1}, {0, 2, 3}, {1, 3, 2}}, ps);
    m.writeMesh(FILES + "tet_gc.obj");
  }
  // ... and a quad grid with texture coordinates, a seam down the middle
  {
    auto faces = gridQuads(4, 3);
    auto ps = gridPositions(4, 3, rng);
    std::vector<double> xs = trickyDoubles(rng, 400);
    size_t k = 0;
    std::vector<std::vector<Vector2>> uv;
    for (size_t f = 0; f < faces.size(); f++) {
      std::vector<Vector2> c;
      for (size_t i = 0; i < 4; i++, k += 2) c.push_back(Vector2{xs[k % xs.size()], xs[(k + 1) % xs.size()]});
      uv.push_back(c);
    }
    for (size_t i = 0; i < ps.size(); i++) ps[i].z = xs[(7 * i + 3) % xs.size()];
    SimplePolygonMesh m(faces, ps, uv);
    m.writeMesh(FILES + "grid_uv_gc.obj");
  }

  // OBJ by hand: comments, groups, materials, w and colors on v lines,
  // normals, v//vn corners, tabs, CRLF line ends, a blank line
  writeText("quirks.obj", "# an OBJ with what readers must skip\r\n"
                          "mtllib quirks.mtl\r\n"
                          "o thing\r\n"
                          "v 0 0 0\r\n"
                          "v 1.0 0 0 1.0\n"
                          "v 1 1 0 0.5 0.25 0.125\n"
                          "\tv\t0\t1\t-0\n"
                          "\n"
                          "vn 0 0 1\n"
                          "g group\n"
                          "s off\n"
                          "usemtl m\n"
                          "f 1//1 2//1 3//1\r\n"
                          "f 1 3 4\n"
                          "v 0.5 0.5 1e-3\n"
                          "f 3 2 5\n"
                          "  f   4   3   5  \n");
  // ... with texture coordinates on every corner (v/vt and v/vt/vn),
  // one vt with a w (not one with only u: geometry-central then leaves v
  // uninitialized)
  writeText("quirks_uv.obj", "v 0 0 0\n"
                             "v 1 0 0\n"
                             "v 1 1 0\n"
                             "v 0 1 0\n"
                             "vt 0.25 0.5\n"
                             "vt 0.75 0.5 0\n"
                             "vt 0.125 1\n"
                             "vt 1e-1 2E-1\n"
                             "vn 0 0 1\n"
                             "f 1/1 2/2 3/3\n"
                             "f 1/1/1 3/3/1 4/4/1\n");
  // ... with unused vertices, used out of order
  writeText("unused.obj", "v 0 0 0\nv 9 9 9\nv 1 0 0\nv 1 1 0\nv 8 8 8\nv 0 1 0\nv 7 7 7\n"
                          "f 6 1 3\nf 6 3 4\n");
  // ... with vertices at identical positions (0 and -0 too)
  writeText("dups.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nv -0 0 0\nv 1 0 0\nv 0 1 -0\nv 1 1 0\n"
                        "f 1 2 3\nf 4 5 6\nf 5 7 6\n");
  // ... with faces stripInvalidFaces removes: too small, an index out of
  // range, a repeated vertex (in a small face and in one of degree 9)
  writeText("bad_faces.obj", "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 2 0 0\nv 2 1 0\nv 3 0 0\nv 3 1 0\n"
                             "f 1 2 3\nf 1 2\nf 1 2 9\nf 1 2 1\nf 2 5 6 3\n"
                             "f 1 2 5 7 8 6 3 4 2\nf 1 2 5 7 8 6 3 4\n");
  // ... with faces listed twice (the same polygon each time)
  writeText("dup_faces.obj", "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 2 0 0\n"
                             "f 3 4 1\nf 1 2 3\nf 2 5 3\nf 1 2 3\nf 3 4 1\nf 1 2 3\n");
  // ... with faces oriented every which way: a strip, a second strip,
  // and three faces sharing an edge (nonmanifold)
  writeText("misoriented.obj", "v 0 0 0\nv 1 0 0\nv 2 0 0\nv 3 0 0\nv 0 1 0\nv 1 1 0\nv 2 1 0\nv 3 1 0\n"
                               "v 0 0 5\nv 1 0 5\nv 0 1 5\nv 1 1 5\nv 0 0 7\n"
                               "f 1 2 6\nf 1 5 6\nf 2 3 7\nf 7 6 2\nf 3 4 8\nf 3 8 7\n"
                               "f 9 10 12\nf 12 11 9\nf 9 10 13\nf 10 9 1\n");

  // OFF: comments, blank lines, the edge count, colors on vertices and
  // faces, mixed degrees
  {
    auto ps = gridPositions(3, 2, rng);
    std::string s = "OFF\n# a grid\n\n" + std::to_string(ps.size()) + " 7 99\n";
    for (Vector3 p : ps) s += fmt17(p.x) + " " + fmt17(p.y) + " " + fmt17(p.z) + " 255 0 0\n";
    s += "# the faces\n";
    s += "4 0 1 5 4 1 0 0\n4 1 2 6 5\n4 2 3 7 6\n4 4 5 9 8\n3 5 6 10\n3 5 10 9\n4 6 7 11 10 0.5 0.5 0.5\n";
    writeText("grid.off", s);
  }

  // PLY, ASCII: comments, obj_info, float positions, a color, an element
  // to skip before the vertices
  auto plyFaces = gridQuads(3, 2);
  {
    auto ps = gridPositions(3, 2, rng);
    std::string s = "ply\nformat ascii 1.0\ncomment made by mogeometry's reference driver\nobj_info nothing\n"
                    "element material 2\nproperty uchar id\nproperty list uchar float shininess\n"
                    "element vertex " +
                    std::to_string(ps.size()) +
                    "\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\n"
                    "element face " +
                    std::to_string(plyFaces.size()) + "\nproperty list uchar int vertex_indices\nend_header\n";
    s += "0 2 0.5 0.25\n1 0\n";
    for (Vector3 p : ps) s += fmt9((float)p.x) + " " + fmt9((float)p.y) + " " + fmt9((float)p.z) + " 200\n";
    for (auto& f : plyFaces) s += "4 " + std::to_string(f[0]) + " " + std::to_string(f[1]) + " " +
                                  std::to_string(f[2]) + " " + std::to_string(f[3]) + "\n";
    writeText("grid_ascii.ply", s);
  }
  // PLY, binary little-endian: double positions with normals after them,
  // uint indices, a face property after the list, an element after the
  // faces
  for (bool big : {false, true}) {
    auto ps = gridPositions(3, 2, rng);
    std::vector<double> xs = trickyDoubles(rng, ps.size());
    for (size_t i = 0; i < ps.size(); i++) ps[i].z = xs[i];
    std::string h = std::string("ply\nformat ") + (big ? "binary_big_endian" : "binary_little_endian") +
                    " 1.0\nelement vertex " + std::to_string(ps.size()) + "\n";
    if (big) {
      h += "property float x\nproperty float y\nproperty float z\n";
      h += "element face " + std::to_string(plyFaces.size()) + "\nproperty list ushort int vertex_index\n";
    } else {
      h += "property double x\nproperty double y\nproperty double z\nproperty float nx\nproperty float "
           "ny\nproperty float nz\n";
      h += "element face " + std::to_string(plyFaces.size()) +
           "\nproperty list uchar uint vertex_indices\nproperty int flags\n";
    }
    h += "element edge 1\nproperty int vertex1\nproperty int vertex2\nend_header\n";
    std::vector<char> out(h.begin(), h.end());
    for (Vector3 p : ps) {
      if (big) {
        putBinary<float>(out, (float)p.x, big);
        putBinary<float>(out, (float)p.y, big);
        putBinary<float>(out, (float)p.z, big);
      } else {
        putBinary<double>(out, p.x, big);
        putBinary<double>(out, p.y, big);
        putBinary<double>(out, p.z, big);
        for (int k = 0; k < 3; k++) putBinary<float>(out, 0.5f, big);
      }
    }
    for (auto& f : plyFaces) {
      if (big) {
        putBinary<uint16_t>(out, 4, big);
        for (size_t i : f) putBinary<int32_t>(out, (int32_t)i, big);
      } else {
        putBinary<uint8_t>(out, 4, big);
        for (size_t i : f) putBinary<uint32_t>(out, (uint32_t)i, big);
        putBinary<int32_t>(out, -7, big);
      }
    }
    putBinary<int32_t>(out, 0, big);
    putBinary<int32_t>(out, 1, big);
    writeBytes(big ? "grid_be.ply" : "grid_le.ply", out);
  }

  // STL: a unit box, 12 triangles, some wound against their normal (the
  // reader reverses those); ASCII with an upper-case header, and binary
  {
    double c[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
    int tris[12][3] = {{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7}, {0, 1, 5}, {0, 5, 4},
                       {1, 2, 6}, {1, 6, 5}, {2, 3, 7}, {2, 7, 6}, {3, 0, 4}, {3, 4, 7}};
    std::string s = "SOLID box\n";
    std::vector<char> bin(80, 0);
    std::string head = "binary box";
    std::copy(head.begin(), head.end(), bin.begin());
    putBinary<uint32_t>(bin, 12, false);
    for (int t = 0; t < 12; t++) {
      Vector3 p0{c[tris[t][0]][0], c[tris[t][0]][1], c[tris[t][0]][2]};
      Vector3 p1{c[tris[t][1]][0], c[tris[t][1]][1], c[tris[t][1]][2]};
      Vector3 p2{c[tris[t][2]][0], c[tris[t][2]][1], c[tris[t][2]][2]};
      Vector3 n = unit(cross(p1 - p0, p2 - p0));
      // every third triangle wound backward, its normal still outward
      if (t % 3 == 1) std::swap(p1, p2);
      s += "  facet normal " + fmt17(n.x) + " " + fmt17(n.y) + " " + fmt17(n.z) + "\n    outer loop\n";
      for (Vector3 p : {p0, p1, p2}) s += "      vertex " + fmt17(p.x) + " " + fmt17(p.y) + " " + fmt17(p.z) + "\n";
      s += "    endloop\n  endfacet\n";
      for (Vector3 v : {n, p0, p1, p2}) {
        putBinary<float>(bin, (float)v.x, false);
        putBinary<float>(bin, (float)v.y, false);
        putBinary<float>(bin, (float)v.z, false);
      }
      putBinary<uint16_t>(bin, 0, false);
    }
    s += "endsolid box\n";
    writeText("box_ascii.stl", s);
    writeBytes("box_binary.stl", bin);
    // the ASCII one again with no extension, read with its type given
    writeText("box_stl_no_extension", s);
  }
}

int main(int argc, char** argv) {
  GC = argc > 1 ? argv[1] : "../../c++/geometry-central";
  writeFiles();

  std::vector<std::string> generated = {
      FILES + "tet_gc.obj",     FILES + "grid_uv_gc.obj", FILES + "quirks.obj",    FILES + "quirks_uv.obj",
      FILES + "unused.obj",     FILES + "dups.obj",       FILES + "bad_faces.obj", FILES + "dup_faces.obj",
      FILES + "misoriented.obj", FILES + "grid.off",      FILES + "grid_ascii.ply", FILES + "grid_le.ply",
      FILES + "grid_be.ply",    FILES + "box_ascii.stl",  FILES + "box_binary.stl"};
  std::vector<std::string> assets = {"tests/meshes/bob_small.ply",       "tests/meshes/spot.ply",
                                     "gc:test/assets/cat_head.obj",      "gc:test/assets/dodecahedron_poly.obj",
                                     "gc:test/assets/fan3.obj",          "gc:test/assets/fox.ply",
                                     "gc:test/assets/hourglass_ico.obj", "gc:test/assets/lego.ply",
                                     "gc:test/assets/moebius.obj",       "gc:test/assets/platonic_shelf.obj",
                                     "gc:test/assets/sphere_small.ply",  "gc:test/assets/stl_box_ascii.stl",
                                     "gc:test/assets/stl_box_binary.stl", "gc:test/assets/tet.obj",
                                     "gc:test/assets/triple_vierbein.obj"};

  for (const auto& p : generated) emitSimple(p);
  for (const auto& p : assets) emitSimple(p);
  emitSimple(FILES + "box_stl_no_extension", "stl");
  for (const auto& p : generated) emitManifold(p);
  for (const auto& p : assets) emitManifold(p);
  emitManifold(FILES + "box_stl_no_extension", "stl");

  emitOp(FILES + "dups.obj", "merge_identical_vertices");
  emitOp(FILES + "box_ascii.stl", "merge_identical_vertices");
  emitOp(FILES + "box_binary.stl", "merge_identical_vertices");
  emitOp(FILES + "unused.obj", "strip_unused_vertices");
  emitOp(FILES + "tet_gc.obj", "strip_unused_vertices");
  emitOp(FILES + "bad_faces.obj", "strip_faces_with_duplicate_vertices");
  emitOp(FILES + "bad_faces.obj", "strip_invalid_faces");
  emitOp(FILES + "grid_uv_gc.obj", "strip_invalid_faces");
  emitOp(FILES + "dup_faces.obj", "strip_duplicate_faces");
  emitOp(FILES + "grid_uv_gc.obj", "strip_duplicate_faces");
  emitOp(FILES + "grid.off", "triangulate");
  emitOp("gc:test/assets/dodecahedron_poly.obj", "triangulate");
  emitOp(FILES + "misoriented.obj", "consistently_orient_faces");
  emitOp(FILES + "grid_uv_gc.obj", "consistently_orient_faces");
  emitOp("gc:test/assets/moebius.obj", "consistently_orient_faces");
  emitOp("tests/meshes/spot.ply", "consistently_orient_faces");
  emitUnion(FILES + "grid.off", FILES + "grid_uv_gc.obj");
  emitUnion(FILES + "grid_uv_gc.obj", FILES + "quirks_uv.obj");
  return 0;
}
