// Reference results for tests/test_rich_surface_mesh_data.mojo:
// geometry-central's RichSurfaceMeshData writing meshes with data on every
// kind of element to PLY files, and reading them back. Build and run with
// `pixi run -e ref ref-data rich_surface_mesh_data` from the repository
// root; the first argument is the geometry-central checkout.
//
// The files go to tests/data/rich_surface_mesh_data/files/ (committed with
// this driver): NAME.ply (binary little-endian, geometry-central's default),
// NAME_ascii.ply, and NAME_be.ply. The port must read them, write the same
// mesh and data to the same bytes (but for happly's comment line), and get
// the same values back. The output, one record per line:
//
//   case NAME general|manifold          a mesh, then its faces:
//   face D V0 V1 ...                    (the input face list)
//   collapse E ok|null                  mutations replayed in order
//   split E V                           (splitEdgeTriangular; new vertex)
//   insert F V                          (insertVertex; new vertex)
//   compressed 0|1                      after the mutations
//   file PATH FORMAT                    a file written (FORMAT ascii,
//                                       binary, binary_big_endian)
//   read ok|threw                       geometry-central reading it back
//   valid 1|0                           validateConnectivity of what it read
//   get ELEMENT NAME TYPE ok N V...     a getter: the values in element
//   get ELEMENT NAME TYPE threw         order (integers as integers, floats
//                                       as the bits of the double)
//   colors ok N R G B ...               getVertexColors (bits), or threw
//   end
//
// Every value is a dyadic rational or an integer, so the port computes the
// same ones; the edge lengths and positions come from the files.

#include "geometrycentral/surface/edge_length_geometry.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/rich_surface_mesh_data.h"
#include "geometrycentral/surface/surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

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

static const std::string FILES = "tests/data/rich_surface_mesh_data/files/";

static unsigned long long bits(double x) {
  unsigned long long w;
  std::memcpy(&w, &x, 8);
  return w;
}

static void putFaces(const Polygons& polys) {
  for (const auto& p : polys) {
    std::printf("face %zu", p.size());
    for (size_t v : p) std::printf(" %zu", v);
    std::printf("\n");
  }
}

// a triangulated grid of (n+1) x (m+1) vertices, a disk
static Polygons grid(size_t n, size_t m) {
  Polygons out;
  auto id = [&](size_t i, size_t j) { return i * (m + 1) + j; };
  for (size_t i = 0; i < n; i++)
    for (size_t j = 0; j < m; j++) {
      out.push_back({id(i, j), id(i + 1, j), id(i + 1, j + 1)});
      out.push_back({id(i, j), id(i + 1, j + 1), id(i, j + 1)});
    }
  return out;
}

// a triangulated torus of n x m quads
static Polygons torus(size_t n, size_t m) {
  Polygons out;
  auto id = [&](size_t i, size_t j) { return (i % n) * m + (j % m); };
  for (size_t i = 0; i < n; i++)
    for (size_t j = 0; j < m; j++) {
      out.push_back({id(i, j), id(i + 1, j), id(i + 1, j + 1)});
      out.push_back({id(i, j), id(i + 1, j + 1), id(i, j + 1)});
    }
  return out;
}

// === The data written: a function of each element's index

template <typename E>
static size_t idx(E e) {
  return e.getIndex();
}

// Adds properties of every type on every kind of element.
static void addProperties(SurfaceMesh& mesh, RichSurfaceMeshData& data, bool manifold) {
  VertexData<float> vFloat(mesh);
  VertexData<int8_t> vChar(mesh);
  for (Vertex v : mesh.vertices()) {
    vFloat[v] = (float)idx(v) / 8.0f;
    vChar[v] = (int8_t)((long long)(idx(v) % 200) - 100);
  }
  data.addVertexProperty("v_float", vFloat);
  data.addVertexProperty("v_char", vChar);
  HalfedgeData<int32_t> heInt(mesh);
  for (Halfedge he : mesh.halfedges()) heInt[he] = (int32_t)idx(he) * 3 - 50;
  data.addHalfedgeProperty("he_int", heInt);
  CornerData<double> cDouble(mesh);
  for (Corner c : mesh.corners()) cDouble[c] = (double)idx(c) * 0.5 + 0.25;
  data.addCornerProperty("c_double", cDouble);
  EdgeData<uint8_t> eUchar(mesh);
  for (Edge e : mesh.edges()) eUchar[e] = (uint8_t)(idx(e) % 256);
  data.addEdgeProperty("e_uchar", eUchar);
  FaceData<int16_t> fShort(mesh);
  FaceData<uint16_t> fUshort(mesh);
  for (Face f : mesh.faces()) {
    fShort[f] = -(int16_t)idx(f);
    fUshort[f] = (uint16_t)(idx(f) * 2);
  }
  data.addFaceProperty("f_short", fShort);
  data.addFaceProperty("f_ushort", fUshort);
  if (manifold) {
    BoundaryLoopData<uint32_t> blUint(mesh);
    for (BoundaryLoop b : mesh.boundaryLoops()) blUint[b] = 4000000000u - (uint32_t)idx(b);
    data.addBoundaryLoopProperty("bl_uint", blUint);
  }
}

// uchar colors, or float ones
static void addColors(SurfaceMesh& mesh, RichSurfaceMeshData& data, bool asFloat) {
  if (asFloat) {
    VertexData<float> r(mesh), g(mesh), b(mesh);
    for (Vertex v : mesh.vertices()) {
      r[v] = (float)(idx(v) % 5) / 4.0f;
      g[v] = 0.5f;
      b[v] = (float)(idx(v) % 3) / 2.0f;
    }
    data.addVertexProperty("red", r);
    data.addVertexProperty("green", g);
    data.addVertexProperty("blue", b);
  } else {
    VertexData<uint8_t> r(mesh), g(mesh), b(mesh);
    for (Vertex v : mesh.vertices()) {
      r[v] = (uint8_t)(idx(v) * 7 % 256);
      g[v] = 255;
      b[v] = (uint8_t)(idx(v) % 256);
    }
    data.addVertexProperty("red", r);
    data.addVertexProperty("green", g);
    data.addVertexProperty("blue", b);
  }
}

// === Reading back

template <typename E, typename T>
static void putGet(RichSurfaceMeshData& data, SurfaceMesh& mesh, const char* element, const char* name,
                   const char* type, bool isFloat) {
  try {
    MeshData<E, T> values = data.getElementProperty<E, T>(name);
    std::vector<T> live;
    for (E e : iterateElements<E>(&mesh)) live.push_back(values[e]);
    std::printf("get %s %s %s ok %zu", element, name, type, live.size());
    for (T x : live) {
      if (isFloat)
        std::printf(" %llu", bits((double)x));
      else
        std::printf(" %lld", (long long)x);
    }
    std::printf("\n");
  } catch (const std::exception&) {
    std::printf("get %s %s %s threw\n", element, name, type);
  }
}

static void putGets(RichSurfaceMeshData& data, SurfaceMesh& mesh, bool manifold, bool geometry) {
  if (geometry) {
    putGet<Vertex, double>(data, mesh, "vertex", "x", "double", true);
    putGet<Vertex, double>(data, mesh, "vertex", "z", "double", true);
    putGet<Vertex, float>(data, mesh, "vertex", "x", "float", true);
    putGet<Edge, double>(data, mesh, "edge", "intrinsic_edge_lengths", "double", true);
  }
  putGet<Vertex, float>(data, mesh, "vertex", "v_float", "float", true);
  putGet<Vertex, double>(data, mesh, "vertex", "v_float", "double", true);
  putGet<Vertex, int32_t>(data, mesh, "vertex", "v_float", "int", false);
  putGet<Vertex, int8_t>(data, mesh, "vertex", "v_char", "char", false);
  putGet<Vertex, int32_t>(data, mesh, "vertex", "v_char", "int", false);
  putGet<Vertex, uint8_t>(data, mesh, "vertex", "v_char", "uchar", false);
  putGet<Halfedge, int32_t>(data, mesh, "halfedge", "he_int", "int", false);
  putGet<Halfedge, int16_t>(data, mesh, "halfedge", "he_int", "short", false);
  putGet<Halfedge, double>(data, mesh, "halfedge", "he_int", "double", true);
  putGet<Corner, double>(data, mesh, "corner", "c_double", "double", true);
  putGet<Edge, uint8_t>(data, mesh, "edge", "e_uchar", "uchar", false);
  putGet<Edge, uint32_t>(data, mesh, "edge", "e_uchar", "uint", false);
  putGet<Edge, int32_t>(data, mesh, "edge", "e_uchar", "int", false);
  putGet<Face, int16_t>(data, mesh, "face", "f_short", "short", false);
  putGet<Face, int32_t>(data, mesh, "face", "f_short", "int", false);
  putGet<Face, uint16_t>(data, mesh, "face", "f_ushort", "ushort", false);
  putGet<Face, int16_t>(data, mesh, "face", "f_ushort", "short", false);
  putGet<Face, double>(data, mesh, "face", "missing", "double", true);
  if (manifold) putGet<BoundaryLoop, uint32_t>(data, mesh, "boundaryloop", "bl_uint", "uint", false);
}

static void putColors(RichSurfaceMeshData& data, SurfaceMesh& mesh) {
  try {
    VertexData<Vector3> c = data.getVertexColors();
    std::printf("colors ok %zu", mesh.nVertices());
    for (Vertex v : mesh.vertices())
      for (int k = 0; k < 3; k++) std::printf(" %llu", bits(c[v][k]));
    std::printf("\n");
  } catch (const std::exception&) {
    std::printf("colors threw\n");
  }
}

static const char* formatName(happly::DataFormat f) {
  if (f == happly::DataFormat::ASCII) return "ascii";
  if (f == happly::DataFormat::Binary) return "binary";
  return "binary_big_endian";
}

static const char* formatSuffix(happly::DataFormat f) {
  if (f == happly::DataFormat::ASCII) return "_ascii";
  if (f == happly::DataFormat::Binary) return "";
  return "_be";
}

// === Cases

struct Case {
  std::string name;
  Polygons polygons;
  // mutations on the manifold mesh, printing what they did
  std::function<void(ManifoldSurfaceMesh&)> mutate;
  bool geometry; // positions and edge lengths
  int colors;    // 0 none, 1 uchar, 2 float
};

static void runManifold(const Case& c) {
  std::printf("case %s manifold\n", c.name.c_str());
  putFaces(c.polygons);
  ManifoldSurfaceMesh mesh(c.polygons);
  if (c.mutate) c.mutate(mesh);
  std::printf("compressed %d\n", mesh.isCompressed() ? 1 : 0);

  for (happly::DataFormat format :
       {happly::DataFormat::Binary, happly::DataFormat::ASCII, happly::DataFormat::BinaryBigEndian}) {
    RichSurfaceMeshData data(mesh);
    data.addMeshConnectivity();
    if (c.geometry) {
      VertexData<Vector3> positions(mesh);
      for (Vertex v : mesh.vertices()) {
        double i = (double)idx(v);
        positions[v] = Vector3{i * 0.25, (double)(idx(v) % 7) * 0.5, (double)(idx(v) % 3) * 0.125};
      }
      VertexPositionGeometry geom(mesh, positions);
      data.addGeometry(geom);
      data.addIntrinsicGeometry(geom);
    }
    addProperties(mesh, data, true);
    if (c.colors) addColors(mesh, data, c.colors == 2);
    data.outputFormat = format;
    std::string path = FILES + c.name + formatSuffix(format) + ".ply";
    data.write(path);
    std::printf("file %s %s\n", path.c_str(), formatName(format));

    std::unique_ptr<ManifoldSurfaceMesh> back;
    std::unique_ptr<RichSurfaceMeshData> backData;
    try {
      std::tie(back, backData) = RichSurfaceMeshData::readManifoldMeshAndData(path);
      std::printf("read ok\n");
    } catch (const std::exception&) {
      std::printf("read threw\n");
      continue;
    }
    bool valid = true;
    try {
      back->validateConnectivity();
    } catch (const std::exception&) {
      valid = false;
    }
    std::printf("valid %d\n", valid ? 1 : 0);
    if (!valid) continue;
    putGets(*backData, *back, true, c.geometry);
    if (c.colors) putColors(*backData, *back);
  }
  std::printf("end\n");
}

static void runGeneral(const std::string& name, const Polygons& polygons) {
  std::printf("case %s general\n", name.c_str());
  putFaces(polygons);
  SurfaceMesh mesh(polygons);
  std::printf("compressed %d\n", mesh.isCompressed() ? 1 : 0);
  for (happly::DataFormat format : {happly::DataFormat::Binary, happly::DataFormat::ASCII}) {
    RichSurfaceMeshData data(mesh);
    data.addMeshConnectivity();
    addProperties(mesh, data, false);
    data.outputFormat = format;
    std::string path = FILES + name + formatSuffix(format) + ".ply";
    data.write(path);
    std::printf("file %s %s\n", path.c_str(), formatName(format));
    std::unique_ptr<SurfaceMesh> back;
    std::unique_ptr<RichSurfaceMeshData> backData;
    try {
      std::tie(back, backData) = RichSurfaceMeshData::readMeshAndData(path);
      std::printf("read ok\n");
    } catch (const std::exception&) {
      std::printf("read threw\n");
      continue;
    }
    bool valid = true;
    try {
      back->validateConnectivity();
    } catch (const std::exception&) {
      valid = false;
    }
    std::printf("valid %d\n", valid ? 1 : 0);
    if (!valid) continue;
    putGets(*backData, *back, false, false);
  }
  std::printf("end\n");
}

int main(int argc, char** argv) {
  (void)argc;
  (void)argv;

  runManifold({"grid", grid(4, 5), nullptr, true, 1});

  // collapses leave deleted elements; the face capacity does not change
  runManifold({"collapsed", grid(6, 6),
               [](ManifoldSurfaceMesh& mesh) {
                 for (size_t e : {40, 17, 60, 33}) {
                   Vertex v = mesh.collapseEdgeTriangular(mesh.edge(e));
                   std::printf("collapse %zu %s\n", e, v == Vertex() ? "null" : "ok");
                 }
               },
               true, 2});

  // splits grow the arrays (no boundary, so no boundary loop moves)
  runManifold({"torus", torus(5, 4),
               [](ManifoldSurfaceMesh& mesh) {
                 for (size_t e : {3, 11, 20, 47, 52}) {
                   Halfedge he = mesh.splitEdgeTriangular(mesh.edge(e));
                   std::printf("split %zu %zu\n", e, idx(he.vertex()));
                 }
               },
               true, 0});

  // insertions grow the face arrays of a disk: its boundary loop's face
  // index moves, and geometry-central stores the boundary halfedges' faces
  // relative to arrays it does not store whole
  runManifold({"grown", grid(2, 2),
               [](ManifoldSurfaceMesh& mesh) {
                 for (size_t f : {0, 3, 5}) {
                   Vertex v = mesh.insertVertex(mesh.face(f));
                   std::printf("insert %zu %zu\n", f, idx(v));
                 }
               },
               false, 0});

  // a general mesh: three faces on one edge, and a fourth beside them
  runGeneral("book", {{0, 1, 2}, {1, 0, 3}, {0, 1, 4}, {2, 1, 5}});
  return 0;
}
