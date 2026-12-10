// Reference values for tests/test_utilities.mojo: geometry-central's
// Vector2, Vector3, Quaternion, elementary geometry, and regularizeAngle on
// random inputs, and the random numbers its helpers draw (std::mt19937 and
// libstdc++'s uniform_real, uniform_int, and discrete distributions). Build and run with `pixi run -e ref ref-data`.
//
// Output: one case per line, `name in... -> out...`, every number a double
// written as its IEEE bit pattern (a signed 64-bit integer), so it reads
// back exactly. Booleans are written as the doubles 0 and 1.

#include "geometrycentral/utilities/elementary_geometry.h"
#include "geometrycentral/utilities/quaternion.h"
#include "geometrycentral/utilities/utilities.h"
#include "geometrycentral/utilities/vector2.h"
#include "geometrycentral/utilities/vector3.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace geometrycentral;

// defined in quaternion.cpp but declared in no header
namespace geometrycentral {
Quaternion slerp(const Quaternion& q0, const Quaternion& q1, double t);
}

// defined at file scope in tri_tri_intersect.cpp, declared in no header;
// triTriIntersection wraps it but leaves its outputs uninitialized where it
// does not set them, so the driver calls it with outputs it can recognize
int tri_tri_intersect_with_isectline(double V0[3], double V1[3], double V2[3], double U0[3], double U1[3],
                                     double U2[3], int* coplanar, double isectpt1[3], double isectpt2[3]);

static std::mt19937_64 rng(20261118);
static double uniform(double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); }
static Vector2 rand2(double r = 2.) { return Vector2{uniform(-r, r), uniform(-r, r)}; }
static Vector3 rand3(double r = 2.) { return Vector3{uniform(-r, r), uniform(-r, r), uniform(-r, r)}; }

struct Line {
  std::vector<double> in, out;
  void i(double x) { in.push_back(x); }
  void i(Vector2 v) { i(v.x), i(v.y); }
  void i(Vector3 v) { i(v.x), i(v.y), i(v.z); }
  void o(double x) { out.push_back(x); }
  void o(Vector2 v) { o(v.x), o(v.y); }
  void o(Vector3 v) { o(v.x), o(v.y), o(v.z); }
  void i(Quaternion q) { i(q.re()), i(q.im()); }
  void o(Quaternion q) { o(q.re()), o(q.im()); }
};

static void put(double x) {
  int64_t b;
  std::memcpy(&b, &x, 8);
  std::printf(" %lld", (long long)b);
}

static void emit(const char* name, const Line& l) {
  std::printf("%s", name);
  for (double x : l.in) put(x);
  std::printf(" ->");
  for (double x : l.out) put(x);
  std::printf("\n");
}

const int N = 40;

int main() {
  // === Vector3

  for (int k = 0; k < N; k++) {
    Line l;
    Vector3 u = rand3(), v = rand3();
    l.i(u), l.i(v);
    l.o(norm(u)), l.o(norm2(u)), l.o(normalize(u)), l.o(normalizeCutoff(u, 1.5));
    l.o(cross(u, v)), l.o(dot(u, v)), l.o(sum(u)), l.o(angle(u, v));
    l.o(u / 3.), l.o(3. * u - v);
    Vector3 w = u;
    w /= 3.;
    l.o(w);
    emit("vector3", l);
  }
  for (int k = 0; k < N; k++) {
    Line l;
    Vector3 u = rand3(), v = rand3(), n = rand3();
    double theta = uniform(-7., 7.);
    Vector3 nHat = unit(n);
    l.i(u), l.i(v), l.i(n), l.i(theta), l.i(nHat);
    l.o(angleInPlane(u, v, n)), l.o(u.rotateAround(n, theta)), l.o(u.removeComponent(nHat));
    emit("vector3_frame", l);
  }
  for (int k = 0; k < N; k++) {
    Line l;
    // half nearly along x, to take buildTangentBasis's other branch
    Vector3 u = k % 2 ? rand3() : Vector3{uniform(1., 2.), uniform(-.2, .2), uniform(-.2, .2)};
    l.i(u);
    std::array<Vector3, 2> b = u.buildTangentBasis();
    l.o(b[0]), l.o(b[1]);
    emit("vector3_tangent_basis", l);
  }

  // === Vector2

  for (int k = 0; k < N; k++) {
    Line l;
    Vector2 u = rand2(), v = rand2();
    double theta = uniform(-7., 7.);
    l.i(u), l.i(v), l.i(theta);
    l.o(u * v), l.o(u / v), l.o(u.inv()), l.o(norm(u)), l.o(normalize(u)), l.o(u.normalizeCutoff(1.5));
    l.o(arg(u)), l.o(angle(u, v)), l.o(orientedAngle(u, v)), l.o(dot(u, v)), l.o(cross(u, v));
    l.o(u.rotateCW(theta)), l.o(u.rotateCCW(theta)), l.o(Vector2::fromAngle(theta)), l.o(u / 3.);
    emit("vector2", l);
  }
  for (int k = 0; k < N; k++) {
    Line l;
    Vector2 z = rand2();
    if (k % 4 == 0) z.y = 0.;  // the real axis: positive takes std::pow's real branch
    double p = uniform(-3., 3.);
    Vector2 q = rand2(1.5);
    l.i(z), l.i(p), l.i(q);
    l.o(z.pow(p)), l.o(z.pow(q));
    emit("vector2_pow", l);
  }

  // === utilities.h

  for (int k = 0; k < N; k++) {
    Line l;
    double theta = uniform(-20., 20.);
    l.i(theta);
    l.o(regularizeAngle(theta));
    emit("regularize_angle", l);
  }

  // === Elementary geometry

  for (int k = 0; k < N; k++) {
    Line l;
    Vector2 pA = rand2(), pB = rand2(), pC = rand2();
    double lAB = norm(pB - pA), lBC = norm(pC - pB), lCA = norm(pA - pC);
    if (k % 5 == 0) lCA = lAB + lBC + uniform(0., .3);  // violates the triangle inequality
    l.i(pA), l.i(pB), l.i(lAB), l.i(lBC), l.i(lCA);
    l.o(triangleArea(lAB, lBC, lCA)), l.o(triangleIsValid(lAB, lBC, lCA)), l.o(triangleIsValid(lAB, lBC, lCA, .1));
    l.o(layoutTriangleVertex(pA, pB, lBC, lCA));
    emit("triangle", l);
  }
  for (int k = 0; k < N; k++) {
    Line l;
    // the lines meet at 15 degrees or more, so the parameters are
    // well-conditioned (nearly parallel lines lose digits to cancellation)
    Vector2 p, a, b, c;
    do {
      p = rand2(), a = rand2(), b = rand2(), c = rand2();
    } while (norm(a) < .25 || std::fabs(cross(unit(a), unit(c - b))) < .25 || std::fabs(cross(unit(a), unit(c))) < .25);
    l.i(p), l.i(a), l.i(b), l.i(c);
    SegmentSegmentIntersectionResult2D s = segmentSegmentIntersection(p, a, b, c);
    RaySegmentIntersectionResult2D r = raySegmentIntersection(p, a, b, c);
    RayRayIntersectionResult2D rr = rayRayIntersection(p, a, b, c);
    l.o(pointLineSegmentDistance(p, a, b)), l.o(s.tA), l.o(s.tB), l.o(s.hit), l.o(r.tRay), l.o(r.tLine);
    l.o(rr.tRay1), l.o(rr.tRay2), l.o(inCircleTest(a, b, c, p));
    emit("segments2", l);
  }
  for (int k = 0; k < N; k++) {
    Line l;
    // no sliver bases or flat tetrahedra: tetFourthPoint's height is the
    // square root of a difference that cancels as d nears the plane of abc
    Vector3 p, a, b, c, d;
    do {
      p = rand3(), a = rand3(), b = rand3(), c = rand3(), d = rand3();
    } while (norm(cross(unit(b - a), unit(c - a))) < .25 || std::fabs(dot(d - a, unit(cross(b - a, c - a)))) < .3);
    l.i(p), l.i(a), l.i(b), l.i(c), l.i(norm(d - a)), l.i(norm(d - b)), l.i(norm(d - c));
    l.o(pointLineSegmentNeaestLocation(p, a, b)), l.o(pointLineSegmentDistance(p, a, b));
    l.o(tetFourthPoint(a, b, c, norm(d - a), norm(d - b), norm(d - c)));
    emit("space3", l);
  }

  // === Quaternion

  for (int k = 0; k < N; k++) {
    Line l;
    Quaternion q(uniform(-2., 2.), rand3()), p(uniform(-2., 2.), rand3());
    double c = uniform(.5, 3.);
    l.i(q), l.i(p), l.i(c);
    l.o(q + p), l.o(q - p), l.o(-q), l.o(q * c), l.o(c * q), l.o(q / c);
    l.o(q * p), l.o(p * q), l.o(q.bar()), l.o(conjugate(q)), l.o(q.inv());
    l.o(q.norm()), l.o(q.norm2()), l.o(q.unit());
    Quaternion w = q;
    w += p, l.o(w);
    w += c, l.o(w);
    w -= q, l.o(w);
    w -= c, l.o(w);
    w *= c, l.o(w);
    w /= c, l.o(w);
    w *= q, l.o(w);
    w.normalize(), l.o(w);
    double m[4][4];
    q.toMatrix(m);
    for (int r = 0; r < 4; r++)
      for (int s = 0; s < 4; s++) l.o(m[r][s]);
    for (int r = 0; r < 4; r++) l.o(q[r]);
    emit("quaternion", l);
  }
  for (int k = 0; k < N; k++) {
    Line l;
    // directions at least 30 degrees from equal and from opposite, where
    // acos of the dot product (geometry-central's angle) is well-conditioned
    Quaternion q, p;
    double cosAngle;
    do {
      q = Quaternion(uniform(-2., 2.), rand3()), p = Quaternion(uniform(-2., 2.), rand3());
      cosAngle = (q.unit().bar() * p.unit()).re();
    } while (std::fabs(cosAngle) > .866);
    double t = k % 4 == 0 ? uniform(-.5, 1.5) : uniform(0., 1.);
    l.i(q), l.i(p), l.i(t);
    l.o(slerp(q, p, t));
    emit("quaternion_slerp", l);
  }

  // === Random numbers: std::mt19937 and libstdc++'s distributions, as
  // geometry-central's randomReal, randomIndex, and std::discrete_distribution
  for (unsigned seed : {5489u, 42u, 101u, 4000000000u}) {
    Line l;
    l.i((double)seed);
    std::mt19937 g(seed);
    for (int k = 0; k < 20; k++) l.o((double)g());
    g.discard(1000);
    l.o((double)g());
    emit("mt19937", l);
  }
  for (unsigned seed : {1u, 77u}) {
    for (double lo : {0., -3.5}) {
      Line l;
      double hi = lo + 2. * PI;
      l.i((double)seed), l.i(lo), l.i(hi);
      std::mt19937 g(seed);
      for (int k = 0; k < 20; k++) l.o(std::uniform_real_distribution<double>(lo, hi)(g));
      emit("uniform_real", l);
    }
  }
  for (double size : {1., 2., 7., 1000., 2147483653., 3000000000., 4294967295.}) {
    Line l;
    l.i(size);
    std::mt19937 g(12345);
    for (int k = 0; k < 20; k++) l.o((double)std::uniform_int_distribution<size_t>(0, (size_t)size - 1)(g));
    emit("random_index", l);
  }
  {
    std::vector<std::vector<double>> ws{{1., 2., 3.}, {0.1, 0., 5., 2.5, 1e-3}, {7.}};
    for (auto& w : ws) {
      Line l;
      for (double x : w) l.i(x);
      std::mt19937 g(9);
      std::discrete_distribution<size_t> d(w.begin(), w.end());
      for (int k = 0; k < 20; k++) l.o((double)d(g));
      emit("discrete", l);
    }
  }
  // === Triangle-triangle intersection
  // Outputs: intersect (0 or 1), coplanar (-1 where geometry-central leaves
  // it unset: one triangle on one side of the other's plane), then the two
  // ends of the segment of intersection (NaN where unset: no intersection,
  // or coplanar triangles).
  //   tri_tri        random pairs, well-conditioned (no slivers, planes 15
  //                  degrees or more apart, no vertex within 0.05 of the
  //                  other's plane)
  //   tri_tri_exact  coordinates in multiples of 1/8, so every plane
  //                  distance is exact: coplanar pairs, shared vertices and
  //                  edges, vertices on the other's plane
  //   tri_tri_scale  SCALE -> N M: of the tri_tri pairs scaled by SCALE, N
  //                  whose intersect or coplanar differ from scale 1, of M
  {
    std::vector<std::array<Vector3, 6>> pairs;
    auto wellConditioned = [](const std::array<Vector3, 6>& t) {
      Vector3 n[2];
      for (int s = 0; s < 2; s++) {
        Vector3 a = t[3 * s], b = t[3 * s + 1], c = t[3 * s + 2];
        n[s] = cross(b - a, c - a);
        if (norm(n[s]) < .25 * norm(b - a) * norm(c - a)) return false;
        n[s] = unit(n[s]);
      }
      if (norm(cross(n[0], n[1])) < .25) return false;
      for (int s = 0; s < 2; s++)
        for (int k = 0; k < 3; k++)
          if (std::fabs(dot(n[s], t[3 * (1 - s) + k] - t[3 * s])) < .05) return false;
      return true;
    };
    while (pairs.size() < 300) {
      std::array<Vector3, 6> t;
      for (int k = 0; k < 3; k++) t[k] = rand3(1.);
      Vector3 center = pairs.size() % 2 ? Vector3{0., 0., 0.} : (t[0] + t[1] + t[2]) / 3.;
      for (int k = 3; k < 6; k++) t[k] = center + rand3(pairs.size() % 2 ? 1. : .7);
      if (wellConditioned(t)) pairs.push_back(t);
    }
    auto run = [](const std::array<Vector3, 6>& t, Line& l) {
      double v[6][3];
      for (int k = 0; k < 6; k++)
        for (int j = 0; j < 3; j++) v[k][j] = t[k][j];
      int coplanar = -1;
      double nan = std::numeric_limits<double>::quiet_NaN();
      double x1[3] = {nan, nan, nan}, x2[3] = {nan, nan, nan};
      int hit = tri_tri_intersect_with_isectline(v[0], v[1], v[2], v[3], v[4], v[5], &coplanar, x1, x2);
      TriTriIntersectionResult3D r = triTriIntersection(t[0], t[1], t[2], t[3], t[4], t[5]);
      if (r.intersect != (hit != 0)) std::abort();
      l.o((double)hit), l.o((double)coplanar);
      for (int j = 0; j < 3; j++) l.o(x1[j]);
      for (int j = 0; j < 3; j++) l.o(x2[j]);
      return std::make_pair(hit, coplanar);
    };
    std::vector<std::pair<int, int>> unit;
    for (auto& t : pairs) {
      Line l;
      for (auto& x : t) l.i(x);
      unit.push_back(run(t, l));
      emit("tri_tri", l);
    }
    for (double scale : {std::ldexp(1., -14), std::ldexp(1., 14)}) {
      int differ = 0;
      for (size_t k = 0; k < pairs.size(); k++) {
        std::array<Vector3, 6> t = pairs[k];
        for (auto& x : t) x *= scale;
        Line ignored;
        auto got = run(t, ignored);
        // coplanar is unset where both early-return: compare it only when set
        differ += got.first != unit[k].first || (got.second != -1 && unit[k].second != -1 && got.second != unit[k].second) ||
                  ((got.second == -1) != (unit[k].second == -1));
      }
      Line l;
      l.i(scale), l.o((double)differ), l.o((double)pairs.size());
      emit("tri_tri_scale", l);
    }

    auto dy = [](double r) { return (double)std::uniform_int_distribution<int>((int)(-8 * r), (int)(8 * r))(rng) / 8.; };
    auto dy3 = [&](double r) { return Vector3{dy(r), dy(r), dy(r)}; };
    auto area = [](Vector3 a, Vector3 b, Vector3 c) { return norm2(cross(b - a, c - a)); };
    for (int kind = 0; kind < 6; kind++) {
      for (int k = 0; k < 40; k++) {
        std::array<Vector3, 6> t;
        do {
          for (int j = 0; j < 6; j++) t[j] = dy3(2.);
          if (kind == 0) // coplanar, z = 1/4
            for (auto& x : t) x.z = .25;
          if (kind == 1) // coplanar, x + y + z = 1/2
            for (auto& x : t) x.z = .5 - x.x - x.y;
          if (kind == 2) t[3] = t[0];                // a shared vertex
          if (kind == 3) t[3] = t[1], t[4] = t[0];   // a shared edge
          if (kind >= 4) { // p in z = 0; one or two vertices of q on it
            for (int j = 0; j < 3; j++) t[j].z = 0.;
            for (int j = 3; j < 6; j++)
              if (t[j].z == 0.) t[j].z = .5;
            t[3].z = 0.;
            if (kind == 5) t[4].z = 0.;
          }
        } while (area(t[0], t[1], t[2]) == 0. || area(t[3], t[4], t[5]) == 0.);
        Line l;
        for (auto& x : t) l.i(x);
        run(t, l);
        emit("tri_tri_exact", l);
      }
    }
  }
  return 0;
}
