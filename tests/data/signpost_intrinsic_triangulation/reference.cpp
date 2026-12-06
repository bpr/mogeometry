// Reference values for tests/test_signpost_intrinsic_triangulation.mojo:
// geometry-central's signpost intrinsic triangulation on a few meshes. Build
// and run with `pixi run -e ref ref-data signpost_intrinsic_triangulation`
// (from the repository root, which has tests/meshes/).
//
// The input geometry is an EdgeLengthGeometry of each mesh's edge lengths
// (written below as bit patterns), as in the port, which copies its input
// into one.
//
// geometry-central's signpost triangulation is wrong in places (see
// mogeometry/surface/signpost_intrinsic_triangulation.mojo's doc string),
// so this driver records a copy of its code (FixedSignpost below: its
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
//      distance) with the keys truncated to 40 bits, then by index, so equal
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

#include "geometrycentral/surface/barycentric_coordinate_helpers.h"
#include "geometrycentral/surface/edge_length_geometry.h"
#include "geometrycentral/surface/intrinsic_triangulation.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/mesh_graph_algorithms.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/signpost_intrinsic_triangulation.h"
#include "geometrycentral/surface/surface_mesh_factories.h"
#include "geometrycentral/surface/trace_geodesic.h"
#include "geometrycentral/surface/vertex_position_geometry.h"
#include "geometrycentral/utilities/elementary_geometry.h"

#include <Eigen/Dense>

#include <algorithm>
#include <iostream>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <map>
#include <memory>
#include <queue>
#include <string>
#include <vector>

namespace geometrycentral {
namespace surface {

// ======== geometry-central's src/surface/trace_geodesic.cpp, with FIX 5
// (linked instead of the original: every trace below goes through it)

using std::cout;
using std::endl;




using std::cout;
using std::endl;


// The default trace options
const TraceOptions defaultTraceOptions;

// Helper functions which support tracing
namespace {


// === Geometric subroutines for tracing

// a few parameters
const double TRACE_EPS_TIGHT = 1e-12;
const double TRACE_EPS_LOOSE = 1e-9;
const bool TRACE_PRINT = false;

inline std::array<Vector2, 3> vertexCoordinatesInTriangle(IntrinsicGeometryInterface& geom, Face face) {
  return {Vector2{0., 0.}, geom.halfedgeVectorsInFace[face.halfedge()],
          -geom.halfedgeVectorsInFace[face.halfedge().next().next()]};
}

inline Vector3 faceCoordsToBaryCoords(const std::array<Vector2, 3>& vertCoords, Vector2 faceCoord) {

  // Warning: bakes in assumption that vertCoords[0] == (0,0)

  // Invert the system to solve for coordinates
  double b2 = faceCoord.y / vertCoords[2].y;
  b2 = clamp(b2, 0.0, 1.0); // comment these to get useful errors rather than clamping
  double b1 = (faceCoord.x - b2 * vertCoords[2].x) / vertCoords[1].x;
  b1 = clamp(b1, 0.0, 1.0 - b2);
  double b0 = 1.0 - b1 - b2;
  b0 = clamp(b0, 0.0, 1.0);
  Vector3 result{b0, b1, b2};

  return result;
}

inline Vector2 baryCoordsToFaceCoords(const std::array<Vector2, 3>& vertCoords, Vector3 baryCoord) {
  return vertCoords[0] * baryCoord.x + vertCoords[1] * baryCoord.y + vertCoords[2] * baryCoord.z;
}

inline Vector3 cartesianVectorToBarycentric(const std::array<Vector2, 3>& vertCoords, Vector2 faceVec) {


  // Build matrix for linear transform problem
  // (last constraint comes from chosing the displacement vector with sum = 0)
  Eigen::Matrix3d A;
  Eigen::Vector3d rhs;
  const std::array<Vector2, 3>& c = vertCoords; // short name
  A << c[0].x, c[1].x, c[2].x, c[0].y, c[1].y, c[2].y, 1., 1., 1.;
  rhs << faceVec.x, faceVec.y, 0.;

  // Solve
  Eigen::Vector3d result = A.colPivHouseholderQr().solve(rhs);
  Vector3 resultBary{result(0), result(1), result(2)};

  resultBary = normalizeBarycentricDisplacement(resultBary);

  if (TRACE_PRINT) {
    cout << "       cartesianVectorToBarycentric() " << endl;
    cout << "         input = " << faceVec << endl;
    cout << "         positions = " << vertCoords[0] << " " << vertCoords[1] << " " << vertCoords[2] << endl;
    cout << "         transform result = " << resultBary << endl;
    cout << "         transform back = " << barycentricDisplacementToCartesian(vertCoords, resultBary) << endl;
    cout << " A = " << endl << A << endl;
    cout << " rhs = " << endl << rhs << endl;
    cout << " Ax = " << endl << A * result << endl;
  }

  return resultBary;
}

// Converts tCross from halfedge to edge coordinates, handling sign conventions
inline double convertTToEdge(Halfedge he, double tCross) {
  if (he == he.edge().halfedge()) return tCross;
  return 1.0 - tCross;
}
// Converts vectors in halfedge basis from halfedge to edge coordinates, handling sign conventions
inline Vector2 convertVecToEdge(Halfedge he, Vector2 halfedgeVec) {
  if (he == he.edge().halfedge()) return halfedgeVec;
  return -halfedgeVec;
}


// === Tracing subroutines


// Return type from tracing subroutines
// When trace ends, will set newFace = Face() and newVector = Vector3::zero(). only then is incomingDirToPoint populated
struct TraceSubResult {
  // Did the trace end?
  bool terminated;

  // One of the two sets of values will be defined:

  // If the trace continues (terminated == false)
  Halfedge crossHe;                 // halfedge we crossed over from (crossHe.twin().face() is new face)
  double tCross;                    // t along crossHe
  Vector2 traceVectorInHalfedgeDir; // vector to keep tracing, measured against crossHe
  double traceVectorInHalfedgeLen;  // vector to keep tracing, measured against crossHe

  // If the trace ends (terminated == true)
  SurfacePoint endPoint;      // ending location
  Vector2 incomingDirToPoint; // final incoming direction
};


// General form for tracing barycentrically within a face
// Assumes that approriate projects have already been performed such that startPoint and vectors are valid (inside
// triangle and pointing in the right direction)
//
// This function is tightly coupled with the routines which call it. They prepare the values startPoint, vecBary, and
// vecCartesian, ensuring that those values satisify basic properties (essentially that the trace points in a vallid
// direction).
//
// Note that this expects to be given the trace vector in both barycentric _and_ cartesian coordinates. These are two
// different representations of the same data! This is useful the barycentric representation is good for relilably
// performing tracing, while the cartesian representation is good for transforming the trace vector between triangles.
inline TraceSubResult traceInFaceBarycentric(IntrinsicGeometryInterface& geom, Face face, Vector3 startPoint,
                                             Vector3 vecBary, Vector2 vecCartesianDir, double vecCartesianLen,
                                             std::array<bool, 3> edgeIsHittable, const TraceOptions& traceOptions) {

  // Gather values
  std::array<Vector2, 3> vertexCoords = vertexCoordinatesInTriangle(geom, face);
  Vector3 triangleLengths{geom.edgeLengths[face.halfedge().edge()], geom.edgeLengths[face.halfedge().next().edge()],
                          geom.edgeLengths[face.halfedge().next().next().edge()]};

  if (sum(startPoint) < 0.5) {
    if (TRACE_PRINT) {
      cout << "  bad bary point: " << startPoint << endl;
    }
    if (traceOptions.errorOnProblem) {
      throw std::runtime_error("bad bary point");
    }
  }

  if (TRACE_PRINT) {
    cout << "  general trace in face: " << endl;
    cout << "  face: " << face << " startPoint " << startPoint << " vecBary = " << vecBary << " vecCartesian "
         << vecCartesianDir << " " << vecCartesianLen << endl;
  }

  if (TRACE_PRINT) {
    cout << "  vec bary  = " << vecBary << endl;
    cout << "  reconvert = " << cartesianVectorToBarycentric(vertexCoords, vecCartesianDir) * vecCartesianLen << endl;
  }

  // Test if the vector ends in the triangle
  Vector3 endPoint = startPoint + vecBary;
  if (TRACE_PRINT) {
    cout << "    endpoint: " << endPoint << endl;
  }

  /*
  if (isInsideTriangle(endPoint)) {
    // Fancy test if ending on edges
    // (to detect when we're within eps of edge)
    bool foundEpsEdge = false;
    if (traceOptions.allowEndOnEdge) {
      double A = 0.5 * cross(vertexCoords[1] - vertexCoords[0], vertexCoords[2] - vertexCoords[0]);
      Halfedge endHe = face.halfedge();
      for (int i = 0; i < 3; i++) {
        double dist = 2. * endPoint[i] * A / triangleLengths[i]; // perp distance to edge
        if (endPoint[i] > 0 && dist < traceOptions.allowEndOnEdgeEps) {
          // force the process below to hit this edge, let other logic proceed
          edgeIsHittable[i] = true;
          edgeIsHittable[(i + 1) % 3] = false;
          edgeIsHittable[(i + 2) % 3] = false;
          foundEpsEdge = true;
          break;
        }
      }
    }
    // Simple test if not ending on edges
    if (!foundEpsEdge) {
      // The trace ended! Call it a day.
      TraceSubResult result;
      result.terminated = true;
      result.endPoint = SurfacePoint(face, endPoint);
      result.incomingDirToPoint = vecCartesian;
      return result;
    }
  }
  */

  if (isInsideTriangle(endPoint)) {
    // The trace ended! Call it a day.
    TraceSubResult result;
    result.terminated = true;
    result.endPoint = SurfacePoint(face, endPoint);
    result.incomingDirToPoint = vecCartesianDir;
    result.traceVectorInHalfedgeLen = 0;
    return result;
  }


  // The vector did not end in this triangle. Pick an appropriate point along some edge
  double tRay = std::numeric_limits<double>::infinity();
  Halfedge crossHe = Halfedge();
  int iOppVertEnd = -777;
  Halfedge currHe = face.halfedge();
  for (int i = 0; i < 3; i++) {
    currHe = currHe.next(); // always opposite the i'th vertex

    // Check the crossing
    double tRayThisRaw = -startPoint[i] / vecBary[i];
    double tRayThis = clamp(tRayThisRaw, 0., 1. - TRACE_EPS_LOOSE);

    if (TRACE_PRINT) {
      cout << "    considering intersection:" << endl;
      cout << std::boolalpha;
      cout << "      hittable[(i+1)%3]: " << edgeIsHittable[(i + 1) % 3] << endl;
      cout << "      vecBary[i]: " << vecBary[i] << endl;
      cout << "      startPoint[i]: " << startPoint[i] << endl;
      cout << "      tRayThisRaw: " << tRayThisRaw << endl;
      cout << "      tRayThis: " << tRayThis << endl;
    }


    if (!edgeIsHittable[(i + 1) % 3] || vecBary[i] >= 0) {
      // note should ALWAYS satisfy precondition that vecBary[i] is negative for at least one hittable edge.
      // if not, fix projection of inputs in caller
      continue;
    }

    if (tRayThisRaw < tRay) {
      // This is the new closest intersection
      tRay = tRayThisRaw;
      crossHe = currHe;
      iOppVertEnd = i;
    }
  }

  if (TRACE_PRINT) {
    cout << "    selected intersection:" << endl;
    cout << "      crossHe: " << crossHe << endl;
    cout << "      tRay: " << tRay << endl;
    cout << "      iOppVertEnd: " << iOppVertEnd << endl;
  }

  // FIX 5: the end is within rounding of the edge: end on it, in this face
  // (geometry-central clamps tRay below and steps 1e-9 of the length into
  // the next face)
  if (crossHe != Halfedge() && tRay >= 1. - TRACE_EPS_LOOSE) {
    TraceSubResult result;
    result.terminated = true;
    result.endPoint = SurfacePoint(face, projectInsideTriangle(endPoint));
    result.incomingDirToPoint = vecCartesianDir;
    result.traceVectorInHalfedgeLen = 0;
    return result;
  }

  // Clamp to a sane range
  tRay = clamp(tRay, 0., 1. - TRACE_EPS_LOOSE);


  if (crossHe == Halfedge()) {
    if (traceOptions.errorOnProblem) {
      throw std::logic_error("no halfedge intersection was selected, precondition problem?");
    }
    if (TRACE_PRINT) {
      cout << "    PROBLEM PROBLEM NO INTERSECTION:" << endl;
    }

    // End immediately
    TraceSubResult result;
    result.terminated = true;
    result.endPoint = SurfacePoint(face, startPoint);
    result.incomingDirToPoint = vecCartesianDir;
    result.traceVectorInHalfedgeLen = 0;
    return result;
  }

  // Compute some useful info about the endpoint
  Vector3 endPointOnEdge = startPoint + tRay * vecBary;
  double tCross = endPointOnEdge[(iOppVertEnd + 2) % 3] /
                  (endPointOnEdge[(iOppVertEnd + 1) % 3] + endPointOnEdge[(iOppVertEnd + 2) % 3]);
  if (TRACE_PRINT) {
    cout << "    end point on edge: " << endPointOnEdge << endl;
    cout << "    tCross raw: " << tCross << endl;
  }
  tCross = clamp(tCross, 0., 1.);

  // Rotate the vector in to the frame of crossHe and shorten it
  double lenRemaining = (1.0 - tRay) * vecCartesianLen;
  Vector2 crossingEdgeVec = (vertexCoords[(iOppVertEnd + 2) % 3] - vertexCoords[(iOppVertEnd + 1) % 3]);
  Vector2 remainingDirInHalfedge = vecCartesianDir / crossingEdgeVec.normalize();
  if (!isfinite(remainingDirInHalfedge)) {
    if (TRACE_PRINT) {
      cout << "    NON FINITE REMAINING TRACE" << endl;
      cout << "    lenRemaining = " << lenRemaining << endl;
      cout << "    crossingEdgeVec = " << crossingEdgeVec << endl;
      cout << "    remainingDirInHalfedge = " << remainingDirInHalfedge << endl;
    }

    if (traceOptions.errorOnProblem) {
      throw std::runtime_error("bad value transforming to new edge. is there a zero-length edge?");
    }
  }


  // Stop tracing if we hit a boundary
  if (!crossHe.twin().isInterior() || (traceOptions.barrierEdges && (*traceOptions.barrierEdges)[crossHe.edge()])) {
    // Build the result
    TraceSubResult result;
    result.terminated = true;
    result.endPoint = SurfacePoint(crossHe.edge(), convertTToEdge(crossHe, tCross));
    result.incomingDirToPoint = remainingDirInHalfedge;
    result.traceVectorInHalfedgeLen = lenRemaining;

    return result;
  }

  // Build the result
  TraceSubResult result;
  result.terminated = false;
  result.crossHe = crossHe;
  result.tCross = tCross;
  result.traceVectorInHalfedgeDir = remainingDirInHalfedge;
  result.traceVectorInHalfedgeLen = lenRemaining;
  return result;
}

// Trace within a face towards a given edge. The trace is assumed to start at the vertex opposite towardsHe.
//   - towardsHe: the halfedge we are tracing towards (opposite the source vertex)
//   - vecCartesian: vector to trace, in the cartesian basis of the face
inline TraceSubResult traceInFaceTowardsEdge(IntrinsicGeometryInterface& geom, Halfedge towardsHe,
                                             Vector2 vecCartesianDir, double vecCartesianLen,
                                             const TraceOptions& traceOptions) {

  // Gather some values
  Face face = towardsHe.face();
  Halfedge rootHe = towardsHe.next().next();
  std::array<Vector2, 3> vertexCoords = vertexCoordinatesInTriangle(geom, face);

  if (TRACE_PRINT) {
    cout << "  face trace towards edge " << towardsHe << " vec = " << vecCartesianDir << endl;
    cout << "  wedge vec right = " << geom.halfedgeVectorsInFace[towardsHe.next().next()] << endl;
    cout << "  wedge vec left  = " << -geom.halfedgeVectorsInFace[towardsHe.next()] << endl;
    cout << "  wedge vec opp = " << geom.halfedgeVectorsInFace[towardsHe] << endl;
  }

  // TODO do some reasonable angular projection on the cartesian vector

  // Convert to barycentric
  Vector3 vecBaryCanonical = cartesianVectorToBarycentric(vertexCoords, vecCartesianDir) * vecCartesianLen;
  Vector3 vecBaryFromRoot = permuteBarycentricFromCanonical(vecBaryCanonical, towardsHe.next().next());

  if (TRACE_PRINT) {
    cout << "  canonical bary vec" << vecBaryCanonical << endl;
    cout << "  bary vec before projection " << vecBaryFromRoot << endl;
  }

  { // Project to ensure the vector is inside the triangle
    vecBaryFromRoot.x = std::fmin(vecBaryFromRoot.x, TRACE_EPS_TIGHT);
    vecBaryFromRoot.y = std::fmax(vecBaryFromRoot.y, 0.);
    vecBaryFromRoot.z = std::fmax(vecBaryFromRoot.z, 0.);

    // Manual displacement projection to sum to 0 while perserving above properties
    double diff = -sum(vecBaryFromRoot);
    if (diff > 0) {
      vecBaryFromRoot.y += diff / 2;
      vecBaryFromRoot.z += diff / 2;
    } else {
      vecBaryFromRoot.x += diff;
    }
  }

  if (TRACE_PRINT) {
    cout << "  bary vec after projection " << vecBaryFromRoot << endl;
  }

  // Assemble data to call the general trace function
  int iHe = halfedgeIndexInTriangle(towardsHe.next().next());
  Vector3 startPoint{0., 0., 0.};
  startPoint[iHe] = 1.0;
  Vector3 vecBaryCanonicalFixed = permuteBarycentricToCanonical(vecBaryFromRoot, rootHe);
  std::array<bool, 3> hittable = {{false, false, false}};
  hittable[(iHe + 1) % 3] = true;

  return traceInFaceBarycentric(geom, face, startPoint, vecBaryCanonicalFixed, vecCartesianDir, vecCartesianLen,
                                hittable, traceOptions);
}


// Trace within a face away from a given edge. The trace must hit one of the two opposite edges
//   - fromHe: the halfedge we enter from along the face
//   - tCrossFrom: t value in [0, 1] along fromHe we we enter the face
//   - traceVecInHalfedge: vector to trace, in the basis of fromHe
inline TraceSubResult traceInFaceFromEdge(IntrinsicGeometryInterface& geom, Halfedge fromHe, double tCrossFrom,
                                          Vector2 traceVecInHalfedgeDir, double traceVecInHalfedgeLen,
                                          const TraceOptions& traceOptions) {

  // Possibly terminate at this edge
  /*
  std::cout << "  norm tracevec = " << norm(traceVecInHalfedge) << std::endl;
  if (traceOptions.allowEndOnEdge && norm(traceVecInHalfedge) < traceOptions.allowEndOnEdgeEps) {
    std::cout << "TERMINATING AT EDGE" << std::endl;
    TraceSubResult result;
    result.terminated = true;
    result.endPoint = SurfacePoint(fromHe, tCrossFrom);
    result.incomingDirToPoint = traceVecInHalfedge;
    if (fromHe != fromHe.edge().halfedge()) result.incomingDirToPoint *= -1.;
    return result;
  }
  */

  // Gather some values
  Halfedge faceHe = fromHe.twin(); // the halfedge in hte face we're heading in to
  Face face = faceHe.face();
  std::array<Vector2, 3> vertexCoords = vertexCoordinatesInTriangle(geom, face);

  if (TRACE_PRINT) cout << "  face trace from edge " << fromHe << " vec = " << traceVecInHalfedgeDir << endl;


  // Project the cartesian vector to definitely point in the right direction
  Vector2 traceVecInFaceHalfedgeDir = -traceVecInHalfedgeDir;
  if (TRACE_PRINT) cout << "    vec in face before project " << traceVecInFaceHalfedgeDir << endl;
  traceVecInFaceHalfedgeDir.y = std::fmax(traceVecInFaceHalfedgeDir.y, TRACE_EPS_LOOSE);
  if (TRACE_PRINT) cout << "    vec in face after project " << traceVecInFaceHalfedgeDir << endl;

  // Convert to face coordinates
  Vector2 heDir = geom.halfedgeVectorsInFace[faceHe].normalize();
  Vector2 traceVecInFaceDir = heDir * traceVecInFaceHalfedgeDir;
  if (TRACE_PRINT) cout << "    traceVec in face " << traceVecInFaceDir << endl;

  // Convert to barycentric
  Vector3 vecBaryCanonicalDir = cartesianVectorToBarycentric(vertexCoords, traceVecInFaceDir);
  if (TRACE_PRINT) cout << "    vecBaryCanonical " << vecBaryCanonicalDir << endl;
  Vector3 vecBaryFromEdgeDir = permuteBarycentricFromCanonical(vecBaryCanonicalDir, faceHe);

  if (TRACE_PRINT) cout << "    vec bary before project " << vecBaryFromEdgeDir << endl;
  { // Project to ensure the vector is in the right direction
    vecBaryFromEdgeDir.z = std::fmax(vecBaryFromEdgeDir.z, TRACE_EPS_TIGHT);

    // Manual displacement projection to sum to 0 which perserves above properties
    double diff = -sum(vecBaryFromEdgeDir);
    if (diff > 0) {
      vecBaryFromEdgeDir.z += diff;
    } else {
      vecBaryFromEdgeDir.x += diff / 3.;
      vecBaryFromEdgeDir.y += diff / 3.;
      vecBaryFromEdgeDir.z += diff / 3.;
    }
  }
  if (TRACE_PRINT) cout << "    vec bary after project " << vecBaryFromEdgeDir << endl;

  // Project ensure tCrossFrom is valid
  tCrossFrom = clamp(tCrossFrom, 0., 1.);


  // Assemble data to call the general trace function
  int iHe = halfedgeIndexInTriangle(faceHe);
  Vector3 startPoint{0., 0., 0.};
  startPoint[iHe] = tCrossFrom; // notice: switched from what you'd expect becasue tCrossFrom is defined on twin
  startPoint[(iHe + 1) % 3] = 1.0 - tCrossFrom;
  Vector3 vecBaryCanonicalFixedDir = permuteBarycentricToCanonical(vecBaryFromEdgeDir, faceHe);
  if (TRACE_PRINT) {
    cout << "    iHe = " << iHe << endl;
    cout << "    startPoint = " << startPoint << endl;
    cout << "    canonical bary " << vecBaryCanonicalFixedDir << endl;
  }
  std::array<bool, 3> hittable = {{true, true, true}};
  hittable[iHe] = false;

  return traceInFaceBarycentric(geom, face, startPoint, vecBaryCanonicalFixedDir * traceVecInHalfedgeLen,
                                traceVecInFaceDir, traceVecInHalfedgeLen, hittable, traceOptions);
}


// Trace starting from an edge
inline TraceSubResult traceGeodesic_fromEdge(IntrinsicGeometryInterface& geom, Edge currEdge, double tEdge,
                                             Vector2 currVecDir, double currVecLen, const TraceOptions& traceOptions) {

  if (TRACE_PRINT) cout << "  edge trace " << currEdge << " tEdge = " << tEdge << " edge vec = " << currVecDir << endl;

  // Project to ensure tEdge is valid
  tEdge = clamp(tEdge, 0., 1.);

  // Find coordinates in adjacent face

  // Check which side of the face we're exiting
  Halfedge traceHe;
  Vector2 halfedgeTraceDir;
  if (currVecDir.y >= 0.) {
    traceHe = currEdge.halfedge().twin();
    halfedgeTraceDir = -currVecDir;
    tEdge = 1.0 - tEdge;
  } else {
    traceHe = currEdge.halfedge();

    // Can't go anyywhere if boundary halfedge
    if (!traceHe.twin().isInterior() || (traceOptions.barrierEdges && (*traceOptions.barrierEdges)[traceHe.edge()])) {
      TraceSubResult result;
      result.terminated = true;
      result.endPoint = SurfacePoint(currEdge, tEdge);
      result.incomingDirToPoint = currVecDir;

      return result;
    }

    halfedgeTraceDir = currVecDir;
  }

  return traceInFaceFromEdge(geom, traceHe, tEdge, halfedgeTraceDir, currVecLen, traceOptions);
}

// Trace starting from a face
inline TraceSubResult traceGeodesic_fromFace(IntrinsicGeometryInterface& geom, Face currFace, Vector3 faceBary,
                                             Vector2 currVecDir, double currVecLen, const TraceOptions& traceOptions) {

  // Convert the vector to barycentric
  std::array<Vector2, 3> vertexCoords = vertexCoordinatesInTriangle(geom, currFace);
  Vector3 vecBary = cartesianVectorToBarycentric(vertexCoords, currVecDir) * currVecLen;

  return traceInFaceBarycentric(geom, currFace, faceBary, vecBary, currVecDir, currVecLen, {true, true, true},
                                traceOptions);
}


// Trace starting from a vertex (with a rescaled cartesian vector)
inline TraceSubResult traceGeodesic_fromVertex(IntrinsicGeometryInterface& geom, Vertex currVert, Vector2 currVecDir,
                                               double currVecLen, const TraceOptions& traceOptions) {
  if (TRACE_PRINT) cout << "  vertex trace " << currVert << " edge vec = " << currVecDir << endl;

  // Find the halfedge opening the wedge where tracing will start
  Halfedge wedgeHe;
  Vector2 traceDirRelativeToStart;

  // Normally, one of the interval tests below will return positive and we'll simply launch the trace in to that
  // interval. However, due to numerical misfortune, it is possible that none of the intervals will test positive. In
  // that case, we'll simply launch along whichever halfedge was closest.
  double minCross = std::numeric_limits<double>::infinity();
  Halfedge minCrossHalfedge;
  Vector2 minCrossHalfedgeDir; // the trace vector in this closest halfedge

  Halfedge currHe = currVert.halfedge();
  do {

    // Once we hit the boundary we're done
    // (and traversal below doesn't work on boundary loop, so need to exit specially)
    if (!currHe.isInterior()) {
      break;
    }

    Halfedge nextHe = currHe.next().next().twin();

    // The interval spanned by this edge, which we are currently testing
    Vector2 intervalStart = geom.halfedgeVectorsInVertex[currHe].normalize();
    Vector2 intervalEnd = geom.halfedgeVectorsInVertex[nextHe].normalize();

    if (TRACE_PRINT) {
      cout << "  testing wedge " << intervalStart << " -- " << intervalEnd << endl;
      cout << "    testing wedge (un norm) " << geom.halfedgeVectorsInVertex[currHe] << " -- "
           << geom.halfedgeVectorsInVertex[nextHe] << endl;
      cout << "    corner angle " << geom.cornerAngles[currHe.corner()] << endl;
      cout << "    corner " << currHe.corner() << endl;
      Vector2 relAngle = intervalEnd / intervalStart;
      cout << "    wedge width " << relAngle << " radians: " << relAngle.arg() << endl;
    }


    // Check if our trace vector lies within the interval
    double crossStart = cross(intervalStart, currVecDir);
    double crossEnd = cross(intervalEnd, currVecDir);
    if (crossStart > 0. && crossEnd <= 0.) {
      wedgeHe = currHe;
      traceDirRelativeToStart = currVecDir / intervalStart;
      if (TRACE_PRINT) cout << "    wedge match! relative angle " << traceDirRelativeToStart << endl;
      if (TRACE_PRINT) cout << "    cross start = " << crossStart << " cross end = " << crossEnd << endl;
      break;
    }

    // Keep track of the closest halfedge, as described above
    if (std::fabs(crossStart) < minCross) {
      minCross = std::fabs(crossStart);
      minCrossHalfedge = currHe;
      minCrossHalfedgeDir = Vector2{1, TRACE_EPS_TIGHT};
    }
    if (std::fabs(crossEnd) < minCross) {
      minCross = std::fabs(crossEnd);
      minCrossHalfedge = nextHe;
      minCrossHalfedgeDir = Vector2{1, -TRACE_EPS_TIGHT};
    }

    currHe = nextHe;
  } while (currHe != currVert.halfedge());

  // None of the interval tests passed (probably due to unfortunate numerics), so just trace along the closest
  // halfedge
  if (wedgeHe == Halfedge()) {
    if (TRACE_PRINT) cout << "  no wedge worked. following closest edge with dir " << minCrossHalfedgeDir << endl;
    // Convert to edge coordinates
    currVecDir = convertVecToEdge(minCrossHalfedge, minCrossHalfedgeDir);
    return traceGeodesic_fromEdge(geom, minCrossHalfedge.edge(), convertTToEdge(minCrossHalfedge, 0.), currVecDir,
                                  currVecLen, traceOptions);
  }

  // Compute the actual starting face point, slightly inside and adjacent face
  Face startFace = wedgeHe.face();
  int iHe = halfedgeIndexInTriangle(wedgeHe);

  // Need to convert from "powered" representation to flat vector in face
  double sum = currVert.isBoundary() ? M_PI : 2. * M_PI;
  traceDirRelativeToStart = traceDirRelativeToStart.pow(geom.vertexAngleSums[currVert] / sum);
  traceDirRelativeToStart = traceDirRelativeToStart.normalize();

  // Compute the starting vector
  Vector2 startDirInFace = geom.halfedgeVectorsInFace[wedgeHe].normalize();
  Vector2 traceDirInFace = traceDirRelativeToStart * startDirInFace;
  if (TRACE_PRINT) {
    cout << "  starting vector" << endl;
    cout << "    start wedge vec " << geom.halfedgeVectorsInFace[wedgeHe] << endl;
    cout << "    start wedge vec unit " << geom.halfedgeVectorsInFace[wedgeHe].normalize() << endl;
    cout << "    trace dir in face " << traceDirInFace << endl;
  }


  return traceInFaceTowardsEdge(geom, wedgeHe.next(), traceDirInFace, currVecLen, traceOptions);
}


// Run tracing iteratively in faces, after on of the variants below has gotten it started.
// Will internally add the point path point encoded by prevTraceEnd, don't add beforehand.
void traceGeodesic_iterative(IntrinsicGeometryInterface& geom, TraceGeodesicResult& result, TraceSubResult prevTraceEnd,
                             const TraceOptions& traceOptions) {

  // Now, points are always in faces. Trace until termination.
  size_t iter = 0;
  while (!prevTraceEnd.terminated) {

    // Terminate on iterations
    if (traceOptions.maxIters != INVALID_IND && iter >= traceOptions.maxIters) {

      // Use the last trace as ending data
      result.endPoint = SurfacePoint(prevTraceEnd.crossHe, prevTraceEnd.tCross);
      result.endingDir = prevTraceEnd.traceVectorInHalfedgeDir;
      result.length -= prevTraceEnd.traceVectorInHalfedgeLen;

      if (traceOptions.includePath) {
        result.pathPoints.push_back(result.endPoint);
      }

      return;
    }


    // Construct a point where the previous trace ended
    if (traceOptions.includePath) {
      SurfacePoint currPoint(prevTraceEnd.crossHe.edge(), convertTToEdge(prevTraceEnd.crossHe, prevTraceEnd.tCross));
      result.pathPoints.push_back(currPoint);
    }

    if (TRACE_PRINT) {
      cout << "> tracing from " << prevTraceEnd.crossHe << " t = " << prevTraceEnd.tCross
           << " dir = " << prevTraceEnd.traceVectorInHalfedgeDir << endl;
    }

    // Execute the next step of tracing
    prevTraceEnd =
        traceInFaceFromEdge(geom, prevTraceEnd.crossHe, prevTraceEnd.tCross, prevTraceEnd.traceVectorInHalfedgeDir,
                            prevTraceEnd.traceVectorInHalfedgeLen, traceOptions);
    iter++;
  }

  // Add the final ending point
  if (traceOptions.includePath) {
    result.pathPoints.push_back(prevTraceEnd.endPoint);
  }
  result.endPoint = prevTraceEnd.endPoint;
  result.endingDir = prevTraceEnd.incomingDirToPoint;

  // if we still have remaining length, subtract off from result length
  result.length -= prevTraceEnd.traceVectorInHalfedgeLen;

  // if (std::abs(norm(result.endingDir) - 1.) > .1) throw std::runtime_error("norm problem");

  if (prevTraceEnd.endPoint.type == SurfacePointType::Edge) {
    result.hitBoundary = true;
  }
}


} // namespace

TraceGeodesicResult traceGeodesic(IntrinsicGeometryInterface& geom, SurfacePoint startP, Vector2 traceVec,
                                  const TraceOptions& traceOptions) {
  geom.requireVertexAngleSums();
  geom.requireHalfedgeVectorsInVertex();
  geom.requireHalfedgeVectorsInFace();

  // The output data
  TraceGeodesicResult result;
  result.hasPath = traceOptions.includePath;
  if (traceOptions.includePath) {
    result.pathPoints.push_back(startP);
  }

  if (TRACE_PRINT) cout << "\n>>> Trace query from " << startP << " vec = " << traceVec << endl;

  // Quick out with a zero vector
  if (traceVec.norm2() == 0) {
    geom.unrequireVertexAngleSums();
    geom.unrequireHalfedgeVectorsInVertex();
    geom.unrequireHalfedgeVectorsInFace();

    result.endingDir = Vector2::zero();
    result.length = 0;

    // probably want to ensure we still return a point in a face...
    if (traceOptions.errorOnProblem) {
      throw std::runtime_error("zero vec passed to trace, do something good here");
    }

    return result;
  }

  result.length = norm(traceVec); // store length in result for now

  // Trace the first point, based on what kind of input we got
  TraceSubResult prevTraceEnd;
  switch (startP.type) {
  case SurfacePointType::Vertex: {
    prevTraceEnd = traceGeodesic_fromVertex(geom, startP.vertex, unit(traceVec), norm(traceVec), traceOptions);
    break;
  }
  case SurfacePointType::Edge: {
    prevTraceEnd =
        traceGeodesic_fromEdge(geom, startP.edge, startP.tEdge, unit(traceVec), norm(traceVec), traceOptions);
    break;
  }
  case SurfacePointType::Face: {
    prevTraceEnd =
        traceGeodesic_fromFace(geom, startP.face, startP.faceCoords, unit(traceVec), norm(traceVec), traceOptions);
    break;
  }
  }

  // Keep tracing through triangles until finished
  traceGeodesic_iterative(geom, result, prevTraceEnd, traceOptions);

  geom.unrequireVertexAngleSums();
  geom.unrequireHalfedgeVectorsInVertex();
  geom.unrequireHalfedgeVectorsInFace();

  return result;
}


TraceGeodesicResult traceGeodesic(IntrinsicGeometryInterface& geom, Face startFace, Vector3 startBary,
                                  Vector3 traceBaryVec, const TraceOptions& traceOptions) {


  geom.requireVertexAngleSums();
  geom.requireHalfedgeVectorsInVertex();
  geom.requireHalfedgeVectorsInFace();

  // The output data
  TraceGeodesicResult result;
  result.hasPath = traceOptions.includePath;
  if (traceOptions.includePath) {
    result.pathPoints.push_back(SurfacePoint(startFace, startBary));
  }

  if (TRACE_PRINT) {
    cout << "\n>>> Trace query (barycentric) from " << startFace << " " << startBary << " vec = " << traceBaryVec
         << endl;
  }

  // Early-out if zero
  if (traceBaryVec.norm2() == 0) {
    geom.unrequireVertexAngleSums();
    geom.unrequireHalfedgeVectorsInVertex();
    geom.unrequireHalfedgeVectorsInFace();

    // probably want to ensure we still return a point in a face...
    if (traceOptions.errorOnProblem) {
      throw std::runtime_error("zero vec passed to trace, do something good here");
    }

    result.endingDir = Vector2::zero();
    result.length = 0;
    return result;
  }

  // Make sure the input is sane
  startBary = projectInsideTriangle(startBary);
  traceBaryVec -= Vector3::constant(sum(traceBaryVec) / 3);

  // Construct the cartesian equivalent
  std::array<Vector2, 3> vertexCoords = vertexCoordinatesInTriangle(geom, startFace);
  Vector2 traceVectorCartesian = barycentricDisplacementToCartesian(vertexCoords, traceBaryVec);
  result.length = norm(traceVectorCartesian); // store length in result for now

  // Trace the first point starting inside the face
  TraceSubResult prevTraceEnd =
      traceInFaceBarycentric(geom, startFace, startBary, traceBaryVec, unit(traceVectorCartesian),
                             norm(traceVectorCartesian), {true, true, true}, traceOptions);

  // Keep tracing through triangles until finished
  traceGeodesic_iterative(geom, result, prevTraceEnd, traceOptions);

  geom.unrequireVertexAngleSums();
  geom.unrequireHalfedgeVectorsInVertex();
  geom.unrequireHalfedgeVectorsInFace();

  return result;
}

bool trimTraceResult(TraceGeodesicResult& traceResult, Vertex targetVertex) {

  while (traceResult.pathPoints.size() > 1) {
    SurfacePoint& b = traceResult.pathPoints.back();

    // Remove any edge crossings connected to the target vertex: they're numerical noise because we're already in the
    // 1-ring
    if (b.type == SurfacePointType::Edge &&
        (b.edge.halfedge().vertex() == targetVertex || b.edge.halfedge().twin().vertex() == targetVertex)) {
      traceResult.pathPoints.pop_back();
      traceResult.endingDir = Vector2::undefined();
      continue;
    }

    // Always trim face points
    if (b.type == SurfacePointType::Face) {
      traceResult.pathPoints.pop_back();
      traceResult.endingDir = Vector2::undefined();
      continue;
    }

    // Always trim vertex points
    if (b.type == SurfacePointType::Vertex) {
      traceResult.pathPoints.pop_back();
      traceResult.endingDir = Vector2::undefined();
      continue;
    }

    // we're done here
    break;
  }


  // Check success
  if (traceResult.pathPoints.empty()) return false;

  SurfacePoint& b = traceResult.pathPoints.back();

  switch (b.type) {
  case SurfacePointType::Vertex: {
    if (b.vertex == targetVertex) return true;
    for (Vertex n : b.vertex.adjacentVertices()) {
      if (n == targetVertex) return true;
    }
    break;
  }
  case SurfacePointType::Edge: {
    Halfedge bHe = b.edge.halfedge();
    if (bHe.vertex() == targetVertex) return true;
    if (bHe.twin().vertex() == targetVertex) return true;
    if (bHe.next().next().vertex() == targetVertex) return true;
    if (bHe.twin().next().next().vertex() == targetVertex) return true;
    return false;
    break;
  }
  case SurfacePointType::Face: {
    for (Vertex v : b.face.adjacentVertices()) {
      if (v == targetVertex) return true;
    }
    return false;
    break;
  }
  }

  return false;
}



// ======== FixedSignpost: geometry-central's code, with the FIXes

// FIX 7: a queue key: a non-negative double with its 12 low mantissa bits
// cleared (relative granularity 2^-40), so values equal but for rounding
// compare equal
static inline double truncatedKey(double x) {
  uint64_t b;
  std::memcpy(&b, &x, 8);
  b &= ~uint64_t(0xFFF);
  std::memcpy(&x, &b, 8);
  return x;
}




// An implmementation of the Signpost datastructure from
//   > "Navigating Intrinsic Triangulations". Sharp, Soliman, and Crane. SIGGRAPH 2019




class FixedSignpost : public IntrinsicTriangulation {

public:
  // Construct an intrinsic triangulation which sits atop this input mesh. Initially, the input triangulation will
  // just be a copy of the input mesh.
  FixedSignpost(ManifoldSurfaceMesh& mesh, IntrinsicGeometryInterface& inputGeom);

  // ======================================================
  // ======== Core Members
  // ======================================================

  // Direction of each halfedge, in radians from [0, angleSum]. Importantly, this is different from
  // IntrinsicGeometryInterface's `halfedgeVectorsInVertex`, because it is an _angle only_ measured in radians, and it
  // is _not_ rescaled according to the vertex curvature.
  HalfedgeData<double> signpostAngle;

  // did this edge come from the original triangulation? used mainly for optimizations.
  EdgeData<bool> edgeIsOriginal;

  // FIX 6: the input edge each edge lies along (an original edge, or a piece
  // of one split), -1 if none
  EdgeData<long long> inputEdge;
  struct Along {
    long long edge = -1;
    Vertex prev, next;
    Halfedge front, back;
  } pendingAlong;

  // ======================================================
  // ======== Queries & Accessors
  // ======================================================

  SurfacePoint equivalentPointOnIntrinsic(const SurfacePoint& pointOnInput) override;

  SurfacePoint equivalentPointOnInput(const SurfacePoint& pointOnIntrinsic) override;

  std::vector<SurfacePoint> traceIntrinsicHalfedgeAlongInput(Halfedge intrinsicHe) override;
  std::vector<SurfacePoint> traceIntrinsicHalfedgeAlongInput(Halfedge intrinsicHe, bool trimEnd);

  std::vector<SurfacePoint> traceInputHalfedgeAlongIntrinsic(Halfedge inputHe) override;
  std::vector<SurfacePoint> traceInputHalfedgeAlongIntrinsic(Halfedge inputHe, bool trimEnd);

  bool checkEdgeOriginal(Edge e) const override;

  // ======================================================
  // ======== Low-Level Mutators
  // ======================================================

  // If the edge is not Delaunay, flip it. Returns true if flipped.
  bool flipEdgeIfNotDelaunay(Edge e) override;

  // If the edge can be flipped, flip it (must be combinatorially flippable and inside a convex quad). Returns true if
  // flipped.
  bool flipEdgeIfPossible(Edge e) override;

  // Flip an edge, where the caller specifies geometric data for the updated edge, rather than it being computed. Must
  // be flippable. Experts only.
  void flipEdgeManual(Edge e, double newLength, double forwardAngle, double reverseAngle, bool isOrig,
                      bool reverseFlip = false);

  // Insert a new vertex in to the intrinsic triangulation
  Vertex insertVertex(SurfacePoint newPositionOnIntrinsic) override;

  // Remove an (inserted) vertex from the triangulation.
  // Note: if something goes terribly (numerically?) wrong, will exit without removing the vertex.
  Face removeInsertedVertex(Vertex v) override;

  // Split an edge
  Halfedge splitEdge(Halfedge he, double tSplit) override;

  // copies of IntrinsicTriangulation::delaunayRefine (FIX 4 inside)
  void delaunayRefine(double angleThreshDegrees = 25.,
                      double circumradiusThresh = std::numeric_limits<double>::infinity(),
                      size_t maxInsertions = INVALID_IND);
  void delaunayRefine(const std::function<bool(Face)>& shouldRefine, size_t maxInsertions = INVALID_IND);

public:
  // ======================================================
  // ======== Geometry Interface
  // ======================================================
  //
  // Satisfy the requirements of the IntrinsicGeometryInterface

  // Override the halfedge vectors method from intrinsic geometry
  virtual void computeHalfedgeVectorsInVertex() override;


  // ======================================================
  // ======== Helpers
  // ======================================================

  // Insertion helpers
  Vertex insertVertex_face(SurfacePoint newPositionOnIntrinsic);
  Halfedge insertVertex_edge(SurfacePoint newPositionOnIntrinsic);
  void resolveNewVertex(Vertex newV, SurfacePoint intrinsicPoint);

  // Update a signpost angle from the (counter-)clockwise neighboring angle
  void updateAngleFromCWNeighor(Halfedge he);

  // Map angle to range [0, angleSum)
  double standardizeAngle(Vertex vert, double angle) const;

  // Get vector in rescaled vertex coordinates (either halfedge or arbitrary vector)
  Vector2 halfedgeVector(Halfedge he) const;
  Vector2 rescaledVertexVector(Vertex v, double angle, double len) const;

  // Scale factor to take Euclidean data to cone data
  double vertexAngleScaling(Vertex v) const;

  // Construct the common subdivision for the current triangulation.
  // WARNING: this signpost implementation does not properly populate some fields
  // of the common subdivision, in particular the `orientation` field for intersections.
  void constructCommonSubdivision() override;
};







inline double FixedSignpost::standardizeAngle(Vertex vert, double angle) const {
  if (vert.isBoundary()) {
    // can't wrap around at vertices
    return angle;
  }
  // FIX 2: into [0, angleSum) (std::fmod keeps a negative angle negative)
  double a = std::fmod(angle, vertexAngleSums[vert]);
  if (a < 0) a += vertexAngleSums[vert];
  return a;
}

inline Vector2 FixedSignpost::halfedgeVector(Halfedge he) const {
  double edgeAngle = signpostAngle[he];
  double scaleFac = 1.0 / vertexAngleScaling(he.vertex());
  Vector2 traceVec = Vector2::fromAngle(edgeAngle * scaleFac) * edgeLengths[he.edge()];
  return traceVec;
}

inline Vector2 FixedSignpost::rescaledVertexVector(Vertex v, double angle, double len) const {
  double scaleFac = 1.0 / vertexAngleScaling(v);
  Vector2 traceVec = Vector2::fromAngle(angle * scaleFac) * len;
  return traceVec;
}

inline double FixedSignpost::vertexAngleScaling(Vertex v) const {
  return vertexAngleSums[v] / (v.isBoundary() ? M_PI : 2. * M_PI);
}






FixedSignpost::FixedSignpost(ManifoldSurfaceMesh& mesh_,
                                                               IntrinsicGeometryInterface& inputGeom_)
    : IntrinsicTriangulation(mesh_, inputGeom_) {

  // == Initialize geometric data
  // TODO do we really need all these?
  inputGeom.requireEdgeLengths();
  inputGeom.requireHalfedgeVectorsInVertex();
  inputGeom.requireHalfedgeVectorsInFace();
  inputGeom.requireVertexAngleSums();

  // Prepare directions and angle sums
  signpostAngle = HalfedgeData<double>(mesh);

  // Walk around the vertex, constructing angular directions
  for (Vertex v : mesh.vertices()) {
    double runningAngle = 0.;
    Halfedge firstHe = v.halfedge();
    Halfedge currHe = firstHe;
    do {
      signpostAngle[currHe] = runningAngle;

      if (!currHe.isInterior()) {
        break;
      }

      double cornerAngleVal = cornerAngle(currHe.corner());
      runningAngle += cornerAngleVal;

      currHe = currHe.next().next().twin();
    } while (currHe != firstHe);
  }

  // Initialize all edges as original, but new ones should be false
  edgeIsOriginal = EdgeData<bool>(mesh, false);
  edgeIsOriginal.fill(true);
  inputEdge = EdgeData<long long>(mesh, -1);
  for (Edge e : mesh.edges()) inputEdge[e] = e.getIndex();
}

std::vector<SurfacePoint> FixedSignpost::traceIntrinsicHalfedgeAlongInput(Halfedge he) {
  return traceIntrinsicHalfedgeAlongInput(he, true);
}

std::vector<SurfacePoint> FixedSignpost::traceIntrinsicHalfedgeAlongInput(Halfedge he, bool trimEnd) {

  // Optimization: don't bother tracing original edges, just report them directly
  if (edgeIsOriginal[he.edge()]) {
    if (vertexLocations[he.vertex()].type != SurfacePointType::Vertex ||
        vertexLocations[he.twin().vertex()].type != SurfacePointType::Vertex) {
      throw std::runtime_error("edgeIsOriginal cache is out of date");
    }
    Vertex vA = vertexLocations[he.vertex()].vertex;
    Vertex vB = vertexLocations[he.twin().vertex()].vertex;
    std::vector<SurfacePoint> result{SurfacePoint(vA), SurfacePoint(vB)};
    return result;
  }

  // FIX 8: so is a piece of an input edge, by its ends' locations (geometry-
  // central traces it along the input edge, the tracer's worst case: it
  // ends 1e-9 off the tip)
  if (inputEdge[he.edge()] >= 0) {
    std::vector<SurfacePoint> result{vertexLocations[he.vertex()], vertexLocations[he.twin().vertex()]};
    return result;
  }

  // Gather values to trace
  SurfacePoint startP = vertexLocations[he.vertex()];
  Vector2 traceVec = halfedgeVector(he);


  // Do the actual tracing
  TraceOptions options;
  options.includePath = true;
  options.maxIters = mesh.nFaces() * 10;
  TraceGeodesicResult result = traceGeodesic(inputGeom, startP, traceVec, options);

  // Trim off end crumbs if applicable
  Vertex endVert = he.twin().vertex();
  if (trimEnd && vertexLocations[endVert].type == SurfacePointType::Vertex) {
    bool success = trimTraceResult(result, endVert);
    if (success) {
      // Append the endpoint
      result.pathPoints.push_back(vertexLocations[endVert]);
    } else {
      // If trimming failed (because the trace didn't even hit the 1-ring of target), just stick with whatever we go
      // initially
      result = traceGeodesic(inputGeom, startP, traceVec, options);
    }
  }

  return result.pathPoints;
}


std::vector<SurfacePoint> FixedSignpost::traceInputHalfedgeAlongIntrinsic(Halfedge inputHe) {
  return traceInputHalfedgeAlongIntrinsic(inputHe, true);
}

std::vector<SurfacePoint> FixedSignpost::traceInputHalfedgeAlongIntrinsic(Halfedge inputHe,
                                                                                           bool trimEnd) {

  // Optimization: don't bother tracing original edges, just report them directly
  // Here we need to check if the corresponding intrinsic edge is original
  // FIX 3 and 8: an input edge still covered by unflipped edges along it
  // (itself, or the pieces it was split into) is the chain of vertices along
  // it. geometry-central looks up an unflipped original edge by its index
  // alone, which names another edge after a compress(), and traces a split
  // one along its pieces, the tracer's worst case.
  {
    Edge inE = inputHe.edge();
    bool forward = inputHe == inE.halfedge();
    auto tAlong = [&](Vertex w) -> double {
      const SurfacePoint& p = vertexLocations[w];
      if (p.type == SurfacePointType::Vertex) return p.vertex == inputHe.tailVertex() ? 0. : 1.;
      return forward ? p.tEdge : 1. - p.tEdge;
    };
    Vertex u = intrinsicMesh->vertex(inputHe.tailVertex().getIndex());
    Vertex tip = intrinsicMesh->vertex(inputHe.tipVertex().getIndex());
    std::vector<SurfacePoint> chain{SurfacePoint(u)};
    double tu = 0.;
    bool covered = true;
    while (u != tip) {
      bool found = false;
      for (Halfedge h : u.outgoingHalfedges()) {
        if (inputEdge[h.edge()] != (long long)inE.getIndex()) continue;
        double tw = tAlong(h.tipVertex());
        if (tw > tu) {
          u = h.tipVertex();
          tu = tw;
          chain.push_back(SurfacePoint(u));
          found = true;
          break;
        }
      }
      if (!found) {
        covered = false;
        break;
      }
    }
    if (covered) return chain;
  }


  Vertex vTail = inputHe.tailVertex();
  Vertex vTip = inputHe.tipVertex();

  // Get the corresponding tail vertex on the intrinsic triangulation
  Vertex vTailIntrinsic = intrinsicMesh->vertex(vTail.getIndex()); // as usual, safe by dense construction

  // Gather values to trace
  SurfacePoint startP = SurfacePoint(vTailIntrinsic);
  Vector2 traceVec = inputGeom.halfedgeVectorsInVertex[inputHe];

  // Do the actual tracing
  TraceOptions options;
  options.includePath = true;
  options.maxIters = inputMesh.nFaces() * 10;
  TraceGeodesicResult result = traceGeodesic(*this, startP, traceVec, options);

  // Trim off end crumbs if applicable
  Vertex vTipIntrinsic = intrinsicMesh->vertex(vTip.getIndex()); // as usual, safe by dense construction
  if (trimEnd) {
    bool success = trimTraceResult(result, vTipIntrinsic);
    if (success) {
      // Append the endpoint
      result.pathPoints.push_back(SurfacePoint(vTipIntrinsic));
    } else {
      // If trimming failed (because the trace didn't even hit the 1-ring of target), just stick with whatever we go
      // initially
      result = traceGeodesic(*this, startP, traceVec, options);
    }
  }

  return result.pathPoints;
}

SurfacePoint FixedSignpost::equivalentPointOnIntrinsic(const SurfacePoint& pointOnInput) {

  // If it's a vertex, just return the matching vertex
  if (pointOnInput.type == SurfacePointType::Vertex) {
    // Get the corresponding point on the intrinsic triangulation. The getIndex() is safe in this case: these vertices
    // will always be densely enumerated by construction.
    Vertex intrinsicVertex = intrinsicMesh->vertex(pointOnInput.vertex.getIndex());
    return SurfacePoint(intrinsicVertex);
  }


  // TODO: could be smarter here and explicitly return edge points for shared edges.
  // Currently the code below will generally return some extremely-nearby point inside of some face.


  // Handle the general case of a point inside a face or a not-necessarily-shared edge by tracing along the surface from
  // some adjacent vertex.
  SurfacePoint inputFacePoint = pointOnInput.inSomeFace();
  Vector3 bary = inputFacePoint.faceCoords;

  // Pick a vertex to trace from
  int traceI = 0;
  Halfedge traceHe;
  double smallestBary = 999;
  Halfedge testHe = inputFacePoint.face.halfedge();
  for (size_t iV = 0; iV < 3; iV++) {
    // Don't trace from a vertex if we are nearly on top of it, because it will mess up
    // the angle calculations below. Smallest bary coord is a good choice.
    if (bary[iV] < smallestBary) {
      smallestBary = bary[iV];
      traceI = iV;
      traceHe = testHe;
    }
    testHe = testHe.next();
  }
  Vertex traceVertex = traceHe.vertex();
  SurfacePoint traceVertexLoc =
      SurfacePoint(intrinsicMesh->vertex(traceVertex.getIndex())); // (see note abouve about getIndex())

  // Compute the direction and length of the vector pointing towards the vertex
  std::array<Vector2, 3> coords = {Vector2{0., 0.}, inputGeom.halfedgeVectorsInFace[inputFacePoint.face.halfedge()],
                                   -inputGeom.halfedgeVectorsInFace[inputFacePoint.face.halfedge().next().next()]};
  Vector2 vertPos = coords[traceI];
  Vector2 pointPos = coords[0] * bary[0] + coords[1] * bary[1] + coords[2] * bary[2];
  Vector2 vec = pointPos - vertPos;
  double relativeAngle = angle(vec, inputGeom.halfedgeVectorsInFace[traceHe]);
  double relativeScaledAngle;
  if (traceVertex.isBoundary()) {
    // follow convention that boundary verts are normalized to PI rather than 2PI
    relativeScaledAngle = relativeAngle * (M_PI / inputGeom.vertexAngleSums[traceVertex]);
  } else {
    relativeScaledAngle = relativeAngle * (2 * M_PI / inputGeom.vertexAngleSums[traceVertex]);
  }
  Vector2 vertexDir = unit(inputGeom.halfedgeVectorsInVertex[traceHe]) * Vector2::fromAngle(relativeScaledAngle);
  double len = norm(vec);
  Vector2 traceVec = vertexDir * len;

  // Trace out the vector along the original surface
  TraceOptions options;
  TraceGeodesicResult intrinsicTraceResult = traceGeodesic(*this, traceVertexLoc, traceVec, options);
  SurfacePoint intrinsicPos = intrinsicTraceResult.endPoint;

  return intrinsicPos;
}

SurfacePoint FixedSignpost::equivalentPointOnInput(const SurfacePoint& pointOnIntrinsic) {

  // If it's a vertex, just return the vertex location
  if (pointOnIntrinsic.type == SurfacePointType::Vertex) {
    return vertexLocations[pointOnIntrinsic.vertex];
  }

  // TODO: could be smarter here and explicitly return edge points for shared edges.
  // Currently the code below will generally return some extremely-nearby point inside of some face.


  // Handle the general case of a point inside a face or a not-necessarily-shared edge by tracing along the surface from
  // some adjacent vertex.
  SurfacePoint intrinsicFacePoint = pointOnIntrinsic.inSomeFace();
  Vector3 bary = intrinsicFacePoint.faceCoords;

  // Pick a vertex to trace from
  int traceI = 0;
  Halfedge traceHe;
  double smallestBary = 999;
  Halfedge testHe = intrinsicFacePoint.face.halfedge();
  for (size_t iV = 0; iV < 3; iV++) {
    // Don't trace from a vertex if we are nearly on top of it, because it will mess up
    // the angle calculations below. Smallest bary coord is a good choice.
    if (bary[iV] < smallestBary) {
      smallestBary = bary[iV];
      traceI = iV;
      traceHe = testHe;
    }
    testHe = testHe.next();
  }
  Vertex traceVertex = traceHe.vertex();

  // Compute the direction and length of the vector pointing towards the vertex
  std::array<Vector2, 3> coords = vertexCoordinatesInTriangle(intrinsicFacePoint.face);
  Vector2 vertPos = coords[traceI];
  Vector2 pointPos = coords[0] * bary[0] + coords[1] * bary[1] + coords[2] * bary[2];
  Vector2 vec = pointPos - vertPos;
  double relativeAngle = angle(vec, halfedgeVectorsInFace[traceHe]);
  if (relativeAngle < 0) relativeAngle += 2 * M_PI;
  double vertexAngle = signpostAngle[traceHe] + relativeAngle;
  vertexAngle = standardizeAngle(traceVertex, vertexAngle);
  double len = norm(vec);
  Vector2 traceVec = rescaledVertexVector(traceVertex, vertexAngle, len);

  // Trace out the vector along the original surface
  TraceOptions options;
  TraceGeodesicResult inputTraceResult = traceGeodesic(inputGeom, vertexLocations[traceVertex], traceVec, options);
  SurfacePoint inputPos = inputTraceResult.endPoint;

  return inputPos;
}


// ======================================================
// ======== Queries & Accessors
// ======================================================

bool FixedSignpost::checkEdgeOriginal(Edge e) const { return edgeIsOriginal[e]; }

// ======================================================
// ======== Mutators
// ======================================================

bool FixedSignpost::flipEdgeIfNotDelaunay(Edge e) {

  // Can't flip
  if (isFixed(e)) return false;

  // Don't want to flip
  double cWeight = edgeCotanWeight(e);
  if (cWeight > -triangleTestEPS) return false;

  // Get geometric data
  Halfedge he = e.halfedge();
  std::array<Vector2, 4> layoutPositions = layoutDiamond(he);

  // Compute the new edge length
  double newLength = (layoutPositions[1] - layoutPositions[3]).norm();

  // If we're going to create a non-finite edge length, abort the flip
  // (only happens if you're in a bad numerical place)
  if (!std::isfinite(newLength)) {
    return false;
  }

  // Combinatorial flip
  bool flipped = intrinsicMesh->flip(e, false);

  // Should always be possible, something unusual is going on if we end up here
  if (!flipped) {
    return false;
  }

  // Assign the new edge lengths
  edgeLengths[e] = newLength;

  // Update edge angles
  updateAngleFromCWNeighor(e.halfedge());
  updateAngleFromCWNeighor(e.halfedge().twin());
  updateFaceBasis(e.halfedge().face());
  updateFaceBasis(e.halfedge().twin().face());

  edgeIsOriginal[e] = false;
  inputEdge[e] = -1;

  triangulationChanged();
  invokeEdgeFlipCallbacks(e);
  return true;
}

bool FixedSignpost::flipEdgeIfPossible(Edge e) {

  // Can't flip
  if (isFixed(e)) return false;

  // Get geometric data
  Halfedge he = e.halfedge();
  std::array<Vector2, 4> layoutPositions = layoutDiamond(he);

  // Test if geometryically flippable flippable (both signed areas of new triangles are positive)
  double A1 = cross(layoutPositions[1] - layoutPositions[0], layoutPositions[3] - layoutPositions[0]);
  double A2 = cross(layoutPositions[3] - layoutPositions[2], layoutPositions[1] - layoutPositions[2]);
  double areaEPS = triangleTestEPS * (A1 + A2);
  if (A1 < areaEPS || A2 < areaEPS) {
    return false;
  }

  // Compute the new edge length
  double newLength = (layoutPositions[1] - layoutPositions[3]).norm();

  // If we're going to create a non-finite edge length, abort the flip
  // (only happens if you're in a bad numerical place)
  if (!std::isfinite(newLength)) {
    return false;
  }

  // Combinatorial flip
  bool flipped = intrinsicMesh->flip(e, false);

  // Might not have been flippable for connectivity reasons
  if (!flipped) {
    return false;
  }

  // Assign the new edge lengths
  // TODO project to satisfy triangle inequality?
  edgeLengths[e] = newLength;

  // Update edge angles
  updateAngleFromCWNeighor(e.halfedge());
  updateAngleFromCWNeighor(e.halfedge().twin());
  updateFaceBasis(e.halfedge().face());
  updateFaceBasis(e.halfedge().twin().face());

  edgeIsOriginal[e] = false;
  inputEdge[e] = -1;

  triangulationChanged();
  invokeEdgeFlipCallbacks(e);
  return true;
}

void FixedSignpost::flipEdgeManual(Edge e, double newLength, double forwardAngle, double reverseAngle,
                                                    bool isOrig, bool reverseFlip) {

  int flipCount = reverseFlip ? 3 : 1; // three flips give opposite orientaiton
  for (int i = 0; i < flipCount; i++) {
    bool flipped = intrinsicMesh->flip(e, false);
    if (!flipped) throw std::runtime_error("could not perform manual flip");
  }

  edgeLengths[e] = newLength;

  // Update other derived geometric data
  signpostAngle[e.halfedge()] = forwardAngle;
  signpostAngle[e.halfedge().twin()] = reverseAngle;
  halfedgeVectorsInVertex[e.halfedge()] = halfedgeVector(e.halfedge());
  halfedgeVectorsInVertex[e.halfedge().twin()] = halfedgeVector(e.halfedge().twin());
  updateFaceBasis(e.halfedge().face());
  updateFaceBasis(e.halfedge().twin().face());

  edgeIsOriginal[e] = isOrig;
  inputEdge[e] = isOrig ? (long long)e.getIndex() : -1;
  triangulationChanged();
  invokeEdgeFlipCallbacks(e);
}


Vertex FixedSignpost::insertVertex(SurfacePoint newPositionOnIntrinsic) {
  switch (newPositionOnIntrinsic.type) {
  case SurfacePointType::Vertex: {
    throw std::logic_error("can't insert vertex at vertex");
    break;
  }
  case SurfacePointType::Edge: {
    return insertVertex_edge(newPositionOnIntrinsic).vertex();
    break;
  }
  case SurfacePointType::Face: {
    return insertVertex_face(newPositionOnIntrinsic);
    break;
  }
  }
  return Vertex();
}

Halfedge FixedSignpost::insertVertex_edge(SurfacePoint newP) {

  // === (1) Gather some data about the edge we're about to insert into

  Edge insertionEdge = newP.edge;
  Face fA = insertionEdge.halfedge().face();
  Face fB = insertionEdge.halfedge().twin().face();
  bool isOnBoundary = fB.isBoundaryLoop();

  // Find coordinates in (both) faces and compute the lengths of the new wedges
  double backLen, frontLen, Alen, Blen;

  // in A
  backLen = newP.tEdge * edgeLengths[insertionEdge];
  frontLen = (1. - newP.tEdge) * edgeLengths[insertionEdge];

  int iA = halfedgeIndexInTriangle(insertionEdge.halfedge());
  std::array<Vector2, 3> vertCoords = vertexCoordinatesInTriangle(fA);
  Vector2 posA = (1. - newP.tEdge) * vertCoords[iA] + newP.tEdge * vertCoords[(iA + 1) % 3];
  Alen = (posA - vertCoords[(iA + 2) % 3]).norm();


  if (!isOnBoundary) { // in B
    // WARNING: these code paths are not as well-tested, since they don't happen in the common insert-along-boundary
    // case
    int iB = halfedgeIndexInTriangle(insertionEdge.halfedge().twin());
    std::array<Vector2, 3> vertCoords = vertexCoordinatesInTriangle(fB);
    Vector2 posB = newP.tEdge * vertCoords[iB] + (1. - newP.tEdge) * vertCoords[(iB + 1) % 3];
    Blen = (posB - vertCoords[(iB + 2) % 3]).norm();
  } else {
    Blen = -777;
  }


  // === (2) Insert vertex

  // Put a new vertex inside of the proper intrinsic face
  long long along = inputEdge[insertionEdge];
  Vertex prevV = insertionEdge.halfedge().tailVertex();
  Vertex nextV = insertionEdge.halfedge().tipVertex();
  Halfedge newHeFront = intrinsicMesh->splitEdgeTriangular(insertionEdge);
  edgeIsOriginal[insertionEdge] = false;
  Vertex newV = newHeFront.vertex();

  // = Update data arrays for the new vertex
  if (isOnBoundary) {
    vertexAngleSums[newV] = M_PI;
  } else {
    vertexAngleSums[newV] = 2. * M_PI;
  }


  // == (3) Assign edge lengths to the new edges
  Halfedge currHe = newHeFront;
  Halfedge newHeBack;
  std::array<double, 4> newLens = {frontLen, Alen, backLen, Blen};
  for (int i = 0; i < (isOnBoundary ? 3 : 4); i++) {
    edgeLengths[currHe.edge()] = newLens[i];
    if (i == 2) newHeBack = currHe;
    currHe = currHe.next().next().twin();
  }

  // FIX 6: both halves lie along the split edge's input edge, if any
  inputEdge[newHeFront.edge()] = along;
  inputEdge[newHeBack.edge()] = along;
  pendingAlong.edge = along;
  pendingAlong.prev = prevV;
  pendingAlong.next = nextV;
  pendingAlong.front = newHeFront;
  pendingAlong.back = newHeBack;

  // === (4) Now that we have edge lengths, sort out tangent spaces and position on supporting.
  resolveNewVertex(newV, newP);
  pendingAlong.edge = -1;

  triangulationChanged();
  invokeEdgeSplitCallbacks(insertionEdge, newHeFront, newHeBack);

  return newHeFront;
}

Vertex FixedSignpost::insertVertex_face(SurfacePoint newP) {

  // === (1) Gather some data about the face we're about to insert into
  Face insertionFace = newP.face;
  std::array<Vector2, 3> vertCoords = vertexCoordinatesInTriangle(insertionFace);
  Vector2 newPCoord = (newP.faceCoords[1] * vertCoords[1] + newP.faceCoords[2] * vertCoords[2]);
  std::array<double, 3> newEdgeLengths;
  std::array<Halfedge, 3> oldFaceHalfedges;
  size_t i = 0;
  for (Halfedge he : insertionFace.adjacentHalfedges()) {
    newEdgeLengths[i] = (newPCoord - vertCoords[i]).norm();
    if (!std::isfinite(newEdgeLengths[i])) {
      throw std::runtime_error("non finite edge length");
    }
    oldFaceHalfedges[i] = he;
    i++;
  }


  // === (2) Insert vertex

  // Put a new vertex inside of the proper intrinsic face
  Vertex newV = intrinsicMesh->insertVertex(insertionFace);

  // = Update data arrays for the new vertex
  vertexAngleSums[newV] = 2. * M_PI;


  // == (3) Assign edge lengths to the new edges

  // Set edge lengths first by looking for the proper new edge
  for (size_t j = 0; j < 3; j++) {
    double thisLen = newEdgeLengths[j];
    Halfedge origHe = oldFaceHalfedges[j];

    // Find the new edge which this length belongs to
    for (Halfedge heV : newV.outgoingHalfedges()) {
      if (heV.next() == origHe) {
        edgeLengths[heV.edge()] = thisLen;
      }
    }
  }

  // === (4) Now that we have edge lengths, sort out tangent spaces and position on supporting.
  resolveNewVertex(newV, newP);

  triangulationChanged();
  invokeFaceInsertionCallbacks(insertionFace, newV);
  return newV;
}

Face FixedSignpost::removeInsertedVertex(Vertex v) {
  // Strategy: flip edges until the vertex has degree three, then remove by replacing with a single face
  // TODO needs a proof that this always works... what about self edges, etc? Seems to work well.

  // What about starting with degree < 3? Since this vertex necessarily has angle sum 2PI, this could only happen in the
  // case of degree 2, with exactly degenerate triangles. Since we assume non-degenerate triangles throughout, we'll
  // consider that to not happen.

  if (vertexLocations[v].type == SurfacePointType::Vertex) return Face(); // can't remove original vertices

  if (isOnFixedEdge(v)) {
    return Face(); // don't try to remove boundary vertices, for now at least
  }

  // Flip edges until
  size_t iterCount = 0;
  while (v.degree() != 3) {

    // Find any edge we can flip
    bool anyFlipped = false;
    for (Edge e : v.adjacentEdges()) {
      anyFlipped = flipEdgeIfPossible(e);
      if (anyFlipped) break;
    }

    // failsafe, in case we get numerically stuck, or there are too many fixed edges (or the algorithm is broken)
    if (!anyFlipped || iterCount > 10 * v.degree()) {
      return Face();
    }

    iterCount++;
  }

  // give up if something went wrong (eg. flipped edges)
  if (v.degree() != 3) return Face();

  // Remove the vertex
  Face newF = intrinsicMesh->removeVertex(v);
  updateFaceBasis(newF);
  triangulationChanged();
  return newF;
}

Halfedge FixedSignpost::splitEdge(Halfedge he, double tSplit) {
  return insertVertex_edge(SurfacePoint(he, tSplit));
}


// ======================================================
// ======== Geometry and Helpers
// ======================================================

void FixedSignpost::computeHalfedgeVectorsInVertex() {
  halfedgeVectorsInVertex = HalfedgeData<Vector2>(mesh);

  for (Halfedge he : mesh.halfedges()) {
    Vector2 traceVec = halfedgeVector(he);
    halfedgeVectorsInVertex[he] = traceVec;
  }
}

void FixedSignpost::updateAngleFromCWNeighor(Halfedge he) {

  // Handle boundary cases
  // NOTE: This makes sense because we preserve the invariant that intrinsic boundary vertices are always located along
  // the boundary of the original mesh, which has the convention that v.halfedge() begins a ccw arc along the interior.
  if (!he.isInterior()) {
    signpostAngle[he] = vertexAngleSums[he.vertex()]; // last angle in boundary wedge
    halfedgeVectorsInVertex[he] = halfedgeVector(he);
    return;
  }
  if (!he.twin().isInterior()) {
    signpostAngle[he] = 0.; // first angle in boundary wedge
    halfedgeVectorsInVertex[he] = halfedgeVector(he);
    return;
  }

  // Get neighbor angle
  Halfedge cwHe = he.twin().next();
  double neighAngle = signpostAngle[cwHe];

  // Compute corner angle in between
  double cAngle = cornerAngle(cwHe.corner());

  // Set the updated angle
  double updatedAngle = standardizeAngle(he.vertex(), neighAngle + cAngle);
  signpostAngle[he] = updatedAngle;
  halfedgeVectorsInVertex[he] = halfedgeVector(he);
}


void FixedSignpost::resolveNewVertex(Vertex newV, SurfacePoint intrinsicPoint) {

  // == (1) Compute angular coordinates for the halfedges
  // Now that we have valid edge lengths, compute halfedge angular coordinates for our new vertex
  for (Halfedge heIn : newV.incomingHalfedges()) {
    updateAngleFromCWNeighor(heIn);
  }

  // == (2) Set up bases on the intrinsic faces
  for (Face f : newV.adjacentFaces()) {
    updateFaceBasis(f);
  }

  // == (3) Find the insertion point on the input mesh, use it to align tangent spaces

  // We have to choose some edge to trace from to resolve the vertex. Choose from neighbors according to the following
  // priority:
  //  (best)    original points
  //  (neutral) other points
  //  (worst)   boundary points
  //  [break ties by shortest edge length]
  Halfedge inputTraceHe = newV.halfedge().twin();
  std::tuple<int, double> priorityBest{9999, 0};
  for (Halfedge heIn : newV.incomingHalfedges()) {

    // length score
    double thisLen = edgeLengths[heIn.edge()];

    // type score
    int numScore = 2;
    SurfacePoint candidateLoc = vertexLocations[heIn.vertex()]; // FIX 1: was inputTraceHe.vertex()
    if (candidateLoc.type == SurfacePointType::Vertex) {
      numScore = 1;
    }
    if (heIn.edge().isBoundary()) {
      numScore = 3;
    }

    // combined score
    std::tuple<int, double> priorityThis{numScore, thisLen};

    // keep best
    if (priorityThis < priorityBest) {
      priorityBest = priorityThis;
      inputTraceHe = heIn;
    }
  }

  // Trace from the adjacent vertex selected above to get the position/angle on the input mesh
  SurfacePoint newPositionOnInput;
  Vector2 outgoingVec;

  // FIX 6: a vertex on an edge along an input edge is placed on that edge by
  // interpolation, its first signpost along the input edge's halfedge
  // (geometry-central does so on the boundary only; elsewhere it traces,
  // landing in either face beside the edge, up to 1e-9 off it)
  if (intrinsicPoint.type == SurfacePointType::Edge && pendingAlong.edge >= 0) {
    Edge origEdge = inputMesh.edge(pendingAlong.edge);
    Halfedge hE = origEdge.halfedge();
    auto tOf = [&](Vertex w) -> double {
      const SurfacePoint& p = vertexLocations[w];
      if (p.type == SurfacePointType::Vertex) {
        if (p.vertex == hE.tailVertex()) return 0.;
        if (p.vertex == hE.tipVertex()) return 1.;
      } else if (p.type == SurfacePointType::Edge && p.edge == origEdge) {
        return p.tEdge;
      }
      throw std::runtime_error("edge split problem: a neighbor is not on the input edge");
    };
    double tPrev = tOf(pendingAlong.prev);
    double tNext = tOf(pendingAlong.next);

    // Interpolate between the previous and next t values
    double localT = intrinsicPoint.tEdge;
    double thisT = (1. - localT) * tPrev + (localT)*tNext;

    newPositionOnInput = SurfacePoint(origEdge, thisT);
    Halfedge first = tNext > tPrev ? pendingAlong.front : pendingAlong.back;
    inputTraceHe = first.twin();
    outgoingVec = Vector2{1., 0.};
  } else {
    // Normal case: trace an edge inward, use the result to resolve position and tangent basis
    // std::cout << "tracing to resolve new vertex" << std::endl;
    TraceOptions options;

    TraceGeodesicResult inputTraceResult =
        traceGeodesic(inputGeom, vertexLocations[inputTraceHe.vertex()], halfedgeVector(inputTraceHe), options);
    // std::cout << " --> done tracing to resolve new vertex" << std::endl;
    // snapEndToEdgeIfClose(inputTraceResult); TODO
    newPositionOnInput = inputTraceResult.endPoint;
    outgoingVec = -inputTraceResult.endingDir;
  }

  // Set the location of our newly inserted vertex
  vertexLocations[newV] = newPositionOnInput;

  // Align the new vertex's tangent space to that of the input mesh.
  double incomingAngle = standardizeAngle(newV, outgoingVec.arg());
  if (!inputTraceHe.isInterior()) {
    incomingAngle = 0;
  }

  signpostAngle[inputTraceHe.twin()] = incomingAngle;
  // halfedgeVectorsInVertex[inputTraceHe.twin()] = outgoingVec.normalize() * edgeLengths[inputTraceHe.edge()];
  halfedgeVectorsInVertex[inputTraceHe.twin()] = halfedgeVector(inputTraceHe.twin());

  // Custom loop to orbit CCW from InputTraceHe
  Halfedge firstHe = inputTraceHe.twin();
  Halfedge currHe = firstHe.next().next().twin();
  do {
    updateAngleFromCWNeighor(currHe);
    if (!currHe.isInterior()) break;
    currHe = currHe.next().next().twin();
  } while (currHe != firstHe);
}

void FixedSignpost::constructCommonSubdivision() {

  // FIX 9: no compress (handles held by the caller stay valid)

  // Do all the tracing
  EdgeData<std::vector<SurfacePoint>> traces = traceAllIntrinsicEdgesAlongInput();

  // Create the new common subdivision object
  commonSubdivision.reset(new CommonSubdivision(inputMesh, *intrinsicMesh));
  CommonSubdivision& cs = *commonSubdivision;

  // Construct CommonSubdivisionPoints corresponding to shared vertices
  VertexData<CommonSubdivisionPoint*> aVtx(inputMesh);
  VertexData<CommonSubdivisionPoint*> bVtx(*intrinsicMesh);

  for (Vertex vB : intrinsicMesh->vertices()) { // FIX 9: live vertices
    SurfacePoint pA = vertexLocations[vB];

    switch (pA.type) {
    case SurfacePointType::Vertex: {
      Vertex vA = pA.vertex;

      cs.subdivisionPoints.push_back(
          CommonSubdivisionPoint{CSIntersectionType::VERTEX_VERTEX, pA, SurfacePoint(vB), true});

      aVtx[vA] = &cs.subdivisionPoints[cs.subdivisionPoints.size() - 1];
      break;
    }
    case SurfacePointType::Edge:
      cs.subdivisionPoints.push_back(
          CommonSubdivisionPoint{CSIntersectionType::EDGE_VERTEX, pA, SurfacePoint(vB), true});

      // also add the point to the edge that it crosses
      cs.pointsAlongA[pA.edge].push_back(&cs.subdivisionPoints.back());

      break;
    case SurfacePointType::Face:
      cs.subdivisionPoints.push_back(
          CommonSubdivisionPoint{CSIntersectionType::FACE_VERTEX, pA, SurfacePoint(vB), true});
      break;
    }

    bVtx[vB] = &cs.subdivisionPoints.back();
  }

  // For any input mesh edges which got edge points along them above (aka there have been vertices along the edge), sort


  for (Edge e : intrinsicMesh->edges()) {
    std::vector<SurfacePoint>& edgeTrace = traces[e];

    // First point
    cs.pointsAlongB[e].push_back(bVtx[e.halfedge().tailVertex()]);

    if (edgeIsOriginal[e] || edgeTrace.size() == 2) {
      // For edges which are coincident, don't do anything right now. We will recover these points below.
    } else {
      // General case: record all intersections

      // We don't pass back these from the trace routine, so reconstruct them from the geometry
      std::vector<double> tVals = recoverTraceTValues(edgeTrace);

      for (size_t iP = 1; iP + 1 < edgeTrace.size(); iP++) {
        SurfacePoint& point = edgeTrace[iP];

        if (point.type != SurfacePointType::Edge) {
          throw std::runtime_error(
              "signpost common subdivision construction failure: edge traces should contain only edge crossings");
        }

        // Create new intersection records
        cs.subdivisionPoints.emplace_back();
        CommonSubdivisionPoint& csPoint = cs.subdivisionPoints.back();

        csPoint.posA = point;
        csPoint.posB = SurfacePoint(e, tVals[iP]);
        csPoint.intersectionType = CSIntersectionType::EDGE_TRANSVERSE;
        csPoint.orientation = false; // TODO not properly populated. We don't propagate this info.

        // Store the the pont along the intrinsic edge
        cs.pointsAlongB[e].push_back(&csPoint);

        // Also store them for the input mesh. These will be out of order now, but we will sort them below.
        cs.pointsAlongA[point.edge].push_back(&csPoint);
      }
    }

    // Last point
    cs.pointsAlongB[e].push_back(bVtx[e.halfedge().tipVertex()]);
  }

  // Get all the intersections right along the input mesh edges
  for (Edge e : inputMesh.edges()) {
    std::vector<CommonSubdivisionPoint*>& vec = cs.pointsAlongA[e];

    // Sort the existing points
    std::sort(vec.begin(), vec.end(), [](CommonSubdivisionPoint*& a, CommonSubdivisionPoint*& b) -> bool {
      return a->posA.tEdge < b->posA.tEdge;
    });

    // Prepend the first vertex point to the front
    CommonSubdivisionPoint* firstP = aVtx[e.halfedge().tailVertex()];
    vec.insert(vec.begin(), firstP);

    // Append the last vertex point to the back
    CommonSubdivisionPoint* lastP = aVtx[e.halfedge().tipVertex()];
    vec.push_back(lastP);

    // Walk along the edge, any time we see two consecutive vertex points, there must be a
    // parallel edge there.
    // FIX 9: every consecutive pair, the last included (geometry-central
    // stops before it, so it records no marker for an unsplit edge)
    for (size_t iP = 1; iP < vec.size(); iP++) {

      if (vec[iP - 1]->posB.type == SurfacePointType::Vertex && vec[iP]->posB.type == SurfacePointType::Vertex) {

        // Create a new edge-parallel intersection
        cs.subdivisionPoints.emplace_back();
        CommonSubdivisionPoint& csPoint = cs.subdivisionPoints.back();

        csPoint.posA = SurfacePoint(e, 0.5);
        csPoint.intersectionType = CSIntersectionType::EDGE_PARALLEL;
        csPoint.orientation = false; // TODO not properly populated. We don't propagate this info.

        // Find the matching edge on meshB
        // Note: I'm 90% sure that this is fine, and this search should always find exactly one matching edge.
        // The reasoning why is that the common subdivision is always a simplicial complex, and this segment is
        // and edge of the common subdivision, so it must be unique between its endpoints.
        // FIX 9: preferring the edge known to lie along this input edge
        bool found = false;
        for (Halfedge he : vec[iP - 1]->posB.vertex.outgoingHalfedges()) {
          if (he.tipVertex() == vec[iP]->posB.vertex && (!found || inputEdge[he.edge()] == (long long)e.getIndex())) {
            csPoint.posB = SurfacePoint(he.edge(), 0.5);
            found = true;
          }
        }
        GC_SAFETY_ASSERT(found, "could not align shared edges in common subdivision");

        // Add the new point to both lists
        // this list, meshA
        vec.insert(vec.begin() + iP, &csPoint);
        // meshB
        Edge meshBEdge = csPoint.posB.edge;
        GC_SAFETY_ASSERT(cs.pointsAlongB[meshBEdge].size() == 2, "should be exactly two points (endpoints)");
        cs.pointsAlongB[meshBEdge].insert(cs.pointsAlongB[meshBEdge].begin() + 1, &csPoint);
      }
    }
  }
}



// ======== copies of IntrinsicTriangulation::delaunayRefine

void FixedSignpost::delaunayRefine(double angleThreshDegrees, double circumradiusThresh,
                                            size_t maxInsertions) {

  // Relationship between angles and circumradius-to-edge
  double angleThreshRad = angleThreshDegrees * M_PI / 180.;
  double circumradiusEdgeRatioThresh = 1.0 / (2.0 * std::sin(angleThreshRad));

  // Build a function to test if a face violates the circumradius ratio condition
  auto needsCircumcenterRefinement = [&](Face f) {
    size_t nNeedle = 0;
    // for (Vertex v : f.adjacentVertices()) {
    //   if (vertexAngleSums[v] < M_PI / 3.) nNeedle++;
    // }
    // std::cout << "face check begin" << std::endl;
    for (Halfedge he : f.adjacentHalfedges()) {
      double angleSum = 0;
      Halfedge heCurr = he;
      // std::cout << "Loop 1 begin" << std::endl;
      do {
        angleSum += cornerAngle(heCurr.corner());
        heCurr = heCurr.next().next().twin();
      } while (heCurr != he && !isFixed(heCurr.edge()));
      // std::cout << "Loop 1 end" << std::endl;

      if (heCurr != he && !isFixed(he.edge())) {
        // std::cout << "Loop 2 begin" << std::endl;
        heCurr = he;
        do {
          heCurr = heCurr.twin().next();
          angleSum += cornerAngle(heCurr.corner());
        } while (!isFixed(heCurr.edge()));
        // std::cout << "Loop 2 end" << std::endl;
      }

      if (angleSum < M_PI / 3.) nNeedle++;
    }
    // std::cout << "face check end" << std::endl;
    if (nNeedle == 1) return false;

    Face inputFace = getParentFace(f);
    if (inputFace != Face()) {
      inputGeom.requireVertexAngleSums();
      for (Vertex v : inputFace.adjacentVertices()) {
        if (inputGeom.vertexAngleSums[v] < M_PI / 3.) {
          inputGeom.unrequireVertexAngleSums();
          return false;
        }
      }
      inputGeom.unrequireVertexAngleSums();
    }

    double c = faceCircumradius(f);
    double l = shortestEdge(f);

    bool needsRefinementLength = c > circumradiusThresh;

    // Explicit check allows us to skip degree one vertices (can't make those angles smaller!)
    bool needsRefinementAngle = false;
    for (Halfedge he : f.adjacentHalfedges()) {

      double baseAngle = cornerAngle(he.corner());
      if (baseAngle < angleThreshRad) {

        // If it's already a degree one vertex, nothing we can do here
        bool isDegreeOneVertex = he.next().next() == he.twin();
        if (isDegreeOneVertex) {
          continue;
        }

        // If it's a fixed corner, can't make it smaller
        if (isFixed(he.edge()) && isFixed(he.prevOrbitFace().edge())) {
          continue;
        }

        needsRefinementAngle = true;
      }
    }

    return needsRefinementAngle || needsRefinementLength;
  };

  // Call the general version
  delaunayRefine(needsCircumcenterRefinement, maxInsertions);
}


void FixedSignpost::delaunayRefine(const std::function<bool(Face)>& shouldRefine, size_t maxInsertions) {

  // Manages a check at the bottom to avoid infinite-looping when numerical baddness happens
  int recheckCount = 0;
  const int MAX_RECHECK_COUNT = 5;

  // Track statistics
  size_t nFlips = 0;
  size_t nInsertions = 0;

  // Initialize queue of (possibly) non-delaunay edges
  std::deque<Edge> delaunayCheckQueue;
  EdgeData<bool> inDelaunayQueue(mesh, false);
  for (Edge e : mesh.edges()) {
    delaunayCheckQueue.push_back(e);
    inDelaunayQueue[e] = true;
  }


  // Return a weight to use for sorting PQ. Usually sorts by biggest area, but also puts faces on boundary first with
  // weight inf.
  auto areaWeight = [&](Face f) {
    for (Edge e : f.adjacentEdges()) {
      if (isFixed(e)) return std::numeric_limits<double>::infinity();
    }
    return faceArea(f);
  };

  // Initialize queue of (possibly) circumradius-violating faces, processing the largest faces first (good heuristic)
  // FIX 7: ordered by keys truncated to 40 bits, then face, so faces of equal
  // area (the halves of a face split at an edge's midpoint) are taken in
  // index order whatever the rounding; the exact area is kept to detect
  // stale entries
  typedef std::tuple<double, double, Face, double> AreaFace;
  std::priority_queue<AreaFace, std::vector<AreaFace>, std::less<AreaFace>> circumradiusCheckQueue;
  auto entry = [&](Face f) {
    double A = faceArea(f);
    return std::make_tuple(truncatedKey(areaWeight(f)), truncatedKey(A), f, A);
  };
  for (Face f : mesh.faces()) {
    if (shouldRefine(f)) {
      circumradiusCheckQueue.push(entry(f));
    }
  }

  // Register a callback which checks the neighbors of an edge for further processing after a flip. It's useful to use a
  // callback, rather than just checking in the loop, because other internal subroutines might perform flips. In
  // particular, removeInsertedVertex() currently performs flips internally, which might trigger updates.
  auto checkNeighborsAfterFlip = [&](Edge e) {
    // std::cout << "  flipped edge " << e << std::endl;
    nFlips++;

    // Add neighboring faces, which might violate circumradius constraint
    std::vector<Face> neighFaces = {e.halfedge().face(), e.halfedge().twin().face()};
    for (Face nF : neighFaces) {
      if (shouldRefine(nF)) {
        circumradiusCheckQueue.push(entry(nF));
      }
    }

    // Add neighbors to queue, as they may need flipping now
    Halfedge he = e.halfedge();
    Halfedge heN = he.next();
    Halfedge heT = he.twin();
    Halfedge heTN = heT.next();
    std::vector<Edge> neighEdges = {heN.edge(), heN.next().edge(), heTN.edge(), heTN.next().edge()};
    for (Edge nE : neighEdges) {
      if (!inDelaunayQueue[nE]) {
        delaunayCheckQueue.push_back(nE);
        inDelaunayQueue[nE] = true;
      }
    }
  };
  auto flipCallbackHandle = edgeFlipCallbackList.insert(std::end(edgeFlipCallbackList), checkNeighborsAfterFlip);

  // Flip the triangulation back to being Delaunay.
  // This helper is different from the member function flipToDelaunay() because it uses the carefully-maintained queue
  // above to only examine those faces which have changed; the member function always starts from scratch and costs at
  // least O(n).
  auto flipToDelaunayFromQueue = [&]() {
    while (!delaunayCheckQueue.empty()) {

      // Get the top element from the queue of possibily non-Delaunay edges
      Edge e = delaunayCheckQueue.front();
      delaunayCheckQueue.pop_front();
      if (e.isDead()) continue;
      inDelaunayQueue[e] = false;

      flipEdgeIfNotDelaunay(e);

      // Remember that up we registered a callback up above which checks neighbors for subsequent processing after a
      // flip.
    }
  };

  // Register a callback, which will be invoked to delete previously-inserted vertices whenever refinment splits an edge
  auto deleteNearbyVertices = [&](Edge e, Halfedge he1, Halfedge he2) {
    // radius of the diametral ball
    double ballRad = std::max(edgeLengths[he1.edge()], edgeLengths[he2.edge()]);
    Vertex newV = he1.vertex();

    // Flip to Delaunay, to ensure that the Dijkstra search below actually has a stretch factor of 2
    flipToDelaunayFromQueue();

    // Find all vertices within range.
    // Most properly, this should probably be a polyhedral geodesic ball search, but that creates a dependence on
    // polyhedral shortest paths which is bad for performance and robustness.
    //
    // Fortunately, on a Delaunay triangulation, the Dijkstra distance is at most 2x the geodesic distance (see
    // Intrinsic Triangulations Course, the underlying reference is Ge Xia 2013. "The Stretch Factor of the Delaunay
    // Triangulation Is Less than 1.998"). So instead, we delete all previously-inserted vertices within 2x the Dikstra
    // radius instead. This may delete some extra verts, but that does not effect convergence.
    std::unordered_map<Vertex, double> nearbyMap = vertexDijkstraDistanceWithinRadius(*this, newV, 2. * ballRad);
    // FIX 4: in order of distance (truncated as in FIX 7), then index (not
    // the map's order)
    std::vector<std::pair<double, size_t>> nearbyVerts;
    for (auto p : nearbyMap) nearbyVerts.push_back({truncatedKey(p.second), p.first.getIndex()});
    std::sort(nearbyVerts.begin(), nearbyVerts.end());

    // remove inserted vertices
    for (auto p : nearbyVerts) {
      Vertex v = mesh.vertex(p.second);
      if (v != newV && !isOnFixedEdge(v) && vertexLocations[v].type != SurfacePointType::Vertex) {
        Face fReplace = removeInsertedVertex(v);

        if (fReplace != Face()) {

          // Add adjacent edges for Delaunay check
          for (Edge nE : fReplace.adjacentEdges()) {
            if (!inDelaunayQueue[nE]) {
              delaunayCheckQueue.push_back(nE);
              inDelaunayQueue[nE] = true;
            }
          }

          // Add face for refine check
          if (shouldRefine(fReplace)) {
            circumradiusCheckQueue.push(entry(fReplace));
          }
        }
      }
    }
  };

  // Add our new callback at the end, so it gets invoked after any user-defined callbacks which ought to get called
  // right after the split before we mess with the mesh.
  auto splitCallbackHandle = edgeSplitCallbackList.insert(std::end(edgeSplitCallbackList), deleteNearbyVertices);

  // === Outer iteration: flip and insert until we have a mesh that satisfies both angle and circumradius goals
  do {

    // == First, flip to delaunay
    flipToDelaunayFromQueue();

    // == Second, insert one circumcenter

    // If we've already inserted the max number of points, call it a day
    if (maxInsertions != INVALID_IND && nInsertions == maxInsertions) {
      break;
    }

    // Try to insert just one circumcenter
    if (!circumradiusCheckQueue.empty()) {

      // Get the biggest face
      Face f = std::get<2>(circumradiusCheckQueue.top());
      double A = std::get<3>(circumradiusCheckQueue.top());
      circumradiusCheckQueue.pop();
      if (f.isDead()) continue;

      // Two things might have changed that would cause us to skip this entry:
      //   -If the area has changed since this face was inserted in to the queue, skip it. Note that we don't need to
      //    re-add it, because it must have been placed in the queue when its area was changed
      //   - This face might have been flipped to no longer violate constraint
      if (A == faceArea(f) && shouldRefine(f)) {

        Vertex newVert = insertCircumcenter(f);
        if (newVert == Vertex()) {
          // vertex insertion failed (probably due to a tracing error)
          continue;
        }
        nInsertions++;

        // Mark everything in the 1-ring as possibly non-Delaunay and possibly violating the circumradius constraint
        for (Face nF : newVert.adjacentFaces()) {

          // Check circumradius constraint
          if (shouldRefine(nF)) {
            circumradiusCheckQueue.push(entry(nF));
          }

          // Check delaunay constraint
          for (Edge nE : nF.adjacentEdges()) {
            if (!inDelaunayQueue[nE]) {
              delaunayCheckQueue.push_back(nE);
              inDelaunayQueue[nE] = true;
            }
          }
        }
      }

      continue;
    }

    // If the circumradius queue is empty, make sure we didn't miss anything (can happen rarely due to numerics)
    // (but don't do this more than a few times, to avoid getting stuck in an infinite loop when numerical ultra-badness
    // happens)
    if (recheckCount < MAX_RECHECK_COUNT) {
      recheckCount++;
      bool anyFound = false;
      if (delaunayCheckQueue.empty() && circumradiusCheckQueue.empty()) {
        for (Face f : mesh.faces()) {
          if (shouldRefine(f)) {
            circumradiusCheckQueue.push(entry(f));
            anyFound = true;
          }
        }
        for (Edge e : mesh.edges()) {
          if (!isDelaunay(e)) {
            delaunayCheckQueue.push_back(e);
            inDelaunayQueue[e] = true;
            anyFound = true;
          }
        }
      }

      if (!anyFound) {
        // makes sure we don't recheck multiple times in a row
        break;
      }
    }

  } while (!delaunayCheckQueue.empty() || !circumradiusCheckQueue.empty() || recheckCount < MAX_RECHECK_COUNT);

  // Cleanup work: recompute any geometric data, and remove the special callbacks we added
  refreshQuantities();
  edgeSplitCallbackList.erase(splitCallbackHandle);
  edgeFlipCallbackList.erase(flipCallbackHandle);
}



} // namespace surface
} // namespace geometrycentral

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
    in.geom.reset(new EdgeLengthGeometry(*in.mesh, pg->edgeLengths));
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
