// Reference values for
// tests/test_integer_coordinates_intrinsic_triangulation.mojo and
// tests/test_transfer_functions.mojo: geometry-central's integer coordinates
// intrinsic triangulation, its common subdivision, and transfers through it on
// a few meshes. Build and run with `pixi run -e ref ref-data
// integer_coordinates_intrinsic_triangulation` (from the repository root, which
// has tests/meshes/).
//
// The input geometry is an EdgeLengthGeometry of each mesh's edge lengths
// (written below as bit patterns), as in the port.
//
// geometry-central's integer coordinates triangulation is wrong in places
// (see mogeometry/surface/integer_coordinates_intrinsic_triangulation.mojo's
// doc string), so this driver records a copy of its code (FixedInteger below:
// its integer_coordinates_intrinsic_triangulation.{h,cpp}) with the port's
// corrections, marked FIX:
//
//   I1. a vertex inserted on a boundary edge gets the angle sum pi
//       (geometry-central: 2 pi);
//   I2. a crossing of an input edge is placed along the whole input edge,
//       between the ends of the stretch it is on (geometry-central uses its
//       place along the stretch, and asserts that the stretch starts at an
//       input vertex, which fails once a vertex inserted on an input edge has
//       lost an edge along it);
//   I3. the common subdivision is built without compressing the mesh;
//   I4. splitting from a boundary edge's exterior halfedge splits from its
//       interior one;
//   I5. following an input edge through a vertex on it looks at every corner
//       (geometry-central throws at the first that is not the one);
//   I6. finding an input halfedge around a boundary vertex stops at the
//       boundary;
//   I7. the quantities are recomputed after the lengths are mollified;
//
// and the fixes it shares with the signpost driver: the tracer's (FIX 5),
// refinement's order (FIX 4 and 7), and circumcenters on an edge (FIX 11; see
// that driver).
//
// The driver checks that geometry-central's own flipToDelaunay equals the
// copy's bit for bit.
//
// Output, one record per mesh: `mesh NAME`, `faces F` (F lines `3 A B C`),
// `lengths E ...` (bit patterns), then queries `query NAME` ... `done`, then
// `end`. A state of the triangulation (dead elements skipped, raw indices):
//
//   state V E F H
//   v I POINT                 (each vertex's location on the input)
//   e I TAIL TIP LENGTH N     (each edge: its halfedge's ends, length, normal
//                              coordinate)
//   f I A B C
//   h I ROUNDABOUT            (if H > 0)
//
// A POINT is `v I`, `e I T`, or `f I B0 B1 B2` (doubles as bit patterns); a
// path is `path K POINT...`. A common subdivision:
//
//   cs P                      (then P lines `p TYPE POINT_A POINT_B ORIENT`)
//   a E K ID...               (the points along each input edge)
//   b E K ID...               (along each edge of the triangulation)
//   counts V E F
//   csmesh V F                (the triangulated mesh: V lines `mv I POINT_ID`,
//   mv I ID                    F lines `mf A B C FACE_A FACE_B`)
//   mf A B C FA FB
//
// Queries (refinement on all but bob_small; its variants on the grid and the
// torus): `transfer` (after delaunayRefine: the input's `positions`, then
// geometry-central's AttributeTransfer of f = sin(2x) + yz from the input and
// of g = cos(3y) + x, sampled at the triangulation's vertices, back, each way,
// and the L2 ones again with the mass matrix from the positions); `init`;
// `delaunay` (state, min_angle, delaunay, each input edge
// traced along the triangulation, `equivalent` points of the triangulation
// on the input, the subdivision); `insert` (a script of `op` lines, then the
// state and the subdivision); `refine*` (`params ANGLE RADIUS MAX`, the
// `marked_input` edges if any, the state without roundabouts, min_angle,
// delaunay, `parents`, `marked`, and the subdivision: its points and the
// points along the edges for `refine`, its counts only for the variants).

#include "geometrycentral/surface/barycentric_coordinate_helpers.h"
#include "geometrycentral/surface/common_subdivision.h"
#include "geometrycentral/surface/edge_length_geometry.h"
#include "geometrycentral/surface/integer_coordinates_intrinsic_triangulation.h"
#include "geometrycentral/surface/intrinsic_mollification.h"
#include "geometrycentral/surface/intrinsic_triangulation.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/mesh_graph_algorithms.h"
#include "geometrycentral/surface/meshio.h"
#include "geometrycentral/surface/normal_coordinates.h"
#include "geometrycentral/surface/surface_mesh_factories.h"
#include "geometrycentral/surface/trace_geodesic.h"
#include "geometrycentral/surface/transfer_functions.h"
#include "geometrycentral/surface/vertex_position_geometry.h"
#include "geometrycentral/utilities/elementary_geometry.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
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



// FIX 7: a queue key: a non-negative double with its 20 low mantissa bits
// cleared (relative granularity 2^-32), so values equal but for rounding
// compare equal
static inline double truncatedKey(double x) {
  uint64_t b;
  std::memcpy(&b, &x, 8);
  b &= ~uint64_t(0xFFFFF); // FIX 7: 32 bits
  std::memcpy(&x, &b, 8);
  return x;
}

// ======== FixedInteger: geometry-central's code, with the FIXes




class FixedInteger : public IntrinsicTriangulation {

public:
  // Construct an intrinsic triangulation which sits atop this input mesh.
  // Initially, the input triangulation will just be a copy of the input mesh.
  FixedInteger(ManifoldSurfaceMesh& mesh, IntrinsicGeometryInterface& inputGeom,
                                           double mollifyEPS = 1e-5);

  // ======================================================
  //                   Core Members
  // ======================================================

  // The actual normal coordinates (and roundabouts) encoding the triangulation. These normal coordinates are defined on
  // top of the _intrinsic_ mesh---for each intrinsic edge, the encode how many original edges cross it.
  NormalCoordinates normalCoordinates;

  // ======================================================
  // ======== Queries & Accessors
  // ======================================================

  // See intrinsic_triangulation.h for docs.

  SurfacePoint equivalentPointOnIntrinsic(const SurfacePoint& pointOnInput) override;

  SurfacePoint equivalentPointOnInput(const SurfacePoint& pointOnIntrinsic) override;

  EdgeData<std::vector<SurfacePoint>> traceAllIntrinsicEdgesAlongInput() override;
  std::vector<SurfacePoint> traceIntrinsicHalfedgeAlongInput(Halfedge intrinsicHe) override;

  EdgeData<std::vector<SurfacePoint>> traceAllInputEdgesAlongIntrinsic() override;
  std::vector<SurfacePoint> traceInputHalfedgeAlongIntrinsic(Halfedge inputHe) override;

  bool checkEdgeOriginal(Edge e) const override;

  // ======================================================
  // ======== Low-Level Mutators
  // ======================================================

  // See intrinsic_triangulation.h for docs.

  bool flipEdgeIfNotDelaunay(Edge e) override;

  bool flipEdgeIfPossible(Edge e) override;

  Vertex insertVertex(SurfacePoint newPositionOnIntrinsic) override;

  Face removeInsertedVertex(Vertex v) override;

  Halfedge splitEdge(Halfedge he, double tSplit) override;
  Vertex insertCircumcenter(Face f); // FIX 11

  // copies of IntrinsicTriangulation::delaunayRefine (FIX 4 and 7 inside)
  void delaunayRefine(double angleThreshDegrees = 25.,
                      double circumradiusThresh = std::numeric_limits<double>::infinity(),
                      size_t maxInsertions = INVALID_IND);
  void delaunayRefine(const std::function<bool(Face)>& shouldRefine, size_t maxInsertions = INVALID_IND);

  // Check if an edge can be flipped geometrically, as defined by the (relative) signed areas of the resulting
  // triangles; positive values mean flippable.
  double checkFlip(Edge e);

  // Insert circumcenter or split segment
  Vertex insertCircumcenterOrSplitSegment(Face f, bool verbose = false);

  Vertex splitFace(Face f, Vector3 bary, bool verbose = false);
  Vertex splitEdge(Edge e, double bary, bool verbose = false);
  Halfedge splitInteriorEdge(Halfedge he, double bary, bool verbose = false);
  Halfedge splitBoundaryEdge(Halfedge he, double bary, bool verbose = false);

  // Move a vertex `v` in direction `vec`, represented as a vector in the
  // vertex's tangent space.
  Vertex moveVertex(Vertex v, Vector2 vec);

  // Assumes intrinsicEdgeLengths is up to date
  void updateCornerAngle(Corner c);

  // Assumes cornerAngles, vertexAngleSums exist and are up to date
  void updateHalfedgeVectorsInVertex(Vertex v);

  // ======================================================
  //                Low-Level Queries
  // ======================================================

  // Takes in a halfedge of the intrinsic mesh whose edge's normal coordinate
  // is negative (meaning that it lies along an edge of the input mesh) and
  // returns the halfedge in the input mesh pointing in the same direction
  // e.vertex() must live in both meshes
  Halfedge getSharedInputEdge(Halfedge e) const;

  // Takes in an intrinsic point, represented as an intrinsic face and barycentric coordinate,
  // and computes the corresponding point on the input mesh, as well as the normal coordinates of
  // the edges connecting this new point to f's vertices.
  std::pair<SurfacePoint, std::array<int, 3>> computeFaceSplitData(Face f, Vector3 bary, bool verbose = false);

  // Computes the corresponding point on the input mesh, as well as which segment the point belongs to.
  // The segment is specified by an integer 0 <= segmentIndex <= normalCoordinates[he.edge()]
  std::pair<SurfacePoint, size_t> computeEdgeSplitData(Halfedge he, double tBary);

  // Compute the number of vertices in the common subdivision
  // i.e. intrinsicMesh->nVertices() plus the sum of the normal coordinates
  size_t nSubdividedVertices() const;

  // HACK: represents arcs parallel to a mesh edge with a single pair {-n,
  // he} where n is the number of arcs parallel to he.edge() Trace an edge
  // of the input mesh over the intrinsic triangulation
  NormalCoordinatesCompoundCurve traceInputEdge(Edge e, bool verbose = false) const;
  NormalCoordinatesCompoundCurve traceInputHalfedge(Halfedge inputHe, bool verbose = false) const;

  std::pair<bool, NormalCoordinatesCurve> traceNextCurve(const NormalCoordinatesCurve& oldCurve,
                                                         bool verbose = false) const;

  // Inverse to traceInputEdge
  Halfedge identifyInputEdge(const NormalCoordinatesCurve& path, bool verbose = false) const;

  // Identify shared halfedge, throw exception if halfedge is not shared
  // (i.e. edgeCoords[he.edge()] must be negative)
  Halfedge identifyInputEdge(Halfedge he) const;

  std::array<Vector2, 3> vertexCoordinatesInFace(Face face) const;

  // FIX I2 helpers: a stretch of an input edge between vertices of the
  // triangulation, placed along the whole input edge
  Vertex curveStart(const NormalCoordinatesCurve& c) const;
  Vertex curveEnd(const NormalCoordinatesCurve& c) const;
  double tOnEdge(Edge e, const SurfacePoint& p) const;
  Halfedge curveInputHalfedge(const NormalCoordinatesCurve& c) const;
  SurfacePoint pointOnInput(const NormalCoordinatesCurve& c, double t) const;

  void setFixedEdges(const EdgeData<bool>& fixedEdges);

  // If f is entirely contained in some face of the input mesh, return that
  // face Otherwise return Face()
  Face getParentFace(Face f) const;

public:
  // Implementation details

  // Construct the common subdivision for the current triangulation.
  void constructCommonSubdivision() override;
};






// helper functions
namespace fixint {
template <typename T>
inline T positivePart(const T& t) {
  return fmax(t, 0.);
}

template <typename T>
inline T negativePart(const T& t) {
  return fmin(t, 0.);
}

inline Vertex src(Edge e) { return e.halfedge().vertex(); }
inline Vertex dst(Edge e) { return e.halfedge().next().vertex(); }

template <typename T>
std::array<T, 3> rotate(const std::array<T, 3>& data) {
  return {data[1], data[2], data[0]};
}

inline Vector3 rotate(const Vector3& v) { return {v.y, v.z, v.x}; }

} // namespace fixint
using namespace fixint;

FixedInteger::FixedInteger(
    ManifoldSurfaceMesh& mesh_, IntrinsicGeometryInterface& inputGeom_, double mollifyEPS)
    : IntrinsicTriangulation(mesh_, inputGeom_), normalCoordinates(*intrinsicMesh) {

  normalCoordinates.setCurvesFromEdges(*intrinsicMesh);

  // TODO document/expose this somehow, rather than just doing it silently
  if (mollifyEPS > 0) {
    mollifyIntrinsic(*intrinsicMesh, edgeLengths, mollifyEPS);
    refreshQuantities(); // FIX I7: the quantities from the mollified lengths
  }

  vertexLocations = VertexData<SurfacePoint>(*intrinsicMesh);
  for (size_t iV = 0; iV < intrinsicMesh->nVertices(); iV++) {
    Vertex vIntrinsic = intrinsicMesh->vertex(iV);
    Vertex vInput = inputMesh.vertex(iV);
    vertexLocations[vIntrinsic] = vInput;
  }
}

// ======================================================
//                 Queries & Accesses
// ======================================================

// FIX 11: geometry-central's IntrinsicTriangulation::insertCircumcenter, but a
// circumcenter on an edge of its face (a right triangle's, on its
// hypotenuse; within 1e-9 in barycentric coordinates) is inserted on that
// edge (geometry-central inserts it in the
// face, making a triangle of no area, whose layout by Heron's formula is then
// off by sqrt(eps) of its size)
Vertex FixedInteger::insertCircumcenter(Face f) {
  Halfedge he0 = f.halfedge();
  double a = edgeLengths[he0.next().edge()];
  double b = edgeLengths[he0.next().next().edge()];
  double c = edgeLengths[he0.edge()];
  double a2 = a * a;
  double b2 = b * b;
  double c2 = c * c;
  Vector3 circumcenterLoc = {a2 * (b2 + c2 - a2), b2 * (c2 + a2 - b2), c2 * (a2 + b2 - c2)};
  circumcenterLoc = normalizeBarycentric(circumcenterLoc);
  Vector3 barycenter = Vector3::constant(1. / 3.);
  Vector3 vecToCircumcenter = circumcenterLoc - barycenter;
  TraceOptions options;
  if (markedEdges.size() > 0) {
    options.barrierEdges = &markedEdges;
  }
  TraceGeodesicResult intrinsicTraceResult = traceGeodesic(*this, f, barycenter, vecToCircumcenter, options);
  SurfacePoint p = intrinsicTraceResult.endPoint;
  if (p.type == SurfacePointType::Edge) {
    p.tEdge = 0.5;
  } else if (p.type == SurfacePointType::Face) {
    Halfedge h = p.face.halfedge();
    Halfedge hs[3] = {h, h.next(), h.next().next()};
    int k = 0;
    if (p.faceCoords[1] < p.faceCoords[k]) k = 1;
    if (p.faceCoords[2] < p.faceCoords[k]) k = 2;
    if (p.faceCoords[k] < 1e-9) {
      double ca = p.faceCoords[(k + 1) % 3], cc = p.faceCoords[(k + 2) % 3];
      Halfedge he = hs[(k + 1) % 3];
      double t = cc / (ca + cc);
      p = he == he.edge().halfedge() ? SurfacePoint(he.edge(), t) : SurfacePoint(he.edge(), 1. - t);
    }
  }
  return insertVertex(p);
}

EdgeData<std::vector<SurfacePoint>> FixedInteger::traceAllIntrinsicEdgesAlongInput() {

  CommonSubdivision& cs = getCommonSubdivision();

  EdgeData<std::vector<SurfacePoint>> tracedEdges(*intrinsicMesh);
  for (Edge eB : intrinsicMesh->edges()) {
    for (CommonSubdivisionPoint* pt : cs.pointsAlongB[eB]) {
      if (pt->intersectionType != CSIntersectionType::EDGE_PARALLEL) tracedEdges[eB].push_back(pt->posA);
    }
  }

  return tracedEdges;
}

std::vector<SurfacePoint>
FixedInteger::traceIntrinsicHalfedgeAlongInput(Halfedge intrinsicHe) {
  CommonSubdivision& cs = getCommonSubdivision();

  std::vector<SurfacePoint> trajectory;
  if (intrinsicHe == intrinsicHe.edge().halfedge()) {
    // Halfedge points in same direction as edge, so points are already in correct order
    for (CommonSubdivisionPoint* pt : cs.pointsAlongB[intrinsicHe.edge()]) {
      if (pt->intersectionType != CSIntersectionType::EDGE_PARALLEL) trajectory.push_back(pt->posA);
    }
  } else {
    // Halfedge points in opposite direction as edge, so order must be reversed
    const std::vector<CommonSubdivisionPoint*>& pts = cs.pointsAlongB[intrinsicHe.edge()];
    for (auto rit = pts.rbegin(); rit != pts.rend(); ++rit) { // loop backwards
      if ((*rit)->intersectionType != CSIntersectionType::EDGE_PARALLEL) trajectory.push_back((*rit)->posA);
    }
  }

  return trajectory;
}

EdgeData<std::vector<SurfacePoint>> FixedInteger::traceAllInputEdgesAlongIntrinsic() {
  // Might as well compute full common subdivision
  CommonSubdivision& cs = getCommonSubdivision();

  EdgeData<std::vector<SurfacePoint>> tracedEdges(inputMesh);
  for (Edge eA : inputMesh.edges()) {
    for (CommonSubdivisionPoint* pt : cs.pointsAlongA[eA]) {
      if (pt->intersectionType != CSIntersectionType::EDGE_PARALLEL) tracedEdges[eA].push_back(pt->posB);
    }
  }
  return tracedEdges;
}

std::vector<SurfacePoint> FixedInteger::traceInputHalfedgeAlongIntrinsic(Halfedge inputHe) {
  if (commonSubdivision) {
    // If the common subdivision has already been computed, just read off values

    CommonSubdivision& cs = getCommonSubdivision();

    std::vector<SurfacePoint> trajectory;
    if (inputHe == inputHe.edge().halfedge()) {
      // Halfedge points in same direction as edge, so points are already in correct order
      for (CommonSubdivisionPoint* pt : cs.pointsAlongA[inputHe.edge()]) {
        if (pt->intersectionType != CSIntersectionType::EDGE_PARALLEL) trajectory.push_back(pt->posB);
      }
    } else {
      // Halfedge points in opposite direction as edge, so order must be reversed
      const std::vector<CommonSubdivisionPoint*>& pts = cs.pointsAlongA[inputHe.edge()];
      for (auto rit = pts.rbegin(); rit != pts.rend(); ++rit) { // loop backwards
        if ((*rit)->intersectionType != CSIntersectionType::EDGE_PARALLEL) trajectory.push_back((*rit)->posB);
      }
    }

    return trajectory;

  } else {
    // Otherwise do the tracing manually
    std::vector<SurfacePoint> trajectory;

    NormalCoordinatesCompoundCurve ncCurves = traceInputHalfedge(inputHe);

    for (size_t iC = 0; iC < ncCurves.components.size(); iC++) {
      const NormalCoordinatesCurve& curve = ncCurves.components[iC];
      if (iC == 0) {
        // Assumes that the vertices of inputMesh all appear in intrinsicMesh with the same indices
        Vertex intrinsicTail = intrinsicMesh->vertex(inputHe.tailVertex().getIndex());
        trajectory.push_back(SurfacePoint(intrinsicTail));
      }


      auto& path = curve.crossings;
      if (path.size() == 1 && std::get<0>(path[0]) < 0) { // shared edge
        Halfedge heB = std::get<1>(path[0]);
        trajectory.push_back(SurfacePoint(heB.tipVertex()));
      } else { // transverse crossings
        std::vector<std::pair<SurfacePoint, double>> geodesicPath =
            generateFullSingleGeodesicGeometry(*intrinsicMesh, *this, curve);

        Halfedge hB;
        for (size_t iC = 0; iC < path.size(); ++iC) {
          hB = std::get<1>(path[iC]);
          // geodesicPath stores the start and end point, which
          // path doesn't do, so we offset by 1 here
          SurfacePoint ptB = std::get<0>(geodesicPath[iC + 1]);
          trajectory.push_back(ptB);
        }

        Vertex bDst = hB.twin().next().tipVertex();
        trajectory.push_back(SurfacePoint(bDst));
      }
    }

    return trajectory;
  }
}

SurfacePoint FixedInteger::equivalentPointOnIntrinsic(const SurfacePoint& pointOnInput) {
  // TODO
  throw std::runtime_error("equivalentPointOnIntrinsic not implemented");
  return SurfacePoint(Vertex());
}

SurfacePoint FixedInteger::equivalentPointOnInput(const SurfacePoint& pointOnIntrinsic) {
  switch (pointOnIntrinsic.type) {
  case SurfacePointType::Vertex:
    return vertexLocations[pointOnIntrinsic.vertex];
  case SurfacePointType::Edge: {
    return computeEdgeSplitData(pointOnIntrinsic.edge.halfedge(), pointOnIntrinsic.tEdge).first;
  }
  case SurfacePointType::Face:
    return computeFaceSplitData(pointOnIntrinsic.face, pointOnIntrinsic.faceCoords).first;
  }
  return SurfacePoint(); // unreachable
}

bool FixedInteger::checkEdgeOriginal(Edge e) const { return normalCoordinates[e] == -1; }

void FixedInteger::constructCommonSubdivision() {

  // FIX I3: no compress (handles held by the caller stay valid)

  // Create the new common subdivision object
  commonSubdivision.reset(new CommonSubdivision(inputMesh, *intrinsicMesh));
  CommonSubdivision& cs = *commonSubdivision;

  // Construct CommonSubdivisionPoints corresponding to shared vertices
  VertexData<CommonSubdivisionPoint*> aVtx(inputMesh);
  VertexData<CommonSubdivisionPoint*> bVtx(*intrinsicMesh);

  for (Vertex vB : intrinsicMesh->vertices()) { // FIX I3: live vertices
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
      break;
    case SurfacePointType::Face:
      cs.subdivisionPoints.push_back(
          CommonSubdivisionPoint{CSIntersectionType::FACE_VERTEX, pA, SurfacePoint(vB), true});
      break;
    }

    bVtx[vB] = &cs.subdivisionPoints.back();
  }

  // Allocate space for points along B's edges, and also fill in the endpoints
  // of B's edges
  // Note that for shared edges, we will actually need 3 entries instead of 2
  // (due to a HACK), but we'll fix that later
  for (Edge eB : intrinsicMesh->edges()) {
    int n = positivePart(normalCoordinates[eB]);
    cs.pointsAlongB[eB].resize(n + 2);
    cs.pointsAlongB[eB][0] = bVtx[src(eB)];
    cs.pointsAlongB[eB][n + 1] = bVtx[dst(eB)];
  }

  // Trace the edges of mesh A (inputMesh) over mesh B (intrinsicMesh)
  for (Edge eA : inputMesh.edges()) {
    NormalCoordinatesCompoundCurve compoundPath = traceInputEdge(eA);

    for (size_t iC = 0; iC < compoundPath.components.size(); iC++) {

      const NormalCoordinatesCurve& curve = compoundPath.components[iC];
      bool first = iC == 0;

      auto& path = curve.crossings;

      if (path.size() == 1 && std::get<0>(path[0]) < 0) {

        // Shared edge
        Halfedge heB = std::get<1>(path[0]);
        Edge eB = heB.edge();
        bool positiveOrientation = heB == eB.halfedge();

        GC_SAFETY_ASSERT(normalCoordinates[eB] < 0,
                         "eB should have negative n, but has n = " + std::to_string(normalCoordinates[eB]));

        // make pointsAlongB[eB] one longer
        cs.pointsAlongB[eB].push_back(cs.pointsAlongB[eB][cs.pointsAlongB[eB].size() - 1]);

        // Construct intersection point, flagging it with barycentric
        // coordinate 0.5 to indicate that the edges are parallel
        cs.subdivisionPoints.push_back(CommonSubdivisionPoint{CSIntersectionType::EDGE_PARALLEL, SurfacePoint(eA, 0.5),
                                                              SurfacePoint(heB.edge(), 0.5), positiveOrientation});

        CommonSubdivisionPoint* crPt = &cs.subdivisionPoints[cs.subdivisionPoints.size() - 1];

        if (first) cs.pointsAlongA[eA].push_back(aVtx[src(eA)]);
        cs.pointsAlongA[eA].push_back(crPt);
        cs.pointsAlongA[eA].push_back(bVtx[heB.tipVertex()]); // the stretch's end (dst(eB) when oriented alike)

        cs.pointsAlongB[eB][1] = crPt;
      } else {
        // Indirect path

        // if (geodesic) { // Lay out geodesic
        // std::cout << path << std::endl;

        std::vector<std::pair<SurfacePoint, double>> geodesicPath =
            generateFullSingleGeodesicGeometry(*intrinsicMesh, *this, curve);
        // FIX I2: place the crossings along the whole input edge, between the
        // stretch's ends (geometry-central uses the place along the stretch)
        double t0 = tOnEdge(eA, vertexLocations[curveStart(curve)]);
        double t1 = tOnEdge(eA, vertexLocations[curveEnd(curve)]);

        if (first) cs.pointsAlongA[eA].push_back(aVtx[src(eA)]);

        Halfedge hB;
        for (size_t iC = 0; iC < path.size(); ++iC) {
          hB = std::get<1>(path[iC]);
          Edge eB = hB.edge();
          bool positiveOrientation = hB == eB.halfedge();

          // geodesicPath stores the start and end point, which
          // path doesn't do, so we offset by 1 here
          SurfacePoint ptB = std::get<0>(geodesicPath[iC + 1]);
          double tA = t0 + (t1 - t0) * std::get<1>(geodesicPath[iC + 1]); // FIX I2

          int iB = std::get<0>(path[iC]);
          if (!positiveOrientation) iB = positivePart(normalCoordinates[eB]) - iB - 1;

          cs.subdivisionPoints.push_back(CommonSubdivisionPoint{CSIntersectionType::EDGE_TRANSVERSE,
                                                                SurfacePoint(eA, tA), ptB, positiveOrientation});

          CommonSubdivisionPoint* crPt = &cs.subdivisionPoints[cs.subdivisionPoints.size() - 1];

          cs.pointsAlongA[eA].push_back(crPt);
          cs.pointsAlongB[eB][iB + 1] = crPt;
        }

        Vertex bDst = hB.twin().next().tipVertex();
        cs.pointsAlongA[eA].push_back(bVtx[bDst]);
        //
        /* Disabled option: space points evenly
         *
         * } else {

          //std::cout << "PATH" << endl;

          if (first) cs.pointsAlongA[eA].push_back(aVtx[src(eA)]);
          Halfedge hB;
          for (const std::pair<int, Halfedge>& pt : path) {
            hB = std::get<1>(pt);
            Edge eB = hB.edge();
            bool positiveOrientation = hB == eB.halfedge();

            int iB = std::get<0>(pt);
            if (!positiveOrientation) iB = positivePart(normalCoordinates[eB]) - iB - 1;

            double tB = (iB + 1) / (double)(positivePart(normalCoordinates[eB]) + 1);

            cs.subdivisionPoints.push_back(CommonSubdivisionPoint{CSIntersectionType::EDGE_TRANSVERSE,
                                                                  SurfacePoint(eA, 0.5), SurfacePoint(hB.edge(), tB),
                                                                  positiveOrientation});

            CommonSubdivisionPoint* crPt = &cs.subdivisionPoints[cs.subdivisionPoints.size() - 1];

            cs.pointsAlongA[eA].push_back(crPt);
            cs.pointsAlongB[eB][iB + 1] = crPt;
          }
          Vertex bDst = hB.twin().next().tipVertex();
          cs.pointsAlongA[eA].push_back(bVtx[bDst]);

          // Space out points on mesh A
          for (size_t iA = 1; iA + 1 < cs.pointsAlongA[eA].size(); iA++) {
            double tA = iA / (double)(cs.pointsAlongA[eA].size() - 1);
            cs.pointsAlongA[eA][iA]->posA.tEdge = tA;
          }
        }
        */
      }
    }
  }

  // Check that we've accounted for all promised crossings along B's edges
  for (Edge eB : intrinsicMesh->edges()) {
    for (const auto& p : cs.pointsAlongB[eB]) {
      if (!p) {
        std::cout << "Missed a crossing on edge " << eB << " which is supposed to have " << normalCoordinates[eB]
                  << std::endl;
        std::cout << "Endpoints " << vertexLocations[eB.halfedge().tailVertex()] << std::endl
                  << "\t->" << vertexLocations[eB.halfedge().tipVertex()] << std::endl;
        GC_SAFETY_ASSERT(p, "oops, missed a crossing");
      }
    }
    for (size_t iC = 1; iC + 1 < cs.pointsAlongB[eB].size(); ++iC) {
      if (cs.pointsAlongB[eB][iC]->intersectionType == CSIntersectionType::VERTEX_VERTEX) {
        std::cout << "Error at crossing " << iC << " of " << cs.pointsAlongB[eB].size() << " on edge " << eB
                  << std::endl;
        for (const auto& pt : cs.pointsAlongB[eB]) std::cout << "\t" << *pt << std::endl;
        throw std::runtime_error("encountered vertex intersection "
                                 "in the middle of an edge ?!");
      }
    }
  }
}

// ======================================================
//                Low-Level Mutators
// ======================================================

// If the edge is not Delaunay, flip it. Returns true if flipped.
// TODO
bool FixedInteger::flipEdgeIfNotDelaunay(Edge e) {
  // Can't flip
  if (isFixed(e)) return false;

  // Don't need to
  if (isDelaunay(e)) return false;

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
  auto nUpdate = normalCoordinates.computeFlippedData(e);
  bool flipped = intrinsicMesh->flip(e, false);

  // Might not have been flippable for connectivity reasons
  if (!flipped) {
    return false;
  }

  // Assign the new edge lengths
  // TODO project to satisfy triangle inequality?
  edgeLengths[e] = newLength;
  normalCoordinates.applyFlippedData(e, nUpdate);

  // === Update various quantities

  // depends on edgeLengths
  updateFaceBasis(e.halfedge().face());
  updateFaceBasis(e.halfedge().twin().face());

  std::array<Corner, 6> incidentCorners{
      e.halfedge().corner(),        e.halfedge().next().corner(),        e.halfedge().next().next().corner(),
      e.halfedge().twin().corner(), e.halfedge().twin().next().corner(), e.halfedge().twin().next().next().corner()};

  std::array<Vertex, 4> incidentVertices{e.halfedge().vertex(), e.halfedge().next().vertex(),
                                         e.halfedge().next().next().vertex(),
                                         e.halfedge().twin().next().next().vertex()};
  for (Vertex v : incidentVertices) {
    // depends on vertexAngleSums
    updateHalfedgeVectorsInVertex(v);
  }

  // Do callbacks
  triangulationChanged();
  invokeEdgeFlipCallbacks(e);

  return true;
}

// If the edge can be flipped, flip it (must be combinatorially flippable
// and inside a convex quad). Returns true if flipped.
// TODO
bool FixedInteger::flipEdgeIfPossible(Edge e) {
  // Can't flip
  if (isFixed(e)) return false;

  // Get geometric data
  Halfedge he = e.halfedge();
  std::array<Vector2, 4> layoutPositions = layoutDiamond(he);

  // Test if geometryically flippable flippable (both signed areas of new
  // triangles are positive)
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
  auto nUpdate = normalCoordinates.computeFlippedData(e);
  bool flipped = intrinsicMesh->flip(e, false);

  // Might not have been flippable for connectivity reasons
  if (!flipped) {
    return false;
  }

  // Assign the new edge lengths
  // TODO project to satisfy triangle inequality?
  edgeLengths[e] = newLength;
  normalCoordinates.applyFlippedData(e, nUpdate);

  // === Update various quantities

  // depends on edgeLengths
  updateFaceBasis(e.halfedge().face());
  updateFaceBasis(e.halfedge().twin().face());

  std::array<Corner, 6> incidentCorners{
      e.halfedge().corner(),        e.halfedge().next().corner(),        e.halfedge().next().next().corner(),
      e.halfedge().twin().corner(), e.halfedge().twin().next().corner(), e.halfedge().twin().next().next().corner()};

  std::array<Vertex, 4> incidentVertices{e.halfedge().vertex(), e.halfedge().next().vertex(),
                                         e.halfedge().next().next().vertex(),
                                         e.halfedge().twin().next().next().vertex()};
  for (Vertex v : incidentVertices) {
    // depends on vertexAngleSums
    updateHalfedgeVectorsInVertex(v);
  }


  // Do callbacks
  triangulationChanged();
  invokeEdgeFlipCallbacks(e);

  return true;
}


double FixedInteger::checkFlip(Edge e) {
  // Can't flip
  if (isFixed(e)) return std::numeric_limits<double>::infinity();

  // Check topologically flippable
  {
    Halfedge ha1 = e.halfedge();
    Halfedge ha2 = ha1.next();
    Halfedge ha3 = ha2.next();
    Halfedge hb1 = ha1.sibling();
    Halfedge hb2 = hb1.next();
    Halfedge hb3 = hb2.next();

    // incident on degree 1 vertex
    if (ha2 == hb1 || hb2 == ha1) {
      return std::numeric_limits<double>::infinity();
    }
  }

  // Get geometric data
  Halfedge he = e.halfedge();
  std::array<Vector2, 4> layoutPositions = layoutDiamond(he);

  // Test if geometryically flippable flippable (both signed areas of new
  // triangles are positive)
  double A1 = cross(layoutPositions[1] - layoutPositions[0], layoutPositions[3] - layoutPositions[0]);
  double A2 = cross(layoutPositions[3] - layoutPositions[2], layoutPositions[1] - layoutPositions[2]);
  double areaSum = (A1 + A2);

  return std::min(A1 / areaSum, A2 / areaSum);
}

Vertex FixedInteger::insertCircumcenterOrSplitSegment(Face f, bool verbose) {
  // === Circumcenter in barycentric coordinates

  Halfedge he0 = f.halfedge();
  double a = edgeLengths[he0.next().edge()];
  double b = edgeLengths[he0.next().next().edge()];
  double c = edgeLengths[he0.edge()];
  double a2 = a * a;
  double b2 = b * b;
  double c2 = c * c;
  Vector3 circumcenterLoc = {a2 * (b2 + c2 - a2), b2 * (c2 + a2 - b2), c2 * (a2 + b2 - c2)};
  circumcenterLoc = normalizeBarycentric(circumcenterLoc);

  // Trace from the barycenter (have to trace from somewhere)
  Vector3 barycenter = Vector3::constant(1. / 3.);
  Vector3 vecToCircumcenter = circumcenterLoc - barycenter;

  // === Trace the ray to find the location of the new point on the intrinsic
  // meshes

  // Data we need from the intrinsic trace
  TraceOptions options;
  if (markedEdges.size() > 0) {
    options.barrierEdges = &markedEdges;
  }
  TraceGeodesicResult intrinsicTraceResult = traceGeodesic(*this, f, barycenter, vecToCircumcenter, options);
  SurfacePoint newPositionOnIntrinsic = intrinsicTraceResult.endPoint;
  if (newPositionOnIntrinsic.type == SurfacePointType::Vertex && newPositionOnIntrinsic.vertex == Vertex()) {
    // tracing failed
    return Vertex();
  }

  // If the circumcenter is blocked by an edge, insert the midpoint of that
  // edge instead (which happens to be just what is needed for Chew's 2nd
  // algo).
  // TODO: also do this if we hit locked edges
  // TODO: delete inserted vertices inside the diametral circle?
  if (newPositionOnIntrinsic.type == SurfacePointType::Edge) {
    newPositionOnIntrinsic.tEdge = 0.5;
  }

  if (verbose) {
    std::cout << "insertion point: " << newPositionOnIntrinsic << std::endl;
  }

  // === Phase 3: Add the new vertex
  Vertex newV = insertVertex(newPositionOnIntrinsic);
  return newV;
}


// Assumes vertexAngleSums exist and are up to date
void FixedInteger::updateHalfedgeVectorsInVertex(Vertex v) {
  // stolen from intrinsic_geometry_interface.cpp

  auto cornerScaledAngle = [&](Corner c) -> double {
    if (c.vertex().isBoundary()) {
      double s = PI / vertexAngleSums[c.vertex()];
      return s * cornerAngle(c);
    } else {
      double s = 2.0 * PI / vertexAngleSums[c.vertex()];
      return s * cornerAngle(c);
    }
  };

  double coordSum = 0.0;

  // Custom loop to orbit CCW
  Halfedge firstHe = v.halfedge();
  Halfedge currHe = firstHe;
  do {
    halfedgeVectorsInVertex[currHe] = Vector2::fromAngle(coordSum) * edgeLengths[currHe.edge()];
    if (!currHe.isInterior()) break;
    coordSum += cornerScaledAngle(currHe.corner());
    currHe = currHe.next().next().twin();
  } while (currHe != firstHe);
}

// ======================================================
//                Low-Level Queries
// ======================================================


// Takes in a halfedge of the intrinsic mesh whose edge's normal coordinate
// is negative (meaning that it lies along an edge of the input mesh) and
// returns the halfedge in the input mesh pointing in the same direction
// e.vertex() must live in both meshes
Halfedge FixedInteger::getSharedInputEdge(Halfedge he) const {
  GC_SAFETY_ASSERT(vertexLocations[he.tailVertex()].type == SurfacePointType::Vertex,
                   "I can only identify edges which come out of shared vertices");

  int iE = normalCoordinates.roundabouts[he];
  while (iE < 0) iE += normalCoordinates.roundaboutDegrees[he.vertex()];

  Vertex inputVertex = vertexLocations[he.tailVertex()].vertex;
  Halfedge inputHe = inputVertex.halfedge();

  // step counterclockise iE times
  for (int i = 0; i < iE; i++) inputHe = inputHe.next().next().twin();

  return inputHe;
}

std::pair<SurfacePoint, std::array<int, 3>>
FixedInteger::computeFaceSplitData(Face f, Vector3 bary, bool verbose) {
  Face insertionFace;
  Vector3 insertionBary;
  std::array<int, 3> counts;

  if (normalCoordinates[f.halfedge().edge()] < 0 && normalCoordinates[f.halfedge().next().edge()] < 0 &&
      normalCoordinates[f.halfedge().next().next().edge()] < 0) {

    // Case 0a: face is empty, all edges shared
    // Note that this means all vertices must be shared
    //

    Halfedge inputHalfedge = identifyInputEdge(f.halfedge());
    insertionFace = inputHalfedge.face();
    insertionBary = bary;

    if (inputHalfedge == insertionFace.halfedge()) {
      // good!
    } else if (inputHalfedge == insertionFace.halfedge().next()) {
      insertionBary = rotate(rotate(insertionBary));
    } else if (inputHalfedge == insertionFace.halfedge().next().next()) {
      insertionBary = rotate(insertionBary);
    } else {
      throw std::runtime_error("Face " + std::to_string(insertionFace) + " is not triangular");
    }
    counts = {0, 0, 0};
  } else if (normalCoordinates[f.halfedge().edge()] <= 0 && normalCoordinates[f.halfedge().next().edge()] <= 0 &&
             normalCoordinates[f.halfedge().next().next().edge()] <= 0) {

    insertionFace = getParentFace(f);

    std::array<Vector3, 3> vertexBary;
    size_t iV = 0;
    for (Vertex v : f.adjacentVertices()) {
      vertexBary[iV] = vertexLocations[v].inFace(insertionFace).faceCoords;
      iV++;
    }

    insertionBary = bary.x * vertexBary[0] + bary.y * vertexBary[1] + bary.z * vertexBary[2];

    if (verbose) {
      for (Vertex v : f.adjacentVertices()) {
        std::cout << vertexLocations[v] << std::endl;
        std::cout << "\t" << vertexLocations[v].inFace(insertionFace) << std::endl;
      }
    }
    counts = {0, 0, 0};

  } else {
    // Populate the crossing locations for the edges of the triangle
    size_t iHe = 0;
    std::array<std::vector<NormalCoordinatesCurve>, 3> curves;
    std::array<std::vector<std::vector<std::pair<SurfacePoint, double>>>, 3> geodesics;
    std::array<std::vector<double>, 3> transverseCrossingTimes;
    std::array<std::vector<double>, 3> boundaryCrossings;
    std::array<std::vector<size_t>, 3> crossingID; // Where along the curve is the crossing with our halfedge he?
    for (Halfedge he : f.adjacentHalfedges()) {
      for (int ind = 0; ind < normalCoordinates[he.edge()]; ind++) {

        // Get the topological crossings for the curve
        NormalCoordinatesCurve crossings;
        int centerCrossInd;
        std::tie(crossings, centerCrossInd) = normalCoordinates.topologicalTraceBidirectional(he, ind);

        curves[iHe].push_back(crossings);
        geodesics[iHe].push_back(generateFullSingleGeodesicGeometry(*intrinsicMesh, *this, crossings));
        std::vector<std::pair<SurfacePoint, double>>& geodesic = geodesics[iHe].back();
        SurfacePoint& thisCross = geodesic[centerCrossInd + 1].first;
        double tCross = (he.edge().halfedge() == he) ? thisCross.tEdge : 1 - thisCross.tEdge;
        boundaryCrossings[iHe].push_back(tCross);
        transverseCrossingTimes[iHe].push_back(geodesic[centerCrossInd + 1].second);
        crossingID[iHe].push_back(centerCrossInd + 1);
      }
      iHe++;
    }

    // tStart = std::clock();

    // TODO apply some sanity policies, like that the crossings should be
    // correctly ordered

    counts = computeVertexInsertionCrossingCounts(bary, boundaryCrossings);

    // Find a halfedge bounding the region that our inserted vertex will
    // live inserted in
    std::array<Corner, 3> faceCorners{f.halfedge().corner(), f.halfedge().next().corner(),
                                      f.halfedge().next().next().corner()};

    auto heIndex = [](Halfedge he) -> int {
      if (he == he.face().halfedge()) {
        return 0;
      } else if (he == he.face().halfedge().next()) {
        return 1;
      } else {
        return 2;
      }
    };

    auto next = [](int i) { return (i + 1) % 3; };
    auto heBary = [&](Halfedge he, double t) -> Vector3 {
      int i = heIndex(he);
      int j = next(i);

      Vector3 bary = Vector3::zero();
      bary[i] = (1 - t);
      bary[j] = (t);

      return bary;
    };

    // Compute the intrinsic and input coordinates of a crossing
    // along a boundary halfedge of intrinsic face f.
    // If pos == 0, returns the intrinsic and input coordinates for the
    // vertex
    auto computeIntrinsicAndInputPoints = [&](Halfedge he, int pos) -> std::pair<Vector3, SurfacePoint> {
      if (pos == 0) {
        // source vertex
        return {heBary(he, 0), vertexLocations[he.vertex()]};
      } else if (pos == positivePart(normalCoordinates[he.edge()]) + 1) {
        // target vertex
        return {heBary(he, 1), vertexLocations[he.next().vertex()]};
      } else {
        // intermediate crossing
        double tInput = transverseCrossingTimes[heIndex(he)][pos - 1];
        double tIntrinsic = boundaryCrossings[heIndex(he)][pos - 1];
        return {heBary(he, tIntrinsic), pointOnInput(curves[heIndex(he)][pos - 1], tInput)}; // FIX I2
      }
    };

    // Identify 2 points in the input face and their corresponding positions
    // in the intrinsic face
    // TODO: pick 2 points to be spread out. We get numerical errors if the
    // chosen points are too close together

    // Identify as many points as possible on the input face and their
    // corresponding positions on the intrinsic face. In theory 2 suffice,
    // but using more improves stability

    Face inputFace;
    std::vector<std::pair<Vector3, SurfacePoint>> intrinsicInputPairs;
    bool foundRegion = false;

    // Used to print error messages later
    // size_t myCase = 0;

    // Case 1: in a corner, or just past a corner
    for (size_t iC = 0; iC < 3 && !foundRegion; iC++) {
      int cornerCoord = static_cast<int>(normalCoordinates.strictCornerCoord(faceCorners[iC]));

      if (cornerCoord < 1 || counts[iC] > cornerCoord) continue;

      if (verbose) std::cout << "Case I" << std::endl;
      // myCase = 1;

      bool justPast = (counts[iC] == static_cast<int>(normalCoordinates.strictCornerCoord(faceCorners[iC])));

      // new vertex is contained in corner iC
      // Bounding halfedge is the counts[iC]'th crossing along
      // corner.halfedge()

      Halfedge firstHedge = faceCorners[iC].halfedge();
      Halfedge secondHedge = firstHedge.next().next();

      // Grab "outside" halfedge
      int firstInputPointIndex = counts[iC];
      if (justPast) firstInputPointIndex -= 1;
      int secondInputPointIndex = normalCoordinates[secondHedge.edge()] - (firstInputPointIndex + 1);

      auto& inputHedgeCurve = curves[heIndex(firstHedge)][firstInputPointIndex];

      // Identify halfedge in input mesh
      // TODO: repeated effort in computeIntrinsicAndInputPoints
      // Have to take twin due to weird orientation conventions
      Halfedge inputHalfedge = curveInputHalfedge(inputHedgeCurve).twin(); // FIX I2

      if (justPast) { // flip orientation
        inputHalfedge = inputHalfedge.twin();
      }

      inputFace = inputHalfedge.face();

      intrinsicInputPairs.push_back(computeIntrinsicAndInputPoints(firstHedge, firstInputPointIndex + 1));
      intrinsicInputPairs.push_back(computeIntrinsicAndInputPoints(secondHedge, secondInputPointIndex + 1));

      if (justPast) {
        // If we're just past the end of a corner cell, add in the next
        // crossing along firstHedge and the previous crossing along
        // secondHedge
        // TODO: special case for central polygon?
        intrinsicInputPairs.push_back(computeIntrinsicAndInputPoints(firstHedge, firstInputPointIndex + 2));
        intrinsicInputPairs.push_back(computeIntrinsicAndInputPoints(secondHedge, secondInputPointIndex));
      } else {
        // If we're in a corner cell, add in the previous crossing along
        // firstHedge
        intrinsicInputPairs.push_back(computeIntrinsicAndInputPoints(firstHedge, firstInputPointIndex));

        // If the previous crossing along firstHedge wasn't a vertex,
        // we're in a quad and can also add the next crossing along
        // secondHedge
        if (firstInputPointIndex > 0) {
          intrinsicInputPairs.push_back(computeIntrinsicAndInputPoints(secondHedge, secondInputPointIndex + 2));
        }
      }

      for (size_t iP = 0; iP < intrinsicInputPairs.size(); iP++) {
        if (!checkAdjacent(intrinsicInputPairs[iP].second, SurfacePoint(inputFace, Vector3::zero()))) {
          std::cout << "Case: I, justPast: " << justPast << std::endl;
          std::cout << "\tfirstInputPointIndex: " << firstInputPointIndex << std::endl;
          std::cout << "\tsecondInputPointIndex: " << secondInputPointIndex << std::endl;
          std::cout << "\tpoint: " << intrinsicInputPairs[iP].second << std::endl;
          std::cout << "\tface: " << inputFace << std::endl;
          std::cout << "\tiP: " << iP << std::endl;
          for (size_t jP = 0; jP < intrinsicInputPairs.size(); jP++) {
            std::cout << "\t\t point " << jP << " : " << intrinsicInputPairs[jP].second << std::endl;
          }
        }
      }

      foundRegion = true;
    }

    // Case 2: in a corner whose corner coordinate is 0
    // Note that we must be in the fan configuration. Otherwise we would
    // also be one-past the final curve crossing some opposite corner
    for (int iC = 0; iC < 3 && !foundRegion; iC++) {
      if (counts[iC] != 0) continue;

      Halfedge firstHedge;
      bool hasFanEdge = normalCoordinates.triangleInequalityViolation(f, firstHedge);

      if (!hasFanEdge) {
        for (Edge e : f.adjacentEdges()) {
          std::cout << normalCoordinates[e] << std::endl;
        }
        GC_SAFETY_ASSERT(hasFanEdge, "Triangles in Case 2 must be fan triangles");
      }
      int longHe = heIndex(firstHedge);

      if (iC == next(longHe)) {
        // Covered by case 3
        continue;
      } else if (iC == next(next(longHe))) {
        // next(next(longHe)) is the fan corner, which doesn't work.
        // One of the other corners must be better
        continue;
      }
      if (verbose) std::cout << "Case II" << std::endl;
      // myCase = 2;

      // We must have iC == longHe
      // So the new point is in the first section along longHe

      auto& inputHedgeCurve = curves[heIndex(firstHedge)][0];

      // Identify halfedge in input mesh
      Halfedge inputHalfedge = curveInputHalfedge(inputHedgeCurve).twin(); // FIX I2

      inputFace = inputHalfedge.face();

      intrinsicInputPairs.push_back(computeIntrinsicAndInputPoints(firstHedge, 1));
      intrinsicInputPairs.push_back(computeIntrinsicAndInputPoints(firstHedge, 0));
      intrinsicInputPairs.push_back(computeIntrinsicAndInputPoints(firstHedge.next().next(), 0));

      foundRegion = true;
    }

    // Case 3: in the center of the fan region
    if (!foundRegion) {
      if (verbose) std::cout << "Case III" << std::endl;
      // myCase = 3;

      Halfedge firstHedge;
      bool hasFanEdge = normalCoordinates.triangleInequalityViolation(f, firstHedge);
      GC_SAFETY_ASSERT(hasFanEdge, "Triangles in Case 3 must be fan triangles");
      int longHe = heIndex(firstHedge);

      // Fan configuration
      int inputPointIndex = counts[longHe] - 1;

      auto& inputHedgeCurve = curves[heIndex(firstHedge)][inputPointIndex];

      // Identify halfedge in input mesh
      Halfedge inputHalfedge = curveInputHalfedge(inputHedgeCurve); // FIX I2
      inputFace = inputHalfedge.face();

      intrinsicInputPairs.push_back(computeIntrinsicAndInputPoints(firstHedge, inputPointIndex + 1));
      intrinsicInputPairs.push_back(computeIntrinsicAndInputPoints(firstHedge.next().next(), 0));

      // Also add in previous crossing
      intrinsicInputPairs.push_back(computeIntrinsicAndInputPoints(firstHedge, inputPointIndex + 2));
    }

    // === Compute input position via least squares in barycentric
    // coordinates

    // Use least squares to express intrinsic barycentric coordinate of
    // inserted vertex as a linear combination of barycentric coordinates of
    // intrinsic points on boundary

    // Let P be the matrix if barycentric coordinates for the boundary
    // points
    // We want to find a vector of coefficients b such that P * b = bary,
    // the barycentric coordinate of the input point
    // This is underdetermined, so we find the minimal-norm solution, i.e.
    // min |b|^2 such that Pb = bary

    // Intrinsic barycentric coordinate matrix
    Eigen::MatrixXd P(3, intrinsicInputPairs.size());
    for (size_t iP = 0; iP < intrinsicInputPairs.size(); iP++) {
      Vector3 intBary = intrinsicInputPairs[iP].first;
      P(0, iP) = intBary.x;
      P(1, iP) = intBary.y;
      P(2, iP) = intBary.z;
    }
    Eigen::VectorXd rhs(3);
    rhs << bary.x, bary.y, bary.z;

    Eigen::MatrixXd PPT = P * P.transpose();

    Eigen::VectorXd lambda = PPT.colPivHouseholderQr().solve(rhs);
    Eigen::VectorXd b = P.transpose() * lambda;

    Eigen::VectorXd err = P * b - rhs;

    insertionBary = Vector3::zero();

    for (size_t iP = 0; iP < intrinsicInputPairs.size(); iP++) {

      // if (!checkAdjacent(intrinsicInputPairs[iP].second,
      //                    SurfacePoint(inputFace, Vector3::zero()))) {
      //    std::cout << "Case: " << myCase << std::endl;
      //     if (myCase == 1) {
      //        std::cout << "\tjustPast: " << isJustPast << std::endl;
      //     }
      // }

      Vector3 inputCrossingBary = intrinsicInputPairs[iP].second.inFace(inputFace).faceCoords;
      insertionBary += b(iP) * inputCrossingBary;
    }


    // Very rarely, due to floating point problems, we get barycentric
    // coordinates with one big value and one small value. In this case,
    // we just set them each to be (1-last value)/2
    double roundingTol = 0.5;
    if (insertionBary.x < -roundingTol || insertionBary.y < -roundingTol || insertionBary.z < -roundingTol ||
        insertionBary.x > 1 + roundingTol || insertionBary.y > 1 + roundingTol || insertionBary.z > 1 + roundingTol) {
      if (insertionBary.x > 1 + roundingTol) {
        if (insertionBary.y < 0) {
          double s = (1. - insertionBary.z) / 2.;
          insertionBary.x = s;
          insertionBary.y = s;
        } else if (insertionBary.z < 0) {
          double s = (1. - insertionBary.y) / 2.;
          insertionBary.x = s;
          insertionBary.z = s;
        }
      } else if (insertionBary.y > 1 + roundingTol) {
        if (insertionBary.x < 0) {
          double s = (1. - insertionBary.z) / 2.;
          insertionBary.x = s;
          insertionBary.y = s;
        } else if (insertionBary.z < 0) {
          double s = (1. - insertionBary.x) / 2.;
          insertionBary.y = s;
          insertionBary.z = s;
        }
      } else if (insertionBary.z > 1 + roundingTol) {
        if (insertionBary.x < 0) {
          double s = (1. - insertionBary.y) / 2.;
          insertionBary.x = s;
          insertionBary.z = s;
        } else if (insertionBary.y < 0) {
          double s = (1. - insertionBary.x) / 2.;
          insertionBary.y = s;
          insertionBary.z = s;
        }
      }
      std::cerr << "insertionBary rounded to " << insertionBary << std::endl;
    }

    // HACK: clamp very small values
    // TODO: edge split?
    insertionBary.x = clamp(insertionBary.x, 0., 1.);
    insertionBary.y = clamp(insertionBary.y, 0., 1.);
    insertionBary.z = clamp(insertionBary.z, 0., 1.);
    insertionBary /= (insertionBary.x + insertionBary.y + insertionBary.z);


    insertionFace = inputFace;
  }

  return {SurfacePoint(insertionFace, insertionBary), counts};
}

std::pair<SurfacePoint, size_t> FixedInteger::computeEdgeSplitData(Halfedge he,
                                                                                               double tBary) {

  if (normalCoordinates[he.edge()] > 0) {
    // If there are crossings along this edge, we have to determine where they are

    // Find information about crossings along he. Logic copied in computeFaceSplitData
    std::vector<NormalCoordinatesCurve> curves;
    std::vector<std::vector<std::pair<SurfacePoint, double>>> geodesics;
    std::vector<double> transverseCrossingTimes;
    std::vector<double> heCrossingTimes;
    std::vector<size_t> crossingID; // Where along the curve is the crossing with our halfedge he?
    for (int ind = 0; ind < normalCoordinates[he.edge()]; ind++) {
      // Get the topological crossings for the curve
      NormalCoordinatesCurve crossings;
      int centerCrossInd;
      std::tie(crossings, centerCrossInd) = normalCoordinates.topologicalTraceBidirectional(he, ind);

      curves.push_back(crossings);
      geodesics.push_back(generateFullSingleGeodesicGeometry(*intrinsicMesh, *this, crossings));
      std::vector<std::pair<SurfacePoint, double>>& geodesic = geodesics.back();
      SurfacePoint& thisCross = geodesic[centerCrossInd + 1].first;
      double tCross = (he.edge().halfedge() == he) ? thisCross.tEdge : 1 - thisCross.tEdge;
      heCrossingTimes.push_back(tCross);
      transverseCrossingTimes.push_back(geodesic[centerCrossInd + 1].second);
      crossingID.push_back(centerCrossInd + 1);

      // Halfedge inputHedge = identifyInputEdge(curves.back());
      // std::cout << "\t\t\t crossing [input]: " << SurfacePoint(inputHedge, transverseCrossingTimes.back())
      //           << "\t[intrinsic]: " << thisCross << std::endl;
      // std::cout << "\t\t\t\t (from curve): ";
      // for (const auto combinatorialPoint : curves.back().crossings)
      //   std::cout << "(" << combinatorialPoint.first << ", " << combinatorialPoint.second << "), ";
      // std::cout << std::endl;
      // generateFullSingleGeodesicGeometry(*intrinsicMesh, *this, crossings, true);
    }

    int crossingSegment = normalCoordinates[he.edge()];
    for (int iSeg = 0; iSeg < normalCoordinates[he.edge()]; iSeg++) {
      if (heCrossingTimes[iSeg] > tBary) {
        crossingSegment = iSeg;
        break;
      }
    }

    SurfacePoint segmentTail, segmentTip;
    double tSegmentTail, tSegmentTip;
    if (crossingSegment == 0) {
      segmentTail = vertexLocations[he.tailVertex()];
      tSegmentTail = 0;
    } else {
      segmentTail = pointOnInput(curves[crossingSegment - 1], transverseCrossingTimes[crossingSegment - 1]); // FIX I2
      tSegmentTail = heCrossingTimes[crossingSegment - 1];
    }

    if (crossingSegment == normalCoordinates[he.edge()]) {
      segmentTip = vertexLocations[he.tipVertex()];
      tSegmentTip = 1;
    } else {
      segmentTip = pointOnInput(curves[crossingSegment], transverseCrossingTimes[crossingSegment]); // FIX I2
      tSegmentTip = heCrossingTimes[crossingSegment];
    }

    double tBarySegment = (tBary - tSegmentTail) / (tSegmentTip - tSegmentTail);
    Face inputFace = sharedFace(segmentTail, segmentTip);
    Vector3 segmentTailCoords = segmentTail.inFace(inputFace).faceCoords;
    Vector3 segmentTipCoords = segmentTip.inFace(inputFace).faceCoords;

    return std::make_pair(
        SurfacePoint(inputFace, (1 - tBarySegment) * segmentTailCoords + tBarySegment * segmentTipCoords),
        crossingSegment);

  } else if (normalCoordinates[he.edge()] < 0) {
    // If this is a shared edge, return a point on the shared edge

    SurfacePoint tail = vertexLocations[he.tailVertex()];
    SurfacePoint tip = vertexLocations[he.tipVertex()];

    Edge inputEdge;
    if (tail.type == SurfacePointType::Edge) {
      inputEdge = tail.edge;
    } else if (tip.type == SurfacePointType::Edge) {
      inputEdge = tip.edge;
    } else {
      inputEdge = getSharedInputEdge(he).edge();
    }

    double tTail = tail.inEdge(inputEdge).tEdge;
    double tTip = tip.inEdge(inputEdge).tEdge;

    return std::make_pair(SurfacePoint(inputEdge, (1 - tBary) * tTail + tBary * tTip), 0);
  } else {
    // The normal coordinate must be 0, meaning both endpoints are contained in a common face of the input mesh

    SurfacePoint tail = vertexLocations[he.tailVertex()];
    SurfacePoint tip = vertexLocations[he.tipVertex()];

    Face inputFace = sharedFace(tail, tip);
    if (inputFace == Face()) {
      std::cout << he << " | normal coord: " << normalCoordinates[he.edge()] << std::endl;
      std::cout << "Time to figure out what's going on" << std::endl;
      std::cout << "tail: " << tail << std::endl;
      std::cout << "tip: " << tip << std::endl;
    }
    GC_SAFETY_ASSERT(inputFace != Face(), "edge split err. Couldn't find shared parent face");
    SurfacePoint tailInFace = tail.inFace(inputFace);
    SurfacePoint tipInFace = tip.inFace(inputFace);

    Vector3 tailCoords = tailInFace.faceCoords;
    Vector3 tipCoords = tipInFace.faceCoords;

    return std::make_pair(SurfacePoint(inputFace, (1 - tBary) * tailCoords + tBary * tipCoords), 0);
  }
}

Vertex FixedInteger::insertVertex(SurfacePoint pt) {
  Vertex newVertex;
  switch (pt.type) {
  case SurfacePointType::Vertex:
    newVertex = pt.vertex;
    break;
  case SurfacePointType::Edge:
    newVertex = splitEdge(pt.edge, pt.tEdge, false);
    break;
  case SurfacePointType::Face:
    newVertex = splitFace(pt.face, pt.faceCoords, false);
    break;
  }

  return newVertex;
}

Vertex FixedInteger::splitFace(Face f, Vector3 bary, bool verbose) {
  // std::clock_t tStart = std::clock();

  std::array<Vector2, 3> vertCoords = vertexCoordinatesInFace(f);
  Vector2 newPCoord = (bary.x * vertCoords[0] + bary.y * vertCoords[1] + bary.z * vertCoords[2]);

  Vector3 fEdgeLengths{edgeLengths[f.halfedge().next().edge()], edgeLengths[f.halfedge().next().next().edge()],
                       edgeLengths[f.halfedge().edge()]};

  std::array<double, 3> newEdgeLengths;
  newEdgeLengths[0] = displacementLength(bary - Vector3{1, 0, 0}, fEdgeLengths);
  newEdgeLengths[1] = displacementLength(bary - Vector3{0, 1, 0}, fEdgeLengths);
  newEdgeLengths[2] = displacementLength(bary - Vector3{0, 0, 1}, fEdgeLengths);

  SurfacePoint inputMeshPosition;
  std::array<int, 3> counts;
  std::tie(inputMeshPosition, counts) = computeFaceSplitData(f, bary);


  // reorder to fit order of edges incident on newVertex
  std::swap(newEdgeLengths[1], newEdgeLengths[2]);

  auto data = normalCoordinates.computeVertexInsertionData(f, counts);

  Vertex newVertex = intrinsicMesh->insertVertex(f);
  normalCoordinates.applyVertexInsertionData(newVertex, data);

  vertexLocations[newVertex] = inputMeshPosition;

  size_t iE = 0;
  for (Halfedge he : newVertex.outgoingHalfedges()) {
    Edge e = he.edge();
    edgeLengths[e] = newEdgeLengths[iE];

    normalCoordinates.setRoundaboutFromPrevRoundabout(he.twin());
    normalCoordinates.roundabouts[he] = 0;

    iE++;
  }
  normalCoordinates.roundaboutDegrees[newVertex] = 0;

  // Update quantities
  // refreshQuantities();

  for (Face f : newVertex.adjacentFaces()) {
    // depends on edgeLengths, faceAreas
    updateFaceBasis(f);
  }

  for (Vertex v : newVertex.adjacentVertices()) {
    // depends on vertexAngleSums
    updateHalfedgeVectorsInVertex(v);
  }

  vertexAngleSums[newVertex] = 2 * M_PI;
  updateHalfedgeVectorsInVertex(newVertex);

  invokeFaceInsertionCallbacks(f, newVertex);

  return newVertex;
}

Halfedge FixedInteger::splitEdge(Halfedge he, double tSplit) {
  // FIX I4: on the boundary, split from the interior halfedge
  if (he.edge().isBoundary() && !he.isInterior()) return splitBoundaryEdge(he.twin(), 1. - tSplit);
  return (he.edge().isBoundary()) ? splitBoundaryEdge(he, tSplit) : splitInteriorEdge(he, tSplit);
}

Vertex FixedInteger::splitEdge(Edge e, double bary, bool verbose) {
  return (e.isBoundary()) ? splitBoundaryEdge(e.halfedge(), bary, verbose).vertex()
                          : splitInteriorEdge(e.halfedge(), bary, verbose).vertex();
}

Halfedge FixedInteger::splitBoundaryEdge(Halfedge he, double bary, bool verbose) {
  Edge e = he.edge();

  auto heBary = [&](Halfedge he, double t) -> Vector3 {
    int i = halfedgeIndexInTriangle(he);
    int j = (i + 1) % 3;

    Vector3 bary = Vector3::zero();
    bary[i] = (1 - t);
    bary[j] = (t);

    return bary;
  };
  auto faceEdgeLengths = [&](Face f) -> Vector3 {
    // lengths[i] is the length of the edge opposite the i'th vertex
    return Vector3{edgeLengths[f.halfedge().next().edge()], edgeLengths[f.halfedge().next().next().edge()],
                   edgeLengths[f.halfedge().edge()]};
  };

  if (normalCoordinates[e] >= 0) {
    if (verbose) std::cout << "Easy Edge Split" << std::endl;

    throw std::runtime_error("NSHARP: I think we can get rid of this whole case, since we will "
                             "never have normalCoordinates[e] > 0 at boundary. The one case "
                             "below for the == 0 case should be sufficient. But it's untested "
                             "for == 0, so uncomment this and try it.");

    return Halfedge();

    /*
    // Easy case - edge not shared
    // TODO: use normal coordinate edge split code explicitly - it
    // needs fewer geodesic crossing points

    // throw std::runtime_error("Not fully implemented yet - need to mark
    // split segments as fixed if e is");

    Vertex vTipBefore  = he.tipVertex();
    Vertex vTailBefore = he.tailVertex();
    bool fixedBefore   = isFixed[e];
    isFixed[e]         = false;

    Vertex newVertex =
        splitFace(he.face(), heBary(he, bary));
    flipEdgeIfPossible(e);


    // Mark new edges as fixed
    // TODO FIXME this search could potentially fail on a gnarly
    // Delta-complex if the input was a self edge? Fix by passing back the
    // appropriate halfedge from the function below
    Halfedge newHalfedge;
    for (Halfedge he : newVertex.outgoingHalfedges()) {
        if (he.tipVertex() == vTipBefore) {
            newHalfedge = he;
        }
        if (he.tipVertex() == vTipBefore || he.tipVertex() == vTailBefore) {
            if (fixedBefore) {
                isFixed[he.edge()] = true;
                // fixedEdges.push_back(e);
            }
        }
    }


    // TODO: invokeEdgeSplitCallbacks here
    // throw std::runtime_error("Didn't call edge split callbacks");

    invokeEdgeSplitCallbacks(
        e, newHalfedge,
        newHalfedge.next().next().twin().next().next().twin());

    return newVertex;
    */

  } else {
    if (verbose) std::cout << "Shared Edge Split" << std::endl;
    // Hard case - edge also exists in input mesh
    Edge inputEdge;
    SurfacePoint src = vertexLocations[he.tailVertex()];
    SurfacePoint dst = vertexLocations[he.tipVertex()];

    if (src.type == SurfacePointType::Edge) {
      inputEdge = src.edge;
    } else if (dst.type == SurfacePointType::Edge) {
      inputEdge = dst.edge;
    } else {
      inputEdge = getSharedInputEdge(he).edge();
    }

    double tSrc = src.inEdge(inputEdge).tEdge;
    double tDst = dst.inEdge(inputEdge).tEdge;

    double tInsertion = (1 - bary) * tSrc + bary * tDst;

    SurfacePoint inputPoint(inputEdge, tInsertion);

    std::array<int, 3> newNormalCoordinates = normalCoordinates.computeBoundaryEdgeSplitDataGeodesic(*this, e, bary);

    // Compute new edge lengths
    double oldLen = edgeLengths[e];
    std::array<double, 3> newEdgeLengths{(1 - bary) * oldLen, 0, bary * oldLen};
    newEdgeLengths[1] = displacementLength(heBary(he, bary) - heBary(he.next(), 1), faceEdgeLengths(he.face()));

    std::array<bool, 3> newEdgeFixed{isFixed(e), false, isFixed(e)};

    // "edge 2"
    Halfedge newHalfedge = intrinsicMesh->splitEdgeTriangular(e); // TODO: use mutation Manager
    Vertex newVertex = newHalfedge.vertex();
    vertexLocations[newVertex] = inputPoint;

    GC_SAFETY_ASSERT(newHalfedge.isInterior() && !newHalfedge.twin().isInterior(),
                     "I'm wrong about orientation conventions");

    // TODO: write applyVertexInsertionData in NormalCoordinates
    // class

    size_t iE = 0; // TODO: check indexing convention
    // Explicit loop to go counterclockwise
    Halfedge he = newHalfedge;
    while (true) {
      Edge e = he.edge();
      edgeLengths[e] = newEdgeLengths[iE];
      normalCoordinates.edgeCoords[e] = newNormalCoordinates[iE];

      // nsharp: don't need, because we keep this updated with an edge split callback
      // if (!isFixed(e) && newEdgeFixed[iE]) {
      // isFixed[e] = true;
      //// fixedEdges.push_back(e);
      //} else if (isFixed(e) && !newEdgeFixed[iE]) {
      // throw std::runtime_error("Need to remove e from the fixed list");
      //}

      if (!he.isInterior()) break;
      he = he.next().next().twin();
      iE++;
    }

    for (Halfedge he : newVertex.outgoingHalfedges()) {
      // depends on normalCoordinates.edgeCoords
      normalCoordinates.setRoundaboutFromPrevRoundabout(he.twin());
      normalCoordinates.roundabouts[he] = 0;
    }
    normalCoordinates.roundaboutDegrees[newVertex] = 0;

    // Update quantities

    for (Face f : newVertex.adjacentFaces()) {
      // depends on edgeLengths, faceAreas
      updateFaceBasis(f);
    }

    for (Vertex v : newVertex.adjacentVertices()) {
      // depends on vertexAngleSums
      updateHalfedgeVectorsInVertex(v);
    }

    vertexAngleSums[newVertex] = M_PI; // FIX I1: a boundary vertex (was 2 * M_PI)
    updateHalfedgeVectorsInVertex(newVertex);

    triangulationChanged();

    Halfedge otherNewHalfedge = newHalfedge.next().next().twin().next().next().twin();
    if (e == he.edge()) {
      invokeEdgeSplitCallbacks(e, newHalfedge, otherNewHalfedge);
    } else {
      invokeEdgeSplitCallbacks(e, otherNewHalfedge, newHalfedge);
    }

    return newHalfedge;
  }
}

Halfedge FixedInteger::splitInteriorEdge(Halfedge he, double bary, bool verbose) {
  Edge e = he.edge();

  // verbose |= (he.getIndex() == 51146) || true;
  if (verbose)
    std::cout << "Splitting halfedge " << he << " | " << he.tailVertex() << " -> " << he.tipVertex() << "  at  " << bary
              << std::endl;

  auto heBary = [&](Halfedge he, double t) -> Vector3 {
    int i = halfedgeIndexInTriangle(he);
    int j = (i + 1) % 3;

    Vector3 bary = Vector3::zero();
    bary[i] = (1 - t);
    bary[j] = (t);

    return bary;
  };
  auto faceEdgeLengths = [&](Face f) -> Vector3 {
    // lengths[i] is the length of the edge opposite the i'th vertex
    return Vector3{edgeLengths[f.halfedge().next().edge()], edgeLengths[f.halfedge().next().next().edge()],
                   edgeLengths[f.halfedge().edge()]};
  };

  SurfacePoint inputPoint;
  size_t iSeg = 0;
  if (normalCoordinates[e] >= 0) {
    if (verbose) std::cout << "     first" << std::endl;
    // inputPoint = equivalentPointOnInput(SurfacePoint(he, bary));
    std::tie(inputPoint, iSeg) = computeEdgeSplitData(he, bary);
  } else {
    if (verbose) std::cout << "     2nd" << std::endl;
    Edge inputEdge;
    SurfacePoint src = vertexLocations[he.tailVertex()];
    SurfacePoint dst = vertexLocations[he.tipVertex()];

    if (src.type == SurfacePointType::Edge) {
      inputEdge = src.edge;
    } else if (dst.type == SurfacePointType::Edge) {
      inputEdge = dst.edge;
    } else {
      inputEdge = getSharedInputEdge(he).edge();
    }

    double tSrc = src.inEdge(inputEdge).tEdge;
    double tDst = dst.inEdge(inputEdge).tEdge;

    double tInsertion = (1 - bary) * tSrc + bary * tDst;

    inputPoint = SurfacePoint(inputEdge, tInsertion);
    iSeg = 0;
  }

  // fix orientation
  if (he != e.halfedge()) {
    bary = 1 - bary;
    iSeg = normalCoordinates[e] - iSeg;
  }

  if (verbose) std::cout << "  inputPoint: " << inputPoint << "\tiSeg: " << iSeg << std::endl;

  // std::array<int, 4> newNormalCoordinates = normalCoordinates.computeInteriorEdgeSplitDataGeodesic(*this, e, bary);
  std::array<int, 4> newNormalCoordinates = normalCoordinates.computeInteriorEdgeSplitDataCombinatorial(*this, e, iSeg);
  if (verbose)
    std::cout << "  newNormalCoordinates: " << newNormalCoordinates[0] << ", " << newNormalCoordinates[1] << ", "
              << newNormalCoordinates[2] << ", " << newNormalCoordinates[3] << std::endl;

  // Compute new edge lengths
  double oldLen = edgeLengths[e];
  std::array<double, 4> newEdgeLengths{0, (1 - bary) * oldLen, 0, bary * oldLen};
  newEdgeLengths[0] = displacementLength(heBary(e.halfedge().twin(), 1 - bary) - heBary(e.halfedge().twin().next(), 1),
                                         faceEdgeLengths(e.halfedge().twin().face()));
  newEdgeLengths[2] = displacementLength(heBary(e.halfedge(), bary) - heBary(e.halfedge().next(), 1),
                                         faceEdgeLengths(e.halfedge().face()));

  std::array<bool, 4> newEdgeFixed{false, isFixed(e), false, isFixed(e)};

  // "edge 2"
  Halfedge newHalfedge = intrinsicMesh->splitEdgeTriangular(e); // TODO: use mutation Manager
  Vertex newVertex = newHalfedge.vertex();
  vertexLocations[newVertex] = inputPoint;

  if (verbose) {
    auto faceString = [&](Face f) -> std::string {
      std::string name = "{";
      for (Vertex v : f.adjacentVertices()) {
        name += std::to_string(v.getIndex());
        name += ", ";
      }
      name += "}";
      return name;
    };
    std::cout << "Inserted new vertex " << newVertex << ". The adjacent faces are: " << std::endl;
    for (Face f : newVertex.adjacentFaces()) std::cout << "\t" << f << " " << faceString(f) << std::endl;
  }

  // TODO: write applyVertexInsertionData in NormalCoordinates
  // class

  size_t iE = 1; // TODO: fix indexing convention
  for (Halfedge he : newVertex.outgoingHalfedges()) {
    Edge e = he.edge();

    edgeLengths[e] = newEdgeLengths[iE];
    normalCoordinates.edgeCoords[e] = newNormalCoordinates[iE];

    // nsharp: don't need this, managed by callback
    // if (!isFixed[e] && newEdgeFixed[iE]) {
    // isFixed[e] = true;
    //// fixedEdges.push_back(e);
    //} else if (isFixed[e] && !newEdgeFixed[iE]) {
    // throw std::runtime_error("Need to remove e from the fixed list");
    //}

    // indexing goes counterclockwise, but loop goes clockwise
    iE = (iE + 3) % 4;
  }

  for (Halfedge he : newVertex.outgoingHalfedges()) {
    // depends on normalCoordinates.edgeCoords
    normalCoordinates.setRoundaboutFromPrevRoundabout(he.twin());
    normalCoordinates.roundabouts[he] = 0;
  }
  normalCoordinates.roundaboutDegrees[newVertex] = 0;

  // Update quantities

  for (Face f : newVertex.adjacentFaces()) {

    // depends on edgeLengths, faceAreas
    updateFaceBasis(f);
  }

  for (Vertex v : newVertex.adjacentVertices()) {
    // depends on vertexAngleSums
    updateHalfedgeVectorsInVertex(v);
  }

  vertexAngleSums[newVertex] = 2 * M_PI;
  updateHalfedgeVectorsInVertex(newVertex);

  triangulationChanged();

  Halfedge otherNewHalfedge = newHalfedge.next().next().twin().next().next().twin();
  if (e == he.edge()) {
    invokeEdgeSplitCallbacks(e, newHalfedge, otherNewHalfedge);
    return newHalfedge;
  } else {
    invokeEdgeSplitCallbacks(e, otherNewHalfedge, newHalfedge);
    return otherNewHalfedge;
  }
}

Face FixedInteger::removeInsertedVertex(Vertex v) {
  // Stolen from geometrycentral/signpost_intrinsic_triangulation.cpp
  // Strategy: flip edges until the vertex has degree three, then remove by
  // replacing with a single face
  // TODO needs a proof that this always works... what about self edges, etc?
  // Seems to work well.

  // What about starting with degree < 3? Since this vertex necessarily has
  // angle sum 2PI, this could only happen in the case of degree 2, with
  // exactly degenerate triangles. Since we assume non-degenerate triangles
  // throughout, we'll consider that to not happen.

  if (vertexLocations[v].type == SurfacePointType::Vertex) return Face(); // can't remove original vertices

  if (isOnFixedEdge(v)) {
    return Face(); // don't try to remove boundary vertices, for now at
                   // least
  }

  if (v.isBoundary()) {
    throw std::runtime_error("boundary vertex removal not implemented");
  }

  // === Flip edges until v has degree 3


  size_t iterCount = 0;
  while (v.degree() != 3 && iterCount < 10 * v.degree()) {

    // Find the highest priority edge to flip
    Edge bestFlipEdge;
    double bestFlipScore = -std::numeric_limits<double>::infinity();
    bool bestFlipIsLoop = false;
    for (Edge e : v.adjacentEdges()) {

      double flipScore = checkFlip(e);
      bool isLoop = e.firstVertex() == e.secondVertex();

      // This logic picks the most-preferred edge to flip. The policy is
      // basically "pick the edge whith the highest flipScore", except
      // that we prefer loop edges if there are any.
      if (isLoop) {
        if (bestFlipIsLoop) {
          // if the one we currently have is a loop, only take this
          // one if it is better
          if (flipScore > bestFlipScore) {
            bestFlipScore = flipScore;
            bestFlipEdge = e;
          }

        } else {
          // if the one we currently have is not a loop, always take
          // this one if it is valid
          if (flipScore > 0.) {
            bestFlipScore = flipScore;
            bestFlipEdge = e;
          }
        }

        bestFlipIsLoop = true;
      } else {
        if (!bestFlipIsLoop) { // only overwrite if the best is not a
                               // loop
          if (flipScore > bestFlipScore) {
            bestFlipScore = flipScore;
            bestFlipEdge = e;
            bestFlipIsLoop = false;
          }
        }
      }
    }

    if (bestFlipEdge == Edge()) {
      return Face();
      // throw std::runtime_error("failed to remove vertex " +
      //                             std::to_string(v) +
      //                             ".  Could not find any edge to
      //                             flip");
    }

    // Passing -inf as the tolerance forces us to always do the flip, since
    // we've already verified it above
    // flipEdgeIfPossible(bestFlipEdge,
    //                    -std::numeric_limits<double>::infinity());
    flipEdgeIfPossible(bestFlipEdge);

    iterCount++;
  }

  // give up if something went wrong (eg. flipped edges)
  if (v.degree() != 3) {
    // throw std::runtime_error(
    //     "failed to remove vertex " + std::to_string(v) +
    //     ".  Somehow vertex degree is not 3. Was it 2 beforehand? (which "
    //     "can only be degenerate)");
    return Face();
  }

  // ==== Remove the vertex
  Face newF = intrinsicMesh->removeVertex(v);

  // ==== Update cached data
  // Edge lengths, normal coordinates, and roundabouts should be okay
  updateFaceBasis(newF);
  for (Halfedge he : newF.adjacentHalfedges()) {
    updateHalfedgeVectorsInVertex(he.vertex());
  }

  triangulationChanged();

  return newF;
}


Vertex FixedInteger::moveVertex(Vertex v, Vector2 vec) {

  // Find the insertion location
  TraceOptions options;
  SurfacePoint startP(v);
  TraceGeodesicResult intrinsicTraceResult = traceGeodesic(*this, startP, vec, options);
  SurfacePoint newPositionOnIntrinsic = intrinsicTraceResult.endPoint;
  if (newPositionOnIntrinsic.type == SurfacePointType::Vertex && newPositionOnIntrinsic.vertex == Vertex()) {
    // tracing failed
    return Vertex();
  }

  // Insert a new vertex
  Vertex newV = insertVertex(newPositionOnIntrinsic);

  // Delete the old vertex
  removeInsertedVertex(v);

  triangulationChanged();

  return newV;
}


size_t FixedInteger::nSubdividedVertices() const {
  size_t nNewVertices = 0;
  for (Edge e : intrinsicMesh->edges()) nNewVertices += positivePart(normalCoordinates[e]);

  return intrinsicMesh->nVertices() + nNewVertices;
}

// HACK: represents arcs parallel to a mesh edge with a single pair {-n,
// he} where n is the number of arcs parallel to he.edge() Trace an edge
// of the input mesh over the intrinsic triangulation
NormalCoordinatesCompoundCurve FixedInteger::traceInputEdge(Edge e, bool verbose) const {
  return traceInputHalfedge(e.halfedge(), verbose);
}

NormalCoordinatesCompoundCurve FixedInteger::traceInputHalfedge(Halfedge inputHe,
                                                                                            bool verbose) const {
  // verbose = verbose || e.getIndex() == 18027;

  auto vertexHalfedge = [&](Vertex v, size_t iH) {
    Halfedge he = v.halfedge();

    // Iterate counterclockwise
    for (size_t i = 0; i < iH; ++i) {
      he = he.next().next().twin();
    }
    return he;
  };

  auto traceFollowingComponents = [&](const NormalCoordinatesCurve& firstComponent) -> NormalCoordinatesCompoundCurve {
    NormalCoordinatesCompoundCurve cc;
    bool valid = true;
    NormalCoordinatesCurve nextComponent = firstComponent;
    while (valid) {
      cc.components.push_back(nextComponent);
      std::tie(valid, nextComponent) = traceNextCurve(cc.components.back(), verbose);
    }

    return cc;
  };

  auto directPath = [&](Halfedge he) { return NormalCoordinatesCurve{{std::make_pair(-1, he)}}; };

  Vertex vTrace = inputHe.tailVertex();

  // TODO: Allow different vertex sets
  Vertex v = intrinsicMesh->vertex(vTrace.getIndex());

  Halfedge he = v.halfedge();


  // Loop over all halfedges of intrinsicMesh coming out of v until we
  // find the one whose corner contains the halfedge e.halfedge() of
  // inputMesh
  // TODO: this could be optimized. Calling vertexHalfedge repeatedly
  // repeats a lot of work
  do {
    if (!he.isInterior()) break; // FIX I6: the orbit ends at the boundary
    size_t iStart = normalCoordinates.roundabouts[he];

    size_t em = normalCoordinates.strictDegree(he.corner());
    size_t startInd = -negativePart(normalCoordinates[he.edge()]);
    size_t endInd = -negativePart(normalCoordinates[he.next().next().edge()]);

    size_t width = em + startInd + endInd;

    // Loop over all halfedges of inputMesh coming out of this
    // corner
    for (size_t iH = 0; iH < width; ++iH) {
      Halfedge heTrace = vertexHalfedge(vTrace, iStart + iH);
      if (heTrace != inputHe) continue;

      if (verbose) {
        std::cout << "Tracing from vertex " << v << std::endl;
        std::cout << "Found edge " << inputHe.edge() << " (halfedge " << inputHe << ")" << std::endl;
        std::cout << "\t iH = " << iH << " of " << width << " = " << startInd << " + " << em << " + " << endInd
                  << std::endl;
        std::cout << "\t\t index is " << iStart + iH << " from source vertex " << vTrace << std::endl;
        std::cout << "\t\t past halfedge  " << he << " / edge " << he.edge() << std::endl;
        std::cout << "\t ALL HEDGES: " << std::endl;
        Halfedge he = v.halfedge();

        // Iterate counterclockwise
        for (size_t i = 0; i < v.degree(); ++i) {
          std::cout << "\t\t " << he << "\t (" << he.edge() << ") : " << normalCoordinates.roundabouts[he]
                    << " | edge coord: " << normalCoordinates.edgeCoords[he.edge()]
                    << " | corner deg: " << normalCoordinates.strictDegree(he.corner()) << std::endl;

          he = he.next().next().twin();
        }
      }

      if (iH >= width - endInd) {
        Halfedge pathHe = he.next().next().twin();
        return traceFollowingComponents(directPath(pathHe));
      } else if (iH < startInd) {
        return traceFollowingComponents(directPath(he));
      } else {
        size_t idx = iH - startInd;

        return traceFollowingComponents(
            normalCoordinates.topologicalTrace(he.next(), positivePart(normalCoordinates[he.edge()]) + idx));
      }
    }
    // orbit counterclockwise
    he = he.next().next().twin();
  } while (he != v.halfedge());


  std::cerr << "Something somewhere went horribly wrong" << std::endl;
  he = v.halfedge();
  do {
    size_t iStart = normalCoordinates.roundabouts[he];

    size_t em = positivePart(normalCoordinates[he.next().edge()] - normalCoordinates[he.edge()] -
                             normalCoordinates[he.next().next().edge()]);
    size_t startInd = (normalCoordinates[he.edge()] == 0) ? 1 : 0;
    size_t endInd = (normalCoordinates[he.next().next().edge()] == 0) ? 1 : 0;

    size_t width = em + startInd + endInd;
    std::cerr << "iStart: " << iStart << "\tem: " << em << "\tstartInd: " << startInd << "\t endInd: " << endInd
              << std::endl;
    for (size_t iH = 0; iH < width; ++iH) {
      std::cerr << "\ttrying halfedge " << iStart + iH << " of " << vTrace.degree() << " (aka "
                << normalCoordinates.roundaboutDegrees[v] << ")" << std::endl;
    }
    // orbit counterclockwise
    he = he.next().next().twin();
  } while (he != v.halfedge());

  return {};
}

std::pair<bool, NormalCoordinatesCurve>
FixedInteger::traceNextCurve(const NormalCoordinatesCurve& oldCurve, bool verbose) const {
  GC_SAFETY_ASSERT(!oldCurve.crossings.empty(), "curves must contain some crossings. Even shared edges "
                                                "contain a 'parallel' crossing");
  Halfedge finalHe;
  int finalPos;
  std::tie(finalPos, finalHe) = oldCurve.crossings.back();

  if (finalPos < 0) {

    // Shared edge
    Vertex v = finalHe.tipVertex();
    SurfacePoint inputPos = vertexLocations[v];
    if (inputPos.type == SurfacePointType::Edge) {
      // keep tracing

      // Look for another shared edge
      for (Halfedge he : v.outgoingHalfedges()) {
        if (he != finalHe.twin() && normalCoordinates[he.edge()] < 0) {
          return {true, NormalCoordinatesCurve{{{-1, he}}}};
        }
      }

      // Look for a non-shared curve
      for (Corner c : v.adjacentCorners()) {
        if (normalCoordinates.strictDegree(c) > 0) {
          GC_SAFETY_ASSERT(normalCoordinates.strictDegree(c) == 1, "there can only be one");
          // we found a curve. And it's different than
          // oldCurve since it's not a shared edge
          return {true, normalCoordinates.topologicalTrace(c, 0)};
        }
      }
    } else {
      return {false, NormalCoordinatesCurve{}};
    }
  } else {
    if (verbose) std::cout << "Normal Edge" << std::endl;
    // Ordinary (transverse) edge
    Corner incomingCorner = finalHe.twin().next().next().corner();
    Vertex v = incomingCorner.vertex();
    SurfacePoint inputPos = vertexLocations[v];
    if (inputPos.type == SurfacePointType::Edge) {
      // keep tracing

      // Look for a shared edge
      for (Halfedge he : v.outgoingHalfedges()) {
        if (normalCoordinates[he.edge()] < 0) {
          return {true, NormalCoordinatesCurve{{{-1, he}}}};
        }
      }

      // Look for a non-shared curve
      for (Corner c : v.adjacentCorners()) {
        // FIX I5: look at every corner (geometry-central throws at the first
        // that is not the one)
        if (normalCoordinates.strictDegree(c) > 0 && c != incomingCorner) {
          return {true, normalCoordinates.topologicalTrace(c, 0)};
        }
      }
    } else {
      return {false, NormalCoordinatesCurve{}};
    }
  }
  throw std::runtime_error("This should be unreachable");
}

// Inverse to traceInputEdge
Halfedge FixedInteger::identifyInputEdge(const NormalCoordinatesCurve& path,
                                                                     bool verbose) const {
  GC_SAFETY_ASSERT(path.crossings.size() >= 1, "paths of length 0 do not correspond to edges");

  auto vertexHalfedge = [&](Vertex v, size_t iH) {
    Halfedge he = v.halfedge();

    // Iterate counterclockwise
    for (size_t i = 0; i < iH; ++i) {
      he = he.next().next().twin();
    }
    return he;
  };

  if (path.crossings[0].first < 0) {
    // If edge is shared, use roundabouts to identify shared edge

    Halfedge he = path.crossings[0].second;
    Vertex inputSrc = vertexLocations[he.vertex()].vertex;
    return vertexHalfedge(inputSrc, normalCoordinates.roundabouts[he]);
  } else {
    Halfedge he = path.crossings[0].second;
    int p = path.crossings[0].first - normalCoordinates.strictCornerCoord(he.corner());

    if (verbose) {
      std::cerr << "halfedge: " << he << "\t crossing No: " << path.crossings[0].first
                << "\t cornerCoord: " << normalCoordinates.strictCornerCoord(he.corner()) << "\tp: " << p << std::endl;
    }
    GC_SAFETY_ASSERT(p >= 0, "crossing must have nonnegative index");

    SurfacePoint src = vertexLocations[he.next().next().vertex()];
    GC_SAFETY_ASSERT(src.type == SurfacePointType::Vertex, "edge must start at vertex");
    Vertex inputSrc = src.vertex;

    Halfedge hePrev = he.next().next();
    int rIdx = p + normalCoordinates.roundabouts[hePrev] - negativePart(normalCoordinates[hePrev.edge()]);

    return vertexHalfedge(inputSrc, rIdx);
  }
}

// Identify shared halfedge, throw exception if halfedge is not shared
// (i.e. edgeCoords[he.edge()] must be negative)
Halfedge FixedInteger::identifyInputEdge(Halfedge he) const {
  GC_SAFETY_ASSERT(normalCoordinates[he.edge()] < 0, "shared edge must have edgeCoord -1");

  auto vertexHalfedge = [&](Vertex v, size_t iH) {
    Halfedge he = v.halfedge();

    // Iterate counterclockwise
    for (size_t i = 0; i < iH; ++i) {
      he = he.next().next().twin();
    }
    return he;
  };

  Vertex src = vertexLocations[he.vertex()].vertex;
  return vertexHalfedge(src, normalCoordinates.roundabouts[he]);
}

std::array<Vector2, 3> FixedInteger::vertexCoordinatesInFace(Face face) const {
  // stolen from
  // gc/intrinsic_geometry_interface.cpp:computeHalfedgeVectorsInFace

  // Gather some values
  Halfedge heAB = face.halfedge();
  Halfedge heBC = heAB.next();
  Halfedge heCA = heBC.next();
  GC_SAFETY_ASSERT(heCA.next() == heAB, "faces must be triangular");

  double lAB = edgeLengths[heAB.edge()];
  double lBC = edgeLengths[heBC.edge()];
  double lCA = edgeLengths[heCA.edge()];

  // Assign positions to all three vertices
  Vector2 pA{0., 0.}; // used implicitly
  Vector2 pB{lAB, 0.};
  // pC is the hard one:

  // Herons formula
  // stolen from
  // gc/intrinsic_geometry_interface.cpp:computeFaceAreas
  double s = (lAB + lBC + lCA) / 2.0;
  double arg = s * (s - lAB) * (s - lBC) * (s - lCA);
  arg = std::fmax(0., arg);
  double tArea = std::sqrt(arg);

  // Compute width and height of right triangle formed via altitude
  // from C
  double h = 2. * tArea / lAB;
  double w = std::sqrt(std::max(0., lCA * lCA - h * h));

  // Take the closer of the positive and negative solutions
  if (lBC * lBC > (lAB * lAB + lCA * lCA)) w *= -1.0;

  // Project some vectors to get the actual position
  Vector2 pC{w, h};

  return {pA, pB, pC};
}

// If f is entirely contained in some face of the input mesh, return that
// face Otherwise return Face()
Face FixedInteger::getParentFace(Face f) const {
  auto containsVertex = [](Face f, Vertex v) -> bool {
    for (Vertex vF : f.adjacentVertices()) {
      if (vF == v) return true;
    }
    return false;
  };

  auto containsEdge = [](Face f, Edge e) -> bool {
    for (Edge eF : f.adjacentEdges()) {
      if (eF == e) return true;
    }
    return false;
  };

  auto compatible = [&](const SurfacePoint& pt, Face f) -> bool {
    switch (pt.type) {
    case SurfacePointType::Vertex:
      return containsVertex(f, pt.vertex);
    case SurfacePointType::Edge:
      return containsEdge(f, pt.edge);
    case SurfacePointType::Face:
      return pt.face == f;
    }
    return false; // unreachable
  };

  // Look for a FacePoint
  for (Vertex v : f.adjacentVertices()) {
    SurfacePoint vP = vertexLocations[v];
    if (vP.type == SurfacePointType::Face) {
      Face parentFace = vP.face;

      // Check if this works for everyone else
      for (Vertex w : f.adjacentVertices()) {
        if (!compatible(vertexLocations[w], parentFace)) {
          // (the driver drops geometry-central's debugging print here)
          return Face();
        }
      }

      return parentFace;
    }
  }

  // Look for an EdgePoint
  for (Vertex v : f.adjacentVertices()) {
    if (vertexLocations[v].type == SurfacePointType::Edge) {
      Edge e = vertexLocations[v].edge;
      Face f1 = e.halfedge().face();
      Face f2 = e.halfedge().twin().face();

      bool f1Okay = e.halfedge().isInterior();
      bool f2Okay = e.halfedge().twin().isInterior();

      for (Vertex w : f.adjacentVertices()) {
        f1Okay = f1Okay && compatible(vertexLocations[w], f1);
        f2Okay = f2Okay && compatible(vertexLocations[w], f2);
      }

      return (f1Okay) ? f1 : (f2Okay) ? f2 : Face();
    }
  }

  // All vertices are shared. Just return any face which contains these three vertices.
  // TODO: in really extreme delta complexes, this could give the wrong result
  Vertex u = vertexLocations[f.halfedge().vertex()].vertex;
  Vertex v = vertexLocations[f.halfedge().next().vertex()].vertex;
  Vertex w = vertexLocations[f.halfedge().next().next().vertex()].vertex;

  for (Face f : u.adjacentFaces()) {
    if (containsVertex(f, v) && containsVertex(f, w)) return f;
  }

  // Give up. Something has gone terribly wrong
  // (the driver drops geometry-central's debugging print here)
  return Face();
}

// ======================================================
//          Geometry and Helpers
// ======================================================



// ======== FIX I2 helpers

Vertex FixedInteger::curveStart(const NormalCoordinatesCurve& c) const {
  return c.crossings.front().second.next().next().vertex();
}
Vertex FixedInteger::curveEnd(const NormalCoordinatesCurve& c) const {
  return c.crossings.back().second.twin().next().tipVertex();
}
double FixedInteger::tOnEdge(Edge e, const SurfacePoint& p) const {
  if (p.type == SurfacePointType::Edge && p.edge == e) return p.tEdge;
  if (p.type == SurfacePointType::Vertex) {
    if (p.vertex == e.halfedge().tailVertex()) return 0.;
    if (p.vertex == e.halfedge().tipVertex()) return 1.;
  }
  throw std::runtime_error("a stretch's end is not on its input edge");
}
Halfedge FixedInteger::curveInputHalfedge(const NormalCoordinatesCurve& c) const {
  const SurfacePoint& s = vertexLocations[curveStart(c)];
  if (s.type == SurfacePointType::Vertex) return identifyInputEdge(c);
  Edge e = s.edge;
  double t1 = tOnEdge(e, vertexLocations[curveEnd(c)]);
  return t1 > s.tEdge ? e.halfedge() : e.halfedge().twin();
}
SurfacePoint FixedInteger::pointOnInput(const NormalCoordinatesCurve& c, double t) const {
  Edge e = curveInputHalfedge(c).edge();
  double t0 = tOnEdge(e, vertexLocations[curveStart(c)]);
  double t1 = tOnEdge(e, vertexLocations[curveEnd(c)]);
  return SurfacePoint(e, t0 + (t1 - t0) * t);
}

// ======== copies of IntrinsicTriangulation::delaunayRefine

void FixedInteger::delaunayRefine(double angleThreshDegrees, double circumradiusThresh,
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


void FixedInteger::delaunayRefine(const std::function<bool(Face)>& shouldRefine, size_t maxInsertions) {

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
  // FIX 7: ordered by keys truncated to 32 bits, then face, so faces of equal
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
    // FIX 11: only splitting a fixed edge clears the vertices near it (a free
    // edge is split only where a circumcenter lies on it)
    if (!isFixed(he1.edge())) return;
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

static void putState(FixedInteger& tri, bool roundabouts) {
  ManifoldSurfaceMesh& m = *tri.intrinsicMesh;
  std::printf("state %zu %zu %zu %zu\n", m.nVertices(), m.nEdges(), m.nFaces(), roundabouts ? m.nHalfedges() : 0);
  for (Vertex v : m.vertices()) {
    std::printf("v %zu", v.getIndex());
    putPoint(tri.vertexLocations[v]);
    std::printf("\n");
  }
  for (Edge e : m.edges()) {
    std::printf("e %zu %zu %zu", e.getIndex(), e.halfedge().tailVertex().getIndex(), e.halfedge().tipVertex().getIndex());
    putBits(tri.edgeLengths[e]);
    std::printf(" %d\n", tri.normalCoordinates[e]);
  }
  for (Face f : m.faces()) {
    Halfedge h = f.halfedge();
    std::printf("f %zu %zu %zu %zu\n", f.getIndex(), h.vertex().getIndex(), h.next().vertex().getIndex(),
                h.next().next().vertex().getIndex());
  }
  if (roundabouts) {
    for (Halfedge h : m.halfedges()) std::printf("h %zu %d\n", h.getIndex(), tri.normalCoordinates.roundabouts[h]);
  }
}

static void putSummary(FixedInteger& tri) {
  std::printf("min_angle");
  putBits(tri.minAngleDegrees());
  std::printf("\ndelaunay %d\n", tri.isDelaunay() ? 1 : 0);
}

static void putSubdivision(FixedInteger& tri, bool withMesh, bool countsOnly = false) {
  CommonSubdivision& cs = tri.getCommonSubdivision();
  if (countsOnly) {
    size_t nV, nE, nF;
    std::tie(nV, nE, nF) = cs.elementCounts();
    std::printf("counts %zu %zu %zu\n", nV, nE, nF);
    return;
  }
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
  std::unique_ptr<ManifoldSurfaceMesh> meshPtr;
  std::unique_ptr<EdgeLengthGeometry> geomPtr;
  std::unique_ptr<VertexPositionGeometry> pg;
  std::tie(meshPtr, pg) = makeManifoldSurfaceMeshAndGeometry(faces, ps);
  pg->requireEdgeLengths();
  geomPtr.reset(new EdgeLengthGeometry(*meshPtr, pg->edgeLengths));
  ManifoldSurfaceMesh& mesh = *meshPtr;
  EdgeLengthGeometry& geom = *geomPtr;
  std::printf("faces %zu\n", faces.size());
  for (const auto& f : faces) std::printf("3 %zu %zu %zu\n", f[0], f[1], f[2]);
  std::printf("lengths %zu", mesh.nEdges());
  for (Edge e : mesh.edges()) putBits(geom.edgeLengths[e]);
  std::printf("\n");

  {
    FixedInteger tri(mesh, geom);
    std::printf("query init\n");
    putState(tri, true);
    std::printf("done\n");
  }

  {
    FixedInteger tri(mesh, geom);
    IntegerCoordinatesIntrinsicTriangulation own(mesh, geom);
    tri.flipToDelaunay();
    own.flipToDelaunay();
    for (Edge e : tri.mesh.edges()) {
      Edge o = own.mesh.edge(e.getIndex());
      if (tri.edgeLengths[e] != own.edgeLengths[o] || tri.normalCoordinates[e] != own.normalCoordinates[o])
        fail("geometry-central's own flipToDelaunay differs from the copy");
    }
    std::printf("query delaunay\n");
    putState(tri, true);
    putSummary(tri);
    std::printf("input_traces %zu\n", mesh.nEdges());
    for (Edge e : mesh.edges()) putPath(tri.traceInputHalfedgeAlongIntrinsic(e.halfedge()));
    std::vector<SurfacePoint> pts;
    for (size_t i = 0; i < tri.mesh.nFaces(); i += 7) {
      double a = 0.1 + 0.7 * std::fmod(0.37 * i, 1.0), b = (1 - a) * (0.2 + 0.6 * std::fmod(0.61 * i, 1.0));
      pts.push_back(SurfacePoint(tri.mesh.face(i), Vector3{a, b, 1 - a - b}));
    }
    for (size_t i = 3; i < tri.mesh.nEdges(); i += 23) pts.push_back(SurfacePoint(tri.mesh.edge(i), 0.3));
    std::printf("equivalent %zu\n", pts.size());
    for (const SurfacePoint& p : pts) {
      std::printf("pt");
      putPoint(p), putPoint(tri.equivalentPointOnInput(p));
      std::printf("\n");
    }
    putSubdivision(tri, true);
    std::printf("done\n");
  }

  {
    FixedInteger tri(mesh, geom);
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
    // a face point in each face around the edge vertex (crossings through
    // stretches that start at it)
    std::vector<Face> around;
    for (Face g : d.adjacentFaces()) around.push_back(g);
    for (Face g : around) {
      if (g.isDead()) continue;
      Vector3 gb{0.3, 0.3, 0.4};
      Vertex w = tri.insertVertex(SurfacePoint(g, gb));
      std::printf("op face %zu", g.getIndex());
      putBits(gb.x), putBits(gb.y), putBits(gb.z);
      std::printf(" %zu\n", w.getIndex());
      break;
    }
    Face g = tri.removeInsertedVertex(b);
    std::printf("op remove %zu %lld\n", b.getIndex(), g == Face() ? -1LL : (long long)g.getIndex());
    putState(tri, true);
    putSummary(tri);
    std::printf("input_traces %zu\n", mesh.nEdges());
    for (Edge e : mesh.edges()) putPath(tri.traceInputHalfedgeAlongIntrinsic(e.halfedge()));
    putSubdivision(tri, true);
    std::printf("intrinsic_traces %zu\n", m.nEdges());
    for (Edge e : m.edges()) putPath(tri.traceIntrinsicHalfedgeAlongInput(e.halfedge()));
    std::printf("done\n");
  }

  auto refine = [&](const char* q, double angle, double radius, size_t maxIns, bool marked) {
    FixedInteger tri(mesh, geom);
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
    putSubdivision(tri, false, std::string(q) != "refine");
    std::printf("done\n");
  };
  // == transfer functions (geometry-central's AttributeTransfer, on the
  // corrected triangulation): a function of the input's positions to the
  // refined triangulation and another back, both ways
  {
    FixedInteger tri(mesh, geom);
    tri.delaunayRefine();
    std::printf("query transfer\npositions %zu", mesh.nVertices());
    for (Vertex v : mesh.vertices()) {
      Vector3 p = pg->vertexPositions[v];
      putBits(p.x), putBits(p.y), putBits(p.z);
    }
    std::printf("\n");
    VertexData<double> f(mesh), g(mesh);
    for (Vertex v : mesh.vertices()) {
      Vector3 p = pg->vertexPositions[v];
      f[v] = std::sin(2. * p.x) + p.y * p.z;
      g[v] = std::cos(3. * p.y) + p.x;
    }
    VertexData<double> gB = tri.sampleFromInput(g);
    auto put = [&](const char* name, ManifoldSurfaceMesh& m, const VertexData<double>& x) {
      std::printf("%s %zu", name, m.nVertices());
      for (Vertex v : m.vertices()) putBits(x[v]);
      std::printf("\n");
    };
    AttributeTransfer transfer(tri);
    put("a_to_b_pointwise", *tri.intrinsicMesh, transfer.transferAtoB(f, TransferMethod::Pointwise));
    put("a_to_b_l2", *tri.intrinsicMesh, transfer.transferAtoB(f, TransferMethod::L2));
    put("b_to_a_pointwise", mesh, transfer.transferBtoA(gB, TransferMethod::Pointwise));
    put("b_to_a_l2", mesh, transfer.transferBtoA(gB, TransferMethod::L2));
    AttributeTransfer byPositions(tri.getCommonSubdivision(), *pg);
    put("a_to_b_l2_positions", *tri.intrinsicMesh, byPositions.transferAtoB(f, TransferMethod::L2));
    put("b_to_a_l2_positions", mesh, byPositions.transferBtoA(gB, TransferMethod::L2));
    std::printf("done\n");
  }

  // (the signpost driver covers refinement's variants; these exercise the
  // coordinates through it)
  double inf = std::numeric_limits<double>::infinity();
  if (variants) refine("refine", 25., inf, INVALID_IND, false);
  if (variants && name != "cap") {
    double mean = 0;
    for (Edge e : mesh.edges()) mean += geom.edgeLengths[e];
    mean /= mesh.nEdges();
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
