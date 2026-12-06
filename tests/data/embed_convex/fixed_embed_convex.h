// geometry-central's include/geometrycentral/surface/embed_convex.h and
// src/surface/embed_convex.cpp, renamed, with the port's corrections marked
// FIX (listed in reference.cpp beside this file); its messages removed.

#pragma once

#include "geometrycentral/surface/edge_length_geometry.h"
#include "geometrycentral/surface/integer_coordinates_intrinsic_triangulation.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"
#include "geometrycentral/numerical/linear_solvers.h"
#include "geometrycentral/utilities/elementary_geometry.h"

#include <queue>
using namespace std;

namespace geometrycentral {
namespace surface {

struct FixedEmbedConvexResult {
  std::unique_ptr<ManifoldSurfaceMesh> mesh;
  std::unique_ptr<VertexPositionGeometry> geometry;
  bool success = false; // obtained an isometric embedding
};

struct FixedEmbedConvexOptions {
  double initialStepSize = 1.;            // initial step size for optimization
  int maxSteps = 20;                      // maximum number of optimization steps
  int maxLineSearchSteps = 16;            // maximum number of line search steps
  double embeddingTolerance = 1e-3;       // maximum angle defect for any radial edge
  int maxNewtonIterations = 20;           // maximum number of steps for inner Newton solver
  int maxNewtonLineSearchSteps = 32;      // maximum number of line search steps for inner Newton solver
  double newtonTolerance = 1e-4;          // l2 norm of residual for convergence of Newton's method
  double metricConvexityTolerance = 1e-5; // how negative do we allow input Gaussian curvature to be?
  double edgeConvexityTolerance = 1e-3;   // how negative do we allow mean curvature to be?
  bool verbose = false;                   // whether to display diagnostic output
};
extern const FixedEmbedConvexOptions fixedDefaultEmbedConvexOptions;

// Find an embedding given lengths on edges
FixedEmbedConvexResult fixedEmbedConvex(ManifoldSurfaceMesh& triangulation, EdgeData<double>& edgeLengths,
                              FixedEmbedConvexOptions options = fixedDefaultEmbedConvexOptions);

// Find an embedding given 2D texture coordinates that define the
// intrinsic edge lengths.  NOTE: lengths that are not compatible
// across seams in the UV map will be averaged.
FixedEmbedConvexResult fixedEmbedConvex(ManifoldSurfaceMesh& triangulation, CornerData<Vector2>& textureCoordinates,
                              FixedEmbedConvexOptions options = fixedDefaultEmbedConvexOptions);

// Find an embedding given an intrinsic triangulation
FixedEmbedConvexResult fixedEmbedConvex(ManifoldSurfaceMesh& triangulation, IntrinsicGeometryInterface& intrinsicGeometry,
                              FixedEmbedConvexOptions options = fixedDefaultEmbedConvexOptions);

class FixedConvexEmbedder {
public:
  FixedConvexEmbedder(ManifoldSurfaceMesh& trianguation, EdgeData<double>& edgeLengths,
                 FixedEmbedConvexOptions options = fixedDefaultEmbedConvexOptions);
  FixedConvexEmbedder(ManifoldSurfaceMesh& trianguation, CornerData<Vector2>& textureCoordinates,
                 FixedEmbedConvexOptions options = fixedDefaultEmbedConvexOptions);
  FixedConvexEmbedder(ManifoldSurfaceMesh& trianguation, IntrinsicGeometryInterface& intrinsicGeometry,
                 FixedEmbedConvexOptions options = fixedDefaultEmbedConvexOptions);
  ~FixedConvexEmbedder();

  // Algorithm parameters
  FixedEmbedConvexOptions options;

  // Initialize the embedding, returning false if the
  // given triangulation and metric do not meet the
  // criteria for convex embedding (no boundary,
  // triangulated, genus zero, positive angle defect).
  bool init();

  // Embed the given metric, returning true if embedding was successful.
  // Note that this method "fails gracefully" in the sense that if we
  // don't find an embedding that meets the specified tolerance, we still
  // construct vertex positions that are as close as we could get, by
  // averaging the most recent corner coordinates.
  bool embed();

  // Take a single embedding step (for visualization/debugging)
  void stepEmbedding();

  // Compute extrinsic vertex positions at corners from the
  // current intrinsic embedding, stored in `localLayout`.
  // Also compute average coordinates at vertices, stored
  // in `embeding`.
  void refreshVertexCoordinates();

  // Original metric
  ManifoldSurfaceMesh& originalMesh;
  IntrinsicGeometryInterface* originalMetric;

  // Intrinsic triangulation used for the embedding
  IntegerCoordinatesIntrinsicTriangulation* intrinsicTriangulation;
  ManifoldSurfaceMesh* currentMesh; // points to intrinsicTriangulation->intrinsicMesh

  // Embedding
  VertexData<double> r;            // length of radial edges connecting each vertex to the central apex
  CornerData<Vector3> localLayout; // coordinates in R^3 for each corner of currentMesh (may be discontinuous)
  VertexData<Vector3> embedding; // coordinates in R^3 for each vertex of currentMesh (average of discontinuous values)
  Vector3 apex;                  // location of central vertex, making tetrahedra with each triangle

protected:
  bool isMetricConvex();    // do the input edge lengths exhibit vertex angle sums ≤ 2π?
  bool isEmbeddingConvex(); // does any boundary edge have negative curvature?

  double hessianOffDiagonal(Halfedge ij);
  double hessianDiagonal(Vertex i);
  std::pair<SparseMatrix<double>, bool> buildHessian();

  // Returns the minimum residual of the triangle
  // inequality at any corner; if this value is
  // negative, the triangle inequality has been violated.
  double minTriSlack();

  // Local geometry
  double l(Edge ij);        // length of boundary edge ij
  double l(Halfedge ij);    // length of boundary edge ij.edge()
  double alpha(Halfedge h); // dihedral angles around boundary edges
  double beta(Corner c);    // dihedral angles around radial edges
  double gamma(Corner ijk); // interior angle of boundary triangle ijk at corner i
  double theta(Edge ij);    // sum of dihedral angles around boundary edges
  double omega(Vertex i);   // sum of dihedral angles around interior edges
  double delta(Vertex i);   // angle defects at boundary vertices
  double kappa(Vertex i);   // curvature around interior edges
  double phi(Halfedge ij);  // interior angle at vertex a of triangle aij (where a is the apex)
  double rho(Halfedge ij);  // angle between boundary edge ij and the radius aj
  double circumradius(Face f);

  // These routines directly compute the cos/sin
  // of an angle, without trigonometric functions.
  double cosRho(Halfedge ij);                       // returns cosine of rho(ij)
  double cosGamma(Corner ij);                       // returns cosine of gamma(ijk)
  std::pair<double, double> cosSinRho(Halfedge ij); // returns cosine and sine of rho(ij)
  std::pair<double, double> cosSinGamma(Corner ij); // returns cosine and sine of gamma(ijk)

  // Utility functions
  double cot(double angle);
  double acosClamp(double angle);
  double interiorAngleCosine(double a, double b, double c);
  double interiorAngle(double a, double b, double c);

  // Initialization
  double initialRadius();
  bool initializeRadii();

  // Optimization
  bool solveNewton(VertexData<double> kappaStar);
  bool embeddingConverged(); // did optimization converge to the given tolerance?

  // Edge flipping
  void flipToConvex(); // try to flip all edges with negative mean curvature

  double lengthScale = 1.; // FIX 1: the mean edge length, set by init()

  // Keep track of whether originalMetric was locally
  // allocated, or points to an external instance
  bool originalMetricLocallyAllocated;
};

} // namespace surface
} // namespace geometrycentral

// ======== the implementation

namespace geometrycentral {
namespace surface {

// The default options
const FixedEmbedConvexOptions fixedDefaultEmbedConvexOptions;

FixedEmbedConvexResult fixedEmbedConvex(ManifoldSurfaceMesh& triangulation, EdgeData<double>& edgeLengths,
                              FixedEmbedConvexOptions options) {
  FixedEmbedConvexResult result;
  FixedConvexEmbedder embedder(triangulation, edgeLengths, options);

  if (!embedder.init()) {
    result.success = false;
    return result;
  }

  result.success = embedder.embed();
  embedder.refreshVertexCoordinates();
  result.mesh = embedder.currentMesh->copy();
  result.geometry = unique_ptr<VertexPositionGeometry>(
      new VertexPositionGeometry(*result.mesh, embedder.embedding.reinterpretTo(*result.mesh)));

  return result;
}

FixedEmbedConvexResult fixedEmbedConvex(ManifoldSurfaceMesh& triangulation, CornerData<Vector2>& uv, FixedEmbedConvexOptions options) {
  FixedEmbedConvexResult result;
  FixedConvexEmbedder embedder(triangulation, uv, options);

  if (!embedder.init()) {
    result.success = false;
    return result;
  }

  result.success = embedder.embed();
  embedder.refreshVertexCoordinates();
  result.mesh = embedder.currentMesh->copy();
  result.geometry = unique_ptr<VertexPositionGeometry>(
      new VertexPositionGeometry(*result.mesh, embedder.embedding.reinterpretTo(*result.mesh)));

  return result;
}

FixedEmbedConvexResult fixedEmbedConvex(ManifoldSurfaceMesh& triangulation, IntrinsicGeometryInterface& intrinsicGeometry,
                              FixedEmbedConvexOptions options) {
  FixedEmbedConvexResult result;
  FixedConvexEmbedder embedder(triangulation, intrinsicGeometry, options);

  if (!embedder.init()) {
    result.success = false;
    return result;
  }

  result.success = embedder.embed();
  embedder.refreshVertexCoordinates();
  result.mesh = embedder.currentMesh->copy();
  result.geometry = unique_ptr<VertexPositionGeometry>(
      new VertexPositionGeometry(*result.mesh, embedder.embedding.reinterpretTo(*result.mesh)));

  return result;
}

FixedConvexEmbedder::FixedConvexEmbedder(ManifoldSurfaceMesh& triangulation, EdgeData<double>& edgeLengths,
                               FixedEmbedConvexOptions embedderOptions)
    : originalMesh(triangulation) {
  originalMetric = new EdgeLengthGeometry(originalMesh, edgeLengths);
  originalMetricLocallyAllocated = true;

  intrinsicTriangulation = new IntegerCoordinatesIntrinsicTriangulation(originalMesh, *originalMetric);
  currentMesh = intrinsicTriangulation->intrinsicMesh.get();

  options = embedderOptions;
}

FixedConvexEmbedder::FixedConvexEmbedder(ManifoldSurfaceMesh& triangulation, CornerData<Vector2>& textureCoordinates,
                               FixedEmbedConvexOptions embedderOptions)
    : originalMesh(triangulation) {
  // measure average length of each edge in UV space
  EdgeData<double> edgeLengths(originalMesh);
  for (Edge ij : originalMesh.edges()) {
    Corner ijk = ij.halfedge().corner();
    Corner jki = ij.halfedge().next().corner();
    Corner jil = ij.halfedge().twin().corner();
    Corner ilj = ij.halfedge().twin().next().corner();
    double lij = (textureCoordinates[ijk] - textureCoordinates[jki]).norm();
    double lji = (textureCoordinates[jil] - textureCoordinates[ilj]).norm();
    edgeLengths[ij] = (lij + lji) / 2.;
  }

  originalMetric = new EdgeLengthGeometry(originalMesh, edgeLengths);
  originalMetricLocallyAllocated = true;

  intrinsicTriangulation = new IntegerCoordinatesIntrinsicTriangulation(originalMesh, *originalMetric);
  currentMesh = intrinsicTriangulation->intrinsicMesh.get();

  options = embedderOptions;
}

FixedConvexEmbedder::FixedConvexEmbedder(ManifoldSurfaceMesh& triangulation, IntrinsicGeometryInterface& intrinsicGeometry,
                               FixedEmbedConvexOptions embedderOptions)
    : originalMesh(triangulation) {
  originalMetric = &intrinsicGeometry;
  originalMetricLocallyAllocated = false;

  intrinsicTriangulation = new IntegerCoordinatesIntrinsicTriangulation(originalMesh, *originalMetric);
  currentMesh = intrinsicTriangulation->intrinsicMesh.get();

  options = embedderOptions;
}

FixedConvexEmbedder::~FixedConvexEmbedder() {
  if (originalMetricLocallyAllocated) {
    delete originalMetric;
  }
  delete intrinsicTriangulation;
}

bool FixedConvexEmbedder::init() {
  if (currentMesh->hasBoundary()) {
    return false;
  }
  if (!currentMesh->isTriangular()) {
    return false;
  }
  if (currentMesh->genus() != 0) {
    return false;
  }
  if (!isMetricConvex()) {
    return false;
  }

  // FIX 1: the mean edge length, the scale of the margins below
  {
    double total = 0.;
    for (Edge e : currentMesh->edges()) total += intrinsicTriangulation->edgeLengths[e];
    lengthScale = total / std::max<size_t>(1, currentMesh->nEdges());
  }
  // FIX 2: flipped by the triangulation itself (geometry-central flips its
  // mesh with simple IDT's flipToDelaunay, leaving its normal coordinates
  // stale)
  intrinsicTriangulation->flipToDelaunay();
  if (!initializeRadii()) {
    return false;
  }

  return true;
}

bool FixedConvexEmbedder::embed() {
  // Try to embed the surface
  int step;
  for (step = 0; step < options.maxSteps; step++) {
    stepEmbedding();
    if (embeddingConverged()) {
      break;
    }
  }

  if (step == options.maxSteps) {
    return false;
  }

  return true; // embedding succeeded
}

bool FixedConvexEmbedder::embeddingConverged() {

  // Check if the dihedral angle defect around all radial
  // edges is sufficiently close to zero (i.e., close to
  // being flat, and hence embeddable in ℝ³).
  for (Vertex i : currentMesh->vertices()) {
    if (abs(kappa(i)) > options.embeddingTolerance) {
      return false;
    }
  }
  return true;
}

// Check if the surface metric defined by the input
// edge lengths l is convex by seeing whether every
// vertex has nonnegative angle defect
bool FixedConvexEmbedder::isMetricConvex() {
  for (Vertex i : currentMesh->vertices()) {
    if (delta(i) < -options.metricConvexityTolerance) {
      return false;
    }
  }
  return true;
}

// Check if the generalized polyhedral metric defined
// by the current radii r is convex by seeing if any
// boundary edge is concave
bool FixedConvexEmbedder::isEmbeddingConvex() {
  for (Edge e : currentMesh->edges()) {
    if (M_PI - theta(e) < -options.edgeConvexityTolerance) {
      return false;
    }
  }
  return true;
}

// The smallest possible radius R is the maximum
// circumradius of any triangle, since any shorter R
// will not define a valid tetrahedron above the
// maximal-radius triangle.
double FixedConvexEmbedder::initialRadius() {
  double R = 0.;
  for (Face ijk : currentMesh->faces()) {
    double Rijk = circumradius(ijk);
    R = max(R, Rijk);
  }
  return R;
}

// Find a sufficiently large initial radius R so
// that all tetrahedra are well-defined and the
// boundary (mean) curvature is positive.
bool FixedConvexEmbedder::initializeRadii() {
  // initial radii for a convex metric
  r = VertexData<double>(*currentMesh);
  double R = initialRadius();
  const double initRadiusFactor = 1.5;
  bool polytopeIsValid = false;
  while (true) {
    for (Vertex i : currentMesh->vertices()) {
      r[i] = R;
    }

    polytopeIsValid = isEmbeddingConvex();
    if (!polytopeIsValid) {
      if( options.verbose ) {
      }
    }

    for (Vertex i : currentMesh->vertices()) {
      if (kappa(i) < -1e-3 || delta(i) < kappa(i)) {
        polytopeIsValid = false;
        break;
      }
    }

    if (polytopeIsValid) {
      break;
    }

    if (R > 1e16 * lengthScale) { // FIX 1: relative
      if( options.verbose ) {
      }
      return false;
    }

    R *= initRadiusFactor;
  }

  if( options.verbose ) {
  }

  if (!isEmbeddingConvex()) {
    if( options.verbose ) {
    }
  }

  return true;
}

// Solve the nonlinear equation
//
//    κ(r) - κ* = 0
//
// for r, using Newton's method.  Specifically,
// starting from the current radii r, we iterate
// the expression
//
//    r ← r − J⁻¹|ᵣ(κ(r)−κ*),
//
// where J⁻¹|ᵣ is the Jacobian ∂κ/∂r evaluated at
// the current r.  The values of r are updated
// in-place, and the geometry is updated to reflect
// this change in radii.
//
// Returns true if and only if the solve succeeded.
bool FixedConvexEmbedder::solveNewton(VertexData<double> kappaStar) {
  size_t n = currentMesh->nVertices();

  int iteration;
  for (iteration = 0; iteration < options.maxNewtonIterations; iteration++) {
    // Evaluate u = κ(r)−κ*
    Vector<double> u(n);
    for (Vertex i : currentMesh->vertices()) {
      size_t I = i.getIndex();
      u[I] = kappa(i) - kappaStar[I];
    }

    // Check for convergence
    if (u.norm() < options.newtonTolerance) {
      if( options.verbose ) {
      }
      break;
    }

    // Evaluate J⁻¹|ᵣ
    SparseMatrix<double> J;
    bool failed;
    tie(J, failed) = buildHessian();

    if (failed) {
      if( options.verbose ) {
      }
      return false;
    }

    // Solve J|ᵣ v = u
    Vector<double> v = solveSquare(J, u);

    // Subtract r ← r − τv
    double tau = 1.;
    VertexData<double> r0 = r;
    for (int step = 0; step < options.maxNewtonLineSearchSteps; step++) {
      for (Vertex i : currentMesh->vertices()) {
        size_t I = i.getIndex();
        r[i] = r0[i] - tau * v[I];
      }
      if (minTriSlack() < 1e-3 * lengthScale) { // FIX 1: relative (geometry-central: 1e-3)
        r = r0;
        tau *= .5;
      } else {
        break;
      }
    }
  }

  if (iteration == options.maxNewtonIterations) {
    if( options.verbose ) {
    }
    return false;
  }
  return true; // Newton's method converged
}

// Use Newton's method to find radii with prescribed curvature
void FixedConvexEmbedder::stepEmbedding() {
  // Perform gradient descent κₙ₊₁ = κₙ - τ κₙ on the objective
  // ‖κ‖², using a backtracing line search to determine the step
  // size τ, and using Newton's method to find radii rₙ₊₁ corresponding
  // to the next step κₙ₊₁.  If Newton's method fails, we take a
  // smaller step.

  VertexData<double> r0 = r;            // radii at start of current step
  double tau = options.initialStepSize; // current step size
  const double beta = .5;               // backtracking parameter

  for (int step = 0; step < options.maxLineSearchSteps; step++) {
    // Compute next desired curvatures
    VertexData<double> kappaStar(*currentMesh);
    for (Vertex i : currentMesh->vertices()) {
      kappaStar[i] = (1. - tau) * kappa(i);
    }

    // Attempt to solve for radii r that exhibit
    // the curvatures kappaStar, using Newton's method.
    // (This method updates the radii r in place.)
    bool success = solveNewton(kappaStar);

    // finalize this step if successful
    if (success) {
      flipToConvex();
      break;       // done with line search
    } else {       // otherwise, try again
      r = r0;      // reset the radii
      tau *= beta; // shrink the time step
    }
  }
}

double FixedConvexEmbedder::hessianOffDiagonal(Halfedge ij) {
  Halfedge ji = ij.twin();

  return (cot(alpha(ij)) + cot(alpha(ji))) / (l(ij) * sin(rho(ij)) * sin(rho(ji)));
}

double FixedConvexEmbedder::hessianDiagonal(Vertex i) {
  double sum = 0.;
  for (Halfedge ji : i.incomingHalfedges()) {
    Vertex j = ji.vertex();
    Halfedge ij = ji.twin();
    if (j == i) { // self-edge
      sum += l(ji) * (cot(alpha(ji)) + cot(alpha(ij))) / (r[i] * r[i] * sin(rho(ji)) * sin(rho(ji))) / 2.;
    } else { // ordinary edge ( i != j )
      sum += cos(phi(ij)) * hessianOffDiagonal(ij);
    }
  }
  return -sum;
}

pair<SparseMatrix<double>, bool> FixedConvexEmbedder::buildHessian() {
  typedef Eigen::Triplet<double> entry;
  vector<entry> entries;
  bool failed = false;

  // Off-diagonal entries.
  // Note that multiple edges may have the same
  // endpoints, which is accounted for by the fact
  // that Eigen will automatically sum contributions
  // from entries with the same row/column indices.
  for (Halfedge ij : currentMesh->halfedges()) {
    size_t I = ij.tipVertex().getIndex();
    size_t J = ij.tailVertex().getIndex();
    if (I != J) { // self-edges don't correspond to off-diagonals
      double Hij = hessianOffDiagonal(ij);
      entries.push_back(entry(I, J, Hij));
      if (isinf(Hij) || isnan(Hij)) {
        failed = true;
        break;
      }
    }
  }

  // Diagonal entries.
  // Unlike off-diagonals, there is only ever one
  // vertex corresponding to each diagonal entry.
  for (Vertex i : currentMesh->vertices()) {
    size_t I = i.getIndex();
    double Hii = hessianDiagonal(i);
    entries.push_back(entry(I, I, Hii));
    if (isinf(Hii) || isnan(Hii)) {
      failed = true;
      break;
    }
  }

  size_t n = currentMesh->nVertices();
  SparseMatrix<double> hessH(n, n);

  if (!failed) {
    hessH.setFromTriplets(entries.begin(), entries.end());
  }

  return pair<SparseMatrix<double>, bool>(hessH, failed);
}


double FixedConvexEmbedder::minTriSlack() {
  double m = numeric_limits<double>::max();

  for (Halfedge ij : currentMesh->halfedges()) {
    Vertex i = ij.vertex();
    Vertex j = ij.next().vertex();

    m = min(m, l(ij) + r[i] - r[j]);
    m = min(m, r[i] + r[j] - l(ij));
    m = min(m, r[j] + l(ij) - r[i]);
  }

  return m;
}

// Returns the interior angle of the boundary triangle ijk at corner i
double FixedConvexEmbedder::gamma(Corner ijk) {
  Halfedge ij = ijk.halfedge();
  Halfedge jk = ij.next();
  Halfedge ki = jk.next();

  return interiorAngle(l(jk), l(ij), l(ki));
}

double FixedConvexEmbedder::cosGamma(Corner ijk) {
  Halfedge ij = ijk.halfedge();
  Halfedge jk = ij.next();
  Halfedge ki = jk.next();

  return interiorAngleCosine(l(jk), l(ij), l(ki));
}

// Returns the cosine and sine of gamma(ijk)
pair<double, double> FixedConvexEmbedder::cosSinGamma(Corner ijk) {
  Halfedge ij = ijk.halfedge();
  Halfedge jk = ij.next();
  Halfedge ki = jk.next();

  double c = max(-1., min(1., interiorAngleCosine(l(jk), l(ij), l(ki))));
  double s = sqrt(max(0., 1. - c * c));

  return pair<double, double>(c, s);
}


// Returns the angle between boundary edge ij and the radius aj
double FixedConvexEmbedder::rho(Halfedge ij) {
  Vertex i = ij.vertex();
  Vertex j = ij.next().vertex();

  return interiorAngle(r[i], l(ij), r[j]);
}

// Returns the cosine of rho(ij)
double FixedConvexEmbedder::cosRho(Halfedge ij) {
  Vertex i = ij.vertex();
  Vertex j = ij.next().vertex();

  return interiorAngleCosine(r[i], l(ij), r[j]);
}

// Returns the cosine and sine of rho(ij)
pair<double, double> FixedConvexEmbedder::cosSinRho(Halfedge ij) {
  Vertex i = ij.vertex();
  Vertex j = ij.next().vertex();

  double c = max(-1., min(1., interiorAngleCosine(r[i], l(ij), r[j])));
  double s = sqrt(max(0., 1. - c * c));

  return pair<double, double>(c, s);
}

// Returns the interior angle at vertex a of triangle aij (where a is the apex)
double FixedConvexEmbedder::phi(Halfedge ij) {
  Vertex i = ij.vertex();
  Vertex j = ij.next().vertex();

  return interiorAngle(l(ij), r[i], r[j]);
}

// Returns the intrinsic length of edge ij
double FixedConvexEmbedder::l(Edge ij) { return intrinsicTriangulation->edgeLengths[ij]; }

// Returns the intrinsic length of ij.edge()
double FixedConvexEmbedder::l(Halfedge ij) { return intrinsicTriangulation->edgeLengths[ij.edge()]; }

// Returns the dihedral angle around boundary edge ij, on the side containing the halfedge
double FixedConvexEmbedder::alpha(Halfedge ij) {
  Halfedge ji = ij.twin();
  Halfedge ki = ij.next().next();
  Corner ijk = ij.corner();

  double cRhoKI = cosRho(ki);

  double cRhoJI, sRhoJI;
  tie(cRhoJI, sRhoJI) = cosSinRho(ji);

  double cGammaIJK, sGammaIJK;
  tie(cGammaIJK, sGammaIJK) = cosSinGamma(ijk);

  return acosClamp((cRhoKI - cRhoJI * cGammaIJK) / (sRhoJI * sGammaIJK));
}

// Returns the dihedral angle around radius ai, between j and k
double FixedConvexEmbedder::beta(Corner ijk) {
  Halfedge ji = ijk.halfedge().twin();
  Halfedge ki = ijk.halfedge().next().next();

  double cGammaIJK = cosGamma(ijk);

  double cRhoJI, sRhoJI;
  tie(cRhoJI, sRhoJI) = cosSinRho(ji);

  double cRhoKI, sRhoKI;
  tie(cRhoKI, sRhoKI) = cosSinRho(ki);

  return acosClamp((cGammaIJK - cRhoJI * cRhoKI) / (sRhoJI * sRhoKI));
}

double FixedConvexEmbedder::theta(Edge ij) {
  double sum = 0.;
  for (Halfedge h : ij.adjacentHalfedges()) {
    sum += alpha(h);
  }
  return sum;
}

double FixedConvexEmbedder::omega(Vertex i) {
  double sum = 0.;
  for (Corner c : i.adjacentCorners()) {
    sum += beta(c);
  }
  return sum;
}

double FixedConvexEmbedder::delta(Vertex i) {
  double sum = 2. * M_PI;
  for (Corner c : i.adjacentCorners()) {
    sum -= gamma(c);
  }
  return sum;
}

double FixedConvexEmbedder::kappa(Vertex i) { return 2. * M_PI - omega(i); }

double FixedConvexEmbedder::cot(double angle) { return cos(angle) / sin(angle); } // as the port

double FixedConvexEmbedder::acosClamp(double angle) {
  double angleClamp = max(-1., min(1., angle));
  return acos(angleClamp);
}

// Returns the cosine of the angle opposite edge a, assuming a,b,c satisfy the triangle inequality.
double FixedConvexEmbedder::interiorAngleCosine(double a, double b, double c) {
  return (b * b + c * c - a * a) / (2. * b * c);
}

// Returns the angle opposite edge a, assuming a,b,c satisfy the triangle inequality.
double FixedConvexEmbedder::interiorAngle(double a, double b, double c) { return acosClamp(interiorAngleCosine(a, b, c)); }

double FixedConvexEmbedder::circumradius(Face f) {
  Halfedge ij = f.halfedge();
  Halfedge jk = ij.next();
  Halfedge ki = jk.next();

  double A = triangleArea(l(ij), l(jk), l(ki));
  double R = l(ij) * l(jk) * l(ki) / (4. * A);

  return R;
}

// Flips any edge with a negative dihedral angle
void FixedConvexEmbedder::flipToConvex() {
  // Enqueue all edges, and keep track
  // of which edges are in the queue
  queue<Edge> Q;
  EdgeData<bool> inQ(*currentMesh, true);
  for (Edge ij : currentMesh->edges()) {
    Q.push(ij);
  }

  // Flip nonconvex edges until none remain
  int nFlips = 0;
  while (!Q.empty()) {
    Edge ij = Q.front();
    Q.pop();
    inQ[ij] = false;

    if (theta(ij) > M_PI + options.edgeConvexityTolerance) {
      if (intrinsicTriangulation->flipEdgeIfPossible(ij)) {
        // Enqueue neighbors if not already in queue
        Edge jk = ij.halfedge().next().edge();
        Edge ki = ij.halfedge().next().next().edge();
        Edge il = ij.halfedge().twin().next().edge();
        Edge lj = ij.halfedge().twin().next().next().edge();
        if (jk != ij && !inQ[jk]) {
          Q.push(jk);
          inQ[jk] = true;
        }
        if (ki != ij && !inQ[ki]) {
          Q.push(ki);
          inQ[ki] = true;
        }
        if (il != ij && !inQ[il]) {
          Q.push(il);
          inQ[il] = true;
        }
        if (lj != ij && !inQ[lj]) {
          Q.push(lj);
          inQ[lj] = true;
        }
        nFlips++;
      } else {
        if( options.verbose ) {
        }
      }
    }
  }

  if( options.verbose ) {
  }
}

void FixedConvexEmbedder::refreshVertexCoordinates() {

  // Compute coordinates at each triangle corner by incrementally
  // laying out tetrahedra defined by the radii.  Note that if the
  // generalized polyhedral metric has nonzero curvature along radial
  // edges, these tetrahedra will not all agree in three-dimensional space.
  localLayout = CornerData<Vector3>(*currentMesh);
  CornerData<Vector3>& x(localLayout); // shorthand for "localLayout"

  // Embed the tetrahedron corresponding to the first triangle
  Face ijk = currentMesh->face(0);
  Halfedge ij = ijk.halfedge();
  Halfedge jk = ij.next();
  Halfedge ki = jk.next();
  Corner i = ij.corner();
  Corner j = jk.corner();
  Corner k = ki.corner();
  double Lai = r[i.vertex()];
  double Laj = r[j.vertex()];
  double Lak = r[k.vertex()];
  double cosThetaI = interiorAngleCosine(l(jk), l(ki), l(ij));
  double sinThetaI = sqrt(1. - cosThetaI * cosThetaI);
  x[i] = Vector3{0., 0., 0.};
  x[j] = Vector3{l(ij), 0., 0.};
  x[k] = Vector3{l(ki) * cosThetaI, l(ki) * sinThetaI, 0.};
  apex = tetFourthPoint(x[i], x[j], x[k], Lai, Laj, Lak);

  // Perform breadth-first traversal to incrementally embed neighboring tets
  queue<Halfedge> Q;
  FaceData<bool> visited(*currentMesh, false); // keep track of which tets have been visited
  visited[ijk] = true;
  if (!visited[ij.twin().face()]) {
    Q.push(ij.twin());
    visited[ij.twin().face()] = true;
  }
  if (!visited[jk.twin().face()]) {
    Q.push(jk.twin());
    visited[jk.twin().face()] = true;
  }
  if (!visited[ki.twin().face()]) {
    Q.push(ki.twin());
    visited[ki.twin().face()] = true;
  }
  while (!Q.empty()) {
    ij = Q.front();
    Q.pop();
    jk = ij.next();
    ki = jk.next();
    i = ij.corner();
    j = jk.corner();
    k = ki.corner();
    ijk = ij.face();

    x[i] = x[ij.twin().next().corner()];
    x[j] = x[ij.twin().corner()];
    x[k] = tetFourthPoint(x[i], apex, x[j], l(ki), r[k.vertex()], l(jk));

    if (!visited[jk.twin().face()]) {
      Q.push(jk.twin());
      visited[jk.twin().face()] = true;
    }
    if (!visited[ki.twin().face()]) {
      Q.push(ki.twin());
      visited[ki.twin().face()] = true;
    }
  }

  // Average corner values to final vertex values
  embedding = VertexData<Vector3>(*currentMesh);
  for (Vertex i : currentMesh->vertices()) {
    embedding[i] = Vector3{0., 0., 0.};
    for (Corner ijk : i.adjacentCorners()) {
      embedding[i] += localLayout[ijk];
    }
    embedding[i] /= i.degree();
  }
}

} // namespace surface
} // namespace geometrycentral
