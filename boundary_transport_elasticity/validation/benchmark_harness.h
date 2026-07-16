#pragma once

#include <string>
#include <vector>

#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/core/tensors.h"
#include "boundary_transport_elasticity/core/vec_math.h"
#include "boundary_transport_elasticity/query/field_query.h"

namespace bte {

struct KelvinReferenceCase {
  Vec3 x;
  Vec3 y;
  Vec3 force;
};

struct AffineReferenceCase {
  Vec3 x;
  Mat3 A;
};

struct SphericalShellReferenceCase {
  double inner_radius = 0.0;
  double outer_radius = 0.0;
  double inner_pressure = 0.0;
  double outer_pressure = 0.0;
  double query_radius = 0.0;
};

struct ExternalFemSample {
  Vec3 x;
  QueryOutput reference;
};

struct ValidationObservation {
  Vec3 x;
  QueryOutput estimate;
  QueryOutput reference;
  int sample_count = 0;
  double runtime_seconds = 0.0;
  // True distance from x to the boundary Gamma, supplied by the caller (which owns
  // the geometry). v1 used norm(x) -- the distance from the ORIGIN -- and called it
  // "near-singular geometry", which is simply a different quantity.
  double distance_to_boundary = -1.0;
};

struct ValidationSummary {
  // --- accuracy vs the reference: this is the gate ---
  double displacement_error_norm = 0.0;      // absolute RMS error
  double displacement_relative_error = 0.0;  // RMS error / RMS reference magnitude
  double stress_error_norm = 0.0;
  double stress_relative_error = 0.0;
  bool passes_accuracy = false;              // relative error <= tolerance

  // --- estimator noise: DIAGNOSTIC ONLY, never a pass criterion ---
  double displacement_variance_norm = 0.0;
  double noise_floor = 0.0;                  // sqrt(variance): the MC noise floor
  // True when the error is statistically consistent with the estimator's own noise
  // (error <= 3 sigma). Reported ALONGSIDE the accuracy gate so convergence can be
  // distinguished from noise. v1 used THIS as the pass criterion, which meant a
  // high-variance estimator passed automatically and variance masked bias.
  bool sigma_consistent = false;

  int sample_count = 0;
  double runtime_seconds = 0.0;
  double convergence_slope = 0.0;
  std::string failure_attribution;
};

QueryOutput kelvin_reference_solution(const KelvinReferenceCase& ref, Material mat);
QueryOutput affine_reference_solution(const AffineReferenceCase& ref, Material mat);
QueryOutput spherical_shell_reference_solution(const SphericalShellReferenceCase& ref, Material mat);

// `accuracy_tolerance` is the ABSOLUTE gate: the case passes only when the relative
// displacement error against the reference is within it. Sigma-consistency is
// computed too, but only as a separate diagnostic -- it can never produce a pass.
ValidationSummary summarize_validation_case(
    const std::vector<ValidationObservation>& observations,
    double accuracy_tolerance = 0.02);
double fit_monte_carlo_convergence_slope(
    const std::vector<int>& sample_counts,
    const std::vector<double>& errors);
std::vector<ExternalFemSample> load_external_fem_reference_csv(const std::string& path);

}  // namespace bte
