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
};

struct ValidationSummary {
  double displacement_error_norm = 0.0;
  double stress_error_norm = 0.0;
  double displacement_variance_norm = 0.0;
  int sample_count = 0;
  double runtime_seconds = 0.0;
  double convergence_slope = 0.0;
  bool passes_confidence = false;
  std::string failure_attribution;
};

QueryOutput kelvin_reference_solution(const KelvinReferenceCase& ref, Material mat);
QueryOutput affine_reference_solution(const AffineReferenceCase& ref, Material mat);
QueryOutput spherical_shell_reference_solution(const SphericalShellReferenceCase& ref, Material mat);

ValidationSummary summarize_validation_case(const std::vector<ValidationObservation>& observations);
double fit_monte_carlo_convergence_slope(
    const std::vector<int>& sample_counts,
    const std::vector<double>& errors);
std::vector<ExternalFemSample> load_external_fem_reference_csv(const std::string& path);

}  // namespace bte
