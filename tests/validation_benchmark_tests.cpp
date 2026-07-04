#include <cstdio>
#include <fstream>
#include <vector>

#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/core/tensors.h"
#include "boundary_transport_elasticity/kernels/kelvin.h"
#include "boundary_transport_elasticity/query/stress_recovery.h"
#include "boundary_transport_elasticity/validation/benchmark_harness.h"
#include "boundary_transport_elasticity/validation/reference_cases.h"
#include "tests/test_utils.h"

namespace bte::test {

void kelvin_reference_matches_kernel_formula() {
  const Material mat{1.0, 0.3};
  const auto ref = make_kelvin_reference_case(
      Vec3(1.0, 0.0, 0.0),
      Vec3(0.0, 0.0, 0.0),
      Vec3(2.0, -1.0, 0.5));
  const QueryOutput out = kelvin_reference_solution(ref, mat);
  const Vec3 expected = kelvin_U_cpu(ref.x, ref.y, mat) * ref.force;
  require_close(out.u_mean.x, expected.x, 1.0e-12, "Kelvin reference x mismatch");
  require_close(out.u_mean.y, expected.y, 1.0e-12, "Kelvin reference y mismatch");
  require_close(out.u_mean.z, expected.z, 1.0e-12, "Kelvin reference z mismatch");
}

void affine_reference_matches_closed_form_strain_and_stress() {
  const Material mat{2.0, 0.25};
  Mat3 A;
  A[0][0] = 0.3;
  A[0][1] = -0.2;
  A[1][0] = 0.4;
  A[2][2] = 0.5;
  const QueryOutput out = affine_reference_solution(make_affine_reference_case(Vec3(1.0, 2.0, 3.0), A), mat);
  require_close(out.grad_u_mean, A, 1.0e-15, "Affine grad mismatch");
  require_close(out.strain_mean, strain_from_grad_u(A), 1.0e-15, "Affine strain mismatch");
  require_close(out.stress_mean, stress_from_grad_u(A, mat), 1.0e-15, "Affine stress mismatch");
}

void spherical_shell_reference_matches_boundary_pressures() {
  const Material mat{1.0, 0.3};
  const auto inner = spherical_shell_reference_solution(
      make_spherical_shell_reference_case(0.5, 1.0, 2.0, 0.5, 0.5), mat);
  const auto outer = spherical_shell_reference_solution(
      make_spherical_shell_reference_case(0.5, 1.0, 2.0, 0.5, 1.0), mat);
  require_close(inner.stress_mean[0][0], -2.0, 1.0e-12, "Inner shell radial stress should match inner pressure");
  require_close(outer.stress_mean[0][0], -0.5, 1.0e-12, "Outer shell radial stress should match outer pressure");
}

void convergence_fit_recovers_half_order_decay() {
  const std::vector<int> samples = {64, 256, 1024, 4096};
  const std::vector<double> errors = {0.125, 0.0625, 0.03125, 0.015625};
  const double slope = fit_monte_carlo_convergence_slope(samples, errors);
  require_close(slope, -0.5, 1.0e-12, "Monte Carlo convergence slope mismatch");
}

void validation_summary_uses_confidence_bounds_and_failure_attribution() {
  ValidationObservation obs;
  obs.x = Vec3(0.2, 0.2, 0.2);
  obs.estimate.u_mean = Vec3(1.0, 0.0, 0.0);
  obs.reference.u_mean = Vec3(1.1, 0.0, 0.0);
  obs.estimate.u_var = Vec3(0.01, 0.0, 0.0);
  obs.estimate.grad_u_var[0][0] = 0.02;
  obs.sample_count = 128;
  obs.runtime_seconds = 0.5;
  const ValidationSummary summary = summarize_validation_case({obs});
  require(summary.sample_count == 128, "Validation summary sample count mismatch");
  require(summary.runtime_seconds == 0.5, "Validation summary runtime mismatch");
  require(!summary.failure_attribution.empty(), "Validation summary should report an attribution");
}

void external_fem_csv_loader_reads_reference_points() {
  const char* path = "/tmp/bte_fem_reference.csv";
  {
    std::ofstream out(path);
    out << "x,y,z,ux,uy,uz,sxx,syy,szz,vm\n";
    out << "0,0,0,1,2,3,4,5,6,7\n";
  }

  const auto samples = load_external_fem_reference_csv(path);
  require(samples.size() == 1, "FEM CSV loader should read one sample");
  require_close(samples[0].reference.u_mean.x, 1.0, 1.0e-12, "FEM CSV displacement mismatch");
  require_close(samples[0].reference.von_mises_mean, 7.0, 1.0e-12, "FEM CSV von Mises mismatch");
  std::remove(path);
}

}  // namespace bte::test
