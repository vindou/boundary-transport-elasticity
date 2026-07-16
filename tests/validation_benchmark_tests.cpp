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

// NOTE ON SCOPE: this tests the log-log FIT ROUTINE against a known power law. It is
// NOT a convergence test of the solver -- feeding exact synthetic data to a fitter and
// calling the result a convergence result is precisely the tautology v1 shipped. The
// real gate (slope from REAL solver output landing in [-0.6,-0.4]) is a Phase 5 item
// and is NOT yet met; see docs/VALIDATION.md.
void convergence_fit_routine_recovers_slope_from_known_powerlaw() {
  const std::vector<int> samples = {64, 256, 1024, 4096};
  const std::vector<double> errors = {0.125, 0.0625, 0.03125, 0.015625};
  const double slope = fit_monte_carlo_convergence_slope(samples, errors);
  require_close(slope, -0.5, 1.0e-12, "Fit routine must recover the -1/2 slope of exact data");

  // And it must not be fooled by a different exponent -- otherwise the test above
  // could pass with a routine that simply returns -0.5.
  const std::vector<double> quarter = {0.5, 0.35355339059327373, 0.25, 0.17677669529663687};
  const double slope4 = fit_monte_carlo_convergence_slope(samples, quarter);
  require_close(slope4, -0.25, 1.0e-9, "Fit routine must recover a -1/4 slope too");
}

// The validation gate must key on ACCURACY vs the reference, never on the estimator's
// own variance. v1 used `error <= 3*sigma` as the pass criterion, so a high-variance
// estimator passed automatically and variance masked bias. This test encodes exactly
// that bug: the first case PASSED under v1 and must FAIL now.
void validation_gate_uses_accuracy_not_its_own_variance() {
  ValidationObservation noisy;
  noisy.x = Vec3(0.2, 0.2, 0.2);
  noisy.reference.u_mean = Vec3(1.0, 0.0, 0.0);
  noisy.estimate.u_mean = Vec3(0.5, 0.0, 0.0);  // 50% wrong
  noisy.estimate.u_var = Vec3(1.0, 0.0, 0.0);   // ...but 3*sigma = 3.0 covers it
  noisy.sample_count = 128;
  noisy.runtime_seconds = 0.5;

  const ValidationSummary s = summarize_validation_case({noisy}, 0.02);
  require(!s.passes_accuracy,
          "A 50% error must fail the accuracy gate no matter how large the variance is");
  require(s.sigma_consistent,
          "This case IS within its own 3-sigma noise -- the diagnostic v1 mistook for a pass");
  require(s.displacement_relative_error > 0.4,
          "Relative displacement error should be ~50%");
  require(s.failure_attribution == "insufficient sample budget (error within noise floor)",
          "A too-noisy-to-tell case must be attributed as a budget problem, not model bias");
  require(s.sample_count == 128, "Validation summary sample count mismatch");
  require(s.runtime_seconds == 0.5, "Validation summary runtime mismatch");

  // A genuinely accurate estimator passes.
  ValidationObservation good = noisy;
  good.estimate.u_mean = Vec3(1.005, 0.0, 0.0);  // 0.5% error
  good.estimate.u_var = Vec3(1.0e-8, 0.0, 0.0);
  const ValidationSummary g = summarize_validation_case({good}, 0.02);
  require(g.passes_accuracy, "A 0.5% error must pass a 2% accuracy gate");
  require(g.failure_attribution == "within accuracy tolerance", "Passing attribution mismatch");

  // A biased LOW-variance estimator must fail and be attributed to bias, not budget.
  ValidationObservation biased = noisy;
  biased.estimate.u_mean = Vec3(0.5, 0.0, 0.0);
  biased.estimate.u_var = Vec3(1.0e-10, 0.0, 0.0);
  const ValidationSummary b = summarize_validation_case({biased}, 0.02);
  require(!b.passes_accuracy, "A confidently wrong estimator must fail");
  require(!b.sigma_consistent, "A 50% error with tiny variance is NOT within its noise");
  require(b.failure_attribution != "insufficient sample budget (error within noise floor)",
          "A low-variance biased estimator must not be excused as a budget problem");
}

// attribute_failure must use the true distance to Gamma. v1 tested norm(obs.x) -- the
// distance from the ORIGIN -- and reported it as "near-singular geometry", so a point
// near the origin of a large part was mislabelled while a point actually touching the
// boundary was not.
void failure_attribution_uses_distance_to_boundary_not_origin() {
  ValidationObservation obs;
  obs.reference.u_mean = Vec3(1.0, 0.0, 0.0);
  obs.estimate.u_mean = Vec3(0.5, 0.0, 0.0);  // fails the gate
  obs.estimate.u_var = Vec3(1.0e-10, 0.0, 0.0);
  obs.sample_count = 64;

  // Far from the origin, but hard against the boundary -> near-singular geometry.
  obs.x = Vec3(100.0, 0.0, 0.0);
  obs.distance_to_boundary = 1.0e-6;
  require(summarize_validation_case({obs}, 0.02).failure_attribution == "near-singular geometry",
          "A point at the boundary must be attributed near-singular even when far from the origin");

  // At the origin, but with plenty of clearance -> NOT near-singular.
  obs.x = Vec3(0.0, 0.0, 0.0);
  obs.distance_to_boundary = 1.0;
  require(summarize_validation_case({obs}, 0.02).failure_attribution != "near-singular geometry",
          "A point at the origin with clearance must NOT be attributed near-singular");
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
