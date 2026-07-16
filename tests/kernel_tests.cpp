#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/core/tensors.h"
#include "boundary_transport_elasticity/core/vec_math.h"
#include "boundary_transport_elasticity/kernels/kelvin.h"
#include "boundary_transport_elasticity/query/stress_recovery.h"
#include "tests/test_utils.h"

namespace bte::test {

#if defined(BTE_WITH_CUDA)
struct KernelParityResult {
  Mat3 U;
  Mat3 T;
  Tensor3 gradU;
  Tensor3 gradT;
};

KernelParityResult evaluate_on_gpu(Vec3 x, Vec3 y, Vec3 n_y, Material mat);
#endif

void kelvin_is_symmetric() {
  const Material mat{1.0, 0.3};
  const Mat3 U = kelvin_U_cpu(Vec3(1.0, -0.5, 0.75), Vec3(-0.2, 0.3, -0.4), mat);
  require_close(U, transpose(U), 1.0e-13, "Kelvin displacement kernel must be symmetric");
}

void kelvin_scales_like_inverse_r() {
  const Material mat{1.0, 0.3};
  const Vec3 y(0.0, 0.0, 0.0);
  const Mat3 near = kelvin_U_cpu(Vec3(1.0, 0.0, 0.0), y, mat);
  const Mat3 far = kelvin_U_cpu(Vec3(2.0, 0.0, 0.0), y, mat);
  const double ratio = frobenius_norm(near) / frobenius_norm(far);
  require_close(ratio, 2.0, 1.0e-12, "Kelvin displacement kernel should scale as 1/R");
}

void grad_u_matches_finite_difference() {
  const Material mat{1.0, 0.3};
  const Vec3 x(0.9, -0.4, 0.2);
  const Vec3 y(-0.1, 0.3, -0.2);
  const Tensor3 analytic = grad_x_U_cpu(x, y, mat);

  const double h = 1.0e-6;
  Tensor3 finite_difference;
  for (int axis = 0; axis < 3; ++axis) {
    Vec3 step(0.0, 0.0, 0.0);
    step[axis] = h;
    const Mat3 plus = kelvin_U_cpu(x + step, y, mat);
    const Mat3 minus = kelvin_U_cpu(x - step, y, mat);
    const Mat3 deriv = (plus - minus) / (2.0 * h);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        finite_difference(i, j, axis) = deriv[i][j];
      }
    }
  }
  require_close(analytic, finite_difference, 1.0e-8, "Analytic grad_x_U should match finite differences");
}

void rigid_translation_has_zero_strain_and_stress() {
  const Material mat{1.0, 0.3};
  Mat3 grad_u;
  const Mat3 strain = strain_from_grad_u(grad_u);
  const Mat3 stress = stress_from_grad_u(grad_u, mat);
  require_close(frobenius_norm(strain), 0.0, 1.0e-15, "Rigid translation must have zero strain");
  require_close(frobenius_norm(stress), 0.0, 1.0e-15, "Rigid translation must have zero stress");
}

void affine_displacement_recovers_expected_strain_and_stress() {
  const Material mat{2.0, 0.25};
  Mat3 A;
  A[0][0] = 0.3;
  A[0][1] = -0.2;
  A[0][2] = 0.1;
  A[1][0] = 0.5;
  A[1][1] = -0.4;
  A[1][2] = 0.7;
  A[2][0] = -0.6;
  A[2][1] = 0.2;
  A[2][2] = 0.9;

  const Mat3 strain = strain_from_grad_u(A);
  const Mat3 expected_strain = 0.5 * (A + transpose(A));
  require_close(strain, expected_strain, 1.0e-15, "Affine displacement strain recovery failed");

  const Mat3 stress = stress_from_grad_u(A, mat);
  const Mat3 expected_stress = stress_from_strain(expected_strain, mat);
  require_close(stress, expected_stress, 1.0e-15, "Affine displacement stress recovery failed");
}

void traction_and_derivative_are_finite() {
  const Material mat{1.0, 0.3};
  const Vec3 x(0.8, -0.6, 0.4);
  const Vec3 y(-0.3, 0.2, 0.1);
  const Vec3 n_y = normalized(Vec3(0.4, -0.7, 0.2));
  const Mat3 T = kelvin_T_cpu(x, y, n_y, mat);
  const Tensor3 gradT = grad_x_T_cpu(x, y, n_y, mat);
  require(std::isfinite(frobenius_norm(T)), "Traction kernel should be finite away from coincidence");
  require(std::isfinite(frobenius_norm(gradT)), "grad_x_T should be finite away from coincidence");
}

#if defined(BTE_WITH_CUDA)
void cpu_cuda_match() {
  const Material mat{1.0, 0.3};
  const Vec3 x(0.7, -0.1, 0.5);
  const Vec3 y(-0.4, 0.6, -0.2);
  const Vec3 n_y = normalized(Vec3(0.2, -0.9, 0.3));

  const KernelParityResult gpu = evaluate_on_gpu(x, y, n_y, mat);
  require_close(kelvin_U_cpu(x, y, mat), gpu.U, 1.0e-12, "CPU/GPU kelvin_U mismatch");
  require_close(kelvin_T_cpu(x, y, n_y, mat), gpu.T, 1.0e-11, "CPU/GPU kelvin_T mismatch");
  require_close(grad_x_U_cpu(x, y, mat), gpu.gradU, 1.0e-11, "CPU/GPU grad_x_U mismatch");
  require_close(grad_x_T_cpu(x, y, n_y, mat), gpu.gradT, 1.0e-8, "CPU/GPU grad_x_T mismatch");
}
#endif

void boundary_eval_face_uv_returns_correct_point_and_weight();
void boundary_sampling_preserves_area_weights_for_equal_area_box_faces();
void conditioned_sampling_biases_toward_near_faces_and_keeps_pdf_positive();
void boundary_face_descriptors_round_trip_count_and_area();
void boundary_cache_initializes_from_sampler_sites();
void boundary_cache_tracks_mean_variance_and_sample_count();
void boundary_cache_nearest_query_returns_closest_site();
void boundary_cache_rbf_query_blends_local_sites();
void transport_operator_annihilates_rigid_translation();
void solver_flags_iid_nodes_divergent_and_stratified_nodes_convergent();
void stochastic_solver_recovers_spherical_shell();
void solver_detects_pure_neumann_and_handles_the_rigid_nullspace();
void tensile_block_matches_uniform_stress_solution();
void boundary_path_tracer_produces_finite_response();
void boundary_path_tracer_cache_termination_reduces_variance();
void throughput_clamping_is_off_by_default_and_reported_when_on();
void field_query_returns_finite_outputs_for_batched_queries();
void field_query_displacement_variance_drops_with_more_samples();
void field_query_reports_usable_stress_away_from_boundary();
void kelvin_reference_matches_kernel_formula();
void affine_reference_matches_closed_form_strain_and_stress();
void spherical_shell_reference_matches_boundary_pressures();
void convergence_fit_routine_recovers_slope_from_known_powerlaw();
void validation_gate_uses_accuracy_not_its_own_variance();
void failure_attribution_uses_distance_to_boundary_not_origin();
void external_fem_csv_loader_reads_reference_points();
void face_name_selector_updates_boundary_conditions();
void solution_io_round_trip_preserves_cache_entries();
void query_and_visualization_exports_write_files();

// Phase 1 invariant tests (tests/invariant_tests.cpp).
void traction_identity_sphere_interior_and_exterior();
void traction_identity_box_interior_and_exterior();
void representation_formula_recovers_affine_field();
void analytic_grad_x_T_matches_fd_at_moderate_r_and_beats_it_near_field();

// Phase 2a sampler gate (tests/sampler_moment_tests.cpp).
void sampler_reproduces_sphere_area_moments();
void sampler_reproduces_box_area_moments();
void sampler_covers_every_box_face();
void sampler_pdf_matches_sampling_jacobian();
void geometry_constructors_produce_outward_normals();

#if defined(BTE_WITH_CUDA)
// Solver-level CPU/GPU parity (tests/backend_parity_tests.cpp).
void transport_cpu_cuda_parity();
void query_cpu_cuda_parity();
void path_tracer_cpu_cuda_parity();
#endif

}  // namespace bte::test

int main() {
  using namespace bte::test;

  const std::vector<std::pair<std::string, std::function<void()>>> tests = {
      {"kelvin_is_symmetric", kelvin_is_symmetric},
      {"kelvin_scales_like_inverse_r", kelvin_scales_like_inverse_r},
      {"grad_u_matches_finite_difference", grad_u_matches_finite_difference},
      {"rigid_translation_has_zero_strain_and_stress", rigid_translation_has_zero_strain_and_stress},
      {"affine_displacement_recovers_expected_strain_and_stress", affine_displacement_recovers_expected_strain_and_stress},
      {"traction_and_derivative_are_finite", traction_and_derivative_are_finite},
      {"traction_identity_sphere_interior_and_exterior", traction_identity_sphere_interior_and_exterior},
      {"traction_identity_box_interior_and_exterior", traction_identity_box_interior_and_exterior},
      {"representation_formula_recovers_affine_field", representation_formula_recovers_affine_field},
      {"analytic_grad_x_T_matches_fd_at_moderate_r_and_beats_it_near_field", analytic_grad_x_T_matches_fd_at_moderate_r_and_beats_it_near_field},
      {"sampler_reproduces_sphere_area_moments", sampler_reproduces_sphere_area_moments},
      {"sampler_reproduces_box_area_moments", sampler_reproduces_box_area_moments},
      {"sampler_covers_every_box_face", sampler_covers_every_box_face},
      {"sampler_pdf_matches_sampling_jacobian", sampler_pdf_matches_sampling_jacobian},
      {"geometry_constructors_produce_outward_normals", geometry_constructors_produce_outward_normals},
#if defined(BTE_WITH_CUDA)
      {"cpu_cuda_match", cpu_cuda_match},
      {"transport_cpu_cuda_parity", transport_cpu_cuda_parity},
      {"query_cpu_cuda_parity", query_cpu_cuda_parity},
      {"path_tracer_cpu_cuda_parity", path_tracer_cpu_cuda_parity},
#endif
      {"boundary_eval_face_uv_returns_correct_point_and_weight", boundary_eval_face_uv_returns_correct_point_and_weight},
      {"boundary_sampling_preserves_area_weights_for_equal_area_box_faces", boundary_sampling_preserves_area_weights_for_equal_area_box_faces},
      {"conditioned_sampling_biases_toward_near_faces_and_keeps_pdf_positive", conditioned_sampling_biases_toward_near_faces_and_keeps_pdf_positive},
      {"boundary_face_descriptors_round_trip_count_and_area", boundary_face_descriptors_round_trip_count_and_area},
      {"boundary_cache_initializes_from_sampler_sites", boundary_cache_initializes_from_sampler_sites},
      {"boundary_cache_tracks_mean_variance_and_sample_count", boundary_cache_tracks_mean_variance_and_sample_count},
      {"boundary_cache_nearest_query_returns_closest_site", boundary_cache_nearest_query_returns_closest_site},
      {"boundary_cache_rbf_query_blends_local_sites", boundary_cache_rbf_query_blends_local_sites},
      {"transport_operator_annihilates_rigid_translation", transport_operator_annihilates_rigid_translation},
      {"solver_flags_iid_nodes_divergent_and_stratified_nodes_convergent", solver_flags_iid_nodes_divergent_and_stratified_nodes_convergent},
      {"stochastic_solver_recovers_spherical_shell", stochastic_solver_recovers_spherical_shell},
      {"solver_detects_pure_neumann_and_handles_the_rigid_nullspace", solver_detects_pure_neumann_and_handles_the_rigid_nullspace},
      {"tensile_block_matches_uniform_stress_solution", tensile_block_matches_uniform_stress_solution},
      {"boundary_path_tracer_produces_finite_response", boundary_path_tracer_produces_finite_response},
      {"boundary_path_tracer_cache_termination_reduces_variance", boundary_path_tracer_cache_termination_reduces_variance},
      {"throughput_clamping_is_off_by_default_and_reported_when_on", throughput_clamping_is_off_by_default_and_reported_when_on},
      {"field_query_returns_finite_outputs_for_batched_queries", field_query_returns_finite_outputs_for_batched_queries},
      {"field_query_displacement_variance_drops_with_more_samples", field_query_displacement_variance_drops_with_more_samples},
      {"field_query_reports_usable_stress_away_from_boundary", field_query_reports_usable_stress_away_from_boundary},
      {"kelvin_reference_matches_kernel_formula", kelvin_reference_matches_kernel_formula},
      {"affine_reference_matches_closed_form_strain_and_stress", affine_reference_matches_closed_form_strain_and_stress},
      {"spherical_shell_reference_matches_boundary_pressures", spherical_shell_reference_matches_boundary_pressures},
      {"convergence_fit_routine_recovers_slope_from_known_powerlaw", convergence_fit_routine_recovers_slope_from_known_powerlaw},
      {"validation_gate_uses_accuracy_not_its_own_variance", validation_gate_uses_accuracy_not_its_own_variance},
      {"failure_attribution_uses_distance_to_boundary_not_origin", failure_attribution_uses_distance_to_boundary_not_origin},
      {"external_fem_csv_loader_reads_reference_points", external_fem_csv_loader_reads_reference_points},
      {"face_name_selector_updates_boundary_conditions", face_name_selector_updates_boundary_conditions},
      {"solution_io_round_trip_preserves_cache_entries", solution_io_round_trip_preserves_cache_entries},
      {"query_and_visualization_exports_write_files", query_and_visualization_exports_write_files},
  };

  for (const auto& test_case : tests) {
    try {
      test_case.second();
      std::cout << "[PASS] " << test_case.first << '\n';
    } catch (const std::exception& ex) {
      std::cerr << "[FAIL] " << test_case.first << ": " << ex.what() << '\n';
      return 1;
    }
  }

  return 0;
}
