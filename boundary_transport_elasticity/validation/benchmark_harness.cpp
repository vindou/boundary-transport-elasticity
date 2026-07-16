#include "boundary_transport_elasticity/validation/benchmark_harness.h"

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "boundary_transport_elasticity/kernels/kelvin.h"
#include "boundary_transport_elasticity/query/stress_recovery.h"

namespace bte {

namespace {

std::vector<std::string> split_csv_line(const std::string& line) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string cell;
  while (std::getline(ss, cell, ',')) {
    out.push_back(cell);
  }
  return out;
}

double mean_square_u_error(const std::vector<ValidationObservation>& observations) {
  double accum = 0.0;
  for (const auto& obs : observations) {
    accum += norm_sq(obs.estimate.u_mean - obs.reference.u_mean);
  }
  return accum / static_cast<double>(observations.size());
}

double mean_square_stress_error(const std::vector<ValidationObservation>& observations) {
  double accum = 0.0;
  for (const auto& obs : observations) {
    accum += std::pow(frobenius_norm(obs.estimate.stress_mean - obs.reference.stress_mean), 2.0);
  }
  return accum / static_cast<double>(observations.size());
}

double mean_u_variance_norm(const std::vector<ValidationObservation>& observations) {
  double accum = 0.0;
  for (const auto& obs : observations) {
    accum += obs.estimate.u_var.x + obs.estimate.u_var.y + obs.estimate.u_var.z;
  }
  return accum / static_cast<double>(observations.size());
}

std::string attribute_failure(const std::vector<ValidationObservation>& observations) {
  bool near_boundary = false;
  bool high_stress_var = false;
  bool high_u_var = false;
  for (const auto& obs : observations) {
    const double grad_var = frobenius_norm(obs.estimate.grad_u_var);
    if (grad_var > 1.0e-2) {
      high_stress_var = true;
    }
    if ((obs.estimate.u_var.x + obs.estimate.u_var.y + obs.estimate.u_var.z) > 1.0e-2) {
      high_u_var = true;
    }
    // True distance to Gamma, supplied by the caller. v1 tested norm(obs.x), i.e.
    // the distance from the ORIGIN, and reported it as "near-singular geometry".
    if (obs.distance_to_boundary >= 0.0 && obs.distance_to_boundary < 1.0e-3) {
      near_boundary = true;
    }
  }

  if (high_stress_var) {
    return "stress derivative variance";
  }
  if (high_u_var) {
    return "boundary response variance";
  }
  if (near_boundary) {
    return "near-singular geometry";
  }
  return "BC singularity or model bias";
}

}  // namespace

QueryOutput kelvin_reference_solution(const KelvinReferenceCase& ref, Material mat) {
  QueryOutput out;
  out.u_mean = kelvin_U_cpu(ref.x, ref.y, mat) * ref.force;
  // Analytic reference: exact, so the CI is zero-width and there are no MC samples.
  out.sample_count = 0;
  out.u_ci.lo = norm(out.u_mean);
  out.u_ci.hi = norm(out.u_mean);
  return out;
}

QueryOutput affine_reference_solution(const AffineReferenceCase& ref, Material mat) {
  QueryOutput out;
  out.u_mean = ref.A * ref.x;
  out.grad_u_mean = ref.A;
  out.strain_mean = strain_from_grad_u(ref.A);
  out.stress_mean = stress_from_grad_u(ref.A, mat);
  out.von_mises_mean = std::sqrt(std::max(
      0.0,
      0.5 * (
          std::pow(out.stress_mean[0][0] - out.stress_mean[1][1], 2.0) +
          std::pow(out.stress_mean[1][1] - out.stress_mean[2][2], 2.0) +
          std::pow(out.stress_mean[2][2] - out.stress_mean[0][0], 2.0) +
          6.0 * (
              std::pow(out.stress_mean[0][1], 2.0) +
              std::pow(out.stress_mean[1][2], 2.0) +
              std::pow(out.stress_mean[0][2], 2.0)))));
  // Analytic reference: exact, so the CI is zero-width and there are no MC samples.
  out.sample_count = 0;
  out.u_ci.lo = norm(out.u_mean);
  out.u_ci.hi = norm(out.u_mean);
  return out;
}

QueryOutput spherical_shell_reference_solution(const SphericalShellReferenceCase& ref, Material mat) {
  if (!(ref.inner_radius > 0.0 && ref.outer_radius > ref.inner_radius &&
        ref.query_radius >= ref.inner_radius && ref.query_radius <= ref.outer_radius)) {
    throw std::invalid_argument("Invalid spherical shell reference case radii");
  }

  const double a = ref.inner_radius;
  const double b = ref.outer_radius;
  const double pi = ref.inner_pressure;
  const double po = ref.outer_pressure;
  const double r = ref.query_radius;
  const double nu = mat.nu;
  const double E = mat.E;

  const double A = (a * a * a * pi - b * b * b * po) / (b * b * b - a * a * a);
  const double B = (a * a * a * b * b * b * (pi - po)) / (b * b * b - a * a * a);
  const double radial_displacement =
      ((1.0 - 2.0 * nu) * A * r + (1.0 + nu) * B / (2.0 * r * r)) / E;
  const double sigma_rr = A - B / (r * r * r);
  const double sigma_tt = A + B / (2.0 * r * r * r);

  QueryOutput out;
  out.u_mean = Vec3(radial_displacement, 0.0, 0.0);
  out.stress_mean[0][0] = sigma_rr;
  out.stress_mean[1][1] = sigma_tt;
  out.stress_mean[2][2] = sigma_tt;
  out.von_mises_mean = std::sqrt(
      0.5 * (
          std::pow(sigma_rr - sigma_tt, 2.0) +
          std::pow(sigma_tt - sigma_tt, 2.0) +
          std::pow(sigma_tt - sigma_rr, 2.0)));
  // Analytic reference: exact, so the CI is zero-width and there are no MC samples.
  out.sample_count = 0;
  out.u_ci.lo = norm(out.u_mean);
  out.u_ci.hi = norm(out.u_mean);
  return out;
}

ValidationSummary summarize_validation_case(
    const std::vector<ValidationObservation>& observations,
    double accuracy_tolerance) {
  if (observations.empty()) {
    throw std::invalid_argument("Validation summary requires observations");
  }

  ValidationSummary out;
  out.displacement_error_norm = std::sqrt(mean_square_u_error(observations));
  out.stress_error_norm = std::sqrt(mean_square_stress_error(observations));
  out.displacement_variance_norm = mean_u_variance_norm(observations);

  // Reference magnitudes, so the gate is a RELATIVE accuracy against the reference
  // rather than an absolute number whose meaning depends on the load scale.
  double ref_u_sq = 0.0;
  double ref_s_sq = 0.0;
  for (const auto& obs : observations) {
    ref_u_sq += norm_sq(obs.reference.u_mean);
    const double sn = frobenius_norm(obs.reference.stress_mean);
    ref_s_sq += sn * sn;
    out.sample_count += obs.sample_count;
    out.runtime_seconds += obs.runtime_seconds;
  }
  const double n = static_cast<double>(observations.size());
  out.sample_count /= static_cast<int>(observations.size());
  out.runtime_seconds /= n;

  const double ref_u = std::sqrt(ref_u_sq / n);
  const double ref_s = std::sqrt(ref_s_sq / n);
  out.displacement_relative_error =
      ref_u > 0.0 ? out.displacement_error_norm / ref_u : out.displacement_error_norm;
  out.stress_relative_error =
      ref_s > 0.0 ? out.stress_error_norm / ref_s : out.stress_error_norm;

  // THE GATE: absolute accuracy against the reference. Variance cannot buy a pass.
  out.passes_accuracy = out.displacement_relative_error <= accuracy_tolerance;

  // DIAGNOSTIC ONLY: is the error consistent with the estimator's own noise? Reported
  // next to the gate so "converged" is distinguishable from "too noisy to tell".
  out.noise_floor = std::sqrt(std::max(out.displacement_variance_norm, 0.0));
  out.sigma_consistent = out.displacement_error_norm <= 3.0 * out.noise_floor + 1.0e-12;

  if (out.passes_accuracy) {
    out.failure_attribution = "within accuracy tolerance";
  } else if (out.sigma_consistent) {
    // Error is large but so is the noise: the budget is too small to conclude
    // anything, which is a different failure from a biased estimator.
    out.failure_attribution = "insufficient sample budget (error within noise floor)";
  } else {
    out.failure_attribution = attribute_failure(observations);
  }
  return out;
}

double fit_monte_carlo_convergence_slope(
    const std::vector<int>& sample_counts,
    const std::vector<double>& errors) {
  if (sample_counts.size() != errors.size() || sample_counts.size() < 2) {
    throw std::invalid_argument("Convergence fit requires matched sample/error vectors with at least two points");
  }

  double sx = 0.0;
  double sy = 0.0;
  double sxx = 0.0;
  double sxy = 0.0;
  const double n = static_cast<double>(sample_counts.size());
  for (std::size_t i = 0; i < sample_counts.size(); ++i) {
    const double x = std::log(static_cast<double>(sample_counts[i]));
    const double y = std::log(errors[i]);
    sx += x;
    sy += y;
    sxx += x * x;
    sxy += x * y;
  }
  const double denom = n * sxx - sx * sx;
  if (std::abs(denom) < 1.0e-18) {
    throw std::runtime_error("Degenerate convergence-fit data");
  }
  return (n * sxy - sx * sy) / denom;
}

std::vector<ExternalFemSample> load_external_fem_reference_csv(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Failed to open FEM reference CSV: " + path);
  }

  std::string line;
  std::getline(in, line);
  std::vector<ExternalFemSample> samples;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const std::vector<std::string> cols = split_csv_line(line);
    if (cols.size() < 10) {
      throw std::runtime_error("FEM reference CSV row has too few columns: " + line);
    }
    ExternalFemSample sample;
    sample.x = Vec3(std::stod(cols[0]), std::stod(cols[1]), std::stod(cols[2]));
    sample.reference.u_mean = Vec3(std::stod(cols[3]), std::stod(cols[4]), std::stod(cols[5]));
    sample.reference.stress_mean[0][0] = std::stod(cols[6]);
    sample.reference.stress_mean[1][1] = std::stod(cols[7]);
    sample.reference.stress_mean[2][2] = std::stod(cols[8]);
    sample.reference.von_mises_mean = std::stod(cols[9]);
    sample.reference.sample_count = 0;
    sample.reference.u_ci.lo = norm(sample.reference.u_mean);
    sample.reference.u_ci.hi = norm(sample.reference.u_mean);
    samples.push_back(sample);
  }
  return samples;
}

}  // namespace bte
