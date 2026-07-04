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
    if (norm(obs.x) < 1.0e-3) {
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
  out.confidence = 1.0;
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
  out.confidence = 1.0;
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
  out.confidence = 1.0;
  return out;
}

ValidationSummary summarize_validation_case(const std::vector<ValidationObservation>& observations) {
  if (observations.empty()) {
    throw std::invalid_argument("Validation summary requires observations");
  }

  ValidationSummary out;
  out.displacement_error_norm = std::sqrt(mean_square_u_error(observations));
  out.stress_error_norm = std::sqrt(mean_square_stress_error(observations));
  out.displacement_variance_norm = mean_u_variance_norm(observations);

  for (const auto& obs : observations) {
    out.sample_count += obs.sample_count;
    out.runtime_seconds += obs.runtime_seconds;
  }
  out.sample_count /= static_cast<int>(observations.size());
  out.runtime_seconds /= static_cast<double>(observations.size());

  const double stderr = std::sqrt(std::max(out.displacement_variance_norm, 0.0));
  out.passes_confidence = out.displacement_error_norm <= 3.0 * stderr + 1.0e-12;
  out.failure_attribution = out.passes_confidence ? "within confidence bounds"
                                                  : attribute_failure(observations);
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
    sample.reference.confidence = 1.0;
    samples.push_back(sample);
  }
  return samples;
}

}  // namespace bte
