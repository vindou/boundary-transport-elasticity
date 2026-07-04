#include <chrono>
#include <iostream>
#include <string>
#include <vector>

#include "boundary_transport_elasticity/transport/stochastic_boundary_solver.h"
#include "boundary_transport_elasticity/query/field_query.h"
#include "boundary_transport_elasticity/validation/benchmark_harness.h"
#include "boundary_transport_elasticity/validation/reference_cases.h"
#include "boundary_transport_elasticity/geometry/analytic_surfaces.h"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: bte_benchmark <kelvin|affine|spherical_shell|fem_csv> [path]\n";
    return 1;
  }

  const std::string mode = argv[1];
  const bte::Material mat{1.0, 0.3};

  if (mode == "kelvin") {
    const auto ref = bte::make_kelvin_reference_case(
        bte::Vec3(1.0, 0.0, 0.0),
        bte::Vec3(0.0, 0.0, 0.0),
        bte::Vec3(1.0, 0.0, 0.0));
    const auto out = bte::kelvin_reference_solution(ref, mat);
    std::cout << "kelvin_u,"
              << out.u_mean.x << "," << out.u_mean.y << "," << out.u_mean.z << "\n";
    return 0;
  }

  if (mode == "affine") {
    bte::Mat3 A;
    A[0][0] = 0.1;
    A[1][1] = -0.05;
    A[2][2] = 0.2;
    const auto ref = bte::make_affine_reference_case(bte::Vec3(0.2, 0.3, 0.4), A);
    const auto out = bte::affine_reference_solution(ref, mat);
    std::cout << "affine_vm," << out.von_mises_mean << "\n";
    return 0;
  }

  if (mode == "spherical_shell") {
    const auto ref = bte::make_spherical_shell_reference_case(0.5, 1.0, 1.0, 0.0, 0.75);
    const auto out = bte::spherical_shell_reference_solution(ref, mat);
    std::cout << "spherical_shell_ur," << out.u_mean.x << "\n";
    std::cout << "spherical_shell_sigma_rr," << out.stress_mean[0][0] << "\n";
    std::cout << "spherical_shell_sigma_tt," << out.stress_mean[1][1] << "\n";
    return 0;
  }

  if (mode == "fem_csv") {
    if (argc < 3) {
      std::cerr << "usage: bte_benchmark fem_csv <reference.csv>\n";
      return 1;
    }
    const auto samples = bte::load_external_fem_reference_csv(argv[2]);
    std::cout << "fem_samples," << samples.size() << "\n";
    return 0;
  }

  std::cerr << "unknown benchmark mode: " << mode << "\n";
  return 1;
}
