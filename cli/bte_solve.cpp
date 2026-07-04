#include <iostream>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "boundary_transport_elasticity/boundary_transport_elasticity_solver.h"

namespace {

bte::Vec3 parse_vec3(const YAML::Node& n) {
  return bte::Vec3(n[0].as<double>(), n[1].as<double>(), n[2].as<double>());
}

bte::BoundaryConditionSelectorRule parse_selector_rule(const YAML::Node& n) {
  bte::BoundaryConditionSelectorRule rule;
  rule.selector_type = n["type"].as<std::string>();
  if (rule.selector_type == "face_id") {
    rule.face_id = n["value"].as<int>();
  } else if (rule.selector_type == "face_name") {
    rule.face_name = n["name"].as<std::string>();
  }
  return rule;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: bte_solve <part.step> <case.yaml> [solution.bte]\n";
    return 1;
  }

  const std::string geometry_path = argv[1];
  const std::string case_path = argv[2];
  const std::string out_path = argc > 3 ? argv[3] : "solution.bte";

  const YAML::Node root = YAML::LoadFile(case_path);
  bte::BoundaryTransportElasticitySolver solver;
  solver.load_geometry(geometry_path);
  solver.set_material(
      root["material"]["E"].as<double>(),
      root["material"]["nu"].as<double>());

  for (const auto& bc : root["boundary_conditions"]) {
    const auto selector = parse_selector_rule(bc["selector"]);
    const bte::Vec3 value = parse_vec3(bc["value"]);
    const std::string kind = bc["kind"].as<std::string>();
    if (kind == "dirichlet") {
      solver.add_dirichlet_patch(selector, value);
    } else if (kind == "neumann") {
      solver.add_neumann_patch(selector, value);
    } else {
      throw std::runtime_error("Unsupported boundary condition kind: " + kind);
    }
  }

  const YAML::Node bt = root["boundary_transport"];
  solver.initialize_cache(bt["cache_sites"].as<int>(), bt["seed"] ? bt["seed"].as<uint64_t>() : 1ULL);
  bte::TransportOptions opts;
  const std::string mode = bt["mode"].as<std::string>();
  opts.mode = mode == "boundary_path_trace"
      ? bte::kSolverTransportBoundaryPathTrace
      : bte::kSolverTransportFixedPoint;
  if (opts.mode == bte::kSolverTransportFixedPoint) {
    opts.iterations = bt["iterations"].as<int>();
    opts.samples_per_site = bt["samples_per_site"].as<int>();
    opts.relaxation = bt["relaxation"].as<double>();
  } else {
    opts.paths_per_site = bt["paths_per_site"].as<int>();
    opts.max_depth = bt["max_depth"].as<int>();
  }
  opts.seed = bt["seed"] ? bt["seed"].as<uint64_t>() : 1ULL;
  if (bt["sample_buffer_size"]) {
    opts.sample_buffer_size = bt["sample_buffer_size"].as<int>();
  }

  solver.solve_boundary_transport(opts);
  solver.save_solution(out_path);
  std::cout << "saved " << out_path << "\n";
  return 0;
}
