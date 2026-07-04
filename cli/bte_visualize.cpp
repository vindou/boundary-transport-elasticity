#include <iostream>
#include <string>

#include "boundary_transport_elasticity/boundary_transport_elasticity_solver.h"
#include "boundary_transport_elasticity/cache/cache_io.h"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: bte_visualize <solution.bte> [out.ply]\n";
    return 1;
  }

  const std::string solution_path = argv[1];
  const std::string out_path = argc > 2 ? argv[2] : "solution_cache.ply";

  bte::BoundaryTransportElasticitySolver solver;
  solver.load_solution(solution_path);
  bte::export_cache_ply(out_path, solver.cache());
  std::cout << "saved " << out_path << "\n";
  return 0;
}
