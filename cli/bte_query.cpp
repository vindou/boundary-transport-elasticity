#include <iostream>
#include <string>

#include "boundary_transport_elasticity/boundary_transport_elasticity_solver.h"
#include "boundary_transport_elasticity/cache/cache_io.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: bte_query <solution.bte> <points.csv> [out.csv]\n";
    return 1;
  }

  const std::string solution_path = argv[1];
  const std::string points_path = argv[2];
  const std::string out_csv = argc > 3 ? argv[3] : "query_results.csv";

  bte::BoundaryTransportElasticitySolver solver;
  solver.load_solution(solution_path);
  const auto points = bte::load_query_points_csv(points_path);

  bte::QueryOptions opts;
  const auto outputs = solver.query_points(points, opts);
  bte::export_query_results_csv(out_csv, points, outputs);

  const std::string stem = out_csv.substr(0, out_csv.find_last_of('.'));
  bte::export_query_results_ply(stem + ".ply", points, outputs);
  bte::export_query_results_vtk(stem + ".vtk", points, outputs);
  std::cout << "saved " << out_csv << ", " << stem << ".ply, " << stem << ".vtk\n";
  return 0;
}
