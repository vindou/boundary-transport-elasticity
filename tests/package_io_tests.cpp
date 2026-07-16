#include <cstdio>
#include <fstream>
#include <vector>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/cache/cache_io.h"
#include "boundary_transport_elasticity/geometry/analytic_surfaces.h"
#include "boundary_transport_elasticity/geometry/bc_selectors.h"
#include "tests/test_utils.h"

namespace bte::test {

void face_name_selector_updates_boundary_conditions() {
  BoundaryCondition bc;
  BoundaryRepresentation brep = make_box_boundary(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), bc);

  BoundaryConditionSelectorRule rule;
  rule.selector_type = "face_name";
  rule.face_name = "face_3";
  rule.bc.bc_type = kBoundaryConditionDirichlet;
  rule.bc.prescribed_u = Vec3(1.0, 0.0, 0.0);

  apply_boundary_condition_rules(&brep, {rule});
  bool matched = false;
  for (const auto& face : brep.faces) {
    if (face->face_name() == "face_3") {
      matched = true;
      require(face->boundary_condition().bc_type == kBoundaryConditionDirichlet, "face_name selector should update BC type");
    }
  }
  require(matched, "Expected generated face name was not present");
}

void solution_io_round_trip_preserves_cache_entries() {
  BoundaryCondition bc;
  BoundarySampler sampler(make_box_boundary(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), bc));
  BoundaryResponseCache cache = BoundaryResponseCache::initialize_from_sampler(sampler, 8, 3);
  cache.accumulate_sample(0, Vec3(1.0, 2.0, 3.0));

  SolutionMetadata meta;
  meta.geometry_type = "step";
  meta.geometry_path = "/tmp/fake.step";
  meta.material = Material{1.0, 0.3};
  meta.face_descriptors = sampler.build_face_descriptors();

  const char* path = "/tmp/test_solution.bte";
  save_boundary_cache_solution(path, meta, cache);

  SolutionMetadata loaded_meta;
  BoundaryResponseCache loaded_cache;
  load_boundary_cache_solution(path, &loaded_meta, &loaded_cache);
  require(loaded_cache.size() == cache.size(), "Loaded cache should preserve entry count");
  require_close(loaded_cache.entries()[0].q_mean.x, cache.entries()[0].q_mean.x, 1.0e-12, "Loaded cache q_mean mismatch");
  require(loaded_meta.face_descriptors.size() == meta.face_descriptors.size(), "Loaded metadata should preserve face descriptors");
  std::remove(path);
}

void query_and_visualization_exports_write_files() {
  const char* csv_path = "/tmp/query_points.csv";
  const char* ply_path = "/tmp/query_points.ply";
  const char* vtk_path = "/tmp/query_points.vtk";
  const char* cache_ply_path = "/tmp/cache_points.ply";

  std::vector<Vec3> points = {Vec3(0.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0)};
  std::vector<QueryOutput> outputs(2);
  outputs[0].u_mean = Vec3(1.0, 0.0, 0.0);
  outputs[0].von_mises_mean = 2.0;
  outputs[0].sample_count = 128;
  outputs[0].u_ci = Interval{0.9, 1.1};
  outputs[1].u_mean = Vec3(0.0, 1.0, 0.0);
  outputs[1].von_mises_mean = 3.0;
  outputs[1].sample_count = 128;
  outputs[1].u_ci = Interval{0.8, 1.2};

  export_query_results_csv(csv_path, points, outputs);
  export_query_results_ply(ply_path, points, outputs);
  export_query_results_vtk(vtk_path, points, outputs);

  BoundaryCondition bc;
  BoundarySampler sampler(make_box_boundary(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), bc));
  BoundaryResponseCache cache = BoundaryResponseCache::initialize_from_sampler(sampler, 4, 9);
  export_cache_ply(cache_ply_path, cache);

  std::ifstream csv(csv_path);
  std::ifstream ply(ply_path);
  std::ifstream vtk(vtk_path);
  std::ifstream cache_ply(cache_ply_path);
  require(csv.good() && ply.good() && vtk.good() && cache_ply.good(), "Expected export files were not created");

  std::remove(csv_path);
  std::remove(ply_path);
  std::remove(vtk_path);
  std::remove(cache_ply_path);
}

}  // namespace bte::test
