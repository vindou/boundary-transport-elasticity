#pragma once

#include <memory>
#include <string>
#include <vector>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/cache/cache_io.h"
#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/geometry/bc_selectors.h"
#include "boundary_transport_elasticity/geometry/boundary_sampler.h"
#include "boundary_transport_elasticity/query/field_query.h"
#include "boundary_transport_elasticity/transport/boundary_path_tracer.h"
#include "boundary_transport_elasticity/transport/stochastic_boundary_solver.h"

namespace bte {

enum SolverTransportMode {
  kSolverTransportFixedPoint = 0,
  kSolverTransportBoundaryPathTrace = 1,
};

struct TransportOptions {
  SolverTransportMode mode = kSolverTransportFixedPoint;
  int iterations = 1;
  int samples_per_site = 32;
  double relaxation = 0.2;
  uint64_t seed = 1;
  int sample_buffer_size = 4096;

  int paths_per_site = 128;
  int max_depth = 4;
  int source_samples_per_b = 1;
  double russian_roulette_continue_probability = 0.8;
  double clamp_max_throughput = 0.0;
  double cache_termination_radius = 0.0;
  int cache_termination_min_sample_count = 0;
};

struct QueryOptions {
  int samples_per_point = 1024;
  uint64_t seed = 1;
  int sample_buffer_size = 4096;
  double min_boundary_clearance = 1.0e-4;
};

class BoundaryTransportElasticitySolver {
 public:
  void load_geometry(const std::string& path);
  void set_material(double E, double nu);
  void add_dirichlet_patch(const BoundaryConditionSelectorRule& selector, Vec3 value);
  void add_neumann_patch(const BoundaryConditionSelectorRule& selector, Vec3 value);

  void initialize_cache(int n_sites, uint64_t seed = 1);
  void solve_boundary_transport(const TransportOptions& opts);

  QueryOutput query_point(Vec3 x, const QueryOptions& opts) const;
  std::vector<QueryOutput> query_points(const std::vector<Vec3>& points, const QueryOptions& opts) const;

  void save_solution(const std::string& path) const;
  void load_solution(const std::string& path);

  const BoundaryResponseCache& cache() const { return cache_; }
  std::vector<FaceDescriptor> face_descriptors() const;
  SolutionMetadata solution_metadata() const;

 private:
  void rebuild_sampler();
  void ensure_geometry_loaded() const;
  void ensure_cache_initialized() const;
  const BoundarySampler& sampler() const;

  std::string geometry_type_ = "step";
  std::string geometry_path_;
  Material material_{1.0, 0.3};
  BoundaryRepresentation boundary_;
  std::unique_ptr<BoundarySampler> sampler_;
  BoundaryResponseCache cache_;
  bool has_geometry_ = false;
  bool has_cache_ = false;
};

}  // namespace bte
