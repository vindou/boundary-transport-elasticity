#include "boundary_transport_elasticity/boundary_transport_elasticity_solver.h"

#include <stdexcept>

#include "boundary_transport_elasticity/geometry/occ_brep_loader.h"

namespace bte {

void BoundaryTransportElasticitySolver::ensure_geometry_loaded() const {
  if (!has_geometry_) {
    throw std::runtime_error("Geometry has not been loaded");
  }
}

void BoundaryTransportElasticitySolver::ensure_cache_initialized() const {
  if (!has_cache_) {
    throw std::runtime_error("Boundary cache has not been initialized");
  }
}

const BoundarySampler& BoundaryTransportElasticitySolver::sampler() const {
  if (!sampler_) {
    throw std::runtime_error("Boundary sampler has not been built");
  }
  return *sampler_;
}

void BoundaryTransportElasticitySolver::rebuild_sampler() {
  sampler_ = std::make_unique<BoundarySampler>(boundary_);
}

void BoundaryTransportElasticitySolver::load_geometry(const std::string& path) {
  BoundaryCondition default_bc;
  default_bc.bc_type = kBoundaryConditionNeumann;
  default_bc.prescribed_t = Vec3();
  boundary_ = load_step_boundary_representation(path, default_bc);
  geometry_type_ = "step";
  geometry_path_ = path;
  has_geometry_ = true;
  has_cache_ = false;
  rebuild_sampler();
}

void BoundaryTransportElasticitySolver::set_material(double E, double nu) {
  material_.E = E;
  material_.nu = nu;
}

void BoundaryTransportElasticitySolver::add_dirichlet_patch(
    const BoundaryConditionSelectorRule& selector,
    Vec3 value) {
  ensure_geometry_loaded();
  BoundaryConditionSelectorRule rule = selector;
  rule.bc.bc_type = kBoundaryConditionDirichlet;
  rule.bc.prescribed_u = value;
  rule.bc.prescribed_t = Vec3();
  apply_boundary_condition_rules(&boundary_, {rule});
  rebuild_sampler();
}

void BoundaryTransportElasticitySolver::add_neumann_patch(
    const BoundaryConditionSelectorRule& selector,
    Vec3 value) {
  ensure_geometry_loaded();
  BoundaryConditionSelectorRule rule = selector;
  rule.bc.bc_type = kBoundaryConditionNeumann;
  rule.bc.prescribed_u = Vec3();
  rule.bc.prescribed_t = value;
  apply_boundary_condition_rules(&boundary_, {rule});
  rebuild_sampler();
}

void BoundaryTransportElasticitySolver::initialize_cache(int n_sites, uint64_t seed) {
  ensure_geometry_loaded();
  // Stratified nodes: the least-squares boundary solve needs well-spaced
  // collocation points (random nodes make the transport operator ill-conditioned).
  cache_ = BoundaryResponseCache::initialize_from_stratified(sampler(), n_sites, seed);
  has_cache_ = true;
}

void BoundaryTransportElasticitySolver::solve_boundary_transport(const TransportOptions& opts) {
  ensure_geometry_loaded();
  ensure_cache_initialized();
  if (opts.mode == kSolverTransportFixedPoint) {
    StochasticTransportOptions ls;
    ls.iterations = opts.iterations;
    ls.seed = opts.seed;
    cache_ = solve_stochastic_boundary_transport(sampler(), cache_, material_, ls).cache;
    return;
  }

  BoundaryPathTracerOptions wob;
  wob.paths_per_site = opts.paths_per_site;
  wob.max_depth = opts.max_depth;
  wob.source_samples_per_b = opts.source_samples_per_b;
  wob.seed = opts.seed;
  wob.sample_buffer_size = opts.sample_buffer_size;
  wob.russian_roulette_continue_probability = opts.russian_roulette_continue_probability;
  wob.clamp_max_throughput = opts.clamp_max_throughput;
  wob.cache_termination_radius = opts.cache_termination_radius;
  wob.cache_termination_min_sample_count = opts.cache_termination_min_sample_count;
  cache_ = trace_boundary_paths(sampler(), cache_, material_, wob, &cache_).cache;
}

QueryOutput BoundaryTransportElasticitySolver::query_point(Vec3 x, const QueryOptions& opts) const {
  return query_points({x}, opts).front();
}

std::vector<QueryOutput> BoundaryTransportElasticitySolver::query_points(
    const std::vector<Vec3>& points,
    const QueryOptions& opts) const {
  ensure_geometry_loaded();
  ensure_cache_initialized();
  FieldQueryOptions q;
  q.samples_per_query = opts.samples_per_point;
  q.seed = opts.seed;
  q.sample_buffer_size = opts.sample_buffer_size;
  q.min_boundary_clearance = opts.min_boundary_clearance;
  return query_fields_monte_carlo(points, cache_, sampler(), material_, q);
}

std::vector<FaceDescriptor> BoundaryTransportElasticitySolver::face_descriptors() const {
  ensure_geometry_loaded();
  return sampler().build_face_descriptors();
}

SolutionMetadata BoundaryTransportElasticitySolver::solution_metadata() const {
  SolutionMetadata meta;
  meta.geometry_type = geometry_type_;
  meta.geometry_path = geometry_path_;
  meta.material = material_;
  meta.face_descriptors = face_descriptors();
  return meta;
}

void BoundaryTransportElasticitySolver::save_solution(const std::string& path) const {
  ensure_geometry_loaded();
  ensure_cache_initialized();
  save_boundary_cache_solution(path, solution_metadata(), cache_);
}

void BoundaryTransportElasticitySolver::load_solution(const std::string& path) {
  SolutionMetadata meta;
  BoundaryResponseCache loaded_cache;
  load_boundary_cache_solution(path, &meta, &loaded_cache);
  load_geometry(meta.geometry_path);
  set_material(meta.material.E, meta.material.nu);
  for (const auto& face : meta.face_descriptors) {
    apply_face_boundary_condition(&boundary_, face.face_id, face.bc);
  }
  rebuild_sampler();
  cache_ = std::move(loaded_cache);
  has_cache_ = true;
}

}  // namespace bte
