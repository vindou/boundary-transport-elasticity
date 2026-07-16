#include <cmath>
#include <memory>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/geometry/analytic_surfaces.h"
#include "boundary_transport_elasticity/transport/boundary_path_tracer.h"
#include "boundary_transport_elasticity/transport/stochastic_boundary_solver.h"
#include "tests/test_utils.h"

namespace bte::test {

namespace {

BoundaryRepresentation make_mixed_bc_box_boundary_for_paths() {
  BoundaryRepresentation out;

  BoundaryCondition dirichlet_bc;
  dirichlet_bc.bc_type = kBoundaryConditionDirichlet;
  dirichlet_bc.prescribed_u = Vec3(0.0, 0.0, 0.0);

  BoundaryCondition loaded_bc;
  loaded_bc.bc_type = kBoundaryConditionNeumann;
  loaded_bc.prescribed_t = Vec3(0.0, 0.0, 0.2);

  BoundaryCondition free_bc;
  free_bc.bc_type = kBoundaryConditionNeumann;
  free_bc.prescribed_t = Vec3(0.0, 0.0, 0.0);

  out.faces.push_back(std::make_shared<PlaneFace>(0, Vec3(0.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0), Vec3(0.0, 0.0, 1.0), Vec2(0.0, 0.0), Vec2(1.0, 1.0), dirichlet_bc));
  out.faces.push_back(std::make_shared<PlaneFace>(1, Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0), Vec3(0.0, 1.0, 0.0), Vec2(0.0, 0.0), Vec2(1.0, 1.0), loaded_bc));
  out.faces.push_back(std::make_shared<PlaneFace>(2, Vec3(0.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 0.0, 1.0), Vec2(0.0, 0.0), Vec2(1.0, 1.0), free_bc));
  out.faces.push_back(std::make_shared<PlaneFace>(3, Vec3(0.0, 1.0, 0.0), Vec3(0.0, 0.0, 1.0), Vec3(1.0, 0.0, 0.0), Vec2(0.0, 0.0), Vec2(1.0, 1.0), free_bc));
  out.faces.push_back(std::make_shared<PlaneFace>(4, Vec3(0.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0), Vec3(1.0, 0.0, 0.0), Vec2(0.0, 0.0), Vec2(1.0, 1.0), free_bc));
  out.faces.push_back(std::make_shared<PlaneFace>(5, Vec3(0.0, 0.0, 1.0), Vec3(1.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0), Vec2(0.0, 0.0), Vec2(1.0, 1.0), free_bc));
  return out;
}

double average_dot_response(
    const BoundaryResponseCache& a,
    const BoundaryResponseCache& b) {
  double sum = 0.0;
  const std::size_t count = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < count; ++i) {
    sum += dot(a.entries()[i].q_mean, b.entries()[i].q_mean);
  }
  return sum / static_cast<double>(count);
}

}  // namespace

void boundary_path_tracer_produces_finite_response() {
  BoundarySampler sampler(make_mixed_bc_box_boundary_for_paths());
  BoundaryResponseCache sites = BoundaryResponseCache::initialize_from_sampler(sampler, 24, 1234);

  BoundaryPathTracerOptions options;
  options.paths_per_site = 128;
  options.max_depth = 3;
  options.source_samples_per_b = 1;
  options.seed = 77;
  options.sample_buffer_size = 1024;
  options.russian_roulette_continue_probability = 0.8;
  options.clamp_max_throughput = 10.0;

  const Material mat{1.0, 0.3};
  const BoundaryPathTracerResult result = trace_boundary_paths(sampler, sites, mat, options);

  require(std::isfinite(result.stats.mean_response_norm), "WoB mean response norm must be finite");
  require(std::isfinite(result.stats.mean_variance_norm), "WoB mean variance norm must be finite");
  require(result.cache.size() == sites.size(), "WoB output must match the queried site count");
  for (const BoundaryCacheEntry& entry : result.cache.entries()) {
    require(entry.sample_count == options.paths_per_site, "WoB output sample count should equal traced paths per site");
  }
}

void boundary_path_tracer_cache_termination_reduces_variance() {
  BoundarySampler sampler(make_mixed_bc_box_boundary_for_paths());
  BoundaryResponseCache sites = BoundaryResponseCache::initialize_from_sampler(sampler, 24, 2468);
  const Material mat{1.0, 0.3};

  StochasticTransportOptions fixed_options;
  fixed_options.iterations = 4;
  fixed_options.seed = 29;
  const StochasticTransportResult terminal_cache =
      solve_stochastic_boundary_transport(sampler, sites, mat, fixed_options);

  BoundaryResponseCache reliable_terminal = terminal_cache.cache;
  for (BoundaryCacheEntry& entry : reliable_terminal.mutable_entries()) {
    entry.sample_count = 1024;
  }

  BoundaryPathTracerOptions baseline;
  baseline.paths_per_site = 128;
  baseline.max_depth = 4;
  baseline.source_samples_per_b = 1;
  baseline.seed = 31;
  baseline.sample_buffer_size = 1024;
  baseline.russian_roulette_continue_probability = 0.75;
  baseline.clamp_max_throughput = 10.0;

  BoundaryPathTracerOptions assisted = baseline;
  assisted.cache_termination_radius = 0.2;
  assisted.cache_termination_min_sample_count = 256;

  const BoundaryPathTracerResult baseline_result =
      trace_boundary_paths(sampler, sites, mat, baseline);
  const BoundaryPathTracerResult assisted_result =
      trace_boundary_paths(sampler, sites, mat, assisted, &reliable_terminal);

  require(
      assisted_result.stats.mean_variance_norm <= baseline_result.stats.mean_variance_norm,
      "Cache-assisted termination should reduce or maintain WoB variance");
  require(
      assisted_result.stats.cache_termination_fraction > 0.0,
      "Cache-assisted termination should actually trigger on the test case");
}


// Throughput clamping is biased truncation, not variance reduction. It must be OFF by
// default, and when enabled every clamp event must be counted and surfaced so the bias
// is never silent (AGENTS.md 18; the v1 README advertised it as variance reduction).
void throughput_clamping_is_off_by_default_and_reported_when_on() {
  BoundarySampler sampler(make_mixed_bc_box_boundary_for_paths());
  BoundaryResponseCache sites = BoundaryResponseCache::initialize_from_sampler(sampler, 24, 777);
  const Material mat{1.0, 0.3};

  BoundaryPathTracerOptions opts;
  opts.paths_per_site = 64;
  opts.max_depth = 4;
  opts.source_samples_per_b = 1;
  opts.seed = 31;
  opts.sample_buffer_size = 512;
  opts.russian_roulette_continue_probability = 0.9;
  opts.backend = ComputeBackend::kCpu;

  require(BoundaryPathTracerOptions{}.clamp_max_throughput == 0.0,
          "Throughput clamping must default to OFF (it is biased truncation)");

  const BoundaryPathTracerResult unclamped = trace_boundary_paths(sampler, sites, mat, opts);
  require(unclamped.stats.clamp_event_fraction == 0.0,
          "With clamping disabled no clamp events may be reported");

  // A clamp threshold far below the natural throughput must actually bite, and the
  // resulting bias must be visible in the stats rather than hidden.
  opts.clamp_max_throughput = 1.0e-6;
  const BoundaryPathTracerResult clamped = trace_boundary_paths(sampler, sites, mat, opts);
  require(clamped.stats.clamp_event_fraction > 0.0,
          "An aggressive clamp must report its clamp events as a bias diagnostic");
}

}  // namespace bte::test
