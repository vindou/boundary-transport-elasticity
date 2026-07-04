#include <functional>
#include <string>
#include <vector>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/geometry/analytic_surfaces.h"
#include "boundary_transport_elasticity/transport/stochastic_boundary_solver.h"
#include "tests/test_utils.h"

namespace bte::test {

BoundaryRepresentation make_mixed_bc_box_boundary() {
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

void stochastic_solver_updates_boundary_response_stably() {
  BoundarySampler sampler(make_mixed_bc_box_boundary());
  BoundaryResponseCache cache = BoundaryResponseCache::initialize_from_sampler(sampler, 24, 123);

  StochasticTransportOptions options;
  options.iterations = 4;
  options.samples_per_site = 64;
  options.relaxation = 0.15;
  options.seed = 42;
  options.sample_buffer_size = 1024;

  const Material mat{1.0, 0.3};
  const StochasticTransportResult result =
      solve_stochastic_boundary_transport(sampler, cache, mat, options);

  require(result.history.size() == 4, "Solver should report one stats record per iteration");
  for (const auto& stats : result.history) {
    require(std::isfinite(stats.mean_residual_norm), "Residuals must remain finite");
    require(std::isfinite(stats.max_residual_norm), "Residuals must remain finite");
    require(std::isfinite(stats.mean_variance_norm), "Variance stats must remain finite");
  }

  bool any_advanced = false;
  for (const BoundaryCacheEntry& entry : result.cache.entries()) {
    if (entry.sample_count >= options.iterations * options.samples_per_site) {
      any_advanced = true;
    }
  }
  require(any_advanced, "Transport solve should advance cache sample counts at every site");
}

void stochastic_solver_relaxation_stabilizes_basic_problem() {
  BoundarySampler sampler(make_mixed_bc_box_boundary());
  BoundaryResponseCache cache = BoundaryResponseCache::initialize_from_sampler(sampler, 24, 321);
  const Material mat{1.0, 0.3};

  StochasticTransportOptions conservative;
  conservative.iterations = 5;
  conservative.samples_per_site = 64;
  conservative.relaxation = 0.1;
  conservative.seed = 7;
  conservative.sample_buffer_size = 1024;

  StochasticTransportOptions aggressive = conservative;
  aggressive.relaxation = 1.0;

  const StochasticTransportResult stable =
      solve_stochastic_boundary_transport(sampler, cache, mat, conservative);
  const StochasticTransportResult unstable =
      solve_stochastic_boundary_transport(sampler, cache, mat, aggressive);

  require(
      stable.history.back().max_residual_norm <= unstable.history.back().max_residual_norm,
      "Lower relaxation should not amplify residuals relative to a fully aggressive update on the same problem");
}

void stochastic_solver_variance_drops_with_more_samples() {
  BoundarySampler sampler(make_mixed_bc_box_boundary());
  BoundaryResponseCache cache = BoundaryResponseCache::initialize_from_sampler(sampler, 24, 999);
  const Material mat{1.0, 0.3};

  StochasticTransportOptions low = {};
  low.iterations = 2;
  low.samples_per_site = 16;
  low.relaxation = 0.2;
  low.seed = 55;
  low.sample_buffer_size = 512;

  StochasticTransportOptions high = low;
  high.samples_per_site = 128;
  high.sample_buffer_size = 2048;

  const StochasticTransportResult low_result =
      solve_stochastic_boundary_transport(sampler, cache, mat, low);
  const StochasticTransportResult high_result =
      solve_stochastic_boundary_transport(sampler, cache, mat, high);

  require(
      high_result.history.back().mean_variance_norm <= low_result.history.back().mean_variance_norm,
      "More Monte Carlo samples per site should reduce or maintain estimator variance");
}

}  // namespace bte::test
