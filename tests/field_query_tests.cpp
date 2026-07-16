#include <cmath>
#include <memory>
#include <vector>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/geometry/analytic_surfaces.h"
#include "boundary_transport_elasticity/query/field_query.h"
#include "tests/test_utils.h"

namespace bte::test {

namespace {

BoundarySampler make_uniform_dirichlet_box_sampler(Vec3 prescribed_u) {
  BoundaryCondition bc;
  bc.bc_type = kBoundaryConditionDirichlet;
  bc.prescribed_u = prescribed_u;
  return BoundarySampler(make_box_boundary(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), bc));
}

BoundaryResponseCache make_uniform_neumann_cache(const BoundarySampler& sampler, int sites, uint64_t seed, Vec3 q) {
  BoundaryResponseCache cache = BoundaryResponseCache::initialize_from_sampler(sampler, sites, seed);
  for (std::size_t i = 0; i < cache.entries().size(); ++i) {
    cache.accumulate_sample(static_cast<int>(i), q);
    cache.mutable_entries()[i].sample_count = 128;
  }
  return cache;
}

}  // namespace

void field_query_returns_finite_outputs_for_batched_queries() {
  BoundarySampler sampler = make_uniform_dirichlet_box_sampler(Vec3(0.0, 0.0, 0.0));
  BoundaryResponseCache cache = BoundaryResponseCache::initialize_from_sampler(sampler, 64, 7);

  std::vector<Vec3> queries;
  for (int i = 0; i < 2048; ++i) {
    const double a = static_cast<double>(i) / 2048.0;
    queries.push_back(Vec3(0.2 + 0.6 * a, 0.3, 0.4));
  }

  FieldQueryOptions options;
  options.samples_per_query = 64;
  options.seed = 11;
  options.sample_buffer_size = 1024;

  const Material mat{1.0, 0.3};
  const std::vector<QueryOutput> outputs = query_fields_monte_carlo(queries, cache, sampler, mat, options);
  require(outputs.size() == queries.size(), "Field query should return one output per query point");
  for (const QueryOutput& out : outputs) {
    require(std::isfinite(out.von_mises_mean), "Von Mises estimate must be finite");
    // AGENTS.md 15/24.9: the estimate must carry its sample count, and the count must
    // be the ATTEMPTED count (the estimator's denominator) -- not the accepted count,
    // which is what made v1's clearance cut inflate the result by 1/P(accept).
    require(out.sample_count == options.samples_per_query,
            "Query must report the attempted sample count as its denominator");
    require(out.truncated_sample_count >= 0 &&
                out.truncated_sample_count <= out.sample_count,
            "Truncated-sample count must be a subset of the attempts");
    // The reported CI must be a real interval that brackets the estimate.
    const double mag = norm(out.u_mean);
    require(out.u_ci.lo <= mag + 1e-12 && out.u_ci.hi >= mag - 1e-12,
            "The 95% CI must bracket |u_mean|");
    require(out.u_ci.hi >= out.u_ci.lo, "CI must be well-ordered");
  }
}

void field_query_displacement_variance_drops_with_more_samples() {
  BoundarySampler sampler = make_uniform_dirichlet_box_sampler(Vec3(0.0, 0.0, 0.0));
  BoundaryResponseCache cache = BoundaryResponseCache::initialize_from_sampler(sampler, 64, 17);
  const Material mat{1.0, 0.3};
  const std::vector<Vec3> queries = {Vec3(0.5, 0.5, 0.5)};

  FieldQueryOptions low;
  low.samples_per_query = 64;
  low.seed = 3;
  low.sample_buffer_size = 512;

  FieldQueryOptions high = low;
  high.samples_per_query = 512;
  high.sample_buffer_size = 4096;

  const QueryOutput low_out = query_fields_monte_carlo(queries, cache, sampler, mat, low).front();
  const QueryOutput high_out = query_fields_monte_carlo(queries, cache, sampler, mat, high).front();

  const double low_var = low_out.u_var.x + low_out.u_var.y + low_out.u_var.z;
  const double high_var = high_out.u_var.x + high_out.u_var.y + high_out.u_var.z;
  require(high_var <= low_var, "Displacement estimator variance should reduce or stabilize with more samples");
}

void field_query_reports_usable_stress_away_from_boundary() {
  BoundaryCondition bc;
  bc.bc_type = kBoundaryConditionNeumann;
  bc.prescribed_t = Vec3(0.0, 0.0, 0.0);
  BoundarySampler sampler(make_box_boundary(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), bc));
  BoundaryResponseCache cache = make_uniform_neumann_cache(sampler, 96, 101, Vec3(0.0, 0.0, 0.1));
  const Material mat{1.0, 0.3};

  FieldQueryOptions options;
  options.samples_per_query = 256;
  options.seed = 9;
  options.sample_buffer_size = 2048;
  options.min_boundary_clearance = 1.0e-3;

  const QueryOutput out =
      query_fields_monte_carlo({Vec3(0.5, 0.5, 0.5)}, cache, sampler, mat, options).front();
  require(std::isfinite(frobenius_norm(out.stress_mean)), "Interior stress estimate should be finite away from the boundary");
  // The CI half-width must actually track the reported standard error, rather than
  // being a heuristic like v1's signal/(signal+stderr+eps).
  const double sigma = std::sqrt(std::max(0.0, out.u_var.x + out.u_var.y + out.u_var.z));
  const double half_width = 0.5 * (out.u_ci.hi - out.u_ci.lo);
  require_close(half_width, 1.96 * sigma, 1.0e-9 + 1.0e-6 * half_width,
                "CI half-width must equal 1.96 * standard error");
}

}  // namespace bte::test
