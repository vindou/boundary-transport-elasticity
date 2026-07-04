#include <functional>
#include <string>
#include <vector>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/geometry/analytic_surfaces.h"
#include "tests/test_utils.h"

namespace bte::test {

void boundary_cache_initializes_from_sampler_sites() {
  BoundaryCondition bc;
  bc.bc_type = kBoundaryConditionNeumann;
  bc.prescribed_t = Vec3(0.0, 0.0, -1.0);
  BoundarySampler sampler(make_box_boundary(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 2.0, 3.0), bc));
  const BoundaryResponseCache cache = BoundaryResponseCache::initialize_from_sampler(sampler, 32, 7);

  require(cache.size() == 32, "Cache should contain requested number of boundary sites");
  for (const BoundaryCacheEntry& entry : cache.entries()) {
    require(entry.face_id >= 0, "Cache entry must reference a face");
    require_close(norm(entry.normal), 1.0, 1.0e-12, "Cache entry normal should be normalized");
    require(entry.sample_count == 0, "New cache entries should start with zero samples");
    require(entry.bc_type == kBoundaryConditionNeumann, "Boundary condition type should be copied from sampler");
  }
}

void boundary_cache_tracks_mean_variance_and_sample_count() {
  BoundaryCondition bc;
  BoundarySampler sampler(make_box_boundary(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), bc));
  BoundaryResponseCache cache = BoundaryResponseCache::initialize_from_sampler(sampler, 4, 10);

  cache.accumulate_sample(0, Vec3(1.0, 2.0, 3.0));
  cache.accumulate_sample(0, Vec3(3.0, 4.0, 5.0));
  const BoundaryCacheEntry& entry = cache.entries().front();
  require(entry.sample_count == 2, "Sample count should update after accumulation");
  require_close(entry.q_mean.x, 2.0, 1.0e-12, "Mean x mismatch");
  require_close(entry.q_mean.y, 3.0, 1.0e-12, "Mean y mismatch");
  require_close(entry.q_mean.z, 4.0, 1.0e-12, "Mean z mismatch");
  require_close(entry.q_var.x, 2.0, 1.0e-12, "Variance x mismatch");
  require_close(entry.q_var.y, 2.0, 1.0e-12, "Variance y mismatch");
  require_close(entry.q_var.z, 2.0, 1.0e-12, "Variance z mismatch");
}

void boundary_cache_nearest_query_returns_closest_site() {
  BoundaryCondition bc;
  BoundarySampler sampler(make_box_boundary(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), bc));
  BoundaryResponseCache cache = BoundaryResponseCache::initialize_from_sampler(sampler, 3, 20);

  for (std::size_t i = 0; i < cache.entries().size(); ++i) {
    cache.accumulate_sample(static_cast<int>(i), Vec3(static_cast<double>(i + 1), 0.0, 0.0));
  }

  const BoundaryCacheEntry& target = cache.entries()[1];
  const BoundaryCacheQueryResult result = cache.query_nearest(target.y + Vec3(1.0e-8, 0.0, 0.0));
  require(result.source_index == 1, "Nearest query should resolve to the closest cache site");
  require_close(result.q_mean.x, 2.0, 1.0e-12, "Nearest query should return cached mean");
}

void boundary_cache_rbf_query_blends_local_sites() {
  BoundaryCondition bc;
  BoundaryRepresentation brep;
  brep.faces.push_back(std::make_shared<PlaneFace>(
      0,
      Vec3(0.0, 0.0, 0.0),
      Vec3(1.0, 0.0, 0.0),
      Vec3(0.0, 1.0, 0.0),
      Vec2(0.0, 0.0),
      Vec2(1.0, 1.0),
      bc));
  BoundarySampler sampler(std::move(brep));
  BoundaryResponseCache cache = BoundaryResponseCache::initialize_from_sampler(sampler, 2, 100);

  cache.accumulate_sample(0, Vec3(0.0, 0.0, 0.0));
  cache.accumulate_sample(1, Vec3(10.0, 0.0, 0.0));

  const Vec3 midpoint = 0.5 * (cache.entries()[0].y + cache.entries()[1].y);
  const BoundaryCacheQueryResult result = cache.query_local_rbf(midpoint, 2, 10.0);
  require(result.q_mean.x > 0.0 && result.q_mean.x < 10.0, "RBF interpolation should blend local values");
  require(result.sample_count == 2, "RBF query should aggregate local sample counts");
}

}  // namespace bte::test
