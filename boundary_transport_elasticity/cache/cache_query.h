#pragma once

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/core/common.h"
#include "boundary_transport_elasticity/core/vec_math.h"

namespace bte {

// Device/host nearest-cache-site lookup, shared by the transport, path-tracer
// and query drivers. This is a brute-force O(N) scan; Phase 4 replaces the hot
// callers with a precomputed sample->site map and a spatial index. It is kept
// here as the single reference implementation so CPU and CUDA agree exactly.
BTE_HD BTE_INLINE BoundaryCacheQueryResult nearest_cache_query(
    const BoundaryCacheEntry* entries,
    int count,
    Vec3 y) {
  double best_dist2 = 1.0e300;
  int best_index = 0;
  for (int i = 0; i < count; ++i) {
    const double dist2 = norm_sq(entries[i].y - y);
    if (dist2 < best_dist2) {
      best_dist2 = dist2;
      best_index = i;
    }
  }
  return BoundaryCacheQueryResult{
      entries[best_index].q_mean,
      entries[best_index].q_var,
      entries[best_index].sample_count,
      best_index};
}

}  // namespace bte
