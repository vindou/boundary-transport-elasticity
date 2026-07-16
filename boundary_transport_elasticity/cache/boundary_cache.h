#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "boundary_transport_elasticity/core/vec_math.h"
#include "boundary_transport_elasticity/geometry/boundary_sampler.h"

namespace bte {

enum BoundaryCacheInterpolationMode {
  kBoundaryCacheNearest = 0,
  kBoundaryCacheLocalRbf = 1,
};

struct BoundaryCacheEntry {
  Vec3 y;
  Vec3 normal;
  int face_id;
  Vec2 uv;
  int bc_type;

  // Monte Carlo integration weight of this node (jacobian / pdf from the sampler).
  // The boundary solve uses cache sites as collocation/quadrature nodes, so the
  // discrete surface integral of F is  sum_i (weight_i / N) F_i.
  double weight = 0.0;

  Vec3 q_mean;
  Vec3 q_m2;       // Welford second-moment accumulator (AGENTS.md 12)
  Vec3 q_var;
  int sample_count;

  double residual_estimate = 0.0;  // AGENTS.md 12

  Vec3 prescribed_u;
  Vec3 prescribed_t;
};

struct BoundaryCacheQueryResult {
  Vec3 q_mean;
  Vec3 q_var;
  int sample_count = 0;
  int source_index = -1;
};

class BoundaryResponseCache {
 public:
  BoundaryResponseCache() = default;
  explicit BoundaryResponseCache(std::vector<BoundaryCacheEntry> entries);

  static BoundaryResponseCache initialize_from_sampler(
      const BoundarySampler& sampler,
      int cache_sites,
      uint64_t seed);

  // Stratified initialization: cache sites are well-spaced collocation nodes,
  // each carrying its quadrature weight (area owned). Preferred for the boundary
  // solve -- pure random nodes make the transport operator ill-conditioned.
  static BoundaryResponseCache initialize_from_stratified(
      const BoundarySampler& sampler,
      int cache_sites,
      uint64_t seed);

  const std::vector<BoundaryCacheEntry>& entries() const { return entries_; }
  std::vector<BoundaryCacheEntry>& mutable_entries() { return entries_; }
  std::size_t size() const { return entries_.size(); }
  void replace_entries(std::vector<BoundaryCacheEntry> entries);

  BoundaryCacheQueryResult query_nearest(Vec3 y) const;
  BoundaryCacheQueryResult query_local_rbf(Vec3 y, int k_neighbors, double bandwidth) const;
  BoundaryCacheQueryResult query(
      Vec3 y,
      BoundaryCacheInterpolationMode mode = kBoundaryCacheNearest,
      int k_neighbors = 8,
      double bandwidth = 0.0) const;

  void accumulate_sample(int index, Vec3 q_sample);
  std::vector<int> k_nearest(Vec3 y, int k_neighbors) const;

 private:
  struct BoundaryCacheStats {
    Vec3 mean;
    Vec3 m2;
    int count = 0;
  };

  static double distance_sq(Vec3 a, Vec3 b);
  static Vec3 default_bandwidth_scale(const std::vector<int>& neighbors, const std::vector<BoundaryCacheEntry>& entries, Vec3 y);

  std::vector<BoundaryCacheEntry> entries_;
  std::vector<BoundaryCacheStats> stats_;
};

}  // namespace bte
