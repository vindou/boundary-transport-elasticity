#include "boundary_transport_elasticity/cache/boundary_cache.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace bte {

namespace {

double squared_distance(Vec3 a, Vec3 b) {
  return norm_sq(a - b);
}

Vec3 weighted_sum(const std::vector<std::pair<int, double>>& weights, const std::vector<BoundaryCacheEntry>& entries) {
  Vec3 out;
  for (const auto& [idx, w] : weights) {
    out += entries[idx].q_mean * w;
  }
  return out;
}

Vec3 weighted_var_sum(const std::vector<std::pair<int, double>>& weights, const std::vector<BoundaryCacheEntry>& entries) {
  Vec3 out;
  for (const auto& [idx, w] : weights) {
    out += entries[idx].q_var * w;
  }
  return out;
}

}  // namespace

BoundaryResponseCache BoundaryResponseCache::initialize_from_sampler(
    const BoundarySampler& sampler,
    int cache_sites,
    uint64_t seed) {
  if (cache_sites <= 0) {
    throw std::invalid_argument("cache_sites must be positive");
  }

  BoundaryResponseCache out;
  out.entries_.reserve(static_cast<std::size_t>(cache_sites));
  out.stats_.reserve(static_cast<std::size_t>(cache_sites));

  for (int i = 0; i < cache_sites; ++i) {
    const BoundarySample sample = sampler.sample_boundary(seed + static_cast<uint64_t>(i));
    BoundaryCacheEntry entry;
    entry.y = sample.y;
    entry.normal = sample.normal;
    entry.face_id = sample.face_id;
    entry.uv = sample.uv;
    entry.bc_type = sample.bc_type;
    // Convert the Monte Carlo weight to a quadrature weight (area owned): with N
    // iid nodes, sum_i (weight_i / N) F_i approximates the surface integral.
    entry.weight = sample.weight / static_cast<double>(cache_sites);
    entry.q_mean = Vec3();
    entry.q_m2 = Vec3();
    entry.q_var = Vec3();
    entry.sample_count = 0;
    entry.residual_estimate = 0.0;
    entry.prescribed_u = sample.prescribed_u;
    entry.prescribed_t = sample.prescribed_t;
    out.entries_.push_back(entry);
    out.stats_.push_back(BoundaryCacheStats{Vec3(), Vec3(), 0});
  }

  return out;
}

BoundaryResponseCache BoundaryResponseCache::initialize_from_stratified(
    const BoundarySampler& sampler,
    int cache_sites,
    uint64_t seed) {
  if (cache_sites <= 0) {
    throw std::invalid_argument("cache_sites must be positive");
  }
  const std::vector<BoundarySample> samples =
      sampler.generate_stratified_sample_buffer(seed, cache_sites);
  BoundaryResponseCache out;
  out.entries_.reserve(samples.size());
  out.stats_.reserve(samples.size());
  for (const BoundarySample& sample : samples) {
    BoundaryCacheEntry entry;
    entry.y = sample.y;
    entry.normal = sample.normal;
    entry.face_id = sample.face_id;
    entry.uv = sample.uv;
    entry.bc_type = sample.bc_type;
    entry.weight = sample.weight;  // already the quadrature weight (area owned)
    entry.q_mean = Vec3();
    entry.q_m2 = Vec3();
    entry.q_var = Vec3();
    entry.sample_count = 0;
    entry.residual_estimate = 0.0;
    entry.prescribed_u = sample.prescribed_u;
    entry.prescribed_t = sample.prescribed_t;
    out.entries_.push_back(entry);
    out.stats_.push_back(BoundaryCacheStats{Vec3(), Vec3(), 0});
  }
  return out;
}

BoundaryResponseCache::BoundaryResponseCache(std::vector<BoundaryCacheEntry> entries) {
  replace_entries(std::move(entries));
}

void BoundaryResponseCache::replace_entries(std::vector<BoundaryCacheEntry> entries) {
  entries_ = std::move(entries);
  stats_.clear();
  stats_.reserve(entries_.size());
  for (const BoundaryCacheEntry& entry : entries_) {
    BoundaryCacheStats stats;
    stats.mean = entry.q_mean;
    stats.count = entry.sample_count;
    // Use the stored Welford accumulator directly. v1 reconstructed m2 from
    // q_var*(count-1) with a count accumulated across iterations, which was
    // inconsistent (AGENTS.md 2.4); q_m2 is now carried explicitly.
    stats.m2 = entry.q_m2;
    stats_.push_back(stats);
  }
}

double BoundaryResponseCache::distance_sq(Vec3 a, Vec3 b) {
  return squared_distance(a, b);
}

std::vector<int> BoundaryResponseCache::k_nearest(Vec3 y, int k_neighbors) const {
  if (entries_.empty()) {
    throw std::runtime_error("Boundary cache is empty");
  }
  if (k_neighbors <= 0) {
    throw std::invalid_argument("k_neighbors must be positive");
  }

  std::vector<std::pair<double, int>> ranked;
  ranked.reserve(entries_.size());
  for (std::size_t i = 0; i < entries_.size(); ++i) {
    ranked.emplace_back(distance_sq(entries_[i].y, y), static_cast<int>(i));
  }
  const int count = std::min<int>(k_neighbors, static_cast<int>(ranked.size()));
  std::nth_element(ranked.begin(), ranked.begin() + count - 1, ranked.end());
  ranked.resize(static_cast<std::size_t>(count));
  std::sort(ranked.begin(), ranked.end());

  std::vector<int> indices;
  indices.reserve(static_cast<std::size_t>(count));
  for (const auto& [dist2, idx] : ranked) {
    (void)dist2;
    indices.push_back(idx);
  }
  return indices;
}

BoundaryCacheQueryResult BoundaryResponseCache::query_nearest(Vec3 y) const {
  const std::vector<int> neighbors = k_nearest(y, 1);
  const int idx = neighbors.front();
  const BoundaryCacheEntry& entry = entries_[static_cast<std::size_t>(idx)];
  return BoundaryCacheQueryResult{entry.q_mean, entry.q_var, entry.sample_count, idx};
}

Vec3 BoundaryResponseCache::default_bandwidth_scale(
    const std::vector<int>& neighbors,
    const std::vector<BoundaryCacheEntry>& entries,
    Vec3 y) {
  double max_dist2 = 0.0;
  for (int idx : neighbors) {
    max_dist2 = std::max(max_dist2, squared_distance(entries[static_cast<std::size_t>(idx)].y, y));
  }
  const double h = std::sqrt(std::max(max_dist2, 1.0e-24));
  return Vec3(h, h, h);
}

BoundaryCacheQueryResult BoundaryResponseCache::query_local_rbf(Vec3 y, int k_neighbors, double bandwidth) const {
  const std::vector<int> neighbors = k_nearest(y, k_neighbors);
  const double h = bandwidth > 0.0
      ? bandwidth
      : default_bandwidth_scale(neighbors, entries_, y).x;

  std::vector<std::pair<int, double>> weights;
  weights.reserve(neighbors.size());
  double weight_sum = 0.0;
  for (int idx : neighbors) {
    const double dist2 = distance_sq(entries_[static_cast<std::size_t>(idx)].y, y);
    const double w = std::exp(-dist2 / (h * h + 1.0e-24));
    weights.emplace_back(idx, w);
    weight_sum += w;
  }

  if (weight_sum <= 0.0) {
    return query_nearest(y);
  }

  for (auto& [idx, w] : weights) {
    (void)idx;
    w /= weight_sum;
  }

  Vec3 q_mean = weighted_sum(weights, entries_);
  Vec3 q_var = weighted_var_sum(weights, entries_);
  int sample_count = 0;
  for (const auto& [idx, w] : weights) {
    (void)w;
    sample_count += entries_[static_cast<std::size_t>(idx)].sample_count;
  }
  return BoundaryCacheQueryResult{q_mean, q_var, sample_count, neighbors.front()};
}

BoundaryCacheQueryResult BoundaryResponseCache::query(
    Vec3 y,
    BoundaryCacheInterpolationMode mode,
    int k_neighbors,
    double bandwidth) const {
  switch (mode) {
    case kBoundaryCacheNearest:
      return query_nearest(y);
    case kBoundaryCacheLocalRbf:
      return query_local_rbf(y, k_neighbors, bandwidth);
    default:
      throw std::invalid_argument("Unknown boundary cache interpolation mode");
  }
}

void BoundaryResponseCache::accumulate_sample(int index, Vec3 q_sample) {
  if (index < 0 || static_cast<std::size_t>(index) >= entries_.size()) {
    throw std::out_of_range("Boundary cache index out of range");
  }

  BoundaryCacheStats& stats = stats_[static_cast<std::size_t>(index)];
  BoundaryCacheEntry& entry = entries_[static_cast<std::size_t>(index)];

  stats.count += 1;
  const Vec3 delta = q_sample - stats.mean;
  stats.mean += delta / static_cast<double>(stats.count);
  const Vec3 delta2 = q_sample - stats.mean;
  stats.m2.x += delta.x * delta2.x;
  stats.m2.y += delta.y * delta2.y;
  stats.m2.z += delta.z * delta2.z;

  entry.q_mean = stats.mean;
  entry.q_m2 = stats.m2;
  entry.sample_count = stats.count;
  if (stats.count > 1) {
    entry.q_var = stats.m2 / static_cast<double>(stats.count - 1);
  } else {
    entry.q_var = Vec3();
  }
}

}  // namespace bte
