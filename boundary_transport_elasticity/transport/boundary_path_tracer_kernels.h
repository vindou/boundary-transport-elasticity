#pragma once

#include <cstdint>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/cache/cache_query.h"
#include "boundary_transport_elasticity/core/common.h"
#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/core/mc_random.h"
#include "boundary_transport_elasticity/geometry/boundary_geometry.h"
#include "boundary_transport_elasticity/kernels/kelvin.h"
#include "boundary_transport_elasticity/transport/boundary_path_tracer.h"
#include "boundary_transport_elasticity/transport/stochastic_boundary_kernels.h"

// Per-site boundary path-tracing numerics, shared by the CUDA kernel and the CPU
// reference driver. There is exactly one implementation of the path loop here so
// the two backends cannot drift apart.
//
// The generic per-element helpers (known_source_contribution,
// raw_boundary_response_proxy, estimate_dirichlet_impedance) live in
// stochastic_boundary_kernels.h and are reused verbatim. This header only adds
// the path-tracer-specific helpers plus the full per-site path loop.
//
// NOTE: this preserves v1 behaviour verbatim, including the best-of-k selection
// bias and the throughput clamp. RNG keying is byte-identical to the original
// __global__ kernel so CPU/GPU parity holds for a given seed.

namespace bte {

struct DevicePathStats {
  double variance_norm;
  double response_norm;
  double termination_depth;
  double cache_terminated;
  // Bias diagnostic: throughput-clamp events per path. Clamping is biased
  // truncation, not variance reduction, so any nonzero value must be surfaced.
  double clamp_events;
};

BTE_HD BTE_INLINE double vec_norm(const Vec3& v) {
  return sqrt(norm_sq(v));
}

BTE_HD BTE_INLINE Mat3 unknown_transport_operator(
    const BoundaryCacheEntry& target,
    const BoundarySample& source,
    const Material& mat) {
  if (norm_sq(target.y - source.y) < 1.0e-18) {
    return Mat3();
  }

  const Mat3 U = kelvin_U(target.y, source.y, mat);
  const Mat3 T = kelvin_T(target.y, source.y, source.normal, mat);
  if (source.bc_type == kBoundaryConditionDirichlet) {
    return U;
  }
  return (-1.0) * T;
}

BTE_HD BTE_INLINE double discrete_selection_weight(
    const BoundaryCacheEntry& target,
    const BoundarySample& sample,
    BoundaryPathSamplingStrategy strategy) {
  if (strategy == kBoundaryPathSampleDistanceWeighted) {
    return 1.0 / (norm_sq(target.y - sample.y) + 1.0e-6);
  }
  return 1.0;
}

BTE_HD BTE_INLINE int select_sample_index(
    const BoundaryCacheEntry& target,
    const BoundarySample* sample_buffer,
    int sample_buffer_count,
    BoundaryPathSamplingStrategy strategy,
    int candidate_count,
    uint64_t seed) {
  if (strategy == kBoundaryPathSampleArea || candidate_count <= 1) {
    return static_cast<int>(random_unit(seed) * static_cast<double>(sample_buffer_count)) % sample_buffer_count;
  }

  int best_index = 0;
  double best_score = -1.0;
  for (int i = 0; i < candidate_count; ++i) {
    const int candidate_index = static_cast<int>(
        random_unit(seed + static_cast<uint64_t>(i + 1) * 977ULL) * static_cast<double>(sample_buffer_count))
        % sample_buffer_count;
    const double score =
        discrete_selection_weight(target, sample_buffer[candidate_index], strategy);
    if (score > best_score) {
      best_score = score;
      best_index = candidate_index;
    }
  }
  return best_index;
}

BTE_HD BTE_INLINE double throughput_scale(const Mat3& m) {
  return frobenius_norm(m);
}

BTE_HD BTE_INLINE Vec3 estimate_boundary_source(
    const BoundaryCacheEntry& target,
    const BoundarySample* sample_buffer,
    int sample_buffer_count,
    const Material& mat,
    int source_samples_per_b,
    BoundaryPathSamplingStrategy strategy,
    int candidate_count,
    uint64_t seed) {
  Vec3 mean;
  for (int s = 0; s < source_samples_per_b; ++s) {
    const int sample_index = select_sample_index(
        target,
        sample_buffer,
        sample_buffer_count,
        strategy,
        candidate_count,
        seed + static_cast<uint64_t>(s + 1) * 131ULL);
    const BoundarySample source = sample_buffer[sample_index];
    Vec3 contribution = known_source_contribution(target, source, mat);
    contribution *= source.weight;
    mean += contribution;
  }
  return mean / static_cast<double>(source_samples_per_b);
}

// Trace all paths originating at one query site. Writes the output cache entry
// and returns the per-site path statistics. seed keying is byte-identical to the
// v1 __global__ kernel (site_idx is threaded through unchanged).
BTE_HD BTE_INLINE DevicePathStats trace_paths_at_site(
    const BoundaryCacheEntry* query_sites,
    int site_count,
    int site_idx,
    const BoundarySample* sample_buffer,
    int sample_buffer_count,
    const Material& mat,
    int paths_per_site,
    int max_depth,
    int source_samples_per_b,
    uint64_t seed,
    double russian_roulette_continue_probability,
    double dirichlet_impedance,
    double clamp_max_throughput,
    double cache_termination_radius,
    int cache_termination_min_sample_count,
    BoundaryPathSamplingStrategy sampling_strategy,
    int distance_weight_candidate_count,
    const BoundaryCacheEntry* terminal_cache_entries,
    int terminal_cache_count,
    BoundaryCacheEntry* out_entry) {
  (void)site_count;

  const BoundaryCacheEntry root = query_sites[site_idx];
  double clamp_event_count = 0.0;
  Vec3 path_mean;
  Vec3 path_m2;
  double mean_depth = 0.0;
  double cache_terminated_count = 0.0;

  for (int p = 0; p < paths_per_site; ++p) {
    BoundaryCacheEntry current = root;
    Mat3 throughput = Mat3::identity();
    Vec3 estimate;
    int termination_depth = max_depth;
    bool cache_terminated = false;

    for (int depth = 0; depth <= max_depth; ++depth) {
      if (terminal_cache_entries != nullptr && terminal_cache_count > 0) {
        const BoundaryCacheQueryResult terminal = nearest_cache_query(terminal_cache_entries, terminal_cache_count, current.y);
        const double terminal_distance = norm(terminal_cache_entries[terminal.source_index].y - current.y);
        if (terminal.sample_count >= cache_termination_min_sample_count &&
            terminal_distance <= cache_termination_radius) {
          estimate += throughput * terminal.q_mean;
          termination_depth = depth;
          cache_terminated = true;
          break;
        }
      }

      const Vec3 b_estimate = estimate_boundary_source(
          current,
          sample_buffer,
          sample_buffer_count,
          mat,
          source_samples_per_b,
          sampling_strategy,
          distance_weight_candidate_count,
          seed ^ (static_cast<uint64_t>(site_idx) * 4099ULL)
              ^ (static_cast<uint64_t>(p + 1) * 131071ULL)
              ^ (static_cast<uint64_t>(depth + 1) * 524287ULL));
      estimate += throughput * raw_boundary_response_proxy(current, b_estimate, dirichlet_impedance);
      termination_depth = depth;

      if (depth == max_depth) {
        break;
      }

      const double rr = random_unit(
          seed ^ (static_cast<uint64_t>(site_idx) * 2654435761ULL)
              ^ (static_cast<uint64_t>(p + 1) * 334214459ULL)
              ^ (static_cast<uint64_t>(depth + 17) * 122949829ULL));
      if (rr > russian_roulette_continue_probability) {
        break;
      }
      throughput *= 1.0 / russian_roulette_continue_probability;

      const int sample_index = select_sample_index(
          current,
          sample_buffer,
          sample_buffer_count,
          sampling_strategy,
          distance_weight_candidate_count,
          seed ^ (static_cast<uint64_t>(site_idx) * 8191ULL)
              ^ (static_cast<uint64_t>(p + 1) * 65537ULL)
              ^ (static_cast<uint64_t>(depth + 1) * 104729ULL));
      const BoundarySample source = sample_buffer[sample_index];
      const Mat3 K = unknown_transport_operator(current, source, mat);
      throughput = throughput * (K * source.weight);

      if (clamp_max_throughput > 0.0) {
        const double tnorm = throughput_scale(throughput);
        if (tnorm > clamp_max_throughput) {
          // BIASED TRUNCATION -- counted so it can be reported, never silent.
          throughput *= clamp_max_throughput / tnorm;
          clamp_event_count += 1.0;
        }
      }

      current.y = source.y;
      current.normal = source.normal;
      current.face_id = source.face_id;
      current.uv = source.uv;
      current.bc_type = source.bc_type;
      current.prescribed_u = source.prescribed_u;
      current.prescribed_t = source.prescribed_t;
    }

    const int n = p + 1;
    const Vec3 delta = estimate - path_mean;
    path_mean += delta / static_cast<double>(n);
    const Vec3 delta2 = estimate - path_mean;
    path_m2.x += delta.x * delta2.x;
    path_m2.y += delta.y * delta2.y;
    path_m2.z += delta.z * delta2.z;
    mean_depth += static_cast<double>(termination_depth);
    cache_terminated_count += cache_terminated ? 1.0 : 0.0;
  }

  BoundaryCacheEntry out = root;
  out.q_mean = path_mean;
  out.sample_count = paths_per_site;
  if (paths_per_site > 1) {
    out.q_var = (path_m2 / static_cast<double>(paths_per_site - 1)) / static_cast<double>(paths_per_site);
  } else {
    out.q_var = Vec3();
  }
  *out_entry = out;

  DevicePathStats stats;
  stats.variance_norm = vec_norm(out.q_var);
  stats.response_norm = vec_norm(out.q_mean);
  stats.termination_depth = mean_depth / static_cast<double>(paths_per_site);
  stats.cache_terminated = cache_terminated_count / static_cast<double>(paths_per_site);
  stats.clamp_events = clamp_event_count / static_cast<double>(paths_per_site);
  return stats;
}

}  // namespace bte
