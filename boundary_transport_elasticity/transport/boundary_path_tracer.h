#pragma once

#include <cstdint>
#include <vector>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/core/backend.h"
#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/geometry/boundary_sampler.h"

namespace bte {

enum BoundaryPathSamplingStrategy {
  kBoundaryPathSampleArea = 0,
  kBoundaryPathSampleDistanceWeighted = 1,
};

struct BoundaryPathTracerOptions {
  int paths_per_site = 128;
  int max_depth = 4;
  int source_samples_per_b = 1;
  uint64_t seed = 1;
  int sample_buffer_size = 4096;
  double russian_roulette_continue_probability = 0.8;
  double dirichlet_impedance = 0.0;
  // Throughput clamping is BIASED TRUNCATION, not variance reduction (the README
  // called it the latter; AGENTS.md 18 permits it only as a debug feature). It is off
  // by default (0.0 = disabled). When enabled, every clamp event is counted and
  // surfaced in BoundaryPathTracerStats::clamp_event_fraction as a bias diagnostic.
  double clamp_max_throughput = 0.0;
  double cache_termination_radius = 0.0;
  int cache_termination_min_sample_count = 0;
  BoundaryPathSamplingStrategy sampling_strategy = kBoundaryPathSampleArea;
  int distance_weight_candidate_count = 4;
  ComputeBackend backend = ComputeBackend::kAuto;
};

struct BoundaryPathTracerStats {
  double mean_response_norm = 0.0;
  double mean_variance_norm = 0.0;
  double mean_termination_depth = 0.0;
  double cache_termination_fraction = 0.0;
  // Bias diagnostic: mean number of throughput-clamp events per path. Any value > 0
  // means the estimate is truncated and therefore biased.
  double clamp_event_fraction = 0.0;
};

struct BoundaryPathTracerResult {
  BoundaryResponseCache cache;
  BoundaryPathTracerStats stats;
};

// Dispatches to the CPU or CUDA driver according to options.backend.
BoundaryPathTracerResult trace_boundary_paths(
    const BoundarySampler& sampler,
    const BoundaryResponseCache& query_sites,
    Material mat,
    const BoundaryPathTracerOptions& options,
    const BoundaryResponseCache* terminal_cache = nullptr);

// CPU reference driver (serial / OpenMP). Always available.
BoundaryPathTracerResult trace_boundary_paths_cpu(
    const BoundarySampler& sampler,
    const BoundaryResponseCache& query_sites,
    Material mat,
    const BoundaryPathTracerOptions& options,
    const BoundaryResponseCache* terminal_cache = nullptr);

#if defined(BTE_WITH_CUDA)
// CUDA driver. Only linked when the library is built with CUDA support.
BoundaryPathTracerResult trace_boundary_paths_cuda(
    const BoundarySampler& sampler,
    const BoundaryResponseCache& query_sites,
    Material mat,
    const BoundaryPathTracerOptions& options,
    const BoundaryResponseCache* terminal_cache = nullptr);
#endif

}  // namespace bte
