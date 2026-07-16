#include "boundary_transport_elasticity/transport/boundary_path_tracer.h"

#include <stdexcept>
#include <vector>

#include "boundary_transport_elasticity/transport/boundary_path_tracer_kernels.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bte {

BoundaryPathTracerResult trace_boundary_paths_cpu(
    const BoundarySampler& sampler,
    const BoundaryResponseCache& query_sites,
    Material mat,
    const BoundaryPathTracerOptions& options,
    const BoundaryResponseCache* terminal_cache) {
  if (options.paths_per_site <= 0 || options.max_depth < 0 || options.source_samples_per_b <= 0 ||
      options.sample_buffer_size <= 0) {
    throw std::invalid_argument("Boundary path tracer requires positive path and sampling counts");
  }
  if (!(options.russian_roulette_continue_probability > 0.0 &&
        options.russian_roulette_continue_probability <= 1.0)) {
    throw std::invalid_argument("Russian roulette continuation probability must lie in (0, 1]");
  }

  const std::vector<BoundarySample> sample_buffer =
      sampler.generate_boundary_sample_buffer(options.seed, options.sample_buffer_size);
  const int sample_count = static_cast<int>(sample_buffer.size());
  const int site_count = static_cast<int>(query_sites.size());

  const BoundaryCacheEntry* terminal_entries = nullptr;
  int terminal_count = 0;
  if (terminal_cache != nullptr && terminal_cache->size() > 0) {
    terminal_entries = terminal_cache->entries().data();
    terminal_count = static_cast<int>(terminal_cache->size());
  }

  const double dirichlet_impedance =
      options.dirichlet_impedance > 0.0 ? options.dirichlet_impedance
                                        : estimate_dirichlet_impedance(query_sites, mat);

  const std::vector<BoundaryCacheEntry>& site_entries = query_sites.entries();
  std::vector<BoundaryCacheEntry> output_entries(static_cast<std::size_t>(site_count));
  std::vector<DevicePathStats> stats_host(static_cast<std::size_t>(site_count));

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int site = 0; site < site_count; ++site) {
    stats_host[static_cast<std::size_t>(site)] = trace_paths_at_site(
        site_entries.data(),
        site_count,
        site,
        sample_buffer.data(),
        sample_count,
        mat,
        options.paths_per_site,
        options.max_depth,
        options.source_samples_per_b,
        options.seed,
        options.russian_roulette_continue_probability,
        dirichlet_impedance,
        options.clamp_max_throughput,
        options.cache_termination_radius,
        options.cache_termination_min_sample_count,
        options.sampling_strategy,
        options.distance_weight_candidate_count,
        terminal_entries,
        terminal_count,
        &output_entries[static_cast<std::size_t>(site)]);
  }

  BoundaryPathTracerResult result;
  result.cache = BoundaryResponseCache(std::move(output_entries));
  for (const DevicePathStats& stat : stats_host) {
    result.stats.mean_response_norm += stat.response_norm;
    result.stats.mean_variance_norm += stat.variance_norm;
    result.stats.mean_termination_depth += stat.termination_depth;
    result.stats.cache_termination_fraction += stat.cache_terminated;
    result.stats.clamp_event_fraction += stat.clamp_events;
  }
  result.stats.mean_response_norm /= static_cast<double>(site_count);
  result.stats.mean_variance_norm /= static_cast<double>(site_count);
  result.stats.mean_termination_depth /= static_cast<double>(site_count);
  result.stats.cache_termination_fraction /= static_cast<double>(site_count);
  result.stats.clamp_event_fraction /= static_cast<double>(site_count);
  return result;
}

BoundaryPathTracerResult trace_boundary_paths(
    const BoundarySampler& sampler,
    const BoundaryResponseCache& query_sites,
    Material mat,
    const BoundaryPathTracerOptions& options,
    const BoundaryResponseCache* terminal_cache) {
  ComputeBackend backend = options.backend;
  if (backend == ComputeBackend::kAuto) {
    backend = bte_cuda_available() ? ComputeBackend::kCuda : ComputeBackend::kCpu;
  }
#if defined(BTE_WITH_CUDA)
  if (backend == ComputeBackend::kCuda) {
    return trace_boundary_paths_cuda(sampler, query_sites, mat, options, terminal_cache);
  }
#else
  if (backend == ComputeBackend::kCuda) {
    throw std::runtime_error(
        "CUDA backend requested but library built without BTE_WITH_CUDA");
  }
#endif
  return trace_boundary_paths_cpu(sampler, query_sites, mat, options, terminal_cache);
}

}  // namespace bte
