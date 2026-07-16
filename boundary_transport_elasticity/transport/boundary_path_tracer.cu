#include "boundary_transport_elasticity/transport/boundary_path_tracer.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "boundary_transport_elasticity/transport/boundary_path_tracer_kernels.h"

namespace bte {

namespace {

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

// One thread per query site: each thread runs the shared per-site path loop.
// Sites are independent, so numerics are identical to the CPU driver via
// trace_paths_at_site().
__global__ void boundary_path_trace_kernel(
    const BoundaryCacheEntry* query_sites,
    int site_count,
    const BoundarySample* sample_buffer,
    int sample_buffer_count,
    Material mat,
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
    BoundaryCacheEntry* output_entries,
    DevicePathStats* output_stats) {
  const int site_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (site_idx >= site_count) {
    return;
  }
  output_stats[site_idx] = trace_paths_at_site(
      query_sites,
      site_count,
      site_idx,
      sample_buffer,
      sample_buffer_count,
      mat,
      paths_per_site,
      max_depth,
      source_samples_per_b,
      seed,
      russian_roulette_continue_probability,
      dirichlet_impedance,
      clamp_max_throughput,
      cache_termination_radius,
      cache_termination_min_sample_count,
      sampling_strategy,
      distance_weight_candidate_count,
      terminal_cache_entries,
      terminal_cache_count,
      &output_entries[site_idx]);
}

}  // namespace

BoundaryPathTracerResult trace_boundary_paths_cuda(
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

  const std::vector<BoundarySample> sample_buffer_host =
      sampler.generate_boundary_sample_buffer(options.seed, options.sample_buffer_size);
  const int site_count = static_cast<int>(query_sites.size());

  BoundaryCacheEntry* d_sites = nullptr;
  BoundaryCacheEntry* d_output = nullptr;
  BoundarySample* d_samples = nullptr;
  DevicePathStats* d_stats = nullptr;
  BoundaryCacheEntry* d_terminal = nullptr;

  check_cuda(cudaMalloc(&d_sites, sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(site_count)), "cudaMalloc(d_sites)");
  check_cuda(cudaMalloc(&d_output, sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(site_count)), "cudaMalloc(d_output)");
  check_cuda(cudaMalloc(&d_samples, sizeof(BoundarySample) * sample_buffer_host.size()), "cudaMalloc(d_samples)");
  check_cuda(cudaMalloc(&d_stats, sizeof(DevicePathStats) * static_cast<std::size_t>(site_count)), "cudaMalloc(d_stats)");
  check_cuda(cudaMemcpy(
      d_sites,
      query_sites.entries().data(),
      sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(site_count),
      cudaMemcpyHostToDevice),
      "cudaMemcpy(d_sites)");
  check_cuda(cudaMemcpy(
      d_samples,
      sample_buffer_host.data(),
      sizeof(BoundarySample) * sample_buffer_host.size(),
      cudaMemcpyHostToDevice),
      "cudaMemcpy(d_samples)");

  int terminal_count = 0;
  if (terminal_cache != nullptr && terminal_cache->size() > 0) {
    terminal_count = static_cast<int>(terminal_cache->size());
    check_cuda(cudaMalloc(&d_terminal, sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(terminal_count)), "cudaMalloc(d_terminal)");
    check_cuda(cudaMemcpy(
        d_terminal,
        terminal_cache->entries().data(),
        sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(terminal_count),
        cudaMemcpyHostToDevice),
        "cudaMemcpy(d_terminal)");
  }

  const double dirichlet_impedance =
      options.dirichlet_impedance > 0.0 ? options.dirichlet_impedance
                                        : estimate_dirichlet_impedance(query_sites, mat);

  const int block = 128;
  const int grid = (site_count + block - 1) / block;
  boundary_path_trace_kernel<<<grid, block>>>(
      d_sites,
      site_count,
      d_samples,
      static_cast<int>(sample_buffer_host.size()),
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
      d_terminal,
      terminal_count,
      d_output,
      d_stats);
  check_cuda(cudaGetLastError(), "boundary_path_trace_kernel launch");
  check_cuda(cudaDeviceSynchronize(), "boundary_path_trace_kernel sync");

  std::vector<BoundaryCacheEntry> output_entries(static_cast<std::size_t>(site_count));
  std::vector<DevicePathStats> stats_host(static_cast<std::size_t>(site_count));
  check_cuda(cudaMemcpy(
      output_entries.data(),
      d_output,
      sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(site_count),
      cudaMemcpyDeviceToHost),
      "cudaMemcpy(output_entries)");
  check_cuda(cudaMemcpy(
      stats_host.data(),
      d_stats,
      sizeof(DevicePathStats) * static_cast<std::size_t>(site_count),
      cudaMemcpyDeviceToHost),
      "cudaMemcpy(stats_host)");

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

  cudaFree(d_sites);
  cudaFree(d_output);
  cudaFree(d_samples);
  cudaFree(d_stats);
  if (d_terminal != nullptr) {
    cudaFree(d_terminal);
  }
  return result;
}

}  // namespace bte
