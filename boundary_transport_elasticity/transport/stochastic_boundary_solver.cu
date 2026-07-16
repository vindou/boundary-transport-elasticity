#include "boundary_transport_elasticity/transport/stochastic_boundary_solver.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "boundary_transport_elasticity/transport/stochastic_boundary_kernels.h"

namespace bte {

namespace {

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

struct DeviceIterationStats {
  double residual_norm;
  double variance_norm;
};

// One warp per cache site: lane 0 runs the shared per-site kernel. The transport
// inner loop is inherently serial over samples (Welford accumulation), so the
// warp-parallel reduction lands in Phase 4; for now this keeps a single source of
// numerics with the CPU driver via stochastic_boundary_update_site().
__global__ void stochastic_boundary_update_kernel(
    const BoundaryCacheEntry* cache_old,
    BoundaryCacheEntry* cache_new,
    int cache_count,
    const BoundarySample* sample_buffer,
    int sample_buffer_count,
    Material mat,
    int samples_per_site,
    double relaxation,
    uint64_t seed,
    double dirichlet_impedance,
    DeviceIterationStats* stats_out) {
  const int site_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (site_idx >= cache_count) {
    return;
  }
  const StochasticSiteResult r = stochastic_boundary_update_site(
      cache_old, cache_count, site_idx, sample_buffer, sample_buffer_count, mat,
      samples_per_site, relaxation, seed, dirichlet_impedance);
  cache_new[site_idx] = r.updated;
  stats_out[site_idx].residual_norm = r.residual_norm;
  stats_out[site_idx].variance_norm = r.variance_norm;
}

}  // namespace

StochasticTransportResult solve_stochastic_boundary_transport_cuda(
    const BoundarySampler& sampler,
    const BoundaryResponseCache& initial_cache,
    Material mat,
    const StochasticTransportOptions& options) {
  if (options.iterations <= 0 || options.samples_per_site <= 0 ||
      options.sample_buffer_size <= 0) {
    throw std::invalid_argument(
        "Transport options must use positive iteration and sample counts");
  }
  if (!(options.relaxation > 0.0 && options.relaxation <= 1.0)) {
    throw std::invalid_argument("Relaxation must lie in (0, 1]");
  }

  const std::vector<BoundarySample> sample_buffer_host =
      sampler.generate_boundary_sample_buffer(options.seed, options.sample_buffer_size);

  BoundaryCacheEntry* d_old = nullptr;
  BoundaryCacheEntry* d_new = nullptr;
  BoundarySample* d_samples = nullptr;
  DeviceIterationStats* d_stats = nullptr;

  const int cache_count = static_cast<int>(initial_cache.size());
  check_cuda(cudaMalloc(&d_old, sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(cache_count)), "cudaMalloc(d_old)");
  check_cuda(cudaMalloc(&d_new, sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(cache_count)), "cudaMalloc(d_new)");
  check_cuda(cudaMalloc(&d_samples, sizeof(BoundarySample) * sample_buffer_host.size()), "cudaMalloc(d_samples)");
  check_cuda(cudaMalloc(&d_stats, sizeof(DeviceIterationStats) * static_cast<std::size_t>(cache_count)), "cudaMalloc(d_stats)");

  check_cuda(cudaMemcpy(d_old, initial_cache.entries().data(),
      sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(cache_count),
      cudaMemcpyHostToDevice), "cudaMemcpy(d_old)");
  check_cuda(cudaMemcpy(d_samples, sample_buffer_host.data(),
      sizeof(BoundarySample) * sample_buffer_host.size(),
      cudaMemcpyHostToDevice), "cudaMemcpy(d_samples)");

  std::vector<BoundaryCacheEntry> current_entries = initial_cache.entries();
  std::vector<BoundaryCacheEntry> next_entries(static_cast<std::size_t>(cache_count));
  std::vector<DeviceIterationStats> stats_host(static_cast<std::size_t>(cache_count));

  const double dirichlet_impedance =
      options.dirichlet_impedance > 0.0 ? options.dirichlet_impedance
                                        : estimate_dirichlet_impedance(initial_cache, mat);

  StochasticTransportResult result;
  result.cache = initial_cache;
  result.history.reserve(static_cast<std::size_t>(options.iterations));

  const int block = 128;
  const int grid = (cache_count + block - 1) / block;

  for (int iter = 0; iter < options.iterations; ++iter) {
    stochastic_boundary_update_kernel<<<grid, block>>>(
        d_old, d_new, cache_count, d_samples,
        static_cast<int>(sample_buffer_host.size()), mat,
        options.samples_per_site, options.relaxation,
        options.seed + static_cast<uint64_t>(iter) * 104729ULL,
        dirichlet_impedance, d_stats);
    check_cuda(cudaGetLastError(), "stochastic_boundary_update_kernel launch");
    check_cuda(cudaDeviceSynchronize(), "stochastic_boundary_update_kernel sync");

    check_cuda(cudaMemcpy(next_entries.data(), d_new,
        sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(cache_count),
        cudaMemcpyDeviceToHost), "cudaMemcpy(next_entries)");
    check_cuda(cudaMemcpy(stats_host.data(), d_stats,
        sizeof(DeviceIterationStats) * static_cast<std::size_t>(cache_count),
        cudaMemcpyDeviceToHost), "cudaMemcpy(stats_host)");

    StochasticTransportIterationStats iter_stats;
    for (const DeviceIterationStats& s : stats_host) {
      iter_stats.mean_residual_norm += s.residual_norm;
      iter_stats.max_residual_norm = std::max(iter_stats.max_residual_norm, s.residual_norm);
      iter_stats.mean_variance_norm += s.variance_norm;
    }
    iter_stats.mean_residual_norm /= static_cast<double>(cache_count);
    iter_stats.mean_variance_norm /= static_cast<double>(cache_count);
    result.history.push_back(iter_stats);

    current_entries = next_entries;
    check_cuda(cudaMemcpy(d_old, current_entries.data(),
        sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(cache_count),
        cudaMemcpyHostToDevice), "cudaMemcpy(d_old iteration)");
  }

  result.cache.replace_entries(std::move(current_entries));

  cudaFree(d_old);
  cudaFree(d_new);
  cudaFree(d_samples);
  cudaFree(d_stats);
  return result;
}

}  // namespace bte
