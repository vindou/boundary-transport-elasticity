#include "boundary_transport_elasticity/transport/stochastic_boundary_solver.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "boundary_transport_elasticity/transport/stochastic_boundary_kernels.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bte {

bool bte_cuda_available() {
#if defined(BTE_WITH_CUDA)
  return true;
#else
  return false;
#endif
}

StochasticTransportResult solve_stochastic_boundary_transport_cpu(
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

  const std::vector<BoundarySample> samples =
      sampler.generate_boundary_sample_buffer(options.seed, options.sample_buffer_size);
  const int sample_count = static_cast<int>(samples.size());
  const int cache_count = static_cast<int>(initial_cache.size());

  std::vector<BoundaryCacheEntry> current = initial_cache.entries();
  std::vector<BoundaryCacheEntry> next(static_cast<std::size_t>(cache_count));

  const double dirichlet_impedance =
      options.dirichlet_impedance > 0.0 ? options.dirichlet_impedance
                                        : estimate_dirichlet_impedance(initial_cache, mat);

  StochasticTransportResult result;
  result.cache = initial_cache;
  result.history.reserve(static_cast<std::size_t>(options.iterations));

  for (int iter = 0; iter < options.iterations; ++iter) {
    const uint64_t iter_seed = options.seed + static_cast<uint64_t>(iter) * 104729ULL;
    double mean_res = 0.0;
    double max_res = 0.0;
    double mean_var = 0.0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : mean_res, mean_var) \
    reduction(max : max_res)
#endif
    for (int site = 0; site < cache_count; ++site) {
      const StochasticSiteResult r = stochastic_boundary_update_site(
          current.data(), cache_count, site, samples.data(), sample_count, mat,
          options.samples_per_site, options.relaxation, iter_seed,
          dirichlet_impedance);
      next[static_cast<std::size_t>(site)] = r.updated;
      mean_res += r.residual_norm;
      mean_var += r.variance_norm;
      max_res = std::max(max_res, r.residual_norm);
    }

    StochasticTransportIterationStats stats;
    stats.mean_residual_norm = mean_res / static_cast<double>(cache_count);
    stats.max_residual_norm = max_res;
    stats.mean_variance_norm = mean_var / static_cast<double>(cache_count);
    result.history.push_back(stats);

    current = next;
  }

  result.cache.replace_entries(std::move(current));
  return result;
}

StochasticTransportResult solve_stochastic_boundary_transport(
    const BoundarySampler& sampler,
    const BoundaryResponseCache& initial_cache,
    Material mat,
    const StochasticTransportOptions& options) {
  ComputeBackend backend = options.backend;
  if (backend == ComputeBackend::kAuto) {
    backend = bte_cuda_available() ? ComputeBackend::kCuda : ComputeBackend::kCpu;
  }
#if defined(BTE_WITH_CUDA)
  if (backend == ComputeBackend::kCuda) {
    return solve_stochastic_boundary_transport_cuda(sampler, initial_cache, mat, options);
  }
#else
  if (backend == ComputeBackend::kCuda) {
    throw std::runtime_error(
        "CUDA backend requested but library built without BTE_WITH_CUDA");
  }
#endif
  return solve_stochastic_boundary_transport_cpu(sampler, initial_cache, mat, options);
}

}  // namespace bte
