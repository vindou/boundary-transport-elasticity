#include "boundary_transport_elasticity/query/field_query.h"

#include <stdexcept>
#include <vector>

#include "boundary_transport_elasticity/query/field_query_kernels.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bte {

std::vector<QueryOutput> query_fields_monte_carlo_cpu(
    const std::vector<Vec3>& queries,
    const BoundaryResponseCache& cache,
    const BoundarySampler& sampler,
    Material mat,
    const FieldQueryOptions& options) {
  if (queries.empty()) {
    return {};
  }
  if (options.samples_per_query <= 0 || options.sample_buffer_size <= 0) {
    throw std::invalid_argument("Field query options must use positive sample counts");
  }

  const std::vector<BoundarySample> sample_buffer_host =
      sampler.generate_boundary_sample_buffer(options.seed, options.sample_buffer_size);
  const int sample_count = static_cast<int>(sample_buffer_host.size());
  const int cache_count = static_cast<int>(cache.size());
  const int query_count = static_cast<int>(queries.size());

  std::vector<QueryOutput> outputs(static_cast<std::size_t>(query_count));

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int idx = 0; idx < query_count; ++idx) {
    outputs[static_cast<std::size_t>(idx)] = query_field_at_point(
        queries[static_cast<std::size_t>(idx)], cache.entries().data(), cache_count,
        sample_buffer_host.data(), sample_count, mat, options.samples_per_query,
        options.min_boundary_clearance, options.seed, idx);
  }

  return outputs;
}

std::vector<QueryOutput> query_fields_monte_carlo(
    const std::vector<Vec3>& queries,
    const BoundaryResponseCache& cache,
    const BoundarySampler& sampler,
    Material mat,
    const FieldQueryOptions& options) {
  ComputeBackend backend = options.backend;
  if (backend == ComputeBackend::kAuto) {
    backend = bte_cuda_available() ? ComputeBackend::kCuda : ComputeBackend::kCpu;
  }
#if defined(BTE_WITH_CUDA)
  if (backend == ComputeBackend::kCuda) {
    return query_fields_monte_carlo_cuda(queries, cache, sampler, mat, options);
  }
#else
  if (backend == ComputeBackend::kCuda) {
    throw std::runtime_error(
        "CUDA backend requested but library built without BTE_WITH_CUDA");
  }
#endif
  return query_fields_monte_carlo_cpu(queries, cache, sampler, mat, options);
}

}  // namespace bte
