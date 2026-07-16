#include "boundary_transport_elasticity/query/field_query.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "boundary_transport_elasticity/query/field_query_kernels.h"

namespace bte {

namespace {

constexpr int kQueryBlockSize = 128;

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

struct DeviceQueryPoint {
  Vec3 x;
};

// One thread per query point: each thread runs the shared per-point estimator. The
// per-point Monte Carlo loop is a single serial accumulation over samples (shared
// with the CPU driver via query_field_at_point()), so the two backends agree.
__global__ void query_fields_monte_carlo_kernel(
    const DeviceQueryPoint* queries,
    int query_count,
    const BoundaryCacheEntry* cache_entries,
    int cache_count,
    const BoundarySample* sample_buffer,
    int sample_buffer_count,
    Material mat,
    int samples_per_query,
    double min_boundary_clearance,
    uint64_t seed,
    QueryOutput* outputs) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= query_count) {
    return;
  }
  outputs[idx] = query_field_at_point(
      queries[idx].x, cache_entries, cache_count, sample_buffer, sample_buffer_count,
      mat, samples_per_query, min_boundary_clearance, seed, idx);
}

}  // namespace

std::vector<QueryOutput> query_fields_monte_carlo_cuda(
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

  std::vector<BoundarySample> sample_buffer_host =
      sampler.generate_boundary_sample_buffer(options.seed, options.sample_buffer_size);
  std::vector<DeviceQueryPoint> queries_host;
  queries_host.reserve(queries.size());
  for (const Vec3& x : queries) {
    queries_host.push_back(DeviceQueryPoint{x});
  }

  DeviceQueryPoint* d_queries = nullptr;
  BoundaryCacheEntry* d_cache = nullptr;
  BoundarySample* d_samples = nullptr;
  QueryOutput* d_outputs = nullptr;

  check_cuda(cudaMalloc(&d_queries, sizeof(DeviceQueryPoint) * queries_host.size()), "cudaMalloc(d_queries)");
  check_cuda(cudaMalloc(&d_cache, sizeof(BoundaryCacheEntry) * cache.size()), "cudaMalloc(d_cache)");
  check_cuda(cudaMalloc(&d_samples, sizeof(BoundarySample) * sample_buffer_host.size()), "cudaMalloc(d_samples)");
  check_cuda(cudaMalloc(&d_outputs, sizeof(QueryOutput) * queries_host.size()), "cudaMalloc(d_outputs)");

  check_cuda(cudaMemcpy(
      d_queries,
      queries_host.data(),
      sizeof(DeviceQueryPoint) * queries_host.size(),
      cudaMemcpyHostToDevice),
      "cudaMemcpy(d_queries)");
  check_cuda(cudaMemcpy(
      d_cache,
      cache.entries().data(),
      sizeof(BoundaryCacheEntry) * cache.size(),
      cudaMemcpyHostToDevice),
      "cudaMemcpy(d_cache)");
  check_cuda(cudaMemcpy(
      d_samples,
      sample_buffer_host.data(),
      sizeof(BoundarySample) * sample_buffer_host.size(),
      cudaMemcpyHostToDevice),
      "cudaMemcpy(d_samples)");

  const int query_count = static_cast<int>(queries_host.size());
  const int grid = (query_count + kQueryBlockSize - 1) / kQueryBlockSize;
  query_fields_monte_carlo_kernel<<<grid, kQueryBlockSize>>>(
      d_queries,
      query_count,
      d_cache,
      static_cast<int>(cache.size()),
      d_samples,
      static_cast<int>(sample_buffer_host.size()),
      mat,
      options.samples_per_query,
      options.min_boundary_clearance,
      options.seed,
      d_outputs);
  check_cuda(cudaGetLastError(), "query_fields_monte_carlo_kernel launch");
  check_cuda(cudaDeviceSynchronize(), "query_fields_monte_carlo_kernel sync");

  std::vector<QueryOutput> outputs(queries_host.size());
  check_cuda(cudaMemcpy(
      outputs.data(),
      d_outputs,
      sizeof(QueryOutput) * outputs.size(),
      cudaMemcpyDeviceToHost),
      "cudaMemcpy(outputs)");

  cudaFree(d_queries);
  cudaFree(d_cache);
  cudaFree(d_samples);
  cudaFree(d_outputs);
  return outputs;
}

}  // namespace bte
