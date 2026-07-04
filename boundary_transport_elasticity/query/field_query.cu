#include "boundary_transport_elasticity/query/field_query.h"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "boundary_transport_elasticity/kernels/kelvin.h"
#include "boundary_transport_elasticity/query/stress_recovery.h"

namespace bte {

namespace {

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

struct DeviceQueryPoint {
  Vec3 x;
};

__host__ __device__ inline uint64_t mix_bits(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

__host__ __device__ inline double random_unit(uint64_t seed) {
  const uint64_t bits = mix_bits(seed);
  return static_cast<double>(bits & 0x1fffffffffffffULL) / static_cast<double>(0x1fffffffffffffULL);
}

__host__ __device__ inline double vec_norm(const Vec3& v) {
  return sqrt(norm_sq(v));
}

__host__ __device__ inline double scalar_max(double a, double b) {
  return a > b ? a : b;
}

__host__ __device__ inline BoundaryCacheQueryResult nearest_query_device(
    const BoundaryCacheEntry* entries,
    int count,
    Vec3 y) {
  double best_dist2 = 1.0e300;
  int best_index = 0;
  for (int i = 0; i < count; ++i) {
    const double dist2 = norm_sq(entries[i].y - y);
    if (dist2 < best_dist2) {
      best_dist2 = dist2;
      best_index = i;
    }
  }
  return BoundaryCacheQueryResult{
      entries[best_index].q_mean,
      entries[best_index].q_var,
      entries[best_index].sample_count,
      best_index};
}

__host__ __device__ inline void reconstruct_boundary_fields(
    const BoundarySample& sample,
    const BoundaryCacheQueryResult& q_query,
    Vec3* u,
    Vec3* t) {
  if (sample.bc_type == kBoundaryConditionDirichlet) {
    *u = sample.prescribed_u;
    *t = q_query.q_mean;
  } else {
    *u = q_query.q_mean;
    *t = sample.prescribed_t;
  }
}

__host__ __device__ inline Mat3 tensor3_times_vec(const Tensor3& t, const Vec3& v) {
  Mat3 out;
  for (int i = 0; i < 3; ++i) {
    for (int k = 0; k < 3; ++k) {
      double sum = 0.0;
      for (int j = 0; j < 3; ++j) {
        sum += t(i, j, k) * v[j];
      }
      out[i][k] = sum;
    }
  }
  return out;
}

__host__ __device__ inline double von_mises_from_stress(const Mat3& s) {
  const double s11 = s[0][0];
  const double s22 = s[1][1];
  const double s33 = s[2][2];
  const double s12 = s[0][1];
  const double s23 = s[1][2];
  const double s13 = s[0][2];
  const double value = 0.5 * (
      (s11 - s22) * (s11 - s22) +
      (s22 - s33) * (s22 - s33) +
      (s33 - s11) * (s33 - s11) +
      6.0 * (s12 * s12 + s23 * s23 + s13 * s13));
  return sqrt(value > 0.0 ? value : 0.0);
}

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
  const int query_idx = blockIdx.x;
  if (query_idx >= query_count || threadIdx.x != 0) {
    return;
  }

  const Vec3 x = queries[query_idx].x;
  Vec3 u_mean;
  Vec3 u_m2;
  Mat3 grad_mean;
  Mat3 grad_m2;

  for (int s = 0; s < samples_per_query; ++s) {
    const uint64_t sample_seed =
        seed ^ (static_cast<uint64_t>(query_idx) * 0x9e3779b97f4a7c15ULL)
            ^ (static_cast<uint64_t>(s + 1) * 0xc2b2ae3d27d4eb4fULL);
    const int sample_index =
        static_cast<int>(random_unit(sample_seed) * static_cast<double>(sample_buffer_count))
        % sample_buffer_count;
    const BoundarySample source = sample_buffer[sample_index];

    if (vec_norm(x - source.y) < min_boundary_clearance) {
      continue;
    }

    const BoundaryCacheQueryResult q_query =
        nearest_query_device(cache_entries, cache_count, source.y);
    Vec3 u_boundary;
    Vec3 t_boundary;
    reconstruct_boundary_fields(source, q_query, &u_boundary, &t_boundary);

    Vec3 u_sample = kelvin_U(x, source.y, mat) * t_boundary
        - kelvin_T(x, source.y, source.normal, mat) * u_boundary;
    u_sample *= source.weight;

    const Mat3 grad_u_sample =
        tensor3_times_vec(grad_x_U(x, source.y, mat), t_boundary) -
        tensor3_times_vec(grad_x_T(x, source.y, source.normal, mat), u_boundary);
    const Mat3 grad_u_weighted = grad_u_sample * source.weight;

    const int n = s + 1;
    const Vec3 du = u_sample - u_mean;
    u_mean += du / static_cast<double>(n);
    const Vec3 du2 = u_sample - u_mean;
    u_m2.x += du.x * du2.x;
    u_m2.y += du.y * du2.y;
    u_m2.z += du.z * du2.z;

    const Mat3 dg = grad_u_weighted - grad_mean;
    grad_mean = grad_mean + dg / static_cast<double>(n);
    const Mat3 dg2 = grad_u_weighted - grad_mean;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        grad_m2[i][j] += dg[i][j] * dg2[i][j];
      }
    }
  }

  QueryOutput out;
  out.u_mean = u_mean;
  if (samples_per_query > 1) {
    out.u_var = (u_m2 / static_cast<double>(samples_per_query - 1)) / static_cast<double>(samples_per_query);
    out.grad_u_var = (grad_m2 / static_cast<double>(samples_per_query - 1)) / static_cast<double>(samples_per_query);
  }
  out.grad_u_mean = grad_mean;
  out.strain_mean = strain_from_grad_u(out.grad_u_mean);
  out.stress_mean = stress_from_grad_u(out.grad_u_mean, mat);
  out.von_mises_mean = von_mises_from_stress(out.stress_mean);

  const double stderr =
      sqrt(scalar_max(out.u_var.x, 0.0) + scalar_max(out.u_var.y, 0.0) + scalar_max(out.u_var.z, 0.0));
  const double signal = vec_norm(out.u_mean);
  out.confidence = signal / (signal + stderr + 1.0e-12);
  outputs[query_idx] = out;
}

}  // namespace

std::vector<QueryOutput> query_fields_monte_carlo(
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

  query_fields_monte_carlo_kernel<<<static_cast<int>(queries_host.size()), 1>>>(
      d_queries,
      static_cast<int>(queries_host.size()),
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
