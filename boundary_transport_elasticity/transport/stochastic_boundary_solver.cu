#include "boundary_transport_elasticity/transport/stochastic_boundary_solver.h"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "boundary_transport_elasticity/geometry/boundary_geometry.h"
#include "boundary_transport_elasticity/kernels/kelvin.h"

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

__host__ __device__ inline Vec3 known_source_contribution(
    const BoundaryCacheEntry& target,
    const BoundarySample& source,
    const Material& mat) {
  if (norm_sq(target.y - source.y) < 1.0e-18) {
    return Vec3();
  }

  const Mat3 U = kelvin_U(target.y, source.y, mat);
  const Mat3 T = kelvin_T(target.y, source.y, source.normal, mat);
  if (source.bc_type == kBoundaryConditionDirichlet) {
    return (-1.0) * (T * source.prescribed_u);
  }
  return U * source.prescribed_t;
}

__host__ __device__ inline Vec3 unknown_transport_contribution(
    const BoundaryCacheEntry& target,
    const BoundarySample& source,
    const BoundaryCacheQueryResult& q_source,
    const Material& mat) {
  if (norm_sq(target.y - source.y) < 1.0e-18) {
    return Vec3();
  }

  const Mat3 U = kelvin_U(target.y, source.y, mat);
  const Mat3 T = kelvin_T(target.y, source.y, source.normal, mat);
  if (source.bc_type == kBoundaryConditionDirichlet) {
    return U * q_source.q_mean;
  }
  return (-1.0) * (T * q_source.q_mean);
}

__host__ __device__ inline Vec3 raw_boundary_response_proxy(
    const BoundaryCacheEntry& target,
    Vec3 displacement_estimate,
    double dirichlet_impedance) {
  if (target.bc_type == kBoundaryConditionNeumann) {
    return displacement_estimate;
  }
  return dirichlet_impedance * (target.prescribed_u - displacement_estimate);
}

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
  const int site_idx = blockIdx.x;
  if (site_idx >= cache_count || threadIdx.x != 0) {
    return;
  }

  const BoundaryCacheEntry target = cache_old[site_idx];
  Vec3 sample_mean;
  Vec3 sample_m2;

  for (int s = 0; s < samples_per_site; ++s) {
    const uint64_t site_seed = seed ^ (static_cast<uint64_t>(site_idx) * 0x9e3779b97f4a7c15ULL)
        ^ static_cast<uint64_t>(s + 1);
    const int sample_index = static_cast<int>(random_unit(site_seed) * static_cast<double>(sample_buffer_count)) % sample_buffer_count;
    const BoundarySample source = sample_buffer[sample_index];
    const BoundaryCacheQueryResult q_source = nearest_query_device(cache_old, cache_count, source.y);

    Vec3 contribution = known_source_contribution(target, source, mat);
    contribution += unknown_transport_contribution(target, source, q_source, mat);
    contribution *= source.weight;

    const int n = s + 1;
    const Vec3 delta = contribution - sample_mean;
    sample_mean += delta / static_cast<double>(n);
    const Vec3 delta2 = contribution - sample_mean;
    sample_m2.x += delta.x * delta2.x;
    sample_m2.y += delta.y * delta2.y;
    sample_m2.z += delta.z * delta2.z;
  }

  const Vec3 raw_q = raw_boundary_response_proxy(target, sample_mean, dirichlet_impedance);
  BoundaryCacheEntry updated = target;
  updated.q_mean = (1.0 - relaxation) * target.q_mean + relaxation * raw_q;
  updated.sample_count = target.sample_count + samples_per_site;

  Vec3 estimator_var;
  if (samples_per_site > 1) {
    estimator_var = sample_m2 / static_cast<double>(samples_per_site - 1);
    estimator_var = estimator_var / static_cast<double>(samples_per_site);
  }
  if (target.bc_type == kBoundaryConditionDirichlet) {
    const double scale2 = dirichlet_impedance * dirichlet_impedance;
    estimator_var *= scale2;
  }
  updated.q_var = estimator_var;
  cache_new[site_idx] = updated;

  const Vec3 residual = target.q_mean - raw_q;
  stats_out[site_idx].residual_norm = vec_norm(residual);
  stats_out[site_idx].variance_norm = vec_norm(updated.q_var);
}

double estimate_dirichlet_impedance(const BoundaryResponseCache& cache, const Material& mat) {
  if (cache.size() < 2) {
    return mat.E;
  }

  double mean_min_dist = 0.0;
  for (std::size_t i = 0; i < cache.entries().size(); ++i) {
    double best = 1.0e300;
    for (std::size_t j = 0; j < cache.entries().size(); ++j) {
      if (i == j) {
        continue;
      }
      best = std::min(best, norm(cache.entries()[i].y - cache.entries()[j].y));
    }
    mean_min_dist += best;
  }
  mean_min_dist /= static_cast<double>(cache.size());
  return mat.E / std::max(mean_min_dist, 1.0e-6);
}

}  // namespace

StochasticTransportResult solve_stochastic_boundary_transport(
    const BoundarySampler& sampler,
    const BoundaryResponseCache& initial_cache,
    Material mat,
    const StochasticTransportOptions& options) {
  if (options.iterations <= 0 || options.samples_per_site <= 0 || options.sample_buffer_size <= 0) {
    throw std::invalid_argument("Transport options must use positive iteration and sample counts");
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
  check_cuda(
      cudaMalloc(&d_old, sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(cache_count)),
      "cudaMalloc(d_old)");
  check_cuda(
      cudaMalloc(&d_new, sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(cache_count)),
      "cudaMalloc(d_new)");
  check_cuda(
      cudaMalloc(&d_samples, sizeof(BoundarySample) * sample_buffer_host.size()),
      "cudaMalloc(d_samples)");
  check_cuda(
      cudaMalloc(&d_stats, sizeof(DeviceIterationStats) * static_cast<std::size_t>(cache_count)),
      "cudaMalloc(d_stats)");

  check_cuda(cudaMemcpy(
      d_old,
      initial_cache.entries().data(),
      sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(cache_count),
      cudaMemcpyHostToDevice),
      "cudaMemcpy(d_old)");
  check_cuda(cudaMemcpy(
      d_samples,
      sample_buffer_host.data(),
      sizeof(BoundarySample) * sample_buffer_host.size(),
      cudaMemcpyHostToDevice),
      "cudaMemcpy(d_samples)");

  std::vector<BoundaryCacheEntry> current_entries = initial_cache.entries();
  std::vector<BoundaryCacheEntry> next_entries(static_cast<std::size_t>(cache_count));
  std::vector<DeviceIterationStats> stats_host(static_cast<std::size_t>(cache_count));

  const double dirichlet_impedance =
      options.dirichlet_impedance > 0.0 ? options.dirichlet_impedance
                                        : estimate_dirichlet_impedance(initial_cache, mat);

  StochasticTransportResult result;
  result.cache = initial_cache;
  result.history.reserve(static_cast<std::size_t>(options.iterations));

  for (int iter = 0; iter < options.iterations; ++iter) {
    stochastic_boundary_update_kernel<<<cache_count, 1>>>(
        d_old,
        d_new,
        cache_count,
        d_samples,
        static_cast<int>(sample_buffer_host.size()),
        mat,
        options.samples_per_site,
        options.relaxation,
        options.seed + static_cast<uint64_t>(iter) * 104729ULL,
        dirichlet_impedance,
        d_stats);
    check_cuda(cudaGetLastError(), "stochastic_boundary_update_kernel launch");
    check_cuda(cudaDeviceSynchronize(), "stochastic_boundary_update_kernel sync");

    check_cuda(cudaMemcpy(
        next_entries.data(),
        d_new,
        sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(cache_count),
        cudaMemcpyDeviceToHost),
        "cudaMemcpy(next_entries)");
    check_cuda(cudaMemcpy(
        stats_host.data(),
        d_stats,
        sizeof(DeviceIterationStats) * static_cast<std::size_t>(cache_count),
        cudaMemcpyDeviceToHost),
        "cudaMemcpy(stats_host)");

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
    check_cuda(cudaMemcpy(
        d_old,
        current_entries.data(),
        sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(cache_count),
        cudaMemcpyHostToDevice),
        "cudaMemcpy(d_old iteration)");
  }

  result.cache.replace_entries(std::move(current_entries));

  cudaFree(d_old);
  cudaFree(d_new);
  cudaFree(d_samples);
  cudaFree(d_stats);
  return result;
}

}  // namespace bte
