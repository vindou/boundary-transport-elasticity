#include "boundary_transport_elasticity/transport/boundary_path_tracer.h"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>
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

struct DevicePathStats {
  double variance_norm;
  double response_norm;
  double termination_depth;
  double cache_terminated;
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

__host__ __device__ inline Mat3 unknown_transport_operator(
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

__host__ __device__ inline Vec3 raw_boundary_response_proxy(
    const BoundaryCacheEntry& target,
    Vec3 displacement_estimate,
    double dirichlet_impedance) {
  if (target.bc_type == kBoundaryConditionNeumann) {
    return displacement_estimate;
  }
  return dirichlet_impedance * (target.prescribed_u - displacement_estimate);
}

__host__ __device__ inline double discrete_selection_weight(
    const BoundaryCacheEntry& target,
    const BoundarySample& sample,
    BoundaryPathSamplingStrategy strategy) {
  if (strategy == kBoundaryPathSampleDistanceWeighted) {
    return 1.0 / (norm_sq(target.y - sample.y) + 1.0e-6);
  }
  return 1.0;
}

__host__ __device__ inline int select_sample_index(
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

__host__ __device__ inline double throughput_scale(const Mat3& m) {
  return frobenius_norm(m);
}

__host__ __device__ inline Vec3 estimate_boundary_source(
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
  const int site_idx = blockIdx.x;
  if (site_idx >= site_count || threadIdx.x != 0) {
    return;
  }

  const BoundaryCacheEntry root = query_sites[site_idx];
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
        const BoundaryCacheQueryResult terminal = nearest_query_device(terminal_cache_entries, terminal_cache_count, current.y);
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
          throughput *= clamp_max_throughput / tnorm;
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
  output_entries[site_idx] = out;
  output_stats[site_idx].variance_norm = vec_norm(out.q_var);
  output_stats[site_idx].response_norm = vec_norm(out.q_mean);
  output_stats[site_idx].termination_depth = mean_depth / static_cast<double>(paths_per_site);
  output_stats[site_idx].cache_terminated = cache_terminated_count / static_cast<double>(paths_per_site);
}

}  // namespace

BoundaryPathTracerResult trace_boundary_paths(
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

  boundary_path_trace_kernel<<<site_count, 1>>>(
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
  }
  result.stats.mean_response_norm /= static_cast<double>(site_count);
  result.stats.mean_variance_norm /= static_cast<double>(site_count);
  result.stats.mean_termination_depth /= static_cast<double>(site_count);
  result.stats.cache_termination_fraction /= static_cast<double>(site_count);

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
