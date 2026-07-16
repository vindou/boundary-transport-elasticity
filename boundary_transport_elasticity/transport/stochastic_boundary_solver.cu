#include "boundary_transport_elasticity/transport/stochastic_boundary_solver.h"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "boundary_transport_elasticity/transport/boundary_operator.h"

// CUDA driver for the stochastic boundary transport fixed point. One thread per
// cache node; the O(N) per-node action (and hence the O(N^2) sweep) runs on the
// device, and only the length-N residual crosses the bus per iteration for the
// convergence check. Phase 4 moves the reduction on-device and adds a spatial
// index so the sweep stops being O(N^2).

namespace bte {

// Declared in the CPU translation unit; reused here for the divergence diagnostic.
double estimate_transport_spectral_radius(
    const std::vector<BoundaryCacheEntry>& nodes, const Material& mat,
    const std::vector<Mat3>& precond, double relaxation, uint64_t seed, int iters);
// Rigid-body nullspace handling, shared with the CPU driver so both backends treat
// the pure-Neumann case identically.
bool is_pure_neumann_nodes(const std::vector<BoundaryCacheEntry>& nodes);
void project_out_rigid_modes_host(std::vector<Vec3>& u,
                                  const std::vector<BoundaryCacheEntry>& nodes);

namespace {

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

// WARP-PER-SITE (AGENTS.md 13). One thread per node leaves the device almost idle:
// a 20k-node solve launches 20k threads, which is a fraction of one wave on a modern
// GPU and gives the scheduler nothing to hide the kernel latency behind. Each site's
// action is an O(N) sum, so we give it a whole warp: the 32 lanes stride the j loop
// and then reduce with __shfl_down_sync.
//
// The MATH is unchanged and still comes from boundary_operator.h -- only the
// summation ORDER differs from the CPU driver's serial loop, which is why the
// CPU/CUDA parity test uses a floating-point tolerance rather than bitwise equality.
constexpr int kWarpSize = 32;

// SoA view of the nodes for the transport inner loop (AGENTS.md: the v1 AoS entry was
// 176 B with no coalescing). BoundaryCacheEntry is ~210 B, but the sweep touches only
// y, the normal, the quadrature weight and the prescribed traction -- 80 B. Splitting
// them into parallel arrays cuts the bytes fetched per pair by ~3x.
struct NodeSoA {
  const Vec3* __restrict__ y;
  const Vec3* __restrict__ normal;
  const double* __restrict__ weight;
  const Vec3* __restrict__ tbar;
};

__device__ BTE_INLINE Vec3 warp_reduce_sum(Vec3 v) {
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    v.x += __shfl_down_sync(0xffffffffu, v.x, offset);
    v.y += __shfl_down_sync(0xffffffffu, v.y, offset);
    v.z += __shfl_down_sync(0xffffffffu, v.z, offset);
  }
  return v;
}

__global__ void single_layer_kernel(NodeSoA nd, int n, Material mat, Vec3* out) {
  const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = global_thread / kWarpSize;
  const int lane = global_thread % kWarpSize;
  if (i >= n) return;

  const Vec3 yi = nd.y[i];
  Vec3 acc;
  for (int j = lane; j < n; j += kWarpSize) {
    if (j == i) continue;
    acc += nd.weight[j] * (kelvin_U(yi, nd.y[j], mat) * nd.tbar[j]);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) out[i] = acc;
}

// P_i = L_ii^{-1}: the free term recovered numerically per node (see boundary_operator.h).
__global__ void diagonal_block_kernel(NodeSoA nd, int n, Material mat, Mat3* out) {
  const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = global_thread / kWarpSize;
  const int lane = global_thread % kWarpSize;
  if (i >= n) return;

  const Vec3 yi = nd.y[i];
  Mat3 acc;
  for (int j = lane; j < n; j += kWarpSize) {
    if (j == i) continue;
    acc += nd.weight[j] * kelvin_T(yi, nd.y[j], nd.normal[j], mat);
  }
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b)
        acc[a][b] += __shfl_down_sync(0xffffffffu, acc[a][b], offset);
  }
  if (lane == 0) {
    const Mat3 Lii = -1.0 * acc;
    out[i] = inverse_or(Lii, 2.0 * Mat3::identity());
  }
}

__global__ void transport_update_kernel(
    NodeSoA nd, int n, const Vec3* __restrict__ u, const Vec3* __restrict__ f,
    const Mat3* __restrict__ precond, Material mat, double relaxation,
    Vec3* u_next, Vec3* residual) {
  const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = global_thread / kWarpSize;
  const int lane = global_thread % kWarpSize;
  if (i >= n) return;

  const Vec3 yi = nd.y[i];
  const Vec3 ui = u[i];
  Vec3 acc;  // (L u)_i = sum_{j != i} w_j T(y_i, y_j, n_j) (u_j - u_i)
  for (int j = lane; j < n; j += kWarpSize) {
    if (j == i) continue;
    const Mat3 T = kelvin_T(yi, nd.y[j], nd.normal[j], mat);
    acc += nd.weight[j] * (T * (u[j] - ui));
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    const Vec3 r = f[i] - acc;  // residual f - L u
    residual[i] = r;
    u_next[i] = ui + relaxation * (precond[i] * r);  // q = b + K q
  }
}

double dot_vecs(const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) s += dot(a[i], b[i]);
  return s;
}

}  // namespace

StochasticTransportResult solve_stochastic_boundary_transport_cuda(
    const BoundarySampler& /*sampler*/,
    const BoundaryResponseCache& initial_cache,
    Material mat,
    const StochasticTransportOptions& options) {
  if (options.iterations <= 0) {
    throw std::invalid_argument("Transport options must use a positive iteration count");
  }
  if (!(options.relaxation > 0.0 && options.relaxation <= 1.0)) {
    throw std::invalid_argument("Relaxation must lie in (0, 1]");
  }
  const std::vector<BoundaryCacheEntry>& host_nodes = initial_cache.entries();
  const int n = static_cast<int>(host_nodes.size());
  if (n < 2) {
    throw std::invalid_argument("Boundary transport needs at least two cache nodes");
  }

  Vec3* d_y = nullptr;
  Vec3* d_nrm = nullptr;
  double* d_w = nullptr;
  Vec3* d_tbar = nullptr;
  Vec3* d_f = nullptr;
  Mat3* d_precond = nullptr;
  Vec3* d_u = nullptr;
  Vec3* d_u_next = nullptr;
  Vec3* d_res = nullptr;
  const std::size_t vbytes = sizeof(Vec3) * static_cast<std::size_t>(n);
  check_cuda(cudaMalloc(&d_y, vbytes), "cudaMalloc(y)");
  check_cuda(cudaMalloc(&d_nrm, vbytes), "cudaMalloc(normal)");
  check_cuda(cudaMalloc(&d_w, sizeof(double) * static_cast<std::size_t>(n)), "cudaMalloc(weight)");
  check_cuda(cudaMalloc(&d_tbar, vbytes), "cudaMalloc(tbar)");
  check_cuda(cudaMalloc(&d_f, vbytes), "cudaMalloc(f)");
  check_cuda(cudaMalloc(&d_precond, sizeof(Mat3) * static_cast<std::size_t>(n)), "cudaMalloc(precond)");
  check_cuda(cudaMalloc(&d_u, vbytes), "cudaMalloc(u)");
  check_cuda(cudaMalloc(&d_u_next, vbytes), "cudaMalloc(u_next)");
  check_cuda(cudaMalloc(&d_res, vbytes), "cudaMalloc(res)");
  // Pack AoS cache entries into the SoA arrays the sweep actually reads.
  {
    std::vector<Vec3> hy(n), hn(n), ht(n);
    std::vector<double> hw(n);
    for (int i = 0; i < n; ++i) {
      hy[i] = host_nodes[i].y;
      hn[i] = host_nodes[i].normal;
      hw[i] = host_nodes[i].weight;
      ht[i] = host_nodes[i].prescribed_t;
    }
    check_cuda(cudaMemcpy(d_y, hy.data(), vbytes, cudaMemcpyHostToDevice), "memcpy(y)");
    check_cuda(cudaMemcpy(d_nrm, hn.data(), vbytes, cudaMemcpyHostToDevice), "memcpy(normal)");
    check_cuda(cudaMemcpy(d_w, hw.data(), sizeof(double) * static_cast<std::size_t>(n), cudaMemcpyHostToDevice), "memcpy(weight)");
    check_cuda(cudaMemcpy(d_tbar, ht.data(), vbytes, cudaMemcpyHostToDevice), "memcpy(tbar)");
  }
  const NodeSoA nd{d_y, d_nrm, d_w, d_tbar};

  std::vector<Vec3> u(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) u[i] = host_nodes[i].q_mean;
  check_cuda(cudaMemcpy(d_u, u.data(), vbytes, cudaMemcpyHostToDevice), "memcpy(u0)");

  // One WARP per node: total threads = n * 32.
  const int block = 128;  // 4 warps per block
  const int grid = (n * kWarpSize + block - 1) / block;

  single_layer_kernel<<<grid, block>>>(nd, n, mat, d_f);
  check_cuda(cudaGetLastError(), "single_layer launch");
  diagonal_block_kernel<<<grid, block>>>(nd, n, mat, d_precond);
  check_cuda(cudaGetLastError(), "diagonal_block launch");
  check_cuda(cudaDeviceSynchronize(), "single_layer/diagonal sync");

  std::vector<Vec3> f(static_cast<std::size_t>(n));
  check_cuda(cudaMemcpy(f.data(), d_f, vbytes, cudaMemcpyDeviceToHost), "memcpy(f)");
  const double fnorm = std::sqrt(dot_vecs(f, f));
  const double fnorm_safe = fnorm > 0.0 ? fnorm : 1.0;

  StochasticTransportResult result;
  result.cache = initial_cache;
  result.history.reserve(static_cast<std::size_t>(options.iterations));

  std::vector<Vec3> res(static_cast<std::size_t>(n));
  double rel_res = 0.0;
  for (int k = 0; k < options.iterations; ++k) {
    transport_update_kernel<<<grid, block>>>(nd, n, d_u, d_f, d_precond, mat, options.relaxation, d_u_next, d_res);
    check_cuda(cudaGetLastError(), "transport_update launch");
    check_cuda(cudaDeviceSynchronize(), "transport_update sync");
    std::swap(d_u, d_u_next);

    check_cuda(cudaMemcpy(res.data(), d_res, vbytes, cudaMemcpyDeviceToHost), "memcpy(res)");
    double rr = 0.0, rmax = 0.0;
    for (int i = 0; i < n; ++i) {
      const double rn = norm(res[i]);
      rr += norm_sq(res[i]);
      rmax = rmax > rn ? rmax : rn;
    }
    rel_res = std::sqrt(rr) / fnorm_safe;
    StochasticTransportIterationStats stats;
    stats.mean_residual_norm = rel_res;
    stats.max_residual_norm = rmax / fnorm_safe;
    result.history.push_back(stats);
    if (rel_res < options.tolerance) break;
  }

  check_cuda(cudaMemcpy(u.data(), d_u, vbytes, cudaMemcpyDeviceToHost), "memcpy(u)");

  result.pure_neumann = is_pure_neumann_nodes(host_nodes);
  if (result.pure_neumann) {
    if (options.remove_rigid_translation) {
      project_out_rigid_modes_host(u, host_nodes);
      result.rigid_modes_projected = true;
    } else {
      throw std::runtime_error(
          "Pure-Neumann problem has a 6-dimensional rigid-body nullspace: the solution "
          "is only determined up to a rigid motion. Enable "
          "StochasticTransportOptions::remove_rigid_translation to project it out, or "
          "supply Dirichlet data to pin the body.");
    }
  }

  if (options.estimate_spectral_radius) {
    std::vector<Mat3> precond(static_cast<std::size_t>(n));
    check_cuda(cudaMemcpy(precond.data(), d_precond, sizeof(Mat3) * static_cast<std::size_t>(n),
        cudaMemcpyDeviceToHost), "memcpy(precond)");
    result.spectral_radius = estimate_transport_spectral_radius(
        host_nodes, mat, precond, options.relaxation, options.seed, 40);
    result.divergent = result.spectral_radius > 1.05;
  }

  std::vector<BoundaryCacheEntry> out = host_nodes;
  for (int i = 0; i < n; ++i) {
    out[i].q_mean = u[i];
    out[i].sample_count = static_cast<int>(result.history.size());
    out[i].residual_estimate = norm(res[i]);
  }
  result.cache.replace_entries(std::move(out));
  result.final_relative_residual = rel_res;
  result.converged = (rel_res < options.tolerance * 100.0) && !result.divergent;

  cudaFree(d_y);
  cudaFree(d_nrm);
  cudaFree(d_w);
  cudaFree(d_tbar);
  cudaFree(d_f);
  cudaFree(d_precond);
  cudaFree(d_u);
  cudaFree(d_u_next);
  cudaFree(d_res);
  return result;
}

}  // namespace bte
