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
    const std::vector<BoundaryCacheEntry>& nodes, const Material& mat, double omega,
    uint64_t seed, int iters);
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

__global__ void single_layer_kernel(
    const BoundaryCacheEntry* nodes, int n, Material mat, Vec3* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = single_layer_source_at(nodes, n, i, mat);
}

__global__ void transport_update_kernel(
    const BoundaryCacheEntry* nodes, int n, const Vec3* u, const Vec3* f,
    Material mat, double omega, Vec3* u_next, Vec3* residual) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  Vec3 r;
  u_next[i] = transport_fixed_point_update(nodes, n, i, u, f, mat, omega, &r);
  residual[i] = r;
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
  const double omega = 2.0 * options.relaxation;

  BoundaryCacheEntry* d_nodes = nullptr;
  Vec3* d_f = nullptr;
  Vec3* d_u = nullptr;
  Vec3* d_u_next = nullptr;
  Vec3* d_res = nullptr;
  const std::size_t vbytes = sizeof(Vec3) * static_cast<std::size_t>(n);
  check_cuda(cudaMalloc(&d_nodes, sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(n)), "cudaMalloc(nodes)");
  check_cuda(cudaMalloc(&d_f, vbytes), "cudaMalloc(f)");
  check_cuda(cudaMalloc(&d_u, vbytes), "cudaMalloc(u)");
  check_cuda(cudaMalloc(&d_u_next, vbytes), "cudaMalloc(u_next)");
  check_cuda(cudaMalloc(&d_res, vbytes), "cudaMalloc(res)");
  check_cuda(cudaMemcpy(d_nodes, host_nodes.data(),
      sizeof(BoundaryCacheEntry) * static_cast<std::size_t>(n), cudaMemcpyHostToDevice), "memcpy(nodes)");

  std::vector<Vec3> u(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) u[i] = host_nodes[i].q_mean;
  check_cuda(cudaMemcpy(d_u, u.data(), vbytes, cudaMemcpyHostToDevice), "memcpy(u0)");

  const int block = 128;
  const int grid = (n + block - 1) / block;

  single_layer_kernel<<<grid, block>>>(d_nodes, n, mat, d_f);
  check_cuda(cudaGetLastError(), "single_layer launch");
  check_cuda(cudaDeviceSynchronize(), "single_layer sync");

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
    transport_update_kernel<<<grid, block>>>(d_nodes, n, d_u, d_f, mat, omega, d_u_next, d_res);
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
    result.spectral_radius =
        estimate_transport_spectral_radius(host_nodes, mat, omega, options.seed, 40);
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

  cudaFree(d_nodes);
  cudaFree(d_f);
  cudaFree(d_u);
  cudaFree(d_u_next);
  cudaFree(d_res);
  return result;
}

}  // namespace bte
