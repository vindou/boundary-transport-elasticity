#include "boundary_transport_elasticity/transport/stochastic_boundary_solver.h"

#include <cmath>
#include <stdexcept>
#include <vector>

#include "boundary_transport_elasticity/transport/boundary_operator.h"

namespace bte {

bool bte_cuda_available() {
#if defined(BTE_WITH_CUDA)
  return true;
#else
  return false;
#endif
}

namespace {

double dot_vecs(const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) s += dot(a[i], b[i]);
  return s;
}

// Area-weighted mean displacement; subtracting it removes the rigid-translation
// component of a pure-Neumann solution (part of the operator's nullspace).
void strip_rigid_translation(std::vector<Vec3>& u,
                             const std::vector<BoundaryCacheEntry>& nodes) {
  Vec3 mean;
  double wsum = 0.0;
  for (std::size_t i = 0; i < u.size(); ++i) {
    mean += nodes[i].weight * u[i];
    wsum += nodes[i].weight;
  }
  if (wsum <= 0.0) return;
  mean = mean / wsum;
  for (Vec3& v : u) v -= mean;
}

}  // namespace

// Power iteration on the transport iteration operator K = I - omega*L. rho ~ 1 is
// expected and benign: that is the rigid-body nullspace (L[rigid] = 0 => K[rigid] =
// rigid). rho meaningfully above 1 means the node set is ill-conditioned (the
// classic cause is iid sampling putting two nodes almost on top of each other,
// which the O(1/R^2) traction kernel turns into an enormous coupling).
double estimate_transport_spectral_radius(
    const std::vector<BoundaryCacheEntry>& nodes, const Material& mat, double omega,
    uint64_t seed, int iters) {
  const int n = static_cast<int>(nodes.size());
  std::vector<Vec3> v(static_cast<std::size_t>(n)), Lv(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    const uint64_t h = static_cast<uint64_t>(i) * 2654435761ULL + seed;
    v[i] = Vec3(static_cast<double>(h & 0xffff) / 65535.0 - 0.5,
                static_cast<double>((h >> 16) & 0xffff) / 65535.0 - 0.5,
                static_cast<double>((h >> 32) & 0xffff) / 65535.0 - 0.5);
  }
  double lambda = 0.0;
  for (int it = 0; it < iters; ++it) {
    const double nrm = std::sqrt(dot_vecs(v, v));
    if (!(nrm > 0.0)) break;
    for (Vec3& x : v) x = x / nrm;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) Lv[i] = apply_double_layer_at(nodes.data(), n, i, v.data(), mat);
    for (int i = 0; i < n; ++i) v[i] = v[i] - omega * Lv[i];
    lambda = std::sqrt(dot_vecs(v, v));
  }
  return lambda;
}

StochasticTransportResult solve_stochastic_boundary_transport_cpu(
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
  const std::vector<BoundaryCacheEntry>& nodes = initial_cache.entries();
  const int n = static_cast<int>(nodes.size());
  if (n < 2) {
    throw std::invalid_argument("Boundary transport needs at least two cache nodes");
  }
  // omega = relaxation / c, with c = 1/2 on a smooth boundary.
  const double omega = 2.0 * options.relaxation;

  std::vector<Vec3> f(static_cast<std::size_t>(n));
  std::vector<Vec3> u(static_cast<std::size_t>(n));
  std::vector<Vec3> u_next(static_cast<std::size_t>(n));
  std::vector<Vec3> res(static_cast<std::size_t>(n));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int i = 0; i < n; ++i) f[i] = single_layer_source_at(nodes.data(), n, i, mat);
  for (int i = 0; i < n; ++i) u[i] = nodes[i].q_mean;

  const double fnorm = std::sqrt(dot_vecs(f, f));
  const double fnorm_safe = fnorm > 0.0 ? fnorm : 1.0;

  StochasticTransportResult result;
  result.cache = initial_cache;
  result.history.reserve(static_cast<std::size_t>(options.iterations));

  double rel_res = 0.0;
  for (int k = 0; k < options.iterations; ++k) {
    double rr = 0.0;
    double rmax = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : rr) reduction(max : rmax)
#endif
    for (int i = 0; i < n; ++i) {
      Vec3 r;
      u_next[i] = transport_fixed_point_update(nodes.data(), n, i, u.data(), f.data(),
                                               mat, omega, &r);
      res[i] = r;
      const double rn = norm(r);
      rr += norm_sq(r);
      rmax = rmax > rn ? rmax : rn;
    }
    u.swap(u_next);
    rel_res = std::sqrt(rr) / fnorm_safe;

    StochasticTransportIterationStats stats;
    stats.mean_residual_norm = rel_res;
    stats.max_residual_norm = rmax / fnorm_safe;
    result.history.push_back(stats);
    if (rel_res < options.tolerance) break;
  }

  if (options.remove_rigid_translation) strip_rigid_translation(u, nodes);

  if (options.estimate_spectral_radius) {
    result.spectral_radius =
        estimate_transport_spectral_radius(nodes, mat, omega, options.seed, 40);
    // rho ~ 1 is the rigid-body mode and is expected; only flag a genuinely
    // amplifying operator.
    result.divergent = result.spectral_radius > 1.05;
  }

  std::vector<BoundaryCacheEntry> out = nodes;
  for (int i = 0; i < n; ++i) {
    out[i].q_mean = u[i];
    out[i].sample_count = static_cast<int>(result.history.size());
    out[i].residual_estimate = norm(res[i]);
  }
  result.cache.replace_entries(std::move(out));
  result.final_relative_residual = rel_res;
  // NEVER report convergence for a divergent iteration (AGENTS.md 18).
  result.converged = (rel_res < options.tolerance * 100.0) && !result.divergent;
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
