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

// A pure-Neumann problem (traction prescribed everywhere) has NO Dirichlet data to
// pin the body, so the solution is determined only up to the six rigid modes -- which
// is exactly the nullspace of L (L[rigid] = 0). Detect it rather than assume it.
}  // namespace

bool is_pure_neumann_nodes(const std::vector<BoundaryCacheEntry>& nodes) {
  for (const BoundaryCacheEntry& e : nodes) {
    if (e.bc_type == kBoundaryConditionDirichlet) return false;
  }
  return true;
}

// Project u onto the orthogonal complement of all SIX rigid modes (3 translations +
// 3 rotations about the area-weighted centroid), in the area-weighted inner product.
// Removing only the mean (translation) would leave the 3 rotation modes free to drift.
void project_out_rigid_modes_host(std::vector<Vec3>& u,
                                  const std::vector<BoundaryCacheEntry>& nodes) {
  const std::size_t n = u.size();
  double wsum = 0.0;
  Vec3 centroid;
  for (std::size_t i = 0; i < n; ++i) {
    wsum += nodes[i].weight;
    centroid += nodes[i].weight * nodes[i].y;
  }
  if (!(wsum > 0.0)) return;
  centroid = centroid / wsum;

  // Build the six rigid modes evaluated at the nodes.
  std::vector<std::vector<Vec3>> modes(6, std::vector<Vec3>(n));
  for (std::size_t i = 0; i < n; ++i) {
    const Vec3 d = nodes[i].y - centroid;
    for (int k = 0; k < 3; ++k) {
      Vec3 e;
      e[k] = 1.0;
      modes[k][i] = e;                 // translation along e_k
      modes[3 + k][i] = cross(e, d);   // rotation about e_k
    }
  }

  auto wdot = [&](const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) s += nodes[i].weight * dot(a[i], b[i]);
    return s;
  };

  // Gram-Schmidt the modes, then subtract u's component along each.
  for (int m = 0; m < 6; ++m) {
    for (int j = 0; j < m; ++j) {
      const double nj = wdot(modes[j], modes[j]);
      if (!(nj > 0.0)) continue;
      const double c = wdot(modes[m], modes[j]) / nj;
      for (std::size_t i = 0; i < n; ++i) modes[m][i] -= c * modes[j][i];
    }
    const double nm = wdot(modes[m], modes[m]);
    if (!(nm > 0.0)) continue;  // degenerate (e.g. a rotation axis with no lever arm)
    const double c = wdot(u, modes[m]) / nm;
    for (std::size_t i = 0; i < n; ++i) u[i] -= c * modes[m][i];
  }
}

// Power iteration on the transport iteration operator K = I - omega*L. rho ~ 1 is
// expected and benign: that is the rigid-body nullspace (L[rigid] = 0 => K[rigid] =
// rigid). rho meaningfully above 1 means the node set is ill-conditioned (the
// classic cause is iid sampling putting two nodes almost on top of each other,
// which the O(1/R^2) traction kernel turns into an enormous coupling).
double estimate_transport_spectral_radius(
    const std::vector<BoundaryCacheEntry>& nodes, const Material& mat,
    const std::vector<Mat3>& precond, double relaxation, uint64_t seed, int iters) {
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
    for (int i = 0; i < n; ++i) v[i] = v[i] - relaxation * (precond[i] * Lv[i]);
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
  // Jacobi preconditioner P_i = L_ii^{-1} = (-D_i)^{-1}: the free term c(y_i)
  // recovered numerically, which is 1/2 on smooth patches and the local solid-angle
  // value at edges/corners. Built once (it does not depend on u).
  std::vector<Mat3> precond(static_cast<std::size_t>(n));
  {
    const Mat3 smooth_fallback = 2.0 * Mat3::identity();  // 1/c with c = 1/2
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
      const Mat3 Lii = -1.0 * diagonal_block_at(nodes.data(), n, i, mat);
      precond[i] = inverse_or(Lii, smooth_fallback);
    }
  }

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
                                               precond.data(), mat, options.relaxation, &r);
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

  // Rigid-body nullspace (AGENTS.md 25.7 / Phase 3.7): detect pure-Neumann and either
  // project out the six rigid modes or fail loudly -- never silently return a solution
  // with an undetermined rigid component.
  result.pure_neumann = is_pure_neumann_nodes(nodes);
  if (result.pure_neumann) {
    if (options.remove_rigid_translation) {
      project_out_rigid_modes_host(u, nodes);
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
    result.spectral_radius = estimate_transport_spectral_radius(
        nodes, mat, precond, options.relaxation, options.seed, 40);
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
