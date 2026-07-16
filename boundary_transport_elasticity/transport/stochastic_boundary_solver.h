#pragma once

#include <cstdint>
#include <vector>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/core/backend.h"
#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/geometry/boundary_sampler.h"

namespace bte {

// Options for the stochastic boundary transport fixed point
//     q <- b + K q,   b = omega*f,  K = I - omega*L,  omega = 2*relaxation
// for the free-term / singularity-subtracted elastic BIE (see boundary_operator.h).
//
// There is no dirichlet_impedance: the free term c = 1/2 is built into the
// formulation, so the equation closes on its own and the v1 penalty (whose spring
// constant was derived from cache-site SPACING, and whose answer therefore never
// stopped depending on discretization) is gone.
//
// NOTE (v2 scope): the solve handles pure-Neumann problems (traction prescribed on
// all of Gamma, unknown boundary displacement). Mixed problems with Dirichlet
// patches need the traction BIE and are not implemented yet.
struct StochasticTransportOptions {
  int iterations = 80;
  double relaxation = 1.0;        // omega = 2 * relaxation (1/c = 2 on smooth Gamma)
  double tolerance = 1.0e-10;     // stop when ||f - L u|| / ||f|| < tolerance
  uint64_t seed = 1;
  // For a pure-Neumann problem the six rigid modes are undetermined. When true they
  // are projected out; when false the solver FAILS LOUDLY rather than returning a
  // solution with an arbitrary rigid component (AGENTS.md 25.7).
  bool remove_rigid_translation = true;
  // Estimate rho of the iteration operator by matrix-free power iteration and
  // REFUSE to report convergence when rho >= 1 (AGENTS.md 18). This is what catches
  // an ill-conditioned (e.g. iid-sampled) node set instead of silently returning
  // a diverged answer.
  bool estimate_spectral_radius = true;
  ComputeBackend backend = ComputeBackend::kAuto;
};

struct StochasticTransportIterationStats {
  double mean_residual_norm = 0.0;   // relative ||f - L u|| / ||f||
  double max_residual_norm = 0.0;
  double mean_variance_norm = 0.0;
};

struct StochasticTransportResult {
  BoundaryResponseCache cache;
  std::vector<StochasticTransportIterationStats> history;
  double final_relative_residual = 0.0;
  // converged is false whenever the residual did not reach tolerance OR the
  // iteration operator was measured divergent. Never report a converged solution
  // when spectral_radius >= 1.
  bool converged = false;
  double spectral_radius = 0.0;
  bool divergent = false;
  // True when every node carries a Neumann condition, so the problem has the six rigid
  // modes as a nullspace and the displacement is only determined up to a rigid motion.
  bool pure_neumann = false;
  bool rigid_modes_projected = false;
};

// Dispatches to the CPU or CUDA driver according to options.backend.
StochasticTransportResult solve_stochastic_boundary_transport(
    const BoundarySampler& sampler,
    const BoundaryResponseCache& initial_cache,
    Material mat,
    const StochasticTransportOptions& options);

StochasticTransportResult solve_stochastic_boundary_transport_cpu(
    const BoundarySampler& sampler,
    const BoundaryResponseCache& initial_cache,
    Material mat,
    const StochasticTransportOptions& options);

#if defined(BTE_WITH_CUDA)
StochasticTransportResult solve_stochastic_boundary_transport_cuda(
    const BoundarySampler& sampler,
    const BoundaryResponseCache& initial_cache,
    Material mat,
    const StochasticTransportOptions& options);
#endif

}  // namespace bte
