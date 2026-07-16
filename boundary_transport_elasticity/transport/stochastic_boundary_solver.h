#pragma once

#include <cstdint>
#include <vector>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/core/backend.h"
#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/geometry/boundary_sampler.h"

namespace bte {

struct StochasticTransportOptions {
  int iterations = 1;
  int samples_per_site = 32;
  double relaxation = 0.2;
  uint64_t seed = 1;
  int sample_buffer_size = 4096;
  double dirichlet_impedance = 0.0;
  ComputeBackend backend = ComputeBackend::kAuto;
};

struct StochasticTransportIterationStats {
  double mean_residual_norm = 0.0;
  double max_residual_norm = 0.0;
  double mean_variance_norm = 0.0;
};

struct StochasticTransportResult {
  BoundaryResponseCache cache;
  std::vector<StochasticTransportIterationStats> history;
};

// Dispatches to the CPU or CUDA driver according to options.backend.
StochasticTransportResult solve_stochastic_boundary_transport(
    const BoundarySampler& sampler,
    const BoundaryResponseCache& initial_cache,
    Material mat,
    const StochasticTransportOptions& options);

// CPU reference driver (serial / OpenMP). Always available.
StochasticTransportResult solve_stochastic_boundary_transport_cpu(
    const BoundarySampler& sampler,
    const BoundaryResponseCache& initial_cache,
    Material mat,
    const StochasticTransportOptions& options);

#if defined(BTE_WITH_CUDA)
// CUDA driver. Only linked when the library is built with CUDA support.
StochasticTransportResult solve_stochastic_boundary_transport_cuda(
    const BoundarySampler& sampler,
    const BoundaryResponseCache& initial_cache,
    Material mat,
    const StochasticTransportOptions& options);
#endif

}  // namespace bte
