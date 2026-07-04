#pragma once

#include <cstdint>
#include <vector>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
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

StochasticTransportResult solve_stochastic_boundary_transport(
    const BoundarySampler& sampler,
    const BoundaryResponseCache& initial_cache,
    Material mat,
    const StochasticTransportOptions& options);

}  // namespace bte
