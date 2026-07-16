#pragma once

#include <cstdint>
#include <vector>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/core/backend.h"
#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/core/tensors.h"
#include "boundary_transport_elasticity/geometry/boundary_sampler.h"

namespace bte {

// A real confidence interval for a scalar estimate.
struct Interval {
  double lo = 0.0;
  double hi = 0.0;
};

struct QueryOutput {
  Vec3 u_mean;
  Vec3 u_var;  // variance OF THE MEAN

  Mat3 grad_u_mean;
  Mat3 grad_u_var;

  Mat3 strain_mean;
  Mat3 stress_mean;

  double von_mises_mean = 0.0;

  // AGENTS.md 15 / 24.9: a stochastic estimate must expose its sample count and a
  // real confidence interval. v1 shipped `confidence = signal/(signal+stderr+eps)`,
  // an ad-hoc number in [0,1] that is neither a probability nor an interval. Gone.
  int sample_count = 0;            // samples ATTEMPTED (the estimator's denominator)
  int truncated_sample_count = 0;  // samples dropped by the clearance cut (bias diagnostic)
  Interval u_ci;                   // 95% CI on |u_mean| (+/- 1.96 sigma)
};

struct FieldQueryOptions {
  int samples_per_query = 1024;
  uint64_t seed = 1;
  int sample_buffer_size = 4096;
  // Samples closer than this to the boundary are TRUNCATED: their contribution is
  // dropped but they remain in the denominator, so the estimator is unbiased for the
  // truncated integral int_{Gamma \ B} F dS. v1 divided by the ACCEPTED count, which
  // estimates that integral inflated by 1/P(accept) and silently drops the near
  // field. The number of truncated samples is now reported per query.
  double min_boundary_clearance = 1.0e-4;
  ComputeBackend backend = ComputeBackend::kAuto;
};

// Dispatches to the CPU or CUDA driver according to options.backend.
std::vector<QueryOutput> query_fields_monte_carlo(
    const std::vector<Vec3>& queries,
    const BoundaryResponseCache& cache,
    const BoundarySampler& sampler,
    Material mat,
    const FieldQueryOptions& options);

// CPU reference driver (serial / OpenMP). Always available.
std::vector<QueryOutput> query_fields_monte_carlo_cpu(
    const std::vector<Vec3>& queries,
    const BoundaryResponseCache& cache,
    const BoundarySampler& sampler,
    Material mat,
    const FieldQueryOptions& options);

#if defined(BTE_WITH_CUDA)
// CUDA driver. Only linked when the library is built with CUDA support.
std::vector<QueryOutput> query_fields_monte_carlo_cuda(
    const std::vector<Vec3>& queries,
    const BoundaryResponseCache& cache,
    const BoundarySampler& sampler,
    Material mat,
    const FieldQueryOptions& options);
#endif

}  // namespace bte
