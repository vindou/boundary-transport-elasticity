#pragma once

#include <cstdint>
#include <vector>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/core/backend.h"
#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/core/tensors.h"
#include "boundary_transport_elasticity/geometry/boundary_sampler.h"

namespace bte {

struct QueryOutput {
  Vec3 u_mean;
  Vec3 u_var;

  Mat3 grad_u_mean;
  Mat3 grad_u_var;

  Mat3 strain_mean;
  Mat3 stress_mean;

  double von_mises_mean = 0.0;
  double confidence = 0.0;
};

struct FieldQueryOptions {
  int samples_per_query = 1024;
  uint64_t seed = 1;
  int sample_buffer_size = 4096;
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
