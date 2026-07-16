#pragma once

#include <cstdint>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/cache/cache_query.h"
#include "boundary_transport_elasticity/core/common.h"
#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/core/mc_random.h"
#include "boundary_transport_elasticity/geometry/boundary_geometry.h"
#include "boundary_transport_elasticity/kernels/kelvin.h"

// Per-site stochastic boundary transport update, shared by the CUDA kernel and
// the CPU reference driver. There is exactly one implementation of the numerics
// here so the two backends cannot drift apart.
//
// NOTE (Phase 0): this preserves v1 behaviour verbatim, including the missing
// free term and the dirichlet_impedance penalty, so that the CPU/GPU parity test
// has a well-defined reference. Phase 2 replaces the body with the free-term /
// singularity-subtracted formulation in this single location.

namespace bte {

struct StochasticSiteResult {
  BoundaryCacheEntry updated;
  double residual_norm;
  double variance_norm;
};

BTE_HD BTE_INLINE Vec3 known_source_contribution(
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

BTE_HD BTE_INLINE Vec3 unknown_transport_contribution(
    const BoundaryCacheEntry& target,
    const BoundarySample& source,
    const BoundaryCacheQueryResult& q_source,
    const Material& mat) {
  if (norm_sq(target.y - source.y) < 1.0e-18) {
    return Vec3();
  }
  const Mat3 U = kelvin_U(target.y, source.y, mat);
  const Mat3 T = kelvin_T(target.y, source.y, source.normal, mat);
  if (source.bc_type == kBoundaryConditionDirichlet) {
    return U * q_source.q_mean;
  }
  return (-1.0) * (T * q_source.q_mean);
}

BTE_HD BTE_INLINE Vec3 raw_boundary_response_proxy(
    const BoundaryCacheEntry& target,
    Vec3 displacement_estimate,
    double dirichlet_impedance) {
  if (target.bc_type == kBoundaryConditionNeumann) {
    return displacement_estimate;
  }
  return dirichlet_impedance * (target.prescribed_u - displacement_estimate);
}

// Compute the transport update for one cache site. seed is the per-iteration seed
// (already offset by the iteration index by the caller).
BTE_HD BTE_INLINE StochasticSiteResult stochastic_boundary_update_site(
    const BoundaryCacheEntry* cache_old,
    int cache_count,
    int site_idx,
    const BoundarySample* sample_buffer,
    int sample_buffer_count,
    const Material& mat,
    int samples_per_site,
    double relaxation,
    uint64_t seed,
    double dirichlet_impedance) {
  const BoundaryCacheEntry target = cache_old[site_idx];
  Vec3 sample_mean;
  Vec3 sample_m2;

  for (int s = 0; s < samples_per_site; ++s) {
    const uint64_t site_seed = seed ^
        (static_cast<uint64_t>(site_idx) * 0x9e3779b97f4a7c15ULL) ^
        static_cast<uint64_t>(s + 1);
    const int sample_index =
        static_cast<int>(random_unit(site_seed) *
                         static_cast<double>(sample_buffer_count)) %
        sample_buffer_count;
    const BoundarySample source = sample_buffer[sample_index];
    const BoundaryCacheQueryResult q_source =
        nearest_cache_query(cache_old, cache_count, source.y);

    Vec3 contribution = known_source_contribution(target, source, mat);
    contribution += unknown_transport_contribution(target, source, q_source, mat);
    contribution *= source.weight;

    const int n = s + 1;
    const Vec3 delta = contribution - sample_mean;
    sample_mean += delta / static_cast<double>(n);
    const Vec3 delta2 = contribution - sample_mean;
    sample_m2.x += delta.x * delta2.x;
    sample_m2.y += delta.y * delta2.y;
    sample_m2.z += delta.z * delta2.z;
  }

  const Vec3 raw_q =
      raw_boundary_response_proxy(target, sample_mean, dirichlet_impedance);
  BoundaryCacheEntry updated = target;
  updated.q_mean = (1.0 - relaxation) * target.q_mean + relaxation * raw_q;
  updated.sample_count = target.sample_count + samples_per_site;

  Vec3 estimator_var;
  if (samples_per_site > 1) {
    estimator_var = sample_m2 / static_cast<double>(samples_per_site - 1);
    estimator_var = estimator_var / static_cast<double>(samples_per_site);
  }
  if (target.bc_type == kBoundaryConditionDirichlet) {
    const double scale2 = dirichlet_impedance * dirichlet_impedance;
    estimator_var *= scale2;
  }
  updated.q_var = estimator_var;

  const Vec3 residual = target.q_mean - raw_q;
  StochasticSiteResult result;
  result.updated = updated;
  result.residual_norm = norm(residual);
  result.variance_norm = norm(updated.q_var);
  return result;
}

// Cache-site spacing based Dirichlet impedance (v1 penalty). Host-only; used to
// seed the penalty when the caller does not override it. Marked clearly as a
// discretization-dependent hack that Phase 2 removes.
inline double estimate_dirichlet_impedance(
    const BoundaryResponseCache& cache,
    const Material& mat) {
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
      const double d = norm(cache.entries()[i].y - cache.entries()[j].y);
      best = d < best ? d : best;
    }
    mean_min_dist += best;
  }
  mean_min_dist /= static_cast<double>(cache.size());
  return mat.E / (mean_min_dist > 1.0e-6 ? mean_min_dist : 1.0e-6);
}

}  // namespace bte
