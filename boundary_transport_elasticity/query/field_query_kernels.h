#pragma once

#include <cstdint>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/cache/cache_query.h"
#include "boundary_transport_elasticity/core/common.h"
#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/core/mc_random.h"
#include "boundary_transport_elasticity/core/tensors.h"
#include "boundary_transport_elasticity/geometry/boundary_geometry.h"
#include "boundary_transport_elasticity/kernels/kelvin.h"
#include "boundary_transport_elasticity/query/field_query.h"
#include "boundary_transport_elasticity/query/stress_recovery.h"

// Per-query-point Monte Carlo field estimator, shared by the CUDA kernel and the
// CPU reference driver. There is exactly one implementation of the numerics here
// so the two backends cannot drift apart.
//
// NOTE (Phase 0): this preserves v1 behaviour verbatim, including the
// min_boundary_clearance skip-and-divide-by-accepted-count behaviour (a known bug
// fixed in a later phase). The accumulation is a single serial pass over samples
// (no shared-memory reduction) so the CPU and CUDA backends are bit-comparable.

namespace bte {

BTE_HD BTE_INLINE double query_vec_norm(const Vec3& v) {
  return sqrt(norm_sq(v));
}

BTE_HD BTE_INLINE double query_scalar_max(double a, double b) {
  return a > b ? a : b;
}

BTE_HD BTE_INLINE Vec3 query_component_mul(const Vec3& a, const Vec3& b) {
  return Vec3(a.x * b.x, a.y * b.y, a.z * b.z);
}

BTE_HD BTE_INLINE Vec3 query_component_div(const Vec3& a, double s) {
  return Vec3(a.x / s, a.y / s, a.z / s);
}

BTE_HD BTE_INLINE Mat3 query_component_mul(const Mat3& a, const Mat3& b) {
  Mat3 out;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out[i][j] = a[i][j] * b[i][j];
    }
  }
  return out;
}

BTE_HD BTE_INLINE void query_reconstruct_boundary_fields(
    const BoundarySample& sample,
    const BoundaryCacheQueryResult& q_query,
    Vec3* u,
    Vec3* t) {
  if (sample.bc_type == kBoundaryConditionDirichlet) {
    *u = sample.prescribed_u;
    *t = q_query.q_mean;
  } else {
    *u = q_query.q_mean;
    *t = sample.prescribed_t;
  }
}

BTE_HD BTE_INLINE Mat3 query_tensor3_times_vec(const Tensor3& t, const Vec3& v) {
  Mat3 out;
  for (int i = 0; i < 3; ++i) {
    for (int k = 0; k < 3; ++k) {
      double sum = 0.0;
      for (int j = 0; j < 3; ++j) {
        sum += t(i, j, k) * v[j];
      }
      out[i][k] = sum;
    }
  }
  return out;
}

BTE_HD BTE_INLINE double query_von_mises_from_stress(const Mat3& s) {
  const double s11 = s[0][0];
  const double s22 = s[1][1];
  const double s33 = s[2][2];
  const double s12 = s[0][1];
  const double s23 = s[1][2];
  const double s13 = s[0][2];
  const double value = 0.5 * (
      (s11 - s22) * (s11 - s22) +
      (s22 - s33) * (s22 - s33) +
      (s33 - s11) * (s33 - s11) +
      6.0 * (s12 * s12 + s23 * s23 + s13 * s13));
  return sqrt(value > 0.0 ? value : 0.0);
}

// Compute the Monte Carlo field estimate for one query point x. This performs a
// single serial accumulation over samples_per_query samples (matching the CPU and
// CUDA backends exactly). The RNG keying reproduces the v1 kernel verbatim.
BTE_HD BTE_INLINE QueryOutput query_field_at_point(
    const Vec3& x,
    const BoundaryCacheEntry* cache,
    int cache_count,
    const BoundarySample* samples,
    int sample_count,
    const Material& mat,
    int samples_per_query,
    double min_boundary_clearance,
    uint64_t seed,
    int query_idx) {
  Vec3 u_sum;
  Vec3 u_sumsq;
  Mat3 grad_sum;
  Mat3 grad_sumsq;
  int truncated_samples = 0;

  for (int s = 0; s < samples_per_query; ++s) {
    const uint64_t sample_seed =
        seed ^ (static_cast<uint64_t>(query_idx) * 0x9e3779b97f4a7c15ULL)
            ^ (static_cast<uint64_t>(s + 1) * 0xc2b2ae3d27d4eb4fULL);
    const int sample_index =
        static_cast<int>(random_unit(sample_seed) * static_cast<double>(sample_count))
        % sample_count;
    const BoundarySample source = samples[sample_index];

    if (query_vec_norm(x - source.y) < min_boundary_clearance) {
      // TRUNCATE, do not reject: this sample contributes 0 but still counts in the
      // denominator below. Dividing by the ACCEPTED count (v1) would estimate
      // int_{Gamma\B} F dS / P(accept) -- inflated, and missing the near field.
      ++truncated_samples;
      continue;
    }

    const BoundaryCacheQueryResult q_query =
        nearest_cache_query(cache, cache_count, source.y);
    Vec3 u_boundary;
    Vec3 t_boundary;
    query_reconstruct_boundary_fields(source, q_query, &u_boundary, &t_boundary);

    Vec3 u_sample = kelvin_U(x, source.y, mat) * t_boundary
        - kelvin_T(x, source.y, source.normal, mat) * u_boundary;
    u_sample *= source.weight;

    const Mat3 grad_u_sample =
        query_tensor3_times_vec(grad_x_U(x, source.y, mat), t_boundary) -
        query_tensor3_times_vec(grad_x_T(x, source.y, source.normal, mat), u_boundary);
    const Mat3 grad_u_weighted = grad_u_sample * source.weight;

    u_sum += u_sample;
    u_sumsq += query_component_mul(u_sample, u_sample);
    grad_sum += grad_u_weighted;
    grad_sumsq += query_component_mul(grad_u_weighted, grad_u_weighted);
  }

  // Divide by ATTEMPTS, not by the accepted count: truncated samples contribute 0 to
  // the sums but remain in the denominator, which is what makes this an unbiased
  // estimator of the truncated integral.
  const int total_samples = samples_per_query;

  QueryOutput out;
  out.sample_count = total_samples;
  out.truncated_sample_count = truncated_samples;
  if (total_samples > 0) {
    const double n = static_cast<double>(total_samples);
    out.u_mean = query_component_div(u_sum, n);
    out.grad_u_mean = grad_sum / n;
  }
  if (total_samples > 1) {
    const double n = static_cast<double>(total_samples);
    const double denom = static_cast<double>(total_samples - 1) * n;
    const Vec3 u_centered =
        u_sumsq - query_component_div(query_component_mul(u_sum, u_sum), n);
    const Mat3 grad_centered =
        grad_sumsq - (1.0 / n) * query_component_mul(grad_sum, grad_sum);
    out.u_var = query_component_div(u_centered, denom);
    out.grad_u_var = grad_centered / denom;
  }
  out.strain_mean = strain_from_grad_u(out.grad_u_mean);
  out.stress_mean = stress_from_grad_u(out.grad_u_mean, mat);
  out.von_mises_mean = query_von_mises_from_stress(out.stress_mean);

  // A real 95% confidence interval on |u|, from the standard error of the mean.
  // (v1 reported signal/(signal+stderr+eps), which is not a probability.)
  const double stderr_estimate =
      sqrt(query_scalar_max(out.u_var.x, 0.0) + query_scalar_max(out.u_var.y, 0.0) +
           query_scalar_max(out.u_var.z, 0.0));
  const double signal = query_vec_norm(out.u_mean);
  const double half_width = 1.96 * stderr_estimate;
  out.u_ci.lo = signal - half_width;
  out.u_ci.hi = signal + half_width;
  return out;
}

}  // namespace bte
