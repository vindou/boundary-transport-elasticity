// Phase 0: CPU/CUDA parity over the *solvers* (not just the kernels).
//
// The CPU and CUDA drivers share one BTE_HD per-element implementation and one
// counter-based RNG keyed by integer indices, so for a fixed seed/options the two
// backends must agree to floating-point tolerance. These tests only compile when
// the CUDA backend is built.

#include <cmath>
#include <vector>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/geometry/analytic_surfaces.h"
#include "boundary_transport_elasticity/geometry/boundary_sampler.h"
#include "boundary_transport_elasticity/query/field_query.h"
#include "boundary_transport_elasticity/transport/boundary_path_tracer.h"
#include "boundary_transport_elasticity/transport/stochastic_boundary_solver.h"
#include "tests/test_utils.h"

namespace bte::test {

namespace {

BoundarySampler make_test_sampler() {
  BoundaryCondition bc;
  bc.bc_type = kBoundaryConditionNeumann;
  bc.prescribed_t = Vec3(0.1, -0.05, 0.2);
  return BoundarySampler(make_box_boundary(Vec3(-1, -1, -1), Vec3(1, 1, 1), bc));
}

// RELATIVE difference. An absolute tolerance is meaningless here: the same absolute
// gap can be machine-precision agreement on a small solution or total disagreement on
// a large one. (Measured: CPU vs CUDA agree to ~1e-15 relative; the CUDA warp
// reduction sums the O(N) site action in a different ORDER than the CPU's serial
// loop, so bitwise equality is not expected -- only reassociation-level agreement.)
double max_relative_qmean_diff(const BoundaryResponseCache& a, const BoundaryResponseCache& b) {
  double worst = 0.0;
  double scale = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    worst = std::max(worst, norm(a.entries()[i].q_mean - b.entries()[i].q_mean));
    scale = std::max(scale, norm(a.entries()[i].q_mean));
  }
  return scale > 0.0 ? worst / scale : worst;
}

}  // namespace

void transport_cpu_cuda_parity() {
  const BoundarySampler sampler = make_test_sampler();
  const Material mat{1.0, 0.3};
  const BoundaryResponseCache cache =
      BoundaryResponseCache::initialize_from_stratified(sampler, 200, 7u);

  StochasticTransportOptions opts;
  opts.iterations = 12;
  opts.tolerance = 1.0e-12;
  opts.seed = 4242u;

  opts.backend = ComputeBackend::kCpu;
  const auto cpu = solve_stochastic_boundary_transport(sampler, cache, mat, opts);
  opts.backend = ComputeBackend::kCuda;
  const auto gpu = solve_stochastic_boundary_transport(sampler, cache, mat, opts);

  require_close(max_relative_qmean_diff(cpu.cache, gpu.cache), 0.0, 1.0e-12,
                "Transport CPU/CUDA q_mean must agree to reassociation level");
}

void query_cpu_cuda_parity() {
  const BoundarySampler sampler = make_test_sampler();
  const Material mat{1.0, 0.3};
  BoundaryResponseCache cache =
      BoundaryResponseCache::initialize_from_sampler(sampler, 200, 7u);
  // Give the cache some nonzero response so u/t reconstruction is exercised.
  for (auto& e : cache.mutable_entries()) e.q_mean = Vec3(0.01, -0.02, 0.03);

  const std::vector<Vec3> pts = {Vec3(0, 0, 0), Vec3(0.3, -0.2, 0.1), Vec3(-0.4, 0.1, 0.25)};
  FieldQueryOptions opts;
  opts.samples_per_query = 256;
  opts.seed = 909u;
  opts.sample_buffer_size = 512;

  opts.backend = ComputeBackend::kCpu;
  const auto cpu = query_fields_monte_carlo(pts, cache, sampler, mat, opts);
  opts.backend = ComputeBackend::kCuda;
  const auto gpu = query_fields_monte_carlo(pts, cache, sampler, mat, opts);

  double worst = 0.0;
  for (std::size_t i = 0; i < pts.size(); ++i) {
    worst = std::max(worst, norm(cpu[i].u_mean - gpu[i].u_mean));
    worst = std::max(worst, frobenius_norm(cpu[i].stress_mean - gpu[i].stress_mean));
  }
  require_close(worst, 0.0, 1.0e-9, "Query CPU/CUDA u_mean and stress must agree");
}

void path_tracer_cpu_cuda_parity() {
  const BoundarySampler sampler = make_test_sampler();
  const Material mat{1.0, 0.3};
  const BoundaryResponseCache sites =
      BoundaryResponseCache::initialize_from_sampler(sampler, 120, 7u);

  BoundaryPathTracerOptions opts;
  opts.paths_per_site = 16;
  opts.max_depth = 3;
  opts.source_samples_per_b = 4;
  opts.seed = 1717u;
  opts.sample_buffer_size = 512;
  opts.russian_roulette_continue_probability = 0.8;

  opts.backend = ComputeBackend::kCpu;
  const auto cpu = trace_boundary_paths(sampler, sites, mat, opts, nullptr);
  opts.backend = ComputeBackend::kCuda;
  const auto gpu = trace_boundary_paths(sampler, sites, mat, opts, nullptr);

  require_close(max_relative_qmean_diff(cpu.cache, gpu.cache), 0.0, 1.0e-12,
                "Path tracer CPU/CUDA q_mean must agree to reassociation level");
}

}  // namespace bte::test
