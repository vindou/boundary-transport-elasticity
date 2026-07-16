#pragma once

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/core/common.h"
#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/geometry/boundary_geometry.h"
#include "boundary_transport_elasticity/kernels/kelvin.h"

// Matrix-free boundary transport operator for the free-term / singularity-
// subtracted (Walk-on-Boundary) elastic BIE.
//
// The boundary is represented by stratified Monte Carlo collocation nodes (the
// cache sites), each carrying a quadrature weight w_j equal to the surface area it
// owns, so the surface integral of F is approximated by sum_j w_j F_j. Nothing
// here assembles a matrix -- each routine is one target's O(N) action, launched
// per node on CPU or CUDA.
//
// DERIVATION (see docs/ARCHITECTURE.md for full signs).
// The direct BIE at a boundary point carries a free term:
//     c(y) u(y) + CPV int_Gamma T(y,z,n_z) u(z) dS_z = int_Gamma U(y,z) t(z) dS_z.
// The rigid-body identity gives c(y) I = -CPV int_Gamma T dS exactly (= +1/2 I on a
// smooth boundary, measured here as -0.49787 -> -1/2 as the exclusion cap shrinks).
// Subtracting the singularity with that identity,
//     CPV int T u dS = int T(y,z)[u(z)-u(y)] dS + (CPV int T dS) u(y)
//                    = int T(y,z)[u(z)-u(y)] dS - c(y) u(y),
// the free term and the CPV self-term CANCEL identically, leaving
//     (L u)(y) := int_Gamma T(y,z,n_z) [u(z) - u(y)] dS_z  =  f(y),
//     f(y)     := int_Gamma U(y,z) t_bar(z) dS_z            (single layer).
// So c(y) is handled exactly WITHOUT ever evaluating a principal value, and this
// holds at edges and corners too (where c != 1/2), because the identity is exact
// pointwise. The [u(z)-u(y)] difference also drops the integrand from O(1/R^2) to
// O(1/R) -- integrable, and its variance collapses near the target.
//
// v1 evaluated the INTERIOR representation formula at a boundary point, i.e. used
// c = 1 where the truth is 1/2: the transport operator was wrong by ~2x, and a
// rigid translation was mapped to ~0.4979 of itself instead of to itself.
//
// L annihilates rigid motions (L[rigid] = 0), so the pure-Neumann problem is
// determined only up to the 6 rigid modes -- exactly as the physics requires.

namespace bte {

// f_i = sum_{j != i} w_j U(y_i, y_j) t_bar_j        (single layer, weakly singular)
BTE_HD BTE_INLINE Vec3 single_layer_source_at(
    const BoundaryCacheEntry* nodes, int n, int i, const Material& mat) {
  const Vec3 yi = nodes[i].y;
  Vec3 acc;
  for (int j = 0; j < n; ++j) {
    if (j == i) continue;
    acc += nodes[j].weight * (kelvin_U(yi, nodes[j].y, mat) * nodes[j].prescribed_t);
  }
  return acc;
}

// (L u)_i = sum_{j != i} w_j T(y_i, y_j, n_j) (u_j - u_i)   (subtracted double layer)
BTE_HD BTE_INLINE Vec3 apply_double_layer_at(
    const BoundaryCacheEntry* nodes, int n, int i, const Vec3* u, const Material& mat) {
  const Vec3 yi = nodes[i].y;
  const Vec3 ui = u[i];
  Vec3 acc;
  for (int j = 0; j < n; ++j) {
    if (j == i) continue;
    const Mat3 T = kelvin_T(yi, nodes[j].y, nodes[j].normal, mat);
    acc += nodes[j].weight * (T * (u[j] - ui));
  }
  return acc;
}

// Diagonal block of the discrete subtracted operator at node i:
//     D_i := sum_{j != i} w_j T(y_i, y_j, n_j)   ~   CPV int_Gamma T dS  =  -c(y_i) I
// so  L_ii = -D_i  ~  c(y_i) I.
//
// This is the free term recovered NUMERICALLY, straight from the identity the whole
// formulation rests on -- no solid-angle formula required. On a smooth patch it comes
// out as ~ (1/2) I; at an edge or a corner it automatically takes the local value.
// It does not depend on u, so the solver computes it once and reuses it.
BTE_HD BTE_INLINE Mat3 diagonal_block_at(
    const BoundaryCacheEntry* nodes, int n, int i, const Material& mat) {
  const Vec3 yi = nodes[i].y;
  Mat3 acc;
  for (int j = 0; j < n; ++j) {
    if (j == i) continue;
    acc += nodes[j].weight * kelvin_T(yi, nodes[j].y, nodes[j].normal, mat);
  }
  return acc;
}

// One transport fixed-point update at node i, Jacobi-preconditioned:
//     u_i <- u_i + relaxation * P_i ( f_i - (L u)_i ),      P_i = L_ii^{-1} = (-D_i)^{-1}
//
// This is the project's mandated form q = b + K q, with b = relaxation*P*f and
// K = I - relaxation*P*L; its fixed point is exactly L u = f, unchanged.
//
// Why precondition rather than use a scalar omega: the natural step is omega = 1/c,
// and c = 1/2 ONLY on a smooth boundary. A cube has edges and corners where c is the
// local solid-angle fraction, so a single scalar omega tuned for c = 1/2 over-relaxes
// those nodes and the iteration diverges (measured rho = 4.41 on a box, vs 0.987 on a
// sphere shell). P_i = L_ii^{-1} reduces to 2I on smooth patches -- reproducing the
// old omega = 2 exactly -- and adapts by itself at corners.
//
// The rigid modes sit at eigenvalue 1 (marginal; physically undetermined for pure
// Neumann). Every other mode contracts PROVIDED the nodes are well separated: purely
// random (iid) sampling produces near-coincident pairs, and because T is O(1/R^2) one
// collision blows rho up to ~25. Hence stratified node placement.
BTE_HD BTE_INLINE Vec3 transport_fixed_point_update(
    const BoundaryCacheEntry* nodes, int n, int i, const Vec3* u, const Vec3* f,
    const Mat3* precond, const Material& mat, double relaxation, Vec3* residual_out) {
  const Vec3 r = f[i] - apply_double_layer_at(nodes, n, i, u, mat);
  if (residual_out != nullptr) *residual_out = r;
  return u[i] + relaxation * (precond[i] * r);
}

}  // namespace bte
