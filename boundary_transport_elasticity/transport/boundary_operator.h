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

// One transport fixed-point update at node i:
//     u_i <- u_i + omega * ( f_i - (L u)_i ),      omega = relaxation / c = 2*relaxation
// This is the project's mandated form q = b + K q: with b = omega*f and
// K = I - omega*L. Its fixed point is exactly L u = f. The rigid modes sit at
// eigenvalue 1 (marginal, physically undetermined for pure Neumann); every other
// mode contracts, PROVIDED the nodes are well separated. Purely random (iid) nodes
// produce near-coincident pairs, and because T is O(1/R^2) a single collision blows
// rho up to ~25 and the iteration diverges -- hence stratified node placement.
BTE_HD BTE_INLINE Vec3 transport_fixed_point_update(
    const BoundaryCacheEntry* nodes, int n, int i, const Vec3* u, const Vec3* f,
    const Material& mat, double omega, Vec3* residual_out) {
  const Vec3 r = f[i] - apply_double_layer_at(nodes, n, i, u, mat);
  if (residual_out != nullptr) *residual_out = r;
  return u[i] + omega * r;
}

}  // namespace bte
