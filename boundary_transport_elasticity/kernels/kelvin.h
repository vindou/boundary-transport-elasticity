#pragma once

#include <cmath>

#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/core/tensors.h"
#include "boundary_transport_elasticity/core/vec_math.h"

namespace bte {

namespace detail {

BTE_HD BTE_INLINE double safe_radius(const Vec3& r) {
  const double r2 = norm_sq(r);
  const double eps = 1.0e-24;
  return sqrt(r2 > eps ? r2 : eps);
}

BTE_HD BTE_INLINE Mat3 kelvin_U_impl(const Vec3& x, const Vec3& y, const Material& mat) {
  const Vec3 r = x - y;
  const double R = safe_radius(r);
  const double R3 = R * R * R;
  const double coeff = 1.0 / (16.0 * M_PI * mat.mu() * (1.0 - mat.nu));
  const double a = 3.0 - 4.0 * mat.nu;

  Mat3 out = coeff * ((a / R) * Mat3::identity() + outer(r, r) / R3);
  return out;
}

BTE_HD BTE_INLINE Tensor3 grad_x_U_impl(const Vec3& x, const Vec3& y, const Material& mat) {
  const Vec3 r = x - y;
  const double R = safe_radius(r);
  const double R3 = R * R * R;
  const double R5 = R3 * R * R;
  const double coeff = 1.0 / (16.0 * M_PI * mat.mu() * (1.0 - mat.nu));
  const double a = 3.0 - 4.0 * mat.nu;

  Tensor3 grad;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 3; ++k) {
        const double delta_ij = (i == j) ? 1.0 : 0.0;
        const double delta_ik = (i == k) ? 1.0 : 0.0;
        const double delta_jk = (j == k) ? 1.0 : 0.0;
        const double first = -a * delta_ij * r[k] / R3;
        const double second =
            (delta_ik * r[j] + r[i] * delta_jk) / R3 - 3.0 * r[i] * r[j] * r[k] / R5;
        grad(i, j, k) = coeff * (first + second);
      }
    }
  }
  return grad;
}

// Sign convention:
// - r = x - y
// - n_y is the outward source normal
// - T is defined for u(x) = ∫ U(x,y) t(y) dS_y - ∫ T(x,y,n_y) u(y) dS_y
// The source traction operator acts with derivatives with respect to y.
BTE_HD BTE_INLINE Mat3 kelvin_T_impl(
    const Vec3& x,
    const Vec3& y,
    const Vec3& n_y,
    const Material& mat) {
  const Tensor3 grad_x = grad_x_U_impl(x, y, mat);
  Mat3 out;
  for (int i = 0; i < 3; ++i) {
    double div_y_row_i = 0.0;
    for (int k = 0; k < 3; ++k) {
      div_y_row_i -= grad_x(i, k, k);
    }

    for (int j = 0; j < 3; ++j) {
      double shear = 0.0;
      for (int k = 0; k < 3; ++k) {
        const double dUij_dyk = -grad_x(i, j, k);
        const double dUik_dyj = -grad_x(i, k, j);
        shear += n_y[k] * (dUij_dyk + dUik_dyj);
      }
      out[i][j] = mat.lambda() * n_y[j] * div_y_row_i + mat.mu() * shear;
    }
  }
  return out;
}

// Second derivative of the Kelvin displacement kernel: hess(i,j,k,l) =
// d^2 U_ij / dx_k dx_l. Obtained by differentiating grad_x_U_impl once more in x,
// using d r_m/dx_l = delta_ml, d(1/R^3)/dx_l = -3 r_l/R^5, d(1/R^5)/dx_l = -5 r_l/R^7.
BTE_HD BTE_INLINE double hess_x_U_component(
    int i, int j, int k, int l, const Vec3& r, double R, const Material& mat) {
  const double R3 = R * R * R;
  const double R5 = R3 * R * R;
  const double R7 = R5 * R * R;
  const double coeff = 1.0 / (16.0 * M_PI * mat.mu() * (1.0 - mat.nu));
  const double a = 3.0 - 4.0 * mat.nu;

  const double d_ij = (i == j) ? 1.0 : 0.0;
  const double d_ik = (i == k) ? 1.0 : 0.0;
  const double d_il = (i == l) ? 1.0 : 0.0;
  const double d_jk = (j == k) ? 1.0 : 0.0;
  const double d_jl = (j == l) ? 1.0 : 0.0;
  const double d_kl = (k == l) ? 1.0 : 0.0;

  // d/dx_l of [ -a d_ij r_k / R^3 ]
  const double t1 = -a * d_ij * (d_kl / R3 - 3.0 * r[k] * r[l] / R5);
  // d/dx_l of [ (d_ik r_j + r_i d_jk) / R^3 ]
  const double t2 = (d_ik * d_jl + d_il * d_jk) / R3 -
                    3.0 * (d_ik * r[j] + r[i] * d_jk) * r[l] / R5;
  // d/dx_l of [ -3 r_i r_j r_k / R^5 ]
  const double t3 = -3.0 * (d_il * r[j] * r[k] + r[i] * d_jl * r[k] + r[i] * r[j] * d_kl) / R5 +
                    15.0 * r[i] * r[j] * r[k] * r[l] / R7;
  return coeff * (t1 + t2 + t3);
}

// Analytic grad_x T. T is built from first derivatives of U (see kelvin_T_impl):
//   T_ij = -lambda n_j sum_k grad(i,k,k) - mu sum_k n_k ( grad(i,j,k) + grad(i,k,j) )
// so differentiating in x replaces every grad by the hessian above:
//   dT_ij/dx_l = -lambda n_j sum_k hess(i,k,k,l) - mu sum_k n_k ( hess(i,j,k,l) + hess(i,k,j,l) )
// This replaces v1's h=1e-6 central differences, which cost 6 full Tensor3 builds
// AND cancelled catastrophically at small R (the regime that matters most here).
BTE_HD BTE_INLINE Tensor3 grad_x_T_impl(
    const Vec3& x,
    const Vec3& y,
    const Vec3& n_y,
    const Material& mat) {
  const Vec3 r = x - y;
  const double R = safe_radius(r);
  const double lambda = mat.lambda();
  const double mu = mat.mu();

  Tensor3 out;
  for (int i = 0; i < 3; ++i) {
    for (int l = 0; l < 3; ++l) {
      double trace_il = 0.0;
      for (int k = 0; k < 3; ++k) {
        trace_il += hess_x_U_component(i, k, k, l, r, R, mat);
      }
      for (int j = 0; j < 3; ++j) {
        double shear = 0.0;
        for (int k = 0; k < 3; ++k) {
          shear += n_y[k] * (hess_x_U_component(i, j, k, l, r, R, mat) +
                             hess_x_U_component(i, k, j, l, r, R, mat));
        }
        out(i, j, l) = -lambda * n_y[j] * trace_il - mu * shear;
      }
    }
  }
  return out;
}

}  // namespace detail

BTE_HD BTE_INLINE Mat3 kelvin_U(const Vec3& x, const Vec3& y, const Material& mat) {
  return detail::kelvin_U_impl(x, y, mat);
}

BTE_HD BTE_INLINE Mat3 kelvin_T(
    const Vec3& x,
    const Vec3& y,
    const Vec3& n_y,
    const Material& mat) {
  return detail::kelvin_T_impl(x, y, n_y, mat);
}

BTE_HD BTE_INLINE Tensor3 grad_x_U(const Vec3& x, const Vec3& y, const Material& mat) {
  return detail::grad_x_U_impl(x, y, mat);
}

BTE_HD BTE_INLINE Tensor3 grad_x_T(
    const Vec3& x,
    const Vec3& y,
    const Vec3& n_y,
    const Material& mat) {
  return detail::grad_x_T_impl(x, y, n_y, mat);
}

inline Mat3 kelvin_U_cpu(const Vec3& x, const Vec3& y, const Material& mat) {
  return detail::kelvin_U_impl(x, y, mat);
}

inline Mat3 kelvin_T_cpu(const Vec3& x, const Vec3& y, const Vec3& n_y, const Material& mat) {
  return detail::kelvin_T_impl(x, y, n_y, mat);
}

inline Tensor3 grad_x_U_cpu(const Vec3& x, const Vec3& y, const Material& mat) {
  return detail::grad_x_U_impl(x, y, mat);
}

inline Tensor3 grad_x_T_cpu(
    const Vec3& x,
    const Vec3& y,
    const Vec3& n_y,
    const Material& mat) {
  return detail::grad_x_T_impl(x, y, n_y, mat);
}

}  // namespace bte
