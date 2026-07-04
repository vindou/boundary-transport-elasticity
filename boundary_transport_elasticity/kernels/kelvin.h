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

BTE_HD BTE_INLINE Tensor3 grad_x_T_impl(
    const Vec3& x,
    const Vec3& y,
    const Vec3& n_y,
    const Material& mat) {
  const double h = 1.0e-6;
  Tensor3 out;
  for (int axis = 0; axis < 3; ++axis) {
    Vec3 step(0.0, 0.0, 0.0);
    step[axis] = h;
    const Mat3 plus = kelvin_T_impl(x + step, y, n_y, mat);
    const Mat3 minus = kelvin_T_impl(x - step, y, n_y, mat);
    const Mat3 deriv = (plus - minus) / (2.0 * h);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        out(i, j, axis) = deriv[i][j];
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
