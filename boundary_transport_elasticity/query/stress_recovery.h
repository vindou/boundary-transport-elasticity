#pragma once

#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/core/tensors.h"

namespace bte {

BTE_HD BTE_INLINE Mat3 strain_from_grad_u(const Mat3& grad_u) {
  return 0.5 * (grad_u + transpose(grad_u));
}

BTE_HD BTE_INLINE Mat3 stress_from_strain(const Mat3& strain, const Material& mat) {
  Mat3 stress = 2.0 * mat.mu() * strain;
  const double volumetric = mat.lambda() * trace(strain);
  for (int i = 0; i < 3; ++i) {
    stress[i][i] += volumetric;
  }
  return stress;
}

BTE_HD BTE_INLINE Mat3 stress_from_grad_u(const Mat3& grad_u, const Material& mat) {
  return stress_from_strain(strain_from_grad_u(grad_u), mat);
}

}  // namespace bte
