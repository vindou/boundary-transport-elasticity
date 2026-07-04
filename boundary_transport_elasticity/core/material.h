#pragma once

#include "boundary_transport_elasticity/core/common.h"

namespace bte {

struct Material {
  double E;
  double nu;

  BTE_HD double mu() const { return E / (2.0 * (1.0 + nu)); }

  BTE_HD double lambda() const {
    return E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
  }
};

}  // namespace bte
