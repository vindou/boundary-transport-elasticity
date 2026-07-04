#pragma once

#include <string>

#include "boundary_transport_elasticity/geometry/boundary_geometry.h"

namespace bte {

BoundaryRepresentation load_step_boundary_representation(
    const std::string& step_path,
    const BoundaryCondition& default_bc);

}  // namespace bte
