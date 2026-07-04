#pragma once

#include <string>
#include <vector>

#include "boundary_transport_elasticity/geometry/boundary_geometry.h"

namespace bte {

struct BoundaryConditionSelectorRule {
  std::string selector_type;
  int face_id = -1;
  std::string face_name;
  BoundaryCondition bc;
};

void apply_boundary_condition_rules(
    BoundaryRepresentation* boundary,
    const std::vector<BoundaryConditionSelectorRule>& rules);

void apply_face_boundary_condition(
    BoundaryRepresentation* boundary,
    int face_id,
    const BoundaryCondition& bc);

}  // namespace bte
