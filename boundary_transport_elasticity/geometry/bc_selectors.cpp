#include "boundary_transport_elasticity/geometry/bc_selectors.h"

#include <stdexcept>

namespace bte {

namespace {

bool matches_rule(const BoundaryFace& face, const BoundaryConditionSelectorRule& rule) {
  if (rule.selector_type == "default") {
    return true;
  }
  if (rule.selector_type == "face_id") {
    return face.face_id() == rule.face_id;
  }
  if (rule.selector_type == "face_name") {
    return face.face_name() == rule.face_name;
  }
  throw std::invalid_argument("Unsupported boundary-condition selector type: " + rule.selector_type);
}

}  // namespace

void apply_boundary_condition_rules(
    BoundaryRepresentation* boundary,
    const std::vector<BoundaryConditionSelectorRule>& rules) {
  if (boundary == nullptr) {
    throw std::invalid_argument("Boundary representation pointer must not be null");
  }
  for (const auto& face : boundary->faces) {
    for (const auto& rule : rules) {
      if (matches_rule(*face, rule)) {
        face->set_boundary_condition(rule.bc);
      }
    }
  }
}

void apply_face_boundary_condition(
    BoundaryRepresentation* boundary,
    int face_id,
    const BoundaryCondition& bc) {
  if (boundary == nullptr) {
    throw std::invalid_argument("Boundary representation pointer must not be null");
  }
  for (const auto& face : boundary->faces) {
    if (face->face_id() == face_id) {
      face->set_boundary_condition(bc);
      return;
    }
  }
  throw std::out_of_range("Unknown face_id while applying boundary condition");
}

}  // namespace bte
