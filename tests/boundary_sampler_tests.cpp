#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include "boundary_transport_elasticity/geometry/analytic_surfaces.h"
#include "boundary_transport_elasticity/geometry/boundary_sampler.h"
#include "tests/test_utils.h"

namespace bte::test {

void boundary_eval_face_uv_returns_correct_point_and_weight() {
  BoundaryCondition bc;
  bc.bc_type = kBoundaryConditionDirichlet;
  bc.prescribed_u = Vec3(1.0, 2.0, 3.0);
  BoundaryRepresentation brep;
  brep.faces.push_back(std::make_shared<PlaneFace>(
      7,
      Vec3(1.0, 2.0, 3.0),
      Vec3(2.0, 0.0, 0.0),
      Vec3(0.0, 4.0, 0.0),
      Vec2(0.0, 0.0),
      Vec2(1.0, 1.0),
      bc));

  BoundarySampler sampler(std::move(brep));
  const BoundarySample sample = sampler.eval_face_uv(7, Vec2(0.25, 0.5));
  require_close(sample.y.x, 1.5, 1.0e-12, "Plane eval x mismatch");
  require_close(sample.y.y, 4.0, 1.0e-12, "Plane eval y mismatch");
  require_close(sample.y.z, 3.0, 1.0e-12, "Plane eval z mismatch");
  require_close(sample.pdf, 1.0, 1.0e-12, "Plane eval pdf mismatch");
  require_close(sample.weight, 8.0, 1.0e-10, "Plane eval weight mismatch");
  require(sample.bc_type == kBoundaryConditionDirichlet, "BC type mismatch");
}

void boundary_sampling_preserves_area_weights_for_equal_area_box_faces() {
  BoundaryCondition bc;
  BoundarySampler sampler(make_box_boundary(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), bc));
  const BoundarySample sample = sampler.sample_boundary(12345);
  require_close(sample.weight, sampler.total_area(), 1.0e-10, "Uniform area sample should carry total-area weight");
  require_close(norm(sample.normal), 1.0, 1.0e-12, "Sample normal should be normalized");
}

void conditioned_sampling_biases_toward_near_faces_and_keeps_pdf_positive() {
  BoundaryCondition bc;
  BoundarySampler sampler(make_box_boundary(Vec3(0.0, 0.0, 0.0), Vec3(2.0, 1.0, 1.0), bc));

  int near_hits = 0;
  int far_hits = 0;
  const Vec3 target(-0.25, 0.5, 0.5);
  for (int i = 0; i < 256; ++i) {
    const BoundarySample sample = sampler.sample_boundary_conditioned(target, 1000 + i);
    require(sample.pdf > 0.0, "Conditioned sample pdf must be positive");
    require(sample.weight > 0.0, "Conditioned sample weight must be positive");
    if (std::abs(sample.y.x - 0.0) < 1.0e-12) {
      ++near_hits;
    }
    if (std::abs(sample.y.x - 2.0) < 1.0e-12) {
      ++far_hits;
    }
  }
  require(near_hits > far_hits, "Conditioned sampler should prefer the closer x-min face over x-max face");
}

void boundary_face_descriptors_round_trip_count_and_area() {
  BoundaryCondition bc;
  BoundarySampler sampler(make_box_boundary(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 2.0, 3.0), bc));
  const std::vector<FaceDescriptor> descriptors = sampler.build_face_descriptors();
  require(descriptors.size() == 6, "Box boundary should generate six face descriptors");

  double total_area = 0.0;
  for (const FaceDescriptor& descriptor : descriptors) {
    total_area += descriptor.area;
  }
  require_close(total_area, sampler.total_area(), 1.0e-10, "Face descriptor areas should match boundary total area");
}

}  // namespace bte::test
