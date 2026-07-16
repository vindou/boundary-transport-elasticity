#pragma once

#include <cstdint>
#include <vector>

#include "boundary_transport_elasticity/geometry/boundary_geometry.h"

namespace bte {

class BoundarySampler {
 public:
  explicit BoundarySampler(BoundaryRepresentation boundary);

  BoundarySample sample_boundary(uint64_t seed) const;
  BoundarySample sample_boundary_conditioned(Vec3 target, uint64_t seed) const;
  BoundarySample eval_face_uv(int face_id, Vec2 uv) const;

  std::vector<FaceDescriptor> build_face_descriptors() const;
  std::vector<BoundarySample> generate_boundary_sample_buffer(uint64_t seed, int count) const;

  // Stratified (jittered) area-uniform samples: each face gets a share of `count`
  // proportional to its area, laid out on a near-square grid over the face's
  // sampling domain with one jittered sample per cell. This enforces good node
  // spacing, which the collocation least-squares solve needs -- pure random
  // sampling produces near-coincident node pairs that make the transport operator
  // catastrophically ill-conditioned. Still mesh-free: points carry no connectivity.
  std::vector<BoundarySample> generate_stratified_sample_buffer(uint64_t seed, int count) const;

  double total_area() const { return total_area_; }
  std::size_t face_count() const { return boundary_.faces.size(); }

 private:
  BoundarySample build_sample(
      const BoundaryFace& face,
      Vec2 uv,
      double face_probability) const;

  const BoundaryFace& select_face_by_cdf(double u01) const;
  const BoundaryFace& select_face_conditioned(Vec3 target, double u01) const;
  double conditioned_face_probability(const BoundaryFace& face, Vec3 target) const;

  BoundaryRepresentation boundary_;
  std::vector<double> area_cdf_;
  double total_area_ = 0.0;
};

}  // namespace bte
