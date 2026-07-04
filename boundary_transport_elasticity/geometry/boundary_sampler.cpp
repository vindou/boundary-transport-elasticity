#include "boundary_transport_elasticity/geometry/boundary_sampler.h"

#include <algorithm>
#include <limits>
#include <random>
#include <stdexcept>

namespace bte {

namespace {

struct RandomPair {
  double u0;
  double u1;
};

RandomPair random_pair(uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  return RandomPair{dist(rng), dist(rng)};
}

double unit_pdf_density(Vec2 uv_min, Vec2 uv_max) {
  return 1.0 / ((uv_max.x - uv_min.x) * (uv_max.y - uv_min.y));
}

}  // namespace

BoundarySampler::BoundarySampler(BoundaryRepresentation boundary) : boundary_(std::move(boundary)) {
  if (boundary_.faces.empty()) {
    throw std::invalid_argument("BoundarySampler requires at least one face");
  }

  double running = 0.0;
  area_cdf_.reserve(boundary_.faces.size());
  for (const auto& face : boundary_.faces) {
    const double face_area = face->area();
    if (face_area <= 0.0) {
      throw std::invalid_argument("Boundary faces must have positive area");
    }
    running += face_area;
    area_cdf_.push_back(running);
  }
  total_area_ = running;
}

BoundarySample BoundarySampler::build_sample(
    const BoundaryFace& face,
    Vec2 uv,
    double face_probability,
    double uv_probability_density) const {
  const SurfacePointEval eval = face.eval(uv);
  BoundarySample out;
  out.y = eval.y;
  out.normal = eval.normal;
  out.pdf = face_probability * uv_probability_density;
  out.weight = eval.jacobian / out.pdf;
  out.face_id = face.face_id();
  out.uv = uv;
  out.bc_type = face.boundary_condition().bc_type;
  out.prescribed_u = face.boundary_condition().prescribed_u;
  out.prescribed_t = face.boundary_condition().prescribed_t;
  return out;
}

const BoundaryFace& BoundarySampler::select_face_by_cdf(double u01) const {
  const double target = u01 * total_area_;
  const auto it = std::lower_bound(area_cdf_.begin(), area_cdf_.end(), target);
  const std::size_t idx = static_cast<std::size_t>(std::distance(area_cdf_.begin(), it));
  return *boundary_.faces[std::min(idx, boundary_.faces.size() - 1)];
}

double BoundarySampler::conditioned_face_probability(const BoundaryFace& face, Vec3 target) const {
  const double dist2 = norm_sq(face.centroid() - target);
  return face.area() / (dist2 + 1.0e-12);
}

const BoundaryFace& BoundarySampler::select_face_conditioned(Vec3 target, double u01) const {
  double total = 0.0;
  for (const auto& face : boundary_.faces) {
    total += conditioned_face_probability(*face, target);
  }

  double accum = 0.0;
  const double threshold = u01 * total;
  for (const auto& face : boundary_.faces) {
    accum += conditioned_face_probability(*face, target);
    if (accum >= threshold) {
      return *face;
    }
  }
  return *boundary_.faces.back();
}

BoundarySample BoundarySampler::sample_boundary(uint64_t seed) const {
  const RandomPair r = random_pair(seed);
  const BoundaryFace& face = select_face_by_cdf(r.u0);
  const Vec2 uv = face.sample_uv(r.u0, r.u1);
  const double face_probability = face.area() / total_area_;
  const double uv_probability_density = unit_pdf_density(face.uv_min(), face.uv_max());
  return build_sample(face, uv, face_probability, uv_probability_density);
}

BoundarySample BoundarySampler::sample_boundary_conditioned(Vec3 target, uint64_t seed) const {
  const RandomPair r = random_pair(seed);
  const BoundaryFace& face = select_face_conditioned(target, r.u0);

  double conditioned_total = 0.0;
  for (const auto& candidate : boundary_.faces) {
    conditioned_total += conditioned_face_probability(*candidate, target);
  }
  const double face_probability = conditioned_face_probability(face, target) / conditioned_total;
  const Vec2 uv = face.sample_uv(r.u0, r.u1);
  const double uv_probability_density = unit_pdf_density(face.uv_min(), face.uv_max());
  return build_sample(face, uv, face_probability, uv_probability_density);
}

BoundarySample BoundarySampler::eval_face_uv(int face_id, Vec2 uv) const {
  for (const auto& face : boundary_.faces) {
    if (face->face_id() == face_id) {
      const double face_probability = face->area() / total_area_;
      const double uv_probability_density = unit_pdf_density(face->uv_min(), face->uv_max());
      return build_sample(*face, uv, face_probability, uv_probability_density);
    }
  }
  throw std::out_of_range("Unknown face_id in eval_face_uv");
}

std::vector<FaceDescriptor> BoundarySampler::build_face_descriptors() const {
  std::vector<FaceDescriptor> out;
  out.reserve(boundary_.faces.size());
  for (const auto& face : boundary_.faces) {
    out.push_back(face->descriptor());
  }
  return out;
}

std::vector<BoundarySample> BoundarySampler::generate_boundary_sample_buffer(uint64_t seed, int count) const {
  std::vector<BoundarySample> out;
  out.reserve(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    out.push_back(sample_boundary(seed + static_cast<uint64_t>(i)));
  }
  return out;
}

}  // namespace bte
