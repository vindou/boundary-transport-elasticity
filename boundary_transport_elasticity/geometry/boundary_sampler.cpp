#include "boundary_transport_elasticity/geometry/boundary_sampler.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "boundary_transport_elasticity/core/mc_random.h"

namespace bte {

namespace {

// Three INDEPENDENT uniforms derived from one integer seed via counter-based
// hashing: one for face selection, two for the (u, v) parameter draw. v1 used a
// std::mt19937_64 per sample and, worse, consumed the SAME uniform for both face
// selection and the u parameter (leaving 5/6 of every face unsampled). Using
// distinct hash dimensions removes both problems and is stateless / parallel-safe.
struct RandomTriple {
  double u_face;
  double u_param;
  double v_param;
};

RandomTriple random_triple(uint64_t seed) {
  return RandomTriple{
      random_unit(stream_key(seed, 0, 0, 0, 0)),
      random_unit(stream_key(seed, 0, 0, 0, 1)),
      random_unit(stream_key(seed, 0, 0, 0, 2))};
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
    double face_probability) const {
  const SurfacePointEval eval = face.eval(uv);
  const double uv_probability_density = face.sample_pdf(uv);
  BoundarySample out;
  out.y = eval.y;
  out.normal = eval.normal;
  out.pdf = face_probability * uv_probability_density;
  out.weight = eval.jacobian / out.pdf;
  out.face_id = face.face_id();
  out.uv = uv;
  out.bc_type = face.boundary_condition().bc_type;
  out.prescribed_u = face.boundary_condition().prescribed_u;
  // Bake any pressure load into the effective traction using the outward-solid
  // normal at this point: t_bar = prescribed_t - pressure * n.
  out.prescribed_t = face.boundary_condition().prescribed_t -
                     face.boundary_condition().pressure * eval.normal;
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
  const RandomTriple r = random_triple(seed);
  const BoundaryFace& face = select_face_by_cdf(r.u_face);
  const Vec2 uv = face.sample_uv(r.u_param, r.v_param);
  const double face_probability = face.area() / total_area_;
  return build_sample(face, uv, face_probability);
}

BoundarySample BoundarySampler::sample_boundary_conditioned(Vec3 target, uint64_t seed) const {
  const RandomTriple r = random_triple(seed);
  const BoundaryFace& face = select_face_conditioned(target, r.u_face);

  double conditioned_total = 0.0;
  for (const auto& candidate : boundary_.faces) {
    conditioned_total += conditioned_face_probability(*candidate, target);
  }
  const double face_probability = conditioned_face_probability(face, target) / conditioned_total;
  const Vec2 uv = face.sample_uv(r.u_param, r.v_param);
  return build_sample(face, uv, face_probability);
}

BoundarySample BoundarySampler::eval_face_uv(int face_id, Vec2 uv) const {
  for (const auto& face : boundary_.faces) {
    if (face->face_id() == face_id) {
      const double face_probability = face->area() / total_area_;
      return build_sample(*face, uv, face_probability);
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

std::vector<BoundarySample> BoundarySampler::generate_stratified_sample_buffer(
    uint64_t seed, int count) const {
  std::vector<BoundarySample> out;
  out.reserve(static_cast<std::size_t>(count));
  const std::size_t num_faces = boundary_.faces.size();
  for (std::size_t fi = 0; fi < num_faces; ++fi) {
    const BoundaryFace& face = *boundary_.faces[fi];
    const double face_probability = face.area() / total_area_;
    // Share of the total nodes for this face (at least 1).
    int n_f = static_cast<int>(std::llround(static_cast<double>(count) * face_probability));
    if (n_f < 1) n_f = 1;
    // Near-square stratification grid.
    int ku = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n_f))));
    if (ku < 1) ku = 1;
    const int kv = (n_f + ku - 1) / ku;
    for (int a = 0; a < ku; ++a) {
      for (int b = 0; b < kv; ++b) {
        const uint64_t cell = static_cast<uint64_t>(fi) * 0x100000001b3ULL +
                              static_cast<uint64_t>(a) * 73856093ULL +
                              static_cast<uint64_t>(b) * 19349663ULL;
        // Jitter within the MIDDLE HALF of each cell (0.25..0.75), which guarantees
        // a minimum inter-node spacing of half a cell. Full-cell jitter can place
        // adjacent-cell samples arbitrarily close across the shared edge, which
        // reintroduces the ill-conditioning stratification is meant to remove.
        const double ju = 0.25 + 0.5 * random_unit(stream_key(seed, cell, 0, 0, 0));
        const double jv = 0.25 + 0.5 * random_unit(stream_key(seed, cell, 0, 0, 1));
        const double u01 = (static_cast<double>(a) + ju) / static_cast<double>(ku);
        const double v01 = (static_cast<double>(b) + jv) / static_cast<double>(kv);
        const Vec2 uv = face.sample_uv(u01, v01);
        BoundarySample s = build_sample(face, uv, face_probability);
        // Convert the Monte Carlo weight (jacobian/pdf) into the QUADRATURE weight
        // this node owns: q = (jacobian/sample_pdf) * cell_area_in_uv01
        //                   = (weight_MC * face_probability) / (ku * kv).
        // So sum_j q_j F_j approximates the surface integral of F directly.
        s.weight = s.weight * face_probability / static_cast<double>(ku * kv);
        out.push_back(s);
      }
    }
  }
  return out;
}

}  // namespace bte
