#include "boundary_transport_elasticity/geometry/analytic_surfaces.h"

#include <cmath>
#include <stdexcept>

namespace bte {

namespace {

double rectangle_area(Vec2 uv_min, Vec2 uv_max, double jacobian) {
  return (uv_max.x - uv_min.x) * (uv_max.y - uv_min.y) * jacobian;
}

double spherical_patch_area(double radius, Vec2 uv_min, Vec2 uv_max) {
  const double dphi = uv_max.x - uv_min.x;
  return radius * radius * dphi * (std::cos(uv_min.y) - std::cos(uv_max.y));
}

}  // namespace

PlaneFace::PlaneFace(
    int face_id,
    std::string face_name,
    Vec3 origin,
    Vec3 axis_u,
    Vec3 axis_v,
    Vec2 uv_min,
    Vec2 uv_max,
    BoundaryCondition bc)
    : face_id_(face_id),
      face_name_(std::move(face_name)),
      origin_(origin),
      axis_u_(axis_u),
      axis_v_(axis_v),
      uv_min_(uv_min),
      uv_max_(uv_max),
      bc_(bc),
      jacobian_(norm(cross(axis_u, axis_v))),
      normal_(normalized(cross(axis_u, axis_v))) {
  if (jacobian_ <= 0.0) {
    throw std::invalid_argument("PlaneFace requires linearly independent parametric axes");
  }
}

PlaneFace::PlaneFace(
    int face_id,
    Vec3 origin,
    Vec3 axis_u,
    Vec3 axis_v,
    Vec2 uv_min,
    Vec2 uv_max,
    BoundaryCondition bc)
    : PlaneFace(
          face_id,
          "face_" + std::to_string(face_id),
          origin,
          axis_u,
          axis_v,
          uv_min,
          uv_max,
          bc) {}

int PlaneFace::face_id() const { return face_id_; }
std::string PlaneFace::face_name() const { return face_name_; }

double PlaneFace::area() const { return rectangle_area(uv_min_, uv_max_, jacobian_); }

Vec2 PlaneFace::uv_min() const { return uv_min_; }

Vec2 PlaneFace::uv_max() const { return uv_max_; }

SurfacePointEval PlaneFace::eval(Vec2 uv) const {
  SurfacePointEval out;
  out.y = origin_ + axis_u_ * uv.x + axis_v_ * uv.y;
  out.dS_du = axis_u_;
  out.dS_dv = axis_v_;
  out.normal = normal_;
  out.jacobian = jacobian_;
  return out;
}

Vec2 PlaneFace::sample_uv(double u01, double v01) const {
  return Vec2(
      uv_min_.x + (uv_max_.x - uv_min_.x) * u01,
      uv_min_.y + (uv_max_.y - uv_min_.y) * v01);
}

// Uniform over the parameter rectangle: constant density 1/(du dv). The plane
// Jacobian is constant, so uniform (u, v) sampling is already area-uniform.
double PlaneFace::sample_pdf(Vec2 /*uv*/) const {
  return 1.0 / ((uv_max_.x - uv_min_.x) * (uv_max_.y - uv_min_.y));
}

Vec3 PlaneFace::centroid() const {
  return eval(0.5 * (uv_min_ + uv_max_)).y;
}

FaceDescriptor PlaneFace::descriptor() const {
  FaceDescriptor out;
  out.face_id = face_id_;
  out.face_name = face_name_;
  out.face_type = kAnalyticFacePlane;
  out.uv_min = uv_min_;
  out.uv_max = uv_max_;
  out.bc = bc_;
  out.reference_point = origin_;
  out.axis_u = axis_u_;
  out.axis_v = axis_v_;
  out.axis_w = normal_;
  out.params = Vec3();
  out.area = area();
  return out;
}

const BoundaryCondition& PlaneFace::boundary_condition() const { return bc_; }
void PlaneFace::set_boundary_condition(const BoundaryCondition& bc) { bc_ = bc; }

SphereFace::SphereFace(
    int face_id,
    std::string face_name,
    Vec3 center,
    double radius,
    Vec2 uv_min,
    Vec2 uv_max,
    BoundaryCondition bc,
    double outward_sign)
    : face_id_(face_id),
      face_name_(std::move(face_name)),
      center_(center),
      radius_(radius),
      uv_min_(uv_min),
      uv_max_(uv_max),
      bc_(bc),
      area_(spherical_patch_area(radius, uv_min, uv_max)),
      outward_sign_(outward_sign >= 0.0 ? 1.0 : -1.0) {
  if (radius_ <= 0.0) {
    throw std::invalid_argument("SphereFace radius must be positive");
  }
  if (area_ <= 0.0) {
    throw std::invalid_argument("SphereFace patch area must be positive");
  }
}

SphereFace::SphereFace(
    int face_id,
    Vec3 center,
    double radius,
    Vec2 uv_min,
    Vec2 uv_max,
    BoundaryCondition bc,
    double outward_sign)
    : SphereFace(
          face_id,
          "face_" + std::to_string(face_id),
          center,
          radius,
          uv_min,
          uv_max,
          bc,
          outward_sign) {}

int SphereFace::face_id() const { return face_id_; }
std::string SphereFace::face_name() const { return face_name_; }

double SphereFace::area() const { return area_; }

Vec2 SphereFace::uv_min() const { return uv_min_; }

Vec2 SphereFace::uv_max() const { return uv_max_; }

SurfacePointEval SphereFace::eval(Vec2 uv) const {
  const double phi = uv.x;
  const double theta = uv.y;
  const double sin_theta = std::sin(theta);
  const double cos_theta = std::cos(theta);
  const double sin_phi = std::sin(phi);
  const double cos_phi = std::cos(phi);

  const Vec3 radial(cos_phi * sin_theta, sin_phi * sin_theta, cos_theta);
  SurfacePointEval out;
  out.y = center_ + radius_ * radial;
  out.dS_du = Vec3(-radius_ * sin_phi * sin_theta, radius_ * cos_phi * sin_theta, 0.0);
  out.dS_dv = Vec3(
      radius_ * cos_phi * cos_theta,
      radius_ * sin_phi * cos_theta,
      -radius_ * sin_theta);
  out.normal = outward_sign_ * radial;
  out.jacobian = radius_ * radius_ * sin_theta;
  return out;
}

Vec2 SphereFace::sample_uv(double u01, double v01) const {
  const double phi = uv_min_.x + (uv_max_.x - uv_min_.x) * u01;
  const double cos_theta_min = std::cos(uv_min_.y);
  const double cos_theta_max = std::cos(uv_max_.y);
  const double cos_theta = cos_theta_min + (cos_theta_max - cos_theta_min) * v01;
  const double theta = std::acos(cos_theta);
  return Vec2(phi, theta);
}

// sample_uv draws phi uniformly and cos(theta) uniformly (area-uniform). The
// density in the (phi, theta) PARAMETER measure is therefore
//   p(phi, theta) = [1/dphi] * [sin(theta) / |d cos(theta)|],
// because cos(theta) ~ U over [cos(theta_min), cos(theta_max)] pushes forward to
// p(theta) = (1/|Delta cos theta|) * |d cos theta / d theta| = sin(theta)/|Delta cos theta|.
// With this pdf the estimator weight jacobian/(p_face*p_uv) collapses to the
// patch area (zero variance for F == 1), instead of the v1 23% bias.
double SphereFace::sample_pdf(Vec2 uv) const {
  const double dphi = uv_max_.x - uv_min_.x;
  const double dcos = std::fabs(std::cos(uv_min_.y) - std::cos(uv_max_.y));
  const double sin_theta = std::sin(uv.y);
  return sin_theta / (dphi * dcos);
}

Vec3 SphereFace::centroid() const {
  const Vec2 uv_center(0.5 * (uv_min_.x + uv_max_.x), 0.5 * (uv_min_.y + uv_max_.y));
  return eval(uv_center).y;
}

FaceDescriptor SphereFace::descriptor() const {
  FaceDescriptor out;
  out.face_id = face_id_;
  out.face_name = face_name_;
  out.face_type = kAnalyticFaceSphere;
  out.uv_min = uv_min_;
  out.uv_max = uv_max_;
  out.bc = bc_;
  out.reference_point = center_;
  out.axis_u = Vec3(1.0, 0.0, 0.0);
  out.axis_v = Vec3(0.0, 1.0, 0.0);
  out.axis_w = Vec3(0.0, 0.0, 1.0);
  out.params = Vec3(radius_, 0.0, 0.0);
  out.area = area_;
  return out;
}

const BoundaryCondition& SphereFace::boundary_condition() const { return bc_; }
void SphereFace::set_boundary_condition(const BoundaryCondition& bc) { bc_ = bc; }

BoundaryRepresentation make_box_boundary(Vec3 min_corner, Vec3 max_corner, BoundaryCondition bc) {
  BoundaryRepresentation out;
  const Vec3 dx(max_corner.x - min_corner.x, 0.0, 0.0);
  const Vec3 dy(0.0, max_corner.y - min_corner.y, 0.0);
  const Vec3 dz(0.0, 0.0, max_corner.z - min_corner.z);

  // The face normal is cross(axis_u, axis_v), and it MUST point out of the solid.
  // v1 had the (u, v) pair swapped on all six faces, so every box normal pointed
  // INWARD: int_Gamma T dS came out as +I instead of -I, flipping the sign of the
  // double layer for every box problem. It went unnoticed because the area/weight
  // tests are blind to the normal's sign. Pinned now by
  // geometry_constructors_produce_outward_normals.
  //
  //   dx x dy = +z    dy x dz = +x    dz x dx = +y   (and the swaps negate these)
  // Face names are left as the generated face_N so existing selectors/configs keep working.
  out.faces.push_back(std::make_shared<PlaneFace>(0, "face_0", Vec3(min_corner.x, min_corner.y, min_corner.z), dy, dx, Vec2(0.0, 0.0), Vec2(1.0, 1.0), bc));  // -z
  out.faces.push_back(std::make_shared<PlaneFace>(1, "face_1", Vec3(min_corner.x, min_corner.y, max_corner.z), dx, dy, Vec2(0.0, 0.0), Vec2(1.0, 1.0), bc));  // +z
  out.faces.push_back(std::make_shared<PlaneFace>(2, "face_2", Vec3(min_corner.x, min_corner.y, min_corner.z), dz, dy, Vec2(0.0, 0.0), Vec2(1.0, 1.0), bc));  // -x
  out.faces.push_back(std::make_shared<PlaneFace>(3, "face_3", Vec3(max_corner.x, min_corner.y, min_corner.z), dy, dz, Vec2(0.0, 0.0), Vec2(1.0, 1.0), bc));  // +x
  out.faces.push_back(std::make_shared<PlaneFace>(4, "face_4", Vec3(min_corner.x, min_corner.y, min_corner.z), dx, dz, Vec2(0.0, 0.0), Vec2(1.0, 1.0), bc));  // -y
  out.faces.push_back(std::make_shared<PlaneFace>(5, "face_5", Vec3(min_corner.x, max_corner.y, min_corner.z), dz, dx, Vec2(0.0, 0.0), Vec2(1.0, 1.0), bc));  // +y
  return out;
}

BoundaryRepresentation make_spherical_shell_boundary(
    Vec3 center,
    double inner_radius,
    double outer_radius,
    BoundaryCondition inner_bc,
    BoundaryCondition outer_bc) {
  if (!(inner_radius > 0.0 && outer_radius > inner_radius)) {
    throw std::invalid_argument("Shell requires 0 < inner_radius < outer_radius");
  }
  BoundaryRepresentation out;
  const Vec2 uv_min(0.0, 0.0);
  const Vec2 uv_max(2.0 * M_PI, M_PI);
  // Face 0: inner wall, outward-solid normal points inward (-radial).
  out.faces.push_back(std::make_shared<SphereFace>(
      0, "inner", center, inner_radius, uv_min, uv_max, inner_bc, -1.0));
  // Face 1: outer wall, outward-solid normal +radial.
  out.faces.push_back(std::make_shared<SphereFace>(
      1, "outer", center, outer_radius, uv_min, uv_max, outer_bc, 1.0));
  return out;
}

}  // namespace bte
