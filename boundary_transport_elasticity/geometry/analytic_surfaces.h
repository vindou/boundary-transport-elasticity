#pragma once

#include <memory>

#include "boundary_transport_elasticity/geometry/boundary_geometry.h"

namespace bte {

enum AnalyticFaceType {
  kAnalyticFacePlane = 0,
  kAnalyticFaceSphere = 1,
  kAnalyticFaceCylinder = 2,
};

class PlaneFace final : public BoundaryFace {
 public:
  PlaneFace(
      int face_id,
      std::string face_name,
      Vec3 origin,
      Vec3 axis_u,
      Vec3 axis_v,
      Vec2 uv_min,
      Vec2 uv_max,
      BoundaryCondition bc);
  PlaneFace(
      int face_id,
      Vec3 origin,
      Vec3 axis_u,
      Vec3 axis_v,
      Vec2 uv_min,
      Vec2 uv_max,
      BoundaryCondition bc);

  int face_id() const override;
  std::string face_name() const override;
  double area() const override;
  Vec2 uv_min() const override;
  Vec2 uv_max() const override;
  SurfacePointEval eval(Vec2 uv) const override;
  Vec2 sample_uv(double u01, double v01) const override;
  double sample_pdf(Vec2 uv) const override;
  Vec3 centroid() const override;
  FaceDescriptor descriptor() const override;
  const BoundaryCondition& boundary_condition() const override;
  void set_boundary_condition(const BoundaryCondition& bc) override;

 private:
  int face_id_;
  std::string face_name_;
  Vec3 origin_;
  Vec3 axis_u_;
  Vec3 axis_v_;
  Vec2 uv_min_;
  Vec2 uv_max_;
  BoundaryCondition bc_;
  double jacobian_;
  Vec3 normal_;
};

class SphereFace final : public BoundaryFace {
 public:
  SphereFace(
      int face_id,
      std::string face_name,
      Vec3 center,
      double radius,
      Vec2 uv_min,
      Vec2 uv_max,
      BoundaryCondition bc);
  SphereFace(
      int face_id,
      Vec3 center,
      double radius,
      Vec2 uv_min,
      Vec2 uv_max,
      BoundaryCondition bc);

  int face_id() const override;
  std::string face_name() const override;
  double area() const override;
  Vec2 uv_min() const override;
  Vec2 uv_max() const override;
  SurfacePointEval eval(Vec2 uv) const override;
  Vec2 sample_uv(double u01, double v01) const override;
  double sample_pdf(Vec2 uv) const override;
  Vec3 centroid() const override;
  FaceDescriptor descriptor() const override;
  const BoundaryCondition& boundary_condition() const override;
  void set_boundary_condition(const BoundaryCondition& bc) override;

 private:
  int face_id_;
  std::string face_name_;
  Vec3 center_;
  double radius_;
  Vec2 uv_min_;
  Vec2 uv_max_;
  BoundaryCondition bc_;
  double area_;
};

BoundaryRepresentation make_box_boundary(Vec3 min_corner, Vec3 max_corner, BoundaryCondition bc);

}  // namespace bte
