#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "boundary_transport_elasticity/core/vec_math.h"

namespace bte {

enum BoundaryConditionType {
  kBoundaryConditionDirichlet = 0,
  kBoundaryConditionNeumann = 1,
};

struct BoundarySample {
  Vec3 y;
  Vec3 normal;
  double weight;
  double pdf;
  int face_id;
  Vec2 uv;
  int bc_type;
  Vec3 prescribed_u;
  Vec3 prescribed_t;
};

struct BoundaryCondition {
  int bc_type = kBoundaryConditionNeumann;
  Vec3 prescribed_u = Vec3();
  Vec3 prescribed_t = Vec3();
};

struct SurfacePointEval {
  Vec3 y;
  Vec3 dS_du;
  Vec3 dS_dv;
  Vec3 normal;
  double jacobian;
};

struct FaceDescriptor {
  int face_id = -1;
  std::string face_name;
  int face_type = -1;
  Vec2 uv_min;
  Vec2 uv_max;
  BoundaryCondition bc;
  Vec3 reference_point;
  Vec3 axis_u;
  Vec3 axis_v;
  Vec3 axis_w;
  Vec3 params;
  double area = 0.0;
};

class BoundaryFace {
 public:
  virtual ~BoundaryFace() = default;

  virtual int face_id() const = 0;
  virtual std::string face_name() const = 0;
  virtual double area() const = 0;
  virtual Vec2 uv_min() const = 0;
  virtual Vec2 uv_max() const = 0;
  virtual SurfacePointEval eval(Vec2 uv) const = 0;
  virtual Vec2 sample_uv(double u01, double v01) const = 0;
  virtual Vec3 centroid() const = 0;
  virtual FaceDescriptor descriptor() const = 0;
  virtual const BoundaryCondition& boundary_condition() const = 0;
  virtual void set_boundary_condition(const BoundaryCondition& bc) = 0;
};

struct BoundaryRepresentation {
  std::vector<std::shared_ptr<BoundaryFace>> faces;
};

}  // namespace bte
