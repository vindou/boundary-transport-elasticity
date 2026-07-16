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
  // Uniform pressure load (Neumann). The effective traction at a boundary point is
  // t_bar = prescribed_t - pressure * n(outward-solid), so a positive pressure
  // pushes the solid outward. Baked into BoundarySample::prescribed_t at sampling
  // time, where the per-point normal is known.
  double pressure = 0.0;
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

  // Draw a parametric sample from this face's sampling distribution. The two
  // arguments are independent uniforms in [0,1). Implementations may warp them
  // (e.g. area-uniform theta on a sphere).
  virtual Vec2 sample_uv(double u01, double v01) const = 0;

  // Density of the sampling distribution used by sample_uv(), evaluated at uv,
  // with respect to the (u, v) PARAMETER measure du dv. This is the true pdf that
  // matches sample_uv: the estimator weight is jacobian(uv) / (p_face * sample_pdf(uv)).
  // Keeping the sampler and the density on one interface prevents the v1 bug of
  // sampling area-uniform theta while dividing by a uniform-theta density.
  virtual double sample_pdf(Vec2 uv) const = 0;

  virtual Vec3 centroid() const = 0;
  virtual FaceDescriptor descriptor() const = 0;
  virtual const BoundaryCondition& boundary_condition() const = 0;
  virtual void set_boundary_condition(const BoundaryCondition& bc) = 0;
};

struct BoundaryRepresentation {
  std::vector<std::shared_ptr<BoundaryFace>> faces;
};

}  // namespace bte
