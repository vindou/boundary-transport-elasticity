#include "boundary_transport_elasticity/geometry/occ_brep_loader.h"

#include <memory>
#include <string>
#include <stdexcept>

#include "boundary_transport_elasticity/geometry/analytic_surfaces.h"

#ifdef BTE_WITH_OPENCASCADE
#include <BRepAdaptor_Surface.hxx>
#include <BRepGProp.hxx>
#include <BRepTools.hxx>
#include <GProp_GProps.hxx>
#include <IFSelect_ReturnStatus.hxx>
#include <STEPControl_Reader.hxx>
#include <TopAbs.hxx>
#include <TopExp_Explorer.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Face.hxx>
#endif

namespace bte {

#ifdef BTE_WITH_OPENCASCADE
namespace {

class OccFace final : public BoundaryFace {
 public:
  OccFace(int face_id, std::string face_name, const TopoDS_Face& face, BoundaryCondition bc)
      : face_id_(face_id), face_name_(std::move(face_name)), face_(face), adaptor_(face_), bc_(bc) {
    BRepTools::UVBounds(face_, u_min_, u_max_, v_min_, v_max_);
    if (!(u_max_ > u_min_ && v_max_ > v_min_)) {
      throw std::runtime_error("Encountered degenerate face parameter bounds");
    }

    GProp_GProps props;
    BRepGProp::SurfaceProperties(face_, props);
    area_ = props.Mass();
    if (area_ <= 0.0) {
      throw std::runtime_error("Encountered non-positive OCCT face area");
    }
  }

  int face_id() const override { return face_id_; }
  std::string face_name() const override { return face_name_; }
  double area() const override { return area_; }
  Vec2 uv_min() const override { return Vec2(u_min_, v_min_); }
  Vec2 uv_max() const override { return Vec2(u_max_, v_max_); }

  SurfacePointEval eval(Vec2 uv) const override {
    gp_Pnt p;
    gp_Vec du;
    gp_Vec dv;
    adaptor_.D1(uv.x, uv.y, p, du, dv);
    const Vec3 dS_du(du.X(), du.Y(), du.Z());
    const Vec3 dS_dv(dv.X(), dv.Y(), dv.Z());
    const Vec3 normal = normalized(cross(dS_du, dS_dv));
    const double jacobian = norm(cross(dS_du, dS_dv));
    return SurfacePointEval{
        Vec3(p.X(), p.Y(), p.Z()),
        dS_du,
        dS_dv,
        normal,
        jacobian};
  }

  Vec2 sample_uv(double u01, double v01) const override {
    return Vec2(u_min_ + (u_max_ - u_min_) * u01, v_min_ + (v_max_ - v_min_) * v01);
  }

  // Uniform in the (u, v) parameter rectangle. For a general OCC surface the
  // Jacobian varies, so this is a valid (if not variance-optimal) estimator: the
  // weight jacobian(uv)/(p_face*sample_pdf) carries the exact measure factor.
  double sample_pdf(Vec2 /*uv*/) const override {
    return 1.0 / ((u_max_ - u_min_) * (v_max_ - v_min_));
  }

  Vec3 centroid() const override {
    GProp_GProps props;
    BRepGProp::SurfaceProperties(face_, props);
    const gp_Pnt c = props.CentreOfMass();
    return Vec3(c.X(), c.Y(), c.Z());
  }

  FaceDescriptor descriptor() const override {
    FaceDescriptor out;
    out.face_id = face_id_;
    out.face_name = face_name_;
    out.face_type = static_cast<int>(adaptor_.GetType());
    out.uv_min = uv_min();
    out.uv_max = uv_max();
    out.bc = bc_;
    out.area = area_;
    return out;
  }

  const BoundaryCondition& boundary_condition() const override { return bc_; }
  void set_boundary_condition(const BoundaryCondition& bc) override { bc_ = bc; }

 private:
  int face_id_;
  std::string face_name_;
  TopoDS_Face face_;
  BRepAdaptor_Surface adaptor_;
  BoundaryCondition bc_;
  double u_min_ = 0.0;
  double u_max_ = 0.0;
  double v_min_ = 0.0;
  double v_max_ = 0.0;
  double area_ = 0.0;
};

}  // namespace
#endif

BoundaryRepresentation load_step_boundary_representation(
    const std::string& step_path,
    const BoundaryCondition& default_bc) {
#ifdef BTE_WITH_OPENCASCADE
  STEPControl_Reader reader;
  const IFSelect_ReturnStatus status = reader.ReadFile(step_path.c_str());
  if (status != IFSelect_RetDone) {
    throw std::runtime_error("Failed to read STEP file: " + step_path);
  }
  reader.TransferRoots();
  const TopoDS_Shape shape = reader.OneShape();

  BoundaryRepresentation out;
  int face_index = 0;
  for (TopExp_Explorer exp(shape, TopAbs_FACE); exp.More(); exp.Next()) {
    out.faces.push_back(std::make_shared<OccFace>(
        face_index,
        "face_" + std::to_string(face_index),
        TopoDS::Face(exp.Current()),
        default_bc));
    ++face_index;
  }
  if (out.faces.empty()) {
    throw std::runtime_error("STEP file contains no faces: " + step_path);
  }
  return out;
#else
  (void)step_path;
  (void)default_bc;
  throw std::runtime_error("OpenCASCADE support is not enabled in this build");
#endif
}

}  // namespace bte
