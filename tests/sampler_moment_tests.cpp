// Phase 2a gate (Phase 1 items 3 and 4): the sampler must reproduce analytic
// surface integrals for non-constant integrands and must cover every face's
// parameter domain. F == 1 alone is NOT sufficient -- that is exactly the test v1
// passed while the estimator was 23% biased on the sphere and only sampled 1/6 of
// every box face. These tests fail on v1 and pass after the 2a fix.

#include <cmath>
#include <vector>

#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/geometry/analytic_surfaces.h"
#include "boundary_transport_elasticity/kernels/kelvin.h"
#include "boundary_transport_elasticity/geometry/boundary_sampler.h"
#include "tests/test_utils.h"

namespace bte::test {

namespace {

template <class F>
double mc_surface_integral(const BoundarySampler& s, int n, uint64_t base, F f) {
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    const BoundarySample b = s.sample_boundary(base + static_cast<uint64_t>(i));
    sum += f(b) * b.weight;
  }
  return sum / static_cast<double>(n);
}

BoundarySampler unit_sphere_sampler() {
  BoundaryRepresentation rep;
  rep.faces.push_back(std::make_shared<SphereFace>(
      0, Vec3(), 1.0, Vec2(0.0, 0.0), Vec2(2.0 * M_PI, M_PI), BoundaryCondition{}));
  return BoundarySampler(std::move(rep));
}

}  // namespace

void sampler_reproduces_sphere_area_moments() {
  const BoundarySampler s = unit_sphere_sampler();
  // F == 1: with the correct area-uniform pdf the weight is a constant equal to
  // the patch area, so this is exact (zero variance), not merely convergent.
  const double area = mc_surface_integral(s, 4096, 11u, [](const BoundarySample&) { return 1.0; });
  require_close(area, 4.0 * M_PI, 1.0e-9, "Sphere surface area must be 4*pi (exact)");

  // F = x^2: analytic integral over the unit sphere is 4*pi/3. This is the moment
  // that exposed the v1 bias (converged to a wrong constant).
  const double m_xx = mc_surface_integral(s, 400000, 71u,
      [](const BoundarySample& b) { return b.y.x * b.y.x; });
  require_close(m_xx, 4.0 * M_PI / 3.0, 0.02 * (4.0 * M_PI / 3.0),
                "Sphere integral of x^2 must converge to 4*pi/3");
}

void sampler_reproduces_box_area_moments() {
  const BoundarySampler s(make_box_boundary(Vec3(-1, -1, -1), Vec3(1, 1, 1), BoundaryCondition{}));
  const double area = mc_surface_integral(s, 4096, 5u, [](const BoundarySample&) { return 1.0; });
  require_close(area, 24.0, 1.0e-9, "Box surface area must be 24 (exact)");

  // int x^2 over the surface of [-1,1]^3 = 8 (two x=+-1 faces) + 16/3 (four side
  // faces, mean x^2 = 1/3) = 40/3. Requires full coverage of every side face.
  const double m_xx = mc_surface_integral(s, 400000, 23u,
      [](const BoundarySample& b) { return b.y.x * b.y.x; });
  require_close(m_xx, 40.0 / 3.0, 0.02 * (40.0 / 3.0),
                "Box integral of x^2 must converge to 40/3");
}

void sampler_covers_every_box_face() {
  const BoundarySampler s(make_box_boundary(Vec3(-1, -1, -1), Vec3(1, 1, 1), BoundaryCondition{}));
  const int bins = 8;
  std::vector<std::vector<int>> counts(6, std::vector<int>(bins * bins, 0));
  const int n = 300000;
  for (int i = 0; i < n; ++i) {
    const BoundarySample b = s.sample_boundary(0x99u + static_cast<uint64_t>(i));
    const int iu = std::min(bins - 1, std::max(0, static_cast<int>(b.uv.x * bins)));
    const int iv = std::min(bins - 1, std::max(0, static_cast<int>(b.uv.y * bins)));
    counts[b.face_id][iu * bins + iv] += 1;
  }
  // Under uniform coverage each of 6*64 bins expects ~n/384 ~ 780 samples. v1 left
  // 5/6 of every face empty; require every bin well populated.
  for (int f = 0; f < 6; ++f) {
    for (int bidx = 0; bidx < bins * bins; ++bidx) {
      require(counts[f][bidx] > 100,
              "Every parametric bin of every box face must be sampled (face " +
                  std::to_string(f) + ")");
    }
  }
}

void sampler_pdf_matches_sampling_jacobian() {
  // The reported sample_pdf must equal 1/|det d(param)/d(u01,v01)| of the sampling
  // map, i.e. the true pushforward density. Checked by finite differences on the
  // sphere (warped) and plane (uniform).
  BoundaryRepresentation sph;
  sph.faces.push_back(std::make_shared<SphereFace>(
      0, Vec3(), 1.0, Vec2(0.3, 0.4), Vec2(2.5, 2.2), BoundaryCondition{}));
  BoundaryRepresentation pln;
  pln.faces.push_back(std::make_shared<PlaneFace>(
      0, Vec3(), Vec3(2, 0, 0), Vec3(0, 3, 0), Vec2(0, 0), Vec2(1, 1), BoundaryCondition{}));

  const double h = 1.0e-6;
  for (const BoundaryRepresentation* rep : {&sph, &pln}) {
    const BoundaryFace& face = *rep->faces.front();
    for (double u : {0.2, 0.5, 0.8}) {
      for (double v : {0.3, 0.6, 0.9}) {
        const Vec2 p0 = face.sample_uv(u, v);
        const Vec2 pu = face.sample_uv(u + h, v);
        const Vec2 pv = face.sample_uv(u, v + h);
        const double dpu_du = (pu.x - p0.x) / h;
        const double dpv_du = (pu.y - p0.y) / h;
        const double dpu_dv = (pv.x - p0.x) / h;
        const double dpv_dv = (pv.y - p0.y) / h;
        const double det = std::fabs(dpu_du * dpv_dv - dpu_dv * dpv_du);
        const double pdf_fd = 1.0 / det;
        require_close(face.sample_pdf(p0), pdf_fd, 1.0e-4 * pdf_fd,
                      "sample_pdf must equal the pushforward density of sample_uv");
      }
    }
  }
}


// Every geometry constructor must produce OUTWARD normals. The Kelvin identity is the
// tool: int_Gamma T(x,y,n_y) dS_y = -I for interior x. If the normals point INWARD the
// sign flips to +I, and every double-layer term in every solve is negated.
//
// v1's make_box_boundary had cross(axis_u, axis_v) inward on ALL SIX faces. Nothing
// caught it: the area/weight tests are blind to the normal's sign, and the invariant
// test builds its box by hand instead of via the constructor. This test goes through
// the CONSTRUCTOR and the SAMPLER, which is the only way to catch it.
void geometry_constructors_produce_outward_normals() {
  const Material mat{1.0, 0.3};
  BoundaryCondition bc;

  auto int_T = [&](const BoundarySampler& s, Vec3 x_interior) {
    Mat3 acc;
    // Stratified samples carry their quadrature weight directly.
    for (const BoundarySample& b : s.generate_stratified_sample_buffer(1u, 20000)) {
      acc += b.weight * kelvin_T(x_interior, b.y, b.normal, mat);
    }
    return acc;
  };

  const Mat3 minus_I = -1.0 * Mat3::identity();

  const BoundarySampler box(make_box_boundary(Vec3(-1, -1, -1), Vec3(1, 1, 1), bc));
  require_close(int_T(box, Vec3(0.1, -0.2, 0.15)), minus_I, 2.0e-3,
                "make_box_boundary must produce OUTWARD normals (int T dS = -I, not +I)");

  const BoundarySampler shell(make_spherical_shell_boundary(Vec3(), 0.5, 1.0, bc, bc));
  require_close(int_T(shell, Vec3(0.75, 0.0, 0.0)), minus_I, 3.0e-3,
                "make_spherical_shell_boundary must produce OUTWARD-of-solid normals "
                "(the inner wall's normal points toward the centre)");

  BoundaryRepresentation ball;
  ball.faces.push_back(std::make_shared<SphereFace>(
      0, Vec3(), 1.0, Vec2(0.0, 0.0), Vec2(2.0 * M_PI, M_PI), bc));
  const BoundarySampler sphere(std::move(ball));
  require_close(int_T(sphere, Vec3(0.1, -0.2, 0.15)), minus_I, 2.0e-3,
                "A solid sphere's normals must point outward");
}

}  // namespace bte::test
