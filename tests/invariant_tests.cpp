// Phase 1 invariant/regression tests.
//
// These lock in the parts of the kernel layer that are already correct on main,
// so that the Phase 2 reformulation cannot silently regress them:
//   1. The Kelvin traction identity  int_Gamma T(x,y,n_y) dS_y = -I  (x interior),
//      = 0  (x exterior), across Poisson ratios and geometries.
//   2. The direct representation formula  u(x) = int[ U t - T u ] dS  reproduces
//      an affine (constant-strain) displacement field at an interior point, which
//      jointly validates U, T and the sign convention.
//
// Integration uses Gauss-Legendre in cos(theta) x midpoint in phi on the sphere
// (spectrally accurate for the smooth interior integrand) and tensor Gauss-
// Legendre on box faces.

#include <cmath>
#include <functional>
#include <vector>

#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/core/tensors.h"
#include "boundary_transport_elasticity/core/vec_math.h"
#include "boundary_transport_elasticity/kernels/kelvin.h"
#include "boundary_transport_elasticity/query/stress_recovery.h"
#include "tests/test_utils.h"

namespace bte::test {

namespace {

void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
  x.resize(n);
  w.resize(n);
  for (int i = 0; i < n; ++i) {
    double xi = std::cos(M_PI * (i + 0.75) / (n + 0.5));
    for (int it = 0; it < 100; ++it) {
      double p0 = 1.0, p1 = xi;
      for (int k = 2; k <= n; ++k) {
        const double p2 = ((2 * k - 1) * xi * p1 - (k - 1) * p0) / k;
        p0 = p1;
        p1 = p2;
      }
      const double dp = n * (xi * p1 - p0) / (xi * xi - 1.0);
      const double dx = -p1 / dp;
      xi += dx;
      if (std::fabs(dx) < 1e-15) break;
    }
    double p0 = 1.0, p1 = xi;
    for (int k = 2; k <= n; ++k) {
      const double p2 = ((2 * k - 1) * xi * p1 - (k - 1) * p0) / k;
      p0 = p1;
      p1 = p2;
    }
    const double dp = n * (xi * p1 - p0) / (xi * xi - 1.0);
    x[i] = xi;
    w[i] = 2.0 / ((1.0 - xi * xi) * dp * dp);
  }
}

// Integrand signature: (y, outward_normal) -> Mat3.
using MatIntegrand = std::function<Mat3(const Vec3&, const Vec3&)>;
using VecIntegrand = std::function<Vec3(const Vec3&, const Vec3&)>;

Mat3 sphere_integral(const Vec3& center, double radius, int n_u, int n_phi,
                     const MatIntegrand& f) {
  std::vector<double> xu, wu;
  gauss_legendre(n_u, xu, wu);
  Mat3 acc;
  for (int iu = 0; iu < n_u; ++iu) {
    const double cu = xu[iu];
    const double su = std::sqrt(std::max(0.0, 1.0 - cu * cu));
    for (int ip = 0; ip < n_phi; ++ip) {
      const double phi = (ip + 0.5) * 2.0 * M_PI / n_phi;
      const Vec3 nrm(std::cos(phi) * su, std::sin(phi) * su, cu);
      const Vec3 y = center + radius * nrm;
      const double dS = radius * radius * wu[iu] * (2.0 * M_PI / n_phi);
      acc += f(y, nrm) * dS;
    }
  }
  return acc;
}

Vec3 sphere_integral_vec(const Vec3& center, double radius, int n_u, int n_phi,
                         const VecIntegrand& f) {
  std::vector<double> xu, wu;
  gauss_legendre(n_u, xu, wu);
  Vec3 acc;
  for (int iu = 0; iu < n_u; ++iu) {
    const double cu = xu[iu];
    const double su = std::sqrt(std::max(0.0, 1.0 - cu * cu));
    for (int ip = 0; ip < n_phi; ++ip) {
      const double phi = (ip + 0.5) * 2.0 * M_PI / n_phi;
      const Vec3 nrm(std::cos(phi) * su, std::sin(phi) * su, cu);
      const Vec3 y = center + radius * nrm;
      const double dS = radius * radius * wu[iu] * (2.0 * M_PI / n_phi);
      acc += f(y, nrm) * dS;
    }
  }
  return acc;
}

// Integrate over the surface of the axis-aligned box [-h,h]^3 with tensor GL.
Mat3 box_integral(double h, int n, const MatIntegrand& f) {
  std::vector<double> xg, wg;
  gauss_legendre(n, xg, wg);
  Mat3 acc;
  // six faces: (fixed axis, sign)
  const int faces[6][2] = {{0, +1}, {0, -1}, {1, +1}, {1, -1}, {2, +1}, {2, -1}};
  for (const auto& face : faces) {
    const int ax = face[0];
    const double sgn = static_cast<double>(face[1]);
    const int a1 = (ax + 1) % 3;
    const int a2 = (ax + 2) % 3;
    Vec3 nrm;
    nrm[ax] = sgn;
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        Vec3 y;
        y[ax] = sgn * h;
        y[a1] = h * xg[i];
        y[a2] = h * xg[j];
        const double dS = (h * wg[i]) * (h * wg[j]);
        acc += f(y, nrm) * dS;
      }
    }
  }
  return acc;
}

}  // namespace

void traction_identity_sphere_interior_and_exterior() {
  for (double nu : {0.0, 0.15, 0.3, 0.45}) {
    const Material mat{1.0, nu};
    const Vec3 x_in(0.1, -0.2, 0.15);   // strictly inside the unit sphere
    const Mat3 int_in = sphere_integral(
        Vec3(), 1.0, 64, 128,
        [&](const Vec3& y, const Vec3& n) { return kelvin_T(x_in, y, n, mat); });
    require_close(int_in, -1.0 * Mat3::identity(), 1.0e-10,
                  "int T dS must equal -I for interior x (nu=" + std::to_string(nu) + ")");

    const Vec3 x_out(2.0, 0.0, 0.0);    // outside the unit sphere
    const Mat3 int_out = sphere_integral(
        Vec3(), 1.0, 64, 128,
        [&](const Vec3& y, const Vec3& n) { return kelvin_T(x_out, y, n, mat); });
    require_close(int_out, Mat3(), 1.0e-10,
                  "int T dS must equal 0 for exterior x (nu=" + std::to_string(nu) + ")");
  }
}

void traction_identity_box_interior_and_exterior() {
  const Material mat{1.0, 0.3};
  const double h = 1.0;
  const Vec3 x_in(0.1, -0.15, 0.2);   // inside [-1,1]^3
  const Mat3 int_in = box_integral(
      h, 96, [&](const Vec3& y, const Vec3& n) { return kelvin_T(x_in, y, n, mat); });
  require_close(int_in, -1.0 * Mat3::identity(), 1.0e-9,
                "int T dS must equal -I for interior x (box)");

  const Vec3 x_out(3.0, 0.0, 0.0);
  const Mat3 int_out = box_integral(
      h, 96, [&](const Vec3& y, const Vec3& n) { return kelvin_T(x_out, y, n, mat); });
  require_close(int_out, Mat3(), 1.0e-9, "int T dS must equal 0 for exterior x (box)");
}

void representation_formula_recovers_affine_field() {
  const Material mat{1.0, 0.3};
  Mat3 A;
  A[0][0] = 0.02;  A[0][1] = -0.01; A[0][2] = 0.03;
  A[1][0] = -0.01; A[1][1] = 0.015; A[1][2] = 0.0;
  A[2][0] = 0.03;  A[2][1] = 0.0;   A[2][2] = -0.025;
  const Mat3 sigma = stress_from_grad_u(A, mat);  // constant stress for affine u
  const Vec3 x(0.1, -0.15, 0.2);

  const Vec3 u_rep = sphere_integral_vec(
      Vec3(), 1.0, 80, 160, [&](const Vec3& y, const Vec3& n) {
        const Vec3 u_y = A * y;
        const Vec3 t_y = sigma * n;
        return kelvin_U(x, y, mat) * t_y - kelvin_T(x, y, n, mat) * u_y;
      });
  const Vec3 expected = A * x;
  require_close(norm(u_rep - expected), 0.0, 1.0e-9,
                "Representation formula must recover the affine displacement Ax");
}

}  // namespace bte::test
