#pragma once

#include <cmath>

#include "boundary_transport_elasticity/core/common.h"
#include "boundary_transport_elasticity/core/vec_math.h"

namespace bte {

struct Mat3 {
  double v[3][3];

  BTE_HD Mat3() : v{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}} {}

  BTE_HD static Mat3 identity() {
    Mat3 m;
    m.v[0][0] = 1.0;
    m.v[1][1] = 1.0;
    m.v[2][2] = 1.0;
    return m;
  }

  BTE_HD double* operator[](int i) { return v[i]; }
  BTE_HD const double* operator[](int i) const { return v[i]; }
};

struct Tensor3 {
  double v[3][3][3];

  BTE_HD Tensor3()
      : v{{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}},
          {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}},
          {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}} {}

  BTE_HD double& operator()(int i, int j, int k) { return v[i][j][k]; }
  BTE_HD const double& operator()(int i, int j, int k) const { return v[i][j][k]; }
};

BTE_HD BTE_INLINE Mat3 operator+(const Mat3& a, const Mat3& b) {
  Mat3 out;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out[i][j] = a[i][j] + b[i][j];
    }
  }
  return out;
}

BTE_HD BTE_INLINE Mat3 operator-(const Mat3& a, const Mat3& b) {
  Mat3 out;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out[i][j] = a[i][j] - b[i][j];
    }
  }
  return out;
}

BTE_HD BTE_INLINE Mat3 operator*(const Mat3& a, double s) {
  Mat3 out;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out[i][j] = a[i][j] * s;
    }
  }
  return out;
}

BTE_HD BTE_INLINE Mat3 operator*(double s, const Mat3& a) {
  return a * s;
}

BTE_HD BTE_INLINE Mat3 operator/(const Mat3& a, double s) {
  return a * (1.0 / s);
}

BTE_HD BTE_INLINE Mat3& operator+=(Mat3& a, const Mat3& b) {
  a = a + b;
  return a;
}

BTE_HD BTE_INLINE Mat3& operator*=(Mat3& a, double s) {
  a = a * s;
  return a;
}

BTE_HD BTE_INLINE Mat3 operator*(const Mat3& a, const Mat3& b) {
  Mat3 out;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double sum = 0.0;
      for (int k = 0; k < 3; ++k) {
        sum += a[i][k] * b[k][j];
      }
      out[i][j] = sum;
    }
  }
  return out;
}

BTE_HD BTE_INLINE Vec3 operator*(const Mat3& m, const Vec3& x) {
  return Vec3(
      m[0][0] * x.x + m[0][1] * x.y + m[0][2] * x.z,
      m[1][0] * x.x + m[1][1] * x.y + m[1][2] * x.z,
      m[2][0] * x.x + m[2][1] * x.y + m[2][2] * x.z);
}

BTE_HD BTE_INLINE Mat3 transpose(const Mat3& a) {
  Mat3 out;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out[i][j] = a[j][i];
    }
  }
  return out;
}

BTE_HD BTE_INLINE Mat3 outer(const Vec3& a, const Vec3& b) {
  Mat3 out;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out[i][j] = a[i] * b[j];
    }
  }
  return out;
}

BTE_HD BTE_INLINE double determinant(const Mat3& a) {
  return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
         a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
         a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
}

// Inverse via the adjugate. Returns `fallback` when the matrix is numerically
// singular, so callers can degrade gracefully instead of producing NaNs.
BTE_HD BTE_INLINE Mat3 inverse_or(const Mat3& a, const Mat3& fallback, double eps = 1.0e-14) {
  const double det = determinant(a);
  if (!(det > eps || det < -eps)) return fallback;
  const double inv_det = 1.0 / det;
  Mat3 out;
  out[0][0] = (a[1][1] * a[2][2] - a[1][2] * a[2][1]) * inv_det;
  out[0][1] = (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * inv_det;
  out[0][2] = (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * inv_det;
  out[1][0] = (a[1][2] * a[2][0] - a[1][0] * a[2][2]) * inv_det;
  out[1][1] = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * inv_det;
  out[1][2] = (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * inv_det;
  out[2][0] = (a[1][0] * a[2][1] - a[1][1] * a[2][0]) * inv_det;
  out[2][1] = (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * inv_det;
  out[2][2] = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * inv_det;
  return out;
}

BTE_HD BTE_INLINE double trace(const Mat3& a) {
  return a[0][0] + a[1][1] + a[2][2];
}

BTE_HD BTE_INLINE double frobenius_norm(const Mat3& a) {
  double sum = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      sum += a[i][j] * a[i][j];
    }
  }
  return sqrt(sum);
}

BTE_HD BTE_INLINE double frobenius_norm(const Tensor3& a) {
  double sum = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 3; ++k) {
        sum += a(i, j, k) * a(i, j, k);
      }
    }
  }
  return sqrt(sum);
}

}  // namespace bte
