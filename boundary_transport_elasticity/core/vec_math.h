#pragma once

#include <cmath>

#include "boundary_transport_elasticity/core/common.h"

namespace bte {

struct Vec2 {
  double x;
  double y;

  BTE_HD Vec2() : x(0.0), y(0.0) {}
  BTE_HD Vec2(double x_, double y_) : x(x_), y(y_) {}

  BTE_HD double& operator[](int i) { return (&x)[i]; }
  BTE_HD const double& operator[](int i) const { return (&x)[i]; }
};

struct Vec3 {
  double x;
  double y;
  double z;

  BTE_HD Vec3() : x(0.0), y(0.0), z(0.0) {}
  BTE_HD Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}

  BTE_HD double& operator[](int i) { return (&x)[i]; }
  BTE_HD const double& operator[](int i) const { return (&x)[i]; }
};

BTE_HD BTE_INLINE Vec3 operator+(const Vec3& a, const Vec3& b) {
  return Vec3(a.x + b.x, a.y + b.y, a.z + b.z);
}

BTE_HD BTE_INLINE Vec3 operator-(const Vec3& a, const Vec3& b) {
  return Vec3(a.x - b.x, a.y - b.y, a.z - b.z);
}

BTE_HD BTE_INLINE Vec3 operator-(const Vec3& a) {
  return Vec3(-a.x, -a.y, -a.z);
}

BTE_HD BTE_INLINE Vec3 operator*(const Vec3& a, double s) {
  return Vec3(a.x * s, a.y * s, a.z * s);
}

BTE_HD BTE_INLINE Vec3 operator*(double s, const Vec3& a) {
  return a * s;
}

BTE_HD BTE_INLINE Vec3 operator/(const Vec3& a, double s) {
  return Vec3(a.x / s, a.y / s, a.z / s);
}

BTE_HD BTE_INLINE Vec2 operator+(const Vec2& a, const Vec2& b) {
  return Vec2(a.x + b.x, a.y + b.y);
}

BTE_HD BTE_INLINE Vec2 operator-(const Vec2& a, const Vec2& b) {
  return Vec2(a.x - b.x, a.y - b.y);
}

BTE_HD BTE_INLINE Vec2 operator*(const Vec2& a, double s) {
  return Vec2(a.x * s, a.y * s);
}

BTE_HD BTE_INLINE Vec2 operator*(double s, const Vec2& a) {
  return a * s;
}

BTE_HD BTE_INLINE Vec2 operator/(const Vec2& a, double s) {
  return Vec2(a.x / s, a.y / s);
}

BTE_HD BTE_INLINE double dot(const Vec2& a, const Vec2& b) {
  return a.x * b.x + a.y * b.y;
}

BTE_HD BTE_INLINE double norm_sq(const Vec2& v) {
  return dot(v, v);
}

BTE_HD BTE_INLINE double norm(const Vec2& v) {
  return sqrt(norm_sq(v));
}

BTE_HD BTE_INLINE Vec3& operator+=(Vec3& a, const Vec3& b) {
  a = a + b;
  return a;
}

BTE_HD BTE_INLINE Vec3& operator-=(Vec3& a, const Vec3& b) {
  a = a - b;
  return a;
}

BTE_HD BTE_INLINE Vec3& operator*=(Vec3& a, double s) {
  a = a * s;
  return a;
}

BTE_HD BTE_INLINE double dot(const Vec3& a, const Vec3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

BTE_HD BTE_INLINE Vec3 cross(const Vec3& a, const Vec3& b) {
  return Vec3(
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x);
}

BTE_HD BTE_INLINE double norm_sq(const Vec3& v) {
  return dot(v, v);
}

BTE_HD BTE_INLINE double norm(const Vec3& v) {
  return sqrt(norm_sq(v));
}

BTE_HD BTE_INLINE Vec3 normalized(const Vec3& v) {
  const double n = norm(v);
  return n > 0.0 ? v / n : Vec3();
}

}  // namespace bte
