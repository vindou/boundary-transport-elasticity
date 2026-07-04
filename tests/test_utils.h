#pragma once

#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>

#include "boundary_transport_elasticity/core/tensors.h"

namespace bte::test {

inline void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

inline bool approx(double a, double b, double tol) {
  return std::abs(a - b) <= tol;
}

inline void require_close(double a, double b, double tol, const std::string& message) {
  if (!approx(a, b, tol)) {
    std::ostringstream oss;
    oss << message << " expected=" << b << " actual=" << a << " tol=" << tol;
    throw std::runtime_error(oss.str());
  }
}

inline void require_close(const Mat3& a, const Mat3& b, double tol, const std::string& message) {
  const double err = frobenius_norm(a - b);
  if (err > tol) {
    std::ostringstream oss;
    oss << message << " frobenius_error=" << err << " tol=" << tol;
    throw std::runtime_error(oss.str());
  }
}

inline void require_close(
    const Tensor3& a,
    const Tensor3& b,
    double tol,
    const std::string& message) {
  const double err = frobenius_norm(a) + frobenius_norm(b);
  const double diff = [&]() {
    Tensor3 delta;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < 3; ++k) {
          delta(i, j, k) = a(i, j, k) - b(i, j, k);
        }
      }
    }
    return frobenius_norm(delta);
  }();
  if (diff > tol) {
    std::ostringstream oss;
    oss << message << " frobenius_error=" << diff << " tol=" << tol
        << " scale_hint=" << err;
    throw std::runtime_error(oss.str());
  }
}

}  // namespace bte::test
