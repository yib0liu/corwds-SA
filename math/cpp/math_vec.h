#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace trajopt {

struct Vec2 {
  double x = 0, y = 0;
  Vec2() = default;
  Vec2(double x_, double y_) : x(x_), y(y_) {}
  Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
  Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
  Vec2 operator*(double s) const { return {x * s, y * s}; }
  double dot(const Vec2& o) const { return x * o.x + y * o.y; }
  double norm() const { return std::sqrt(dot(*this)); }
  double sqnorm() const { return dot(*this); }
};

inline Vec2 dnorm_sq(const Vec2& v) { return {2.0 * v.x, 2.0 * v.y}; }

inline void axpy(std::vector<double>& y, const std::vector<double>& x, double a) {
  const size_t n = std::min(y.size(), x.size());
  for (size_t i = 0; i < n; ++i) y[i] += a * x[i];
}

inline double sigmoid(double z) {
  if (z >= 0) {
    const double ez = std::exp(-z);
    return 1.0 / (1.0 + ez);
  }
  const double ez = std::exp(z);
  return ez / (1.0 + ez);
}

}  // namespace trajopt
