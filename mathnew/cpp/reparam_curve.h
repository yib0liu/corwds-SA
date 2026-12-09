#pragma once

#include <array>

namespace mathnew {

using SpatialControls = std::array<double, 14>;
using TimeControls = std::array<double, 7>;
using Parameters = std::array<double, 2>;
using CurveValues = std::array<double, 4>;
using CurveJacobian = std::array<double, 84>;
using CurveHessian = std::array<double, 1764>;

// Parameters: (s, ds/dt), where s = g(t; cd).
Parameters spatial_parameter(double t, const TimeControls& cd, double t1);

// Row-major output axes: (p, pt), (x, y), then zero/one/two control axes.
// Control order: (P0x, P0y, ..., P6x, P6y, d0, ..., d6).
CurveValues evaluate(double t, const SpatialControls& cg, const TimeControls& cd,
                     double t1, const Parameters* s_values = nullptr);
// At knots, higher control derivatives use the selected polynomial; classical
// derivatives require matching one-sided values (right internally, left at s=1).
CurveJacobian jacobian(double t, const SpatialControls& cg, const TimeControls& cd, double t1);
CurveHessian hessian(double t, const SpatialControls& cg, const TimeControls& cd, double t1);

}  // namespace mathnew
