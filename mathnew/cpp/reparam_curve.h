#pragma once

#include <array>
#include <vector>
#include <utility>

namespace mathnew {

using SpatialControls = std::vector<double>;
using TimeControls = std::vector<double>;
using Parameters = std::array<double, 2>;
using CurveValues = std::array<double, 4>;
using CurveJacobian = std::vector<double>;
using CurveHessian = std::vector<double>;

// Depends on time and knots only; reusable across agents at the same node.
struct TimeBasis {
    std::vector<std::vector<double>> values;
    int reference_control;
};
TimeBasis time_basis(double t, double t1, int n_d, int k_d);
Parameters spatial_parameter(const TimeBasis& basis, const TimeControls& cd);

// Parameters: (s, ds/dt), where s = g(t; cd).
Parameters spatial_parameter(double t, const TimeControls& cd, double t1, int n_d = 7, int k_d = 4);
// Shared temporal evaluation for curve derivatives and fused velocity energies.
std::pair<Parameters, std::vector<std::vector<double>>> time_spline(
    double t, const TimeControls& cd, double t1, int n_d, int k_d);

// Row-major output axes: (p, pt), (x, y), then zero/one/two control axes.
// Control order: (P0x, P0y, ..., P_last_x, P_last_y, d0, ..., d_last).
// cg.size()=2*n_g, cd.size()=n_d; D=2*n_g+n_d. J/H contain 4*D / 4*D*D values.
CurveValues evaluate(double t, const SpatialControls& cg, const TimeControls& cd,
                     double t1, const Parameters* s_values = nullptr, int n_g = 7, int n_d = 7, int k_g = 5, int k_d = 4);
// At knots, higher control derivatives use the selected polynomial; classical
// derivatives require matching one-sided values (right internally, left at s=1).
CurveJacobian jacobian(double t, const SpatialControls& cg, const TimeControls& cd, double t1, int n_g = 7, int n_d = 7, int k_g = 5, int k_d = 4);
CurveHessian hessian(double t, const SpatialControls& cg, const TimeControls& cd, double t1, int n_g = 7, int n_d = 7, int k_g = 5, int k_d = 4);

}  // namespace mathnew
