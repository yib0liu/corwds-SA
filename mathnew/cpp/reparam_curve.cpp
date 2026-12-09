#include "reparam_curve.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "bspline.h"

namespace mathnew {
namespace {

void validate_time(double t, double t1) {
  if (!std::isfinite(t1) || t1 <= 0)
    throw std::invalid_argument("Expected finite t1 > 0, got " + std::to_string(t1));
  if (!std::isfinite(t) || t < 0 || t > t1)
    throw std::invalid_argument("Expected finite t in [0," + std::to_string(t1) +
                                "], got " + std::to_string(t));
}

void validate_parameter(double s) {
  if (!std::isfinite(s) || s < 0 || s > 1)
    throw std::invalid_argument("Expected finite s in [0,1], got " + std::to_string(s));
}

std::pair<Parameters, BasisDerivatives> time_spline(double t, const TimeControls& cd, double t1) {
  validate_time(t, t1);
  const double tau = t / t1;
  auto T = basis_ders(tau, 1);
  for (int j = 0; j < 7; ++j) {
    T[1][j] /= t1;
  }
  const int span = tau < .25 ? 0 : tau < .5 ? 1 : tau < .75 ? 2 : 3;
  const double reference = cd[span];
  Parameters parameters{};
  // Partition of unity keeps constant progress and stopped spans exact.
  for (int j = 0; j < 7; ++j) {
    const double offset = cd[j] - reference;
    for (int r = 0; r < 2; ++r) parameters[r] += T[r][j] * offset;
  }
  parameters[0] += reference;
  validate_parameter(parameters[0]);
  return {parameters, T};
}

}  // namespace

Parameters spatial_parameter(double t, const TimeControls& cd, double t1) {
  return time_spline(t, cd, t1).first;
}

CurveValues evaluate(double t, const SpatialControls& cg, const TimeControls& cd,
                     double t1, const Parameters* s_values) {
  Parameters parameters;
  if (s_values) {
    validate_time(t, t1);
    parameters = *s_values;
    validate_parameter(parameters[0]);
    if (!std::isfinite(parameters[1]))
      throw std::invalid_argument("Expected finite s_t, got " +
                                  std::to_string(parameters[1]));
  } else {
    parameters = spatial_parameter(t, cd, t1);
  }
  const auto [s, st] = parameters;
  const auto N = basis_ders(s, 1);
  double gamma[2][2]{};
  for (int r = 0; r < 2; ++r)
    for (int i = 0; i < 7; ++i)
      for (int a = 0; a < 2; ++a) gamma[r][a] += N[r][i] * cg[2 * i + a];
  CurveValues result{};
  for (int a = 0; a < 2; ++a) {
    result[a] = gamma[0][a];
    result[2 + a] = gamma[1][a] * st;
  }
  return result;
}

CurveJacobian jacobian(double t, const SpatialControls& cg, const TimeControls& cd, double t1) {
  const auto [parameters, T] = time_spline(t, cd, t1);
  const auto [s, st] = parameters;
  const auto N = basis_ders(s, 2);
  double gamma[3][2]{};
  for (int r = 1; r < 3; ++r)
    for (int i = 0; i < 7; ++i)
      for (int a = 0; a < 2; ++a) gamma[r][a] += N[r][i] * cg[2 * i + a];
  CurveJacobian result{};
  for (int i = 0; i < 7; ++i) {
    const double weights[2]{N[0][i], N[1][i] * st};
    for (int r = 0; r < 2; ++r)
      for (int a = 0; a < 2; ++a) result[(r * 2 + a) * 21 + 2 * i + a] = weights[r];
  }
  for (int j = 0; j < 7; ++j)
    for (int a = 0; a < 2; ++a) {
      result[a * 21 + 14 + j] = gamma[1][a] * T[0][j];
      result[(2 + a) * 21 + 14 + j] =
          gamma[2][a] * st * T[0][j] + gamma[1][a] * T[1][j];
    }
  return result;
}

CurveHessian hessian(double t, const SpatialControls& cg, const TimeControls& cd, double t1) {
  const auto [parameters, T] = time_spline(t, cd, t1);
  const auto [s, st] = parameters;
  const auto N = basis_ders(s, 3);
  double gamma_ss[2]{}, gamma_sss[2]{};
  for (int i = 0; i < 7; ++i)
    for (int a = 0; a < 2; ++a) {
      gamma_ss[a] += N[2][i] * cg[2 * i + a];
      gamma_sss[a] += N[3][i] * cg[2 * i + a];
    }
  CurveHessian result{};
  // Pure cg blocks vanish; the mixed blocks are transposes of each other.
  for (int i = 0; i < 7; ++i)
    for (int j = 0; j < 7; ++j) {
      const double mixed[2]{
          N[1][i] * T[0][j],
          N[2][i] * st * T[0][j] + N[1][i] * T[1][j]};
      for (int r = 0; r < 2; ++r)
        for (int a = 0; a < 2; ++a) {
          double* H = result.data() + (r * 2 + a) * 441;
          H[(2 * i + a) * 21 + 14 + j] = mixed[r];
          H[(14 + j) * 21 + 2 * i + a] = mixed[r];
        }
    }
  for (int j = 0; j < 7; ++j)
    for (int k = 0; k < 7; ++k) {
      const double TT = T[0][j] * T[0][k];
      const double TtT = T[1][j] * T[0][k] + T[0][j] * T[1][k];
      for (int a = 0; a < 2; ++a) {
        const int ij = (14 + j) * 21 + 14 + k;
        result[a * 441 + ij] = gamma_ss[a] * TT;
        result[(2 + a) * 441 + ij] = gamma_sss[a] * st * TT + gamma_ss[a] * TtT;
      }
    }
  return result;
}

}  // namespace mathnew
