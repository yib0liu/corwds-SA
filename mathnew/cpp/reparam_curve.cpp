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

}  // namespace

TimeBasis time_basis(double t, double t1, int n_d, int k_d) {
  validate_time(t, t1);
  const double tau = t / t1;
  auto T = basis_ders(tau, n_d, k_d, 1);
  for (int j = 0; j < n_d; ++j) {
    T[1][j] /= t1;
  }
  const int spans = n_d-k_d+1;
  int span = 0;
  while (span < spans-1 && tau >= double(span+1)/spans) ++span;
  return {std::move(T), span};
}

Parameters spatial_parameter(const TimeBasis& basis, const TimeControls& cd) {
  const auto& T = basis.values;
  const int n_d = T[0].size();
  if (cd.size() != static_cast<size_t>(n_d))
    throw std::invalid_argument("Expected c_d count " + std::to_string(n_d) + ", got " + std::to_string(cd.size()));
  const double reference = cd[basis.reference_control];
  Parameters parameters{};
  // Partition of unity keeps constant progress and stopped spans exact.
  for (int j = 0; j < n_d; ++j) {
    const double offset = cd[j] - reference;
    for (int r = 0; r < 2; ++r) parameters[r] += T[r][j] * offset;
  }
  parameters[0] += reference;
  validate_parameter(parameters[0]);
  return parameters;
}

std::pair<Parameters, std::vector<std::vector<double>>> time_spline(double t, const TimeControls& cd, double t1, int n_d, int k_d) {
  auto basis = time_basis(t, t1, n_d, k_d);
  const auto parameters = spatial_parameter(basis, cd);
  return {parameters, std::move(basis.values)};
}

Parameters spatial_parameter(double t, const TimeControls& cd, double t1, int n_d, int k_d) {
  return time_spline(t, cd, t1, n_d, k_d).first;
}

CurveValues evaluate(double t, const SpatialControls& cg, const TimeControls& cd,
                     double t1, const Parameters* s_values, int n_g, int n_d, int k_g, int k_d) {
  Parameters parameters;
  if (s_values) {
    validate_time(t, t1);
    parameters = *s_values;
    validate_parameter(parameters[0]);
    if (!std::isfinite(parameters[1]))
      throw std::invalid_argument("Expected finite s_t, got " +
                                  std::to_string(parameters[1]));
  } else {
    parameters = spatial_parameter(t, cd, t1, n_d, k_d);
  }
  const auto [s, st] = parameters;
  if (n_g < 1 || cg.size() != static_cast<size_t>(2*n_g))
    throw std::invalid_argument("Expected c_g coordinate count " + std::to_string(2*n_g) + ", got " + std::to_string(cg.size()));
  const auto N = basis_ders(s, n_g, k_g, 1);
  double gamma[2][2]{};
  for (int r = 0; r < 2; ++r)
    for (int i = 0; i < n_g; ++i)
      for (int a = 0; a < 2; ++a) gamma[r][a] += N[r][i] * cg[2 * i + a];
  CurveValues result{};
  for (int a = 0; a < 2; ++a) {
    result[a] = gamma[0][a];
    result[2 + a] = gamma[1][a] * st;
  }
  return result;
}

CurveJacobian jacobian(double t, const SpatialControls& cg, const TimeControls& cd, double t1, int n_g, int n_d, int k_g, int k_d) {
  const auto [parameters, T] = time_spline(t, cd, t1, n_d, k_d);
  const auto [s, st] = parameters;
  if (n_g < 1 || cg.size() != static_cast<size_t>(2*n_g))
    throw std::invalid_argument("Expected c_g coordinate count " + std::to_string(2*n_g) + ", got " + std::to_string(cg.size()));
  const int spatial_size = 2*n_g, dimension = spatial_size+n_d;
  const auto N = basis_ders(s, n_g, k_g, 2);
  double gamma[3][2]{};
  for (int r = 1; r < 3; ++r)
    for (int i = 0; i < n_g; ++i)
      for (int a = 0; a < 2; ++a) gamma[r][a] += N[r][i] * cg[2 * i + a];
  CurveJacobian result(4*dimension, 0.);
  for (int i = 0; i < n_g; ++i) {
    const double weights[2]{N[0][i], N[1][i] * st};
    for (int r = 0; r < 2; ++r)
      for (int a = 0; a < 2; ++a) result[(r * 2 + a) * dimension + 2 * i + a] = weights[r];
  }
  for (int j = 0; j < n_d; ++j)
    for (int a = 0; a < 2; ++a) {
      result[a * dimension + spatial_size + j] = gamma[1][a] * T[0][j];
      result[(2 + a) * dimension + spatial_size + j] =
          gamma[2][a] * st * T[0][j] + gamma[1][a] * T[1][j];
    }
  return result;
}

CurveHessian hessian(double t, const SpatialControls& cg, const TimeControls& cd, double t1, int n_g, int n_d, int k_g, int k_d) {
  const auto [parameters, T] = time_spline(t, cd, t1, n_d, k_d);
  const auto [s, st] = parameters;
  if (n_g < 1 || cg.size() != static_cast<size_t>(2*n_g))
    throw std::invalid_argument("Expected c_g coordinate count " + std::to_string(2*n_g) + ", got " + std::to_string(cg.size()));
  const int spatial_size = 2*n_g, dimension = spatial_size+n_d;
  const auto N = basis_ders(s, n_g, k_g, 3);
  double gamma_ss[2]{}, gamma_sss[2]{};
  for (int i = 0; i < n_g; ++i)
    for (int a = 0; a < 2; ++a) {
      gamma_ss[a] += N[2][i] * cg[2 * i + a];
      gamma_sss[a] += N[3][i] * cg[2 * i + a];
    }
  CurveHessian result(4*dimension*dimension, 0.);
  // Pure cg blocks vanish; the mixed blocks are transposes of each other.
  for (int i = 0; i < n_g; ++i)
    for (int j = 0; j < n_d; ++j) {
      const double mixed[2]{
          N[1][i] * T[0][j],
          N[2][i] * st * T[0][j] + N[1][i] * T[1][j]};
      for (int r = 0; r < 2; ++r)
        for (int a = 0; a < 2; ++a) {
          double* H = result.data() + (r * 2 + a) * dimension*dimension;
          H[(2 * i + a) * dimension + spatial_size + j] = mixed[r];
          H[(spatial_size + j) * dimension + 2 * i + a] = mixed[r];
        }
    }
  for (int j = 0; j < n_d; ++j)
    for (int k = 0; k < n_d; ++k) {
      const double TT = T[0][j] * T[0][k];
      const double TtT = T[1][j] * T[0][k] + T[0][j] * T[1][k];
      for (int a = 0; a < 2; ++a) {
        const int ij = (spatial_size + j) * dimension + spatial_size + k;
        result[a * dimension*dimension + ij] = gamma_ss[a] * TT;
        result[(2 + a) * dimension*dimension + ij] = gamma_sss[a] * st * TT + gamma_ss[a] * TtT;
      }
    }
  return result;
}

}  // namespace mathnew
