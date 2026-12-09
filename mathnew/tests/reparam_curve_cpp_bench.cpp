// Benchmark only: unchanged legacy C++ basis evaluation plus newly assembled
// curve chain rules. This is NOT an existing legacy complete-curve interface.
// No energy terms, automatic differentiation, or cross-call control caches.
// At spatial knots, high derivatives use the right polynomial (left at s=1),
// matching mathnew; classical control derivatives need not exist at those knots.

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "bspline.h"

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style>;

py::array_t<double> curve(Array theta, Array times, double t1, int order) {
  if (theta.ndim() != 1 || theta.size() != 21)
    throw py::value_error("Expected theta shape (21,), got ndim=" +
                          std::to_string(theta.ndim()) + ", size=" + std::to_string(theta.size()));
  if (times.ndim() != 1)
    throw py::value_error("Expected times ndim=1, got " + std::to_string(times.ndim()));
  if (!std::isfinite(t1) || t1 <= 0)
    throw py::value_error("Expected finite t1 > 0, got " + std::to_string(t1));
  if (order < 0 || order > 2)
    throw py::value_error("Expected order in {0,1,2}, got " + std::to_string(order));

  std::vector<py::ssize_t> shape{times.size(), 2, 2};
  for (int d = 0; d < order; ++d) shape.push_back(21);
  py::array_t<double> result(shape);
  double* out = result.mutable_data();
  std::fill(out, out + result.size(), 0.0);
  const double* cg = theta.data();
  const double* cd = theta.data() + 14;
  const auto knots = trajopt::open_uniform_knots(7, 4);

  for (py::ssize_t q = 0; q < times.size(); ++q) {
    const double t = times.data()[q];
    if (!std::isfinite(t) || t < 0 || t > t1)
      throw py::value_error("Expected finite t in [0," + std::to_string(t1) +
                            "], got " + std::to_string(t));
    const double tau = t / t1;
    std::vector<double> T, N;
    trajopt::basis_ders(tau, 4, 7, knots, 1, T);
    for (int j = 0; j < 7; ++j) {
      T[7 + j] /= t1;
    }
    // Partition of unity keeps constant progress and stopped spans exact.
    const int span = tau < .25 ? 0 : tau < .5 ? 1 : tau < .75 ? 2 : 3;
    const double reference = cd[span];
    double s = reference, st = 0;
    for (int j = 0; j < 7; ++j) {
      const double offset = cd[j] - reference;
      s += T[j] * offset;
      st += T[7 + j] * offset;
    }
    if (!std::isfinite(s) || s < 0 || s > 1)
      throw py::value_error("Expected finite s = g(t) in [0,1], got " + std::to_string(s));

    // Validation precedes the legacy routine, whose internal clamp is then idle.
    trajopt::basis_ders(s, 4, 7, knots, order + 1, N);
    double gamma[4][2]{};
    for (int d = order; d <= (order + 1); ++d)
      for (int i = 0; i < 7; ++i)
        for (int a = 0; a < 2; ++a)
          gamma[d][a] += N[d * 7 + i] * cg[2 * i + a];

    if (order == 0) {
      for (int a = 0; a < 2; ++a) {
        out[q * 4 + a] = gamma[0][a];
        out[q * 4 + 2 + a] = gamma[1][a] * st;
      }
      continue;
    }

    if (order == 1) {
      for (int i = 0; i < 7; ++i) {
        const double weights[2]{N[i], N[7 + i] * st};
        for (int r = 0; r < 2; ++r)
          for (int a = 0; a < 2; ++a)
            out[((q * 2 + r) * 2 + a) * 21 + 2 * i + a] = weights[r];
      }
      for (int j = 0; j < 7; ++j)
        for (int a = 0; a < 2; ++a) {
          out[(q * 4 + a) * 21 + 14 + j] = gamma[1][a] * T[j];
          out[(q * 4 + 2 + a) * 21 + 14 + j] =
              gamma[2][a] * st * T[j] + gamma[1][a] * T[7 + j];
        }
      continue;
    }

    // Pure spatial-control Hessian blocks remain zero: gamma is linear in cg.
    for (int i = 0; i < 7; ++i)
      for (int j = 0; j < 7; ++j) {
        const double mixed[2]{
            N[7 + i] * T[j],
            N[14 + i] * st * T[j] + N[7 + i] * T[7 + j]};
        for (int r = 0; r < 2; ++r)
          for (int a = 0; a < 2; ++a) {
            double* H = out + ((q * 2 + r) * 2 + a) * 441;
            H[(2 * i + a) * 21 + 14 + j] = mixed[r];
            H[(14 + j) * 21 + 2 * i + a] = mixed[r];
          }
      }
    for (int j = 0; j < 7; ++j)
      for (int k = 0; k < 7; ++k) {
        const double TT = T[j] * T[k];
        const double TtT = T[7 + j] * T[k] + T[j] * T[7 + k];
        for (int a = 0; a < 2; ++a) {
          const int ij = (14 + j) * 21 + 14 + k;
          out[(q * 4 + a) * 441 + ij] = gamma[2][a] * TT;
          out[(q * 4 + 2 + a) * 441 + ij] = gamma[3][a] * st * TT + gamma[2][a] * TtT;
        }
      }
  }
  return result;
}

PYBIND11_MODULE(_reparam_curve_cpp_bench, m) {
  m.doc() = "Benchmark: legacy C++ basis plus new complete curve chain-rule assembly";
  m.def("curve", &curve, py::arg("theta").noconvert(), py::arg("times").noconvert(),
        py::arg("t1"), py::arg("order"));
}
