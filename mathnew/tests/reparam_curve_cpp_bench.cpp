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

py::array_t<double> curve(Array theta, Array times, double t1, int order, int ng, int nd, int kg, int kd) {
  const int spatial_size=2*ng, dimension=spatial_size+nd;
  if (theta.ndim() != 1 || theta.size() != dimension)
    throw py::value_error("Expected theta size " + std::to_string(dimension) + ", got ndim=" +
                          std::to_string(theta.ndim()) + ", size=" + std::to_string(theta.size()));
  if (times.ndim() != 1)
    throw py::value_error("Expected times ndim=1, got " + std::to_string(times.ndim()));
  if (!std::isfinite(t1) || t1 <= 0)
    throw py::value_error("Expected finite t1 > 0, got " + std::to_string(t1));
  if (order < 0 || order > 2)
    throw py::value_error("Expected order in {0,1,2}, got " + std::to_string(order));

  std::vector<py::ssize_t> shape{times.size(), 2, 2};
  for (int d = 0; d < order; ++d) shape.push_back(dimension);
  py::array_t<double> result(shape);
  double* out = result.mutable_data();
  std::fill(out, out + result.size(), 0.0);
  const double* cg = theta.data();
  const double* cd = theta.data() + spatial_size;
  const auto spatial_knots = trajopt::open_uniform_knots(ng,kg);
  const auto time_knots = trajopt::open_uniform_knots(nd,kd);

  for (py::ssize_t q = 0; q < times.size(); ++q) {
    const double t = times.data()[q];
    if (!std::isfinite(t) || t < 0 || t > t1)
      throw py::value_error("Expected finite t in [0," + std::to_string(t1) +
                            "], got " + std::to_string(t));
    const double tau = t / t1;
    std::vector<double> T, N;
    trajopt::basis_ders(tau, kd, nd, time_knots, 1, T);
    for (int j = 0; j < nd; ++j) {
      T[nd + j] /= t1;
    }
    // Partition of unity keeps constant progress and stopped spans exact.
    const int span = trajopt::find_span(tau,kd-1,nd,time_knots)-(kd-1);
    const double reference = cd[span];
    double s = reference, st = 0;
    for (int j = 0; j < nd; ++j) {
      const double offset = cd[j] - reference;
      s += T[j] * offset;
      st += T[nd + j] * offset;
    }
    if (!std::isfinite(s) || s < 0 || s > 1)
      throw py::value_error("Expected finite s = g(t) in [0,1], got " + std::to_string(s));

    // Validation precedes the legacy routine, whose internal clamp is then idle.
    trajopt::basis_ders(s, kg, ng, spatial_knots, order + 1, N);
    double gamma[4][2]{};
    for (int d = order; d <= (order + 1); ++d)
      for (int i = 0; i < ng; ++i)
        for (int a = 0; a < 2; ++a)
          gamma[d][a] += N[d * ng + i] * cg[2 * i + a];

    if (order == 0) {
      for (int a = 0; a < 2; ++a) {
        out[q * 4 + a] = gamma[0][a];
        out[q * 4 + 2 + a] = gamma[1][a] * st;
      }
      continue;
    }

    if (order == 1) {
      for (int i = 0; i < ng; ++i) {
        const double weights[2]{N[i], N[ng + i] * st};
        for (int r = 0; r < 2; ++r)
          for (int a = 0; a < 2; ++a)
            out[((q * 2 + r) * 2 + a) * dimension + 2 * i + a] = weights[r];
      }
      for (int j = 0; j < nd; ++j)
        for (int a = 0; a < 2; ++a) {
          out[(q * 4 + a) * dimension + spatial_size + j] = gamma[1][a] * T[j];
          out[(q * 4 + 2 + a) * dimension + spatial_size + j] =
              gamma[2][a] * st * T[j] + gamma[1][a] * T[nd + j];
        }
      continue;
    }

    // Pure spatial-control Hessian blocks remain zero: gamma is linear in cg.
    for (int i = 0; i < ng; ++i)
      for (int j = 0; j < nd; ++j) {
        const double mixed[2]{
            N[ng + i] * T[j],
            N[2*ng + i] * st * T[j] + N[ng + i] * T[nd + j]};
        for (int r = 0; r < 2; ++r)
          for (int a = 0; a < 2; ++a) {
            double* H = out + ((q * 2 + r) * 2 + a) * dimension*dimension;
            H[(2 * i + a) * dimension + spatial_size + j] = mixed[r];
            H[(spatial_size + j) * dimension + 2 * i + a] = mixed[r];
          }
      }
    for (int j = 0; j < nd; ++j)
      for (int k = 0; k < nd; ++k) {
        const double TT = T[j] * T[k];
        const double TtT = T[nd + j] * T[k] + T[j] * T[nd + k];
        for (int a = 0; a < 2; ++a) {
          const int ij = (spatial_size + j) * dimension + spatial_size + k;
          out[(q * 4 + a) * dimension*dimension + ij] = gamma[2][a] * TT;
          out[(q * 4 + 2 + a) * dimension*dimension + ij] = gamma[3][a] * st * TT + gamma[2][a] * TtT;
        }
      }
  }
  return result;
}

PYBIND11_MODULE(_reparam_curve_cpp_bench, m) {
  m.doc() = "Benchmark: legacy C++ basis plus new complete curve chain-rule assembly";
  m.def("curve", &curve, py::arg("theta").noconvert(), py::arg("times").noconvert(),
        py::arg("t1"), py::arg("order"), py::arg("n_g"), py::arg("n_d"), py::arg("k_g"), py::arg("k_d"));
}
