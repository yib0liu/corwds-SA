// Benchmark-only batch binding; the legacy basis kernel is compiled unchanged.
#include <algorithm>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "bspline.h"

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style>;

// Knot construction belongs to setup, like the legacy Python Bspline object.

Array basis_ders(Array samples, int n, int k) {
  if (samples.ndim() != 1)
    throw py::value_error("Expected samples ndim=1, got " + std::to_string(samples.ndim()));
  const auto knots = trajopt::open_uniform_knots(n,k);
  const py::ssize_t count = samples.size();
  Array result(std::vector<py::ssize_t>{4, count, n});
  std::vector<double> derivatives;
  for (py::ssize_t q = 0; q < count; ++q) {
    trajopt::basis_ders(samples.data()[q], k, n, knots, 3, derivatives);
    for (py::ssize_t d = 0; d < 4; ++d)
      std::copy_n(derivatives.data() + d * n, n,
                  result.mutable_data() + (d * count + q) * n);
  }
  return result;
}

PYBIND11_MODULE(_bspline_cpp_bench, m) {
  m.doc() = "Benchmark-only batch binding of unchanged legacy basis_ders";
  m.def("basis_ders", &basis_ders, py::arg("samples").noconvert(), py::arg("n"), py::arg("k"));
}
