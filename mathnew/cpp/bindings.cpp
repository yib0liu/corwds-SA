#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "bspline.h"
#include "energy.h"
#include "reparam_curve.h"

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style>;

mathnew::SpatialControls geometry(Array cg, int n_g) {
  if (cg.ndim() != 2 || n_g < 1 || cg.shape(0) != n_g || cg.shape(1) != 2)
    throw py::value_error("Expected c_g shape (" + std::to_string(n_g) + ",2), got " + py::str(cg.attr("shape")).cast<std::string>());
  return {cg.data(), cg.data()+cg.size()};
}

mathnew::TimeControls progress(Array cd, int n_d) {
  if (cd.ndim() != 1 || cd.shape(0) != n_d)
    throw py::value_error("Expected c_d shape (" + std::to_string(n_d) + ",), got " + py::str(cd.attr("shape")).cast<std::string>());
  return {cd.data(), cd.data()+cd.size()};
}

void duration(double t1) {
  // Empty batches still have the same duration contract as scalar calls.
  if (!std::isfinite(t1) || t1 <= 0)
    throw py::value_error("Expected finite t1 > 0, got " + std::to_string(t1));
}

Array basis_array(Array s, int derivative, int n, int k) {
  std::vector<py::ssize_t> shape(s.shape(), s.shape() + s.ndim());
  shape.push_back(n);
  mathnew::basis_derivative(0., n, k, derivative);  // Validate even an empty batch.
  Array result(shape);
  for (py::ssize_t q = 0; q < s.size(); ++q) {
    const auto values = mathnew::basis_derivative(s.data()[q], n, k, derivative);
    std::copy_n(values.data(), n, result.mutable_data() + n * q);
  }
  return result;
}

py::tuple parameter_arrays(Array t, Array cd, double t1, int n_d, int k_d) {
  duration(t1);
  const auto controls = progress(cd, n_d);
  mathnew::basis_derivative(0., n_d, k_d, 0);
  const std::vector<py::ssize_t> shape(t.shape(), t.shape() + t.ndim());
  std::array<Array, 2> result{Array(shape), Array(shape)};
  for (py::ssize_t q = 0; q < t.size(); ++q) {
    const auto values = mathnew::spatial_parameter(t.data()[q], controls, t1, n_d, k_d);
    for (int k = 0; k < 2; ++k) result[k].mutable_data()[q] = values[k];
  }
  return py::make_tuple(result[0], result[1]);
}

py::tuple curve_arrays(Array t, Array cg, Array cd, double t1, int order,
                       py::object s_values, int n_g, int n_d, int k_g, int k_d) {
  duration(t1);
  const auto spatial = geometry(cg, n_g);
  const auto temporal = progress(cd, n_d);
  const bool supplied = !s_values.is_none();
  const int dimension = 2*n_g+n_d;
  mathnew::basis_derivative(0., n_g, k_g, 0);
  if (!supplied) mathnew::basis_derivative(0., n_d, k_d, 0);
  std::array<Array, 2> parameters;
  if (supplied) {
    const auto values = s_values.cast<py::tuple>();
    if (values.size() != 2)
      throw py::value_error("Expected two s_values arrays, got " + std::to_string(values.size()));
    for (int k = 0; k < 2; ++k) {
      if (!py::isinstance<Array>(values[k]))
        throw py::type_error("s_values[" + std::to_string(k) + "] must be a contiguous float64 NumPy array");
      parameters[k] = py::reinterpret_borrow<Array>(values[k]);
      if (parameters[k].ndim() != t.ndim() ||
          !std::equal(t.shape(), t.shape() + t.ndim(), parameters[k].shape()))
        throw py::value_error("Expected s_values shape " + py::str(t.attr("shape")).cast<std::string>() +
                              ", got " + py::str(parameters[k].attr("shape")).cast<std::string>());
    }
  }

  std::vector<py::ssize_t> shape(t.shape(), t.shape() + t.ndim());
  shape.push_back(2);
  py::ssize_t block = 2;
  for (int d = 0; d < order; ++d) {
    shape.push_back(dimension);
    block *= dimension;
  }
  std::array<Array, 2> result{Array(shape), Array(shape)};
  auto store = [&](const auto& values, py::ssize_t q) {
    for (int k = 0; k < 2; ++k)
      std::copy_n(values.data() + k * block, block, result[k].mutable_data() + q * block);
  };
  for (py::ssize_t q = 0; q < t.size(); ++q) {
    if (order == 0) {
      mathnew::Parameters values{};
      if (supplied)
        for (int k = 0; k < 2; ++k) values[k] = parameters[k].data()[q];
      store(mathnew::evaluate(t.data()[q], spatial, temporal, t1, supplied ? &values : nullptr, n_g, n_d, k_g, k_d), q);
    } else if (order == 1) {
      store(mathnew::jacobian(t.data()[q], spatial, temporal, t1, n_g, n_d, k_g, k_d), q);
    } else {
      store(mathnew::hessian(t.data()[q], spatial, temporal, t1, n_g, n_d, k_g, k_d), q);
    }
  }
  return py::make_tuple(result[0], result[1]);
}

PYBIND11_MODULE(_cpp, m) {
  m.doc() = "Explicit cubic/quartic B-splines and directly reparameterized curve, CPU float64";
  auto basis = m.def_submodule("bspline");
  basis.attr("KNOTS") = py::make_tuple(0., 0., 0., 0., .25, .5, .75, 1., 1., 1., 1.);
  auto scalar_basis = [](double s, int n, int k, int derivative) {
    const auto values = mathnew::basis_derivative(s, n, k, derivative);
    Array result(n);
    std::copy(values.begin(), values.end(), result.mutable_data());
    return result;
  };
  basis.def("basis", [](Array s, int n, int k, int derivative) {
    return basis_array(s, derivative, n, k);
  }, py::arg("s").noconvert(), py::arg("n")=7, py::arg("k")=4, py::arg("derivative")=0);
  basis.def("basis", scalar_basis, py::arg("s").noconvert(), py::arg("n")=7,
            py::arg("k")=4, py::arg("derivative")=0);
  const char* names[]{"basis_s", "basis_ss", "basis_sss", "basis_ssss"};
  for (int derivative = 1; derivative <= 4; ++derivative) {
    basis.def(names[derivative-1], [derivative](Array s, int n, int k) {
      return basis_array(s, derivative, n, k);
    }, py::arg("s").noconvert(), py::arg("n")=7, py::arg("k")=4);
    basis.def(names[derivative-1], [derivative, scalar_basis](double s, int n, int k) {
      return scalar_basis(s, n, k, derivative);
    }, py::arg("s").noconvert(), py::arg("n")=7, py::arg("k")=4);
  }

  auto curve = m.def_submodule("reparam_curve");
  curve.def("spatial_parameter", &parameter_arrays,
            py::arg("t").noconvert(), py::arg("c_d").noconvert(), py::arg("t1"),
            py::kw_only(), py::arg("n_d")=7, py::arg("k_d")=4);
  curve.def("evaluate", [](Array t, Array cg, Array cd, double t1, py::object values, int n_g, int n_d, int k_g, int k_d) {
    return curve_arrays(t, cg, cd, t1, 0, values, n_g, n_d, k_g, k_d);
  }, py::arg("t").noconvert(), py::arg("c_g").noconvert(), py::arg("c_d").noconvert(),
     py::arg("t1"), py::kw_only(), py::arg("s_values") = py::none(), py::arg("n_g")=7, py::arg("n_d")=7, py::arg("k_g")=5, py::arg("k_d")=4);
  curve.def("jacobian", [](Array t, Array cg, Array cd, double t1, int n_g, int n_d, int k_g, int k_d) {
    return curve_arrays(t, cg, cd, t1, 1, py::none(), n_g, n_d, k_g, k_d);
  }, py::arg("t").noconvert(), py::arg("c_g").noconvert(), py::arg("c_d").noconvert(), py::arg("t1"),
     py::kw_only(), py::arg("n_g")=7, py::arg("n_d")=7, py::arg("k_g")=5, py::arg("k_d")=4);
  curve.def("hessian", [](Array t, Array cg, Array cd, double t1, int n_g, int n_d, int k_g, int k_d) {
    return curve_arrays(t, cg, cd, t1, 2, py::none(), n_g, n_d, k_g, k_d);
  }, py::arg("t").noconvert(), py::arg("c_g").noconvert(), py::arg("c_d").noconvert(), py::arg("t1"),
     py::kw_only(), py::arg("n_g")=7, py::arg("n_d")=7, py::arg("k_g")=5, py::arg("k_d")=4);

  auto energy = m.def_submodule("energy");
  auto energy_arrays = [](const mathnew::EnergyResult& result) {
    const py::ssize_t dimension = result.gradient.size();
    Array gradient(dimension), hessian(std::vector<py::ssize_t>{dimension, dimension});
    std::copy(result.gradient.begin(), result.gradient.end(), gradient.mutable_data());
    std::copy(result.hessian.begin(), result.hessian.end(), hessian.mutable_data());
    return py::make_tuple(result.value, gradient, hessian);
  };
  auto energy_controls = [](Array cg, Array cd, int n_g, int n_d) {
    if (cg.ndim() != 2 || n_g < 1 || cg.shape(0) != n_g || cg.shape(1) != 2)
      throw py::value_error("Expected c_g shape (" + std::to_string(n_g) + ",2), got " + py::str(cg.attr("shape")).cast<std::string>());
    if (cd.ndim() != 1 || cd.shape(0) != n_d)
      throw py::value_error("Expected c_d shape (" + std::to_string(n_d) + ",), got " + py::str(cd.attr("shape")).cast<std::string>());
  };
  energy.def("squared_length_energy", [energy_arrays, energy_controls](Array cg, Array cd, int samples, int n_g, int n_d, int k) {
    energy_controls(cg, cd, n_g, n_d);
    return energy_arrays(mathnew::squared_length_energy({cg.data(), cg.data()+cg.size()},
                         {cd.data(), cd.data()+cd.size()}, samples, n_g, n_d, k));
  }, py::arg("c_g").noconvert(), py::arg("c_d").noconvert(), py::arg("samples").noconvert(),
     py::kw_only(), py::arg("n_g")=7, py::arg("n_d")=7, py::arg("k")=5,
     "Return (E, gradient[D], Hessian[D,D]) for sum of squared chord lengths; zero chords allowed.");
  energy.def("length_energy", [energy_arrays, energy_controls](Array cg, Array cd, int samples, int n_g, int n_d, int k) {
    energy_controls(cg, cd, n_g, n_d);
    return energy_arrays(mathnew::length_energy({cg.data(), cg.data()+cg.size()},
                                                {cd.data(), cd.data()+cd.size()}, samples, n_g, n_d, k));
  }, py::arg("c_g").noconvert(), py::arg("c_d").noconvert(), py::arg("samples").noconvert(),
     py::kw_only(), py::arg("n_g")=7, py::arg("n_d")=7, py::arg("k")=5,
     "Return (E, gradient[D], Hessian[D,D]), D=2*n_g+n_d; samples includes both endpoints.");
  energy.def("smooth_length_energy", [energy_arrays, energy_controls](Array cg, Array cd, int samples, double epsilon, int n_g, int n_d, int k) {
    energy_controls(cg, cd, n_g, n_d);
    return energy_arrays(mathnew::smooth_length_energy({cg.data(), cg.data()+cg.size()},
                         {cd.data(), cd.data()+cd.size()}, samples, epsilon, n_g, n_d, k));
  }, py::arg("c_g").noconvert(), py::arg("c_d").noconvert(), py::arg("samples").noconvert(), py::arg("epsilon"),
     py::kw_only(), py::arg("n_g")=7, py::arg("n_d")=7, py::arg("k")=5,
     "Return (E, gradient[D], Hessian[D,D]) for smoothed chord lengths; epsilon > 0, zero chords allowed.");
  energy.def("target_energy", [energy_arrays, energy_controls](Array cg, Array cd, Array target, int n_g, int n_d) {
    energy_controls(cg, cd, n_g, n_d);
    if (target.ndim() != 1 || target.shape(0) != 2)
      throw py::value_error("Expected target shape (2,), got " + py::str(target.attr("shape")).cast<std::string>());
    return energy_arrays(mathnew::target_energy({cg.data(), cg.data()+cg.size()},
                                                {cd.data(), cd.data()+cd.size()},
                                                {target.data()[0], target.data()[1]}, n_g, n_d));
  }, py::arg("c_g").noconvert(), py::arg("c_d").noconvert(), py::arg("target").noconvert(), py::kw_only(), py::arg("n_g")=7, py::arg("n_d")=7,
     "Return (E, gradient[D], Hessian[D,D]) for 0.5*||P_last-target||^2, D=2*n_g+n_d.");
}
