#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "bspline.h"
#include "energy.h"
#include "pair_collision.h"
#include "attraction.h"
#include "reparam_curve.h"

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style>;

mathnew::SDF sdf_callback(py::function function) {
  return [function](const std::vector<double>& points) {
    py::gil_scoped_acquire acquire;
    const py::ssize_t Q=points.size()/2;
    Array x(std::vector<py::ssize_t>{Q,2});
    std::copy(points.begin(),points.end(),x.mutable_data());
    auto result=function(x).cast<py::tuple>();
    if (result.size()!=3) throw py::value_error("SDF must return (F, gradient, Hessian)");
    auto F=result[0].cast<Array>(), J=result[1].cast<Array>(), H=result[2].cast<Array>();
    if (F.ndim()!=1 || F.shape(0)!=Q || J.ndim()!=2 || J.shape(0)!=Q || J.shape(1)!=2 ||
        H.ndim()!=3 || H.shape(0)!=Q || H.shape(1)!=2 || H.shape(2)!=2)
      throw py::value_error("SDF must return shapes (Q,), (Q,2), (Q,2,2)");
    return mathnew::SDFSamples{{F.data(),F.data()+F.size()},
                              {J.data(),J.data()+J.size()},{H.data(),H.data()+H.size()}};
  };
}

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
  energy.def("pair_collision_step_size", [](Array x0,Array x1,double t1,int samples,double minimum_distance,
              int n_g,int n_d,int k_g,double fraction) {
    if(x0.ndim()!=2 || x1.ndim()!=2 || x0.shape(1)!=2*n_g+n_d ||
       x1.shape(0)!=x0.shape(0) || x1.shape(1)!=x0.shape(1))
      throw py::value_error("Expected matching controls (agents,2*n_g+n_d)");
    py::gil_scoped_release release;
    return mathnew::pair_collision_step_size({x0.data(),x0.data()+x0.size()},
        {x1.data(),x1.data()+x1.size()},t1,samples,minimum_distance,n_g,n_d,k_g,fraction);
  },py::arg("controls0").noconvert(),py::arg("controls1").noconvert(),py::kw_only(),
     py::arg("t1"),py::arg("samples")=401,py::arg("minimum_distance")=.6,
     py::arg("n_g")=15,py::arg("n_d")=7,py::arg("k_g")=5,py::arg("fraction")=.99,
     "Conservative continuous step bound at the collision energy time samples.");
  energy.def("pair_collision_energy", [](Array controls,double t1,int samples,double minimum_distance,
              double activation_distance,int n_g,int n_d,int k_g,int derivative_order) {
    if(controls.ndim()!=2 || controls.shape(1)!=2*n_g+n_d)
      throw py::value_error("Expected controls (agents,2*n_g+n_d)");
    mathnew::PairEnergyResult result;
    std::vector<double> values;
    std::vector<py::ssize_t> rows,pointers{0};
    {
      py::gil_scoped_release release;
      result=mathnew::pair_collision_energy({controls.data(),controls.data()+controls.size()},
          t1,samples,minimum_distance,activation_distance,n_g,n_d,k_g,derivative_order);
      auto& entries=result.hessian;
      std::sort(entries.begin(),entries.end(),[](const auto& a,const auto& b){
        return a.column<b.column || (a.column==b.column && a.row<b.row);
      });
      size_t index=0;
      for(py::ssize_t column=0;column<controls.size();++column) {
        while(index<entries.size() && entries[index].column==column) {
          const int row=entries[index].row;
          double value=0.;
          do {value+=entries[index++].value;}
          while(index<entries.size() && entries[index].column==column && entries[index].row==row);
          if(!std::isfinite(value)) throw std::overflow_error("Nonfinite assembled pair Hessian");
          if(value!=0.) {rows.push_back(row);values.push_back(value);}
        }
        pointers.push_back(values.size());
      }
    }
    Array gradient(result.gradient.size()),data(values.size());
    py::array_t<py::ssize_t> indices(rows.size()),indptr(pointers.size());
    std::copy(result.gradient.begin(),result.gradient.end(),gradient.mutable_data());
    std::copy(values.begin(),values.end(),data.mutable_data());
    std::copy(rows.begin(),rows.end(),indices.mutable_data());
    std::copy(pointers.begin(),pointers.end(),indptr.mutable_data());
    return py::make_tuple(result.value,gradient,py::make_tuple(data,indices,indptr));
  },py::arg("controls").noconvert(),py::kw_only(),py::arg("t1"),py::arg("samples")=401,
     py::arg("minimum_distance")=.6,py::arg("activation_distance")=.25,
     py::arg("n_g")=15,py::arg("n_d")=7,py::arg("k_g")=5,py::arg("derivative_order")=2,
     "Same-time inter-agent IPC barrier: (value, control gradient, global CSC Hessian).");
  energy.def("attraction_energy", [](Array controls,const std::vector<std::array<int,2>>& pairs,Array times,
              double t1,double maximum_distance,int n_g,int n_d,int k_g,int derivative_order) {
    if(controls.ndim()!=2 || controls.shape(1)!=2*n_g+n_d || times.ndim()!=1)
      throw py::value_error("Expected controls (agents,2*n_g+n_d)");
    mathnew::PairEnergyResult result;
    std::vector<double> values;
    std::vector<py::ssize_t> rows,pointers{0};
    {
      py::gil_scoped_release release;
      result=mathnew::attraction_energy({controls.data(),controls.data()+controls.size()},
          pairs,{times.data(),times.data()+times.size()},t1,maximum_distance,n_g,n_d,k_g,derivative_order);
      auto& entries=result.hessian;
      std::sort(entries.begin(),entries.end(),[](const auto& a,const auto& b){
        return a.column<b.column || (a.column==b.column && a.row<b.row);
      });
      size_t index=0;
      for(py::ssize_t column=0;column<controls.size();++column) {
        while(index<entries.size() && entries[index].column==column) {
          const int row=entries[index].row;
          double value=0.;
          do {value+=entries[index++].value;}
          while(index<entries.size() && entries[index].column==column && entries[index].row==row);
          if(!std::isfinite(value)) throw std::overflow_error("Nonfinite assembled pair Hessian");
          if(value!=0.) {rows.push_back(row);values.push_back(value);}
        }
        pointers.push_back(values.size());
      }
    }
    Array gradient(result.gradient.size()),data(values.size());
    py::array_t<py::ssize_t> indices(rows.size()),indptr(pointers.size());
    std::copy(result.gradient.begin(),result.gradient.end(),gradient.mutable_data());
    std::copy(values.begin(),values.end(),data.mutable_data());
    std::copy(rows.begin(),rows.end(),indices.mutable_data());
    std::copy(pointers.begin(),pointers.end(),indptr.mutable_data());
    return py::make_tuple(result.value,gradient,py::make_tuple(data,indices,indptr));
  },py::arg("controls").noconvert(),py::arg("pairs"),py::arg("times").noconvert(),
     py::kw_only(),py::arg("t1"),py::arg("maximum_distance")=2.,
     py::arg("n_g")=15,py::arg("n_d")=7,py::arg("k_g")=5,py::arg("derivative_order")=2,
     "Fixed-window group attraction: (value, control gradient, global CSC Hessian).");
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
  energy.def("pair_collision_block_energy", [energy_controls](Array cg,Array cd,Array other_positions,
              double t1,int samples,double minimum_distance,double activation_distance,
              int n_g,int n_d,int k_g,int derivative_order) {
    energy_controls(cg,cd,n_g,n_d);
    if(other_positions.ndim()!=3 || other_positions.shape(1)!=samples || other_positions.shape(2)!=2)
      throw py::value_error("Expected fixed other positions (other_agents,samples,2)");
    mathnew::EnergyResult result;
    {
      py::gil_scoped_release release;
      result=mathnew::pair_collision_block_energy({cg.data(),cg.data()+cg.size()},
          {cd.data(),cd.data()+cd.size()},
          {other_positions.data(),other_positions.data()+other_positions.size()},
          t1,samples,minimum_distance,activation_distance,n_g,n_d,k_g,derivative_order);
    }
    const py::ssize_t D=2*n_g+n_d;
    Array gradient(result.gradient.size());
    Array hessian(std::vector<py::ssize_t>{derivative_order==2?D:0,derivative_order==2?D:0});
    std::copy(result.gradient.begin(),result.gradient.end(),gradient.mutable_data());
    std::copy(result.hessian.begin(),result.hessian.end(),hessian.mutable_data());
    return py::make_tuple(result.value,gradient,hessian);
  },py::arg("c_g").noconvert(),py::arg("c_d").noconvert(),py::arg("other_positions").noconvert(),
     py::kw_only(),py::arg("t1"),py::arg("samples")=401,py::arg("minimum_distance")=.6,
     py::arg("activation_distance")=.25,py::arg("n_g")=15,py::arg("n_d")=7,
     py::arg("k_g")=5,py::arg("derivative_order")=2,
     "Exact one-agent restriction of pair collision with other sampled positions held fixed.");
  energy.def("pair_collision_block_step_size", [energy_controls](Array cg0,Array cd0,Array cg1,Array cd1,
              Array other_positions,double t1,int samples,double minimum_distance,
              int n_g,int n_d,int k_g,double fraction) {
    energy_controls(cg0,cd0,n_g,n_d);energy_controls(cg1,cd1,n_g,n_d);
    if(other_positions.ndim()!=3 || other_positions.shape(1)!=samples || other_positions.shape(2)!=2)
      throw py::value_error("Expected fixed other positions (other_agents,samples,2)");
    py::gil_scoped_release release;
    return mathnew::pair_collision_block_step_size({cg0.data(),cg0.data()+cg0.size()},
        {cd0.data(),cd0.data()+cd0.size()},{cg1.data(),cg1.data()+cg1.size()},
        {cd1.data(),cd1.data()+cd1.size()},
        {other_positions.data(),other_positions.data()+other_positions.size()},
        t1,samples,minimum_distance,n_g,n_d,k_g,fraction);
  },py::arg("c_g0").noconvert(),py::arg("c_d0").noconvert(),
     py::arg("c_g1").noconvert(),py::arg("c_d1").noconvert(),py::arg("other_positions").noconvert(),
     py::kw_only(),py::arg("t1"),py::arg("samples")=401,py::arg("minimum_distance")=.6,
     py::arg("n_g")=15,py::arg("n_d")=7,py::arg("k_g")=5,py::arg("fraction")=.99,
     "Conservative one-agent CCD against cached positions at the same physical times.");
  energy.def("circle_sdf", [](Array points, Array centers, double circle_radius, double beta) {
    if(points.ndim()!=2 || points.shape(1)!=2 || centers.ndim()!=2 || centers.shape(1)!=2)
      throw py::value_error("Expected points (Q,2) and centers (M,2)");
    const auto out=mathnew::circle_sdf({points.data(),points.data()+points.size()},
        {centers.data(),centers.data()+centers.size()},circle_radius,beta);
    const py::ssize_t Q=points.shape(0);
    Array F(Q),J(std::vector<py::ssize_t>{Q,2}),H(std::vector<py::ssize_t>{Q,2,2});
    std::copy(out.value.begin(),out.value.end(),F.mutable_data());
    std::copy(out.gradient.begin(),out.gradient.end(),J.mutable_data());
    std::copy(out.hessian.begin(),out.hessian.end(),H.mutable_data());
    return py::make_tuple(F,J,H);
  },py::arg("points").noconvert(),py::arg("centers").noconvert(),py::kw_only(),
     py::arg("circle_radius"),py::arg("beta"));
  energy.def("circle_wall_step_size", [](Array x0, Array x1, Array centers, double circle_radius,
             double beta, double radius, int samples, int n_g, int n_d, int k_g, double fraction) {
    if(x0.ndim()!=2 || x1.ndim()!=2 || x0.shape(1)!=2*n_g+n_d ||
       x1.shape(0)!=x0.shape(0) || x1.shape(1)!=x0.shape(1) || centers.ndim()!=2 || centers.shape(1)!=2)
      throw py::value_error("Expected matching controls (agents,2*n_g+n_d) and centers (M,2)");
    py::gil_scoped_release release;
    return mathnew::circle_wall_step_size({x0.data(),x0.data()+x0.size()},
      {x1.data(),x1.data()+x1.size()},{centers.data(),centers.data()+centers.size()},
      circle_radius,beta,radius,samples,n_g,n_d,k_g,fraction);
  },py::arg("controls0").noconvert(),py::arg("controls1").noconvert(),py::arg("centers").noconvert(),
     py::kw_only(),py::arg("circle_radius"),py::arg("beta"),py::arg("radius"),py::arg("samples")=65,
     py::arg("n_g")=15,py::arg("n_d")=7,py::arg("k_g")=5,py::arg("fraction")=.99);
  energy.def("wall_energy", [energy_arrays, energy_controls](Array cg, Array cd, py::function sdf,
             double radius, int samples, double activation_distance, int n_g, int n_d, int k_g) {
    energy_controls(cg, cd, n_g, n_d);
    return energy_arrays(mathnew::wall_energy({cg.data(), cg.data()+cg.size()},
      {cd.data(), cd.data()+cd.size()}, sdf_callback(sdf), radius, samples, activation_distance, n_g, n_d, k_g));
  }, py::arg("c_g").noconvert(), py::arg("c_d").noconvert(), py::arg("sdf"),
     py::kw_only(), py::arg("radius"), py::arg("samples")=65, py::arg("activation_distance")=.2,
     py::arg("n_g")=15, py::arg("n_d")=7, py::arg("k_g")=5);
  energy.def("joint_energy", [](Array controls, Array targets, Array weights,
             double t1, int length_samples, int time_samples, double v_max,
             double activation_distance, int n_g, int n_d,
             int k_g, int derivative_order, py::object sdf, double radius,
             double wall_activation_distance, double wall_weight, int wall_samples,
             const std::vector<double>& time_nodes, double reverse_weight) {
    const py::ssize_t D = 2*n_g+n_d;
    if (n_g < 5 || n_g > 15 || n_d < 5 || n_d > 15 || controls.ndim() != 2 || controls.shape(1) != D)
      throw py::value_error("Expected controls (agents,2*n_g+n_d) with counts 5..15, got " +
                            py::str(controls.attr("shape")).cast<std::string>());
    const py::ssize_t agents = controls.shape(0), dimension = agents*D;
    if (targets.ndim() != 2 || targets.shape(0) != agents || targets.shape(1) != 2 ||
        weights.ndim() != 1 || weights.size() != 4)
      throw py::value_error("Expected targets (agents,2) and weights (4,), got " +
                            py::str(targets.attr("shape")).cast<std::string>() + ", " +
                            py::str(weights.attr("shape")).cast<std::string>());
    if (derivative_order < 0 || derivative_order > 2)
      throw py::value_error("Expected derivative_order in 0..2, got " + std::to_string(derivative_order));
    for (py::ssize_t i = 0; i < controls.size(); ++i)
      if (!std::isfinite(controls.data()[i])) throw py::value_error("Nonfinite joint control at " + std::to_string(i));
    for (int i = 0; i < 4; ++i)
      if (!std::isfinite(weights.data()[i])) throw py::value_error("Nonfinite energy weight at " + std::to_string(i));
    mathnew::SDF field;
    if (!sdf.is_none()) field=sdf_callback(sdf.cast<py::function>());
    if (!std::isfinite(wall_weight) || wall_weight < 0.) throw py::value_error("Expected finite wall_weight >= 0");
    if (!std::isfinite(reverse_weight) || reverse_weight < 0.) throw py::value_error("Expected finite reverse_weight >= 0");
    double value = 0.;
    Array gradient(derivative_order >= 1 ? dimension : 0);
    std::vector<double> entries;
    std::vector<py::ssize_t> rows, pointers;
    if (derivative_order >= 2) {
      entries.reserve(agents*D*D); rows.reserve(agents*D*D);
      pointers.reserve(dimension+1); pointers.push_back(0);
    }
    {
      py::gil_scoped_release release;
      for (py::ssize_t agent = 0; agent < agents; ++agent) {
        const double* row = controls.data()+agent*D;
        const std::vector<double> cg(row, row+2*n_g), cd(row+2*n_g, row+D);
        const std::array<double, 2> target{targets.data()[2*agent], targets.data()[2*agent+1]};
        // Reuse the scalar analytic kernels; assemble the full global CSC matrix here.
        const double* w = weights.data();
        std::array<mathnew::EnergyResult, 4> terms;
        if (w[0] != 0.) terms[0] = mathnew::squared_length_energy(cg, cd, length_samples, n_g, n_d, k_g, derivative_order);
        if (w[1] != 0.) terms[1] = mathnew::target_energy(cg, cd, target, n_g, n_d, derivative_order);
        if (w[2] != 0.) terms[2] = mathnew::speed_energy(cg, cd, t1, time_samples, v_max, n_g, n_d, k_g, 4, derivative_order);
        if (w[3] != 0.) terms[3] = mathnew::time_range_energy(cg, cd, t1, time_samples, activation_distance,
                                                          n_g, n_d, derivative_order, time_nodes);
        const mathnew::EnergyResult wall_term = !field ? mathnew::EnergyResult{} :
          mathnew::wall_energy(cg, cd, field, radius, wall_samples, wall_activation_distance,
                              n_g, n_d, k_g, derivative_order);
        const mathnew::EnergyResult reverse_term = reverse_weight == 0. ? mathnew::EnergyResult{} :
          mathnew::reverse_energy(cg, cd, t1, n_g, n_d, derivative_order);
        value += w[0]*terms[0].value+w[1]*terms[1].value+w[2]*terms[2].value+w[3]*terms[3].value;
        value += wall_weight*wall_term.value;
        value += reverse_weight*reverse_term.value;
        if (derivative_order >= 1)
          for (py::ssize_t j = 0; j < D; ++j) {
            double v = 0.;
            for (int term = 0; term < 4; ++term)
              if (w[term] != 0.) v += w[term]*terms[term].gradient[j];
            if (field) v += wall_weight*wall_term.gradient[j];
            if (reverse_weight != 0.) v += reverse_weight*reverse_term.gradient[j];
            if (!std::isfinite(v)) throw std::overflow_error("Nonfinite joint gradient");
            gradient.mutable_data()[agent*D+j] = v;
          }
        if (derivative_order >= 2)
          for (py::ssize_t col = 0; col < D; ++col) {
            for (py::ssize_t r = 0; r < D; ++r) {
              const auto j = r*D+col;
              double v = 0.;
              for (int term = 0; term < 4; ++term)
                if (w[term] != 0.) v += w[term]*terms[term].hessian[j];
              if (field) v += wall_weight*wall_term.hessian[j];
              if (reverse_weight != 0.) v += reverse_weight*reverse_term.hessian[j];
              if (!std::isfinite(v)) throw std::overflow_error("Nonfinite joint Hessian");
              if (v != 0.) { entries.push_back(v); rows.push_back(agent*D+r); }
            }
            pointers.push_back(entries.size());
          }
      }
    }
    if (!std::isfinite(value)) throw std::overflow_error("Nonfinite joint energy");
    Array data(entries.size());
    py::array_t<py::ssize_t> indices(rows.size()), indptr(pointers.size());
    std::copy(entries.begin(), entries.end(), data.mutable_data());
    std::copy(rows.begin(), rows.end(), indices.mutable_data());
    std::copy(pointers.begin(), pointers.end(), indptr.mutable_data());
    return py::make_tuple(value, gradient, py::make_tuple(data, indices, indptr));
  }, py::arg("controls").noconvert(), py::arg("targets").noconvert(), py::arg("weights").noconvert(),
     py::kw_only(), py::arg("t1"), py::arg("length_samples")=65, py::arg("time_samples")=65,
     py::arg("v_max")=2., py::arg("activation_distance")=1e-2,
     py::arg("n_g")=15, py::arg("n_d")=7, py::arg("k_g")=5, py::arg("derivative_order")=2,
     py::arg("sdf")=py::none(), py::arg("radius")=0., py::arg("wall_activation_distance")=.2,
     py::arg("wall_weight")=1., py::arg("wall_samples")=65,
     py::arg("time_nodes")=std::vector<double>{}, py::arg("reverse_weight")=0.,
     "Base energies with optional backward penalty and walls; return (E, gradient, CSC arrays).");
  energy.def("reverse_energy", [energy_arrays, energy_controls](Array cg, Array cd, double t1,
             int n_g, int n_d) {
    energy_controls(cg, cd, n_g, n_d);
    return energy_arrays(mathnew::reverse_energy({cg.data(), cg.data()+cg.size()},
      {cd.data(), cd.data()+cd.size()}, t1, n_g, n_d));
  }, py::arg("c_g").noconvert(), py::arg("c_d").noconvert(), py::arg("t1"),
     py::kw_only(), py::arg("n_g")=7, py::arg("n_d")=7,
     "Cubic backward-progress integral with explicit control derivatives.");
  energy.def("time_range_energy", [energy_arrays, energy_controls](Array cg, Array cd, double t1, int samples,
             double activation_distance, int n_g, int n_d, const std::vector<double>& time_nodes) {
    energy_controls(cg, cd, n_g, n_d);
    return energy_arrays(mathnew::time_range_energy({cg.data(), cg.data()+cg.size()},
        {cd.data(), cd.data()+cd.size()}, t1, samples, activation_distance, n_g, n_d, 2,
        time_nodes));
  }, py::arg("c_g").noconvert(), py::arg("c_d").noconvert(), py::arg("t1"), py::arg("samples").noconvert(),
     py::kw_only(), py::arg("activation_distance")=1e-2,
     py::arg("n_g")=7, py::arg("n_d")=7,
     py::arg("time_nodes")=std::vector<double>{});
  energy.def("speed_energy", [energy_arrays, energy_controls](Array cg, Array cd, double t1, int samples,
             double v_max, int n_g, int n_d, int k_g, int k_d) {
    energy_controls(cg, cd, n_g, n_d);
    return energy_arrays(mathnew::speed_energy({cg.data(), cg.data()+cg.size()},
        {cd.data(), cd.data()+cd.size()}, t1, samples, v_max, n_g, n_d, k_g, k_d));
  }, py::arg("c_g").noconvert(), py::arg("c_d").noconvert(), py::arg("t1"), py::arg("samples").noconvert(),
     py::kw_only(), py::arg("v_max")=2., py::arg("n_g")=7, py::arg("n_d")=7,
     py::arg("k_g")=5, py::arg("k_d")=4,
     "Trapezoidal speed penalty: return (E, gradient[D], Hessian[D,D]) in both control sets.");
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
