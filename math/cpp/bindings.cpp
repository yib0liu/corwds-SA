#include <cstring>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "grad_hess_core.h"
#include "grid_sdf.h"

namespace py = pybind11;

static py::tuple to_arrays(const std::vector<double>& g, const std::vector<double>& H, int n) {
  py::array_t<double> g_arr(static_cast<py::ssize_t>(n));
  py::array_t<double> H_arr({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(n)});
  std::memcpy(g_arr.mutable_data(), g.data(), static_cast<size_t>(n) * sizeof(double));
  std::memcpy(H_arr.mutable_data(), H.data(), static_cast<size_t>(n * n) * sizeof(double));
  return py::make_tuple(g_arr, H_arr);
}

static std::vector<double> vec1d(py::array_t<double> arr) {
  auto v = arr.unchecked<1>();
  std::vector<double> out(static_cast<size_t>(v.shape(0)));
  for (py::ssize_t i = 0; i < v.shape(0); ++i) out[static_cast<size_t>(i)] = v(i);
  return out;
}

static trajopt::GridSDF make_grid_sdf(py::array_t<double> vertex, py::array_t<double> xs,
                                      py::array_t<double> ys, double world_size, int sdf_mode,
                                      py::array_t<double> tx, py::array_t<double> ty,
                                      py::array_t<double> coeffs, int kx, int ky) {
  if (sdf_mode == 1) {
    return trajopt::GridSDF::from_bicubic(vec1d(tx), vec1d(ty), vec1d(coeffs), kx, ky, world_size);
  }
  auto v = vertex.unchecked<2>();
  const int n_rows = static_cast<int>(v.shape(0));
  const int n_cols = static_cast<int>(v.shape(1));
  std::vector<double> flat(static_cast<size_t>(n_rows * n_cols));
  for (int i = 0; i < n_rows; ++i)
    for (int j = 0; j < n_cols; ++j) flat[static_cast<size_t>(i * n_cols + j)] = v(i, j);
  return trajopt::GridSDF::from_bilinear(flat, n_rows, n_cols, vec1d(xs), vec1d(ys), world_size);
}

PYBIND11_MODULE(trajopt_grad_hess, m) {
  m.doc() = "Fast analytical grad/Hess for spline trajectories (aligned with grad_hess ana)";

  m.def(
      "grad_hess_velocity",
      [](py::array_t<double> cg, py::array_t<double> cd, int k_sp, int n_cp_sp, int k_tmp,
         int n_cp_tmp, double duration, const std::string& reparam, py::array_t<double> t_nodes,
         double v_min, double v_max, double vel_beta, double eps) {
        auto [g, H] = trajopt::grad_hess_velocity(
            vec1d(cg), vec1d(cd), k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, vec1d(t_nodes),
            trajopt::reparam_from_string(reparam.c_str()), v_min, v_max, vel_beta, eps);
        return to_arrays(g, H, 2 * n_cp_sp + n_cp_tmp);
      },
      py::arg("cg"), py::arg("cd"), py::arg("k_sp"), py::arg("n_cp_sp"), py::arg("k_tmp"),
      py::arg("n_cp_tmp"), py::arg("duration"), py::arg("reparam"), py::arg("t_nodes"),
      py::arg("v_min"), py::arg("v_max"), py::arg("vel_beta"), py::arg("eps") = 1e-12);

  m.def(
      "energy_velocity",
      [](py::array_t<double> cg, py::array_t<double> cd, int k_sp, int n_cp_sp, int k_tmp,
         int n_cp_tmp, double duration, const std::string& reparam, py::array_t<double> t_nodes,
         double v_min, double v_max, double vel_beta, double eps) {
        return trajopt::energy_velocity(
            vec1d(cg), vec1d(cd), k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, vec1d(t_nodes),
            trajopt::reparam_from_string(reparam.c_str()), v_min, v_max, vel_beta, eps);
      },
      py::arg("cg"), py::arg("cd"), py::arg("k_sp"), py::arg("n_cp_sp"), py::arg("k_tmp"),
      py::arg("n_cp_tmp"), py::arg("duration"), py::arg("reparam"), py::arg("t_nodes"),
      py::arg("v_min"), py::arg("v_max"), py::arg("vel_beta"), py::arg("eps") = 1e-12);

  m.def(
      "grad_hess_length",
      [](py::array_t<double> cg, int k_sp, int n_cp_sp, int n_cd_pad, py::array_t<double> s_nodes) {
        auto [g, H] =
            trajopt::grad_hess_length(vec1d(cg), k_sp, n_cp_sp, n_cd_pad, vec1d(s_nodes));
        return to_arrays(g, H, 2 * n_cp_sp + n_cd_pad);
      },
      py::arg("cg"), py::arg("k_sp"), py::arg("n_cp_sp"), py::arg("n_cd_pad"), py::arg("s_nodes"));

  m.def(
      "energy_length",
      [](py::array_t<double> cg, int k_sp, int n_cp_sp, py::array_t<double> s_nodes) {
        return trajopt::energy_length(vec1d(cg), k_sp, n_cp_sp, vec1d(s_nodes));
      },
      py::arg("cg"), py::arg("k_sp"), py::arg("n_cp_sp"), py::arg("s_nodes"));

  m.def(
      "grad_hess_target",
      [](py::array_t<double> cg, int k_sp, int n_cp_sp, int n_cd_pad, double pstar_x, double pstar_y) {
        auto [g, H] = trajopt::grad_hess_target(vec1d(cg), k_sp, n_cp_sp, n_cd_pad, pstar_x, pstar_y);
        return to_arrays(g, H, 2 * n_cp_sp + n_cd_pad);
      },
      py::arg("cg"), py::arg("k_sp"), py::arg("n_cp_sp"), py::arg("n_cd_pad"), py::arg("pstar_x"),
      py::arg("pstar_y"));

  m.def(
      "sdf_eval",
      [](double x, double y, py::array_t<double> vertex, py::array_t<double> xs, py::array_t<double> ys,
         double world_size, int sdf_mode, py::array_t<double> tx, py::array_t<double> ty,
         py::array_t<double> coeffs, int kx, int ky) {
        const auto sdf =
            make_grid_sdf(vertex, xs, ys, world_size, sdf_mode, tx, ty, coeffs, kx, ky);
        double d = 0, hxx = 0, hxy = 0, hyy = 0;
        trajopt::Vec2 g;
        sdf.eval({x, y}, d, g, hxx, hxy, hyy);
        return py::make_tuple(d, g.x, g.y, hxx, hxy, hyy);
      },
      py::arg("x"), py::arg("y"), py::arg("vertex"), py::arg("xs"), py::arg("ys"),
      py::arg("world_size"), py::arg("sdf_mode") = 0, py::arg("tx") = py::array_t<double>(),
      py::arg("ty") = py::array_t<double>(), py::arg("coeffs") = py::array_t<double>(),
      py::arg("kx") = 3, py::arg("ky") = 3);

  m.def(
      "grad_hess_wall",
      [](py::array_t<double> cg, int k_sp, int n_cp_sp, int n_cd_pad, py::array_t<double> vertex,
         py::array_t<double> xs, py::array_t<double> ys, double world_size, double d_wall,
         double wall_x0, int wall_n_samples, int sdf_mode, py::array_t<double> tx,
         py::array_t<double> ty, py::array_t<double> coeffs, int kx, int ky) {
        const auto sdf =
            make_grid_sdf(vertex, xs, ys, world_size, sdf_mode, tx, ty, coeffs, kx, ky);
        auto [g, H] = trajopt::grad_hess_wall(vec1d(cg), k_sp, n_cp_sp, n_cd_pad, sdf, d_wall,
                                              wall_x0, wall_n_samples);
        return to_arrays(g, H, 2 * n_cp_sp + n_cd_pad);
      },
      py::arg("cg"), py::arg("k_sp"), py::arg("n_cp_sp"), py::arg("n_cd_pad"), py::arg("vertex"),
      py::arg("xs"), py::arg("ys"), py::arg("world_size"), py::arg("d_wall"), py::arg("wall_x0"),
      py::arg("wall_n_samples"), py::arg("sdf_mode") = 0, py::arg("tx") = py::array_t<double>(),
      py::arg("ty") = py::array_t<double>(), py::arg("coeffs") = py::array_t<double>(),
      py::arg("kx") = 3, py::arg("ky") = 3);

  m.def(
      "grad_hess_collision",
      [](py::array_t<double> cg_a, py::array_t<double> cd_a, int k_sp_a, int n_cp_sp_a, int k_tmp_a,
         int n_cp_tmp_a, double duration_a, const std::string& reparam_a, py::array_t<double> cg_b,
         py::array_t<double> cd_b, int k_sp_b, int n_cp_sp_b, int k_tmp_b, int n_cp_tmp_b,
         double duration_b, const std::string& reparam_b, py::array_t<double> t_nodes, double tau,
         double beta) {
        auto [g, H] = trajopt::grad_hess_collision(
            vec1d(cg_a), vec1d(cd_a), k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a,
            trajopt::reparam_from_string(reparam_a.c_str()), vec1d(cg_b), vec1d(cd_b), k_sp_b,
            n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b,
            trajopt::reparam_from_string(reparam_b.c_str()), vec1d(t_nodes), tau, beta);
        const int n = 2 * n_cp_sp_a + n_cp_tmp_a + 2 * n_cp_sp_b + n_cp_tmp_b;
        return to_arrays(g, H, n);
      },
      py::arg("cg_a"), py::arg("cd_a"), py::arg("k_sp_a"), py::arg("n_cp_sp_a"), py::arg("k_tmp_a"),
      py::arg("n_cp_tmp_a"), py::arg("duration_a"), py::arg("reparam_a"), py::arg("cg_b"),
      py::arg("cd_b"), py::arg("k_sp_b"), py::arg("n_cp_sp_b"), py::arg("k_tmp_b"),
      py::arg("n_cp_tmp_b"), py::arg("duration_b"), py::arg("reparam_b"), py::arg("t_nodes"),
      py::arg("tau"), py::arg("beta"));

  m.def(
      "grad_hess_attraction",
      [](py::array_t<double> cg_a, py::array_t<double> cd_a, int k_sp_a, int n_cp_sp_a, int k_tmp_a,
         int n_cp_tmp_a, double duration_a, const std::string& reparam_a, py::array_t<double> cg_b,
         py::array_t<double> cd_b, int k_sp_b, int n_cp_sp_b, int k_tmp_b, int n_cp_tmp_b,
         double duration_b, const std::string& reparam_b, py::array_t<double> t_nodes, double sigma,
         double beta) {
        auto [g, H] = trajopt::grad_hess_attraction(
            vec1d(cg_a), vec1d(cd_a), k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a,
            trajopt::reparam_from_string(reparam_a.c_str()), vec1d(cg_b), vec1d(cd_b), k_sp_b,
            n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b,
            trajopt::reparam_from_string(reparam_b.c_str()), vec1d(t_nodes), sigma, beta);
        const int n = 2 * n_cp_sp_a + n_cp_tmp_a + 2 * n_cp_sp_b + n_cp_tmp_b;
        return to_arrays(g, H, n);
      },
      py::arg("cg_a"), py::arg("cd_a"), py::arg("k_sp_a"), py::arg("n_cp_sp_a"), py::arg("k_tmp_a"),
      py::arg("n_cp_tmp_a"), py::arg("duration_a"), py::arg("reparam_a"), py::arg("cg_b"),
      py::arg("cd_b"), py::arg("k_sp_b"), py::arg("n_cp_sp_b"), py::arg("k_tmp_b"),
      py::arg("n_cp_tmp_b"), py::arg("duration_b"), py::arg("reparam_b"), py::arg("t_nodes"),
      py::arg("sigma"), py::arg("beta"));

  m.def(
      "grad_hess_cd_penalty",
      [](py::array_t<double> cd, int n_cg, double box_weight, double mono_weight) {
        auto [g, H] = trajopt::grad_hess_cd_penalty(vec1d(cd), n_cg, box_weight, mono_weight);
        const int n = n_cg + static_cast<int>(cd.size());
        return to_arrays(g, H, n);
      },
      py::arg("cd"), py::arg("n_cg"), py::arg("box_weight"), py::arg("mono_weight"));

  m.def(
      "energy_cd_penalty",
      [](py::array_t<double> cd, double box_weight, double mono_weight) {
        return trajopt::energy_cd_penalty(vec1d(cd), box_weight, mono_weight);
      },
      py::arg("cd"), py::arg("box_weight"), py::arg("mono_weight"));
}
