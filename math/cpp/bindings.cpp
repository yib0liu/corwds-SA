#include <cstring>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "grad_hess_core.h"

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

PYBIND11_MODULE(trajopt_grad_hess, m) {
  m.doc() = "Fast analytical grad/Hess for spline trajectories";

  m.def(
      "analytic_grad_hess_full",
      [](py::array_t<double> cg, py::array_t<double> cd, int k_sp, int n_cp_sp, int k_tmp,
         int n_cp_tmp, double duration, const std::string& reparam, py::array_t<double> t_nodes,
         py::array_t<double> s_nodes, double pstar_x, double pstar_y, double wall_x, double d_wall,
         double wall_x0, double v_target, py::array_t<double> cg_other, py::array_t<double> cd_other,
         const std::string& reparam_other, py::array_t<double> t_coll, py::array_t<double> t_attr,
         double coll_tau, double pair_beta, double attr_sigma, py::array_t<double> weights) {
        auto w_v = weights.unchecked<1>();
        std::vector<double> w(6);
        for (py::ssize_t i = 0; i < std::min<py::ssize_t>(6, w_v.shape(0)); ++i)
          w[static_cast<size_t>(i)] = w_v(i);
        auto [g, H] = trajopt::analytic_grad_hess_full(
            vec1d(cg), vec1d(cd), k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration,
            trajopt::reparam_from_string(reparam.c_str()), vec1d(t_nodes), vec1d(s_nodes), pstar_x,
            pstar_y, wall_x, d_wall, wall_x0, v_target, vec1d(cg_other), vec1d(cd_other),
            trajopt::reparam_from_string(reparam_other.c_str()), vec1d(t_coll), vec1d(t_attr),
            coll_tau, pair_beta, attr_sigma, w);
        return to_arrays(g, H, 2 * n_cp_sp + n_cp_tmp);
      },
      py::arg("cg"), py::arg("cd"), py::arg("k_sp"), py::arg("n_cp_sp"), py::arg("k_tmp"),
      py::arg("n_cp_tmp"), py::arg("duration"), py::arg("reparam"), py::arg("t_nodes"),
      py::arg("s_nodes"), py::arg("pstar_x"), py::arg("pstar_y"), py::arg("wall_x"),
      py::arg("d_wall"), py::arg("wall_x0"), py::arg("v_target"), py::arg("cg_other"),
      py::arg("cd_other"), py::arg("reparam_other"), py::arg("t_coll"), py::arg("t_attr"),
      py::arg("coll_tau"), py::arg("pair_beta"), py::arg("attr_sigma"), py::arg("weights"));

  m.def(
      "grad_hess_velocity",
      [](py::array_t<double> cg, py::array_t<double> cd, int k_sp, int n_cp_sp, int k_tmp,
         int n_cp_tmp, double duration, const std::string& reparam, py::array_t<double> t_nodes,
         double v_target, double eps) {
        auto [g, H] = trajopt::grad_hess_velocity(
            vec1d(cg), vec1d(cd), k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, vec1d(t_nodes),
            trajopt::reparam_from_string(reparam.c_str()), v_target, eps);
        return to_arrays(g, H, 2 * n_cp_sp + n_cp_tmp);
      },
      py::arg("cg"), py::arg("cd"), py::arg("k_sp"), py::arg("n_cp_sp"), py::arg("k_tmp"),
      py::arg("n_cp_tmp"), py::arg("duration"), py::arg("reparam"), py::arg("t_nodes"),
      py::arg("v_target") = 1.0, py::arg("eps") = 1e-12);

  m.def(
      "grad_hess_length",
      [](py::array_t<double> cg, int k_sp, int n_cp_sp, int n_cd_pad, py::array_t<double> s_nodes) {
        auto [g, H] =
            trajopt::grad_hess_length(vec1d(cg), k_sp, n_cp_sp, n_cd_pad, vec1d(s_nodes));
        return to_arrays(g, H, 2 * n_cp_sp + n_cd_pad);
      },
      py::arg("cg"), py::arg("k_sp"), py::arg("n_cp_sp"), py::arg("n_cd_pad"), py::arg("s_nodes"));

  m.def(
      "grad_hess_target",
      [](py::array_t<double> cg, int k_sp, int n_cp_sp, int n_cd_pad, double pstar_x, double pstar_y) {
        auto [g, H] = trajopt::grad_hess_target(vec1d(cg), k_sp, n_cp_sp, n_cd_pad, pstar_x, pstar_y);
        return to_arrays(g, H, 2 * n_cp_sp + n_cd_pad);
      },
      py::arg("cg"), py::arg("k_sp"), py::arg("n_cp_sp"), py::arg("n_cd_pad"), py::arg("pstar_x"),
      py::arg("pstar_y"));

  m.def(
      "grad_hess_wall",
      [](py::array_t<double> cg, int k_sp, int n_cp_sp, int n_cd_pad, py::array_t<double> s_nodes,
         double wall_x, double d_wall, double wall_x0) {
        auto [g, H] = trajopt::grad_hess_wall_halfplane(vec1d(cg), k_sp, n_cp_sp, n_cd_pad,
                                                        vec1d(s_nodes), wall_x, d_wall, wall_x0);
        return to_arrays(g, H, 2 * n_cp_sp + n_cd_pad);
      },
      py::arg("cg"), py::arg("k_sp"), py::arg("n_cp_sp"), py::arg("n_cd_pad"), py::arg("s_nodes"),
      py::arg("wall_x"), py::arg("d_wall"), py::arg("wall_x0"));

  m.def(
      "grad_hess_collision_pair",
      [](py::array_t<double> cg, py::array_t<double> cd, int k_sp, int n_cp_sp, int k_tmp,
         int n_cp_tmp, double duration, const std::string& reparam, py::array_t<double> t_nodes,
         py::array_t<double> p_l_flat, double tau, double beta) {
        auto [g, H] = trajopt::grad_hess_collision_pair(
            vec1d(cg), vec1d(cd), k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration,
            trajopt::reparam_from_string(reparam.c_str()), vec1d(t_nodes), vec1d(p_l_flat), tau,
            beta);
        return to_arrays(g, H, 2 * n_cp_sp + n_cp_tmp);
      },
      py::arg("cg"), py::arg("cd"), py::arg("k_sp"), py::arg("n_cp_sp"), py::arg("k_tmp"),
      py::arg("n_cp_tmp"), py::arg("duration"), py::arg("reparam"), py::arg("t_nodes"),
      py::arg("p_l_flat"), py::arg("tau"), py::arg("beta"));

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
      "grad_hess_attraction_pair",
      [](py::array_t<double> cg, py::array_t<double> cd, int k_sp, int n_cp_sp, int k_tmp,
         int n_cp_tmp, double duration, const std::string& reparam, py::array_t<double> t_nodes,
         py::array_t<double> p_l_flat, double sigma, double beta) {
        auto [g, H] = trajopt::grad_hess_attraction_pair(
            vec1d(cg), vec1d(cd), k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration,
            trajopt::reparam_from_string(reparam.c_str()), vec1d(t_nodes), vec1d(p_l_flat), sigma,
            beta);
        return to_arrays(g, H, 2 * n_cp_sp + n_cp_tmp);
      },
      py::arg("cg"), py::arg("cd"), py::arg("k_sp"), py::arg("n_cp_sp"), py::arg("k_tmp"),
      py::arg("n_cp_tmp"), py::arg("duration"), py::arg("reparam"), py::arg("t_nodes"),
      py::arg("p_l_flat"), py::arg("sigma"), py::arg("beta"));

  m.def(
      "energy_full",
      [](py::array_t<double> cg, py::array_t<double> cd, int k_sp, int n_cp_sp, int k_tmp,
         int n_cp_tmp, double duration, const std::string& reparam, py::array_t<double> t_nodes,
         py::array_t<double> s_nodes, double pstar_x, double pstar_y, double wall_x, double d_wall,
         double wall_x0, double v_target, py::array_t<double> cg_other, py::array_t<double> cd_other,
         const std::string& reparam_other, py::array_t<double> t_coll, py::array_t<double> t_attr,
         double coll_tau, double pair_beta, double attr_sigma, py::array_t<double> weights,
         double eps) {
        auto w_v = weights.unchecked<1>();
        std::vector<double> w(6);
        for (py::ssize_t i = 0; i < std::min<py::ssize_t>(6, w_v.shape(0)); ++i)
          w[static_cast<size_t>(i)] = w_v(i);
        return trajopt::energy_full(
            vec1d(cg), vec1d(cd), k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration,
            trajopt::reparam_from_string(reparam.c_str()), vec1d(t_nodes), vec1d(s_nodes), pstar_x,
            pstar_y, wall_x, d_wall, wall_x0, v_target, vec1d(cg_other), vec1d(cd_other),
            trajopt::reparam_from_string(reparam_other.c_str()), vec1d(t_coll), vec1d(t_attr),
            coll_tau, pair_beta, attr_sigma, w, eps);
      },
      py::arg("cg"), py::arg("cd"), py::arg("k_sp"), py::arg("n_cp_sp"), py::arg("k_tmp"),
      py::arg("n_cp_tmp"), py::arg("duration"), py::arg("reparam"), py::arg("t_nodes"),
      py::arg("s_nodes"), py::arg("pstar_x"), py::arg("pstar_y"), py::arg("wall_x"),
      py::arg("d_wall"), py::arg("wall_x0"), py::arg("v_target"), py::arg("cg_other"),
      py::arg("cd_other"), py::arg("reparam_other"), py::arg("t_coll"), py::arg("t_attr"),
      py::arg("coll_tau"), py::arg("pair_beta"), py::arg("attr_sigma"), py::arg("weights"),
      py::arg("eps") = 1e-12);
}
