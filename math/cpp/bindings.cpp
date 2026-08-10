#include <cmath>
#include <cstring>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "grad_hess_core.h"
#include "grid_sdf.h"

namespace py = pybind11;
using AttrTup = std::tuple<std::vector<int>, double, double, int>;

static std::vector<double> vec1d(py::array_t<double> arr) {
  auto v = arr.unchecked<1>();
  std::vector<double> out(static_cast<size_t>(v.shape(0)));
  for (py::ssize_t i = 0; i < v.shape(0); ++i) out[static_cast<size_t>(i)] = v(i);
  return out;
}

static py::array_t<double> to_vec(const std::vector<double>& v) {
  py::array_t<double> a(static_cast<py::ssize_t>(v.size()));
  std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(double));
  return a;
}

static trajopt::GridSDF make_sdf(py::array_t<double> vertex, py::array_t<double> xs, py::array_t<double> ys,
                                 double world_size, int sdf_mode, py::array_t<double> tx,
                                 py::array_t<double> ty, py::array_t<double> coeffs, int kx, int ky) {
  if (sdf_mode == 1)
    return trajopt::GridSDF::from_bicubic(vec1d(tx), vec1d(ty), vec1d(coeffs), kx, ky, world_size);
  auto v = vertex.unchecked<2>();
  const int nr = static_cast<int>(v.shape(0)), nc = static_cast<int>(v.shape(1));
  std::vector<double> flat(static_cast<size_t>(nr * nc));
  for (int i = 0; i < nr; ++i)
    for (int j = 0; j < nc; ++j) flat[static_cast<size_t>(i * nc + j)] = v(i, j);
  return trajopt::GridSDF::from_bilinear(flat, nr, nc, vec1d(xs), vec1d(ys), world_size);
}

static std::vector<trajopt::AttrConstraint> unpack_attrs(const std::vector<AttrTup>& attrs) {
  std::vector<trajopt::AttrConstraint> out;
  out.reserve(attrs.size());
  for (auto& t : attrs)
    out.push_back({std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t)});
  return out;
}

/**
 * Reuse a persistent GridSDF when `sdf_obj` is a bound trajopt.GridSDF (no copy);
 * otherwise build one into `fallback` from the raw arrays (legacy call path).
 */
static const trajopt::GridSDF* resolve_sdf(const py::object& sdf_obj, trajopt::GridSDF& fallback,
                                           py::array_t<double> vertex, py::array_t<double> xs,
                                           py::array_t<double> ys, double world_size, int sdf_mode,
                                           py::array_t<double> tx, py::array_t<double> ty,
                                           py::array_t<double> coeffs, int kx, int ky) {
  if (!sdf_obj.is_none()) return sdf_obj.cast<trajopt::GridSDF*>();
  fallback = make_sdf(vertex, xs, ys, world_size, sdf_mode, tx, ty, coeffs, kx, ky);
  return &fallback;
}

// Args shared by energy/grad/hess_full.
#define FULL_ARGS                                                                                      \
  py::arg("cgs"), py::arg("cds"), py::arg("k_sp"), py::arg("k_tmp"), py::arg("duration"),              \
      py::arg("reparam"), py::arg("p_stars_xy"), py::arg("t_nodes"), py::arg("s_len"), py::arg("vertex"), \
      py::arg("xs"), py::arg("ys"), py::arg("world_size"), py::arg("d_wall"), py::arg("wall_x0"),       \
      py::arg("wall_n_samples"), py::arg("v_min"), py::arg("v_max"), py::arg("vel_beta"), py::arg("eps"), \
      py::arg("t_coll"), py::arg("attrs"), py::arg("coll_tau"), py::arg("pair_beta"),                   \
      py::arg("attr_sigma"), py::arg("weights"), py::arg("cd_box_clog"), py::arg("cd_box_x0"),          \
      py::arg("coll_groups"), py::arg("coll_clog") = false,                                            \
      py::arg("sdf_mode") = 0,                                                                         \
      py::arg("tx") = py::array_t<double>(), py::arg("ty") = py::array_t<double>(),                     \
      py::arg("coeffs") = py::array_t<double>(), py::arg("kx") = 3, py::arg("ky") = 3,                 \
      py::arg("sdf_obj") = py::none()

PYBIND11_MODULE(trajopt_grad_hess, m) {
  m.doc() = "energy_full / grad_full / hess_full (mirrors grad_hess ana full)";

  // Persistent SDF: build once in Python, pass as `sdf_obj` to skip per-call rebuild/copy.
  py::class_<trajopt::GridSDF>(m, "GridSDF");
  m.def(
      "make_grid_sdf",
      [](py::array_t<double> vertex, py::array_t<double> xs, py::array_t<double> ys, double world_size,
         int sdf_mode, py::array_t<double> tx, py::array_t<double> ty, py::array_t<double> coeffs, int kx,
         int ky) { return make_sdf(vertex, xs, ys, world_size, sdf_mode, tx, ty, coeffs, kx, ky); },
      py::arg("vertex"), py::arg("xs"), py::arg("ys"), py::arg("world_size"), py::arg("sdf_mode") = 0,
      py::arg("tx") = py::array_t<double>(), py::arg("ty") = py::array_t<double>(),
      py::arg("coeffs") = py::array_t<double>(), py::arg("kx") = 3, py::arg("ky") = 3);

  auto pack = [](const std::vector<py::array_t<double>>& cgs, const std::vector<py::array_t<double>>& cds,
                 int k_sp, int k_tmp, double duration, const std::string& reparam,
                 py::array_t<double> p_stars_xy, py::array_t<double> t_nodes, py::array_t<double> s_len,
                 py::array_t<double> vertex, py::array_t<double> xs, py::array_t<double> ys, double world_size,
                 double d_wall, double wall_x0, int wall_n, double v_min, double v_max, double vel_beta,
                 double eps, py::array_t<double> t_coll, const std::vector<AttrTup>& attrs, double coll_tau,
                 double pair_beta, double attr_sigma, const std::vector<double>& weights, bool cd_box_clog,
                 double cd_box_x0, const std::vector<std::vector<int>>& coll_groups, bool coll_clog,
                 int sdf_mode, py::array_t<double> tx, py::array_t<double> ty, py::array_t<double> coeffs,
                 int kx, int ky, py::object sdf_obj, auto&& fn) {
    std::vector<std::vector<double>> cg_v, cd_v;
    for (auto& a : cgs) cg_v.push_back(vec1d(a));
    for (auto& a : cds) cd_v.push_back(vec1d(a));
    trajopt::GridSDF sdf_local;
    const trajopt::GridSDF* sdf =
        resolve_sdf(sdf_obj, sdf_local, vertex, xs, ys, world_size, sdf_mode, tx, ty, coeffs, kx, ky);
    return fn(cg_v, cd_v, k_sp, k_tmp, duration, trajopt::reparam_from_string(reparam.c_str()),
              vec1d(p_stars_xy), vec1d(t_nodes), vec1d(s_len), *sdf, d_wall, wall_x0, wall_n, v_min, v_max,
              vel_beta, eps, vec1d(t_coll), unpack_attrs(attrs), coll_tau, pair_beta, attr_sigma, weights,
              cd_box_clog, cd_box_x0, coll_groups, coll_clog);
  };

  m.def(
      "energy_full",
      [=](const std::vector<py::array_t<double>>& cgs, const std::vector<py::array_t<double>>& cds, int k_sp,
          int k_tmp, double duration, const std::string& reparam, py::array_t<double> pxy,
          py::array_t<double> t, py::array_t<double> s, py::array_t<double> vertex, py::array_t<double> xs,
          py::array_t<double> ys, double world_size, double d_wall, double wall_x0, int wall_n, double v_min,
          double v_max, double vel_beta, double eps, py::array_t<double> t_coll,
          const std::vector<AttrTup>& attrs, double coll_tau, double pair_beta, double attr_sigma,
          const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
          const std::vector<std::vector<int>>& coll_groups, bool coll_clog, int sdf_mode,
          py::array_t<double> tx, py::array_t<double> ty, py::array_t<double> coeffs, int kx, int ky,
          py::object sdf_obj) {
        return pack(cgs, cds, k_sp, k_tmp, duration, reparam, pxy, t, s, vertex, xs, ys, world_size, d_wall,
                    wall_x0, wall_n, v_min, v_max, vel_beta, eps, t_coll, attrs, coll_tau, pair_beta,
                    attr_sigma, weights, cd_box_clog, cd_box_x0, coll_groups, coll_clog, sdf_mode, tx, ty,
                    coeffs, kx, ky, sdf_obj, trajopt::energy_full);
      },
      FULL_ARGS);

  m.def(
      "grad_full",
      [=](const std::vector<py::array_t<double>>& cgs, const std::vector<py::array_t<double>>& cds, int k_sp,
          int k_tmp, double duration, const std::string& reparam, py::array_t<double> pxy,
          py::array_t<double> t, py::array_t<double> s, py::array_t<double> vertex, py::array_t<double> xs,
          py::array_t<double> ys, double world_size, double d_wall, double wall_x0, int wall_n, double v_min,
          double v_max, double vel_beta, double eps, py::array_t<double> t_coll,
          const std::vector<AttrTup>& attrs, double coll_tau, double pair_beta, double attr_sigma,
          const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
          const std::vector<std::vector<int>>& coll_groups, bool coll_clog, int sdf_mode,
          py::array_t<double> tx, py::array_t<double> ty, py::array_t<double> coeffs, int kx, int ky,
          py::object sdf_obj) {
        return to_vec(pack(cgs, cds, k_sp, k_tmp, duration, reparam, pxy, t, s, vertex, xs, ys, world_size,
                           d_wall, wall_x0, wall_n, v_min, v_max, vel_beta, eps, t_coll, attrs, coll_tau,
                           pair_beta, attr_sigma, weights, cd_box_clog, cd_box_x0, coll_groups, coll_clog,
                           sdf_mode, tx, ty, coeffs, kx, ky, sdf_obj, trajopt::grad_full));
      },
      FULL_ARGS);

  m.def(
      "hess_full",
      [=](const std::vector<py::array_t<double>>& cgs, const std::vector<py::array_t<double>>& cds, int k_sp,
          int k_tmp, double duration, const std::string& reparam, py::array_t<double> pxy,
          py::array_t<double> t, py::array_t<double> s, py::array_t<double> vertex, py::array_t<double> xs,
          py::array_t<double> ys, double world_size, double d_wall, double wall_x0, int wall_n, double v_min,
          double v_max, double vel_beta, double eps, py::array_t<double> t_coll,
          const std::vector<AttrTup>& attrs, double coll_tau, double pair_beta, double attr_sigma,
          const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
          const std::vector<std::vector<int>>& coll_groups, bool coll_clog, int sdf_mode,
          py::array_t<double> tx, py::array_t<double> ty, py::array_t<double> coeffs, int kx, int ky,
          py::object sdf_obj) {
        auto H = pack(cgs, cds, k_sp, k_tmp, duration, reparam, pxy, t, s, vertex, xs, ys, world_size, d_wall,
                      wall_x0, wall_n, v_min, v_max, vel_beta, eps, t_coll, attrs, coll_tau, pair_beta,
                      attr_sigma, weights, cd_box_clog, cd_box_x0, coll_groups, coll_clog, sdf_mode, tx, ty,
                      coeffs, kx, ky, sdf_obj, trajopt::hess_full);
        const int n = static_cast<int>(std::sqrt(static_cast<double>(H.size())));
        py::array_t<double> a({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(n)});
        std::memcpy(a.mutable_data(), H.data(), H.size() * sizeof(double));
        return a;
      },
      FULL_ARGS);

  auto pack_free = [](const std::vector<py::array_t<double>>& cgs, const std::vector<py::array_t<double>>& cds,
                      int k_sp, int k_tmp, double duration, const std::string& reparam,
                      py::array_t<double> p_stars_xy, py::array_t<double> t_nodes, py::array_t<double> s_len,
                      py::array_t<double> vertex, py::array_t<double> xs, py::array_t<double> ys,
                      double world_size, double d_wall, double wall_x0, int wall_n, double v_min, double v_max,
                      double vel_beta, double eps, py::array_t<double> t_coll,
                      const std::vector<AttrTup>& attrs, double coll_tau, double pair_beta, double attr_sigma,
                      const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
                      const std::vector<std::vector<int>>& coll_groups, const std::vector<int>& free_agents,
                      bool coll_clog, int sdf_mode, py::array_t<double> tx, py::array_t<double> ty,
                      py::array_t<double> coeffs, int kx, int ky, py::object sdf_obj, auto&& fn) {
    std::vector<std::vector<double>> cg_v, cd_v;
    for (auto& a : cgs) cg_v.push_back(vec1d(a));
    for (auto& a : cds) cd_v.push_back(vec1d(a));
    trajopt::GridSDF sdf_local;
    const trajopt::GridSDF* sdf =
        resolve_sdf(sdf_obj, sdf_local, vertex, xs, ys, world_size, sdf_mode, tx, ty, coeffs, kx, ky);
    return fn(cg_v, cd_v, k_sp, k_tmp, duration, trajopt::reparam_from_string(reparam.c_str()),
              vec1d(p_stars_xy), vec1d(t_nodes), vec1d(s_len), *sdf, d_wall, wall_x0, wall_n, v_min, v_max,
              vel_beta, eps, vec1d(t_coll), unpack_attrs(attrs), coll_tau, pair_beta, attr_sigma, weights,
              cd_box_clog, cd_box_x0, coll_groups, free_agents, coll_clog);
  };

  m.def(
      "energy_free",
      [=](const std::vector<py::array_t<double>>& cgs, const std::vector<py::array_t<double>>& cds, int k_sp,
          int k_tmp, double duration, const std::string& reparam, py::array_t<double> pxy,
          py::array_t<double> t, py::array_t<double> s, py::array_t<double> vertex, py::array_t<double> xs,
          py::array_t<double> ys, double world_size, double d_wall, double wall_x0, int wall_n, double v_min,
          double v_max, double vel_beta, double eps, py::array_t<double> t_coll,
          const std::vector<AttrTup>& attrs, double coll_tau, double pair_beta, double attr_sigma,
          const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
          const std::vector<std::vector<int>>& coll_groups, bool coll_clog, int sdf_mode,
          py::array_t<double> tx, py::array_t<double> ty, py::array_t<double> coeffs, int kx, int ky,
          py::object sdf_obj, const std::vector<int>& free_agents) {
        return pack_free(cgs, cds, k_sp, k_tmp, duration, reparam, pxy, t, s, vertex, xs, ys, world_size,
                         d_wall, wall_x0, wall_n, v_min, v_max, vel_beta, eps, t_coll, attrs, coll_tau,
                         pair_beta, attr_sigma, weights, cd_box_clog, cd_box_x0, coll_groups, free_agents,
                         coll_clog, sdf_mode, tx, ty, coeffs, kx, ky, sdf_obj, trajopt::energy_free);
      },
      FULL_ARGS, py::arg("free_agents"));

  m.def(
      "grad_free",
      [=](const std::vector<py::array_t<double>>& cgs, const std::vector<py::array_t<double>>& cds, int k_sp,
          int k_tmp, double duration, const std::string& reparam, py::array_t<double> pxy,
          py::array_t<double> t, py::array_t<double> s, py::array_t<double> vertex, py::array_t<double> xs,
          py::array_t<double> ys, double world_size, double d_wall, double wall_x0, int wall_n, double v_min,
          double v_max, double vel_beta, double eps, py::array_t<double> t_coll,
          const std::vector<AttrTup>& attrs, double coll_tau, double pair_beta, double attr_sigma,
          const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
          const std::vector<std::vector<int>>& coll_groups, bool coll_clog, int sdf_mode,
          py::array_t<double> tx, py::array_t<double> ty, py::array_t<double> coeffs, int kx, int ky,
          py::object sdf_obj, const std::vector<int>& free_agents) {
        return to_vec(pack_free(cgs, cds, k_sp, k_tmp, duration, reparam, pxy, t, s, vertex, xs, ys, world_size,
                                d_wall, wall_x0, wall_n, v_min, v_max, vel_beta, eps, t_coll, attrs, coll_tau,
                                pair_beta, attr_sigma, weights, cd_box_clog, cd_box_x0, coll_groups,
                                free_agents, coll_clog, sdf_mode, tx, ty, coeffs, kx, ky, sdf_obj,
                                trajopt::grad_free));
      },
      FULL_ARGS, py::arg("free_agents"));

  m.def(
      "hess_free",
      [=](const std::vector<py::array_t<double>>& cgs, const std::vector<py::array_t<double>>& cds, int k_sp,
          int k_tmp, double duration, const std::string& reparam, py::array_t<double> pxy,
          py::array_t<double> t, py::array_t<double> s, py::array_t<double> vertex, py::array_t<double> xs,
          py::array_t<double> ys, double world_size, double d_wall, double wall_x0, int wall_n, double v_min,
          double v_max, double vel_beta, double eps, py::array_t<double> t_coll,
          const std::vector<AttrTup>& attrs, double coll_tau, double pair_beta, double attr_sigma,
          const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
          const std::vector<std::vector<int>>& coll_groups, bool coll_clog, int sdf_mode,
          py::array_t<double> tx, py::array_t<double> ty, py::array_t<double> coeffs, int kx, int ky,
          py::object sdf_obj, const std::vector<int>& free_agents) {
        auto H = pack_free(cgs, cds, k_sp, k_tmp, duration, reparam, pxy, t, s, vertex, xs, ys, world_size,
                           d_wall, wall_x0, wall_n, v_min, v_max, vel_beta, eps, t_coll, attrs, coll_tau,
                           pair_beta, attr_sigma, weights, cd_box_clog, cd_box_x0, coll_groups, free_agents,
                           coll_clog, sdf_mode, tx, ty, coeffs, kx, ky, sdf_obj, trajopt::hess_free);
        const int n = static_cast<int>(std::sqrt(static_cast<double>(H.size())));
        py::array_t<double> a({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(n)});
        std::memcpy(a.mutable_data(), H.data(), H.size() * sizeof(double));
        return a;
      },
      FULL_ARGS, py::arg("free_agents"));

  m.def(
      "hess_free_coo",
      [=](const std::vector<py::array_t<double>>& cgs, const std::vector<py::array_t<double>>& cds, int k_sp,
          int k_tmp, double duration, const std::string& reparam, py::array_t<double> pxy,
          py::array_t<double> t, py::array_t<double> s, py::array_t<double> vertex, py::array_t<double> xs,
          py::array_t<double> ys, double world_size, double d_wall, double wall_x0, int wall_n, double v_min,
          double v_max, double vel_beta, double eps, py::array_t<double> t_coll,
          const std::vector<AttrTup>& attrs, double coll_tau, double pair_beta, double attr_sigma,
          const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
          const std::vector<std::vector<int>>& coll_groups, bool coll_clog, int sdf_mode,
          py::array_t<double> tx, py::array_t<double> ty, py::array_t<double> coeffs, int kx, int ky,
          py::object sdf_obj, const std::vector<int>& free_agents) {
        auto T = pack_free(cgs, cds, k_sp, k_tmp, duration, reparam, pxy, t, s, vertex, xs, ys, world_size,
                           d_wall, wall_x0, wall_n, v_min, v_max, vel_beta, eps, t_coll, attrs, coll_tau,
                           pair_beta, attr_sigma, weights, cd_box_clog, cd_box_x0, coll_groups, free_agents,
                           coll_clog, sdf_mode, tx, ty, coeffs, kx, ky, sdf_obj, trajopt::hess_free_coo);
        const auto nnz = static_cast<py::ssize_t>(T.vals.size());
        py::array_t<int> rows(nnz), cols(nnz);
        py::array_t<double> vals(nnz);
        if (nnz > 0) {
          std::memcpy(rows.mutable_data(), T.rows.data(), T.rows.size() * sizeof(int));
          std::memcpy(cols.mutable_data(), T.cols.data(), T.cols.size() * sizeof(int));
          std::memcpy(vals.mutable_data(), T.vals.data(), T.vals.size() * sizeof(double));
        }
        return py::make_tuple(rows, cols, vals, T.n);
      },
      FULL_ARGS, py::arg("free_agents"));

  m.def(
      "max_step_size_wall",
      [](const std::vector<py::array_t<double>>& cgs0, const std::vector<py::array_t<double>>& cgs1, int k_sp,
         py::array_t<double> vertex, py::array_t<double> xs, py::array_t<double> ys, double world_size,
         int wall_n, double dist_tol, int num_checks, int num_iters, int sdf_mode, py::array_t<double> tx,
         py::array_t<double> ty, py::array_t<double> coeffs, int kx, int ky, py::object sdf_obj) {
        std::vector<std::vector<double>> v0, v1;
        for (auto& a : cgs0) v0.push_back(vec1d(a));
        for (auto& a : cgs1) v1.push_back(vec1d(a));
        trajopt::GridSDF sdf_local;
        const trajopt::GridSDF* sdf =
            resolve_sdf(sdf_obj, sdf_local, vertex, xs, ys, world_size, sdf_mode, tx, ty, coeffs, kx, ky);
        return trajopt::max_step_size_wall(v0, v1, k_sp, *sdf, wall_n, dist_tol, num_checks, num_iters);
      },
      py::arg("cgs0"), py::arg("cgs1"), py::arg("k_sp"), py::arg("vertex"), py::arg("xs"), py::arg("ys"),
      py::arg("world_size"), py::arg("wall_n_samples"), py::arg("dist_tol") = 1e-5,
      py::arg("num_checks") = 5, py::arg("num_iters") = 20, py::arg("sdf_mode") = 0,
      py::arg("tx") = py::array_t<double>(), py::arg("ty") = py::array_t<double>(),
      py::arg("coeffs") = py::array_t<double>(), py::arg("kx") = 3, py::arg("ky") = 3,
      py::arg("sdf_obj") = py::none());

  m.def(
      "max_step_size_ccd",
      [](const std::vector<py::array_t<double>>& cgs0, const std::vector<py::array_t<double>>& cds0,
         const std::vector<py::array_t<double>>& cgs1, const std::vector<py::array_t<double>>& cds1,
         int k_sp, int k_tmp, double duration, const std::string& reparam, py::array_t<double> t_coll,
         const std::vector<int>& free_agents, bool do_coll, int wall_n, double dist_tol, int num_checks,
         int num_iters, py::object sdf_obj) {
        std::vector<std::vector<double>> g0, d0v, g1, d1v;
        for (auto& a : cgs0) g0.push_back(vec1d(a));
        for (auto& a : cds0) d0v.push_back(vec1d(a));
        for (auto& a : cgs1) g1.push_back(vec1d(a));
        for (auto& a : cds1) d1v.push_back(vec1d(a));
        const trajopt::GridSDF* sdf = sdf_obj.cast<trajopt::GridSDF*>();
        return trajopt::max_step_size_ccd(g0, d0v, g1, d1v, k_sp, k_tmp, duration,
                                          trajopt::reparam_from_string(reparam.c_str()), *sdf, wall_n,
                                          vec1d(t_coll), free_agents, do_coll, dist_tol, num_checks,
                                          num_iters);
      },
      py::arg("cgs0"), py::arg("cds0"), py::arg("cgs1"), py::arg("cds1"), py::arg("k_sp"),
      py::arg("k_tmp"), py::arg("duration"), py::arg("reparam"), py::arg("t_coll"),
      py::arg("free_agents"), py::arg("do_coll"), py::arg("wall_n_samples"), py::arg("dist_tol") = 1e-5,
      py::arg("num_checks") = 5, py::arg("num_iters") = 20, py::arg("sdf_obj") = py::none());
}
