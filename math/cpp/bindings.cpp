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
  if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(double));
  return a;
}

static py::array_t<int> to_ivec(const std::vector<int>& v) {
  py::array_t<int> a(static_cast<py::ssize_t>(v.size()));
  if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(int));
  return a;
}

static const trajopt::PosCache* as_pos_cache(const py::object& o) {
  return o.is_none() ? nullptr : o.cast<const trajopt::PosCache*>();
}

static py::array_t<double> to_square(const std::vector<double>& v) {
  const auto n = static_cast<py::ssize_t>(std::llround(std::sqrt(static_cast<double>(v.size()))));
  py::array_t<double> a({n, n});
  if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(double));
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

// One parameter list for every energy/grad/hess entry point. The SDF always arrives as a
// persistent trajopt.GridSDF handle built once by make_grid_sdf, so there is no raw-array
// SDF fallback path here.
#define ENTRY_PARAMS                   \
  const std::vector<py::array_t<double>>&cgs, const std::vector<py::array_t<double>>&cds, int k_sp,     \
      int k_tmp, double duration, const std::string &reparam, py::array_t<double> pxy,\
      py::array_t<double> t_nodes, py::array_t<double> s_len, double d_wall, double wall_x0,             \
      int wall_n, double v_min, double v_max, double vel_beta, double eps,                              \
      py::array_t<double> t_coll, const std::vector<AttrTup> &attrs, double coll_tau,                   \
      double pair_beta, double attr_sigma, const std::vector<double> &weights, bool cd_box_clog,        \
      double cd_box_x0, const std::vector<std::vector<int>> &coll_groups,                                \
      double coll_x0, double cd_mono_xdot_eps, py::object sdf_obj

#define ENTRY_FORWARD                                                                                  \
  cgs, cds, k_sp, k_tmp, duration, reparam, pxy, t_nodes, s_len, d_wall, wall_x0, wall_n, v_min,        \
      v_max, vel_beta, eps, t_coll, attrs, coll_tau, pair_beta, attr_sigma, weights, cd_box_clog,       \
      cd_box_x0, coll_groups, coll_x0, cd_mono_xdot_eps, sdf_obj

#define ENTRY_ARGS\
  py::arg("cgs"), py::arg("cds"), py::arg("k_sp"), py::arg("k_tmp"), py::arg("duration"),               \
      py::arg("reparam"), py::arg("p_stars_xy"), py::arg("t_nodes"), py::arg("s_len"),                  \
      py::arg("d_wall"), py::arg("wall_x0"), py::arg("wall_n_samples"), py::arg("v_min"),\
      py::arg("v_max"), py::arg("vel_beta"), py::arg("eps"), py::arg("t_coll"), py::arg("attrs"),       \
      py::arg("coll_tau"), py::arg("pair_beta"), py::arg("attr_sigma"), py::arg("weights"),             \
      py::arg("cd_box_clog"), py::arg("cd_box_x0"), py::arg("coll_groups"),                              \
      py::arg("coll_x0"), py::arg("cd_mono_xdot_eps"),                     \
      py::arg("sdf_obj")

PYBIND11_MODULE(trajopt_grad_hess, m) {
  m.doc() = "energy/grad/hess (full and free-block) mirroring grad_hess.py, plus the Newton CCD";

  // Persistent SDF: build once in Python, pass as `sdf_obj` on every call.
  py::class_<trajopt::GridSDF>(m, "GridSDF");

  // Persistent p(t_coll) of every agent: build once per Problem, pass as `pos_cache` to the
  // *_free entry points, which then only re-evaluate the free agents' curves.
  py::class_<trajopt::PosCache>(m, "PosCache");
  m.def(
      "make_pos_cache",
      [](const std::vector<py::array_t<double>>& cgs, const std::vector<py::array_t<double>>& cds,
         int k_sp, int k_tmp, double duration, const std::string& reparam, py::array_t<double> t_nodes) {
        std::vector<std::vector<double>> cg_v, cd_v;
        for (auto& a : cgs) cg_v.push_back(vec1d(a));
        for (auto& a : cds) cd_v.push_back(vec1d(a));
        return trajopt::make_pos_cache(cg_v, cd_v, k_sp, k_tmp, duration,
                                       trajopt::reparam_from_string(reparam.c_str()), vec1d(t_nodes));
      },
      py::arg("cgs"), py::arg("cds"), py::arg("k_sp"), py::arg("k_tmp"), py::arg("duration"),
      py::arg("reparam"), py::arg("t_nodes"));
  // B2: the C² mono smoothing width. A process-wide setter (like g_coll_x0) rather than a new
  // positional entry-point argument, so the ENTRY_* macros and the six core signatures stay
  // untouched. Python passes CONFIG `mono_delta` on every call; 0 = today's relu(−u)².
  m.def("set_mono_delta", &trajopt::set_mono_delta, py::arg("delta"));

  // B1: the squared-speed candidate. Same process-wide mechanism, so no entry-point
  // signature changes. squared=false (the default) is today's soft box on ‖ṗ‖.
  m.def("set_vel_b1", &trajopt::set_vel_b1, py::arg("squared"),
        py::arg("beta_v"));

  m.def(
      "make_grid_sdf",
      [](py::array_t<double> vertex, py::array_t<double> xs, py::array_t<double> ys, double world_size,
         int sdf_mode, py::array_t<double> tx, py::array_t<double> ty, py::array_t<double> coeffs, int kx,
         int ky) { return make_sdf(vertex, xs, ys, world_size, sdf_mode, tx, ty, coeffs, kx, ky); },
      py::arg("vertex"), py::arg("xs"), py::arg("ys"), py::arg("world_size"), py::arg("sdf_mode") = 0,
      py::arg("tx") = py::array_t<double>(), py::arg("ty") = py::array_t<double>(),
      py::arg("coeffs") = py::array_t<double>(), py::arg("kx") = 3, py::arg("ky") = 3);

  // Convert the python args once, then call the requested core function. `tail` is whatever
  // that function wants right after coll_groups: nothing for *_full, free_agents for *_free.
  auto pack = [](ENTRY_PARAMS, auto&& fn, auto&&... tail) {
    std::vector<std::vector<double>> cg_v, cd_v;
    cg_v.reserve(cgs.size());
    cd_v.reserve(cds.size());
    for (auto& a : cgs) cg_v.push_back(vec1d(a));
    for (auto& a : cds) cd_v.push_back(vec1d(a));
    // Every Python object is unpacked above and below; from here on the call is pure C++, so the
    // GIL can be dropped. It matters because round-2 blocks are independent and a thread pool
    // must be able to overlap them: with the GIL held, 4 threads measured 1.03x while burning
    // 3.6x the CPU (checks/diag_block_parallel.py, OPEN-10 item 4).
    auto pxy_v = vec1d(pxy);
    auto t_nodes_v = vec1d(t_nodes);
    auto s_len_v = vec1d(s_len);
    auto t_coll_v = vec1d(t_coll);
    auto attrs_v = unpack_attrs(attrs);
    const trajopt::GridSDF* sdf = sdf_obj.cast<trajopt::GridSDF*>();
    const auto mode = trajopt::reparam_from_string(reparam.c_str());
    py::gil_scoped_release release;
    return fn(cg_v, cd_v, k_sp, k_tmp, duration, mode,
              pxy_v, t_nodes_v, s_len_v, *sdf, d_wall,
              wall_x0, wall_n, v_min, v_max, vel_beta, eps, t_coll_v, attrs_v, coll_tau,
              pair_beta, attr_sigma, weights, cd_box_clog, cd_box_x0, coll_groups, tail...,
              coll_x0, cd_mono_xdot_eps);
  };

  m.def("energy_full", [=](ENTRY_PARAMS) { return pack(ENTRY_FORWARD, trajopt::energy_full); },
        ENTRY_ARGS);
  m.def("grad_full", [=](ENTRY_PARAMS) { return to_vec(pack(ENTRY_FORWARD, trajopt::grad_full)); },
        ENTRY_ARGS);
  m.def("hess_full", [=](ENTRY_PARAMS) { return to_square(pack(ENTRY_FORWARD, trajopt::hess_full)); },
        ENTRY_ARGS);

  m.def(
      "energy_free",
      [=](ENTRY_PARAMS, const std::vector<int>& fa, py::object pos_cache) {
        return pack(ENTRY_FORWARD, trajopt::energy_free, fa, as_pos_cache(pos_cache));
      },
      ENTRY_ARGS, py::arg("free_agents"), py::arg("pos_cache") = py::none());
  m.def(
      "grad_free",
      [=](ENTRY_PARAMS, const std::vector<int>& fa, py::object pos_cache) {
        return to_vec(pack(ENTRY_FORWARD, trajopt::grad_free, fa, as_pos_cache(pos_cache)));
      },
      ENTRY_ARGS, py::arg("free_agents"), py::arg("pos_cache") = py::none());
  m.def(
      "hess_free",
      [=](ENTRY_PARAMS, const std::vector<int>& fa, py::object pos_cache) {
        return to_square(pack(ENTRY_FORWARD, trajopt::hess_free, fa, as_pos_cache(pos_cache)));
      },
      ENTRY_ARGS, py::arg("free_agents"), py::arg("pos_cache") = py::none());
  m.def(
      "hess_free_coo",
      [=](ENTRY_PARAMS, const std::vector<int>& fa, py::object pos_cache) {
        auto T = pack(ENTRY_FORWARD, trajopt::hess_free_coo, fa, as_pos_cache(pos_cache));
        return py::make_tuple(to_ivec(T.rows), to_ivec(T.cols), to_vec(T.vals), T.n);
      },
      ENTRY_ARGS, py::arg("free_agents"), py::arg("pos_cache") = py::none());

  m.def(
      "max_step_size_wall",
      [](const std::vector<py::array_t<double>>& cgs0, const std::vector<py::array_t<double>>& cgs1,
         int k_sp, int wall_n, double dist_tol, int num_checks, int num_iters, py::object sdf_obj) {
        std::vector<std::vector<double>> v0, v1;
        for (auto& a : cgs0) v0.push_back(vec1d(a));
        for (auto& a : cgs1) v1.push_back(vec1d(a));
        return trajopt::max_step_size_wall(v0, v1, k_sp, *sdf_obj.cast<trajopt::GridSDF*>(), wall_n,
                                           dist_tol, num_checks, num_iters);
      },
      py::arg("cgs0"), py::arg("cgs1"), py::arg("k_sp"), py::arg("wall_n_samples"),
      py::arg("dist_tol") = 1e-5, py::arg("num_checks") = 5, py::arg("num_iters") = 20,
      py::arg("sdf_obj") = py::none());

  m.def(
      "max_step_size_ccd",
      [](const std::vector<py::array_t<double>>& cgs0, const std::vector<py::array_t<double>>& cds0,
         const std::vector<py::array_t<double>>& cgs1, const std::vector<py::array_t<double>>& cds1,
         int k_sp, int k_tmp, double duration, const std::string& reparam, py::array_t<double> t_coll,
         const std::vector<int>& free_agents, bool do_coll, double coll_tau, double d_wall, int wall_n,
         double dist_tol, int num_checks, int num_iters, bool prune, double alpha0, py::object sdf_obj,
         py::object pos_cache) {
        std::vector<std::vector<double>> g0, d0v, g1, d1v;
        for (auto& a : cgs0) g0.push_back(vec1d(a));
        for (auto& a : cds0) d0v.push_back(vec1d(a));
        for (auto& a : cgs1) g1.push_back(vec1d(a));
        for (auto& a : cds1) d1v.push_back(vec1d(a));
        // Same contract as `pack`: nothing below touches a Python object, so drop the GIL for
        // the CCD itself (it is the per-trial cost in round 2's line search).
        auto t_coll_v = vec1d(t_coll);
        const trajopt::GridSDF* sdf = sdf_obj.cast<trajopt::GridSDF*>();
        const trajopt::PosCache* pc = as_pos_cache(pos_cache);
        const auto mode = trajopt::reparam_from_string(reparam.c_str());
        py::gil_scoped_release release;
        return trajopt::max_step_size_ccd(g0, d0v, g1, d1v, k_sp, k_tmp, duration, mode,
                                          *sdf, wall_n, t_coll_v,
                                          free_agents, do_coll, coll_tau, d_wall, dist_tol, num_checks,
                                          num_iters, prune, alpha0, pc);
      },
      py::arg("cgs0"), py::arg("cds0"), py::arg("cgs1"), py::arg("cds1"), py::arg("k_sp"),
      py::arg("k_tmp"), py::arg("duration"), py::arg("reparam"), py::arg("t_coll"),
      py::arg("free_agents"), py::arg("do_coll"), py::arg("coll_tau") = 0.0, py::arg("d_wall") = 0.0,
      py::arg("wall_n_samples") = 32, py::arg("dist_tol") = 1e-5,
      py::arg("num_checks") = 5, py::arg("num_iters") = 20, py::arg("prune") = true,
      py::arg("alpha0") = 1.0,
      py::arg("sdf_obj") = py::none(), py::arg("pos_cache") = py::none());
}
