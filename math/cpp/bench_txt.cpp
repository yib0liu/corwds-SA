/** Pure-C++ timing of trajopt::{energy,grad,hess}_full (no pybind).
 *
 * State file from ../bench_bind_vs_native.py already holds cg/cd + SDF arrays.
 * Load/build once, then time only the core API calls.
 *
 *   ./bench_txt state.txt [--reps 40] [--mode all|energy|grad|hess]
 */
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "grad_hess_core.h"
#include "grid_sdf.h"

namespace {

std::vector<double> read_vec(std::ifstream& f, int n) {
  std::vector<double> v(static_cast<size_t>(std::max(n, 0)));
  for (int i = 0; i < n; ++i) f >> v[static_cast<size_t>(i)];
  return v;
}

struct State {
  int n_agents = 0, k_sp = 3, k_tmp = 3;
  double duration = 30.0;
  std::vector<double> weights;
  double v_min = 0, v_max = 0, vel_beta = 0, d_wall = 0, wall_x0 = 0;
  double coll_tau = 0, pair_beta = 0, attr_sigma = 0, eps = 1e-12;
  int wall_n = 300;
  std::vector<double> t_nodes, s_len;
  int sdf_mode = 0;
  double world_size = 0;
  int kx = 3, ky = 3, n_rows = 0, n_cols = 0;
  std::vector<double> xs, ys, vertex, tx, ty, coeffs;
  std::vector<std::vector<double>> cgs, cds;
  std::vector<double> p_stars;
};

State load_state(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  State st;
  f >> st.n_agents >> st.k_sp >> st.k_tmp >> st.duration;
  st.weights.resize(8);
  for (double& w : st.weights) f >> w;
  f >> st.v_min >> st.v_max >> st.vel_beta >> st.d_wall >> st.wall_x0 >> st.coll_tau >> st.pair_beta >>
      st.attr_sigma >> st.eps;
  int n_t = 0, n_s = 0;
  f >> n_t >> n_s >> st.wall_n;
  st.t_nodes = read_vec(f, n_t);
  st.s_len = read_vec(f, n_s);

  f >> st.sdf_mode >> st.world_size >> st.kx >> st.ky;
  int n_xs = 0, n_ys = 0;
  f >> n_xs;
  st.xs = read_vec(f, n_xs);
  f >> n_ys;
  st.ys = read_vec(f, n_ys);
  if (st.sdf_mode == 0) {
    f >> st.n_rows >> st.n_cols;
    st.vertex = read_vec(f, st.n_rows * st.n_cols);
  } else {
    int n_tx = 0, n_ty = 0, n_c = 0;
    f >> n_tx;
    st.tx = read_vec(f, n_tx);
    f >> n_ty;
    st.ty = read_vec(f, n_ty);
    f >> n_c;
    st.coeffs = read_vec(f, n_c);
  }

  st.cgs.resize(static_cast<size_t>(st.n_agents));
  st.cds.resize(static_cast<size_t>(st.n_agents));
  st.p_stars.resize(static_cast<size_t>(st.n_agents * 2));
  for (int a = 0; a < st.n_agents; ++a) {
    int n_cg = 0, n_cd = 0;
    f >> n_cg;
    st.cgs[static_cast<size_t>(a)] = read_vec(f, n_cg);
    f >> n_cd;
    st.cds[static_cast<size_t>(a)] = read_vec(f, n_cd);
    f >> st.p_stars[static_cast<size_t>(2 * a)] >> st.p_stars[static_cast<size_t>(2 * a + 1)];
  }
  if (!f) throw std::runtime_error("failed parsing " + path);
  return st;
}

}  // namespace

int main(int argc, char** argv) {
  std::string state_path, mode = "all";
  int reps = 40;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&] {
      if (i + 1 >= argc) throw std::runtime_error("missing arg after " + a);
      return std::string(argv[++i]);
    };
    if (a == "--reps")
      reps = std::stoi(need());
    else if (a == "--mode")
      mode = need();
    else if (a[0] != '-')
      state_path = a;
    else
      throw std::runtime_error("unknown arg " + a);
  }
  if (state_path.empty()) {
    std::cerr << "Usage: " << argv[0] << " state.txt [--reps N] [--mode all|energy|grad|hess]\n";
    return 1;
  }

  const State st = load_state(state_path);
  // Build SDF once (outside timer) — same as optimizer keeping a GridSDF alive.
  const trajopt::GridSDF sdf =
      (st.sdf_mode == 1)
          ? trajopt::GridSDF::from_bicubic(st.tx, st.ty, st.coeffs, st.kx, st.ky, st.world_size)
          : trajopt::GridSDF::from_bilinear(st.vertex, st.n_rows, st.n_cols, st.xs, st.ys, st.world_size);
  const auto reparam = trajopt::ReparamSpline;
  const std::vector<trajopt::AttrConstraint> attrs;  // empty; matches Python dump

  std::cout << "[cpp-native] agents=" << st.n_agents << " sdf_mode=" << st.sdf_mode << " reps=" << reps
            << " mode=" << mode << "\n";

  // Timer wraps only trajopt::{energy,grad,hess}_full — no file I/O, no SDF rebuild, no copies of inputs.
  std::vector<std::vector<int>> coll_all(1);
  coll_all[0].resize(st.cgs.size());
  for (size_t i = 0; i < st.cgs.size(); ++i) coll_all[0][i] = static_cast<int>(i);

  auto time_ms = [](auto&& fn, int n) {
    fn();  // warmup
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < n; ++r) fn();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / n;
  };

  if (mode == "all" || mode == "energy") {
    double e = 0.0;
    const double ms = time_ms(
        [&] {
          e = trajopt::energy_full(st.cgs, st.cds, st.k_sp, st.k_tmp, st.duration, reparam, st.p_stars,
                                   st.t_nodes, st.s_len, sdf, st.d_wall, st.wall_x0, st.wall_n, st.v_min,
                                   st.v_max, st.vel_beta, st.eps, st.t_nodes, attrs, st.coll_tau, st.pair_beta,
                                   st.attr_sigma, st.weights, false, 1e-4, coll_all);
        },
        reps);
    std::cout << "energy  E=" << e << "  " << ms << " ms/call\n";
  }
  if (mode == "all" || mode == "grad") {
    std::vector<double> g;
    const double ms = time_ms(
        [&] {
          g = trajopt::grad_full(st.cgs, st.cds, st.k_sp, st.k_tmp, st.duration, reparam, st.p_stars,
                                 st.t_nodes, st.s_len, sdf, st.d_wall, st.wall_x0, st.wall_n, st.v_min,
                                 st.v_max, st.vel_beta, st.eps, st.t_nodes, attrs, st.coll_tau, st.pair_beta,
                                 st.attr_sigma, st.weights, false, 1e-4, coll_all);
        },
        reps);
    double nrm = 0.0;
    for (double v : g) nrm += v * v;
    std::cout << "grad    ||g||=" << std::sqrt(nrm) << "  " << ms << " ms/call\n";
  }
  if (mode == "all" || mode == "hess") {
    std::vector<double> H;
    const double ms = time_ms(
        [&] {
          H = trajopt::hess_full(st.cgs, st.cds, st.k_sp, st.k_tmp, st.duration, reparam, st.p_stars,
                                 st.t_nodes, st.s_len, sdf, st.d_wall, st.wall_x0, st.wall_n, st.v_min,
                                 st.v_max, st.vel_beta, st.eps, st.t_nodes, attrs, st.coll_tau, st.pair_beta,
                                 st.attr_sigma, st.weights, false, 1e-4, coll_all);
        },
        reps);
    std::cout << "hess    n=" << static_cast<int>(std::sqrt(static_cast<double>(H.size()))) << "  " << ms
              << " ms/call\n";
  }
  return 0;
}
