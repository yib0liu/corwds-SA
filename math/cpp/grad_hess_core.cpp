#include "grad_hess_core.h"

#include <algorithm>
#include <cmath>

#include "bspline.h"
#include "math_vec.h"

namespace trajopt {

ReparamMode reparam_from_string(const char* s) {
  if (!s || s[0] == '\0') return ReparamSpline;
  if (s[0] == 'l' && s[1] == 'i') return ReparamLinear;
  if (s[0] == 'c' && s[1] == 'o') return ReparamConstant;
  return ReparamSpline;
}

int n_cg(int n_cp) { return 2 * n_cp; }

struct TempState {
  double xi = 0.0;
  double xdot = 0.0;
  std::vector<double> dx;
  std::vector<double> dxd;
};

Vec2 gamma_at(double u, const std::vector<double>& cg, int k, int n_cp, const std::vector<double>& U,
              int deriv) {
  std::vector<double> ders;
  basis_ders(u, k, n_cp, U, deriv, ders);
  Vec2 g{0, 0};
  for (int i = 0; i < n_cp; ++i) {
    const double w = ders[static_cast<size_t>(deriv * n_cp + i)];
    g.x += w * cg[static_cast<size_t>(2 * i)];
    g.y += w * cg[static_cast<size_t>(2 * i + 1)];
  }
  return g;
}

void spatial_J(double u, int k, int n_cp, const std::vector<double>& U, int deriv,
               std::vector<double>& J) {
  std::vector<double> ders;
  basis_ders(u, k, n_cp, U, deriv, ders);
  const int nc = n_cg(n_cp);
  J.assign(static_cast<size_t>(2 * nc), 0.0);
  for (int i = 0; i < n_cp; ++i) {
    const double w = ders[static_cast<size_t>(deriv * n_cp + i)];
    J[static_cast<size_t>(i * 2)] = w;
    J[static_cast<size_t>(nc + i * 2 + 1)] = w;
  }
}

void Jv(const std::vector<double>& J, int nc, const Vec2& v, std::vector<double>& out) {
  out.resize(static_cast<size_t>(nc));
  for (int i = 0; i < nc; ++i)
    out[static_cast<size_t>(i)] = J[static_cast<size_t>(i)] * v.x + J[static_cast<size_t>(nc + i)] * v.y;
}

void Jv_Jd(const Vec2& gs, const std::vector<double>& dx, const Vec2& v, std::vector<double>& out) {
  const double s = gs.dot(v);
  out.resize(dx.size());
  for (size_t c = 0; c < dx.size(); ++c) out[c] = dx[static_cast<size_t>(c)] * s;
}

double temp_x(double t, double duration, const std::vector<double>& cd, int k, int n_cp,
              const std::vector<double>& U, int deriv) {
  const double u = t / duration;
  std::vector<double> ders;
  basis_ders(u, k, n_cp, U, deriv, ders);
  double s = 0.0;
  for (int i = 0; i < n_cp; ++i) s += ders[static_cast<size_t>(deriv * n_cp + i)] * cd[static_cast<size_t>(i)];
  return deriv == 1 ? s / duration : s;
}

void temp_dx_dcd(double t, double duration, int k, int n_cp, const std::vector<double>& U,
                 std::vector<double>& dx) {
  const double u = t / duration;
  std::vector<double> ders;
  basis_ders(u, k, n_cp, U, 0, ders);
  dx.resize(static_cast<size_t>(n_cp));
  for (int i = 0; i < n_cp; ++i) dx[static_cast<size_t>(i)] = ders[static_cast<size_t>(i)];
}

void temp_dx_dot_dcd(double t, double duration, int k, int n_cp, const std::vector<double>& U,
                     std::vector<double>& out) {
  const double u = t / duration;
  std::vector<double> ders;
  basis_ders(u, k, n_cp, U, 1, ders);
  out.resize(static_cast<size_t>(n_cp));
  for (int i = 0; i < n_cp; ++i) out[static_cast<size_t>(i)] = ders[static_cast<size_t>(n_cp + i)] / duration;
}

TempState eval_temp(ReparamMode mode, double t, double duration, const std::vector<double>& cd,
                    int k_tmp, int n_cp_tmp, const std::vector<double>& Utmp) {
  TempState s;
  if (mode == ReparamLinear) {
    s.xi = t / duration;
    s.xdot = 1.0 / duration;
    return s;
  }
  if (mode == ReparamConstant) {
    s.xi = 0.0;
    s.xdot = 0.0;
    return s;
  }
  s.xi = temp_x(t, duration, cd, k_tmp, n_cp_tmp, Utmp, 0);
  s.xdot = temp_x(t, duration, cd, k_tmp, n_cp_tmp, Utmp, 1);
  temp_dx_dcd(t, duration, k_tmp, n_cp_tmp, Utmp, s.dx);
  temp_dx_dot_dcd(t, duration, k_tmp, n_cp_tmp, Utmp, s.dxd);
  return s;
}

void outer_add(std::vector<double>& H, int n, const std::vector<double>& a,
               const std::vector<double>& b, double w) {
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      H[static_cast<size_t>(i) * n + j] += w * a[static_cast<size_t>(i)] * b[static_cast<size_t>(j)];
}

void outer_add_rect(std::vector<double>& H, int nr, int nc, const std::vector<double>& a,
                    const std::vector<double>& b, double w) {
  if (nr == 0 || nc == 0) return;
  for (int i = 0; i < nr; ++i)
    for (int j = 0; j < nc; ++j)
      H[static_cast<size_t>(i) * nc + j] += w * a[static_cast<size_t>(i)] * b[static_cast<size_t>(j)];
}

void hess_d2norm_J(const std::vector<double>& J, int nc, std::vector<double>& H) {
  for (int i = 0; i < nc; ++i) {
    const Vec2 Ji{J[static_cast<size_t>(i)], J[static_cast<size_t>(nc + i)]};
    for (int j = 0; j < nc; ++j) {
      const Vec2 Jj{J[static_cast<size_t>(j)], J[static_cast<size_t>(nc + j)]};
      H[static_cast<size_t>(i) * nc + j] += 2.0 * (Ji.x * Jj.x + Ji.y * Jj.y);
    }
  }
}

void clog_bowl_derivs(double x, double x0, double& d1, double& d2) {
  const double lr = std::log(x / x0);
  d1 = (x - x0) * ((x - x0) * (lr - 1.0) - 2.0 * x * lr) / (x * x);
  d2 = (-(x * x) - 2.0 * x * x0 + 3.0 * x0 * x0 - 2.0 * x0 * x0 * lr) / (x * x * x);
}

void add_block(std::vector<double>& H, int n, int r0, int c0, int nr, int nc_blk,
               const std::vector<double>& B, double w) {
  for (int i = 0; i < nr; ++i)
    for (int j = 0; j < nc_blk; ++j)
      H[static_cast<size_t>(r0 + i) * n + (c0 + j)] += w * B[static_cast<size_t>(i * nc_blk + j)];
}

struct Ctx {
  ReparamMode reparam;
  int k_sp, n_cp_sp, k_tmp, n_cp_tmp;
  double duration;
  std::vector<double> Usp, Utmp;
};

Ctx make_ctx(int k_sp, int n_cp_sp, int k_tmp, int n_cp_tmp, double duration, ReparamMode reparam) {
  Ctx ctx{reparam, k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, open_uniform_knots(n_cp_sp, k_sp), {}};
  if (reparam == ReparamSpline && n_cp_tmp > 0) ctx.Utmp = open_uniform_knots(n_cp_tmp, k_tmp);
  return ctx;
}

void velocity_node(const Ctx& ctx, const std::vector<double>& cg, const std::vector<double>& cd,
                   double ti, double eps, double& speed, std::vector<double>& gc,
                   std::vector<double>& dc) {
  const TempState ts = eval_temp(ctx.reparam, ti, ctx.duration, cd, ctx.k_tmp, ctx.n_cp_tmp, ctx.Utmp);
  const double xi = ts.xi, xdot = ts.xdot;
  const Vec2 gs = gamma_at(xi, cg, ctx.k_sp, ctx.n_cp_sp, ctx.Usp, 1);
  const Vec2 gss = gamma_at(xi, cg, ctx.k_sp, ctx.n_cp_sp, ctx.Usp, 2);
  const int nc = n_cg(ctx.n_cp_sp);
  std::vector<double> gscg;
  spatial_J(xi, ctx.k_sp, ctx.n_cp_sp, ctx.Usp, 1, gscg);
  const Vec2 pd{gs.x * xdot, gs.y * xdot};
  speed = std::max(pd.norm(), eps);
  const double inv = 1.0 / speed;
  std::vector<double> jcg(static_cast<size_t>(2 * nc));
  for (int i = 0; i < 2 * nc; ++i) jcg[static_cast<size_t>(i)] = xdot * gscg[static_cast<size_t>(i)];
  Jv(jcg, nc, pd, gc);
  dc.assign(static_cast<size_t>(ctx.n_cp_tmp), 0.0);
  for (int c = 0; c < ctx.n_cp_tmp; ++c) {
    const Vec2 col{ts.dxd[static_cast<size_t>(c)] * gs.x + xdot * ts.dx[static_cast<size_t>(c)] * gss.x,
                   ts.dxd[static_cast<size_t>(c)] * gs.y + xdot * ts.dx[static_cast<size_t>(c)] * gss.y};
    dc[static_cast<size_t>(c)] = inv * col.dot(pd);
  }
  for (auto& v : gc) v *= inv;
}

void eval_pk_Jg(const Ctx& ctx, const std::vector<double>& cg, const std::vector<double>& cd, double ti,
                Vec2& pk, std::vector<double>& Jg, Vec2& gs, std::vector<double>& dx) {
  const TempState ts = eval_temp(ctx.reparam, ti, ctx.duration, cd, ctx.k_tmp, ctx.n_cp_tmp, ctx.Utmp);
  pk = gamma_at(ts.xi, cg, ctx.k_sp, ctx.n_cp_sp, ctx.Usp, 0);
  spatial_J(ts.xi, ctx.k_sp, ctx.n_cp_sp, ctx.Usp, 0, Jg);
  gs = gamma_at(ts.xi, cg, ctx.k_sp, ctx.n_cp_sp, ctx.Usp, 1);
  dx = ts.dx;
}

void Jv_Jd_dd2(const Vec2& gs, const std::vector<double>& dx, const Vec2& dd2, std::vector<double>& out) {
  const double s = gs.dot(dd2);
  out.resize(dx.size());
  for (size_t c = 0; c < dx.size(); ++c) out[c] = dx[c] * s;
}

double dh_coll(double d2, double tau, double beta) { return -sigmoid(beta * (tau * tau - d2)); }

double d2h_coll(double d2, double tau, double beta) {
  const double s = sigmoid(beta * (tau * tau - d2));
  return beta * s * (1.0 - s);
}

double dh_attr(double d2, double sigma, double beta) { return sigmoid(beta * (d2 - sigma * sigma)); }

double d2h_attr(double d2, double sigma, double beta) {
  const double s = sigmoid(beta * (d2 - sigma * sigma));
  return beta * s * (1.0 - s);
}

double softplus(double z) {
  if (z > 20.0) return z;
  if (z < -20.0) return std::exp(z);
  return std::log1p(std::exp(z));
}

double h_coll_energy(double d2, double tau, double beta) {
  return softplus(beta * (tau * tau - d2)) / beta;
}

double h_attr_energy(double d2, double sigma, double beta) {
  return softplus(beta * (d2 - sigma * sigma)) / beta;
}

double clog_energy(double x, double x0) {
  if (x > x0) return 0.0;
  if (x <= 0.0) return 1e9;
  const double lr = std::log(x / x0);
  return -(x - x0) * (x - x0) / x * lr;
}

void pack_flat(const std::vector<double>& g_cg, const std::vector<double>& g_cd, std::vector<double>& g) {
  g = g_cg;
  g.insert(g.end(), g_cd.begin(), g_cd.end());
}

void pack_hess(int n_cg, int n_cd, const std::vector<double>& Hcc, const std::vector<double>& Hdd,
               const std::vector<double>& Hcd, std::vector<double>& H) {
  const int n = n_cg + n_cd;
  H.assign(static_cast<size_t>(n * n), 0.0);
  add_block(H, n, 0, 0, n_cg, n_cg, Hcc, 1.0);
  add_block(H, n, n_cg, n_cg, n_cd, n_cd, Hdd, 1.0);
  add_block(H, n, 0, n_cg, n_cg, n_cd, Hcd, 1.0);
  for (int i = 0; i < n_cg; ++i)
    for (int j = 0; j < n_cd; ++j) H[static_cast<size_t>(n_cg + j) * n + i] = Hcd[static_cast<size_t>(i * n_cd + j)];
}

std::vector<double> quad_weights(const std::vector<double>& nodes) {
  const int n = static_cast<int>(nodes.size());
  std::vector<double> w(static_cast<size_t>(n), 1.0);
  if (n == 1) return w;
  const double h = (nodes.back() - nodes.front()) / static_cast<double>(n - 1);
  std::fill(w.begin(), w.end(), h);
  w.front() = w.back() = 0.5 * h;
  return w;
}

std::tuple<std::vector<double>, std::vector<double>> grad_hess_velocity(
    const std::vector<double>& cg, const std::vector<double>& cd, int k_sp, int n_cp_sp, int k_tmp,
    int n_cp_tmp, double duration, const std::vector<double>& t_nodes, ReparamMode reparam,
    double v_target, double eps) {
  const Ctx ctx = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam);
  const auto w = quad_weights(t_nodes);
  const int nc = 2 * n_cp_sp;
  const int nd = n_cp_tmp;
  const int n = nc + nd;
  std::vector<double> g_cg(static_cast<size_t>(nc), 0.0), g_cd(static_cast<size_t>(nd), 0.0);
  std::vector<double> Hcc(static_cast<size_t>(nc * nc), 0.0), Hdd(static_cast<size_t>(nd * nd), 0.0),
      Hcd(static_cast<size_t>(nc * nd), 0.0);

  for (size_t qi = 0; qi < t_nodes.size(); ++qi) {
    const double ti = t_nodes[qi], wi = w[qi];
    const TempState ts = eval_temp(reparam, ti, duration, cd, k_tmp, n_cp_tmp, ctx.Utmp);
    const double xi = ts.xi, xdot = ts.xdot;
    const Vec2 gs = gamma_at(xi, cg, k_sp, n_cp_sp, ctx.Usp, 1);
    const Vec2 gss = gamma_at(xi, cg, k_sp, n_cp_sp, ctx.Usp, 2);
    std::vector<double> gscg, gss_cg;
    spatial_J(xi, k_sp, n_cp_sp, ctx.Usp, 1, gscg);
    spatial_J(xi, k_sp, n_cp_sp, ctx.Usp, 2, gss_cg);
    const std::vector<double>& dx = ts.dx;
    const std::vector<double>& dxd = ts.dxd;

    if (v_target == 0.0) {
      const Vec2 dn = dnorm_sq(gs);
      std::vector<double> gc;
      Jv(gscg, nc, dn * (xdot * xdot), gc);
      axpy(g_cg, gc, wi);
      const double gs2 = gs.sqnorm();
      for (int c = 0; c < nd; ++c) {
        const double add = wi * (gs2 * 2.0 * dxd[static_cast<size_t>(c)] +
                                 (xdot * xdot) * (dn.dot(gss) * dx[static_cast<size_t>(c)]));
        g_cd[static_cast<size_t>(c)] += add;
      }
      std::vector<double> hcc(static_cast<size_t>(nc * nc), 0.0);
      hess_d2norm_J(gscg, nc, hcc);
      for (auto& v : hcc) v *= wi * xdot * xdot;
      for (size_t i = 0; i < hcc.size(); ++i) Hcc[i] += hcc[i];
      std::vector<double> v(nd);
      for (int c = 0; c < nd; ++c) v[static_cast<size_t>(c)] = dn.dot(gss) * dx[static_cast<size_t>(c)];
      outer_add(Hdd, nd, v, dxd, wi * xdot * xdot);
      std::vector<double> gcg_vec;
      Jv(gscg, nc, dn, gcg_vec);
      outer_add_rect(Hcd, nc, nd, gcg_vec, dxd, wi * xdot * xdot);
    } else {
      double speed;
      std::vector<double> gc, dc;
      velocity_node(ctx, cg, cd, ti, eps, speed, gc, dc);
      const double coeff = 2.0 * (speed - v_target);
      axpy(g_cg, gc, wi * coeff);
      axpy(g_cd, dc, wi * coeff);
      const Vec2 dn = dnorm_sq(gs);
      const double gs2 = gs.sqnorm();
      std::vector<double> hcc(static_cast<size_t>(nc * nc), 0.0);
      hess_d2norm_J(gscg, nc, hcc);
      for (auto& v : hcc) v *= xdot * xdot;
      std::vector<double> hdd(static_cast<size_t>(nd * nd), 0.0);
      outer_add(hdd, nd, dx, dxd, 0.0);  // build below
      for (int i = 0; i < nd; ++i)
        for (int j = 0; j < nd; ++j)
          hdd[static_cast<size_t>(i * nd + j)] =
              gs2 * 2.0 * dxd[static_cast<size_t>(i)] * dxd[static_cast<size_t>(j)] +
              dn.dot(gss) * dx[static_cast<size_t>(i)] * dx[static_cast<size_t>(j)] * xdot * xdot;
      std::vector<double> v(nd);
      for (int c = 0; c < nd; ++c) v[static_cast<size_t>(c)] = dn.dot(gss) * dx[static_cast<size_t>(c)];
      for (int i = 0; i < nd; ++i)
        for (int j = 0; j < nd; ++j)
          hdd[static_cast<size_t>(i * nd + j)] += v[static_cast<size_t>(i)] * dxd[static_cast<size_t>(j)] +
                                                 dxd[static_cast<size_t>(i)] * v[static_cast<size_t>(j)];
      std::vector<double> gcg_vec;
      Jv(gscg, nc, dn, gcg_vec);
      std::vector<double> hcd(static_cast<size_t>(nc * nd), 0.0);
      outer_add_rect(hcd, nc, nd, gcg_vec, dxd, 1.0);
      const double alpha = (speed - v_target) / speed;
      outer_add(Hcc, nc, gc, gc, wi * 2.0);
      for (size_t idx = 0; idx < hcc.size(); ++idx) Hcc[idx] += wi * alpha * hcc[idx];
      for (size_t idx = 0; idx < Hcc.size(); ++idx) Hcc[idx] -= wi * alpha * 2.0 * gc[idx % nc] * gc[idx / nc];
      outer_add(Hdd, nd, dc, dc, wi * 2.0);
      for (size_t idx = 0; idx < hdd.size(); ++idx) Hdd[idx] += wi * alpha * hdd[idx];
      for (size_t idx = 0; idx < hdd.size(); ++idx) Hdd[idx] -= wi * alpha * 2.0 * dc[idx % nd] * dc[idx / nd];
      std::vector<double> mix(static_cast<size_t>(nc * nd), 0.0);
      for (int i = 0; i < nc; ++i)
        for (int j = 0; j < nd; ++j) mix[static_cast<size_t>(i * nd + j)] = 2.0 * gc[static_cast<size_t>(i)] * dc[static_cast<size_t>(j)];
      for (size_t idx = 0; idx < hcd.size(); ++idx) Hcd[idx] += wi * (mix[idx] + alpha * (hcd[idx] - mix[idx]));
    }
  }
  std::vector<double> g, H;
  pack_flat(g_cg, g_cd, g);
  pack_hess(nc, nd, Hcc, Hdd, Hcd, H);
  return {g, H};
}

std::tuple<std::vector<double>, std::vector<double>> grad_hess_length_flat(
    const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd,
    const std::vector<double>& s_nodes) {
  const auto U = open_uniform_knots(n_cp_sp, k_sp);
  const auto w = quad_weights(s_nodes);
  const int nc = 2 * n_cp_sp;
  std::vector<double> g(static_cast<size_t>(nc), 0.0), H(static_cast<size_t>(nc * nc), 0.0);
  for (size_t j = 0; j < s_nodes.size(); ++j) {
    const double sj = s_nodes[j];
    const Vec2 gs = gamma_at(sj, cg, k_sp, n_cp_sp, U, 1);
    std::vector<double> J;
    spatial_J(sj, k_sp, n_cp_sp, U, 1, J);
    std::vector<double> gv;
    Jv(J, nc, dnorm_sq(gs), gv);
    axpy(g, gv, w[j]);
    std::vector<double> block(static_cast<size_t>(nc * nc), 0.0);
    hess_d2norm_J(J, nc, block);
    for (size_t i = 0; i < block.size(); ++i) H[i] += w[j] * block[i];
  }
  return {g, H};
}

std::tuple<std::vector<double>, std::vector<double>> grad_hess_length(
    const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
    const std::vector<double>& s_nodes) {
  auto [gcg, Hcg] = grad_hess_length_flat(cg, k_sp, n_cp_sp, n_cd_pad, s_nodes);
  const int nc = 2 * n_cp_sp;
  const int n = nc + n_cd_pad;
  std::vector<double> g(n, 0.0), H(static_cast<size_t>(n * n), 0.0);
  for (int i = 0; i < nc; ++i) g[static_cast<size_t>(i)] = gcg[static_cast<size_t>(i)];
  for (int i = 0; i < nc; ++i)
    for (int j = 0; j < nc; ++j) H[static_cast<size_t>(i) * n + j] = Hcg[static_cast<size_t>(i * nc + j)];
  return {g, H};
}

std::tuple<std::vector<double>, std::vector<double>> grad_hess_target(
    const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad, double pstar_x,
    double pstar_y) {
  const auto U = open_uniform_knots(n_cp_sp, k_sp);
  const int nc = 2 * n_cp_sp;
  const int n = nc + n_cd_pad;
  const Vec2 p = gamma_at(1.0, cg, k_sp, n_cp_sp, U, 0);
  const Vec2 delta{p.x - pstar_x, p.y - pstar_y};
  std::vector<double> J;
  spatial_J(1.0, k_sp, n_cp_sp, U, 0, J);
  std::vector<double> gcg;
  Jv(J, nc, delta * 2.0, gcg);
  std::vector<double> Hcg(static_cast<size_t>(nc * nc), 0.0);
  hess_d2norm_J(J, nc, Hcg);
  std::vector<double> g(n, 0.0), H(static_cast<size_t>(n * n), 0.0);
  for (int i = 0; i < nc; ++i) g[static_cast<size_t>(i)] = gcg[static_cast<size_t>(i)];
  for (int i = 0; i < nc; ++i)
    for (int j = 0; j < nc; ++j) H[static_cast<size_t>(i) * n + j] = Hcg[static_cast<size_t>(i * nc + j)];
  return {g, H};
}

std::tuple<std::vector<double>, std::vector<double>> grad_hess_wall_halfplane(
    const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
    const std::vector<double>& s_nodes, double wall_x, double d_wall, double wall_x0) {
  const auto U = open_uniform_knots(n_cp_sp, k_sp);
  const auto w = quad_weights(s_nodes);
  const int nc = 2 * n_cp_sp;
  const int n = nc + n_cd_pad;
  std::vector<double> gwc(static_cast<size_t>(nc), 0.0), Hwc(static_cast<size_t>(nc * nc), 0.0);
  for (size_t j = 0; j < s_nodes.size(); ++j) {
    const Vec2 gamma = gamma_at(s_nodes[j], cg, k_sp, n_cp_sp, U, 0);
    const double xi = gamma.x - wall_x - d_wall;
    if (xi > wall_x0) continue;
    double dclog = 0.0, d2clog = 0.0;
    if (xi > 0.0 && xi <= wall_x0) clog_bowl_derivs(xi, wall_x0, dclog, d2clog);
    std::vector<double> J;
    spatial_J(s_nodes[j], k_sp, n_cp_sp, U, 0, J);
    std::vector<double> dxi;
    Jv(J, nc, Vec2{1, 0}, dxi);
    std::vector<double> gv;
    Jv(J, nc, Vec2{dclog, 0}, gv);
    axpy(gwc, gv, w[j]);
    outer_add(Hwc, nc, dxi, dxi, w[j] * d2clog);
  }
  std::vector<double> g(n, 0.0), H(static_cast<size_t>(n * n), 0.0);
  for (int i = 0; i < nc; ++i) g[static_cast<size_t>(i)] = gwc[static_cast<size_t>(i)];
  for (int i = 0; i < nc; ++i)
    for (int j = 0; j < nc; ++j) H[static_cast<size_t>(i) * n + j] = Hwc[static_cast<size_t>(i * nc + j)];
  return {g, H};
}

std::tuple<std::vector<double>, std::vector<double>> grad_hess_collision_pair(
    const std::vector<double>& cg_k, const std::vector<double>& cd_k, int k_sp, int n_cp_sp,
    int k_tmp, int n_cp_tmp, double duration, ReparamMode reparam,
    const std::vector<double>& t_nodes, const std::vector<double>& p_l_flat, double tau,
    double beta) {
  const Ctx ctx = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam);
  const auto w = quad_weights(t_nodes);
  const int nc = 2 * n_cp_sp, nd = n_cp_tmp;
  std::vector<double> g_cg(static_cast<size_t>(nc), 0.0), g_cd(static_cast<size_t>(nd), 0.0);
  std::vector<double> Hcc(static_cast<size_t>(nc * nc), 0.0), Hdd(static_cast<size_t>(nd * nd), 0.0),
      Hcd(static_cast<size_t>(nc * nd), 0.0);
  for (size_t i = 0; i < t_nodes.size(); ++i) {
    const double wi = w[i];
    Vec2 pk, gs;
    std::vector<double> Jg, dx;
    eval_pk_Jg(ctx, cg_k, cd_k, t_nodes[i], pk, Jg, gs, dx);
    const Vec2 pl{p_l_flat[2 * i], p_l_flat[2 * i + 1]};
    const Vec2 diff = pk - pl;
    const double d2 = diff.sqnorm();
    const double h1 = dh_coll(d2, tau, beta);
    const double h2 = d2h_coll(d2, tau, beta);
    const Vec2 dd2 = diff * 2.0;
    std::vector<double> gc, dc;
    Jv(Jg, nc, dd2, gc);
    Jv_Jd_dd2(gs, dx, dd2, dc);
    axpy(g_cg, gc, wi * h1);
    axpy(g_cd, dc, wi * h1);
    std::vector<double> Jd;
    Jv_Jd_dd2(gs, dx, dd2, Jd);
    for (int a = 0; a < nc; ++a)
      for (int b = 0; b < nc; ++b) Hcc[static_cast<size_t>(a * nc + b)] += wi * h2 * gc[a] * gc[b];
    for (int a = 0; a < nd; ++a)
      for (int b = 0; b < nd; ++b) Hdd[static_cast<size_t>(a * nd + b)] += wi * h2 * dc[a] * dc[b];
    const double dd2_gss = dd2.dot(gs);
    for (int a = 0; a < nd; ++a)
      for (int b = 0; b < nd; ++b)
        Hdd[static_cast<size_t>(a * nd + b)] += wi * h1 * dd2_gss * dx[static_cast<size_t>(a)] * dx[static_cast<size_t>(b)];
    for (int a = 0; a < nc; ++a)
      for (int b = 0; b < nd; ++b)
        Hcd[static_cast<size_t>(a * nd + b)] += wi * h2 * gc[a] * dc[b];
    (void)Jg;
    (void)h2;
  }
  std::vector<double> g, H;
  pack_flat(g_cg, g_cd, g);
  pack_hess(nc, nd, Hcc, Hdd, Hcd, H);
  return {g, H};
}

std::tuple<std::vector<double>, std::vector<double>> grad_hess_attraction_pair(
    const std::vector<double>& cg_k, const std::vector<double>& cd_k, int k_sp, int n_cp_sp,
    int k_tmp, int n_cp_tmp, double duration, ReparamMode reparam,
    const std::vector<double>& t_nodes, const std::vector<double>& p_l_flat, double sigma,
    double beta) {
  const Ctx ctx = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam);
  const auto w = quad_weights(t_nodes);
  const int nc = 2 * n_cp_sp, nd = n_cp_tmp;
  std::vector<double> g_cg(nc, 0.0), g_cd(nd, 0.0);
  std::vector<double> Hcc(nc * nc, 0.0), Hdd(nd * nd, 0.0), Hcd(nc * nd, 0.0);
  for (size_t i = 0; i < t_nodes.size(); ++i) {
    Vec2 pk, gs;
    std::vector<double> Jg, dx;
    eval_pk_Jg(ctx, cg_k, cd_k, t_nodes[i], pk, Jg, gs, dx);
    const Vec2 pl{p_l_flat[2 * i], p_l_flat[2 * i + 1]};
    const Vec2 diff = pk - pl;
    const double d2 = diff.sqnorm();
    const double h1 = dh_attr(d2, sigma, beta);
    const double h2 = d2h_attr(d2, sigma, beta);
    const Vec2 dd2 = diff * 2.0;
    std::vector<double> gc, dc;
    Jv(Jg, nc, dd2, gc);
    Jv_Jd_dd2(gs, dx, dd2, dc);
    axpy(g_cg, gc, w[i] * h1);
    axpy(g_cd, dc, w[i] * h1);
    for (int a = 0; a < nc; ++a)
      for (int b = 0; b < nc; ++b) Hcc[static_cast<size_t>(a * nc + b)] += w[i] * h2 * gc[a] * gc[b];
    for (int a = 0; a < nd; ++a)
      for (int b = 0; b < nd; ++b) Hdd[static_cast<size_t>(a * nd + b)] += w[i] * h2 * dc[a] * dc[b];
    for (int a = 0; a < nc; ++a)
      for (int b = 0; b < nd; ++b) Hcd[static_cast<size_t>(a * nd + b)] += w[i] * h2 * gc[a] * dc[b];
  }
  std::vector<double> g, H;
  pack_flat(g_cg, g_cd, g);
  pack_hess(nc, nd, Hcc, Hdd, Hcd, H);
  return {g, H};
}

std::tuple<std::vector<double>, std::vector<double>> analytic_grad_hess_full(
    const std::vector<double>& cg, const std::vector<double>& cd, int k_sp, int n_cp_sp,
    int k_tmp, int n_cp_tmp, double duration, ReparamMode reparam,
    const std::vector<double>& t_nodes, const std::vector<double>& s_nodes, double pstar_x,
    double pstar_y, double wall_x, double d_wall, double wall_x0, double v_target,
    const std::vector<double>& cg_other, const std::vector<double>& cd_other,
    ReparamMode reparam_other, const std::vector<double>& t_coll,
    const std::vector<double>& t_attr, double coll_tau, double pair_beta, double attr_sigma,
    const std::vector<double>& weights) {
  const int n = 2 * n_cp_sp + n_cp_tmp;
  std::vector<double> g(n, 0.0), H(static_cast<size_t>(n * n), 0.0);
  auto add_term = [&](const std::vector<double>& gt, const std::vector<double>& Ht, double wt) {
    for (size_t i = 0; i < gt.size(); ++i) g[i] += wt * gt[i];
    for (size_t i = 0; i < Ht.size(); ++i) H[i] += wt * Ht[i];
  };
  if (weights[0]) {
    auto [gv, Hv] = grad_hess_velocity(cg, cd, k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, t_nodes,
                                       reparam, v_target, 1e-12);
    add_term(gv, Hv, weights[0]);
  }
  if (weights[1]) {
    auto [gl, Hl] = grad_hess_length(cg, k_sp, n_cp_sp, n_cp_tmp, s_nodes);
    add_term(gl, Hl, weights[1]);
  }
  if (weights[2]) {
    auto [gt, Ht] = grad_hess_target(cg, k_sp, n_cp_sp, n_cp_tmp, pstar_x, pstar_y);
    add_term(gt, Ht, weights[2]);
  }
  if (weights[3]) {
    auto [gw, Hw] = grad_hess_wall_halfplane(cg, k_sp, n_cp_sp, n_cp_tmp, s_nodes, wall_x, d_wall, wall_x0);
    add_term(gw, Hw, weights[3]);
  }
  if (weights[4]) {
    std::vector<double> pl_flat(t_coll.size() * 2);
    const Ctx ctx_o = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam_other);
    for (size_t i = 0; i < t_coll.size(); ++i) {
      Vec2 pk, gs;
      std::vector<double> Jg, dx;
      eval_pk_Jg(ctx_o, cg_other, cd_other, t_coll[i], pk, Jg, gs, dx);
      pl_flat[2 * i] = pk.x;
      pl_flat[2 * i + 1] = pk.y;
    }
    auto [gc, Hc] = grad_hess_collision_pair(cg, cd, k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam,
                                             t_coll, pl_flat, coll_tau, pair_beta);
    add_term(gc, Hc, weights[4]);
  }
  if (weights[5]) {
    std::vector<double> pl_flat(t_attr.size() * 2);
    const Ctx ctx_o = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam_other);
    for (size_t i = 0; i < t_attr.size(); ++i) {
      Vec2 pk, gs;
      std::vector<double> Jg, dx;
      eval_pk_Jg(ctx_o, cg_other, cd_other, t_attr[i], pk, Jg, gs, dx);
      pl_flat[2 * i] = pk.x;
      pl_flat[2 * i + 1] = pk.y;
    }
    auto [ga, Ha] = grad_hess_attraction_pair(cg, cd, k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam,
                                              t_attr, pl_flat, attr_sigma, pair_beta);
    add_term(ga, Ha, weights[5]);
  }
  return {g, H};
}

double energy_velocity(const std::vector<double>& cg, const std::vector<double>& cd, int k_sp,
                       int n_cp_sp, int k_tmp, int n_cp_tmp, double duration,
                       const std::vector<double>& t_nodes, ReparamMode reparam, double v_target,
                       double eps) {
  const Ctx ctx = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam);
  const auto w = quad_weights(t_nodes);
  double e = 0.0;
  for (size_t qi = 0; qi < t_nodes.size(); ++qi) {
    const TempState ts = eval_temp(reparam, t_nodes[qi], duration, cd, k_tmp, n_cp_tmp, ctx.Utmp);
    const Vec2 gs = gamma_at(ts.xi, cg, k_sp, n_cp_sp, ctx.Usp, 1);
    const Vec2 pd{gs.x * ts.xdot, gs.y * ts.xdot};
    const double speed = std::max(pd.norm(), eps);
    const double d = speed - v_target;
    e += w[qi] * d * d;
  }
  return e;
}

double energy_length(const std::vector<double>& cg, int k_sp, int n_cp_sp,
                     const std::vector<double>& s_nodes) {
  const auto U = open_uniform_knots(n_cp_sp, k_sp);
  const auto w = quad_weights(s_nodes);
  double e = 0.0;
  for (size_t j = 0; j < s_nodes.size(); ++j) {
    const Vec2 gs = gamma_at(s_nodes[j], cg, k_sp, n_cp_sp, U, 1);
    e += w[j] * gs.sqnorm();
  }
  return e;
}

double energy_target(const std::vector<double>& cg, int k_sp, int n_cp_sp, double pstar_x,
                     double pstar_y) {
  const auto U = open_uniform_knots(n_cp_sp, k_sp);
  const Vec2 p = gamma_at(1.0, cg, k_sp, n_cp_sp, U, 0);
  const double dx = p.x - pstar_x, dy = p.y - pstar_y;
  return dx * dx + dy * dy;
}

double energy_wall(const std::vector<double>& cg, int k_sp, int n_cp_sp,
                   const std::vector<double>& s_nodes, double wall_x, double d_wall,
                   double wall_x0) {
  const auto U = open_uniform_knots(n_cp_sp, k_sp);
  const auto w = quad_weights(s_nodes);
  double e = 0.0;
  for (size_t j = 0; j < s_nodes.size(); ++j) {
    const Vec2 gamma = gamma_at(s_nodes[j], cg, k_sp, n_cp_sp, U, 0);
    e += w[j] * clog_energy(gamma.x - wall_x - d_wall, wall_x0);
  }
  return e;
}

double energy_collision_pair(const std::vector<double>& cg, const std::vector<double>& cd, int k_sp,
                             int n_cp_sp, int k_tmp, int n_cp_tmp, double duration,
                             ReparamMode reparam, const std::vector<double>& t_nodes,
                             const std::vector<double>& p_l_flat, double tau, double beta) {
  const Ctx ctx = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam);
  const auto w = quad_weights(t_nodes);
  double e = 0.0;
  for (size_t i = 0; i < t_nodes.size(); ++i) {
    Vec2 pk, gs;
    std::vector<double> Jg, dx;
    eval_pk_Jg(ctx, cg, cd, t_nodes[i], pk, Jg, gs, dx);
    const Vec2 pl{p_l_flat[2 * i], p_l_flat[2 * i + 1]};
    e += w[i] * h_coll_energy((pk - pl).sqnorm(), tau, beta);
  }
  return e;
}

double energy_attraction_pair(const std::vector<double>& cg, const std::vector<double>& cd, int k_sp,
                              int n_cp_sp, int k_tmp, int n_cp_tmp, double duration,
                              ReparamMode reparam, const std::vector<double>& t_nodes,
                              const std::vector<double>& p_l_flat, double sigma, double beta) {
  const Ctx ctx = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam);
  const auto w = quad_weights(t_nodes);
  double e = 0.0;
  for (size_t i = 0; i < t_nodes.size(); ++i) {
    Vec2 pk, gs;
    std::vector<double> Jg, dx;
    eval_pk_Jg(ctx, cg, cd, t_nodes[i], pk, Jg, gs, dx);
    const Vec2 pl{p_l_flat[2 * i], p_l_flat[2 * i + 1]};
    e += w[i] * h_attr_energy((pk - pl).sqnorm(), sigma, beta);
  }
  return e;
}

double energy_full(const std::vector<double>& cg, const std::vector<double>& cd, int k_sp,
                   int n_cp_sp, int k_tmp, int n_cp_tmp, double duration, ReparamMode reparam,
                   const std::vector<double>& t_nodes, const std::vector<double>& s_nodes,
                   double pstar_x, double pstar_y, double wall_x, double d_wall, double wall_x0,
                   double v_target, const std::vector<double>& cg_other,
                   const std::vector<double>& cd_other, ReparamMode reparam_other,
                   const std::vector<double>& t_coll, const std::vector<double>& t_attr,
                   double coll_tau, double pair_beta, double attr_sigma,
                   const std::vector<double>& weights, double eps) {
  double e = 0.0;
  if (weights[0])
    e += weights[0] * energy_velocity(cg, cd, k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, t_nodes,
                                      reparam, v_target, eps);
  if (weights[1]) e += weights[1] * energy_length(cg, k_sp, n_cp_sp, s_nodes);
  if (weights[2]) e += weights[2] * energy_target(cg, k_sp, n_cp_sp, pstar_x, pstar_y);
  if (weights[3])
    e += weights[3] * energy_wall(cg, k_sp, n_cp_sp, s_nodes, wall_x, d_wall, wall_x0);
  if (weights[4]) {
    std::vector<double> pl_flat(t_coll.size() * 2);
    const Ctx ctx_o = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam_other);
    for (size_t i = 0; i < t_coll.size(); ++i) {
      Vec2 pk, gs;
      std::vector<double> Jg, dx;
      eval_pk_Jg(ctx_o, cg_other, cd_other, t_coll[i], pk, Jg, gs, dx);
      pl_flat[2 * i] = pk.x;
      pl_flat[2 * i + 1] = pk.y;
    }
    e += weights[4] * energy_collision_pair(cg, cd, k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration,
                                            reparam, t_coll, pl_flat, coll_tau, pair_beta);
  }
  if (weights[5]) {
    std::vector<double> pl_flat(t_attr.size() * 2);
    const Ctx ctx_o = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam_other);
    for (size_t i = 0; i < t_attr.size(); ++i) {
      Vec2 pk, gs;
      std::vector<double> Jg, dx;
      eval_pk_Jg(ctx_o, cg_other, cd_other, t_attr[i], pk, Jg, gs, dx);
      pl_flat[2 * i] = pk.x;
      pl_flat[2 * i + 1] = pk.y;
    }
    e += weights[5] * energy_attraction_pair(cg, cd, k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration,
                                             reparam, t_attr, pl_flat, attr_sigma, pair_beta);
  }
  return e;
}

}  // namespace trajopt
