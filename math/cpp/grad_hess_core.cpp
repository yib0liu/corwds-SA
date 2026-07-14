#include "grad_hess_core.h"

#include <algorithm>
#include <cmath>

#include "bspline.h"
#include "grid_sdf.h"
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

void clog_and_derivs(double xi, double x0, double& d1, double& d2) {
  d1 = 0.0;
  d2 = 0.0;
  if (xi > 0.0 && xi <= x0) clog_bowl_derivs(xi, x0, d1, d2);
}

std::vector<double> wall_nodes(int k_sp, int n_cp_sp, const std::vector<double>& U,
                               int wall_n_samples) {
  const int n_spans = n_cp_sp - k_sp + 1;
  const int per = std::max(3, wall_n_samples / std::max(n_spans, 1));
  std::vector<double> out;
  out.reserve(static_cast<size_t>(n_spans * per));
  for (int i = 0; i < n_spans; ++i) {
    const double a = U[static_cast<size_t>(k_sp - 1 + i)];
    const double b = U[static_cast<size_t>(k_sp + i)];
    for (int j = 0; j < per; ++j) {
      const double t = (per == 1) ? 0.0 : static_cast<double>(j) / static_cast<double>(per - 1);
      out.push_back(a + t * (b - a));
    }
  }
  return out;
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

void hess_d2_JtJ(int nr, int nc, const std::vector<double>& J, std::vector<double>& H, double w) {
  std::vector<double> block(static_cast<size_t>(nc * nc), 0.0);
  hess_d2norm_J(J, nc, block);
  for (int i = 0; i < nc; ++i)
    for (int j = 0; j < nc; ++j) H[static_cast<size_t>(i) * nc + j] += w * block[static_cast<size_t>(i * nc + j)];
}

void hess_d2N_dcd2(const Vec2& gss, const Vec2& gsss, const Vec2& dn, const std::vector<double>& dx,
                   std::vector<double>& Hdd, double w) {
  const double S = 2.0 * gss.sqnorm() + dn.dot(gsss);
  outer_add(Hdd, static_cast<int>(dx.size()), dx, dx, w * S);
}

void hess_d_dcd_gscg_dn(const std::vector<double>& gscg, const std::vector<double>& gss_cg, int nc,
                        const Vec2& dn, const Vec2& gss, const std::vector<double>& dx,
                        std::vector<double>& Hcd, double w) {
  const int nd = static_cast<int>(dx.size());
  for (int i = 0; i < nc; ++i) {
    const double coeff =
        (gscg[static_cast<size_t>(i)] * gss.x + gscg[static_cast<size_t>(nc + i)] * gss.y) * 2.0 +
        (gss_cg[static_cast<size_t>(i)] * dn.x + gss_cg[static_cast<size_t>(nc + i)] * dn.y);
    for (int j = 0; j < nd; ++j)
      Hcd[static_cast<size_t>(i) * nd + j] += w * coeff * dx[static_cast<size_t>(j)];
  }
}

std::tuple<std::vector<double>, std::vector<double>> grad_hess_velocity(
    const std::vector<double>& cg, const std::vector<double>& cd, int k_sp, int n_cp_sp, int k_tmp,
    int n_cp_tmp, double duration, const std::vector<double>& t_nodes, ReparamMode reparam,
    double v_target, double eps) {
  const Ctx ctx = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam);
  const auto w = quad_weights(t_nodes);
  const int nc = 2 * n_cp_sp;
  const int nd = n_cp_tmp;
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

    const Vec2 gsss = gamma_at(xi, cg, k_sp, n_cp_sp, ctx.Usp, 3);
    const Vec2 dn = dnorm_sq(gs);
    const double xdot2 = xdot * xdot;
    const double gs2 = gs.sqnorm();
    std::vector<double> d_xdot2(static_cast<size_t>(nd));
    for (int c = 0; c < nd; ++c) d_xdot2[static_cast<size_t>(c)] = 2.0 * xdot * dxd[static_cast<size_t>(c)];

    std::vector<double> h_cg_cg(static_cast<size_t>(nc * nc), 0.0);
    hess_d2norm_J(gscg, nc, h_cg_cg);
    for (auto& v : h_cg_cg) v *= xdot2;

    std::vector<double> v_nd(static_cast<size_t>(nd));
    for (int c = 0; c < nd; ++c) v_nd[static_cast<size_t>(c)] = dn.dot(gss) * dx[static_cast<size_t>(c)];
    std::vector<double> h_cd_cd(static_cast<size_t>(nd * nd), 0.0);
    outer_add(h_cd_cd, nd, dxd, dxd, gs2 * 2.0);
    outer_add(h_cd_cd, nd, v_nd, d_xdot2, 1.0);
    outer_add(h_cd_cd, nd, d_xdot2, v_nd, 1.0);
    hess_d2N_dcd2(gss, gsss, dn, dx, h_cd_cd, xdot2);

    std::vector<double> g_cg_vec;
    Jv(gscg, nc, dn, g_cg_vec);
    std::vector<double> h_cg_cd(static_cast<size_t>(nc * nd), 0.0);
    outer_add_rect(h_cg_cd, nc, nd, g_cg_vec, d_xdot2, 1.0);
    hess_d_dcd_gscg_dn(gscg, gss_cg, nc, dn, gss, dx, h_cg_cd, xdot2);

    if (v_target == 0.0) {
      std::vector<double> gc;
      Jv(gscg, nc, dn * xdot2, gc);
      axpy(g_cg, gc, wi);

      for (int c = 0; c < nd; ++c) {
        const double add = wi * (gs2 * d_xdot2[static_cast<size_t>(c)] +
                                 xdot2 * dn.dot(gss) * dx[static_cast<size_t>(c)]);
        g_cd[static_cast<size_t>(c)] += add;
      }

      for (size_t idx = 0; idx < h_cg_cg.size(); ++idx) Hcc[idx] += wi * h_cg_cg[idx];
      for (size_t idx = 0; idx < h_cd_cd.size(); ++idx) Hdd[idx] += wi * h_cd_cd[idx];
      for (size_t idx = 0; idx < h_cg_cd.size(); ++idx) Hcd[idx] += wi * h_cg_cd[idx];
    } else {
      double speed;
      std::vector<double> gc, dc;
      velocity_node(ctx, cg, cd, ti, eps, speed, gc, dc);
      const double coeff = 2.0 * (speed - v_target);
      axpy(g_cg, gc, wi * coeff);
      axpy(g_cd, dc, wi * coeff);
      const double alpha = (speed - v_target) / speed;

      outer_add(Hcc, nc, gc, gc, wi * 2.0);
      for (int i = 0; i < nc; ++i)
        for (int j = 0; j < nc; ++j) {
          const size_t idx = static_cast<size_t>(i * nc + j);
          Hcc[idx] += wi * alpha * (h_cg_cg[idx] - 2.0 * gc[static_cast<size_t>(i)] * gc[static_cast<size_t>(j)]);
        }

      outer_add(Hdd, nd, dc, dc, wi * 2.0);
      for (int i = 0; i < nd; ++i)
        for (int j = 0; j < nd; ++j) {
          const size_t idx = static_cast<size_t>(i * nd + j);
          Hdd[idx] += wi * alpha * (h_cd_cd[idx] - 2.0 * dc[static_cast<size_t>(i)] * dc[static_cast<size_t>(j)]);
        }

      for (int i = 0; i < nc; ++i)
        for (int j = 0; j < nd; ++j) {
          const size_t idx = static_cast<size_t>(i * nd + j);
          const double mix = 2.0 * gc[static_cast<size_t>(i)] * dc[static_cast<size_t>(j)] +
                           alpha * (h_cg_cd[idx] - 2.0 * gc[static_cast<size_t>(i)] * dc[static_cast<size_t>(j)]);
          Hcd[idx] += wi * mix;
        }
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

std::tuple<std::vector<double>, std::vector<double>> grad_hess_wall(
    const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad, const GridSDF& sdf,
    double d_wall, double wall_x0, int wall_n_samples) {
  const auto U = open_uniform_knots(n_cp_sp, k_sp);
  const auto s_nodes = wall_nodes(k_sp, n_cp_sp, U, wall_n_samples);
  const double inv_n = 1.0 / static_cast<double>(std::max(static_cast<int>(s_nodes.size()), 1));
  const int nc = 2 * n_cp_sp;
  const int n = nc + n_cd_pad;
  std::vector<double> gwc(static_cast<size_t>(nc), 0.0), Hwc(static_cast<size_t>(nc * nc), 0.0);
  for (double sj : s_nodes) {
    const Vec2 gamma = gamma_at(sj, cg, k_sp, n_cp_sp, U, 0);
    const double xi = sdf.distance(gamma) - d_wall;
    double dclog = 0.0, d2clog = 0.0;
    clog_and_derivs(xi, wall_x0, dclog, d2clog);
    const Vec2 dd = sdf.grad(gamma);
    std::vector<double> J;
    spatial_J(sj, k_sp, n_cp_sp, U, 0, J);
    std::vector<double> dxi_dcg;
    Jv(J, nc, dd, dxi_dcg);
    std::vector<double> gv;
    Jv(J, nc, dd * dclog, gv);
    axpy(gwc, gv, inv_n);
    outer_add(Hwc, nc, dxi_dcg, dxi_dcg, inv_n * d2clog);
  }
  std::vector<double> g(n, 0.0), H(static_cast<size_t>(n * n), 0.0);
  for (int i = 0; i < nc; ++i) g[static_cast<size_t>(i)] = gwc[static_cast<size_t>(i)];
  for (int i = 0; i < nc; ++i)
    for (int j = 0; j < nc; ++j) H[static_cast<size_t>(i) * n + j] = Hwc[static_cast<size_t>(i * nc + j)];
  return {g, H};
}

struct TrajState {
  Vec2 p{0, 0};
  Vec2 gs{0, 0};
  Vec2 gss{0, 0};
  std::vector<double> Jg;
  std::vector<double> Jd;
  std::vector<double> gscg;
  std::vector<double> dx;
};

void eval_traj_state(const Ctx& ctx, const std::vector<double>& cg, const std::vector<double>& cd, double ti,
                     TrajState& st) {
  const TempState ts = eval_temp(ctx.reparam, ti, ctx.duration, cd, ctx.k_tmp, ctx.n_cp_tmp, ctx.Utmp);
  st.p = gamma_at(ts.xi, cg, ctx.k_sp, ctx.n_cp_sp, ctx.Usp, 0);
  spatial_J(ts.xi, ctx.k_sp, ctx.n_cp_sp, ctx.Usp, 0, st.Jg);
  st.gs = gamma_at(ts.xi, cg, ctx.k_sp, ctx.n_cp_sp, ctx.Usp, 1);
  st.gss = gamma_at(ts.xi, cg, ctx.k_sp, ctx.n_cp_sp, ctx.Usp, 2);
  spatial_J(ts.xi, ctx.k_sp, ctx.n_cp_sp, ctx.Usp, 1, st.gscg);
  st.dx = ts.dx;
  const int nd = ctx.n_cp_tmp;
  st.Jd.assign(static_cast<size_t>(2 * nd), 0.0);
  for (int c = 0; c < nd; ++c) {
    st.Jd[static_cast<size_t>(c)] = st.gs.x * st.dx[static_cast<size_t>(c)];
    st.Jd[static_cast<size_t>(nd + c)] = st.gs.y * st.dx[static_cast<size_t>(c)];
  }
}

void hess_JtJ_cross(int nc_l, int nc_k, const std::vector<double>& Ja, const std::vector<double>& Jb,
                    std::vector<double>& H, double w) {
  for (int i = 0; i < nc_l; ++i)
    for (int j = 0; j < nc_k; ++j)
      H[static_cast<size_t>(i) * nc_k + j] +=
          w * (Ja[static_cast<size_t>(i)] * Jb[static_cast<size_t>(j)] +
               Ja[static_cast<size_t>(nc_l + i)] * Jb[static_cast<size_t>(nc_k + j)]);
}

void accumulate_pair_coll_attr(
    const TrajState& sk, const Vec2& pl, double wi, bool is_coll, double p1, double p2,
    int nc, int nd, std::vector<double>& g_cg, std::vector<double>& g_cd,
    std::vector<double>& H_cg_cg, std::vector<double>& H_cd_cd, std::vector<double>& H_cg_cd,
    std::vector<double>& H_cd_cg) {
  const Vec2 diff = sk.p - pl;
  const double d2 = diff.sqnorm();
  const double h1 = is_coll ? dh_coll(d2, p1, p2) : dh_attr(d2, p1, p2);
  const double h2 = is_coll ? d2h_coll(d2, p1, p2) : d2h_attr(d2, p1, p2);
  const Vec2 dd2 = diff * 2.0;
  std::vector<double> gc, dc;
  Jv(sk.Jg, nc, dd2, gc);
  Jv_Jd_dd2(sk.gs, sk.dx, dd2, dc);
  axpy(g_cg, gc, wi * h1);
  axpy(g_cd, dc, wi * h1);

  outer_add(H_cg_cg, nc, gc, gc, wi * h2);
  hess_d2_JtJ(2, nc, sk.Jg, H_cg_cg, wi * h1);
  outer_add(H_cd_cd, nd, dc, dc, wi * h2);
  hess_d2_JtJ(2, nd, sk.Jd, H_cd_cd, wi * h1);
  const double dd2_gss = dd2.dot(sk.gss);
  outer_add(H_cd_cd, nd, sk.dx, sk.dx, wi * h1 * dd2_gss);

  std::vector<double> mix(static_cast<size_t>(nc * nd), 0.0);
  outer_add_rect(mix, nc, nd, gc, dc, wi * h2);
  std::vector<double> jcross(static_cast<size_t>(nc * nd), 0.0);
  hess_JtJ_cross(nc, nd, sk.Jg, sk.Jd, jcross, wi * h1 * 2.0);
  for (size_t idx = 0; idx < mix.size(); ++idx) mix[idx] += jcross[idx];
  std::vector<double> dd2_gscg(static_cast<size_t>(nc), 0.0);
  for (int a = 0; a < nc; ++a)
    dd2_gscg[static_cast<size_t>(a)] =
        dd2.x * sk.gscg[static_cast<size_t>(a)] + dd2.y * sk.gscg[static_cast<size_t>(nc + a)];
  outer_add_rect(mix, nc, nd, dd2_gscg, sk.dx, wi * h1);
  for (int i = 0; i < nc; ++i)
    for (int j = 0; j < nd; ++j) {
      H_cg_cd[static_cast<size_t>(i) * nd + j] += mix[static_cast<size_t>(i * nd + j)];
      H_cd_cg[static_cast<size_t>(j) * nc + i] += mix[static_cast<size_t>(i * nd + j)];
    }
}

void accumulate_cross_coll_attr(const TrajState& sk, const TrajState& sl, double wi, bool is_coll,
                                double p1, double p2, int nc_k, int nd_k, int nc_l, int nd_l,
                                std::vector<double>& H_cg_cg, std::vector<double>& H_cg_cd,
                                std::vector<double>& H_cd_cg, std::vector<double>& H_cd_cd) {
  const Vec2 diff = sk.p - sl.p;
  const double d2 = diff.sqnorm();
  const double h1 = is_coll ? dh_coll(d2, p1, p2) : dh_attr(d2, p1, p2);
  const double h2 = is_coll ? d2h_coll(d2, p1, p2) : d2h_attr(d2, p1, p2);
  const Vec2 dd2_k = diff * 2.0;
  const Vec2 dd2_l2 = (sl.p - sk.p) * 2.0;
  std::vector<double> gc_k, gc_l, dc_k, dc_l;
  Jv(sk.Jg, nc_k, dd2_k, gc_k);
  Jv(sl.Jg, nc_l, dd2_l2, gc_l);
  Jv_Jd_dd2(sk.gs, sk.dx, dd2_k, dc_k);
  Jv_Jd_dd2(sl.gs, sl.dx, dd2_l2, dc_l);

  outer_add_rect(H_cg_cg, nc_l, nc_k, gc_l, gc_k, wi * h2);
  hess_JtJ_cross(nc_l, nc_k, sl.Jg, sk.Jg, H_cg_cg, wi * h1 * (-2.0));
  outer_add_rect(H_cd_cg, nc_l, nd_k, gc_l, dc_k, wi * h2);
  hess_JtJ_cross(nc_l, nd_k, sl.Jg, sk.Jd, H_cd_cg, wi * h1 * (-2.0));
  outer_add_rect(H_cg_cd, nd_l, nc_k, dc_l, gc_k, wi * h2);
  hess_JtJ_cross(nd_l, nc_k, sl.Jd, sk.Jg, H_cg_cd, wi * h1 * (-2.0));
  outer_add_rect(H_cd_cd, nd_l, nd_k, dc_l, dc_k, wi * h2);
  hess_JtJ_cross(nd_l, nd_k, sl.Jd, sk.Jd, H_cd_cd, wi * h1 * (-2.0));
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
  std::vector<double> H_cg_cg(static_cast<size_t>(nc * nc), 0.0), H_cd_cd(static_cast<size_t>(nd * nd), 0.0),
      H_cg_cd(static_cast<size_t>(nc * nd), 0.0), H_cd_cg(static_cast<size_t>(nd * nc), 0.0);
  TrajState sk;
  for (size_t i = 0; i < t_nodes.size(); ++i) {
    eval_traj_state(ctx, cg_k, cd_k, t_nodes[i], sk);
    const Vec2 pl{p_l_flat[2 * i], p_l_flat[2 * i + 1]};
    accumulate_pair_coll_attr(sk, pl, w[i], true, tau, beta, nc, nd, g_cg, g_cd, H_cg_cg, H_cd_cd, H_cg_cd,
                              H_cd_cg);
  }
  std::vector<double> g, H;
  pack_flat(g_cg, g_cd, g);
  pack_hess(nc, nd, H_cg_cg, H_cd_cd, H_cg_cd, H);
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
  std::vector<double> H_cg_cg(nc * nc, 0.0), H_cd_cd(nd * nd, 0.0), H_cg_cd(nc * nd, 0.0),
      H_cd_cg(nd * nc, 0.0);
  TrajState sk;
  for (size_t i = 0; i < t_nodes.size(); ++i) {
    eval_traj_state(ctx, cg_k, cd_k, t_nodes[i], sk);
    const Vec2 pl{p_l_flat[2 * i], p_l_flat[2 * i + 1]};
    accumulate_pair_coll_attr(sk, pl, w[i], false, sigma, beta, nc, nd, g_cg, g_cd, H_cg_cg, H_cd_cd,
                              H_cg_cd, H_cd_cg);
  }
  std::vector<double> g, H;
  pack_flat(g_cg, g_cd, g);
  pack_hess(nc, nd, H_cg_cg, H_cd_cd, H_cg_cd, H);
  return {g, H};
}

std::tuple<std::vector<double>, std::vector<double>> analytic_grad_hess_full(
    const std::vector<double>& cg, const std::vector<double>& cd, int k_sp, int n_cp_sp,
    int k_tmp, int n_cp_tmp, double duration, ReparamMode reparam,
    const std::vector<double>& t_nodes, const std::vector<double>& s_nodes, double pstar_x,
    double pstar_y, const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples,
    double v_target, const std::vector<double>& cg_other, const std::vector<double>& cd_other,
    int k_sp_other, int n_cp_sp_other, int k_tmp_other, int n_cp_tmp_other, double duration_other,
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
    auto [gw, Hw] = grad_hess_wall(cg, k_sp, n_cp_sp, n_cp_tmp, sdf, d_wall, wall_x0, wall_n_samples);
    add_term(gw, Hw, weights[3]);
  }
  if (weights[4]) {
    std::vector<double> pl_flat(t_coll.size() * 2);
    const Ctx ctx_o = make_ctx(k_sp_other, n_cp_sp_other, k_tmp_other, n_cp_tmp_other,
                               duration_other, reparam_other);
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
    const Ctx ctx_o = make_ctx(k_sp_other, n_cp_sp_other, k_tmp_other, n_cp_tmp_other,
                               duration_other, reparam_other);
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

double energy_wall(const std::vector<double>& cg, int k_sp, int n_cp_sp, const GridSDF& sdf,
                   double d_wall, double wall_x0, int wall_n_samples) {
  const auto U = open_uniform_knots(n_cp_sp, k_sp);
  const auto s_nodes = wall_nodes(k_sp, n_cp_sp, U, wall_n_samples);
  if (s_nodes.empty()) return 0.0;
  double e = 0.0;
  for (double sj : s_nodes) {
    const Vec2 gamma = gamma_at(sj, cg, k_sp, n_cp_sp, U, 0);
    e += clog_energy(sdf.distance(gamma) - d_wall, wall_x0);
  }
  return e / static_cast<double>(s_nodes.size());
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
                   double pstar_x, double pstar_y, const GridSDF& sdf, double d_wall,
                   double wall_x0, int wall_n_samples, double v_target,
                   const std::vector<double>& cg_other, const std::vector<double>& cd_other,
                   int k_sp_other, int n_cp_sp_other, int k_tmp_other, int n_cp_tmp_other,
                   double duration_other, ReparamMode reparam_other, const std::vector<double>& t_coll,
                   const std::vector<double>& t_attr, double coll_tau, double pair_beta,
                   double attr_sigma, const std::vector<double>& weights, double eps) {
  double e = 0.0;
  if (weights[0])
    e += weights[0] * energy_velocity(cg, cd, k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, t_nodes,
                                      reparam, v_target, eps);
  if (weights[1]) e += weights[1] * energy_length(cg, k_sp, n_cp_sp, s_nodes);
  if (weights[2]) e += weights[2] * energy_target(cg, k_sp, n_cp_sp, pstar_x, pstar_y);
  if (weights[3])
    e += weights[3] * energy_wall(cg, k_sp, n_cp_sp, sdf, d_wall, wall_x0, wall_n_samples);
  if (weights[4]) {
    std::vector<double> pl_flat(t_coll.size() * 2);
    const Ctx ctx_o = make_ctx(k_sp_other, n_cp_sp_other, k_tmp_other, n_cp_tmp_other,
                               duration_other, reparam_other);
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
    const Ctx ctx_o = make_ctx(k_sp_other, n_cp_sp_other, k_tmp_other, n_cp_tmp_other,
                               duration_other, reparam_other);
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

std::tuple<std::vector<double>, std::vector<double>> grad_hess_two_agent_pair(
    const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a, int n_cp_sp_a,
    int k_tmp_a, int n_cp_tmp_a, double duration_a, ReparamMode reparam_a,
    const std::vector<double>& cg_b, const std::vector<double>& cd_b, int k_sp_b, int n_cp_sp_b,
    int k_tmp_b, int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
    const std::vector<double>& t_nodes, bool is_coll, double p1, double p2) {
  const Ctx ctx_a = make_ctx(k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a, reparam_a);
  const Ctx ctx_b = make_ctx(k_sp_b, n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b, reparam_b);
  const int nc_a = n_cg(n_cp_sp_a), nd_a = n_cp_tmp_a;
  const int nc_b = n_cg(n_cp_sp_b), nd_b = n_cp_tmp_b;
  const int n_a = nc_a + nd_a, n_b = nc_b + nd_b;
  const int n = n_a + n_b;

  std::vector<double> pl_b(t_nodes.size() * 2), pl_a(t_nodes.size() * 2);
  for (size_t i = 0; i < t_nodes.size(); ++i) {
    Vec2 pb, pa, gs;
    std::vector<double> Jg, dx;
    eval_pk_Jg(ctx_b, cg_b, cd_b, t_nodes[i], pb, Jg, gs, dx);
    pl_b[2 * i] = pb.x;
    pl_b[2 * i + 1] = pb.y;
    eval_pk_Jg(ctx_a, cg_a, cd_a, t_nodes[i], pa, Jg, gs, dx);
    pl_a[2 * i] = pa.x;
    pl_a[2 * i + 1] = pa.y;
  }

  std::vector<double> ga, Haa, gb, Hbb;
  if (is_coll) {
    std::tie(ga, Haa) = grad_hess_collision_pair(cg_a, cd_a, k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a,
                                                 duration_a, reparam_a, t_nodes, pl_b, p1, p2);
    std::tie(gb, Hbb) = grad_hess_collision_pair(cg_b, cd_b, k_sp_b, n_cp_sp_b, k_tmp_b, n_cp_tmp_b,
                                                 duration_b, reparam_b, t_nodes, pl_a, p1, p2);
  } else {
    std::tie(ga, Haa) = grad_hess_attraction_pair(cg_a, cd_a, k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a,
                                                  duration_a, reparam_a, t_nodes, pl_b, p1, p2);
    std::tie(gb, Hbb) = grad_hess_attraction_pair(cg_b, cd_b, k_sp_b, n_cp_sp_b, k_tmp_b, n_cp_tmp_b,
                                                  duration_b, reparam_b, t_nodes, pl_a, p1, p2);
  }

  std::vector<double> H_ba(static_cast<size_t>(n_b * n_a), 0.0), H_ab(static_cast<size_t>(n_a * n_b), 0.0);
  std::vector<double> Hba_cc(nc_b * nc_a, 0.0), Hba_cd(nd_b * nc_a, 0.0), Hba_dc(nc_b * nd_a, 0.0),
      Hba_dd(nd_b * nd_a, 0.0);
  std::vector<double> Hab_cc(nc_a * nc_b, 0.0), Hab_cd(nd_a * nc_b, 0.0), Hab_dc(nc_a * nd_b, 0.0),
      Hab_dd(nd_a * nd_b, 0.0);
  const auto w = quad_weights(t_nodes);
  TrajState sa, sb;
  for (size_t i = 0; i < t_nodes.size(); ++i) {
    const double wi = w[i];
    eval_traj_state(ctx_a, cg_a, cd_a, t_nodes[i], sa);
    eval_traj_state(ctx_b, cg_b, cd_b, t_nodes[i], sb);
    accumulate_cross_coll_attr(sa, sb, wi, is_coll, p1, p2, nc_a, nd_a, nc_b, nd_b, Hba_cc, Hba_cd,
                               Hba_dc, Hba_dd);
    accumulate_cross_coll_attr(sb, sa, wi, is_coll, p1, p2, nc_b, nd_b, nc_a, nd_a, Hab_cc, Hab_cd,
                               Hab_dc, Hab_dd);
  }

  std::vector<double> g(n, 0.0), H(static_cast<size_t>(n * n), 0.0);
  for (int i = 0; i < n_a; ++i) g[static_cast<size_t>(i)] = ga[static_cast<size_t>(i)];
  for (int i = 0; i < n_b; ++i) g[static_cast<size_t>(n_a + i)] = gb[static_cast<size_t>(i)];
  for (int i = 0; i < n_a; ++i)
    for (int j = 0; j < n_a; ++j) H[static_cast<size_t>(i) * n + j] = Haa[static_cast<size_t>(i * n_a + j)];
  for (int i = 0; i < n_b; ++i)
    for (int j = 0; j < n_b; ++j)
      H[static_cast<size_t>(n_a + i) * n + (n_a + j)] = Hbb[static_cast<size_t>(i * n_b + j)];
  add_block(H_ba, n_a, 0, 0, nc_b, nc_a, Hba_cc, 1.0);
  add_block(H_ba, n_a, nc_b, 0, nd_b, nc_a, Hba_cd, 1.0);
  add_block(H_ba, n_a, 0, nc_a, nc_b, nd_a, Hba_dc, 1.0);
  add_block(H_ba, n_a, nc_b, nc_a, nd_b, nd_a, Hba_dd, 1.0);
  add_block(H_ab, n_b, 0, 0, nc_a, nc_b, Hab_cc, 1.0);
  add_block(H_ab, n_b, nc_a, 0, nd_a, nc_b, Hab_cd, 1.0);
  add_block(H_ab, n_b, 0, nc_b, nc_a, nd_b, Hab_dc, 1.0);
  add_block(H_ab, n_b, nc_a, nc_b, nd_a, nd_b, Hab_dd, 1.0);
  for (int i = 0; i < n_b; ++i)
    for (int j = 0; j < n_a; ++j) H[static_cast<size_t>(n_a + i) * n + j] = H_ba[static_cast<size_t>(i * n_a + j)];
  for (int i = 0; i < n_a; ++i)
    for (int j = 0; j < n_b; ++j) H[static_cast<size_t>(i) * n + (n_a + j)] = H_ab[static_cast<size_t>(i * n_b + j)];
  return {g, H};
}

std::tuple<std::vector<double>, std::vector<double>> grad_hess_collision(
    const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a, int n_cp_sp_a,
    int k_tmp_a, int n_cp_tmp_a, double duration_a, ReparamMode reparam_a,
    const std::vector<double>& cg_b, const std::vector<double>& cd_b, int k_sp_b, int n_cp_sp_b,
    int k_tmp_b, int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
    const std::vector<double>& t_nodes, double tau, double beta) {
  return grad_hess_two_agent_pair(cg_a, cd_a, k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a, reparam_a,
                                  cg_b, cd_b, k_sp_b, n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b, reparam_b,
                                  t_nodes, true, tau, beta);
}

std::tuple<std::vector<double>, std::vector<double>> grad_hess_attraction(
    const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a, int n_cp_sp_a,
    int k_tmp_a, int n_cp_tmp_a, double duration_a, ReparamMode reparam_a,
    const std::vector<double>& cg_b, const std::vector<double>& cd_b, int k_sp_b, int n_cp_sp_b,
    int k_tmp_b, int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
    const std::vector<double>& t_nodes, double sigma, double beta) {
  return grad_hess_two_agent_pair(cg_a, cd_a, k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a, reparam_a,
                                  cg_b, cd_b, k_sp_b, n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b, reparam_b,
                                  t_nodes, false, sigma, beta);
}

std::tuple<std::vector<double>, std::vector<double>> grad_hess_cd_penalty(
    const std::vector<double>& cd, int n_cg, double /*box_weight*/, double /*mono_weight*/) {
  // TODO: implement softplus box+mono (skip pinned cd[0] for box)
  const int n_cd = static_cast<int>(cd.size());
  const int n = n_cg + n_cd;
  return {std::vector<double>(static_cast<size_t>(n), 0.0),
          std::vector<double>(static_cast<size_t>(n * n), 0.0)};
}

}  // namespace trajopt
