#include "grad_hess_core.h"

#include <algorithm>
#include <cmath>

#include "bspline.h"
#include "grid_sdf.h"
#include "math_vec.h"

namespace trajopt {

// clog barrier width for the collision term, mirroring wall_x0. Set from the entry
// points; the pair helpers read it instead of taking one more arg.
static thread_local double g_coll_x0 = 0.06;

// B2 smoothing width δ_m for the C² mono candidate. 0 = the A-stage relu(−u)² form.
// Process-wide for the same reason g_coll_x0 is: the mono helpers are called from deep inside
// the per-agent loops, so threading one more scalar through six entry signatures (and the
// pybind ENTRY_* macros) is not worth it. Python sets it from CONFIG `mono_delta` on every
// call, so the two backends cannot drift.
//
// This is NOT a renaming of cd_mono_xdot_eps: that one is an active-set THRESHOLD (a hard
// switch), this one is a smoothing WIDTH.
static thread_local double g_mono_delta = 0.0;

void set_mono_delta(double delta) { g_mono_delta = delta; }

// B1 squared-speed candidate: off by default. Same process-wide mechanism -- the mono
// helpers are called from inside the per-agent loops and the entry-point signature is a long
// positional list, so a setter keeps the ENTRY_* macros and six signatures untouched.
static thread_local bool g_vel_squared = false;
static thread_local double g_vel_beta_v = 100.0;

void set_vel_b1(bool squared, double beta_v) {
  g_vel_squared = squared;
  g_vel_beta_v = beta_v;
}

/** ψ_δ and its first two derivatives at z = −u (z > 0 means the agent is moving backwards).

      z ≤ 0 : 0          0 < z < δ : z³/(3δ)          z ≥ δ : z² − δz + δ²/3

    Value, ψ′ and ψ″ are continuous at both 0 and δ, so the term is C² and its Hessian is PSD
    everywhere -- unlike relu(−u)² gated by a hard epsilon, which is C¹ and kinks at u = −ε. */
struct PsiC2 {
  double v, d1, d2;
};

static inline PsiC2 psi_c2(double z, double delta) {
  if (z <= 0.0) return {0.0, 0.0, 0.0};
  if (z < delta) return {z * z * z / (3.0 * delta), z * z / delta, 2.0 * z / delta};
  return {z * z - delta * z + delta * delta / 3.0, 2.0 * z - delta, 2.0};
}

/** Support boundary of the collision barrier in d² units: d > 2*tau + x0 -> no term. */
static inline double coll_sup2(double tau) {
  const double s = 2.0 * tau + g_coll_x0;
  return s * s;
}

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
  // Normalised IPC barrier b = -(t-1)² ln t, t = x/x0, r = (t-1)/t:
  //   b'  = -(t-1)(2 ln t + r) / x0
  //   b'' = -(2 ln t + 4r - r²) / x0²
  const double t = (x > 0.0 ? x : 1e-12) / x0;
  const double lr = std::log(t);
  const double tm1 = t - 1.0;
  const double r = tm1 / t;
  d1 = -tm1 * (2.0 * lr + r) / x0;
  d2 = -(2.0 * lr + 4.0 * r - r * r) / (x0 * x0);
}

void clog_and_derivs(double xi, double x0, double& d1, double& d2) {
  d1 = 0.0;
  d2 = 0.0;
  if (xi < x0) clog_bowl_derivs(xi, x0, d1, d2);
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
                   std::vector<double>& dc, bool& flat) {
  const TempState ts = eval_temp(ctx.reparam, ti, ctx.duration, cd, ctx.k_tmp, ctx.n_cp_tmp, ctx.Utmp);
  const double xi = ts.xi, xdot = ts.xdot;
  const Vec2 gs = gamma_at(xi, cg, ctx.k_sp, ctx.n_cp_sp, ctx.Usp, 1);
  const Vec2 gss = gamma_at(xi, cg, ctx.k_sp, ctx.n_cp_sp, ctx.Usp, 2);
  const int nc = n_cg(ctx.n_cp_sp);
  std::vector<double> gscg;
  spatial_J(xi, ctx.k_sp, ctx.n_cp_sp, ctx.Usp, 1, gscg);
  const Vec2 pd{gs.x * xdot, gs.y * xdot};
  const double raw = pd.norm();
  speed = std::max(raw, eps);
  // The density is h(max(||p_dot||, eps)): on the open ball ||p_dot|| < eps it is the constant
  // h(eps), so gradient and Hessian are identically zero there -- not h'(eps)/eps. At
  // ||p_dot|| == eps the composite kinks; we take the flat side and claim no classical Hessian
  // on that surface. Mirrors Python grad_hess._velocity_node_speed.
  flat = (raw <= eps);
  const double inv = flat ? 0.0 : 1.0 / speed;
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

/**
 * Collision barrier gap: both agents contribute a body half-width, so contact is at
 * d = 2*tau (the wall term subtracts one, d_sdf - d_wall). Barrier width is g_coll_x0.
 * The signed distance is u = d - 2*tau; contact is at u = 0.
 */
static inline double coll_gap(double d, double tau) { return d - 2.0 * tau; }

/** IPC barrier on a signed gap u (constraint face at u=0), NORMALISED by the barrier width:

 *      b(u) = -((u/d_hat) - 1)^2 log(u/d_hat)   for 0 < u < d_hat,   0 for u >= d_hat.
 *
 *  THE one barrier shape in the tree: collision (u = d - 2*tau), wall (u = sdf - d_wall) and the
 *  c_d box (u = c_d, 1 - c_d) all use it, each with its own width x0 = d_hat.
 *
 *  The normalisation IS the IPC stiffness kappa, derived from the width rather than hand-tuned:
 *  kappa * b_strict(u) = b(u) with kappa = 1/d_hat^2, because
 *  b_strict(u) = -(u-d_hat)^2 log(u/d_hat) = d_hat^2 * b(u). Since b depends on u only through
 *  t = u/d_hat, every term's magnitude is a pure number, INDEPENDENT of its width: at u = x0/10
 *  all three read 1.865 whether x0 is 0.06 or 1e-4. Dropping kappa (evaluating b_strict) makes a
 *  term's magnitude scale with x0^2 -- 3.6e-3 for the wall, 1e-8 for the box -- which silently
 *  switches those constraints off. Do not switch forms without re-calibrating.
 *
 *  C^2 at u = d_hat (b = b' = b'' = 0) and divergent to +inf with a non-zero outward gradient as
 *  u -> 0+, so there is no dead branch and no constant hard-wall face anywhere. Penetration is
 *  clamped to a tiny positive gap only to keep log defined; the CCD step limit and the c_d box
 *  step cap keep u > 0 at every accepted step. */
static const double kIpcEps = 1e-12;

double ipc_barrier_energy(double u, double x0) {
  if (u >= x0) return 0.0;
  const double t = (u > 0.0 ? u : kIpcEps) / x0;
  return -(t - 1.0) * (t - 1.0) * std::log(t);
}

void ipc_barrier_derivs(double u, double x0, double& d1, double& d2) {
  d1 = 0.0;
  d2 = 0.0;
  if (u >= x0) return;
  const double t = (u > 0.0 ? u : kIpcEps) / x0;
  const double lr = std::log(t);
  const double tm1 = t - 1.0;
  const double r = tm1 / t;
  // NORMALISED form b(t) = -(t-1)² ln t with t = u/x0:
  //   db/du   = -(t-1)(2 ln t + r) / x0
  //   d²b/du² = -(2 ln t + 4r - r²) / x0²
  d1 = -tm1 * (2.0 * lr + r) / x0;                    // db/du
  d2 = -(2.0 * lr + 4.0 * r - r * r) / (x0 * x0);     // d²b/du²
}

double dh_coll(double d2, double tau) {
  // The pair layers differentiate in q = d², so chain through d = sqrt(q):
  //   dh/dq = b'(u) / (2d),   u = d - 2*tau   (official IPC barrier b)
  const double d = std::sqrt(d2);
  if (d <= 0.0) return 0.0;  // exact coincidence: keep the flat branch (as for wall)
  double f1 = 0.0, f2 = 0.0;
  ipc_barrier_derivs(coll_gap(d, tau), g_coll_x0, f1, f2);
  (void)f2;
  return f1 / (2.0 * d);
}

double d2h_coll(double d2, double tau) {
  //   d²h/dq² = b''(u) / (4d²) - b'(u) / (4d³)
  const double d = std::sqrt(d2);
  if (d <= 0.0) return 0.0;
  double f1 = 0.0, f2 = 0.0;
  ipc_barrier_derivs(coll_gap(d, tau), g_coll_x0, f1, f2);
  return f2 / (4.0 * d2) - f1 / (4.0 * d2 * d);
}

// Pseudo-Huber on the excess e = max(d - sigma, 0): h = sigma²(sqrt(1 + e²/sigma²) - 1).
// Its gradient w.r.t. d saturates at sigma (bounded) instead of growing like 2d, so a far-away
// pair is pulled with a bounded force and no longer slams into the collision barrier (while
// still being pulled -- unlike the exponentially saturating form, whose pull vanishes).
// `beta` is unused: this form's width IS sigma. It stays in the signature so the config
// plumbing, every caller and the docs are untouched. Mirrors grad_hess.h_attr etc.
double dh_attr(double d2, double sigma, double beta) {
  (void)beta;
  const double r = std::sqrt(d2);
  if (r <= 0.0) return 0.0;
  const double e = (r > sigma) ? (r - sigma) : 0.0;
  if (e <= 0.0) return 0.0;
  return (e / std::sqrt(1.0 + e * e / (sigma * sigma))) / (2.0 * r);
}

double d2h_attr(double d2, double sigma, double beta) {
  (void)beta;
  const double r = std::sqrt(d2);
  if (r <= 0.0) return 0.0;
  const double e = (r > sigma) ? (r - sigma) : 0.0;
  if (e <= 0.0) return 0.0;
  const double s2 = 1.0 + e * e / (sigma * sigma);
  const double rs = std::sqrt(s2);
  return 1.0 / (4.0 * d2 * s2 * rs) - e / (4.0 * r * r * r * rs);
}

double softplus(double z) {
  // One identity for every z, matching Python grad_hess.softplus:
  //   softplus(z) = max(z, 0) + log1p(exp(-|z|))
  // The old form switched to z / exp(z) at |z| > 20 while derivatives used the FULL sigmoid,
  // so the value and its derivative came from two different expressions near the switch.
  // exp() is always of a non-positive argument, so this cannot overflow.
  return (z > 0.0 ? z : 0.0) + std::log1p(std::exp(-std::fabs(z)));
}

double clog_energy(double x, double x0) {
  return ipc_barrier_energy(x, x0);
}

double softplus_sq(double z) {
  const double sp = softplus(z);
  return sp * sp;
}

double d_softplus_sq(double z) {
  return 2.0 * softplus(z) * sigmoid(z);
}

double d2_softplus_sq(double z) {
  const double sp = softplus(z);
  const double s = sigmoid(z);
  return 2.0 * s * s + 2.0 * sp * s * (1.0 - s);
}

void vel_box_d1_d2(double speed, double v_max, double vel_beta, double& d1,
                   double& d2) {
  const double z_hi = vel_beta * (speed - v_max);
  d1 = d_softplus_sq(z_hi) / vel_beta;
  d2 = d2_softplus_sq(z_hi);
}

double h_coll_energy(double d2, double tau) {
  return ipc_barrier_energy(coll_gap(std::sqrt(d2), tau), g_coll_x0);
}

double h_attr_energy(double d2, double sigma, double beta) {
  (void)beta;
  const double r = std::sqrt(d2);
  const double e = (r > sigma) ? (r - sigma) : 0.0;
  return sigma * sigma * (std::sqrt(1.0 + e * e / (sigma * sigma)) - 1.0);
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

void accumulate_cross_coll_attr(const TrajState& sk, const TrajState& sl, double wi, bool is_coll,
                                double p1, double p2, int nc_k, int nd_k, int nc_l, int nd_l,
                                std::vector<double>& H_cg_cg, std::vector<double>& H_cg_cd,
                                std::vector<double>& H_cd_cg, std::vector<double>& H_cd_cd) {
  const Vec2 diff = sk.p - sl.p;
  const double d2 = diff.sqnorm();
  if (is_coll && d2 > coll_sup2(p1)) return;
  const double h1 = is_coll ? dh_coll(d2, p1) : dh_attr(d2, p1, p2);
  const double h2 = is_coll ? d2h_coll(d2, p1) : d2h_attr(d2, p1, p2);
  if (h1 == 0.0 && h2 == 0.0) return;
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

// B1: q = ṗᵀṗ, r = q − v_max², η = σ(β_v r), ℓ = softplus(β_v r)/β_v
//   ∇_ṗℓ = 2η ṗ
//   H_ṗ   = 2η I₂ + 4β_v η(1−η) ṗṗᵀ
//   H_z   = Jᵀ H_ṗ J + Σ_μ (∇_ṗℓ)_μ ∇²_z ṗ_μ
// No norm is taken, so unlike the A-stage box there is no max(‖ṗ‖, ε) and no kink at a
// standstill. The Σ_μ term is mandatory: dropping it leaves a Gauss–Newton approximation,
// not the Hessian. Mirrors Python grad_hess._velocity_b1_node.
struct VelB1 {
  double ell;
  std::vector<double> g_cg, g_cd, Hcc, Hdd, Hcd;
};

VelB1 velocity_b1_node(const Ctx& ctx, const std::vector<double>& cg, const std::vector<double>& cd,
                       double ti, int k_sp, int n_cp_sp, int k_tmp, int n_cp_tmp, double duration,
                       ReparamMode reparam, double v_max, double beta_v) {
  const int nc = 2 * n_cp_sp, nd = n_cp_tmp;
  const TempState ts = eval_temp(reparam, ti, duration, cd, k_tmp, n_cp_tmp, ctx.Utmp);
  const double xi = ts.xi, xdot = ts.xdot;
  const Vec2 gs = gamma_at(xi, cg, k_sp, n_cp_sp, ctx.Usp, 1);
  const Vec2 gss = gamma_at(xi, cg, k_sp, n_cp_sp, ctx.Usp, 2);
  const Vec2 gsss = gamma_at(xi, cg, k_sp, n_cp_sp, ctx.Usp, 3);
  std::vector<double> gscg, gss_cg;
  spatial_J(xi, k_sp, n_cp_sp, ctx.Usp, 1, gscg);
  spatial_J(xi, k_sp, n_cp_sp, ctx.Usp, 2, gss_cg);
  const std::vector<double>& dx = ts.dx;
  const std::vector<double>& dxd = ts.dxd;

  const Vec2 pd{gs.x * xdot, gs.y * xdot};
  const double r = pd.sqnorm() - v_max * v_max;
  const double eta = sigmoid(beta_v * r);
  const double a1 = 2.0 * eta;
  const double a2 = 4.0 * beta_v * eta * (1.0 - eta);
  const Vec2 gp{a1 * pd.x, a1 * pd.y};
  const double Hp[2][2] = {{a1 + a2 * pd.x * pd.x, a2 * pd.x * pd.y},
                           {a2 * pd.x * pd.y, a1 + a2 * pd.y * pd.y}};

  // J = ∂ṗ/∂z stored μ-major: Jcg[mu*nc + i], Jcd[mu*nd + j]
  std::vector<double> Jcg(static_cast<size_t>(2 * nc), 0.0);
  std::vector<double> Jcd(static_cast<size_t>(2 * nd), 0.0);
  for (int i = 0; i < nc; ++i) {
    Jcg[static_cast<size_t>(i)] = xdot * gscg[static_cast<size_t>(i)];
    Jcg[static_cast<size_t>(nc + i)] = xdot * gscg[static_cast<size_t>(nc + i)];
  }
  for (int j = 0; j < nd; ++j) {
    Jcd[static_cast<size_t>(j)] = gs.x * dxd[static_cast<size_t>(j)] + xdot * gss.x * dx[static_cast<size_t>(j)];
    Jcd[static_cast<size_t>(nd + j)] = gs.y * dxd[static_cast<size_t>(j)] + xdot * gss.y * dx[static_cast<size_t>(j)];
  }

  VelB1 out;
  out.ell = softplus(beta_v * r) / beta_v;
  Jv(Jcg, nc, gp, out.g_cg);
  Jv(Jcd, nd, gp, out.g_cd);
  out.Hcc.assign(static_cast<size_t>(nc * nc), 0.0);
  out.Hdd.assign(static_cast<size_t>(nd * nd), 0.0);
  out.Hcd.assign(static_cast<size_t>(nc * nd), 0.0);
  for (int i = 0; i < nc; ++i)
    for (int j = 0; j < nc; ++j) {
      double acc = 0.0;
      for (int mu = 0; mu < 2; ++mu)
        for (int nu = 0; nu < 2; ++nu)
          acc += Jcg[static_cast<size_t>(mu * nc + i)] * Hp[mu][nu] * Jcg[static_cast<size_t>(nu * nc + j)];
      out.Hcc[static_cast<size_t>(i * nc + j)] = acc;
    }
  for (int i = 0; i < nd; ++i)
    for (int j = 0; j < nd; ++j) {
      double acc = 0.0;
      for (int mu = 0; mu < 2; ++mu)
        for (int nu = 0; nu < 2; ++nu)
          acc += Jcd[static_cast<size_t>(mu * nd + i)] * Hp[mu][nu] * Jcd[static_cast<size_t>(nu * nd + j)];
      out.Hdd[static_cast<size_t>(i * nd + j)] = acc;
    }
  for (int i = 0; i < nc; ++i)
    for (int j = 0; j < nd; ++j) {
      double acc = 0.0;
      for (int mu = 0; mu < 2; ++mu)
        for (int nu = 0; nu < 2; ++nu)
          acc += Jcg[static_cast<size_t>(mu * nc + i)] * Hp[mu][nu] * Jcd[static_cast<size_t>(nu * nd + j)];
      out.Hcd[static_cast<size_t>(i * nd + j)] = acc;
    }
  // Σ_μ (∇_ṗℓ)_μ ∇²_z ṗ_μ:
  //   cg-cg : 0
  //   cd-cd : (gp·γsss)·ẋ·dx dxᵀ + (gp·γss)·(dx dxdᵀ + dxd dxᵀ)
  //   cg-cd : ẋ·c₂ dxᵀ + c₁ dxdᵀ ,  c₁ = gscgᵀ gp , c₂ = gss_cgᵀ gp
  std::vector<double> c1, c2;
  Jv(gscg, nc, gp, c1);
  Jv(gss_cg, nc, gp, c2);
  const double gp_gsss = gp.dot(gsss), gp_gss = gp.dot(gss);
  for (int i = 0; i < nd; ++i)
    for (int j = 0; j < nd; ++j)
      out.Hdd[static_cast<size_t>(i * nd + j)] +=
          gp_gsss * xdot * dx[static_cast<size_t>(i)] * dx[static_cast<size_t>(j)] +
          gp_gss * (dx[static_cast<size_t>(i)] * dxd[static_cast<size_t>(j)] +
                    dxd[static_cast<size_t>(i)] * dx[static_cast<size_t>(j)]);
  for (int i = 0; i < nc; ++i)
    for (int j = 0; j < nd; ++j)
      out.Hcd[static_cast<size_t>(i * nd + j)] +=
          xdot * c2[static_cast<size_t>(i)] * dx[static_cast<size_t>(j)] +
          c1[static_cast<size_t>(i)] * dxd[static_cast<size_t>(j)];
  return out;
}

double energy_velocity(const std::vector<double>& cg, const std::vector<double>& cd, int k_sp,
                       int n_cp_sp, int k_tmp, int n_cp_tmp, double duration,
                       const std::vector<double>& t_nodes, ReparamMode reparam, double v_max, double vel_beta, double eps) {
  if (g_vel_squared) {
    const Ctx c0 = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam);
    const auto wq = quad_weights(t_nodes);
    double eb = 0.0;
    for (size_t qi = 0; qi < t_nodes.size(); ++qi) {
      const TempState ts = eval_temp(reparam, t_nodes[qi], duration, cd, k_tmp, n_cp_tmp, c0.Utmp);
      const Vec2 gs = gamma_at(ts.xi, cg, k_sp, n_cp_sp, c0.Usp, 1);
      const Vec2 pd{gs.x * ts.xdot, gs.y * ts.xdot};
      const double r = pd.sqnorm() - v_max * v_max;
      eb += wq[qi] * softplus(g_vel_beta_v * r) / g_vel_beta_v;
    }
    return eb;
  }
  const Ctx ctx = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam);
  const auto w = quad_weights(t_nodes);
  double e = 0.0;
  for (size_t qi = 0; qi < t_nodes.size(); ++qi) {
    const TempState ts = eval_temp(reparam, t_nodes[qi], duration, cd, k_tmp, n_cp_tmp, ctx.Utmp);
    const Vec2 gs = gamma_at(ts.xi, cg, k_sp, n_cp_sp, ctx.Usp, 1);
    const Vec2 pd{gs.x * ts.xdot, gs.y * ts.xdot};
    const double speed = std::max(pd.norm(), eps);
    const double hi = softplus(vel_beta * (speed - v_max)) / vel_beta;
    e += w[qi] * (hi * hi);
  }
  return e;
}

double energy_length(const std::vector<double>& cg, int k_sp, int n_cp_sp,
                     const std::vector<double>& s_nodes) {
  const auto U = open_uniform_knots(n_cp_sp, k_sp);
  double e = 0.0;
  if (s_nodes.size() < 2) return e;
  Vec2 prev = gamma_at(s_nodes.front(), cg, k_sp, n_cp_sp, U, 0);
  for (size_t j = 1; j < s_nodes.size(); ++j) {
    const Vec2 cur = gamma_at(s_nodes[j], cg, k_sp, n_cp_sp, U, 0);
    e += (cur - prev).sqnorm();
    prev = cur;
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

// Monotonicity of the temporal reparam as xdot(t) >= 0: sum_i w_i * relu(-u_i)^2 with
// u = duration * xdot(t). u is LINEAR in cd (u = N1 . cd) and dimensionless (u == 1 for a
// constant-speed reparam), so on the active set this is exactly quadratic with the constant PSD
// Hessian 2*J^T diag(w*[u<0]) J, u=0 (a resting plateau) is free with zero gradient, and the
// weight does not have to be re-tuned when duration / path length / n_cd change.
double energy_xdot_mono(const std::vector<double>& cd, int k_tmp, int n_cp_tmp, double duration,
                        const std::vector<double>& t_nodes, ReparamMode reparam, double xdot_eps) {
  if (reparam != ReparamSpline || n_cp_tmp <= 0) return 0.0;
  const std::vector<double> Utmp = open_uniform_knots(n_cp_tmp, k_tmp);
  const auto w = quad_weights(t_nodes);
  double e = 0.0;
  for (size_t qi = 0; qi < t_nodes.size(); ++qi) {
    const TempState ts = eval_temp(reparam, t_nodes[qi], duration, cd, k_tmp, n_cp_tmp, Utmp);
    const double u = duration * ts.xdot;
    if (g_mono_delta > 0.0)
      e += w[qi] * psi_c2(-u, g_mono_delta).v;
    else if (u < -xdot_eps)
      e += w[qi] * u * u;
  }
  return e;
}

void grad_xdot_mono_add(std::vector<double>& g, int n_cg, const std::vector<double>& cd, int k_tmp,
                        int n_cp_tmp, double duration, const std::vector<double>& t_nodes,
                        ReparamMode reparam, double weight, double xdot_eps) {
  if (reparam != ReparamSpline || n_cp_tmp <= 0) return;
  const std::vector<double> Utmp = open_uniform_knots(n_cp_tmp, k_tmp);
  const auto w = quad_weights(t_nodes);
  for (size_t qi = 0; qi < t_nodes.size(); ++qi) {
    const TempState ts = eval_temp(reparam, t_nodes[qi], duration, cd, k_tmp, n_cp_tmp, Utmp);
    const double u = duration * ts.xdot;
    if (ts.dxd.empty()) continue;
    double d1;
    if (g_mono_delta > 0.0) {
      d1 = psi_c2(-u, g_mono_delta).d1;
    } else {
      if (u >= -xdot_eps) continue;
      d1 = 2.0 * (-u);
    }
    if (d1 == 0.0) continue;
    // dE/dcd = w * ψ′(−u) * d(−u)/dcd ; d(−u)/dcd = −duration * dxdot/dcd
    const double c = -weight * w[qi] * d1 * duration;
    for (int j = 0; j < n_cp_tmp; ++j)
      g[static_cast<size_t>(n_cg + j)] += c * ts.dxd[static_cast<size_t>(j)];
  }
}

void hess_xdot_mono_add(std::vector<double>& H, int n, int n_cg, const std::vector<double>& cd,
                        int k_tmp, int n_cp_tmp, double duration,
                        const std::vector<double>& t_nodes, ReparamMode reparam, double weight,
                        double xdot_eps) {
  if (reparam != ReparamSpline || n_cp_tmp <= 0) return;
  const std::vector<double> Utmp = open_uniform_knots(n_cp_tmp, k_tmp);
  const auto w = quad_weights(t_nodes);
  for (size_t qi = 0; qi < t_nodes.size(); ++qi) {
    const TempState ts = eval_temp(reparam, t_nodes[qi], duration, cd, k_tmp, n_cp_tmp, Utmp);
    const double u = duration * ts.xdot;
    if (ts.dxd.empty()) continue;
    double d2;
    if (g_mono_delta > 0.0) {
      d2 = psi_c2(-u, g_mono_delta).d2;
    } else {
      if (u >= -xdot_eps) continue;
      d2 = 2.0;
    }
    if (d2 == 0.0) continue;
    // d2E/dcd2 = w * ψ″(−u) * (du/dcd)(du/dcd)^T  (u is linear in cd: no second-order term).
    // With δ > 0 the curvature is ψ″(−u) instead of the active-set constant 2, and the
    // energy/gradient/Hessian all read the same ψ -- there is no active set to disagree on.
    const double c = weight * w[qi] * d2 * duration * duration;
    for (int a = 0; a < n_cp_tmp; ++a)
      for (int b = 0; b < n_cp_tmp; ++b)
        H[static_cast<size_t>(n_cg + a) * n + (n_cg + b)] +=
            c * ts.dxd[static_cast<size_t>(a)] * ts.dxd[static_cast<size_t>(b)];
  }
}

// Box penalty on c_d[1:] only. Monotonicity lives in energy_xdot_mono (relu(-ẋ)²) -- the two
// control-point-difference forms it used to have (softplus / C2 hinge) were removed.
double energy_cd_penalty(const std::vector<double>& cd, double box_weight,
                         double box_x0, bool box_clog) {
  const int n = static_cast<int>(cd.size());
  double e = 0.0;
  if (n == 0) return e;
  if (box_weight != 0.0) {
    for (int j = 1; j < n; ++j) {
      const double c = cd[static_cast<size_t>(j)];
      if (box_clog)
        e += box_weight * (clog_energy(c, box_x0) + clog_energy(1.0 - c, box_x0));
      else
        e += box_weight * (softplus_sq(-c) + softplus_sq(c - 1.0));
    }
  }
  return e;
}

std::vector<double> grad_velocity(const std::vector<double>& cg, const std::vector<double>& cd, int k_sp,
                                  int n_cp_sp, int k_tmp, int n_cp_tmp, double duration,
                                  const std::vector<double>& t_nodes, ReparamMode reparam, double v_max, double vel_beta, double eps) {
  // Matches Python grad_velocity: only first-order accumulation.
  const Ctx ctx = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam);
  const auto w = quad_weights(t_nodes);
  const int nc = 2 * n_cp_sp, nd = n_cp_tmp;
  std::vector<double> g_cg(static_cast<size_t>(nc), 0.0), g_cd(static_cast<size_t>(nd), 0.0);
  for (size_t qi = 0; qi < t_nodes.size(); ++qi) {
    if (g_vel_squared) {
      const VelB1 b = velocity_b1_node(ctx, cg, cd, t_nodes[qi], k_sp, n_cp_sp, k_tmp, n_cp_tmp,
                                       duration, reparam, v_max, g_vel_beta_v);
      axpy(g_cg, b.g_cg, w[qi]);
      axpy(g_cd, b.g_cd, w[qi]);
      continue;
    }
    double speed;
    bool flat;
    std::vector<double> gc, dc;
    velocity_node(ctx, cg, cd, t_nodes[qi], eps, speed, gc, dc, flat);
    double e_s = 0.0, e_ss = 0.0;
    vel_box_d1_d2(speed, v_max, vel_beta, e_s, e_ss);
    (void)e_ss;
    axpy(g_cg, gc, w[qi] * e_s);
    axpy(g_cd, dc, w[qi] * e_s);
  }
  std::vector<double> g;
  pack_flat(g_cg, g_cd, g);
  return g;
}

std::vector<double> hess_velocity(const std::vector<double>& cg, const std::vector<double>& cd, int k_sp,
                                  int n_cp_sp, int k_tmp, int n_cp_tmp, double duration,
                                  const std::vector<double>& t_nodes, ReparamMode reparam, double v_max, double vel_beta, double eps) {
  // Matches Python hess_velocity: only second-order accumulation (no grad vector).
  const Ctx ctx = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam);
  const auto w = quad_weights(t_nodes);
  const int nc = 2 * n_cp_sp, nd = n_cp_tmp;
  std::vector<double> Hcc(static_cast<size_t>(nc * nc), 0.0), Hdd(static_cast<size_t>(nd * nd), 0.0),
      Hcd(static_cast<size_t>(nc * nd), 0.0);
  for (size_t qi = 0; qi < t_nodes.size(); ++qi) {
    const double ti = t_nodes[qi], wi = w[qi];
    if (g_vel_squared) {
      const VelB1 b = velocity_b1_node(ctx, cg, cd, ti, k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration,
                                       reparam, v_max, g_vel_beta_v);
      for (size_t k = 0; k < b.Hcc.size(); ++k) Hcc[k] += wi * b.Hcc[k];
      for (size_t k = 0; k < b.Hdd.size(); ++k) Hdd[k] += wi * b.Hdd[k];
      for (size_t k = 0; k < b.Hcd.size(); ++k) Hcd[k] += wi * b.Hcd[k];
      continue;
    }
    const TempState ts = eval_temp(reparam, ti, duration, cd, k_tmp, n_cp_tmp, ctx.Utmp);
    const double xi = ts.xi, xdot = ts.xdot;
    const Vec2 gs = gamma_at(xi, cg, k_sp, n_cp_sp, ctx.Usp, 1);
    const Vec2 gss = gamma_at(xi, cg, k_sp, n_cp_sp, ctx.Usp, 2);
    const Vec2 gsss = gamma_at(xi, cg, k_sp, n_cp_sp, ctx.Usp, 3);
    std::vector<double> gscg, gss_cg;
    spatial_J(xi, k_sp, n_cp_sp, ctx.Usp, 1, gscg);
    spatial_J(xi, k_sp, n_cp_sp, ctx.Usp, 2, gss_cg);
    const std::vector<double>& dx = ts.dx;
    const std::vector<double>& dxd = ts.dxd;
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

      double speed;
      bool flat;
      std::vector<double> gc, dc;
      velocity_node(ctx, cg, cd, ti, eps, speed, gc, dc, flat);
    double e_s = 0.0, e_ss = 0.0;
    vel_box_d1_d2(speed, v_max, vel_beta, e_s, e_ss);
    const double alpha = flat ? 0.0 : e_s / (2.0 * speed);

    outer_add(Hcc, nc, gc, gc, wi * e_ss);
      for (int i = 0; i < nc; ++i)
        for (int j = 0; j < nc; ++j) {
          const size_t idx = static_cast<size_t>(i * nc + j);
          Hcc[idx] += wi * alpha * (h_cg_cg[idx] - 2.0 * gc[static_cast<size_t>(i)] * gc[static_cast<size_t>(j)]);
        }
    outer_add(Hdd, nd, dc, dc, wi * e_ss);
      for (int i = 0; i < nd; ++i)
        for (int j = 0; j < nd; ++j) {
          const size_t idx = static_cast<size_t>(i * nd + j);
          Hdd[idx] += wi * alpha * (h_cd_cd[idx] - 2.0 * dc[static_cast<size_t>(i)] * dc[static_cast<size_t>(j)]);
        }
      for (int i = 0; i < nc; ++i)
        for (int j = 0; j < nd; ++j) {
          const size_t idx = static_cast<size_t>(i * nd + j);
        Hcd[idx] += wi * (e_ss * gc[static_cast<size_t>(i)] * dc[static_cast<size_t>(j)] +
                          alpha * (h_cg_cd[idx] - 2.0 * gc[static_cast<size_t>(i)] * dc[static_cast<size_t>(j)]));
        }
    }
  std::vector<double> H;
  pack_hess(nc, nd, Hcc, Hdd, Hcd, H);
  return H;
}

std::vector<double> grad_length(const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
    const std::vector<double>& s_nodes) {
  const auto U = open_uniform_knots(n_cp_sp, k_sp);
  const int nc = 2 * n_cp_sp, n = nc + n_cd_pad;
  const int n_s = static_cast<int>(s_nodes.size());
  std::vector<double> g(static_cast<size_t>(n), 0.0);
  if (n_s < 2) return g;
  std::vector<std::vector<double>> Js(static_cast<size_t>(n_s));
  std::vector<Vec2> pts(static_cast<size_t>(n_s));
  for (int j = 0; j < n_s; ++j) {
    pts[static_cast<size_t>(j)] = gamma_at(s_nodes[static_cast<size_t>(j)], cg, k_sp, n_cp_sp, U, 0);
    spatial_J(s_nodes[static_cast<size_t>(j)], k_sp, n_cp_sp, U, 0, Js[static_cast<size_t>(j)]);
  }
  for (int m = 0; m < n_s - 1; ++m) {
    const Vec2 edge = pts[static_cast<size_t>(m + 1)] - pts[static_cast<size_t>(m)];
    std::vector<double> Jd(static_cast<size_t>(2 * nc));
    for (size_t k = 0; k < Jd.size(); ++k)
      Jd[k] = Js[static_cast<size_t>(m + 1)][k] - Js[static_cast<size_t>(m)][k];
    std::vector<double> gv;
    Jv(Jd, nc, edge * 2.0, gv);
    axpy(g, gv, 1.0);
  }
  return g;
}

std::vector<double> hess_length(const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
    const std::vector<double>& s_nodes) {
  const auto U = open_uniform_knots(n_cp_sp, k_sp);
  const int nc = 2 * n_cp_sp, n = nc + n_cd_pad;
  const int n_s = static_cast<int>(s_nodes.size());
  std::vector<double> H(static_cast<size_t>(n * n), 0.0);
  if (n_s < 2) return H;
  std::vector<std::vector<double>> Js(static_cast<size_t>(n_s));
  for (int j = 0; j < n_s; ++j)
    spatial_J(s_nodes[static_cast<size_t>(j)], k_sp, n_cp_sp, U, 0, Js[static_cast<size_t>(j)]);
  for (int m = 0; m < n_s - 1; ++m) {
    std::vector<double> Jd(static_cast<size_t>(2 * nc));
    for (size_t k = 0; k < Jd.size(); ++k)
      Jd[k] = Js[static_cast<size_t>(m + 1)][k] - Js[static_cast<size_t>(m)][k];
  for (int i = 0; i < nc; ++i)
      for (int j = 0; j < nc; ++j) {
        const double a = Jd[static_cast<size_t>(i)] * Jd[static_cast<size_t>(j)] +
                         Jd[static_cast<size_t>(nc + i)] * Jd[static_cast<size_t>(nc + j)];
        H[static_cast<size_t>(i) * n + j] += 2.0 * a;
      }
  }
  return H;
}

std::vector<double> grad_target(const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
                                double pstar_x, double pstar_y) {
  const auto U = open_uniform_knots(n_cp_sp, k_sp);
  const int nc = 2 * n_cp_sp, n = nc + n_cd_pad;
  const Vec2 p = gamma_at(1.0, cg, k_sp, n_cp_sp, U, 0);
  const Vec2 delta{p.x - pstar_x, p.y - pstar_y};
  std::vector<double> J, gcg;
  spatial_J(1.0, k_sp, n_cp_sp, U, 0, J);
  Jv(J, nc, delta * 2.0, gcg);
  std::vector<double> g(static_cast<size_t>(n), 0.0);
  for (int i = 0; i < nc; ++i) g[static_cast<size_t>(i)] = gcg[static_cast<size_t>(i)];
  return g;
}

std::vector<double> hess_target(const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
                                double /*pstar_x*/, double /*pstar_y*/) {
  // Hess of ‖γ(1)-p*‖² is 2 J^T J (independent of residual); matches d2norm_tgt = 2 I.
  const auto U = open_uniform_knots(n_cp_sp, k_sp);
  const int nc = 2 * n_cp_sp, n = nc + n_cd_pad;
  std::vector<double> J, Hcg(static_cast<size_t>(nc * nc), 0.0);
  spatial_J(1.0, k_sp, n_cp_sp, U, 0, J);
  hess_d2norm_J(J, nc, Hcg);
  std::vector<double> H(static_cast<size_t>(n * n), 0.0);
  for (int i = 0; i < nc; ++i)
    for (int j = 0; j < nc; ++j) H[static_cast<size_t>(i) * n + j] = Hcg[static_cast<size_t>(i * nc + j)];
  return H;
}

std::vector<double> grad_wall(const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
                              const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples) {
  const auto U = open_uniform_knots(n_cp_sp, k_sp);
  const auto s_nodes = wall_nodes(k_sp, n_cp_sp, U, wall_n_samples);
  const double inv_n = 1.0 / static_cast<double>(std::max(static_cast<int>(s_nodes.size()), 1));
  const int nc = 2 * n_cp_sp, n = nc + n_cd_pad;
  std::vector<double> gwc(static_cast<size_t>(nc), 0.0);
  for (double sj : s_nodes) {
    const Vec2 gamma = gamma_at(sj, cg, k_sp, n_cp_sp, U, 0);
    const double xi = sdf.distance(gamma) - d_wall;
    double dclog = 0.0, d2clog = 0.0;
    clog_and_derivs(xi, wall_x0, dclog, d2clog);
    (void)d2clog;
    const Vec2 dd = sdf.grad(gamma);
    std::vector<double> J, gv;
    spatial_J(sj, k_sp, n_cp_sp, U, 0, J);
    Jv(J, nc, dd * dclog, gv);
    axpy(gwc, gv, inv_n);
  }
  std::vector<double> g(static_cast<size_t>(n), 0.0);
  for (int i = 0; i < nc; ++i) g[static_cast<size_t>(i)] = gwc[static_cast<size_t>(i)];
  return g;
}

std::vector<double> hess_wall(const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
                              const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples) {
  const auto U = open_uniform_knots(n_cp_sp, k_sp);
  const auto s_nodes = wall_nodes(k_sp, n_cp_sp, U, wall_n_samples);
  const double inv_n = 1.0 / static_cast<double>(std::max(static_cast<int>(s_nodes.size()), 1));
  const int nc = 2 * n_cp_sp, n = nc + n_cd_pad;
  std::vector<double> Hwc(static_cast<size_t>(nc * nc), 0.0);
  for (double sj : s_nodes) {
    const Vec2 gamma = gamma_at(sj, cg, k_sp, n_cp_sp, U, 0);
    const double xi = sdf.distance(gamma) - d_wall;
    double dclog = 0.0, d2clog = 0.0;
    clog_and_derivs(xi, wall_x0, dclog, d2clog);
    const Vec2 dd = sdf.grad(gamma);
    double hxx = 0.0, hxy = 0.0, hyy = 0.0;
    sdf.hess(gamma, hxx, hxy, hyy);
    std::vector<double> J, dxi_dcg;
    spatial_J(sj, k_sp, n_cp_sp, U, 0, J);
    Jv(J, nc, dd, dxi_dcg);
    outer_add(Hwc, nc, dxi_dcg, dxi_dcg, inv_n * d2clog);
    for (int i = 0; i < nc; ++i) {
      const double Jxi = J[static_cast<size_t>(i)];
      const double Jyi = J[static_cast<size_t>(nc + i)];
      for (int j = 0; j < nc; ++j) {
        const double Jxj = J[static_cast<size_t>(j)];
        const double Jyj = J[static_cast<size_t>(nc + j)];
        const double quad = Jxi * (hxx * Jxj + hxy * Jyj) + Jyi * (hxy * Jxj + hyy * Jyj);
        Hwc[static_cast<size_t>(i * nc + j)] += inv_n * dclog * quad;
      }
    }
  }
  std::vector<double> H(static_cast<size_t>(n * n), 0.0);
  for (int i = 0; i < nc; ++i)
    for (int j = 0; j < nc; ++j) H[static_cast<size_t>(i) * n + j] = Hwc[static_cast<size_t>(i * nc + j)];
  return H;
}

std::vector<double> grad_cd_penalty(const std::vector<double>& cd, int n_cg, double box_weight,
                                    double box_x0, bool box_clog) {
  const int n_cd = static_cast<int>(cd.size());
  const int n = n_cg + n_cd;
  std::vector<double> g(static_cast<size_t>(n), 0.0);
  if (n_cd == 0) return g;
  if (box_weight != 0.0) {
    for (int j = 1; j < n_cd; ++j) {
      const double c = cd[static_cast<size_t>(j)];
      if (box_clog) {
        double d_lo = 0.0, d2_lo = 0.0, d_hi = 0.0, d2_hi = 0.0;
        clog_and_derivs(c, box_x0, d_lo, d2_lo);
        clog_and_derivs(1.0 - c, box_x0, d_hi, d2_hi);
        (void)d2_lo;
        (void)d2_hi;
        g[static_cast<size_t>(n_cg + j)] += box_weight * (d_lo - d_hi);
      } else {
        g[static_cast<size_t>(n_cg + j)] += box_weight * (d_softplus_sq(c - 1.0) - d_softplus_sq(-c));
      }
    }
  }
  return g;
}

std::vector<double> hess_cd_penalty(const std::vector<double>& cd, int n_cg, double box_weight,
                                    double box_x0, bool box_clog) {
  const int n_cd = static_cast<int>(cd.size());
  const int n = n_cg + n_cd;
  std::vector<double> H(static_cast<size_t>(n * n), 0.0);
  if (n_cd == 0) return H;
  if (box_weight != 0.0) {
    for (int j = 1; j < n_cd; ++j) {
      const double c = cd[static_cast<size_t>(j)];
      if (box_clog) {
        double d_lo = 0.0, d2_lo = 0.0, d_hi = 0.0, d2_hi = 0.0;
        clog_and_derivs(c, box_x0, d_lo, d2_lo);
        clog_and_derivs(1.0 - c, box_x0, d_hi, d2_hi);
        (void)d_lo;
        (void)d_hi;
        H[static_cast<size_t>((n_cg + j) * n + (n_cg + j))] += box_weight * (d2_lo + d2_hi);
      } else {
        H[static_cast<size_t>((n_cg + j) * n + (n_cg + j))] +=
            box_weight * (d2_softplus_sq(c - 1.0) + d2_softplus_sq(-c));
      }
    }
  }
  return H;
}

void add_pair_grad(const TrajState& sk, const Vec2& pl, double wi, bool is_coll, double p1, double p2,
                   int nc, int nd, std::vector<double>& g_cg, std::vector<double>& g_cd) {
  const Vec2 diff = sk.p - pl;
  const double d2 = diff.sqnorm();
  // clog support is exactly 0 beyond 2*tau+x0 — skip all J work
  if (is_coll && d2 > coll_sup2(p1)) return;
  const double h1 = is_coll ? dh_coll(d2, p1) : dh_attr(d2, p1, p2);
  if (h1 == 0.0) return;
  const Vec2 dd2 = diff * 2.0;
  std::vector<double> gc, dc;
  Jv(sk.Jg, nc, dd2, gc);
  Jv_Jd_dd2(sk.gs, sk.dx, dd2, dc);
  axpy(g_cg, gc, wi * h1);
  axpy(g_cd, dc, wi * h1);
}

void add_pair_hess(const TrajState& sk, const Vec2& pl, double wi, bool is_coll, double p1, double p2,
                   int nc, int nd, std::vector<double>& H_cg_cg, std::vector<double>& H_cd_cd,
                   std::vector<double>& H_cg_cd, std::vector<double>& H_cd_cg) {
  const Vec2 diff = sk.p - pl;
  const double d2 = diff.sqnorm();
  if (is_coll && d2 > coll_sup2(p1)) return;
  const double h1 = is_coll ? dh_coll(d2, p1) : dh_attr(d2, p1, p2);
  const double h2 = is_coll ? d2h_coll(d2, p1) : d2h_attr(d2, p1, p2);
  if (h1 == 0.0 && h2 == 0.0) return;
  const Vec2 dd2 = diff * 2.0;
  std::vector<double> gc, dc;
  Jv(sk.Jg, nc, dd2, gc);
  Jv_Jd_dd2(sk.gs, sk.dx, dd2, dc);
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

static std::vector<double> grad_pair_onesided(const std::vector<double>& cg_k, const std::vector<double>& cd_k,
                                              int k_sp, int n_cp_sp, int k_tmp, int n_cp_tmp, double duration,
                                              ReparamMode reparam, const std::vector<double>& t_nodes,
                                              const std::vector<double>& p_l_flat, bool is_coll, double p1,
    double beta) {
  const Ctx ctx = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam);
  const auto w = quad_weights(t_nodes);
  const int nc = 2 * n_cp_sp, nd = n_cp_tmp;
  std::vector<double> g_cg(static_cast<size_t>(nc), 0.0), g_cd(static_cast<size_t>(nd), 0.0);
  TrajState sk;
  for (size_t i = 0; i < t_nodes.size(); ++i) {
    eval_traj_state(ctx, cg_k, cd_k, t_nodes[i], sk);
    add_pair_grad(sk, {p_l_flat[2 * i], p_l_flat[2 * i + 1]}, w[i], is_coll, p1, beta, nc, nd, g_cg, g_cd);
  }
  std::vector<double> g;
  pack_flat(g_cg, g_cd, g);
  return g;
}

static void hess_pair_onesided(const std::vector<double>& cg_k, const std::vector<double>& cd_k, int k_sp,
                               int n_cp_sp, int k_tmp, int n_cp_tmp, double duration, ReparamMode reparam,
                               const std::vector<double>& t_nodes, const std::vector<double>& p_l_flat,
                               bool is_coll, double p1, double beta, std::vector<double>& H) {
  const Ctx ctx = make_ctx(k_sp, n_cp_sp, k_tmp, n_cp_tmp, duration, reparam);
  const auto w = quad_weights(t_nodes);
  const int nc = 2 * n_cp_sp, nd = n_cp_tmp;
  std::vector<double> Hcc(static_cast<size_t>(nc * nc), 0.0), Hdd(static_cast<size_t>(nd * nd), 0.0),
      Hcd(static_cast<size_t>(nc * nd), 0.0), Hdc(static_cast<size_t>(nd * nc), 0.0);
  TrajState sk;
  for (size_t i = 0; i < t_nodes.size(); ++i) {
    eval_traj_state(ctx, cg_k, cd_k, t_nodes[i], sk);
    add_pair_hess(sk, {p_l_flat[2 * i], p_l_flat[2 * i + 1]}, w[i], is_coll, p1, beta, nc, nd, Hcc, Hdd, Hcd,
                  Hdc);
  }
  pack_hess(nc, nd, Hcc, Hdd, Hcd, H);
}

static void fill_partner_positions(const Ctx& ctx_a, const Ctx& ctx_b, const std::vector<double>& cg_a,
                                   const std::vector<double>& cd_a, const std::vector<double>& cg_b,
                                   const std::vector<double>& cd_b, const std::vector<double>& t_nodes,
                                   std::vector<double>& pl_b, std::vector<double>& pl_a) {
  pl_b.resize(t_nodes.size() * 2);
  pl_a.resize(t_nodes.size() * 2);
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
}

static double energy_pair(const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a,
                          int n_cp_sp_a, int k_tmp_a, int n_cp_tmp_a, double duration_a, ReparamMode reparam_a,
                          const std::vector<double>& cg_b, const std::vector<double>& cd_b, int k_sp_b,
                          int n_cp_sp_b, int k_tmp_b, int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
                          const std::vector<double>& t_nodes, bool is_coll, double p1, double beta) {
  const Ctx ctx_a = make_ctx(k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a, reparam_a);
  const Ctx ctx_b = make_ctx(k_sp_b, n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b, reparam_b);
  const auto w = quad_weights(t_nodes);
  double e = 0.0;
  for (size_t i = 0; i < t_nodes.size(); ++i) {
    Vec2 pa, pb, gs;
    std::vector<double> Jg, dx;
    eval_pk_Jg(ctx_a, cg_a, cd_a, t_nodes[i], pa, Jg, gs, dx);
    eval_pk_Jg(ctx_b, cg_b, cd_b, t_nodes[i], pb, Jg, gs, dx);
    const double d2 = (pa - pb).sqnorm();
    e += w[i] * (is_coll ? h_coll_energy(d2, p1) : h_attr_energy(d2, p1, beta));
  }
  return e;
}

static std::vector<double> grad_pair(const std::vector<double>& cg_a, const std::vector<double>& cd_a,
                                     int k_sp_a, int n_cp_sp_a, int k_tmp_a, int n_cp_tmp_a, double duration_a,
                                     ReparamMode reparam_a, const std::vector<double>& cg_b,
                                     const std::vector<double>& cd_b, int k_sp_b, int n_cp_sp_b, int k_tmp_b,
                                     int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
                                     const std::vector<double>& t_nodes, bool is_coll, double p1, double beta) {
  const Ctx ctx_a = make_ctx(k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a, reparam_a);
  const Ctx ctx_b = make_ctx(k_sp_b, n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b, reparam_b);
  const int n_a = n_cg(n_cp_sp_a) + n_cp_tmp_a, n_b = n_cg(n_cp_sp_b) + n_cp_tmp_b;
  std::vector<double> pl_b, pl_a;
  fill_partner_positions(ctx_a, ctx_b, cg_a, cd_a, cg_b, cd_b, t_nodes, pl_b, pl_a);
  auto ga = grad_pair_onesided(cg_a, cd_a, k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a, reparam_a,
                               t_nodes, pl_b, is_coll, p1, beta);
  auto gb = grad_pair_onesided(cg_b, cd_b, k_sp_b, n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b, reparam_b,
                               t_nodes, pl_a, is_coll, p1, beta);
  std::vector<double> g(static_cast<size_t>(n_a + n_b));
  for (int i = 0; i < n_a; ++i) g[static_cast<size_t>(i)] = ga[static_cast<size_t>(i)];
  for (int i = 0; i < n_b; ++i) g[static_cast<size_t>(n_a + i)] = gb[static_cast<size_t>(i)];
  return g;
}

static std::vector<double> hess_pair(const std::vector<double>& cg_a, const std::vector<double>& cd_a,
                                     int k_sp_a, int n_cp_sp_a, int k_tmp_a, int n_cp_tmp_a, double duration_a,
                                     ReparamMode reparam_a, const std::vector<double>& cg_b,
                                     const std::vector<double>& cd_b, int k_sp_b, int n_cp_sp_b, int k_tmp_b,
                                     int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
                                     const std::vector<double>& t_nodes, bool is_coll, double p1, double beta) {
  const Ctx ctx_a = make_ctx(k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a, reparam_a);
  const Ctx ctx_b = make_ctx(k_sp_b, n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b, reparam_b);
  const int nc_a = n_cg(n_cp_sp_a), nd_a = n_cp_tmp_a, nc_b = n_cg(n_cp_sp_b), nd_b = n_cp_tmp_b;
  const int n_a = nc_a + nd_a, n_b = nc_b + nd_b, n = n_a + n_b;
  std::vector<double> pl_b, pl_a, Haa, Hbb;
  fill_partner_positions(ctx_a, ctx_b, cg_a, cd_a, cg_b, cd_b, t_nodes, pl_b, pl_a);
  hess_pair_onesided(cg_a, cd_a, k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a, reparam_a, t_nodes, pl_b,
                     is_coll, p1, beta, Haa);
  hess_pair_onesided(cg_b, cd_b, k_sp_b, n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b, reparam_b, t_nodes, pl_a,
                     is_coll, p1, beta, Hbb);
  std::vector<double> H(static_cast<size_t>(n * n), 0.0);
  for (int i = 0; i < n_a; ++i)
    for (int j = 0; j < n_a; ++j) H[static_cast<size_t>(i) * n + j] = Haa[static_cast<size_t>(i * n_a + j)];
  for (int i = 0; i < n_b; ++i)
    for (int j = 0; j < n_b; ++j)
      H[static_cast<size_t>(n_a + i) * n + (n_a + j)] = Hbb[static_cast<size_t>(i * n_b + j)];
  std::vector<double> Hba_cc(nc_b * nc_a, 0.0), Hba_cd(nd_b * nc_a, 0.0), Hba_dc(nc_b * nd_a, 0.0),
      Hba_dd(nd_b * nd_a, 0.0), Hab_cc(nc_a * nc_b, 0.0), Hab_cd(nd_a * nc_b, 0.0), Hab_dc(nc_a * nd_b, 0.0),
      Hab_dd(nd_a * nd_b, 0.0);
  const auto w = quad_weights(t_nodes);
  TrajState sa, sb;
  for (size_t i = 0; i < t_nodes.size(); ++i) {
    eval_traj_state(ctx_a, cg_a, cd_a, t_nodes[i], sa);
    eval_traj_state(ctx_b, cg_b, cd_b, t_nodes[i], sb);
    accumulate_cross_coll_attr(sa, sb, w[i], is_coll, p1, beta, nc_a, nd_a, nc_b, nd_b, Hba_cc, Hba_cd, Hba_dc,
                               Hba_dd);
    accumulate_cross_coll_attr(sb, sa, w[i], is_coll, p1, beta, nc_b, nd_b, nc_a, nd_a, Hab_cc, Hab_cd, Hab_dc,
                               Hab_dd);
  }
  std::vector<double> H_ba(static_cast<size_t>(n_b * n_a), 0.0), H_ab(static_cast<size_t>(n_a * n_b), 0.0);
  add_block(H_ba, n_a, 0, 0, nc_b, nc_a, Hba_cc, 1.0);
  add_block(H_ba, n_a, nc_b, 0, nd_b, nc_a, Hba_cd, 1.0);
  add_block(H_ba, n_a, 0, nc_a, nc_b, nd_a, Hba_dc, 1.0);
  add_block(H_ba, n_a, nc_b, nc_a, nd_b, nd_a, Hba_dd, 1.0);
  add_block(H_ab, n_b, 0, 0, nc_a, nc_b, Hab_cc, 1.0);
  add_block(H_ab, n_b, nc_a, 0, nd_a, nc_b, Hab_cd, 1.0);
  add_block(H_ab, n_b, 0, nc_b, nc_a, nd_b, Hab_dc, 1.0);
  add_block(H_ab, n_b, nc_a, nc_b, nd_a, nd_b, Hab_dd, 1.0);
  for (int i = 0; i < n_b; ++i)
    for (int j = 0; j < n_a; ++j)
      H[static_cast<size_t>(n_a + i) * n + j] = H_ba[static_cast<size_t>(i * n_a + j)];
  for (int i = 0; i < n_a; ++i)
    for (int j = 0; j < n_b; ++j)
      H[static_cast<size_t>(i) * n + (n_a + j)] = H_ab[static_cast<size_t>(i * n_b + j)];
  return H;
}

double energy_collision(const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a,
                        int n_cp_sp_a, int k_tmp_a, int n_cp_tmp_a, double duration_a, ReparamMode reparam_a,
                        const std::vector<double>& cg_b, const std::vector<double>& cd_b, int k_sp_b,
                        int n_cp_sp_b, int k_tmp_b, int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
                        const std::vector<double>& t_nodes, double tau, double beta) {
  return energy_pair(cg_a, cd_a, k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a, reparam_a, cg_b, cd_b,
                     k_sp_b, n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b, reparam_b, t_nodes, true, tau, beta);
}

double energy_attraction(const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a,
                         int n_cp_sp_a, int k_tmp_a, int n_cp_tmp_a, double duration_a, ReparamMode reparam_a,
                         const std::vector<double>& cg_b, const std::vector<double>& cd_b, int k_sp_b,
                         int n_cp_sp_b, int k_tmp_b, int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
                         const std::vector<double>& t_nodes, double sigma, double beta) {
  return energy_pair(cg_a, cd_a, k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a, reparam_a, cg_b, cd_b,
                     k_sp_b, n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b, reparam_b, t_nodes, false, sigma, beta);
}

std::vector<double> grad_collision(const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a,
                                   int n_cp_sp_a, int k_tmp_a, int n_cp_tmp_a, double duration_a,
                                   ReparamMode reparam_a, const std::vector<double>& cg_b,
                                   const std::vector<double>& cd_b, int k_sp_b, int n_cp_sp_b, int k_tmp_b,
                                   int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
                                   const std::vector<double>& t_nodes, double tau, double beta) {
  return grad_pair(cg_a, cd_a, k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a, reparam_a, cg_b, cd_b, k_sp_b,
                   n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b, reparam_b, t_nodes, true, tau, beta);
}

std::vector<double> grad_attraction(const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a,
                                    int n_cp_sp_a, int k_tmp_a, int n_cp_tmp_a, double duration_a,
                                    ReparamMode reparam_a, const std::vector<double>& cg_b,
                                    const std::vector<double>& cd_b, int k_sp_b, int n_cp_sp_b, int k_tmp_b,
                                    int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
                                    const std::vector<double>& t_nodes, double sigma, double beta) {
  return grad_pair(cg_a, cd_a, k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a, reparam_a, cg_b, cd_b, k_sp_b,
                   n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b, reparam_b, t_nodes, false, sigma, beta);
}

std::vector<double> hess_collision(const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a,
                                   int n_cp_sp_a, int k_tmp_a, int n_cp_tmp_a, double duration_a,
                                   ReparamMode reparam_a, const std::vector<double>& cg_b,
                                   const std::vector<double>& cd_b, int k_sp_b, int n_cp_sp_b, int k_tmp_b,
                                   int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
                                   const std::vector<double>& t_nodes, double tau, double beta) {
  return hess_pair(cg_a, cd_a, k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a, reparam_a, cg_b, cd_b, k_sp_b,
                   n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b, reparam_b, t_nodes, true, tau, beta);
}

std::vector<double> hess_attraction(const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a,
                                    int n_cp_sp_a, int k_tmp_a, int n_cp_tmp_a, double duration_a,
                                    ReparamMode reparam_a, const std::vector<double>& cg_b,
                                    const std::vector<double>& cd_b, int k_sp_b, int n_cp_sp_b, int k_tmp_b,
                                    int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
                                    const std::vector<double>& t_nodes, double sigma, double beta) {
  return hess_pair(cg_a, cd_a, k_sp_a, n_cp_sp_a, k_tmp_a, n_cp_tmp_a, duration_a, reparam_a, cg_b, cd_b, k_sp_b,
                   n_cp_sp_b, k_tmp_b, n_cp_tmp_b, duration_b, reparam_b, t_nodes, false, sigma, beta);
}

static int agent_n_dof(const std::vector<double>& cg, const std::vector<double>& cd) {
  return static_cast<int>(cg.size() + cd.size());
}

static std::vector<int> agent_offsets(const std::vector<std::vector<double>>& cgs,
                                      const std::vector<std::vector<double>>& cds) {
  std::vector<int> off(cgs.size() + 1, 0);
  for (size_t i = 0; i < cgs.size(); ++i) off[i + 1] = off[i] + agent_n_dof(cgs[i], cds[i]);
  return off;
}

static std::vector<double> linspace(double a, double b, int n) {
  std::vector<double> out(static_cast<size_t>(std::max(n, 0)));
  if (n <= 0) return out;
  if (n == 1) {
    out[0] = a;
    return out;
  }
  for (int i = 0; i < n; ++i) out[static_cast<size_t>(i)] = a + (b - a) * (static_cast<double>(i) / (n - 1));
  return out;
}

static void embed_pair_g(std::vector<double>& g, const std::vector<double>& pair, const std::vector<int>& off,
                         int i, int j, double w) {
  const int ni = off[static_cast<size_t>(i) + 1] - off[static_cast<size_t>(i)];
  const int nj = off[static_cast<size_t>(j) + 1] - off[static_cast<size_t>(j)];
  const int oi = off[static_cast<size_t>(i)], oj = off[static_cast<size_t>(j)];
  for (int k = 0; k < ni; ++k) g[static_cast<size_t>(oi + k)] += w * pair[static_cast<size_t>(k)];
  for (int k = 0; k < nj; ++k) g[static_cast<size_t>(oj + k)] += w * pair[static_cast<size_t>(ni + k)];
}

static void embed_pair_H(std::vector<double>& H, int n_tot, const std::vector<double>& pair,
                         const std::vector<int>& off, int i, int j, double w) {
  const int ni = off[static_cast<size_t>(i) + 1] - off[static_cast<size_t>(i)];
  const int nj = off[static_cast<size_t>(j) + 1] - off[static_cast<size_t>(j)];
  const int n = ni + nj;
  const int oi = off[static_cast<size_t>(i)], oj = off[static_cast<size_t>(j)];
  auto map_idx = [&](int local) { return local < ni ? oi + local : oj + (local - ni); };
  for (int a = 0; a < n; ++a)
    for (int b = 0; b < n; ++b)
      H[static_cast<size_t>(map_idx(a)) * n_tot + map_idx(b)] +=
          w * pair[static_cast<size_t>(a * n + b)];
}

template <class Fn>
static void for_each_coll_clique_edge(int na, const std::vector<std::vector<int>>& coll_groups, Fn&& fn) {
  for (const auto& g : coll_groups) {
    std::vector<int> ids;
    ids.reserve(g.size());
    for (int a : g) {
      if (a >= 0 && a < na) ids.push_back(a);
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    for (size_t ii = 0; ii < ids.size(); ++ii)
      for (size_t jj = ii + 1; jj < ids.size(); ++jj) fn(ids[ii], ids[jj]);
  }
}

/** All-to-all pairs that touch at least one free agent (no coll_groups / pre-teams). */
template <class Fn>
static void for_each_free_alltoall_edge(int na, const std::vector<int>& free_off, Fn&& fn) {
  for (int i = 0; i < na; ++i)
    for (int j = i + 1; j < na; ++j)
      if (free_off[static_cast<size_t>(i)] >= 0 || free_off[static_cast<size_t>(j)] >= 0) fn(i, j);
}

double energy_full(const std::vector<std::vector<double>>& cgs,
                   const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp, double duration,
                   ReparamMode reparam, const std::vector<double>& p_stars_xy,
                   const std::vector<double>& t_nodes, const std::vector<double>& s_len,
                   const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples, double v_max, double vel_beta, double eps, const std::vector<double>& t_coll,
                   const std::vector<AttrConstraint>& attrs, double coll_tau, double pair_beta,
                   double attr_sigma, const std::vector<double>& weights, bool cd_box_clog,
                   double cd_box_x0, const std::vector<std::vector<int>>& coll_groups, double coll_x0, double cd_mono_xdot_eps) {
  g_coll_x0 = coll_x0;
  const int na = static_cast<int>(cgs.size());
  double e = 0.0;
  for (int i = 0; i < na; ++i) {
    const int n_sp = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
    const int n_tmp = static_cast<int>(cds[static_cast<size_t>(i)].size());
    if (weights[0] > 0.0)
      e += weights[0] * energy_velocity(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp, n_sp,
                                        k_tmp, n_tmp, duration, t_nodes, reparam, v_max, vel_beta,
                                        eps);
    if (weights[1] > 0.0)
      e += weights[1] * energy_length(cgs[static_cast<size_t>(i)], k_sp, n_sp, s_len);
    if (weights[2] > 0.0)
      e += weights[2] * energy_target(cgs[static_cast<size_t>(i)], k_sp, n_sp,
                                      p_stars_xy[static_cast<size_t>(2 * i)],
                                      p_stars_xy[static_cast<size_t>(2 * i + 1)]);
    if (weights[3] > 0.0)
      e += weights[3] * energy_wall(cgs[static_cast<size_t>(i)], k_sp, n_sp, sdf, d_wall, wall_x0,
                                    wall_n_samples);
    if (weights[6] > 0.0 || weights[7] > 0.0) {
      e += energy_cd_penalty(cds[static_cast<size_t>(i)], weights[6], cd_box_x0, cd_box_clog);
      if (weights[7] > 0.0)
        e += weights[7] * energy_xdot_mono(cds[static_cast<size_t>(i)], k_tmp, n_tmp,
                                           duration, t_nodes, reparam, cd_mono_xdot_eps);
    }
  }
  if (weights[4] > 0.0 && na >= 2) {
    const double w4 = weights[4];
    for_each_coll_clique_edge(na, coll_groups, [&](int i, int j) {
      const int n_sp_i = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
      const int n_tmp_i = static_cast<int>(cds[static_cast<size_t>(i)].size());
      const int n_sp_j = static_cast<int>(cgs[static_cast<size_t>(j)].size() / 2);
      const int n_tmp_j = static_cast<int>(cds[static_cast<size_t>(j)].size());
      e += w4 * energy_collision(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp,
                                         n_sp_i, k_tmp, n_tmp_i, duration, reparam,
                                         cgs[static_cast<size_t>(j)], cds[static_cast<size_t>(j)], k_sp,
                                         n_sp_j, k_tmp, n_tmp_j, duration, reparam, t_coll, coll_tau,
                                         pair_beta);
    });
  }
  if (weights[5] > 0.0) {
    int ng = 0;
    for (size_t q = 0; q < attrs.size(); ++q) if (attrs[q].ids.size() >= 2) ++ng;
    if (ng < 1) ng = 1;
    for (const auto& ac : attrs) {
      if (ac.ids.size() < 2) continue;
      const auto ta = linspace(ac.t0, ac.t1, ac.n_t);
    const auto wa = quad_weights(ta);
    double wsum = 0.0;
    for (size_t q = 0; q < wa.size(); ++q) wsum += wa[q];
    // Degree normalisation: groups are disjoint (agent_init never reuses an agent), so every
    // member of an m-agent group has pairing degree m-1; dividing by it makes one agent's
    // total pull independent of how large its group is.
    const double w_attr = weights[5] / (wsum * ng * static_cast<double>(ac.ids.size() - 1));
      for (size_t ii = 0; ii < ac.ids.size(); ++ii)
        for (size_t jj = ii + 1; jj < ac.ids.size(); ++jj) {
          const int i = ac.ids[ii], j = ac.ids[jj];
          const int n_sp_i = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
          const int n_tmp_i = static_cast<int>(cds[static_cast<size_t>(i)].size());
          const int n_sp_j = static_cast<int>(cgs[static_cast<size_t>(j)].size() / 2);
          const int n_tmp_j = static_cast<int>(cds[static_cast<size_t>(j)].size());
          e += w_attr * energy_attraction(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)],
                                              k_sp, n_sp_i, k_tmp, n_tmp_i, duration, reparam,
                                              cgs[static_cast<size_t>(j)], cds[static_cast<size_t>(j)],
                                              k_sp, n_sp_j, k_tmp, n_tmp_j, duration, reparam, ta,
                                              attr_sigma, pair_beta);
        }
    }
  }
  return e;
}

std::vector<double> grad_full(const std::vector<std::vector<double>>& cgs,
                              const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp,
                              double duration, ReparamMode reparam,
                              const std::vector<double>& p_stars_xy, const std::vector<double>& t_nodes,
                              const std::vector<double>& s_len, const GridSDF& sdf, double d_wall,
                              double wall_x0, int wall_n_samples, double v_max,
                              double vel_beta, double eps, const std::vector<double>& t_coll,
                              const std::vector<AttrConstraint>& attrs, double coll_tau, double pair_beta,
                              double attr_sigma, const std::vector<double>& weights, bool cd_box_clog,
                              double cd_box_x0,
                              const std::vector<std::vector<int>>& coll_groups, double coll_x0, double cd_mono_xdot_eps) {
  g_coll_x0 = coll_x0;
  const auto off = agent_offsets(cgs, cds);
  const int n_tot = off.back();
  std::vector<double> g(static_cast<size_t>(n_tot), 0.0);
  const int na = static_cast<int>(cgs.size());
  for (int i = 0; i < na; ++i) {
    const int n_sp = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
    const int n_tmp = static_cast<int>(cds[static_cast<size_t>(i)].size());
    const int n = agent_n_dof(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)]);
    std::vector<double> gk(static_cast<size_t>(n), 0.0);
    auto add = [&](const std::vector<double>& v, double w) {
      const int m = std::min(n, static_cast<int>(v.size()));
      for (int k = 0; k < m; ++k) gk[static_cast<size_t>(k)] += w * v[static_cast<size_t>(k)];
    };
    if (weights[0] > 0.0)
      add(grad_velocity(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp, n_sp, k_tmp, n_tmp,
                        duration, t_nodes, reparam, v_max, vel_beta, eps),
          weights[0]);
    if (weights[1] > 0.0)
      add(grad_length(cgs[static_cast<size_t>(i)], k_sp, n_sp, n_tmp, s_len), weights[1]);
    if (weights[2] > 0.0)
      add(grad_target(cgs[static_cast<size_t>(i)], k_sp, n_sp, n_tmp, p_stars_xy[static_cast<size_t>(2 * i)],
                      p_stars_xy[static_cast<size_t>(2 * i + 1)]),
          weights[2]);
    if (weights[3] > 0.0)
      add(grad_wall(cgs[static_cast<size_t>(i)], k_sp, n_sp, n_tmp, sdf, d_wall, wall_x0, wall_n_samples),
          weights[3]);
    if (weights[6] > 0.0 || weights[7] > 0.0) {
      add(grad_cd_penalty(cds[static_cast<size_t>(i)], 2 * n_sp, weights[6], cd_box_x0, cd_box_clog),
          1.0);
      if (weights[7] > 0.0)
        grad_xdot_mono_add(gk, 2 * n_sp, cds[static_cast<size_t>(i)], k_tmp, n_tmp,
                           duration, t_nodes, reparam, weights[7], cd_mono_xdot_eps);
    }
    for (int k = 0; k < n; ++k) g[static_cast<size_t>(off[static_cast<size_t>(i)] + k)] = gk[static_cast<size_t>(k)];
  }
  if (weights[4] > 0.0 && na >= 2) {
    const double w4 = weights[4];
    for_each_coll_clique_edge(na, coll_groups, [&](int i, int j) {
      const int n_sp_i = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
      const int n_tmp_i = static_cast<int>(cds[static_cast<size_t>(i)].size());
      const int n_sp_j = static_cast<int>(cgs[static_cast<size_t>(j)].size() / 2);
      const int n_tmp_j = static_cast<int>(cds[static_cast<size_t>(j)].size());
      auto pair = grad_collision(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp, n_sp_i,
                                 k_tmp, n_tmp_i, duration, reparam, cgs[static_cast<size_t>(j)],
                                 cds[static_cast<size_t>(j)], k_sp, n_sp_j, k_tmp, n_tmp_j, duration,
                                 reparam, t_coll, coll_tau, pair_beta);
      embed_pair_g(g, pair, off, i, j, w4);
    });
  }
  if (weights[5] > 0.0) {
    int ng = 0;
    for (size_t q = 0; q < attrs.size(); ++q) if (attrs[q].ids.size() >= 2) ++ng;
    if (ng < 1) ng = 1;
    for (const auto& ac : attrs) {
      if (ac.ids.size() < 2) continue;
      const auto ta = linspace(ac.t0, ac.t1, ac.n_t);
    const auto wa = quad_weights(ta);
    double wsum = 0.0;
    for (size_t q = 0; q < wa.size(); ++q) wsum += wa[q];
    // Degree normalisation: groups are disjoint (agent_init never reuses an agent), so every
    // member of an m-agent group has pairing degree m-1; dividing by it makes one agent's
    // total pull independent of how large its group is.
    const double w_attr = weights[5] / (wsum * ng * static_cast<double>(ac.ids.size() - 1));
      for (size_t ii = 0; ii < ac.ids.size(); ++ii)
        for (size_t jj = ii + 1; jj < ac.ids.size(); ++jj) {
          const int i = ac.ids[ii], j = ac.ids[jj];
          const int n_sp_i = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
          const int n_tmp_i = static_cast<int>(cds[static_cast<size_t>(i)].size());
          const int n_sp_j = static_cast<int>(cgs[static_cast<size_t>(j)].size() / 2);
          const int n_tmp_j = static_cast<int>(cds[static_cast<size_t>(j)].size());
          auto pair = grad_attraction(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp,
                                      n_sp_i, k_tmp, n_tmp_i, duration, reparam,
                                      cgs[static_cast<size_t>(j)], cds[static_cast<size_t>(j)], k_sp,
                                      n_sp_j, k_tmp, n_tmp_j, duration, reparam, ta, attr_sigma,
                                      pair_beta);
          embed_pair_g(g, pair, off, i, j, w_attr);
        }
    }
  }
  return g;
}

std::vector<double> hess_full(const std::vector<std::vector<double>>& cgs,
                              const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp,
                              double duration, ReparamMode reparam,
                              const std::vector<double>& p_stars_xy, const std::vector<double>& t_nodes,
                              const std::vector<double>& s_len, const GridSDF& sdf, double d_wall,
                              double wall_x0, int wall_n_samples, double v_max,
                              double vel_beta, double eps, const std::vector<double>& t_coll,
                              const std::vector<AttrConstraint>& attrs, double coll_tau, double pair_beta,
                              double attr_sigma, const std::vector<double>& weights, bool cd_box_clog,
                              double cd_box_x0,
                              const std::vector<std::vector<int>>& coll_groups, double coll_x0, double cd_mono_xdot_eps) {
  g_coll_x0 = coll_x0;
  const auto off = agent_offsets(cgs, cds);
  const int n_tot = off.back();
  std::vector<double> H(static_cast<size_t>(n_tot) * static_cast<size_t>(n_tot), 0.0);
  const int na = static_cast<int>(cgs.size());
  for (int i = 0; i < na; ++i) {
    const int n_sp = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
    const int n_tmp = static_cast<int>(cds[static_cast<size_t>(i)].size());
    const int n = agent_n_dof(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)]);
    const int oi = off[static_cast<size_t>(i)];
    std::vector<double> Hk(static_cast<size_t>(n * n), 0.0);
    auto add = [&](const std::vector<double>& M, double w) {
      const int m = std::min(n * n, static_cast<int>(M.size()));
      for (int a = 0; a < m; ++a) Hk[static_cast<size_t>(a)] += w * M[static_cast<size_t>(a)];
    };
    if (weights[0] > 0.0)
      add(hess_velocity(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp, n_sp, k_tmp, n_tmp,
                        duration, t_nodes, reparam, v_max, vel_beta, eps),
          weights[0]);
    if (weights[1] > 0.0)
      add(hess_length(cgs[static_cast<size_t>(i)], k_sp, n_sp, n_tmp, s_len), weights[1]);
    if (weights[2] > 0.0)
      add(hess_target(cgs[static_cast<size_t>(i)], k_sp, n_sp, n_tmp, p_stars_xy[static_cast<size_t>(2 * i)],
                      p_stars_xy[static_cast<size_t>(2 * i + 1)]),
          weights[2]);
    if (weights[3] > 0.0)
      add(hess_wall(cgs[static_cast<size_t>(i)], k_sp, n_sp, n_tmp, sdf, d_wall, wall_x0, wall_n_samples),
          weights[3]);
    if (weights[6] > 0.0 || weights[7] > 0.0) {
      add(hess_cd_penalty(cds[static_cast<size_t>(i)], 2 * n_sp, weights[6], cd_box_x0, cd_box_clog),
          1.0);
      if (weights[7] > 0.0)
        hess_xdot_mono_add(Hk, n, 2 * n_sp, cds[static_cast<size_t>(i)], k_tmp, n_tmp,
                           duration, t_nodes, reparam, weights[7], cd_mono_xdot_eps);
    }
    for (int a = 0; a < n; ++a)
      for (int b = 0; b < n; ++b)
        H[static_cast<size_t>(oi + a) * n_tot + (oi + b)] = Hk[static_cast<size_t>(a * n + b)];
  }
  if (weights[4] > 0.0 && na >= 2) {
    const double w4 = weights[4];
    for_each_coll_clique_edge(na, coll_groups, [&](int i, int j) {
      const int n_sp_i = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
      const int n_tmp_i = static_cast<int>(cds[static_cast<size_t>(i)].size());
      const int n_sp_j = static_cast<int>(cgs[static_cast<size_t>(j)].size() / 2);
      const int n_tmp_j = static_cast<int>(cds[static_cast<size_t>(j)].size());
      auto pair = hess_collision(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp, n_sp_i,
                                 k_tmp, n_tmp_i, duration, reparam, cgs[static_cast<size_t>(j)],
                                 cds[static_cast<size_t>(j)], k_sp, n_sp_j, k_tmp, n_tmp_j, duration,
                                 reparam, t_coll, coll_tau, pair_beta);
      embed_pair_H(H, n_tot, pair, off, i, j, w4);
    });
  }
  if (weights[5] > 0.0) {
    int ng = 0;
    for (size_t q = 0; q < attrs.size(); ++q) if (attrs[q].ids.size() >= 2) ++ng;
    if (ng < 1) ng = 1;
    for (const auto& ac : attrs) {
      if (ac.ids.size() < 2) continue;
      const auto ta = linspace(ac.t0, ac.t1, ac.n_t);
    const auto wa = quad_weights(ta);
    double wsum = 0.0;
    for (size_t q = 0; q < wa.size(); ++q) wsum += wa[q];
    // Degree normalisation: groups are disjoint (agent_init never reuses an agent), so every
    // member of an m-agent group has pairing degree m-1; dividing by it makes one agent's
    // total pull independent of how large its group is.
    const double w_attr = weights[5] / (wsum * ng * static_cast<double>(ac.ids.size() - 1));
      for (size_t ii = 0; ii < ac.ids.size(); ++ii)
        for (size_t jj = ii + 1; jj < ac.ids.size(); ++jj) {
          const int i = ac.ids[ii], j = ac.ids[jj];
          const int n_sp_i = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
          const int n_tmp_i = static_cast<int>(cds[static_cast<size_t>(i)].size());
          const int n_sp_j = static_cast<int>(cgs[static_cast<size_t>(j)].size() / 2);
          const int n_tmp_j = static_cast<int>(cds[static_cast<size_t>(j)].size());
          auto pair = hess_attraction(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp,
                                      n_sp_i, k_tmp, n_tmp_i, duration, reparam,
                                      cgs[static_cast<size_t>(j)], cds[static_cast<size_t>(j)], k_sp,
                                      n_sp_j, k_tmp, n_tmp_j, duration, reparam, ta, attr_sigma,
                                      pair_beta);
          embed_pair_H(H, n_tot, pair, off, i, j, w_attr);
        }
    }
  }
  return H;
}

static std::vector<int> free_agent_offsets(const std::vector<std::vector<double>>& cgs,
                                           const std::vector<std::vector<double>>& cds,
                                           const std::vector<int>& free_agents, int na,
                                           std::vector<int>& free_off, int& n_free) {
  free_off.assign(static_cast<size_t>(na), -1);
  std::vector<int> ids = free_agents;
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  n_free = 0;
  for (int a : ids) {
    if (a < 0 || a >= na) continue;
    free_off[static_cast<size_t>(a)] = n_free;
    n_free += agent_n_dof(cgs[static_cast<size_t>(a)], cds[static_cast<size_t>(a)]);
  }
  return ids;
}

static void embed_pair_g_free(std::vector<double>& g, const std::vector<double>& pair,
                              const std::vector<int>& off, const std::vector<int>& free_off, int i, int j,
                              double w) {
  const int ni = off[static_cast<size_t>(i) + 1] - off[static_cast<size_t>(i)];
  const int nj = off[static_cast<size_t>(j) + 1] - off[static_cast<size_t>(j)];
  const int fi = free_off[static_cast<size_t>(i)];
  const int fj = free_off[static_cast<size_t>(j)];
  if (fi >= 0)
    for (int k = 0; k < ni; ++k) g[static_cast<size_t>(fi + k)] += w * pair[static_cast<size_t>(k)];
  if (fj >= 0)
    for (int k = 0; k < nj; ++k) g[static_cast<size_t>(fj + k)] += w * pair[static_cast<size_t>(ni + k)];
}

static void embed_pair_H_free(CooTriplets& T, const std::vector<double>& pair,
                              const std::vector<int>& off, const std::vector<int>& free_off, int i, int j,
                              double w) {
  const int ni = off[static_cast<size_t>(i) + 1] - off[static_cast<size_t>(i)];
  const int nj = off[static_cast<size_t>(j) + 1] - off[static_cast<size_t>(j)];
  const int n = ni + nj;
  const int fi = free_off[static_cast<size_t>(i)];
  const int fj = free_off[static_cast<size_t>(j)];
  if (fi < 0 && fj < 0) return;
  auto add_block = [&](int row0, int col0, int nrows, int ncols, int pr0, int pc0) {
    for (int a = 0; a < nrows; ++a)
      for (int b = 0; b < ncols; ++b) {
        const double v =
            w * pair[static_cast<size_t>(pr0 + a) * static_cast<size_t>(n) + static_cast<size_t>(pc0 + b)];
        if (v != 0.0) T.add(row0 + a, col0 + b, v);
      }
  };
  if (fi >= 0 && fj >= 0) {
    add_block(fi, fi, ni, ni, 0, 0);
    add_block(fi, fj, ni, nj, 0, ni);
    add_block(fj, fi, nj, ni, ni, 0);
    add_block(fj, fj, nj, nj, ni, ni);
  } else if (fi >= 0) {
    add_block(fi, fi, ni, ni, 0, 0);
  } else {
    add_block(fj, fj, nj, nj, ni, ni);
  }
}

static void agent_positions_into(const std::vector<double>& cg, const std::vector<double>& cd,
                                 int k_sp, int k_tmp, double duration, ReparamMode reparam,
                                 const std::vector<double>& t_nodes, std::vector<double>& out) {
  const int n_sp = static_cast<int>(cg.size() / 2);
  const int n_tmp = static_cast<int>(cd.size());
  const Ctx ctx = make_ctx(k_sp, n_sp, k_tmp, n_tmp, duration, reparam);
  out.resize(t_nodes.size() * 2);
  for (size_t i = 0; i < t_nodes.size(); ++i) {
    const TempState ts = eval_temp(reparam, t_nodes[i], duration, cd, k_tmp, n_tmp, ctx.Utmp);
    const Vec2 p = gamma_at(ts.xi, cg, k_sp, n_sp, ctx.Usp, 0);
    out[2 * i] = p.x;
    out[2 * i + 1] = p.y;
  }
}

static void precompute_agent_positions(const std::vector<std::vector<double>>& cgs,
                                       const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp,
                                       double duration, ReparamMode reparam,
                                       const std::vector<double>& t_nodes,
                                       std::vector<std::vector<double>>& pts) {
  const int na = static_cast<int>(cgs.size());
  pts.assign(static_cast<size_t>(na), {});
  for (int a = 0; a < na; ++a)
    agent_positions_into(cgs[static_cast<size_t>(a)], cds[static_cast<size_t>(a)], k_sp, k_tmp, duration,
                         reparam, t_nodes, pts[static_cast<size_t>(a)]);
}

/**
 * Positions for the collision term: frozen rows come from `cache`, free rows are evaluated.
 * free_off[a] >= 0 marks a free agent (the same test the pair loops use). Falls back to a
 * full evaluation when there is no cache or its shape does not match.
 */
static void coll_positions(const std::vector<std::vector<double>>& cgs,
                           const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp,
                           double duration, ReparamMode reparam, const std::vector<double>& t_coll,
                           const std::vector<int>& free_off, const PosCache* cache,
                           std::vector<std::vector<double>>& pts) {
  const int na = static_cast<int>(cgs.size());
  if (cache == nullptr || cache->pts.size() != static_cast<size_t>(na) || cache->n_t != t_coll.size()) {
    precompute_agent_positions(cgs, cds, k_sp, k_tmp, duration, reparam, t_coll, pts);
    return;
  }
  pts = cache->pts;
  for (int a = 0; a < na; ++a)
    if (free_off[static_cast<size_t>(a)] >= 0)
      agent_positions_into(cgs[static_cast<size_t>(a)], cds[static_cast<size_t>(a)], k_sp, k_tmp, duration,
                           reparam, t_coll, pts[static_cast<size_t>(a)]);
}

PosCache make_pos_cache(const std::vector<std::vector<double>>& cgs,
                        const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp,
                        double duration, ReparamMode reparam, const std::vector<double>& t_nodes) {
  PosCache c;
  c.n_t = t_nodes.size();
  precompute_agent_positions(cgs, cds, k_sp, k_tmp, duration, reparam, t_nodes, c.pts);
  return c;
}

static bool clog_pair_active(const std::vector<double>& pa, const std::vector<double>& pb, double tau2) {
  const size_t nt = pa.size() / 2;
  for (size_t i = 0; i < nt; ++i) {
    const double dx = pa[2 * i] - pb[2 * i];
    const double dy = pa[2 * i + 1] - pb[2 * i + 1];
    if (dx * dx + dy * dy < tau2) return true;
  }
  return false;
}

static void add_local_H(CooTriplets& T, int fi, int ni, const std::vector<double>& Hk, double w) {
  for (int a = 0; a < ni; ++a)
    for (int b = 0; b < ni; ++b) {
      const double v = w * Hk[static_cast<size_t>(a * ni + b)];
      if (v != 0.0) T.add(fi + a, fi + b, v);
    }
}

double energy_free(const std::vector<std::vector<double>>& cgs, const std::vector<std::vector<double>>& cds,
                   int k_sp, int k_tmp, double duration, ReparamMode reparam,
                   const std::vector<double>& p_stars_xy, const std::vector<double>& t_nodes,
                   const std::vector<double>& s_len, const GridSDF& sdf, double d_wall, double wall_x0,
                   int wall_n_samples, double v_max, double vel_beta, double eps,
                   const std::vector<double>& t_coll, const std::vector<AttrConstraint>& attrs,
                   double coll_tau, double pair_beta, double attr_sigma, const std::vector<double>& weights,
                   bool cd_box_clog, double cd_box_x0, const std::vector<std::vector<int>>& coll_groups,
                   const std::vector<int>& free_agents, const PosCache* pos_cache,
                   double coll_x0, double cd_mono_xdot_eps) {
  g_coll_x0 = coll_x0;
  const int na = static_cast<int>(cgs.size());
  std::vector<int> free_off;
  int n_free = 0;
  const auto ids = free_agent_offsets(cgs, cds, free_agents, na, free_off, n_free);
  (void)n_free;
  double e = 0.0;
  for (int i : ids) {
    const int n_sp = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
    const int n_tmp = static_cast<int>(cds[static_cast<size_t>(i)].size());
    if (weights[0] > 0.0)
      e += weights[0] * energy_velocity(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp, n_sp,
                                        k_tmp, n_tmp, duration, t_nodes, reparam, v_max, vel_beta, eps);
    if (weights[1] > 0.0)
      e += weights[1] * energy_length(cgs[static_cast<size_t>(i)], k_sp, n_sp, s_len);
    if (weights[2] > 0.0)
      e += weights[2] * energy_target(cgs[static_cast<size_t>(i)], k_sp, n_sp,
                                      p_stars_xy[static_cast<size_t>(2 * i)],
                                      p_stars_xy[static_cast<size_t>(2 * i + 1)]);
    if (weights[3] > 0.0)
      e += weights[3] * energy_wall(cgs[static_cast<size_t>(i)], k_sp, n_sp, sdf, d_wall, wall_x0,
                                    wall_n_samples);
    if (weights[6] > 0.0 || weights[7] > 0.0) {
      e += energy_cd_penalty(cds[static_cast<size_t>(i)], weights[6], cd_box_x0, cd_box_clog);
      if (weights[7] > 0.0)
        e += weights[7] * energy_xdot_mono(cds[static_cast<size_t>(i)], k_tmp, n_tmp,
                                           duration, t_nodes, reparam, cd_mono_xdot_eps);
    }
  }
  if (weights[4] > 0.0 && na >= 2) {
    const double w4 = weights[4];
    (void)coll_groups;  // free_* ignores pre-teams; all-to-all touching free
    std::vector<std::vector<double>> pts;
    coll_positions(cgs, cds, k_sp, k_tmp, duration, reparam, t_coll, free_off, pos_cache, pts);
    const double tau2 = coll_sup2(coll_tau);
    const auto wq = quad_weights(t_coll);
    // w4 is the mean-form factor, defined at the top of this block
    for_each_free_alltoall_edge(na, free_off, [&](int i, int j) {
      if (!clog_pair_active(pts[static_cast<size_t>(i)], pts[static_cast<size_t>(j)], tau2))
        return;
      const auto& pa = pts[static_cast<size_t>(i)];
      const auto& pb = pts[static_cast<size_t>(j)];
      for (size_t t = 0; t < t_coll.size(); ++t) {
        const double dx = pa[2 * t] - pb[2 * t];
        const double dy = pa[2 * t + 1] - pb[2 * t + 1];
        e += w4 * wq[t] * h_coll_energy(dx * dx + dy * dy, coll_tau);
      }
    });
  }
  if (weights[5] > 0.0) {
    int ng = 0;
    for (size_t q = 0; q < attrs.size(); ++q) if (attrs[q].ids.size() >= 2) ++ng;
    if (ng < 1) ng = 1;
    for (const auto& ac : attrs) {
      if (ac.ids.size() < 2) continue;
      bool touch = false;
      for (int a : ac.ids)
        if (a >= 0 && a < na && free_off[static_cast<size_t>(a)] >= 0) {
          touch = true;
          break;
        }
      if (!touch) continue;
      const auto ta = linspace(ac.t0, ac.t1, ac.n_t);
    const auto wa = quad_weights(ta);
    double wsum = 0.0;
    for (size_t q = 0; q < wa.size(); ++q) wsum += wa[q];
    // Degree normalisation: groups are disjoint (agent_init never reuses an agent), so every
    // member of an m-agent group has pairing degree m-1; dividing by it makes one agent's
    // total pull independent of how large its group is.
    const double w_attr = weights[5] / (wsum * ng * static_cast<double>(ac.ids.size() - 1));
      for (size_t ii = 0; ii < ac.ids.size(); ++ii)
        for (size_t jj = ii + 1; jj < ac.ids.size(); ++jj) {
          const int i = ac.ids[ii], j = ac.ids[jj];
          if (i < 0 || j < 0 || i >= na || j >= na) continue;
          if (free_off[static_cast<size_t>(i)] < 0 && free_off[static_cast<size_t>(j)] < 0) continue;
          const int n_sp_i = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
          const int n_tmp_i = static_cast<int>(cds[static_cast<size_t>(i)].size());
          const int n_sp_j = static_cast<int>(cgs[static_cast<size_t>(j)].size() / 2);
          const int n_tmp_j = static_cast<int>(cds[static_cast<size_t>(j)].size());
          e += w_attr * energy_attraction(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp,
                                              n_sp_i, k_tmp, n_tmp_i, duration, reparam,
                                              cgs[static_cast<size_t>(j)], cds[static_cast<size_t>(j)], k_sp,
                                              n_sp_j, k_tmp, n_tmp_j, duration, reparam, ta, attr_sigma,
                                              pair_beta);
        }
    }
  }
  return e;
}

std::vector<double> grad_free(const std::vector<std::vector<double>>& cgs,
                              const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp,
                              double duration, ReparamMode reparam,
                              const std::vector<double>& p_stars_xy, const std::vector<double>& t_nodes,
                              const std::vector<double>& s_len, const GridSDF& sdf, double d_wall,
                              double wall_x0, int wall_n_samples, double v_max,
                              double vel_beta, double eps, const std::vector<double>& t_coll,
                              const std::vector<AttrConstraint>& attrs, double coll_tau, double pair_beta,
                              double attr_sigma, const std::vector<double>& weights, bool cd_box_clog,
                              double cd_box_x0, const std::vector<std::vector<int>>& coll_groups,
                              const std::vector<int>& free_agents, const PosCache* pos_cache,
                   double coll_x0, double cd_mono_xdot_eps) {
  g_coll_x0 = coll_x0;
  const int na = static_cast<int>(cgs.size());
  const auto off = agent_offsets(cgs, cds);
  std::vector<int> free_off;
  int n_free = 0;
  const auto ids = free_agent_offsets(cgs, cds, free_agents, na, free_off, n_free);
  std::vector<double> g(static_cast<size_t>(n_free), 0.0);
  for (int i : ids) {
    const int n_sp = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
    const int n_tmp = static_cast<int>(cds[static_cast<size_t>(i)].size());
    const int n = agent_n_dof(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)]);
    const int oi = free_off[static_cast<size_t>(i)];
    std::vector<double> gk(static_cast<size_t>(n), 0.0);
    auto add = [&](const std::vector<double>& v, double w) {
      const int m = std::min(n, static_cast<int>(v.size()));
      for (int k = 0; k < m; ++k) gk[static_cast<size_t>(k)] += w * v[static_cast<size_t>(k)];
    };
    if (weights[0] > 0.0)
      add(grad_velocity(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp, n_sp, k_tmp, n_tmp,
                        duration, t_nodes, reparam, v_max, vel_beta, eps),
          weights[0]);
    if (weights[1] > 0.0)
      add(grad_length(cgs[static_cast<size_t>(i)], k_sp, n_sp, n_tmp, s_len), weights[1]);
    if (weights[2] > 0.0)
      add(grad_target(cgs[static_cast<size_t>(i)], k_sp, n_sp, n_tmp, p_stars_xy[static_cast<size_t>(2 * i)],
                      p_stars_xy[static_cast<size_t>(2 * i + 1)]),
          weights[2]);
    if (weights[3] > 0.0)
      add(grad_wall(cgs[static_cast<size_t>(i)], k_sp, n_sp, n_tmp, sdf, d_wall, wall_x0, wall_n_samples),
          weights[3]);
    if (weights[6] > 0.0 || weights[7] > 0.0) {
      add(grad_cd_penalty(cds[static_cast<size_t>(i)], 2 * n_sp, weights[6], cd_box_x0, cd_box_clog),
          1.0);
      if (weights[7] > 0.0)
        grad_xdot_mono_add(gk, 2 * n_sp, cds[static_cast<size_t>(i)], k_tmp, n_tmp,
                           duration, t_nodes, reparam, weights[7], cd_mono_xdot_eps);
    }
    for (int k = 0; k < n; ++k) g[static_cast<size_t>(oi + k)] = gk[static_cast<size_t>(k)];
  }
  if (weights[4] > 0.0 && na >= 2) {
    const double w4 = weights[4];
    (void)coll_groups;
    std::vector<std::vector<double>> pts;
    coll_positions(cgs, cds, k_sp, k_tmp, duration, reparam, t_coll, free_off, pos_cache, pts);
    const double tau2 = coll_sup2(coll_tau);
    // w4 is the mean-form factor, defined at the top of this block
    for_each_free_alltoall_edge(na, free_off, [&](int i, int j) {
      const int fi = free_off[static_cast<size_t>(i)];
      const int fj = free_off[static_cast<size_t>(j)];
      if (!clog_pair_active(pts[static_cast<size_t>(i)], pts[static_cast<size_t>(j)], tau2))
        return;
      const int n_sp_i = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
      const int n_tmp_i = static_cast<int>(cds[static_cast<size_t>(i)].size());
      const int n_sp_j = static_cast<int>(cgs[static_cast<size_t>(j)].size() / 2);
      const int n_tmp_j = static_cast<int>(cds[static_cast<size_t>(j)].size());
      if (fi >= 0 && fj >= 0) {
        auto pair = grad_collision(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp, n_sp_i,
                                   k_tmp, n_tmp_i, duration, reparam, cgs[static_cast<size_t>(j)],
                                   cds[static_cast<size_t>(j)], k_sp, n_sp_j, k_tmp, n_tmp_j, duration,
                                   reparam, t_coll, coll_tau, pair_beta);
        embed_pair_g_free(g, pair, off, free_off, i, j, w4);
      } else if (fi >= 0) {
        auto gi = grad_pair_onesided(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp, n_sp_i,
                                     k_tmp, n_tmp_i, duration, reparam, t_coll, pts[static_cast<size_t>(j)],
                                     true, coll_tau, pair_beta);
        for (size_t k = 0; k < gi.size(); ++k) g[static_cast<size_t>(fi) + k] += w4 * gi[k];
      } else {
        auto gj = grad_pair_onesided(cgs[static_cast<size_t>(j)], cds[static_cast<size_t>(j)], k_sp, n_sp_j,
                                     k_tmp, n_tmp_j, duration, reparam, t_coll, pts[static_cast<size_t>(i)],
                                     true, coll_tau, pair_beta);
        for (size_t k = 0; k < gj.size(); ++k) g[static_cast<size_t>(fj) + k] += w4 * gj[k];
      }
    });
  }
  if (weights[5] > 0.0) {
    int ng = 0;
    for (size_t q = 0; q < attrs.size(); ++q) if (attrs[q].ids.size() >= 2) ++ng;
    if (ng < 1) ng = 1;
    for (const auto& ac : attrs) {
      if (ac.ids.size() < 2) continue;
      const auto ta = linspace(ac.t0, ac.t1, ac.n_t);
    const auto wa = quad_weights(ta);
    double wsum = 0.0;
    for (size_t q = 0; q < wa.size(); ++q) wsum += wa[q];
    // Degree normalisation: groups are disjoint (agent_init never reuses an agent), so every
    // member of an m-agent group has pairing degree m-1; dividing by it makes one agent's
    // total pull independent of how large its group is.
    const double w_attr = weights[5] / (wsum * ng * static_cast<double>(ac.ids.size() - 1));
      for (size_t ii = 0; ii < ac.ids.size(); ++ii)
        for (size_t jj = ii + 1; jj < ac.ids.size(); ++jj) {
          const int i = ac.ids[ii], j = ac.ids[jj];
          if (i < 0 || j < 0 || i >= na || j >= na) continue;
          const int fi = free_off[static_cast<size_t>(i)];
          const int fj = free_off[static_cast<size_t>(j)];
          if (fi < 0 && fj < 0) continue;
          const int n_sp_i = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
          const int n_tmp_i = static_cast<int>(cds[static_cast<size_t>(i)].size());
          const int n_sp_j = static_cast<int>(cgs[static_cast<size_t>(j)].size() / 2);
          const int n_tmp_j = static_cast<int>(cds[static_cast<size_t>(j)].size());
          if (fi >= 0 && fj >= 0) {
            auto pair = grad_attraction(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp,
                                        n_sp_i, k_tmp, n_tmp_i, duration, reparam,
                                        cgs[static_cast<size_t>(j)], cds[static_cast<size_t>(j)], k_sp,
                                        n_sp_j, k_tmp, n_tmp_j, duration, reparam, ta, attr_sigma,
                                        pair_beta);
            embed_pair_g_free(g, pair, off, free_off, i, j, w_attr);
          } else {
            // free vs frozen attr partner
            std::vector<std::vector<double>> pts_a;
            precompute_agent_positions(
                {cgs[static_cast<size_t>(i)], cgs[static_cast<size_t>(j)]},
                {cds[static_cast<size_t>(i)], cds[static_cast<size_t>(j)]}, k_sp, k_tmp, duration, reparam,
                ta, pts_a);
            if (fi >= 0) {
              auto gi = grad_pair_onesided(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp,
                                           n_sp_i, k_tmp, n_tmp_i, duration, reparam, ta, pts_a[1], false,
                                           attr_sigma, pair_beta);
              for (size_t k = 0; k < gi.size(); ++k) g[static_cast<size_t>(fi) + k] += w_attr * gi[k];
            } else {
              auto gj = grad_pair_onesided(cgs[static_cast<size_t>(j)], cds[static_cast<size_t>(j)], k_sp,
                                           n_sp_j, k_tmp, n_tmp_j, duration, reparam, ta, pts_a[0], false,
                                           attr_sigma, pair_beta);
              for (size_t k = 0; k < gj.size(); ++k) g[static_cast<size_t>(fj) + k] += w_attr * gj[k];
            }
          }
        }
    }
  }
  return g;
}

CooTriplets hess_free_coo(const std::vector<std::vector<double>>& cgs,
                          const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp, double duration,
                          ReparamMode reparam, const std::vector<double>& p_stars_xy,
                          const std::vector<double>& t_nodes, const std::vector<double>& s_len,
                          const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples,
                          double v_max, double vel_beta, double eps,
                          const std::vector<double>& t_coll, const std::vector<AttrConstraint>& attrs,
                          double coll_tau, double pair_beta, double attr_sigma,
                          const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
                          const std::vector<std::vector<int>>& coll_groups,
                          const std::vector<int>& free_agents, const PosCache* pos_cache,
                   double coll_x0, double cd_mono_xdot_eps) {
  g_coll_x0 = coll_x0;
  const int na = static_cast<int>(cgs.size());
  const auto off = agent_offsets(cgs, cds);
  std::vector<int> free_off;
  int n_free = 0;
  const auto ids = free_agent_offsets(cgs, cds, free_agents, na, free_off, n_free);
  CooTriplets T;
  T.n = n_free;
  T.reserve(static_cast<size_t>(n_free) * 64);
  for (int i : ids) {
    const int n_sp = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
    const int n_tmp = static_cast<int>(cds[static_cast<size_t>(i)].size());
    const int n = agent_n_dof(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)]);
    const int oi = free_off[static_cast<size_t>(i)];
    std::vector<double> Hk(static_cast<size_t>(n * n), 0.0);
    auto add = [&](const std::vector<double>& M, double w) {
      const int m = std::min(n * n, static_cast<int>(M.size()));
      for (int a = 0; a < m; ++a) Hk[static_cast<size_t>(a)] += w * M[static_cast<size_t>(a)];
    };
    if (weights[0] > 0.0)
      add(hess_velocity(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp, n_sp, k_tmp, n_tmp,
                        duration, t_nodes, reparam, v_max, vel_beta, eps),
          weights[0]);
    if (weights[1] > 0.0)
      add(hess_length(cgs[static_cast<size_t>(i)], k_sp, n_sp, n_tmp, s_len), weights[1]);
    if (weights[2] > 0.0)
      add(hess_target(cgs[static_cast<size_t>(i)], k_sp, n_sp, n_tmp, p_stars_xy[static_cast<size_t>(2 * i)],
                      p_stars_xy[static_cast<size_t>(2 * i + 1)]),
          weights[2]);
    if (weights[3] > 0.0)
      add(hess_wall(cgs[static_cast<size_t>(i)], k_sp, n_sp, n_tmp, sdf, d_wall, wall_x0, wall_n_samples),
          weights[3]);
    if (weights[6] > 0.0 || weights[7] > 0.0) {
      add(hess_cd_penalty(cds[static_cast<size_t>(i)], 2 * n_sp, weights[6], cd_box_x0, cd_box_clog),
          1.0);
      if (weights[7] > 0.0)
        hess_xdot_mono_add(Hk, n, 2 * n_sp, cds[static_cast<size_t>(i)], k_tmp, n_tmp,
                           duration, t_nodes, reparam, weights[7], cd_mono_xdot_eps);
    }
    for (int a = 0; a < n; ++a)
      for (int b = 0; b < n; ++b) {
        const double v = Hk[static_cast<size_t>(a * n + b)];
        if (v != 0.0) T.add(oi + a, oi + b, v);
      }
  }
  if (weights[4] > 0.0 && na >= 2) {
    const double w4 = weights[4];
    (void)coll_groups;
    std::vector<std::vector<double>> pts;
    coll_positions(cgs, cds, k_sp, k_tmp, duration, reparam, t_coll, free_off, pos_cache, pts);
    const double tau2 = coll_sup2(coll_tau);
    // w4 is the mean-form factor, defined at the top of this block
    for_each_free_alltoall_edge(na, free_off, [&](int i, int j) {
      const int fi = free_off[static_cast<size_t>(i)];
      const int fj = free_off[static_cast<size_t>(j)];
      if (!clog_pair_active(pts[static_cast<size_t>(i)], pts[static_cast<size_t>(j)], tau2))
        return;
      const int n_sp_i = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
      const int n_tmp_i = static_cast<int>(cds[static_cast<size_t>(i)].size());
      const int n_sp_j = static_cast<int>(cgs[static_cast<size_t>(j)].size() / 2);
      const int n_tmp_j = static_cast<int>(cds[static_cast<size_t>(j)].size());
      if (fi >= 0 && fj >= 0) {
        auto pair = hess_collision(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp, n_sp_i,
                                   k_tmp, n_tmp_i, duration, reparam, cgs[static_cast<size_t>(j)],
                                   cds[static_cast<size_t>(j)], k_sp, n_sp_j, k_tmp, n_tmp_j, duration,
                                   reparam, t_coll, coll_tau, pair_beta);
        embed_pair_H_free(T, pair, off, free_off, i, j, w4);
      } else if (fi >= 0) {
        std::vector<double> Hii;
        hess_pair_onesided(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp, n_sp_i, k_tmp,
                           n_tmp_i, duration, reparam, t_coll, pts[static_cast<size_t>(j)], true, coll_tau,
                           pair_beta, Hii);
        const int ni = off[static_cast<size_t>(i) + 1] - off[static_cast<size_t>(i)];
        add_local_H(T, fi, ni, Hii, w4);
      } else {
        std::vector<double> Hjj;
        hess_pair_onesided(cgs[static_cast<size_t>(j)], cds[static_cast<size_t>(j)], k_sp, n_sp_j, k_tmp,
                           n_tmp_j, duration, reparam, t_coll, pts[static_cast<size_t>(i)], true, coll_tau,
                           pair_beta, Hjj);
        const int nj = off[static_cast<size_t>(j) + 1] - off[static_cast<size_t>(j)];
        add_local_H(T, fj, nj, Hjj, w4);
      }
    });
  }
  if (weights[5] > 0.0) {
    int ng = 0;
    for (size_t q = 0; q < attrs.size(); ++q) if (attrs[q].ids.size() >= 2) ++ng;
    if (ng < 1) ng = 1;
    for (const auto& ac : attrs) {
      if (ac.ids.size() < 2) continue;
      const auto ta = linspace(ac.t0, ac.t1, ac.n_t);
    const auto wa = quad_weights(ta);
    double wsum = 0.0;
    for (size_t q = 0; q < wa.size(); ++q) wsum += wa[q];
    // Degree normalisation: groups are disjoint (agent_init never reuses an agent), so every
    // member of an m-agent group has pairing degree m-1; dividing by it makes one agent's
    // total pull independent of how large its group is.
    const double w_attr = weights[5] / (wsum * ng * static_cast<double>(ac.ids.size() - 1));
      for (size_t ii = 0; ii < ac.ids.size(); ++ii)
        for (size_t jj = ii + 1; jj < ac.ids.size(); ++jj) {
          const int i = ac.ids[ii], j = ac.ids[jj];
          if (i < 0 || j < 0 || i >= na || j >= na) continue;
          const int fi = free_off[static_cast<size_t>(i)];
          const int fj = free_off[static_cast<size_t>(j)];
          if (fi < 0 && fj < 0) continue;
          const int n_sp_i = static_cast<int>(cgs[static_cast<size_t>(i)].size() / 2);
          const int n_tmp_i = static_cast<int>(cds[static_cast<size_t>(i)].size());
          const int n_sp_j = static_cast<int>(cgs[static_cast<size_t>(j)].size() / 2);
          const int n_tmp_j = static_cast<int>(cds[static_cast<size_t>(j)].size());
          if (fi >= 0 && fj >= 0) {
            auto pair = hess_attraction(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp,
                                        n_sp_i, k_tmp, n_tmp_i, duration, reparam,
                                        cgs[static_cast<size_t>(j)], cds[static_cast<size_t>(j)], k_sp,
                                        n_sp_j, k_tmp, n_tmp_j, duration, reparam, ta, attr_sigma,
                                        pair_beta);
            embed_pair_H_free(T, pair, off, free_off, i, j, w_attr);
          } else {
            std::vector<std::vector<double>> pts_a;
            precompute_agent_positions(
                {cgs[static_cast<size_t>(i)], cgs[static_cast<size_t>(j)]},
                {cds[static_cast<size_t>(i)], cds[static_cast<size_t>(j)]}, k_sp, k_tmp, duration, reparam,
                ta, pts_a);
            if (fi >= 0) {
              std::vector<double> Hii;
              hess_pair_onesided(cgs[static_cast<size_t>(i)], cds[static_cast<size_t>(i)], k_sp, n_sp_i,
                                 k_tmp, n_tmp_i, duration, reparam, ta, pts_a[1], false, attr_sigma,
                                 pair_beta, Hii);
              const int ni = off[static_cast<size_t>(i) + 1] - off[static_cast<size_t>(i)];
              add_local_H(T, fi, ni, Hii, w_attr);
            } else {
              std::vector<double> Hjj;
              hess_pair_onesided(cgs[static_cast<size_t>(j)], cds[static_cast<size_t>(j)], k_sp, n_sp_j,
                                 k_tmp, n_tmp_j, duration, reparam, ta, pts_a[0], false, attr_sigma,
                                 pair_beta, Hjj);
              const int nj = off[static_cast<size_t>(j) + 1] - off[static_cast<size_t>(j)];
              add_local_H(T, fj, nj, Hjj, w_attr);
            }
          }
        }
    }
  }
  return T;
}

std::vector<double> hess_free(const std::vector<std::vector<double>>& cgs,
                              const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp,
                              double duration, ReparamMode reparam,
                              const std::vector<double>& p_stars_xy, const std::vector<double>& t_nodes,
                              const std::vector<double>& s_len, const GridSDF& sdf, double d_wall,
                              double wall_x0, int wall_n_samples, double v_max,
                              double vel_beta, double eps, const std::vector<double>& t_coll,
                              const std::vector<AttrConstraint>& attrs, double coll_tau, double pair_beta,
                              double attr_sigma, const std::vector<double>& weights, bool cd_box_clog,
                              double cd_box_x0, const std::vector<std::vector<int>>& coll_groups,
                              const std::vector<int>& free_agents, const PosCache* pos_cache,
                   double coll_x0, double cd_mono_xdot_eps) {
  const CooTriplets T = hess_free_coo(cgs, cds, k_sp, k_tmp, duration, reparam, p_stars_xy, t_nodes, s_len,
                                      sdf, d_wall, wall_x0, wall_n_samples, v_max, vel_beta, eps,
                                      t_coll, attrs, coll_tau, pair_beta, attr_sigma, weights, cd_box_clog,
                                      cd_box_x0, coll_groups, free_agents, pos_cache, coll_x0,
                                      cd_mono_xdot_eps);
  std::vector<double> H(static_cast<size_t>(T.n) * static_cast<size_t>(T.n), 0.0);
  for (size_t e = 0; e < T.vals.size(); ++e)
    H[static_cast<size_t>(T.rows[e]) * static_cast<size_t>(T.n) + static_cast<size_t>(T.cols[e])] +=
        T.vals[e];
  return H;
}

double max_step_size_wall(const std::vector<std::vector<double>>& cgs0,
                          const std::vector<std::vector<double>>& cgs1, int k_sp, const GridSDF& sdf,
                          int wall_n_samples, double dist_tol, int num_checks, int num_iters) {
  if (cgs0.empty() || cgs0.size() != cgs1.size()) return 1.0;
  const int na = static_cast<int>(cgs0.size());
  std::vector<std::vector<double>> s_nodes(static_cast<size_t>(na));
  std::vector<std::vector<double>> U(static_cast<size_t>(na));
  std::vector<std::vector<Vec2>> pts0(static_cast<size_t>(na));
  for (int a = 0; a < na; ++a) {
    const int n_cp = static_cast<int>(cgs0[static_cast<size_t>(a)].size() / 2);
    U[static_cast<size_t>(a)] = open_uniform_knots(n_cp, k_sp);
    s_nodes[static_cast<size_t>(a)] = wall_nodes(k_sp, n_cp, U[static_cast<size_t>(a)], wall_n_samples);
    const int ns = static_cast<int>(s_nodes[static_cast<size_t>(a)].size());
    pts0[static_cast<size_t>(a)].resize(static_cast<size_t>(ns));
    for (int j = 0; j < ns; ++j)
      pts0[static_cast<size_t>(a)][static_cast<size_t>(j)] =
          gamma_at(s_nodes[static_cast<size_t>(a)][static_cast<size_t>(j)], cgs0[static_cast<size_t>(a)],
                   k_sp, n_cp, U[static_cast<size_t>(a)], 0);
  }

  auto hits = [&](double alpha) -> bool {
    for (int a = 0; a < na; ++a) {
      const auto& cg0 = cgs0[static_cast<size_t>(a)];
      const auto& cg1 = cgs1[static_cast<size_t>(a)];
      const int n_cp = static_cast<int>(cg0.size() / 2);
      std::vector<double> cgm(cg0.size());
      for (size_t i = 0; i < cg0.size(); ++i)
        cgm[i] = alpha * cg1[i] + (1.0 - alpha) * cg0[i];
      const int ns = static_cast<int>(s_nodes[static_cast<size_t>(a)].size());
      for (int j = 0; j < ns; ++j) {
        const Vec2 p1 = gamma_at(s_nodes[static_cast<size_t>(a)][static_cast<size_t>(j)], cgm, k_sp, n_cp,
                                 U[static_cast<size_t>(a)], 0);
        const Vec2& p0 = pts0[static_cast<size_t>(a)][static_cast<size_t>(j)];
        for (int t = 1; t <= num_checks; ++t) {
          const double w = static_cast<double>(t) / static_cast<double>(num_checks);
          const Vec2 xt = p0 * w + p1 * (1.0 - w);
          if (sdf.distance(xt) <= dist_tol) return true;
        }
      }
    }
    return false;
  };

  double alpha = 1.0;
  for (int it = 0; it < num_iters; ++it) {
    if (hits(alpha))
      alpha *= 0.5;
    else
      return alpha;
  }
  return std::max(alpha, 1e-10);
}

// p(t) only: temporal value without the dx/dxd Jacobians eval_temp would also build.
static Vec2 p_at(const Ctx& c, const std::vector<double>& cg, const std::vector<double>& cd, double ti) {
  double xi = 0.0;
  if (c.reparam == ReparamLinear)
    xi = ti / c.duration;
  else if (c.reparam == ReparamSpline)
    xi = temp_x(ti, c.duration, cd, c.k_tmp, c.n_cp_tmp, c.Utmp, 0);
  return gamma_at(xi, cg, c.k_sp, c.n_cp_sp, c.Usp, 0);
}

double max_step_size_ccd(const std::vector<std::vector<double>>& cgs0,
                         const std::vector<std::vector<double>>& cds0,
                         const std::vector<std::vector<double>>& cgs1,
                         const std::vector<std::vector<double>>& cds1, int k_sp, int k_tmp,
                         double duration, ReparamMode reparam, const GridSDF& sdf, int wall_n_samples,
                         const std::vector<double>& t_coll, const std::vector<int>& free_agents,
                         bool do_coll, double coll_tau, double d_wall, double dist_tol, int num_checks,
                         int num_iters, bool prune, double alpha0, const PosCache* pos_cache) {
  const int na = static_cast<int>(cgs0.size());
  if (na == 0 || static_cast<int>(cgs1.size()) != na) return 1.0;
  std::vector<char> is_free(static_cast<size_t>(na), 0);
  for (int a : free_agents)
    if (a >= 0 && a < na) is_free[static_cast<size_t>(a)] = 1;
  std::vector<int> moving;
  for (int a = 0; a < na; ++a)
    if (is_free[static_cast<size_t>(a)]) moving.push_back(a);
  if (moving.empty()) return 1.0;

  std::vector<Ctx> ctx;
  ctx.reserve(static_cast<size_t>(na));
  for (int a = 0; a < na; ++a)
    ctx.push_back(make_ctx(k_sp, static_cast<int>(cgs0[static_cast<size_t>(a)].size() / 2), k_tmp,
                static_cast<int>(cds0[static_cast<size_t>(a)].size()), duration, reparam));

  // Wall: sample nodes, gamma(x0) and the x0 gap once, moving agents only.
  std::vector<std::vector<double>> s_nodes(static_cast<size_t>(na));
  std::vector<std::vector<Vec2>> wall0(static_cast<size_t>(na));
  std::vector<std::vector<double>> wall_gap0(static_cast<size_t>(na));
  for (int a : moving) {
    const size_t ua = static_cast<size_t>(a);
    s_nodes[ua] = wall_nodes(k_sp, ctx[ua].n_cp_sp, ctx[ua].Usp, wall_n_samples);
    wall0[ua].resize(s_nodes[ua].size());
    wall_gap0[ua].resize(s_nodes[ua].size());
    for (size_t j = 0; j < s_nodes[ua].size(); ++j) {
      wall0[ua][j] = gamma_at(s_nodes[ua][j], cgs0[ua], k_sp, ctx[ua].n_cp_sp, ctx[ua].Usp, 0);
      wall_gap0[ua][j] = sdf.distance(wall0[ua][j]) - d_wall;
    }
  }

  // Collision: p(t_coll) at x0 for every agent; frozen rows stay valid for all alpha.
  const int nt = static_cast<int>(t_coll.size());
  const bool coll = do_coll && na >= 2 && nt > 0;
  const double contact = 2.0 * coll_tau;  // pair contact distance, mirrors coll_gap()
  std::vector<std::vector<Vec2>> P0(static_cast<size_t>(na)), PA(static_cast<size_t>(na));
  // Per-agent per-node displacement |PA - P0| at the current alpha (0 for frozen agents),
  // used by the conservative triangle-inequality prune.
  std::vector<std::vector<double>> disp(static_cast<size_t>(na));
  std::vector<std::pair<int, int>> edges;
  std::vector<double> d0;
  if (coll) {
    // A frozen agent's p(t_coll) cannot move during this call, so its row is read from the
    // Problem's PosCache -- the same rows energy/grad/hess already trust -- instead of being
    // re-evaluated here for every agent on every halving trial. Shape guard mirrors
    // coll_positions(); free rows always take the p_at path so their values are untouched.
    const bool use_cache = pos_cache != nullptr &&
                           pos_cache->pts.size() == static_cast<size_t>(na) &&
                           pos_cache->n_t == t_coll.size();
    for (int a = 0; a < na; ++a) {
      const size_t ua = static_cast<size_t>(a);
      P0[ua].resize(static_cast<size_t>(nt));
      disp[ua].assign(static_cast<size_t>(nt), 0.0);
      if (use_cache && !is_free[ua]) {
        const std::vector<double>& cp = pos_cache->pts[ua];
        for (int q = 0; q < nt; ++q)
          P0[ua][static_cast<size_t>(q)] =
              Vec2(cp[static_cast<size_t>(2 * q)], cp[static_cast<size_t>(2 * q + 1)]);
      } else {
        for (int q = 0; q < nt; ++q)
          P0[ua][static_cast<size_t>(q)] = p_at(ctx[ua], cgs0[ua], cds0[ua], t_coll[static_cast<size_t>(q)]);
      }
    }
    PA = P0;
    for (int i = 0; i < na; ++i)
      for (int j = i + 1; j < na; ++j)
        if (is_free[static_cast<size_t>(i)] || is_free[static_cast<size_t>(j)]) edges.emplace_back(i, j);
    d0.resize(edges.size() * static_cast<size_t>(nt));
    for (size_t e = 0; e < edges.size(); ++e)
      for (int q = 0; q < nt; ++q)
        d0[e * static_cast<size_t>(nt) + static_cast<size_t>(q)] =
            (P0[static_cast<size_t>(edges[e].first)][static_cast<size_t>(q)] -
             P0[static_cast<size_t>(edges[e].second)][static_cast<size_t>(q)])
                .norm();
  }

  std::vector<double> cgm, cdm;
  auto wall_hit = [&](double alpha) -> bool {
    for (int a : moving) {
      const size_t ua = static_cast<size_t>(a);
      cgm.resize(cgs0[ua].size());
      for (size_t i = 0; i < cgm.size(); ++i)
        cgm[i] = alpha * cgs1[ua][i] + (1.0 - alpha) * cgs0[ua][i];
      for (size_t j = 0; j < s_nodes[ua].size(); ++j) {
        const Vec2 p1 = gamma_at(s_nodes[ua][j], cgm, k_sp, ctx[ua].n_cp_sp, ctx[ua].Usp, 0);
        const Vec2& p0 = wall0[ua][j];
        const double gap0 = wall_gap0[ua][j];
        // c = 0 is the candidate endpoint (p1); the start point is excluded (it is
        // feasible by construction, so testing it only wastes a sample).
        for (int c = 0; c < num_checks; ++c) {
          const double w = static_cast<double>(c) / static_cast<double>(num_checks);
          const double gap = sdf.distance(p0 * w + p1 * (1.0 - w)) - d_wall;
          // newly entering the dead zone, or already inside and getting worse
          if (gap <= dist_tol && (gap0 > dist_tol || gap < gap0)) return true;
        }
      }
    }
    return false;
  };

  auto coll_hit = [&](double alpha) -> bool {
    if (!coll) return false;
    for (int a : moving) {
      const size_t ua = static_cast<size_t>(a);
      cgm.resize(cgs0[ua].size());
      for (size_t i = 0; i < cgm.size(); ++i)
        cgm[i] = alpha * cgs1[ua][i] + (1.0 - alpha) * cgs0[ua][i];
      cdm.resize(cds0[ua].size());
      for (size_t i = 0; i < cdm.size(); ++i)
        cdm[i] = alpha * cds1[ua][i] + (1.0 - alpha) * cds0[ua][i];
      for (int q = 0; q < nt; ++q) {
        const size_t uq = static_cast<size_t>(q);
        PA[ua][uq] = p_at(ctx[ua], cgm, cdm, t_coll[uq]);
        disp[ua][uq] = (PA[ua][uq] - P0[ua][uq]).norm();
      }
    }
    for (size_t e = 0; e < edges.size(); ++e) {
      const size_t ui = static_cast<size_t>(edges[e].first), uj = static_cast<size_t>(edges[e].second);
      for (int q = 0; q < nt; ++q) {
        const size_t uq = static_cast<size_t>(q);
        const double dd0 = d0[e * static_cast<size_t>(nt) + uq];
        // Conservative prune: for any w, d(w) >= dd0 - |dPi| - |dPj| (triangle inequality),
        // so a pair whose lower bound clears contact cannot be a hit at any sample.
        if (prune && dd0 - disp[ui][uq] - disp[uj][uq] > contact + dist_tol) continue;
        const double gap0 = dd0 - contact;
        for (int c = 0; c < num_checks; ++c) {
          const double w = static_cast<double>(c) / static_cast<double>(num_checks);
          const Vec2 pi = P0[ui][uq] * w + PA[ui][uq] * (1.0 - w);
          const Vec2 pj = P0[uj][uq] * w + PA[uj][uq] * (1.0 - w);
          const double gap = (pi - pj).norm() - contact;
          // newly entering the dead zone, or already inside and getting worse
          if (gap <= dist_tol && (gap0 > dist_tol || gap < gap0)) return true;
        }
      }
    }
    return false;
  };

  double alpha = alpha0;
  for (int it = 0; it < num_iters; ++it) {
    if (wall_hit(alpha) || coll_hit(alpha))
      alpha *= 0.5;
    else
      return alpha;   // this alpha was just tested and passed
  }
  // Detection budget exhausted: every alpha tried was rejected. Returning a step here would
  // hand the line search an UNTESTED alpha (the old code floored it at 1e-10 and called it a
  // step), so report failure instead -- 0.0 keeps the current, still-feasible iterate and lets
  // the solver's own line_search_failed path fire, instead of silently moving to a point that
  // may sit inside a 1e9 dead branch.
  return 0.0;
}

}  // namespace trajopt
