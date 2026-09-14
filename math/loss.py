"""Symbolic energies — Option 1 (spline reparameterization).

Gradients and Hessians use two-factor chain rule through intermediate
quantities (γ, x^{c_d}(t), p(t)); inner Jacobians/Hessians filled in code.
"""

import sympy as sp
from sympy import init_printing

init_printing(use_latex="mathjax")

# Set True only when you need explicit γ_x / γ_y component formulas.
EXPAND_COMPONENTS = False


def sqnorm(v):
    return (v.T * v)[0, 0]


def tex(expr) -> str:
    return sp.latex(expr).replace(r"\operatorname{xcd}", r"x^{c_d}")


_SECTION_BAR = "%" * 78


def section(title: str) -> None:
    print(_SECTION_BAR)
    print(rf"\paragraph{{{title}}}")
    print(_SECTION_BAR)
    print()


def disp(*parts):
    chunks = [p if isinstance(p, str) else tex(p) for p in parts]
    print(r"\begin{dmath}")
    print(" ".join(chunks))
    print(r"\end{dmath}")
    print()


def disp_hess(prefix, H_cg_cg, H_cd_cd, H_cg_cd, H_cd_cg):
    """Print all Hessian blocks; mixed partials are listed in both orders."""
    disp(rf"\frac{{\partial^2 {prefix}}}{{\partial c_{{g}}^{{2}}}} =", H_cg_cg)
    disp(rf"\frac{{\partial^2 {prefix}}}{{\partial c_{{d}}^{{2}}}} =", H_cd_cd)
    disp(
        rf"\frac{{\partial^2 {prefix}}}{{\partial c_{{d}} \partial c_{{g}}}}"
        rf"=\frac{{\partial}}{{\partial c_{{d}}}}\!\left(\frac{{\partial {prefix}}}{{\partial c_{{g}}}}\right) =",
        H_cg_cd,
    )
    disp(
        rf"\frac{{\partial^2 {prefix}}}{{\partial c_{{g}} \partial c_{{d}}}}"
        rf"=\frac{{\partial}}{{\partial c_{{g}}}}\!\left(\frac{{\partial {prefix}}}{{\partial c_{{d}}}}\right) =",
        H_cd_cg,
    )


# --- shared symbols ---
t, T = sp.symbols("t T")
cg, cd = sp.symbols("c_g c_d")
s = sp.Symbol("s")

x = sp.Function("xcd")(t, cd)
x_dot = sp.diff(x, t)

# --- shared γ(s) shorthand (spatial curve; definitions in Notation) ---
_g = r"\gamma^{c_g}(s)"
_gs = r"\gamma_s^{c_g}(s)"
_gss = r"\gamma_{ss}^{c_g}(s)"
_gsss = r"\gamma_{sss}^{c_g}(s)"
_gcg = r"\gamma_{c_g}^{c_g}(s)"
_gcgcg = r"\gamma_{c_gc_g}^{c_g}(s)"
_gscg = r"\gamma_{sc_g}^{c_g}(s)"
_gscgcg = r"\partial_s\!\left(" + _gcgcg + r"\right)"
_at_1 = r"\bigg|_{s=1}"
_gcg_at_1 = _gcg + _at_1
_gcgcg_at_1 = _gcgcg + _at_1
_dnorm_gamma_s = (
    r"\frac{\partial \left\|" + _gs + r"\right\|^2}{\partial " + _gs + r"}"
)
_d2norm_gamma_s = (
    r"\frac{\partial^2 \left\|" + _gs + r"\right\|^2}{\partial " + _gs + r"^2}"
)

# --- temporal: x^{c_d}(t) on curve, p(t) in R^2 (Notation section) ---
_xcd = r"x^{c_d}(t)"
_dot_xcd = r"\dot{x}^{c_d}(t)"
_dx_dcd = r"\frac{\partial x^{c_d}(t)}{\partial c_{d}}"
_d2x_dcd2 = r"\frac{\partial^2 x^{c_d}(t)}{\partial c_{d}^{2}}"
_gs_x = r"\gamma_s^{c_g}(" + _xcd + r")"
_gss_x = r"\gamma_{ss}^{c_g}(" + _xcd + r")"
_gsss_x = r"\gamma_{sss}^{c_g}(" + _xcd + r")"
_gcg_x = r"\gamma_{c_g}^{c_g}(" + _xcd + r")"
_gcgcg_x = r"\gamma_{c_gc_g}^{c_g}(" + _xcd + r")"
_gscg_x = r"\gamma_{sc_g}^{c_g}(" + _xcd + r")"
_gscgcg_x = r"\partial_s\!\left(\gamma_{c_gc_g}^{c_g}(" + _xcd + r")\right)"
_gamma_s_norm2_x = r"\left\|" + _gs_x + r"\right\|^2"
_dnorm_gamma_s_x = (
    r"\frac{\partial \left\|" + _gs_x + r"\right\|^2}{\partial " + _gs_x + r"}"
)
_d2norm_gamma_s_x = (
    r"\frac{\partial^2 \left\|" + _gs_x + r"\right\|^2}{\partial " + _gs_x + r"^2}"
)
_p = r"p(t)"
_dp_dcg = r"\frac{\partial " + _p + r"}{\partial c_{g}}"
_dp_dcd = r"\frac{\partial " + _p + r"}{\partial c_{d}}"
_d2p_dcg2 = r"\frac{\partial^2 " + _p + r"}{\partial c_{g}^{2}}"
_d2p_dcd2 = r"\frac{\partial^2 " + _p + r"}{\partial c_{d}^{2}}"
_d2p_dcg_cd = r"\frac{\partial^2 " + _p + r"}{\partial c_{g}\partial c_{d}}"

# --- velocity soft box on v=||ṗ|| (world/test2 walk_speed); β = vel_beta ---
# h(v) = (softplus(β(v_min−v))/β)² + (softplus(β(v−v_max))/β)²
# ṗ = γ_s(x^{c_d}) ẋ^{c_d}
v_min, v_max, beta_vel = sp.symbols(r"v_{\mathrm{min}} v_{\mathrm{max}} \beta_{\mathrm{vel}}")
_v_def = r"v(t)=\left\|\dot{p}(t)\right\|=\left\|" + _gs_x + r"\right\|\,\left|" + _dot_xcd + r"\right|"
_h_vel = (
    r"h_{\mathrm{vel}}(v)"
    r"=\left(\frac{\mathrm{softplus}\!\left(\beta_{\mathrm{vel}}(v_{\mathrm{min}}-v)\right)}"
    r"{\beta_{\mathrm{vel}}}\right)^{2}"
    r"+\left(\frac{\mathrm{softplus}\!\left(\beta_{\mathrm{vel}}(v-v_{\mathrm{max}})\right)}"
    r"{\beta_{\mathrm{vel}}}\right)^{2}"
)
E_v = sp.Symbol(
    r"E_{\mathrm{vel}}=\int_0^T h_{\mathrm{vel}}\!\left(v(t)\right)\,\mathrm{d}t",
)
grad_cg_vel = sp.Symbol(
    r"\int_0^T h_{\mathrm{vel}}'(v)\,"
    r"\frac{\partial v}{\partial c_{g}}\,\mathrm{d}t",
)
grad_cd_vel = sp.Symbol(
    r"\int_0^T h_{\mathrm{vel}}'(v)\,"
    r"\frac{\partial v}{\partial c_{d}}\,\mathrm{d}t",
)
hess_cg_cg_vel = sp.Symbol(
    r"\int_0^T \Bigl("
    r"h_{\mathrm{vel}}''(v)\,"
    r"\frac{\partial v}{\partial c_{g}}\left(\frac{\partial v}{\partial c_{g}}\right)^{\!\top}"
    r"+ h_{\mathrm{vel}}'(v)\,\frac{\partial^2 v}{\partial c_{g}^{2}}"
    r"\Bigr)\,\mathrm{d}t",
)
hess_cd_cd_vel = sp.Symbol(
    r"\int_0^T \Bigl("
    r"h_{\mathrm{vel}}''(v)\,"
    r"\frac{\partial v}{\partial c_{d}}\left(\frac{\partial v}{\partial c_{d}}\right)^{\!\top}"
    r"+ h_{\mathrm{vel}}'(v)\,\frac{\partial^2 v}{\partial c_{d}^{2}}"
    r"\Bigr)\,\mathrm{d}t",
)
hess_cg_cd_vel = sp.Symbol(
    r"\int_0^T \Bigl("
    r"h_{\mathrm{vel}}''(v)\,"
    r"\frac{\partial v}{\partial c_{g}}\left(\frac{\partial v}{\partial c_{d}}\right)^{\!\top}"
    r"+ h_{\mathrm{vel}}'(v)\,\frac{\partial^2 v}{\partial c_{g}\partial c_{d}}"
    r"\Bigr)\,\mathrm{d}t",
)
hess_cd_cg_vel = sp.Symbol(
    r"\int_0^T \Bigl("
    r"h_{\mathrm{vel}}''(v)\,"
    r"\frac{\partial v}{\partial c_{d}}\left(\frac{\partial v}{\partial c_{g}}\right)^{\!\top}"
    r"+ h_{\mathrm{vel}}'(v)\,\frac{\partial^2 v}{\partial c_{d}\partial c_{g}}"
    r"\Bigr)\,\mathrm{d}t",
)

# --- c_d box (clog IPM barrier on (0,1)) + mono soft penalties ---
# Box: free c_d[j], j≥1; softplus soft box or clog IPM barrier (cd_box_mode; x0=cd_box_x0).
# Mono: softplus on adjacent CP differences (not a hard barrier).
lam_box, lam_mono = sp.symbols(r"\lambda_{\mathrm{box}} \lambda_{\mathrm{mono}}")
E_cd_box = sp.Symbol(
    r"E_{\mathrm{box}}=\lambda_{\mathrm{box}}"
    r"\sum_{j\ge 1}\Bigl("
    r"\begin{cases}"
    r"\mathrm{softplus}(-c)^{2}+\mathrm{softplus}(c-1)^{2} & \mathtt{softplus}\\"
    r"\mathrm{clog}(c,x_0)+\mathrm{clog}(1-c,x_0) & \mathtt{clog}"
    r"\end{cases}"
    r"\Bigr)",
)
E_cd_mono = sp.Symbol(
    r"E_{\mathrm{mono}}=\lambda_{\mathrm{mono}}"
    r"\sum_{j}\mathrm{softplus}\!\left(c_d^{(j)}-c_d^{(j+1)}\right)^{2}",
)
grad_cd_box = sp.Symbol(
    r"\frac{\partial E_{\mathrm{box}}}{\partial c_{d}}"
    r"\quad\text{(diag.; only free }j\ge 1\text{; chain through clog)}",
)
grad_cd_mono = sp.Symbol(
    r"\frac{\partial E_{\mathrm{mono}}}{\partial c_{d}}"
    r"\quad\text{(tridiag. from adjacent softplus}^{2}\text{ terms)}",
)
hess_cd_box = sp.Symbol(
    r"\frac{\partial^2 E_{\mathrm{box}}}{\partial c_{d}^{2}}"
    r"\quad\text{(diagonal on free indices)}",
)
hess_cd_mono = sp.Symbol(
    r"\frac{\partial^2 E_{\mathrm{mono}}}{\partial c_{d}^{2}}"
    r"\quad\text{(tridiagonal)}",
)

# --- length: ∫ ||γ_s(s)||² ds ---
N_len = sp.Function(r"\left\|\gamma_s^{c_g}\right\|^2")(s, cg)
integrand_len = N_len
E_len = sp.Integral(integrand_len, (s, 0, 1))

_dnorm_len = _dnorm_gamma_s
_d2norm_len = _d2norm_gamma_s

grad_cg_len = sp.Symbol(
    r"\int_0^1 " + _dnorm_len
    + r"\cdot" + _gscg
    + r"\,\mathrm{d}s",
)
grad_cd_len = sp.Integer(0)

# --- target: ||γ^{c_g}(1) − p^*||^2 ---
E_target = sp.Function(r"\left\|\gamma^{c_g}(1) - p^*\right\|^2")(cg)

_dnorm_tgt = (
    r"\frac{\partial \left\|" + _g + r"-p^*\right\|^2}{\partial " + _g + r"}"
    + _at_1
)
_d2norm_tgt = (
    r"\frac{\partial^2 \left\|" + _g + r"-p^*\right\|^2}{\partial " + _g + r"^2}"
    + _at_1
)
grad_cg_target = sp.Symbol(
    _dnorm_tgt + r"\cdot" + _gcg_at_1,
)
grad_cd_target = sp.Integer(0)

hess_cg_cg_target = sp.Symbol(
    _d2norm_tgt
    + r"\left(" + _gcg_at_1 + r"\right)^2"
    + r"+ " + _dnorm_tgt
    + r"\cdot" + _gcgcg_at_1,
)
hess_cd_cd_target = sp.Integer(0)
hess_cg_cd_target = sp.Integer(0)
hess_cd_cg_target = sp.Integer(0)

hess_cg_cg_len = sp.Symbol(
    r"\int_0^1 \left("
    + _d2norm_len
    + r"\left(" + _gscg + r"\right)^2"
    + r"+ " + _dnorm_len
    + r"\cdot" + _gscgcg
    + r"\right)\,\mathrm{d}s",
)
hess_cd_cd_len = sp.Integer(0)
hess_cg_cd_len = sp.Integer(0)
hess_cd_cg_len = sp.Integer(0)

# --- wall: ∫ clog(d(γ(s)) − d_0, x_0) ds ---
d_0 = sp.Symbol(r"d_{\mathrm{wall}}")
x_0 = sp.Symbol(r"x_0")

# SDF clearance margin at sample position γ^{c_g}(s); d(·) filled by sdf_interpolation_torch
d_sdf = sp.Function(r"d")(s, cg)
xi = d_sdf - d_0
clog_xi = sp.Function(r"\mathrm{clog}")(xi, x_0)

integrand_wall = clog_xi
E_wall = sp.Integral(integrand_wall, (s, 0, 1))

# clog bowl on (0, x_0]:  clog(x;x_0) = -(x-x_0)²/x · log(x/x_0);  0 for x > x_0
_xi_sym = sp.Symbol(r"x")
clog_bowl = -(_xi_sym - x_0) ** 2 / _xi_sym * sp.log(_xi_sym / x_0)
dclog_dxi = sp.diff(clog_bowl, _xi_sym)
d2clog_dxi2 = sp.diff(dclog_dxi, _xi_sym)

_gamma_at_s = _g
_dclog = r"\frac{\partial \mathrm{clog}(\xi,\,x_0)}{\partial \xi}"
_d2clog = r"\frac{\partial^2 \mathrm{clog}(\xi,\,x_0)}{\partial \xi^2}"
_dxi_dgamma = r"\frac{\partial d\!\left(" + _g + r"\right)}{\partial " + _g + r"}"
_d2d_dgamma2 = (
    r"\frac{\partial^2 d\!\left(" + _g + r"\right)}"
    r"{\partial " + _g + r"^2}"
)

grad_cg_wall = sp.Symbol(
    r"\int_0^1 "
    + _dclog
    + r"\cdot" + _dxi_dgamma
    + r"\cdot" + _gcg
    + r"\,\mathrm{d}s",
)
grad_cd_wall = sp.Integer(0)

hess_cg_cg_wall = sp.Symbol(
    r"\int_0^1 \Bigl("
    + _d2clog
    + r"\left(" + _dxi_dgamma
    + r"\cdot" + _gcg + r"\right)^2"
    + r"+ " + _dclog
    + r"\left(" + _d2d_dgamma2
    + r"\left(" + _gcg + r"\right)^2"
    + r"+ " + _dxi_dgamma
    + r"\cdot" + _gcgcg + r"\right)"
    + r"\Bigr)\,\mathrm{d}s",
)
hess_cd_cd_wall = sp.Integer(0)
hess_cg_cd_wall = sp.Integer(0)
hess_cd_cg_wall = sp.Integer(0)

# --- mutual collision ---
# official IPC barrier b(d−2τ, coll_x0) = -((d−2τ)/d̂ − 1)²·ln((d−2τ)/d̂): the collision barrier
# (contact at d=2τ, d̂=coll_x0). Replaced the old clog form: no softplus mode, no 1e9 cliff.
t_coll = t
beta_col = sp.Symbol(r"\beta")
r_a = sp.Symbol(r"r_a")
d_mut = sp.Symbol(r"d_{\mathrm{mutual}}")
tau = d_mut + 2 * r_a

d2_kl = sp.Function(r"d^2_{kl}")(t_coll)
_d2_var = sp.Symbol(r"d^2")
h_coll = sp.Symbol(
    r"h_{\mathrm{coll}}=\begin{cases}"
    r"\mathrm{softplus}(\beta(\tau^2-d^2))/\beta & \mathtt{softplus}\\"
    r"\mathrm{clog}(d^2,\tau^2) & \mathtt{clog}"
    r"\end{cases}"
)
dh_dd2 = sp.Symbol(r"\partial h_{\mathrm{coll}}/\partial d^2")
d2h_dd2 = sp.Symbol(r"\partial^2 h_{\mathrm{coll}}/\partial (d^2)^2")

integrand_coll = sp.Function(r"h_{\mathrm{coll}}")(d2_kl)
E_coll = sp.Symbol(
    r"\int_0^T \sum_{k<l} h_{\mathrm{coll}}\!\left(d^2_{kl}(t)\right)\,\mathrm{d}t",
)

# --- mutual collision / attraction (per-agent k + cross blocks) ---
# Per-agent integrand: p(t), x^{c_d}(t); index (k) on LHS; partner l in cross blocks.

_pl = r"p^{(l)}(t)"
_d2kl = r"d^2_{kl}(t)"
_d2kl_dp = r"\frac{\partial " + _d2kl + r"}{\partial " + _p + r"}"
_d2kl_dp2 = r"\frac{\partial^2 " + _d2kl + r"}{\partial " + _p + r"^2}"
_d2kl_dpl = r"\frac{\partial " + _d2kl + r"}{\partial " + _pl + r"}"
_d2kl_dp_dpl = (
    r"\frac{\partial^2 " + _d2kl
    + r"}{\partial " + _p + r"\,\partial " + _pl + r"}"
)
_dpl_dcg = r"\frac{\partial " + _pl + r"}{\partial c_{g}^{(l)}}"
_dpl_dcd = r"\frac{\partial " + _pl + r"}{\partial c_{d}^{(l)}}"


def mutual_hess_blocks(h_name: str, pair_sum: str, cross_note: str = ""):
    """Per-agent and cross-agent Hessian blocks for global optimization over all agents.

    pair_sum: LaTeX for the partner sum, e.g. ``\\sum_{l \\neq k}`` (collision)
    or ``\\sum_{l \\in \\mathcal{N}_{\\mathrm{attr}}(k)}`` (attraction).
    cross_note: appended in output — when the (k,l) cross block is nonzero.
    """
    hd = rf"\frac{{\partial {h_name}}}{{\partial d^2_{{kl}}}}"
    hdd = rf"\frac{{\partial^2 {h_name}}}{{\partial \left(d^2_{{kl}}\right)^2}}"
    _d2d2_dpk_dpl = _d2kl_dp_dpl
    _hd_cg = (
        r"\left(" + _d2kl_dp2
        + r"\left(" + _dp_dcg + r"\right)^2"
        + r"+ " + _d2kl_dp + r"\cdot" + _d2p_dcg2 + r"\right)"
    )
    _hd_cd = (
        r"\left(" + _d2kl_dp2
        + r"\left(" + _dp_dcd + r"\right)^2"
        + r"+ " + _d2kl_dp + r"\cdot" + _d2p_dcd2 + r"\right)"
    )
    _mix_cg_cd = (
        hdd
        + r"\left(" + _d2kl_dp + r"\cdot" + _dp_dcg + r"\right)"
        + r"\left(" + _d2kl_dp + r"\cdot" + _dp_dcd + r"\right)"
        + r"+ " + hd
        + r"\left(" + _d2kl_dp2
        + r"\left(" + _dp_dcg + r"\right)\left(" + _dp_dcd + r"\right)"
        + r"+ " + _d2kl_dp + r"\cdot" + _d2p_dcg_cd
        + r"+ 2\left(" + _dp_dcd + r"\right)\left(" + _dp_dcg + r"\right)\right)"
    )
    _mix_cd_cg = (
        hdd
        + r"\left(" + _d2kl_dp + r"\cdot" + _dp_dcd + r"\right)"
        + r"\left(" + _d2kl_dp + r"\cdot" + _dp_dcg + r"\right)"
        + r"+ " + hd
        + r"\left(" + _d2kl_dp2
        + r"\left(" + _dp_dcd + r"\right)\left(" + _dp_dcg + r"\right)"
        + r"+ " + _d2kl_dp + r"\cdot" + _d2p_dcg_cd
        + r"+ 2\left(" + _dp_dcg + r"\right)\left(" + _dp_dcd + r"\right)\right)"
    )
    return {
        "cg_cg": sp.Symbol(
            r"\int_0^T " + pair_sum + r" \Bigl("
            + hdd
            + r"\left(" + _d2kl_dp + r"\cdot" + _dp_dcg + r"\right)^2"
            + r"+ " + hd + _hd_cg
            + r"\Bigr)\,\mathrm{d}t",
        ),
        "cd_cd": sp.Symbol(
            r"\int_0^T " + pair_sum + r" \Bigl("
            + hdd
            + r"\left(" + _d2kl_dp + r"\cdot" + _dp_dcd + r"\right)^2"
            + r"+ " + hd + _hd_cd
            + r"\Bigr)\,\mathrm{d}t",
        ),
        "cg_cd": sp.Symbol(
            r"\int_0^T " + pair_sum + " " + _mix_cg_cd + r"\,\mathrm{d}t",
        ),
        "cd_cg": sp.Symbol(
            r"\int_0^T " + pair_sum + " " + _mix_cd_cg + r"\,\mathrm{d}t",
        ),
        "cg_cg_cross": sp.Symbol(
            r"\int_0^T \Bigl("
            + hdd
            + r"\left(" + _d2kl_dp + r"\cdot" + _dp_dcg + r"\right)"
            + r"\left(" + _d2kl_dpl + r"\cdot" + _dpl_dcg + r"\right)"
            + r"+ " + hd + _d2d2_dpk_dpl
            + r"\cdot\left(" + _dp_dcg + r"\right)\left(" + _dpl_dcg + r"\right)"
            + r"\Bigr)\,\mathrm{d}t",
        ),
        "cg_cd_cross": sp.Symbol(
            r"\int_0^T \Bigl("
            + hdd
            + r"\left(" + _d2kl_dp + r"\cdot" + _dp_dcg + r"\right)"
            + r"\left(" + _d2kl_dpl + r"\cdot" + _dpl_dcd + r"\right)"
            + r"+ " + hd + _d2d2_dpk_dpl
            + r"\cdot\left(" + _dp_dcg + r"\right)\left(" + _dpl_dcd + r"\right)"
            + r"\Bigr)\,\mathrm{d}t",
        ),
        "cd_cg_cross": sp.Symbol(
            r"\int_0^T \Bigl("
            + hdd
            + r"\left(" + _d2kl_dp + r"\cdot" + _dp_dcd + r"\right)"
            + r"\left(" + _d2kl_dpl + r"\cdot" + _dpl_dcg + r"\right)"
            + r"+ " + hd + _d2d2_dpk_dpl
            + r"\cdot\left(" + _dp_dcd + r"\right)\left(" + _dpl_dcg + r"\right)"
            + r"\Bigr)\,\mathrm{d}t",
        ),
        "cd_cd_cross": sp.Symbol(
            r"\int_0^T \Bigl("
            + hdd
            + r"\left(" + _d2kl_dp + r"\cdot" + _dp_dcd + r"\right)"
            + r"\left(" + _d2kl_dpl + r"\cdot" + _dpl_dcd + r"\right)"
            + r"+ " + hd + _d2d2_dpk_dpl
            + r"\cdot\left(" + _dp_dcd + r"\right)\left(" + _dpl_dcd + r"\right)"
            + r"\Bigr)\,\mathrm{d}t",
        ),
        "cross_note": cross_note,
    }


grad_cg_coll = sp.Symbol(
    r"\int_0^T \sum_{l \neq k}"
    r"\frac{\partial h_{\mathrm{coll}}}{\partial d^2_{kl}}"
    r"\cdot" + _d2kl_dp
    + r"\cdot" + _dp_dcg
    + r"\,\mathrm{d}t",
)
grad_cd_coll = sp.Symbol(
    r"\int_0^T \sum_{l \neq k}"
    r"\frac{\partial h_{\mathrm{coll}}}{\partial d^2_{kl}}"
    r"\cdot" + _d2kl_dp
    + r"\cdot" + _dp_dcd
    + r"\,\mathrm{d}t",
)

_coll_h = mutual_hess_blocks(r"h_{\mathrm{coll}}", r"\sum_{l \neq k}")
hess_cg_cg_coll = _coll_h["cg_cg"]
hess_cd_cd_coll = _coll_h["cd_cd"]
hess_cg_cd_coll = _coll_h["cg_cd"]
hess_cd_cg_coll = _coll_h["cd_cg"]
hess_cg_cg_coll_cross = _coll_h["cg_cg_cross"]
hess_cg_cd_coll_cross = _coll_h["cg_cd_cross"]
hess_cd_cg_coll_cross = _coll_h["cd_cg_cross"]
hess_cd_cd_coll_cross = _coll_h["cd_cd_cross"]

# --- attraction (test2: each attract entry = (alist, [t0,t1]); pairwise within alist) ---
# Global optimization: cross Hessian blocks between k,l are needed when k,l share an attract entry.
d_att = sp.Symbol(r"d_{\mathrm{attract}}")
sigma = d_att + 2 * r_a

h_att = sp.log(1 + sp.exp(beta_col * (_d2_var - sigma**2))) / beta_col
dh_att_dd2 = sp.diff(h_att, _d2_var)
d2h_att_dd2 = sp.diff(dh_att_dd2, _d2_var)

E_att = sp.Symbol(
    r"\sum_{(\mathcal{A},\, [t_0,t_1]) \in \mathrm{attract}}"
    r"\int_{t_0}^{t_1} \sum_{k<l \in \mathcal{A}}"
    r"h_{\mathrm{attr}}\!\left(d^2_{kl}(t)\right)\,\mathrm{d}t",
)

grad_cg_att = sp.Symbol(
    r"\sum_{(\mathcal{A},\, [t_0,t_1]) \in \mathrm{attract},\, k \in \mathcal{A}}"
    r"\int_{t_0}^{t_1} \sum_{l \in \mathcal{A},\, l \neq k}"
    r"\frac{\partial h_{\mathrm{attr}}}{\partial d^2_{kl}}"
    r"\cdot" + _d2kl_dp
    + r"\cdot" + _dp_dcg
    + r"\,\mathrm{d}t",
)
grad_cd_att = sp.Symbol(
    r"\sum_{(\mathcal{A},\, [t_0,t_1]) \in \mathrm{attract},\, k \in \mathcal{A}}"
    r"\int_{t_0}^{t_1} \sum_{l \in \mathcal{A},\, l \neq k}"
    r"\frac{\partial h_{\mathrm{attr}}}{\partial d^2_{kl}}"
    r"\cdot" + _d2kl_dp
    + r"\cdot" + _dp_dcd
    + r"\,\mathrm{d}t",
)

_att_pair_sum = r"\sum_{l \in \mathcal{N}_{\mathrm{attr}}(k)}"
_att_cross_note = (
    r"\mathcal{N}_{\mathrm{attr}}(k)=\{l: \exists(\mathcal{A},[t_0,t_1])\in\mathrm{attract}"
    r"\text{ with }k,l\in\mathcal{A}\}"
)
_att_h = mutual_hess_blocks(r"h_{\mathrm{attr}}", _att_pair_sum, _att_cross_note)
hess_cg_cg_att = _att_h["cg_cg"]
hess_cd_cd_att = _att_h["cd_cd"]
hess_cg_cd_att = _att_h["cg_cd"]
hess_cd_cg_att = _att_h["cd_cg"]
hess_cg_cg_att_cross = _att_h["cg_cg_cross"]
hess_cg_cd_att_cross = _att_h["cg_cd_cross"]
hess_cd_cg_att_cross = _att_h["cd_cg_cross"]
hess_cd_cd_att_cross = _att_h["cd_cd_cross"]

# --- LaTeX: compact (default) ---
section("Notation")
disp(r"p(t) = \gamma^{c_g}\!\left(" + _xcd + r"\right) \in \mathbb{R}^2")
disp(r"\dot{p}(t) = " + _gs_x + r"\," + _dot_xcd)
disp(_dp_dcg + r" = " + _gcg_x + r"\quad\text{(}\partial/\partial c_g\text{ at fixed }" + _xcd + r"\text{)}")
disp(_dp_dcd + r" = " + _gs_x + r"\cdot" + _dx_dcd)
disp(_gs + r" := \partial_s \gamma^{c_g}(s)")
disp(_gss + r" := \partial^2_s \gamma^{c_g}(s)")
disp(_gsss + r" := \partial^3_s \gamma^{c_g}(s)")
disp(_gcg + r" := \frac{\partial \gamma^{c_g}(s)}{\partial c_g}")
disp(_gcgcg + r" := \frac{\partial^2 \gamma^{c_g}(s)}{\partial c_g^2}")
disp(_gscg + r" := \partial_s \gamma_{c_g}^{c_g}(s)")
disp(
    r"\text{Spatial energies (length, wall) use }s\in[0,1]\text{; }"
    r"\text{temporal energies use }" + _xcd + r",\, p(t)\text{ above.}",
)
disp(
    r"\text{Mutual energy: per-agent blocks use }p,\," + _xcd + r",\,c_g,\,c_d"
    r"\;\text{(agent }k\text{ on LHS only); partner }l\text{ in }"
    r"\sum_{l\neq k},\,d^2_{kl},\,p^{(l)},\,x^{c_d^{(l)}}(t)\text{, cross Hessian.}",
)
disp(
    r"p^{(l)}(t) = \gamma^{c_g^{(l)}}\!\left(x^{c_d^{(l)}}(t)\right)",
)

section("Velocity energy (soft box on speed)")
disp(_v_def)
disp(_h_vel)
disp(E_v)
disp(
    r"\beta_{\mathrm{vel}}\text{ (config }\mathtt{vel\_beta}\text{):}"
    r"\ \text{softplus hinge sharpness; larger }\Rightarrow\text{ closer to hard }[v_{\mathrm{min}},v_{\mathrm{max}}]",
)
disp(r"\frac{\partial E_{\mathrm{vel}}}{\partial c_{g}} =", grad_cg_vel)
disp(r"\frac{\partial E_{\mathrm{vel}}}{\partial c_{d}} =", grad_cd_vel)

section("Velocity Hessian")
disp_hess(r"E_{\mathrm{vel}}", hess_cg_cg_vel, hess_cd_cd_vel, hess_cg_cd_vel, hess_cd_cg_vel)

section("Reparam c_d penalties (box + mono)")
disp(E_cd_box)
disp(E_cd_mono)
disp(
    r"\lambda_{\mathrm{box}}=\mathtt{weights}[6],\ "
    r"\lambda_{\mathrm{mono}}=\mathtt{weights}[7];\ "
    r"c_d^{(0)}\text{ pinned (excluded from box sum)};\ "
    r"\mathtt{cd\_box\_mode}\in\{\mathtt{softplus},\mathtt{clog}\},\ x_0=\mathtt{wall\_x0}",
)
disp(grad_cd_box)
disp(grad_cd_mono)
disp(hess_cd_box)
disp(hess_cd_mono)

section("Length energy")
disp(
    r"E_{\mathrm{len}}(c_g) = \int_0^1 \left\|" + _gs + r"\right\|^2 \mathrm{d}s",
)
disp(r"E_{\mathrm{len}}(c_g) =", E_len)
disp(r"\frac{\partial E_{\mathrm{len}}}{\partial c_{g}} =", grad_cg_len)
disp(r"\frac{\partial E_{\mathrm{len}}}{\partial c_{d}} =", grad_cd_len)
disp_hess(r"E_{\mathrm{len}}", hess_cg_cg_len, hess_cd_cd_len, hess_cg_cd_len, hess_cd_cg_len)

section("Target energy")
disp(r"E_{\mathrm{target}}(c_g) =", E_target)
disp(r"\frac{\partial E_{\mathrm{target}}}{\partial c_{g}} =", grad_cg_target)
disp(r"\frac{\partial E_{\mathrm{target}}}{\partial c_{d}} =", grad_cd_target)
disp_hess(
    r"E_{\mathrm{target}}",
    hess_cg_cg_target,
    hess_cd_cd_target,
    hess_cg_cd_target,
    hess_cd_cg_target,
)

section("Wall energy")
disp(
    r"\mathrm{clog}(x;\,x_0) ="
    r"\begin{cases}"
    r"-\dfrac{(x-x_0)^2}{x}\log\dfrac{x}{x_0}, & 0 < x \le x_0 \\"
    r"0, & x > x_0"
    r"\end{cases}",
)
disp(
    r"\xi(s) = d\!\left(" + _g + r"\right) - d_{\mathrm{wall}}"
    r"\quad\text{(SDF distance at curve sample)}",
)
disp(
    r"E_{\mathrm{wall}}(c_g) = \int_0^1 "
    r"\mathrm{clog}\!\left(\xi(s),\,x_0\right)\,\mathrm{d}s",
)
disp(r"E_{\mathrm{wall}}(c_g) =", E_wall)
disp(
    r"\frac{\partial \mathrm{clog}(x;\,x_0)}{\partial x} =",
    dclog_dxi,
)
disp(
    r"\frac{\partial^2 \mathrm{clog}(x;\,x_0)}{\partial x^2} =",
    d2clog_dxi2,
)
disp(r"\frac{\partial E_{\mathrm{wall}}}{\partial c_{g}} =", grad_cg_wall)
disp(r"\frac{\partial E_{\mathrm{wall}}}{\partial c_{d}} =", grad_cd_wall)
disp_hess(
    r"E_{\mathrm{wall}}",
    hess_cg_cg_wall,
    hess_cd_cd_wall,
    hess_cg_cd_wall,
    hess_cd_cg_wall,
)

section("Collision energy")
disp(
    r"d^2_{kl}(t) = \left\|" + _p + r" - " + _pl + r"\right\|^2"
    r"\quad l \neq k",
)
disp(
    r"\frac{\partial d^2_{kl}}{\partial " + _p + r"},\;"
    r"\frac{\partial d^2_{kl}}{\partial " + _pl + r"},\;"
    r"\frac{\partial^2 d^2_{kl}}{\partial " + _p + r"\,\partial " + _pl + r"}"
    r"\;\text{(norm Jacobians; filled in code)}",
)
disp(
    r"\tau = d_{\mathrm{mutual}} + 2 r_a"
    r"\quad\text{(minimum center separation)}",
)
disp(
    r"h_{\mathrm{coll}}(d^2) = \frac{1}{\beta}\,"
    r"\mathrm{softplus}\!\left(\beta\left(\tau^2 - d^2\right)\right)",
)
disp(
    r"E_{\mathrm{coll}} = \int_0^T \sum_{k<l} h_{\mathrm{coll}}\!\left(d^2_{kl}(t)\right)\,\mathrm{d}t",
)
disp(
    r"\frac{\partial h_{\mathrm{coll}}}{\partial d^2} =",
    dh_dd2,
)
disp(
    r"\frac{\partial^2 h_{\mathrm{coll}}}{\partial \left(d^2\right)^2} =",
    d2h_dd2,
)
disp(
    r"\frac{\partial E_{\mathrm{coll}}}{\partial c_{g}^{(k)}} =",
    grad_cg_coll,
)
disp(
    r"\frac{\partial E_{\mathrm{coll}}}{\partial c_{d}^{(k)}} =",
    grad_cd_coll,
)
disp_hess(
    r"E_{\mathrm{coll}}^{(k)}",
    hess_cg_cg_coll,
    hess_cd_cd_coll,
    hess_cg_cd_coll,
    hess_cd_cg_coll,
)
section("Collision energy cross-agent Hessian")
disp(
    r"\text{Full Hessian index }(c_g^{(1)}, c_d^{(1)}, \ldots, c_g^{(N)}, c_d^{(N)})."
    r"\;\text{Off-diagonal blocks below: }k \neq l.",
)
disp(
    r"\frac{\partial^2 E_{\mathrm{coll}}}{\partial c_{g}^{(l)} \partial c_{g}^{(k)}}"
    r"=\frac{\partial}{\partial c_{g}^{(l)}}\!\left("
    r"\frac{\partial E_{\mathrm{coll}}}{\partial c_{g}^{(k)}}\right) =",
    hess_cg_cg_coll_cross,
)
disp(
    r"\frac{\partial^2 E_{\mathrm{coll}}}{\partial c_{d}^{(l)} \partial c_{g}^{(k)}}"
    r"=\frac{\partial}{\partial c_{d}^{(l)}}\!\left("
    r"\frac{\partial E_{\mathrm{coll}}}{\partial c_{g}^{(k)}}\right) =",
    hess_cg_cd_coll_cross,
)
disp(
    r"\frac{\partial^2 E_{\mathrm{coll}}}{\partial c_{g}^{(l)} \partial c_{d}^{(k)}}"
    r"=\frac{\partial}{\partial c_{g}^{(l)}}\!\left("
    r"\frac{\partial E_{\mathrm{coll}}}{\partial c_{d}^{(k)}}\right) =",
    hess_cd_cg_coll_cross,
)
disp(
    r"\frac{\partial^2 E_{\mathrm{coll}}}{\partial c_{d}^{(l)} \partial c_{d}^{(k)}} =",
    hess_cd_cd_coll_cross,
)

section("Attraction energy")
disp(
    r"\sigma = d_{\mathrm{attract}} + 2 r_a"
    r"\quad\text{(target center separation)}",
)
disp(
    r"h_{\mathrm{attr}}(d^2) = \frac{1}{\beta}\,"
    r"\mathrm{softplus}\!\left(\beta\left(d^2 - \sigma^2\right)\right)",
)
disp(
    r"E_{\mathrm{attr}} = \sum_{(\mathcal{A},\, [t_0,t_1]) \in \mathrm{attract}}"
    r"\int_{t_0}^{t_1} \sum_{k<l \in \mathcal{A}}"
    r"h_{\mathrm{attr}}\!\left(d^2_{kl}(t)\right)\,\mathrm{d}t",
)
disp(
    r"\mathcal{N}_{\mathrm{attr}}(k) ="
    r"\{l : \exists(\mathcal{A}, [t_0,t_1]) \in \mathrm{attract}\text{ with } k,l \in \mathcal{A}\}",
)
disp(
    r"\text{(same }" + _p + r",\, " + _xcd + r",\, d^2_{kl}\text{ as collision;"
    r" only listed agent groups / time windows)}",
)
disp(
    r"\frac{\partial h_{\mathrm{attr}}}{\partial d^2} =",
    dh_att_dd2,
)
disp(
    r"\frac{\partial^2 h_{\mathrm{attr}}}{\partial \left(d^2\right)^2} =",
    d2h_att_dd2,
)
disp(
    r"\frac{\partial E_{\mathrm{attr}}}{\partial c_{g}^{(k)}} =",
    grad_cg_att,
)
disp(
    r"\frac{\partial E_{\mathrm{attr}}}{\partial c_{d}^{(k)}} =",
    grad_cd_att,
)
disp_hess(
    r"E_{\mathrm{attr}}^{(k)}",
    hess_cg_cg_att,
    hess_cd_cd_att,
    hess_cg_cd_att,
    hess_cd_cg_att,
)
section("Attraction energy cross-agent Hessian")
disp(
    r"\text{Cross blocks same form as collision; nonzero only if }l \in \mathcal{N}_{\mathrm{attr}}(k)",
)
disp(
    r"\frac{\partial^2 E_{\mathrm{attr}}}{\partial c_{g}^{(l)} \partial c_{g}^{(k)}}"
    r"=\frac{\partial}{\partial c_{g}^{(l)}}\!\left("
    r"\frac{\partial E_{\mathrm{attr}}}{\partial c_{g}^{(k)}}\right) =",
    hess_cg_cg_att_cross,
)
disp(
    r"\frac{\partial^2 E_{\mathrm{attr}}}{\partial c_{d}^{(l)} \partial c_{g}^{(k)}}"
    r"=\frac{\partial}{\partial c_{d}^{(l)}}\!\left("
    r"\frac{\partial E_{\mathrm{attr}}}{\partial c_{g}^{(k)}}\right) =",
    hess_cg_cd_att_cross,
)
disp(
    r"\frac{\partial^2 E_{\mathrm{attr}}}{\partial c_{g}^{(l)} \partial c_{d}^{(k)}}"
    r"=\frac{\partial}{\partial c_{g}^{(l)}}\!\left("
    r"\frac{\partial E_{\mathrm{attr}}}{\partial c_{d}^{(k)}}\right) =",
    hess_cd_cg_att_cross,
)
disp(
    r"\frac{\partial^2 E_{\mathrm{attr}}}{\partial c_{d}^{(l)} \partial c_{d}^{(k)}} =",
    hess_cd_cd_att_cross,
)

# --- optional: component expansion (γ_x, γ_y) ---
if EXPAND_COMPONENTS:
    section("Expanded γ components")
    gamma_x = sp.Function(r"\gamma^{c_g}_x")(s, cg)
    gamma_y = sp.Function(r"\gamma^{c_g}_y")(s, cg)
    gamma_s_at_x = sp.Matrix(
        [
            sp.Subs(sp.diff(gamma_x, s), s, x),
            sp.Subs(sp.diff(gamma_y, s), s, x),
        ]
    )
    gamma_s_vec = sp.Matrix([sp.diff(gamma_x, s), sp.diff(gamma_y, s)])
    p_dot = x_dot * gamma_s_at_x
    integrand_exp = sqnorm(gamma_s_at_x) * x_dot**2
    integrand_len_exp = sqnorm(gamma_s_vec)
    p_x, p_y = sp.Symbol(r"p^*_x"), sp.Symbol(r"p^*_y")
    gamma_end = sp.Matrix([gamma_x.subs(s, 1), gamma_y.subs(s, 1)])
    E_tgt_exp = sqnorm(gamma_end - sp.Matrix([p_x, p_y]))

    disp(r"\dot{p}(t) =", p_dot)
    disp(r"\text{integrand} =", integrand_exp)
    disp(r"\frac{\partial}{\partial c_{d}}\text{(integrand)} =", sp.diff(integrand_exp, cd))
    disp(r"\frac{\partial}{\partial c_{g}}\text{(integrand)} =", sp.diff(integrand_exp, cg))
    disp(r"E_{\mathrm{len}}\;\text{integrand} =", integrand_len_exp)
    disp(
        r"\frac{\partial E_{\mathrm{len}}}{\partial c_{g}}\;\text{(integrand)} =",
        sp.diff(integrand_len_exp, cg),
    )
    disp(r"E_{\mathrm{target}} =", E_tgt_exp)
    disp(r"\frac{\partial E_{\mathrm{target}}}{\partial c_{g}} =", sp.diff(E_tgt_exp, cg))
