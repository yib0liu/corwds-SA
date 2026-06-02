"""Symbolic energies — Option 1 (spline reparameterization).

Gradients and Hessians use two-factor chain rule through intermediate
quantities (γ, ∂_s γ, x^{c_d}); inner Jacobians/Hessians filled in code.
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

# --- shared γ(s) shorthand (definitions printed in LaTeX Notation section) ---
_g = r"\gamma^{c_g}(s)"
_gs = r"\gamma_s^{c_g}(s)"
_gss = r"\gamma_{ss}^{c_g}(s)"
_gcg = r"\gamma_{c_g}^{c_g}(s)"
_gcgcg = r"\gamma_{c_gc_g}^{c_g}(s)"
_gscg = r"\gamma_{sc_g}^{c_g}(s)"
_gscgcg = r"\partial_s\!\left(" + _gcgcg + r"\right)"
_x_at_t = r"x^{c_d}(t)"
_at_x = r"\bigg|_{s=" + _x_at_t + r"}"
_at_1 = r"\bigg|_{s=1}"
_gs_at_x = _gs + _at_x
_gss_at_x = _gss + _at_x
_gcg_at_x = _gcg + _at_x
_gcgcg_at_x = _gcgcg + _at_x
_gscg_at_x = _gscg + _at_x
_gscgcg_at_x = _gscgcg + _at_x
_gcg_at_1 = _gcg + _at_1
_gcgcg_at_1 = _gcgcg + _at_1
_gamma_s_norm2_at_x = r"\left\|" + _gs + r"\right\|^2" + _at_x
_dnorm_gamma_s = (
    r"\frac{\partial \left\|" + _gs + r"\right\|^2}{\partial " + _gs + r"}"
)
_d2norm_gamma_s = (
    r"\frac{\partial^2 \left\|" + _gs + r"\right\|^2}{\partial " + _gs + r"^2}"
)
_dnorm_gamma_s_at_x = _dnorm_gamma_s + _at_x
_d2norm_gamma_s_at_x = _d2norm_gamma_s + _at_x

# --- velocity: f = ||γ_s(x^{c_d})||² ẋ² ---
N_s = sp.Function(r"\left\|\gamma_s^{c_g}\right\|^2")(t, cd, cg)
integrand_vel = N_s * x_dot**2
E_v = sp.Integral(integrand_vel, (t, 0, T))

grad_cg_vel = sp.Symbol(
    r"\int_0^T \left(\dot{x}^{c_d}(t)\right)^2 "
    + _dnorm_gamma_s_at_x
    + r"\cdot" + _gscg_at_x
    + r"\,\mathrm{d}t",
)
grad_cd_vel = sp.Symbol(
    r"\int_0^T \Bigl("
    + _gamma_s_norm2_at_x
    + r"\frac{\partial\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_{d}}"
    + r"+ \left(\dot{x}^{c_d}(t)\right)^2 " + _dnorm_gamma_s_at_x
    + r"\cdot" + _gss_at_x
    + r"\cdot\frac{\partial x^{c_d}(t)}{\partial c_{d}}"
    r"\Bigr)\,\mathrm{d}t",
)
# SymPy can expand the x^{c_d} factor (γ stays encapsulated):
grad_cd_vel_xpart = sp.diff(x_dot**2, cd)
hess_cd_cd_vel_xpart = sp.diff(x_dot**2, cd, cd)

_dx_dcd = r"\frac{\partial x^{c_d}(t)}{\partial c_{d}}"
_d2x_dcd2 = r"\frac{\partial^2 x^{c_d}(t)}{\partial c_{d}^{2}}"

hess_cg_cg_vel = sp.Symbol(
    r"\int_0^T \left(\dot{x}^{c_d}(t)\right)^2 \left("
    + _d2norm_gamma_s_at_x
    + r"\left(" + _gscg_at_x + r"\right)^2"
    + r"+ " + _dnorm_gamma_s_at_x
    + r"\cdot" + _gscgcg_at_x
    + r"\right)\,\mathrm{d}t",
)
hess_cd_cd_vel = sp.Symbol(
    r"\int_0^T \Bigl("
    + _gamma_s_norm2_at_x
    + r"\frac{\partial^2\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_{d}^{2}}"
    + r"+ 2\left(\dot{x}^{c_d}(t)\right)^2 " + _dnorm_gamma_s_at_x
    + r"\cdot" + _gss_at_x
    + r"\cdot\left(" + _dx_dcd + r"\right)^2"
    + r"+ 2" + _gamma_s_norm2_at_x + " " + _dnorm_gamma_s_at_x
    + r"\cdot" + _gss_at_x
    + r"\cdot" + _dx_dcd
    + r"\cdot\frac{\partial\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_{d}}"
    + r"+ \left(\dot{x}^{c_d}(t)\right)^2 " + _dnorm_gamma_s_at_x
    + r"\cdot" + _gss_at_x
    + r"\cdot" + _d2x_dcd2
    + r"\Bigr)\,\mathrm{d}t",
)
hess_cg_cd_vel = sp.Symbol(
    r"\int_0^T \Bigl("
    r"\frac{\partial\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_{d}}\,"
    + _dnorm_gamma_s_at_x
    + r"\cdot" + _gscg_at_x
    + r"+ \left(\dot{x}^{c_d}(t)\right)^2 "
    + r"\frac{\partial}{\partial c_{d}}\!\left("
    + _dnorm_gamma_s_at_x
    + r"\cdot" + _gscg_at_x
    + r"\right)"
    + r"\Bigr)\,\mathrm{d}t",
)
# ∂/∂c_g(∂E/∂c_d): from grad_cd
hess_cd_cg_vel = sp.Symbol(
    r"\int_0^T \Bigl("
    + _dnorm_gamma_s_at_x
    + r"\cdot" + _gscg_at_x
    + r"\frac{\partial\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_{d}}"
    + r"+ \left(\dot{x}^{c_d}(t)\right)^2 "
    + r"\frac{\partial}{\partial c_{g}}\!\left("
    + _dnorm_gamma_s_at_x
    + r"\cdot" + _gss_at_x
    + r"\cdot" + _dx_dcd
    + r"\right)"
    + r"\Bigr)\,\mathrm{d}t",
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

# --- mutual collision: Σ_{k<l} softplus(β(τ² − d²_{kl}))/β  at p^{(k)}(t)=γ^{c_g_k}(x^{c_d_k}(t)) ---
# test2:  thres = d_mutual + 2*agent_r;  softplus(β*(thres² − d²))/β;  d² = ||p_i − p_j||²
t_coll = t
beta_col = sp.Symbol(r"\beta")
r_a = sp.Symbol(r"r_a")
d_mut = sp.Symbol(r"d_{\mathrm{mutual}}")
tau = d_mut + 2 * r_a

d2_kl = sp.Function(r"d^2_{kl}")(t_coll)
# h(d²) = softplus(β(τ² − d²))/β
_d2_var = sp.Symbol(r"d^2")
h_coll = sp.log(1 + sp.exp(beta_col * (tau**2 - _d2_var))) / beta_col
dh_dd2 = sp.diff(h_coll, _d2_var)
d2h_dd2 = sp.diff(dh_dd2, _d2_var)

integrand_coll = sp.Function(r"h_{\mathrm{coll}}")(d2_kl)
E_coll = sp.Symbol(
    r"\int_0^T \sum_{k<l} h_{\mathrm{coll}}\!\left(d^2_{kl}(t)\right)\,\mathrm{d}t",
)

_x_k = r"x^{c_d^{(k)}}(t)"
_x_l = r"x^{c_d^{(l)}}(t)"
_dx_dcd_k = r"\frac{\partial " + _x_k + r"}{\partial c_{d}^{(k)}}"
_d2x_dcd2_k = r"\frac{\partial^2 " + _x_k + r"}{\partial \left(c_d^{(k)}\right)^2}"
_gs_k = r"\gamma_s^{c_g^{(k)}}(s)"
_gss_k = r"\gamma_{ss}^{c_g^{(k)}}(s)"
_gcg_k = r"\gamma_{c_g}^{c_g^{(k)}}(s)"
_gcgcg_k = r"\gamma_{c_gc_g}^{c_g^{(k)}}(s)"
_gscg_k = r"\gamma_{sc_g}^{c_g^{(k)}}(s)"
_at_k = r"\bigg|_{s=" + _x_k + r"}"
_dpk_dcg = _gcg_k + _at_k
_dgamma_ds_k = _gs_k + _at_k
_dpk_dcd = _dgamma_ds_k + r"\cdot" + _dx_dcd_k
_d2pk_dcg2 = _gcgcg_k + _at_k
_d2pk_dcd2 = (
    _gss_k + _at_k
    + r"\left(" + _dx_dcd_k + r"\right)^2"
    + r"+ " + _dgamma_ds_k + r"\cdot" + _d2x_dcd2_k
)
_d2pk_dcg_cd = _gscg_k + _at_k + r"\cdot" + _dx_dcd_k
_d2kl = r"d^2_{kl}(t)"
_d2kl_dpk = r"\frac{\partial " + _d2kl + r"}{\partial p^{(k)}(t)}"
_d2kl_dpk2 = r"\frac{\partial^2 " + _d2kl + r"}{\partial \left(p^{(k)}(t)\right)^2}"
_d2kl_dpl = r"\frac{\partial " + _d2kl + r"}{\partial p^{(l)}(t)}"
_d2kl_dpk_dpl = (
    r"\frac{\partial^2 " + _d2kl
    + r"}{\partial p^{(k)}(t)\,\partial p^{(l)}(t)}"
)


def mutual_hess_blocks(h_name: str, pair_sum: str, cross_note: str = ""):
    """Per-agent and cross-agent Hessian blocks for global optimization over all agents.

    pair_sum: LaTeX for the partner sum, e.g. ``\\sum_{l \\neq k}`` (collision)
    or ``\\sum_{l \\in \\mathcal{N}_{\\mathrm{attr}}(k)}`` (attraction).
    cross_note: appended in output — when the (k,l) cross block is nonzero.
    """
    hd = rf"\frac{{\partial {h_name}}}{{\partial d^2_{{kl}}}}"
    hdd = rf"\frac{{\partial^2 {h_name}}}{{\partial \left(d^2_{{kl}}\right)^2}}"
    _d2d2_dpk_dpl = _d2kl_dpk_dpl
    _gs_l = r"\gamma_s^{c_g^{(l)}}(s)"
    _gcg_l = r"\gamma_{c_g}^{c_g^{(l)}}(s)"
    _at_l = r"\bigg|_{s=" + _x_l + r"}"
    _dpl_dcg = _gcg_l + _at_l
    _dgamma_ds_l = _gs_l + _at_l
    _dpl_dcd = _dgamma_ds_l + r"\cdot\frac{\partial " + _x_l + r"}{\partial c_{d}^{(l)}}"
    _hd_cg = (
        r"\left(" + _d2kl_dpk2
        + r"\left(" + _dpk_dcg + r"\right)^2"
        + r"+ " + _d2kl_dpk + r"\cdot" + _d2pk_dcg2 + r"\right)"
    )
    _hd_cd = (
        r"\left(" + _d2kl_dpk2
        + r"\left(" + _dpk_dcd + r"\right)^2"
        + r"+ " + _d2kl_dpk + r"\cdot" + _d2pk_dcd2 + r"\right)"
    )
    # ∂/∂c_d^(k)(∂E/∂c_g^(k))
    _mix_cg_cd = (
        hdd
        + r"\left(" + _d2kl_dpk + r"\cdot" + _dpk_dcg + r"\right)"
        + r"\left(" + _d2kl_dpk + r"\cdot" + _dpk_dcd + r"\right)"
        + r"+ " + hd
        + r"\left(" + _d2kl_dpk2
        + r"\left(" + _dpk_dcg + r"\right)\left(" + _dpk_dcd + r"\right)"
        + r"+ " + _d2kl_dpk + r"\cdot" + _d2pk_dcg_cd
        + r"+ 2\left(" + _dpk_dcd + r"\right)\left(" + _dpk_dcg + r"\right)\right)"
    )
    # ∂/∂c_g^(k)(∂E/∂c_d^(k))
    _mix_cd_cg = (
        hdd
        + r"\left(" + _d2kl_dpk + r"\cdot" + _dpk_dcd + r"\right)"
        + r"\left(" + _d2kl_dpk + r"\cdot" + _dpk_dcg + r"\right)"
        + r"+ " + hd
        + r"\left(" + _d2kl_dpk2
        + r"\left(" + _dpk_dcd + r"\right)\left(" + _dpk_dcg + r"\right)"
        + r"+ " + _d2kl_dpk + r"\cdot" + _d2pk_dcg_cd
        + r"+ 2\left(" + _dpk_dcg + r"\right)\left(" + _dpk_dcd + r"\right)\right)"
    )
    return {
        "cg_cg": sp.Symbol(
            r"\int_0^T " + pair_sum + r" \Bigl("
            + hdd
            + r"\left(" + _d2kl_dpk + r"\cdot" + _dpk_dcg + r"\right)^2"
            + r"+ " + hd + _hd_cg
            + r"\Bigr)\,\mathrm{d}t",
        ),
        "cd_cd": sp.Symbol(
            r"\int_0^T " + pair_sum + r" \Bigl("
            + hdd
            + r"\left(" + _d2kl_dpk + r"\cdot" + _dpk_dcd + r"\right)^2"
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
            + r"\left(" + _d2kl_dpk + r"\cdot" + _dpk_dcg + r"\right)"
            + r"\left(" + _d2kl_dpl + r"\cdot" + _dpl_dcg + r"\right)"
            + r"+ " + hd + _d2d2_dpk_dpl
            + r"\cdot\left(" + _dpk_dcg + r"\right)\left(" + _dpl_dcg + r"\right)"
            + r"\Bigr)\,\mathrm{d}t",
        ),
        "cg_cd_cross": sp.Symbol(
            r"\int_0^T \Bigl("
            + hdd
            + r"\left(" + _d2kl_dpk + r"\cdot" + _dpk_dcg + r"\right)"
            + r"\left(" + _d2kl_dpl + r"\cdot" + _dpl_dcd + r"\right)"
            + r"+ " + hd + _d2d2_dpk_dpl
            + r"\cdot\left(" + _dpk_dcg + r"\right)\left(" + _dpl_dcd + r"\right)"
            + r"\Bigr)\,\mathrm{d}t",
        ),
        "cd_cg_cross": sp.Symbol(
            r"\int_0^T \Bigl("
            + hdd
            + r"\left(" + _d2kl_dpk + r"\cdot" + _dpk_dcd + r"\right)"
            + r"\left(" + _d2kl_dpl + r"\cdot" + _dpl_dcg + r"\right)"
            + r"+ " + hd + _d2d2_dpk_dpl
            + r"\cdot\left(" + _dpk_dcd + r"\right)\left(" + _dpl_dcg + r"\right)"
            + r"\Bigr)\,\mathrm{d}t",
        ),
        "cd_cd_cross": sp.Integer(0),
        "cross_note": cross_note,
    }


grad_cg_coll = sp.Symbol(
    r"\int_0^T \sum_{l \neq k}"
    r"\frac{\partial h_{\mathrm{coll}}}{\partial d^2_{kl}}"
    r"\cdot" + _d2kl_dpk
    + r"\cdot" + _dpk_dcg
    + r"\,\mathrm{d}t",
)
grad_cd_coll = sp.Symbol(
    r"\int_0^T \sum_{l \neq k}"
    r"\frac{\partial h_{\mathrm{coll}}}{\partial d^2_{kl}}"
    r"\cdot" + _d2kl_dpk
    + r"\cdot" + _dpk_dcd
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
    r"\cdot" + _d2kl_dpk
    + r"\cdot" + _dpk_dcg
    + r"\,\mathrm{d}t",
)
grad_cd_att = sp.Symbol(
    r"\sum_{(\mathcal{A},\, [t_0,t_1]) \in \mathrm{attract},\, k \in \mathcal{A}}"
    r"\int_{t_0}^{t_1} \sum_{l \in \mathcal{A},\, l \neq k}"
    r"\frac{\partial h_{\mathrm{attr}}}{\partial d^2_{kl}}"
    r"\cdot" + _d2kl_dpk
    + r"\cdot" + _dpk_dcd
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
disp(_gs + r" := \partial_s \gamma^{c_g}(s)")
disp(_gss + r" := \partial^2_s \gamma^{c_g}(s)")
disp(_gcg + r" := \frac{\partial \gamma^{c_g}(s)}{\partial c_g}")
disp(_gcgcg + r" := \frac{\partial^2 \gamma^{c_g}(s)}{\partial c_g^2}")
disp(_gscg + r" := \partial_s \gamma_{c_g}^{c_g}(s)")
disp(
    r"\text{Agent }k\text{: replace }c_g\text{ by }c_g^{(k)}"
    r"\;\text{(e.g. }\gamma_s^{c_g^{(k)}}(s)\text{).}",
)

section("Velocity energy")
disp(r"p(t) = \gamma^{c_g}\!\left(x^{c_d}(t)\right) \in \mathbb{R}^2")
disp(r"\dot{p}(t) = " + _gs_at_x + r"\,\dot{x}^{c_d}(t)")
disp(
    r"E_v(c_g,c_d) = \int_0^T \|\dot{p}(t)\|^2\,\mathrm{d}t"
    r"= \int_0^T " + _gamma_s_norm2_at_x + r"\left(\dot{x}^{c_d}(t)\right)^2 \mathrm{d}t",
)
disp(r"\frac{\partial E_v}{\partial c_{d}} =", grad_cd_vel)
disp(
    r"\frac{\partial\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_{d}} =",
    grad_cd_vel_xpart,
)
disp(r"\frac{\partial E_v}{\partial c_{g}} =", grad_cg_vel)

section("Velocity Hessian")
disp(
    r"\frac{\partial^2\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_{d}^{2}} =",
    hess_cd_cd_vel_xpart,
)
disp_hess(r"E_v", hess_cg_cg_vel, hess_cd_cd_vel, hess_cg_cd_vel, hess_cd_cg_vel)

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
    r"p^{(k)}(t) = \gamma^{c_g^{(k)}}\!\left(x^{c_d^{(k)}}(t)\right)"
    r"\quad\text{(agent }k\text{ at physical time }t)",
)
disp(
    r"d^2_{kl}(t) = \left\|p^{(k)}(t) - p^{(l)}(t)\right\|^2"
    r"\quad k < l",
)
disp(
    r"\frac{\partial d^2_{kl}}{\partial p^{(k)}},\;"
    r"\frac{\partial d^2_{kl}}{\partial p^{(l)}},\;"
    r"\frac{\partial^2 d^2_{kl}}{\partial p^{(k)}\partial p^{(l)}}"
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
    r"\text{(same }p^{(k)},\, d^2_{kl}\text{ as collision; only listed agent groups / time windows)}",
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
