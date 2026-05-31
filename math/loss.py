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


def disp(*parts):
    chunks = [p if isinstance(p, str) else tex(p) for p in parts]
    print(r"\[")
    print(" ".join(chunks))
    print(r"\]")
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

# --- velocity: f = ||∂_s γ(x^{c_d})||² ẋ² ---
N_s = sp.Function(r"\left\|\partial_s\gamma^{c_g}\right\|^2")(t, cd, cg)
integrand_vel = N_s * x_dot**2
E_v = sp.Integral(integrand_vel, (t, 0, T))

_gamma_s = r"\partial_s\gamma^{c_g}\!\left(x^{c_d}(t)\right)"
_dnorm = (
    r"\frac{\partial \left\|" + _gamma_s + r"\right\|^2}"
    r"{\partial\left(" + _gamma_s + r"\right)}"
)
_d2norm = (
    r"\frac{\partial^2 \left\|" + _gamma_s + r"\right\|^2}"
    r"{\partial\left(" + _gamma_s + r"\right)^2}"
)
_gamma_s_norm2 = r"\left\|" + _gamma_s + r"\right\|^2"

# ∂(∂_s γ)/∂c_g = ∂_s(∂γ/∂c_g)  (chain rule on γ^{c_g}(s))
_dgamma_dcg = r"\frac{\partial \gamma^{c_g}(s)}{\partial c_{g}}"
_dgamma_dcg_at_x = r"\frac{\partial \gamma^{c_g}(s)}{\partial c_{g}}\bigg|_{s=x^{c_d}(t)}"

grad_cg_vel = sp.Symbol(
    r"\int_0^T \left(\dot{x}^{c_d}(t)\right)^2 "
    + _dnorm
    + r"\cdot\partial_s\!\left(" + _dgamma_dcg_at_x + r"\right)"
    + r"\,\mathrm{d}t",
)
grad_cd_vel = sp.Symbol(
    r"\int_0^T \Bigl("
    + _gamma_s_norm2
    + r"\frac{\partial\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_{d}}"
    + r"+ \left(\dot{x}^{c_d}(t)\right)^2 " + _dnorm
    + r"\cdot\frac{\partial^2 \gamma^{c_g}(s)}{\partial s^2}\bigg|_{s=x^{c_d}(t)}"
    r"\cdot\frac{\partial x^{c_d}(t)}{\partial c_{d}}"
    r"\Bigr)\,\mathrm{d}t",
)
# SymPy can expand the x^{c_d} factor (γ stays encapsulated):
grad_cd_vel_xpart = sp.diff(x_dot**2, cd)
hess_cd_cd_vel_xpart = sp.diff(x_dot**2, cd, cd)

_d2gamma_dcg2_at_x = (
    r"\frac{\partial^2 \gamma^{c_g}(s)}{\partial c_{g}^{2}}\bigg|_{s=x^{c_d}(t)}"
)
_gamma_ss_at_x = (
    r"\frac{\partial^2 \gamma^{c_g}(s)}{\partial s^2}\bigg|_{s=x^{c_d}(t)}"
)
_dx_dcd = r"\frac{\partial x^{c_d}(t)}{\partial c_{d}}"
_d2x_dcd2 = r"\frac{\partial^2 x^{c_d}(t)}{\partial c_{d}^{2}}"

hess_cg_cg_vel = sp.Symbol(
    r"\int_0^T \left(\dot{x}^{c_d}(t)\right)^2 \left("
    + _d2norm
    + r"\left(\partial_s\!\left(" + _dgamma_dcg_at_x + r"\right)\right)^2"
    + r"+ " + _dnorm
    + r"\cdot\partial_s\!\left(" + _d2gamma_dcg2_at_x + r"\right)"
    + r"\right)\,\mathrm{d}t",
)
hess_cd_cd_vel = sp.Symbol(
    r"\int_0^T \Bigl("
    + _gamma_s_norm2
    + r"\frac{\partial^2\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_{d}^{2}}"
    + r"+ 2\left(\dot{x}^{c_d}(t)\right)^2 " + _dnorm
    + r"\cdot" + _gamma_ss_at_x
    + r"\cdot\left(" + _dx_dcd + r"\right)^2"
    + r"+ 2\left\|" + _gamma_s + r"\right\|^2 " + _dnorm
    + r"\cdot" + _gamma_ss_at_x
    + r"\cdot" + _dx_dcd
    + r"\cdot\frac{\partial\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_{d}}"
    + r"+ \left(\dot{x}^{c_d}(t)\right)^2 " + _dnorm
    + r"\cdot" + _gamma_ss_at_x
    + r"\cdot" + _d2x_dcd2
    + r"\Bigr)\,\mathrm{d}t",
)
hess_cg_cd_vel = sp.Symbol(
    r"\int_0^T \Bigl("
    r"\frac{\partial\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_{d}}\,"
    + _dnorm
    + r"\cdot\partial_s\!\left(" + _dgamma_dcg_at_x + r"\right)"
    + r"+ \left(\dot{x}^{c_d}(t)\right)^2 "
    + r"\frac{\partial}{\partial c_{d}}\!\left("
    + _dnorm
    + r"\cdot\partial_s\!\left(" + _dgamma_dcg_at_x + r"\right)\right)"
    + r"\Bigr)\,\mathrm{d}t",
)
# ∂/∂c_g(∂E/∂c_d): from grad_cd
hess_cd_cg_vel = sp.Symbol(
    r"\int_0^T \Bigl("
    + _dnorm
    + r"\cdot\partial_s\!\left(" + _dgamma_dcg_at_x + r"\right)"
    + r"\frac{\partial\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_{d}}"
    + r"+ \left(\dot{x}^{c_d}(t)\right)^2 "
    + r"\frac{\partial}{\partial c_{g}}\!\left("
    + _dnorm
    + r"\cdot" + _gamma_ss_at_x
    + r"\cdot" + _dx_dcd
    + r"\right)"
    + r"\Bigr)\,\mathrm{d}t",
)

# --- length: ∫ ||∂_s γ(s)||² ds ---
N_len = sp.Function(r"\left\|\partial_s\gamma^{c_g}\right\|^2")(s, cg)
integrand_len = N_len
E_len = sp.Integral(integrand_len, (s, 0, 1))

_gamma_s_spatial = r"\partial_s\gamma^{c_g}(s)"
_dnorm_len = (
    r"\frac{\partial \left\|" + _gamma_s_spatial + r"\right\|^2}"
    r"{\partial\left(" + _gamma_s_spatial + r"\right)}"
)
_d2norm_len = (
    r"\frac{\partial^2 \left\|" + _gamma_s_spatial + r"\right\|^2}"
    r"{\partial\left(" + _gamma_s_spatial + r"\right)^2}"
)

grad_cg_len = sp.Symbol(
    r"\int_0^1 " + _dnorm_len
    + r"\cdot\partial_s\!\left(" + _dgamma_dcg + r"\right)"
    + r"\,\mathrm{d}s",
)
grad_cd_len = sp.Integer(0)

_d2gamma_dcg2_at_1 = (
    r"\frac{\partial^2 \gamma^{c_g}(s)}{\partial c_{g}^{2}}\bigg|_{s=1}"
)

# --- target: ||γ^{c_g}(1) − p^*||^2 ---
E_target = sp.Function(r"\left\|\gamma^{c_g}(1) - p^*\right\|^2")(cg)

_dnorm_tgt = (
    r"\frac{\partial \left\|\gamma^{c_g}\!\left(1\right)-p^*\right\|^2}"
    r"{\partial \gamma^{c_g}\!\left(1\right)}"
)
_d2norm_tgt = (
    r"\frac{\partial^2 \left\|\gamma^{c_g}\!\left(1\right)-p^*\right\|^2}"
    r"{\partial \gamma^{c_g}\!\left(1\right)^2}"
)
grad_cg_target = sp.Symbol(
    _dnorm_tgt
    + r"\cdot\frac{\partial \gamma^{c_g}(s)}{\partial c_{g}}\bigg|_{s=1}",
)
grad_cd_target = sp.Integer(0)

hess_cg_cg_target = sp.Symbol(
    _d2norm_tgt
    + r"\left(\frac{\partial \gamma^{c_g}(s)}{\partial c_{g}}\bigg|_{s=1}\right)^2"
    + r"+ " + _dnorm_tgt
    + r"\cdot" + _d2gamma_dcg2_at_1,
)
hess_cd_cd_target = sp.Integer(0)
hess_cg_cd_target = sp.Integer(0)
hess_cd_cg_target = sp.Integer(0)

_d2gamma_dcg2 = r"\frac{\partial^2 \gamma^{c_g}(s)}{\partial c_{g}^{2}}"

hess_cg_cg_len = sp.Symbol(
    r"\int_0^1 \left("
    + _d2norm_len
    + r"\left(\partial_s\!\left(\frac{\partial \gamma^{c_g}(s)}{\partial c_{g}}\right)\right)^2"
    + r"+ " + _dnorm_len
    + r"\cdot\partial_s\!\left(" + _d2gamma_dcg2 + r"\right)"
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

_gamma_at_s = r"\gamma^{c_g}(s)"
_dclog = r"\frac{\partial \mathrm{clog}(\xi,\,x_0)}{\partial \xi}"
_d2clog = r"\frac{\partial^2 \mathrm{clog}(\xi,\,x_0)}{\partial \xi^2}"
_dxi_dgamma = r"\frac{\partial d\!\left(" + _gamma_at_s + r"\right)}{\partial " + _gamma_at_s + r"}"
_d2d_dgamma2 = (
    r"\frac{\partial^2 d\!\left(" + _gamma_at_s + r"\right)}"
    r"{\partial " + _gamma_at_s + r"^2}"
)

grad_cg_wall = sp.Symbol(
    r"\int_0^1 "
    + _dclog
    + r"\cdot" + _dxi_dgamma
    + r"\cdot\frac{\partial \gamma^{c_g}(s)}{\partial c_{g}}"
    + r"\,\mathrm{d}s",
)
grad_cd_wall = sp.Integer(0)

hess_cg_cg_wall = sp.Symbol(
    r"\int_0^1 \Bigl("
    + _d2clog
    + r"\left(" + _dxi_dgamma
    + r"\cdot\frac{\partial \gamma^{c_g}(s)}{\partial c_{g}}\right)^2"
    + r"+ " + _dclog
    + r"\left(" + _d2d_dgamma2
    + r"\left(\frac{\partial \gamma^{c_g}(s)}{\partial c_{g}}\right)^2"
    + r"+ " + _dxi_dgamma
    + r"\cdot\frac{\partial^2 \gamma^{c_g}(s)}{\partial c_{g}^{2}}\right)"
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

_p_k = r"p^{(k)}(t)"
_p_l = r"p^{(l)}(t)"
_dnorm_d2_pk = (
    r"\frac{\partial \left\|" + _p_k + r"-" + _p_l + r"\right\|^2}"
    r"{\partial " + _p_k + r"}"
)
_d2norm_d2_pk = (
    r"\frac{\partial^2 \left\|" + _p_k + r"-" + _p_l + r"\right\|^2}"
    r"{\partial " + _p_k + r"^2}"
)
_dpk_dcg = (
    r"\frac{\partial \gamma^{c_g^{(k)}}\!\left(x^{c_d^{(k)}}(t)\right)}{\partial c_{g}^{(k)}}"
)
_dpk_dcd = (
    r"\frac{\partial \gamma^{c_g^{(k)}}\!\left(x^{c_d^{(k)}}(t)\right)}"
    r"{\partial x^{c_d^{(k)}}(t)}"
    r"\cdot\frac{\partial x^{c_d^{(k)}}(t)}{\partial c_{d}^{(k)}}"
)
_d2pk_dcg2 = (
    r"\frac{\partial^2 \gamma^{c_g^{(k)}}\!\left(x^{c_d^{(k)}}(t)\right)}"
    r"{\partial \left(c_g^{(k)}\right)^2}"
)
_d2pk_dcd2 = (
    r"\frac{\partial^2 \gamma^{c_g^{(k)}}\!\left(x^{c_d^{(k)}}(t)\right)}"
    r"{\partial \left(x^{c_d^{(k)}}(t)\right)^2}"
    r"\left(\frac{\partial x^{c_d^{(k)}}(t)}{\partial c_{d}^{(k)}}\right)^2"
    r"+ \frac{\partial \gamma^{c_g^{(k)}}\!\left(x^{c_d^{(k)}}(t)\right)}"
    r"{\partial x^{c_d^{(k)}}(t)}"
    r"\cdot\frac{\partial^2 x^{c_d^{(k)}}(t)}{\partial \left(c_d^{(k)}\right)^2}"
)
_d2pk_dcg_cd = (
    r"\frac{\partial^2 \gamma^{c_g^{(k)}}\!\left(x^{c_d^{(k)}}(t)\right)}"
    r"{\partial c_{g}^{(k)} \partial x^{c_d^{(k)}}(t)}"
    r"\cdot\frac{\partial x^{c_d^{(k)}}(t)}{\partial c_{d}^{(k)}}"
)


def mutual_hess_blocks(h_name: str, pair_sum: str, cross_note: str = ""):
    """Per-agent and cross-agent Hessian blocks for global optimization over all agents.

    pair_sum: LaTeX for the partner sum, e.g. ``\\sum_{l \\neq k}`` (collision)
    or ``\\sum_{l \\in \\mathcal{N}_{\\mathrm{attr}}(k)}`` (attraction).
    cross_note: appended in output — when the (k,l) cross block is nonzero.
    """
    hd = rf"\frac{{\partial {h_name}}}{{\partial d^2_{{kl}}}}"
    hdd = rf"\frac{{\partial^2 {h_name}}}{{\partial \left(d^2_{{kl}}\right)^2}}"
    _d2d2_dpk_dpl = (
        r"\frac{\partial^2 \left\|" + _p_k + r"-" + _p_l + r"\right\|^2}"
        r"{\partial " + _p_k + r"\,\partial " + _p_l + r"}"
    )
    _dpl_dcg = (
        r"\frac{\partial \gamma^{c_g^{(l)}}\!\left(x^{c_d^{(l)}}(t)\right)}"
        r"{\partial c_{g}^{(l)}}"
    )
    _dpl_dcd = (
        r"\frac{\partial \gamma^{c_g^{(l)}}\!\left(x^{c_d^{(l)}}(t)\right)}"
        r"{\partial x^{c_d^{(l)}}(t)}"
        r"\cdot\frac{\partial x^{c_d^{(l)}}(t)}{\partial c_{d}^{(l)}}"
    )
    _dnorm_d2_pl = (
        r"\frac{\partial \left\|" + _p_k + r"-" + _p_l + r"\right\|^2}"
        r"{\partial " + _p_l + r"}"
    )
    _hd_cg = (
        r"\left(" + _d2norm_d2_pk
        + r"\left(" + _dpk_dcg + r"\right)^2"
        + r"+ " + _dnorm_d2_pk + r"\cdot" + _d2pk_dcg2 + r"\right)"
    )
    _hd_cd = (
        r"\left(" + _d2norm_d2_pk
        + r"\left(" + _dpk_dcd + r"\right)^2"
        + r"+ " + _dnorm_d2_pk + r"\cdot" + _d2pk_dcd2 + r"\right)"
    )
    # ∂/∂c_d^(k)(∂E/∂c_g^(k))
    _mix_cg_cd = (
        hdd
        + r"\left(" + _dnorm_d2_pk + r"\cdot" + _dpk_dcg + r"\right)"
        + r"\left(" + _dnorm_d2_pk + r"\cdot" + _dpk_dcd + r"\right)"
        + r"+ " + hd
        + r"\left(" + _d2norm_d2_pk
        + r"\left(" + _dpk_dcg + r"\right)\left(" + _dpk_dcd + r"\right)"
        + r"+ " + _dnorm_d2_pk + r"\cdot" + _d2pk_dcg_cd
        + r"+ 2\left(" + _dpk_dcd + r"\right)\left(" + _dpk_dcg + r"\right)\right)"
    )
    # ∂/∂c_g^(k)(∂E/∂c_d^(k))
    _mix_cd_cg = (
        hdd
        + r"\left(" + _dnorm_d2_pk + r"\cdot" + _dpk_dcd + r"\right)"
        + r"\left(" + _dnorm_d2_pk + r"\cdot" + _dpk_dcg + r"\right)"
        + r"+ " + hd
        + r"\left(" + _d2norm_d2_pk
        + r"\left(" + _dpk_dcd + r"\right)\left(" + _dpk_dcg + r"\right)"
        + r"+ " + _dnorm_d2_pk + r"\cdot" + _d2pk_dcg_cd
        + r"+ 2\left(" + _dpk_dcg + r"\right)\left(" + _dpk_dcd + r"\right)\right)"
    )
    return {
        "cg_cg": sp.Symbol(
            r"\int_0^T " + pair_sum + r" \Bigl("
            + hdd
            + r"\left(" + _dnorm_d2_pk + r"\cdot" + _dpk_dcg + r"\right)^2"
            + r"+ " + hd + _hd_cg
            + r"\Bigr)\,\mathrm{d}t",
        ),
        "cd_cd": sp.Symbol(
            r"\int_0^T " + pair_sum + r" \Bigl("
            + hdd
            + r"\left(" + _dnorm_d2_pk + r"\cdot" + _dpk_dcd + r"\right)^2"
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
            + r"\left(" + _dnorm_d2_pk + r"\cdot" + _dpk_dcg + r"\right)"
            + r"\left(" + _dnorm_d2_pl + r"\cdot" + _dpl_dcg + r"\right)"
            + r"+ " + hd + _d2d2_dpk_dpl
            + r"\cdot\left(" + _dpk_dcg + r"\right)\left(" + _dpl_dcg + r"\right)"
            + r"\Bigr)\,\mathrm{d}t",
        ),
        "cg_cd_cross": sp.Symbol(
            r"\int_0^T \Bigl("
            + hdd
            + r"\left(" + _dnorm_d2_pk + r"\cdot" + _dpk_dcg + r"\right)"
            + r"\left(" + _dnorm_d2_pl + r"\cdot" + _dpl_dcd + r"\right)"
            + r"+ " + hd + _d2d2_dpk_dpl
            + r"\cdot\left(" + _dpk_dcg + r"\right)\left(" + _dpl_dcd + r"\right)"
            + r"\Bigr)\,\mathrm{d}t",
        ),
        "cd_cg_cross": sp.Symbol(
            r"\int_0^T \Bigl("
            + hdd
            + r"\left(" + _dnorm_d2_pk + r"\cdot" + _dpk_dcd + r"\right)"
            + r"\left(" + _dnorm_d2_pl + r"\cdot" + _dpl_dcg + r"\right)"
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
    r"\cdot" + _dnorm_d2_pk
    + r"\cdot" + _dpk_dcg
    + r"\,\mathrm{d}t",
)
grad_cd_coll = sp.Symbol(
    r"\int_0^T \sum_{l \neq k}"
    r"\frac{\partial h_{\mathrm{coll}}}{\partial d^2_{kl}}"
    r"\cdot" + _dnorm_d2_pk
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
    r"\cdot" + _dnorm_d2_pk
    + r"\cdot" + _dpk_dcg
    + r"\,\mathrm{d}t",
)
grad_cd_att = sp.Symbol(
    r"\sum_{(\mathcal{A},\, [t_0,t_1]) \in \mathrm{attract},\, k \in \mathcal{A}}"
    r"\int_{t_0}^{t_1} \sum_{l \in \mathcal{A},\, l \neq k}"
    r"\frac{\partial h_{\mathrm{attr}}}{\partial d^2_{kl}}"
    r"\cdot" + _dnorm_d2_pk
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
print("% --- position & velocity (lecture, compact) ---\n")
disp(r"p(t) = \gamma^{c_g}\!\left(x^{c_d}(t)\right) \in \mathbb{R}^2")
disp(
    r"\dot{p}(t) = \partial_s \gamma^{c_g}\!\left(x^{c_d}(t)\right)\,\dot{x}^{c_d}(t)",
)
disp(
    r"E_v(c_g,c_d) = \int_0^T \|\dot{p}(t)\|^2\,\mathrm{d}t"
    r"= \int_0^T \left\|\partial_s \gamma^{c_g}\!\left(x^{c_d}(t)\right)\right\|^2"
    r"\left(\dot{x}^{c_d}(t)\right)^2 \mathrm{d}t",
)
disp(r"\frac{\partial E_v}{\partial c_{d}} =", grad_cd_vel)
disp(
    r"\frac{\partial\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_{d}} =",
    grad_cd_vel_xpart,
)
disp(r"\frac{\partial E_v}{\partial c_{g}} =", grad_cg_vel)

print("% --- velocity Hessian ---\n")
disp(
    r"\frac{\partial^2\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_{d}^{2}} =",
    hess_cd_cd_vel_xpart,
)
disp_hess(r"E_v", hess_cg_cg_vel, hess_cd_cd_vel, hess_cg_cd_vel, hess_cd_cg_vel)

print("% --- length energy (compact) ---\n")
disp(
    r"E_{\mathrm{len}}(c_g) = \int_0^1 \left\|\partial_s \gamma^{c_g}(s)\right\|^2 \mathrm{d}s",
)
disp(r"E_{\mathrm{len}}(c_g) =", E_len)
disp(r"\frac{\partial E_{\mathrm{len}}}{\partial c_{g}} =", grad_cg_len)
disp(r"\frac{\partial E_{\mathrm{len}}}{\partial c_{d}} =", grad_cd_len)
disp_hess(r"E_{\mathrm{len}}", hess_cg_cg_len, hess_cd_cd_len, hess_cg_cd_len, hess_cd_cg_len)

print("% --- target energy (compact) ---\n")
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

print("% --- wall energy (compact) ---\n")
disp(
    r"\mathrm{clog}(x;\,x_0) ="
    r"\begin{cases}"
    r"-\dfrac{(x-x_0)^2}{x}\log\dfrac{x}{x_0}, & 0 < x \le x_0 \\"
    r"0, & x > x_0"
    r"\end{cases}",
)
disp(
    r"\xi(s) = d\!\left(\gamma^{c_g}(s)\right) - d_{\mathrm{wall}}"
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

print("% --- mutual collision energy (compact) ---\n")
disp(
    r"p^{(k)}(t) = \gamma^{c_g^{(k)}}\!\left(x^{c_d^{(k)}}(t)\right)"
    r"\quad\text{(agent }k\text{ at physical time }t)",
)
disp(
    r"d^2_{kl}(t) = \left\|p^{(k)}(t) - p^{(l)}(t)\right\|^2"
    r"\quad k < l",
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
print("% --- collision cross-agent Hessian (global optimization) ---\n")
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

print("% --- attraction energy (compact) ---\n")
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
print("% --- attraction cross-agent Hessian (global optimization) ---\n")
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
    print("% --- expanded in γ_x, γ_y (optional) ---\n")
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
