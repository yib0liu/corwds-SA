"""Symbolic energies — Option 1 (spline reparameterization).

Gradients use two-factor chain rule through intermediate quantities
(γ, ∂_s γ, x^{c_d}); inner Jacobians are filled in by your implementation.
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
_dnorm = r"\frac{\partial \left\|" + _gamma_s + r"\right\|^2}{\partial\left(" + _gamma_s + r"\right)}"

# ∂(∂_s γ)/∂c_g = ∂_s(∂γ/∂c_g)  (chain rule on γ^{c_g}(s))
_dgamma_dcg = r"\frac{\partial \gamma^{c_g}(s)}{\partial c_g}"
_dgamma_dcg_at_x = r"\frac{\partial \gamma^{c_g}(s)}{\partial c_g}\bigg|_{s=x^{c_d}(t)}"

grad_cg_vel = sp.Symbol(
    r"\int_0^T \left(\dot{x}^{c_d}(t)\right)^2 "
    + _dnorm
    + r"\cdot\partial_s\!\left(" + _dgamma_dcg_at_x + r"\right)"
    r"\,\mathrm{d}t",
)
grad_cd_vel = sp.Symbol(
    r"\int_0^T \Bigl("
    r"\left\|" + _gamma_s + r"\right\|^2"
    r"\frac{\partial\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_d}"
    r"+ \left(\dot{x}^{c_d}(t)\right)^2 " + _dnorm
    + r"\cdot\frac{\partial^2 \gamma^{c_g}(s)}{\partial s^2}\bigg|_{s=x^{c_d}(t)}"
    r"\cdot\frac{\partial x^{c_d}(t)}{\partial c_d}"
    r"\Bigr)\,\mathrm{d}t",
)
# SymPy can expand the x^{c_d} factor (γ stays encapsulated):
grad_cd_vel_xpart = sp.diff(x_dot**2, cd)

# --- length: ∫ ||∂_s γ(s)||² ds ---
N_len = sp.Function(r"\left\|\partial_s\gamma^{c_g}\right\|^2")(s, cg)
integrand_len = N_len
E_len = sp.Integral(integrand_len, (s, 0, 1))

_gamma_s_spatial = r"\partial_s\gamma^{c_g}(s)"
_dnorm_len = (
    r"\frac{\partial \left\|" + _gamma_s_spatial + r"\right\|^2}"
    r"{\partial\left(" + _gamma_s_spatial + r"\right)}"
)

grad_cg_len = sp.Symbol(
    r"\int_0^1 " + _dnorm_len
    + r"\cdot\partial_s\!\left(" + _dgamma_dcg + r"\right)"
    r"\,\mathrm{d}s",
)
grad_cd_len = sp.Integer(0)

# --- target: ||γ^{c_g}(1) − p^*||^2 ---
E_target = sp.Function(r"\left\|\gamma^{c_g}(1) - p^*\right\|^2")(cg)

_dnorm_tgt = (
    r"\frac{\partial \left\|\gamma^{c_g}\!\left(1\right)-p^*\right\|^2}"
    r"{\partial \gamma^{c_g}\!\left(1\right)}"
)
grad_cg_target = sp.Symbol(
    _dnorm_tgt
    + r"\cdot\frac{\partial \gamma^{c_g}(s)}{\partial c_g}\bigg|_{s=1}",
)
grad_cd_target = sp.Integer(0)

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

_gamma_at_s = r"\gamma^{c_g}(s)"
_dclog = r"\frac{\partial \mathrm{clog}(\xi,\,x_0)}{\partial \xi}"
_dxi_dgamma = r"\frac{\partial d\!\left(" + _gamma_at_s + r"\right)}{\partial " + _gamma_at_s + r"}"

grad_cg_wall = sp.Symbol(
    r"\int_0^1 "
    + _dclog
    + r"\cdot" + _dxi_dgamma
    + r"\cdot\frac{\partial \gamma^{c_g}(s)}{\partial c_g}"
    r"\,\mathrm{d}s",
)
grad_cd_wall = sp.Integer(0)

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
_dpk_dcg = (
    r"\frac{\partial \gamma^{c_g^{(k)}}\!\left(x^{c_d^{(k)}}(t)\right)}{\partial c_g^{(k)}}"
)
_dpk_dcd = (
    r"\frac{\partial \gamma^{c_g^{(k)}}\!\left(x^{c_d^{(k)}}(t)\right)}"
    r"{\partial x^{c_d^{(k)}}(t)}"
    r"\cdot\frac{\partial x^{c_d^{(k)}}(t)}{\partial c_d^{(k)}}"
)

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

# --- attraction: Σ_{k<l} softplus(β(d²_{kl} − σ²))/β  (penalize being too far) ---
# test2:  thres = d_attract + 2*agent_r;  softplus(β*(d² − thres²))/β
# (test2 may restrict agent pairs / time window via self.attract; symbol is full [0,T] sum)
d_att = sp.Symbol(r"d_{\mathrm{attract}}")
sigma = d_att + 2 * r_a

h_att = sp.log(1 + sp.exp(beta_col * (_d2_var - sigma**2))) / beta_col
dh_att_dd2 = sp.diff(h_att, _d2_var)

E_att = sp.Symbol(
    r"\int_0^T \sum_{k<l} h_{\mathrm{attr}}\!\left(d^2_{kl}(t)\right)\,\mathrm{d}t",
)

grad_cg_att = sp.Symbol(
    r"\int_0^T \sum_{l \neq k}"
    r"\frac{\partial h_{\mathrm{attr}}}{\partial d^2_{kl}}"
    r"\cdot" + _dnorm_d2_pk
    + r"\cdot" + _dpk_dcg
    + r"\,\mathrm{d}t",
)
grad_cd_att = sp.Symbol(
    r"\int_0^T \sum_{l \neq k}"
    r"\frac{\partial h_{\mathrm{attr}}}{\partial d^2_{kl}}"
    r"\cdot" + _dnorm_d2_pk
    + r"\cdot" + _dpk_dcd
    + r"\,\mathrm{d}t",
)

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
disp(r"\frac{\partial E_v}{\partial c_d} =", grad_cd_vel)
disp(
    r"\frac{\partial\left(\dot{x}^{c_d}(t)\right)^2}{\partial c_d} =",
    grad_cd_vel_xpart,
)
disp(r"\frac{\partial E_v}{\partial c_g} =", grad_cg_vel)

print("% --- length energy (compact) ---\n")
disp(
    r"E_{\mathrm{len}}(c_g) = \int_0^1 \left\|\partial_s \gamma^{c_g}(s)\right\|^2 \mathrm{d}s",
)
disp(r"E_{\mathrm{len}}(c_g) =", E_len)
disp(r"\frac{\partial E_{\mathrm{len}}}{\partial c_g} =", grad_cg_len)
disp(r"\frac{\partial E_{\mathrm{len}}}{\partial c_d} =", grad_cd_len)

print("% --- target energy (compact) ---\n")
disp(r"E_{\mathrm{target}}(c_g) =", E_target)
disp(r"\frac{\partial E_{\mathrm{target}}}{\partial c_g} =", grad_cg_target)
disp(r"\frac{\partial E_{\mathrm{target}}}{\partial c_d} =", grad_cd_target)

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
disp(r"\frac{\partial E_{\mathrm{wall}}}{\partial c_g} =", grad_cg_wall)
disp(r"\frac{\partial E_{\mathrm{wall}}}{\partial c_d} =", grad_cd_wall)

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
    r"\frac{\partial E_{\mathrm{coll}}}{\partial c_g^{(k)}} =",
    grad_cg_coll,
)
disp(
    r"\frac{\partial E_{\mathrm{coll}}}{\partial c_d^{(k)}} =",
    grad_cd_coll,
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
    r"E_{\mathrm{attr}} = \int_0^T \sum_{k<l} h_{\mathrm{attr}}\!\left(d^2_{kl}(t)\right)\,\mathrm{d}t",
)
disp(
    r"\text{(uses same }p^{(k)}(t),\, d^2_{kl}(t)\text{ as collision)}",
)
disp(
    r"\frac{\partial h_{\mathrm{attr}}}{\partial d^2} =",
    dh_att_dd2,
)
disp(
    r"\frac{\partial E_{\mathrm{attr}}}{\partial c_g^{(k)}} =",
    grad_cg_att,
)
disp(
    r"\frac{\partial E_{\mathrm{attr}}}{\partial c_d^{(k)}} =",
    grad_cd_att,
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
    disp(r"\frac{\partial}{\partial c_d}\text{(integrand)} =", sp.diff(integrand_exp, cd))
    disp(r"\frac{\partial}{\partial c_g}\text{(integrand)} =", sp.diff(integrand_exp, cg))
    disp(r"E_{\mathrm{len}}\;\text{integrand} =", integrand_len_exp)
    disp(
        r"\frac{\partial E_{\mathrm{len}}}{\partial c_g}\;\text{(integrand)} =",
        sp.diff(integrand_len_exp, cg),
    )
    disp(r"E_{\mathrm{target}} =", E_tgt_exp)
    disp(r"\frac{\partial E_{\mathrm{target}}}{\partial c_g} =", sp.diff(E_tgt_exp, cg))
