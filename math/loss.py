"""Symbolic energies — Option 1 (spline reparameterization).

Default: compact lecture notation + SymPy derivatives on wrapped scalars
(no expansion to γ_x, γ_y unless EXPAND_COMPONENTS=True).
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

# Wrapped scalars (depend on parameters; SymPy does not expand inside).
# N_s  ~ ||∂_s γ^{c_g}(x^{c_d}(t))||^2
N_s = sp.Function(r"\left\|\partial_s\gamma^{c_g}\right\|^2")(t, cd, cg)
integrand_vel = N_s * x_dot**2
E_v = sp.Integral(integrand_vel, (t, 0, T))

grad_cd_vel = sp.diff(integrand_vel, cd)
grad_cg_vel = sp.diff(integrand_vel, cg)

# E_target ~ ||γ^{c_g}(1) − p^*||^2  (norm marker, same idea as N_s)
E_target = sp.Function(r"\left\|\gamma^{c_g}(1) - p^*\right\|^2")(cg)

# Chain rule for E = ||γ(1) − p*||^2  (SymPy cannot get this from diff(E_target, cg)
# because E_target is a black-box scalar; this is the vector-calculus identity.)
gamma_1 = sp.MatrixSymbol(r"\gamma^{c_g}\!\left(1\right)", 2, 1)
dgamma_1_dcg = sp.MatrixSymbol(
    r"\frac{\partial \gamma^{c_g}\!\left(1\right)}{\partial c_g}", 2, 1
)
p_star = sp.MatrixSymbol(r"p^*", 2, 1)
grad_cg_chain = 2 * ((gamma_1 - p_star).T * dgamma_1_dcg)[0, 0]

# Compact ‖·‖ notation for print (no γ_x / γ_y component expansion)
grad_cg_target = sp.Symbol(
    r"2\left(\gamma^{c_g}\!\left(1\right) - p^*\right)^{\top}"
    r"\frac{\partial \gamma^{c_g}\!\left(1\right)}{\partial c_g}",
)

grad_cd_target = sp.diff(E_target, cd)  # 0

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
disp(r"\frac{\partial E_v}{\partial c_d}\;\text{(integrand)} =", grad_cd_vel)
disp(r"\frac{\partial E_v}{\partial c_g}\;\text{(integrand)} =", grad_cg_vel)

print("% --- target energy (compact) ---\n")
disp(r"E_{\mathrm{target}}(c_g) =", E_target)
disp(r"\frac{\partial E_{\mathrm{target}}}{\partial c_g} =", grad_cg_target)
# grad_cg_chain is the expanded MatrixSymbol form; enable EXPAND_COMPONENTS to compare
disp(r"\frac{\partial E_{\mathrm{target}}}{\partial c_d} =", grad_cd_target)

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
    p_dot = x_dot * gamma_s_at_x
    integrand_exp = sqnorm(gamma_s_at_x) * x_dot**2
    p_x, p_y = sp.Symbol(r"p^*_x"), sp.Symbol(r"p^*_y")
    gamma_end = sp.Matrix([gamma_x.subs(s, 1), gamma_y.subs(s, 1)])
    E_tgt_exp = sqnorm(gamma_end - sp.Matrix([p_x, p_y]))

    disp(r"\dot{p}(t) =", p_dot)
    disp(r"\text{integrand} =", integrand_exp)
    disp(r"\frac{\partial}{\partial c_d}\text{(integrand)} =", sp.diff(integrand_exp, cd))
    disp(r"\frac{\partial}{\partial c_g}\text{(integrand)} =", sp.diff(integrand_exp, cg))
    disp(r"E_{\mathrm{target}} =", E_tgt_exp)
    disp(r"\frac{\partial E_{\mathrm{target}}}{\partial c_g} =", sp.diff(E_tgt_exp, cg))
