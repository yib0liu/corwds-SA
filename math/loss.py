"""Symbolic energies matching lecture notation (Option 1: direct reparameterization)."""

import sympy as sp
from sympy import init_printing

init_printing(use_latex="mathjax")


def sqnorm(v):
    """||v||^2 for 2×1 MatrixSymbol or MatMul."""
    return (v.T * v)[0, 0]


def disp(*parts):
    """Print one display-math block for Overleaf (\\[ ... \\])."""
    body = " ".join(p if isinstance(p, str) else sp.latex(p) for p in parts)
    print(r"\[")
    print(body)
    print(r"\]")
    print()


# --- notation (lecture: c_g, c_d superscripts on γ and x) ---
t, T = sp.symbols("t T")
cg, cd = sp.symbols("c_g c_d")

# x^{c_d}(t): scalar spline parameter along [0, 1]
x = sp.Function("x^{c_d}")(t)

# γ^{c_g}(·) ∈ R^2: one symbol, 2×1; norm carries the dimension (no γ_x, γ_y)
gamma = sp.MatrixSymbol(r"\gamma^{c_g}", 2, 1)
gamma_s = sp.MatrixSymbol(r"\partial_{s}\gamma^{c_g}", 2, 1)

# position p(t) = γ^{c_g}(x^{c_d}(t))
p = gamma

x_dot = sp.diff(x, t)
p_dot = x_dot * gamma_s  # 2×1; scalar * MatrixSymbol → MatMul (no .dot on MatMul)

# --- velocity energy (lecture) ---
# E_v = ∫_0^T ||ṗ||^2 dt = ∫_0^T ||∂_s γ^{c_g}||^2 (ẋ^{c_d})^2 dt
integrand_vel = sqnorm(p_dot)
integrand_vel_factored = sqnorm(gamma_s) * x_dot**2
E_v = sp.Integral(integrand_vel, (t, 0, T))
E_v_factored = sp.Integral(integrand_vel_factored, (t, 0, T))

grad_cd_vel = sp.diff(integrand_vel_factored, cd)
grad_cg_vel = sp.diff(integrand_vel_factored, cg)

# --- target energy (test2: ||last control − target||^2 = ||γ^{c_g}(1) − p^*||^2) ---
p_target = sp.MatrixSymbol(r"p^*", 2, 1)
gamma_end = sp.MatrixSymbol(r"\gamma^{c_g}\!\left(1\right)", 2, 1)
delta = gamma_end - p_target
E_target = sqnorm(delta)

grad_cg_target = sp.diff(E_target, cg)
grad_cd_target = sp.diff(E_target, cd)

# --- LaTeX output (Overleaf-ready \\[ ... \\]) ---
print("% --- position & velocity (lecture) ---\n")
disp(r"p(t) = \gamma^{c_g}\!\left(x^{c_d}(t)\right)")
disp(
    r"\dot{p}(t) = \partial_s \gamma^{c_g}\!\left(x^{c_d}(t)\right)\,\dot{x}^{c_d}(t)",
)
disp(r"\dot{p}(t) =", p_dot)
disp(r"E_v(c_g,c_d) = \int_0^T \|\dot{p}(t)\|^2\,\mathrm{d}t =", E_v)
disp(
    r"= \int_0^T \left\|\partial_s \gamma^{c_g}\!\left(x^{c_d}(t)\right)\right\|^2"
    r"\left(\dot{x}^{c_d}(t)\right)^2 \mathrm{d}t =",
    E_v_factored,
)
disp(r"\frac{\partial E_v}{\partial c_d}\;\text{(integrand)} =", grad_cd_vel)
disp(r"\frac{\partial E_v}{\partial c_g}\;\text{(integrand)} =", grad_cg_vel)

print("% --- target energy ---\n")
disp(r"E_{\mathrm{target}}(c_g) = \left\|\gamma^{c_g}(1) - p^*\right\|^2")
disp(r"\frac{\partial E_{\mathrm{target}}}{\partial c_g} =", grad_cg_target)
disp(r"\frac{\partial E_{\mathrm{target}}}{\partial c_d} =", grad_cd_target)
