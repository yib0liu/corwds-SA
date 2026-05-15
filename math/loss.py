import sympy as sp
from sympy import init_printing

init_printing(use_latex='mathjax')

t, cg, cd = sp.symbols('t cg cd')

s = sp.Function('s')(t, cd)
gamma = sp.Function('gamma')(s, cg)

p_dot = sp.diff(gamma, t)

energy_density = p_dot**2

grad_cd = sp.diff(energy_density, cd)
grad_cg = sp.diff(energy_density, cg)

# --- Output the results ---
sp.pprint(p_dot)
sp.pprint(grad_cd)
sp.pprint(grad_cg)

print(sp.latex(p_dot))
print(sp.latex(grad_cd))
print(sp.latex(grad_cg))


import sympy as sp

def generate_gradient_code():
    # 1. Define foundational symbols
    t, cg, cd = sp.symbols('t cg cd')
    
    # 2. Define abstract functions
    s = sp.Function('s')(t, cd)
    gamma = sp.Function('gamma')(s, cg)
    
    # 3. Build the abstract energy functional density
    p_dot = sp.diff(gamma, t)
    energy_density = p_dot**2
    
    # 4. Compute abstract gradients (matching your screenshot)
    grad_cd_abstract = sp.diff(energy_density, cd)
    grad_cg_abstract = sp.diff(energy_density, cg)
    
    # 5. Define "Placeholder Symbols" for your existing Python functions
    # These represent the outputs of your manually implemented functions
    s_val = sp.symbols('s_val')                 # Output of your time-warper s(t, cd)
    s_dot_t = sp.symbols('s_dot_t')             # Output of ds/dt
    s_dot_cd = sp.symbols('s_dot_cd')           # Output of ds/dcd
    s_d_dot_t_cd = sp.symbols('s_d_dot_t_cd')   # Output of d^2s / (dt dcd)
    
    gamma_prime_s = sp.symbols('gamma_prime_s') # Output of d_gamma/ds (Spline tangent)
    gamma_prime_cg = sp.symbols('gamma_prime_cg') # Output of d_gamma/dcg (Bases B(s))
    gamma_d_prime_s_s = sp.symbols('gamma_d_prime_s_s') # Output of d^2_gamma / ds^2
    gamma_d_prime_s_cg = sp.symbols('gamma_d_prime_s_cg') # Output of d^2_gamma / (ds dcg)

    # 6. Explicitly map SymPy's abstract derivatives to our placeholder symbols
    substitution_rules = [
        # Match s(t, cd) first
        (s, s_val),
        # Match 1st order derivatives
        (sp.diff(s, t), s_dot_t),
        (sp.diff(s, cd), s_dot_cd),
        (sp.diff(gamma, s), gamma_prime_s),
        (sp.diff(gamma, cg), gamma_prime_cg),
        # Match 2nd order cross derivatives
        (sp.diff(s, t, cd), s_d_dot_t_cd),
        (sp.diff(gamma, s, 2), gamma_d_prime_s_s),
        (sp.diff(gamma, s, cg), gamma_d_prime_s_cg)
    ]
    
    # 7. Apply substitutions to clear out the "Derivative(...)" blocks
    # Note: SymPy requires reversing the list sometimes to replace higher-order derivatives first
    concrete_grad_cd = grad_cd_abstract.subs(substitution_rules)
    concrete_grad_cg = grad_cg_abstract.subs(substitution_rules)
    
    # 8. Use lambdify to compile these into executable Python/NumPy/PyTorch functions
    # Argument list tells lambdify what inputs the compiled function expects
    args_list = [
        s_dot_t, s_dot_cd, s_d_dot_t_cd, 
        gamma_prime_s, gamma_d_prime_s_s, gamma_d_prime_s_cg, gamma_prime_cg
    ]
    
    # 'torch' or 'numpy' can be passed as backend. 
    # Since it's pure math operations now, 'numpy' works globally.
    py_func_grad_cd = sp.lambdify(args_list, concrete_grad_cd, 'numpy')
    py_func_grad_cg = sp.lambdify(args_list, concrete_grad_cg, 'numpy')
    
    return py_func_grad_cd, py_func_grad_cg

# Execute the generator
func_cd, func_cg = generate_gradient_code()


# --- Your runtime execution loop ---
def evaluate_total_gradient(t_val, cg_val, cd_val):
    # Step 1: Compute all components using your manual PyTorch implementations
    # (e.g., your evaluate_poly_bezier_at or neural network outputs)
    s_t = compute_my_s_dot_t(t_val, cd_val)
    s_cd = compute_my_s_dot_cd(t_val, cd_val)
    s_t_cd = compute_my_s_double_derivative(t_val, cd_val)
    
    g_s = compute_bezier_tangent(s_t, cg_val)
    g_ss = compute_bezier_second_derivative(s_t, cg_val)
    g_scg = compute_bezier_cross_derivative(s_t, cg_val) # This is usually just the derivative of basis B'(s)
    g_cg = compute_bezier_basis(s_t) # Your B(s) matrix
    
    # Step 2: Pass your computed PyTorch tensors directly into the lambdified kernel
    final_grad_cd = func_cd(s_t, s_cd, s_t_cd, g_s, g_ss, g_scg, g_cg)
    final_grad_cg = func_cg(s_t, s_cd, s_t_cd, g_s, g_ss, g_scg, g_cg)
    
    return final_grad_cd, final_grad_cg