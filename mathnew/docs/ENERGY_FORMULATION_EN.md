# Energy Formulation and Control Derivatives

Trajectory definitions and control derivatives: [Time Reparameterization](TIME_REPARAMETERIZATION_EN.md).

## 1. Controls and trajectory outputs

Collect the spatial and temporal controls into
$$
\theta=
\begin{bmatrix}c_g\\c_d\end{bmatrix}
=(P_{0x},P_{0y},\ldots,P_{n_g-1,x},P_{n_g-1,y},d_0,\ldots,d_{n_d-1})^\top
\in\mathbb R^D.
$$
Here $n_g$ and $n_d$ are the spatial and temporal control counts, and $D=2n_g+n_d$.

The prescribed duration $t_1>0$ and both knot vectors are fixed during optimization.

For the trajectory
$$
\mathbf p(t;\theta)=\gamma(g(t;c_d);c_g),
$$
define
$$
\boxed{
z(t;\theta)=
\begin{bmatrix}
\mathbf p(t;\theta)\\
\dot{\mathbf p}(t;\theta)
\end{bmatrix}
=(p_x,p_y,\dot p_x,\dot p_y)^\top
\in\mathbb R^4.
}
$$
Dots denote derivatives with respect to physical time $t$.

| Symbol | Meaning |
|---|---|
| $a\in\{1,\ldots,4\}$ | Scalar component index of $z$; for example, $z_1=p_x$ and $z_3=\dot p_x$ |
| $Q$ | Number of time samples |
| $q\in\{1,\ldots,Q\}$ | Time sample index |
| $t^{(q)}\in[0,t_1]$ | Physical time of sample $q$ |
| $w_q$ | Quadrature weight of sample $q$ |

At a fixed time, the trajectory derivatives are
$$
J_z(t;\theta)=\frac{\partial z}{\partial\theta}
\in\mathbb R^{4\times D},
\qquad
H_{z_a}(t;\theta)=\nabla_\theta^2z_a
\in\mathbb R^{D\times D}.
$$
Row $a$ of $J_z$ is $(\nabla_\theta z_a)^\top$. All gradients below are column vectors.

## 2. Energy at a fixed time

Let $e(z,t)$ be a scalar energy density whose control dependence enters through $z$:
$$
F(t;\theta)=e(z(t;\theta),t).
$$
Hold $t$ fixed when taking control derivatives. The energy derivatives with respect to the trajectory outputs are
$$
\nabla_z e\in\mathbb R^4,
\qquad
\nabla_z^2e\in\mathbb R^{4\times4},
$$
evaluated at $(z(t;\theta),t)$.

The chain rule gives
$$
\boxed{
\nabla_\theta F
=\sum_{a=1}^{4}\frac{\partial e}{\partial z_a}\nabla_\theta z_a
=J_z^\top\nabla_z e.
}
$$
Differentiating both the energy gradient and the trajectory Jacobian gives
$$
\boxed{
\nabla_\theta^2 F
=J_z^\top(\nabla_z^2e)J_z
+\sum_{a=1}^{4}\frac{\partial e}{\partial z_a}H_{z_a}.
}
$$
The first term propagates the curvature of $e$ through $J_z$. The second term accounts for the curvature of $z$ with respect to the controls. Both contribute to the exact Hessian.

## 3. Energy over time

The continuous energy and its quadrature approximation are
$$
E(\theta)=\int_0^{t_1}e(z(t;\theta),t)\,dt,
\qquad
\boxed{
E_Q(\theta)=\sum_{q=1}^{Q}w_q\,e(z(t^{(q)};\theta),t^{(q)})
\approx E(\theta).
}
$$
The sample times $t^{(q)}$ and weights $w_q$ are fixed with respect to $\theta$.
The exact derivatives of the discrete energy are
$$
\boxed{
\nabla_\theta E_Q
=\sum_{q=1}^{Q}w_q
\left[J_z^\top\nabla_z e\right]_{t=t^{(q)}}.
}
$$
$$
\boxed{
\nabla_\theta^2 E_Q
=\sum_{q=1}^{Q}w_q
\left[
J_z^\top(\nabla_z^2e)J_z
+\sum_{a=1}^{4}\frac{\partial e}{\partial z_a}H_{z_a}
\right]_{t=t^{(q)}}.
}
$$
The sum over $a$ combines the four output components at one time. The sum over $q$ combines contributions from all sampled times.

## 4. Differentiability

The formulas apply wherever the required derivatives of $e$ and $z$ exist. Within an open spatial spline span, the trajectory expressions are polynomial compositions and the control derivatives above are classical derivatives.

At spatial knots, second control derivatives of velocity can have different one-sided values. Their piecewise formulas use the selected polynomial; a classical derivative at the knot requires the relevant one-sided derivatives to agree.

## 5. Total path length

Sample the full spatial curve at $M+1$ fixed parameter values,
$$
s_j=\frac{j}{M},\qquad j=0,\ldots,M,\qquad M\in\mathbb N,\quad M\ge1.
$$
Here $M$ is the number of line segments. Define
$$
\mathbf x_j=\gamma(s_j;c_g),\qquad j=0,\ldots,M,
$$
$$
b_{ji}=N^g_{i,k_g}(s_j)-N^g_{i,k_g}(s_{j-1}),
\qquad j=1,\ldots,M,\quad i=0,\ldots,n_g-1,
$$
$$
\Delta\mathbf x_j=\mathbf x_j-\mathbf x_{j-1}
=\sum_{i=0}^{n_g-1}b_{ji}\mathbf P_i,
\qquad
\ell_j=\|\Delta\mathbf x_j\|_2,
\qquad j=1,\ldots,M.
$$
The length energy is the sum of the sampled segment lengths:
$$
\boxed{
E_{\mathrm{length}}(c_g)=L_M(c_g)
=\sum_{j=1}^{M}\ell_j
\approx L(c_g)=\int_0^1\|\gamma_s(s;c_g)\|_2\,ds.
}
$$
This measures the full spatial path. Its samples and basis weights are fixed independently of $c_d$.

For $\ell_j>0$, let $\mathbf u_j=\Delta\mathbf x_j/\ell_j$. The control gradient and Hessian blocks are
$$
\boxed{
\nabla_{\mathbf P_i}E_{\mathrm{length}}
=\sum_{j=1}^{M}b_{ji}\mathbf u_j,
\qquad i=0,\ldots,n_g-1.
}
$$
$$
\boxed{
\frac{\partial^2E_{\mathrm{length}}}
{\partial\mathbf P_i\,\partial\mathbf P_h^\top}
=\sum_{j=1}^{M}\frac{b_{ji}b_{jh}}{\ell_j}
\left(I_2-\mathbf u_j\mathbf u_j^\top\right),
\qquad i,h=0,\ldots,n_g-1.
}
$$
All gradient entries and Hessian blocks involving $c_d$ are zero.

At a zero-length sampled segment, the Euclidean norm is generally nondifferentiable; the derivative formulas above require $\ell_j>0$. The energy itself remains defined with that segment contributing zero.

## 6. Target position

For the clamped spatial spline,
$$
\gamma(1;c_g)=\mathbf P_{n_g-1}.
$$
Given a fixed target $\mathbf p_{\mathrm{target}}\in\mathbb R^2$, define
$$
\boxed{
E_{\mathrm{target}}(c_g)
=\frac12\|\mathbf P_{n_g-1}-\mathbf p_{\mathrm{target}}\|_2^2.
}
$$
Its only nonzero control blocks are
$$
\boxed{
\nabla_{\mathbf P_{n_g-1}}E_{\mathrm{target}}
=\mathbf P_{n_g-1}-\mathbf p_{\mathrm{target}},
\qquad
\frac{\partial^2E_{\mathrm{target}}}
{\partial\mathbf P_{n_g-1}\,\partial\mathbf P_{n_g-1}^\top}=I_2.
}
$$
All other gradient entries and Hessian blocks are zero, including those involving $c_d$.

This penalizes the spatial endpoint. Arrival at that endpoint at time $t_1$ is imposed separately by $g(t_1)=d_{n_d-1}=1$, giving $\mathbf p(t_1)=\mathbf P_{n_g-1}$. If $\mathbf P_{n_g-1}$ is fixed to the target as a hard constraint, this energy is identically zero on the feasible set.

With fixed nonnegative weights, the two terms combine as
$$
E=\lambda_{\mathrm{length}}E_{\mathrm{length}}
+\lambda_{\mathrm{target}}E_{\mathrm{target}},
$$
with the same weighted sums for the control gradient and Hessian.

## 7. Boundary and degenerate cases

### 7.1 Sampling endpoints

Both endpoints are included exactly:
$$
s_0=0,\qquad s_M=1,\qquad
\mathbf x_0=\mathbf P_0,\qquad \mathbf x_M=\mathbf P_{n_g-1}.
$$
At $s=1$, use the continuous endpoint value of the clamped spline. There are $M+1$ samples and $M$ segments; the first segment is $\mathbf x_1-\mathbf x_0$.

For $M=1$, $L_M=\|\mathbf P_{n_g-1}-\mathbf P_0\|_2$, so interior curvature is unresolved. In general $L_M\le L$; coincident sampled positions can hide a nonzero-length portion of the curve. Sampling density controls this approximation. Fixed samples at spline knots remain linear functions of $c_g$.

### 7.2 Zero and short segments

When $\ell_j=0$, its energy contribution is zero. If $\Delta\mathbf x_j$ can vary with the free controls, the exact norm has no classical gradient or Hessian there. A derivative evaluation must report this undefined case. Replacing $\ell_j$ in the denominator, dropping the segment, or assigning zero derivatives would change the stated derivatives.

For small positive $\ell_j$, the factor $1/\ell_j$ can make the Hessian ill-conditioned. Any smooth approximation requires a separately specified energy and its consistent derivatives.

A stop caused by $\dot g(t)=0$ is valid and does not by itself create a zero spatial sampling segment: the samples in Section 5 are fixed in $s$.

### 7.3 Fixed controls and target arrival

For a prescribed start, fix $\mathbf P_0=\mathbf p_{\mathrm{start}}$. Assemble optimization derivatives only for free control coordinates, selecting the corresponding gradient entries and Hessian rows and columns from the full formulas.

The target penalty is smooth even at $\mathbf P_{n_g-1}=\mathbf p_{\mathrm{target}}$: its gradient is zero and its full $\mathbf P_{n_g-1}$ Hessian is $I_2$. A finite penalty weight allows a tradeoff with path length. Exact endpoint placement uses the constraint $\mathbf P_{n_g-1}=\mathbf p_{\mathrm{target}}$; then those coordinates are fixed and this penalty contributes zero to the reduced derivatives.

For the cubic time spline, sufficient conditions for reaching the exact target with zero velocity at $t_1$ are
$$
\mathbf P_{n_g-1}=\mathbf p_{\mathrm{target}},\qquad d_{n_d-2}=d_{n_d-1}=1,
$$
together with the time-map range and monotonicity constraints in [Time Reparameterization, Section 7](TIME_REPARAMETERIZATION_EN.md#7-constraints).
