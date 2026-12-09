# Energy Formulation and Control Derivatives

Trajectory definitions and control derivatives: [Time Reparameterization](TIME_REPARAMETERIZATION_EN.md).

## 1. Controls and trajectory outputs

$$
\theta=
\begin{bmatrix}c_g\\c_d\end{bmatrix}
=(P_{0x},P_{0y},\ldots,P_{n_g-1,x},P_{n_g-1,y},d_0,\ldots,d_{n_d-1})^\top
\in\mathbb R^D.
$$
Here $n_g$ and $n_d$ are the spatial and temporal control counts, and $D=2n_g+n_d$.

Use $k_g=5$, $k_d=4$, with user-selected $n_g,n_d\in\{5,\ldots,15\}$. Length uses the same spatial basis as the trajectory.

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

$$
\boxed{
\nabla_\theta F
=\sum_{a=1}^{4}\frac{\partial e}{\partial z_a}\nabla_\theta z_a
=J_z^\top\nabla_z e.
}
$$
$$
\boxed{
\nabla_\theta^2 F
=J_z^\top(\nabla_z^2e)J_z
+\sum_{a=1}^{4}\frac{\partial e}{\partial z_a}H_{z_a}.
}
$$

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

## 4. Differentiability

Continuity below is with respect to controls, with fixed sample parameters and knot vectors.

| Quantity | Regularity |
|---|---|
| Target energy | $C^\infty$ |
| Sampled length energy | $C^\infty$ wherever every $\ell_j>0$ |
| Smoothed sampled length, fixed $\varepsilon>0$ | $C^\infty$, including zero chords |
| Velocity at fixed $t$, $k_g=4$ | Generally $C^1$ across spatial knots |
| Velocity at fixed $t$, $k_g=5$ | $C^2$ across simple interior spatial knots; $k_d=4$ suffices |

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
$$
\boxed{
E_{\mathrm{length}}(c_g)=L_M(c_g)
=\sum_{j=1}^{M}\ell_j
\approx L(c_g)=\int_0^1\|\gamma_s(s;c_g)\|_2\,ds.
}
$$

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

### Squared chord lengths (default)

Using the same fixed samples and $b_{ji}$, define
$$
E_{\mathrm{squared\ length}}(c_g)
=\sum_{j=1}^{M}\|\Delta\mathbf x_j\|_2^2,
\qquad
\nabla_{\mathbf P_i}E_{\mathrm{squared\ length}}
=2\sum_{j=1}^{M}b_{ji}\Delta\mathbf x_j,
$$
$$
\frac{\partial^2 E_{\mathrm{squared\ length}}}
{\partial\mathbf P_i\,\partial\mathbf P_h^\top}
=2\sum_{j=1}^{M}b_{ji}b_{jh}I_2.
$$
This quadratic energy has a constant Hessian and is $C^\infty$, including at zero-length chords.
All derivatives involving $c_d$ are zero. It sums the squares of individual chord lengths:
$E_{\mathrm{squared\ length}}=\sum_j\ell_j^2$, whereas $L_M^2=(\sum_j\ell_j)^2$.
The sampling count is fixed throughout optimization; changing it changes the energy scale.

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

With fixed nonnegative weights, the two terms combine as
$$
E=\lambda_{\mathrm{length}}E_{\mathrm{squared\ length}}
+\lambda_{\mathrm{target}}E_{\mathrm{target}},
$$
with the same weighted sums for the control gradient and Hessian.
The exact length and smoothed length remain separate alternatives.

## 7. Boundary conditions

- Include both endpoints: $s_0=0$, $s_M=1$, $\mathbf x_0=\mathbf P_0$, $\mathbf x_M=\mathbf P_{n_g-1}$.
- $L_M\le L$. With $M=1$, only the endpoint chord is measured; interior curvature requires more samples.
- For $E_{\mathrm{length}}$, at $\ell_j=0$ the norm is generally nondifferentiable. Report undefined derivatives; do not silently regularize or assign zero derivatives. Small positive $\ell_j$ can produce large Hessian entries. The default squared-chord energy is smooth at zero.
- A temporal stop, $\dot g(t)=0$, does not by itself create a zero spatial sampling segment.
- Fix $\mathbf P_0=\mathbf p_{\mathrm{start}}$ for a prescribed start. Select gradient entries and Hessian blocks for free controls only.
- Target is a soft penalty. Exact endpoint placement requires $\mathbf P_{n_g-1}=\mathbf p_{\mathrm{target}}$; if fixed, its penalty contributes zero to the reduced derivatives.
- For arrival with zero velocity, impose $\mathbf P_{n_g-1}=\mathbf p_{\mathrm{target}}$ and $d_{n_d-2}=d_{n_d-1}=1$, together with the [time-map constraints](TIME_REPARAMETERIZATION_EN.md#7-constraints).

## 8. Sampling and Newton minimization

For $S\ge2$ sampling points, set
$$
s_j=\frac{j}{S-1},\qquad j=0,\ldots,S-1.
$$
The same grid is used at every optimization iterate and line-search trial.
The length objective contains $S-1$ chords; the target objective uses only $\mathbf P_{n_g-1}$.

Fix $\mathbf P_0$ and let $q=(\mathbf P_1,\ldots,\mathbf P_{n_g-1})$ collect the free spatial coordinates.
Both current energies are independent of $c_d$, which stays fixed.
The following damping rule describes the standalone single-curve optimizer.
The joint optimizer uses the legacy full-stage PolySolve settings.
With $r=\nabla_q E$ and $H=\nabla_q^2E$, compute
$$
\mu=\max\{\mu_0,\|r\|_2,\mu_0-\lambda_{\min}(H)\},\qquad
(H+\mu I)\Delta q=-r,\qquad \mu_0>0.
$$
Starting at $\alpha=1$, halve $\alpha$ until the trial has defined derivatives and satisfies
$$
E(q+\alpha\Delta q)<E(q),\qquad
E(q+\alpha\Delta q)\le E(q)+10^{-4}\alpha r^\top\Delta q.
$$
Convergence requires $\|r\|_\infty\le\varepsilon$.
An iteration limit or failed line search is reported separately from convergence.
The shift $\mu I$ changes the search direction; the objective remains the weighted sum in Section 6.

## 9. Smoothed length (separate alternative)

For a fixed spatial scale $\varepsilon>0$ per chord, define
$$
q_j=\sqrt{\|\Delta\mathbf x_j\|^2+\varepsilon^2},\qquad
E_{\mathrm{smooth\ length}}(c_g)=\sum_{j=1}^{M}(q_j-\varepsilon).
$$
The control derivatives are
$$
\nabla_{\mathbf P_i}E_{\mathrm{smooth\ length}}
=\sum_j b_{ji}\frac{\Delta\mathbf x_j}{q_j},
$$
$$
\frac{\partial^2E_{\mathrm{smooth\ length}}}{\partial\mathbf P_i\partial\mathbf P_h^\top}
=\sum_j b_{ji}b_{jh}\left(\frac{I_2}{q_j}
-\frac{\Delta\mathbf x_j\Delta\mathbf x_j^\top}{q_j^3}\right).
$$
All derivatives involving $c_d$ are zero. At a zero chord, its energy and chord gradient are zero, and its chord Hessian is $I_2/\varepsilon$.

For the same fixed $M$ chords,
$$
0\le E_{\mathrm{length}}-E_{\mathrm{smooth\ length}}\le M\varepsilon.
$$
Here $\varepsilon$ has spatial length units. Changing the sample count changes this error bound and the approximation. Smaller $\varepsilon$ increases the maximum chord curvature $1/\varepsilon$.
The parameter is fixed during control differentiation. Temporal stops remain allowed: $\dot g(t)=0$ implies $\dot p(t)=0$.

## 10. Energy and derivative slices

For one chord $\Delta\mathbf x=(x,0)$, the signed scalar $x$ varies a spatial control coordinate. With target residual $(x,0)$:

| Energy | Value | First derivative in $x$ | Second derivative in $x$ |
|---|---|---|---|
| Exact length, $x\ne0$ | $\lvert x\rvert$ | $\operatorname{sign}(x)$ | $0$ |
| Smoothed length | $\sqrt{x^2+\varepsilon^2}-\varepsilon$ | $x/\sqrt{x^2+\varepsilon^2}$ | $\varepsilon^2/(x^2+\varepsilon^2)^{3/2}$ |
| Target | $x^2/2$ | $x$ | $1$ |

Exact length has value zero at $x=0$, with undefined classical first and second derivatives. For the full planar chord, transverse curvature at $(x,0)$ is
$$
H_{yy}^{\mathrm{length}}=\frac1{|x|}\quad(x\ne0),\qquad
H_{yy}^{\mathrm{smooth}}=\frac1{\sqrt{x^2+\varepsilon^2}},\qquad
H_{yy}^{\mathrm{target}}=1.
$$
Thus the longitudinal slice shows the cusp, while the transverse derivative shows the Hessian growth near a zero chord.

![Energy and control derivative slices](../results/energy_slices/energy_derivatives.png)

![Transverse control curvature](../results/energy_slices/transverse_curvature.png)
