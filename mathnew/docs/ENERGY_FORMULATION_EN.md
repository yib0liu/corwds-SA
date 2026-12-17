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
| Squared chord-length energy, fixed samples | $C^\infty$, constant Hessian |
| Sampled length energy | $C^\infty$ wherever every $\ell_j>0$ |
| Smoothed sampled length, fixed $\varepsilon>0$ | $C^\infty$, including zero chords |
| Velocity at fixed $t$, $k_g=4$ | Generally $C^1$ across spatial knots |
| Velocity at fixed $t$, $k_g=5$ | $C^2$ across simple interior spatial knots; $k_d=4$ suffices |
| Speed-limit penalty in Section 11, $k_g=5$, $k_d=4$ | $C^2$ in controls on the admissible parameter domain, including the activation threshold |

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
The target $\mathbf p_{\mathrm{target}}\in\mathbb R^2$ may change between solves. A curve initialized from a path planned to this target satisfies $\mathbf P_{n_g-1}^{(0)}=\mathbf p_{\mathrm{target}}$. Holding the target fixed within one solve, define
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

With fixed nonnegative weights, the length and target terms combine as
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
- For the optional closed-range arrival condition (incompatible with the strict barrier in Section 12), impose $\mathbf P_{n_g-1}=\mathbf p_{\mathrm{target}}$ and $d_{n_d-2}=d_{n_d-1}=1$, together with the [time-map constraints](TIME_REPARAMETERIZATION_EN.md#7-constraints).

## 8. Sampling and Newton minimization

For $S\ge2$ sampling points, set
$$
s_j=\frac{j}{S-1},\qquad j=0,\ldots,S-1.
$$
The same grid is used at every optimization iterate and line-search trial.
The length objective contains $S-1$ chords; the target objective uses only $\mathbf P_{n_g-1}$.

Fix $\mathbf P_0$ and let $q=(\mathbf P_1,\ldots,\mathbf P_{n_g-1})$ collect the free spatial coordinates.
The length and target energies are independent of $c_d$, which stays fixed when optimizing only these terms. The speed-limit term in Section 11 depends on both $c_g$ and $c_d$.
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

## 11. Speed-limit energy

### 11.1 Time map, velocity, and penalty

The duration $t_1>0$ is fixed. Write the scalar time basis and its derivative as
$$
T_j(t)=N^d_{j,k_d}(t/t_1),\qquad
\dot T_j(t)=\frac1{t_1}{N^d_{j,k_d}}'(t/t_1).
$$
Then
$$
g(t)=\sum_{j=0}^{n_d-1}T_j(t)d_j,\qquad
\dot g(t)=\sum_{j=0}^{n_d-1}\dot T_j(t)d_j.
$$
For the spatial basis, write $N_i(s)=N^g_{i,k_g}(s)$; primes differentiate $s$.
The two velocity components are
$$
\boxed{v_x(t)=\dot g(t)\sum_i N_i'(g(t))P_{ix},\qquad
v_y(t)=\dot g(t)\sum_i N_i'(g(t))P_{iy}.}
$$
Let $v_{\max}>0$ be fixed, with default $v_{\max}=2$ (m/s when position
is in metres and time in seconds). Define
$$
\boxed{r=v_x^2+v_y^2-v_{\max}^2,\qquad
 e_{\mathrm{speed}}=\begin{cases}0,&r\le0,\\r^3/3,&r>0.\end{cases}}
$$
For $r>0$,
$$
\frac{\partial e_{\mathrm{speed}}}{\partial v_x}=2r^2v_x,\qquad
\frac{\partial e_{\mathrm{speed}}}{\partial v_y}=2r^2v_y,
$$
$$
\frac{\partial^2 e_{\mathrm{speed}}}{\partial v_x^2}=2r^2+8rv_x^2,\qquad
\frac{\partial^2 e_{\mathrm{speed}}}{\partial v_y^2}=2r^2+8rv_y^2,\qquad
\frac{\partial^2 e_{\mathrm{speed}}}{\partial v_x\partial v_y}=8rv_xv_y.
$$
The energy and these derivatives are zero for $r\le0$ and match continuously
at $r=0$. Stops are allowed.

Using $v_x^2+v_y^2$ avoids a square root and preserves the threshold
$\|\dot p\|\le v_{\max}$. The cubic branch has value, first derivative,
and second derivative equal to zero at activation. A linear or quadratic
positive branch would be only $C^0$ or $C^1$, respectively. This choice
changes the penalty strength above the threshold; its weight remains adjustable.

### 11.2 Velocity derivatives in individual controls

Hold $t$ fixed. In this section, $N_i',N_i'',N_i'''$ are evaluated at $g(t)$,
and $T_j,\dot T_j,g,\dot g$ at $t$.
$$
\frac{\partial v_x}{\partial P_{ix}}
=\frac{\partial v_y}{\partial P_{iy}}=N_i'\dot g,\qquad
\frac{\partial v_x}{\partial P_{iy}}
=\frac{\partial v_y}{\partial P_{ix}}=0.
$$
For either component $a=x$ or $a=y$,
$$
\boxed{\frac{\partial v_a}{\partial d_j}
=\sum_i P_{ia}\left(N_i''\dot g T_j+N_i'\dot T_j\right).}
$$
All second derivatives involving two spatial controls vanish:
$$
\frac{\partial^2v_a}{\partial P_{ix}\partial P_{hx}}
=\frac{\partial^2v_a}{\partial P_{ix}\partial P_{hy}}
=\frac{\partial^2v_a}{\partial P_{iy}\partial P_{hy}}=0.
$$
The mixed spatial/time derivatives are
$$
\frac{\partial^2v_x}{\partial P_{ix}\partial d_j}
=\frac{\partial^2v_y}{\partial P_{iy}\partial d_j}
=N_i''\dot g T_j+N_i'\dot T_j,\qquad
\frac{\partial^2v_x}{\partial P_{iy}\partial d_j}
=\frac{\partial^2v_y}{\partial P_{ix}\partial d_j}=0.
$$
The time-control second derivatives are
$$
\boxed{\frac{\partial^2v_a}{\partial d_j\partial d_h}
=\sum_i P_{ia}\left[
N_i'''\dot g T_jT_h+N_i''(\dot T_jT_h+T_j\dot T_h)\right].}
$$
Reversing the order of either mixed derivative gives the same value.

### 11.3 First and second energy derivatives in individual controls

For $r>0$, the first derivatives are
$$
\boxed{\frac{\partial e_{\mathrm{speed}}}{\partial P_{ix}}
=2r^2v_xN_i'\dot g,\qquad
\frac{\partial e_{\mathrm{speed}}}{\partial P_{iy}}
=2r^2v_yN_i'\dot g.}
$$
$$
\boxed{\frac{\partial e_{\mathrm{speed}}}{\partial d_j}
=2r^2\sum_{a\in\{x,y\}}v_a
\sum_iP_{ia}(N_i''\dot g T_j+N_i'\dot T_j).}
$$
The second derivatives in spatial controls are
$$
\frac{\partial^2e_{\mathrm{speed}}}{\partial P_{ix}\partial P_{hx}}
=(2r^2+8rv_x^2)N_i'N_h'(\dot g)^2,
$$
$$
\frac{\partial^2e_{\mathrm{speed}}}{\partial P_{iy}\partial P_{hy}}
=(2r^2+8rv_y^2)N_i'N_h'(\dot g)^2,
$$
$$
\frac{\partial^2e_{\mathrm{speed}}}{\partial P_{ix}\partial P_{hy}}
=8rv_xv_yN_i'N_h'(\dot g)^2.
$$
For $a=x$ or $a=y$, the mixed derivatives are
$$
\boxed{\begin{aligned}
\frac{\partial^2e_{\mathrm{speed}}}{\partial P_{ia}\partial d_j}
={}&8rv_aN_i'\dot g
\sum_{b\in\{x,y\}}v_b\frac{\partial v_b}{\partial d_j}\\
&+2r^2\left[N_i'\dot g\frac{\partial v_a}{\partial d_j}
+v_a(N_i''\dot g T_j+N_i'\dot T_j)\right].
\end{aligned}}
$$
The time-control second derivatives are
$$
\boxed{\begin{aligned}
\frac{\partial^2e_{\mathrm{speed}}}{\partial d_j\partial d_h}
={}&8r\left(\sum_{a\in\{x,y\}}v_a\frac{\partial v_a}{\partial d_j}\right)
\left(\sum_{a\in\{x,y\}}v_a\frac{\partial v_a}{\partial d_h}\right)\\
&+2r^2\sum_{a\in\{x,y\}}\left[
\frac{\partial v_a}{\partial d_j}\frac{\partial v_a}{\partial d_h}
+v_a\frac{\partial^2v_a}{\partial d_j\partial d_h}\right].
\end{aligned}}
$$
Every velocity derivative appearing here is given as a scalar sum in
Section 11.2. All energy derivatives are zero for $r\le0$.
With $k_g=5$, $k_d=4$, fixed knots, and simple interior knots, the speed
energy is $C^2$ in the controls on its admissible domain. Its second
control derivatives can have negative curvature.

### 11.4 Time integration, sampling, and total energy

Define
$$
E_{\mathrm{speed}}=\int_0^{t_1}e_{\mathrm{speed}}(t)\,dt,\qquad
E_{\mathrm{speed},Q}=\sum_{q=1}^{Q}w_q e_{\mathrm{speed}}(t^{(q)}).
$$
For $Q\ge2$, use fixed trapezoidal samples
$$
\Delta t=\frac{t_1}{Q-1},\qquad t^{(q)}=(q-1)\Delta t,\qquad
w_1=w_Q=\frac{\Delta t}{2},\qquad
w_q=\Delta t\quad(2\le q\le Q-1).
$$
For any individual controls $\theta_j,\theta_h$ (each one a $P_{ix}$,
$P_{iy}$, or $d_i$),
$$
\boxed{\frac{\partial E_{\mathrm{speed},Q}}{\partial\theta_j}
=\sum_qw_q\frac{\partial e_{\mathrm{speed}}(t^{(q)})}{\partial\theta_j},\qquad
\frac{\partial^2E_{\mathrm{speed},Q}}{\partial\theta_j\partial\theta_h}
=\sum_qw_q\frac{\partial^2e_{\mathrm{speed}}(t^{(q)})}{\partial\theta_j\partial\theta_h}.}
$$
For the length, target, and speed terms,
$$
E_{\mathrm{total}}
=\lambda_{\mathrm{length}}E_{\mathrm{squared\ length}}
+\lambda_{\mathrm{target}}E_{\mathrm{target}}
+\lambda_{\mathrm{speed}}E_{\mathrm{speed},Q},\qquad \lambda_{\mathrm{speed}}>0.
$$
Their first and second control derivatives use the same weighted sum.

- Zero sampled speed energy means $v_x^2+v_y^2\le v_{\max}^2$ at the sampled times.
- A finite penalty weight permits a tradeoff with other energies.
- Evaluation requires $g(t)\in[0,1]$; out-of-domain values raise an error.
- Arrival at the spatial endpoint requires $g(t_1)=1$. The strict range barrier in Section 12 excludes that value.

## 12. Time-map range barrier and feasible steps

### 12.1 Bounds and IPC barrier

Impose
$$
\boxed{0<g(t^{(q)};c_d)<1,\qquad q=0,\ldots,Q-1.}
$$
With activation distance $\hat d>0$, use the barrier from
[IPC, Eq. (6)](https://ipc-sim.github.io/file/IPC-paper-350ppi.pdf#page=7):
$$
b(d;\hat d)=
\begin{cases}
-(d-\hat d)^2\log(d/\hat d),&0<d<\hat d,\\
0,&d\ge\hat d.
\end{cases}
$$
Its derivatives on $0<d<\hat d$ are
$$
b'(d)=-2(d-\hat d)\log(d/\hat d)-\frac{(d-\hat d)^2}{d},
$$
$$
b''(d)=-2\log(d/\hat d)-\frac{4(d-\hat d)}{d}
+\frac{(d-\hat d)^2}{d^2}.
$$
Both derivatives are zero for $d\ge\hat d$. The value and first two
derivatives match at $\hat d$; $b$ is $C^2$ for $d>0$, and
$b(d)\to+\infty$ as $d\to0^+$. Values $d\le0$ are outside its domain.

### 12.2 Fixed sampled energy and control derivatives

Use one fixed set of physical times
$$
0=t^{(0)}<t^{(1)}<\cdots<t^{(Q-1)}=t_1.
$$
The set contains the time nodes used by every enabled velocity and pair-collision
evaluator. With $\Delta_q=t^{(q+1)}-t^{(q)}$, the fixed positive weights are
$$
w_0=\frac{\Delta_0}{2},\qquad
w_q=\frac{\Delta_{q-1}+\Delta_q}{2}\quad(0<q<Q-1),\qquad
w_{Q-1}=\frac{\Delta_{Q-2}}{2}.
$$
Define
$$
\boxed{E_{\mathrm{range}}=\sum_{q=0}^{Q-1}w_q
\left[b(g(t^{(q)}))+b(1-g(t^{(q)}))\right].}
$$
The endpoint terms have positive fixed weights. The nodes and weights remain
constant during optimization. With $T_j(t)=N_{j,4}(t/t_1)$,
$$
\boxed{\frac{\partial E_{\mathrm{range}}}{\partial d_j}
=\sum_q w_q\left[b'(g(t^{(q)}))-b'(1-g(t^{(q)}))\right]T_j(t^{(q)}).}
$$
$$
\boxed{\frac{\partial^2 E_{\mathrm{range}}}{\partial d_j\partial d_h}
=\sum_q w_q\left[b''(g(t^{(q)}))+b''(1-g(t^{(q)}))\right]T_j(t^{(q)})T_h(t^{(q)}).}
$$
All spatial-control and mixed derivatives vanish:
$$
\frac{\partial E_{\mathrm{range}}}{\partial P_{ia}}=0,\qquad
\frac{\partial^2 E_{\mathrm{range}}}{\partial P_{ia}\partial P_{hb}}=0,\qquad
\frac{\partial^2 E_{\mathrm{range}}}{\partial P_{ia}\partial d_j}=0.
$$
The sampled energy is $C^2$ wherever $0<g(t^{(q)})<1$ for every $q$.
Its temporal Hessian is positive semidefinite. Multiply the value and both
derivatives by the chosen energy weight.

### 12.3 Feasible update at the same time nodes

For a proposed control update,
$$
g_q=g(t^{(q)}),\qquad \Delta g_q=\sum_jT_j(t^{(q)})\Delta d_j,\qquad
g(t^{(q)};\alpha)=g_q+\alpha\Delta g_q.
$$
The first boundary-contact step is
$$
\alpha_{\mathrm{contact}}=
\min\left\{
\min_{q:\Delta g_q<0}\frac{g_q}{-\Delta g_q},\quad
\min_{q:\Delta g_q>0}\frac{1-g_q}{\Delta g_q}
\right\},
$$
where an empty minimum is $+\infty$. Accept a full step when all trial sample
values lie strictly inside $(0,1)$; otherwise use a fraction
$\eta\alpha_{\mathrm{contact}}$, $0<\eta<1$.

This covers every update fraction from zero to the accepted step at the fixed
time nodes. The energy and feasibility check use exactly the same nodes.
Between-node extrema impose no additional optimizer constraint. Nonpositive
sample gaps raise errors; controls are never clamped.

### 12.4 Endpoints and stopping

For initialization, choose $0<m<1/2$ and coefficients
$\tilde d_j\in[0,1]$. Set
$$
d_j^{(0)}=m+(1-2m)\tilde d_j.
$$
Nonnegative basis functions and partition of unity give
$m\le g(t;c_d^{(0)})\le1-m$, hence strict feasibility for every time.
With $\tilde d_0=0$ and $\tilde d_{n_d-1}=1$, the initialized endpoint
values are $d_0=m$ and $d_{n_d-1}=1-m$. Only $d_0$ stays fixed during
optimization; $d_{n_d-1}$ is free. No traversal of the entire spatial curve
within $[0,t_1]$ is imposed. Subsequent Newton updates use the feasible-step
test of Section 12.3.

Strict bounds require an interior initial map, including its time endpoints.
For a clamped time spline, $g(0)=d_0$ and $g(t_1)=d_{n_d-1}$, so fixed values
$d_0=0$ or $d_{n_d-1}=1$ are incompatible with this strict barrier.

Stopping remains possible: $\dot g(t)=0$ gives $v_x(t)=v_y(t)=0$.
Strict interior bounds exclude evaluating the spatial endpoints through
$g=0$ and $g=1$; they therefore change the endpoint-arrival condition in
Section 11.4. The closed $[0,1]$ feasibility test by itself permits both endpoints.

## 13. Circle-softmin wall collision energy

### 13.1 Distance field

Cover the grid-defined walls with overlapping circles of common radius
$R_c>0$ and fixed centers $(o_{mx},o_{my})$, $m=1,\ldots,M$.
For a point $(x,y)$ and fixed smoothing parameter $\beta>0$, define
$$
\rho_m(x,y)=\sqrt{(x-o_{mx})^2+(y-o_{my})^2},
$$
$$
\boxed{F(x,y)=-\frac1\beta\log\sum_{m=1}^M
 e^{-\beta(\rho_m(x,y)-R_c)}.}
$$
The effective wall is $F\le0$, its boundary is $F=0$, and free space is
$F>0$. The zero contour of this smooth distance approximation defines the wall.

### 13.2 First and second distance derivatives

Use one weight per circle:
$$
\alpha_m(x,y)=\frac{e^{-\beta(\rho_m(x,y)-R_c)}}
{\sum_{n=1}^M e^{-\beta(\rho_n(x,y)-R_c)}}.
$$
Below, $F_x=\partial F/\partial x$, $F_{xy}=\partial^2F/(\partial x\partial y)$,
and similarly for the other derivatives. All quantities are evaluated at $(x,y)$.
$$
\boxed{F_x=\sum_m\alpha_m\frac{x-o_{mx}}{\rho_m},\qquad
F_y=\sum_m\alpha_m\frac{y-o_{my}}{\rho_m}.}
$$
$$
\boxed{F_{xx}=\sum_m\alpha_m\frac{(y-o_{my})^2}{\rho_m^3}
-\beta\left[\sum_m\alpha_m\frac{(x-o_{mx})^2}{\rho_m^2}-(F_x)^2\right].}
$$
$$
\boxed{F_{yy}=\sum_m\alpha_m\frac{(x-o_{mx})^2}{\rho_m^3}
-\beta\left[\sum_m\alpha_m\frac{(y-o_{my})^2}{\rho_m^2}-(F_y)^2\right].}
$$
$$
\boxed{F_{xy}=F_{yx}=
-\sum_m\alpha_m\frac{(x-o_{mx})(y-o_{my})}{\rho_m^3}
-\beta\left[\sum_m\alpha_m\frac{(x-o_{mx})(y-o_{my})}{\rho_m^2}-F_xF_y\right].}
$$

### 13.3 Sampled collision energy

For fixed spatial samples $s_q$ and weights $\omega_q$, let
$$
x_q=\sum_{i=0}^{n_g-1}N^g_{i,k_g}(s_q)P_{ix},\qquad
y_q=\sum_{i=0}^{n_g-1}N^g_{i,k_g}(s_q)P_{iy},\qquad
d_q=F(x_q,y_q)-R>0,
$$
where $R\ge0$ is the agent radius. With activation distance $\hat d_w>0$
and energy weight $\kappa_w>0$,
$$
b(d)=\begin{cases}
-(d-\hat d_w)^2\log(d/\hat d_w),&0<d<\hat d_w,\\
0,&d\ge\hat d_w,
\end{cases}
\qquad
\boxed{E_{\mathrm{wall}}(c_g,c_d)=\kappa_w\sum_{q=0}^{Q-1}\omega_q b(d_q).}
$$
Uniform trapezoidal sampling uses $Q\ge2$, $s_q=q/(Q-1)$,
$\omega_0=\omega_{Q-1}=1/[2(Q-1)]$, and $\omega_q=1/(Q-1)$ otherwise.

For $0<d<\hat d_w$,
$$
b'(d)=-2(d-\hat d_w)\log(d/\hat d_w)-\frac{(d-\hat d_w)^2}{d},
$$
$$
b''(d)=-2\log(d/\hat d_w)-\frac{4(d-\hat d_w)}{d}
+\frac{(d-\hat d_w)^2}{d^2}.
$$
For $d\ge\hat d_w$, $b'(d)=b''(d)=0$.

### 13.4 First and second control derivatives

In each summand below, the distance derivatives from Section 13.2 are
evaluated at $(x_q,y_q)$.
$$
\boxed{\frac{\partial E_{\mathrm{wall}}}{\partial P_{ix}}
=\kappa_w\sum_q\omega_q N^g_{i,k_g}(s_q)b'(d_q)F_x(x_q,y_q).}
$$
$$
\boxed{\frac{\partial E_{\mathrm{wall}}}{\partial P_{iy}}
=\kappa_w\sum_q\omega_q N^g_{i,k_g}(s_q)b'(d_q)F_y(x_q,y_q).}
$$
$$
\boxed{\frac{\partial^2E_{\mathrm{wall}}}{\partial P_{ix}\partial P_{jx}}
=\kappa_w\sum_q\omega_q N^g_{i,k_g}(s_q)N^g_{j,k_g}(s_q)
\left[b''(d_q)(F_x)^2+b'(d_q)F_{xx}\right].}
$$
$$
\boxed{\frac{\partial^2E_{\mathrm{wall}}}{\partial P_{iy}\partial P_{jy}}
=\kappa_w\sum_q\omega_q N^g_{i,k_g}(s_q)N^g_{j,k_g}(s_q)
\left[b''(d_q)(F_y)^2+b'(d_q)F_{yy}\right].}
$$
$$
\boxed{\frac{\partial^2E_{\mathrm{wall}}}{\partial P_{ix}\partial P_{jy}}
=\frac{\partial^2E_{\mathrm{wall}}}{\partial P_{jy}\partial P_{ix}}
=\kappa_w\sum_q\omega_q N^g_{i,k_g}(s_q)N^g_{j,k_g}(s_q)
\left[b''(d_q)F_xF_y+b'(d_q)F_{xy}\right].}
$$
Fixed spatial samples make $x_q,y_q$ independent of the time controls $d_\ell$:
$$
\boxed{\frac{\partial E_{\mathrm{wall}}}{\partial d_\ell}=0,\qquad
\frac{\partial^2E_{\mathrm{wall}}}{\partial P_{ix}\partial d_\ell}
=\frac{\partial^2E_{\mathrm{wall}}}{\partial P_{iy}\partial d_\ell}
=\frac{\partial^2E_{\mathrm{wall}}}{\partial d_\ell\partial d_m}=0.}
$$

### 13.5 $C^2$ regularity

Each circle distance is $C^\infty$ away from its center; finite softmin
preserves this regularity. Since $F\le\rho_m-R_c$ for every circle,
$d_q>0$ implies $\rho_m(x_q,y_q)>R_c+R>0$. Thus $F$ is $C^\infty$
at every feasible sample, including where the nearest circle changes.

At the barrier activation distance,
$$
\lim_{d\to\hat d_w^-}b(d)=
\lim_{d\to\hat d_w^-}b'(d)=
\lim_{d\to\hat d_w^-}b''(d)=0.
$$
Therefore the sampled collision energy is $C^2$ with respect to $c_g,c_d$
where every $d_q>0$. Its value, gradient, and Hessian remain continuous
across the activation threshold. At contact $d_q=0$ the barrier diverges;
contact is outside the energy's domain.


### 13.6 Feasible steps at the same spatial samples

Along a control update $P_{ia}(\alpha)=P_{ia}+\alpha\Delta P_{ia}$,
$$
x_q(\alpha)=x_q(0)+\alpha\sum_iN^g_{i,k_g}(s_q)\Delta P_{ix},\qquad
y_q(\alpha)=y_q(0)+\alpha\sum_iN^g_{i,k_g}(s_q)\Delta P_{iy}.
$$
The softmin field is $1$-Lipschitz. Define the displacement per unit step
$$
V_q=\sqrt{\left(\sum_iN^g_{i,k_g}(s_q)\Delta P_{ix}\right)^2+
\left(\sum_iN^g_{i,k_g}(s_q)\Delta P_{iy}\right)^2}.
$$
At a feasible $\alpha$, write $d_q=F(x_q(\alpha),y_q(\alpha))-R>0$ and
$a_q=F_x\,\partial_\alpha x_q+F_y\,\partial_\alpha y_q$. The circle-distance
Hessians are positive semidefinite and their gradients have unit norm, giving
$$
\frac{d^2}{dh^2}F(x_q(\alpha+h),y_q(\alpha+h))\ge-\beta V_q^2,
$$
and hence
$$
F(x_q(\alpha+h),y_q(\alpha+h))-R
\ge d_q+a_qh-\frac{\beta V_q^2h^2}{2}.
$$
For $V_q>0$, this lower bound is positive up to
$$
h_q=\frac{a_q+\sqrt{a_q^2+2\beta V_q^2d_q}}{\beta V_q^2}.
$$
Combining it with the Lipschitz bound gives the sufficient increment
$$
0\le\Delta\alpha<\min_{q:V_q>0}
\max\left(\frac{d_q}{V_q},h_q\right).
$$
Advance by a fraction of this bound and reevaluate the same samples until
reaching the full step or returning a feasible partial step. Stationary
samples require only positive initial gaps. This test uses exactly the wall
energy's spatial samples.

## 14. Backward-progress soft penalty

With physical time $t\in[0,t_1]$ and the basis from Section 11.1,
$$
\dot g(t)=\sum_{j=0}^{n_d-1}\dot T_j(t)d_j,
\qquad \dot T_j(t)=\frac{{N^d_{j,4}}'(t/t_1)}{t_1}.
$$
Define
$$
\boxed{\psi(u)=\begin{cases}-u^3/3,&u<0,\\0,&u\ge0,\end{cases}
\qquad E_{\mathrm{reverse}}(c_g,c_d)=\int_0^{t_1}\psi(\dot g(t))\,dt.}
$$
Here $\dot g$ is the signed spline-parameter rate in $\mathrm{s}^{-1}$.
The physical speed remains $\|\gamma_s(g(t))\|\,|\dot g(t)|$.
This term penalizes backward progress and permits stops. Use a nonnegative
weight $w_{\mathrm{reverse}}$ in the total energy; finite weight gives a soft penalty.

### 14.1 First and second control derivatives

$$
\psi'(u)=\begin{cases}-u^2,&u<0,\\0,&u\ge0,\end{cases}
\qquad
\psi''(u)=\begin{cases}-2u,&u<0,\\0,&u\ge0.\end{cases}
$$
Since $\partial\dot g/\partial d_j=\dot T_j$ and
$\partial^2\dot g/(\partial d_j\partial d_h)=0$,
$$
\boxed{\frac{\partial E_{\mathrm{reverse}}}{\partial d_j}
=-\int_{\{t:\dot g(t)<0\}}\dot g(t)^2\dot T_j(t)\,dt,}
$$
$$
\boxed{\frac{\partial^2 E_{\mathrm{reverse}}}{\partial d_j\partial d_h}
=-2\int_{\{t:\dot g(t)<0\}}\dot g(t)\dot T_j(t)\dot T_h(t)\,dt.}
$$
For $a,b\in\{x,y\}$,
$$
\boxed{\frac{\partial E_{\mathrm{reverse}}}{\partial P_{ia}}=0,\qquad
\frac{\partial^2 E_{\mathrm{reverse}}}{\partial P_{ia}\partial P_{hb}}=0,\qquad
\frac{\partial^2 E_{\mathrm{reverse}}}{\partial P_{ia}\partial d_j}=0.}
$$
Multiply all three expressions by $w_{\mathrm{reverse}}$ when assembling the total energy.

### 14.2 Continuity and integration

At $u=0$, the left and right limits of $\psi,\psi',\psi''$ are all zero.
Thus $\psi\in C^2(\mathbb R)$, and $E_{\mathrm{reverse}}$ is $C^2$ in all
controls. Its temporal Hessian is positive semidefinite. The density is
not $C^3$ at zero. The $C^2$ statement here concerns control derivatives.

For the cubic time spline, $\dot g$ and each $\dot T_j$ are quadratic
on every knot span. Split a span at its real roots of $\dot g=0$.
On each negative interval, the value, gradient and Hessian integrands
are polynomials of degree at most six. Four-point Gauss–Legendre
quadrature evaluates all three exactly in exact arithmetic.
Moving integration endpoints add no first- or second-derivative terms,
since $\psi(0)=\psi'(0)=0$.

This energy adds no feasibility rejection or maxstep restriction.
The existing time-range barrier and its feasible-step check remain separate.

## 15. Inter-agent collision barrier

For agents $A<B$, evaluate their positions at the same physical times
$$
t_q=\frac{q t_1}{Q-1},\quad q=0,\ldots,Q-1,\qquad
\omega_q=\begin{cases}t_1/[2(Q-1)],&q=0,Q-1,\\t_1/(Q-1),&\text{otherwise}.\end{cases}
$$
Write $T_j(t)=N^d_{j,4}(t/t_1)$ and
$$
g_A(t)=\sum_j T_j(t)d^A_j,\qquad
p_{Aa}(t)=\sum_i N^g_{i,k_g}(g_A(t))P^A_{ia},\quad a\in\{x,y\}.
$$
The minimum center distance is $r>0$, with activation clearance $\hat d>0$:
$$
\Delta_a=p_{Aa}(t_q)-p_{Ba}(t_q),\qquad
\rho=\sqrt{\Delta_x^2+\Delta_y^2},\qquad d=\rho-r>0.
$$
$$
\boxed{E_{\mathrm{pair}}=\sum_q\omega_q\sum_{A<B}b(d_{ABq}),\qquad
b(d)=\begin{cases}-(d-\hat d)^2\log(d/\hat d),&0<d<\hat d,\\0,&d\ge\hat d.\end{cases}}
$$
Infeasible $d\le0$ raises an error. Each unordered pair is counted once. All
agents share the same time samples; positions at different times are not paired.
Validation settings: $r=0.6$ m, $\hat d=0.25$ m, $Q=1601$ for $t_1=40$ s.
These are configurable. Feasibility is enforced at these samples; the finite
grid alone gives no bound on separation between consecutive times.

Here $r$ specifies the required separation; $\hat d$ specifies how early
repulsion activates. The sum retains every active pair without selecting a
nearest agent. Close to activation, with $\delta=\hat d-d$,
$$
b(\hat d-\delta)=-\delta^2\log(1-\delta/\hat d)
=\frac{\delta^3}{\hat d}+O(\delta^4).
$$
Thus the quadratic prefactor joins the logarithmic barrier to zero through
second order while preserving its divergence at contact.

### 15.1 Scalar derivatives and regularity

For $0<d<\hat d$,
$$
b'(d)=-2(d-\hat d)\log(d/\hat d)-\frac{(d-\hat d)^2}{d},
$$
$$
b''(d)=-2\log(d/\hat d)-\frac{4(d-\hat d)}{d}
+\frac{(d-\hat d)^2}{d^2}.
$$
Both derivatives are zero for $d\ge\hat d$. At $d=\hat d$, the value and
first two derivatives match zero; at $d\downarrow0$, the value diverges.
On the feasible domain $\rho>r>0$, distance is smooth. With simple internal
spatial knots and $k_g\ge4$, $p$ is $C^2$ in the controls, so the sampled
collision energy is $C^2$ in all controls. The current $k_g=5$ satisfies this.
The transverse curvature in relative-position coordinates is $b'(d)/\rho<0$
inside the active band. Consequently the smooth collision energy is nonconvex;
its exact Hessian can be indefinite.

### 15.2 Derivatives with respect to all controls

For one pair and time, let $u,v$ be individual scalar controls of either agent.
Use $\sigma_A=1$, $\sigma_B=-1$. For $C\in\{A,B\}$,
$$
\frac{\partial\Delta_a}{\partial P^C_{ib}}
=\sigma_C\,\delta_{ab}N^g_{i,k_g}(g_C),\qquad
\frac{\partial\Delta_a}{\partial d^C_j}
=\sigma_C T_j\sum_i {N^g_{i,k_g}}'(g_C)P^C_{ia}.
$$
$$
\frac{\partial^2\Delta_a}{\partial P^C_{ib}\partial d^C_j}
=\sigma_C\delta_{ab}{N^g_{i,k_g}}'(g_C)T_j,\qquad
\frac{\partial^2\Delta_a}{\partial d^C_j\partial d^C_h}
=\sigma_C T_jT_h\sum_i {N^g_{i,k_g}}''(g_C)P^C_{ia}.
$$
Pure spatial second derivatives and mixed-agent second derivatives of
$\Delta_a$ are zero. Controls belonging to other agents have zero derivatives.
The energy gradient and Hessian follow explicitly:
$$
\boxed{\frac{\partial E_{\mathrm{pair}}}{\partial u}
=\sum_q\omega_q\sum_{A<B}\frac{b'(d)}{\rho}
\sum_{a\in\{x,y\}}\Delta_a\frac{\partial\Delta_a}{\partial u}.}
$$
$$
\boxed{\begin{aligned}
\frac{\partial^2 E_{\mathrm{pair}}}{\partial u\partial v}
=\sum_q\omega_q\sum_{A<B}\Bigg[&
\left(\frac{b''(d)}{\rho^2}-\frac{b'(d)}{\rho^3}\right)
\left(\sum_a\Delta_a\frac{\partial\Delta_a}{\partial u}\right)
\left(\sum_b\Delta_b\frac{\partial\Delta_b}{\partial v}\right)\\
&+\frac{b'(d)}{\rho}\sum_a\left(
\frac{\partial\Delta_a}{\partial u}\frac{\partial\Delta_a}{\partial v}
+\Delta_a\frac{\partial^2\Delta_a}{\partial u\partial v}\right)\Bigg].
\end{aligned}}
$$
The first term produces cross-agent Hessian entries, including when the
mixed-agent second derivatives of $\Delta_a$ vanish.

### 15.3 Feasible control step at each sampled time

Let the controls follow $c(\alpha)=c^0+\alpha\Delta c$. At a fixed $t_q$,
$g_A(\alpha)=g_A^0+\alpha\Delta g_A$. Then
$$
\partial_\alpha p_{Aa}=\sum_iN_i(g_A)\Delta P^A_{ia}
+\Delta g_A\sum_iN_i'(g_A)(P^{A,0}_{ia}+\alpha\Delta P^A_{ia}),
$$
$$
\partial_\alpha^2p_{Aa}=2\Delta g_A\sum_iN_i'(g_A)\Delta P^A_{ia}
+(\Delta g_A)^2\sum_iN_i''(g_A)(P^{A,0}_{ia}+\alpha\Delta P^A_{ia}).
$$
At each $t_q$, the parameter stays in
$[\min(g_A^0,g_A^1),\max(g_A^0,g_A^1)]$. For derivative order $r$, retain
the derivative controls whose basis support $[u_{i+r},u_{i+k_g}]$ intersects
this interval. Their convex hulls, at both control-step endpoints, bound the
derivatives throughout the step. They give
$\|\partial_\alpha p_A\|\le L_A$ and
$\|\partial_\alpha^2p_A\|\le K_A$ on the candidate step. For one pair,
$$
L=L_A+L_B,\quad K=K_A+K_B,\quad
 a=\frac{\sum_{b\in\{x,y\}}\Delta_b
(\partial_\alpha p_{Ab}-\partial_\alpha p_{Bb})}{\rho}.
$$
On its feasible component,
$$
d(\alpha+h)\ge d(\alpha)-Lh,\qquad
d(\alpha+h)\ge d(\alpha)+ah-\tfrac12Kh^2.
$$
For $K>0$, the positive quadratic root is
$$
h_* = \frac{a+\sqrt{a^2+2Kd}}{K}.
$$
For $K=0$, use $h_*=d/(-a)$ if $a<0$, and $h_*=\infty$ otherwise.
Advance by a strict fraction of $\min_{A<B,q}\max(d/L,h_*)$, with stationary
pairs imposing no restriction. Reevaluate along the control step. This checks
the nonlinear control-update path at the energy's fixed physical-time samples.

For either coordinate $a$, the entire swept position lies in
$[p_{Aa}(0)-L_A,p_{Aa}(0)+L_A]$. A pair whose swept intervals are separated
by more than $r$ in either coordinate cannot contact during this step and can
be excluded from the step calculation.

## 16. Group attraction with individual time windows

For each group $m$, let $\mathcal P_m$ contain its unordered agent pairs once.
Choose fixed times $t_{mq}\in[t_a^m,t_b^m]\subseteq[0,t_1]$ and positive
trapezoidal weights $\omega_{mq}$. For $R>0$,
$$
\rho_{ABmq}=\sqrt{\sum_{a\in\{x,y\}}(p_{Aa}(t_{mq})-p_{Ba}(t_{mq}))^2},\qquad
\boxed{E_{\mathrm{attr}}=\sum_m\sum_q\omega_{mq}\sum_{(A,B)\in\mathcal P_m}\phi(\rho_{ABmq}),}
$$
$$
\boxed{\phi(\rho)=\begin{cases}0,&\rho\le R,\\(\rho-R)^3/3,&\rho>R.\end{cases}}
$$
Each group specifies its agent indices and time window. $R=2$ m;
time samples have spacing at most $0.025$ s within each window, including both endpoints.
Groups and times remain fixed throughout optimization. The
attraction weight multiplies the entire expression. Collision retains its
separate minimum separation. Attraction is a soft penalty; it adds no CCD test.

### 16.1 Scalar derivatives and $C^2$ regularity

$$
\phi'(\rho)=\begin{cases}0,&\rho\le R,\\(\rho-R)^2,&\rho>R,\end{cases}\qquad
\phi''(\rho)=\begin{cases}0,&\rho\le R,\\2(\rho-R),&\rho>R.\end{cases}
$$
Value, first derivative and second derivative match zero at $R$. The energy is
constant on $\rho<R$, including coincident positions. Thus it is $C^2$ in
positions everywhere. With fixed knots and $k_g\ge4$, it is $C^2$ in all controls.
Its Hessian in positions is positive semidefinite; composition with the temporal
controls can produce an indefinite control Hessian.

### 16.2 First and second derivatives in individual controls

At a group sample $t=t_{mq}$, write $\Delta_a=p_{Aa}(t)-p_{Ba}(t)$ and $\sigma_A=1$, $\sigma_B=-1$.
For $C\in\{A,B\}$, $T_j(t)=N^d_{j,4}(t/t_1)$ and $g_C=\sum_j T_jd^C_j$,
$$
\frac{\partial\Delta_a}{\partial P^C_{ib}}=\sigma_C\delta_{ab}N^g_{i,k_g}(g_C),\qquad
\frac{\partial\Delta_a}{\partial d^C_j}=\sigma_C T_j\sum_i {N^g_{i,k_g}}'(g_C)P^C_{ia},
$$
$$
\frac{\partial^2\Delta_a}{\partial P^C_{ib}\partial d^C_j}
=\sigma_C\delta_{ab}{N^g_{i,k_g}}'(g_C)T_j,\qquad
\frac{\partial^2\Delta_a}{\partial d^C_j\partial d^C_h}
=\sigma_C T_jT_h\sum_i {N^g_{i,k_g}}''(g_C)P^C_{ia}.
$$
Pure spatial and mixed-agent second derivatives of $\Delta_a$ vanish.
For scalar controls $u,v$, summing only active pairs with $\rho>R$,
$$
\boxed{\frac{\partial E_{\mathrm{attr}}}{\partial u}
=\sum_m\sum_q\omega_{mq}\sum_{\substack{(A,B)\in\mathcal P_m\\\rho>R}}
\frac{(\rho-R)^2}{\rho}\sum_a\Delta_a\frac{\partial\Delta_a}{\partial u}.}
$$
$$
\boxed{\begin{aligned}
\frac{\partial^2 E_{\mathrm{attr}}}{\partial u\partial v}
=\sum_m\sum_q\omega_{mq}\sum_{\substack{(A,B)\in\mathcal P_m\\\rho>R}}\Bigg[
&\left(\frac{2(\rho-R)}{\rho^2}-\frac{(\rho-R)^2}{\rho^3}\right)
\left(\sum_a\Delta_a\frac{\partial\Delta_a}{\partial u}\right)
\left(\sum_b\Delta_b\frac{\partial\Delta_b}{\partial v}\right)\\
&+\frac{(\rho-R)^2}{\rho}\sum_a\left(
\frac{\partial\Delta_a}{\partial u}\frac{\partial\Delta_a}{\partial v}
+\Delta_a\frac{\partial^2\Delta_a}{\partial u\partial v}\right)\Bigg].
\end{aligned}}
$$
Inactive pairs contribute exactly zero to the value, gradient and Hessian.
