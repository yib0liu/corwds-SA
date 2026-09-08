# corwds-SA Trajectory Optimization: Full Mathematical Derivation of the Objective (Energy)

> Every formula here is strictly matched to the implementation under `math/`; nothing is invented.
> Main sources:
> - Numerical energy / gradient / Hessian: `grad_hess.py` (symbols match `loss.py` one-to-one)
> - Reparameterization (curve definitions): `trajectory.py`, `bspline.py`
> - Initialization & feasibility: `traj_init.py`
> - Config constants: `config.yml`
> - Solve flow (3-round Newton): `optimizer5.py`
>
> Code defaults: `reparam: spline`, `cd_box_mode: clog`, `cd_mono_mode: xdot`, `backend: cpp`.

---

## 0. Overall Objective and Degrees of Freedom

For $N$ agents, each agent $a$'s trajectory is parameterized by two sets of control points:

- Spatial control points $c_g^{(a)} \in \mathbb{R}^{n_a\times 2}$, flattened into a $2n_a$-dim vector (each control point $(x_i,y_i)$ is two adjacent scalars);
- Temporal reparam control points $c_d^{(a)} \in \mathbb{R}^{n_{da}}$ (a scalar sequence).

The global DOF vector is concatenated agent by agent:

$$
x = \big[\;c_g^{(1)},\,c_d^{(1)},\,c_g^{(2)},\,c_d^{(2)},\,\dots,\,c_g^{(N)},\,c_d^{(N)}\;\big]\in\mathbb{R}^{D}.
$$

**Total energy** is a weighted sum of terms (weight array `weights = [w_0,\dots,w_7]`):

$$
E(x)=\sum_{i=0}^{7} w_i\,E_i(x)
$$

| idx | term | code function | scope |
|---|---|---|---|
| 0 | velocity (soft speed box) | `energy_velocity` | per agent, over $t$ |
| 1 | length (chord / arc length) | `energy_length` | per agent, over $s$ |
| 2 | target (end-point attraction) | `energy_target` | per agent, only at end $s=1$ |
| 3 | wall (obstacle-avoidance barrier) | `energy_wall` | per agent, over $s$ |
| 4 | collision (mutual-collision barrier) | `energy_collision` | all agent pairs (clique) |
| 5 | attraction (soft attraction) | `energy_attraction` | only groups inside `attraction_constraints` |
| 6 | c_d box (interval barrier) | `energy_cd_penalty` (box part) | per agent, over $c_d^{(a)}[j\ge1]$ |
| 7 | monotonicity (time monotone) | `energy_cd_penalty` (softplus) / `energy_xdot_mono` | per agent, over $t$ |

Default `weights = [1,1,1,1,1,1,1,1]` (`config.yml`).

**Pinned (fixed) DOFs** (`optimizer5._pin_mask`): for each agent, the start of $c_g^{(a)}$ (first 2 scalars) and $c_d^{(a)}[0]$ are fixed. I.e. the start position and the "initial time $x(0)=0$" are immovable; the end $c_g^{(a)}[-1]$ is free (pulled toward $p^*$ by the target term, but the agent's `end` is only a target, not hard-pinned).

---

## 1. Reparameterization

### 1.1 Spatial curve $\gamma(s)$

`SpatialCurve` (`trajectory.py`): an open clamped B-spline of order $k$ (default $k=3$, i.e. degree 2 / geometric $C^{k-2}=C^1$; the code uses `basis_ders` with $k=3$, so the actual polynomial degree is $p=k-1=2$).

### 1.0 B-spline structure: knot vector and basis functions (control points ↔ spans)

The knot vector is built by `bspline.make_open_uniform_knots(n, k)` (length $n+k$, where $n=$ number of control points, $k=$ order). The code:

```python
U = zeros(n+k); U[n:] = 1.0
inner = n - k
if inner > 0:
    U[k : k+inner] = linspace(0,1, inner+2)[1:-1]
```

That is: the first $k$ knots are identically 0 (clamped / end multiplicity $k$), the last $k$ are identically 1, and the middle `inner = n-k` interior knots are uniform points in $(0,1)$. In closed form:

$$U=\big[\,\underbrace{0,\dots,0}_{k\text{ times}},\;\underbrace{\tfrac{1}{n-k+1},\tfrac{2}{n-k+1},\dots,\tfrac{n-k}{n-k+1}}_{n-k\text{ times}},\;\underbrace{1,\dots,1}_{k\text{ times}}\,\big]\in\mathbb{R}^{n+k}.$$

**Number of spans (polynomial segments) = number of control points − k + 1**, i.e. the relation in `utils.n_spans2n_cp` / `n_cp2n_spans`:

$$n_{\rm span}=n-k+1\quad\Longleftrightarrow\quad n=n_{\rm span}+k-1.$$

This is exactly what explains $n_a=n_{\rm span}+k-1$ and $n_{da}=n_{\rm span}^{\rm(cd)}+k-1$ in §3.0(c)(d). E.g. $k=3$, $n_{\rm span}=10$ ⇒ $n=12$ control points, 11 quadratic B-spline segments.

**Basis functions** $N_{i,k}(u)$ ($i=0,\dots,n-1$) are defined by the Cox–de Boor recursion (`_basis_funs_ders_local_torch`, Algorithm A2.1/A2.3); they depend only on the knot vector $U$ and the order $k$, **not on the control points**. Key properties:

- On a knot interval $[U_\ell,U_{\ell+1})$ only the locally supported $k$ basis functions are non-zero (`_find_span` locates the span);
- At interior knots they are $C^{k-2}$ continuous ($=C^{p-1}$, where $p=k-1$ is the polynomial degree); default $k=3$ ⇒ quadratic spline, $C^1$ continuous internally, satisfying the trajectory $C^2$ (acceleration) requirement;
- The 1st/2nd/3rd derivatives w.r.t. parameter $u$, $N'_{i,k},N''_{i,k},N'''_{i,k}$, are given by the same recursion (`bspline_basis_ders_batch` outputs `max_deriv+1` rows), corresponding to $\gamma_s,\gamma_{ss},\gamma_{sss}$ in §1.1.

Because the basis functions do not depend on $c_g$, the spatial curve $\gamma(s)=\sum_i N_{i,k}(s)P_i$ is linear in $P_i=c_g$ (Jacobian in §1.1). The temporal reparam $x(t)=\sum_j N_{j,k}(t/T)u_j$ is analogous, only swapping the knot vector (same $n_{da},k$) and replacing the control points with $c_d$.

$$
\gamma(s)=\sum_{i=0}^{n_a-1} N_{i,k}(s)\,P_i,\qquad P_i=(c_g^{(a)})_{i,\cdot}\in\mathbb{R}^2,
$$

where $N_{i,k}$ are the (clamped uniform) B-spline basis functions (`bspline.py: bspline_basis_ders_batch`, Algorithm A2.1/A2.3), with domain $s\in[0,1]$. The basis functions depend only on the knot vector and $k$, **not on $c_g$**, hence $\gamma$ is linear in $c_g$:

$$
\frac{\partial \gamma(s)}{\partial c_g}
:= \big[N_{0,k}(s)\,I_2,\; N_{1,k}(s)\,I_2,\;\dots\big]\in\mathbb{R}^{2\times (2n_a)},
$$

i.e. $\partial\gamma_d/\partial P_{i,\delta}=N_{i,k}(s)\,\delta_{d,\delta}$ (`SpatialCurve.dgamma_dcg_batch`).

Derivatives of various orders:

$$
\gamma_s(s)=\frac{\partial\gamma}{\partial s}=\sum_i N'_{i,k}(s)\,P_i,\qquad
\gamma_{ss}(s)=\sum_i N''_{i,k}(s)\,P_i,\qquad
\gamma_{sss}(s)=\sum_i N'''_{i,k}(s)\,P_i.
$$

### 1.2 Temporal reparam $x(t)$ (how the curve parameter advances with real time)

`TemporalReparam`: another open clamped B-spline mapping real time $t\in[0,T]$ to the curve parameter $s=x(t)\in[0,1]$:

$$
x(t)=\sum_{j=0}^{n_{da}-1} N_{j,k}\!\!\left(\frac{t}{T}\right)\,u_j,\qquad u_j=(c_d^{(a)})_j,
$$

$$
\dot x(t)=\frac{1}{T}\sum_{j=0}^{n_{da}-1} N'_{j,k}\!\!\left(\frac{t}{T}\right)\,u_j.
$$

Note $x(t)$ is linear in $c_d$, so $\partial x/\partial c_d = \big[N_{0,k}(t/T),\dots,N_{n_{da}-1,k}(t/T)\big]\in\mathbb{R}^{n_{da}}$ (`TemporalReparam.dx_dcd`), and $\partial^2 x/\partial c_d^2=0$.

### 1.3 World-coordinate trajectory $p(t)$ and its derivatives (the key composite map)

$$
p(t)=\gamma\big(x(t)\big)\in\mathbb{R}^2,
$$

$$
\dot p(t)=\gamma_s\big(x(t)\big)\,\dot x(t)\in\mathbb{R}^2
\qquad\text{(chain rule: }\dot p=\frac{\partial\gamma}{\partial s}\frac{\partial s}{\partial t}\text{)}.
$$

Jacobians w.r.t. control points (implemented in `Trajectory.dp_dcg` / `dp_dcd`):

$$
\frac{\partial p(t)}{\partial c_g}=\frac{\partial\gamma}{\partial c_g}\Big|_{s=x(t)},\qquad
\frac{\partial p(t)}{\partial c_d}=\gamma_s\big(x(t)\big)\otimes\frac{\partial x(t)}{\partial c_d}
:= \gamma_s\big(x(t)\big)\;\big[N_{0}(t/T),\dots,N_{n_{da}-1}(t/T)\big].
$$

Denote the speed scalar (used by the velocity energy) $v(t)=\|\dot p(t)\|$.

---

## 2. Formulas for each energy term

Notation: trapezoidal quadrature weights `quad_weights` (endpoint half-weight); length/wall use their own interior sample counts (`len_n_samples=300`, `wall_n_samples=300`).

### 2.0 Velocity soft-box (idx 0)

$$
E_{\rm vel}=\sum_{i} w_i\Big[\big(\tfrac{\operatorname{softplus}(\beta_{\rm vel}(v_{\min}-v_i))}{\beta_{\rm vel}}\big)^2
+\big(\tfrac{\operatorname{softplus}(\beta_{\rm vel}(v_i-v_{\max}))}{\beta_{\rm vel}}\big)^2\Big],
\qquad v_i=\|\dot p(t_i)\|.
$$

- $\operatorname{softplus}(z)=\log(1+e^z)$, so $h(z)=(\operatorname{softplus}(\beta z)/\beta)^2$ is 0 in the feasible region ($v\in[v_{\min},v_{\max}]$) and grows as a soft square outside it.
- Parameters: `v_min=-0.1, v_max=2.1, vel_beta=100.0` (`config.yml`).
- Quadrature grid $t$: by default `viz_n_t=40` uniform nodes (`Problem.t`).
- Derivative w.r.t. speed: $\partial h_{\rm vel}/\partial v$ and $\partial^2 h_{\rm vel}/\partial v^2$ are in `grad_hess._vel_box_d1_d2`; then via $\partial v/\partial c_g,\partial v/\partial c_d$ (`grad_hess._velocity_node_speed`) a two-factor chain rule yields grad/Hess (implemented in `grad_velocity`/`hess_velocity`).

### 2.1 Length (idx 1)

$$
E_{\rm len}=\sum_{m} \big\|\gamma(s_{m+1})-\gamma(s_m)\big\|^2,\qquad s_m\text{ are 300 uniform nodes}.
$$

This is a Riemann approximation (sum of squared chord lengths) of the arc length $\int_0^1\|\gamma_s(s)\|^2ds$ (under a quadratic B-spline this is a quadratic function; analytic grad/Hess in `grad_length`/`hess_length`):

$$
\frac{\partial E_{\rm len}}{\partial c_g}=2\!\sum_m J_{m}^\top(\gamma_{m+1}-\gamma_m),\quad
\frac{\partial^2 E_{\rm len}}{\partial c_g^2}=2\!\sum_m J_m^\top J_m,\quad
J_m=\frac{\partial(\gamma_{m+1}-\gamma_m)}{\partial c_g}.
$$

Depends only on $c_g$ (the $c_d$ block is zero).

### 2.2 End-point target (idx 2)

$$
E_{\rm tgt}=\big\|\gamma(1)-p^*\big\|^2,
$$

where $p^*$ is the agent's `end`. Gradient/Hess (quadratic form):

$$
\frac{\partial E_{\rm tgt}}{\partial c_g}=2\,J^\top(\gamma(1)-p^*),\quad
\frac{\partial^2 E_{\rm tgt}}{\partial c_g^2}=2\,J^\top J,\quad
J=\frac{\partial\gamma(1)}{\partial c_g}.
$$

Depends only on $c_g$.

### 2.3 Obstacle-avoidance wall (idx 3, clog barrier)

Let the SDF distance field be $d(\cdot)$ (`grid_sdf.AnalyticSDF.distance`/`.grad`/`.hess`), and the clearance $\xi(s)=d(\gamma(s))-d_{\rm wall}$:

$$
E_{\rm wall}=\frac{1}{M}\sum_{m=1}^{M}\operatorname{clog}\!\big(\xi(s_m),\,x_0\big),
\qquad d_{\rm wall}=0.4,\;x_0={\rm wall\_}x_0=0.06.
$$

**clog barrier function** (`grad_hess.clog`, consistent with `loss.py`):

$$
\operatorname{clog}(x;x_0)=
\begin{cases}
-\dfrac{(x-x_0)^2}{x}\,\log\dfrac{x}{x_0}, & 0<x\le x_0,\\[6pt]
1\times10^{9}, & x\le 0,\\[6pt]
0, & x>x_0.
\end{cases}
$$

First/second derivatives (`_clog_bowl_derivs`):

$$
\frac{\partial\operatorname{clog}}{\partial x}
:=\frac{(x-x_0)\big((x-x_0)(\log\tfrac{x}{x_0}-1)-2x\log\tfrac{x}{x_0}\big)}{x^2},\qquad
\frac{\partial^2\operatorname{clog}}{\partial x^2}
:=\frac{-x^2-2x x_0+3x_0^2-2x_0^2\log\tfrac{x}{x_0}}{x^3}.
$$

Gradient/Hessian are composed via $\partial\xi/\partial c_g=\big((\partial d/\partial\gamma)\,J\big)$ (`grad_wall`/`hess_wall`). Sample points `_wall_nodes` are densified inside each B-spline span (`wall_n_samples=300`). Depends only on $c_g$.

### 2.4 Mutual collision (idx 4, clog barrier, fully-connected clique)

For all agent pairs $(k,l)$ ($k<l$, i.e. `coll_groups=[[0..N-1]]` full clique):

$$
E_{\rm coll}=\sum_{k<l}\sum_i w_i\,h_{\rm coll}\!\big(d^2_{kl}(t_i),\,\tau\big),
\qquad d^2_{kl}(t)=\|p_k(t)-p_l(t)\|^2,\quad \tau={\rm coll\_tau}=0.3.
$$

Collision barrier (note the clog is taken at $\sqrt{d^2}-2\tau$, since each agent carries radius $\tau$ and contact occurs at center distance $2\tau$):

$$
h_{\rm coll}(q,\tau)=\operatorname{clog}\!\big(\sqrt{q}-2\tau,\;x_0^{\rm coll}\big),
\qquad x_0^{\rm coll}={\rm coll\_}x_0=0.06.
$$

Derivatives w.r.t. $q=d^2$ (`_clog_coll_chain`): let $d=\sqrt{q},\;u=d-2\tau$,

$$
\frac{\partial h_{\rm coll}}{\partial q}=\frac{f'(u)}{2d},\qquad
\frac{\partial^2 h_{\rm coll}}{\partial q^2}=\frac{f''(u)}{4d^2}-\frac{f'(u)}{4d^3},
$$

where $f=\operatorname{clog}(\cdot,x_0^{\rm coll})$.

Derivative of squared distance w.r.t. position (analytic, matches `d2kl_dp*` in code):

$$
\frac{\partial d^2_{kl}}{\partial p_k}=2(p_k-p_l),\quad
\frac{\partial^2 d^2_{kl}}{\partial p_k^2}=2I,\quad
\frac{\partial^2 d^2_{kl}}{\partial p_l\partial p_k}=-2I.
$$

Single-agent gradient block (agent $k$'s view, agent $l$ treated as a frozen partner):

$$
\frac{\partial E_{\rm coll}}{\partial c_g^{(k)}}=\sum_i w_i\,\frac{\partial h_{\rm coll}}{\partial q}\,
\frac{\partial d^2_{kl}}{\partial p_k}\cdot\frac{\partial p_k(t_i)}{\partial c_g^{(k)}},\qquad
\frac{\partial E_{\rm coll}}{\partial c_d^{(k)}}=\sum_i w_i\,\frac{\partial h_{\rm coll}}{\partial q}\,
\frac{\partial d^2_{kl}}{\partial p_k}\cdot\frac{\partial p_k(t_i)}{\partial c_d^{(k)}}.
$$

Single-agent Hessian block (`hess_collision_pair`, consistent with `loss.py`'s `mutual_hess_blocks`):

$$
\frac{\partial^2 E_{\rm coll}}{\partial c_g^{(k)2}}
:=\sum_i w_i\!\left[
h_2\,\big(J_{g,k}^\top d^2_{kl}\big)\big(d^2_{kl\top}J_{g,k}\big)
+h_1\,J_{g,k}^\top(2I)J_{g,k}
\right],
$$

$$
\frac{\partial^2 E_{\rm coll}}{\partial c_d^{(k)2}}
:=\sum_i w_i\!\left[
h_2\,(J_{d,k}^\top d^2_{kl})(d^2_{kl\top}J_{d,k})
+h_1\,J_{d,k}^\top(2I)J_{d,k}
+h_1\,(\dot\gamma_{ss}\!\cdot d^2_{kl})\,\dot x_d\dot x_d^\top
\right],
$$

where $h_1=\partial h_{\rm coll}/\partial q,\;h_2=\partial^2 h_{\rm coll}/\partial q^2$, $J_{g,k}=\partial p_k/\partial c_g^{(k)}$, $J_{d,k}=\partial p_k/\partial c_d^{(k)}$, $\dot x_d=\partial x/\partial c_d$ (see §1.3). The cross-Hessian block (between agents $k,l$, `hess_collision_cross_pair`) is likewise composed from $h_1,h_2$ and $\partial^2 d^2_{kl}/\partial p_l\partial p_k=-2I$:

$$
\frac{\partial^2 E_{\rm coll}}{\partial c_g^{(l)}\partial c_g^{(k)}}
:=\sum_i w_i\!\left[
h_2\,(J_{g,l}^\top d^2_{kl})(d^2_{kl\top}J_{g,k})
+h_1\,J_{g,l}^\top(-2I)J_{g,k}
\right],
$$

The remaining blocks (cd×cg, cd×cd cross) are fully analogous (`loss.py: mutual_hess_blocks`).

Quadrature grid `t_coll`: collision-specific time nodes; `coll_nodes` are uniformly sampled over $[0,{\rm coll\_horizon}]$ with `coll_n_t` points (`coll_horizon=10`; currently `coll_n_t` is temporarily pinned to 120 by `traj_init.coll_n_t`, see code comments TEMP A/B).

### 2.5 Attraction (idx 5, softplus soft term)

**Note**: attraction and "shared end-point" are two independent concepts. Attraction is the grouping explicitly given by the `attraction_constraints` field in the JSON; a shared end-point means several agents have identical `end` coordinates (handled by the target term) and is unrelated to attraction.

Each constraint `([ids], [t0,t1])` (`parse_attraction_item`) sums over pairs within the group and integrates over the time window $[t_0,t_1]$ (`attr_n_t` nodes, default `viz_n_t=40`):

$$
E_{\rm attr}=\sum_{([{\rm ids}],t_0,t_1)}\sum_{k<l\in{\rm ids}}\sum_i w_i\,h_{\rm attr}\!\big(d^2_{kl}(t_i),\,\sigma\big),
$$

$$
h_{\rm attr}(q,\sigma)=\frac{\operatorname{softplus}\!\big(\beta_{\rm pair}(q-\sigma^2)\big)}{\beta_{\rm pair}},
\qquad \sigma={\rm attr\_sigma}=1.2,\;\beta_{\rm pair}={\rm pair\_beta}=25.0.
$$

Derivatives (`grad_hess.dh_attr_dd2`/`d2h_attr_dd2`):

$$
\frac{\partial h_{\rm attr}}{\partial q}=\sigma\big(\beta_{\rm pair}(q-\sigma^2)\big)
:=\frac{1}{1+e^{-\beta_{\rm pair}(q-\sigma^2)}},\qquad
\frac{\partial^2 h_{\rm attr}}{\partial q^2}=\beta_{\rm pair}\,\sigma(\cdot)(1-\sigma(\cdot)).
$$

The gradient/Hessian structure is **identical** to collision, only $h_{\rm coll}$ (clog, with $\tau=2r_a$) is replaced by $h_{\rm attr}$ (softplus, with $\sigma$); a cross block is non-zero only when $k,l$ belong to the same constraint (`loss.py: \mathcal N_{\rm attr}(k)$). I.e.: it penalizes when $d^2_{kl}>\sigma^2$ (pulling same-group agents together until the target separation $\sigma$), and is 0 when $d^2_{kl}\le\sigma^2$.

### 2.6 $c_d$ interval box (idx 6, clog barrier)

Only the free temporal control points $c_d^{(a)}[j]$ ($j\ge 1$; $c_d[0]$ is fixed and excluded):

- With `cd_box_mode: clog` (default):
  $$
  E_{\rm box}=w_6\sum_{j\ge1}\Big[\operatorname{clog}(c_d[j],\,x_0^{\rm box})+\operatorname{clog}(1-c_d[j],\,x_0^{\rm box})\Big],
  \qquad x_0^{\rm box}={\rm cd\_box\_}x_0=10^{-4}.
  $$
  It is affine in $c_d$, so the line search can compute the max step size in closed form (`optimizer5._cd_box_alpha_cap`).
- With `softplus` mode: `E_box = w_6 Σ[softplus(-c_d[j])² + softplus(c_d[j]-1)²]`.

Hessian is diagonal (only at $j\ge1$, `hess_cd_penalty`).

### 2.7 Time monotonicity mono (idx 7)

`cd_mono_mode: xdot` (default): constrains $\dot x(t)\ge0$ directly on the velocity reparam, to avoid backward motion:

$$
E_{\rm mono}=w_7\sum_i w_i\,\operatorname{relu}(-u_i)^2,\qquad u_i=T\,\dot x(t_i)=N_1(t_i/T)\,c_d,
$$

Active set where `u_i < -cd_mono_xdot_eps` (`cd_mono_xdot_eps=1e-9`). Since $u$ is **linear** in $c_d$ ($J=\partial u/\partial c_d=N_1$ is constant), it is exactly quadratic on the active set, with a constant PSD Hessian:

$$
\frac{\partial E_{\rm mono}}{\partial c_d}=-2\sum_i w_i\,\operatorname{relu}(-u_i)\,J_i,\qquad
\frac{\partial^2 E_{\rm mono}}{\partial c_d^2}=2\,J^\top\operatorname{diag}(w_i\cdot\mathbb 1_{\rm active})\,J.
$$

(The legacy `softplus`/`c2hinge` modes switch to penalizing $z=c_d[j]-c_d[j+1]$, see `energy_cd_penalty`.)

---

## 3. Initialization flow (from start/end to $c_g,c_d$)

`traj_init.py` (`init_feasible_from_start_end` is the entry point). Below, §3.0 first rigorously states which parameters determine the control-point **count** (the part you flagged as missing), then gives the construction step by step.

### 3.0 How the control-point count is determined (starting from waypoints)

The whole chain: `start`/`end` → A\* polyline `waypoints` → polyline chord length → round to integer by spacing → control-point count. This involves **two independent sampling-density hyperparameters**:

- `wp_seg` (default 5.0 m): controls the density of A\* **waypoints**;
- `cp_spacing_cg_m` (default 4.0 m) / `cp_spacing_cd_m` (default 4.0 m): control the density of **spatial / temporal control points** respectively.

All three only set the "discretization resolution"; downstream (gradient/Hessian construction) does **not differentiate through them** (`init_from_waypoints` comment).

**(a) A\* waypoints (`plan_waypoints`, param `wp_seg`).** For each agent, run A\* on the static occupancy grid `map_plan` to get a polyline

$$W^{(a)}=[w_0,w_1,\dots,w_{n_{\rm wp}-1}]\in\mathbb{R}^{n_{\rm wp}\times2},\qquad w_0={\rm start},\;w_{n_{\rm wp}-1}={\rm end}.$$

`wp_seg` is the longest polyline segment A\* is allowed; i.e. the Euclidean step between adjacent waypoints is bounded by $\lesssim{\rm wp\_seg}$ (approximately equi-spaced sampling at grid resolution). Hence the number of waypoints is jointly determined by path geometry and `wp_seg`:

$$n_{\rm wp}^{(a)}\approx 1+\Big\lceil L_{\rm path}^{(a)}/{\rm wp\_seg}\Big\rceil,$$

where $L_{\rm path}^{(a)}$ is the total A\* polyline length (its exact chord length is used below to size the control points). Smaller `wp_seg` ⇒ denser waypoints ⇒ higher A\* corner fidelity, but the subsequent $c_g$ spacing must be finer to吸附 (snap) these corners (see note in (c)).

**(b) Polyline chord length.** Each segment length $l_m=\|w_{m+1}-w_m\|_2$ ($m=0,\dots,n_{\rm wp}-2$), so

$$L_{\rm poly}^{(a)}=\sum_{m=0}^{n_{\rm wp}-2} l_m,$$

which is exactly the quantity that sizes both $n_a$ of $c_g^{(a)}\in\mathbb{R}^{n_a\times2}$ and $n_{da}$ of $c_d^{(a)}\in\mathbb{R}^{n_{da}}$ in §0 (`init_from_waypoints: L_poly = (wp[1:]-wp[:-1]).norm(...).sum()`).

**(c) Spatial control-point count $n_a$ (`init_spatial_cg` + `utils.n_spans2n_cp`).** An open clamped B-spline satisfies $n_{\rm cp}=n_{\rm span}+k-1$ ($k=3$, see `bspline.py` header):

$$n_{\rm span}^{(a)}=\max\!\big(1,\ {\rm round}(L_{\rm poly}^{(a)}/{\rm cp\_spacing\_cg\_m})\big),\qquad n_a=n_{\rm span}^{(a)}+k-1.$$

`cp_spacing_cg_m=4.0` (m). **Key constraint** (`config.yml` comment + `init_spatial_cg` doc): `cp_spacing_cg_m` must be **smaller** than `wp_seg`. Because `init_spatial_cg` snaps each interior waypoint to the "nearest control point" (`argmin over s_cp`), if control points are sparser than waypoints, multiple waypoints collapse onto the same control point and early small corners are silently overwritten by later ones, so the curve no longer hugs the A\* corners. The default 4.0 < 5.0 satisfies this constraint.

**(d) Temporal control-point count $n_{da}$ (`init_temporal_cd` + `utils.n_spans2n_cp`).** Spatial and temporal resolution are determined **independently**; time uses its own spacing:

$$n_{\rm span}^{\rm(cd)}=\max\!\big(1,\ {\rm round}(L_{\rm poly}^{(a)}/{\rm cp\_spacing\_cd\_m})\big),\qquad n_{da}=n_{\rm span}^{\rm(cd)}+k-1,$$

`cp_spacing_cd_m=4.0` (m). Tweaking the temporal spacing alone (fewer $c_d$ ⇒ fewer temporal DOFs) makes the speed profile coarser, while the path keeps using `cp_spacing_cg_m` fine enough to hug the A\* corners — this is exactly the meaning of "spatiotemporal decoupling".

> **Summary**: $n_a$, $n_{da}$ are both obtained by rounding the same ruler (polyline chord length) by their respective `cp_spacing` and then `+k-1`; $n_{\rm wp}$ is determined by A\* under `wp_seg`. All three are discretization hyperparameters; the optimization variables are $c_g\in\mathbb{R}^{n_a\times2}$, $c_d\in\mathbb{R}^{n_{da}}$, whose **dimensions** are fixed by the above formulas, but the optimization itself only runs Newton on the control-point values at the given dimension.

1. **A\* waypoints** `plan_waypoints`: see §3.0(a); for each agent compute the A\* polyline on the static occupancy grid (`map_plan`), with `wp_seg=5.0` as the segment length (controls waypoint density).
2. **Spatial control points $c_g$** `init_spatial_cg` (count see §3.0(c)):
   - Resample uniformly along the polyline by cumulative chord length to get $c_g$ ($n_a$ points, `resample_polyline`); pin $c_g[0]={\rm start},\;c_g[-1]={\rm end}$; snap interior waypoints to the nearest control point (so the curve hugs A\* corners).
3. **Temporal control points $c_d$** `init_temporal_cd` (count see §3.0(d)):
   - From the spatial-curve arc-length table $S(s)=\int_0^s\|\gamma_s\|\,ds$ (800-point sampling) invert $s=S^{-1}(d)$; set constant physical speed $v_{\rm ref}=1.0$ so the "distance traveled" $d=v_{\rm ref}t$, giving the target curve parameter $x_{\rm target}(t)=S^{-1}(v_{\rm ref}t)$, and append a plateau at the end (plateau $P=1-10^{-3}$, agent stops at the target).
   - Solve $N\,c_d=x_{\rm target}$ at collocation points (endpoints + Greville nodes $U[i+1:i+k]$ averaged) using the collocation matrix $N$ (B-spline basis), then clamp to $[10^{-6},\,1-10^{-3}]$ to keep $c_d\in(0,1)$ and inside the box barrier.
4. **Feasibility check** `feasibility`: only the clog-barrier constraints must be strictly inside the feasible region initially —
   - collision: $d_{kl}>2\tau$ (any $k,l$ over `t_coll`);
   - wall: $d(\gamma(s))>d_{\rm wall}$ (200 $s$ samples);
   - box (clog mode only): $0<c_d[j]<1\;(j\ge1)$.
   - If any fails, `repair` (only rescaling $c_d$ or bulging $c_g$, **never moving start/end**) until feasible.
5. **Output** $(c_g^{(a)},c_d^{(a)})_{a=1..N}$ as the solver initial value $x_0$; the feasibility certificate relies on a set of CONFIG keys (`cert_config`), and CONFIG drift warns at load (`print_cert_drift`).

---

## 4. Solve flow (3-round Newton, `optimizer5.optimize`)

- **Round 1 solo**: free one agent at a time, freezing the rest as static obstacles (keep `w_coll`, otherwise they would interpenetrate); attraction participates depending on `solo_attraction`. One PardisoLDLT-Newton per agent, tolerance `tol_solo=1e-6`, cap `max_iter_solo=100`.
- **Round 2 block**: partition by the collision coupling graph (default `freeze_block_mode: coupling`, per-block DOF cap `freeze_max_block_dof=255`), each block gets its own Newton (`max_iter_block=1000`); block-parallelism via coloring can be disabled (currently `block_parallel_enable:false`). Absorbs intra-block residuals.
- **Round 3 full**: free all agents simultaneously, one global Newton (`max_iter_full=4000`, `tol_full=1e-6`), pushing the coupling residual left by Round 2's block cuts down to machine precision.

Line search uses RobustArmijo + CCD step limiting (`max_step_size`): wall/collision use sampled bisection to ensure we never step into the clog $10^9$ dead-zone; $c_d$ box uses the closed-form max step (affine) as a seed. Newton optionally uses PSD regularization (`newton_reg_weight_min`, etc.).

---

## 5. Key clarifications (avoiding misnomers from earlier discussion)

- **"Shared end-point" ≠ `attraction_constraints`**: a shared end-point means multiple agents have the same `end`, each pulled to the same $p^*$ by the target term (idx 2); `attraction_constraints` is an independent grouped soft-attraction term (idx 5). The two can coexist or be independent.
- **Attraction is not "something I injected into the JSON"**: every init JSON carries its own `attraction_constraints` field (generated by `agent_init.py`/`gen_bench` from proximity grouping); it is an intrinsic field of the data, not externally imposed.
- The velocity/length/end/wall/collision terms all exist independently without attraction; small-scale problems without attraction solve fast, while small-scale problems *with* attraction slow down markedly due to stronger conflicts (at larger scale the collision term dominates and the attraction fraction shrinks, as measured).

---

## 6. Correspondence with the symbolic document

`loss.py` uses sympy to render the above formulas into LaTeX (`python loss.py`); its Notation / Velocity / Length / Target / Wall / Collision / Attraction sections are the symbolic version of §1–§2 here. This document additionally fills in: **the actual config constants the code uses, the quadrature grids, initialization and pinned DOFs, and the 3-round solve structure** — parts that `loss.py` does not write out.
