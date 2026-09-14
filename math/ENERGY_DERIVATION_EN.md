# corwds-SA Trajectory Optimization: Full Mathematical Derivation of the Objective (Energy)

> Main sources:
> - Numerical energy / gradient / Hessian: `grad_hess.py` (Python reference) and
>   `cpp/grad_hess_core.cpp` (the backend that actually runs when `backend: cpp`)
> - Reparameterization (curve definitions): `trajectory.py`, `bspline.py`
> - Initialization & feasibility: `traj_init.py`
> - Config constants: `config.yml`
> - Solve flow (3-round Newton): `optimizer5.py`
>
> `math/loss.py` is a **SymPy print script**: it renders LaTeX fragments for the symbols above
> and writes no file. It is a reference for the algebra, NOT the generator of this document
> (there is no md→pdf build script in the repository; `ENERGY_DERIVATION_EN.pdf` is produced
> offline from this Markdown).

## 0.0 Implementation version this document describes

This document describes **one** effective configuration -- the one `math/config.yml` plus any
CLI override actually produces. It was verified against the tree below with
`python checks/diag_effective_config.py` (writes
`/apdcephfs_cq11/share_4502729/yiboliu/result/effective_config_*.json`).

| item | value |
|---|---|
| git HEAD | `e3647f2de5304ec5bd09bdf317f4033e1933fe6f` (**working tree dirty** — 71 entries) |
| config.yml diff vs HEAD | `k: 3 → 4` (a local, uncommitted change) + new `render` key |
| interpreter | `/opt/conda/envs/crw/bin/python`, 3.11.16 (the default `python` is 3.12 **without** polysolve) |
| libraries | torch 2.14.0+cpu, numpy 2.4.6, scipy 1.17.1, polyfem-polysolve 0.0.1, pybind11 3.1.0 |
| C++ extension | `cpp/trajopt_grad_hess.cpython-311-x86_64-linux-gnu.so`, built 2026-09-12T20:07:15, sha256[:16] `0dc9f41c07ac935b` |
| `backend` / `dtype` / `device` | `cpp` / `float64` / `cpu` |
| spline order | `k = 4` for **both** the spatial and the temporal spline (`k_sp = k_tmp = 4`) |
| DOF (10 agents) | full 210, pinned 30 (= 3/agent), free 180 |
| collision nodes | `t_coll` = 141 points on `[0, 10] s` (auto-derived, see §2.4) |
| wall / length nodes | 300 / 300 uniform in `s ∈ [0,1]` (identical for energy, init and repair) |
| viz / attraction nodes | `viz_n_t` = 40, `viz_n_s` = 30, `attr_n_t` = 40 |
| inputs | `agents/a10_map2_feas_b0.json` (sha256[:16] `03cb35b4c6f665e9`), `maps/map2.txt` (`2bc9f7b494c7d92a`) |

**Reproduce:** `cd math && /opt/conda/envs/crw/bin/python checks/diag_effective_config.py`.

### 0.1 Statements that were wrong and are now corrected

Earlier revisions of this document (and of the PDF derived from it) made claims the code does
not support. They are listed here so they are not silently re-introduced.

| old claim | reality |
|---|---|
| `C^1` interior continuity satisfies the "C² acceleration" requirement | Wrong. Interior continuity is $C^{k-2}$; with $k=4$ that is $C^2$ **in the curve parameter**, which still says nothing about $C^2$ of the *composite* energy in $c_d$ (§1.3). |
| $C^2$ smoothness guarantees Newton convergence | Wrong. The clog barriers have curvature $\sim 1/u^3$ near contact (measured $9.7\times10^{25}$ at a $10^{-9}$ gap), the problem is non-convex, and only local convergence holds. |
| softplus is identically 0 on its feasible side | Wrong: softplus is strictly positive everywhere, merely tiny. A genuinely zero feasible side requires a hinge-shaped density — which §2.5 attraction (pseudo-Huber, zero value *and* gradient for $d\le\sigma$) and §2.7 mono do have, while the §2.0 velocity box does not. |
| `sdf > 0.4` is equivalent to 0.4 m of geometric clearance | Wrong. The SDF is a $C^2$ spline fit of a grid field (§2.3), not a metric signed distance. |
| the barrier's `1e9` "pushes" infeasible states back | Wrong for the wall/box clog: at and below the face the value is a **constant** $10^9$ with **zero** gradient and Hessian, so nothing can move such a state (the stage gate, §4, must catch it). The collision barrier is now the smooth official IPC $b(d-2\tau)$, which *diverges* to $+\infty$ with a non-zero outward gradient as $d\to2\tau^+$ — it pushes penetration back out, it does not trap it. |
| the sampled step check is equivalent to continuous CCD | Wrong. It is a sampled check on finitely many nodes; see §5. |
| fixing $c_d[0]$ is what makes $s(0)=0$ | Incomplete: $c_d[0]$ must be **exactly** $0$. It used to be clamped to $10^{-6}$, which moves $p(0)$ off the start by $\sim10^{-6}\|\gamma_s(0)\|$. |
| `cd_mono_mode` selects between softplus / c2hinge / xdot | Removed. Monotonicity is always the $\dot x$-based penalty; there is no mode switch. |
| `optimizer5._pin_mask` | Moved to `utils.pin_mask` (both the optimizer and the derivative checks need it). |
| wall feasibility is checked on the same grid as the energy | It was not (200 vs 300 nodes). Now both use `traj_init.wall_nodes()`. |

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
| 5 | attraction (pseudo-Huber, mean form) | `energy_attraction` | only groups inside `attraction_constraints` |
| 6 | c_d box (interval barrier) | `energy_cd_penalty` (box part) | per agent, over $c_d^{(a)}[j\ge1]$ |
| 7 | monotonicity (time monotone) | `energy_cd_penalty` (softplus) / `energy_xdot_mono` | per agent, over $t$ |

Default `weights = [1,1,1,1,1,1,1,1]` (`config.yml`).

**Pinned (fixed) DOFs** (`utils.pin_mask`): for each agent, the start of $c_g^{(a)}$ (first 2 scalars) and $c_d^{(a)}[0]$ are fixed — 3 DOF per agent, 30 of 210 for the 10-agent case. The start position and the "initial time $x(0)=0$" are immovable; the end $c_g^{(a)}[-1]$ is free (pulled toward $p^*$ by the target term, but the agent's `end` is only a target, not hard-pinned).

$c_d^{(a)}[0]$ is pinned at **exactly** $0$, so $s(0)=c_d^{(a)}[0]=0$ (because $B_0(0)=1$ and every other basis function vanishes at $0$) and therefore $p(0)=\gamma(0)=c_g^{(a)}[0]=$ the agent's start, exactly. That value sits on the **boundary of the spline's parameter domain**: outside $s\in[0,1]$ the B-spline is extrapolated, so the energy has a kink in the (never-optimized) $c_d[0]$ direction. For that reason the derivative cross-checks in `verify_grad_hess.py` compare on the **free** DOFs only.

---

## 1. Reparameterization

### 1.1 Spatial curve $\gamma(s)$

`SpatialCurve` (`trajectory.py`): an open clamped B-spline of **order** $k$ (`config.yml: k`, currently **4** in this working tree; order is *not* degree). Degree is $p=k-1=3$ (cubic) and interior continuity is $C^{k-2}=C^2$ **in the curve parameter $s$**. The temporal spline uses the same $k$ (`k_sp = k_tmp = 4`).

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

This is exactly what explains $n_a=n_{\rm span}+k-1$ and $n_{da}=n_{\rm span}^{\rm(cd)}+k-1$ in §3.0(c)(d). E.g. $k=4$, $n_{\rm span}=10$ ⇒ $n=13$ control points, 11 cubic B-spline segments.

**Basis functions** $N_{i,k}(u)$ ($i=0,\dots,n-1$) are defined by the Cox–de Boor recursion (`_basis_funs_ders_local_torch`, Algorithm A2.1/A2.3); they depend only on the knot vector $U$ and the order $k$, **not on the control points**. Key properties:

- On a knot interval $[U_\ell,U_{\ell+1})$ only the locally supported $k$ basis functions are non-zero (`_find_span` locates the span);
- At interior knots they are $C^{k-2}$ continuous ($=C^{p-1}$, where $p=k-1$ is the polynomial degree); $k=4$ ⇒ cubic spline, $C^2$ continuous internally. This is continuity of $\gamma$ **in $s$**; it does **not** by itself make the composite energy $C^2$ in $c_d$, because $p(t)=\gamma(x(t))$ needs $\gamma_{sss}$ for the $c_d$-$c_d$ Hessian of a velocity-dependent term (§1.3), and it implies nothing about Newton convergence;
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

The total objective is

$$
E(z)=\sum_{a=1}^{N}\Big[w_0E^{(a)}_{\rm vel}+w_1E^{(a)}_{\rm len}+w_2E^{(a)}_{\rm tgt}
+w_3E^{(a)}_{\rm wall}+w_6E^{(a)}_{\rm box}+w_7E^{(a)}_{\rm mono}\Big]
\;+\;w_4E_{\rm coll}\;+\;\widetilde{w}_5E_{\rm attr},
$$

where terms 0–3, 6, 7 are **per agent**, term 4 couples every pair, and term 5 couples the pairs
inside each `attraction_constraints` group. A term whose weight is $0$ is **skipped before
evaluation** in both backends. $\widetilde w_5$ is not $w_5$ itself: attraction is averaged, see
§2.5.

**Quadrature.** `quad_weights(nodes)` is the trapezoidal rule on a uniform grid: with
$h=(t_{n-1}-t_0)/(n-1)$ it returns $w_i=h$ for interior nodes and $w_0=w_{n-1}=h/2$; a single node
gets weight $1$. Grids per term: $t$ (`viz_n_t`$=40$) for velocity and mono, $t_{\rm coll}$
(`coll_n_t`$=141$ on $[0,{\rm coll\_horizon}]$) for collision, a per-group window with
`attr_n_t`$=40$ nodes for attraction; length and wall use their own $s$-samples
(`len_n_samples`$=300$, `wall_n_samples`$=300$).

### 2.0 Velocity soft-box (idx 0)

With $v_i=\max\big(\|\dot p(t_i)\|,\varepsilon\big)$, $\varepsilon=10^{-12}$:

$$
E_{\rm vel}=\sum_i w_i\Big[\ell(v_{\min}-v_i)^2+\ell(v_i-v_{\max})^2\Big],\qquad
\ell(z)=\frac{\operatorname{sp}(\beta_{\rm vel}z)}{\beta_{\rm vel}},
$$

$$
\operatorname{sp}(z)=\max(z,0)+\log\!\big(1+e^{-|z|}\big),\qquad
\beta_{\rm vel}={\rm vel\_beta}=100,\quad v_{\min}=-0.1,\ v_{\max}=2.1 .
$$

$\operatorname{sp}$ is evaluated through this one identity for every $z$ (no large-$|z|$ branch),
so the value and its derivative $\sigma(z)=1/(1+e^{-z})$ always come from the same expression.
The density is $0$ inside $[v_{\min},v_{\max}]$ and grows like a soft square outside.

Derivatives w.r.t. the speed are `_vel_box_d1_d2`; the chain to $c_g,c_d$ runs through
$\partial v/\partial z$ from `_velocity_node_speed` (`grad_velocity` / `hess_velocity`).

**The $\varepsilon$-clamp is part of the model.** Since $\|\dot p\|=0$ at a standstill, the clamp
is what keeps $\partial v/\partial z$ finite. Consequences, implemented identically in both
backends (`checks/test_velocity_clamp.py`):

- on the open ball $\|\dot p\|<\varepsilon$ the density is the constant $h(\varepsilon)$, so
  **gradient and Hessian are identically zero** there;
- at $\|\dot p\|=\varepsilon$ the composite has a kink; the code takes the flat side and does not
  claim a classical Hessian on that surface.

### 2.1 Length (idx 1)

$$
E_{\rm len}=\sum_{m=0}^{M-2}\big\|\gamma(s_{m+1})-\gamma(s_m)\big\|^2,\qquad
s_m=\tfrac{m}{M-1},\ M={\rm len\_n\_samples}=300 .
$$

A squared-chord **regularizer** (not arc length: squaring each chord penalises uneven spacing).
It is quadratic in $c_g$, so with $J_m=\partial(\gamma_{m+1}-\gamma_m)/\partial c_g$

$$
\frac{\partial E_{\rm len}}{\partial c_g}=2\sum_m J_m^\top(\gamma_{m+1}-\gamma_m),\qquad
\frac{\partial^2E_{\rm len}}{\partial c_g^2}=2\sum_m J_m^\top J_m .
$$

Depends on $c_g$ only; the $c_d$ block is exactly zero.

### 2.2 End-point target (idx 2)

$$
E_{\rm tgt}=\big\|\gamma(1)-p^\ast\big\|^2,\qquad
\frac{\partial E_{\rm tgt}}{\partial c_g}=2J^\top\big(\gamma(1)-p^\ast\big),\qquad
\frac{\partial^2E_{\rm tgt}}{\partial c_g^2}=2J^\top J,
$$

with $J=\partial\gamma(1)/\partial c_g$ and $p^\ast$ the agent's `end`. Depends on $c_g$ only.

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

### 2.4 Mutual collision (idx 4, official IPC barrier, fully-connected clique)

For all agent pairs $(k,l)$ ($k<l$, i.e. `coll_groups=[[0..N-1]]` full clique):

$$
E_{\rm coll}=\sum_{k<l}\sum_i w_i\,h_{\rm coll}\!\big(d^2_{kl}(t_i),\,\tau\big),
\qquad d^2_{kl}(t)=\|p_k(t)-p_l(t)\|^2,\quad \tau={\rm coll\_tau}=0.3.
$$

Collision barrier — the **official IPC barrier** $b(d)$ (Li et al. 2020, *Incremental Potential Contact*) on the signed distance $u=d-2\tau$ (contact at $u=0$, where $d=\sqrt{q}$ is the center distance and each agent carries radius $\tau$):

$$
h_{\rm coll}(q,\tau)=b(u),\qquad u=\sqrt{q}-2\tau,\qquad
b(u)=
\begin{cases}
-\big(\tfrac{u}{x_0}-1\big)^2\ln\!\big(\tfrac{u}{x_0}\big), & 0<u<x_0,\\[4pt]
0, & u\ge x_0,
\end{cases}
\qquad x_0={\rm coll\_}x_0=0.06.
$$

$b$ is $C^2$ at $u=x_0$ (where $b=b'=b''=0$, so the term switches on smoothly at the edge of its
support) and diverges to $+\infty$ as $u\to0^+$, which is what makes penetration unreachable from
inside. In code $u\le0$ is clamped to $10^{-12}$ so $\ln$ stays defined; CCD keeps $u>0$ at every
accepted node, so that clamp is never exercised by a converged step.

**Normalized vs. strict form.** The paper writes the barrier on the raw distance as
$b_{\rm off}(u)=-(u-x_0)^2\ln(u/x_0)$; the code evaluates the *normalized* argument
$t=u/x_0$, i.e. $b(u)=-(\tfrac{u}{x_0}-1)^2\ln\tfrac{u}{x_0}=b_{\rm off}(u)/x_0^{2}$. Because
$x_0$ is a fixed config constant here, $1/x_0^{2}$ is a constant factor: it leaves the
minimizer, the KKT conditions and every Newton step **unchanged**, and only rescales the term's
magnitude (equivalently it folds into `weights[4]`). The two forms stop being equivalent the
moment $x_0$ becomes adaptive (IPC's own adaptive $\hat d$ / stiffness), since then $1/x_0^{2}$
varies with $x_0$ — **if adaptive $x_0$ is ever added, the strict $b_{\rm off}$ must be used**.

Derivatives of the barrier itself (`ipc_barrier_derivs`), with $t=u/x_0$ and $r=(t-1)/t$ on
$0<u<x_0$, and $0$ elsewhere:

$$
b'(u)=-\frac{(t-1)\big(2\ln t+r\big)}{x_0},\qquad
b''(u)=-\frac{2\ln t+4r-r^2}{x_0^{2}} .
$$

Chained to $q=d^2$ through $d=\sqrt q$, $u=d-2\tau$ (`_ipc_coll_chain`):

$$
\frac{\partial h_{\rm coll}}{\partial q}=\frac{b'(u)}{2d},\qquad
\frac{\partial^2 h_{\rm coll}}{\partial q^2}=\frac{b''(u)}{4d^2}-\frac{b'(u)}{4d^3},
$$

both taken as $0$ at $d=0$.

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

### 2.5 Attraction (idx 5, pseudo-Huber bounded term, mean form)

**Note**: attraction and "shared end-point" are two independent concepts. Attraction is the grouping explicitly given by the `attraction_constraints` field in the JSON; a shared end-point means several agents have identical `end` coordinates (handled by the target term) and is unrelated to attraction.

Each constraint is a tuple `([ids], t0, t1)` (`parse_attraction_item`). Let $G$ be the number of
groups with $|{\rm ids}|\ge2$, and for a group let $t_i$ be its `attr_n_t`$=40$ window nodes with
trapezoidal weights $w_i$. The term is the **time- and group-average**

$$
E_{\rm attr}=\frac1G\sum_{\rm groups}\ \sum_{k<l\in{\rm ids}}\ \sum_i
\frac{w_i}{\sum_j w_j}\,h_{\rm attr}\!\big(d^2_{kl}(t_i),\sigma\big),
$$

so the value does not scale with the window length or with how many groups the scene declares.
In code this is one factor $\widetilde w_5=w_5/\big(G\sum_j w_j\big)$ applied to each group's raw
pair sum, in `energy_full` / `ana_grad_full` / `ana_hess_full` and in the six matching C++ blocks.

The density is a **pseudo-Huber penalty on the excess over the target separation**. With
$d=\sqrt q$, $e=\max(d-\sigma,0)$ and $s=1+e^2/\sigma^2$:

$$
h_{\rm attr}(q,\sigma)=\sigma^2\big(\sqrt{s}-1\big),\qquad \sigma={\rm attr\_sigma}=1.2 .
$$

Its two defining properties:

$$
h_{\rm attr}=0\ \text{ and }\ \frac{\partial h_{\rm attr}}{\partial d}=0\quad\text{for } d\le\sigma,
\qquad
\frac{\partial h_{\rm attr}}{\partial d}=\frac{e}{\sqrt s}\ \xrightarrow{\;d\to\infty\;}\ \sigma .
$$

That is: **inside $\sigma$ the constraint is satisfied exactly** (value *and* gradient vanish, so a
satisfied pair is never pushed around), and **far away the pull is bounded by $\sigma$** — it grows
like $\sigma e$ rather than quadratically, so a distant pair is not accelerated into the collision
barrier, yet the pull never decays to zero either.

`pair_beta` does not enter this term; the width is $\sigma$ itself. It survives in the signatures
only because the config and the call sites are shared with collision.

Derivatives w.r.t. $q=d^2$ (`dh_attr_dd2` / `d2h_attr_dd2`), obtained by chaining
$\partial/\partial q=(1/2d)\,\partial/\partial d$:

$$
\frac{\partial h_{\rm attr}}{\partial q}=\frac{e}{2d\sqrt s},\qquad
\frac{\partial^2 h_{\rm attr}}{\partial q^2}=\frac{1}{4q\,s^{3/2}}-\frac{e}{4d^3\sqrt s},
$$

both exactly $0$ when $d\le\sigma$ or $d=0$.

The gradient/Hessian assembly is **identical to collision** (§2.4) — the same $\partial d^2/\partial p$
chain and the same self/cross block structure — with $h_{\rm coll}$ replaced by $h_{\rm attr}$; a
cross block is non-zero only when $k,l$ share a constraint.

### 2.6 $c_d$ interval box (idx 6)

Keeps every **free** temporal control point inside $(0,1)$; $c_d[0]$ is pinned and excluded. With
`cd_box_mode: clog` (default) the two faces each carry a `clog` barrier:

$$
E_{\rm box}=\sum_{j\ge1}\Big[\operatorname{clog}\big(c_d[j],x_0^{\rm box}\big)
+\operatorname{clog}\big(1-c_d[j],x_0^{\rm box}\big)\Big],
\qquad x_0^{\rm box}={\rm cd\_box\_}x_0=10^{-4},
$$

with $\operatorname{clog}$ as defined in §2.3. Each argument is **affine** in $c_d$, so the maximum
feasible step along a search direction has a closed form (`optimizer5._cd_box_alpha_cap`), and the
Hessian is **diagonal** (`hess_cd_penalty`): with $x=c_d[j]$,

$$
\frac{\partial E_{\rm box}}{\partial c_d[j]}
=\operatorname{clog}'\big(x,x_0^{\rm box}\big)-\operatorname{clog}'\big(1-x,x_0^{\rm box}\big),
\qquad
\frac{\partial^2E_{\rm box}}{\partial c_d[j]^2}
=\operatorname{clog}''\big(x,x_0^{\rm box}\big)+\operatorname{clog}''\big(1-x,x_0^{\rm box}\big).
$$

With `cd_box_mode: softplus` the same faces are penalised without a barrier:
$E_{\rm box}=\sum_{j\ge1}\big[\operatorname{sp}(-c_d[j])^2+\operatorname{sp}(c_d[j]-1)^2\big]$.
In both cases the weight $w_6$ is applied inside `energy_cd_penalty`, not outside it.

**Initialisation must start clear of the band.** `clog` is active on $(0,x_0^{\rm box}]$ with
curvature $\sim1/u^3$, so a control point initialised below $x_0^{\rm box}$ begins inside a
near-singular bowl. `traj_init.init_temporal_cd` therefore clamps the free control points to
$[\,10\,x_0^{\rm box},\,1-10^{-3}\,]$, which makes this term exactly $0$ at the initial guess
(the upper face is already clear, since $1-c_d\ge10^{-3}=10\,x_0^{\rm box}$).

### 2.7 Time monotonicity mono (idx 7)

Enforces $\dot x(t)\ge0$ (no backward motion) directly on the temporal reparam. With
$u_i=T\,\dot x(t_i)$ — dimensionless, $u\equiv1$ at constant speed — and the active set
$\mathcal A=\{i:\ u_i<-\varepsilon_{\rm mono}\}$, $\varepsilon_{\rm mono}={\rm cd\_mono\_xdot\_eps}=10^{-9}$:

$$
E_{\rm mono}=\sum_{i\in\mathcal A} w_i\,u_i^{2}
\qquad\Big(\text{i.e. }\sum_i w_i\operatorname{relu}(-u_i)^2\text{ gated by }\mathcal A\Big).
$$

$u$ is **linear** in $c_d$, so with the constant Jacobian $J=\partial u/\partial c_d$ (rows
$J_i=N_1(t_i/T)$) the term is exactly quadratic on the active set and its Hessian is a constant
PSD matrix:

$$
\frac{\partial E_{\rm mono}}{\partial c_d}=2\sum_{i\in\mathcal A} w_i\,u_i\,J_i,
\qquad
\frac{\partial^2E_{\rm mono}}{\partial c_d^2}
=2\,J^\top\operatorname{diag}\!\big(w_i\,\mathbf 1_{i\in\mathcal A}\big)\,J .
$$

Energy, gradient and Hessian read the **same** $\mathcal A$ — a Newton step whose gradient and
curvature disagree about which nodes are active is not a Newton step. Two consequences of the hard
gate, both deliberate:

- the term is $C^1$ but **not** $C^2$ at $u=-\varepsilon_{\rm mono}$ ($\varepsilon_{\rm mono}$ is a
  threshold, not a smoothing width), so the Hessian above is the curvature of the active quadratic
  piece rather than the second derivative of a globally $C^2$ function;
- $\dot x=0$ (an agent resting at its goal, which is exactly the plateau
  `traj_init.init_temporal_cd` builds) is a feasible boundary point with zero value **and** zero
  gradient, so a resting agent is never pushed off its goal.

Acting on $\dot x$ rather than on the control-point differences $c_d[j+1]-c_d[j]$ is what is
wanted: by the convex-hull property the latter is sufficient but not necessary for $\dot x\ge0$ and
over-constrains the solve (measured: $c_d$ differences reaching $-0.022$ while $\dot x$ only dipped
to $-0.007$).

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
   - Solve $N\,c_d=x_{\rm target}$ at collocation points (endpoints + Greville nodes $U[i+1:i+k]$ averaged) using the collocation matrix $N$ (B-spline basis), then clamp the **free** control points to $[10^{-6},\,1-10^{-3}]$ to keep them inside the box barrier. $c_d[0]$ is then set to **exactly $0$** (§0): it is the pinned start, and the box term excludes it (`energy_cd_penalty` uses $c_d[1:]$), so the clamp does not apply to it.
   - The inversion is `traj_init.inv_arclen`, which brackets $S[j]\le d\le S[j+1]$ (search for the *last* index with $S[j]\le d$). Repeated entries in $S$ (zero-length segments) resolve to the right end of the run; $d$ is clamped to $[0,S[-1]]$ so an over-long distance becomes the goal plateau instead of extrapolating the last segment; a zero-length path returns $s=0$.
4. **Feasibility check** `feasibility`: only the clog-barrier constraints must be strictly inside the feasible region initially —
   - collision: $d_{kl}>2\tau$ (any $k,l$ over `t_coll`);
   - wall: $d(\gamma(s))>d_{\rm wall}$ over `traj_init.wall_nodes()` — **300** $s$ samples, the same grid the wall energy integrates on (this used to be 200 here and 300 in the energy, so a state could be certified on one grid and penalised on the other);
   - box (clog mode only): $0<c_d[j]<1\;(j\ge1)$.
   - If any fails, `repair` (only rescaling $c_d$ or bulging $c_g$, **never moving start/end**) until feasible.
5. **Output** $(c_g^{(a)},c_d^{(a)})_{a=1..N}$ as the solver initial value $x_0$; the feasibility certificate relies on a set of CONFIG keys (`cert_config`), and CONFIG drift warns at load (`print_cert_drift`).

---

## 4. Solve flow (3-round Newton, `optimizer5.optimize`)

- **Round 1 solo**: free one agent at a time, freezing the rest as static obstacles (keep `w_coll`, otherwise they would interpenetrate); attraction participates depending on `solo_attraction`. One PardisoLDLT-Newton per agent, tolerance `tol_solo=1e-6`, cap `max_iter_solo=100`.
- **Round 2 block**: partition agents into blocks. The effective config uses `freeze_block_mode: grid` (fixed 12 m cells; a group is always merged whole into its host cell, never split) with the DOF cap `freeze_max_block_dof: 255` (`freeze_max_block: 40` counts agents and never fires at these scales). `freeze_block_mode: coupling` exists as an alternative. Each block gets its own Newton (`max_iter_block=1000`). Absorbs intra-block residuals only — whatever sits on the *cut* between blocks is left for round 3.
- **Round 3 full**: free all agents simultaneously, one global Newton (`max_iter_full=1000`, `tol_full=1e-6`). "Full" is not a guarantee of reaching the tolerance: the run reports `stage_status['round3'] ∈ {converged, max_iterations, failed, initial_infeasible}`. Because the barrier-induced gradient plateau rises with the number of agents (measured: 5e-08 at 10 agents, 2e-04 at 20, 3.5e-03 at 50 — `changelog/0016`, `0018`), an **absolute** threshold becomes unreachable at scale. When the iteration cap is hit, the status therefore falls back to a **scale-free** test: `converged` if $\|\nabla E\|/\max(1,|E|)\le$ `tol_full_rel` (default `1e-3`, `0` disables), else `max_iterations`. This changes **only the label** — the solver tolerance, the iteration count and the solution are untouched; widening `tol_full` itself would cut the large scenes short *and* would stop the 10-agent case four orders of magnitude early.

**Stage gate (added).** Before each stage, `optimizer5.ensure_feasible` re-checks the iterate against the constraint set **that stage carries** and, if it violates one, attempts one `traj_init.repair`. If it is still infeasible the stage is recorded as `initial_infeasible` and its Newton is **not started** — starting one would be pointless for the wall/box clog (at and below the face the value is the constant $10^9$ with zero gradient); the collision barrier is the smooth IPC $b(d-2\tau)$ and so is never trapped this way. `stage_status` is written to `solo_once_summary.json`.

Line search uses RobustArmijo + CCD step limiting (`max_step_size`): wall uses sampled bisection so an accepted step does not enter the clog $10^9$ dead-zone, and collision is bounded away from penetration ($d>2\tau$) by the same bisection (its IPC barrier has no dead-zone, only a smooth divergence); $c_d$ box uses the closed-form max step (affine) as a seed. Newton optionally uses PSD regularization (`newton_reg_weight_min`, etc.).

Two failure modes used to be masked and no longer are:
- a **step-size floor** `max(cap, 1e-10)` used to raise an arbitrarily small cap to $10^{-10}$ and call it a step. A tiny cap is a stall signal; the floor is gone.
- when the halving search **exhausted its budget** (20 halvings) it returned the last, untested alpha (floored at $10^{-10}$). It now returns $0.0$, i.e. "no feasible step", preserving the current feasible iterate.


---

## 6. Correspondence with the symbolic document

`loss.py` uses sympy to render the above formulas into LaTeX (`python loss.py`); its Notation / Velocity / Length / Target / Wall / Collision / Attraction sections are the symbolic version of §1–§2 here. This document additionally fills in: **the actual config constants the code uses, the quadrature grids, initialization and pinned DOFs, and the 3-round solve structure** — parts that `loss.py` does not write out. `loss.py` prints to stdout and writes no file; it is the symbolic reference, not the source of this Markdown.

---

## 5. What is guaranteed, and what is not

Stated explicitly, because several of these were previously over-claimed.

| claim | status |
|---|---|
| collision-free / wall-clear **on the sampled nodes** maintained by the accepted step | **Yes**, on `t_coll` (141 nodes over $[0,10]$ s) and `wall_nodes()` (300 in $s$). |
| collision-free **between** nodes, or outside the collision window $[0,\,10\,\mathrm s]$ of a $30\,\mathrm s$ trajectory | **No.** `coll_n_t` is a resolution heuristic ($n\ge1+2H v_{\max}/\tau$) on a *nominal* speed; `v_max` is a soft box, not a proven bound. The step limit is a sampled halving search (`max_step_size`), **not** continuous CCD. |
| the wall term is a true metric signed distance | **No.** It is a bicubic ($C^2$) B-spline fit of a grid field that is $-1$ inside obstacles, $+1$ outside, and $0$ on mixed-neighbourhood boundaries. `sdf − d_wall > 0` is **not** "0.4 m of geometric clearance". |
| the agent reaches its goal, or that $s(T)=1$ | **No.** Nothing enforces $s(T)=1$; the target term pulls $c_g[-1]\to p^*$. Whether the agent arrives is measured, not guaranteed. |
| monotonic time ($ \dot x\ge0$) strictly | **No.** It is a sampled soft penalty on $T\dot x$ at 40 nodes. |
| convexity, or global optimality | **No.** The barriers are non-convex (their Hessian has negative tangent curvature near contact) and the composite is non-convex. |
| Newton converges | **Only locally.** Measured: with `k=4` and attraction on, round 3 went from *hitting the 1000-iteration cap at $\|\nabla E\|=8.6\times10^{-2}$* to *converging in 78 iterations to $5.0\times10^{-7}$* after the corrections in §0.1, and to *1 iteration* (round 2 alone now exits at $8.6\times10^{-7}$) once softplus was made consistent (§7.1, B4). But the barrier curvature reaches $\sim10^{26}$ at a $10^{-9}$ gap, so conditioning, not smoothness, is what decides. |
| infeasible start is recovered automatically | **Partly.** `repair` can rescale $c_d$ and bulge $c_g$ but **never moves start/end**; a start inside an obstacle is reported as `initial_infeasible` and its stage is skipped rather than optimised. |

---

## 7. Traceability: term → code → domain → nodes → test

`cpp/` names are the same identifiers in `cpp/grad_hess_core.cpp`; the Python column is `grad_hess.py`. Quadrature weights are always trapezoidal (`quad_weights`, endpoint half-weight).

| Energy | Effective formula (this config) | Value | Gradient | Hessian / COO | Domain & branches | Nodes / weights | Tests |
|---|---|---|---|---|---|---|---|
| 0 velocity | $h(\max(\\|\dot p\\|,\varepsilon))$, $h=(\mathrm{sp}(\beta(v_{\min}-\cdot))/\beta)^2+(\mathrm{sp}(\beta(\cdot-v_{\max}))/\beta)^2$, $\varepsilon=10^{-12}$, $v_{\min}=-0.1$, $v_{\max}=2.1$, $\beta=100$ | `energy_velocity` | `grad_velocity` | `hess_velocity` | 3 branches: $\\|\dot p\\|<\varepsilon$ const $\Rightarrow g=H=0$; $=\varepsilon$ kink (flat side, no classical Hessian); $>\varepsilon$ smooth | `viz_n_t`=40 | `checks/test_velocity_clamp.py` |
| 1 length | $\sum_m\\|\gamma(s_{m+1})-\gamma(s_m)\\|^2$ (squared-chord **regularizer**, not arc length) | `energy_length` | `ana_grad_length` | `ana_hess_length` | all $s$; quadratic in $c_g$ | `len_n_samples`=300 | `checks/test_deriv_terms.py` |
| 2 target | $\\|\gamma(1)-p^*\\|^2$ | `energy_target` | `ana_grad_target` | `ana_hess_target` | $s=1$ only; $c_g$ only | single point | `checks/test_arclen_start.py` (T07) |
| 3 wall | $\mathrm{clog}(\mathrm{sdf}(\gamma(s))-d_{\rm wall},\,x_0)$, $d_{\rm wall}=0.4$, $x_0=0.06$ | `energy_wall` | `ana_grad_wall` | `ana_hess_wall` | 0 above band; bowl on $(0,x_0]$; $10^9$ with $g=H=0$ at/below 0 | `wall_nodes()`=300 | `checks/test_barrier_domain.py` |
| 4 collision | $b(d_{kl}-2\tau,\,x_0)$ official IPC barrier over the clique, $\tau=0.3$ (contact $d=0.6$), $x_0=0.06$ | `energy_collision` | `ana_grad_collision` | `ana_hess_collision` | $0$ for $d\ge2\tau+x_0$; smooth bowl on $(2\tau,2\tau+x_0)$; $+\infty$ as $d\to2\tau^+$ (no $10^9$ cliff) | `t_coll`=141 on $[0,10]$ s | `test_barrier_domain`, `test_coll_barrier`, `test_ccd_contact` |
| 5 attraction | pseudo-Huber on the excess $e=\max(d_{kl}-\sigma,0)$: $\sigma^2(\sqrt{1+e^2/\sigma^2}-1)$, $\sigma=1.2$; all pairs in each `attraction_constraints` group, over that group's window; **MEAN** form (÷$\sum w$ ÷$G$) | `energy_attraction` | `ana_grad_attraction` | `ana_hess_attraction` | exactly 0 for $d\le\sigma$ (value and gradient); $\sim\sigma e$ outside, gradient saturates at $\sigma$ (bounded) | `attr_n_t`=40 per window | `test_deriv_terms`, `checks/diag_attraction.py` |
| 6 $c_d$ box | $\mathrm{clog}(c_d[j],x_0^{\rm box})+\mathrm{clog}(1-c_d[j],x_0^{\rm box})$, $j\ge1$, $x_0^{\rm box}=10^{-4}$ | `energy_cd_penalty` | `ana_grad_cd_penalty` | `ana_hess_cd_penalty` | $c_d[1:]$ only — the pinned $c_d[0]$ is excluded | none (affine; closed-form step cap) | `test_arclen_start` (T07), `test_deriv_terms` |
| 7 mono | $\mathrm{relu}(-u)^2$, $u=T\dot x(t)$, active where $u<-\varepsilon_{\rm mono}$, $\varepsilon_{\rm mono}=10^{-9}$ | `energy_xdot_mono` | `ana_grad_xdot_mono` | `ana_hess_xdot_mono` | hard switch $\Rightarrow C^1$, **not** $C^2$ at $u=-\varepsilon$; PSD on the active set | `viz_n_t`=40 | `test_deriv_terms` |

Free-block assembly (what the solver actually calls): `grad_hess_cpp.{energy_free_flat, grad_free_flat, hess_free_coo_flat}` → C++ `energy_free` / `grad_free` / `hess_free_coo`; the COO triplets drop pinned indices, are summed into CSC, and handed to `polysolve.minimize`. Zero-weight terms are **skipped before evaluation** in both backends, so a disabled term can neither contribute nor block a step.

## 7.1 B-stage candidates (implemented, OFF by default)

These change the energy shape. They are **not** the default and must not be described as the
model without saying so. Each is gated by a config key, exists in **both** backends, and has
its own test.

### B4 — stable softplus (always on; numerically equivalent, no model change)

$$\operatorname{softplus}(z)=\max(z,0)+\log\!\bigl(1+e^{-|z|}\bigr)$$

`grad_hess.softplus` and `cpp::softplus` now use this one identity. The old forms switched to
a linear/exponential approximation at $|z|>20$ (`F.softplus` on the Python side, an explicit
branch in C++) while derivatives used the **full** sigmoid, so value and derivative came from
two different expressions near the switch. The new form has no threshold, never overflows
(`exp` always sees a non-positive argument) and is exactly `sigmoid`'s antiderivative
everywhere. It changes results only where $|z|\gtrsim20$ (by $\sim2\times10^{-9}$ at $z=20$);
both backends were changed together so they still agree bitwise to $\sim10^{-16}$.

### B2 — C² monotonicity (`mono_delta: δ > 0`, default `0`)

With `mono_delta = 0` the term is the A-stage $\mathrm{relu}(-u)^2$ behind the hard gate
$u<-\varepsilon$ ($\varepsilon$=`cd_mono_xdot_eps`): $C^1$, with a kink at $u=-\varepsilon$.

With `mono_delta = δ > 0` it becomes, with $z=-u$ and $u=T\dot x$,

$$\psi_\delta(z)=\begin{cases}0,& z\le 0,\\ \dfrac{z^3}{3\delta},& 0<z<\delta,\\ z^2-\delta z+\dfrac{\delta^2}{3},& z\ge\delta,\end{cases}\qquad
E_{\rm mono}=\sum_i w_i\,\psi_\delta(-u_i).$$

$\psi$, $\psi'$ and $\psi''$ are continuous at **both** $0$ and $\delta$, the feasible side is
exactly zero (no residual push at a standstill), the Hessian
$J^\top\operatorname{diag}(w\,\psi''(-u))J$ is PSD, and there is **no active set** for the
energy / gradient / Hessian to disagree about. $\delta\to0$ recovers $z^2$ for fixed $z$.

> $\delta$ is a smoothing **width**, not a rename of `cd_mono_xdot_eps` (an active-set
> **threshold**). Conflating them is how a hard epsilon ends up masquerading as a calibrated
> width. $\delta$ must be recorded in the effective config and swept before use.

Measured (`checks/test_mono_c2.py`, $\delta=0.05$, term active with $\min u=-1.13$): continuity
at both knots to $\sim10^{-18}$ relative; $\psi',\psi''$ vs an FD oracle $1.5\times10^{-11}$ /
$2.7\times10^{-11}$; analytic vs autograd $0$; **cpp vs python $1.5\times10^{-16}$**; Hessian
eigenvalues in $[-1.4\times10^{-14},\,2.75\times10^{2}]$.

$\delta$ reaches the C++ side through `set_mono_delta`, a process-wide setter called on every
entry (the same mechanism `coll_x0` already uses), so no entry-point signature changed.

### B1 — squared speed (`vel_model: squared`, default `box`)

Replaces the velocity density by, with $\eta=\sigma(\beta_v r)$,

$$q=\dot p^\top\dot p,\quad r=q-v_{\max}^2\ \ (\text{units m}^2/\text{s}^2),\quad
\ell=\frac{\mathrm{sp}(\beta_v r)}{\beta_v},\quad
\nabla_{\dot p}\ell=2\eta\,\dot p,\quad
H_{\dot p}=2\eta\,I_2+4\beta_v\eta(1-\eta)\,\dot p\dot p^\top$$

$$g_z=J^\top\nabla_{\dot p}\ell,\qquad
H_z=J^\top H_{\dot p}J+\sum_\mu(\nabla_{\dot p}\ell)_\mu\,\nabla_z^2\dot p_\mu .$$

The point is that **no norm is taken**, so there is no `max(‖ṗ‖, ε)` and no kink at a
standstill. The $\sum_\mu$ term is mandatory — dropping it leaves a Gauss–Newton
approximation, not the Hessian — and it needs the four $\nabla_z^2\dot p$ blocks:
$0$ for $c_g$–$c_g$ (γ_s is linear in $c_g$),
$\gamma_{sss}B_jB_l\dot s+\gamma_{ss}(B_j\dot B_l+B_l\dot B_j)$ for $c_d$–$c_d$, and
$[N''_i(s)B_j\dot s+N'_i(s)\dot B_j]I_2$ for the mixed block.

$r$ is the **physical** squared-speed excess (units m²/s²): no normalisation scale is applied
(there is no `v_scale`). $\beta_v$ is **not** `vel_beta` — `vel_beta` is a width on a *speed*
(units s/m), $\beta_v$ a width on a *squared speed* (units s²/m²) — so 100 must not be assumed
to mean the same thing.

Implemented in **both** backends. Verified by `checks/test_velocity_b1.py`, which deliberately
tests at $v_{\max}=1.0$ rather than the shipped 2.1: every speed in this scene is below 2.1, so
at the shipped value the term (and the box it replaces) is numerically inactive and every
comparison would be $0=0$ — an assert forbids that. Results: scalar oracle over five speeds ×
four directions $\le1.3\times10^{-10}$; full gradient vs a central-difference oracle falls
$2.6\times10^{-2}\to3.5\times10^{-9}$ with $h$ and then bottoms out (the signature of a correct
gradient; requiring one step size to pass would be meaningless); HVP likewise reaches
$1.2\times10^{-7}$; **cpp vs python $4.1\times10^{-15}$ / $1.2\times10^{-14}$**; removing the
$\sum_\mu$ term breaks the Hessian by $4.7\times10^{-2}$, which is what makes the previous
checks non-vacuous.

At $\dot p=0$: $\nabla\ell=0$ and $H_{\dot p}=(2\eta/v_{\rm scale}^2)I_2$ with
$\eta=\sigma(\beta_v(-v_{\max}^2/v_{\rm scale}^2))$. With the cap far above a standstill $\eta$
underflows and $H_{\dot p}\approx0$; a finite positive value needs the standstill inside the
soft band. This is a genuine property of B1 and does **not** contradict A1, where the clamped
box must have zero curvature inside its ball — they are different functions, and neither may be
used as the other's oracle.

### B3 — spline order (candidate; the split is in, the raised order is not adopted)

`k` is the **spatial** order and `k_tmp` the **temporal** one. The C++ entry points always took
`k_sp` and `k_tmp` separately; Python was collapsing them into one `self.k`, which is why
raising the spatial order would silently have raised the temporal one too. `make_trajectory`,
`optimizer5.Problem`, `traj_init` (control-point counts and `init_temporal_cd`) and
`config.yml` now carry them independently; `k_tmp` defaults to `k`.

Measured with $k=5$, $k_{\rm tmp}=3$ (10 agents, no attraction): `DOF(full)` 210 → 220 and free
180 → 190 (spatial $+2$ per agent, temporal $-1$ per agent), $E(x_0)$ $1.119\times10^{1}\to1.070\times10^{1}$,
$E(x_{\rm opt})$ $8.340466\to8.338064$, round 3 still 1 iteration. **Not adopted**: two things
must be resolved first.

It first looked as if raising the order changed $\|\nabla E(x_0)\|$ by four orders of magnitude
($5.58\times10^{4}\to2.31$). **It did not** — that was order-independent and is now fixed: the
`c_d` box clamp floor sat 100x inside its own barrier band (§2.6), and whether it bites depends
only on whether some agent's initial `c_d` reaches the floor, which the order happens to
influence. With the floor fixed, $k=4$ itself gives $\|\nabla E(x_0)\| = 3.65$.

The remaining reason is that the $k$ split is **not** provably bit-identical: two identical runs
of the split tree reproduce each
other exactly, and round 1 and $E(x_{\rm opt})$ match the pre-split run, but the round-2 exit
$\|\nabla E\|$ differs in its last digits ($8.6\times10^{-7}$ vs $1.2\times10^{-6}$). The likely
cause is last-bit drift from rebuilding the extension (`-ffast-math` gives no cross-build
bit-reproducibility — OPEN-1), not the split itself, but it is not established.

Raising either order changes the **function space**: a saved checkpoint must never be
reinterpreted at a new order, and every baseline has to be re-recorded.

## 8. Tests that back this document

All of the following exit non-zero on failure (they `assert`; a printed "OK" is not a pass).

| script | covers |
|---|---|
| `checks/test_deriv_terms.py` | every term, autograd vs analytical vs cpp, **on the free DOFs** |
| `checks/test_velocity_clamp.py` | T02/T03: the $\max(\\|\dot p\\|,\varepsilon)$ ball — zero $g/H$ inside, local constancy, scalar oracle, kink at $\varepsilon$ |
| `checks/test_arclen_start.py` | T06/T07: `inv_arclen` (the $S=[0,1,3]\Rightarrow0.25$ counter-example, degenerate/over-long/zero-length), $c_d[0]=0$, $p(0)=\text{start}$, box excludes $c_d[0]$ |
| `checks/test_barrier_domain.py` | T08: clog branches incl. the $10^9$ dead zone, and the `initial_infeasible` stage gate |
| `checks/test_free_entrypoints.py` | flat↔Trajectory bitwise, COO pattern/values, `pos_cache` neutrality |
| `checks/test_ccd_equiv.py`, `test_ccd_contact.py`, `test_coll_barrier.py` | step-size conservativeness, contact feasibility, barrier derivatives |
| `checks/diag_effective_config.py` | T01/T16: dumps HEAD, environment, the built extension's hash, the effective config and the resolved node counts (the source of the numbers in §0.0) |
| `checks/diag_attraction.py` | independent finite-difference oracle for the attraction term |
