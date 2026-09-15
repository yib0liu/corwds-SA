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
| git HEAD | `0a153a90ba91d2fd57d254751fb142f0e085faea` (**working tree dirty** — 7 entries; `config.yml` differs from HEAD) |
| interpreter | `/opt/conda/envs/crw/bin/python`, 3.11.16 (the default `python` is 3.12 **without** polysolve) |
| libraries | torch 2.14.0+cpu, numpy 2.4.6, scipy 1.17.1, polyfem-polysolve 0.0.1, pybind11 3.1.0 |
| C++ extension | `cpp/trajopt_grad_hess.cpython-311-x86_64-linux-gnu.so`, built 2026-09-15T03:58:54Z, sha256[:16] `6c3f31f3d87400b4` |
| `backend` / `dtype` / `device` | `cpp` / `float64` / `cpu` |
| spline order | `k = 4` for **both** the spatial and the temporal spline (`k_sp = k_tmp = 4`) |
| DOF (10 agents) | full 210, pinned 30 (= 3/agent), free 180 |
| collision nodes | `t_coll` = 141 points on `[0, 10] s` (auto-derived, see §2.4) |
| wall nodes | one per-span grid (§2.3), $n_{\rm span}\cdot\mathrm{per}$ ≈ 300 per agent — shared by the energy, init, repair and the stage gate |
| length nodes | 300 uniform in `s ∈ [0,1]` |
| viz / attraction nodes | `viz_n_t` = 40, `viz_n_s` = 30, `attr_n_t` = 40 |
| inputs | `agents/a10_map2_feas_b0.json` (sha256[:16] `03cb35b4c6f665e9`), `maps/map2.txt` (`2bc9f7b494c7d92a`) |

**Reproduce:** `cd math && /opt/conda/envs/crw/bin/python checks/diag_effective_config.py`.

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
| 0 | velocity (soft **upper** speed bound) | `energy_velocity` | per agent, over $t$ |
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

### 1.2 Spatial curve $\gamma(s)$

`SpatialCurve` (`trajectory.py`): an open clamped B-spline of **order** $k$ (`config.yml: k`, currently **4** in this working tree; order is *not* degree). Degree is $p=k-1=3$ (cubic) and interior continuity is $C^{k-2}=C^2$ **in the curve parameter $s$**. The temporal spline uses the same $k$ (`k_sp = k_tmp = 4`).

### 1.1 B-spline structure: knot vector and basis functions (control points ↔ spans)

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
- At interior knots they are $C^{k-2}$ continuous ($=C^{p-1}$, where $p=k-1$ is the polynomial degree); $k=4$ ⇒ cubic spline, $C^2$ continuous internally. This is continuity of $\gamma$ **in $s$**; it does **not** by itself make the composite energy $C^2$ in $c_d$, because $p(t)=\gamma(x(t))$ needs $\gamma_{sss}$ for the $c_d$-$c_d$ Hessian of a velocity-dependent term (§1.4), and it implies nothing about Newton convergence;
- The 1st/2nd/3rd derivatives w.r.t. parameter $u$, $N'_{i,k},N''_{i,k},N'''_{i,k}$, are given by the same recursion (`bspline_basis_ders_batch` outputs `max_deriv+1` rows), corresponding to $\gamma_s,\gamma_{ss},\gamma_{sss}$ in §1.2.

Because the basis functions do not depend on $c_g$, the spatial curve $\gamma(s)=\sum_i N_{i,k}(s)P_i$ is linear in $P_i=c_g$ (Jacobian in §1.2). The temporal reparam $x(t)=\sum_j N_{j,k}(t/T)u_j$ is analogous, only swapping the knot vector (same $n_{da},k$) and replacing the control points with $c_d$.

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

### 1.3 Temporal reparam $x(t)$ (how the curve parameter advances with real time)

`TemporalReparam`: another open clamped B-spline mapping real time $t\in[0,T]$ to the curve parameter $s=x(t)\in[0,1]$:

$$
x(t)=\sum_{j=0}^{n_{da}-1} N_{j,k}\!\!\left(\frac{t}{T}\right)\,u_j,\qquad u_j=(c_d^{(a)})_j,
$$

$$
\dot x(t)=\frac{1}{T}\sum_{j=0}^{n_{da}-1} N'_{j,k}\!\!\left(\frac{t}{T}\right)\,u_j.
$$

Note $x(t)$ is linear in $c_d$, so $\partial x/\partial c_d = \big[N_{0,k}(t/T),\dots,N_{n_{da}-1,k}(t/T)\big]\in\mathbb{R}^{n_{da}}$ (`TemporalReparam.dx_dcd`), and $\partial^2 x/\partial c_d^2=0$.

### 1.4 World-coordinate trajectory $p(t)$ and its derivatives (the key composite map)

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

### 2.0 Velocity soft upper bound (idx 0)

With $v_i=\max\big(\|\dot p(t_i)\|,\varepsilon\big)$, $\varepsilon=10^{-12}$:

$$
E_{\rm vel}=\sum_i w_i\,\Big[\ell\big(v_i-v_{\max}\big)\Big]^2,\qquad
\ell(z)=\frac{\operatorname{sp}(\beta_{\rm vel}z)}{\beta_{\rm vel}},
$$

$$
\operatorname{sp}(z)=\max(z,0)+\log\!\big(1+e^{-|z|}\big),\qquad
\beta_{\rm vel}={\rm vel\_beta}=100,\quad v_{\max}=2.1\ \mathrm{m/s}.
$$

$\operatorname{sp}$ is evaluated through this one identity for every $z$ (no large-$|z|$ branch),
so the value and its derivative $\sigma(z)=1/(1+e^{-z})$ always come from the same expression.

**One-sided.** There is no lower face: everything at or below $v_{\max}$ is free and a standstill
costs nothing. The density is (up to softplus's strictly positive tail) $0$ on $(-\infty,v_{\max}]$
and grows like a soft square above it; with the $\varepsilon$-clamp, $v=0$ is the exact minimiser
of the clamped composite.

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

### 2.3 Obstacle-avoidance wall (idx 3, IPC barrier)

Let the SDF distance field be $d(\cdot)$ (`grid_sdf.AnalyticSDF.distance`/`.grad`/`.hess`), and the clearance $\xi(s)=d(\gamma(s))-d_{\rm wall}$:

$$
E_{\rm wall}=\frac{1}{M}\sum_{m=1}^{M}b\big(\xi(s_m),\,x_0\big),
\qquad d_{\rm wall}=0.4,\;x_0={\rm wall\_}x_0=0.06,
$$

where the $s_m$ are the **per-span** grid `grad_hess._wall_nodes` (C++
`wall_nodes(k, n_{cp}, U, n_s)`): each of the $n_{\rm span}=n_a-k+1$ B-spline spans contributes
`per = max(3, wall_n_samples // n_span)` uniform samples of that span, so
$M=n_{\rm span}\cdot\mathrm{per}$ (≈ `wall_n_samples` = 300; exactly 300 only when it divides
evenly). This grid is **per agent** (it depends on that agent's $k$ and $n_a$), and it is the
**only** wall grid in the tree: the energy, the init / repair feasibility checks and the stage
gate all call `grad_hess._wall_nodes`, and the C++ CCD uses the identical construction
(`wall_nodes(k, n_cp, U, n_s)`). A uniform $[0,1]$ linspace and this per-span grid do not contain
each other, so certifying on one while integrating the other would let a state be declared
feasible and still hit the barrier's penetration clamp.

**The barrier is the IPC barrier $b$** (Li et al. 2020) — the **same function** §2.4 uses for
collision and §2.6 for the $c_d$ box. `grad_hess.ipc_barrier` implements it; the wall and the box
reach it through the alias `grad_hess.clog`, so there is exactly one barrier shape in the tree
and **no constant hard-wall branch**:

$$
b(u;x_0)=
\begin{cases}
-\Big(\dfrac{u}{x_0}-1\Big)^2\,\log\dfrac{u}{x_0}, & 0<u<x_0,\\[8pt]
0, & u\ge x_0,
\end{cases}
$$

with $u\le0$ clamped to $10^{-12}$ purely so $\log$ stays defined. $b$ is $C^2$ at $u=x_0$
($b=b'=b''=0$, so the term switches on smoothly at the edge of its band) and **diverges** to
$+\infty$ as $u\to0^+$ with a non-zero outward gradient, so a penetrating state is always pushed
back out. Because $b$ depends on $u$ only through the ratio $u/x_0$, its magnitude is a pure
number: $b=1.865$ at $u=x_0/10$ for **every** $x_0$ (see §2.4 for why that matters).

First/second derivatives (`_clog_bowl_derivs` / `ipc_barrier_derivs`), with $t=u/x_0$,
$L=\log t$ and $r=(t-1)/t$ on $0<u<x_0$, and exactly $0$ for $u\ge x_0$:

$$
\frac{\partial b}{\partial u}
=-\frac{(t-1)\big(2L+r\big)}{x_0},\qquad
\frac{\partial^2 b}{\partial u^2}
=-\frac{2L+4r-r^2}{x_0^{2}}.
$$

At $x_0=0.06$: $b=0.173,\,b'=-19.9,\,b''=1.77\times10^{3}$ at $u=x_0/2$, and
$b=1.87,\,b'=-204,\,b''=3.38\times10^{4}$ at $u=x_0/10$.

Gradient/Hessian are composed via $\partial\xi/\partial c_g=\big((\partial d/\partial\gamma)\,J\big)$ (`grad_wall`/`hess_wall`). Sample points `_wall_nodes` are densified inside each B-spline span (`wall_n_samples=300`). Depends only on $c_g$.

### 2.3.1 The SDF field $d(\cdot)$: occupancy grid → vertex samples → $C^2$ spline

The wall term needs a signed field with value, gradient and Hessian at arbitrary $\gamma(s)$.
`grid_sdf.load_sdf` builds it once from the map, in three steps.

**1. Occupancy grid.** `maps/*.txt` is a square $n\times n$ array of `0`/`1` (`_read_map`;
non-square or ragged input is rejected). The world is $n$ metres across, so **one cell = 1 m**
(`world_size = float(rows)`; `map2.txt` is $30\times30$, `world_size = 30.0`). Cell $(r,c)$
occupies the axis-aligned box $[c,c+1]\times[r,r+1]$.

**2. Vertex samples on a $2\times$-refined grid** (`_vertex_sdf`). The sample grid is
$(2n+1)\times(2n+1)$ vertices at spacing $0.5$ m — vertex $(i,j)$ sits at
$(v_x,v_y)=(j/2,\;i/2)$, i.e. one vertex at every cell centre, edge midpoint and corner. For
each vertex:

- if it lies **inside** an obstacle box → $-1$;
- otherwise $d = 1 + \min_{\text{boxes}}\ \big\|\big(\max(x_0-v_x,\,0,\,v_x-x_1),\ \max(y_0-v_y,\,0,\,v_y-y_1)\big)\big\|_2$,
  i.e. **one plus the Euclidean distance to the nearest obstacle box**;
- a second pass then overrides from the occupancy cells that touch the vertex (1 cell at a cell
  centre, 2 at an edge midpoint, 4 at a corner): all-wall → $-1$, **mixed → $0$**, all-free →
  keep the value above.

So the sampled field is $-1$ inside an obstacle, $0$ on the one-vertex-wide band around the
obstacle boundary, and $\ge 1$ outside (the $+1$ is deliberate slack). A map with no walls at
all yields the constant `world_size`.

**3. Interpolation** (`sdf_interp`):

- `bicubic` (the shipped value): `scipy.interpolate.RectBivariateSpline(xs, ys, vertex.T,
  kx=3, ky=3, s=0)` — an **interpolating** ($s=0$, no smoothing) bicubic spline, $C^2$ in each
  variable, evaluated through `spl.ev` (value) and `spl(x, y, dx=, dy=, grid=False)`
  (derivatives).
- `bilinear` (`BilinearGridSDF`): piecewise bilinear, $C^0$; its analytic Hessian has only the
  mixed entry $\partial^2d/\partial x\,\partial y$ non-zero.

Query points are clamped to $[0,\mathrm{world\_size}]^2$ before evaluation, so a trajectory
leaving the map is pinned to the boundary value instead of being extrapolated. `distance()`
additionally goes through a `torch.autograd.Function` whose backward is the linearisation
$\nabla d(\gamma_0)+\nabla^2 d(\gamma_0)\,(\gamma-\gamma_0)$; the analytic `.grad()` / `.hess()`
that the wall gradient and Hessian (§2.3) use are exact at $\gamma$ and do not depend on it.

**What this means for the wall barrier.** With $d_{\rm wall}=0.4$ the clearance
$\xi=d-d_{\rm wall}$ is $-1.4$ inside an obstacle, $-0.4$ on the boundary band, and $\ge 0.6$
everywhere strictly outside. The barrier's smooth band $(0,x_0)=(0,0.06)$ is therefore only
reachable on the $0$-band vertices: **in open space the wall term is exactly $0$**, and a point
at or inside an obstacle lands on the $u=10^{-12}$ clamp, where $b\approx2.5\times10^{1}$ is
finite but $b'\approx-10^{12}$ and $b''\approx10^{24}$. That combination — a modest value
alongside a monstrous gradient and curvature — is what the sampled CCD step limit of §4 has to
keep the iterate away from; see §5. Consequently $d$ is **not** a metric signed distance: its
scale is "distance in metres $+1$", so `sdf − d_wall > 0` is not 0.4 m of geometric clearance
(§5).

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
-(u-x_0)^2\ln\!\big(\tfrac{u}{x_0}\big), & 0<u<x_0,\\[4pt]
0, & u\ge x_0,
\end{cases}
\qquad x_0={\rm coll\_}x_0=0.06,
$$

i.e. the **normalised** form, identical to the $b$ of §2.3 and to `loss.py`.

$b$ is $C^2$ at $u=x_0$ (where $b=b'=b''=0$, so the term switches on smoothly at the edge of its
support) and diverges to $+\infty$ as $u\to0^+$, which is what makes penetration unreachable from
inside. In code $u\le0$ is clamped to $10^{-12}$ so $\ln$ stays defined; CCD keeps $u>0$ at every
accepted node, so that clamp is never exercised by a converged step.

**The normalisation is the IPC stiffness, derived from $x_0$ — not a tuned constant.** The paper
writes the barrier on the raw gap as $b_{\rm strict}(u)=-(u-x_0)^2\ln(u/x_0)$ and multiplies it
by a stiffness $\kappa$. Both backends evaluate the normalised form used by §2.3,

$$b(u)=-\Big(\frac{u}{x_0}-1\Big)^2\ln\frac{u}{x_0}=\frac{b_{\rm strict}(u)}{x_0^{2}},$$

which is exactly $b_{\rm strict}$ with $\kappa=1/x_0^{2}$ folded in. Deriving $\kappa$ from $x_0$
rather than tuning it is what makes the term's magnitude **independent of the barrier width**:
$b$ is a function of the ratio $u/x_0$ alone, so collision ($x_0=0.06$), wall ($x_0=0.06$) and
the $c_d$ box ($x_0=10^{-4}$) all read the same value at the same fraction of their band — e.g.
$b=1.865$ at $u=x_0/10$ for all three. Evaluating $b_{\rm strict}$ instead (i.e. dropping
$\kappa$) multiplies a term by $x_0^{2}$, i.e. $3.6\times10^{-3}$ for the wall and $10^{-8}$ for
the box, which silently switches those constraints off.

This is **not** a harmless rescale of the objective. It leaves the minimiser and the KKT
conditions unchanged, but it does **not** leave the solve unchanged: the term's magnitude
relative to the other seven is what sets the Newton path, the step sizes and the conditioning.
Measured on the 10-agent scene with attraction, dropping $\kappa$ on the wall took round 3 from
`converged` in 14 s to `max_iterations` in 325 s at essentially the same energy
($E=8.4225\to8.4208$). Do not switch forms, or change $x_0$, without re-measuring.

Derivatives of the barrier itself (`ipc_barrier_derivs`), with $t=u/x_0$ and $r=(t-1)/t$ on
$0<u<x_0$, and $0$ elsewhere:

$$
b'(u)=-x_0\,(t-1)\big(2\ln t+r\big),\qquad
b''(u)=-\big(2\ln t+4r-r^2\big).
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

where $h_1=\partial h_{\rm coll}/\partial q,\;h_2=\partial^2 h_{\rm coll}/\partial q^2$, $J_{g,k}=\partial p_k/\partial c_g^{(k)}$, $J_{d,k}=\partial p_k/\partial c_d^{(k)}$, $\dot x_d=\partial x/\partial c_d$ (see §1.4). The cross-Hessian block (between agents $k,l$, `hess_collision_cross_pair`) is likewise composed from $h_1,h_2$ and $\partial^2 d^2_{kl}/\partial p_l\partial p_k=-2I$:

$$
\frac{\partial^2 E_{\rm coll}}{\partial c_g^{(l)}\partial c_g^{(k)}}
:=\sum_i w_i\!\left[
h_2\,(J_{g,l}^\top d^2_{kl})(d^2_{kl\top}J_{g,k})
+h_1\,J_{g,l}^\top(-2I)J_{g,k}
\right],
$$

The remaining blocks (cd×cg, cd×cd cross) are fully analogous (`loss.py: mutual_hess_blocks`).

Quadrature grid `t_coll` = `traj_init.coll_nodes()`: `coll_n_t` uniform points on
$[0,{\rm coll\_horizon}]$, `coll_horizon=10`. With `coll_n_t: 0` in `config.yml` the count is
auto-derived from the resolution heuristic $n_t\ge 1+2\,H\,v_{\max}/\tau$, which gives **141**
for $H=10,\ v_{\max}=2.1,\ \tau=0.3$ (see §5 for why this is not a safety guarantee).

### 2.5 Attraction (idx 5, pseudo-Huber on the excess, mean form)

**Note**: attraction and "shared end-point" are two independent concepts. Attraction is the grouping explicitly given by the `attraction_constraints` field in the JSON; a shared end-point means several agents have identical `end` coordinates (handled by the target term) and is unrelated to attraction.

Each constraint is a tuple `([ids], t0, t1)` (`parse_attraction_item`). Let $G$ be the number of
groups with $|{\rm ids}|\ge2$, write $m=|{\rm ids}|$ for a group's size, and let $t_i$ be its
`attr_n_t`$=40$ window nodes with trapezoidal weights $w_i$. The term is the **time-, group- and
per-agent average**

$$
E_{\rm attr}=\frac1G\sum_{\rm groups}\ \frac{1}{m-1}\sum_{k<l\in{\rm ids}}\ \sum_i
\frac{w_i}{\sum_j w_j}\,h_{\rm attr}\!\big(d^2_{kl}(t_i),\sigma\big),
$$

so the value does not scale with the window length, with how many groups the scene declares, or
with how large a group is. The last factor is the **pairing degree**: `make_attraction_groups`
never reuses an agent, so the groups are disjoint and each member of an $m$-agent group appears in
exactly $m-1$ pair terms; dividing by $m-1$ is what makes one agent's total pull independent of its
group size (without it a member of a 4-agent group is pulled $3\times$ as hard as one in a pair).
It is derived from the grouping, not tuned, and equals $1$ for the 2-agent groups every shipped
scene uses. In code this is one factor $\widetilde w_5=w_5/\big(G(m-1)\sum_j w_j\big)$ applied to
each group's raw pair sum, in `energy_full` / `ana_grad_full` / `ana_hess_full` and in the six
matching C++ blocks.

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
satisfied pair is never pushed around), and **far away the PULL is bounded by $\sigma$**, so a
distant pair is not accelerated into the collision barrier, yet the pull never decays to zero
either.

**What is bounded is the force, not the energy.** $h_{\rm attr}$ itself is unbounded: it grows
asymptotically like $\sigma e=\sigma(d-\sigma)$, i.e. **linearly** in the separation — measured
$h=0.291$ at $d=2$, $9.22$ at $d=10$, $1197$ at $d=1000$. That is still a large improvement over
a quadratic $d^2$ penalty, but a far-apart pair does carry a large energy, and calling this term
"bounded" without qualification is wrong.

**Only $C^1$ at $d=\sigma$, not $C^2$.** The truncation $e=\max(d-\sigma,0)$ makes the second
derivative jump: $\partial^2 h_{\rm attr}/\partial d^2$ has left limit $0$ and right limit $1$ at
$d=\sigma$ (measured $0$ at $d=\sigma-10^{-6}$, $1.000$ at $d=\sigma+10^{-6}$). Value and first
derivative are continuous there; curvature is not. Newton therefore sees a kink in the curvature
whenever a pair crosses the target separation, which no amount of $\sigma$ tuning removes.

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
With `cd_box_mode: clog` (default) the two faces each carry the barrier $b$ of §2.3:

$$
E_{\rm box}=\sum_{j\ge1}\Big[b\big(c_d[j],x_0^{\rm box}\big)
+b\big(1-c_d[j],x_0^{\rm box}\big)\Big],
\qquad x_0^{\rm box}={\rm cd\_box\_}x_0=10^{-4},
$$

with $b$ exactly as in §2.3 (no constant hard-wall branch). Each argument is **affine** in $c_d$, so the maximum
feasible step along a search direction has a closed form (`optimizer5._cd_box_alpha_cap`), and the
Hessian is **diagonal** (`hess_cd_penalty`): with $x=c_d[j]$,

$$
\frac{\partial E_{\rm box}}{\partial c_d[j]}
=b'\big(x,x_0^{\rm box}\big)-b'\big(1-x,x_0^{\rm box}\big),
\qquad
\frac{\partial^2E_{\rm box}}{\partial c_d[j]^2}
=b''\big(x,x_0^{\rm box}\big)+b''\big(1-x,x_0^{\rm box}\big).
$$

With `cd_box_mode: softplus` the same faces are penalised without a barrier:
$E_{\rm box}=\sum_{j\ge1}\big[\operatorname{sp}(-c_d[j])^2+\operatorname{sp}(c_d[j]-1)^2\big]$.
In both cases the weight $w_6$ is applied inside `energy_cd_penalty`, not outside it.

**Initialisation must start clear of the band.** $b$ is active on $(0,x_0^{\rm box})$ and its
curvature grows like $r^2/x_0^2\sim 1/u^2$ as $u\to0^+$, so a control point initialised below
$x_0^{\rm box}$ begins inside a steep bowl. `traj_init.init_temporal_cd` therefore clamps the free control points to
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
curvature disagree about which nodes are active is not a Newton step. Consequences of the hard
gate:

- **the term is not even continuous at $u=-\varepsilon_{\rm mono}$.** The gate switches between
  $u^2$ and $0$ at a point where $u^2=\varepsilon_{\rm mono}^2\ne0$, so the value jumps by
  $\varepsilon_{\rm mono}^2=10^{-18}$ (and the gradient by $2\varepsilon_{\rm mono}=2\times10^{-9}$)
  across that surface. The jump is far below float64's relative resolution on an $O(1)$ energy, so
  it is numerically invisible here — but it is a genuine discontinuity, and the Hessian above is
  the curvature of the active quadratic piece, not the second derivative of a smooth function.
  The $C^2$ alternative that removes this is B2 (§7.1, `mono_delta > 0`), whose hinge
  $\psi_\delta$ is continuous in value, slope **and** curvature at both knots and has no active
  set at all; $\varepsilon_{\rm mono}$ is a threshold, $\delta$ is a smoothing width, and the two
  must not be conflated;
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
   - Solve $N\,c_d=x_{\rm target}$ at collocation points (endpoints + Greville nodes $U[i+1:i+k]$ averaged) using the collocation matrix $N$ (B-spline basis), then clamp the **free** control points to $[\,10\,x_0^{\rm box},\,1-10^{-3}\,]=[10^{-3},\,1-10^{-3}]$ so they start ten barrier-widths clear of the lower face (§2.6). $c_d[0]$ is then set to **exactly $0$** (§0): it is the pinned start, and the box term excludes it (`energy_cd_penalty` uses $c_d[1:]$), so the clamp does not apply to it.
   - The inversion is `traj_init.inv_arclen`, which brackets $S[j]\le d\le S[j+1]$ (search for the *last* index with $S[j]\le d$). Repeated entries in $S$ (zero-length segments) resolve to the right end of the run; $d$ is clamped to $[0,S[-1]]$ so an over-long distance becomes the goal plateau instead of extrapolating the last segment; a zero-length path returns $s=0$.
4. **Feasibility check** `feasibility`: only the IPC-barrier constraints must be strictly inside the feasible region initially —
   - collision: $d_{kl}>2\tau$ (any $k,l$ over `t_coll`);
   - wall: $d(\gamma(s))>d_{\rm wall}$ on the **same** per-span grid the wall energy integrates (`grad_hess._wall_nodes`, §2.3), so a certified state cannot be penalised by the energy on a node the check never saw;
   - box (clog mode only): $0<c_d[j]<1\;(j\ge1)$.
   - If any fails, `repair` (only rescaling $c_d$ or bulging $c_g$, **never moving start/end**) until feasible.
5. **Output** $(c_g^{(a)},c_d^{(a)})_{a=1..N}$ as the solver initial value $x_0$; the feasibility certificate relies on a set of CONFIG keys (`cert_config`), and CONFIG drift warns at load (`print_cert_drift`).

---

## 4. Solve flow (3-round Newton, `optimizer5.optimize`)

- **Round 1 solo**: free one agent at a time, freezing the rest as static obstacles (keep `w_coll`, otherwise they would interpenetrate); attraction participates depending on `solo_attraction`. One PardisoLDLT-Newton per agent, tolerance `tol_solo=1e-6`, cap `max_iter_solo=100`.
- **Round 2 block**: partition agents into blocks. The effective config uses `freeze_block_mode: grid` (fixed 12 m cells; a group is always merged whole into its host cell, never split) with the DOF cap `freeze_max_block_dof: 255` (`freeze_max_block: 40` counts agents and never fires at these scales). `freeze_block_mode: coupling` exists as an alternative. Each block gets its own Newton (`max_iter_block=1000`). Absorbs intra-block residuals only — whatever sits on the *cut* between blocks is left for round 3.
- **Round 3 full**: free all agents simultaneously, one global Newton (`max_iter_full=1000`, `tol_full=1e-6`). "Full" is not a guarantee of reaching the tolerance: the run reports `stage_status['round3'] ∈ {converged, max_iterations, failed, initial_infeasible}`. Hitting the iteration cap reports `max_iterations` — the barrier-induced gradient plateau rises with the number of agents (measured: 5e-08 at 10 agents, 2e-04 at 20, 3.5e-03 at 50 — `changelog/0016`, `0018`), so an absolute threshold is unreachable at scale; `tol_full` itself is never relaxed, which would cut the large scenes short *and* stop the 10-agent case four orders of magnitude early. The label changes nothing about the solver tolerance, iteration count or solution.

**Stage gate.** Before each stage, `optimizer5.ensure_feasible` re-checks the iterate against the constraint set **that stage carries** and, if it violates one, attempts one `traj_init.repair`. If it is still infeasible the stage is recorded as `initial_infeasible` and its Newton is **not started**: every barrier is the IPC $b$, which keeps a non-zero outward gradient down to $u\to0^+$ but whose gradient and curvature blow up there, so a Newton started inside the band stalls instead of climbing out. `stage_status` is written to `solo_once_summary.json`.

Line search uses RobustArmijo + CCD step limiting (`max_step_size`): wall and collision both use sampled bisection to keep the accepted step strictly on the feasible side ($d>2\tau$ for collision, $\mathrm{sdf}>d_{\rm wall}$ for the wall), and $c_d$ box uses the closed-form max step (affine) as a seed. The barrier is finite at every $u>0$, but at the $u=10^{-12}$ clamp it is only $O(10)$ in value
while $b'\sim-10^{12}$ and $b''\sim10^{24}$ (§2.3): an iterate that reaches the clamp corrupts the
Newton direction instead of being rejected, so the bisection's job is to keep the iterate **off
the clamp**, not merely to improve conditioning. The wall energy, the CCD check and the
feasibility certificate all use the same per-span grid (§2.3), so a state certified feasible
cannot hit the clamp on a node the check never saw — see §5. Newton
optionally uses PSD regularization (`newton_reg_weight_min`, etc.).

Step-size failure modes:
- there is no step-size floor: an arbitrarily small cap is a stall signal and is reported as such, never raised to $10^{-10}$ and called a step;
- when the halving search **exhausts its budget** (20 halvings) it returns $0.0$ ("no feasible step"), preserving the current feasible iterate.


---

## 5. What is guaranteed, and what is not

Stated explicitly, because several of these are easy to over-claim.

| claim | status |
|---|---|
| collision-free / wall-clear **on the sampled nodes** maintained by the accepted step | **Yes**, on `t_coll` (141 nodes over $[0,10]$ s) for collision and on the per-span wall grid of §2.3 for the wall — the energy, the CCD check and the feasibility certificate share that one grid. |
| collision-free **between** nodes, or outside the collision window $[0,\,10\,\mathrm s]$ of a $30\,\mathrm s$ trajectory | **No.** `coll_n_t` is a resolution heuristic ($n\ge1+2H v_{\max}/\tau$) on a *nominal* speed; `v_max` is a soft box, not a proven bound. The step limit is a sampled halving search (`max_step_size`), **not** continuous CCD. |
| the wall term is a true metric signed distance | **No.** It is a bicubic ($C^2$) interpolating B-spline through a vertex field that is $-1$ inside obstacles, $0$ on the mixed-neighbourhood band, and $\ge 1$ outside — see §2.3.1 for the construction. `sdf − d_wall > 0` is **not** "0.4 m of geometric clearance". |
| the agent reaches its goal, or that $s(T)=1$ | **No.** Nothing enforces $s(T)=1$; the target term pulls $c_g[-1]\to p^*$. Whether the agent arrives is measured, not guaranteed. |
| monotonic time ($ \dot x\ge0$) strictly | **No.** It is a sampled soft penalty on $T\dot x$ at 40 nodes, and its active-set gate makes it discontinuous at $u=-\varepsilon_{\rm mono}$ (§2.7). |
| convexity, or global optimality | **No.** The barriers are non-convex (their Hessian has negative tangent curvature near contact) and the composite is non-convex. |
| Newton converges | **Only locally.** With `k=4` and attraction on, round 3 converges to $\|\nabla E\|=5.0\times10^{-7}$ in 78 iterations, and round 2 alone exits at $8.6\times10^{-7}$ (round 3 then takes 1 iteration). But the composite is still badly conditioned near contact: with the IPC barrier the $q$-chain of §2.4 leaves $-b'(u)/(4d^3)\sim x_0^2/(4d^3u)$, which diverges as $u\to0^+$. Conditioning, not smoothness, is what decides. |
| infeasible start is recovered automatically | **Partly.** `repair` can rescale $c_d$ and bulge $c_g$ but **never moves start/end**; a start inside an obstacle is reported as `initial_infeasible` and its stage is skipped rather than optimised. |

---

## 6. Correspondence with the symbolic document

`loss.py` uses sympy to render the above formulas into LaTeX (`python loss.py`); its Notation / Velocity / Length / Target / Wall / Collision / Attraction sections are the symbolic version of §1–§2 here. This document additionally fills in: **the actual config constants the code uses, the quadrature grids, initialization and pinned DOFs, and the 3-round solve structure** — parts that `loss.py` does not write out. `loss.py` prints to stdout and writes no file; it is the symbolic reference, not the source of this Markdown.

---

## 7. Traceability: term → code → domain → nodes → test

`cpp/` names are the same identifiers in `cpp/grad_hess_core.cpp`; the Python column is `grad_hess.py`. Quadrature weights are always trapezoidal (`quad_weights`, endpoint half-weight).

| Energy | Effective formula (this config) | Value | Gradient | Hessian / COO | Domain & branches | Nodes / weights | Tests |
|---|---|---|---|---|---|---|---|
| 0 velocity | $h(\max(\\|\dot p\\|,\varepsilon))$, $h=(\mathrm{sp}(\beta(\cdot-v_{\max}))/\beta)^2$ — **one-sided upper**, no lower face — $\varepsilon=10^{-12}$, $v_{\max}=2.1$, $\beta=100$ | `energy_velocity` | `grad_velocity` | `hess_velocity` | 3 branches: $\\|\dot p\\|<\varepsilon$ const $\Rightarrow g=H=0$; $=\varepsilon$ kink (flat side, no classical Hessian); $>\varepsilon$ smooth | `viz_n_t`=40 | `checks/test_velocity_clamp.py` |
| 1 length | $\sum_m\\|\gamma(s_{m+1})-\gamma(s_m)\\|^2$ (squared-chord **regularizer**, not arc length) | `energy_length` | `ana_grad_length` | `ana_hess_length` | all $s$; quadratic in $c_g$ | `len_n_samples`=300 | `checks/test_deriv_terms.py` |
| 2 target | $\\|\gamma(1)-p^*\\|^2$ | `energy_target` | `ana_grad_target` | `ana_hess_target` | $s=1$ only; $c_g$ only | single point | `checks/test_arclen_start.py` (T07) |
| 3 wall | $b(\mathrm{sdf}(\gamma(s))-d_{\rm wall},\,x_0)$, IPC barrier (§2.3) on the spline SDF $d$ (§2.3.1), $d_{\rm wall}=0.4$, $x_0=0.06$ | `energy_wall` | `ana_grad_wall` | `ana_hess_wall` | $0$ for $\mathrm{sdf}-d_{\rm wall}\ge x_0$; smooth bowl on $(0,x_0)$; $+\infty$ as $u\to0^+$, no constant branch | per-span `_wall_nodes` ≈300 | `checks/test_barrier_domain.py` |
| 4 collision | $b(d_{kl}-2\tau,\,x_0)$ official IPC barrier, **normalised** form ($\kappa=1/x_0^2$), over the clique, $\tau=0.3$ (contact $d=0.6$), $x_0=0.06$ | `energy_collision` | `ana_grad_collision` | `ana_hess_collision` | $0$ for $d\ge2\tau+x_0$; smooth bowl on $(2\tau,2\tau+x_0)$; $+\infty$ as $d\to2\tau^+$ (no $10^9$ cliff) | `t_coll`=141 on $[0,10]$ s | `test_barrier_domain`, `test_coll_barrier`, `test_ccd_contact` |
| 5 attraction | pseudo-Huber on the excess $e=\max(d_{kl}-\sigma,0)$: $\sigma^2(\sqrt{1+e^2/\sigma^2}-1)$, $\sigma=1.2$; all pairs in each `attraction_constraints` group, over that group's window; **MEAN** form (÷$\sum w$ ÷$G$ ÷$(m-1)$) | `energy_attraction` | `ana_grad_attraction` | `ana_hess_attraction` | exactly 0 for $d\le\sigma$ (value and gradient); grows $\sim\sigma e$ (energy **unbounded**, linear in $d$) outside; **gradient** saturates at $\sigma$; only $C^1$ at $d=\sigma$ ($b''$ jumps $0\to1$) | `attr_n_t`=40 per window | `test_deriv_terms`, `checks/diag_attraction.py` |
| 6 $c_d$ box | $b(c_d[j],x_0^{\rm box})+b(1-c_d[j],x_0^{\rm box})$ (IPC, §2.3), $j\ge1$, $x_0^{\rm box}=10^{-4}$ | `energy_cd_penalty` | `ana_grad_cd_penalty` | `ana_hess_cd_penalty` | $c_d[1:]$ only — the pinned $c_d[0]$ is excluded | none (affine; closed-form step cap) | `test_arclen_start` (T07), `test_deriv_terms` |
| 7 mono | $\mathrm{relu}(-u)^2$, $u=T\dot x(t)$, active where $u<-\varepsilon_{\rm mono}$, $\varepsilon_{\rm mono}=10^{-9}$ | `energy_xdot_mono` | `ana_grad_xdot_mono` | `ana_hess_xdot_mono` | hard switch at $u=-\varepsilon$ $\Rightarrow$ value jumps by $\varepsilon^2=10^{-18}$: **not continuous** there, let alone $C^1$; PSD on the active set | `viz_n_t`=40 | `test_deriv_terms` |

Free-block assembly (what the solver actually calls): `grad_hess_cpp.{energy_free_flat, grad_free_flat, hess_free_coo_flat}` → C++ `energy_free` / `grad_free` / `hess_free_coo`; the COO triplets drop pinned indices, are summed into CSC, and handed to `polysolve.minimize`. Zero-weight terms are **skipped before evaluation** in both backends, so a disabled term can neither contribute nor block a step.

## 7.1 B-stage candidates (implemented, OFF by default)

These change the energy shape. They are **not** the default and must not be described as the
model without saying so. Each is gated by a config key, exists in **both** backends, and has
its own test.

### B4 — stable softplus (always on; numerically equivalent, no model change)

$$\operatorname{softplus}(z)=\max(z,0)+\log\!\bigl(1+e^{-|z|}\bigr)$$

`grad_hess.softplus` and `cpp::softplus` use this one identity: no threshold, no overflow
(`exp` always sees a non-positive argument), and exactly `sigmoid`'s antiderivative everywhere,
so value and derivative always come from the same expression. The two backends agree bitwise to
$\sim10^{-16}$.

### B2 — C² monotonicity (`mono_delta: δ > 0`, default `0`)

With `mono_delta = 0` the term is the A-stage $\mathrm{relu}(-u)^2$ behind the hard gate
$u<-\varepsilon$ ($\varepsilon$=`cd_mono_xdot_eps`), which is **discontinuous** at
$u=-\varepsilon$: the value jumps by $\varepsilon^2$ there (§2.7).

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

With $\eta=\sigma(\beta_v r)$, the velocity density becomes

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

$r$ is the **physical** squared-speed excess (units m²/s²): no normalisation scale is applied. $\beta_v$ is **not** `vel_beta` — `vel_beta` is a width on a *speed*
(units s/m), $\beta_v$ a width on a *squared speed* (units s²/m²) — so 100 must not be assumed
to mean the same thing.

Implemented in **both** backends. Verified by `checks/test_velocity_b1.py`, which deliberately
tests at $v_{\max}=1.0$ rather than the shipped 2.1: every speed in this scene is below 2.1, so
at the shipped value both this density and the default box are numerically inactive and every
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
$E(x_{\rm opt})$ $8.340466\to8.338064$, round 3 still 1 iteration.

**Not adopted.** At $k=4$ the initial gradient is $\|\nabla E(x_0)\| = 3.65$. Raising either
order changes the **function space**: a saved checkpoint must never be reinterpreted at a new
order, and every baseline has to be re-recorded. The $k$ split is also not provably
bit-identical across rebuilds (`-ffast-math` gives no cross-build bit-reproducibility — OPEN-1):
two runs of the split tree reproduce each other exactly and round 1 and $E(x_{\rm opt})$ match,
but the round-2 exit $\|\nabla E\|$ differs in its last digits ($8.6\times10^{-7}$ vs
$1.2\times10^{-6}$).

Raising either order changes the **function space**: a saved checkpoint must never be
reinterpreted at a new order, and every baseline has to be re-recorded.

## 8. Tests that back this document

All of the following exit non-zero on failure (they `assert`; a printed "OK" is not a pass).

| script | covers |
|---|---|
| `checks/test_deriv_terms.py` | every term, autograd vs analytical vs cpp, **on the free DOFs** |
| `checks/test_velocity_clamp.py` | T02/T03: the $\max(\\|\dot p\\|,\varepsilon)$ ball — zero $g/H$ inside, local constancy, scalar oracle, kink at $\varepsilon$ |
| `checks/test_arclen_start.py` | T06/T07: `inv_arclen` (the $S=[0,1,3]\Rightarrow0.25$ counter-example, degenerate/over-long/zero-length), $c_d[0]=0$, $p(0)=\text{start}$, box excludes $c_d[0]$ |
| `checks/test_barrier_domain.py` | T08: IPC barrier branches (inactive side, active bowl, penetration clamp), and the `initial_infeasible` stage gate |
| `checks/test_free_entrypoints.py` | flat↔Trajectory bitwise, COO pattern/values, `pos_cache` neutrality |
| `checks/test_ccd_equiv.py`, `test_ccd_contact.py`, `test_coll_barrier.py` | step-size conservativeness, contact feasibility, barrier derivatives |
| `checks/diag_effective_config.py` | T01/T16: dumps HEAD, environment, the built extension's hash, the effective config and the resolved node counts (the source of the numbers in §0.0) |
| `checks/diag_attraction.py` | independent finite-difference oracle for the attraction term |
