# 0009 — Energy implementation: A-stage correctness fixes + documented guarantees

Date: 2026-09-12. Tree: HEAD `e3647f2` (working tree dirty, `k: 3→4` and new config keys).
Driver: the "energy implementation correction and math-document sync" specification.
Scope: `grad_hess.py`, `cpp/grad_hess_core.cpp`, `traj_init.py`, `optimizer5.py`,
`grad_hess_cpp.py`, `utils.py`, `verify_grad_hess.py`, `config.yml`, `checks/`,
`ENERGY_DERIVATION_EN.md`. No new dependencies. Nothing committed or pushed.

The goal was **not** "make the loss go down". It was: make value / gradient / Hessian be three
views of one objective, make the failure modes visible instead of silent, and make
`ENERGY_DERIVATION_EN.md` describe what actually runs.

## What changed

### A1 — velocity: the `max(‖ṗ‖, ε)` clamp was only applied to the value
`grad_hess.py` (`energy_velocity`, `_velocity_node_speed`, `grad_velocity`, `hess_velocity`) and
`cpp/grad_hess_core.cpp` (`velocity_node`, `grad_velocity`, `hess_velocity`).

The density is `h(max(‖ṗ‖, ε))`, `ε=1e-12`. On `‖ṗ‖ < ε` that is the constant `h(ε)`, so gradient
and Hessian are **zero**; the code instead fed the clamped speed into `1/speed`, giving
`α = h'(ε)/(2ε) ≈ -20.6` and a Hessian term of order `1/ε`. Both backends now share one
three-way branch (inside / kink / outside); at `‖ṗ‖ = ε` we take the flat side and state that no
classical Hessian exists there.

Numbers: `h'(ε) = -4.12202653e-11`; the old spurious curvature was `h'(ε)/ε ≈ -41.2` per node.
Test: `checks/test_velocity_clamp.py`, which **fails on the old formula** (`|H| = 5.49e+03`
where 0 is correct) — the point being that the test is not vacuous.

### A2 — inverse arc length read the wrong span
`traj_init.py`: the local `sinv` used `searchsorted(S, d, right=False)`, which finds the first
`S >= d` — one segment too far. The spec's counter-example reproduces exactly:
`S=[0,1,3]`, `s=[0,.5,1]`, `d=.5` returned `.375` instead of `.25`.

Extracted as `traj_init.inv_arclen` (so it can be tested separately from the goal plateau) with
`right=True` minus one, `d` clamped to `[0, S[-1]]`, index clamped to `[0, M-2]`, repeated
`S` entries resolved to the right end of the run, and a zero-length path returning `s=0`.

### A3 — `c_d[0]` was `1e-6`, not `0`
`init_temporal_cd` clamped every control point to `[1e-6, 1-1e-3]`, including the pinned start.
Since `s(0) = c_d[0]` exactly, that moved `p(0)` off `start` by `~1e-6·‖γ_s(0)‖`. The clamp is
now applied to the free points only and `c_d[0]` is set to `0`.

Consequence worth knowing: `s(0)=0` sits on the **boundary of the spline's parameter domain**,
where the B-spline is extrapolated on one side, so the energy has a kink in the (never
optimized) `c_d[0]` direction. That is why `verify_grad_hess.py` now compares on the **free**
DOFs (`utils.pin_mask`, moved out of `optimizer5._pin_mask`).

### A3b — the `c_d` clamp floor sat 100x inside its own barrier band (found late, during B3)

`init_temporal_cd` clamped `c_d` to a fixed floor of `1e-6`, while the `c_d` box is a **clog
barrier of width `cd_box_x0 = 1e-4`** — active on `(0, x0]` with curvature `~1/u³`, `u = x/x0`.
So any agent whose initial `c_d` reached the floor started at `u = 0.01`, i.e. 100x *inside* the
band.

Measured with `checks/diag_grad_x0.py` (new): the box term alone contributed
`‖∇E(x0)‖ = 5.58e+04` in the 10-agent no-attraction scene — the **entire** initial gradient; the
perpetrator was one agent at `c_d = 1e-6` while every other term was ≤ 3.6. It surfaced because
changing the spline order changed whether that agent hit the floor, which is how it masqueraded
as an order effect.

Fix: clamp the free control points to `[10 * cd_box_x0, 1e-3]` instead of a fixed `1e-6`, so the
box term is exactly 0 at the start (the upper face was already clear: `P = 1-1e-3` gives
`1-c_d = 10*x0`). `c_d[0]` is still set to exactly 0 afterwards (A3).

Effect: `‖∇E(x0)‖` 5.58e+04 → **3.65** (no attraction) and 5.60e+04 → **7.02e+02** (with
attraction, where the unbounded attraction term now owns the whole gradient, as it should).
`E(x0)` moves 1.119212e+01 → 1.114698e+01 and `E(x_opt)` is unchanged at 8.475934e+00. All 10
tests still pass.

### A4 — illegal states are refused, not optimised
New `optimizer5.ensure_feasible` + `InfeasibleState`. Before each stage the iterate is checked
against the constraint set **that stage carries**; one `traj_init.repair` is attempted; if it is
still infeasible the stage is recorded `initial_infeasible` and its Newton is **not** started
(at and below a clog face the value is the constant `1e9` with zero gradient — nothing there can
descend). `stage_status` is printed and written to `solo_once_summary.json`.

Also corrected two comments that claimed the barrier's `1e9` "pushes" out-of-range components
back (`optimizer5._cd_box_alpha_cap`). It does not; it is a constant with zero derivatives.

### A5 — step-size failure was reported as a step
- `optimizer5._cd_box_alpha_cap` returned `min(1, max(ftb*cap, 1e-10))`: a tiny cap was raised to
  `1e-10` and called a step. Floor removed.
- The Python halving loop and `cpp::max_step_size_ccd` did the same when the search budget was
  exhausted (20 halvings): they returned the last, **untested** alpha floored at `1e-10`. They
  now return `0.0` — "no feasible step", preserving the current feasible iterate.
- New `Problem.sampled_step_check` verifies the candidate itself on the enabled nodes. Named
  `sampled` on purpose: it is not continuous CCD. Off by default
  (`ccd_verify_candidate: false`), because it costs about one extra sampled evaluation per
  accepted step; the CCD already verifies the alpha it returns, just not the smaller ones the
  line search may then try.

### A6 — config, sampling and honest termination
- `traj_init.coll_n_t` had an unconditional `return 120` above its own derived formula. Removed.
  Effective nodes are now **141** (`1 + 2·H·v_max/τ` with `H=10`, `v_max=2.1`, `τ=0.3`).
  **This changes the discrete objective**, so pre/post wall times are not comparable.
  The docstring now calls it a nominal-speed resolution heuristic, not a safety theorem.
- Wall feasibility used 200 `s` samples while the energy used 300. Both now use
  `traj_init.wall_nodes()` (300), so init / repair / restore / energy share one grid.
- `grad_hess_cpp` builds `_S_LEN` / `_WALL_N` at import time, i.e. **before** a `--config`
  override. Added `rebuild_sample_cache()`, called right after the override.
- Added `--no_render` / `render: false`, and `[timing] init+setup / optimize / render` so the
  three phases are separable.
- New `checks/diag_effective_config.py` dumps HEAD, environment, the extension's mtime+hash,
  the effective config and the resolved node counts, and asserts config == built.

### A7 — kept, and now regression-tested
The grid split's "merge a group whole into its host cell" behaviour, the cross-agent mixed
blocks and the sparse COO path, and bicubic SDF interpolation are unchanged. The derivative
checks now use **non-uniform agent shapes** (18/10 `c_g`, 9/5 `c_d`) so a mixed-block error
cannot hide behind a symmetric test.

## Measured effect (10 agents, `a10_map2_feas_b0.json`, `k=4`, attraction on)

| | before | after |
|---|---:|---:|
| round 3 | **1000 iters (cap), ‖∇E‖ = 8.64e-02, not converged** | **78 iters, ‖∇E‖ = 4.96e-07, converged** |
| optimize wall | 303 s | 80 s |
| `E(x_opt)` | 8.5651 | 8.4759 |
| `stage_status` | — | `round1 ok, round2 ok, round3 converged` |

Control without attraction: `E(x0)=1.12e+01`, round 3 = 1 iteration, `‖∇E‖=2.6e-07`, 7 s — i.e.
the same problem is trivial without the attraction term and was not solvable with it.

**Attribution is not established.** The changes are confounded: A2 changes the initialization,
and A6 changes the number of collision nodes, i.e. the objective itself. Separating them needs
an ablation (A1 only / A2+A3 only / A5 only / A6 only), which has not been run. The honest
statement is "the A-stage tree converges where the pre-A tree did not", not "fix X caused it".

## B stage: two of four done, both OFF by default

### B4 — stable softplus (on; numerically equivalent, not a model change)
`grad_hess.softplus` and `cpp::softplus` now both use
`softplus(z) = max(z,0) + log1p(exp(-|z|))`. Previously each had a `|z| > 20` branch while the
derivative used the full sigmoid, so value and derivative came from two expressions near the
switch. No threshold, no overflow, and `sigmoid` is still exactly its derivative. Both sides
were changed together so they keep agreeing to ~1e-16.

### B4 is not cosmetic: it unlocked round 2

Same tree, same config, same inputs; the only numerical change between the two runs below is
B4 (B2 was off, and round 1 came out **bit-identical**, which is the proof that it was off):

| | old softplus (`logs/a10_attr_A6`) | stable softplus (`logs/a10_attr_B`) |
|---|---:|---:|
| round 1 | E=1.044194e+01, ‖∇E‖=7.036762e+00 | identical |
| round 2 | 60.96 s, exits at ‖∇E‖ = **1.33e-01** | **12.97 s**, exits at ‖∇E‖ = **8.61e-07** |
| round 3 | 78 iterations | 1 iteration |
| optimize wall | 80.1 s | **22.3 s** |
| `E(x_opt)` | 8.475934 | 8.475934 |

So the value/derivative mismatch at the `|z|>20` switch was not a rounding curiosity: in the
saturated region the value said `softplus(z)=z` while the derivative said `sigmoid(z)`, and
`_d2_softplus_sq` multiplies the two — i.e. the Hessian fed to Newton was inconsistent with
the objective. That is a plausible mechanism for the documented round-2 symptom (89% of the
time in line search, ~27 trials/iteration, a majority of non-descent directions). It is one
run, not a sweep, so treat it as a strong signal with a coherent mechanism rather than a
proven sole cause.

### B2 — C² monotonicity (`mono_delta: δ`, default `0`)
`mono_delta > 0` switches the mono term from `relu(-u)²` behind the hard gate `u < -eps`
(C¹, kink at `u = -eps`) to `ψ_δ(-u)` — 0 / `z³/(3δ)` / `z²-δz+δ²/3` — continuous in value,
first and second derivative at both 0 and δ, exactly zero on the feasible side, PSD Hessian,
and with **no active set** for energy/gradient/Hessian to disagree on.

`δ` is a smoothing **width** and is deliberately not a rename of `cd_mono_xdot_eps` (a
threshold). It reaches C++ via `set_mono_delta`, a process-wide setter called on every entry —
the same mechanism `coll_x0` uses — so no entry-point signature changed.

Verified in both backends by `checks/test_mono_c2.py` (δ=0.05, term active): knot continuity
~1e-18, `ψ'/ψ''` vs FD oracle 1.5e-11 / 2.7e-11, analytic vs autograd 0, cpp vs python
1.5e-16, eigenvalues [-1.4e-14, 2.75e+02]. The test asserts `min u < 0` so an inactive term
(a comparison of zeros) cannot pass.

### B1 and B3 — specified, not implemented
**B1** (squared speed) removes the `max(‖ṗ‖,ε)` kink entirely by penalising `q = ṗᵀṗ` instead
of `‖ṗ‖`; it needs the four `∇²_z ṗ` blocks (γ_sss for `c_d`–`c_d`, `N''_i` for the mixed
block), i.e. a rewrite of `hess_velocity` in both backends plus `v_scale` / `vel_beta_v`
plumbing.
**B3** (`k_g=5` / `k_d=3`) changes the function space: control-point counts, A* fitting,
`trajectory.py`, `Problem._meta`, the C++ `k_sp`/`k_tmp` args, cache keys, COO sizes, the pin
mask, saved files and reloading all move together, and a partial change silently yields a
different curve.
Both are written up in §7.1 of `ENERGY_DERIVATION_EN.md`. Adopting either should be a separate
measured step, comparing geometry/task metrics and never total `E` across models.

## Not done
- **C stage**: IPC vs the custom barrier, true SDF vs the proxy field, the length model, arrival
  time, and continuous collision certification are all *documented as not guaranteed* (§5 of
  `ENERGY_DERIVATION_EN.md`) but deliberately left as the current semantics — they need a user
  decision.
- `ENERGY_DERIVATION.md` (the Chinese translation) has **not** been updated yet.
- Zero-weight and non-unit-weight tests exist only indirectly; a dedicated T12 is still open.
