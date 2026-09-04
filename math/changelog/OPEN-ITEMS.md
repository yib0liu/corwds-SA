# open items

Things found but deliberately not fixed yet. Each entry: what, evidence, why it matters,
what to do. Move to a numbered changelog entry when done.

Items are labelled `OPEN-1`, `OPEN-2`, ... purely so changelog entries can point at them;
the numbers carry no priority. A closed item keeps its number and gains a link to the
changelog entry that closed it, so old references stay valid.

---

## ⚠️ Highest priority — active work (mono / c1 / vref)

These three are the **current focus, above every other OPEN item below**. They are planned
improvements (not bugs), and follow the design doc given for them (mono = beta-ReLU replacing
softplus; c1 = pin `c_g[1]`/`c_d[1]` so multi-segment optimization is C1-continuous; vref =
length-independent c_d init + inter-round **full (direction + magnitude) C1**). Execute in order
**Step 3 (mono)
→ Step 2 (c1) → Step 1 (vref)**, each verified and reported before the next starts.
Helper-placement rule: a helper used only by `sim/` lives in `sim/`; one also used by `math/`
lives in `math/`.

**Confirmed decisions (2026-08-25).**
- mono uses the *smoothed* **beta-ReLU** `(softplus(βz)/β)²` with `β = mono_beta = 50` — NOT a
  hard `relu(z)²` (the kink at 0 would break C∞ and hurt Newton). `1/β ≈ 0.02` stays below
  typical c_d spacing, so the old `softplus(z)²` constant bias (~0.92 even when strictly
  increasing) is removed while staying smooth.
- c1 seam continuity is **full C1 (direction + magnitude)**: the new segment's start takes the
  previous segment's end velocity as a *vector* — direction via `c_g[1]`, magnitude via `c_d[1]`.
  **No SDF fallback**: a seam merely continues an already-feasible prev-end motion, so it does not
  hit a wall (per design decision 2026-08-25).
- `weights` stays **8-dimensional**. These three tasks touch the mono *formula*, the *pin mask*,
  and the *sim init* only — they do NOT add any new energy weight.
- vref's arc length `L` is sampled **once at init only** and never updated during optimization
  (preserves the `c_g,c_d` gradient-independence assumption in `grad_hess`).

### OPEN-7 — mono: softplus → beta-ReLU (Step 3, math/)

**Priority:** highest. **Status:** open.

**What / why.** The c_d monotonicity penalty is `mono = _softplus_sq(cd[:-1] - cd[1:])`
(`softplus(z)²`). Because `softplus(0)² ≈ 0.48`, even a strictly-increasing cd is charged
≈0.92, and the term *encourages acceleration* (larger gaps preferred). Replace with the
smoothed **beta-ReLU** `(softplus(βz)/β)²`: for z≤0 it is ≈0 (bias removed), for z>0 it
penalises z²; still C∞, so Newton is unharmed. `β = mono_beta` (default 50); 1/β is the
smoothing width and must stay well below typical c_d spacing.

**Files (all math/, since mono lives in the math energy).**
- `grad_hess.py`: add `mono_beta()`, `_mono_pen` / `_d_mono_pen` / `_d2_mono_pen`; replace the
  3 mono call sites in `energy_cd_penalty` / `grad_cd_penalty` / `hess_cd_penalty`.
- `cpp/grad_hess_core.{h,cpp}`: add `mono_pen` / `d_mono_pen` / `d2_mono_pen`, process-wide
  `g_mono_beta`, and `set_mono_beta` / `get_mono_beta`; replace the 3 sites in
  `energy/grad/hess_cd_penalty`.
- `cpp/bindings.cpp`: call `set_mono_beta` from the Python side (once per Problem).
- `config.yml`: add `mono_beta: 50.0`.

**Verify.** New `checks/test_mono.py`: (1) Python `ana` vs `autograd` for `mono_pen` ≈1e-17;
(2) C++ `full` vs Python `full` with only the mono weight non-zero → ΔG/ΔH ≈1e-15;
(3) **strictly-increasing cd ⇒ mono energy ≈0** (bias gone, vs old ~0.92);
(4) tune `mono_beta` and confirm the curve matches `checks/mono_penalty_restored.png`.
Rerun baseline, report the E(x_opt) shift.

**Quick mode comparison (historical, no new runs).**
- **softplus (`softplus(cd[j]-cd[j+1])^2`)**: smooth, but it penalizes control-point order (a surrogate), not the physical constraint `x_dot>=0`; it also has non-zero baseline around zero-gap, which can bias toward larger spacing.
- **c2hinge (on `cd[j]-cd[j+1]`)**: removes most softplus baseline and keeps a quadratic tail, but still acts on control-point differences; `cd` monotone is sufficient but not necessary for `x_dot>=0`, so it is still an indirect proxy.
- **xdot (`relu(-T*x_dot)^2`)**: directly penalizes what we really need (`x_dot<0` only), dimensionless after `T` scaling, and gives piecewise-constant PSD curvature on the active set (`u<=eps`), which is the most Newton-friendly in practice.

**Historical evidence paths.**
- Init monotonicity diagnostics: `tmp/check_mono.py`, `tmp/mono.py`, output `tmp/mono.txt`.
- Current mode choice rationale/comments: `config.yml` (`cd_mono_mode: xdot` block).
- Python/C++ consistency experiment (same script loop over `softplus/c2hinge/xdot`, run in prior session): command-line history in this task; key observed result was `xdot` Hessian mismatch reduced from ~`8.1e+01` to ~`6.25e-13` after the `u<=eps` kink handling alignment, while `softplus/c2hinge` stayed at numerical-noise level.

**Conclusion (math + engineering):** `xdot` is currently the most viable mono form because it enforces the target constraint directly, avoids proxy bias, and has the cleanest Hessian structure for stable Newton steps.

### OPEN-8 — c1: pin c_g[1]/c_d[1] for C1 continuity + n_spans_temporal=2 (Step 2, math/)

**Priority:** highest. **Status:** open.

**What / why.** Only `c_g[0]` (and `c_d[0]` under spline) is pinned today ⇒ C0 only. Endpoint
derivatives are `γ_s(0) ∝ (c_g[1] − c_g[0])` and `ẋ(0) ∝ (c_d[1] − c_d[0])` (verified
numerically at k=3), so C1 needs `c_g[1]` and `c_d[1]` frozen too. Extend `_pin_mask`; also
raise `n_spans_temporal 1→2` because otherwise, after freezing `c_d[0],c_d[1]`, only 1 temporal
DOF remains and the speed profile degenerates.

**Files (math/).**
- `optimizer5.py` `_pin_mask`: pin `c_g[0],[1]` when `n_cg>=4`; `c_d[0],[1]` when `n_cd>1`.
  Downstream `_mask` / `_pack_mask` / `_remap` / the C++ `free_agents` path are all *derived*
  from `pin`, so no C++ change is needed. Before freezing, set `c_g[1]/c_d[1]` to the
  C1-matching value (single round = the init value; multi-round = full vector C1 injected from the
  previous segment's end velocity, see OPEN-9). For a standalone (no-prev) round the frozen value
  is just the natural init, so baseline loses 3 DOF/agent — report any E(x_opt) shift as expected
  behaviour, not a regression.
- `config.yml`: `n_spans_temporal: 1 → 2`.

**SDF fallback: NONE.** A seam continues an already-feasible prev-end motion, so the frozen
  start (carrying the prev-end direction) does not hit a wall; no fallback to freezing-only-`c_0`.

**Verify.** Seam scenario: solver DOF −3/agent; `x` and `p_dot` numerically **full C1** (direction
  + magnitude) across the seam.
Rerun baseline: still converges, report the E(x_opt) shift and wall/collision feasibility;
measure the `n_spans_temporal=2` Hessian-overhead delta.

### OPEN-9 — vref: length-independent c_d init + inter-round full (direction+magnitude) C1 (Step 1, sim/ only)

**Priority:** highest. **Status:** open.

**What / why.** `cd = linspace(0,1)` makes speed ∝ arc length L (farther = faster). Replace with
the Greville approximation `cd_j = min(1−ε, ξ_j · v_ref·T / L)` so the initial speed ≈ `v_ref`
and is decoupled from L and T. `ξ_j` = Greville abscissae of the open-uniform B-spline; `L` =
the **actual spline arc length** of `cg` (`∫‖γ_s(s)‖ds`, sampled ~300 pts) — NOT the A* polyline
(the fitted spline is shorter). Multi-round: the new segment's start is **full C1** with the previous segment's end velocity
(vector). Concretely, at round init (in `sim/`, math stays read-only): set `c_g[1] = c_g[0] +
(c_g_prev[−1] − c_g_prev[−2])` so the start spatial tangent equals the prev end tangent
(**direction** C1), and set `c_d[1] = v_prev_end · T · (U_k−U_1) / ((k−1)·‖γ_s(0)‖)` from the
prev end speed (**magnitude** C1). Both are frozen by OPEN-8's pin mask, so the seam stays C1
through optimization. Record each round's end velocity `v_end` (vector) for the next round. Allow
plateaus (=speed 0, e.g. at goal) — **no
monotonic fix**: the `min(1−ε,·)` cap makes every cd point past the point where the agent would
reach the goal *overlap at `1−ε`*, i.e. the agent has stopped at the goal (this is exactly "init
by average speed v_ref; if that finishes before T, pile the leftover cd points at the end = not
moving"). The in-motion portion always moves at ≈ v_ref **regardless of how large T is**; T only
decides whether/where the plateau starts. `L` is computed **once at init only** (never updated during optimization, to
preserve `c_g,c_d` gradient independence). Record each round's end speed `v_end` for the next
round.

**Files (sim/ only — math/ stays read-only).**
- `sim/sim_config.json`: add `v_ref: 1.0`.
- `sim/run_world.py`: add `init_temporal_cd(L, T, v_ref, v_prev_end)` + helpers
  `_spatial_arclen` and `_greville_points_open_uniform`. Helpers live in `sim/` because only
  sim uses them (per the placement rule above).

**Verify.** Numerical probe `L∈{3,6,12,22} × T∈{5,10}`: initial `v_mean ≈ v_ref` (vs current
0.6/1.2/2.4/4.4). Run `one_round` / `mini`: compare speed curves before/after optimization;
check the "slows down over time" artefact is gone. Multi-round seam: speed magnitude continuous.

---

## OPEN-1 — `-ffast-math` is enabled on the C++ extension

**Status:** open. Logged 2026-08-10.

`cpp/setup.py`:

```python
extra_compile_args=["-O3", "-ffast-math"]
```


`-ffast-math` implies, among others:

| flag | meaning | risk here |
|------|---------|-----------|
| `-ffinite-math-only` | compiler may assume NaN/Inf never occur | the barrier returns `1e9`; weighted sums of it can overflow to Inf. polysolve's `nan_free_step_size` / `checking_for_nan_inf` guards rely on real IEEE NaN semantics for the values **we** hand back |
| `-freciprocal-math` | `a/x` → `a·(1/x)` approximation | `clog_energy` computes `-(x-x0)²/x·log(x/x0)` with `x` down to ~4e-6 (measured: pair (11,63) at d=0.0017 → x=d²=2.9e-6). Precision loss is worst exactly at the barrier |
| `-fassociative-math`, `-fno-signed-zeros` | reassociation,±0 equivalence | reduction order in the pair/sample accumulation loops becomes unspecified; bit-reproducibility of our equivalence tests is not guaranteed across builds |

Mitigating facts:

- Everything is `double`: `grep` for `float` / `float32` / `py::array_t<float>` /
  `std::vector<float>` across `cpp/*.cpp` and `cpp/*.h` returns **0 hits**.
- torch default dtype is float64 (`utils.apply_torch_defaults` → `torch.set_default_dtype`,
  config `dtype: float64`).
- We have no `isnan` / `isfinite` / `isinf` of our own in `cpp/`, so no guard of ours can be
  optimised away.
- polysolve is a separately built package, so its own NaN guards are compiled normally.
- `linear solve residual 2.5182e-13` — the factorisation itself is clean.

Suspicious observation that may or may not be related: every polysolve status line prints
`1/2Δx^THΔx=nan`. It is not in the stopping criteria so it does not affect behaviour, but
the source of that NaN has not been traced.

**To do:** rebuild with `["-O3", "-fno-math-errno"]` (or at minimum
`["-O3", "-ffast-math", "-fno-finite-math-only"]`), then:

1. re-run `checks/test_ccd_equiv.py` and `checks/test_flat_glue.py` — do any numbers move?
2. re-run `check_cpp_full` (`verify_grad_hess: true`) — does ΔE / ΔG / ΔH change?
3. measure the assemble cost delta with `checks/prof_glue.py`.

If the performance cost is small (expected: a few percent, the hot loops are memory-bound,
not transcendental-bound), drop `-ffast-math` permanently.

---

## OPEN-2 — collision has no body-width offset; wall does

**Status: CLOSED by [0005](0005-coll-barrier-and-cleanup.md), 2026-08-10.**

Resolution: `coll_tau` is the body half-width, the same quantity as `d_wall`, and a pair
subtracts it twice. Collision now uses `clog(d − 2*coll_tau, coll_x0)`, structurally
identical to the wall's `clog(d_sdf − d_wall, wall_x0)`: contact at `d = 2*coll_tau`, active
band `(2*coll_tau, 2*coll_tau + coll_x0]`, 1e9 dead branch at and below contact. Everything
is parameter-driven; the config has since moved `coll_tau` from 0.4 to 0.3, i.e. contact
0.8 → 0.6, with no code change. `clog_energy` / `clog_and_derivs` were not modified, and no
C¹ extrapolation was added — that idea is withdrawn as over-engineering. The
infeasible-initial-state problem it was meant to paper over is tracked as OPEN-3 below.

---

## OPEN-3 — the initial configuration is not space-time feasible

**Status: CLOSED by [0006](0006-feasible-init-solo-coll-stateless-problem.md), 2026-08-10.**

Resolution: fixed at the source. `agent_init` now rejects a sampled agent whose initial
trajectory comes within `2*coll_tau + pair_margin` of an already accepted one, so the written
JSON is feasible for the strict barrier by construction: 0/4950 dead pairs, `min_t d = 0.6346`,
`E(x0) = 5.536524e+02` instead of 1.973109e+11. Round 1 keeps `w_coll` and is handed every
agent (`free_agents=[ai]`) so it preserves the invariant instead of breaking it. Neither
workaround listed here was used — no Phase-1 solve, no τ continuation, no barrier softening.
Two claims made in the old text were wrong and are corrected in 0006: shared `cd` is not the
mechanism, and solo was not shown to destroy feasibility at the time it was asserted.

---

## OPEN-4 — the CCD (`max_step_size`) still re-evaluates frozen agents

**Status:** open. Logged 2026-08-10, re-measured 2026-08-18.

Not to be confused with the reuse that *already* exists. **Within** one call,
`max_step_size_ccd` evaluates `p(t_coll)` once into `P0`, keeps the frozen rows valid for
every alpha, and skips frozen–frozen pairs when building `edges`
(`cpp/grad_hess_core.cpp:1981-1997`, in since `9e80b22`, i.e. before 0007).

What is still missing is reuse **across** calls: the function takes no `pos_cache` argument,
unlike `energy_free` / `grad_free` / `hess_free`. So every call rebuilds `P0` for all
`n_agents` curves even though only the free ones can possibly have moved since the Problem
was constructed — exactly the work 0007's `PosCache` already has cached.

`logs/opt5_full` (100 agents, round 3 included): `max_step_size` = 55.758 s of 340.416 s
(**16.4%**), 3347 calls, 16.7 ms per call. The share has not budged from the 18% first
logged, and it is now the 4th-largest line in the profile.

**To do:** thread the Problem's `PosCache` into `max_step_size_ccd` (signature in
`cpp/grad_hess_core.h:248`, binding at `cpp/bindings.cpp:185`, wrapper at
`grad_hess_cpp.py:234`) so the frozen rows of `P0` are read from the cache instead of being
rebuilt per call. Round 1 is where this pays: 1 of `n_agents` curves is free, so ~99% of the
`P0` build is redundant there. Round 3 is all-free and cannot benefit.

---

## OPEN-5 — round 2 has no global stopping criterion

**Status: CLOSED by round 3 (full unblocked Newton), 2026-08-18.** No changelog entry yet.

Resolution: the residual is now both *measured* and *removed*. Round 2 is followed by a
global diagnostic — `after joint: E=… ‖∇E‖=…`, assembled over ALL DOFs — and then by round 3,
one unblocked Newton solve with every agent free (`free_agents=None`) driven to `tol_full`.
Same round-2 endpoint in all three runs, `agents/a100_map2_feas.json`:

| run | after round 2 | after round 3 | `E_after` |
|-----|---------------|---------------|-----------|
| `logs/opt5_feas3` (no round 3) | `‖∇E‖ = 4.279900e-01` | — | 482.8283 |
| `logs/opt5_full` (`tol_full: 1e-6`) | `‖∇E‖ = 4.279900e-01` | `‖∇E‖ = 1.2600556e-08` | 482.6625 |
| `logs/tol1e-2` (`tol_full: 1e-2`) | `‖∇E‖ = 4.279900e-01` | `‖∇E‖ = 6.3799962e-03` | 482.6625 |

More sweeps were not the answer: `joint_sweeps` is gone from the config (a local constant 1
now), because one global Newton from the near-optimal round-2 point is cheaper than another
BCD sweep, and it converges on the *coupling* terms a block solve can never see. The
per-stage `tol_solo` / `tol_block` / `tol_full` keys supply the tolerance the old text asked
for, and the last two rows show round 3 actually stopping at whichever one is configured.

---

## OPEN-6 — two loose ends in the converged result

**Status:** open. Logged 2026-08-10.

`logs/opt5_feas3`: `[solo71]` hit its 100-iteration cap at `‖∇f‖ = 1.57e-02` (99/100 reached
1e-6), and the wall margin at the optimum is `min(sdf − d_wall) = +0.0183`, i.e. some agent
sits inside the wall barrier's active band (0.40, 0.46] — feasible, but only just, from
+1.2851 at the start. Neither is a violation; both are worth watching if the weights change.
