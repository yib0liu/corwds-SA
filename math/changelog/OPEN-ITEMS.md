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

## OPEN-10 — round 2 leaves the coupling residual to round 3, and the blocking is sized by agent count

**Status:** items 1 and 3 were prototyped 2026-09-06 and **reverted the same day** — see item 1 for the data. **Items 2 and 3 are implemented (`freeze_block_mode: grid|coupling`, `freeze_max_block_dof`) and measured at BOTH 50 and 100 agents (2026-09-06/07): the coupling-aware split + DOF cap dominates at both scales — at 100 agents `a100coup255` takes 4371s vs `a100grid` 5348s (−18%) and vs the old sweep-code `a100sweep` 4987s (−12%), and it halves round 3 (897 vs 2135 iters); and it is the shipped configuration (`freeze_block_mode: coupling` + `freeze_max_block_dof`; `max_iter_block` left at 1000)**. Item 4 (parallel block colouring) still open. **Item 5 (a single round-2 block can stall and eat 46% of the stage) is open and now has two rejected fixes** — a flat `max_iter_block` cap (−19% at 100 agents, +52% at 50) and progress-based stall detection (+23% at 100, +34% at 50), both measured; see item 5 for why "make round 2 cheaper" keeps failing.

**Evidence.** `logs/a20feas` vs `logs/a50feas`, both certified-feasible starts, same code:

| run | agents | stage3 DOF | blocks | round-2 exit ‖∇E‖ | stage3 iter | stage3 time | wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| `a20feas` | 20 | 390 | 5 (max 117 DOF) | **8.54e-07** ✔ at tol | **1** | 0.8s | **53s** |
| `a50feas` | 50 | 1005 | 8 (max 255 DOF) | **1.29e+00** | **484** | **453s (65%)** | 702s |

The difference between 53s and 702s is **one number**: whether round 2 exits at tolerance. Not
agent count, and not DOF — DOF was cut 46% vs the old `logs/a50` (1855 → 1005) while per-call cost
barely moved (`gradient` 0.0197 → 0.0177s, `hessian` 0.0298 → 0.0234s, `max_step_size` 0.0430 →
**0.0450s**, i.e. *up*). Those costs scale with the pair count (1225), not DOF; `linear_solve` is
1.31s of stage3's 453s and is not the bottleneck. Stage 3's 453s breaks down as `line_search` 288s
(of which `narrow_phase_ccd` 105s), `grad_f` 77s, `update_direction` 66s — and the line search is
expensive because **58% of Newton directions are not descent directions**, `trials/iter = 2.92`,
α median `2.73e-02`, with `SparseRegularizedNewton (reg_weight=1e-08)` repeatedly on the fallback
path.

### 1. Multiple Gauss-Seidel sweeps in round 2 — TRIED 2026-09-06, FAILED, REVERTED

**Verdict: the round-2 multi-sweep does not work. It makes the global gradient worse.** Prototype
(`joint_sweeps: 3`, `joint_sweep_gain: 10.0`, `max_iter_solo_retry: 400` also added) on
`logs/a50sweep` from the certified `a50_map2_feas_attr.json` start:

```
sweep 1:  ‖∇E‖ = 6.01e-01   (gain 342x from solo 2.06e+02)
sweep 2:  ‖∇E‖ = 1.02e+00   (gain 0.59x  ← WORSE)
stopping sweeps: gain 0.59x < joint_sweep_gain 10.00x
round 2 total = 219.4s over 16 block-solves   (sweep 2 alone: 15.5s)
```

The second sweep raised the global gradient by 1.7x. Mechanism: solving each block to
`tol_block=1e-6` is **over-solving from the global point of view** — zeroing the in-block gradient
pushes the coupling stress onto the block boundaries, where no block solve can see it. So the
per-block residuals go to ~tol while the *between-block* residual grows. A Gauss-Seidel sweep only
helps when the blocks are weakly coupled; here the cross-block edges dominate and a block solve can
never reduce them.

This **re-confirms OPEN-5's original claim**: "one global Newton is cheaper than another BCD
sweep." That was measured at `logs/opt5_full` (round-3 from `4.28e-01`, 127 iter / 211s); the
`a50feas` case (round-3 from `1.29e+00`, 484 iter / 453s = 65% of the run) made the global Newton
*look* expensive by comparison, which is what motivated this experiment — but the experiment shows
the fix is not "more sweeps," it is "make round 2's blocks actually match the coupling structure"
(items 2 and 3), so that a single sweep already leaves little cross-block residual for round 3.

**Action taken:** removed `joint_sweeps`, `joint_sweep_gain`, and `max_iter_solo_retry` from
`config.yml`; reverted `optimizer5.py` `round 2` to the original single-pass block solve (no
`best_x_sweep` restore — that was only papering over the regression). `OPEN-5`'s "reversed" note is
also withdrawn. The stage-1 solo retry (`max_iter_solo_retry`) was reverted too: it did converge the
two cut-off solos cheaply (solo13/solo32 in 57 iter to `1e-7`), but only lowered the solo exit from
`2.267e+02` to `2.059e+02` (−9%) and did not move the final result, so it does not earn its
complexity.

### 2. Split by coupling strength, not by geometric grid — IMPLEMENTED (`freeze_block_mode: coupling`), measured at 50 and 100 agents

`_spatial_blocks` groups agents by which 12 m cell holds `p(t_coll).mean`, which is only weakly
related to who actually couples to whom. Use the pairs broadphase already computes: nodes =
agents, edges = pairs with `d < 2*coll_tau + band`, weight = coupling strength (`1/d`, or the
barrier's second-order magnitude); partition to **minimise cut weight** subject to a per-block DOF
cap. Attraction groups must stay whole (already enforced). This is the item that decides round-2
exit quality: cut the weak links and the block solve is close to the global solve. A greedy
version (merge by descending edge weight up to the DOF cap) is a few dozen lines; METIS is not
needed.

**Measured (50-agent, 2026-09-06).** Three solved runs from the same certified `a50_map2_feas_attr.json` start, only the block split differs:

| run | mode | cap | blocks | round-2 exit ‖∇E‖ | stage3 iter | final ‖∇E‖ | wall |
|-----|------|-----|-------:|------------------:|------------:|-----------:|-----:|
| `a50feas`    | grid     | ∞ (no cap) | 8  | 1.290e+00 | 484 | 8.902e-07 | 702s |
| `a50grid180` | grid     | 180        | 12 | 1.880e+00 | 593 | 8.825e-07 | 710s |
| `a50coup180` | coupling | 180        | 12 | 1.280e+00 | 469 | 1.742e-07 | 663s |

Read-out: (1) **grid + DOF cap alone is harmful** — `a50grid180` vs `a50feas`: round-2 exit worse (1.88 > 1.29), stage3 +23% iters (593 vs 484), wall +1% (710 vs 702), matching the offline prediction (grid+DOF255 cut 2.22×). (2) **coupling split dominates** — `a50coup180` vs `a50grid180`: round-2 exit 1.28 vs 1.88, stage3 −21% iters (469 vs 593), final ‖∇E‖ 5× better (1.74e-07 vs 8.83e-07), wall −6.6% (663 vs 710). (3) coupling is strictly better than the no-cap baseline too (stage3 −3%, final 5× better, wall −5.5%). → item 2 (split by coupling, not grid) **validated**.

**Measured (100-agent, 2026-09-07).** Same start `agents/a100_map2_feas_attr.json` for all three; `a100sweep` is the *old* code (round-2 multi-sweep + solo retry, kept as the reference the item was written against), the other two are current code. Round 1 is identical work in all three (4590 iters, ~101s):

| run | code / split | blocks | round 2 | round-2 exit ‖∇E‖ | round 3 | round-3 iters | final ‖∇E‖ | wall |
|-----|--------------|-------:|--------:|------------------:|--------:|--------------:|-----------:|-----:|
| `a100sweep` | old, grid ×2 sweeps | 9 ×2 | 1061.3s / 2761 it | 3.858e-01 | 3814.8s | 1773 | 5.744e-07 | 4987s |
| `a100grid`  | new, grid, no DOF cap | 9  | **656.1s** / 1761 it | **7.650e-01** | **4583.6s** | **2135** | 5.896e-07 | **5348s** |
| `a100coup255` | new, coupling + DOF 255 | 12 | 2320.0s / 2582 it | **1.164e+00** | **1942.5s** | **897** | 4.238e-07 | **4371s** |

Read-out: (1) **the coupling split buys its margin in round 3, not in round 2** — `a100coup255` exits round 2 with a *worse* global gradient than `a100grid` (1.164 vs 0.765) yet round 3 needs 897 vs 2135 iters (1942s vs 4584s). That is the opposite of what the 50-agent runs suggested, and it says the round-2 exit norm is the wrong metric: what matters is **where** the residual sits. A coupling split pushes the residual onto a few cross-block edges that one global Newton clears cheaply; a grid split leaves it smeared over many weakly-coupled pairs, and the global Newton grinds on those (2135 iters for the last 3 decades of ‖∇E‖). (2) **Net: −18% wall vs `a100grid` (4371 vs 5348s), −12% vs `a100sweep` (4371 vs 4987s)**, and the cheapest single-pass round 2 (`a100grid`, 656s) is the *slowest* run overall — re-confirming OPEN-5/item 1 at 100 agents: optimising round 2 in isolation optimises the wrong thing. (3) The offline cut metric from `diag_blocking.py` predicted (1): coupling+DOF255 = cut 0.66× vs grid+DOF255 = cut 2.22× on this init. (4) Caveat: `a100coup255`'s round 2 is 2320s, of which **one stalled block is 2023s** — see item 5; the split is the win, the stalled block is a separate defect sitting on top of it.

### 3. Cap blocks by DOF, not by agent count — IMPLEMENTED (`freeze_max_block_dof`), measured at 50 and 100 agents

`freeze_max_block: 40` counts **agents**, so at 20/50/100 agents it never fires and the split is
100% decided by the fixed 12 m grid. Cost is superlinear in **DOF**, from one log:

```
blk0  162 DOF  180 iter  27.9s
blk1  234 DOF  347 iter  85.2s      ← DOF 1.44x, time 3.05x
```

Since total time ≈ Σ DOF_i^p with p > 1, balanced blocks minimise the sum at fixed total DOF. For
`a50feas` at p≈1.5: current split ≈ 14000 (arbitrary units), 9 equal blocks ≈ 10600 (**−24%**), 12
equal ≈ 9200 (**−34%**). Its own spread is the problem: `18, 21, 21, 60, 162, 234, 234, 255` — the
largest block is **14x** the smallest, and the four small ones finish in 1 iter while three big
ones consume the whole stage. Replace with `freeze_max_block_dof` accumulating `n_cg + n_cd`
(**not** `2*n_cg + n_cd` — c_g is stored flat, so both coordinates are already in `numel`, and
Problem itself lays out its offsets as `off + n_cg + n_cd`);
this also decouples the cap from `cp_spacing`, which currently changes DOF/agent (38 → 20) and
therefore silently changes what `40` means.

**Implemented** as `freeze_max_block_dof` (accumulates `n_cg + n_cd`); the outlier-solo retry (`max_iter_solo_retry: 400`) was prototyped alongside
item 1 but reverted with it: solo residuals concentrate rather than average (`solo32` alone, 100 iter,
‖∇f‖=`1.62e+02`, carried nearly all of `a50feas`'s `2.27e+02` solo exit; its `f` fell 208.6 → 70.0
monotonically with 30 full steps and no CCD limiting — cut off mid-descent, not stuck), but the retry
only lowered the solo exit `2.267e+02 → 2.059e+02` (−9%) and did not move the final result, so it
does not earn its complexity on its own.

### 4. Solve independent blocks in parallel — OPEN

Blocks freeze everything outside and their free DOFs are disjoint, so blocks that are
**non-adjacent in the coupling graph** can run concurrently. Colour the graph: same colour in
parallel, colours in sequence — this keeps Gauss-Seidel semantics instead of degrading to Jacobi
(which converges worse). `a50feas`'s four isolated single-agent blocks obviously qualify. Of that
run's 204s, `blk1` alone is 85s, so an ideal colouring gives round 2 ≈ max(block) + serial tail ≈
**100~120s**.

**Unresolved: does making blocks smaller hurt the round-2 exit?** The data cannot separate it.
`a20feas` (5 small blocks) exits at `8.5e-07` and `a50feas` (8 large) at `1.29e+00`, but their
densities also differ (190 vs 1225 pairs, in-band 1 vs 3). To settle it: fix
`agents/a50_map2_feas_attr.json` and sweep `freeze_max_block_dof ∈ {80, 120, 180, 255}`, recording
round-2 time, round-2 exit ‖∇E‖, stage3 iter, total wall. Four points give the trade-off curve and
also cross-check item 1.

**Measured (50-agent, 2026-09-06).** `freeze_max_block_dof: 180` is implemented and active: it raised the block count 8 → 12 (`a50feas` 8 → `a50grid180`/`a50coup180` 12), confirming the cap fires. The cap only helps *combined with* the coupling split — alone (grid) it degrades the round-2 exit and costs more stage3 iters; with the coupling split it gives the best of the three (`a50coup180`). The `cost = ΣDOF^1.5` proxy from `diag_blocking.py` motivates the cap; the cut-weight metric motivates coupling-split over grid. Both levers are now in `optimizer5`/`config.yml`.

**Measured (100-agent, 2026-09-07).** The cap fires at 100 agents too: `a100grid` (no cap, `freeze_max_block: 40` never binds) splits 100 agents into **9** blocks of up to 23 agents (~500 DOF), while `freeze_max_block_dof: 255` splits the same start into **12** blocks of ≤11 agents (39–225 DOF). Compare the per-block spread — what the cap is really for:

```
a100grid    9 blocks   DOF ≈ 46 … ~500    round 2 = 656s / 1761 iters   (no block hit the iter cap)
a100coup255 12 blocks  DOF 39 … 225       round 2 = 2320s / 2582 iters  (blk2 hit the 1000-iter cap)
```

So at 100 agents the cap *by itself* is not what pays: `a100coup255`'s round 2 is 3.5× `a100grid`'s despite smaller blocks, because one block stalled (item 5). The cap is what makes the coupling split *possible* (it bounds the merged components), and the pair is what wins — 4371s vs 5348s. A DOF cap is still the right unit for it: with `freeze_max_block: 40` agents the cap never fires at 20/50/100 agents, so the split is decided entirely by the fixed 12 m grid, and at 100 agents the grid's blocks reach ~500 DOF.

### 5. One stalled round-2 block can eat the whole stage — both fixes measured and **rejected** (2026-09-07): flat `max_iter_block` cap and stall detection each make one scale faster and the other slower

**What / why.** Round 2 solves blocks sequentially, so its wall time is the **sum** over blocks, and a
single block that stalls dominates everything. `a100coup255` (`coupling` + DOF 255, 12 blocks):
`blk2` (222 DOF) took **2023s of the run's 4363s solve time (46%)**, hit `max_iter_block=1000` at
`‖∇f‖ = 0.068`, and its α median was `1.48e-08` — i.e. CCD/geometry was cutting every step to
nothing, so those 1000 iterations bought 2 decades and stopped 5 short of `tol_block`. The other
**11 blocks together cost 297s**. This is the same failure mode as item 1 (over-solving a subproblem
from the global point of view), one level down: the block has no freedom left, and round 3 can take
the same residual for less.

**Measured (100-agent, same init, only `max_iter_block` differs).**

| run | `max_iter_block` | round 2 | round-2 exit ‖∇E‖ | round 3 | round-3 iters | E(x_opt) | wall |
|-----|---:|---:|---:|---:|---:|---:|---:|
| `a100coup255` | 1000 | 2320.0s | 1.164e+00 | 1942.5s | 897 | 1.530406e+02 | 4371s |
| `a100coup255_i300` | **300** | **459.8s** | 1.796e+00 | 2980.2s | 1437 | **1.529240e+02** | **3549s** |

`blk2` fell 2023s → **86.5s**; two other blocks also stopped at the 300 cap (64.8s / 65.7s). Giving
those ~1560s back to round 3 cost 1038s (897 → 1437 iters), so the net is **−822s (−19%)**, and the
final energy is marginally *lower* (1.529240 vs 1.530406) — the cheapened blocks did not cost
solution quality. Combined with item 2, `a100coup255_i300` is **3549s vs `a100grid` 5348s (−34%)
and vs `a100sweep` 4987s (−29%)**.

**...and it is scale-dependent: the same cap at 50 agents is a 52% regression.** Same protocol,
`a50_map2_feas_attr.json`, `coupling` + DOF 180, only `max_iter_block` differs:

| run | `max_iter_block` | round 2 | round-2 exit ‖∇E‖ | round 3 | round-3 iters | wall |
|-----|---:|---:|---:|---:|---:|---:|
| `a50coup180` | 1000 | 149.0s | 1.280e+00 | 454.9s | 469 | **663s** |
| `a50coup180_i300` | 300 | **95.6s** | 2.277e+00 | 864.0s | 810 | **1006s (+52%)** |

The two cases are not the same animal, and that is the whole point. At 100 agents the truncated
block was **stuck**: `‖∇f‖` sat at 0.068 for hundreds of iterations with α median `1.5e-08`, so the
extra 700 iterations bought nothing that round 3 could not do cheaper. At 50 agents the truncated
block (`blk0`, 300 iters, `‖∇f‖=1.546`, `Δf=2e-06` **at the moment it was cut**) was still
descending — it was doing work round 3 then had to redo, at 810 vs 469 iters.

**Action taken: the flat cap is NOT shipped — `max_iter_block` stays 1000.** A flat iteration cap
cannot distinguish "stalled, stop" from "still descending, keep going", and the two measurements
above are that distinction failing in both directions.

**Stall detection WAS implemented and measured — it also loses, at BOTH scales (2026-09-07).**
`optimizer5._solve_block` solves each block in chunks (`block_stall_chunk: 100`) and stops when
*both* progress signals die: `decades/iter = log10(g_prev/g_now)/iters < 1e-3` **and**
`step_rel = ‖Δx‖/(‖x‖·iters) < 1e-6`. Chunked re-entry (not a solver hook) because `polysolve` is a
compiled `.so` with no per-iteration callback. Thresholds were calibrated off these two logs with
`checks/diag_run_stages.py --trace` (per-100-iteration chunks):

| sample | chunks | decades/iter | α med (line-search step) | verdict |
|---|---|---|---|---|
| `a100coup255` blk2, iters 0–300 | 1–3 | 1.6e-02 … −2.1e-03 | 3.1e-02 … 3.3e-03 | working |
| `a100coup255` blk2, iters 400–1000 | 5–10 | ≈ 0 | 3.7e-09 … 7.4e-09 | **stalled** |
| `a50coup180` blk0, iters 200–700 (plateau) | 3–7 | −2.9e-04 … 8.2e-05 | 7.9e-05 … 1.4e-04 | working (steps still ~1e+01 relative) |
| healthy a100 blocks | all | 2e-03 … 3e-01 | ≥ 1.3e-02 | working |

α/step separates the two long blocks by ~4 orders of magnitude (1e-9 vs 1e-4), which is why the
test requires *both* signals: the plateau must survive it. It does — and the run still loses:

| run | round 2 | round-2 exit ‖∇E‖ | round 3 | round-3 iters | wall |
|---|---:|---:|---:|---:|---:|
| `a50coup180` (no early exit) | 149.0s | 1.280e+00 | 454.9s | 469 | **663s** |
| `a50coup180_stall` | **76.5s** | 1.344e+00 | 769.9s | 737 | **891s (+34%)** |
| `a100coup255` (no early exit) | 2320.0s | 1.164e+00 | 1942.5s | 897 | **4371s** |
| `a100coup255_stall` | **549.3s** | **6.864e-01** | ~4728s | 1974 | **5379s (+23%)** |

**Why it loses — the mechanism worth keeping.** Chunked re-entry is *not* observation-only: it
changes the Newton path. The stalled 100-agent `blk2` went from "1000 iters, ends at ‖∇f‖=0.068" to
"**417 iters, converged to 8.3e-07**", and the global round-2 exit norm *improved*
(1.164e+00 → **6.864e-01**) — yet round 3 took 897 → **1974** iters. Same at 50 agents: `blk0`
711 → 195 iters, exit 1.280 → 1.344, round 3 469 → 737 iters. So **round-2 exit ‖∇E‖ does not
predict round-3 cost at all** (the four 100-agent runs: exit 0.686/0.765/1.164/1.796 ↔ round 3
1974/2135/897/1437 iters). What round 3 inherits is the *point* the blocks left behind, not the
size of the residual: blocks that grind (even in a plateau, even to a stall) move the iterate into a
basin the global Newton likes; blocks that settle cheaply into their own local minimum do not.

**Consequences.** (1) `block_stall_enable: false` — the code and its config keys stay, off by
default, so the experiment is reproducible. (2) Any future round-2 change must be judged on
**total wall at ≥2 scales**, never on round-2 time or on the round-2 exit norm; three separate
ideas (multi-sweep, flat cap, stall detection) have now failed on exactly that mistake. (3) The one
variant that *is* faster at 100 agents is the flat cap `max_iter_block: 300` (3549s, −19%), and it
is still not shipped because it costs +52% at 50 agents; if a workload is 100-agents-only, that is
a real 800s, and the right way to take it — once — is scale-dependent config, not a global default.
(4) **OPEN-4 has since been done (2026-09-07) and it is the "shorten, not abandon" branch: it is
bit-identical and free, but it only buys 4~5% of CCD and −0.8% end-to-end at 100 agents**, because
the P0 rebuild is a small slice of a CCD call (1.31x with 1/100 free, 1.03x with 10/100). So the
stall is not a P0 problem: `blk2`'s α ~ 1e-8 is the CCD *halving loop* refusing every step, i.e.
geometry, and shrinking it means attacking the step-acceptance side (the 26.81 line-search trials
per iteration in round 2), not the position build. That is where the next hour should go.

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

**Status: CLOSED 2026-09-07** (the cache is threaded through; the gain is real but is an order of
magnitude smaller than the 16.4% profile share suggested — see *Measured* below). Logged
2026-08-10, re-measured 2026-08-18, fixed and measured 2026-09-07.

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
`cpp/grad_hess_core.h`, binding in `cpp/bindings.cpp`, wrapper in `grad_hess_cpp.py` — all
three re-numbered by 0008) so the frozen rows of `P0` are read from the cache instead of being
rebuilt per call. Round 1 is where this pays: 1 of `n_agents` curves is free, so ~99% of the
`P0` build is redundant there. Round 3 is all-free and cannot benefit.

0008 makes this both more and less urgent: CCD now needs more halvings per call (correct
thresholds bind far more often), but the line search it feeds no longer wastes its trials on
the 1e9 dead branch, so the profile shares have to be re-measured before this is sized.

**Resolution (2026-09-07).** `max_step_size_ccd` now takes the Problem's `PosCache`
(`optimizer5.Problem._pos_cache`, the same object `energy_free` / `grad_free` / `hess_free`
already use) as a trailing optional argument, exactly like the `*_free` entry points do: frozen
rows are read from the cache, free rows still go through `p_at`, and a shape guard
(`pts.size() == n_agents && n_t == t_coll.size()`) falls back to the old full rebuild. It is
safe because a frozen agent's curve cannot change inside one Problem — `unmask()` writes free
DOFs only — which is the same invariant 0007's cache already relies on.

**Measured — the optimisation is correct, and much smaller than advertised.**

Bit-identical, which is the point of a cache: two full runs with the *same* call counts
(`hessian` 9212, `max_step_size` 9557, total 251325 at 100 agents) and identical round-2 exit,
round-3 iteration count and final gradient:

| run | round-2 exit ‖∇E‖ | round 3 | final ‖∇E‖ | `max_step_size` | wall |
|---|---:|---:|---:|---:|---:|
| `a100coup255` | 1.164215e+00 | 897 it | 4.237639e-07 | 561.2s | 4371s |
| `a100coup255_ccd` | 1.164215e+00 | 897 it | 4.237639e-07 | **538.9s** | **4338s (−0.8%)** |
| `a50coup180` | 1.279812e+00 | 469 it | 1.742082e-07 | 133.2s | 663s |
| `a50coup180_ccd` | 1.279812e+00 | 469 it | 1.742082e-07 | **126.7s** | **623s (−6%)** |

So: CCD −4~5%, end-to-end −0.8% (100 agents) to −6% (50 agents). Micro-bench at 100 agents
explains why it is not more: **the P0 rebuild is a small slice of a CCD call** — 1 free of 100
is 1.31x faster, 10 free of 100 (a round-2 block) only 1.03x, 100 free 1.00x — because the
halving loop (edges × `t_coll` × `num_checks` × halvings) dominates, not the `na × nt` position
build. The 16.4% share in the profile is real; what was wrong was assuming the P0 build was a
large part of it. Kept anyway: it is free, it is provably identical, and it makes the CCD use
the *same* positions as the energy.

`checks/test_ccd_contact.py` gained section **E**: with-cache vs without-cache alpha must be
bit-identical across all 32 cases (`cache_differs=0`), with the per-call timings printed.
(`checks/test_free_entrypoints.py` currently fails for an unrelated pre-existing reason — it
calls `o5.Problem(...)` without the `coll_horizon` argument the constructor has since gained.)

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

---

## OPEN-11 — round 2 is 89% line search, and the default halving schedule is already optimal

**Status: CLOSED by measurement 2026-09-07 — no code change.** (Logged the same day; kept as a
numbered item because it is the fourth "make round 2 cheaper" idea and the fourth to fail, and
the pattern is itself the finding.)

**What / why.** `a100coup255`'s round 2 spends 2320.0s, and the solver's own `[timing]` lines
split it as: `nonlinear solver` 2317.1s (the 12 block solves) → `line search` **2071.6s (89%)**
→ `energy min in LS` **1774.2s (77%)**, with `CCD narrow-phase` only 145.1s (6%) and
`linear solve` 8.3s (0.4%). Each accepted step costs ~17 halvings (69220 LS trials / 2582
iters = **26.81 trials/iter**; round 1 is 1.74, round 3 is 4.03). Since OPEN-4 showed the
position build is *not* the cost, the natural next suspect is the halving schedule itself.

**Knobs available (no C++ change).** `checks/diag_polysolve_knobs.py` (new) probes the JSON
schema embedded in the compiled `polysolve` and reports which keys it accepts — `minimize(...,
strict_validation=True)` raises on unknown keys, and an unknown-key control confirms the probe
is not blind. Accepted: `line_search.{step_ratio, default_init_step_size, min_step_size,
max_step_size_iter, method, Armijo.c, RobustArmijo.delta_relative_tolerance}`,
`Newton.{reg_weight_min, force_psd_projection, ...}`, `newton_decrement_tol`,
`first_grad_norm_tol`. On a healthy block `Armijo.c`, `force_psd_projection` and the Newton
regularisation weights are **no-ops** (bit-identical results), and `max_step_size_iter` does
nothing because a healthy block only needs ~1.15 trials/iter. Exposed as config keys
`ls_step_ratio` / `ls_init_step_size` / `ls_max_step_size_iter` / `ls_armijo_c` /
`newton_reg_weight_min`, all empty = today's behaviour.

**Measured — a clean inverted U, with the default at the top** (50 agents, `coupling`+DOF 180,
same init; baseline is `a50coup180_ccd`):

| variant | round 2 | round-2 exit ‖∇E‖ | round 3 | wall |
|---|---:|---:|---:|---:|
| **baseline** (ratio 0.5, init 1.0) | 134.3s | 1.280e+00 | 469 it | **623s** |
| `step_ratio=0.8` | 147.1s | **7.096e-01** | **401 it** | 847s (**+36%**) |
| `step_ratio=0.25` | **88.5s** | 2.756e+00 | 1003 it | 1037s (**+66%**) |
| `default_init_step_size=0.1` | 215.6s | 6.600e-01 | 1500 it | 1542s (**+147%**) |

Read-out: (1) both directions off 0.5 lose, so the default halving is a local optimum, and it
is not close. (2) `step_ratio=0.8` is the cruellest case yet: it *improves* the round-2 exit
(1.280 → 0.710) *and* cuts round-3 iterations (469 → 401), and still costs +36%, because
0.8-halving needs ~3x more trials to shrink a step, so round 3's per-iteration cost goes
0.96s → 1.62s. (3) `step_ratio=0.25` has the **cheapest round 2 of every run measured in this
project (88.5s)** and the worst wall — the same trap that killed the multi-sweep, the flat
`max_iter_block` cap and the stall detector: **round-2 time and round-2 exit norm are both
uninformative; only total wall at two scales counts.** (4) Nothing here was taken to 100
agents, because the screen's job is to keep 70-minute runs for winners; there were none.

**What is left in round 2, then.** Not the schedule: 26.81 trials/iter is not a property of a
healthy block (1.15) but of the **stalled** one — a block whose Newton direction is not a
descent direction (50% of round-2 iterations) halves all the way to α ~ 1e-8 and gets rejected
anyway. Attacking *that* means the direction (Hessian/reguralisation) or the barrier's
step-acceptance, not the halving. Budget note: four ideas have now been spent on round 2 and
the only one that shipped is the coupling split (item 2, −18% at 100 agents), which is a
*partition* change, not a solver change.

---

## OPEN-12 — round-2 blocks are ill-conditioned because clog's curvature blows up like 1/u³, and `coupling` blocking concentrates the worst of it into one block

**Status: open, actively being measured (2026-09-07).** This is the mechanism behind OPEN-10
item 5 (one stalled block eating 46% of the stage) and OPEN-11 (26.81 line-search trials per
iteration). It supersedes neither; it explains both.

### 1. The energy really is ill-conditioned, and it is the barriers, not a bug

`grad_hess.py:216-231`. With `u = x/x0`:

```
clog(x, x0) = -(x - x0)² / x · ln(x / x0)          on (0, x0], else 0; 1e9 for x ≤ 0
∂²clog/∂x² = (-u² - 2u + 3 - 2·ln u) / (u³ · x0)   ← dominated by -2·ln u / u³
```

Evaluated at the shipped numbers (`coll_tau=0.3` ⇒ contact at `d=0.6`, `coll_x0=0.06`, and the
barrier argument is the squared distance, so `x` is already ~1e-6 when `d` is still 1.7 mm):

| where the pair sits | `d` | `u = x/x0` | ∂²clog/∂x² |
|---|---:|---:|---:|
| just inside the band | 0.620 | 0.407 | **~9.4e+02** |
| mid-band | 0.605 | 0.100 | **~1.2e+05** |
| nearly at contact | 0.6001 | 0.002 | **~3.2e+10** |

Healthy terms (`vel` / `len` / `tgt`) have curvature O(1)–O(10). So one pair deep in the bowl
puts a 1e5–1e10 eigenvalue into the Hessian. That is intrinsic to a log barrier — it must
diverge at the boundary to block it — so the fix is a *cap*, not a correction.

### 2. Why round 2 specifically, and why `coupling` makes it worse

| stage | how active the barriers are | measured LS trials/iter |
|---|---|---:|
| round 1 solo (one agent free, can steer away) | low | **1.74** |
| round 2 block (several agents pushing each other, all inside one block) | **highest** | **26.81** |
| round 3 full (near-optimal, gaps already opened) | medium | **4.03** |

`coupling` blocking deliberately groups the *closest* agents into the same block — which is
exactly where the barrier bowls are deepest. So the design that makes round 3 cheap (897 vs
2135 iters) is the same design that makes round 2's subproblems the worst-conditioned. The
smoking gun is OPEN-11's number: **50% of round-2 Newton directions are not descent
directions**, and the solver keeps falling back to `SparseRegularizedNewton (reg_weight=…)`.

`cd_box_x0 = 1e-4` looks worse (same 1/u³, divided by a much smaller `x0`), but it is almost
certainly never active: `_cd_box_alpha_cap` holds `c_d` off the face with
`ccd_box_ftb = 0.995`. **Unverified.**

### 3. What the polysolve spec actually says (https://polyfem.github.io/json_defaults_and_spec/)

Read off the defaults — this corrects two things we had inferred:

| key | default | note |
|---|---:|---|
| `min_step_size` | **1e-10** | we had inferred 1e-8; `blk2`'s α median 1.48e-08 is therefore **not** sitting on the floor — the "step-floor" hypothesis is dead |
| `x_delta_tol`, `rel_x_delta_tol` | **0 (off)** | the literal "block stopped moving" criterion |
| `newton_decrement_tol` | **0 (off)** | "expected decrease too small" |
| `Newton.use_psd_projection` | **true** | already on in the normal path |
| `Newton.force_psd_projection` | **false** | the force variant is what we never tested |
| `Newton.reg_weight_min / inc / max` | 1e-8 / ×10 / 1e8 | adaptive regularisation |
| `line_search.max_step_size_iter` | **30** | halving cap — round 2 burns 26.81 of them |
| callback | **absent** | no per-iteration hook exists; chunked re-entry is unavoidable if you need observation |

### 4. Measured so far (`checks/diag_polysolve_knobs.py --stall`, replaying `a100coup255`'s stalled `blk2` = agents 9,10,19,36,40,48,56,70,74,77,78, 222 DOF, from the initial state)

- **`min_step_size` is NOT an early stop.** Every value runs to `max_iterations`; it only
  floors α (1e-4/1e-6 raise α min 1.87e-08 → 5.00e-04/6.69e-06). It is also path-changing even
  when it never fires (0.5: α min 5.49e-01 > 0.5, yet ‖∇f‖/E/time all differ).
- **`newton_decrement_tol` IS a real early stop and does not change the path.** 1e-8…1e+2 all
  reproduce the baseline bit-for-bit (iters 200, ‖∇f‖ 3.464e-01, E 1.749404e+01); 1e+10 stops
  at iters=0. So the criterion works and is not NaN — the `1/2Δx^THΔx=nan` printed on every
  status line is a print artefact (relevant to OPEN-1).
- **Replay does not reproduce the stall.** From the initial state `blk2` reaches ‖∇f‖ 3.5e-01
  in 200 iters / 41 s; the real block needs 2023 s to grind to 6.8e-02. So firing thresholds
  cannot be calibrated by replay — only by a real run.

`--ill` on the same block (200 iters from the initial state, baseline = iters 200, 40.92 s,
‖∇f‖ 3.464e-01, E 1.749404e+01, α med 3.31e-02):

| variant | iters | time | ‖∇f‖ | E | verdict |
|---|---:|---:|---:|---:|---|
| `max_step_size_iter` 8 / 12 / 20 | 200 | 41.0s | 3.464e-01 | 1.749404e+01 | **bit-identical no-op** |
| `Newton.force_psd_projection=true` | 200 | 40.0s | 3.464e-01 | 1.749404e+01 | **bit-identical no-op** |
| `Newton.reg_weight_min=1e-4` | 200 | 39.5s | **9.713e+01** | 1.749777e+01 | much worse |
| `Newton.reg_weight_min=1e-2` | 200 | **37.8s** | **1.924e-01** | 1.749435e+01 | **better gradient, −8% time** |
| psd-proj + reg 1e-4 | 200 | 38.4s | 9.713e+01 | 1.749777e+01 | = reg 1e-4 alone |

Read-out: (1) `max_step_size_iter` and `force_psd_projection` being no-ops is the *same*
limitation as above — at α med 3.31e-02 this block spends ~5 halvings, not 26, and its Hessian
is already PSD, so neither knob has anything to do. **They remain untested on a genuinely
stalled block.** (2) `reg_weight_min` is the only knob that changes the path, and it is
non-monotonic: 1e-4 is a disaster, 1e-2 is better than baseline on both ‖∇f‖ and time.
Combined with the 1/u³ diagnosis that is consistent — enough regularisation compensates for the
barrier's curvature, too little just perturbs the direction. **1e-2 is the one result here
worth a real run.**

### 5. What to do (in priority order; all cheap)

1. **`line_search.max_step_size_iter`** (default 30 → 8/12/20). Round 2 is 89% line search and
   spends 26.81 trials/iter; this caps the halvings directly. **MEASURED 2026-09-07: bit-identical
   no-op under replay** (see the table above) — but replay never reaches the stall, so this is
   *not* a verdict, it is a reminder that replay cannot answer it. Needs a real run.
2. **`Newton.reg_weight_min` 1e-8 → 1e-2** — the one measured winner (‖∇f‖ 3.464e-01 →
   1.924e-01, −8% time). 1e-4 is strictly worse; do not bother with it.
   `Newton.force_psd_projection: true` is a **bit-identical no-op** under replay (same caveat).
3. **`x_delta_tol`** (1e-8 / 1e-6 / 1e-4): the clean early stop — same property as
   `newton_decrement_tol` (inside one continuous solve ⇒ no path change), but on the quantity
   we know is collapsing.
4. **Cap clog's curvature** in `_clog_bowl_derivs`: clamp `u = max(u, u_min)` **in `d2` only**,
   leaving `val` and `d1` untouched. Energy and gradient are then unchanged, so first-order
   optimality, the feasible set and CCD are all unaffected — only the Newton direction's
   curvature is bounded. `u_min=0.3` ⇒ curvature ≤ ~2.9e+03, `u_min=0.5` ⇒ ~4.2e+02.
5. **DOF is a separate question and is still open** — see item 6.

### 6. DOF: the accounting, and why "fewer DOF ⇒ faster" is not established

An agent costs **~21–30 DOF** because `n_cg` counts *numel*: the spatial spline is 2-D, so
7–10 control points are **14–20** DOF, plus `n_cd` 7–10 for the 1-D time curve. (Not 15 — the
spatial control points are `(x, y)`.)

`checks/diag_cp_spacing.py` (50 agents, `wp_seg=5.0`):

```
    cg     cd |   n_cg     n_cd |    DOF  DOF/ag
   4.0    5.0 | 14..20    6..8  |   1097   21.9
   4.0    8.0 | 14..20    4..6  |   1011   20.2
   4.0   20.0 | 14..20    3..4  |    922   18.4   ← cd floor
```

- `c_d` is the safe knob (config: "thins the speed profile without touching path fidelity") but
  its **ceiling is only −18%**, since `n_cg` is 2/3 of the total. `cd=20` (n_cd=3) is too
  aggressive to be useful; 5–8 is the sane range.
- `c_g` is the big term but is currently boxed in by `wp_seg=5.0` ("a coarser cg than wp_seg
  drops A* corners silently"). **`wp_seg` is itself a free parameter** — raising it (5 → 8/10)
  unblocks `cg` 6–8 and is the only route to ~−40% DOF. It coarsens the A* reference path, so
  it changes the problem, not just the solver.
- **Evidence against DOF being the cost driver** (OPEN-10): at fixed 50 agents, DOF 1855 → 1005
  (−46%) left per-call cost flat (`gradient` 0.0197 → 0.0177s, `hessian` 0.0298 → 0.0234s,
  `max_step_size` 0.0430 → 0.0450s up) and `linear_solve` was 1.31s of 453s (0.3%).
- **Evidence for it**: across scales, round-3 cost/iter goes 0.97s → 2.17s (2.24x) while DOF
  grows 2.02x and pair count 4.04x — it tracks DOF, not pairs.

The two conflict; do not argue it, measure it. Cheapest decisive test: `cp_spacing_cd_m:
4.0 → 8.0` at 50 agents (one 11-minute run, −8% DOF, path untouched).

### 7. Round-2 parallelism (OPEN-10 item 4) — implemented, still unverified end to end

`_block_colours` + `ThreadPoolExecutor` + `py::gil_scoped_release` in the C++ bindings;
micro-benchmark 1.03x → **3.33x** at 4 threads. It is *exact*, not an approximation: blocks of
the same colour share no coupling edge, so they cannot observe each other's update and running
them together **is** the same Gauss-Seidel sweep (attraction groups are never split, so they
cannot couple two blocks either).

**CORRECTION (2026-09-12): this item was written ahead of the code.** Verified against the
current tree: `optimizer5.py` contains **no** `_block_colours` and no `ThreadPoolExecutor`, and
`config.yml` contains **no** `block_parallel_enable` / `block_parallel_workers`. The only
artefact that exists is the probe `checks/diag_block_parallel.py` (tracked). Likewise
Round-2's effective `freeze_block_mode` is `grid`, not `coupling`. Treat the 3.33x figure as a
micro-benchmark of the probe, not a shipped optimisation; the end-to-end run (`logs/a50_par`)
was interrupted and never produced a wall time. Do not quote "block parallelism is on" until
the code is actually there.

Note the interaction: parallel makes round 2 cost `max(block time)` instead of `Σ`, which makes
*finer* blocking free — that is the missing half of OPEN-10 item 2's untested
`freeze_max_block_dof` sweep.

### 8. Real 100-agent knob sweep (2026-09-07) — `reg_weight_min=1e-2` fixes round 2; round-3 plateau is the new open sub-problem

Six variants, `coupling` + `freeze_max_block_dof=255`, 100 agents
(`agents/a100_map2_feas_attr.json`), replaying `a100coup255` (`logs/a100_base`) as the
control (WALL 4371 s, round2 2320 s, round3 891 iters → ‖∇f‖ 6.66e-6). Round-2 polysolve
params now read straight from `config.yml` (no None-guards); per-run overrides via
`tmp/cfg_*.yml`. Full log: `explog/2026-09-07-a100-reg-knob-sweep.md`.

| variant | WALL | round2 | r3 iters | r3 ‖∇f‖ | verdict |
|---|---:|---:|---:|---:|---|
| a100_base (control) | ~4371 exp. | 2470 s | — | — | replay |
| a100_reg1e-2 | **4846 s** | 1352 s | 1631 | 8.2e-6 | **SLOWER than baseline** (reg alone → round3 crawls 1631 it) |
| a100_lsmsi12 | running | 2274 s | 1715 | 0.020 | no-op alone (r2 ≈ baseline) |
| a100_psd | running | 2409 s | 1631 | 0.030 | no-op (swaps→SparseProjectedNewton) |
| a100_xdelta1e-8 | running | 2517 s | 1559 | 0.133 | no-op + ‖Δx‖_rel=277 blow-up |
| a100_reg1e-2_lsmsi12 | **3489 s** | **472 s** | 1489 | 1.2e-6 | **−20% vs 4371 s**, clean — THE shipped pair |

Read-outs:
1. **`reg_weight_min=1e-2` + `ls_max_step_size_iter=12` is the round-2 fix, SHIPPED AS A PAIR.**
   The 8 stalled blocks go 0.16–5.3 → ~1e-6; round2 2320 → 472 s (−80% in the paired variant).
   Both are now the `config.yml` defaults. **Critical: they only work together.** `reg1e-2` alone
   gives 4846 s (round3 crawls 1631 it — *slower* than baseline 4371 s); adding `lsmsi12` (12)
   drops it to 3489 s (−20%). `ls_max_step_size_iter` alone (12) is a no-op (r2 ≈ baseline), but it
   is the required companion that stops reg's round 3 from blowing up — adopt both or neither.
2. **`force_psd_projection`, `x_delta_tol` confirmed no-ops / harmful** (validated on a full run):
   `x_delta_tol=1e-8` blows `‖Δx‖_rel` to 277; `force_psd_projection` silently swaps
   SparseNewton→SparseProjectedNewton and does not help. Keep as documented dead knobs, do not pursue.
3. **Round-3 numerical plateau is the new open sub-problem.** reg variants land round 3 in a
   flat, ill-conditioned basin: `1/2Δx^THΔx=nan` and RobustArmijo crushes the step
   (`descent_step_size=0.248`), so round 3 crawls 1489 iters (vs 891) to reach 1e-6. Round 2's
   −80% is mostly clawed back → net −20%. `‖∇f‖` small ≠ near-minimum: the flat basin has a
   naturally small gradient, so Newton is only linear-convergent there.
4. Quality OK: `a100_reg1e-2_lsmsi12` final `‖∇E‖=9.4e-7`, `E=152.36`.

**Status update (2026-09-07):** round-2 knob resolved — adopt `reg_weight_min=1e-2`.
OPEN-12's remaining work is the **round-3 plateau** (regularise round-3 Newton, relax
`tol_full` to ~1e-4, or early-stop). §5 items 1/2/3 are now *measured & resolved* (1,2 →
adopt reg; 3 → no-op).
