# checks

Equivalence tests, profiling and diagnostics. Nothing here is imported by the optimizers —
these scripts back up the numbers quoted in `../changelog/`. Run from `math/`:

```bash
cd math
python checks/<script>.py
```

## Equivalence (run after touching the C++ or the glue)

| script | asserts | last result |
|--------|---------|-------------|
| `test_free_entrypoints.py` | `*_free_flat` (flat arrays) == `*_free` (Trajectory) bitwise, **and** `hess_free_coo` (triplets) == `csc_matrix(dense[ix_])`, for free agents ∈ {1,3,13,20,50,100} | `\|ΔE\|=\|ΔG\|=\|ΔH\|=0`; identical `indptr`/`indices`, value diff ≤ 1e-16 (duplicate summation order). Density at all-free 0.44%; COO 1.65–1.75× and 167 MB → 2.5 MB per call |
| `test_ccd_equiv.py` | C++ `max_step_size_ccd` is **conservative** w.r.t. the legacy split path (C++ wall + Python coll). Equality is no longer expected: the legacy wall side still tests coincidence and its coll side runs with `contact=0`. 32 cases: free ∈ {1,3,15,100} × `w_coll` ∈ {1,0} × step ∈ {1e-3…1} | 0 violations, 29.9× faster (68.3 s → 2.28 s) |
| `test_ccd_contact.py` | the α CCD returns is feasible for the **barrier**, not just non-coincident. E (added 2026-09-07, OPEN-4): with the frozen-row `PosCache` vs without → alpha must be **bit-identical**, with per-call timings printed | A: every checked pair/node has `gap = dist − contact > 0` or is no worse than at x0, on `pb.t_coll`. B: α ≤ α with `coll_tau = d_wall = 0`. C: α bit-identical with the triangle-inequality prune on/off. D: every `c_d[1:]` strictly inside (0,1) | 32/32: `infeasible=0 not_conservative=0 prune_differs=0 box_dead=0 cache_differs=0`; mean 5.28 halvings. Dead line-search trials in a real run 13.8% → 0% (changelog 0008). OPEN-4 cache: CCD `-4~5%` with **identical** call counts (end-to-end `a100coup255` 4371 → 4338s, `a50coup180` 663 → 623s); micro-bench at 100 agents 1/100 free = 1.31x, 10/100 free = 1.03x, all free = 1.00x |
| `test_coll_barrier.py` | collision barrier shape vs the wall's, analytic derivatives vs finite differences, cpp vs torch on real agents | `clog(d − 2*coll_tau, coll_x0)` has the wall's structure: 0 above contact+x0, bowl in the band, 1e9 with zero derivatives at/below contact. FD 1e-8…1e-10 in the band (the 3.4e-5 next to the pole is FD truncation, → 1.2e-8 with a smaller step). cpp vs torch: E rel 0, grad 1.0e-17, hess 4.9e-17 |

## Energy correctness (added 2026-09-12, spec: energy-math sync)

These assert and exit non-zero on failure; a printed "OK" alone is not a pass. Run all of them
after touching `grad_hess.py`, `cpp/grad_hess_core.cpp`, `traj_init.py` or `config.yml`.

| script | asserts | last result |
|--------|---------|-------------|
| `test_deriv_terms.py` | every term: autograd vs analytical vs cpp, on the **free** DOFs (the pinned `c_d[0]` sits on the spline domain boundary, where the energy has a kink) | 8/8; rel 1e-21…1e-16 (grad), 1e-24…1e-16 (hess/cpp) |
| `test_velocity_clamp.py` | the `max(\|\|ṗ\|\|,ε)` ball: `g=H=0` inside it, E locally constant for a step that stays inside but not one that leaves, scalar oracle vs FD, kink at ε | ALL OK. Regression proof: restoring the pre-fix formula gives `\|H\|=5.49e+03` where 0 is correct; `h'(ε)=-4.12202653e-11`, old spurious curvature `h'(ε)/ε=-41.22` |
| `test_arclen_start.py` | `traj_init.inv_arclen`: the `S=[0,1,3], s=[0,.5,1], d=.5 → .25` counter-example (old code returned .375), degenerate/over-long/negative/zero-length tables, monotone sweep; `c_d[0]==0`, `p(0)==start`, box excludes `c_d[0]` (checked with the box **active**, `E_box=3.47e-05`) | ALL OK (12 arclen cases + 4 start cases) |
| `test_barrier_domain.py` | clog's three branches incl. the `1e9` dead zone with zero derivatives; the stage gate: an infeasible start is detected, repaired if possible, else reported `initial_infeasible` | ALL OK; a start moved into an obstacle is unrepairable (endpoints are never moved) and the gate says so |
| `diag_effective_config.py` | T01: config vs what the code actually built (wall/len/collision/viz nodes, pinned DOF count, backend); dumps HEAD, environment, extension hash, input hashes to `/apdcephfs_cq11/share_4502729/yiboliu/result/effective_config_<tag>.json` | ALL OK; `coll_n_t` 141 (auto), wall/len 300, pinned 30 = 3×10 |
| `test_spline_order.py` | T05: `k_sp`/`k_tmp` independence, and continuity **in s** across the curve's own interior knots, judged by whether the two-sided jump shrinks with eps (continuous) or not (jumps) -- absolute thresholds do not work, the difference is eps x the next derivative. Then the same for `x(t)`: with `k_tmp=3` the reparam is `C^1` and `ẍ` JUMPS, so `k=5` must not be read as "`C^2` acceleration in physical time" | ALL OK: k=4 → γ,γ_s,γ_ss ratio 10.00 (continuous) while γ_sss ratio 1.00 (jumps, as expected); k=5 → γ_sss ratio 10.00 too. Temporal: `k_tmp=3` ẍ ratio 1.00 (jumps), `k_tmp=4` ratio 10.00. Two earlier criteria were wrong before this one: absolute thresholds, and sampling `u=0.5` which is not a knot |
| `diag_task_metrics.py` | the cross-model comparison numbers: min pair gap (collision window **and** whole trajectory), wall margin, `s(T)`, `\|p(T)−goal\|`, speed max/mean, `u_min` and backwards-node count, plus E / ‖∇E‖ / round-3 status / wall. Runs one `optimize()`; dumps `task_metrics_<tag>.json` to the result dir | A vs B1 (10 agents): B1 lowers `speed_max` 2.280→2.218 but costs 8x wall (39.6 s → 319.2 s); at `v_max=1.0` 1.658→1.466 for 255 s → 312 s. Also quantified, at the shipped config: `min_pair_gap_full = −0.447` (trajectories DO overlap outside the `[0,10] s` collision window) and `min_wall_margin = 0.026` (feasible but inside the 0.06 barrier band) |
| `diag_grad_x0.py` | per-term `E` and `‖grad‖` at the initial guess, plus each agent's `c_d[1:]` margin against the `c_d` box faces (`u = c_d/x0`). Answers "which term owns `‖∇E(x₀)‖`?" | found the `c_d` clamp floor sitting at `u = 0.01`, i.e. 100x inside `cd_box_x0`: the box term alone was `5.58e+04`, the entire initial gradient. `--config` selects the scene |
| `diag_attraction.py` | attraction analytic vs autograd vs a **central-difference oracle** of `energy_attraction` alone, with a step sweep | isolates the pinned-`c_d[0]` endpoint kink from a genuine term bug |
| `test_velocity_b1.py` | T03: the B1 squared-speed candidate -- scalar oracle (5 speeds x 4 directions), full gradient and HVP vs a central-difference oracle with a **step sweep** (error must fall then floor, not pass at one lucky step), cpp vs python, and a proof that dropping the `Σ_μ ∇²ṗ_μ` term breaks the Hessian. Forces `v_max=1.0`: at the shipped 2.1 the term is inactive and every check would be `0 == 0` | ALL OK. Oracle ≤1.3e-10; gradient 2.6e-2→3.5e-9 across the sweep; HVP 1.2e-7; cpp vs python 4.1e-15 / 1.2e-14; dropping `Σ_μ` → 4.7e-02 (FAIL, as it must) |
| `test_mono_c2.py` | T04: the A-stage `relu(-u)²` gate is unchanged, and the B2 candidate `ψ_δ(-u)` is continuous in `ψ/ψ'/ψ''` at **both** `0` and `δ`, is exactly zero on the feasible side, matches autograd and the **C++ backend**, and has a PSD Hessian | ALL OK (δ=0.05, term active at `min u=-1.13`): knot continuity ~1e-18; `ψ',ψ''` vs FD 1.5e-11 / 2.7e-11; ana vs autograd 0; cpp vs python 1.5e-16; eigenvalues `[-1.4e-14, 2.75e+02]`. Guarded by an assert so an inactive term (all zeros) cannot pass |

## Feasibility

| script | answers | last result |
|--------|---------|-------------|
| `diag_init.py` | wall clearance + pairwise space-time distance vs the barrier's contact `2*coll_tau`. Default: the waypoint init; `--solo`: again after round 1; `--run logs/X`: a finished run | `a100_map2_feas.json` (rejection sampling): **0/4950** dead pairs, min over t **0.6346** > contact 0.6, `min(sdf−d_wall)=+1.2851` → FEASIBLE. `logs/opt5_feas3` after the full solve: **0** dead pairs, min 0.6430, wall +0.0183 → FEASIBLE. Historically found agent 94 inside an obstacle at `n_spans_spatial=1` (corner cutting), fixed by `n_spans_spatial: 2` |
| `diag_coll_nt.py` | how coarse may `t_coll` be? Real max \|ṗ\| on a solution, then the Lipschitz bound `blind band = v·Δt` | max \|ṗ\| = 1.9743 (config `v_max=2.1` is a soft box). At `coll_n_t=120`: blind band 0.166, guaranteed to detect any `d_min < 0.434` of contact 0.6. `n_t=40` would only catch violations deeper than 0.506 — that was the old aliasing bug |
| `diag_cp_spacing.py` | DOF vs the two sizing knobs `cp_spacing_cg_m` / `cp_spacing_cd_m`. A* runs once (waypoints depend only on `wp_seg`), then the c_g/c_d counts are rebuilt per spacing. `n_cg`/`n_cd` are **numel**, same as optimizer5's `DOF = n_cg + n_cd` | `a50_map2_rs_attr10.json`, 50 agents: cg 2→5 is the big lever (33.4 → 19.7 DOF/agent, −41%), cg 5→8 buys another −18%. Time is a real lever too: at cg=5, cd 5→20 gives 19.7 → 16.2 (−18%), floor is `n_cd=3`. Cross-checked against a live run: a20 at cg/cd=5/5 logged `DOF(full)=377` = 18.85/agent vs 19.7 predicted here |
| `diag_blocking.py` | round-2 blocking **cost-vs-cut**, computed **offline** (no solve) from `_spatial_blocks`/`_coupling_graph` for `grid` vs `coupling` split across DOF caps {120,180,255,340}. cost = ΣDOF^1.5 proxy; cut = total coupling weight crossing block boundaries (residual round 2 never optimises jointly) | `a100_map2_feas_attr.json`: grid+DOF255 = cost **0.68×** / cut **2.22×** (**有害** — severs strong coupling edges); coupling+DOF255 = cost **0.71×** / cut **0.66×** (**占优**). Verdict: geometric-grid cap alone hurts; coupling-aware split + DOF cap dominates. Confirmed by solved runs at 50 agents: `a50coup180` (coupling+DOF180) beats `a50grid180` (grid+DOF180) — stage3 469 vs 593 iters, final ‖∇E‖ 1.74e-07 vs 8.83e-07, wall 663 vs 710s. **At 100 agents the same ranking holds on the wall clock even though the round-2 exit looks worse**: `a100coup255` (coupling+DOF255, 12 blocks) vs `a100grid` (grid, no cap, 9 blocks) — round-2 exit ‖∇E‖ 1.164 (**worse**) vs 0.765, but stage3 897 vs **2135** iters (1942s vs 4584s), wall **4371s vs 5348s (−18%)**. The cut metric predicts the *stage-3* cost; the cost proxy alone (which favours many small blocks) does not, because a single stalled block can eat the whole stage (`blk2` = 2023s = 46% of `a100coup255`'s solve time, 1000-iter cap at ‖∇f‖=0.068 — capping `max_iter_block` at 300 gives `a100coup255_i300`: round 2 2320→460s, round 3 897→1437 iters, wall 4371→**3549s** — but the same cap costs **+52% at 50 agents** (`a50coup180_i300` 1006s vs `a50coup180` 663s), so it is not shipped; progress-based early exit was implemented on top of it and **also loses** — `a100coup255_stall` 5379s (+23%) / `a50coup180_stall` 891s (+34%), see OPEN-10 item 5). Usage: `python checks/diag_blocking.py --init agents/a100_map2_feas_attr.json --eval_margin 2.0` |

## Profiling

| script | measures | last result |
|--------|----------|-------------|
| `diag_run_stages.py` | per-subproblem post-mortem straight from `run.log`: stage totals, a per-block table (DOF / iters / time / α stats), an α histogram, and a cross-run comparison table. `--trace [tags] --chunk N --decades D --alpha A` prints **per-chunk** progress — `decades/iter = log10(g_prev/g_now)/iters` and the chunk's median line-search step — for calibrating round-2 stall thresholds (OPEN-10 item 5) | `logs/a100coup255`: stalled `blk2` = 2023s (**46%** of the solve), decades/iter ≈ 0 and α med 3.7e-09 from iteration 400 on; `logs/a50coup180`: `blk0` crawls ~500 iterations at decades/iter ≈ 6e-05 but α med 1e-04 and step/iter ~1e+01, then drops 1.47 → 3e-06. The trace is what separates "stalled" from "still working" — the iteration count alone (and the round-2 exit norm) does not. Usage: `python checks/diag_run_stages.py logs/a100coup255 --trace blk2 blk0 --chunk 100`. §7 adds the Newton step scale: per stage the raw `‖Δx‖`, the printed decrement, `Δf`, the max `linear solve residual`, and `模型可信度 = 2·decrement/Δf`. On `logs/ndec8_a20_attr`: residual max **5.15e-15** in round 3 (the linear solve is fine), yet round 3 sits at `‖Δx‖` med 6.14e-06 with the decrement pinned at **1.600e+05…1.610e+05 over all 1000 iterations** — a near-constant that cannot be `½ΔxᵀHΔx` for that `Δx` (it would need ‖g‖≥5e+10 against a measured 0.4), so the printed decrement is **not this iteration's** quantity and `newton_decrement_tol` cannot be calibrated against it |
| `diag_polysolve_knobs.py` | which `solver_params` the compiled `polysolve` accepts (unknown keys raise under `strict_validation`, with an unknown-key control), and what the line-search ones do: `--bench` runs the same short block solve per variant and counts trials from the solver's own `ls it:` lines. `--init/--block` replay one bad block, e.g. `--init agents/a100_map2_feas_attr.json --block 9,10,19,36,40` | accepted: `line_search.{step_ratio, default_init_step_size, min_step_size, max_step_size_iter, method, Armijo.c, RobustArmijo.delta_relative_tolerance}`, `Newton.{reg_weight_min, force_psd_projection}`, `newton_decrement_tol`, `first_grad_norm_tol`. **No-ops on a healthy block: `Armijo.c`, `force_psd_projection`, Newton reg weights, `max_step_size_iter`** (1.15 trials/iter there). Full runs (OPEN-11): `step_ratio=0.8` +36%, `0.25` +66%, `init_step_size=0.1` +147% vs the default 0.5 — 0.5 is a local optimum. `--stall` sweeps the two round-2 early-stop candidates on one replayed block (`--block 9,10,19,36,40,48,56,70,74,77,78` = `a100coup255`'s stalled `blk2`, 222 DOF): **`min_step_size` is NOT an early stop** — every value runs to `max_iterations`, it only *floors* α (1e-4/1e-6 raise α min 1.87e-08 → 5.00e-04/6.69e-06) and it is path-changing even when it never fires (0.5: α min 5.49e-01 > 0.5, yet ‖∇f‖/E/time all differ). `min_step_size=1e-8` is bit-identical to baseline ⇒ **1e-8 is the built-in default, and `blk2`'s stalled α median 1.48e-08 is sitting on that floor**. **`newton_decrement_tol` IS a real early stop and does not change the path**: 1e-8…1e+2 all reproduce the baseline bit-for-bit (iters 200, ‖∇f‖ 3.464e-01, E 1.749404e+01), while 1e+10 stops at iters=0 — so the criterion works and is not NaN (the `1/2Δx^THΔx=nan` in every status line is a print artefact). Caveat: replaying `blk2` from the initial state does **not** reproduce the stall (200 iters → ‖∇f‖ 3.5e-01 in 41s; the real block needs 2023s to reach 6.8e-02), so the firing threshold cannot be calibrated by replay — only by a real run. `--ill` sweeps the ill-conditioning knobs (OPEN-12) on the same block: **`max_step_size_iter` 8/12/20 and `force_psd_projection` are all bit-identical no-ops** (the replayed block sits at α med 3.31e-02, so it never needs 30 halvings and its Hessian is already PSD — again because replay does not reach the stall), while **`reg_weight_min` is the one knob that moves the path: 1e-4 makes it much worse (‖∇f‖ 3.464e-01 → 9.713e+01) but 1e-2 makes it better (→ 1.924e-01, E 1.749435e+01 vs 1.749404e+01, 40.92s → 37.77s)**. `x_delta_tol` / `rel_x_delta_tol` are accepted keys (both default 0 = off per the polyfem spec). **Superseded by a real run (`ndec8`, 10/20 × attr):** the replay verdict above ("a real early stop that does not change the path") does not carry over. `newton_decrement_tol: 1e-8` is wired into every block and the round-3 solve, is echoed in the stopping line, and **never fires**: ΔE is `+0.00%` on all four cells and round 3 still ends at `max_iterations`. §7 of `diag_run_stages.py` says why — the printed decrement is pinned near 1.6e+05 in round 3 and is not the current step's decrement, so no threshold placed on it can be meaningful. The pathology it was meant to catch is the singular round-3 Hessian instead (see `diag_curvature.py` §C → the `regfull` A/B) |
| `prof_glue.py` | splits `Problem.value/gradient/hessian` into python glue vs C++ assemble, at several block sizes | glue was a flat 6.31 ms/call regardless of block size (now gone: flat arrays); `hessian` at 100 free was 428 ms of which 125 ms was `np.ix_` + dense→csc (now gone: COO) |

## Run comparison

| script | plots | last result |
|--------|-------|-------------|
| `run_ab.py` | not a plot: the A/B driver. One `--tag` = one state of the tree; every cell gets its own `logs/<tag>_a<N>_<attr\|noattr>/cfg_in.yml` snapshot, so `--report --vs <tag>` compares two code states on the same inputs. `--scales` picks from `a10,a20,a50` (live sets) and `ad0,ad1,ad2` (attraction-degree sets, below). `--set 'k: v'` is appended verbatim as YAML, i.e. it wins over the same key earlier in the file — that is how a pure config change is measured without editing `config.yml` | `reg1e2` (round-1/2 `newton_reg_weight_min` 0 → 1e-2): a10_attr 607→17s, a20_noattr 712→70s, a50 −26%/−31%, E unchanged to 5 digits. `regfull` (round-3 `newton_reg_weight_min_full` 0 → 1e-2, vs `degnorm`): **a20_attr 985s/1000 it/`max_iterations` → 140s/45 it/`converged`, −85.78% wall, ΔE −0.00%**; a10 and a20_noattr unchanged (their round 3 already exits in 1–2 iterations). `degnorm` (attraction weight divided by the pairing degree `m−1`): **bit-identical** on all four live cells, as it must be where every group has `m=2`; on the degree sets it improves round 3 everywhere — ad0 ‖∇E‖ 0.381 → 0.0536, ad1 9 → 1 iterations, ad2 145 → 31 iterations (61 → 24s), while ad1's wall goes 18 → 41s because the work moves into round-2 block 0 (1.5 → 26.9s). **Control `degctl`** (same degree weighting but `weights[5]` scaled by `Σm(m−1)/Σm` so the *total* attraction mass matches `degbase`) separates "redistributed" from "weakened", and the answer is mixed: ad2 keeps the gain (39 it), ad0 keeps part of it (‖∇E‖ 0.261), but **ad1 regresses to 1000 it / 432s / not converged** — so part of `degnorm`'s benefit is simply less pull on the large group, not the redistribution itself |
| `viz_three_runs.py` | overlays energy + gradnorm (log y) vs **cumulative** Newton iter for A/B/C/D `run.log`s, with round (solo→block→full) boundaries marked | A `logs/ckpt_cur_attr0` 4795 it ‖∇‖ 0.36→**0.0241** (killed mid round-3); B `logs/ckpt_cur_attr0mono0` 4324 it → **7.5e-06** (best); C `ckpt_cur_attr0mono0box0` 4453 it → **0.109** (box off, reg worse); D `ckpt_cur_attr0mono0box0reg0` 3502 it → **0.319** (reg0, frozen at floor α). Output `/apdcephfs_cq11/share_4502729/yiboliu/result/three_runs_conv.png`. Energy keyed on the `pre LS iter=N f=..` line (the post-LS `iters=N` summary line has `Δf=`, not `f=`) |
| `analyze_three_runs.py` | full per-stage report from the A/B/C/D `run.log`s: meta, §2 stage table (solo/blk/full: #sub, Newton it, LS-backtrack it, α=1 frac, α med/mean/min, E start→end sum, ‖∇‖_end, blk time), §3 r3-full detail, §4 r2-blk detail, α-histogram + profile dump; emits 4 plots (conv/steps/alpha_hist/stage_summary) and writes `../three_runs_report.md` | A/B: α=1 frac **≡ 0** everywhere (line search always contracts — box constraint caps step <1); C solo 0.38/blk 0.17/full 0.02. B r3 full → ‖∇‖ **7.5e-06** (tol, best), C → **0.109** plateau @1000 it, A killed @1036 it (‖∇‖ 0.024). **D = reg0 (20agt/273DOF, NOT 100/2025)**: r2/r3 α **locked at floor 9.537e-07** (every step rejected to min-step-size) → frozen, E 2.07e8→2.00e8, ‖∇‖ 0.96→0.32, no convergence. r2 blk is the wall-time hotspot (e.g. B blk1/blk5/blk6 = 179–242 it). Output `/apdcephfs_cq11/share_4502729/yiboliu/result/{three_runs_conv,three_runs_steps,alpha_hist,stage_summary}.png` |
| `viz_three_runs_smooth.py` | per-run **smoothed** (log-scale centered moving avg) energy + gradnorm, **one PNG per experiment** (`conv_A/B/C/D.png`), with vertical auxiliary lines at the r1→r2→r3 stage boundaries | A/B/C/D each get its own file; raw grey + smoothed red(energy)/blue(gradnorm); window w≈1.2%·N. D is flat/frozen (α floor). Output `/apdcephfs_cq11/share_4502729/yiboliu/result/conv_{A,B,C,D}.png` |

## Generated inputs

`check_collisions.py` / `anim_traj.py` read a `bp_groups` key, while `optimizer5` writes
`blocks` in `solo_once_summary.json`. Convert for any run with:

```bash
python -c "import json;from pathlib import Path;s=json.loads(Path('logs/<run>/solo_once_summary.json').read_text());Path('checks/<run>_bp.json').write_text(json.dumps({'bp_groups':s['blocks']}))"
```

then pass `--summary checks/<run>_bp.json` to those two scripts.

### Benchmark agent sets (`gen_bench.py`)

Scales `{10, 20, 50, 100}` × 3 seeds, each size = **3 JSONs** to kill rng noise:

| stem | scenario | note |
|------|----------|------|
| `a<size>_map2_feas_b0` | baseline, variable-length, **no** shared goal | 10/20/50/100; 20/50/100 baselines are the pre-existing `a<size>_map2_feas_attr.json` |
| `a<size>_map2_feas_share1` | **pairs of 2 agents share ONE goal** (converging scenario) | seed 2027 |
| `a<size>_map2_feas_share2` | more such pairs | seed 2028 |

Usage: `python checks/gen_bench.py` (skips existing files; `--dry` prints the plan).
Reuses `agent_init.generate_agents` (rejection sampling, obstacle-clear endpoints) then injects
shared goals post-sampling and lets `traj_init.repair` fix the `[0, coll_horizon]` guess on load —
the coincidence at the goal (t=T) is the scenario under test and is **NOT** a feasibility gate
(the collision LOSS is inactive there, so the solver must resolve the convergence itself).
`--min_path_len/--max_path_len` (default 8/75) give variable trajectory lengths.

### Attraction-degree sets (`agent_init.py --attr-spec`)

`make_attraction_groups` never reuses an agent, so a set built from 2-agent groups has pairing
degree 1 on every agent and any per-degree weighting is a bit-exact no-op on it. Every live set
(`a10_map2_feas_b0`, `a20_attr_gen`, `a50_attr_gen`) is of that kind, which is why these three
exist. They share **one** set of 10 agents — same geometry, same feasibility certificate
(`k=4`, `dead_pairs=0`, `min_wall_margin=0.4021`) — and differ only in `attraction_constraints`,
so a difference between them is attributable to the group structure and nothing else:

| stem | `--attr-spec` | group sizes | max degree | `run_ab.py --scales` |
|------|---------------|-------------|-----------:|----------------------|
| `a10_attrdeg` | `1x2,1x4` | 2, 4 | 3 | `ad0` |
| `a10_ad_1213` | `1x2,1x3` | 2, 3 | 2 | `ad1` |
| `a10_ad_2213` | `2x2,1x3` | 2, 2, 3 | 2 | `ad2` |

Baseline (`degbase`, before degree normalisation) already separates them: the `noattr` column is
identical across all three (E 13.921, 7s — same agents), while `attr` gives ad1 18s/9 it, ad2
61s/145 it and **ad0 304s/1000 it/`max_iterations`, ‖∇E‖ 0.381** — the only set with a degree-3
agent is the only one that fails to converge.

## Benchmark (`run_bench.py` family)

End-to-end bench pipeline. Each stage writes its own `logs/<run>/config.yml` snapshot, so no
stray configs are needed — run it, then read `logs/`.

| script | does | notes |
|--------|------|-------|
| `run_bench.py` | fans out the 12 bench scenarios (from `gen_bench.py`) as parallel jobs into `logs/bench_*` | one-shot launcher |
| `run_bench_extra.py` | fires the 3 leftover + re-aggregates | chains after `run_bench.py` |
| `analyze_bench.py` | parses every `logs/bench_*/run.log` into a per-scenario table | speed/‖∇‖/wall summary |
| `agg_summary.py` | rolls all runs into `logs/bench_SUMMARY` | final aggregate CSV |

## Diagnostics / utilities

| script | does |
|--------|------|
| `diag_curvature.py` | per-run Hessian negative-curvature / `xdot_eps` cost audit, plus §C: rebuilds `H`, `g` and `p` at the run's own round-3 exit point (it now loads `logs/<run>/config.yml`, not the live one) and sweeps the regulariser. §C on `logs/ndec8_a20_attr` (20 agents, 447 free DOF): **89 of 447 eigenvalues have \|λ\|<1e-8 and 5 are negative**, λ_max 4.46e+04; at **λ=0 — the shipped `newton_reg_weight_min_full` — the Newton system is numerically singular** (`spsolve` overflows, ‖p‖=inf), while λ=1e-2 gives ‖p‖=1.3e-04 with `gᵀp<0`. This is the direct evidence behind the `regfull` A/B (`--run logs/X`) |
| `diag_stage3.py` | attributes stage-3 residual to individual energy terms / constraints (`--run logs/X`) |
| `diag_energy_active.py` | pushes every term into its active band then re-runs cpp-vs-python — covers `test_deriv_terms.py`'s flat-init blind spot |
| `make_subset.py` | slices the first n agents out of an agents JSON and certifies feasibility — small-scene builder |
| `viz_repair.py` | before/after comparison plots of `traj_init.repair` |
| `diag_latex_balance.py` | checks the energy doc's `$$` blocks balance — doc-maintenance tool |
