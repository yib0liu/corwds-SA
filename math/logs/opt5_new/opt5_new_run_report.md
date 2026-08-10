# opt5 run report — `opt5_new`

## Summary

**wall 1102.0 s (18.4 min); E 1.07e+07 → 197.5; two rounds: solo×100 (geometry only) → joint block solve (20 blocks, 1 sweep); solo 1917 it / 31.9 s; joint 710 it / 1065.9 s.**

Geometric collisions (t∈[0,10], d<τ=0.4): **51** pairs (intra 24 / inter 27 / ungrouped 0) / 51 runs, deepest d_min=0.0120. Only **3** pairs are true penetration (d_min < 0.05); the other 43 are grazing (d_min ∈ [0.35, 0.4)) where the clog penalty is ~3e-4, i.e. the correct optimum of a soft barrier. Root cause of the 3: **temporal aliasing** — t_coll has only 40 nodes (Δt=0.256 s) while 2·v_max·Δt=0.538 > τ=0.4, so crossings happen between samples. See §2b.

**Round 2 is 84% line-search CCD, not assembly and not linear solve.** `max_step_size` = 914.7 s of the 1102 s wall.

Anim: [`traj_anim.gif`](traj_anim.gif) — Collisions: [`collisions.json`](collisions.json)

`energy_grad_by_stage.png` not produced: `postprocess_opt4.py` imports `analyze_a100_opt234` (`TOL`, `_aggregate_stages`, `_coarse`, `plot_energy_grad`), which does not exist anywhere in the repo or its git history. Its log regexes also target the optimizer4 format (`[soloN]`, `--- joint ---`) and do not match optimizer5 (`[sS/blkB]`, `--- round 2: joint`).

---

## 1. Meta

| item | value |
|------|-------|
| wall | **1102.0 s** (≈18.37 min) |
| E(x0) / E(x_opt) | 1.069961e+07 → **1.975452e+02** |
| E after solo | 2.659516e+02 (full weights, all-to-all coll) |
| ‖∇E‖ after joint (all DOF) | **8.936451e-01** |
| joint Hess shape / nnz | (3572, 3572) / 57708 |
| backend / n_agents / free DOF | cpp / 100 / 3572 (full DOF 3872) |
| agents init | `agents/a100_map2_sep1_clog.json` |
| spline | k=3, n_spans_spatial=2, n_spans_temporal=1, DOF/agent ≈ 43 |
| map / world | `maps/map2.txt` / 30.0 |
| traj_duration / coll_horizon | 30.0 / 10.0 (t_coll = [0,10], n=40) |
| coll_mode / coll_tau | clog / 0.4 |
| weights (vel,len,tgt,wall,coll,attr,box,mono) | all 1.0 |
| schedule | round 1 solo ×100 (w_coll=w_attr=0) → round 2 joint, 20 spatial blocks, `joint_sweeps=1` |
| block config | freeze_cell=6.0, freeze_max_block=10 |
| grad_norm_tol | 1e-6 |
| linear solver | Eigen::PardisoLDLT |

## 2. Geometric collisions (primary check)

Criterion: simultaneous `‖p_i − p_j‖ < coll_tau` at any of n_t=400 samples on the collision-energy window `t ∈ [0, coll_horizon]`. Depth = that pair's `d_min` over the window (smaller = deeper).

Classification uses `solo_once_summary.blocks` as the grouping (optimizer5 has no broadphase; `blocks` are the round-2 freeze blocks): **intra** = both agents in the same block, **inter** = different blocks.

| item | value |
|------|-------|
| window | [0, 10] s |
| coll_tau | 0.4 |
| agents / pairs total | 100 / 4950 |
| **colliding pairs** | **51** (1.03% of pairs) |
| collision runs (disjoint intervals) | 51 (every pair has exactly 1 run) |
| agents involved | 61 / 100 |
| blocks: agents in /ungrouped | 100 / 0 (20 blocks) |
| **intra / inter / ungrouped** | **24 / 27 / 0** |
| max time fraction in collision | 0.135 |
| depth all | n=51 min=**0.0120** med=0.3756 mean=0.3507 |
| depth intra | n=24 min=0.0375 med=0.3780 |
| depth inter | n=27 min=**0.0120** med=0.3739 |

### 2a. Depth histogram — the 51 pairs are strongly bimodal

| d_min bin | pairs | reading |
|-----------|------:|---------|
| [0, 0.05) | **3** | **true penetration** — agents essentially on top of each other |
| [0.05, 0.20) | 0 | — |
| [0.20, 0.30) | 2 | meaningful overlap |
| [0.30, 0.35) | 3 | mild |
| [0.35, 0.40) | **43** | grazing: within τ by <12%, no real overlap |

So the useful signal is 3 (at most 8) pairs, not 51. The 43 grazing pairs are the expected behaviour of a `clog` barrier: it pushes pairs to sit just inside τ where the penalty is still cheap, since nothing forces `d ≥ τ` exactly.

### 2b. The 3 penetrating pairs — root cause is temporal aliasing, not blocking

`clog_energy(x, x0)` is called with `x = d²`, `x0 = τ²`. Its singularity is at **d = 0**, not at d = τ; the `x ≤ 0` → 1e9 branch is unreachable for collisions because `d² ≥ 0` always. So `0 < d < τ` is a perfectly differentiable region with a finite repulsive gradient. The barrier is *not* the problem.

The problem is that the collision energy and the collision CCD both sample only the 40 nodes of `t_coll = linspace(0, coll_horizon, viz_n_t)`:

| item | value |
|------|-------|
| `t_coll` nodes | 40 on [0, 10] |
| Δt | **0.2564 s** |
| max relative travel per Δt (2·v_max) | **0.538** |
| coll_tau | **0.400** |

Since 0.538 > 0.400, two agents in relative motion can pass through each other **between two consecutive samples** and the energy never sees it. Measured on the final trajectories (`checks/diag_coll_sampling.py`), 40-node grid vs a 4000-node reference:

| pair | kind | d_min on 40 nodes (what the loss saw) | d_min on 4000 nodes (truth) | clog penalty @40 | clog penalty @truth |
|------|------|-------------------------------------:|----------------------------:|-----------------:|--------------------:|
| (11, 63) | inter | 0.2894 | **0.0020** | **4.49e-02** | **6.69e+04** |
| (83, 84) | inter | 0.2126 | **0.0079** | **3.69e-01** | **3.19e+03** |
| (29, 56) | intra | 0.2856 | **0.0295** | **5.08e-02** | **1.51e+02** |
| (38, 40) | inter | 0.3753 | 0.2847 | 3.33e-04 | 5.23e-02 |
| (56, 66) | intra | 0.3598 | 0.2994 | 1.53e-03 | 3.20e-02 |

The optimizer converged to ‖∇‖ < 1e-6 while paying a penalty of 0.045 for a pair that is actually 0.002 apart. It was not stuck and not blind to the pair — it was correctly minimising a quadrature that under-resolves the event. That also explains `(29,56)`: both agents were free in the same block, so blocking cannot be blamed.

The collision CCD does not help either: it runs on the same 40 nodes, and its `dist_tol = 1e-5` is unrelated to τ, so it only prevents exact coincidence at a sample node, never `d < τ`.

Nyquist requirement: `Δt · (v_i + v_j)_max < τ` → `Δt < 0.4 / 4.2 = 0.095 s` → **n_t > 105** on [0, 10]. The run used 40.

### 2c. Most-involved agents

| agent | # colliding pairs |
|------:|------------------:|
| 84 | 4 |
| 63 | 4 |
| 11, 56, 13, 57, 17, 64 | 3 each |

Agents 84, 63, 11, 56 appear in both the "worst offender" list and the 3 penetrating pairs.

### 2d. Tightest 15 pairs

| i | j | kind | blk_i | blk_j | d_min | t@d_min | frac | runs |
|--:|--:|------|------:|------:|------:|--------:|-----:|-----:|
| 83 | 84 | inter | 1 | 10 | 0.0120 | 4.236 | 0.048 | 1 |
| 11 | 63 | inter | 10 | 12 | 0.0201 | 8.596 | 0.035 | 1 |
| 29 | 56 | intra | 5 | 5 | 0.0375 | 6.291 | 0.035 | 1 |
| 38 | 40 | inter | 9 | 19 | 0.2847 | 9.875 | 0.030 | 1 |
| 56 | 66 | intra | 5 | 5 | 0.2995 | 6.015 | 0.033 | 1 |
| 84 | 88 | inter | 10 | 1 | 0.3126 | 3.283 | 0.043 | 1 |
| 13 | 94 | inter | 12 | 10 | 0.3339 | 9.398 | 0.025 | 1 |
| 37 | 57 | intra | 19 | 19 | 0.3397 | 4.236 | 0.033 | 1 |
| 20 | 86 | inter | 8 | 4 | 0.3531 | 8.346 | 0.037 | 1 |
| 63 | 89 | intra | 12 | 12 | 0.3542 | 10.000 | 0.033 | 1 |
| 17 | 56 | inter | 12 | 5 | 0.3624 | 9.599 | 0.025 | 1 |
| 10 | 78 | intra | 5 | 5 | 0.3635 | 7.043 | 0.040 | 1 |
| 17 | 63 | intra | 12 | 12 | 0.3644 | 3.659 | 0.037 | 1 |
| 13 | 14 | inter | 12 | 10 | 0.3649 | 8.346 | 0.025 | 1 |
| 35 | 57 | inter | 6 | 19 | 0.3652 | 7.368 | 0.022 | 1 |

Full list in [`collisions.json`](collisions.json).

## 3. Broadphase

**N/A.** optimizer5 removed broadphase/union-find/near pre-teams. Collision is all-to-all over every pair touching ≥1 free agent; pruning is done exactly by the `clog` support test (`d² ≥ τ²` → skip) inside `energy_free` / `grad_free` / `hess_free`. The `blocks` in §2 are freeze blocks (a spatial grid on mean `p(t_coll)`), not collision groups.

Blocks: 20, sizes `[3, 5, 5, 5, 8, 8, 10, 2, 8, 5, 7, 3, 10, 2, 3, 2, 2, 5, 3, 4]` (covers all 100 agents, disjoint).

## 4. Stage summary

| phase | #sub | iters | time (s) | time (min) | converged | share of wall |
|-------|-----:|------:|---------:|-----------:|----------:|--------------:|
| round 1 solo | 100 | 1917 | 31.9 | 0.53 | 100/100 | 2.9% |
| round 2 joint (blocks) | 20 | 710 | 1065.9 | 17.77 | 20/20 | 96.7% |
| **ALL** | **120** | **2627** | **1097.8** | **18.30** | **120/120** | 99.6% |

"Converged" = subproblem finished with ‖∇f‖ < 1e-6 on its own free DOF. All 120 subproblems converged locally, yet the **global** ‖∇E‖ = 8.94e-01 — see §8.

## 5. Round-2 block subproblems (solve order)

| # | agents | free DOF | iters | time (s) | s/iter | final‖∇f‖ | conv |
|--:|-------:|---------:|------:|---------:|-------:|-----------:|:----:|
| 0 | 3 | 108 | 25 | 35.1 | 1.40 | 1.69e-09 | Y |
| 1 | 5 | 172 | 16 | 22.3 | 1.39 | 1.30e-11 | Y |
| 2 | 5 | 160 | 1 | 1.5 | 1.52 | 4.96e-07 | Y |
| 3 | 5 | 192 | 27 | 38.9 | 1.44 | 1.27e-08 | Y |
| 4 | 8 | 288 | 29 | 43.4 | 1.50 | 5.15e-07 | Y |
| 5 | 8 | 252 | 104 | 158.0 | 1.52 | 3.70e-07 | Y |
| 6 | 10 | 344 | 61 | 96.1 | 1.58 | 1.55e-07 | Y |
| 7 | 2 | 88 | 6 | 8.3 | 1.39 | 7.53e-08 | Y |
| **8** | 8 | 324 | **146** | **226.0** | 1.55 | 1.95e-08 | Y |
| 9 | 5 | 188 | 27 | 38.6 | 1.43 | 5.37e-07 | Y |
| 10 | 7 | 240 | 57 | 84.5 | 1.48 | 6.09e-07 | Y |
| 11 | 3 | 116 | 22 | 29.9 | 1.36 | 1.39e-08 | Y |
| 12 | 10 | 352 | 74 | 117.0 | 1.58 | 6.30e-09 | Y |
| 13 | 2 | 84 | 1 | 1.4 | 1.40 | 4.14e-13 | Y |
| 14 | 3 | 96 | 1 | 1.4 | 1.40 | 9.50e-09 | Y |
| 15 | 2 | 72 | 1 | 1.4 | 1.40 | 2.13e-12 | Y |
| 16 | 2 | 76 | 16 | 21.7 | 1.36 | 7.81e-11 | Y |
| 17 | 5 | 196 | 37 | 54.1 | 1.46 | 3.19e-09 | Y |
| 18 | 3 | 104 | 8 | 11.7 | 1.46 | 5.09e-07 | Y |
| 19 | 4 | 120 | 51 | 74.6 | 1.46 | 3.10e-07 | Y |

Most expensive: **block 8** (agents 8/20/44/46/51/64/90/98), 146 it / 226.0 s = 20.6% of round 2.

Two structural observations from this table:

- **s/iter is flat at 1.36–1.58 regardless of block size** (2 agents/72 DOF vs 10 agents/352 DOF). Cost per Newton iteration is therefore independent of the block, i.e. splitting into more blocks multiplies total iterations without reducing per-iteration cost. Cause identified in §7.
- Blocks 2, 13, 14, 15 finished at `it=1` with unchanged energy (e.g. blk2 E: 9.288392 → 9.288392). They started already below `grad_norm_tol` and made no progress — locally stationary, globally not.

## 6. Line search α (`final_step_size`)

| set | n | α=1 | α med | α mean | α min | α<0.1 |
|-----|--:|----:|------:|-------:|------:|------:|
| solo | 1917 | 57.1% | 1 | 0.632 | 6.10e-05 | 25.4% |
| joint | 710 | 53.1% | 1 | 0.641 | 1.95e-03 | 15.4% |
| ALL | 2627 | 56.0% | 1 | 0.634 | 6.10e-05 | 22.7% |

### α histogram

| bin | solo | joint | ALL |
|-----|-----:|------:|----:|
| <1e-4 | 76 | 0 | 76 |
| 1e-4~1e-3 | 188 | 0 | 188 |
| 1e-3~1e-2 | 56 | 17 | 73 |
| 1e-2~0.1 | 167 | 92 | 259 |
| 0.1~0.5 | 188 | 130 | 318 |
| 0.5~1 | 147 | 94 | 241 |
| =1 | 1095 | 377 | 1472 |

α is healthy: no tail below 1e-3 in round 2, and 53% full steps. The 264 solo steps below 1e-3 come from the wall barrier during round 1 (collision is off there).

## 7. Profile

```
Profile (backend=cpp):
  value          calls=23952  total=93.745s   avg=0.0039s
  gradient       calls=7243   total=45.316s   avg=0.0063s
  hessian        calls=2938   total=30.313s   avg=0.0103s
  max_step_size  calls=2627   total=914.682s  avg=0.3482s
  sum            calls=36760  total=1084.056s
```

**`max_step_size` is 914.7 s = 83.0% of the 1102 s wall.** Split by round: solo contributes 1917 calls at ≈12 ms (wall CCD only, in C++) ≈ 23 s; the remaining **891.7 s over 710 joint calls = 1.256 s per call**, which exactly reproduces the flat 1.4 s/iter in §5.

Root cause (measured separately): the collision CCD ran in Python/torch (`grad_hess.max_step_size_coll`) and built `P0 = stack([trajs0[a].p(t) for a in ids])` over **all 100 agents** on every call — ≈12 ms per torch B-spline `p(t)` × 100 — regardless of how many agents were free, and regardless of whether the search exited at α=1.

For scale, the actual work is tiny: `hessian` averages 10.3 ms and `linear_solve` was ~1 ms per solve.

## 8. Brief reading

- **Collisions are a quadrature problem, not an optimisation failure.** 51/4950 pairs breach τ. 43 of them only graze (d_min ≥ 0.35 vs τ=0.4) where the `clog` penalty is ~3e-4 — that is the correct optimum of a soft barrier, not a bug. The 3 real defects (d_min < 0.05) are caused by `t_coll` having only 40 nodes: Δt=0.2564 s × 2·v_max = 0.538 > τ=0.4, so a crossing can happen entirely between two samples. On the 40-node grid the loss saw d=0.29 and a penalty of 0.045; the truth is d=0.002 and a penalty of 6.7e+04. See §2b.
- **Neither the barrier nor the blocking is at fault for those 3 pairs.** `clog`'s singularity is at d=0 (`x=d²`, `x0=τ²`), the 1e9 branch is unreachable for collisions, and `0 < d < τ` has a finite repulsive gradient. `(29,56)` had both agents free in the *same* block and still ended at d=0.0295, which rules out the freeze/BCD explanation. The collision CCD is on the same 40 nodes with `dist_tol=1e-5`, so it cannot enforce τ either.
- **Fix: raise the collision time resolution.** Nyquist needs n_t > 105 on [0, 10]; `viz_n_t=40` currently sets both `t` (vel/attr, on [0,30] → Δt=0.77 s) and `t_coll`. Give `t_coll` its own count (e.g. `coll_n_t: 200`), or replace node sampling with a continuous per-span closest-distance test (conservative advancement) as in IPC.
- **Locally converged ≠ globally converged.** All 120 subproblems hit ‖∇f‖ < 1e-6 on their own DOF, but global ‖∇E‖ = 8.94e-01. With `joint_sweeps=1` this is expected: block Gauss–Seidel destroys earlier blocks' stationarity. Blocks 2/13/14/15 exiting at `it=1` with zero energy change is the same symptom. Needs `joint_sweeps > 1` with a global ‖∇E‖ stopping test.
- **The dominant cost had nothing to do with the maths.** 83% of wall time was the Python collision CCD in the line search, at a fixed 1.26 s per call independent of block size. `linear_solve` — the thing block-solving is supposed to save — was ~0.1% of the wall. Therefore the 20-block split was a net loss on this run: it multiplied Newton iterations while per-iteration cost stayed constant.
- **Most expensive subproblem:** block 8 (8 agents, 146 it, 226 s, 20.6% of round 2). It also contains agent 64 and 90, two of the most collision-involved agents — consistent with a congested cell that a single BCD sweep cannot resolve.
