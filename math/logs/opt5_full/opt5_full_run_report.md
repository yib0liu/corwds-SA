# opt5_full run report

`optimizer5.py`, `agents/a100_map2_feas.json`, `coll_horizon = 10`, `coll_tau = 0.3`
(contact `2*coll_tau = 0.6`), `coll_n_t = 120`. All three stages enabled
(`stage = [true, true, true]`): **solo → joint (block BCD) → full unblocked Newton**.
`max_iter = [100, 1000, 1000]`. Reproduces `opt5_idk` through round 2, then adds the
new round-3 full solve. This run is the full 3-stage confirmation.

## Result

| | |
|---|---|
| `E(x0)` → after solo → after joint → **after full** | 5.536524e+02 → 4.831777e+02 → 4.828283e+02 → **4.826625e+02** |
| **collisions** (`check_collisions.py`, 400 samples, contact 0.6) | **0/4950 pairs, 0 runs** |
| min same-time pair distance over `t ∈ [0,10]` | **0.6456** (contact 0.6, clearance 0.0456) |
| wall | 0/100 inside obstacle, `min(sdf − d_wall)` = **+0.0166** (d_wall = 0.4) |
| wall time | **359.6 s** — round 1 (100 solos) ~72 s, round 2 (8 blocks) 76.5 s, round 3 (full) 211.1 s |
| blocks | sizes 21/5/27/20/19/4/3/1, `it` = 73/16/60/42/37/4/7/1, `‖∇f‖ ≤ 3.7e-07` |
| full (round 3) | `it` = 127, `‖∇f‖` = **1.26006e-08**, `E` = 4.826625e+02, `t` = 211.1 s |
| solos | 2980 Newton iterations, mean 29.8, 99/100 at `‖∇f‖ < 1e-6` |
| global | `‖∇E‖` = **1.26006e-08** (machine precision), Hessian 4010², `nnz` = 73220 |

Feasibility is preserved end to end: 0 dead pairs at the start and 0 at the optimum.
The minimum pair distance (0.6456) sits just above contact (0.6); 53+ pairs remain in the
active barrier band, i.e. the barrier is doing real work. Wall margin (+0.0166) is feasible
but tight — tighter than `opt5_idk` (+0.0183), consistent with the full stage nudging a few
agents marginally closer to the wall while driving `‖∇E‖` to zero.

## Per-block breakdown (round 2 block solve)

8 spatial blocks, a disjoint partition of all 100 agents. `free DOF` = free variables solved
in each block's `Problem` (= B-spline control points of the block's agents); the per-block
free DOF sum to 4010 = the full global DOF. `t_s` is wall time measured per block (new in
this run).

| block | #agents | free DOF | iters `it` | final `‖∇f‖` | `t_s` (s) |
|---|---:|---:|---:|---:|---:|
| 0 | 21 | 813 | 73 | 5.36e-09 | 23.519 |
| 1 | 5 | 170 | 16 | 3.03e-09 | 1.241 |
| 2 | 27 | 1051 | 60 | 3.72e-07 | 27.279 |
| 3 | 20 | 905 | 42 | 1.78e-08 | 13.554 |
| 4 | 19 | 767 | 37 | 3.79e-10 | 10.342 |
| 5 | 4 | 147 | 4 | 5.01e-08 | 0.215 |
| 6 | 3 | 124 | 7 | 4.15e-08 | 0.293 |
| 7 | 1 | 33 | 1 | 2.05e-12 | 0.041 |
| **total** | **100** | **4010** | **240** | — | **76.484** |

Round 2 total solve time = 76.484 s over 8 block-solves. After round 2 the global gradient
was `‖∇E‖ = 0.428` (one BCD sweep leaves cross-agent coupling residual); round 3 removes it.

## Collision / feasibility detail

- `check_collisions.py` over `t ∈ [0, 10]`, 400 samples: **0 colliding pairs / 4950**,
  **0 collision runs** (no pair reaches contact 0.6).
- Minimum same-time pair distance = **0.6456** → clearance 0.0456 above contact.
- Wall: **0/100** agents inside any obstacle; `min(sdf − d_wall) = +0.0166` (feasible, tight).

## Round 3 (full unblocked Newton) convergence

One global `Problem` with `free_agents = None` (all 100 agents free, no blocking), started
from the round-2 optimum. From `E = 482.828`, `‖∇E‖ = 0.428` it reached
`‖∇f‖ = 1.26e-08` in **127 iterations** (211.1 s). The trajectory (`loss_curves.png`) is
non-monotonic: it dipped to `‖∇f‖ ≈ 0.03–0.06` around iter 74–82, spiked back to ~1.2 at
iter 83 (a CCD line-search step into a worse region under `reg_weight = 10`), then settled
and converged to machine precision by iter 127. Energy barely moves (already at the optimum);
only `‖∇E‖` is driven to zero — confirming round 3 attacks the coupling residual that
round 2 structurally cannot remove in a single BCD sweep.

## Cost breakdown (profile, backend = cpp)

| phase | calls | total (s) | avg (s) |
|---|---:|---:|---:|
| value | 31379 | 117.831 | 0.0038 |
| gradient | 9897 | 97.862 | 0.0099 |
| hessian | 3826 | 68.965 | 0.0180 |
| max_step_size (CCD) | 3347 | 55.758 | 0.0167 |
| **sum** | **48449** | **340.416** | |

The full-stage Hessian (4010², `nnz = 73220`) is assembled once per iteration; the
regularized Newton + CCD line search dominate the 211 s.

## Artifacts

`cg_cd_opt.json`, `collisions.json`, `bp_groups.json` (spatial blocks, for gif coloring),
`trajectories_overlay.png`, `traj_anim.gif` (block-coloured, red ring radius `coll_tau = 0.3`),
`loss_curves.png` (round-3 E and `‖∇f‖` vs iteration), `solo_once_summary.json`,
`run.log`, `config.yml`.

Regenerate:
```
python check_collisions.py --cg_cd logs/opt5_full/cg_cd_opt.json --out logs/opt5_full/collisions.json
python anim_traj.py --cg_cd logs/opt5_full/cg_cd_opt.json \
    --summary logs/opt5_full/bp_groups.json --out logs/opt5_full/traj_anim.gif
```
