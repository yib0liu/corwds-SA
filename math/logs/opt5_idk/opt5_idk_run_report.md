# opt5_idk — 100 agents, feasible init + frozen-position cache

`optimizer5.py`, `agents/a100_map2_feas.json`, `coll_tau=0.3` → contact 0.6, `coll_x0=0.06`,
`coll_n_t=120`, `joint_sweeps=1`, caps 100 (solo) / 1000 (block).
Reproduces `logs/opt5_cache` to the digit; this run is the confirmation, not a new result.

## Result

| | |
|---|---|
| `E(x0)` → `after solo` → `E(x_opt)` | 5.536524e+02 → 4.831777e+02 → **4.828283e+02** |
| **collisions** (`check_collisions.py`, 400 samples, contact 0.6) | **0/4950 pairs, 0 runs** |
| min pair distance over t | **0.6430** (contact 0.6, band ends 0.66) |
| wall | 0/100 inside, 0/100 violating `d_wall`, `min(sdf−d_wall)` = **+0.0183** |
| wall time | **147.7 s** — round 1 (100 solos) 63.7 s, round 2 (8 blocks) 76.4 s |
| blocks | sizes 21/5/27/20/19/4/3/1, `it` = 73/16/60/42/37/4/7/1, `‖∇f‖ ≤ 3.7e-07` |
| solos | 2980 Newton iterations, mean 29.8, **99/100** at `‖∇f‖ < 1e-6` |
| global | `‖∇E‖` = 4.279900e-01, Hessian 4010², `nnz` = 72022 |

## Per-block breakdown (round 2 block solve)

8 spatial blocks, disjoint partition of all 100 agents (free DOF per block sum to
4010 = the full global DOF). `free DOF` = number of free variables solved in each
block's `Problem` (= B-spline control points of the block's agents).

| block | #agents | free DOF | iters `it` | final `‖∇f‖` |
|---|---:|---:|---:|---|
| 0 | 21 | 813 | 73 | 5.36e-09 |
| 1 | 5 | 170 | 16 | 3.03e-09 |
| 2 | 27 | 1051 | 60 | 3.72e-07 |
| 3 | 20 | 905 | 42 | 1.78e-08 |
| 4 | 19 | 767 | 37 | 3.79e-10 |
| 5 | 4 | 147 | 4 | 5.01e-08 |
| 6 | 3 | 124 | 7 | 4.15e-08 |
| 7 | 1 | 33 | 1 | 2.05e-12 |
| **total** | **100** | **4010** | **240** | — |

Feasibility is preserved end to end: 0 dead pairs at the start (`min_t d` 0.6346) and 0 at the
optimum (0.6430). 67 pairs sit in the active barrier band, i.e. the barrier is doing work
rather than being inactive.

## Cost breakdown

| | calls | total | avg | share of 132.0 s |
|---|---:|---:|---:|---:|
| `value` | 30045 | 45.5 s | 1.5 ms | 34% |
| `gradient` | 9429 | 34.0 s | 3.6 ms | 26% |
| `hessian` | 3677 | 25.9 s | 7.0 ms | 20% |
| `max_step_size` (CCD) | 3220 | 26.7 s | 8.3 ms | 20% |

3.2 energy evaluations per gradient — that is the line search: 12880 steps, **70.7% full**
(`α=1`), 2.8% below 1e-3, min 7.63e-06, i.e. nobody is pinned against the barrier.
`linear_solve` does not appear: the four rows above already account for 132.0 s of 147.7 s.
CCD is the only item that did not benefit from the position cache (it evaluates positions
through its own path).

## Loose ends

- `[solo71]` hit the 100-iteration cap at `‖∇f‖ = 1.57e-02`; the other 99 reached 1e-6.
- Wall margin at the optimum is only +0.0183 (from +1.2851 at the start): feasible, but some
  agent sits inside the wall barrier's active band (0.40, 0.46].
- `‖∇E‖ = 0.428` globally while every block is at 1e-7..1e-12 — the residual of one BCD sweep
  (`joint_sweeps=1`); there is no global stopping criterion.

## Artifacts

`cg_cd_opt.json`, `collisions.json`, `bp_groups.json`, `trajectories_overlay.png`,
`traj_anim.gif` (16 MB, 120 frames @ 20 fps, block-coloured, red ring radius `coll_tau=0.3`
so two touching rings mean contact), `run.log`, `config.yml`.

Regenerate: `python check_collisions.py --cg_cd logs/opt5_idk/cg_cd_opt.json --out
logs/opt5_idk/collisions.json --summary logs/opt5_idk/bp_groups.json`,
`python anim_traj.py --cg_cd logs/opt5_idk/cg_cd_opt.json --summary
logs/opt5_idk/bp_groups.json --out logs/opt5_idk/traj_anim.gif`,
`python checks/diag_init.py --run logs/opt5_idk`.
