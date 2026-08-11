# opt5_solo run report

Solo-only run — round 2 (block joint) commented out in `optimizer5.main`.
100 agents, receding horizon window `t ∈ [0, 10]` s (`coll_horizon = 10`).
Config: `agents/a100_map2_feas.json`. Output: `cg_cd_opt.json`.

## Result

| quantity | value |
|---|---|
| `E(x0)` | `5.536524e+02` |
| `E(x_opt)` (after solo) | `4.831777e+02` |
| `‖∇E‖` over all DOFs (after solo, computed separately)* | `2.585e+00` |
| wall time | `67.302 s` |
| Hessian | `(4010, 4010)`, `nnz = 72022` |

\* The `‖∇E‖` print was added to `optimizer5.py` *after* this run, so the number
was recomputed post-hoc with a one-off script on `cg_cd_opt.json`. It is the same
all-to-all `Problem` as in `opt5_idk`, so it is directly comparable to that run's
`final ‖∇E‖ = 4.279900e-01`.

## Comparison with the full solo+joint run (`opt5_idk`)

| | solo-only (this run) | solo+joint (`opt5_idk`) |
|---|---:|---:|
| `E(x_opt)` | `4.831777e+02` | `4.828283e+02` |
| `‖∇E‖` (all DOFs) | `2.585e+00` | `4.279900e-01` |
| wall time | `67.3 s` | `147.7 s` |

Round 2 (8 block-joint sweeps, 76.4 s) bought only 0.5% of the energy
(`−0.35` on `4.83e+02`) but cut the **global gradient norm by 6×**
(`2.585 → 0.428`). Energy is flat because it is already near the optimum; the
residual `‖∇E‖ = 2.585` is real and concentrated in cross-agent coupling, which
solo (block size 1) structurally cannot remove. **Conclusion: round 2 is not
wasted — it is the only mechanism that attacks `‖∇E‖`, not `E`.** The right
metric for "do we need round 2" is `‖∇E‖`, not `ΔE`.

## Collision / feasibility (`check_collisions.py`, 400 samples over `t ∈ [0,10]`)

- **collisions: 0 / 4950** pairs (`contact = 2·coll_tau = 0.6`). 0 runs at contact.
- `min_t d = 0.6308`; **53 pairs** sit in the active barrier band `(0.60, 0.66]`
  (the barrier is doing real work, not idle).
- **wall**: 0/100 inside obstacle, 0/100 violate `d_wall=0.4`;
  `min(sdf − d_wall) = +0.0183` (down from `+1.2851` at the start — feasible but
  one agent is right at the wall barrier's active band `(0.40, 0.46]`).
- BP split of the 8 groups: intra 0 / inter 0 / ungrouped 0.

## Per-solo convergence (`logs/opt5_solo/run.log`)

- 100 solo solves, 2980 Newton iterations, **mean 29.8** iters/solo.
- **1 hit the 100-iter cap**: `[solo71]` at `‖∇f‖ = 1.57e-02` (the other 99 reach
  `1e-6`). Not a violation, but a marker.

## Profile (`backend=cpp`)

| phase | calls | total | avg |
|---|---:|---:|---:|
| value | 27752 | 19.846 s | 0.0007 s |
| gradient | 8601 | 11.667 s | 0.0014 s |
| hessian | 3395 | 10.054 s | 0.0030 s |
| max_step_size | 2980 | 15.746 s | 0.0053 s |
| **sum** | **42728** | **57.313 s** | |

`max_step_size` is 27% of the 67.3 s wall (vs 18% of 147.7 s in the joint run) —
removing round 2 makes the CCD a larger fraction, which is why OPEN-4 (caching
frozen-agent curves inside CCD) is more relevant for the solo-only config.

## Line search

11920 steps: 70.5% full step, **3.0% below `1e-3`**, min `7.63e-06`
(= `dist_tol`, i.e. a step rejected at the CCD floor — feasibility held by
Armijo fallback, not by fraction-to-boundary, see prior discussion).

## Loose ends (same as `opt5_idk`, unchanged by dropping round 2)

1. `‖∇E‖ = 2.585` at the optimum — solo cannot reduce it; only joint/Newton can.
2. `[solo71]` at 100-iter cap (`‖∇f‖ = 1.57e-02`), 99/100 reach `1e-6`.
3. Wall margin `min(sdf − d_wall) = +0.0183` — feasible but tight.

## Per-term energy & gradient (`loss_terms/per_term_bar.png`, `per_term.csv`)

Computed via one-hot-weight `Problem`s (cpp backend). Each term's weighted `E_k`
and `‖∇E_k‖` at the three checkpoints:

| term | x0 E | solo E | joint E | x0 ‖g‖ | solo ‖g‖ | joint ‖g‖ |
|---|---:|---:|---:|---:|---:|---:|
| vel  | 3.62e+01 | 1.09e-02 | 1.81e-03 | 5.80e+02 | **1.18** | **0.14** |
| len  | 1.77e+02 | 1.42e+02 | 1.42e+02 | 3.23e+00 | 1.45 | 1.44 |
| tgt  | 0 | 4.75e-01 | 4.74e-01 | 0 | 1.38 | 1.38 |
| wall | 0 | 9.22e-03 | 9.34e-03 | 0 | 0.41 | 0.42 |
| coll | 3.49e-03 | 3.39e-03 | 1.16e-03 | 1.01e+01 | **2.25** | **0.50** |
| attr | 0 | 0 | 0 | 0 | 0 | 0 |
| box  | 0 | 5.0e-04 | 5.0e-04 | 0 | 5.94 | 5.94 |
| mono | 3.40e+02 | 3.40e+02 | 3.40e+02 | 5.94e+00 | 5.95 | 5.95 |

**"global not converged" ≠ "each term not converged".** At the joint optimum
(`‖∇E‖=0.428`) the per-term gradients are still large (len 1.44, tgt 1.38,
box 5.94, mono 5.95) — they cancel pairwise (len↔tgt want opposite path lengths,
box↔mono), so `Σ∇E_k=0` does not require any single `∇E_k=0`. The residual that
round 2 removes is concentrated in the **coupling terms vel (1.18→0.14) and
coll (2.25→0.50)**, exactly the two terms that depend on neighbor/time coupling.
Self-terms (len/tgt/wall) are already at their cancelling equilibrium after solo
and barely move under joint. (`loss_log`'s own plot path was unusable here: it
takes the slow Python torch analytic grads, ~hangs on 100 agents; the cpp
`Problem.value`/`gradient` used above are 0.1 s/call.)

## Outputs

- `traj_anim.gif` — 15 MB, 120 frames / 20 fps, 8 block colors, red radius `coll_tau = 0.3`.
- `collisions.json` — full collision + BP report.
- `bp_groups.json` — the 8 spatial blocks round 2 *would* have used.
- `trajectories_overlay.png` — static overlay.
