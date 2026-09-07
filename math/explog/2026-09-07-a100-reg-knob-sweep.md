# 2026-09-07 — OPEN-12 round-2 polysolve knob sweep on 100 agents (coupling + 255)

## Goal
Test the polysolve knobs listed in OPEN-12 §5 on a **real** 100-agent run (replay of
`a100coup255`), because the `checks/diag_polysolve_knobs.py` replay could never reach the
stall (`blk2` needed 2023 s in the real run vs 41 s from the initial state).

## Setup
- Blocking: `coupling` + `freeze_max_block_dof: 255` — identical to `a100coup255`.
- Agents: `agents/a100_map2_feas_attr.json` (100 agents, map2).
- Solver: `optimizer5.py`; round-2 polysolve params read **straight from `config.yml`**
  knob keys (filled with polysolve defaults so the baseline reproduces today's behaviour —
  no more `if ... is not None` guards). Per-run overrides via `--config tmp/cfg_*.yml`.
- Control = `a100_base` = `a100coup255` replay. Reference: WALL 4371 s, round2 2320 s,
  round3 891 iters → `‖∇f‖` 6.66e-6.

## Variants (tmp/cfg_*.yml)
| name | override |
|---|---|
| a100_base | (control) |
| a100_reg1e-2 | `newton_reg_weight_min: 1e-2` |
| a100_lsmsi12 | `ls_max_step_size_iter: 12` |
| a100_psd | `newton_force_psd_projection: true` |
| a100_xdelta1e-8 | `x_delta_tol: 1e-8` |
| a100_reg1e-2_lsmsi12 | `newton_reg_weight_min: 1e-2` + `ls_max_step_size_iter: 12` |

## Launch
```bash
for name in a100_base a100_reg1e-2 a100_lsmsi12 a100_psd a100_xdelta1e-8 a100_reg1e-2_lsmsi12; do
  nohup python optimizer5.py --out_dir logs/$name --config tmp/cfg_$name.yml > tmp/run_$name.log 2>&1 &
done
```

## Results (as of 2026-09-07 14:26; only `a100_reg1e-2_lsmsi12` finished)
| variant | WALL | round2 | r3 iters | r3 `‖∇f‖` | verdict |
|---|---:|---:|---:|---:|---|
| a100_base | running | 2470 s | — | — | control replay |
| a100_reg1e-2 | running | 1352 s | 1221 | 0.041 | near-converged, ~−20% expected |
| a100_lsmsi12 | running | 2274 s | 833 | 13.05 | no-op, worse |
| a100_psd | running | 2409 s | 752 | 127.9 | no-op (silently swaps SparseNewton→SparseProjectedNewton) |
| a100_xdelta1e-8 | running | 2517 s | 680 | 103.7 | no-op + `‖Δx‖_rel=277` step blow-up |
| a100_reg1e-2_lsmsi12 | **3489 s** | **472 s** | 1489 | 9.4e-7 | **−20% vs 4371 s**, clean convergence |

## Takeaways
1. `reg_weight_min=1e-2` is THE round-2 fix (confirms replay): the 8 stalled blocks go
   from `‖∇f‖` 0.16–5.3 → ~1e-6; round2 2320 → 472 s (−80% in the combined variant).
2. `ls_max_step_size_iter` / `force_psd_projection` / `x_delta_tol` are confirmed no-ops
   (or harmful) on the real stalled blocks — same verdict as replay, now on a full run.
   `x_delta_tol=1e-8` makes `‖Δx‖_rel` explode to 277; `force_psd_projection` silently
   changes the solver. Drop all three.
3. **Round-3 numerical plateau is the new bottleneck.** reg variants land round 3 in a
   *flat, ill-conditioned basin*: `1/2Δx^THΔx=nan` (non-PSD / NaN Hessian directions) and
   RobustArmijo crushes the step (`descent_step_size=0.248`), so round 3 crawls 1489 iters
   (vs control 891) to reach 1e-6. Round 2's −80% is mostly clawed back → net −20%, not −80%.
4. `‖∇f‖` small ≠ near-minimum: reg forces the blocks into a flat basin where the gradient
   is naturally small, so Newton is only linear-convergent there. Control starts "high" but
   on a well-conditioned steep region and二次-converges in 891 iters.
5. Quality is fine: `a100_reg1e-2_lsmsi12` final `‖∇E‖=9.4e-7`, `E=152.36` (better residual
   than control's 6.66e-6) — no solution degradation.

## Next (OPEN-12 follow-ups)
- Adopt `reg_weight_min=1e-2` as the round-2 default (done in `config.yml` knob defaults).
- Attack the round-3 plateau: regularise round-3's Newton, or relax `tol_full` to ~1e-4
  (the 1e-4-level `‖∇f‖` is numerical noise from the NaN Hessian directions — chasing 1e-6
  buys nothing), or early-stop. That is where the remaining time lives.
