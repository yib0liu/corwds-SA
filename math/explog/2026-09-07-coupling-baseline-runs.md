# Coupling-split baseline runs (a100coup255 family + a50coup180_i300)

Date: 2026-09-07
Scope: the `freeze_block_mode: coupling` + DOF-cap family that became the shipped
blocking config. These are the baseline runs that OPEN-12 / OPEN-5 item 2/3 are
measured against. Pulled directly from each `logs/<name>/run.log` + the per-run
`config.yml` copy (not from the OPEN-ITEMS prose, to avoid transcription drift).

Link back: `changelog/OPEN-ITEMS.md` — a100coup255 cited at L140, L221–223, L274–309,
L330–343, L493–494; a50coup180_i300 at L309.

## Run settings

| run | agents | agents_init_path | freeze_block_mode | freeze_max_block_dof | max_iter_block | freeze_cell | tol_full | newton_reg_weight_min | max_iter_full |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| a100coup255 | 100 | agents/a100_map2_feas_attr.json | coupling | 255 | 1000 | 12.0 | 1e-6 | (none) | 4000 |
| a100coup255_ccd | 100 | agents/a100_map2_feas_attr.json | coupling | 255 | 1000 | 12.0 | 1e-6 | (none) | 4000 |
| a100coup255_i300 | 100 | agents/a100_map2_feas_attr.json | coupling | 255 | **300** | 12.0 | 1e-6 | (none) | 4000 |
| a50coup180_i300 | 50 | agents/a50_map2_feas_attr.json | coupling | 180 | **300** | 12.0 | 1e-6 | (none) | 4000 |

- `ccd` variant: result is within −0.8% of a100coup255 (see OPEN-ITEMS L493–494 for the
  exact knob); kept here only because it was logged separately. Treat as a100coup255's
  twin unless the OPEN-ITEMS entry says otherwise.
- `i300` suffix = `max_iter_block=300` (the stall-killing cap from OPEN-5 item 5).

## Results

| run | WALL (s) | round2 solve (s) | r1+r3+IO ≈ WALL−r2 (s) | round3 iters | round3 ‖∇f‖ | final ‖∇E‖ | final E |
|---|---:|---:|---:|---:|---:|---:|---:|
| a100coup255 | 4371.06 | 2320.31 | 2050.75 | 891 | 6.66e-6 | 4.24e-7 | 1.530406e+02 |
| a100coup255_ccd | 4337.58 | 2309.99 | 2027.59 | 891 | 6.66e-6 | 4.24e-7 | 1.530406e+02 |
| a100coup255_i300 | 3549.04 | 460.14 | 3088.90 | 1436 | 3.15e-6 | 3.75e-7 | 1.529240e+02 |
| a50coup180_i300 | 1006.02 | 95.89 | 910.13 | 804 | 8.76e-6 | 4.64e-7 | 1.177328e+02 |

Note: only `round 2 total solve time` is printed in the logs; round1 and round3 are not
timed separately, so the r1+r3+IO column is `WALL − round2` and is an upper bound on
round3 alone.

## Per-run notes

### a100coup255 (control for the 100-agent coupling study)
- Shipped config: coupling + DOF 255, 12 blocks (OPEN-ITEMS L274). Blk2 hits the 1000-iter
  cap and stalls (OPEN-ITEMS L330–331) — this stall is what item 5 is about.
- round2 = 2320.3 s is the dominant cost (53% of WALL). round3 exits clean at 891 iters
  with ‖∇f‖ 6.66e-6.
- Energy 153.04 — the quality reference all later variants are compared to.

### a100coup255_ccd
- Within −0.8% of a100coup255 on WALL (4337.6 vs 4371.1) and identical convergence. Logged
  separately as a decomposition variant; no decision depends on it.

### a100coup255_i300 (max_iter_block=300)
- The stall cap cuts round2 from 2320.3 → **460.1 s (−80%)**, the single biggest round-2
  win in the family.
- But round3 iters rise 891 → 1436 and r1+r3+IO grows to 3088.9 s (early round-2 exit
  leaves a worse global point for the global Newton). Net WALL = 3549.0 s (−19% vs 4371).
- Quality preserved: E = 152.92, ‖∇E‖ = 3.75e-7 — same energy as the control.
- This is the "flat cap clawed back by round 3" pattern that OPEN-12 §8 later re-derives
  with `newton_reg_weight_min` instead of a cap.

### a50coup180_i300 (50 agents, DOF 180, max_iter_block=300)
- Small-scale twin: WALL 1006.0 s, round2 only 95.9 s. round3 804 iters, ‖∇f‖ 8.76e-6.
- Energy 117.73 (different problem scale — 50 agents, not 100).
- Confirms the coupling + cap recipe also dominates at 50 agents (OPEN-ITEMS L309:
  a50coup180_i300 vs a50grid180 −34% wall, though +52% vs the un-capped a50coup180 because
  of the same round-3-clawback effect).

## Takeaways for OPEN-12 / OPEN-5
1. Coupling + DOF cap is the shipped blocker; these four runs are the baselines.
2. The recurring story: **anything that shrinks round 2 gets partially clawed back by round
   3** (more iters, worse start) — a100coup255_i300 (−19% net despite −80% round2) and the
   OPEN-12 `reg_weight_min=1e-2` run (−20% net despite −80% round2) are the same phenomenon.
3. Round-3 is the real remaining cost; see OPEN-12 §8 for the plateau hypothesis and the
   proposed round-3 regularise / relax-`tol_full` fixes.
