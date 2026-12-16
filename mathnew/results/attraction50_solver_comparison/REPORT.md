# Fifty-agent solver comparisons

All runs start at the same frozen mixed-speed checkpoint (seed 20270101, 1700 prior accepted steps), with attraction weight 0.0001. Targets, coupled energies, sample nodes, fixed controls and original gradient reference are identical. These are auxiliary comparisons, not completed final-weight attraction experiments.

Initial objective 334.941070746; full free-gradient norm 858.225728.

| Method | Termination | Additional accepted steps | Seconds | Objective decrease | Final gradient norm |
|---|---|---:|---:|---:|---:|
| agent-block | max_iterations | 292 | 329.20 | 0.159226 | 1034.61 |
| global-spectral | manually_stopped_cost_comparison | 21 | 397.12 | 0.0116384 | 936.548 |
| conditional-prepass | max_iterations | 536 | 677.13 | 0.223906 | 1031.32 |
| time-aware-prepass | max_iterations | 513 | 682.51 | 0.216221 | 900.962 |
| time-only-prepass | max_iterations | 493 | 619.31 | 0.219645 | 848.028 |

Each completed comparison allows 300 joint proposals. Conditional variants additionally allow six rounds of 40 proposals; their time and accepted updates are included above. Only the selected agent changes during each conditional round, while the full objective and CCD remain active. The time-only variant temporarily holds its spatial controls fixed too. Full joint optimization follows every prepass.

The global-spectral run was stopped after its much higher per-proposal cost and smaller decrease were observed; this is not a solver failure or proof that longer optimization would fail. Concurrent processes each use one compute thread, so these are observed solve times rather than isolated performance measurements.

The three largest gradient blocks at the frozen checkpoint belong to agents 19, 34 and 35 and predominantly come from the lower time barrier. The joint proposal has a sampled time-domain cap of 0.01364. The frozen inputs and original commands remain local under `input/`. The separate `*_reproduce_command.json` files reference the retained fixtures and a fresh temporary output directory.
