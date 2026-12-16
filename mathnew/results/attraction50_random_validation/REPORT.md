# Fifty-agent complete-objective validation

Three random maps, each with mixed-speed and walking initializations. Every row uses the collision-only solution followed by attraction weights 0.0001, 0.001, 0.01. Unfinished cases remain listed.

| Seed | Mode | Status | Total accepted steps | Total solve seconds | Final gradient | Animation |
|---|---|---|---:|---:|---:|---|
| 20261231 | mixed | stage_1_process_error_-11 | — | — | — | — |
| 20261231 | walking | converged | 1936 | 2049.92 | 5.52e-07 | [GIF](20261231/walking/motion_50.gif) · [MP4](20261231/walking/motion_50.mp4) |
| 20270101 | mixed | relative_gradient_tolerance | 5147 | 5975.63 | 4.02e-06 | [GIF](20270101/mixed/motion_50.gif) · [MP4](20270101/mixed/motion_50.mp4) |
| 20270101 | walking | converged | 1935 | 2492.65 | 2.04e-07 | [GIF](20270101/walking/motion_50.gif) · [MP4](20270101/walking/motion_50.mp4) |
| 20270102 | mixed | converged | 6077 | 7078.68 | 1.91e-07 | [GIF](20270102/mixed/motion_50.gif) · [MP4](20270102/mixed/motion_50.mp4) |
| 20270102 | walking | converged | 3755 | 3997.98 | 2.42e-07 | [GIF](20270102/walking/motion_50.gif) · [MP4](20270102/walking/motion_50.mp4) |

Totals include the collision baseline and all three attraction stages; rendering and offline audits are excluded. Concurrent solves each use one compute thread. These are observed solve times, not isolated benchmarks.

Original geometry, targets and fixed P0/d0 are preserved. Physical duration 40 s; 15 spatial controls/order 5 and 7 temporal controls/order 4. Absolute gradient tolerance 1e-6 or relative tolerance 1e-10, with the original fixture reference for each stage objective. No checkpoint restart or conditional prepass is used in these retained pipelines.

Mutual collision: minimum separation 0.6 m on 1601 same-time samples. Attraction: fixed groups, 2 m soft threshold, physical-time window [10,30] s and 801 samples. All nine energy terms activate somewhere in every retained baseline-plus-attraction pipeline. The energy audits cover every recorded accepted state; feasibility uses the optimizer's sampled points.

Convergence is separate from achieving the soft 2 m group threshold. Each case includes `attraction_effect.json` and `attraction_distances.png`. Finite successful cases do not prove convergence for every initialization.

The assembled global Hessian has 1850 × 1850 entries, with 1700 free variables after fixing P0 and d0. The last recorded model matrices contain 134,761–154,486 nonzeros (3.94–4.51% of the full matrix). Cross-agent blocks are retained; agent blocks define the trust-region scaling.

Speed uses a soft penalty at 65 time nodes. Dense display diagnostics reveal substantially higher peaks between those nodes. These convergence results do not establish continuous-time speed control. The saved objective and its sampling are unchanged; `speed_resolution.json` records both evaluations.

| Seed | Mode | Maximum at energy nodes (m/s) | Maximum at valid display nodes (m/s) |
|---|---|---:|---:|
| 20261231 | walking | 2.121 | 6.632 |
| 20270101 | mixed | 2.148 | 10.957 |
| 20270101 | walking | 2.073 | 7.031 |
| 20270102 | mixed | 2.122 | 9.582 |
| 20270102 | walking | 2.097 | 6.701 |

One seed-20270101 walking stage first reported a negative Python pair-energy aggregation while the C++ value was positive. The matching state, all 277 component evaluations, and the full audit subsequently passed without changing arithmetic or tolerances. The original anomaly was not reproduced and its cause remains undetermined. The original failure, replay and independent checks are preserved in `continuation/stage_1/audit_replay_record.json` and both audit logs for that case. Future failures save their input arrays.

The separate 2001-point display grid for 20270101/mixed contains 1 out-of-range sample(s), with minimum g=-1.38387917e-07. The optimization nodes remain feasible. Invalid display points are omitted without clipping or extrapolation; other paths and agents remain visible. There are 0 invalid points in the 400 rendered animation frames. See `display_domain_audit.json` in that case. This does not change the sampled objective or saved solution.

The separate 2001-point display grid for 20270102/mixed contains 1 out-of-range sample(s), with minimum g=-6.07591447e-07. The optimization nodes remain feasible. Invalid display points are omitted without clipping or extrapolation; other paths and agents remain visible. There are 0 invalid points in the 400 rendered animation frames. See `display_domain_audit.json` in that case. This does not change the sampled objective or saved solution.

The separate 2001-point display grid for 20270102/walking contains 1 out-of-range sample(s), with minimum g=-1.39503923e-06. The optimization nodes remain feasible. Invalid display points are omitted without clipping or extrapolation; other paths and agents remain visible. There are 0 invalid points in the 400 rendered animation frames. See `display_domain_audit.json` in that case. This does not change the sampled objective or saved solution.

Seed 20261231/mixed exited with SIGSEGV during the second attraction stage. It is not counted as converged. The failed attempt is retained in the aggregate attempt log while an unchanged-input diagnostic replay investigates the crash.

Each retained case includes `reproduce_commands.json`, using retained original fixtures and a fresh output directory for the baseline and attraction stages.
