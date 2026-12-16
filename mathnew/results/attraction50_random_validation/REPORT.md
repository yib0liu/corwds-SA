# Fifty-agent complete-objective validation

[Complete timing breakdown](../INTERACTION_TIMINGS.md) · [Directory guide](../README.md)

Three random maps, each with mixed-speed and walking initializations. Every row uses the collision-only solution followed by attraction weights 0.0001, 0.001, 0.01. All six final objectives satisfy the original gradient stopping criteria; one stage required a full replay after a process crash, recorded below.

| Seed | Mode | Status | Total accepted steps | Total solve seconds | Final gradient | Animation |
|---|---|---|---:|---:|---:|---|
| 20261231 | mixed | relative_gradient_tolerance | 6941 | 7972.96 | 2.83e-06 | [GIF](20261231_mixed/animations/motion_50.gif) · [MP4](20261231_mixed/animations/motion_50.mp4) |
| 20261231 | walking | converged | 1936 | 2049.92 | 5.52e-07 | [GIF](20261231_walking/animations/motion_50.gif) · [MP4](20261231_walking/animations/motion_50.mp4) |
| 20270101 | mixed | relative_gradient_tolerance | 5147 | 5975.63 | 4.02e-06 | [GIF](20270101_mixed/animations/motion_50.gif) · [MP4](20270101_mixed/animations/motion_50.mp4) |
| 20270101 | walking | converged | 1935 | 2492.65 | 2.04e-07 | [GIF](20270101_walking/animations/motion_50.gif) · [MP4](20270101_walking/animations/motion_50.mp4) |
| 20270102 | mixed | converged | 6077 | 7078.68 | 1.91e-07 | [GIF](20270102_mixed/animations/motion_50.gif) · [MP4](20270102_mixed/animations/motion_50.mp4) |
| 20270102 | walking | converged | 3755 | 3997.98 | 2.42e-07 | [GIF](20270102_walking/animations/motion_50.gif) · [MP4](20270102_walking/animations/motion_50.mp4) |

Totals include the collision baseline and all three attraction stages; rendering and offline audits are excluded. Concurrent solves each use one compute thread. These are observed solve times, not isolated benchmarks.

Original geometry, targets and fixed P0/d0 are preserved. Physical duration 40 s; 15 spatial controls/order 5 and 7 temporal controls/order 4. Absolute gradient tolerance 1e-6 or relative tolerance 1e-10, with the original fixture reference for each stage objective. No checkpoint restart or conditional prepass is used in these retained pipelines.

Mutual collision: minimum separation 0.6 m on 1601 same-time samples. Attraction: fixed groups, 2 m soft threshold, physical-time window [10,30] s and 801 samples. All nine energy terms activate somewhere in every retained baseline-plus-attraction pipeline. The energy audits cover every recorded accepted state; feasibility uses the optimizer's sampled points.

Convergence is separate from achieving the soft 2 m group threshold. Each case includes `attraction_effect.json` and `attraction_distances.png`. Finite successful cases do not prove convergence for every initialization.

The assembled global Hessian has 1850 × 1850 entries, with 1700 free variables after fixing P0 and d0. The last recorded model matrices contain 134,761–154,952 nonzeros (3.94–4.53% of the full matrix). Cross-agent blocks are retained; agent blocks define the trust-region scaling.

Speed uses a soft penalty at 65 time nodes. Dense display diagnostics reveal substantially higher peaks between those nodes. These convergence results do not establish continuous-time speed control. The saved objective and its sampling are unchanged; `speed_resolution.json` records both evaluations.

| Seed | Mode | Maximum at energy nodes (m/s) | Maximum at valid display nodes (m/s) |
|---|---|---:|---:|
| 20261231 | mixed | 2.119 | 8.695 |
| 20261231 | walking | 2.121 | 6.632 |
| 20270101 | mixed | 2.148 | 10.957 |
| 20270101 | walking | 2.073 | 7.031 |
| 20270102 | mixed | 2.122 | 9.582 |
| 20270102 | walking | 2.097 | 6.701 |

One seed-20270101 walking stage first reported a negative Python pair-energy aggregation while the C++ value was positive. The matching state, all 277 component evaluations, and the full audit subsequently passed without changing arithmetic or tolerances. The original anomaly was not reproduced and its cause remains undetermined. The original failure, replay and independent checks are preserved in `continuation/stage_1/audit_replay_record.json` and both audit logs for that case. Future failures save their input arrays.

The separate 2001-point display grid for 20261231/mixed contains 2 out-of-range sample(s), with minimum g=-9.52695429e-07. The optimization nodes remain feasible. Invalid display points are omitted without clipping or extrapolation; other paths and agents remain visible. There are 0 invalid points in the 400 rendered animation frames. See `display_domain_audit.json` in that case. This does not change the sampled objective or saved solution.

The separate 2001-point display grid for 20270101/mixed contains 1 out-of-range sample(s), with minimum g=-1.38387917e-07. The optimization nodes remain feasible. Invalid display points are omitted without clipping or extrapolation; other paths and agents remain visible. There are 0 invalid points in the 400 rendered animation frames. See `display_domain_audit.json` in that case. This does not change the sampled objective or saved solution.

The separate 2001-point display grid for 20270102/mixed contains 1 out-of-range sample(s), with minimum g=-6.07591447e-07. The optimization nodes remain feasible. Invalid display points are omitted without clipping or extrapolation; other paths and agents remain visible. There are 0 invalid points in the 400 rendered animation frames. See `display_domain_audit.json` in that case. This does not change the sampled objective or saved solution.

The separate 2001-point display grid for 20270102/walking contains 1 out-of-range sample(s), with minimum g=-1.39503923e-06. The optimization nodes remain feasible. Invalid display points are omitted without clipping or extrapolation; other paths and agents remain visible. There are 0 invalid points in the 400 rendered animation frames. See `display_domain_audit.json` in that case. This does not change the sampled objective or saved solution.

A separate audit of seed-20261231/mixed stage 1 initially reported an invalid pair distance at snapshot 377. Re-evaluation with both C++ and independent SciPy positions found a minimum distance of 0.606657 m at that snapshot. Independent replay of all 886 states found a minimum of 0.606632 m; the full energy audit also passed on replay without changing the objective or tolerances. Sanitizer checks passed. The original diagnostic anomaly remains unexplained. Failure and replay evidence are preserved in that case’s `continuation/stage_1/audit_replay_record.json`.

Seed 20261231/mixed originally exited with SIGSEGV in the second attraction stage. That entire stage was replayed from the same stage-0 solution, keeping the original objective, targets and tolerances. Its first 672 accepted states match exactly and the replay converged. The crash was not reproduced; its cause remains undetermined. Sanitizer checks of the saved pre-crash state passed. The original failure is recorded in `../attraction_validation/attempts.json`; selected-pipeline timings exclude that failed attempt, whose last recorded elapsed time was 636.54 s.

Each retained case includes `reproduce_commands.json`, using retained original fixtures and a fresh output directory for the baseline and attraction stages.

The [completion audit](../attraction_validation/completion_audit.json) re-evaluates all retained stages with the current C++ backend and checks original targets, fixed controls, references and media. Run `python -m mathnew.tests.audit_interaction_validation` to repeat it. [70 related tests passed](../attraction_validation/current_tests.json).

These six successes use the three-stage attraction schedule, not a single fixed-weight solve from the original initialization. Direct fixed-weight results are reported separately in [the comparison report](../attraction_validation/REPORT.md).
