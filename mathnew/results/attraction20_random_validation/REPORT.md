# Twenty-agent complete-objective random validation

[Complete timing breakdown](../INTERACTION_TIMINGS.md) · [Directory guide](../README.md)

All six original cases converged after adding mutual collision and attraction. Three random 30 m × 30 m maps each use matched mixed-speed and walking initializations. Original spatial geometry, temporal initialization, targets and fixed controls are preserved. This is evidence for these six cases, not a universal convergence theorem.

Each case starts from its retained collision-only solution, followed by attraction weights 0.0001 → 0.001 → 0.01. All three attraction stages use the full coupled trust-region solver with the agent-block metric. Collision baseline solver choices are documented in [the baseline report](../pair20_random_validation/REPORT.md). Every final case reached the absolute free-gradient tolerance 1e-6; the unchanged alternative relative criterion is 1e-10 with an original-fixture reference.

The selected results use the uninterrupted staged runs. Checkpoint restarts, conditional prepasses and time-aware quadratic directions were auxiliary comparisons; none is required for these six retained solutions.

These are convergence results for the sampled objective. The separate 2001-point display grid finds one out-of-range value in seed 20261231/mixed: agent 11 has g(0.66 s) = -1.06049e-6. The optimization nodes remain feasible. The renderer now omits only that invalid display sample, retaining all other paths and agents, and records it in `display_domain_audit.json`; it never clips or extrapolates. That time is not one of the 400 rendered animation frames. The optimizer, sample grid and saved solution are unchanged.

| Seed | Mode | Attraction-stage accepted steps | Complete pipeline steps | Complete solve seconds | Final gradient L2 | Animation |
|---|---|---|---:|---:|---:|---|
| 20261231 | mixed | 519+190+1899 | 3194 | 1873.52 | 6.79e-07 | [GIF](20261231_mixed/animations/motion_20.gif) · [MP4](20261231_mixed/animations/motion_20.mp4) |
| 20261231 | walking | 956+451+389 | 2283 | 1125.56 | 3.67e-07 | [GIF](20261231_walking/animations/motion_20.gif) · [MP4](20261231_walking/animations/motion_20.mp4) |
| 20270101 | mixed | 1621+111+163 | 2355 | 1265.13 | 9.61e-07 | [GIF](20270101_mixed/animations/motion_20.gif) · [MP4](20270101_mixed/animations/motion_20.mp4) |
| 20270101 | walking | 103+135+114 | 621 | 362.49 | 1.25e-11 | [GIF](20270101_walking/animations/motion_20.gif) · [MP4](20270101_walking/animations/motion_20.mp4) |
| 20270102 | mixed | 175+255+1255 | 2083 | 1531.41 | 4.16e-07 | [GIF](20270102_mixed/animations/motion_20.gif) · [MP4](20270102_mixed/animations/motion_20.mp4) |
| 20270102 | walking | 148+82+162 | 650 | 318.74 | 1.62e-07 | [GIF](20270102_walking/animations/motion_20.gif) · [MP4](20270102_walking/animations/motion_20.mp4) |

Complete pipeline costs include the collision baseline and all three attraction solves. Plotting and offline audits are excluded. Runs were concurrent, with one compute thread per process; these are observed solve times, not isolated performance benchmarks.

The assembled global Hessian is 740 × 740, with 680 free variables after fixing P0 and d0. The last recorded model matrices contain 36,424–57,270 nonzeros (6.65–10.46% of the full matrix). Cross-agent blocks are retained; agent blocks define the trust-region scaling.

T=40 s; 15 spatial controls/order 5 and 7 temporal controls/order 4. P0 and d0 are fixed; the final temporal control is free. Geometry target weight 100, squared length 1, speed 1, each time barrier 1, reverse 1000, wall 1, collision 1. Minimum pair center separation 0.6 m; activation clearance 0.25 m. Attraction uses five groups of four, desired distance 2 m and window [10,30] s. Pair collision uses 1601 same-time nodes; wall uses 65 spatial nodes. Range energy/check/CCD share the union of all enabled time nodes. CCD is continuous in the control-update fraction at those nodes.

## Attraction effect

Attraction is a soft penalty. Distances below report exactly its pair/time samples.

| Seed | Mode | Initial mean distance (m) | Final mean (m) | Final maximum (m) | Final fraction within 2 m |
|---|---|---:|---:|---:|---:|
| 20261231 | mixed | 11.477 | 4.066 | 19.689 | 26.26% |
| 20261231 | walking | 8.336 | 2.351 | 6.368 | 32.58% |
| 20270101 | mixed | 11.437 | 2.196 | 6.108 | 50.59% |
| 20270101 | walking | 6.581 | 2.003 | 5.306 | 54.24% |
| 20270102 | mixed | 11.073 | 2.601 | 7.631 | 37.54% |
| 20270102 | walking | 6.675 | 2.266 | 4.719 | 40.23% |

Per-case directories contain the final paths, 40 s animations, original fixture and targets, full solver traces and intermediate-stage data. Every retained collision baseline and attraction stage passed its accepted-state energy audit. All nine terms were positive somewhere in each complete pipeline; see `activation_summary.json`. The audit uses the optimizer’s C++ position arithmetic near contact. Independent symbolic/autograd derivative tests remain separate and passed. The [50-agent extension](../attraction50_random_validation/REPORT.md) also has six verified final solutions. The [completion audit](../attraction_validation/completion_audit.json) rechecks all retained stages using the current C++ backend.

These six successes use the three-stage attraction schedule, not a single fixed-weight solve from the original initialization. Direct fixed-weight results are reported separately in [the comparison report](../attraction_validation/REPORT.md).
