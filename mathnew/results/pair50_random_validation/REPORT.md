# Fifty-agent collision baseline validation

[Complete timing breakdown](../INTERACTION_TIMINGS.md) · [Directory guide](../README.md)

Three random 30 m maps, each with matched mixed-speed and walking initializations. This is the collision-only baseline for the complete-objective attraction study. All six selected cases satisfy the recorded gradient criteria.

| Seed | Mode | Status | Accepted steps | Seconds | Final gradient L2 | Relative gradient | Animation |
|---|---|---|---:|---:|---:|---:|---|
| 20261231 | mixed | relative_gradient_tolerance | 1497 | 1635.94 | 2.6e-06 | 2.11e-11 | [GIF](20261231_mixed/animations/motion_50.gif) · [MP4](20261231_mixed/animations/motion_50.mp4) |
| 20261231 | walking | converged | 974 | 781.20 | 8.13e-07 | 3.93e-10 | [GIF](20261231_walking/animations/motion_50.gif) · [MP4](20261231_walking/animations/motion_50.mp4) |
| 20270101 | mixed | relative_gradient_tolerance | 1173 | 1246.17 | 7.49e-06 | 8.78e-11 | [GIF](20270101_mixed/animations/motion_50.gif) · [MP4](20270101_mixed/animations/motion_50.mp4) |
| 20270101 | walking | converged | 670 | 879.69 | 8.2e-07 | 6.87e-10 | [GIF](20270101_walking/animations/motion_50.gif) · [MP4](20270101_walking/animations/motion_50.mp4) |
| 20270102 | mixed | relative_gradient_tolerance | 799 | 1094.66 | 8.39e-06 | 9.35e-11 | [GIF](20270102_mixed/animations/motion_50.gif) · [MP4](20270102_mixed/animations/motion_50.mp4) |
| 20270102 | walking | converged | 2314 | 2240.44 | 8.94e-07 | 2.01e-11 | [GIF](20270102_walking/animations/motion_50.gif) · [MP4](20270102_walking/animations/motion_50.mp4) |

Physical duration 40 s; 15 spatial controls/order 5, 7 temporal controls/order 4. Only P0.x/P0.y/d0 are fixed; the final temporal control remains free. Full coupled trust-region solver with agent-block metric. Original absolute tolerance 1e-6 or relative tolerance 1e-10; relative reference is the original fixture.

Weights: squared length 1, geometry target 100, speed 1, each time barrier 1, reverse 1000, wall 1, mutual collision 1. Pair minimum separation 0.6 m, activation clearance 0.25 m, 1601 same-time samples; 65 wall spatial samples. Energy, range validation and maxstep use their matching fixed nodes.

Every retained case preserves its original targets and fixed controls, has all eight terms activated in its accepted-state audit, and includes paths plus a 40-second animation. Solve times exclude rendering and audits; processes ran concurrently with one compute thread each. CCD performance improvements during the batch preserve the step bounds; already-running processes keep their loaded binary. These are observed solve times, not isolated benchmarks.

The joint system has 1850 total controls and 1700 free coordinates. The retained final assembled Hessians have 68,484–99,396 stored entries (2.00–2.90% of the full dense matrix). Cross-agent blocks remain in the global solve. These final sparsity counts do not measure conditioning or prove that every iteration has this pattern.
