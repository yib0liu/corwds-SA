# Twenty-agent mutual-collision validation

[Complete timing breakdown](../INTERACTION_TIMINGS.md) · [Directory guide](../README.md)

Three fresh random 30 m × 30 m maps, seven interior obstacles each. Each map has matched mixed-speed and approximately 1 m/s initializations. Original targets and initial controls are preserved. All six cases have a converged result; the last two also used a solver comparison, so this does not establish universal convergence of ordinary Newton.

| Seed | Initialization | Solver | Accepted steps | Solve seconds | Final gradient L2 | Relative gradient |
|---|---|---|---:|---:|---:|---:|
| 20261231 | mixed | polysolve | 586 | 283.75 | 1.33e-06 | 9.37e-11 |
| 20261231 | walking | polysolve | 487 | 200.83 | 5.41e-07 | 1.33e-08 |
| 20270101 | mixed | polysolve | 460 | 200.30 | 8.25e-07 | 7.2e-11 |
| 20270101 | walking | polysolve | 269 | 160.06 | 9.99e-07 | 4.54e-10 |
| 20270102 | mixed | trust-region | 398 | 164.28 | 3.6e-06 | 6.74e-11 |
| 20270102 | walking | trust-region | 258 | 94.54 | 9.77e-07 | 3.25e-08 |

Convergence: absolute free-gradient L2 ≤ 1e-6 or relative gradient ≤ 1e-10, with the reference taken from the original initialization. Trust-region trials: 519 mixed and 366 walking; the table counts accepted steps. All cases use full coupled Hessians. No target, weight, feasibility bound or tolerance changes were made for trust-region.

T = 40 s; 15 spatial controls, order 5; 7 temporal controls, order 4. P0 and d0 fixed; last temporal control free. Weights: squared length 1, target 100, speed 1, each time barrier 1, reverse 1000, wall 1, mutual collision 1. Minimum pair separation 0.6 m, barrier activation clearance 0.25 m. Pair and time-domain checks share 1601 time nodes; wall checks use the energy’s 65 spatial nodes. CCD is continuous in the control update at those nodes.

All six accepted-iterate audits show every enabled term became positive. The ordinary Newton comparison for seed 20270102 mixed also converged: 3762 steps, 1671.38 seconds, final gradient 5.01e-6 and relative gradient below 1e-10. Its walking comparison reached the 4000-step limit after 1685.70 seconds: gradient 0.011932, so it did not converge. The same walking input converged with trust-region in 258 accepted steps. Thus ordinary Newton passed five of these six cases within the chosen budget; the retained solver results cover all six. Concurrent single-thread runs were used, so times are not isolated benchmarks.

Each case directory contains initialization, curves, solver history, path plots and physical-time `motion_20.gif` / `motion_20.mp4` animations. Media stay local under the repository’s media ignore rules.
