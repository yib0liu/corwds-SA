# Shared sampled range: convergence comparison

All six runs met the unchanged gradient criterion: absolute L2 ≤ 1e-6 or relative L2 ≤ 1e-10 against the original initialization. Three met the absolute criterion and three met the relative criterion.

Same fixed Map2 input, 40 s, 15 spatial controls (order 5), 7 temporal controls (order 4), only P0.x/P0.y/d0 fixed. The 20-agent cases use the first 20 agents of the 100-agent fixtures. Mixed-speed and approximately 1 m/s temporal initializations are both tested. Stored geometric targets are preserved.

Ordinary joint PolySolve Newton/Pardiso, maximum 4000 iterations. No trust-region continuation, direction QP, block optimization, warm start from optimized controls, or tolerance change was used.

All cases use the SAME 1601 time-range nodes for barrier, validation and maxstep. Speed uses 65 time nodes, wall uses 65 spatial nodes. Collision, when enabled, uses 1601 common time nodes, minimum center distance 0.6 m and activation gap 0.25 m. Attraction is disabled throughout. Collision energy and CCD are both skipped when its weight is zero.

Weights: squared length 1, geometric target 100, speed 1, combined time-range barrier 1, backward soft penalty 1000, wall 1, collision 0 or 1. Initial 20-agent collision energies are 0.114677255 (mixed) and 0.046612766 (walking), so the collision cases exercise an active penalty.

| Agents | Mutual collision | Initialization | Solve seconds | Newton steps | Final gradient L2 | Relative gradient | Stopping criterion |
|---:|---|---|---:|---:|---:|---:|---|
| 100 | Off | mixed | 822.958 | 608 | 1.90654e-05 | 1.34202e-11 | relative_gradient_tolerance |
| 100 | Off | walking | 804.113 | 506 | 2.66865e-07 | 2.70065e-10 | gradient_tolerance |
| 20 | Off | mixed | 81.927 | 243 | 1.13424e-06 | 4.18442e-11 | relative_gradient_tolerance |
| 20 | Off | walking | 36.889 | 112 | 7.87961e-07 | 2.2108e-07 | gradient_tolerance |
| 20 | On | mixed | 266.100 | 534 | 2.63302e-06 | 9.71369e-11 | relative_gradient_tolerance |
| 20 | On | walking | 192.289 | 318 | 9.45369e-07 | 9.62612e-08 | gradient_tolerance |

Runs overlapped with other experiments; each process had OMP/MKL/OpenBLAS limits of 1 thread. Times include the solve and exclude figure/animation rendering. They are not isolated performance benchmarks.

These results establish convergence for the six recorded cases, not every initialization. The separate 100-agent runs WITH mutual collision are not included in this completed comparison.

## Plots and 40-second animations

- 100 agents, collision off, mixed: [report](n100_pair0_mixed/REPORT.md), [paths](n100_pair0_mixed/plots/paths_100.png), [GIF](n100_pair0_mixed/animations/motion_100.gif), [MP4](n100_pair0_mixed/animations/motion_100.mp4).
- 100 agents, collision off, walking: [report](n100_pair0_walking/REPORT.md), [paths](n100_pair0_walking/plots/paths_100.png), [GIF](n100_pair0_walking/animations/motion_100.gif), [MP4](n100_pair0_walking/animations/motion_100.mp4).
- 20 agents, collision off, mixed: [report](n20_pair0_mixed/REPORT.md), [paths](n20_pair0_mixed/plots/paths_20.png), [GIF](n20_pair0_mixed/animations/motion_20.gif), [MP4](n20_pair0_mixed/animations/motion_20.mp4).
- 20 agents, collision off, walking: [report](n20_pair0_walking/REPORT.md), [paths](n20_pair0_walking/plots/paths_20.png), [GIF](n20_pair0_walking/animations/motion_20.gif), [MP4](n20_pair0_walking/animations/motion_20.mp4).
- 20 agents, collision on, mixed: [report](n20_pair1_mixed/REPORT.md), [paths](n20_pair1_mixed/plots/paths_20.png), [GIF](n20_pair1_mixed/animations/motion_20.gif), [MP4](n20_pair1_mixed/animations/motion_20.mp4).
- 20 agents, collision on, walking: [report](n20_pair1_walking/REPORT.md), [paths](n20_pair1_walking/plots/paths_20.png), [GIF](n20_pair1_walking/animations/motion_20.gif), [MP4](n20_pair1_walking/animations/motion_20.mp4).

[Settings, inputs and reproduction command](manifest.json) · [Machine-readable summary](summary.json).
Per-case initialization.npz preserves exact input controls and targets. Detailed run outputs and animations remain local.
