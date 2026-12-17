# Independent group windows: 7 and 15 temporal controls

Physical duration: 40 s. Each JSON group specifies zero-based agent indices and its own time window. Group selection uses nearby initial motion; memberships and windows remain fixed. Each 15-control initial time spline is the knot-refined version of the corresponding 7-control spline.

Execution order: all 7-control cases finish first, then all 15-control cases. The three sizes use different retained walking fixtures. Each case is a full coupled solve; cases run concurrently with one compute thread each.

Weights: squared length 1, geometry target 100, speed 1, each time barrier 1, reverse 1000, wall 1, mutual collision 1. Attraction follows the existing collision baseline → 0.0001 → 0.001 → 0.01 staged procedure. Every stage keeps the original input/targets and the original gradient reference. An unconverged stage stops that case; later stages are not claimed as tested.

The 20-agent collision baseline uses polysolve; other solves use trust-region with the agent-block metric, as in the retained comparison. Absolute free-gradient tolerance 1e-6, relative tolerance 1e-10; 4000 trial/iteration budget per stage. Pair/range sampling: 1601 times. Individual attraction windows use spacing <=0.025 s; their times also enter the shared range-energy/check/CCD grid. Wall/speed settings are unchanged.

| Agents | Group JSON | Initial group proximity |
|---|---|---|
| 20 | [Groups](inputs/n20/groups.json) | [Audit](inputs/n20/groups.audit.json) |
| 50 | [Groups](inputs/n50/groups.json) | [Audit](inputs/n50/groups.audit.json) |
| 100 | [Groups](inputs/n100/groups.json) | [Audit](inputs/n100/groups.audit.json) |

| Time controls | Agents | Pipeline status | Recorded solve seconds | Accepted steps | Last gradient | Output |
|---:|---:|---|---:|---:|---:|---|
| 7 | 20 | converged | 180.232 | 405 | 8.642e-07 | [Report](nd7_n20_walking/REPORT.md), [MP4](nd7_n20_walking/animations/motion_20.mp4), [Paths](nd7_n20_walking/plots/paths_20.png) |
| 7 | 50 | converged | 816.508 | 1134 | 2.044e-07 | [Report](nd7_n50_walking/REPORT.md), [MP4](nd7_n50_walking/animations/motion_50.mp4), [Paths](nd7_n50_walking/plots/paths_50.png) |
| 7 | 100 | incomplete | 4394.576 | 3906 | 1.275e+02 | [Report](nd7_n100_walking/REPORT.md), [MP4](nd7_n100_walking/animations/motion_100.mp4), [Paths](nd7_n100_walking/plots/paths_100.png) |
| 15 | 20 | converged | 365.168 | 850 | 4.526e-07 | [Report](nd15_n20_walking/REPORT.md), [MP4](nd15_n20_walking/animations/motion_20.mp4), [Paths](nd15_n20_walking/plots/paths_20.png) |
| 15 | 50 | converged | 858.194 | 1088 | 8.998e-07 | [Report](nd15_n50_walking/REPORT.md), [MP4](nd15_n50_walking/animations/motion_50.mp4), [Paths](nd15_n50_walking/plots/paths_50.png) |
| 15 | 100 | converged | 3502.390 | 2443 | 3.969e-07 | [Report](nd15_n100_walking/REPORT.md), [MP4](nd15_n100_walking/animations/motion_100.mp4), [Paths](nd15_n100_walking/plots/paths_100.png) |

Recorded solve time sums all finished stages, including unsuccessful terminal stages. While running, the current stage time is available in its log. Rendering and offline audits are excluded.

Completed runs use `plots/`, `animations/`, `checks/`, `history/`, and `logs/`. Intermediate stages are retained with prefixes in the final case directory.
