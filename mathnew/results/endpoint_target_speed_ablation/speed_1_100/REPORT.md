# Joint Newton: 100 agents

53.750 seconds; 538 iterations; status: `relative_gradient_tolerance`; termination: `relative_gradient_tolerance`.

Final free-gradient L2 norm: 0.000328434441. Absolute convergence requires <= 1e-6. Other stop criteria retain their names.

Wall energy and wall CCD enabled: False. Time feasibility uses cubic extrema and time maxstep; time energy uses 65 sampled barriers. Weights [squared length, target, speed, both time barriers] = [1.0, 10.0, 1.0, 1.0]. Zero-weight terms are skipped by the joint C++ evaluator. Only spatial P0 and temporal d0 are fixed; d_last is free. Target initialization mode: endpoint; targets stay fixed during the solve. Solver settings and all accepted iterates are saved in results.json. Timing includes the joint solve only.

Initialization wall legality uses 65 spatial samples per agent; it is not a whole-curve certificate. No agent-agent collision term is included.

![Initialization](plots/initialization.png)

![Initial and final paths](plots/paths_100.png)

## Saved visualization

![Initial speed profiles](plots/initial_speeds.png)

![Physical-time animation](animations/motion_100.gif)

[MP4 animation](animations/motion_100.mp4). Dashed gray lines show full spatial curves; blue lines show motion during the time horizon. Red dots exceed the speed limit. Wall geometry is displayed for context; wall energy was disabled.
