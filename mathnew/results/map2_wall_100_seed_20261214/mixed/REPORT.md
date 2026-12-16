# Joint Newton: 100 agents

Physical duration: 40 seconds; normalized time is t/t1.

1292.037 seconds; 654 iterations; status: `relative_gradient_tolerance`; termination: `relative_gradient_tolerance`.

Final free-gradient L2 norm: 8.82274939e-06. Absolute convergence requires <= 1e-6. Other stop criteria retain their names.

Wall energy and wall CCD enabled: True. Time feasibility checks and maxstep enabled: True. When enabled, time feasibility uses cubic extrema; the time barrier uses a continuous integral, with 65 initial seeds, extrema/gap-based refinement and shared Gauss 8/16 quadrature for derivatives. Weights [squared length, target, speed, both time barriers] = [1.0, 100.0, 1.0, 1.0]. Backward-progress soft weight = 1000; exact span-wise integral, no backward CCD. Zero-weight terms are skipped by the joint C++ evaluator. Only spatial P0 and temporal d0 are fixed; d_last is free. Target initialization mode: endpoint; targets stay fixed during the solve. Solver settings and iteration diagnostics are saved in results.json. Timing includes the joint solve only.

Initialization wall legality uses 65 spatial samples per agent; it is not a whole-curve certificate. No agent-agent collision term is included.

![Initialization](plots/initialization.png)

![Speed profiles](plots/initial_speeds.png)

![Initial and final paths](plots/paths_100.png)

![Physical-time animation](animations/motion_100.gif)

[MP4](animations/motion_100.mp4)
