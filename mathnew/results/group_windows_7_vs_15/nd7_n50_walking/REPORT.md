# Temporal controls: 7

Agents: 50; original walking geometry and targets preserved.

Complete requested pipeline: **True**.

| Stage | Attraction weight | Seconds | Accepted steps | Status | Record |
|---|---:|---:|---:|---|---|
| collision | 0 | 478.956 | 683 | converged | [Data](history/collision_results.json) |
| attraction_0001 | 0.0001 | 143.149 | 184 | converged | [Data](history/attraction_0001_results.json) |
| attraction_001 | 0.001 | 138.597 | 199 | converged | [Data](history/attraction_001_results.json) |
| attraction_01 | 0.01 | 55.806 | 68 | converged | [Data](results.json) |

Total recorded solve time: **816.508 seconds**. Rendering and audits excluded.

[Study and original 7-control comparisons](../REPORT.md)

# Joint Newton (trust-region): 50 agents

Physical duration: 40 seconds; normalized time is t/t1.

55.806 seconds; 68 iterations; status: `converged`; termination: `converged`.

Iteration unit: accepted joint step; total trust-region proposals: 102.

Final free-gradient L2 norm: 2.04354345e-07. Absolute convergence requires <= 1e-6. Other stop criteria retain their names.

Warm-start source: /home/liuyibo/myrepo/crowds-llm/crowds-SA/mathnew/results/group_windows_7_vs_15/nd7_n50_walking/history/attraction_001_curves.npz; checkpoint source: None. Original fixture and targets are preserved; plots compare the original fixture with the final state. Recorded accepted iterates cover this solve segment only.

Conditional block prepass: None. The reported final convergence test uses the full free gradient.

Wall energy and wall CCD enabled: True. Time feasibility checks and maxstep enabled: True. Range barrier and maxstep use the same 1768 fixed time nodes, including endpoints and enabled pair/speed nodes. No between-node time extrema are enforced by the optimizer. Weights [squared length, target, speed, both time barriers] = [1.0, 100.0, 1.0, 1.0]. Backward-progress soft weight = 1000; exact span-wise integral, no backward CCD. Zero-weight terms are skipped by the joint C++ evaluator. Only spatial P0 and temporal d0 are fixed; d_last is free. Target initialization mode: fixture; targets stay fixed during the solve. Solver settings and iteration diagnostics are saved in results.json. Timing includes the joint solve only.

Initialization wall legality uses 65 spatial samples per agent; it is not a whole-curve certificate. Inter-agent collision weight: 1; same-time samples: 1601; minimum center distance: 0.6 m. Pair feasibility and CCD run only when this weight is positive. Pair CCD is continuous along the control update at those time nodes; physical motion between time nodes is not certified.

Attraction weight: 0.01; fixed groups: [{'agents': [20, 28], 'time_window': [17.7, 21.7]}, {'agents': [6, 17], 'time_window': [1.3, 5.3]}, {'agents': [13, 29, 31], 'time_window': [20.7, 24.7]}, {'agents': [12, 21, 23, 39], 'time_window': [13.7, 17.7]}]. Attraction uses its stored time window and adds no CCD constraint.

![Initialization](plots/initialization.png)

![Speed profiles](plots/initial_speeds.png)

![Initial and final paths](plots/paths_50.png)

![Physical-time animation](animations/motion_50.gif)

[MP4](animations/motion_50.mp4)
