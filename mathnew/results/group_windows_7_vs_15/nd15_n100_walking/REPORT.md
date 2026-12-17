# Temporal controls: 15

Agents: 100; original walking geometry and targets preserved.

Complete requested pipeline: **True**.

| Stage | Attraction weight | Seconds | Accepted steps | Status | Record |
|---|---:|---:|---:|---|---|
| collision | 0 | 3112.044 | 2238 | converged | [Data](history/collision_results.json) |
| attraction_0001 | 0.0001 | 119.388 | 62 | converged | [Data](history/attraction_0001_results.json) |
| attraction_001 | 0.001 | 92.236 | 48 | converged | [Data](history/attraction_001_results.json) |
| attraction_01 | 0.01 | 178.721 | 95 | converged | [Data](results.json) |

Total recorded solve time: **3502.390 seconds**. Rendering and audits excluded.

[Study and original 7-control comparisons](../REPORT.md)

# Joint Newton (trust-region): 100 agents

Physical duration: 40 seconds; normalized time is t/t1.

178.721 seconds; 95 iterations; status: `converged`; termination: `converged`.

Iteration unit: accepted joint step; total trust-region proposals: 135.

Final free-gradient L2 norm: 3.96931436e-07. Absolute convergence requires <= 1e-6. Other stop criteria retain their names.

Warm-start source: /home/liuyibo/myrepo/crowds-llm/crowds-SA/mathnew/results/group_windows_7_vs_15/nd15_n100_walking/history/attraction_001_curves.npz; checkpoint source: None. Original fixture and targets are preserved; plots compare the original fixture with the final state. Recorded accepted iterates cover this solve segment only.

Conditional block prepass: None. The reported final convergence test uses the full free gradient.

Wall energy and wall CCD enabled: True. Time feasibility checks and maxstep enabled: True. Range barrier and maxstep use the same 2039 fixed time nodes, including endpoints and enabled pair/speed nodes. No between-node time extrema are enforced by the optimizer. Weights [squared length, target, speed, both time barriers] = [1.0, 100.0, 1.0, 1.0]. Backward-progress soft weight = 1000; exact span-wise integral, no backward CCD. Zero-weight terms are skipped by the joint C++ evaluator. Only spatial P0 and temporal d0 are fixed; d_last is free. Target initialization mode: fixture; targets stay fixed during the solve. Solver settings and iteration diagnostics are saved in results.json. Timing includes the joint solve only.

Initialization wall legality uses 65 spatial samples per agent; it is not a whole-curve certificate. Inter-agent collision weight: 1; same-time samples: 1601; minimum center distance: 0.6 m. Pair feasibility and CCD run only when this weight is positive. Pair CCD is continuous along the control update at those time nodes; physical motion between time nodes is not certified.

Attraction weight: 0.01; fixed groups: [{'agents': [58, 77], 'time_window': [16.8, 20.8]}, {'agents': [7, 36], 'time_window': [16.2, 20.2]}, {'agents': [14, 61], 'time_window': [1.6, 5.6]}, {'agents': [13, 42], 'time_window': [11.1, 15.1]}, {'agents': [3, 92], 'time_window': [20.0, 24.0]}, {'agents': [21, 40, 86], 'time_window': [19.8, 23.8]}, {'agents': [54, 85, 88], 'time_window': [14.7, 18.7]}, {'agents': [5, 24, 89], 'time_window': [12.6, 16.6]}, {'agents': [2, 12, 56, 95], 'time_window': [17.1, 21.1]}, {'agents': [15, 31, 34, 57], 'time_window': [12.3, 16.3]}]. Attraction uses its stored time window and adds no CCD constraint.

![Initialization](plots/initialization.png)

![Speed profiles](plots/initial_speeds.png)

![Initial and final paths](plots/paths_100.png)

![Physical-time animation](animations/motion_100.gif)

[MP4](animations/motion_100.mp4)
