# Temporal controls: 7

Agents: 100; original walking geometry and targets preserved.

Complete requested pipeline: **False**.

| Stage | Attraction weight | Seconds | Accepted steps | Status | Record |
|---|---:|---:|---:|---|---|
| collision | 0 | 4394.576 | 3906 | max_iterations | [Data](results.json) |

Total recorded solve time: **4394.576 seconds**. Rendering and audits excluded.

[Study and original 7-control comparisons](../REPORT.md)

# Joint Newton (trust-region): 100 agents

Physical duration: 40 seconds; normalized time is t/t1.

4394.576 seconds; 3906 iterations; status: `max_iterations`; termination: `max_iterations`.

Iteration unit: accepted joint step; total trust-region proposals: 4000.

Final free-gradient L2 norm: 127.469347. Absolute convergence requires <= 1e-6. Other stop criteria retain their names.

Warm-start source: None; checkpoint source: None. Original fixture and targets are preserved; plots compare the original fixture with the final state. Recorded accepted iterates cover this solve segment only.

Conditional block prepass: None. The reported final convergence test uses the full free gradient.

Wall energy and wall CCD enabled: True. Time feasibility checks and maxstep enabled: True. Range barrier and maxstep use the same 1601 fixed time nodes, including endpoints and enabled pair/speed nodes. No between-node time extrema are enforced by the optimizer. Weights [squared length, target, speed, both time barriers] = [1.0, 100.0, 1.0, 1.0]. Backward-progress soft weight = 1000; exact span-wise integral, no backward CCD. Zero-weight terms are skipped by the joint C++ evaluator. Only spatial P0 and temporal d0 are fixed; d_last is free. Target initialization mode: fixture; targets stay fixed during the solve. Solver settings and iteration diagnostics are saved in results.json. Timing includes the joint solve only.

Initialization wall legality uses 65 spatial samples per agent; it is not a whole-curve certificate. Inter-agent collision weight: 1; same-time samples: 1601; minimum center distance: 0.6 m. Pair feasibility and CCD run only when this weight is positive. Pair CCD is continuous along the control update at those time nodes; physical motion between time nodes is not certified.

Attraction weight: 0; fixed groups: []. Attraction uses its stored time window and adds no CCD constraint.

![Initialization](plots/initialization.png)

![Speed profiles](plots/initial_speeds.png)

![Initial and final paths](plots/paths_100.png)

![Physical-time animation](animations/motion_100.gif)

[MP4](animations/motion_100.mp4)
