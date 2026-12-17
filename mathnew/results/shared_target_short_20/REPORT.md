# Short approaches to one shared target: 20 agents

Same map, same targets, same objective/weights and solver as shared_target_map_20. Only agents 5, 6, 15, 16, 19 receive shorter initial spatial curves (2.1–3.8 m), and their temporal controls are refitted to an approximate 1 m/s walk followed by rest. This rest profile is initialization only, not a new optimization constraint. Other 15 agents are unchanged. Physical duration remains 40 s; 15 time controls.

Converged: 218 accepted steps, 69.509 s, absolute gradient norm 8.3961e-7. Minimum simultaneous pair distance at the 1601 optimization nodes: 0.690707 m (threshold 0.6 m).

At 10 s the five shared-target agents have speeds below 0.018 m/s. At 30 s all five speeds are below 5e-6 m/s. Final target distances are 0.238–1.869 m. Travel over the last 5 s is 5.02e-6–1.05e-5 m per agent.

[Focused animation of the five agents](animations/shared_target_focus.mp4) · [All 20 agents](animations/motion_20.mp4) · [Paths and speeds](plots/shared_target_motion.png)

# Joint Newton (trust-region): 20 agents

Physical duration: 40 seconds; normalized time is t/t1.

69.509 seconds; 218 iterations; status: `converged`; termination: `converged`.

Iteration unit: accepted joint step; total trust-region proposals: 312.

Final free-gradient L2 norm: 8.39610015e-07. Absolute convergence requires <= 1e-6. Other stop criteria retain their names.

Warm-start source: None; checkpoint source: None. Original fixture and targets are preserved; plots compare the original fixture with the final state. Recorded accepted iterates cover this solve segment only.

Conditional block prepass: None. The reported final convergence test uses the full free gradient.

Wall energy and wall CCD enabled: True. Time feasibility checks and maxstep enabled: True. Range barrier and maxstep use the same 1601 fixed time nodes, including endpoints and enabled pair/speed nodes. No between-node time extrema are enforced by the optimizer. Weights [squared length, target, speed, both time barriers] = [1.0, 100.0, 1.0, 1.0]. Backward-progress soft weight = 1000; exact span-wise integral, no backward CCD. Zero-weight terms are skipped by the joint C++ evaluator. Only spatial P0 and temporal d0 are fixed; d_last is free. Target initialization mode: fixture; targets stay fixed during the solve. Solver settings and iteration diagnostics are saved in results.json. Timing includes the joint solve only.

Initialization wall legality uses 65 spatial samples per agent; it is not a whole-curve certificate. Inter-agent collision weight: 1; same-time samples: 1601; minimum center distance: 0.6 m. Pair feasibility and CCD run only when this weight is positive. Pair CCD is continuous along the control update at those time nodes; physical motion between time nodes is not certified.

Attraction weight: 0; fixed groups: []. Attraction uses its stored time window and adds no CCD constraint.

![Initialization](plots/initialization.png)

![Speed profiles](plots/initial_speeds.png)

![Initial and final paths](plots/paths_20.png)

![Physical-time animation](animations/motion_20.gif)

[MP4](animations/motion_20.mp4)

## Shared geometry target

Agents [5, 6, 15, 16, 19]; target [2.75, 18.25].

Minimum pair distance at the 1601 collision nodes: 0.690707487 m (threshold 0.6 m).

| Agent | Final target distance (m) | Final speed (m/s) | Maximum speed in last 5 s (m/s) | Travel in last 5 s (m) |
|---:|---:|---:|---:|---:|
| 5 | 1.8689 | 0.000000 | 0.000001 | 0.000005 |
| 6 | 0.2380 | 0.000001 | 0.000002 | 0.000007 |
| 15 | 1.4434 | 0.000002 | 0.000004 | 0.000010 |
| 16 | 0.6125 | 0.000001 | 0.000004 | 0.000009 |
| 19 | 1.0853 | 0.000000 | 0.000001 | 0.000005 |

[Shared-target agents: cropped animation](animations/shared_target_focus.mp4)
