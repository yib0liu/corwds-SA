# Shared target: previous map, 20 agents

Agents 5, 6, 15, 16, 19 share target (2.75, 18.25) m. Original map, all initial spatial controls, and all initial temporal controls are unchanged. Only the five target entries are assigned the shared position. 15 temporal controls; physical duration 40 s.

Existing length, geometric target, speed, lower/upper time barriers, reverse, wall and mutual collision terms are enabled. No attraction or new stopping term is added. Target weight 100, reverse 1000, other weights 1. Pair threshold 0.6 m; 1601 simultaneous time samples. Trust-region, agent-block metric.

Outcome: the optimizer converged, and all evaluated pair distances exceed 0.6 m, but the five agents have not all stopped at the end of the horizon. Final speeds range from 0.077 to 0.268 m/s; final target distances range from 0.160 to 2.246 m.

[Animation](animations/motion_20.mp4) · [Shared-agent motion and speeds](plots/shared_target_motion.png)

# Joint Newton (trust-region): 20 agents

Physical duration: 40 seconds; normalized time is t/t1.

96.401 seconds; 334 iterations; status: `converged`; termination: `converged`.

Iteration unit: accepted joint step; total trust-region proposals: 440.

Final free-gradient L2 norm: 9.86068924e-07. Absolute convergence requires <= 1e-6. Other stop criteria retain their names.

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

Minimum pair distance at the 1601 collision nodes: 0.644915254 m (threshold 0.6 m).

| Agent | Final target distance (m) | Final speed (m/s) | Maximum speed in last 5 s (m/s) | Travel in last 5 s (m) |
|---:|---:|---:|---:|---:|
| 5 | 1.8033 | 0.268070 | 0.268070 | 0.611368 |
| 6 | 0.1601 | 0.170759 | 0.236272 | 0.626983 |
| 15 | 2.2457 | 0.077504 | 0.077504 | 0.103592 |
| 16 | 1.3962 | 0.077033 | 0.077033 | 0.103439 |
| 19 | 0.9597 | 0.085673 | 0.240121 | 0.657503 |
