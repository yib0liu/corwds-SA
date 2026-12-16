# Map2: paired 100-agent wall experiments

One seed, 20261214; two initial temporal profiles on identical spatial curves and targets.
Both initializations converge. Wall acceptance follows the user's specified scope: the same 65 spatial sample points used by optimization, checked throughout recorded accepted states.

## Initialization and settings

The previous `math/maps/map2.txt` layout is restored: 30 × 30 m, seven interior obstacle components and the outer boundary. The 158 occupied grid cells are covered by 632 overlapping diameter-1 m circles, with softmin beta 30. Initialization uses A* followed by spline fitting; planning clearance is only an initialization parameter. No route constraint is added to optimization.

All 100 direct start-to-target segments intersect an obstacle; every initialized spatial curve detours legally. The independent 4097-point diagnostic minimum initial radius-adjusted gap is 0.1275956 m. The initial time maps stay in [0.005, 0.995]. Wall energy is initially active for 34 agents. Spatial lengths range from 12.386 to 31.710 m.

Mixed initialization includes stationary, slow, stop-go, near-limit, early/late overspeed and backward profiles; 30 agents initially activate the speed penalty, with a peak of 6.228 m/s. Walking initialization changes only c_d: all agents start at 1 m/s and the dense initial peak is 1.296 m/s. Twenty profiles were already identical; 80 change. [Input equality checks](pair_audit.json).

Both runs use 40 physical seconds, 15 spatial controls with order 5, seven temporal controls with order 4, and 3400 free variables. Only P0 and d0 are fixed; d_last is free. Targets remain the initial spatial endpoints. Energy weights are length 1, target 100, speed 1, time range 1, reverse 1000, wall 1. Agent radius is 0.12 m; speed limit is 2 m/s. Wall energy and CCD use 65 fixed spatial samples. Time-range barriers use adaptive continuous-time integration and whole-interval feasibility checks. No agent-agent collision term is enabled.

Newton/Pardiso settings are unchanged: absolute gradient tolerance 1e-6, relative gradient tolerance 1e-10, maximum 4000 iterations. Each process retains OMP/MKL/OpenBLAS thread limits of 1. The two runs overlapped at the user's request, so elapsed times are not a controlled performance comparison.

![Initial geometry](input/initialization.png)

## Solver outcome

| Initialization | Solve seconds | Newton steps | Final gradient L2 | Relative gradient | Termination |
|---|---:|---:|---:|---:|---|
| mixed | 1292.037 | 654 | 8.82275e-06 | 8.6165e-11 | `relative_gradient_tolerance` |
| walking | 1606.375 | 1453 | 5.28194e-07 | 7.00353e-08 | `gradient_tolerance` |

See each run's `results.json` for unchanged solver settings, history, termination diagnostics and rejection counts. Relative-gradient convergence and absolute-gradient convergence are distinct criteria.

## Wall feasibility at the optimization samples

| Initialization | Final minimum gap at the 65 wall samples (m) | Recorded accepted states covered | Distinct states evaluated | Result |
|---|---:|---:|---:|---|
| mixed | 0.002875388 | 656 | 655 | passed |
| walking | 0.002875388 | 1455 | 1454 | passed |

Gaps subtract the 0.12 m agent radius. The wall evaluator visits every q/(65-1) spatial sample and rejects any nonfinite or nonpositive gap before evaluating the barrier. Successful replay therefore checks these same sample points in every distinct recorded accepted state; identical duplicate states reuse the same evaluation. No additional wall sample locations are used for acceptance.

Whole-time g range checks also pass. Rejected trial steps and CCD paths are recorded by the original solver; the offline audit does not independently replay those paths. Previously completed off-grid diagnostics remain available in the per-run `between_sample_wall_diagnostic.json` files as supplementary observations, excluded from this user-selected acceptance criterion. No further dense checks were run after that scope clarification.

## Energy activation throughout optimization

Accepted parameter states are saved during the solve and replayed offline. Trial points rejected by line search are excluded. The audit records per-agent values and free gradients for every term, with magnitude bins to distinguish negligible residues from substantial activation.

| Weighted term | Mixed peak value | Walking peak value | Mixed agents with peak E > 1e-6 | Walking agents with peak E > 1e-6 |
|---|---:|---:|---:|---:|
| squared_length | 658.117 | 658.117 | 100 | 100 |
| target | 3.21115 | 0.193043 | 100 | 100 |
| speed | 21515.7 | 0.574279 | 74 | 94 |
| lower | 0.018947 | 0.00164031 | 58 | 13 |
| upper | 0.003785 | 0.018947 | 24 | 100 |
| reverse | 4.16814 | 0.0233714 | 76 | 28 |
| wall | 1.08714 | 1.0923 | 100 | 100 |

The table's 1e-6 is a reporting cutoff for per-agent energy magnitude, not an energy definition or optimizer tolerance. Signed raw values and E>0 counts are retained in the audit files, including floating-point residues.

Positive activation alone does not establish derivative correctness. The audit also checks the component sum and gradients against the joint evaluator at the initial/final states and term peaks; independent SciPy/NumPy checks cover time barriers and wall values/gradients. Recorder-on/off tests verify unchanged numerical results and evaluation sequences.

## Artifacts

The repository includes the scene, fixture, initial/final controls, reports and plots. Animations and the larger accepted-iterate/audit arrays remain local. Saved controls can regenerate the animations; rerunning with `--record-iterates` regenerates the full trace for offline auditing.

| Run | Detailed report | Paths | Physical-time animation | Iteration audit |
|---|---|---|---|---|
| Mixed | [Report](mixed/REPORT.md) | [PNG](mixed/plots/paths_100.png) | [MP4](mixed/animations/motion_100.mp4) · [GIF](mixed/animations/motion_100.gif) | [JSON](mixed/checks/iteration_energy_audit.json) · [Plot](mixed/plots/iteration_energy_history.png) |
| Walking | [Report](walking/REPORT.md) | [PNG](walking/plots/paths_100.png) | [MP4](walking/animations/motion_100.mp4) · [GIF](walking/animations/motion_100.gif) | [JSON](walking/checks/iteration_energy_audit.json) · [Plot](walking/plots/iteration_energy_history.png) |

[Machine-readable summary](summary.json) · [Configuration and source hashes](experiment.json) · [Independent initialization audit](input/independent_audit.json).

## Reproduction

Run from `crowds-SA` with the same Python/C++ environment. Build the fixture with `python -m mathnew.tests.build_map2_circle_scene` and `python -m mathnew.tests.build_map2_fixture`; their `--help` lists paths. The saved scene and fixture can also be reused directly.

```bash
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m mathnew.tests.bench_wall_newton \
  --scene mathnew/results/map2_wall_100_seed_20261214/input/scene.npz \
  --fixture mathnew/results/map2_wall_100_seed_20261214/input/fixture.npz \
  --output /tmp/map2_mixed --agents 100 --seed 20261214 --t1 40 \
  --target-weight 100 --speed-weight 1 --reverse-weight 1000 \
  --max-iterations 4000 --record-iterates
```

For the paired walking run, use a different output directory and add `--initial-walking-speed 1`. Render saved data with `python -m mathnew.tests.visualize_curves RESULT_DIRECTORY`; replay activation and feasibility at the optimization wall samples with `python -m mathnew.tests.audit_iteration_energy RESULT_DIRECTORY`.
