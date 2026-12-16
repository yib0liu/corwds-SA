# Target weight and walking initialization: 100 agents

2026-12-14. Increasing the geometry-target weight alone did not remove waiting.
With weight 100 and a new temporal initialization, all 100 agents kept moving
while away from the target under the diagnostic below. This is one matched
100-agent fixture, not a guarantee for other initializations.

## Matched setup

The same 100 spatial curves, targets, 40 s physical horizon, six energy formulas,
quadrature settings, free variables and Newton settings are used throughout.
Target remains `0.5 * ||P_last - target||^2`. Only P0 and d0 are fixed;
the final time control remains free. No wall or agent-agent collision term is
enabled. The gray map in the plots is background; final paths can cross it.

Spatial controls: 15, order 5. Temporal controls: 7, order 4.
Weights: `[1, target_weight, 1, 1]`, reverse weight 1000, speed limit 2 m/s.
Absolute-gradient tolerance: 1e-6; relative-gradient tolerance: 1e-10;
Newton regularization minimum: 0.01. All solver parameters are in each result.

Weight 10 reuses the existing [six-energy baseline](../reverse_soft_100/REPORT.md).
Weights 30 and 100 use exactly the same initial controls. The last run changes
only the initial temporal controls relative to the weight-100 run.
Input equality and fixed-control checks are recorded in [comparison.json](comparison.json).

## Results

| Target weight | Temporal initialization | Solve seconds | Newton steps | Final gradient L2 | Termination |
|---:|---|---:|---:|---:|---|
| 10 | Original mixed speeds | 146.932 | 456 | 4.32392e-6 | Relative gradient |
| 30 | Same original controls | 171.985 | 524 | 4.90176e-6 | Relative gradient |
| 100 | Same original controls | 148.409 | 457 | 5.63959e-6 | Relative gradient |
| 100 | Walking initialization, starting at 1 m/s | 71.370 | 114 | 4.72704e-7 | Absolute gradient |

Single-thread, single-run solve timings exclude initialization, plotting and auditing.
The weight-10 timing is the previously recorded run.

Near-stationary time means speed below 0.01 m/s while more than 0.5 m from the
target, measured at 2001 equally spaced physical times with trapezoidal weights.
This is a diagnostic of waiting away from the target, not an energy or constraint.

| Target weight / initialization | Mean near-stationary time per agent | Agents with >1 s near-stationary time | Median geometry endpoint error | Median actual distance to target at 40 s | Agents >1 m from target at 40 s |
|---|---:|---:|---:|---:|---:|
| 10 / original | 12.517 s | 92 | 0.033862 m | 0.196443 m | 43 |
| 30 / original | 10.139 s | 85 | 0.011311 m | 0.144050 m | 29 |
| 100 / original | 13.196 s | 92 | 0.003396 m | 0.155797 m | 45 |
| 100 / walking | 0.000 s | 0 | 0.003396 m | 0.112032 m | 0 |

In the walking-initialized result, every agent ends within 0.166 m of its target.
The result improves continued motion, but does not establish exact arrival or
constant 1 m/s motion. Its initial optimized speeds are approximately 2 m/s;
the energy does not preserve the 1 m/s initialization.

## Walking initialization

`--initial-walking-speed 1` fits the seven temporal controls to a reference that
advances at 1 m/s and rests near the spatial endpoint. Spatial controls and targets
are unchanged. A 4097-point chord-length table is used only to construct this
initial reference; trajectory evaluation still uses `p(t) = gamma(g(t))`.

The first temporal-control increment gives exactly 1 m/s at t=0. The remaining
increments are fitted to the reference with nonnegative increments, d0=0.005
and an initial final control of 0.995. These conditions apply to initialization;
the main trajectory optimization still fixes only P0 and d0.

Seven temporal controls approximate the reference: all initial speeds are
1 m/s to roundoff, while later speeds vary. The initial dense-sampled peak is
2.365388 m/s; two agents activate the existing overspeed penalty. This fit is
not an exact constant-speed reparameterization. The saved speed figure shows
the full profiles.

Initial full-time range: `[0.005, 0.995]`. Minimum initial wall clearance after
agent radius: 0.010047 m on the 65 spatial samples used by this fixture.

## Validation

- Four initialization tests pass, including geometry preservation, physical
  time scaling, exact starting speed, legal time range and stopping behavior.
- All three new runs pass independent term-value/gradient audits. Each of the
  six terms is active in at least one initial or final state.
- All final time maps pass the whole-interval strict range check. For the
  walking run, the range is `[0.005, 0.9900436968]`; 49 illegal time-domain
  trial evaluations were rejected during optimization.
- The walking run's sampled speed peak is 2.0000635 m/s. Its maximum backward
  distance per agent is 1.1642 mm from independent integration. Both penalties
  remain soft.
- All runs preserve P0/d0 exactly and leave d_last free. Every d_last changed
  in the walking run.
- Each new run saves initial/final paths and a 40 s, 400-frame GIF and MP4
  through the existing visualization workflow.

## Plots and animations

Inputs, optimized controls, reports and static plots are versioned. GIF/MP4 files
are generated local outputs, excluded by the repository's existing ignore rules;
the visualization command below regenerates them from the saved data.

| Run | Paths | Animation |
|---|---|---|
| Weight 10, original | [PNG](../reverse_soft_100/plots/paths_100.png) | [GIF](../reverse_soft_100/animations/motion_100.gif) |
| Weight 30, original | [PNG](weight_30/plots/paths_100.png) | [GIF](weight_30/animations/motion_100.gif) |
| Weight 100, original | [PNG](weight_100/plots/paths_100.png) | [GIF](weight_100/animations/motion_100.gif) |
| Weight 100, walking | [PNG](weight_100_walking_1/plots/paths_100.png) | [GIF](weight_100_walking_1/animations/motion_100.gif) · [MP4](weight_100_walking_1/animations/motion_100.mp4) |

![Walking initialization speeds](weight_100_walking_1/plots/initial_speeds.png)

![Walking initialization and optimized paths](weight_100_walking_1/plots/paths_100.png)

## Reproduction

From `crowds-SA`, with the project Python environment and C++ extension available:

```bash
python -m mathnew.tests.bench_wall_newton --t1 40 --agents 100 --without-wall \
  --fixture mathnew/results/reverse_soft_100/initialization.npz \
  --target-mode endpoint --target-weight 100 --speed-weight 1 --reverse-weight 1000 \
  --initial-walking-speed 1 --max-iterations 4000 --output /tmp/target_walking_recheck
```

Omit `--initial-walking-speed 1` for the original initialization, and set
`--target-weight 30` or `100` for the weight-only runs. Environment for recorded
runs: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`, Python
`/home/liuyibo/anaconda3/envs/py39/bin/python`, and
`LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6`.

```bash
python -m unittest mathnew.tests.test_initialization -v
python -m mathnew.tests.audit_energy_activation mathnew/results/target_weight_comparison_100/weight_100_walking_1
python -m mathnew.tests.visualize_curves mathnew/results/target_weight_comparison_100
```
