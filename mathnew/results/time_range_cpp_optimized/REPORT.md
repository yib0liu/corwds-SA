# Newton optimization with an interior time map

Global PolySolve Newton/Pardiso, no per-agent solve or interactions. New objective: squared length, target, speed, and IPC time-range barrier. Optional old backend retains its three native energies and has no new barrier. Fixed spatial starts, d0=0.0101, d_last=0.9899; all other spatial/time controls free. Both use strict continuous time-map feasibility. This interior-endpoint model does not reach gamma(0) or gamma(1).

Seeded random starts, headings and curve shapes; identical arrays for both backends. Mixed-speed initialization stratifies stationary, near-zero, low, below-limit, threshold +/- 1e-6, threshold, moderate/severe overspeed, and stop-go cases. Threshold cases use straight paths and linear time maps to isolate the threshold. Curved cases are scaled by their densely sampled initial peak speed. Stationary cases use constant spatial curves. Targets equal initial endpoints. Some severe cases cannot both reach their targets in 2 s and obey 2 m/s. Finite samples cover selected regimes, not the entire continuous domain.

Single thread; complete solve includes E/g/H, global assembly, line search and sparse solve. Compilation, audits, diagnostics and animation excluded. Three repeats unless overridden; median reported.

Settings: `{'n_g': 15, 'n_d': 7, 'k_g': 5, 'k_d': 4, 't1': 2.0, 'length_samples': 65, 'speed_samples': 65, 'v_max': 2.0, 'beta': 100.0, 'length_weight': 1.0, 'target_weight': 10.0, 'speed_weight': 1.0, 'range_epsilon': 0.0001, 'range_activation_distance': 0.01, 'range_weight': 1.0}`. Same global full-stage PolySolve tolerances: absolute gradient 1e-6, relative gradient 1e-10, Newton decrement 1e-8, iteration cap 1000. Fixed start and time-map endpoints. Both backends now validate the full cubic time-map range before evaluating energy.

New speed density: `(max(v*v - 4, 0))**3/3`. Old configured box density: `(softplus(100*(v-2))/100)**2`. Their values and derivatives are intentionally different. No legacy energy implementation was modified.

| Agents | Backend | Median seconds | Seconds (all repeats) | Newton steps | Solver status | Valid dense time map | Max dense speed |
|---:|---|---:|---|---|---|---|---:|
| 10 | new_cpp | 0.6187 | 0.6187 | 59 | converged | True | 2.0026562254934364 |
| 50 | new_cpp | 7.1473 | 7.1473 | 216 | relative_gradient_tolerance | True | 2.859387048117524 |
| 100 | new_cpp | 24.3486 | 24.3486 | 323 | relative_gradient_tolerance | True | 2.8593870481175125 |

## Verification

SymPy verifies the density derivatives, general control chain rule and C2 threshold limits in test_speed_energy.py. Autograd is used only as an independent SciPy-polynomial test oracle. Both native speed models are checked against their own mathematical definitions; cross-model differences are recorded in results.json.

```json
{
  "tests": "test_speed_energy.py and test_time_range_energy.py"
}
```

The solver rejects continuous-time out-of-domain g values using every cubic-span endpoint and derivative root. Checks precede E/g/H. No controls are clipped. Speed diagnostics still use 2001 time samples; their speed maxima are not certified continuous-time bounds.
The status converged denotes the absolute gradient criterion; other native stop criteria are named explicitly. Failed line searches retain the last accepted iterate and error message. These are different objectives, so total time is not a like-for-like kernel speedup.

## Motion animations

Dots move with physical time using p(t)=gamma(g(t)). Grey curves show the paths; red dots exceed 2 m/s, blue dots do not. Crosses mark targets. This animates before/after trajectories, not optimizer iterations.

## Initial speed coverage: 10 agents

| Regime | Agents | Minimum speed | Maximum speed | Crossing agents |
|---|---:|---:|---:|---:|
| stop_go | 1 | 0 | 3.22058916 | 1 |
| stationary | 1 | 0 | 0 | 0 |
| near_zero | 1 | 3.69483493e-08 | 1.54386232e-07 | 0 |
| low | 1 | 0.343208714 | 0.560627018 | 0 |
| below_limit | 1 | 0.117589795 | 1.64141979 | 0 |
| threshold_below | 1 | 1.999999 | 1.999999 | 0 |
| threshold | 1 | 2 | 2 | 0 |
| threshold_above | 1 | 2.000001 | 2.000001 | 0 |
| moderate | 1 | 0.490689098 | 2.67538564 | 1 |
| severe | 1 | 1.12681983 | 4.44847692 | 1 |

![Initial speeds](initial_speeds_10.png)

## Initial speed coverage: 50 agents

| Regime | Agents | Minimum speed | Maximum speed | Crossing agents |
|---|---:|---:|---:|---:|
| stop_go | 5 | 0 | 3.32500028 | 5 |
| stationary | 5 | 0 | 1.66292622e-14 | 0 |
| near_zero | 5 | 3.35536012e-08 | 7.64688979e-07 | 0 |
| low | 5 | 0.0622294056 | 0.746990711 | 0 |
| below_limit | 5 | 0.117589795 | 1.82056478 | 0 |
| threshold_below | 5 | 1.999999 | 1.999999 | 0 |
| threshold | 5 | 2 | 2 | 0 |
| threshold_above | 5 | 2.000001 | 2.000001 | 0 |
| moderate | 5 | 0.490548134 | 2.67538564 | 5 |
| severe | 5 | 0.248771414 | 7.80594978 | 4 |

![Initial speeds](initial_speeds_50.png)

## Initial speed coverage: 100 agents

| Regime | Agents | Minimum speed | Maximum speed | Crossing agents |
|---|---:|---:|---:|---:|
| stop_go | 10 | 0 | 3.32500028 | 10 |
| stationary | 10 | 0 | 1.66292622e-14 | 0 |
| near_zero | 10 | 3.35536012e-08 | 9.66866751e-07 | 0 |
| low | 10 | 0.0413308267 | 0.746990711 | 0 |
| below_limit | 10 | 0.117589795 | 1.85402159 | 0 |
| threshold_below | 10 | 1.999999 | 1.999999 | 0 |
| threshold | 10 | 2 | 2 | 0 |
| threshold_above | 10 | 2.000001 | 2.000001 | 0 |
| moderate | 10 | 0.248467961 | 2.98445679 | 10 |
| severe | 10 | 0.248771414 | 7.80594978 | 8 |

![Initial speeds](initial_speeds_100.png)

## Continuous step checks

| Agents | Repeat | max_step_size calls | Limited calls | Minimum fraction | Rejected domain trials |
|---:|---:|---:|---:|---:|---:|
| 10 | 1 | 59 | 0 | 1.0 | 111 |
| 50 | 1 | 216 | 0 | 1.0 | 1318 |
| 100 | 1 | 323 | 0 | 1.0 | 3301 |

PolySolve performs invalid-value backtracking before its max_step_size hook. A returned fraction of 1 therefore means the already backtracked trial is feasible; the rejected-domain counter records earlier continuous-range failures.

Reproduce:

```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python mathnew/tests/compare_speed_newton_cpp.py --counts 10 50 100 --repeats 1 --initialization mixed-speed --backends new_cpp --skip-animation
```
