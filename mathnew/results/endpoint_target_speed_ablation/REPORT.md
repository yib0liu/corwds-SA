# Endpoint-target benchmark: speed off / on

Retained 100-agent fixture: [initialization.npz](speed_0_100/initialization.npz); each size uses its first N agents. Its initial controls match the original source fixture exactly; targets equal initial spatial P_last, then remain fixed. The failed source run's output directory was removed during cleanup. There is no A* call in this benchmark.

Squared chord length + target + lower/upper time IPC barriers; speed weight toggles 0/1. Weight vector is [1,10,speed_weight,1]. No wall energy, wall CCD or agent-agent interactions. Initial wall samples are still audited. Only P0 and d0=0.005 are fixed; d_last is free. Counts are 15 spatial / 7 temporal controls, orders 5 / 4, t1=2 s, v_max=2 m/s, 65 spatial/time samples, barrier activation distance 0.01. Global PolySolve Newton / Pardiso, one thread, one run per case, maximum 1500 iterations. Initializations and plots are excluded from solve timings.

Absolute gradient tolerance: 1e-6; relative gradient tolerance: 1e-10; Newton decrement: 1e-8; minimum regularization: 0.01. Relative convergence is a valid solver stopping criterion, labeled separately from absolute convergence.

| Agents | Speed weight | Seconds | Steps | Gradient L2 | Relative gradient | Status |
|---:|---:|---:|---:|---:|---:|---|
| 10 | 0 | 0.090 | 5 | 9.320e-07 | 2.660e-06 | converged |
| 50 | 0 | 0.123 | 6 | 5.257e-07 | 4.876e-07 | converged |
| 100 | 0 | 0.182 | 6 | 7.433e-07 | 5.987e-07 | converged |
| 10 | 1 | 0.222 | 27 | 6.057e-05 | 1.983e-11 | relative_gradient_tolerance |
| 50 | 1 | 10.536 | 234 | 5.444e-04 | 8.377e-11 | relative_gradient_tolerance |
| 100 | 1 | 53.750 | 538 | 3.284e-04 | 4.586e-11 | relative_gradient_tolerance |

All six cases meet their reported convergence criteria; none hit the iteration cap or line-search failure. Speed-off cases pass the absolute gradient threshold; speed-on cases pass the relative threshold. All final maps pass the continuous cubic-extrema check for 0<g(t)<1. Within this matched setup, adding speed increases iteration cost, but does not prevent convergence. This does not certify other initializations.

[pair_audit.json](pair_audit.json) verifies identical initial arrays, targets, fixed variables, and solver settings within each pair. C++ zero-weight terms are skipped, not merely multiplied by zero after evaluation. [verification.txt](verification.txt): 15 tests passed, including disabled-speed-kernel and scalar/joint comparisons.

Reproduce from crowds-SA in the py39 environment:

```bash
for speed in 0 1; do
  for agents in 10 50 100; do
    env LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/crowds-mpl python mathnew/tests/bench_wall_newton.py --t1 2 --agents "$agents" --without-wall --speed-weight "$speed" --target-mode endpoint --fixture mathnew/results/endpoint_target_speed_ablation/speed_0_100/initialization.npz --output "/tmp/endpoint-target-rerun/speed_${speed}_${agents}"
  done
done
```

Individual cases:

- [speed_0_10](speed_0_10/REPORT.md)
- [speed_0_50](speed_0_50/REPORT.md)
- [speed_0_100](speed_0_100/REPORT.md)
- [speed_1_10](speed_1_10/REPORT.md)
- [speed_1_50](speed_1_50/REPORT.md)
- [speed_1_100](speed_1_100/REPORT.md)

## Visualization workflow

Plots and moving-dot animations were regenerated from saved controls; solver outcomes and timings were not rerun or changed. These historical runs retain the original short-path initialization. The corrected independent geometry/speed initialization is saved in [independent_geometry_100](../independent_geometry_100/REPORT.md).

```bash
python -m mathnew.tests.visualize_curves mathnew/results/endpoint_target_speed_ablation
```
