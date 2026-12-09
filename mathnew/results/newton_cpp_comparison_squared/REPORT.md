# Newton optimization comparison

Shared Python damped Newton + C++ E/gradient/Hessian; no energy cache; single thread

Settings: wave, 7 spatial / 7 temporal controls, order 5, 65 fixed samples, length weight 1, target weight 10, fixed start, gradient tolerance 1e-6. New length: squared chords.

| Backend | Status | Steps | E/g/H calls | Run median (IQR), ms | E/g/H median (IQR), ms | Final own energy |
|---|---|---:|---:|---:|---:|---:|
| New C++ (squared chords) | converged | 13 | 14 | 1.4416 (0.0944) | 0.0219 (0.0008) | 0.4049844237 |
| Old C++ (squared chords) | converged | 13 | 14 | 2.5710 (0.0756) | 0.0964 (0.0047) | 0.4049844237 |

The native old objective is a sum of squared chords, matching the default new objective. Its target energy and derivatives are scaled by 0.5 to match the new target convention.
Convergence requires free gradient infinity norm <= 1e-6. Runs stop after at most 200 accepted steps. Timing for an unconverged run is not time to solution.
Reference optima: analytic straight-path solution for the new objective, independent quadratic solve for the native old objective. With epsilon omitted, both backends use the same quadratic objective.

Compilation, initialization and plotting are excluded from timings. All runs start from identical controls; 31 timing repeats, rotated backend order. E/g/H timing averages 100 calls per block. No cache is reused.

Reproduce from `crowds-SA`:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python mathnew/tests/compare_newton_cpp.py --curve wave
```

![Comparison](comparison.png)

New C++ (squared chords): gradient infinity norm 2.31395e-09; energy gap to reference optimum 0; shortest sampled chord 0.079424.
Old C++ (squared chords): gradient infinity norm 2.31395e-09; energy gap to reference optimum 2.22045e-16; shortest sampled chord 0.079424.