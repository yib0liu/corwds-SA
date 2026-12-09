# Newton optimization comparison

Shared Python damped Newton + C++ E/gradient/Hessian; no energy cache; single thread

Settings: spiral, 15 spatial / 7 temporal controls, order 5, 257 fixed samples, length weight 1, target weight 10, fixed start, gradient tolerance 1e-6.

| Backend | Status | Steps | E/g/H calls | Run median (IQR), ms | E/g/H median (IQR), ms | Final own energy |
|---|---|---:|---:|---:|---:|---:|
| New C++ (chord norms) | max_iterations | 200 | 1791 | 343.7132 (5.0546) | 0.1735 (0.0025) | 3.1075307063 |
| Old C++ (squared chords) | converged | 23 | 24 | 14.2551 (0.2903) | 0.4505 (0.0086) | 0.0389149102 |

The native old objective differs: sum of squared chords. Its target energy and derivatives are scaled by 0.5 to match the new target convention.
Convergence requires free gradient infinity norm <= 1e-6. Runs stop after at most 200 accepted steps. Timing for an unconverged run is not time to solution.
Reference optima: analytic straight-path solution for the new objective, independent quadratic solve for the native old objective. The two energy values describe different objectives and are not directly comparable.

Compilation, initialization and plotting are excluded from timings. All runs start from identical controls; 31 timing repeats, rotated backend order. E/g/H timing averages 100 calls per block. No cache is reused.

Reproduce from `crowds-SA`:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python mathnew/tests/compare_newton_cpp.py --curve spiral
```

![Comparison](comparison.png)

New C++ (chord norms): gradient infinity norm 0.700457; energy gap to reference optimum 2.55377e-08; shortest sampled chord 1.02245e-13.
Old C++ (squared chords): gradient infinity norm 7.59093e-09; energy gap to reference optimum 2.43902e-14; shortest sampled chord 0.0123245.