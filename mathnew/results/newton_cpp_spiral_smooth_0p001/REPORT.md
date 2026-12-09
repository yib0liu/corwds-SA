# Newton optimization comparison

Shared Python damped Newton + C++ E/gradient/Hessian; no energy cache; single thread

Settings: spiral, 15 spatial / 7 temporal controls, order 5, 257 fixed samples, length weight 1, target weight 10, fixed start, gradient tolerance 1e-6. New length: smoothed chord norms (epsilon=0.001).

| Backend | Status | Steps | E/g/H calls | Run median (IQR), ms | E/g/H median (IQR), ms | Final own energy |
|---|---|---:|---:|---:|---:|---:|
| New C++ (smooth, eps=0.001) | converged | 28 | 30 | 9.3348 (0.3318) | 0.1792 (0.0026) | 2.8622285010 |
| Old C++ (squared chords) | converged | 23 | 24 | 14.3400 (0.2105) | 0.4547 (0.0062) | 0.0389149102 |

The native old objective differs: sum of squared chords. Its target energy and derivatives are scaled by 0.5 to match the new target convention.
Convergence requires free gradient infinity norm <= 1e-6. Runs stop after at most 200 accepted steps. Timing for an unconverged run is not time to solution.
Reference optima: analytic straight-path solution for the new objective, independent quadratic solve for the native old objective. The two energy values describe different objectives and are not directly comparable.

Compilation, initialization and plotting are excluded from timings. All runs start from identical controls; 31 timing repeats, rotated backend order. E/g/H timing averages 100 calls per block. No cache is reused.

Reproduce from `crowds-SA`:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python mathnew/tests/compare_newton_cpp.py --curve spiral --epsilon 0.001
```

![Comparison](comparison.png)

New C++ (smooth, eps=0.001): gradient infinity norm 1.79772e-08; energy gap to reference optimum 1.60316e-13; shortest sampled chord 0.0119447.
Old C++ (squared chords): gradient infinity norm 7.59093e-09; energy gap to reference optimum 2.43902e-14; shortest sampled chord 0.0123245.