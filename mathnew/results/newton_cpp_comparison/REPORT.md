# Newton optimization comparison

Shared Python damped Newton + C++ E/gradient/Hessian; no energy cache; single thread

Settings: 7 spatial / 7 temporal controls, order 5, 65 fixed samples, length weight 1, target weight 10, fixed start, gradient tolerance 1e-6.

| Backend | Steps | E/g/H calls | Full solve median (IQR), ms | E/g/H median (IQR), ms | Final own energy |
|---|---:|---:|---:|---:|---:|
| New C++ (chord norms) | 11 | 12 | 1.3419 (0.0598) | 0.0271 (0.0008) | 5.0490195136 |
| Old C++ (squared chords) | 13 | 14 | 2.6423 (0.0845) | 0.0976 (0.0029) | 0.4049844237 |

The native old objective differs: sum of squared chords. Its target energy and derivatives are scaled by 0.5 to match the new target convention.
Both runs converged. New optimum matches the analytic straight-path solution; native old optimum matches an independent quadratic solve. The two final energy values describe different objectives and are not directly comparable.

Compilation, initialization and plotting are excluded from timings. All runs start from identical controls; 31 timing repeats, rotated backend order. E/g/H timing averages 100 calls per block. No cache is reused.

Reproduce from `crowds-SA`:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python mathnew/tests/compare_newton_cpp.py
```

![Comparison](comparison.png)
