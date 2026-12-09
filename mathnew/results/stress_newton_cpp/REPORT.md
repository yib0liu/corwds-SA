# Random-agent Newton stress test

Only length + target; no interactions. New smoothed length; unchanged native old squared-chord length. Old target scaled by 0.5. c_d unchanged. 1000-agent set is a prefix of 10000, reoptimized in a separate run.

Single-thread independent solves, shared Python Newton and C++ E/g/H. One complete pass per size. Alternating backend order. Total solve time is the sum of per-agent optimize() times, excludes compilation, fixtures, correctness checks, IO and plotting.

Seed: 20261209. Settings: `{'n_g': 15, 'n_d': 7, 'k': 5, 'samples': 257, 'length_weight': 1.0, 'target_weight': 10.0, 'fix_start': True, 'max_iterations': 200, 'gradient_tolerance': 1e-06, 'damping': 1e-06}`; smooth epsilon=0.001. CPU: Intel(R) Core(TM) i9-7980XE CPU @ 2.60GHz.

Initialization: Seeded wave, 1-2.5-turn spiral, noisy controls, interleaved equally; random translations and rotations; target distance 2..8.

| Agents | Backend | Total solve seconds | Mean ms | Median ms | P95 ms | Converged | Mean steps | Status counts |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1000 | new_cpp | 9.888 | 9.888 | 9.637 | 17.114 | 1000/1000 | 30.32 | {'converged': 1000} |
| 1000 | old_cpp | 15.426 | 15.426 | 14.894 | 26.148 | 1000/1000 | 24.78 | {'converged': 1000} |
| 10000 | new_cpp | 98.320 | 9.832 | 9.478 | 17.022 | 9999/10000 | 30.21 | {'converged': 9999, 'max_iterations': 1} |
| 10000 | old_cpp | 154.111 | 15.411 | 14.742 | 26.184 | 10000/10000 | 24.63 | {'converged': 10000} |

Convergence failures are included in all-agent timings. C2 smoothness does not guarantee that this unchanged Newton implementation meets its gradient tolerance in every case.
Correctness checks outside timing: independently evaluated SciPy-basis energies, fixed start and unchanged time controls, energy descent, analytic global minimum value from a straight equally sampled path. See JSON for error maxima and correctness failures.

Artifacts: per-agent CSV (status, timing, gradient and optimality gap), initial/final controls NPZ, summary JSON with source hashes.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python mathnew/tests/stress_newton_cpp.py
```

![Summary](summary.png)

Nonconverged case: agent 8770 (zero-based), spiral, new C++ smooth length; 200 steps, gradient infinity norm 0.0012947944, energy gap 0.0080688541, shortest chord 0.0069575954. No exceptions or correctness-check failures occurred. See `nonconverged.json`.
