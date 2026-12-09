# Global sparse Newton comparison

Full global COO scatter-add -> CSC; free-variable restriction; one SuperLU factorization/solve and global Armijo search. No per-agent solves. Scalar damping=max(1e-6, global gradient infinity norm), increased on failed/non-descent directions.

New native C++ smoothed length versus unchanged old native C++ squared chords; both use weight-10 half-squared endpoint distance. Shared Python global optimizer/assembly, single thread. Time controls and initial spatial points fixed. No interactions yet.

Three complete solves per backend/size by default, alternating backend order; compilation, fixtures, checks and file IO excluded. Objective time includes C++ E/g/H, Python dispatch and global sparse assembly. Linear time includes free slicing, regularization, global sparse factorization and solve.

Settings: `{'n_g': 15, 'n_d': 7, 'k': 5, 'samples': 257, 'length_weight': 1.0, 'target_weight': 10.0, 'fix_start': True, 'max_iterations': 200, 'gradient_tolerance': 1e-06, 'damping': 1e-06}`; epsilon=0.001. Inputs: first N agents from `mathnew/results/stress_newton_cpp/fixtures.npz`.

| Agents | Backend | Median seconds | Steps | Evaluations | Objective seconds | Linear seconds | Status |
|---:|---|---:|---|---|---:|---:|---|
| 100 | new_cpp | 4.331 | [133, 133, 133] | [155, 155, 155] | 3.793 | 0.533 | converged, converged, converged |
| 100 | old_cpp | 2.456 | [42, 42, 42] | [43, 43, 43] | 2.349 | 0.104 | converged, converged, converged |
| 1000 | new_cpp | 82.512 | [200, 200, 200] | [310, 310, 310] | 75.515 | 6.924 | max_iterations, max_iterations, max_iterations |
| 1000 | old_cpp | 27.863 | [48, 48, 48] | [49, 49, 49] | 26.878 | 0.966 | converged, converged, converged |

| Agents | Backend | C++ E/g/H seconds | Assembly/dispatch seconds | C++ seconds per global evaluation | Final gradient infinity norm | Max per-agent energy gap |
|---:|---|---:|---:|---:|---:|---:|
| 100 | new_cpp | 2.730 | 1.067 | 0.0176 | 2.831e-07 | 6.305e-10 |
| 100 | old_cpp | 2.099 | 0.250 | 0.0488 | 6.493e-08 | 1.8e-12 |
| 1000 | new_cpp | 54.445 | 21.070 | 0.1756 | 0.9226 | 0.2224 |
| 1000 | old_cpp | 24.077 | 2.772 | 0.4914 | 2.569e-09 | 2.831e-15 |

The full parameter vector contains all spatial and time controls. Start positions and time controls are fixed for these two terms; the latter have exactly zero energy derivatives. Each local term contributes through global indices. Future pair terms use the same scatter assembly, including off-diagonal entries. SuperLU receives the entire free Hessian; no per-agent Newton directions or line searches are computed.

Current Hessians are naturally block diagonal because there are no interactions. Sparse factorization can exploit these zeros internally. Timing with future collision/attraction will depend on cross-agent sparsity and factorization fill-in.

Independent checks: SciPy basis evaluation of each final objective/gradient, analytic minimum for each agent, fixed-variable preservation, decreasing total energy. Convergence requires the maximum free gradient across all agents <= 1e-6. Energy objectives differ, so this compares their actual pipelines rather than identical mathematical workloads.

Prior independent benchmark uses Euclidean-gradient damping and per-agent dense eigenvalue checks; this joint run uses one global infinity-norm damping and sparse LU. Cross-mode timing therefore includes different optimization paths.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python mathnew/tests/stress_newton_cpp.py --mode joint --counts 100 1000
```

All three 1,000-agent new-backend runs hit the 200-step limit: the 82.512-second median is a capped runtime, not time to convergence. Final maximum gradient is 0.92265 versus the 1e-6 tolerance; total optimality gap is 6.38392. The checked energy values and gradients agree with independent calculations.

Validation: 24 unit tests passed, including a coupled quadratic with off-diagonal global entries (sparse direction versus a dense solve) and an out-of-domain trial rejection test without clamping.
