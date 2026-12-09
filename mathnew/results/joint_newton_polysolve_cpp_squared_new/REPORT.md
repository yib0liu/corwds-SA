# Global sparse Newton comparison

Full global COO scatter-add -> CSC; free-variable restriction; PolySolve Newton with Eigen::PardisoLDLT. Exact full-stage options read from math/config.yml as used by math/optimizer5.py. No manually added gradient-dependent damping.

New C++ squared-chord length plus weight-10 half-squared endpoint distance. Global PolySolve Newton/Pardiso, single thread. Start positions and time controls fixed; no collision or attraction. Only the new backend was run.

Three repeats per agent count; compilation, fixtures, checks and file IO excluded. Objective time includes C++ E/g/H, Python dispatch and global sparse assembly. Solver overhead includes free slicing, Python/native callback conversion, global Pardiso solve, PolySolve control flow and configuration loading; it is not a pure linear-solve timer.

Settings: `{'n_g': 15, 'n_d': 7, 'k': 5, 'samples': 257, 'length_weight': 1.0, 'target_weight': 10.0, 'fix_start': True, 'max_iterations': 1000, 'gradient_tolerance': 1e-06, 'newton_decrement_tol': 1e-08, 'reg_weight_min': 0.01}`; epsilon=None. Inputs: first N agents from `mathnew/results/stress_newton_cpp/fixtures.npz`.

| Agents | Backend | Median seconds | Steps | Evaluations | Objective seconds | Solver overhead seconds | Status |
|---:|---|---:|---|---|---:|---:|---|
| 100 | new_cpp | 0.084 | [1, 1, 1] | [2, 2, 2] | 0.035 | 0.050 | converged, converged, converged |
| 1000 | new_cpp | 0.470 | [1, 1, 1] | [2, 2, 2] | 0.351 | 0.111 | converged, converged, converged |

| Agents | Backend | C++ E/g/H seconds | Assembly/dispatch seconds | C++ seconds per global evaluation | Final gradient infinity norm | Max per-agent energy gap |
|---:|---|---:|---:|---:|---:|---:|
| 100 | new_cpp | 0.024 | 0.011 | 0.0118 | 2.962e-14 | 8.327e-17 |
| 1000 | new_cpp | 0.235 | 0.115 | 0.1176 | 2.962e-14 | 8.327e-17 |

The full parameter vector contains all spatial and time controls. Start positions and time controls are fixed for these two terms; the latter have exactly zero energy derivatives. Each local term contributes through global indices. Future pair terms use the same scatter assembly, including off-diagonal entries. PardisoLDLT receives the entire free Hessian; no per-agent Newton directions or line searches are computed.

Current Hessians are naturally block diagonal because there are no interactions. Sparse factorization can exploit these zeros internally. Timing with future collision/attraction will depend on cross-agent sparsity and factorization fill-in.

Independent checks: SciPy basis evaluation of each final objective/gradient, analytic minimum for each agent, fixed-variable preservation, decreasing total energy. Gradient convergence requires the global Euclidean gradient norm <= 1e-6; termination by the other PolySolve criteria is reported as stalled. This run uses the default squared-chord energy.

The prior custom global optimizer used a gradient-dependent diagonal shift, SuperLU and a 200-step cap. This run uses the original full-stage PolySolve/Pardiso configuration, including its 1000-step cap and decrement criterion. No solo or block warm-up is applied.

```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python mathnew/tests/stress_newton_cpp.py --mode joint --counts 100 1000 --repeats 3 --backends new_cpp --output mathnew/results/joint_newton_polysolve_cpp_squared_new
```
