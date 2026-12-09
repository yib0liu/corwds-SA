# Global sparse Newton comparison

Full global COO scatter-add -> CSC; free-variable restriction; PolySolve Newton with Eigen::PardisoLDLT. Exact full-stage options read from math/config.yml as used by math/optimizer5.py. No manually added gradient-dependent damping.

New native C++ smoothed length versus unchanged old native C++ squared chords; both use weight-10 half-squared endpoint distance. Shared Python global optimizer/assembly, single thread. Time controls and initial spatial points fixed. No interactions yet.

Three completed solves per backend at 100 agents, plus three old_cpp solves at 1,000 agents; backend order alternates; compilation, fixtures, checks and file IO excluded. Objective time includes C++ E/g/H, Python dispatch and global sparse assembly. Solver overhead includes free slicing, Python/native callback conversion, global Pardiso solve, PolySolve control flow and configuration loading; it is not a pure linear-solve timer.

Settings: `{'n_g': 15, 'n_d': 7, 'k': 5, 'samples': 257, 'length_weight': 1.0, 'target_weight': 10.0, 'fix_start': True, 'max_iterations': 1000, 'gradient_tolerance': 1e-06, 'newton_decrement_tol': 1e-08, 'reg_weight_min': 0.01}`; epsilon=0.001. Inputs: first N agents from `mathnew/results/stress_newton_cpp/fixtures.npz`.

| Agents | Backend | Median seconds | Steps | Evaluations | Objective seconds | Solver overhead seconds | Status |
|---:|---|---:|---|---|---:|---:|---|
| 100 | new_cpp | 26.423 | [125, 125, 125] | [1055, 1055, 1055] | 25.409 | 1.019 | converged, converged, converged |
| 100 | old_cpp | 0.152 | [1, 1, 1] | [2, 2, 2] | 0.104 | 0.049 | converged, converged, converged |
| 1000 | old_cpp | 1.203 | [1, 1, 1] | [2, 2, 2] | 1.094 | 0.110 | converged, converged, converged |

| Agents | Backend | C++ E/g/H seconds | Assembly/dispatch seconds | C++ seconds per global evaluation | Final gradient infinity norm | Max per-agent energy gap |
|---:|---|---:|---:|---:|---:|---:|
| 100 | new_cpp | 18.535 | 6.874 | 0.0176 | 9.49e-10 | 1.776e-15 |
| 100 | old_cpp | 0.093 | 0.011 | 0.0465 | 2.962e-14 | 5.551e-17 |
| 1000 | old_cpp | 0.983 | 0.112 | 0.4914 | 2.971e-14 | 8.327e-17 |

The full parameter vector contains all spatial and time controls. Start positions and time controls are fixed for these two terms; the latter have exactly zero energy derivatives. Each local term contributes through global indices. Future pair terms use the same scatter assembly, including off-diagonal entries. PardisoLDLT receives the entire free Hessian; no per-agent Newton directions or line searches are computed.

Current Hessians are naturally block diagonal because there are no interactions. Sparse factorization can exploit these zeros internally. Timing with future collision/attraction will depend on cross-agent sparsity and factorization fill-in.

Independent checks: SciPy basis evaluation of each final objective/gradient, analytic minimum for each agent, fixed-variable preservation, decreasing total energy. Gradient convergence requires the global Euclidean gradient norm <= 1e-6; termination by the other PolySolve criteria is reported as stalled. Both objectives match when epsilon is omitted; supplying epsilon selects smooth length for the new backend.

The prior custom global optimizer used a gradient-dependent diagonal shift, SuperLU and a 200-step cap. This run uses the original full-stage PolySolve/Pardiso configuration, including its 1000-step cap and decrement criterion. No solo or block warm-up is applied.

```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python mathnew/tests/stress_newton_cpp.py --mode joint --counts 100 1000 --epsilon 0.001
```

Incomplete run: 1000 agents, `new_cpp`, repeat 1; status `interrupted_by_agent` after at least 1952 evaluations. Stopped the additional large-scale timing run after several minutes; solver configuration unchanged. No final iterate, convergence status or complete runtime was obtained.

The old C++ 1,000-agent case completed separately in three repeats: 1.227, 1.203, and 1.200 seconds; each converged in one global Newton step. The earlier interruption applied only to the new smoothed-length case, before the old case was scheduled. The free global Hessian is 28,000 by 28,000.

Supplement: `old_1000/results.json`. Reproduce with the environment above and `--mode joint --counts 1000 --backends old_cpp --repeats 3 --epsilon 0.001 --output mathnew/results/joint_newton_polysolve_cpp/old_1000`.
