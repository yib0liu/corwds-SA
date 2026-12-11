# C++ optimization: before and after

One single-thread run per size. Identical seeded initial controls, targets, objective weights, sampling, strict time-domain feasibility, Newton tolerances and global Pardiso solve. Compilation, diagnostics and plotting are outside the solve timer. Timings are observations from single runs.

| Agents | Before (s) | After (s) | Speedup | Newton steps | Termination |
|---:|---:|---:|---:|---:|---|
| 10 | 0.7807 | 0.6187 | 1.26x | 59 | converged |
| 50 | 8.0814 | 7.1473 | 1.13x | 216 | relative_gradient_tolerance |
| 100 | 28.2395 | 24.3486 | 1.16x | 323 | relative_gradient_tolerance |

## Changes

- C++ evaluates all agents and assembles one global CSC Hessian, avoiding per-agent Python calls and COO assembly.
- PolySolve requests energy only for trial-value checks; gradients and Hessians are requested as needed and cached by point and derivative order.
- The speed kernel shares basis evaluations and contracts velocity Hessians directly; it no longer materializes position Hessians for speed energy.
- The continuous extrema checks and max-step implementation remain in Python/NumPy; no clamp or change to the feasible domain.

## Verification

65 focused tests passed: scalar/batch analytic equivalence, independent autograd and symbolic speed/barrier checks, derivative-order cache behavior, invalid domains, Newton integration, and C++ curve regression checks. All three runs have bitwise-identical initial controls, final controls and final energy to the pre-optimization baseline. Iteration counts and termination statuses also match. Final maps pass continuous strict-range validation.

| Agents | Full E/g/H evaluations before | Value-only after | E/g after | Full E/g/H after |
|---:|---:|---:|---:|---:|
| 10 | 160 | 159 | 112 | 60 |
| 50 | 340 | 339 | 294 | 217 |
| 100 | 599 | 598 | 521 | 324 |

The 50/100-agent runs terminate at the configured relative-gradient criterion, not the absolute 1e-6 threshold.

[Detailed run report](REPORT.md) · [Machine-readable comparison](optimization_comparison.json)

The reference source path can still be selected with `--scalar-assembly`; it now shares the optimized speed kernel, so it is a current assembly comparison, not a restoration of the pre-change C++ binary.
