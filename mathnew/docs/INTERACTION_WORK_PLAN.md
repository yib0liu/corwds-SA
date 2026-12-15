# Interaction validation sequence

Requested 2026-12-14. Complete each stage before starting the next.

## 1. Existing wall experiments

- Preserve the two 100-agent fixtures, random maps/seeds 20261217 and 20261218.
- Fix failures, rerun both to the existing convergence criteria, and retain plots,
  animations, accepted-iterate feasibility and energy-activation audits.
- Completed: both direct joint runs converged under the original relative
  gradient threshold 1e-10. Seed 20261217: 371 steps, 797.417 s;
  seed 20261218: 474 steps, 1287.462 s. Both accepted-iterate audits passed,
  with all seven energies activated and 40-second animations saved.
- Fixed time-barrier quadrature by using local offsets for integration nodes,
  resolving cancellation at an endpoint gap near 1.3e-12. Formula/tolerances unchanged.
- Added and unit-tested a conservative directional wall-CCD bound that allows
  departure from tiny gaps. The retained runs used the previous Lipschitz CCD;
  subsequent interaction experiments will use the improved bound.
- Independent warm-start trials did not improve convergence and were not adopted.
- Local results: `results/random_maps_wall_100_seed_validation/`.

## 2. Inter-agent collision

- Baseline numerical fixes committed as `b6baaeb`; collision kernel/formulas/tests
  committed separately as `b3a9726`. Larger changes receive incremental commits;
  completion of the full collision test family remains required before attraction.
- Independent derivation, SymPy and all-control autograd checks passed. An initial
  five-agent integration check reached the absolute-gradient criterion in 164
  steps, exercising pair rejection and CCD. This is not the required 100-agent result.
- Existing 100-agent wall-only fixtures have same-time pair overlaps. Construct
  feasible paired mixed/walking initializations before enabling the log barrier.
- If joint solves stall, distinguish CCD/line-search locking from linear-system
  cost using measurements before selecting block, scaled, or constraint-aware methods.

- Derive a same-time pair-distance log barrier, control gradient and Hessian,
  C2 conditions, sampling and matching step-feasibility checks.
- Verify with SymPy and independent autograd; implement explicit C++ derivatives.
- Design and validate independently of the old collision implementation. Any
  requested old-code comparison is descriptive only; it must not set the new
  formula, normalization, parameters, or correctness criteria.
- Record accepted energy, gradient norm, step norm, feasibility counters and
  evaluation/CCD cost during the solve, without extra objective evaluations.
- Analyze joint sparse assembly, active pairs, solve cost and convergence.
- Validate previous-map 100 agents with mixed-speed and approximately 1 m/s
  initialization; then two additional seeds/maps/initializations and 10/20-agent cases.
- Save the existing reusable plots and physical-time animations for each run.
- Commit validated code and documentation; keep multi-seed output local.

## 3. Group attraction

- Start only after collision validation and its commit.
- Derive a specified-group, specified-time-window attraction term (initially a
  soft pair-distance threshold around 2); state limitations for group distribution.
- Repeat C2, SymPy, autograd, explicit C++, old-code comparison, sparse-system
  analysis and the same experiment families above, with collision still enabled.

Common settings: physical duration 40 s, spatial target at the final geometric
control point, only P0.x/P0.y/d0 fixed. No clamping; only enabled energies have
matching feasibility checks. Report actual termination and unchanged tolerances.
