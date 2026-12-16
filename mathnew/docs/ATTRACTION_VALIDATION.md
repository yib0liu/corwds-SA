# Attraction validation

The independent definition is in Energy Section 16: each specified group uses
unordered agent pairs in a fixed physical-time window. Distance <= 2 m has zero
penalty; excess distance has cubic penalty. Mutual collision still enforces its
own 0.6 m minimum distance at its sample times.

- SymPy: scalar first/second derivatives, C2 activation join, full control chain rule.
- C++ versus PyTorch autograd: value, all spatial/temporal control gradient and
  Hessian, including cross-agent blocks; ng=5,7,15 and orders 4/5. Agreement within
  rtol=2e-9, atol=2e-9. Autograd is a test oracle only.
- Additional checks: coincident and threshold positions, exact constant-position
  integration, translation invariance, selected pairs, reversed pair ordering,
  sum of isolated-pair Hessians, derivative-order modes, invalid inputs.
- Existing collision tests still pass after extracting shared position/control
  derivatives into `cpp/pair_geometry.h`. The combined derivative suite passes
  25 tests. Solver/audit regression passes 20 tests; the additional joint
  attraction/collision audit-sum test passes.

The implementation adds its fixed time nodes to the range-energy/check grid.
Attraction is soft and introduces no maxstep constraint. Wall and pair collision
CCD remain enabled. No trajectory parameter is clamped.

![Attraction value and derivatives](../results/attraction_validation/penalty.png)

## Comparison with the current legacy implementation

This design was derived before reading the legacy attraction formula.
`math/grad_hess.py::h_attr` and `math/cpp/grad_hess_core.cpp::h_attr_energy` use a one-sided pseudo-Huber penalty
`R²(sqrt(1 + max(rho-R,0)²/R²) - 1)`. Its force saturates for large separation;
its second derivative approaches 1 from the active side at R, versus 0 on the
inactive side. That join is C1, not C2. The new cubic joins through second order,
with force `(rho-R)²` above R. These are different objectives; numerical equality
between old and new attraction is neither expected nor used for validation.

## Experiments in progress

Six fresh 20-agent cases use three random obstacle maps and matched mixed/walking
initializations. Each has five fixed groups of four, selected once from the
original walking positions at 20 s. Both speed modes reuse the same groups.
Attraction weight 1 and 0.01 are compared from identical initial controls; the
initial attraction energy at weight 1 is 123,408–454,414. Window [10,30] s,
801 samples. Other weights, original
targets, 40 s duration, fixed P0/d0, pair CCD and convergence thresholds are
unchanged. All six use the full coupled trust-region solver. Results will record
convergence separately from whether the soft attraction achieves the 2 m target.
