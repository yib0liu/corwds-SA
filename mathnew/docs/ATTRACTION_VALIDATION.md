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

## Numerical method comparisons

The solver always evaluates the complete joint objective and its coupled Hessian.
`trust_newton.py` offers diagonal, per-agent spectral, and global spectral trust
metrics. A per-agent metric transforms coordinates in the quadratic subproblem;
it retains all cross-agent Hessian blocks. Actual objective decrease and the
enabled wall, pair and time-domain feasibility checks decide acceptance.

`run_attraction_continuation.py` additionally tests a collision-only solution
followed by attraction weights 0.0001, 0.001, 0.01. The final objective uses 0.01.
Each stage retains the original geometry, targets, fixed controls and convergence
reference evaluated at the original fixture for that stage's objective. Reports
separate baseline cost, intermediate stages and the final solve. A converged
intermediate stage alone is not a complete-objective success.

Periodic checkpoints preserve accepted controls, original targets and original
gradient reference. Resuming checks that the physical objective is unchanged.
Warm starts are a separate explicit option that changes only the starting iterate.
Plots compare the original fixture and final state; energy audits label the
individual solve segment they cover.

The component audit evaluates the original lower/upper time gaps directly in
extended precision. Transforming float64 controls to `(1-cd)/2` changed a roughly
1e-11 gap enough to fail one 50-agent component comparison; the optimizer's
combined energy was unchanged. A recorded-case regression now checks the split
sum against the combined kernel. Its independent arithmetic oracle evaluates
the stored cubic coefficients and logarithms at 60-digit precision: replacing
those coefficients with exact rational-knot bases is a different roundoff-level
model, which a tiny barrier gap can amplify. Existing independent basis tests
remain separate. This fix changes only offline diagnostics, not the solve.

Two optional conditional prepasses were also tested on the difficult mixed case.
`--polish-blocks` selects the largest-gradient agent and temporarily holds the
others fixed, while evaluating the full coupled objective and CCD. After the
prepass, joint optimization and the full-gradient convergence test resume.
From the same checkpoint, four conditional rounds plus joint optimization took
370.24 s; directly continuing jointly took 362.49 s. Both converged, so this
prepass is not used in the selected six-case pipeline.

`--polish-time-aware` additionally constrains the quadratic direction by
`-0.99 g_q <= sum_j N_j(t_q/t1) Delta d_j <= 0.99(1-g_q)` at the existing shared
nodes. It uses [SciPy SLSQP](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html)
with analytic objective and constraint derivatives. These are step bounds from
the current interior point; the underlying energy and domain remain unchanged.
Actual candidates still pass the full CCD and objective acceptance check. This
variant converged from the same checkpoint in 398.06 s, versus 362.49 s for joint
continuation alone. It is an auxiliary comparison, not part of the retained
six-case pipeline.

For the 50-agent extension, a frozen seed-20270101 mixed checkpoint has full
gradient norm 858.23; three agents contribute norms 435–536, predominantly from
the lower time barrier. The joint proposal's sampled time-domain cap is 0.01364.
An additional opt-in `--polish-time-only` comparison restricts each conditional
update to that agent's free temporal controls before resuming the full joint
solve. It can be combined with `--polish-time-aware`. Spatial controls and other
agents are held fixed only during the prepass; all coupled energies and CCD
still evaluate each candidate. The original full-gradient test decides final
convergence. These short prepasses did not establish a speed advantage over
continuing jointly, and none is used in the retained pipeline. All outcomes,
including proposal limits and the manually stopped global-spectral comparison,
are in [the 50-agent solver comparison](../results/attraction50_solver_comparison/REPORT.md).
One additional mixed-case pipeline tests earlier attraction weights 1e-6 and
1e-5 before the original three stages; its final objective remains unchanged.

## Random initialization validation

Six fresh 20-agent cases use three random obstacle maps and matched mixed/walking
initializations. Each has five fixed groups of four, selected once from the
original walking positions at 20 s. Both speed modes reuse the same groups.
Attraction weight 1 and 0.01 are compared from identical initial controls; the
initial attraction energy at weight 1 is 123,408–454,414. Window [10,30] s,
801 samples. Other weights, original
targets, 40 s duration, fixed P0/d0, pair CCD and convergence thresholds are
unchanged. All six now have complete-objective solutions from the same three
attraction stages, with final absolute gradients below 1e-6. The
[six-case report and animations](../results/attraction20_random_validation/REPORT.md)
include baseline costs, stage costs and achieved group distances. The 50-agent
extension is complete; its [collision baseline report](../results/pair50_random_validation/REPORT.md)
contains six verified successful cases. Its
[complete-objective report](../results/attraction50_random_validation/REPORT.md)
contains six verified staged solutions. The [timing breakdown](../results/INTERACTION_TIMINGS.md)
includes each baseline and all attraction stages; failed comparison attempts remain recorded separately.
The 50-agent system has 1850 total and 1700 free coordinates, with cross-agent
Hessian blocks retained. Direct agent-block optimization at the final attraction
weight reached the same gradient criterion in four of six cases; the two map
20261231 cases exhausted 4000 proposals. Thus the six-case success applies to
the staged procedure, not every solver configuration. The initial two
diagonal-metric batches were interrupted externally; those unfinished runs are
recorded separately from solver failures. Agent-block and staged-attraction
comparisons are recorded in [the comparison report](../results/attraction_validation/REPORT.md), which
records convergence separately from whether the soft attraction achieves the
2 m target. The completed cases have 740 total and 680 free coordinates; their
Hessians are sparse, so their convergence difficulty cannot be attributed simply
to a prohibitively large dense matrix.
