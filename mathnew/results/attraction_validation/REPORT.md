# Complete-objective validation with attraction

All six original 20-agent cases now have a converged complete-objective solution;
see the [complete staged validation](../attraction20_random_validation/REPORT.md).
The 50-agent extension also has six verified staged results. The comparisons below document earlier
methods. Convergence is checked on the full coupled gradient, with unchanged
absolute 1e-6 / relative 1e-10 tolerances and original-initialization references.

| Seed / mode | Method | Accepted steps | Solve seconds | Final gradient L2 |
|---|---|---:|---:|---:|
| 20270102 walking | Direct, diagonal trust metric | 942 | 564.90 | 9.83e-7 |
| 20270101 walking | Collision solution, then attraction weights .0001 → .001 → .01 | 103+135+114 | 55.25+67.18+80.00 | 1.25e-11 |

The second row additionally requires its collision-only baseline: 269 steps,
160.06 seconds. Its full pipeline is 621 accepted steps and 362.48 solve seconds.
Every stage preserves the original targets, fixed controls and fixture. Stage
audits cover their own accepted states; they do not relabel a warm start as a
fresh random initialization. The canonical staged result and its collision baseline are retained in the corresponding random-validation directories; duplicate copies were removed here.

[20270101 paths](../attraction20_random_validation/20270101_walking/plots/paths_20.png) ·
[Animation GIF](../attraction20_random_validation/20270101_walking/animations/motion_20.gif) ·
[Animation MP4](../attraction20_random_validation/20270101_walking/animations/motion_20.mp4)

For 20270101, the attraction-window mean pair distance decreases 6.58086 →
2.00297 m, with maximum 5.30586 m and 54.24% of pairs/time samples within 2 m.
The final full Hessian has 36,424 nonzeros among 740² entries (6.65%); there are
680 free coordinates. The agent-block metric changes the trust-region scaling;
all cross-agent Hessian blocks and joint feasibility checks remain present.

## Direct 20270102 walking result

- Attraction weight 0.01, five fixed groups of four, R=2 m, window 10–30 s.
- Same original geometry, temporal controls, targets and other energy weights as
  the corresponding collision-only experiment. Full coupled trust-region solver,
  diagonal metric; no checkpoint restart or energy continuation.
- 942 accepted steps / 1163 proposals; 564.90 solve seconds, concurrent single-thread run.
- Final free-gradient L2 9.83084e-7: absolute convergence criterion satisfied.
- Every enabled energy became positive in the accepted-iterate audit.
- Minimum recorded pair distance at energy nodes: 0.600004506 m.
- Attraction-window mean group-pair distance: 6.67485 → 2.17469 m;
  maximum: 23.16888 → 4.20182 m. Fraction within 2 m: 9.65% → 44.23%.
  This is a soft objective, not a hard maximum-distance constraint.
- Maximum full Hessian nonzeros: 55,784; 740 total / 680 free scalar parameters.

[Case report](direct_20_20270102_walking/REPORT.md) ·
[Animation GIF](direct_20_20270102_walking/animations/motion_20.gif) ·
[Animation MP4](direct_20_20270102_walking/animations/motion_20.mp4)

![Groups](direct_20_20270102_walking/plots/paths_20.png)

![Attraction distances](direct_20_20270102_walking/plots/attraction_distances.png)

## Direct-objective comparisons

All six matched 20-agent cases are tested at attraction weights 1 and 0.01.
Both initial batch parent processes exited with code 143 (SIGTERM). One case had
already completed; the other eleven have no solver termination result and are
recorded as interrupted, not as numerical failures. See `attempts.json`.
An exact quadratic subproblem and an agent-block trust metric are additional
same-objective comparisons. All outcomes, including interruptions and failures, are retained. The block-metric
cases use periodic accepted-state checkpoints. Continuation validates the original
fixture, targets, physical objective and fixed coordinates, and retains the original
gradient reference.

The exact-subproblem 20270102 walking comparison converged in 913 accepted steps,
982.23 seconds. The agent-block version converged in 560 steps, 535.43 seconds;
its 561 recorded states passed the energy audit, with all nine terms active.
The direct agent-block comparisons currently have these terminal outcomes:

| Seed / mode | Status | Accepted steps / proposals | Seconds | Final gradient L2 |
|---|---|---:|---:|---:|
| 20261231 mixed | Iteration limit; not converged | 3661 / 4000 | 4020.35 | 5.71e8 |
| 20261231 walking | Iteration limit; not converged | 3938 / 4000 | 3221.55 | 3599.87 |
| 20270101 mixed | Absolute convergence | 2297 / 2488 | 2708.63 | 1.85e-7 |
| 20270101 walking | Absolute convergence | 2297 / 2344 | 1264.43 | 1.02e-7 |
| 20270102 mixed | Relative convergence | 2079 / 2144 | 1515.30 | 1.04e-6 |
| 20270102 walking | Absolute convergence | 560 / 631 | 535.43 | 3.59e-7 |

Direct agent-block optimization converged in four of six cases within 4000
proposals. Both cases on map 20261231 reached the limit. The six successful
results above use the documented staged procedure, which preserves these same
fixtures and final objective weights.

A global spectral
metric comparison on 20270101 walking was stopped after 848.90 seconds, before
convergence (gradient 9746.8), once the two other methods had succeeded. It is
recorded as an early-stopped comparison, not a numerical failure or success.

From one identical frozen checkpoint of the difficult 20261231 mixed staged run,
three continuations all reached the original absolute tolerance. Joint continuation
alone took 362.49 s (862 accepted steps); a conditional-agent prepass followed by
joint optimization took 370.24 s (160 + 711 steps); adding time-range linearized
step bounds to that prepass took 398.06 s (130 + 719 steps). The optional prepasses
did not improve elapsed time in this comparison and are not used in the selected
six-case pipeline. These are checkpoint-to-convergence costs, not complete runs.
