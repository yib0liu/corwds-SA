# Complete-objective validation with attraction

The first completed case is seed 20270102, 20 agents, walking initialization.
Other seeds and mixed-speed cases continue with the agent-block metric comparison; 50-agent full-objective
experiments have not started.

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

[Case report](20270102/walking/REPORT.md) ·
[Animation GIF](20270102/walking/motion_20.gif) ·
[Animation MP4](20270102/walking/motion_20.mp4)

![Groups](20270102/walking/paths_20.png)

![Attraction distances](20270102/walking/attraction_distances.png)

## Comparisons in progress

All six matched 20-agent cases are tested at attraction weights 1 and 0.01.
Both initial batch parent processes exited with code 143 (SIGTERM). One case had
already completed; the other eleven have no solver termination result and are
recorded as interrupted, not as numerical failures. See `attempts.json`.
An exact quadratic subproblem and an agent-block trust metric are additional
same-objective comparisons. All outcomes, including interruptions and failures, are retained. The block-metric
cases use periodic accepted-state checkpoints. Continuation validates the original
fixture, targets, physical objective and fixed coordinates, and retains the original
gradient reference.
