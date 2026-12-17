# Temporal-control refinement: 20, 50 and 100 agents

[Results, complete solve times and animations](COMPARISON.md)

These experiments increase the cubic temporal controls from 7 to 15 by knot
insertion. Initial g(t), its derivatives, physical positions and velocities are
preserved to floating-point accuracy. Spatial controls, targets and the fixed
P0/d0 remain unchanged; the final temporal control stays free. T = 40 seconds.

The 20- and 50-agent cases reuse seed 20270101/walking. The 100-agent case uses
the original feasible Map2 walking fixture. These are three different retained
fixtures, not nested subsets for a pure agent-count scaling benchmark.

Weights: squared length 1; geometry target 100; speed 1; lower/upper time barriers
1 each; backward progress 1000; wall 1; mutual collision 1. The collision solve
is followed by attraction weights 0.0001 → 0.001 → 0.01, using each result as the
next initial iterate. This is the earlier staged procedure, not a direct solve
with every final weight enabled from the start. All stage times must be counted.

The retained 20-agent baseline used polysolve; its attraction stages and the
50/100-agent runs use joint trust-region with the agent-block metric. Absolute
gradient tolerance is 1e-6, relative tolerance 1e-10 against the original input
for each objective, with a 4000-proposal/iteration budget per solver call.
Pair sampling stays at 1601 times; speed/wall sampling remains unchanged.

| Agents | Refined input checks | Live progress |
|---|---|---|
| 20 | [Knot-insertion verification](inputs/n20/refined_15.json) | [Stages](n20_progress.json) |
| 50 | [Knot-insertion verification](inputs/n50/refined_15.json) | [Stages](n50_progress.json) |
| 100 | [Knot-insertion verification](inputs/n100/refined_15.json) | [Stages](n100_progress.json) |

Runs execute concurrently, one compute thread per process. Final path plots and
40-second moving-dot animations use the existing visualization workflow.
Intermediate solver logs and accepted-state checkpoints are under
`mathnew/.experiments/time_controls_15/nN_walking/` while running.
