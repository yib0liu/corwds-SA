# Experiment results

Start with [optimization times](INTERACTION_TIMINGS.md): per-case collision, attraction-stage and complete costs, with accepted-step counts. Physical trajectory duration is 40 s; optimization takes longer.

Current experiment: [7 → 15 temporal controls, 20/50/100 agents](time_controls_15/REPORT.md). Original initial motions are preserved by knot insertion.

| Experiment | Cases | Method | Report |
|---|---:|---|---|
| 20 agents, mutual collision | 6 | Selected full coupled solvers | [Results](pair20_random_validation/REPORT.md) |
| 20 agents, collision + attraction | 6 | Attraction weights 0.0001 → 0.001 → 0.01 | [Results and animations](attraction20_random_validation/REPORT.md) |
| 50 agents, mutual collision | 6 | Joint trust-region, agent-block scaling | [Results](pair50_random_validation/REPORT.md) |
| 50 agents, collision + attraction | 6 | Attraction weights 0.0001 → 0.001 → 0.01 | [Results and animations](attraction50_random_validation/REPORT.md) |

These are three random maps/seeds × mixed-speed/walking initializations at each size. All selected pipelines meet the recorded gradient criteria. The direct fixed-attraction-weight 20-agent comparison reached convergence in 4/6 cases within its budget; it is separate from the staged 6/6 result.

## Uniform run layout

```
<experiment>/
  REPORT.md                    # comparison, timing, links to each case
  summary.json
  inputs/<seed>/               # original fixtures and scene (shared)
  <seed>_<mixed-or-walking>/
    REPORT.md
    results.json               # objective, settings, times, solver history
    curves.npz                 # original and final controls, targets
    initialization.json
    initialization.npz
    reproduce_commands.json   # when available
    layout.json
    plots/                     # initialization, paths, speeds, energy curves
    animations/                # final comparison GIF / MP4
    checks/                    # energy and feasibility reports, anomaly evidence
    history/                   # accepted iterates and original commands
    logs/
```

Attraction runs retain intermediate numerical stages as `history/stage_0_*` and `history/stage_1_*`, with their checks under `checks/stage_*`. Intermediate duplicate animations, previews and completed-run checkpoints were removed. Final physical-time animations and original numerical controls remain. The 20-agent attraction study shares `pair20_random_validation/inputs/`.

## Validation and comparisons

- [Completion audit](attraction_validation/completion_audit.json): 12 full pipelines / 48 baseline-and-attraction stages, re-evaluated with the C++ backend.
- [Derivative and solver tests](attraction_validation/current_tests.json).
- [Earlier direct-weight comparisons and failures](attraction_validation/REPORT.md), with [complete attempt outcomes](attraction_validation/attempts.json).
- [50-agent solver/continuation comparisons](attraction50_solver_comparison/REPORT.md).
- [Earlier collision scale study](pair20_scale_study/REPORT.md).
- [Historical experiments and fixtures](HISTORY.md): wall, speed, range, length/target and initialization studies. Their recorded settings remain unchanged.

Convergence is for the sampled objective. Sampled feasibility does not certify motion between time nodes; speed is a soft penalty. The complete-objective reports retain observed between-node speed peaks and diagnostic anomalies.

## Reuse the workflow

From `crowds-SA`, in the project Python environment:

```bash
# Regenerate the final plots and animations without optimizing again:
python -m mathnew.tests.visualize_curves mathnew/results/attraction20_random_validation/20270101_walking

# Reorganize a saved run or a collection of runs (safe to repeat):
python -m mathnew.tests.result_layout mathnew/results/attraction20_random_validation

# Recheck all retained 20/50-agent pipelines:
python -m mathnew.tests.audit_interaction_validation
```

`bench_wall_newton.py` now finishes each run with this layout. Rendering and energy-audit scripts understand both organized and older flat outputs. Per-seed raw arrays and animations remain local; the reports and small aggregate records are versioned.
