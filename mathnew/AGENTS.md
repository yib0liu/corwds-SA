# Experiment output policy

- Keep only the final successful result for each requested experiment in `results/`, including its configuration, data, report, and requested plots or animations.
- Run intermediate attempts in a temporary directory. Remove failed attempts, smoke runs, diagnostics, and superseded outputs after use unless the user explicitly requests them.
- If an experiment has no successful result, report the failure honestly; do not relabel it as success or keep its intermediate output by default.
- Preserve the complete outcomes of a retained benchmark, including all requested cases and repeats. Do not discard failed cases from an aggregate to make it look successful.
- Preserve shared input fixtures needed to reproduce retained experiments. Keep recorded solver termination criteria unchanged.
- Use `tests/result_layout.py` for saved-run artifacts: core controls/settings in the run root, figures in `plots/`, physical-time media in `animations/`, validation in `checks/`, accepted-state data in `history/`, and logs in `logs/`.
- Retained random-case names use `<seed>_<mode>` in one directory level. Share original fixtures under the study's `inputs/<seed>/`. Keep intermediate continuation data as `history/stage_N_*`, with stage audits in `checks/stage_N_*`; retain final-run media rather than duplicate intermediate animations.
- Reports must distinguish fixed-weight direct solves from continuation. Report baseline time, all continuation stages, and their complete total; do not present only the final stage as the full optimization cost.

# Energy activation and feasibility

- Enable each maxstep/CCD check and its matching optimization feasibility check only when the corresponding energy has nonzero weight. Disabled wall or time-boundary energies must not leave their checks active.
- Speed is a soft penalty. Do not add a hard speed-limit rejection or speed CCD. Invalid inputs to an evaluated function still raise errors; never clamp or project them.
- Time-range barrier, its feasibility check, and its maxstep use the same immutable time nodes, including endpoints and the nodes of every enabled evaluator that passes g(t) to the spatial spline. Maxstep is continuous in the control-update fraction at those nodes. Do not impose additional between-node extrema constraints.

# Initialization and visualization

- Physical duration `t1` is a user-specified value in seconds, supplied explicitly through `--t1`. Only normalized time `tau=t/t1` has domain [0, 1]. Use the same duration for initialization, energy evaluation, reports, and animations.
- Generate spatial geometry independently of requested speed. Set initial speed using temporal controls only; never shrink spatial controls to match a speed regime. Keep only d0 fixed, with the last temporal control free.
- Every completed trajectory optimization experiment must save path plots and physical-time moving-dot animations using `tests/visualize_curves.py`. Reuse this module instead of writing another plotting implementation.
- Show full spatial curves separately from distance traveled during the time horizon. Label initial and optimized states explicitly; put initial speed profiles in their own figure.
- Static path plots show the full time horizon, without an intermediate-time position marker. Moving positions and the current physical time belong in animations.
- To render existing results without rerunning optimization, use `python -m mathnew.tests.visualize_curves RESULT_DIRECTORY` from `crowds-SA`. A parent directory renders all contained runs.
