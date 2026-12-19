# Experiment and utility scripts

These files are deliberately outside `mathnew/tests`: they create fixtures,
run the retained optimization study, and render its plots or animations.

The main workflow is:

```bash
python -m mathnew.scripts.bench_wall_newton --t1 40 --agents 100 --initialize-only
python -m mathnew.scripts.bench_group_windows \
  --output mathnew/results/group_windows_7_vs_15 \
  --work mathnew/.experiments/group_windows_7_vs_15
python -m mathnew.scripts.visualize_curves mathnew/results/run_directory
```

The retained `group_windows_7_vs_15` workflow uses only:

- `bench_group_windows.py`
- `bench_time_controls.py`
- `bench_wall_newton.py`
- `visualize_curves.py`
- `result_layout.py`
- `interaction_checkpoint.py`
- `audit_attraction_effect.py`

Older fixture builders, standalone benchmarks, symbolic plots, and historical
interaction runners are kept under `scripts/archive/` for reference and are
not part of the current workflow.
