# Tests and experiment tools

Run from `crowds-SA` in the project Python environment:

```bash
python -m unittest discover -s mathnew/tests -p 'test_*.py'
```

`test_*.py` checks current Python/C++ formulas against SciPy, SymPy, autograd,
finite differences, and geometric identities. Keep coverage of knot joins,
stops, invalid domains, narrow barrier gaps, feasibility checks, and initialization.

| Tools | Purpose |
|---|---|
| `bench_wall_newton.py` | Current initialization and joint optimization workflow |
| `visualize_curves.py`, `audit_energy_activation.py` | Render and audit saved runs |
| `bench_basis_four_backends.py`, `bench_control_derivatives.py`, `bench_energy_four_backends.py` | Basis, curve, and energy comparisons; use the matching `*_cpp_bench.cpp` adapters |
| `compare_newton_cpp.py`, `compare_speed_newton_cpp.py`, `stress_newton_cpp.py` | Reproduce retained historical comparisons |
| `plot_circle_sdf.py`, `plot_energy_slices.py`, `plot_speed_penalties.py` | Scene and energy illustrations |

Basis plots are opt-in; unit-test discovery writes no basis images:

```bash
python -m mathnew.tests.test_bspline --plot /tmp/bspline_basis.png
```

Use temporary paths for intermediate benchmark JSON and plots. Final requested
experiment data and visualizations belong in `mathnew/results/`.

Cleanup removed the early supplied-parameter timing script, the legacy softplus
energy derivative timing script, two legacy-only comparison test modules, and
their obsolete output artifacts. Current numerical reference tests and the
configurable backend comparison tools remain.
