# Tests

Run from `crowds-SA` in the project Python environment:

```bash
python -m unittest discover -s mathnew/tests -p 'test_*.py'
```

`test_*.py` checks current Python/C++ formulas against SciPy, SymPy, autograd,
finite differences, and geometric identities. The tests are grouped by scope:

| Directory | Contents |
|---|---|
| `energy/` | Energy values, gradients, Hessians, symbolic checks, and backend comparisons |
| `local/` | Basis, spline, SDF, reparameterization, time-domain, and visualization unit tests |
| `solver/` | Newton/trust-region, checkpoint, result-layout, and solver-interface tests |

The scripts that create fixtures, run large agent experiments, audit saved runs,
benchmark backends, and render figures live in `mathnew/scripts/`. They are
experiment tools, not unit tests.

Basis plots are opt-in; unit-test discovery writes no basis images:

```bash
python -m mathnew.tests.local.test_bspline --plot /tmp/bspline_basis.png
```

For experiment commands, see [`mathnew/scripts/README.md`](../scripts/README.md).

Use temporary paths for intermediate benchmark JSON and plots. Final requested
experiment data and visualizations belong in `mathnew/results/`.

Cleanup removed the early supplied-parameter timing script, the legacy softplus
energy derivative timing script, two legacy-only comparison test modules, and
their obsolete output artifacts. Current numerical reference tests and the
configurable backend comparison tools remain.
