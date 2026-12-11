# Retained experiment results

| Directory | Result |
|---|---|
| `energy_slices` | Energy and derivative illustrations |
| `newton_cpp_comparison_squared` | Squared-length and target comparison |
| `newton_cpp_spiral_smooth_0p001` | Smoothed-length spiral comparison |
| `joint_newton_polysolve_cpp_squared_new` | New C++ joint solve, 100 and 1,000 agents |
| `joint_newton_polysolve_cpp/old_1000` | Old C++ joint solve, 1,000 agents |
| `three_energy_cpp` | Original three-energy comparison, 1 and 100 agents |
| `time_range_cpp_optimized` | Optimized range-barrier runs, 10, 50 and 100 agents |
| `time_range_zero_margin_100` | Range barrier without epsilon, 100 agents |
| `wall_newton_100` | Original room-wall experiments, 100 agents |
| `stress_newton_cpp/fixtures.npz` | Shared initialization data for retained joint benchmarks |

These are historical results under the configurations recorded in their reports.
Relative-gradient termination remains distinguished from absolute-gradient convergence.
The room-wall results do not validate the newly documented circle-softmin field.

[40-second overspeed benchmark](t40_overspeed_ablation/REPORT.md): paired four-/five-energy
joint solves for 10, 50 and 100 agents, using the same saved initialization at each size.
All four-energy cases and the 10-agent five-energy case converged; the 50- and
100-agent five-energy cases reached 1,500 iterations without convergence.
All six cases retain their controls, solver histories, plots and animations.

## Initialization and visualization workflow

From `crowds-SA`, in the project Python environment:

```bash
python mathnew/tests/bench_wall_newton.py --t1 2 --initialize-only --without-wall \
  --agents 100 --path-length 8 16 --output mathnew/results/independent_geometry_100
python -m mathnew.tests.visualize_curves mathnew/results/endpoint_target_speed_ablation
```

The initializer generates spatial geometry first, then fits temporal controls to the requested speed profiles. `--path-length` sets the spatial longitudinal extent in meters; curved arc lengths are reported separately. Targets are the initial spatial endpoints. Static agents retain a full spatial curve and have constant temporal controls.

`--t1` explicitly sets the physical duration in seconds, for example `--t1 40`. The example above uses the historical 2-second duration. At fixed spatial and temporal controls, changing 2 to 40 leaves the normalized trajectory unchanged and divides physical velocity by 20. Loading `--fixture` preserves its controls; it recomputes physical speeds using the specified duration.

To add 20 overspeed examples at 40 seconds while keeping existing spatial curves and stopped agents:

```bash
python mathnew/tests/bench_wall_newton.py --t1 40 --initialize-only --without-wall \
  --agents 100 --fixture mathnew/results/independent_geometry_100_t40/initialization.npz \
  --overspeed-agents 20 --output mathnew/results/independent_geometry_100_t40_overspeed
```

This refits only selected temporal controls to early 3 m/s and late 4 m/s peaks. The saved initialization records changed agent indices and sampled speed-energy activation. It raises an error if a requested peak cannot be achieved by the temporal template. Animation playback retains the physical duration at 10 fps by default.

`bench_wall_newton.py` automatically saves plots and GIF/MP4 animations after a run. `visualize_curves` regenerates them from saved controls without solving again:

- `initialization.png`: full initial spatial curves, start dots, and target crosses.
- `initial_speeds.png`: initial speed profiles grouped by regime.
- `paths_N.png`: initial/optimized paths over the full physical time horizon, with full spatial curves dashed in gray; no intermediate-time position dots.
- `motion_N.gif`, `motion_N.mp4`: dots moving according to physical time; red means overspeed.
- `speed_N.png`: maximum speed over agents, before/after optimization.

[Independent geometry, 100 agents](independent_geometry_100/REPORT.md) is an initialization-only fixture. Historical short-path benchmark results remain labeled as such in their reports.
