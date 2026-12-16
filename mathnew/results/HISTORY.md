# Earlier experiment results

| Directory | Result |
|---|---|
| `random_maps_wall_10_20_seed_validation` | Two new random maps/seeds × 10/20 agents: all four first attempts meet gradient stopping criteria; seven-term activation and original wall-sample audits pass |
| `map2_wall_100_seed_20261214` | Previous Map2 layout, all 100 direct paths blocked: mixed/walking runs both converge; wall acceptance uses the optimizer's 65 spatial samples |
| `wall_speed_initialization_100` | Earlier sparse-obstacle layout: mixed-speed and walking initializations, four seeds, all eight 100-agent runs converge; weaker obstacle coverage than Map2 |
| `target_weight_comparison_100` | Same 100 agents: geometry-target weights 30/100, then temporal walking initialization at weight 100 |
| `reverse_soft_multiseed_100` | Six energies: three new random 100-agent initializations, all reach relative-gradient tolerance |
| `reverse_soft_100` | Six energies: 100 agents, 40 seconds, backward-progress soft penalty |
| `t40_adaptive_range_ablation` | Current five-energy run, 100 agents, 40 seconds |
| `range_barrier_duration_100` | Current five-energy validation, 100 agents, 20 and 60 seconds |
| `circle_sdf_30x30` | Shared 30×30 scene and SDF plots |
| `independent_geometry_100`, `independent_geometry_100_t40`, `independent_geometry_100_t40_overspeed` | Initialization fixtures and their source chain |
| `endpoint_target_speed_ablation` | Historical two-second short-path runs, all six cases retained |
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

Earlier benchmarks retain the configurations recorded in their reports.
Relative-gradient termination remains distinguished from absolute-gradient convergence.
The room-wall results do not validate the newly documented circle-softmin field.

[Circle-softmin wall validation](wall_speed_initialization_100/REPORT.md): the
original seed and three additional seeds each use matched mixed-speed/walking
initializations with target weight 100, reverse weight 1000, physical duration
40 s, and wall energy/CCD enabled. Mixed-speed runs reach relative-gradient
tolerance in 527/557/501/504 steps; walking runs reach absolute-gradient
tolerance in 86/74/86/68 steps. Independent seven-term audits pass for all eight
runs. Initial wall activation involves 8/14/13/8 agents; all initial/final
4097-point wall diagnostics are positive. The lowest final gap is 0.00938047 m.
CCD operates on the configured 65 spatial samples; dense diagnostics do not
certify the whole curve. Each run includes plots and verified 40-second GIF/MP4.
Elapsed times were measured during concurrent experiments, not serial timing
comparisons. Multi-seed output remains local; no commit was made for this batch.

[Target weight and walking initialization](target_weight_comparison_100/REPORT.md):
weights 30 and 100 reach relative-gradient tolerance but retain waiting away from
the target. Keeping weight 100 and refitting only initial c_d to start at 1 m/s
reaches absolute-gradient tolerance in 114 steps and 71.370 s. Mean near-stationary
time away from the target falls from 13.196 s to zero under the report's sampled
diagnostic. All 100 final positions are within 0.166 m of their targets; this is
not exact arrival or constant-speed motion. Geometry, targets, solver settings
and energies are matched. Each run includes paths, animations and term audits.

[Three new random initializations](reverse_soft_multiseed_100/REPORT.md): seeds
20261214, 20261215 and 20261216 each contain 100 different agents and reach
relative-gradient tolerance in 588/375/563 steps and 199.714/102.377/190.969 s.
The six-energy configuration, physical duration (40 s) and solver tolerances
match `reverse_soft_100`; no wall or agent-agent collision term is enabled.
Each initialization has 10 stationary, 10 stop-go and 20 overspeed agents.
All three have independent term/gradient audits, continuous time-range checks,
path plots and 40-second animations. Maximum backward travel per agent is
2.163/3.115/1.303 mm; the dense-sampled speed peak across all runs is 2.000172 m/s.

[Backward-progress experiment](reverse_soft_100/REPORT.md): the same 100-agent
initialization reaches relative-gradient convergence in 456 steps and 146.932 s
with reverse weight 1000. Maximum backward travel per agent is 0.895 mm over
40 s; small residual reversals remain. The peak speed on 40,001 samples per
agent is 2.000175 m/s. Both speed and backward progress use soft penalties.

[Adaptive time-barrier benchmark](t40_adaptive_range_ablation/REPORT.md): only the
100-agent speed-enabled run is retained, with its configuration, controls, plots,
and 40-second animations. It reached relative-gradient tolerance in 952 steps
and 285.293 seconds; final time-map bounds passed the full-interval check.
Smaller and speed-disabled cases were removed at the user's request.

[100-agent duration validation](range_barrier_duration_100/REPORT.md): after the
40-second baseline, identical controls/targets/geometry were run at 20 and 60
seconds with the same weights and solver tolerances. The 20-second case reached
relative-gradient tolerance in 692 steps; the 60-second case reached absolute
gradient tolerance in 903 steps. All five terms were active in the initial or
final state of each case. Independent per-term integration/gradient audits,
continuous time-range checks, and physical-time animation checks passed.

Cleanup on 2026-12-14 removed two failed random-target runs, the superseded
fixed-65-point benchmark, and the obsolete small-scene initialization preview.
The 100-agent fixed-point failure at 1,500 iterations and its adaptive-integral
comparison remain in [comparison.json](t40_adaptive_range_ablation/comparison.json).
[Validation notes](../docs/ENERGY_VALIDATION.md) retain the failure conclusions.
Successful run data, plots, animations, and shared input fixtures are preserved.

## Initialization and visualization workflow

From `crowds-SA`, in the project Python environment:

```bash
python mathnew/tests/bench_wall_newton.py --t1 2 --initialize-only --without-wall \
  --agents 100 --path-length 8 16 --output mathnew/results/independent_geometry_100
python -m mathnew.tests.visualize_curves mathnew/results/endpoint_target_speed_ablation
```

The initializer generates spatial geometry first, then fits temporal controls to the requested speed profiles. `--path-length` sets the spatial longitudinal extent in meters; curved arc lengths are reported separately. Targets are the initial spatial endpoints. Static agents retain a full spatial curve and have constant temporal controls.

`--initial-peak-speeds` supplies ten peak speeds in m/s for newly generated
curves (first group stationary, last group stop-go). Each group contains ten
agents in a 100-agent run. `--overspeed-agents` also works without a fixture;
it refits selected moving agents after geometry generation. For a new 40-second
six-energy experiment:

```bash
python mathnew/tests/bench_wall_newton.py --t1 40 --agents 100 --without-wall \
  --initial-peak-speeds 0 0.0000005 0.025 0.09 0.09999995 0.1 0.10000005 0.2 0.6 0.3 \
  --overspeed-agents 20 --seed 20261214 --speed-weight 1 --reverse-weight 1000 \
  --max-iterations 4000 --output /tmp/reverse_seed_20261214
```

`--t1` explicitly sets the physical duration in seconds, for example `--t1 40`. Historical two-second runs retain their recorded duration. At fixed spatial and temporal controls, changing 2 to 40 leaves the normalized trajectory unchanged and divides physical velocity by 20. Loading `--fixture` preserves its controls; it recomputes physical speeds using the specified duration.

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

For a saved run, audit initial/final activation and the free-variable gradient
without solving again (including reverse and circle-softmin wall terms when enabled):

```bash
python -m mathnew.tests.audit_energy_activation mathnew/results/t40_adaptive_range_ablation/speed_1_100
```

`energy_activation_audit.json` separates all enabled weighted terms, including
the two continuous time barriers. Values and gradients are checked using
independent SciPy/NumPy evaluation against the C++ result. Wall runs additionally
record sampled and dense diagnostic clearances. Initial target energy
is zero when the target equals the initial spatial endpoint; its final value
records activation as the spatial controls move.

[Independent geometry, 100 agents](independent_geometry_100/REPORT.md) is an initialization-only fixture. Historical short-path benchmark results remain labeled as such in their reports.
