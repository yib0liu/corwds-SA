# 7 versus 15 temporal controls

T = 40 s; walking fixtures. All current stages use 15 temporal controls.
The requested pipeline is collision followed by attraction weights 0.0001 → 0.001 → 0.01. Timings include every solve stage and exclude rendering. Historical timings are separate runs, not repeated timing trials.

| Agents | Complete pipeline | 15 controls: seconds / accepted steps | 7 controls: seconds / accepted steps | Final free gradient | Output |
|---|---|---:|---:|---:|---|
| 20 | converged | 523.013 / 1125 | 362.487 / 621 | 8.620e-07 | [Report](n20_walking/REPORT.md), [MP4](n20_walking/animations/motion_20.mp4), [paths](n20_walking/plots/paths_20.png) |
| 50 | running | Pending or incomplete; see stage records | 2492.646 / 1935 | — | [Progress](n50_progress.json) |
| 100 | running | Pending or incomplete; see stage records | No complete matched run | — | [Progress](n100_progress.json) |

Absolute gradient tolerance: 1e-6; relative tolerance: 1e-10. Final temporal controls remain free. Initial geometry, targets, g(t), positions and velocities were preserved by knot insertion.

The three sizes use different fixtures. These results do not isolate agent count as the only source of runtime differences.

[Configuration and input verification](REPORT.md) · [Machine-readable results](comparison.json)
