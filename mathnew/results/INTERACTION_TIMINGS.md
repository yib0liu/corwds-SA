# Interaction optimization timings

Times below are measured optimization time, not animation duration. The physical trajectory horizon is 40 seconds. Each solve used one compute thread; multiple experiments ran concurrently. Rendering and offline validation are excluded.

**The complete-objective results use attraction continuation:** first solve the collision baseline, then attraction weights `0.0001 → 0.001 → 0.01`. The attraction column includes all three stages, not just the final solve. Fixed `w=0.01` direct optimization previously converged in 4/6 of the matched 20-agent cases within 4000 proposals; staged 6/6 is a different result.

| Agents | Collision time range | Attraction stages time range | Complete time range | Complete median |
|---|---:|---:|---:|---:|
| 20 | 1.58–4.73 min | 3.37–26.50 min | 5.31–31.23 min | 19.92 min |
| 50 | 13.02–37.34 min | 21.15–105.62 min | 34.17–132.88 min | 83.11 min |

## 20 agents

| Seed | Initialization | Collision min / steps | Attraction min / steps | Complete min / steps | Final stopping test | Animation |
|---|---|---:|---:|---:|---|---|
| 20261231 | mixed | 4.73 / 586 | 26.50 / 2608 | 31.23 / 3194 | absolute | [MP4](attraction20_random_validation/20261231_mixed/animations/motion_20.mp4) |
| 20261231 | walking | 3.35 / 487 | 15.41 / 1796 | 18.76 / 2283 | absolute | [MP4](attraction20_random_validation/20261231_walking/animations/motion_20.mp4) |
| 20270101 | mixed | 3.34 / 460 | 17.75 / 1895 | 21.09 / 2355 | absolute | [MP4](attraction20_random_validation/20270101_mixed/animations/motion_20.mp4) |
| 20270101 | walking | 2.67 / 269 | 3.37 / 352 | 6.04 / 621 | absolute | [MP4](attraction20_random_validation/20270101_walking/animations/motion_20.mp4) |
| 20270102 | mixed | 2.74 / 398 | 22.79 / 1685 | 25.52 / 2083 | absolute | [MP4](attraction20_random_validation/20270102_mixed/animations/motion_20.mp4) |
| 20270102 | walking | 1.58 / 258 | 3.74 / 392 | 5.31 / 650 | absolute | [MP4](attraction20_random_validation/20270102_walking/animations/motion_20.mp4) |

[Collision report](pair20_random_validation/REPORT.md) · [Complete-objective report](attraction20_random_validation/REPORT.md)

## 50 agents

| Seed | Initialization | Collision min / steps | Attraction min / steps | Complete min / steps | Final stopping test | Animation |
|---|---|---:|---:|---:|---|---|
| 20261231 | mixed | 27.27 / 1497 | 105.62 / 5444 | 132.88 / 6941 | relative | [MP4](attraction50_random_validation/20261231_mixed/animations/motion_50.mp4) |
| 20261231 | walking | 13.02 / 974 | 21.15 / 962 | 34.17 / 1936 | absolute | [MP4](attraction50_random_validation/20261231_walking/animations/motion_50.mp4) |
| 20270101 | mixed | 20.77 / 1173 | 78.82 / 3974 | 99.59 / 5147 | relative | [MP4](attraction50_random_validation/20270101_mixed/animations/motion_50.mp4) |
| 20270101 | walking | 14.66 / 670 | 26.88 / 1265 | 41.54 / 1935 | absolute | [MP4](attraction50_random_validation/20270101_walking/animations/motion_50.mp4) |
| 20270102 | mixed | 18.24 / 799 | 99.73 / 5278 | 117.98 / 6077 | absolute | [MP4](attraction50_random_validation/20270102_mixed/animations/motion_50.mp4) |
| 20270102 | walking | 37.34 / 2314 | 29.29 / 1441 | 66.63 / 3755 | absolute | [MP4](attraction50_random_validation/20270102_walking/animations/motion_50.mp4) |

[Collision report](pair50_random_validation/REPORT.md) · [Complete-objective report](attraction50_random_validation/REPORT.md)

All step counts are accepted updates. Original stopping criteria: free-gradient L2 <= 1e-6, or relative gradient <= 1e-10 against the original fixture reference for the current objective.

The 50-agent seed-20261231/mixed run had one process crash in the second attraction stage; replaying that entire stage from the same input converged. The table includes the successful replay. The failed attempt had at least 636.54 seconds of recorded time, which is additional to the table. Other failed and auxiliary solver comparisons are recorded in [attempts.json](attraction_validation/attempts.json), and are not included in selected-pipeline timings.

These results establish convergence for the sampled objectives in these cases. They do not establish universal convergence or continuous-time speed/collision bounds. Full precision and individual attraction-stage times are in [interaction_timings.json](interaction_timings.json).
