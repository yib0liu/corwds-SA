# Independent spatial and temporal initialization: 100 agents

Sampled full spatial lengths: 9.098–17.874 m. Geometry is generated before setting speed. Only temporal controls are adjusted to set speed; targets equal the initial spatial endpoints. Spatial P0 and temporal d0 are fixed; d_last is free.

Continuous time-map range: [0.005, 0.919705228] within (0, 1). Minimum wall clearance after agent radius: 0.010047316 m at 65 spatial samples. This is a sampled wall check, not a continuous collision certificate.

Speed profiles include stationary, near-zero, below/at/above limit, severe overspeed, and stop-go. Dense sampled maximum speed: 12 m/s. Stop-go uses a constant first time-spline interval. The speed fit uses 2001 time samples.

Initialization only: no optimization has been run on this fixture.

![Full spatial curves](initialization.png)

![Initial speed profiles](initial_speeds.png)

![Physical-time animation](motion_100.gif)

[MP4](motion_100.mp4)
