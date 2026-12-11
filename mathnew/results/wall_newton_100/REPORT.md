# Wall collision: joint Newton verification

Verification: 70 unit/regression tests passed, including SymPy derivatives,
independent Torch autograd gradient/Hessian, SciPy continuous extrema, and
a collision hidden between 65 sample nodes with a verified safe CCD step.

100 independently randomized agents per scene; C++ analytic energy/gradient/Hessian, one global sparse Newton system.

Spatial controls: 15, order 5. Temporal controls: 7, order 4. Radius: 0.12 m. Wall activation gap: 0.25 m; 129 spatial samples. Existing length/target/speed/time-barrier weights: 1/10/1/1; wall weight: 1.

All curve spans and control-update paths are checked by polynomial extrema. Final clearance is independently audited with SciPy PPoly roots. 20% of soft targets deliberately conflict with the wall clearance. Initial curves are strictly feasible.

| Scene | Seconds | Newton steps | Termination | Gradient norm | Minimum wall surface gap (m) |
|---|---:|---:|---|---:|---:|
| room | 2.276 | 15 | gradient_tolerance | 6.89e-08 | 0.000351913 |
| narrow_corridor | 12.714 | 61 | gradient_tolerance | 5.43e-07 | 0.000351913 |
| chamfered_room | 2.887 | 16 | gradient_tolerance | 8.51e-07 | 0.000351915 |

![Initial and optimized paths](paths.png)

The current wall geometry is an intersection of inward halfspaces (convex polygon rooms/corridors). Agent–agent collision and isolated finite wall segments are outside this implementation. The wall barrier is integrated over the full spatial curve, independent of the time map. CCD covers the full spatial curve and therefore every valid time reparameterization.

PolySolve performs invalid-value backtracking before its max-step hook. Consequently a full-step result of 1 at that hook can follow earlier rejected trial states; it does not mean all proposed Newton steps were safe. CCD tests additionally exercise unsafe proposals and verify a reduced safe fraction. This is a floating-point polynomial-extrema check, not an interval-arithmetic certificate.

Absolute gradient tolerance is 1e-6; relative gradient tolerance is 1e-10. Existing solver configuration is unchanged.
