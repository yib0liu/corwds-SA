> Configuration error: this historical run fixed d_last. The required model fixes only d0 and leaves d_last free. Retained as a record of the incorrect setup; see [validation record](../../docs/ENERGY_VALIDATION.md).

# Joint Newton: 100 agents

231.831 seconds; 1500 iterations; status: `max_iterations`; termination: `max_iterations`.

Final free-gradient L2 norm: 109331.2. Absolute convergence requires <= 1e-6. Other stop criteria retain their names.

Wall energy and wall CCD enabled: False. Time feasibility uses cubic extrema and time maxstep; time energy uses 65 sampled barriers. The objective contains squared chord length, target, speed, lower and upper time barriers. Weights are [1,10,1,1], with one weight shared by both time barriers. Spatial P0 and temporal d0/dlast are fixed. Solver settings and all accepted iterates are saved in results.json. Timing includes the joint solve only.

Initialization wall legality uses 65 spatial samples per agent; it is not a whole-curve certificate. No agent-agent collision term is included.

![Initialization](initialization.png)

![Initial and final paths](paths.png)

## Boundary audit

The final map passes the strict continuous check. Its smallest upper gap is 1.64663204946235985915e-18; max_time rounds to 1.0 in float. Agent index 50 approaches this boundary between energy samples, at t=1.32685426 s. There were 60,971 time-domain rejections and zero wall rejections. The last accepted steps were approximately 9.46e-14. The run did not converge.

See [final audit](final_audit.json) and [energy validation record](../../docs/ENERGY_VALIDATION.md). This failed requested case is retained with its complete history.
