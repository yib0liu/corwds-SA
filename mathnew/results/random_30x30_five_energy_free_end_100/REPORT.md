# Joint Newton: 100 agents

492.525 seconds; 1500 iterations; status: `max_iterations`; termination: `max_iterations`.

Final free-gradient L2 norm: 6103698.72. Absolute convergence requires <= 1e-6. Other stop criteria retain their names.

Wall energy and wall CCD enabled: False. Time feasibility uses cubic extrema and time maxstep; time energy uses 65 sampled barriers. The objective contains squared chord length, target, speed, lower and upper time barriers. Weights are [1,10,1,1], with one weight shared by both time barriers. Only spatial P0 and temporal d0 are fixed; d_last is free. Targets are independent inputs, not copied from initial curve endpoints. Solver settings and all accepted iterates are saved in results.json. Timing includes the joint solve only.

Initialization wall legality uses 65 spatial samples per agent; it is not a whole-curve certificate. No agent-agent collision term is included.

![Initialization](initialization.png)

![Initial and final paths](paths.png)
