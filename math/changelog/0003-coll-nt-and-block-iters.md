# 0003 — `coll_n_t` decoupled from `viz_n_t`; round-2 block Newton cap

Date: 2026-08-10

Two config-level changes. Neither touches the maths; both change how coarsely the collision
term is sampled and how long a round-2 block is allowed to run.

## (b) `coll_n_t`

### Problem

`t_coll` shared `viz_n_t` with the velocity/attraction grid:

```python
n_t = int(CONFIG["viz_n_t"])            # 40
self.t = torch.linspace(0.0, self.duration, n_t)        # [0, 30]-> dt = 0.77 s
self.t_coll = torch.linspace(0.0, self.coll_horizon, n_t)  # [0, 10]  -> dt = 0.256 s
```

`d(t)` between two agents is Lipschitz with constant `2·v_rel_max`, so a violation at `t*`
shows up at the nearest node as at most `d(t*) + v·Δt`. The "blind band" is therefore `v·Δt`:
violations shallower than that can sit between two nodes undetected.

Measured on `logs/opt5_new` (`checks/diag_coll_nt.py`): real `max|ṗ| = 1.5237` — the config
`v_max = 2.1` is a soft softplus box and is never reached.

| n_t | Δt | blind band `v·Δt` | guaranteed to detect `d_min <` |
|----:|---:|------------------:|------------------------------:|
| 40 | 0.2564 | 0.391 | 0.009← was |
| 54 | 0.1887 | 0.288 | 0.113 |
| **78** | 0.1299 | 0.198 | **0.202 = τ/2** ← minimum at the measured speed |
| **106** | 0.0952 | 0.145 | 0.255 ← minimum using the config bound 2.1 |
| **120** | 0.0840 | 0.128 | 0.272 ← chosen |

### What this does and does not fix

`checks/diag_coll_nt_sweep.py` sweeps `n_t` on the final `logs/opt5_new` trajectories:

```
   n_t      dt | detected |    d(11,63)    d(83,84)    d(29,56) | penalty/penalty@8000
    40  0.2564 |   51/51 |      0.2894      0.2126      0.2856 |  4.86e-07  1.11e-04  3.33e-04
   106  0.0952 |   51/51 |      0.0379      0.0668      0.0318 |  8.92e-04  5.87e-03  8.29e-01
   400  0.0251 |   51/51 |      0.0201      0.0120      0.0375 |  4.10e-03  3.73e-01  5.56e-01
  2000  0.0050 |   51/51 |      0.0037      0.0085      0.0298 |  1.86e-01  8.30e-01  9.71e-01
truth:  d(11,63)=0.0017  d(83,84)=0.0078  d(29,56)=0.0294
```

Two conclusions, one of which contradicts the first diagnosis written into
`logs/opt5_new/opt5_new_run_report.md` §2b:

1. **Detection was never the problem.** All 51 pairs already have a node with `d < τ` at
   `n_t = 40`. The loss was not blind to any of them.
2. **Magnitude is the problem, and refining the quadrature does not fix it.** At `n_t = 40`
   the sampled minimum for pair (11,63) is 0.2894 instead of 0.0017, so the penalty is
   `4.86e-07` of its true value. Even at `n_t = 2000` only 18.6% is recovered, because with
   the current barrier (`clog(d², τ²)`, singular at `d = 0`) the integrand is a near-delta
   spike in `t`.

So `coll_n_t: 120` is the right sampling floor to make a *veto* reliable, but it is not by
itself a fix for the51 collisions. That requires the barrier to become singular at contact
instead of at `d = 0` — tracked as **OPEN-2** in `OPEN-ITEMS.md`. With that change one node
inside the forbidden set is already `1e9`, which no quadrature can average away, and `n_t`
only has to satisfy the Lipschitz bound above.

### Change

- `optimizer5.py`: `self.t_coll` now uses `CONFIG.get("coll_n_t", viz_n_t)`.
- `config.yml`: `coll_n_t: 120`.
- `optimizer.py` / `optimizer4.py` left alone; they keep sharing `viz_n_t`.

### Cost

The collision term is `O(pairs × n_t)`, so 40 → 120 makes it 3× more expensive, and
collision already dominates assembly (`value+gradient+hessian` = 82% of wall in
`logs/opt5_ccd`). This is what promotes the COO Hessian and the local-basis rework from
"optimisation" to "required".

## (c) round-2 block Newton cap

### Problem

```python
newton_opts["max_iterations"] = final_max_it   # CONFIG["max_iterations"] = 2000
```

`max_iterations` is the Newton iteration cap **per block subproblem**; it is not the number
of joint rounds (that is `joint_sweeps`). With `allow_out_of_iterations: True`, hitting it is
not an error, the block just stops.

2000 did not buy convergence. `logs/opt5_ccd` blk3 (34 agents) ran the full 2000 iterations,
took **1280 s of the 1527 s wall (84%)**, and finished at **‖∇‖ = 518** against a tolerance of
1e-6. It was oscillating, not converging: at iteration 376, `‖Δx‖ = 13.7`, the trial step gave
`ΔE = 4.7e7`, and α was cut to 0.125.

### Change

- `optimizer5.py`: `newton_opts["max_iterations"] = CONFIG.get("joint_sub_iters", opt2_sub_iters)`;
  removed the now-unused `final_max_it`.
- `config.yml`: `joint_sub_iters: 200`.

### Why this is still correct

Inexact block coordinate descent — solving each block to moderate accuracy — does not change
the convergence order, it only needs more sweeps. `200 × joint_sweeps=3` is the same budget as
`2000 × 1` but revisits each block after its neighbours have moved, which is precisely what
recovers the cross-block coupling that a single sweep discards.

blk3 hitting the cap remains a warning sign in its own right (congested cell, and plausibly
the barrier problem in OPEN-2 bouncing it off the dead zone). Re-check after OPEN-2.

## Verification

Config-only; no equivalence test applies. Both values change results by design, so the
previous bit-identity baselines (`after solo: E=2.659516e+02`) no longer hold — that
baseline is only valid at `coll_n_t = 40`.

Not yet re-run end to end.

## Commit message

```
fix(config): give collision its own time resolution; cap round-2 block iterations

t_coll shared viz_n_t=40, i.e. dt=0.256s on [0,10]. Between two nodes the pair
distance can move by v*dt, so with the measured max|p'|=1.524 the blind band was
0.391 against coll_tau=0.4: essentially no penetration depth was guaranteed to be
detected. Add coll_n_t (120: blind band 0.128, guarantees detection of anything
deeper than 0.272 from tau; the floor is 78 at the measured speed, 106 using the
config bound v_max=2.1) and stop sharing viz_n_t.

Note this alone does not fix the 51 colliding pairs in logs/opt5_new. Detection was
never the issue - all 51 already have a node with d<tau at n_t=40. The issue is
that clog(d^2, tau^2) is singular at d=0, so its peak is a near-delta in t and the
quadrature underestimates it by up to 6 orders of magnitude; even n_t=2000 recovers
only 18.6%. The barrier has to become singular at contact instead. Tracked as OPEN-2 in
changelog/OPEN-ITEMS.md.

Also move the round-2 block Newton cap off CONFIG["max_iterations"] (2000) onto a
new joint_sub_iters (200). max_iterations is a per-block cap, not a joint round
count, and 2000 bought nothing: logs/opt5_ccd blk3 spent 1280s of a 1527s run to
finish at grad norm 518 against a 1e-6 tolerance, oscillating rather than
converging. Inexact BCD keeps its convergence order with a moderate cap and simply
needs more sweeps.
```
