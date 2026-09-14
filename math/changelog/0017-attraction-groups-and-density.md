# 0017 — attraction group choice is *not* the problem; geometric density is

Date: 2026-09-14. Continues 0016. Nothing committed.

## 1. Are the attraction groups "reasonable"? (they are — and that was never the issue)

The right measure of "how far apart is this group *really*" is the distance **inside the attraction
time window on the initial trajectory** — not the start/goal separation, because attraction only
asks the pair to meet *midway*.

| instance | pair | distance in window (initial) | converged? |
|---|---|---:|---|
| a10 | (3,8) | 4.18 m | **yes, 13 s** |
| a10 | (1,2) | **11.00 m** | **yes, 13 s** |
| a20 | (2,17) | 1.03 m | yes, 215 s |
| a20 | (0,14) | 2.61 m | yes, 215 s |
| a50 | (8,34) | **1.22 m** | **no** |
| a50 | (0,1) | 1.97 m | no |
| a50 | (13,18) | 4.07 m | no |

The hypothesis "attraction is dragging far-apart agents together and that is why large scenes fail"
is **falsified**: the converging 10-agent case contains the single most demanding group of all
(11 m, i.e. ~10 m of pulling), while the non-converging 50-agent case has groups that are already
at or below σ=1.2 m. `agent_init.py` already picks groups by their closest approach along the path
(it prints `tightest at t=…`).

The 11 m group in a10 *is* expensive — it is a large part of that instance's `E(x₀)` — so swapping
it for a nearer pair may still be worth doing for speed, but it is not what decides convergence.

## 2. What actually blocks 50 agents: density

| | 10 agents | 20 agents | 50 agents |
|---|---:|---:|---:|
| collision pairs | 45 | 190 | **1225** |
| initial `min pair d` | ~1.00 | 0.816 | **0.627** (contact = 0.600) |

50 agents on `map2` (world_size 30) must cross, so a large number of collision pairs stay active
for the whole trajectory; the barrier curvature $\propto 1/u^{3}$ then destroys the Hessian
conditioning (the OPEN-12 mechanism) and the gradient stalls at 0.26.

## 3. Confirmation: loosening the geometry fixes it

Running the same 50-agent instance with `coll_tau: 0.3 → 0.2` (contact distance 0.6 → 0.4):

| 50 agents | `coll_tau=0.3` | `coll_tau=0.2` |
|---|---:|---:|
| ‖∇E‖ | 2.61e-01 | **4.58e-02** (5.7× lower) |
| ‖∇E‖/max(1,\|E\|) | 3.53e-03 | **6.22e-04** |
| status | `max_iterations` | **`converged`** |
| E(x_opt) | 73.7167 | 73.7057 |
| wall | 1883 s | 2640 s (slower) |

So the plateau is a **geometric** effect, not a tolerance, weight, or attraction-group effect. Note
the trade-off: loosening the geometry makes it converge but costs ~40 % more wall time.

## Consequences / options

- If the application can accept a smaller body radius (`coll_tau=0.2`), 50 agents converge today.
- Otherwise the same relief must come from the scene: a larger map, or fewer agents per map.
- Do **not** "fix" this by widening `tol_full` — that only relabels a stalled solve (see the caveat
  in 0016).
- `a50_attr_loose` (generated with `min_start_sep=2.0`) does **not** help: its `min pair d` came out
  at 0.6275, essentially the same as before. Start-point spacing cannot fix a mid-trajectory
  crowding problem.

## Runs

`logs/attr_ab/a50_tol` (τ=0.3), `logs/attr_ab/a50_tau02` (τ=0.2), `logs/attr_ab/a50_tol5`
(tolerance probe), plus `logs/attr_ab/{a10_reverted,a20_tol}` for the small cases.
