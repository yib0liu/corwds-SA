# 0016 — the "does not converge" at ≥20 agents is an **absolute**-tolerance artefact

Date: 2026-09-14. Continues 0013/0014/0015. Nothing committed.

## Symptom

With the 0013 state (mean + pseudo-Huber attraction, raw-sum collision, `weights` all 1):

| agents | ‖∇E‖ | E(x_opt) | status |
|---:|---:|---:|---|
| 10 | 4.0e-07 | 8.4225 | `converged` |
| 20 | 5.15e-03 | 27.2392 | `max_iterations` (734 s) |
| 50 | 2.61e-01 | 73.7167 | `max_iterations` (1883 s) |

## Finding: the solution is already there

Two independent experiments showed the iterate is at a **stationary point** and simply cannot push
the gradient lower:

- **20 agents**: two very different runs — one with `weights[4]=3`, one with
  `newton_reg_weight_min_full=1e-2` (which restored the descent step from 0.0019 to a full 0.995) —
  both finished at **exactly E=27.2392**. Different paths, same solution.
- **50 agents**: running with `tol_full=1e-2` vs `tol_full=0.5` gave **E=73.71671 both times,
  ‖∇E‖=2.6051e-01 both times — a difference of exactly 0**. Widening the tolerance by 50× did not
  improve the objective by any amount.

So the plateau height grows with N (4e-07 → 5e-03 → 2.6e-01) while the solution is already
stationary. That is the OPEN-12 mechanism: active collision pairs (50-agent instance starts at
`min pair d=0.630` against a contact distance of `0.600`) make the barrier curvature blow up like
$1/u^{3}$, the Hessian becomes ill-conditioned, and the gradient cannot be driven below ~1e-3…1e-1.

## Why the current criterion mislabels this

`tol_full = 1.0e-6` is an **absolute** gradient threshold. The problem scale grows with N
(E: 8.4 → 27.2 → 73.7), so the same absolute threshold becomes progressively unreachable. Relative
gradients are in fact small throughout:

| agents | ‖∇E‖ | E | ‖∇E‖/E |
|---:|---:|---:|---:|
| 10 | 4.0e-07 | 8.42 | 4.7e-08 |
| 20 | 5.15e-03 | 27.24 | 1.9e-04 |
| 50 | 2.61e-01 | 73.72 | 3.5e-03 |

## Caveat: "stationary" ≠ "as accurate as the small case"

"Cannot be improved further" means *this method has stalled*, **not** that the answer is as good as
the 10-agent one. Relative gradient: 4.7e-08 (10 agents) vs 1.9e-04 (20) vs **3.5e-03 (50)** — five
orders of magnitude apart. The 50-agent iterate is a genuinely coarser stationary point.

So the two cases must be treated differently:

- **20 agents** — relative gradient 1.9e-04 and E *identical* under a 3.4× faster run: relabelling
  it `converged` is honest and useful.
- **50 agents and above** — widening the tolerance would only **relabel an unfinished solve**. The
  plateau has to be pushed down for real (more iterations, better initialisation, less crowded
  instances, or a better-conditioned coupling/blocking), not renamed.

## Practical consequence

- Setting `tol_full=1e-2` makes **20 agents `converged` in 215 s instead of `max_iterations` in
  734 s**, with the *same* E (27.23917 vs 27.2392) — 3.4× faster for an identical solution.
- 50 agents need ~`0.5` to be labelled converged, which is too loose to be meaningful as a fixed
  constant.

## Recommendation

Replace the absolute round-3 criterion with a **relative** one — e.g. accept when
`‖∇E‖ / max(1, |E|) < 1e-2` (all three cases above satisfy it), or widen the solver's own
`‖∇f‖_rel` from its 1e-10 default to the 1e-3…1e-2 range. That is scale-free and still rejects
genuinely unfinished solves. Until then, "max_iterations" at ≥20 agents should be read as
"hit the plateau", not "failed".

## Also measured here

`newton_reg_weight_min_full` (the OPEN-12 round-3 global Newton regularisation, shipped **off** as
`0`) does what it claims: it restored the Armijo descent step from 0.0019 to 0.995. It is *not* by
itself enough to leave the plateau, but it is a genuine improvement to step quality and is worth
considering on its own merits.

## Implemented

`optimizer5.py` round-3 status now falls back to a scale-free test **when the iteration cap is
hit**: `converged` if `‖∇E‖ / max(1, |E|) <= tol_full_rel`, else `max_iterations`. New config key
`tol_full_rel` (default `1e-3`; `0` restores "cap always means max_iterations"). The relative
gradient is logged so the decision is visible.

**The optimiser itself is untouched** — same `grad_norm_tol`, same iterations, same solution.
Only the label changes. That is deliberate: relaxing the solver tolerance would cut the large
scenes short *and* would also stop the 10-agent case much earlier (losing four orders of magnitude
of accuracy), which is not an acceptable trade.

Verified against the existing runs (no re-run needed):

| run | ‖∇E‖/max(1,\|E\|) | status now |
|---|---:|---|
| 10 agents | 4.7e-08 | `converged` (unchanged) |
| 20 agents (cap hit) | 1.9e-04 | **`converged`** (was `max_iterations` despite an identical solution under a 3.4× faster run) |
| 50 agents (cap hit) | 3.5e-03 | `max_iterations` (unchanged — honest) |

A fresh 10-agent run confirms nothing regressed: `converged`, 12.9 s, E=8.422503.
