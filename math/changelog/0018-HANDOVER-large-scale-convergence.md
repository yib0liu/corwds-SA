# 0018 — HANDOVER: large-scale convergence is blocked by collision density (NOT tolerance, NOT attraction)

Date: 2026-09-14. **Nothing is committed.** All code changes live in the dirty worktree at
`/jizhi/jizhi2/worker/trainer/repo/corwds-SA`. A clean reference copy of the last commit
(`e3647f2`, 2026-09-09 "wip", which is also `HEAD`) is checked out via `git worktree` at
`/jizhi/jizhi2/worker/trainer/repo/corwds-SA-base`.

This document is the single entry point for whoever picks this up. It states what the current code
is, what was measured, which hypotheses were **falsified**, and what the remaining problem is.

---

## 0. TL;DR

1. **Attraction was fixed and it works.** Mean form + pseudo-Huber together turn the 10-agent case
   from "298 s, never converges" into "**13 s, converged**". The two halves are a package — each
   one *alone* is ~3× *slower* than doing nothing.
2. **The remaining blocker at ≥50 agents is geometric density**, i.e. too many simultaneously
   active collision barriers making the Hessian ill-conditioned (the OPEN-12 mechanism).
3. **Falsified hypotheses** (do not retry these): collision mean-form normalisation; raising
   `weights[4]`; blaming the attraction group choice; increasing start-point spacing.
4. **The user's explicit constraint: do NOT fix this by widening the tolerance.** A relative
   *reporting* fallback (`tol_full_rel`, added 0016) existed but only changed the label, never the solve; **removed 2026-09-14**.
5. Remaining open: 100 agents still plateaus (rel 1.6e-02) even with a looser body radius.

---

## 1. Current state of the code (what is actually in the tree)

| # | change | state | changelog |
|---|---|---|---|
| 0011 | collision (idx 4): `clog` → **official IPC barrier** `b(u) = -((u/x0)-1)²·ln(u/x0)`, `u = d-2τ` | **in** | 0011 |
| 0012 | B1 `v_scale` removed (it was a redundant DOF, shipped at 1.0) | **in** | 0012 |
| 0013 | attraction (idx 5): **mean form + pseudo-Huber** | **in** | 0013 |
| 0014 | collision mean-form normalisation | **tried, REVERTED** | 0014 |
| 0016 | `tol_full_rel` relative *reporting* fallback for round 3 | **removed 2026-09-14** | 0016 |
| 0017 | attraction-group / density diagnosis | analysis only | 0017 |

Both backends (`grad_hess.py` and `cpp/grad_hess_core.cpp`) are in lock-step; the C++ extension is
rebuilt; `checks/test_deriv_terms.py` reports **8/8 ALL OK** (analytic vs autograd vs cpp).

### 1.1 Attraction, as it stands now

$$
E_{\rm attr}=\frac{1}{G}\sum_{\rm groups}\sum_{k<l}\sum_i \frac{w_i}{\sum_j w_j}\,
h_{\rm attr}\big(d^2_{kl}(t_i),\sigma\big),
\qquad
h_{\rm attr}=\sigma^2\Big(\sqrt{1+e^2/\sigma^2}-1\Big),\quad e=\max(d-\sigma,0)
$$

with $\sigma =$ `attr_sigma` $= 1.2$. Two independent properties, **both needed**:

* **mean form** — divide by $\sum_i w_i$ (window length) and by $G$ (number of groups), so the term
  does not grow with the window or the number of groups;
* **pseudo-Huber** — $\partial h/\partial d = e/\sqrt{1+e^2/\sigma^2} \to \sigma$, i.e. the pull is
  **bounded**, instead of the old softplus form whose gradient grew like $2d$ without bound.

`pair_beta` is **unused** by this form (its width *is* $\sigma$); it survives only so the config and
call sites did not have to change.

Exact $q=d^2$ derivatives (`dh_attr_dd2` / `d2h_attr_dd2`, with $s=1+e^2/\sigma^2$):

$$
\frac{\partial h}{\partial q}=\frac{e/\sqrt s}{2d},\qquad
\frac{\partial^2 h}{\partial q^2}=\frac{1}{4q\,s^{3/2}}-\frac{e}{4d^3\sqrt s},
$$

both exactly 0 for $d\le\sigma$ or $d=0$. Verified against autograd at **rel 2.6e-16**.

---

## 2. The measurements

### 2.1 Attraction is a package deal — do not adopt half of it

10 agents, `a10_map2_feas_b0.json`, `weights` all 1. The two "only half" rows were produced by
transplanting one half onto the **clean** `e3647f2` worktree:

| variant | wall | status |
|---|---:|---|
| reference `e3647f2` (softplus, raw sum) | 120.6 s | it=31 |
| **+ pseudo-Huber only** (still raw sum) | **321.2 s** | `max_iterations`, ‖∇E‖=1.4e-02 |
| **mean form only** (still softplus) | 362.8 s | `max_iterations`, ‖∇E‖=2.8e-02 |
| **mean + pseudo-Huber** (current) | **13.2 s** | **`converged`**, ‖∇E‖=9.6e-08 |

Roughly: the mean form removes ≈8×, pseudo-Huber removes ≈14× more at distance; only the product
(≈100×) puts attraction on the same scale as collision and the per-agent terms.

### 2.2 Scale sweep (current code, `weights` all 1)

Instances were regenerated with `agent_init.py` because the checked-in 20/50/100 payloads are
infeasible under the current `d_wall`/`coll_tau` (their start/goal sit inside obstacles, which
`repair` deliberately never moves).

| agents | instance | pairs | attr groups | `coll_tau` | ‖∇E‖ | E | rel = ‖∇E‖/max(1,E) | wall | round 3 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 10 | `a10_map2_feas_b0` | 45 | 2 | 0.3 | 9.6e-08 | 8.4225 | 4.7e-08 | **13.2 s** | **converged** |
| 20 | `a20_attr_gen` | 190 | 3 | 0.3 | 5.15e-03 | 27.2392 | 1.9e-04 | 734 s | max_iter (cap) |
| 50 | `a50_attr_gen` | 1225 | 5 | 0.3 | 2.61e-01 | 73.7167 | 3.5e-03 | 1883 s | max_iter |
| 50 | `a50_attr_gen` | 1225 | 5 | **0.2** | 6.0e-02 | 73.7042 | **6.2e-04** | 2640 s | **converged** |
| 100 | `a100_attr_gen` | 4950 | 10 | **0.2** | 1.40 | 147.142 | **1.6e-02** | 3582 s | max_iter |

Two things to read off this table:

* the plateau height **grows systematically with N** — 5e-08 → 2e-04 → 3.5e-03 → 1.6e-02;
* it **drops when the geometry is loosened** (50 agents, τ 0.3→0.2: 3.5e-03 → 6.2e-04, and it
  genuinely converges), which is the direct evidence that the cause is geometric.

### 2.3 The 20- and 50-agent iterates are genuinely stationary

* 20 agents: a run with `weights[4]=3` and a run with `newton_reg_weight_min_full=1e-2` — two
  completely different paths — both land on **E = 27.2392**.
* 50 agents: `tol_full=1e-2` and `tol_full=0.5` give **E = 73.71671 and ‖∇E‖ = 2.6051e-01 in both
  cases — a difference of exactly zero**. Widening the tolerance 50× improved the objective by
  nothing at all.

So the optimiser is *stuck*, not *unfinished-but-progressing*. Note this does **not** mean the
answer is as good as the 10-agent one: relative gradients differ by 5 orders of magnitude, so the
50-agent point is a genuinely coarser stationary point.

---

## 3. Falsified hypotheses — please do not repeat these

### 3.1 Normalising collision the same way as attraction (0014)

Dividing the collision term by $C(N,2)\cdot\sum w$ **broke a working case**: 10 agents went from
`converged` in 13.0 s to `max_iterations` in 386.1 s (identical E). At 20 agents it pushed the
tightest pair to `min_d = 0.601` against a contact distance of `0.600` — right onto the barrier
wall, where the curvature is extreme and the line search dies.

**Lesson: collision is a *hard barrier*, not a soft objective.** Its absolute weight encodes how
strongly separation is enforced and where inside the feasible set the optimum sits. Normalising it
does not break feasibility (it still diverges at contact, and CCD is an independent guard) but it
moves the solution onto the barrier edge and destroys convergence. **Reverted.**

### 3.2 Raising `weights[4]` (collision weight)

20 agents: `weights[4]` = 1 / 3 / 10 → ‖∇E‖ = 5.15e-03 / 4.78e-03 / **1.44e-02**. No improvement,
and 10 is clearly worse.

### 3.3 "Attraction is pulling far-apart agents together"

Measured on the **initial trajectory, inside each attraction time window** (the correct metric —
start/goal distance is misleading because attraction only asks the pair to meet midway):

| instance | pair | distance in window | converged? |
|---|---|---:|---|
| a10 | (3,8) | 4.18 m | **yes, 13 s** |
| a10 | (1,2) | **11.00 m** | **yes, 13 s** |
| a20 | (2,17) | 1.03 m | yes |
| a20 | (0,14) | 2.61 m | yes |
| a50 | (8,34) | **1.22 m** | **no** |
| a50 | (0,1) | 1.97 m | no |
| a50 | (13,18) | 4.07 m | no |

The converging 10-agent case contains the single most demanding group in the whole set (11 m of
pulling), while the failing 50-agent case has groups already at or below σ. `agent_init.py` already
selects groups by closest approach along the path (it prints `tightest at t=…`). **Group choice is
not what decides convergence.** (The 11 m group *is* expensive in `E(x₀)` — swapping it would buy
speed, not convergence.)

### 3.4 Increasing start-point spacing

`agent_init.py -n 50 --min_start_sep 2.0` → `a50_attr_loose.json` has `min pair d = 0.6275`, versus
0.6300 before. Crowding is a **mid-trajectory** property (paths must cross on a 30×30 map); start
spacing cannot fix it.

### 3.5 The IPC barrier is not a slowdown

Swapping the three C++ call sites back to `clog` and rebuilding: 7.80 s vs 7.10 s for IPC (10
agents, no attraction), with **bit-identical** E = 8.340466. IPC is, if anything, marginally
cheaper. Keep it.

---

## 4. The actual open problem

**Mechanism (OPEN-12).** `clog`/IPC curvature behaves like $1/u^{3}$ as the gap $u\to0$. In a dense
scene many pairs sit in the active band for the whole trajectory, so the Hessian condition number
grows with N and Newton steps stop making progress. Evidence:

| | 10 | 20 | 50 |
|---|---:|---:|---:|
| collision pairs | 45 | 190 | 1225 |
| initial `min pair d` (contact = 0.600) | ~1.00 | 0.816 | **0.627** |

**What is known to move the needle:** loosening the geometry (`coll_tau` 0.3 → 0.2 makes 50 agents
converge for real). That is a *model* change, not an algorithmic fix, and it did **not** rescue 100
agents (rel 1.6e-02).

**Explicitly out of scope per the user: do not "solve" this by widening `tol_full`.** The former
`tol_full_rel` (default 1e-3, added 0016, **removed 2026-09-14**) only relabeled a capped run as `converged` when
`‖∇E‖/max(1,|E|) ≤ tol_full_rel`; the solver tolerance, iterations and solution are untouched. By
design 20 agents (1.9e-04) pass and 50 agents at τ=0.3 (3.5e-03) and 100 agents (1.6e-02) do not.

### Directions that have *not* been tried yet

1. **Barrier conditioning / continuation.** Solve with a wide barrier band (large `coll_x0`) and
   shrink it across a few outer iterations, so the solver never faces the $1/u^3$ curvature cold.
   This is the standard IPC remedy and is the most promising untried option.
2. **Adaptive barrier stiffness** (IPC's own $\hat d$/stiffness adaptation). Note: if `coll_x0`
   becomes adaptive, the *normalised* barrier currently implemented is no longer equivalent to the
   paper's form — see the "Normalized vs. strict form" note in `ENERGY_DERIVATION_EN.md` §2.4.
3. **Round-3 regularisation.** `newton_reg_weight_min_full` is shipped at `0`. Turning it to 1e-2
   restored the Armijo descent step from **0.0019 to 0.995** at 20 agents. It did not by itself
   leave the plateau, but it clearly improves step quality and was never swept.
4. **Preconditioning / blocking.** Round 2 already has `coupling` blocking; round 3 is one global
   Newton. A block-preconditioned or partially-decoupled round 3 has not been tried.
5. **Reduce active pairs.** `coll_horizon` is 10 s of a 30 s trajectory and `coll_n_t = 141`; a
   coarser collision grid or a narrower horizon lowers the number of active constraints (changes
   the discrete objective — must be re-baselined).

---

## 5. Reproducing

```bash
cd /jizhi/jizhi2/worker/trainer/repo/corwds-SA/math
# 10 agents (default config)             -> converged, ~13 s
/opt/conda/envs/crw/bin/python optimizer5.py --out_dir logs/x_a10 --no_render
# 20 / 50 / 100 agents
/opt/conda/envs/crw/bin/python optimizer5.py --out_dir logs/x_a20  --no_render --config tmp/cfg_a20gen.yml
/opt/conda/envs/crw/bin/python optimizer5.py --out_dir logs/x_a50  --no_render --config tmp/cfg_a50_tau02.yml
/opt/conda/envs/crw/bin/python optimizer5.py --out_dir logs/x_a100 --no_render --config tmp/cfg_a100_tau02.yml
# derivative cross-check (analytic vs autograd vs cpp), must print 8/8
/opt/conda/envs/crw/bin/python checks/test_deriv_terms.py
```

Rebuild the extension after any C++ edit:
`cd cpp && /opt/conda/envs/crw/bin/python setup.py build_ext --inplace`.

Note `--no_render` does **not** exist in `e3647f2`; use `--config` with `render: false` there.

Existing run artefacts: `logs/attr_ab/{a10_reverted, a20gen_w1, a20_tol, a50_tol, a50_tol5,
a50_tau02, a100_tau02}` — each has `run.log`, `solo_once_summary.json`, `cg_cd_opt.json`.
Runs tagged `_cn` / `_log` used the **reverted** collision normalisation and must not be compared
against the others.

## 6. Housekeeping for the next agent

* Nothing is committed; the user declined commits twice. Do not run `git commit` without asking.
* The `corwds-SA-base` worktree still exists (`git worktree remove` to clean up).
* `ENERGY_DERIVATION_EN.md` §2.4/§2.5 and the Chinese `ENERGY_DERIVATION.md` match the current code.
  `ENERGY_DERIVATION_EN.pdf` is from 2026-09-08 and is **stale** (no pandoc/latex in this env).
* Unattributed side-finding: with attraction off, the current tree is **1.9× slower** than
  `e3647f2` (3.74 s → 7.10 s at 10 agents). `k` 4→3 explains 8 %, IPC explains none; the remaining
  1.75× points at the 0009-batch `optimizer5.py` / `traj_init.py` work (stage gate, feasibility
  re-checks, repair). A clean ablation is hard because the two revisions are not call-compatible.
