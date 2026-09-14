# 0011 — collision barrier switched to the official IPC barrier

Date: 2026-09-13. Continues 0010. Nothing committed or pushed.

The mutual-collision barrier (idx 4) is now the **official IPC barrier** (Li et al. 2020,
*Incremental Potential Contact*) instead of the old `clog` form. The wall (idx 3) and the
`c_d` box (idx 6) keep their `clog` barriers — only the collision term changed.

## What changed

Old: `h_coll = clog(√d² − 2τ, coll_x0)` — bowl on `(2τ, 2τ+x0]`, **`1e9` dead branch for d≤2τ**.
New: `h_coll = b(√d² − 2τ)`, `b(u) = -((u/x0) − 1)²·ln(u/x0)` for `0<u<x0`, `0` for `u≥x0`,
where `u = d − 2τ` is the signed distance (contact at `u=0`, `x0 = coll_x0 = 0.06`).

Properties of the new form:
- C² at `u = x0` (`b = b' = b'' = 0`).
- Diverges to `+∞` as `u→0⁺` — **no hard `1e9` cliff**; the interior-point method is never
  trapped in a dead branch (unlike the wall/box clog).
- `u ≤ 0` (penetration) is clamped to a tiny positive (`1e-12`) so `ln` stays defined. CCD
  keeps `u > 0` at every accepted node, so this branch is never reached in practice.

## Backends (kept in lock-step)

- `grad_hess.py`: new `ipc_barrier(u, x0)`; `_clog_coll_chain` → `_ipc_coll_chain` (derivatives
  `db/dt`, `d²b/dt²` of `b(t) = -(t-1)²·ln t`, chained through `u = d−2τ`, `q = d²`).
- `cpp/grad_hess_core.cpp`: new `ipc_barrier_energy` / `ipc_barrier_derivs`; `h_coll_energy`,
  `dh_coll`, `d2h_coll` now call them. `coll_sup2` early-skip (`d > 2τ + x0`) is unchanged and
  still valid, since the new support boundary is exactly `u ≥ x0`.

## Docs / comments

- `ENERGY_DERIVATION_EN.md` §2.4 + summary table row 4 rewritten to the IPC barrier; the
  "1e9 pushes infeasible states back" myth, the stage-gate note, and the line-search note now
  exclude collision (it is smooth IPC, not a dead-zone clog).
- `loss.py` collision comment, `optimizer5.py` line-search comment, `traj_init.py` feasibility/
  repair comments updated.

## Tests

- `checks/test_coll_barrier.py`: cpp-vs-torch rel ≈ 1e-16 (E/grad/hess); analytic vs central-FD
  on the valid band `(0.6, 0.66)` rel ≤ 2e-8. Local `clog`→`ipc` helper added for the print.
- `checks/test_ccd_equiv.py`: 32 cases, 0 non-conservative. `checks/test_ccd_contact.py`: 32
  cases, 0 infeasible / 0 non-conservative.
- `verify_grad_hess.verify_terms` (the same cross-check `optimizer5.main` asserts on): **8/8
  terms passed**, collision grad/hess rel ≈ 1e-16 vs autograd, cpp full rel ≈ 4e-16.

## Normalized vs. strict official form

The paper's barrier is `b_off(u) = -(u-x0)²·ln(u/x0)`; the code evaluates the **normalized**
argument `t = u/x0`, so `b(u) = -((u/x0)-1)²·ln(u/x0) = b_off(u)/x0²`. With `x0` a fixed config
constant (`coll_x0 = 0.06`), `1/x0²` is a constant factor: the minimizer, the KKT conditions and
every Newton step are **identical** to the strict form — only the magnitude differs (≈277.8×,
folded into `weights[4]`). The two forms stop being equivalent as soon as `x0` becomes adaptive
(IPC's adaptive `d̂` / stiffness), because then `1/x0²` varies with `x0`; **if adaptive `x0` is
ever added, switch to the strict `b_off`** (and re-derive `ipc_barrier_derivs` accordingly).
