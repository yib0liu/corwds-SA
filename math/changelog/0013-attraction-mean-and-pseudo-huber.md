# 0013 — attraction (idx 5): mean form + pseudo-Huber (bounded gradient)

Date: 2026-09-13/14. Continues 0011 (IPC collision) and 0012 (`v_scale` removed).
Nothing committed or pushed.

## What changed

The attraction term is now **a mean, and bounded**:

1. **Mean form.** Each group's contribution is divided by $\sum_i w_i$ (the window length) and by
   $G$ (the number of groups). Previously it was a raw sum/integral, so the term grew with the
   window lengths and with the number of groups.
2. **Pseudo-Huber instead of softplus.** With $e=\max(\sqrt q-\sigma,0)$ and $q=d^2$:

$$
h_{\rm attr}=\sigma^{2}\Big(\sqrt{1+e^{2}/\sigma^{2}}-1\Big),\qquad \sigma={\rm attr\_sigma}=1.2
$$

$$
\frac{\partial h}{\partial d}=\frac{e}{\sqrt{1+e^{2}/\sigma^{2}}}\ \xrightarrow{d\to\infty}\ \sigma
$$

   The old form $\mathrm{sp}(\beta_{\rm pair}(q-\sigma^2))/\beta_{\rm pair}$ saturated to
   $d^2-\sigma^2$ with gradient $\approx2d$ — **unbounded**.

## Why

The unbounded gradient is what stalls the solve: a distant pair is pulled with a force that grows
with distance, slams into the collision barrier's active band, and CCD clamps the step to ~0.002.
Measured on 10 agents (`weights[5]` untouched at 1): $E(x_0)=5.55\times10^2$, 1000-iteration cap,
$\|\nabla E\|=8.5\times10^{-1}$.

`pair_beta` is now **unused** by attraction (the pseudo-Huber width *is* $\sigma$). It stays in the
config and in every signature so the plumbing, callers and docs need no change.

## Files

- `grad_hess.py`: `h_attr` / `dh_attr_dd2` / `d2h_attr_dd2` rewritten (pseudo-Huber + its exact
  $q$-derivatives); the three aggregators (`energy_full`, `ana_grad_full`, `ana_hess_full`) divide
  by $\big(\sum w\big)\cdot G$. Pair-level functions keep the raw physical quantity — the mean is a
  property of the aggregate, which is why `test_deriv_terms`'s per-term attraction check still
  compares the pair-level object.
- `cpp/grad_hess_core.cpp`: `h_attr_energy` / `dh_attr` / `d2h_attr` rewritten; the six attraction
  blocks (full **and** free — the solver uses free) compute `w_attr = weights[5] / (Σw · G)` and
  pass it to every call site (10 of them).
- `config.yml`: `pair_beta` comment now says it is unused.
- Docs: `ENERGY_DERIVATION_EN.md` §2.5 + summary table + item list, and the Chinese
  `ENERGY_DERIVATION.md` §2.5 + summary table + abstract, all rewritten to the new form.

## Verification

- Analytic vs autograd for the new term: **rel = 2.6e-16** (first and second $q$-derivatives).
- `checks/test_deriv_terms.py`: **8/8 passed, ALL OK** (cpp vs python unchanged).
- Gradient magnitude of the term dropped from $\pm3.2\times10^{3}$ to $\pm1.1\times10^{2}$.

## Measured (10 agents, `a10_map2_feas_b0.json`, attraction groups `[3,8]` and `[1,2]`, σ=1.2 m)

| configuration | $E(x_0)$ | iters | $\\|\nabla E\\|$ | wall | (3,8) | (1,2) | round 3 |
|---|---:|---:|---:|---:|---:|---:|---|
| softplus, raw sum, `w=1` (before) | 555.20 | 1000 | 8.46e-01 | 298.2 s | 0.802 | 0.937 | `max_iterations` |
| mean only, `w=1` | 79.15 | 1000 | 2.77e-02 | 362.8 s | 0.926 | 1.028 | `max_iterations` |
| **mean + pseudo-Huber, `w=1`** | 17.55 | — | **4.0e-07** | **12.95 s** | 1.221 | 1.348 | **`converged`** |
| **mean + pseudo-Huber, `w=5`** | — | — | **8.55e-07** | **13.7 s** | **1.068** | **1.191** | **`converged`** |

So: **the mean alone does not fix convergence** (it is only an overall rescale — it does not touch
the unbounded $\propto d$ gradient). Bounding the gradient does. `w=5` additionally brings both
groups inside $\sigma$, at the same 13 s cost.

## Scaling (in progress)

Fresh feasible instances were generated with `agent_init.py` because the checked-in 20/50/100
payloads are infeasible under the current `d_wall` / `coll_tau` (their start/goal sit inside
obstacles, which `repair` does not move):

| instance | agents | collision pairs | attraction groups | min pair d | min(sdf−d_wall) |
|---|---:|---:|---:|---:|---:|
| `agents/a20_attr_gen.json` | 20 | 190 | 3 | 0.816 | +0.405 |
| `agents/a50_attr_gen.json` | 50 | 1225 | 5 | 0.630 | +0.405 |
| `agents/a100_attr_gen.json` | 100 | 4950 | 10 | 0.620 | +0.287 |

- **20 agents, `w=1`: `max_iterations`** — $\|\nabla E\|=5.15\times10^{-3}$, 734 s — yet all three
  attraction groups land inside $\sigma$ (0.964 / 0.955 / 1.053).
- 50 and 100 agents were still running in the background when this entry was written.

**Reading:** at 20 agents the attraction is satisfied but the solve does not converge, i.e. the
bottleneck has moved from attraction to **collision**, which is still a raw sum over a full clique
($\propto N^{2}$) while attraction is now a mean. If the mean form is to make `weights` scale-free,
collision has to be normalised too — that is the next candidate change, not an attraction change.

> **Update (see `0014`):** that next change was tried and **falsified** — giving collision the same
> mean form turns the converging 10-agent solve into a non-converging one (13 s → 386 s), because
> dividing by $C(N,2)$ weakens the barrier until pairs sit at `0.601` against a `0.600` contact
> distance. **Collision normalisation has been reverted**; this entry describes the restored state.
