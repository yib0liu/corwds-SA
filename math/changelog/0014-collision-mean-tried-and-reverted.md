# 0014 — collision mean-form: tried and **reverted** (it breaks convergence)

Date: 2026-09-14. Continues 0013. Nothing committed or pushed.

## What was tried

Following 0013's reading ("the bottleneck moved to collision, which is still a raw sum over a full
clique $\propto N^{2}$"), the collision term was given the **same mean treatment as attraction**:
every group's/pair's contribution divided by

$$
\big(\text{number of collision pairs}\;P=C(N,2)\big)\times\Big(\sum_i w_i\Big),
$$

implemented in `grad_hess.py` (the three aggregators) and in all **six** collision blocks of
`cpp/grad_hess_core.cpp` (full **and** free), with `w4 = weights[4] / (Σw · P)`.

The reasoning was that the barrier still diverges at contact, so rescaling "cannot" let a pair
interpenetrate — which is true for feasibility, but wrong for convergence.

## Result: falsified

| case | collision raw sum (0013 state) | collision mean form |
|---|---|---|
| **10 agents** | **`converged`**, $\\|\nabla E\\|=4.0\times10^{-7}$, **13.0 s** | **`max_iterations`**, **386.1 s** (same $E=8.422503$) |
| 20 agents | `max_iterations`, $\\|\nabla E\\|=5.15\times10^{-3}$, 734 s | `max_iterations`, $\\|\nabla E\\|=3.41\times10^{-4}$, 657 s |

So the change **turned a converging 10-agent solve into a non-converging one** — a clear
regression, not an improvement. (Confirmed it is *not* the logging: the 386 s run had
`log_steps: false`.)

## Why it fails

The division is far too aggressive: at 20 agents it is $\approx190\times$, at 100 agents
$\approx4950\times$. With collision that weak, the attraction term pulls the pairs right up
against the contact distance — measured on 20 agents, the tightest pair ends at
**`min_d = 0.601` against a contact distance of `2τ = 0.600`** (the un-normalised run gives
0.653 / 0.711 / 0.658). The barrier is extremely steep there, so the line search can only take
vanishingly small steps and the iteration cap is hit.

**Lesson:** collision is a *hard* barrier, not a soft objective. Its absolute weight carries how
strongly "keep separation" is enforced, and it shapes where inside the feasible set the optimum
sits. Normalising a barrier does not break feasibility (it still diverges at contact, and CCD is
an independent guard) but it does move the solution to the barrier's edge and destroys
convergence. Attraction could be normalised because it is a soft goal; collision cannot — at
least not by this factor.

## Action taken

**Reverted.** Both backends are back to using `weights[4]` directly (the mean-form `w4` factor
and the `npair` / `w_coll` plumbing are gone; `grep` for them returns 0). The 0013 state —
mean + pseudo-Huber attraction, raw-sum collision — is restored.

Verified after the revert: 10 agents **converged, 13.2 s, $E=8.422503$**;
`checks/test_deriv_terms.py` **8/8 ALL OK**.

## Runs that used the reverted code

`logs/attr_ab/a10_cn`, `a10_log`, `a20_cn` — and `a50_cn` / `a100_cn` if they got that far. They
are labelled `_cn` / `_log` and must not be compared against the `_w1` runs.

## Open

20 agents still do **not** converge at `weights[5]=1` even in the restored 0013 state
(`max_iterations`, $\\|\nabla E\\|=5.15\times10^{-3}$, 734 s) while all three attraction groups land
inside $\sigma$ (0.964 / 0.955 / 1.053). So the 20-agent stall is **not** fixed by normalising
either term. Next candidates, in order of how cheap they are to test:

1. raise `weights[4]` (or `weights[5]`) for the larger scene — i.e. accept that the weights are
   scene-size dependent, which is what the normalisation was trying to avoid;
2. more iterations / a looser gradient tolerance for large scenes;
3. better initialisation (the 20-agent instance starts at `min pair d = 0.816`, much tighter than
   the 10-agent one).
