# open items

Things found but deliberately not fixed yet. Each entry: what, evidence, why it matters,
what to do. Move to a numbered changelog entry when done.

Items are labelled `OPEN-1`, `OPEN-2`, ... purely so changelog entries can point at them;
the numbers carry no priority. A closed item keeps its number and gains a link to the
changelog entry that closed it, so old references stay valid.

---

## OPEN-1 — `-ffast-math` is enabled on the C++ extension

**Status:** open. Logged 2026-08-10.

`cpp/setup.py`:

```python
extra_compile_args=["-O3", "-ffast-math"]
```


`-ffast-math` implies, among others:

| flag | meaning | risk here |
|------|---------|-----------|
| `-ffinite-math-only` | compiler may assume NaN/Inf never occur | the barrier returns `1e9`; weighted sums of it can overflow to Inf. polysolve's `nan_free_step_size` / `checking_for_nan_inf` guards rely on real IEEE NaN semantics for the values **we** hand back |
| `-freciprocal-math` | `a/x` → `a·(1/x)` approximation | `clog_energy` computes `-(x-x0)²/x·log(x/x0)` with `x` down to ~4e-6 (measured: pair (11,63) at d=0.0017 → x=d²=2.9e-6). Precision loss is worst exactly at the barrier |
| `-fassociative-math`, `-fno-signed-zeros` | reassociation,±0 equivalence | reduction order in the pair/sample accumulation loops becomes unspecified; bit-reproducibility of our equivalence tests is not guaranteed across builds |

Mitigating facts:

- Everything is `double`: `grep` for `float` / `float32` / `py::array_t<float>` /
  `std::vector<float>` across `cpp/*.cpp` and `cpp/*.h` returns **0 hits**.
- torch default dtype is float64 (`utils.apply_torch_defaults` → `torch.set_default_dtype`,
  config `dtype: float64`).
- We have no `isnan` / `isfinite` / `isinf` of our own in `cpp/`, so no guard of ours can be
  optimised away.
- polysolve is a separately built package, so its own NaN guards are compiled normally.
- `linear solve residual 2.5182e-13` — the factorisation itself is clean.

Suspicious observation that may or may not be related: every polysolve status line prints
`1/2Δx^THΔx=nan`. It is not in the stopping criteria so it does not affect behaviour, but
the source of that NaN has not been traced.

**To do:** rebuild with `["-O3", "-fno-math-errno"]` (or at minimum
`["-O3", "-ffast-math", "-fno-finite-math-only"]`), then:

1. re-run `checks/test_ccd_equiv.py` and `checks/test_flat_glue.py` — do any numbers move?
2. re-run `check_cpp_full` (`verify_grad_hess: true`) — does ΔE / ΔG / ΔH change?
3. measure the assemble cost delta with `checks/prof_glue.py`.

If the performance cost is small (expected: a few percent, the hot loops are memory-bound,
not transcendental-bound), drop `-ffast-math` permanently.

---

## OPEN-2 — collision has no body-width offset; wall does

**Status: CLOSED by [0005](0005-coll-barrier-and-cleanup.md), 2026-08-10.**

Resolution: `coll_tau` is the body half-width, the same quantity as `d_wall`, and a pair
subtracts it twice. Collision now uses `clog(d − 2*coll_tau, coll_x0)`, structurally
identical to the wall's `clog(d_sdf − d_wall, wall_x0)`: contact at `d = 2*coll_tau`, active
band `(2*coll_tau, 2*coll_tau + coll_x0]`, 1e9 dead branch at and below contact. Everything
is parameter-driven; the config has since moved `coll_tau` from 0.4 to 0.3, i.e. contact
0.8 → 0.6, with no code change. `clog_energy` / `clog_and_derivs` were not modified, and no
C¹ extrapolation was added — that idea is withdrawn as over-engineering. The
infeasible-initial-state problem it was meant to paper over is tracked as OPEN-3 below.

---

## OPEN-3 — the initial configuration is not space-time feasible

**Status: CLOSED by [0006](0006-feasible-init-solo-coll-stateless-problem.md), 2026-08-10.**

Resolution: fixed at the source. `agent_init` now rejects a sampled agent whose initial
trajectory comes within `2*coll_tau + pair_margin` of an already accepted one, so the written
JSON is feasible for the strict barrier by construction: 0/4950 dead pairs, `min_t d = 0.6346`,
`E(x0) = 5.536524e+02` instead of 1.973109e+11. Round 1 keeps `w_coll` and is handed every
agent (`free_agents=[ai]`) so it preserves the invariant instead of breaking it. Neither
workaround listed here was used — no Phase-1 solve, no τ continuation, no barrier softening.
Two claims made in the old text were wrong and are corrected in 0006: shared `cd` is not the
mechanism, and solo was not shown to destroy feasibility at the time it was asserted.

---

## OPEN-4 — the CCD (`max_step_size`) still re-evaluates frozen agents

**Status:** open. Logged 2026-08-10.

0007 cached the collision-grid positions for `energy/grad/hess_free`, but the halving search
has its own position evaluation and gained nothing: 26.7 s of a 147.9 s run (18%), 8.3 ms per
call, unchanged. The same argument applies — a frozen agent is bit-identical at `x0` and `x1`.
Ceiling if it went to zero: 147.9 → 121.2 s, i.e. **1.22×**; realistic 1.11–1.17×, because only
the curve evaluation is cacheable, not the per-pair halving test. The profile is not split by
round, so how much of the 26.7 s is round 1 is unknown — that is the width of the estimate.

---

## OPEN-5 — round 2 has no global stopping criterion

**Status:** open. Logged 2026-08-10.

`logs/opt5_feas3`: every block converges to `‖∇f‖` 1e-7..1e-12, yet the global gradient is
`‖∇E‖ = 4.279900e-01`. That is the expected residual of one BCD sweep (`joint_sweeps: 1`), not
a solver failure, but nothing measures or acts on it: the run stops after a fixed number of
sweeps. Needs a global `‖∇E‖` check between sweeps and a tolerance to sweep against.

---

## OPEN-6 — two loose ends in the converged result

**Status:** open. Logged 2026-08-10.

`logs/opt5_feas3`: `[solo71]` hit its 100-iteration cap at `‖∇f‖ = 1.57e-02` (99/100 reached
1e-6), and the wall margin at the optimum is `min(sdf − d_wall) = +0.0183`, i.e. some agent
sits inside the wall barrier's active band (0.40, 0.46] — feasible, but only just, from
+1.2851 at the start. Neither is a violation; both are worth watching if the weights change.
