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

**Status:** open. Logged 2026-08-10, re-measured 2026-08-18.

Not to be confused with the reuse that *already* exists. **Within** one call,
`max_step_size_ccd` evaluates `p(t_coll)` once into `P0`, keeps the frozen rows valid for
every alpha, and skips frozen–frozen pairs when building `edges`
(`cpp/grad_hess_core.cpp:1981-1997`, in since `9e80b22`, i.e. before 0007).

What is still missing is reuse **across** calls: the function takes no `pos_cache` argument,
unlike `energy_free` / `grad_free` / `hess_free`. So every call rebuilds `P0` for all
`n_agents` curves even though only the free ones can possibly have moved since the Problem
was constructed — exactly the work 0007's `PosCache` already has cached.

`logs/opt5_full` (100 agents, round 3 included): `max_step_size` = 55.758 s of 340.416 s
(**16.4%**), 3347 calls, 16.7 ms per call. The share has not budged from the 18% first
logged, and it is now the 4th-largest line in the profile.

**To do:** thread the Problem's `PosCache` into `max_step_size_ccd` (signature in
`cpp/grad_hess_core.h:248`, binding at `cpp/bindings.cpp:185`, wrapper at
`grad_hess_cpp.py:234`) so the frozen rows of `P0` are read from the cache instead of being
rebuilt per call. Round 1 is where this pays: 1 of `n_agents` curves is free, so ~99% of the
`P0` build is redundant there. Round 3 is all-free and cannot benefit.

---

## OPEN-5 — round 2 has no global stopping criterion

**Status: CLOSED by round 3 (full unblocked Newton), 2026-08-18.** No changelog entry yet.

Resolution: the residual is now both *measured* and *removed*. Round 2 is followed by a
global diagnostic — `after joint: E=… ‖∇E‖=…`, assembled over ALL DOFs — and then by round 3,
one unblocked Newton solve with every agent free (`free_agents=None`) driven to `tol_full`.
Same round-2 endpoint in all three runs, `agents/a100_map2_feas.json`:

| run | after round 2 | after round 3 | `E_after` |
|-----|---------------|---------------|-----------|
| `logs/opt5_feas3` (no round 3) | `‖∇E‖ = 4.279900e-01` | — | 482.8283 |
| `logs/opt5_full` (`tol_full: 1e-6`) | `‖∇E‖ = 4.279900e-01` | `‖∇E‖ = 1.2600556e-08` | 482.6625 |
| `logs/tol1e-2` (`tol_full: 1e-2`) | `‖∇E‖ = 4.279900e-01` | `‖∇E‖ = 6.3799962e-03` | 482.6625 |

More sweeps were not the answer: `joint_sweeps` is gone from the config (a local constant 1
now), because one global Newton from the near-optimal round-2 point is cheaper than another
BCD sweep, and it converges on the *coupling* terms a block solve can never see. The
per-stage `tol_solo` / `tol_block` / `tol_full` keys supply the tolerance the old text asked
for, and the last two rows show round 3 actually stopping at whichever one is configured.

---

## OPEN-6 — two loose ends in the converged result

**Status:** open. Logged 2026-08-10.

`logs/opt5_feas3`: `[solo71]` hit its 100-iteration cap at `‖∇f‖ = 1.57e-02` (99/100 reached
1e-6), and the wall margin at the optimum is `min(sdf − d_wall) = +0.0183`, i.e. some agent
sits inside the wall barrier's active band (0.40, 0.46] — feasible, but only just, from
+1.2851 at the start. Neither is a violation; both are worth watching if the weights change.
