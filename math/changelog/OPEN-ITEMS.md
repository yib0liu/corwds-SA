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

**Status:** open. Logged 2026-08-10. This is the blocking item for collision correctness,
and also for any timing measurement: every round-2 block currently hits its iteration cap
with `‖∇‖` in 1e4..1e6, which is this item, not the block structure.

With contact at `d = 2*coll_tau` the barrier is a strict interior-point constraint, so
feasibility is an *invariant*: it holds throughout only if it holds at the start and no step
ever breaks it. The start does not have it.

**Measured** — `python checks/diag_init.py --solo`, current config (`coll_tau = 0.3` →
contact 0.6, `coll_x0 = 0.06`), pairwise `min_t d` on the `t_coll` grid. The two rows are the
two points `optimizer5.py` prints E: `print(f"free DOF=..., E(x0)=...")` and
`print(f"after solo: E=...")`.

| | pairs | `min_t d` min | `d ≤ 0.6` → 1e9 dead branch | band `(0.60, 0.66]` | E |
|---|---:|---:|---:|---:|---:|
| before solo (`E(x0)`) | 4950 | **0.0000** (5.8e-07) | **108** | 10 | 1.973109e+11 |
| after solo (`after solo: E=`) | 4950 | **0.0051** | **79** | 8 | 1.131933e+11 |

Both E values reproduce `logs/opt5_barrier/run.log` exactly, which is what pins each row to
its phase. Same table at contact 0.8 (the previous `coll_tau = 0.4`): 144 → 114 pairs.

For contrast the start *is* feasible in space: `d(t = 0)` minimum is 1.0000 (`min_start_sep`)
and `min(d_sdf − d_wall)` is +0.9531. Only space-time feasibility is violated. Nothing in the
generator coordinates timing: each agent's waypoints come from an independent A\* that only
avoids static obstacles, `min_start_sep` only constrains `t = 0`, and every agent gets the
same normalised progress `cd = linspace(0, 1−1e-3, n_cd)`, i.e. `x(t) ≈ t/T`. Two paths that
cross therefore have no mechanism preventing both agents from being at the crossing at the
same time. (Not "necessarily" the same time — path lengths differ — but nothing forbids it,
and 108/4950 = 2.2% of pairs do it.)

**Correction to an earlier claim.** Round 1 does disable collision —

```python
w_solo = (list(w_full) + [0.0] * 8)[:8]
w_solo[4] = w_solo[5] = 0.0   # optimizer5.py, round 1 setup
```

— and the CCD follows suit (`do_coll=(w_coll > 0.0 and n_ag >= 2)`), so solo *may* walk
agents through each other. It was previously asserted here that solo is what destroys
feasibility. Measurement says otherwise: solo **reduces** the count, 108 → 79, and lifts the
worst pair 0.0000 → 0.0051, as a side effect of pulling every agent onto its own smoother,
shorter path. Solo is therefore not the cause; the initialisation is. Keeping `w_coll` on in
solo remains worth doing (it makes the invariant hold *by construction* rather than by luck),
but it is an improvement, not the fix, and it cannot repair 79 already-overlapping pairs.

**Failure mode:** `clog` returns a constant 1e9 with `f' = f'' = 0`, so a dead pair
contributes no gradient at all. The block converges to `‖∇‖ < tol` and reports success while
leaving the pair overlapped — silent failure. `(29,56)` in `logs/opt5_new` has this shape.

**To do, in order:**

1. **Round 1 keeps `w_coll`.** Delete `w_solo[4] = 0.0`. `energy_free` already treats frozen
   agents as collision partners, so a solo solve can avoid them as static obstacles. Cost:
   solo pays 99 pair terms per agent (baseline: solo is 33.8 s total for 100 agents). Risk: a
   frozen neighbour can block the only corridor, so the solve stops at a barrier-dominated
   point — normal block-coordinate-descent behaviour, resolved by later sweeps. **Not yet
   measured.** Note this cannot start from the 79 dead pairs above; it needs step 2 first, or
   it starts inside the dead branch and has no gradient to act on.
2. **Phase-1 feasibility solve.** The actual fix, because step 1 can only *preserve*
   feasibility and the start does not have it. Use the existing `coll_mode: softplus`
   (finite and differentiable everywhere, including `d = 0`) with a raised weight until
   `min_pair d > 2*coll_tau + margin`, then switch to `clog` for phase 2. This is the textbook
   Phase I / Phase II interior-point split and needs no new math. If softplus turns out not to
   push hard enough, replace it with `Σ relu(2*coll_tau + margin − d)²`, which is exactly zero
   when feasible and therefore has a clean termination test (~15 lines of C++).
3. **Guard before every strict-barrier solve.** Check `min d` over pairs touching a free
   agent on the `t_coll` grid; if infeasible, run step 2 on that block and log it. An
   infeasible entry must never pass silently.
4. **Fix the source (medium term).** Space-time A\* with a reservation table, or prioritised
   planning, so the waypoints themselves are conflict-free; failing that, stagger `cd` per
   agent by priority. Only worth doing now that `n_spans_temporal` gives 6–15 free temporal
   DOF per agent instead of 2. This turns step 2 into a rarely-triggered fallback.

**Explicitly rejected:** τ continuation (raising the contact distance gradually) and any C¹
softening of `clog`'s `x ≤ 0` branch. Both are workarounds for an infeasible start; fixing
the start is simpler and is what the wall term already demonstrates works.
