# open items

Things found but deliberately not fixed yet. Each entry: what, evidence, why it matters,
what to do. Move to a numbered changelog entry when done.

---

## O1 — `-ffast-math` is enabled on the C++ extension

**Status:** open. Logged 2026-08-10.

`cpp/setup.py`:

```python
extra_compile_args=["-O3", "-ffast-math"]
```

`cpp/build.sh` uses the same flags for `bench_txt`.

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

## O2 — collision has no body-width offset; wall does

**Status:** open, pending a modelling decision.

`wall`:  `clog(d_sdf − d_wall, wall_x0)` — the barrier variable is *clearance*
(distance minus body half-width `d_wall=0.4`), singular at clearance 0, activation band
`wall_x0 = 0.06`.

`collision`: `clog(d², τ²)` — the barrier variable is the raw squared centre distance,
singular at `d = 0`, activation band the whole of `(0, τ]` with `τ = 0.4`.

So agents are treated as **points** against each other while being treated as discs of
radius 0.4 against walls. There is no radius/`d_min` parameter anywhere: `grep` for
`radius` / `r_agent` / `body` finds only `d_wall`, and `agents/*.json` carries
`min_sep` / `min_start_sep` / `min_path_len` but no radius.

Consequence, measured on `logs/opt5_new`: 51 of 4950 pairs end with `d < τ`, the deepest at
`d = 0.0017`, and nothing in the formulation forbids it. By contrast the wall constraint is
respected exactly: `min(d_sdf) = 0.4132`, **0/100** agents inside the dead zone.

Also relevant (`checks/diag_init.py`): the state handed to round 2 is already infeasible for
any nonzero contact distance — after solo, **42/4950** pairs have `d < 0.4` with a minimum of
`0.0478`; at waypoint init it is 66 pairs with a minimum of `1.01e-4`.

**Decision needed:** what is the contact distance? `d_wall = 0.4` implies radius 0.4 and
therefore agent–agent contact at `d = 0.8`; `anim_traj.py` draws rings of `coll_tau/2 = 0.2`,
implying contact at `d = 0.4`.

**Then:** mirror the wall form, `clog(d² − d_min², coll_x0)`. First and second derivatives
w.r.t. `x = d²` are unchanged (a shift has unit derivative), so only
`h_coll_energy` / `dh_coll` / `d2h_coll` and the support-skip test `d2 > τ²` →
`d2 > d_min² + coll_x0` need editing. Because the incoming state is infeasible, the
`x ≤ 0 → 1e9` branch must first be replaced by a C¹ extrapolation with a finite,
outward-pushing gradient (this also removes the wall's dead zone).
