# 0010 — B1 squared speed and B3 spline order: implemented as candidates, NOT defaults

Date: 2026-09-12. Continues 0009 (A stage + B2/B4). Nothing committed or pushed.

Per the specification §3, B-stage models are implemented and measured but the common defaults
are **not** switched. `vel_model: box` and `k_tmp: k` are unchanged; adopting anything here is a
separate decision.

## B1 — squared speed (`vel_model: squared`)

Replaces the soft box on `‖ṗ‖` with a single softplus on `q = ṗᵀṗ`:

    r = (q − v_max²)/v_scale²,  η = σ(β_v r),  ℓ = softplus(β_v r)/β_v
    ∇_ṗℓ = (2η/v_scale²) ṗ
    H_ṗ   = (2η/v_scale²) I₂ + (4β_v η(1−η)/v_scale⁴) ṗṗᵀ
    H_z   = Jᵀ H_ṗ J + Σ_μ (∇_ṗℓ)_μ ∇²_z ṗ_μ

No norm is taken, so there is no `max(‖ṗ‖, ε)` and no kink at a standstill. The `Σ_μ` term is
mandatory; dropping it yields a Gauss–Newton approximation, not the Hessian. It needs the four
`∇²_z ṗ` blocks (0 for `c_g`–`c_g`; `γ_sss B_j B_l ṡ + γ_ss (B_j Ḃ_l + B_l Ḃ_j)` for `c_d`–`c_d`;
`[N''_i(s) B_j ṡ + N'_i(s) Ḃ_j] I₂` for the mixed block), so `hess_velocity` got its own B1
branch rather than reusing the A-stage `h_*` blocks (those are second derivatives of `‖ṗ‖²`, not
of the vector `ṗ`).

Implemented in **both** backends. `v_scale` / `vel_beta_v` / the switch reach C++ through a
process-wide setter (`set_vel_b1`), the same mechanism `coll_x0` and `mono_delta` already use,
so no entry-point signature changed.

`v_scale` is an energy normalisation scale and is deliberately not `v_ref`; `β_v` is deliberately
not `vel_beta` (a width on a speed vs on a squared speed), so the old 100 must not be carried
over.

### Verification (`checks/test_velocity_b1.py`)

The test forces `v_max = 1.0`. At the shipped `v_max = 2.1` **every** speed in this scene is
below the cap, so the term — and the box it replaces — is numerically inactive and all
comparisons would be `0 == 0`. (This was caught: the first version of the test printed
`|g| ≈ 1e-121` and "passed".) An assert now forbids that.

* scalar oracle, 5 speeds × 4 directions: ≤ `1.3e-10`
* full gradient vs a central-difference oracle, step sweep: `2.6e-2 → 2.6e-4 → 2.6e-6 → 3.0e-8
  → 3.5e-9`, then round-off takes over. The step sweep matters: an early draft required *every*
  step to pass, which is wrong — coarse steps carry real O(h²) truncation. The criterion is now
  "some step is inside tolerance **and** the coarse ones are >100× worse", i.e. we watched
  convergence rather than got lucky once.
* HVP: reaches `1.2e-7` (tolerance `1e-4`)
* **cpp vs python: `4.1e-15` / `1.2e-14`**
* removing the `Σ_μ` term breaks the Hessian by `4.7e-2`, which is what makes the above
  non-vacuous
* at `ṗ = 0`: `∇ℓ = 0` and `H_ṗ = (2η/v_scale²) I₂` with `η = σ(β_v(−v_max²/v_scale²))`. With the
  cap far above a standstill η underflows and `H_ṗ ≈ 0`. This is a real property of B1 and does
  not contradict A1 (a different energy, where the clamped box must have zero curvature inside
  its ball).

Note: autograd disagreed with the analytic gradient by `1.06e-6` here; the FD oracle showed the
analytic value is the correct one. Do not use autograd alone as the reference for this term.

## B3 — spline order

### (a) `k_sp` / `k_tmp` split — done

The C++ entry points always took `k_sp` and `k_tmp` separately; Python collapsed them into one
`self.k` (7 sites in `optimizer5.py`, plus `traj_init` and `make_trajectory`). They are now
independent, with `k_tmp` defaulting to `k`. `make_trajectory` gained `k_tmp=None`.

**Not provably bit-identical, and this is recorded rather than glossed.** Two identical runs of
the split tree reproduce each other exactly (so the solver is deterministic), and round 1
(`E=1.044194e+01`, `‖∇E‖=7.036762e+00`) and `E(x_opt)=8.475934e+00` match the pre-split run —
but the round-2 exit `‖∇E‖` differs in its last digits: `8.6e-07` vs `1.2e-06`. The most likely
cause is last-bit drift from the extension rebuild (B1), since `-ffast-math` gives no
cross-build bit-reproducibility (OPEN-1) — but that is a hypothesis, not a result.

### (b) raising the order — runs, not adopted

`k: 5`, `k_tmp: 3` (10 agents, no attraction): `DOF(full)` 210 → 220, free 180 → 190
(spatial +2/agent, temporal −1/agent), `E(x0)` `1.119e+01 → 1.070e+01`,
`E(x_opt)` `8.340466 → 8.338064`, round 3 still 1 iteration, wall 7.0 s → 6.3 s.

Why this is **not** adopted:

1. The split itself is not provably bit-identical (see (a)).
2. ~~`‖∇E(x0)‖` falls 5.58e+04 → 2.31~~: **resolved, and it was never an order effect.** The
   `c_d` clamp floor sat 100x inside the `c_d` box barrier band; whether it bites depends on
   whether an agent's initial `c_d` reaches the floor, which the order merely influences. Fixed
   in 0009 (A3b); `k=4` now gives `‖∇E(x0)‖ = 3.65`. Order changes therefore look far less
   dramatic than the first comparison suggested.

Raising either order changes the function space, so a saved checkpoint must never be
reinterpreted at a new order and every baseline must be re-recorded.

## Cross-model comparison (`checks/diag_task_metrics.py`) — B1 not recommended as default

Total `E` cannot compare models, so this uses geometry/task metrics. 10 agents, attraction on.

| | A (`vel_model: box`) | B1 (`squared`) |
|---|---:|---:|
| `v_max = 2.1` (shipped) — `speed_max` | 2.280 | **2.218** |
| `v_max = 2.1` — optimize wall | **39.6 s** | 319.2 s (8x) |
| `v_max = 2.1` — `min_pair_gap_window` | 0.047 | 0.045 |
| `v_max = 1.0` — `speed_max` | 1.658 | **1.466** (−12%) |
| `v_max = 1.0` — optimize wall | **255 s** | 312 s |
| `v_max = 1.0` — `‖∇E‖` final | 0.188 | 0.233 |

B1 does what it claims — it enforces the speed cap better — but it costs 8x the wall time at the
shipped configuration and slightly degrades the clearance metrics. **Recommendation: do not
adopt B1 as the default.** Note also that the `v_max = 1.0` rows compare two runs that did NOT
converge (`‖∇E‖ ≈ 0.2`), so they are indicative only.

Two non-guarantees this script quantified at the shipped config (both documented in §5, now
with numbers):
* `min_pair_gap_full = −0.447` — outside the `[0, 10] s` collision window the trajectories
  overlap by ~0.45 m. Collision is only enforced on the window; nothing beyond it.
* `min_wall_margin = 0.026` — feasible, but *inside* the wall barrier's active band
  (`wall_x0 = 0.06`), i.e. the optimum sits where clog's gradient is already large.

## Not done

- T05 (`checks/test_spline_order.py`): interior-knot continuity from both sides, cross-knot
  control-point directions, and an explicit separation of *parameter* continuity from
  *physical-time acceleration* continuity. Specified, not written.
- No geometry/task-metric comparison across models (minimum gap, `s(T)`, `p(T)` error, speed and
  monotonicity statistics). Total `E` is not comparable across models, so B1/B3 cannot be judged
  against A without one.
- No ablation attributing the A-stage improvement (A2 changes the initialisation, A6 changed the
  collision node count 120 → 141, i.e. the discrete objective itself).
