# 0012 — B1: `v_scale` removed, the barrier argument is the physical excess

Date: 2026-09-13. Continues 0010 (B1/B3) and 0011 (IPC collision). Nothing committed or pushed.

## What changed

B1 (`vel_model: squared`) no longer normalises its softplus argument. Before:

    r = (q − v_max²)/v_scale²,  ℓ = softplus(β_v r)/β_v

Now:

    r = q − v_max²            (units m²/s² — the physical squared-speed excess)
    ℓ = softplus(β_v r)/β_v,  ∇_ṗℓ = 2η ṗ,  H_ṗ = 2η I₂ + 4β_v η(1−η) ṗṗᵀ

`v_scale` is gone from the config, both backends, the pybind binding, the glue and the test.

## Why

`v_scale` had no independent effect: with `s = v_scale²`,

    ℓ = (1/s) · softplus((β_v/s)(q − v_max²)) / (β_v/s)

i.e. it is only an overall magnitude factor `1/v_scale²`, and the transition width depends
solely on the combination `β_v/v_scale²`. It is a degree of freedom that can be absorbed into
`β_v` — a redundant knob.

Worse, the shipped value was `v_scale: 1.0`, so it never did anything: the code was already
computing `r = q − v_max²`. It was a speculative parameter (never tuned, never exercised) that
only created a scale coupling with `β_v` — exactly the kind of knob CODE_STYLE says to remove
(no speculative branches; expose only switches that are actually called).

Dropping the normalisation also makes `β_v` directly comparable in kind to `vel_beta`: both are
softplus widths, just on different dimensions (`vel_beta` on a speed, s/m; `β_v` on a squared
speed, s²/m²). The old "one is dimensionless, one is not" asymmetry is gone.

## Files

- `config.yml`: `v_scale` entry and its comment deleted; `vel_beta_v` comment now reads
  `softplus(β_v·(q−v_max²))/β_v`.
- `grad_hess.py`: `_v_scale()` deleted; `_vel_b1_density(pdot, v_max, beta_v)` and
  `_velocity_b1_node(traj, ti, v_max, beta_v)` lost the parameter; `r`, `a1`, `a2` and the
  docstring formulas updated.
- `cpp/grad_hess_core.cpp`: `g_v_scale` deleted; `set_vel_b1(bool squared, double beta_v)`;
  `velocity_b1_node(...)` lost the parameter; the node formulas updated.
- `cpp/grad_hess_core.h`, `cpp/bindings.cpp`: declaration / `py::arg("v_scale")` updated.
- `grad_hess_cpp.py`: the `set_vel_b1` call no longer passes `v_scale`.
- `checks/test_velocity_b1.py`: `V_SCALE` constant and all its uses removed.
- `ENERGY_DERIVATION_EN.md` §B1: formula and the note rewritten (no `v_scale`; `r` is the
  physical excess).

## Verification — numerically identical

Because the removed quantity was `1.0`, this is a pure-equivalence change:

- `checks/test_velocity_b1.py`: **ALL OK**; cpp vs python `grad rel=4.116e-15`,
  `hess rel=1.179e-14` — the same values recorded in 0010 before the change.
- `checks/test_deriv_terms.py` (default A-stage): **8/8 passed, ALL OK**; cpp full
  `rel E=4.095e-16 / G=1.284e-16 / H=4.196e-16`, unchanged.

C++ extension rebuilt.

## Note

`vel_beta_v` is **not** a duplicate of `vel_beta` and is kept: `vel_beta` is a soft-box width on
a speed (s/m), `β_v` is a softplus width on a squared speed (s²/m²). They are different
quantities that merely share the default number 100.
