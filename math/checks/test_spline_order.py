"""T05 -- spline order: what continuity actually holds, and in WHICH variable.

Two things are routinely conflated, so this test keeps them apart:

1. **Continuity in the curve parameter `s`.** An open clamped B-spline of order `k` is
   `C^(k-2)` at its interior knots: `k=4` gives `C^2` (γ, γ_s, γ_ss continuous; γ_sss jumps),
   `k=5` gives `C^3` (γ_sss continuous too). This is what B3 is about.
2. **Continuity in physical time `t`.** `p(t) = γ(x(t))`, and `x` is its own spline of order
   `k_tmp`. With `k_tmp = 3` (degree 2) `x` is only `C^1`, so `p̈` does not exist continuously
   even when γ is `C^3`. **Raising the spatial order does not buy continuous physical
   acceleration** -- that needs `k_tmp` (and it is a separate decision).

Also asserts the `k_sp` / `k_tmp` split: `make_trajectory(k=..., k_tmp=...)` must give the
spatial curve order `k` and the temporal curve order `k_tmp`, and they must be independent.

    python checks/test_spline_order.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grad_hess as gh  # noqa: E402
import optimizer5 as o5  # noqa: E402
from utils import CONFIG  # noqa: E402

_T = torch.float64
EPS = 1e-5


def _interior_knots(n_cp: int, k: int):
    from bspline import make_open_uniform_knots

    U = make_open_uniform_knots(n_cp, k)
    seen, out = set(), []
    for u in U.tolist():
        if 0.0 < u < 1.0 and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def knot_jumps(cg, k, n_cp, eps=EPS):
    """Max |f(u+eps) − f(u−eps)| across interior knots, for γ, γ_s, γ_ss, γ_sss."""
    sp = gh.SpatialCurve(cg, k=k, n=n_cp)
    knots = _interior_knots(n_cp, k)
    jumps = [0.0] * 4
    fns = (sp.gamma, sp.gamma_s, sp.gamma_ss, sp.gamma_sss)
    for u in knots:
        for j, f in enumerate(fns):
            d = float((f(torch.tensor([u + eps], dtype=_T)) -
                       f(torch.tensor([u - eps], dtype=_T))).abs().max())
            jumps[j] = max(jumps[j], d)
    return jumps, len(knots)


def check_spatial_continuity() -> int:
    print("T05a spatial curve: continuity in s across interior knots")
    print("   criterion: a continuous derivative has a two-sided difference of O(eps) (it SHRINKS")
    print("   ~10x when eps does); a discontinuous one stays put. Absolute thresholds do not")
    print("   work -- the difference is eps × the next derivative, which is large when that")
    print("   derivative jumps.")
    cgs, _, _, _ = o5.load_init_agents()
    cg = cgs[0].detach().clone()
    n_cp = cg.shape[0]
    bad = 0
    print(f"   {'k':>3} {'knots':>6} {'f':>6} {'jump(eps)':>11} {'jump(eps/10)':>13} "
          f"{'ratio':>7}  verdict")
    for k, expect in ((4, (True, True, True, False)), (5, (True, True, True, True))):
        j1, nk = knot_jumps(cg, k, n_cp, EPS)
        j2, _ = knot_jumps(cg, k, n_cp, EPS / 10)
        for i, (name, cont) in enumerate(zip(("γ", "γ_s", "γ_ss", "γ_sss"), expect)):
            ratio = j1[i] / j2[i] if j2[i] > 0 else float("inf")
            # continuous ⇒ ratio ~10 ; discontinuous ⇒ ratio ~1
            ok = (ratio > 5.0) if cont else (ratio < 2.0)
            bad += 0 if ok else 1
            print(f"   {k:>3} {nk:>6} {name:>6} {j1[i]:>11.3e} {j2[i]:>13.3e} {ratio:>7.2f}  "
                  f"{'continuous' if cont else 'JUMPS (expected)'}  {'OK' if ok else 'FAIL'}")
    print("   → k=5 buys one more continuous derivative IN s. It does not by itself make the")
    print("     composite p(t) C^2 in the control points unless k_tmp is raised too (T05b).")
    return bad


def check_temporal_is_separate() -> int:
    print("\nT05b physical time: x(t) continuity is governed by k_tmp, NOT by k")
    cgs, cds, _, _ = o5.load_init_agents()
    T = float(CONFIG["traj_duration"])
    cd = cds[0].detach().clone()
    print(f"   {'k_tmp':>6} {'jump x':>11} {'jump ẋ':>11} {'jump ẍ (FD)':>13}  verdict")
    bad = 0
    for k_tmp in (3, 4):
        tr = gh.make_trajectory(cgs[0], cd, T, k=int(CONFIG["k"]), k_tmp=k_tmp,
                                reparam="spline")
        assert tr.spatial.k == int(CONFIG["k"]), "spatial order must follow `k`"
        assert tr.temporal.k == k_tmp, "temporal order must follow `k_tmp`"
        # Sample at the temporal spline's OWN interior knots (u = 0.5 is generally not one,
        # and sampling a smooth point would report every derivative as continuous).
        e = torch.tensor([1e-3], dtype=_T)
        jx = jd = jdd = 0.0
        for u in _interior_knots(cd.numel(), k_tmp):
            t0 = torch.tensor([u * T], dtype=_T)
            d2 = lambda tt: (tr.temporal.x_dot(tt + e) - tr.temporal.x_dot(tt - e)) / (2 * 1e-3)
            jx = max(jx, float((tr.temporal.x(t0 + e) - tr.temporal.x(t0 - e)).abs()))
            jd = max(jd, float((tr.temporal.x_dot(t0 + e) - tr.temporal.x_dot(t0 - e)).abs()))
            jdd = max(jdd, float((d2(t0 + e) - d2(t0 - e)).abs()))
        # Same ratio criterion: C^(k_tmp-2). k_tmp=3 ⇒ C^1: x and ẋ continuous, ẍ does NOT
        # shrink with e; k_tmp=4 ⇒ C^2: ẍ shrinks too.
        # The FD stencil must stay on ONE side of the knot, so its step is eval_e/10 -- with a
        # fixed coarser step the stencil spans the knot and every derivative looks continuous.
        def xddot(tt, hh):
            return (tr.temporal.x_dot(tt + hh) - tr.temporal.x_dot(tt - hh)) / (2 * hh)

        def jump_dd(eval_e):
            out = 0.0
            for u in _interior_knots(cd.numel(), k_tmp):
                t0 = torch.tensor([u * T], dtype=_T)
                hh = eval_e / 10.0
                out = max(out, float((xddot(t0 + eval_e, hh) - xddot(t0 - eval_e, hh)).abs()))
            return out

        jdd, jdd2 = jump_dd(1e-3), jump_dd(1e-4)
        ratio = jdd / jdd2 if jdd2 > 0 else float("inf")
        cont_dd = k_tmp >= 4
        ok = jx < 1e-2 and jd < 1e-2 and ((ratio > 5.0) if cont_dd else (ratio < 2.0))
        bad += 0 if ok else 1
        print(f"   {k_tmp:>6} {jx:>11.3e} {jd:>11.3e} {jdd:>13.3e} {ratio:>7.2f}  "
              f"{'C^2: ẍ continuous' if cont_dd else 'C^1: ẍ JUMPS'}  {'OK' if ok else 'FAIL'}")
    print("   → with k_tmp=3 (degree 2) the reparam is C^1, so p̈ is discontinuous even for a")
    print("     C^3 spatial curve. Do not read 'k=5' as 'C^2 acceleration in physical time'.")
    return bad


def check_split_independent() -> int:
    print("\nT05c k_sp / k_tmp are independent")
    cgs, cds, _, _ = o5.load_init_agents()
    tr = gh.make_trajectory(cgs[0], cds[0], float(CONFIG["traj_duration"]), k=5, k_tmp=3,
                            reparam="spline")
    ok = tr.spatial.k == 5 and tr.temporal.k == 3
    print(f"   make_trajectory(k=5, k_tmp=3) -> spatial.k={tr.spatial.k}, "
          f"temporal.k={tr.temporal.k}  {'OK' if ok else 'FAIL'}")
    tr_def = gh.make_trajectory(cgs[0], cds[0], float(CONFIG["traj_duration"]), k=5,
                                reparam="spline")
    ok2 = tr_def.temporal.k == 5      # k_tmp defaults to k
    print(f"   default k_tmp -> temporal.k={tr_def.temporal.k} (expected 5)  "
          f"{'OK' if ok2 else 'FAIL'}")
    return 0 if (ok and ok2) else 1


def main() -> int:
    bad = check_split_independent() + check_spatial_continuity() + check_temporal_is_separate()
    print(f"\n{'ALL OK' if bad == 0 else f'{bad} FAILED'}")
    assert bad == 0, f"{bad} spline-order check(s) failed"
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
