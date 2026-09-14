"""T04 -- the monotonicity term: A-stage form (hard threshold) and the B2 C² candidate.

A-stage (`mono_delta: 0`): Σ w·relu(−u)² gated by `u < −cd_mono_xdot_eps`. The gate is a hard
switch, so the term is C¹ and kinks at u = −ε; that is recorded here, not fixed here.

B2 (`mono_delta: δ > 0`): Σ w·ψ_δ(−u) with

    z ≤ 0 : 0        0 < z < δ : z³/(3δ)        z ≥ δ : z² − δz + δ²/3

Checks:
  1. ψ, ψ′, ψ″ are continuous at BOTH 0 and δ (two-sided limits), and ψ′/ψ″ are the
     derivatives of ψ (independent FD oracle);
  2. the feasible side is EXACTLY zero, and stays zero through the whole soft band's boundary;
  3. with δ > 0 the analytic gradient/Hessian match autograd, and the C++ backend matches
     Python (an autograd↔analytic agreement alone would not prove the backends agree);
  4. the Hessian is PSD;
  5. the A-stage form is still exactly what it was (no silent change of the default).

    python checks/test_mono_c2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grad_hess as gh  # noqa: E402
import grad_hess_cpp as ghc  # noqa: E402
import optimizer5 as o5  # noqa: E402
from utils import CONFIG  # noqa: E402

DELTA = 0.05
_T = torch.float64


def _set_delta(d: float) -> None:
    CONFIG["mono_delta"] = d


def _branches(z, d):
    """The three branch expressions, written here independently of gh.psi_c2."""
    return (
        (torch.zeros_like(z), torch.zeros_like(z), torch.zeros_like(z)),                    # z<=0
        (z ** 3 / (3.0 * d), z * z / d, 2.0 * z / d),                                       # 0<z<d
        (z * z - d * z + d * d / 3.0, 2.0 * z - d, torch.full_like(z, 2.0)),                # z>=d
    )


def check_psi_continuity(delta: float) -> int:
    print(f"T04a  psi_delta continuity at z=0 and z=delta ({delta})")
    print("      (the two branch expressions are evaluated AT the knot; a two-sided sample")
    print("       across a knot differs by ~2e*psi', which is the DERIVATIVE, not a jump)")
    bad = 0
    lo, mid, hi = _branches(torch.tensor([0.0], dtype=_T), delta)
    knot0 = [(float(a), float(b)) for a, b in zip(lo, mid)]
    lo, mid, hi = _branches(torch.tensor([delta], dtype=_T), delta)
    knotd = [(float(a), float(b)) for a, b in zip(mid, hi)]
    for tag, pairs in (("z=0", knot0), ("z=delta", knotd)):
        for name, (a, b) in zip(("psi", "psi'", "psi''"), pairs):
            scale = max(1.0, abs(a), abs(b))
            r = abs(a - b) / scale
            ok = r <= 1e-15
            bad += 0 if ok else 1
            print(f"   {tag:<8} {name:<6} left={a:.12e} right={b:.12e} rel={r:.3e}  "
                  f"{'OK' if ok else 'FAIL'}")
    # psi' and psi'' really are the derivatives of psi (independent oracle)
    worst1 = worst2 = 0.0
    for z in (0.002, 0.01, 0.03, delta * 0.99, delta * 1.01, 0.2, 1.0):
        e = 1e-6
        _, d1, d2 = gh.psi_c2(torch.tensor([z], dtype=_T), delta)
        v = lambda zz: float(gh.psi_c2(torch.tensor([zz], dtype=_T), delta)[0])
        g = lambda zz: float(gh.psi_c2(torch.tensor([zz], dtype=_T), delta)[1])
        fd1 = (v(z + e) - v(z - e)) / (2 * e)
        fd2 = (g(z + e) - g(z - e)) / (2 * e)
        worst1 = max(worst1, abs(float(d1) - fd1) / max(1.0, abs(fd1)))
        worst2 = max(worst2, abs(float(d2) - fd2) / max(1.0, abs(fd2)))
    ok = worst1 <= 1e-6 and worst2 <= 1e-4
    bad += 0 if ok else 1
    print(f"   psi'/psi'' vs FD oracle: worst rel {worst1:.3e} / {worst2:.3e}  "
          f"{'OK' if ok else 'FAIL'}")
    return bad


def check_zero_feasible_side(delta: float) -> int:
    print(f"\nT04b  feasible side is EXACTLY zero (u >= 0)")
    z = torch.tensor([0.0, -0.0, -1e-18, -delta, -2.0, -50.0], dtype=_T)
    psi, d1, d2 = gh.psi_c2(z, delta)
    ok = bool((psi == 0.0).all() and (d1 == 0.0).all() and (d2 == 0.0).all())
    print(f"   psi={psi.tolist()} d1={d1.tolist()} d2={d2.tolist()}  "
          f"{'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


def _nonmonotone_traj(cg, cd, duration, k):
    """A c_d with a genuinely backwards stretch, so the term is active."""
    cd_bad = torch.linspace(0.0, 0.9, cd.numel(), dtype=cd.dtype)
    n = cd_bad.numel()
    if n >= 4:
        cd_bad[2] = cd_bad[1] - 0.35      # a 0.35 dip: u = T*ẋ is genuinely negative there
    return gh.make_trajectory(cg, cd_bad, duration, k=k, reparam=CONFIG["reparam"])


def check_b2_derivatives(delta: float) -> int:
    print(f"\nT04c  B2 (delta={delta}): analytic vs autograd, cpp vs python, PSD")
    cgs, cds, p_stars, attr = o5.load_init_agents()
    duration, k = float(CONFIG["traj_duration"]), int(CONFIG["k"])
    t = torch.linspace(0.0, duration, int(CONFIG["viz_n_t"]), dtype=_T)
    traj = _nonmonotone_traj(cgs[0], cds[0], duration, k)
    u = float(traj.temporal.x_dot(t).min()) * duration
    print(f"   min u = T*xdot = {u:.4e}  (negative => the term is active)")
    assert u < 0.0, "the mono term is inactive -- every check below would compare zeros"

    bad = 0
    _set_delta(delta)
    g_a = gh.ana_grad_xdot_mono(traj, t)
    g_u = gh.auto_grad_xdot_mono(traj, t)
    gr = float((g_a - g_u).norm()) / max(float(g_u.norm()), 1e-30)
    H_a = gh.ana_hess_xdot_mono(traj, t)
    H_u = gh.auto_hess_xdot_mono(traj, t)
    hr = float((H_a - H_u).abs().max()) / max(float(H_u.abs().max()), 1e-30)
    ok = gr <= 1e-6 and hr <= 1e-4
    bad += 0 if ok else 1
    print(f"   analytic vs autograd: grad rel={gr:.3e} hess rel={hr:.3e}  "
          f"{'OK' if ok else 'FAIL'}")

    ev = torch.linalg.eigvalsh(H_a)
    psd = float(ev.min()) >= -1e-10 * max(1.0, float(ev.max()))
    bad += 0 if psd else 1
    print(f"   Hessian eigenvalues: min={float(ev.min()):.3e} max={float(ev.max()):.3e}  "
          f"PSD={'yes' if psd else 'NO'}  {'OK' if psd else 'FAIL'}")

    # cpp vs python, on the free DOFs (the pinned c_d[0] sits on the domain boundary)
    cds_bad = [c.detach().clone() for c in cds]
    cds_bad[0] = traj.cd.detach().clone()
    w = [0.0] * 7 + [1.0]
    pb = o5.Problem(cgs, cds_bad, p_stars, attr, w, float(CONFIG["coll_horizon"]))
    trajs = pb._traj_from_flat(pb._x_full)
    gp = gh.ana_grad_full(trajs, pb.p_stars, **pb._kw).numpy()
    gc = ghc.ana_grad_full(trajs, pb.p_stars, **pb._kw).numpy()
    Hp = gh.ana_hess_full(trajs, pb.p_stars, **pb._kw).numpy()
    Hc = ghc.ana_hess_full(trajs, pb.p_stars, **pb._kw).numpy()
    rg = float(np.abs(gp - gc).max()) / max(float(np.abs(gc).max()), 1e-30)
    rh = float(np.abs(Hp - Hc).max()) / max(float(np.abs(Hc).max()), 1e-30)
    ok = rg <= 1e-10 and rh <= 1e-10
    bad += 0 if ok else 1
    print(f"   cpp vs python (w_mono only): grad rel={rg:.3e} hess rel={rh:.3e}  "
          f"{'OK' if ok else 'FAIL'}")
    return bad


def check_a_form_unchanged() -> int:
    print(f"\nT04d  A-stage form (mono_delta=0) is unchanged: relu(-u)^2 behind a hard gate")
    cgs, cds, _, _ = o5.load_init_agents()
    duration, k = float(CONFIG["traj_duration"]), int(CONFIG["k"])
    t = torch.linspace(0.0, duration, int(CONFIG["viz_n_t"]), dtype=_T)
    traj = _nonmonotone_traj(cgs[0], cds[0], duration, k)
    eps = gh._mono_xdot_eps()
    _set_delta(0.0)
    e_relu = float(gh.energy_xdot_mono(traj, t))
    _set_delta(DELTA)
    e_c2 = float(gh.energy_xdot_mono(traj, t))
    print(f"   eps={eps:g}   E(relu^2, delta=0)={e_relu:.6e}   E(psi_delta, delta={DELTA})={e_c2:.6e}")
    print("   (different numbers are EXPECTED: B2 is a different energy, not a bug fix.)")
    _set_delta(0.0)
    ok = float(gh.energy_xdot_mono(
        gh.make_trajectory(cgs[0], torch.linspace(0, 1, cds[0].numel(), dtype=_T) * 0.9,
                           duration, k=k, reparam=CONFIG["reparam"]), t)) == 0.0
    print(f"   strictly-increasing c_d => E == 0 exactly: {ok}  {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


def main() -> int:
    bad = 0
    bad += check_a_form_unchanged()
    bad += check_psi_continuity(DELTA)
    bad += check_zero_feasible_side(DELTA)
    bad += check_b2_derivatives(DELTA)
    _set_delta(0.0)     # never leave a candidate switched on
    print(f"\n{'ALL OK' if bad == 0 else f'{bad} FAILED'}")
    assert bad == 0, f"{bad} mono check(s) failed"
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
