"""T02 -- the velocity term's max(||p_dot||, eps) clamp: value, gradient and Hessian must
describe ONE function.

The density is h(s) with s = max(||p_dot||, eps). On the open ball ||p_dot|| < eps it is the
constant h(eps), so gradient and Hessian are identically zero there. Before the fix the
analytic path instead returned h'(eps)/eps ~ -41 per node (a spurious 1/eps factor), and it
disagreed with autograd, which uses clamp_min's zero subgradient.

Tests, in the order the spec asks for:
  1. scalar oracle  : an independent h(s) (numpy, no torch) vs gh._vel_box_d1_d2 by FD;
  2. flat ball      : ||p_dot|| == 0 and ||p_dot|| ~ 0.9 eps -> analytic g/H and cpp g/H are 0;
  3. local constancy: a perturbation that STAYS inside the ball must not move E at all, while
                      one that leaves it must -- which is why an oversized FD step cannot be
                      used to argue the local derivative is non-zero;
  4. normal speed   : analytic vs autograd on the real trajectory.

    python checks/test_velocity_clamp.py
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
from trajectory import make_trajectory  # noqa: E402
from utils import CONFIG  # noqa: E402

EPS = 1e-12   # the clamp radius; grad_hess_cpp passes it, config.yml has no key for it
FD_REL_TOL = 1.0e-6


def h_scalar(s: float, v_min: float, v_max: float, beta: float) -> float:
    """Independent oracle for (softplus(beta*u)/beta)^2, in plain numpy -- no torch, no gh."""
    lo = np.logaddexp(0.0, beta * (v_min - s)) / beta
    hi = np.logaddexp(0.0, beta * (s - v_max)) / beta
    return float(lo * lo + hi * hi)


def _h1(s, v_min, v_max, beta):
    return float(gh._vel_box_d1_d2(torch.tensor(s, dtype=torch.float64), v_min, v_max, beta)[0])


def _h2(s, v_min, v_max, beta):
    return float(gh._vel_box_d1_d2(torch.tensor(s, dtype=torch.float64), v_min, v_max, beta)[1])


def rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def close(a: float, b: float, rtol: float, atol: float) -> bool:
    """Relative, with an absolute floor so genuinely-underflowed terms (h(1.0) ~ 1e-110)
    are not judged by a relative error of 1.0."""
    return abs(a - b) <= rtol * max(abs(a), abs(b)) + atol


def _mkt(cg, cd, duration, k):
    return make_trajectory(cg, cd, duration, k=k, reparam=CONFIG["reparam"])


def check_scalar_oracle(v_min, v_max, beta) -> int:
    print("1. scalar oracle: gh._vel_box_d1_d2 vs central FD of an independent h(s)")
    print(f"   {'speed':>10} {'h1':>14} {'h1_fd':>14} {'rel':>9} {'h2':>14} {'h2_fd':>14} {'rel':>9}")
    bad = 0
    for s in (0.05, 0.5, 1.0, 2.0, 2.05, 2.5, 3.0):
        e = max(1e-7, abs(s) * 1e-6)
        h1_fd = (h_scalar(s + e, v_min, v_max, beta) - h_scalar(s - e, v_min, v_max, beta)) / (2 * e)
        h2_fd = (_h1(s + e, v_min, v_max, beta) - _h1(s - e, v_min, v_max, beta)) / (2 * e)
        r1, r2 = rel(_h1(s, v_min, v_max, beta), h1_fd), rel(_h2(s, v_min, v_max, beta), h2_fd)
        bad += 0 if (close(_h1(s, v_min, v_max, beta), h1_fd, FD_REL_TOL, 1e-12)
                     and close(_h2(s, v_min, v_max, beta), h2_fd, FD_REL_TOL, 1e-12)) else 1
        print(f"   {s:>10.3f} {_h1(s, v_min, v_max, beta):>14.6e} {h1_fd:>14.6e} {r1:>9.2e} "
              f"{_h2(s, v_min, v_max, beta):>14.6e} {h2_fd:>14.6e} {r2:>9.2e}")
    hp = _h1(EPS, v_min, v_max, beta)
    print(f"   h'(eps)={hp:.8e}  ->  old unclamped curvature h'(eps)/eps={hp / EPS:.6e} "
          f"(true value inside the ball: 0)")
    return bad


def _scale_cd_to_speed(cg, cd_const, target, t, duration, k):
    """Constant cd gives x_dot = 0. Geometric-bisect a tiny slope so max||p_dot|| < target."""
    ramp = torch.arange(cd_const.numel(), dtype=cd_const.dtype) / cd_const.numel()
    lo, hi = 1e-20, 1e-6
    for _ in range(100):
        mid = (lo * hi) ** 0.5
        sp = float(_mkt(cg, cd_const + mid * ramp, duration, k).p_dot(t).norm(dim=-1).max())
        if sp < target:
            lo = mid
        else:
            hi = mid
    return cd_const + lo * ramp


def check_flat_ball(cg, cd, t, duration, k, v_min, v_max, beta, state) -> int:
    print("\n2. flat ball ||p_dot|| < eps: analytic and cpp gradient/Hessian must be 0")
    bad = 0
    flat_cds = [torch.full_like(c, 0.5) for c in state[1]]
    cases = [("||p_dot||=0", flat_cds[0])]
    cases.append(("||p_dot||~0.9eps", _scale_cd_to_speed(cg, flat_cds[0], 0.9 * EPS, t, duration, k)))
    for tag, cd_flat in cases:
        tr = _mkt(cg, cd_flat, duration, k)
        speed = float(tr.p_dot(t).norm(dim=-1).max())
        gnorm = float(gh.ana_grad_velocity(tr, t, v_min=v_min, v_max=v_max, vel_beta=beta).norm())
        hnorm = float(gh.ana_hess_velocity(tr, t, v_min=v_min, v_max=v_max,
                                           vel_beta=beta).abs().max())
        in_ball = speed < EPS
        ok = (not in_ball) or (gnorm == 0.0 and hnorm == 0.0)
        bad += 0 if ok else 1
        print(f"   {tag:<18} max||p_dot||={speed:.6e} (eps={EPS:g}, inside={in_ball})  "
              f"|g|={gnorm:.3e} |H|={hnorm:.3e}  {'OK' if ok else 'FAIL'}")
        if in_ball:
            bad += _check_cpp_velocity_flat(state, [torch.full_like(c, 0.5) for c in state[1]])
    return bad


def _check_cpp_velocity_flat(state, flat_cds) -> int:
    """cpp grad/hess of the full objective with weights=[1,0,...,0] must be identically 0."""
    cgs, _, p_stars, attr = state
    w = [1.0] + [0.0] * 7
    pb = o5.Problem(cgs, flat_cds, p_stars, attr, w, float(CONFIG["coll_horizon"]))
    trajs = pb._traj_from_flat(pb._x_full)
    g_py = gh.ana_grad_full(trajs, pb.p_stars, **pb._kw).numpy()
    g_cpp = ghc.ana_grad_full(trajs, pb.p_stars, **pb._kw).numpy()
    H_py = gh.ana_hess_full(trajs, pb.p_stars, **pb._kw).numpy()
    H_cpp = ghc.ana_hess_full(trajs, pb.p_stars, **pb._kw).numpy()
    gp, gc = float(np.abs(g_py).max()), float(np.abs(g_cpp).max())
    hp, hc = float(np.abs(H_py).max()), float(np.abs(H_cpp).max())
    ok = gp == 0.0 and gc == 0.0 and hp == 0.0 and hc == 0.0
    print(f"      cpp: |g_py|={gp:.3e} |g_cpp|={gc:.3e} |H_py|={hp:.3e} |H_cpp|={hc:.3e}  "
          f"{'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


def check_local_constancy(cg, cd, t, duration, k, v_min, v_max, beta) -> int:
    print("\n3. local constancy: a step INSIDE the ball must not move E; one OUTSIDE must")
    cd0 = torch.full_like(cd, 0.5)
    e0 = float(gh.energy_velocity(_mkt(cg, cd0, duration, k), t, v_min=v_min, v_max=v_max,
                                  vel_beta=beta))
    ramp = torch.arange(cd0.numel(), dtype=cd0.dtype) / cd0.numel()
    bad = 0
    for tag, delta, should_move in (("inside", 1e-13, False), ("outside", 1e-3, True)):
        tr1 = _mkt(cg, cd0 + delta * ramp, duration, k)
        sp = float(tr1.p_dot(t).norm(dim=-1).max())
        e1 = float(gh.energy_velocity(tr1, t, v_min=v_min, v_max=v_max, vel_beta=beta))
        moved = e1 != e0
        ok = moved == should_move
        bad += 0 if ok else 1
        print(f"   step {tag:<8} delta={delta:<8g} max||p_dot||={sp:.3e}  E={e1:.17e}  "
              f"moved={moved} (expected {should_move})  {'OK' if ok else 'FAIL'}")
    return bad


def check_normal_speed(traj, t, v_min, v_max, beta) -> int:
    print("\n4. normal speed: analytic vs autograd")
    g_a = gh.ana_grad_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=beta)
    g_u = gh.auto_grad_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=beta)
    gr = rel(float(g_a.norm()), float(g_u.norm()))
    H_a = gh.ana_hess_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=beta)
    H_u = gh.auto_hess_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=beta)
    hr = rel(float(H_a.abs().max()), float(H_u.abs().max()))
    bad = 0 if (gr <= 1e-6 and hr <= 1e-4) else 1
    print(f"   grad rel={gr:.3e} (tol 1e-6)   hess rel={hr:.3e} (tol 1e-4)  "
          f"{'OK' if bad == 0 else 'FAIL'}")
    return bad


def main() -> int:
    v_min, v_max = float(CONFIG["v_min"]), float(CONFIG["v_max"])
    beta = float(CONFIG["vel_beta"])
    duration, k = float(CONFIG["traj_duration"]), int(CONFIG["k"])
    t = torch.linspace(0.0, duration, int(CONFIG["viz_n_t"]), dtype=torch.float64)

    state = o5.load_init_agents()
    cgs, cds = state[0], state[1]
    traj = _mkt(cgs[0], cds[0], duration, k)
    print(f"velocity soft box: v_min={v_min} v_max={v_max} beta={beta} eps={EPS:g}")
    print(f"real trajectory max||p_dot||={float(traj.p_dot(t).norm(dim=-1).max()):.4f}")

    bad = 0
    bad += check_scalar_oracle(v_min, v_max, beta)
    bad += check_flat_ball(cgs[0], cds[0], t, duration, k, v_min, v_max, beta, state)
    bad += check_local_constancy(cgs[0], cds[0], t, duration, k, v_min, v_max, beta)
    bad += check_normal_speed(traj, t, v_min, v_max, beta)
    print(f"\n{'ALL OK' if bad == 0 else f'{bad} FAILED'}")
    assert bad == 0, f"{bad} velocity-clamp check(s) failed"
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
