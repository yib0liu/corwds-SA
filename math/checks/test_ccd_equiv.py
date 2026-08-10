"""Equivalence + timing: new cpp max_step_size_ccd vs old (cpp wall + python coll).

  python checks/test_ccd_equiv.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grad_hess as gh
import grad_hess_cpp as ghc
import optimizer5 as o5
from trajectory import make_trajectory
from utils import unpack


def old_max_step_size(pb, x0, x1, free_a):
    """Previous implementation: cpp wall over free agents, then python coll."""
    p0 = np.asarray(x0, dtype=np.float64).reshape(-1)
    p1 = np.asarray(x1, dtype=np.float64).reshape(-1)
    num_checks, num_iters, dist_tol = 5, 20, 1e-5
    if not free_a:
        return 1.0
    trajs0 = pb._traj_from_flat(pb.unmask(p0))
    trajs1 = pb._traj_from_flat(pb.unmask(p1))
    alpha = ghc.max_step_size_wall(
        [trajs0[i] for i in free_a], [trajs1[i] for i in free_a], pb.sdf,
        dist_tol=dist_tol, num_checks=num_checks, num_iters=num_iters,
    )
    w_coll = float((list(pb.weights) + [0.0] * 8)[4])
    n_ag = len(pb.n_cgs)
    if w_coll > 0.0 and n_ag >= 2:
        offs = pb._offs

        def _trajs_at(a):
            mid = float(a) * p1 + (1.0 - float(a)) * p0
            flat = pb.unmask(mid)
            out = list(trajs0)
            for ai in free_a:
                cg, cd = unpack(
                    torch.as_tensor(flat[offs[ai]:offs[ai + 1]], dtype=pb.cgs[ai].dtype),
                    pb.n_cgs[ai], pb.n_cds[ai],
                )
                out[ai] = make_trajectory(cg, cd, pb.duration, k=pb.k, reparam=pb.reparam)
            return out

        alpha = gh.max_step_size_coll(
            trajs0, _trajs_at, pb.t_coll, [list(range(n_ag))],
            alpha0=float(alpha), dist_tol=dist_tol, num_checks=num_checks, num_iters=num_iters,
            free_agents=free_a,
        )
    return float(alpha)


def main():
    pb = o5.Problem()
    n = len(pb.n_cgs)
    pin = pb._mask.copy()
    offs = pb._offs
    print(f"agents={n} dof={pb._x_full.size}")

    rng = np.random.default_rng(0)
    cases = []
    for free_a in ([0, 1, 2], list(range(0, n, 7)), list(range(n)), [5]):
        for w_coll in (1.0, 0.0):
            for scale in (1e-3, 1e-2, 1e-1, 1.0):
                cases.append((free_a, w_coll, scale))

    bad = 0
    t_old = t_new = 0.0
    for free_a, w_coll, scale in cases:
        m = np.zeros_like(pin)
        for ai in free_a:
            m[offs[ai]:offs[ai + 1]] = pin[offs[ai]:offs[ai + 1]]
        pb._mask = m
        w = list(pb.weights)
        w[4] = w_coll
        pb.weights = w

        x0 = pb.mask(pb._x_full)
        x1 = x0 + scale * rng.standard_normal(x0.size)

        t = time.perf_counter()
        a_old = old_max_step_size(pb, x0, x1, free_a)
        dt_old = time.perf_counter() - t
        t_old += dt_old

        t = time.perf_counter()
        a_new = pb.max_step_size(x0, x1)
        dt_new = time.perf_counter() - t
        t_new += dt_new

        ok = a_old == a_new
        bad += 0 if ok else 1
        print(f"  free={len(free_a):3d} w_coll={w_coll} scale={scale:<6g} "
              f"old={a_old:<12g} new={a_new:<12g} {'ok' if ok else 'MISMATCH'}  "
              f"t_old={dt_old * 1e3:8.2f}ms t_new={dt_new * 1e3:7.2f}ms")

    pb._mask = pin
    print(f"\ncases={len(cases)} mismatches={bad}")
    print(f"old total {t_old:.3f}s  |  new total {t_new:.3f}s  |  speedup {t_old / max(t_new, 1e-12):.1f}x")


if __name__ == "__main__":
    main()
