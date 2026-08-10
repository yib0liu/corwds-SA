"""Flat-array glue == Trajectory glue (bitwise), and how much faster.

  python checks/test_flat_glue.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grad_hess_cpp as ghc
import optimizer5 as o5


def main():
    pb = o5.Problem()
    n = len(pb.n_cgs)
    pin = pb._mask.copy()
    offs = pb._offs
    pb.coll_groups = [list(range(n))]
    rng = np.random.default_rng(0)

    bad = 0
    for nfree in (1, 3, 13, 20, 100):
        free_a = sorted(rng.choice(n, nfree, replace=False).tolist())
        m = np.zeros_like(pin)
        for ai in free_a:
            m[offs[ai] : offs[ai + 1]] = pin[offs[ai] : offs[ai + 1]]
        pb._mask = m
        x = pb.mask(pb._x_full)
        kw = pb._energy_kwargs()
        flat = pb.unmask(x)
        trajs = pb._traj_from_flat(flat)
        cgs, cds = pb._split_flat(flat)

        e_old = ghc.energy_free(trajs, pb.p_stars, free_a, **kw)
        e_new = ghc.energy_free_flat(cgs, cds, pb._pxy, free_a, **pb._meta, **kw)
        g_old = ghc.ana_grad_free(trajs, pb.p_stars, free_a, **kw).numpy()
        g_new = ghc.grad_free_flat(cgs, cds, pb._pxy, free_a, **pb._meta, **kw)
        h_old = ghc.ana_hess_free(trajs, pb.p_stars, free_a, **kw).numpy()
        h_new = ghc.hess_free_flat(cgs, cds, pb._pxy, free_a, **pb._meta, **kw)

        de = abs(e_old - e_new)
        dg = float(np.max(np.abs(g_old - g_new)))
        dh = float(np.max(np.abs(h_old - h_new)))
        ok = de == 0.0 and dg == 0.0 and dh == 0.0
        bad += 0 if ok else 1

        reps = 20 if nfree < 100 else 5

        def t_of(fn):
            fn()
            t = time.perf_counter()
            for _ in range(reps):
                fn()
            return (time.perf_counter() - t) / reps

        t_e_o = t_of(lambda: ghc.energy_free(pb._traj_from_flat(flat), pb.p_stars, free_a, **kw))
        t_e_n = t_of(lambda: ghc.energy_free_flat(*pb._split_flat(flat), pb._pxy, free_a, **pb._meta, **kw))
        t_g_o = t_of(lambda: ghc.ana_grad_free(pb._traj_from_flat(flat), pb.p_stars, free_a, **kw))
        t_g_n = t_of(lambda: ghc.grad_free_flat(*pb._split_flat(flat), pb._pxy, free_a, **pb._meta, **kw))
        t_h_o = t_of(lambda: ghc.ana_hess_free(pb._traj_from_flat(flat), pb.p_stars, free_a, **kw))
        t_h_n = t_of(lambda: ghc.hess_free_flat(*pb._split_flat(flat), pb._pxy, free_a, **pb._meta, **kw))

        print(f"\n=== free={nfree:3d}  |Δ|: E={de:g} G={dg:g} H={dh:g}  {'OK' if ok else 'MISMATCH'}")
        for lab, o, nw in (("energy", t_e_o, t_e_n), ("grad", t_g_o, t_g_n), ("hess", t_h_o, t_h_n)):
            print(f"    {lab:<7s} traj {o*1e3:7.2f} ms -> flat {nw*1e3:7.2f} ms "
                  f"({(o-nw)*1e3:+.2f} ms, {o/max(nw,1e-12):.2f}x)")

    pb._mask = pin
    print(f"\nmismatches = {bad}")


if __name__ == "__main__":
    main()
