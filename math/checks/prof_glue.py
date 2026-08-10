"""Where does value/gradient/hessian time go? (python glue vs cpp assemble)

    python checks/prof_glue.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grad_hess_cpp as ghc
import optimizer5 as o5


def bench(label, fn, reps):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    dt = (time.perf_counter() - t) / reps
    print(f"  {label:<34s} {dt * 1e3:8.2f} ms")
    return dt


def main():
    pb = o5.Problem()
    n = len(pb.n_cgs)
    pin = pb._mask.copy()
    offs = pb._offs
    pb.coll_groups = [list(range(n))]

    for nfree in (13, 20, 100):
        free_a = list(range(nfree))
        m = np.zeros_like(pin)
        for ai in free_a:
            m[offs[ai] : offs[ai + 1]] = pin[offs[ai] : offs[ai + 1]]
        pb._mask = m
        x = pb.mask(pb._x_full)
        reps = 20 if nfree < 100 else 5

        print(f"\n=== free agents = {nfree} (of {n}), free DOF = {x.size} ===")
        flat = pb.unmask(x)
        t_unmask = bench("unmask (numpy)", lambda: pb.unmask(x), 200)
        t_traj = bench("_traj_from_flat (100 Trajectory)", lambda: pb._traj_from_flat(flat), reps)
        trajs = pb._traj_from_flat(flat)
        kw = pb._energy_kwargs()
        t_args = bench("_common_args (torch->numpy)", lambda: ghc._common_args(trajs, pb.p_stars, kw), reps)
        t_e = bench("energy_free  (total)", lambda: ghc.energy_free(trajs, pb.p_stars, free_a, **kw), reps)
        t_g = bench("grad_free    (total)", lambda: ghc.ana_grad_free(trajs, pb.p_stars, free_a, **kw), reps)
        t_h = bench("hess_free    (total)", lambda: ghc.ana_hess_free(trajs, pb.p_stars, free_a, **kw), reps)
        t_val = bench("Problem.value   (end to end)", lambda: pb.value(x), reps)
        t_gra = bench("Problem.gradient(end to end)", lambda: pb.gradient(x), reps)
        t_hes = bench("Problem.hessian (end to end)", lambda: pb.hessian(x), reps)

        glue = t_unmask + t_traj + t_args
        print(f"  --> python glue per call = {glue * 1e3:.2f} ms "
              f"(unmask {t_unmask * 1e3:.2f} + traj {t_traj * 1e3:.2f} + args {t_args * 1e3:.2f})")
        for nm, tot, cpp in (("value", t_val, t_e), ("gradient", t_gra, t_g), ("hessian", t_hes, t_h)):
            print(f"      {nm:<9s} total {tot * 1e3:7.2f} ms | cpp+args {cpp * 1e3:7.2f} ms "
                  f"| glue share {(t_traj + t_args) / max(tot, 1e-12) * 100:5.1f}%")

    pb._mask = pin


if __name__ == "__main__":
    main()
