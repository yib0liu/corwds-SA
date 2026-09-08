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
from utils import CONFIG


def bench(label, fn, reps):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    dt = (time.perf_counter() - t) / reps
    print(f"  {label:<34s} {dt * 1e3:8.2f} ms")
    return dt


def main():
    cgs0, cds0, p_stars, attrs = o5.load_init_agents()
    weights = list(CONFIG["weights"])
    n = len(cgs0)

    n = len(cgs0)
    for nfree in sorted({min(13, n), n}):
        free_a = list(range(nfree))
        pb = o5.Problem(cgs0, cds0, p_stars, attrs, weights,
                        float(CONFIG["coll_horizon"]), free_agents=free_a)
        x = pb.mask(pb._x_full)
        reps = 20 if nfree < 100 else 5

        print(f"\n=== free agents = {nfree} (of {n}), free DOF = {x.size} ===")
        flat = pb.unmask(x)
        t_unmask = bench("unmask (numpy)", lambda: pb.unmask(x), 200)
        t_traj = bench("_traj_from_flat (100 Trajectory)", lambda: pb._traj_from_flat(flat), reps)
        trajs = pb._traj_from_flat(flat)
        kw = pb._kw
        t_args = bench("cg/cd extract (torch->numpy)", lambda: ([ghc._cg(t) for t in trajs], [ghc._cd(t) for t in trajs]), reps)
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

if __name__ == "__main__":
    main()
