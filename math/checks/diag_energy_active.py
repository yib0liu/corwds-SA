"""Push every energy term into its ACTIVE band, then compare cpp against python.

Why: `check_cpp_full` runs on the init state, where most terms sit in their flat region and
contribute exactly 0 -- measured on a 6-agent problem, 5 of the 8 weights (tgt, wall, coll,
box, mono) are ZERO and vel is 7.9e-14, i.e. only `length` is really being compared. cpp vs
python agreeing on a field of zeros proves nothing.

This builds a state + kwargs where each term is provably non-zero (the magnitude is printed
as proof), then runs one full cpp-vs-python comparison on it.

Activation strategy -- the interesting ones are all "interior point / barrier" terms, which
are 0 until the state gets close enough to the constraint:
  box   c_d end points inside (0, x0) and (1-x0, 1)
  mono  c_d strictly decreasing, so ẋ < 0 somewhere
  tgt   c_g shifted, so the path no longer ends exactly on p_star
  wall  d_wall raised until a wall node enters the barrier band
  coll  coll_tau lowered until a pair enters the barrier band
  vel   v_max lowered until the speed box is violated
  attr  an explicit attraction group is supplied (config has none)
The three tunables are found by sweeping, so this does not depend on the map or the scene.

  python checks/diag_energy_active.py [--n 6]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grad_hess as gh  # noqa: E402
import grad_hess_cpp as ghc  # noqa: E402
import optimizer5 as o5  # noqa: E402
from utils import CONFIG  # noqa: E402

NAMES = ["vel", "len", "tgt", "wall", "coll", "attr", "box", "mono"]


def _rebuild(pb, cgs, cds):
    return [o5.make_trajectory(cg, cd, pb.duration, k=pb.k_sp,
                                       k_tmp=pb.k_tmp, reparam=pb.reparam)
            for cg, cd in zip(cgs, cds)]


def _first_active(values, fn):
    """First v in `values` putting the term in its BARRIER BAND: 0 < E < 1e6.

    The upper bound matters: a barrier is also non-zero (1e9 per node) when the state is
    already *inside* the dead zone, and comparing the two backends on a constant 1e9 is as
    meaningless as comparing them on 0. Only the band has real curvature.
    """
    for v in values:
        try:
            e = float(fn(v))
        except Exception:                                        # noqa: BLE001,S110
            continue
        if 0.0 < e < 1e6:
            return v, e
    return values[-1], float(fn(values[-1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()

    N = args.n
    cgs, cds, p_stars, attrs = o5.load_init_agents()
    cgs, cds, p_stars = cgs[:N], cds[:N], p_stars[:N]
    pb = o5.Problem(cgs, cds, p_stars, [], list(CONFIG["weights"]),
                    float(CONFIG["coll_horizon"]))
    kw = dict(pb._kw)
    x0b = pb.cd_box_x0
    trajs0 = pb._traj_from_flat(pb._x_full)

    print(f"agents={N}  wall_x0={pb.wall_x0}  coll_tau={pb.coll_tau}  cd_box_x0={x0b}  "
          f"v_max={pb.v_max}")

    # ---- A. what check_cpp_full compares today ----------------------------------------
    print("\n--- A. init state (what check_cpp_full compares today) ---")
    t0 = trajs0[0]
    init_vals = {
        "vel": float(gh.energy_velocity(t0, pb.t, v_min=pb.v_min, v_max=pb.v_max, vel_beta=pb.vel_beta)),
        "len": float(gh.energy_length(t0.spatial)),
        "tgt": float(gh.energy_target(t0.spatial, pb.p_stars[0])),
        "wall": float(gh.energy_wall(t0.spatial, pb.s, pb.sdf, pb.d_wall, pb.wall_x0)),
        "coll": float(gh.energy_collision(trajs0, pb.t_coll, pb.coll_tau, pb.pair_beta,
                                          coll_groups=kw["coll_groups"])),
        "attr": 0.0,
        "box": float(gh.energy_cd_penalty(t0.cd, box_weight=1.0, 
                                          box_x0=x0b, box_mode="clog")),
        "mono": float(gh.energy_xdot_mono(t0, pb.t)),
    }
    for k in NAMES:
        v = init_vals[k]
        print(f"  {k:>5}  E={v:>14.6e}   {'ACTIVE' if abs(v) > 1e-12 else 'ZERO  <- not compared'}")
    n_zero = sum(1 for k in NAMES if abs(init_vals[k]) <= 1e-12)
    print(f"  => {n_zero}/{len(NAMES)} terms contribute nothing at init")

    # ---- B. build the active state -----------------------------------------------------
    n_cd = t0.cd.numel()
    cd_act = torch.linspace(1.0 - 0.5 * x0b, 0.5 * x0b, n_cd, dtype=t0.cd.dtype)
    cgs_act = list(cgs)
    cgs_act[0] = cgs[0] + 0.37                     # shift agent 0: target no longer met
    cds_act = [cd_act] + list(cds[1:])
    trajs = _rebuild(pb, cgs_act, cds_act)
    a0 = trajs[0]

    v_max_a, e_vel = _first_active(
        [pb.v_max, 1.5, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02],
        lambda v: gh.energy_velocity(a0, pb.t, v_min=pb.v_min, v_max=v, vel_beta=pb.vel_beta))
    # Wide sweeps: shifting c_g above changes the clearances, and contact distance has to
    # approach a pair from BELOW (2*tau just under some pair distance), so tau must be able
    # to go up as well as down.
    d_wall_a, e_wall = _first_active(
        np.arange(0.05, 3.0, 0.02).tolist(),
        lambda d: gh.energy_wall(a0.spatial, pb.s, pb.sdf, float(d), pb.wall_x0))
    tau_a, e_coll = _first_active(
        np.arange(0.01, 3.0, 0.02).tolist(),
        lambda c: gh.energy_collision(trajs, pb.t_coll, float(c), pb.pair_beta,
                                      coll_groups=kw["coll_groups"]))

    kw_act = dict(kw)
    kw_act["v_max"] = v_max_a
    kw_act["d_wall"] = d_wall_a
    kw_act["coll_tau"] = tau_a
    kw_act["weights"] = [1.0] * 8
    kw_act["attraction_constraints"] = [([0, 1], 0.0, float(pb.duration))]

    print("\n--- B. constructed ACTIVE state ---")
    print(f"  c_d = decreasing ramp in [0.5*x0, 1-0.5*x0]   (box + mono)")
    print(f"  c_g shifted by 0.37                          (tgt)")
    print(f"  v_max  {pb.v_max} -> {v_max_a}")
    print(f"  d_wall {pb.d_wall} -> {d_wall_a}")
    print(f"  coll_tau {pb.coll_tau} -> {tau_a}   (+ explicit attraction group)")

    act_vals = {
        "vel": e_vel,
        "len": float(gh.energy_length(a0.spatial)),
        "tgt": float(gh.energy_target(a0.spatial, pb.p_stars[0])),
        "wall": e_wall,
        "coll": e_coll,
        "attr": float(gh.energy_attraction(trajs, pb.t_attr, pb.attr_sigma, pb.pair_beta,
                                           agent_indices=[0, 1])),
        "box": float(gh.energy_cd_penalty(a0.cd, box_weight=1.0, 
                                          box_x0=x0b, box_mode="clog")),
        "mono": float(gh.energy_xdot_mono(a0, pb.t)),
    }
    print()
    for k in NAMES:
        v = act_vals[k]
        print(f"  {k:>5}  E={v:>14.6e}   {'ACTIVE' if abs(v) > 1e-12 else 'STILL ZERO'}")

    # ---- C. the comparison that actually means something --------------------------------
    print("\n--- C. cpp vs python on the ACTIVE state (all weights = 1) ---")
    e_py = float(gh.energy_full(trajs, pb.p_stars, **kw_act))
    e_c = float(ghc.energy_full(trajs, pb.p_stars, **kw_act))
    g_py = np.asarray(gh.ana_grad_full(trajs, pb.p_stars, **kw_act))
    g_c = np.asarray(ghc.ana_grad_full(trajs, pb.p_stars, **kw_act))
    h_py = np.asarray(gh.ana_hess_full(trajs, pb.p_stars, **kw_act))
    h_c = np.asarray(ghc.ana_hess_full(trajs, pb.p_stars, **kw_act))
    d_g = float(np.abs(g_py - g_c).max())
    d_h = float(np.abs(h_py - h_c).max())
    print(f"  E_py  = {e_py:.10f}")
    print(f"  E_cpp = {e_c:.10f}    ΔE = {abs(e_py - e_c):.3e}")
    print(f"  ΔG = {d_g:.3e}   (|G|max = {np.abs(g_py).max():.3e})")
    print(f"  ΔH = {d_h:.3e}   (|H|max = {np.abs(h_py).max():.3e})")
    ok = d_g < 1e-8 * max(1.0, np.abs(g_py).max()) and d_h < 1e-8 * max(1.0, np.abs(h_py).max())
    print(f"\n  {'OK - cpp matches python on every active term' if ok else 'MISMATCH'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
