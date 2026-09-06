"""DOF vs. the two control-point spacings.

`cp_spacing_cg_m` and `cp_spacing_cd_m` are pure sizing knobs -- nothing differentiates through
them -- so their only observable effect is the free-DOF count the solver then has to carry. This
sweeps them over one agent set and prints the resulting n_cg / n_cd / DOF, which is the number
that drives Hessian nnz and therefore wall time.

A* runs once: waypoints do not depend on either spacing, only on `wp_seg`.

    python checks/diag_cp_spacing.py                      # sweep cd, cg fixed at config value
    python checks/diag_cp_spacing.py --cg 5 8 --cd 5 10 20
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import traj_init  # noqa: E402
from utils import CONFIG  # noqa: E402
from agent_init import load_agents_init  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cg", nargs="*", type=float, default=None)
    ap.add_argument("--cd", nargs="*", type=float, default=[5.0, 8.0, 12.0, 20.0, 30.0])
    ap.add_argument("--init", default=None, help="override agents_init_path")
    a = ap.parse_args()

    init_path = a.init or CONFIG["agents_init_path"]
    payload = load_agents_init(init_path)
    agents = payload["agents"]
    wps = traj_init.plan_waypoints(
        [ag["start"] for ag in agents], [ag["end"] for ag in agents],
        wp_seg=float(CONFIG["wp_seg"]), map_path=payload.get("map_path"),
    )
    n = len(agents)
    print(f"{init_path}: {n} agents, wp_seg={CONFIG['wp_seg']}")
    print(f"{'cg':>6} {'cd':>6} | {'n_cg':>12} {'n_cd':>12} | {'DOF':>7} {'DOF/ag':>7}")
    print("-" * 62)

    cg_list = a.cg if a.cg else [float(CONFIG["cp_spacing_cg_m"])]
    base_cg, base_cd = CONFIG["cp_spacing_cg_m"], CONFIG["cp_spacing_cd_m"]
    try:
        for scg in cg_list:
            for scd in a.cd:
                CONFIG["cp_spacing_cg_m"], CONFIG["cp_spacing_cd_m"] = scg, scd
                cgs, cds = traj_init.init_from_waypoints(wps)
                ncg = [c.numel() for c in cgs]
                ncd = [c.numel() for c in cds]
                # numel, NOT control-point count: c_g is already flat, so its 2 coords per point
                # are counted here. Multiplying by 2 again double-counts space -- that bug made
                # the temporal knob look far weaker than it is. Matches optimizer5's `n_cg + n_cd`.
                dof = sum(g + d for g, d in zip(ncg, ncd))
                print(f"{scg:>6.1f} {scd:>6.1f} | {min(ncg):>5}..{max(ncg):<5} "
                      f"{min(ncd):>5}..{max(ncd):<5} | {dof:>7} {dof / n:>7.1f}")
    finally:
        CONFIG["cp_spacing_cg_m"], CONFIG["cp_spacing_cd_m"] = base_cg, base_cd


if __name__ == "__main__":
    main()
