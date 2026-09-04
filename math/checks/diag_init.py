"""Is a state feasible for the barriers? Wall clearance + pairwise space-time distance.

  python checks/diag_init.py                  # the waypoint init
  python checks/diag_init.py --solo           # ... and again after round-1 solo
  python checks/diag_init.py --run logs/opt5# a finished run's cg_cd_opt.json

Collision contact is 2*coll_tau (clog(d - 2*coll_tau, coll_x0), mirroring the wall's
clog(d_sdf - d_wall, wall_x0)): d <= contact is the 1e9 dead branch with zero derivatives,
contact < d <= contact + coll_x0 is the active band, above that the term is exactly 0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

MATH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MATH))

import grid_sdf as gsdf  # noqa: E402
from trajectory import make_trajectory  # noqa: E402
from utils import CONFIG, pair_min_dists  # noqa: E402


def _make(cg, cd) -> object:
    return make_trajectory(
        torch.as_tensor(cg, dtype=torch.float64), torch.as_tensor(cd, dtype=torch.float64),
        float(CONFIG["traj_duration"]), k=int(CONFIG["k"]), reparam=str(CONFIG["reparam"]),
    )


def report(trajs, t_coll, sdf, tag: str) -> None:
    n = len(trajs)
    d_wall = float(CONFIG["d_wall"])
    x0 = float(CONFIG.get("coll_x0", CONFIG["wall_x0"]))
    contact = 2.0 * float(CONFIG["coll_tau"])
    s_nodes = torch.linspace(0.0, 1.0, 200, dtype=torch.float64)
    with torch.no_grad():
        P = torch.stack([tr.p(t_coll) for tr in trajs])
        G = torch.stack([tr.spatial.gamma(s_nodes) for tr in trajs])
        dist = sdf.distance(G.reshape(-1, 2)).reshape(n, -1)
    inside = (dist <= 0.0).any(dim=1)
    margin = (dist - d_wall).min(dim=1).values
    dmin = pair_min_dists(P)
    d0 = pair_min_dists(P[:, :1])          # t = 0 only: the generator's min_start_sep
    dead = int((dmin <= contact).sum())
    band = int(((dmin > contact) & (dmin <= contact + x0)).sum())

    print(f"\n=== {tag} ===")
    print(f"wall: inside obstacle {int(inside.sum())}/{n}, violating d_wall={d_wall} "
          f"{int((margin < 0).sum())}/{n}, min(sdf-d_wall)={float(margin.min()):+.4f}"
          + (f"  inside ids {torch.nonzero(inside).ravel().tolist()[:20]}" if inside.any() else ""))
    print(f"coll: pairs={dmin.numel()}  contact={contact:.2f}  band=({contact:.2f}, "
          f"{contact + x0:.2f}]  n_t={t_coll.numel()}")
    print(f"      min d(t=0)={float(d0.min()):.4f}   min over t={float(dmin.min()):.4e}")
    print(f"      dead (d<=contact, no gradient)={dead}   in band={band}   "
          f"inactive={dmin.numel() - dead - band}")
    q = torch.tensor([0.0, 0.005, 0.01, 0.02, 0.05, 0.25, 0.5], dtype=torch.float64)
    print(f"      quantiles {q.tolist()} = {[round(float(v), 4) for v in torch.quantile(dmin, q)]}")
    print(f"      {'FEASIBLE' if dead == 0 and not inside.any() else 'INFEASIBLE'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--solo", action="store_true", help="also run round-1 solo, then re-check")
    ap.add_argument("--run", type=str, default=None, help="check a run's cg_cd_opt.json instead")
    ap.add_argument("--n_t", type=int, default=None,
                    help="time samples (default: traj_init.coll_n_t(), the CFL-derived count)")
    ns = ap.parse_args()

    import optimizer5 as o5
    import traj_init

    sdf = gsdf.load_sdf(CONFIG["map_path"])
    dur = float(CONFIG["traj_duration"])
    horizon = min(float(CONFIG.get("coll_horizon", dur)), dur)
    t_coll = (torch.linspace(0.0, horizon, ns.n_t, dtype=torch.float64)
              if ns.n_t else traj_init.coll_nodes())

    if ns.run:
        cc = json.loads((MATH / ns.run / "cg_cd_opt.json").read_text())
        report([_make(cg, cd) for cg, cd in zip(cc["cg"], cc["cd"])], t_coll, sdf, ns.run)
        return

    cgs, cds, p_stars, _ = o5.load_init_agents()
    print(f"agents={len(cgs)} map={CONFIG['map_path']} coll_tau={CONFIG['coll_tau']} "
          f"d_wall={CONFIG['d_wall']} coll_x0={CONFIG['coll_x0']} (collision barrier: clog)")
    report([_make(cg, cd) for cg, cd in zip(cgs, cds)], t_coll, sdf, "waypoint init (before solo)")

    if ns.solo:
        import polysolve
        from utils import unpack_batch

        w_solo = (list(CONFIG["weights"]) + [0.0] * 8)[:8]
        w_solo[5] = 0.0
        opts = {"solver": "Newton", "max_iterations": int(CONFIG["opt2_sub_iters"]),
                "allow_out_of_iterations": True, "grad_norm_tol": float(CONFIG["grad_norm_tol"])}
        linear = {"solver": str(CONFIG.get("linear_solver", "Eigen::SimplicialLDLT"))}
        pb = o5.Problem(cgs, cds, p_stars, [], w_solo)
        x_full, n_cgs, n_cds = pb._x_full.copy(), pb.n_cgs, pb.n_cds
        for ai in range(len(cgs)):
            cg_i, cd_i = unpack_batch(torch.as_tensor(x_full), n_cgs, n_cds)
            solo = o5.Problem(cg_i, cd_i, p_stars, [], w_solo, free_agents=[ai])
            solo.log_steps = False
            x, _ = polysolve.minimize(solo, solo.mask(x_full), opts, linear,
                                      log_level=polysolve.LogLevel.error)
            x_full = solo.unmask(x)
        cg_f, cd_f = unpack_batch(torch.as_tensor(x_full), n_cgs, n_cds)
        report([_make(cg, cd) for cg, cd in zip(cg_f, cd_f)], t_coll, sdf, "after round-1 solo")


if __name__ == "__main__":
    main()
