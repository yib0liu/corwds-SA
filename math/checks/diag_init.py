"""Diagnose infeasible init: wall penetration + pairwise overlap, before/after solo.

  python checks/diag_init.py            # init only (fast)
  python checks/diag_init.py --solo     # also run round-1 solo, then re-check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grid_sdf as gsdf
from utils import CONFIG, load_agents_init, n_spans2n_cp
from trajectory import make_trajectory
from waypoint_spline_init import init_spatial_cg_from_waypoints


def build_trajs():
    k = CONFIG["k"]
    dur = float(CONFIG["traj_duration"])
    spans = int(CONFIG["n_spans_spatial"])
    spans_t = int(CONFIG["n_spans_temporal"])
    payload = load_agents_init(CONFIG["agents_init_path"])
    trajs, p_stars = [], []
    for ag in payload["agents"]:
        wp = torch.as_tensor(ag["waypoints"], dtype=torch.float64)
        n_seg = max(int(wp.shape[0]) - 1, 1)
        cg = init_spatial_cg_from_waypoints(wp, spans_per_segment=spans, k=k)
        n_cd = n_spans2n_cp(n_seg * spans_t, k)
        cd = torch.linspace(0.0, 1.0 - 1e-3, n_cd) if CONFIG["reparam"] == "spline" else torch.zeros(0)
        trajs.append(make_trajectory(cg, cd, dur, k=k, reparam=CONFIG["reparam"]))
        p_stars.append(torch.as_tensor(ag.get("p_star", ag["end"]), dtype=cg.dtype))
    return trajs, p_stars


def report(trajs, t_coll, sdf, tag: str) -> None:
    n = len(trajs)

    d_wall = float(CONFIG["d_wall"])
    with torch.no_grad():
        P = torch.stack([tr.p(t_coll) for tr in trajs])  # (n, nt, 2)
    # ---- wall ----
    s_nodes = torch.linspace(0.0, 1.0, 200, dtype=torch.float64)
    with torch.no_grad():
        G = torch.stack([tr.spatial.gamma(s_nodes) for tr in trajs])
        dist = sdf.distance(G.reshape(-1, 2)).reshape(n, -1)
    inside = (dist <= 0.0).any(dim=1)
    margin = (dist - d_wall).min(dim=1).values
    print(f"\n=== {tag} ===")
    print(f"wall: agents inside obstacle (sdf<=0): {int(inside.sum())}/{n}")
    print(f"      agents violating d_wall={d_wall}: {int((margin < 0).sum())}/{n}"
          f"   min(sdf-d_wall)={float(margin.min()):+.4f}")
    if int(inside.sum()):
        print(f"      inside ids: {torch.nonzero(inside).ravel().tolist()[:20]}")

    # ---- pairwise min distance over t_coll (vectorized, no per-edge recompute) ----
    diff = P.unsqueeze(0) - P.unsqueeze(1)              # (n, n, nt, 2)
    D = diff.norm(dim=-1).min(dim=-1).values            # (n, n) min over t
    iu = torch.triu_indices(n, n, offset=1)
    dmin = D[iu[0], iu[1]]
    tol = 1e-5
    n_pairs = dmin.numel()
    ov_tol = int((dmin <= tol).sum())
    print(f"coll: pairs={n_pairs}  min pair dist={float(dmin.min()):.3e}")
    print(f"      pairs with d<=dist_tol(1e-5)  : {ov_tol}   <-- CCD halves to 2^-20 if >0")
    if ov_tol:
        bad = torch.nonzero(dmin <= tol).ravel()[:10]
        print(f"      worst overlapping pairs: "
              f"{[(int(iu[0][b]), int(iu[1][b]), float(dmin[b])) for b in bad]}")
    # Feasibility against a candidate contact distance d_min (clog(d - d_min, x0) form,
    # mirroring wall's clog(d_sdf - d_wall, wall_x0)): d <= d_min is the 1e9 dead branch,
    # d_min < d <= d_min+x0 is the active barrier band, above that the term is 0.
    x0 = float(CONFIG.get("coll_x0", CONFIG["wall_x0"]))
    print(f"      feasibility vs candidate contact distance (barrier band x0={x0}):")
    print(f"        {'d_min':>7} {'dead (d<=d_min)':>17} {'active band':>13} {'inactive':>10}")
    for dm in (0.0, float(CONFIG["coll_tau"]), 2 * float(CONFIG["d_wall"])):
        dead = int((dmin <= dm).sum())
        band = int(((dmin > dm) & (dmin <= dm + x0)).sum())
        print(f"        {dm:>7.2f} {dead:>17} {band:>13} {n_pairs - dead - band:>10}")
    q = torch.tensor([0.0, 0.005, 0.01, 0.02, 0.05, 0.25, 0.5], dtype=torch.float64)
    print(f"      dmin quantiles {q.tolist()} = "
          f"{[round(float(v), 4) for v in torch.quantile(dmin, q)]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", action="store_true", help="also run round-1 solo and re-check")
    ns = ap.parse_args()

    sdf = gsdf.load_sdf(CONFIG["map_path"])
    trajs, p_stars = build_trajs()
    n_t = int(CONFIG["viz_n_t"])
    ch = min(float(CONFIG.get("coll_horizon", CONFIG["traj_duration"])), float(CONFIG["traj_duration"]))
    t_coll = torch.linspace(0.0, ch, n_t)
    print(f"agents={len(trajs)} map={CONFIG['map_path']} coll_tau={CONFIG['coll_tau']} "
          f"d_wall={CONFIG['d_wall']} coll_mode={CONFIG.get('coll_mode')}")
    report(trajs, t_coll, sdf, "waypoint init (before solo)")

    if ns.solo:
        import polysolve
        import optimizer5 as O

        prob = O.Problem()
        w_solo = (list(prob.weights) + [0.0] * 8)[:8]
        w_solo[4] = w_solo[5] = 0.0
        prob.weights = w_solo
        prob.coll_groups = []
        prob.log_steps = False
        opts = {
            "solver": "Newton", "max_iterations": int(CONFIG["opt2_sub_iters"]),
            "allow_out_of_iterations": True, "grad_norm_tol": float(CONFIG["grad_norm_tol"]),
        }
        linear = {"solver": str(CONFIG.get("linear_solver", "Eigen::SimplicialLDLT"))}
        cgs = [tr.cg.detach().clone() for tr in trajs]
        cds = [tr.cd.detach().clone() for tr in trajs]
        out = []
        for ai in range(len(trajs)):
            prob.set_agents([cgs[ai]], [cds[ai]], [p_stars[ai]], attraction_constraints=[])
            x, _ = polysolve.minimize(prob, prob.mask(prob._x_full), opts, linear,
                                      log_level=polysolve.LogLevel.error)
            flat = prob.unmask(x)
            from utils import unpack
            cg, cd = unpack(torch.as_tensor(flat, dtype=cgs[ai].dtype), prob.n_cgs[0], prob.n_cds[0])
            out.append(make_trajectory(cg.detach().clone(), cd.detach().clone(),
                prob.duration, k=prob.k, reparam=prob.reparam))
        report(out, t_coll, sdf, "after round-1 solo")


if __name__ == "__main__":
    main()
