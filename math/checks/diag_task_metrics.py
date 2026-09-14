"""Cross-model task metrics: the only numbers that may be compared BETWEEN energy models.

Total `E` is meaningless across models (different energies), so a candidate can only be judged
on geometry and task outcomes. This runs one optimize() under the given config and reports:

  min_pair_gap_window / _full   clearance over the collision window vs the whole trajectory
  min_wall_margin               sdf − d_wall over the per-span wall grid (the PROXY field, not metres)
  s_T / p_T_err                 progress along the path at T, and |p(T) − goal|
  speed_max / _mean             and u_min = min T·ẋ (monotonicity; < 0 is backwards motion)
  E_final, ‖∇E‖_final, round-3 iterations, wall seconds

    python checks/diag_task_metrics.py --tag A
    python checks/diag_task_metrics.py --tag B1 --config tmp/cfg_b1.yml

Results go to /apdcephfs_cq11/share_4502729/yiboliu/result/task_metrics_<tag>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grad_hess as gh  # noqa: E402
import loss_log  # noqa: E402
import optimizer5 as o5  # noqa: E402
import traj_init  # noqa: E402
from utils import CONFIG  # noqa: E402

OUT = Path("/apdcephfs_cq11/share_4502729/yiboliu/result")


def metrics(cgs, cds, p_stars, pb, info) -> dict:
    T = float(CONFIG["traj_duration"])
    trajs = [gh.make_trajectory(a, b, T, k=int(CONFIG["k"]),
                                k_tmp=int(CONFIG.get("k_tmp", CONFIG["k"])),
                                reparam=CONFIG["reparam"]) for a, b in zip(cgs, cds)]
    sdf, d_wall = pb.sdf, float(CONFIG["d_wall"])
    contact = 2.0 * float(CONFIG["coll_tau"])

    def pair_gap(t):
        P = torch.stack([tr.p(t) for tr in trajs])
        d = (P.unsqueeze(0) - P.unsqueeze(1)).norm(dim=-1)
        iu = torch.triu_indices(d.shape[0], d.shape[0], offset=1)
        return float(d[iu[0], iu[1]].min()) - contact

    t_win = torch.as_tensor(pb.t_coll, dtype=torch.float64)
    t_full = torch.linspace(0.0, T, t_win.numel(), dtype=torch.float64)

    wall = min(float(sdf.distance(tr.spatial.gamma(gh._wall_nodes(tr.spatial))).min()) for tr in trajs)
    pT = torch.stack([tr.p(torch.tensor([T], dtype=torch.float64))[0] for tr in trajs])
    pT_err = float((pT - torch.stack([torch.as_tensor(p, dtype=torch.float64).reshape(-1)[:2]
                                      for p in p_stars])).norm(dim=-1).max())
    sT = float(min(tr.x(torch.tensor([T], dtype=torch.float64)).item() for tr in trajs))
    sp = torch.cat([tr.p_dot(t_full).norm(dim=-1) for tr in trajs])
    u = torch.cat([T * tr.temporal.x_dot(t_full) for tr in trajs])

    return {
        "min_pair_gap_window": pair_gap(t_win),
        "min_pair_gap_full": pair_gap(t_full),
        "min_wall_margin": wall - d_wall,
        "s_T_min": sT,
        "p_T_err_max": pT_err,
        "speed_max": float(sp.max()),
        "speed_mean": float(sp.mean()),
        "u_min": float(u.min()),
        "nodes_backwards": int((u < 0.0).sum()),
        "E_final": float(info.get("E_after", float("nan"))),
        "grad_final": float(info.get("gnorm_after_full", float("nan"))),
        "round3_iters": (info.get("stage_status") or {}).get("round3"),
        "wall_s": round(float(info.get("wall_s", 0.0)), 2),
        "dof_free": int(np.sum(pb._mask)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    if args.config is not None:
        import yaml

        CONFIG.update(yaml.safe_load(open(args.config)) or {})

    cgs, cds, p_stars, attr = o5.load_init_agents()
    w = list(CONFIG["weights"])
    pb = o5.Problem(cgs, cds, p_stars, attr, w, float(CONFIG["coll_horizon"]))
    cgs_o, cds_o, info = o5.optimize(
        cgs, cds, p_stars, attr, coll_horizon=float(CONFIG["coll_horizon"]), weights=w,
        profile=loss_log.new_profile(), loss_history=[], verbose=False,
    )
    m = metrics(cgs_o, cds_o, p_stars, o5.Problem(cgs_o, cds_o, p_stars, attr, w,
                                                  float(CONFIG["coll_horizon"])), info)
    m["tag"] = args.tag
    m["vel_model"] = CONFIG.get("vel_model")
    m["v_max"] = CONFIG.get("v_max")
    m["k_sp"] = int(CONFIG["k"])
    m["k_tmp"] = int(CONFIG.get("k_tmp", CONFIG["k"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"task_metrics_{args.tag}.json").write_text(json.dumps(m, indent=2) + "\n")
    for k_, v_ in m.items():
        print(f"  {k_:<22} {v_}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
