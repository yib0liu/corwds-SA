"""Is the *initial* state space-time feasible? Same-time pair distance at t=0 vs over [0,T].

Independent of diag_init.py: rebuilds the waypoint init, then reports
  - d_ij(0)                      (should respect min_start_sep from the agents JSON)
  - min_t d_ij(t) on a dense grid, and at which t
so we can tell whether any infeasibility is spatial (paths too close) or temporal
(paths cross, and both agents happen to be there at the same time).

  python checks/diag_init_spacetime.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

MATH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MATH))

from trajectory import make_trajectory
from utils import CONFIG, load_agents_init, n_spans2n_cp
from waypoint_spline_init import init_spatial_cg_from_waypoints


def main():
    payload = load_agents_init(CONFIG["agents_init_path"])
    print("agents JSON metadata:",
          {k: v for k, v in payload.items() if k != "agents" and not isinstance(v, list)})
    k = int(CONFIG["k"])
    dur = float(CONFIG["traj_duration"])
    ch = min(float(CONFIG.get("coll_horizon", dur)), dur)
    spans = int(CONFIG["n_spans_spatial"])
    spans_t = int(CONFIG["n_spans_temporal"])
    trajs, cds = [], []
    for ag in payload["agents"]:
        wp = torch.as_tensor(ag["waypoints"], dtype=torch.float64)
        n_seg = max(int(wp.shape[0]) - 1, 1)
        cg = init_spatial_cg_from_waypoints(wp, spans_per_segment=spans, k=k)
        n_cd = n_spans2n_cp(n_seg * spans_t, k)
        cd = torch.linspace(0.0, 1.0 - 1e-3, n_cd) if CONFIG["reparam"] == "spline" else torch.zeros(0)
        cds.append(cd)
        trajs.append(make_trajectory(cg, cd, dur, k=k, reparam=CONFIG["reparam"]))
    n = len(trajs)
    print(f"n={n}  n_cd {min(c.numel() for c in cds)}..{max(c.numel() for c in cds)}  "
          f"agent0 cd={[round(float(v),4) for v in cds[0]]}")

    t = torch.linspace(0.0, ch, 2000, dtype=torch.float64)
    with torch.no_grad():
        P = torch.stack([tr.p(t) for tr in trajs])          # (n, nt, 2)
    iu = torch.triu_indices(n, n, offset=1)
    D = (P[iu[0]] - P[iu[1]]).norm(dim=-1)                   # (npairs, nt)
    d0 = D[:, 0]
    dmin, amin = D.min(dim=1)
    tmin = t[amin]

    print(f"\nd_ij(t=0)  (starts):      min={float(d0.min()):.4f}  "
          f"p1={float(torch.quantile(d0, 0.01)):.4f}  median={float(d0.median()):.4f}")
    print(f"min_t d_ij(t) over [0,{ch:g}]: min={float(dmin.min()):.6f}  "
          f"p1={float(torch.quantile(dmin, 0.01)):.4f}  median={float(dmin.median()):.4f}")

    for thr in (0.06, 0.4, 0.46, 0.8, 0.86, 1.0):
        print(f"  pairs with d(0)   <= {thr:<5}: {int((d0 <= thr).sum()):>5}"
              f"   |pairs with min_t d <= {thr:<5}: {int((dmin <= thr).sum()):>5}")

    order = torch.argsort(dmin)[:12]
    print("\ntightest 12 pairs at init:")
    print(f"  {'i':>4} {'j':>4} {'d(0)':>9} {'min_t d':>9} {'t@min':>7}")
    for b in order:
        i, j = int(iu[0][b]), int(iu[1][b])
        print(f"  {i:>4} {j:>4} {float(d0[b]):>9.4f} {float(dmin[b]):>9.6f} {float(tmin[b]):>7.3f}")


if __name__ == "__main__":
    main()
