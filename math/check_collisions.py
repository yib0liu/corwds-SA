"""Pairwise geometric collisions on optimized trajectories within a time window.

Collision = same-time distance < coll_tau (config).
Default window: t ∈ [t0, coll_horizon] with t0=2 to skip start-point overlaps.

  python check_collisions.py --cg_cd logs/sp/cg_cd_opt.json --out logs/sp/collisions.json
  python check_collisions.py --t0 2 --t1 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from trajectory import make_trajectory
from utils import CONFIG


def load_trajs(cg_cd_path: Path):
    payload = json.loads(cg_cd_path.read_text())
    k = int(CONFIG["k"])
    duration = float(CONFIG["traj_duration"])
    reparam = str(CONFIG["reparam"])
    trajs = []
    for cg_list, cd_list in zip(payload["cg"], payload["cd"]):
        cg = torch.as_tensor(cg_list, dtype=torch.float64)
        cd = torch.as_tensor(cd_list, dtype=torch.float64)
        trajs.append(make_trajectory(cg, cd, duration, k=k, reparam=reparam))
    return trajs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cg_cd", type=Path, default=Path("logs/sp/cg_cd_opt.json"))
    ap.add_argument("--out", type=Path, default=Path("logs/sp/collisions.json"))
    ap.add_argument("--t0", type=float, default=2.0, help="window start (seconds)")
    ap.add_argument(
        "--t1", type=float, default=None,
        help="window end (seconds); default = coll_horizon from config",
    )
    ap.add_argument("--n_t", type=int, default=400, help="samples on [t0, t1]")
    args = ap.parse_args()

    coll_horizon = float(CONFIG["coll_horizon"])
    coll_tau = float(CONFIG["coll_tau"])
    t0 = float(args.t0)
    t1 = float(args.t1) if args.t1 is not None else coll_horizon
    if not (0.0 <= t0 < t1):
        raise SystemExit(f"need 0 <= t0 < t1, got t0={t0} t1={t1}")

    trajs = load_trajs(args.cg_cd)
    n = len(trajs)
    t = torch.linspace(t0, t1, args.n_t, dtype=torch.float64)
    pts = torch.stack([tr.p(t) for tr in trajs], dim=0).detach().cpu().numpy()
    t_np = t.detach().cpu().numpy()

    pairs = []
    n_pair_total = n * (n - 1) // 2
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(pts[i] - pts[j], axis=-1)
            hit = d < coll_tau
            dmin = float(d.min())
            kmin = int(d.argmin())
            if not hit.any():
                continue
            padded = np.concatenate(([False], hit, [False]))
            dif = np.diff(padded.astype(np.int8))
            starts = np.where(dif == 1)[0]
            ends = np.where(dif == -1)[0]
            runs = []
            for a, b in zip(starts, ends):
                runs.append({
                    "t0": float(t_np[a]),
                    "t1": float(t_np[b - 1]),
                    "n_samples": int(b - a),
                    "d_min_in_run": float(d[a:b].min()),
                })
            pairs.append({
                "i": i,
                "j": j,
                "d_min": dmin,
                "t_at_d_min": float(t_np[kmin]),
                "frac_time_in_coll": float(hit.mean()),
                "n_hit_samples": int(hit.sum()),
                "n_runs": len(runs),
                "runs": runs,
            })

    pairs.sort(key=lambda p: p["d_min"])
    out = {
        "cg_cd": str(args.cg_cd),
        "n_agents": n,
        "t0": t0,
        "t1": t1,
        "coll_horizon": coll_horizon,
        "coll_tau": coll_tau,
        "n_t": args.n_t,
        "n_pairs_total": n_pair_total,
        "n_pairs_colliding": len(pairs),
        "pairs": pairs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")

    print(
        f"t∈[{t0:g},{t1:g}]  coll_tau={coll_tau:g}  n_t={args.n_t}  "
        f"agents={n}  pairs_total={n_pair_total}"
    )
    print(f"colliding pairs: {len(pairs)}")
    for p in pairs[:30]:
        print(
            f"  ({p['i']:3d},{p['j']:3d})  d_min={p['d_min']:.4f} @ t={p['t_at_d_min']:.3f}  "
            f"frac={p['frac_time_in_coll']:.3f}  runs={p['n_runs']}"
        )
    if len(pairs) > 30:
        print(f"  ... ({len(pairs) - 30} more)")
    print(f"saved {args.out.resolve()}")


if __name__ == "__main__":
    main()
