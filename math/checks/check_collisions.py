"""Pairwise geometric collisions on optimized trajectories within a time window.

Collision = same-time distance < 2*coll_tau, the collision barrier's contact distance
(each agent contributes a body half-width coll_tau, exactly as the wall uses d_wall).
Default window: t ∈ [0, coll_horizon] (collision energy horizon).

  python checks/check_collisions.py --cg_cd logs/sp/cg_cd_opt.json --out logs/sp/collisions.json
  python checks/check_collisions.py --t0 2 --t1 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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


def classify_pairs_by_bp(
    pairs: list[dict],
    bp_groups: list[list[int]] | None,
    n_agents: int,
) -> dict:
    """Tag each colliding pair as intra / inter / ungrouped relative to BP groups.

    - intra: both agents in the same BP group
    - inter: both in groups, but different groups
    - ungrouped: at least one agent not in any BP group
    """
    agent_gid = [-1] * n_agents
    groups = [list(map(int, g)) for g in (bp_groups or [])]
    for gid, g in enumerate(groups):
        for a in g:
            if 0 <= a < n_agents:
                agent_gid[a] = gid

    n_in_bp = sum(1 for g in agent_gid if g >= 0)
    counts = {"intra": 0, "inter": 0, "ungrouped": 0}
    depth = {"intra": [], "inter": [], "ungrouped": [], "all": []}

    for p in pairs:
        gi, gj = agent_gid[p["i"]], agent_gid[p["j"]]
        p["group_i"] = gi
        p["group_j"] = gj
        if gi < 0 or gj < 0:
            kind = "ungrouped"
        elif gi == gj:
            kind = "intra"
        else:
            kind = "inter"
        p["kind"] = kind
        # depth = min pairwise distance over the window (smaller = deeper penetration)
        p["depth"] = float(p["d_min"])
        counts[kind] += 1
        depth[kind].append(p["d_min"])
        depth["all"].append(p["d_min"])

    def _depth_stats(vals: list[float]) -> dict:
        if not vals:
            return {
                "n": 0,
                "d_min": None,
                "d_median": None,
                "d_mean": None,
                "d_max": None,
            }
        arr = np.asarray(vals, dtype=float)
        return {
            "n": int(arr.size),
            "d_min": float(arr.min()),
            "d_median": float(np.median(arr)),
            "d_mean": float(arr.mean()),
            "d_max": float(arr.max()),
        }

    return {
        "n_groups": len(groups),
        "n_agents_in_bp": n_in_bp,
        "n_agents_ungrouped": n_agents - n_in_bp,
        "n_pairs_intra": counts["intra"],
        "n_pairs_inter": counts["inter"],
        "n_pairs_ungrouped": counts["ungrouped"],
        "depth_all": _depth_stats(depth["all"]),
        "depth_intra": _depth_stats(depth["intra"]),
        "depth_inter": _depth_stats(depth["inter"]),
        "depth_ungrouped": _depth_stats(depth["ungrouped"]),
    }


def evaluate_collisions(
    cg_cd_path: Path,
    *,
    t0: float | None = None,
    t1: float | None = None,
    n_t: int = 400,
    bp_groups: list[list[int]] | None = None,
) -> dict:
    """Count pairwise geometric collisions on [t0, t1].

    Defaults: t0=0, t1=coll_horizon from config.
    If bp_groups is given, also classify pairs as intra / inter / ungrouped
    and report collision depth (= min agent distance over the window).
    """
    coll_horizon = float(CONFIG["coll_horizon"])
    contact = 2.0 * float(CONFIG["coll_tau"])
    t0 = 0.0 if t0 is None else float(t0)
    t1 = coll_horizon if t1 is None else float(t1)
    if not (0.0 <= t0 < t1):
        raise ValueError(f"need 0 <= t0 < t1, got t0={t0} t1={t1}")

    trajs = load_trajs(cg_cd_path)
    n = len(trajs)
    t = torch.linspace(t0, t1, n_t, dtype=torch.float64)
    pts = torch.stack([tr.p(t) for tr in trajs], dim=0).detach().cpu().numpy()
    t_np = t.detach().cpu().numpy()

    pairs = []
    n_pair_total = n * (n - 1) // 2
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(pts[i] - pts[j], axis=-1)
            hit = d < contact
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
        "cg_cd": str(cg_cd_path),
        "n_agents": n,
        "t0": t0,
        "t1": t1,
        "coll_horizon": coll_horizon,
        "contact": contact,
        "n_t": n_t,
        "n_pairs_total": n_pair_total,
        "n_pairs_colliding": len(pairs),
        "n_runs_total": int(sum(p["n_runs"] for p in pairs)),
        "pairs": pairs,
    }
    if bp_groups is not None:
        out["bp"] = classify_pairs_by_bp(pairs, bp_groups, n)
        out["bp_groups"] = [list(map(int, g)) for g in bp_groups]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cg_cd", type=Path, default=Path("logs/sp/cg_cd_opt.json"))
    ap.add_argument("--out", type=Path, default=Path("logs/sp/collisions.json"))
    ap.add_argument("--t0", type=float, default=0.0, help="window start (seconds)")
    ap.add_argument(
        "--t1", type=float, default=None,
        help="window end (seconds); default = coll_horizon from config",
    )
    ap.add_argument("--n_t", type=int, default=400, help="samples on [t0, t1]")
    ap.add_argument(
        "--summary", type=Path, default=None,
        help="solo_once_summary.json (for bp_groups classification)",
    )
    args = ap.parse_args()

    bp_groups = None
    if args.summary is not None and args.summary.exists():
        bp_groups = json.loads(args.summary.read_text()).get("bp_groups")

    out = evaluate_collisions(
        args.cg_cd, t0=args.t0, t1=args.t1, n_t=args.n_t, bp_groups=bp_groups
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")

    print(
        f"t∈[{out['t0']:g},{out['t1']:g}]  contact={out['contact']:g}  n_t={out['n_t']}  "
        f"agents={out['n_agents']}  pairs_total={out['n_pairs_total']}"
    )
    print(f"colliding pairs: {out['n_pairs_colliding']}  collision runs: {out['n_runs_total']}")
    if "bp" in out:
        bp = out["bp"]
        d_all = bp["depth_all"]
        print(
            f"BP classify: intra={bp['n_pairs_intra']}  inter={bp['n_pairs_inter']}  "
            f"ungrouped={bp['n_pairs_ungrouped']}  "
            f"(agents in BP={bp['n_agents_in_bp']}/{out['n_agents']})"
        )
        if d_all["n"]:
            print(
                f"depth (=d_min): overall min={d_all['d_min']:.4f}  "
                f"median={d_all['d_median']:.4f}  mean={d_all['d_mean']:.4f}"
            )
            for lab, key in [
                ("intra", "depth_intra"),
                ("inter", "depth_inter"),
                ("ungrouped", "depth_ungrouped"),
            ]:
                st = bp[key]
                if st["n"]:
                    print(
                        f"  {lab:10s} n={st['n']:3d}  d_min={st['d_min']:.4f}  "
                        f"median={st['d_median']:.4f}"
                    )
    for p in out["pairs"][:30]:
        kind = p.get("kind", "")
        kind_s = f"  {kind}" if kind else ""
        print(
            f"  ({p['i']:3d},{p['j']:3d})  d_min={p['d_min']:.4f} @ t={p['t_at_d_min']:.3f}  "
            f"frac={p['frac_time_in_coll']:.3f}  runs={p['n_runs']}{kind_s}"
        )
    if out["n_pairs_colliding"] > 30:
        print(f"  ... ({out['n_pairs_colliding'] - 30} more)")
    print(f"saved {args.out.resolve()}")


if __name__ == "__main__":
    main()
