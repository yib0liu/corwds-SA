"""Carve the first n agents out of an agents_init JSON, and certify the subset feasible.

Attraction groups are the selection UNIT -- `optimizer5._spatial_blocks` pulls a group whole
into one block and `Problem.__init__` asserts groups are disjoint, so a group is taken entire
or not at all (a split raises here rather than tripping that assert mid-solve).

Feasibility is *checked*, not assumed. `traj_init.init_from_start_end -> plan_waypoints` is
per-agent (it sees only that agent's start/end and the map), so a subset's init curves are
bit-identical to the source's and its pair set is a subset of the source's -- the script
asserts that bitwise equality, re-runs the real `traj_init.feasibility()` with
`repair_if_needed=False`, and refuses to write a file that fails.

Writes agents/<out>.json AND agents/<out>.png, matching what agent_init.py produces.

  python checks/make_subset.py --n 20
  python checks/make_subset.py --n 50
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

MATH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MATH))
os.chdir(MATH)

from utils import CONFIG, load_agents_init          # noqa: E402
import traj_init                                     # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--src", default="agents/a100_map2_rs_attr10.json")
    ap.add_argument("--out", default=None, help="basename under agents/ (no .json)")
    args = ap.parse_args()
    out_name = args.out or f"a{args.n}_map2_rs_attr10"

    payload = load_agents_init(args.src)
    agents = payload["agents"]
    groups = [list(g[0]) for g in payload.get("attraction_constraints", [])]
    n = len(agents)
    wp_seg = float(CONFIG["wp_seg"])
    map_path = payload.get("map_path")
    print(f"源: {args.src}  ({n} agents, {len(groups)} 个吸引组)  -> 取 {args.n}")

    print("重建源的初始轨迹 (逐 agent 独立, 与 optimizer5 启动时同一条路径):")
    _, cgs, cds, _ = traj_init.init_feasible_from_start_end(
        [a["start"] for a in agents], [a["end"] for a in agents],
        wp_seg=wp_seg, map_path=map_path, repair_if_needed=False, verbose=True)
    with torch.no_grad():
        P = torch.stack([tr.p(traj_init.coll_nodes())
                         for tr in traj_init.make_trajs(cgs, cds)]).numpy()

    in_grp = {i for g in groups for i in g}
    units = [list(g) for g in groups] + [[i] for i in range(n) if i not in in_grp]

    sel_units, sel, tot = [], [], 0
    for ui in np.argsort([min(u) for u in units]):
        if tot + len(units[ui]) > args.n:
            continue
        sel_units.append(ui)
        sel += units[ui]
        tot += len(units[ui])
        if tot == args.n:
            break
    sel = sorted(sel)
    print(f"\n选中 {len(sel)} 个 agent, 来自 {len(sel_units)} 个单元 "
          f"(完整吸引组 {sum(1 for u in sel_units if len(units[u]) > 1)} 个)")

    thr = 2.0 * float(CONFIG["coll_tau"]) + 3.0 * float(CONFIG["coll_x0"])

    def density(idx):
        Q, m, cnt, dmin = P[idx], len(idx), 0, np.inf
        for a in range(m):
            d = np.linalg.norm(Q[a][None] - Q[a + 1:], axis=-1).min(axis=1) if a + 1 < m else []
            for v in np.atleast_1d(d):
                dmin = min(dmin, float(v))
                cnt += int(v < thr)
        return cnt, cnt / m, dmin

    c0, pa0, d0 = density(list(range(n)))
    c1, pa1, d1 = density(sel)
    print(f"  密度 (近邻阈值 contact+3*coll_x0 = {thr:.2f}):")
    print(f"    源  : 近邻对 {c0:>4}  每 agent {pa0:.3f}  min pair d = {d0:.4f}")
    print(f"    子集: 近邻对 {c1:>4}  每 agent {pa1:.3f}  min pair d = {d1:.4f}"
          f"   -> 保持率 {pa1 / max(pa0, 1e-9):.0%}")

    remap = {o: i for i, o in enumerate(sel)}
    sub_agents = [agents[i] for i in sel]
    sub_groups = []
    for g in payload.get("attraction_constraints", []):
        ids = list(g[0])
        if all(i in remap for i in ids):
            sub_groups.append([[remap[i] for i in ids], g[1], g[2]])
        elif any(i in remap for i in ids):
            raise AssertionError(f"吸引组被切开了: {ids}")

    print("\n用子集重新走一遍 traj_init (repair 关闭):")
    _, scg, scd, rep = traj_init.init_feasible_from_start_end(
        [a["start"] for a in sub_agents], [a["end"] for a in sub_agents],
        wp_seg=wp_seg, map_path=map_path, repair_if_needed=False, verbose=True)
    diff = max(max(float((scg[i] - cgs[o]).abs().max()) for i, o in enumerate(sel)),
               max(float((scd[i] - cds[o]).abs().max()) for i, o in enumerate(sel)))
    print(f"  子集曲线 vs 源中对应曲线的最大逐元素差 = {diff:.3e}  "
          f"({'逐位一致' if diff == 0.0 else '!! 不一致'})")
    if not rep["feasible"] or diff != 0.0:
        print("\n!!! 不合格, 不写文件 !!!")
        sys.exit(1)

    dst = MATH / "agents" / f"{out_name}.json"
    sub_payload = {
        "map_path": payload["map_path"],
        "agents": sub_agents,
        "attraction_constraints": sub_groups,
        "note": (f"first {len(sel)} agents of {Path(args.src).name}, taken as {len(sel_units)} "
                 f"units (attraction groups kept whole). Pairs-per-agent {pa1:.3f} vs {pa0:.3f} "
                 f"in the source. Init curves are bitwise identical to the source's. "
                 f"Certified feasible WITHOUT traj_init.repair."),
        "feasibility": {
            "feasible": bool(rep["feasible"]), "n_pairs": int(rep["n_pairs"]),
            "dead_pairs": int(rep["dead_pairs"]), "band_pairs": int(rep["band_pairs"]),
            "min_clearance": float(rep["min_clearance"]),
            "min_wall_margin": float(rep["min_wall_margin"]),
        },
        "source": {"file": args.src, "original_ids": sel},
    }
    dst.write_text(json.dumps(sub_payload, indent=2) + "\n")
    print(f"\n已写出 {dst}")
    print(f"  agents={len(sub_agents)}  吸引组={len(sub_groups)}  pairs={rep['n_pairs']}")

    import agent_init
    agent_init.plot_agents_payload(sub_payload, dst.with_suffix(".png"))


if __name__ == "__main__":
    main()
