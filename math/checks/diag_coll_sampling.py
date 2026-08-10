"""Was each reported collision visible to the loss / CCD sampling grid?

  python checks/diag_coll_sampling.py [--log_dir logs/opt5_new]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

MATH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MATH))

from trajectory import make_trajectory
from utils import CONFIG


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log_dir", type=str, default="logs/opt5_new")
    args = ap.parse_args()
    d = MATH / args.log_dir

    cc = json.loads((d / "cg_cd_opt.json").read_text())
    coll = json.loads((d / "collisions.json").read_text())
    tau = float(CONFIG["coll_tau"])
    T = float(CONFIG["traj_duration"])
    ch = float(CONFIG["coll_horizon"])
    k = int(CONFIG["k"])
    rep = CONFIG["reparam"]
    trajs = [
        make_trajectory(torch.tensor(cg, dtype=torch.float64),
                        torch.tensor(cd, dtype=torch.float64), T, k=k, reparam=rep)
        for cg, cd in zip(cc["cg"], cc["cd"])
    ]
    t_e = torch.linspace(0.0, ch, int(CONFIG["viz_n_t"]))  # what loss + CCD see
    t_f = torch.linspace(0.0, ch, 4000)                    # ground truth
    dt = float(t_e[1] - t_e[0])
    print(f"t_coll: n={t_e.numel()} dt={dt:.4f}s  |  v_max={CONFIG['v_max']} "
          f"-> travel per gap = {dt * float(CONFIG['v_max']):.3f}  vs tau={tau}")

    P_e = torch.stack([tr.p(t_e) for tr in trajs]).detach()
    P_f = torch.stack([tr.p(t_f) for tr in trajs]).detach()

    rows = []
    for p in coll["pairs"]:
        i, j = p["i"], p["j"]
        de = float((P_e[i] - P_e[j]).norm(dim=-1).min())
        df = float((P_f[i] - P_f[j]).norm(dim=-1).min())
        rows.append((i, j, de, df, p["kind"], p["frac_time_in_coll"]))
    rows.sort(key=lambda r: r[3])

    d_e = np.array([r[2] for r in rows])
    d_f = np.array([r[3] for r in rows])
    blind = int((d_e >= tau).sum())
    print(f"\npairs invisible to the loss/CCD grid (d_min@40 >= tau): {blind}/{len(rows)}")
    print(f"min d@40={d_e.min():.4f}  min d@4000={d_f.min():.4f}")
    print(f"\n| i | j | kind | frac | d_min@40 (loss) | d_min@4000 (truth) | loss saw it? |")
    for i, j, de, df, kind, fr in rows[:14]:
        print(f"| {i} | {j} | {kind} | {fr:.3f} | {de:.4f} | {df:.4f} | "
              f"{'YES' if de < tau else 'NO (blind)'} |")

    # penalty magnitude the loss actually felt, per pair
    def clog(x, x0):
        if x > x0:
            return 0.0
        if x <= 0.0:
            return 1e9
        return -(x - x0) ** 2 / x * np.log(x / x0)

    print("\nclog penalty at the loss grid vs at truth (x=d^2, x0=tau^2):")
    for i, j, de, df, kind, fr in rows[:6]:
        print(f"({i:3d},{j:3d})  E_loss={clog(de**2, tau**2):12.4e}   "
              f"E_truth={clog(df**2, tau**2):12.4e}")


if __name__ == "__main__":
    main()
