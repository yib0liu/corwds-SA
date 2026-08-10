"""Sampling requirement for the collision term: measure real speeds, derive min n_t.

  python checks/diag_coll_nt.py [--log_dir logs/opt5_new]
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
    cc = json.loads((MATH / args.log_dir / "cg_cd_opt.json").read_text())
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
    t = torch.linspace(0.0, ch, 4000)
    P = torch.stack([tr.p(t) for tr in trajs]).detach()          # (n, nt, 2)
    V = (P[:, 1:] - P[:, :-1]).norm(dim=-1) / float(t[1] - t[0])  # (n, nt-1)
    v_cfg = float(CONFIG["v_max"])
    v_real = float(V.max())
    v_p999 = float(torch.quantile(V.reshape(-1), 0.999))
    print(f"v_max (config, soft box) = {v_cfg}")
    print(f"|p'| actual: max={v_real:.4f}  p99.9={v_p999:.4f}  mean={float(V.mean()):.4f}")
    print(f"  -> the velocity box is a SOFT penalty, so the real bound is {v_real:.4f}, "
          f"{v_real / v_cfg:.2f}x the config value\n")

    print("Detection guarantee: d(t) is Lipschitz with constant 2*v_rel_max = 2*v.")
    print("A violation at t* is at most dt/2 away from a node, so")
    print("  d(node) <= d_min + v * dt   ->   guaranteed detected iff d_min < tau - v*dt")
    print("  'blind band' = v*dt : violations shallower than this can hide between nodes.\n")
    print(f"{'n_t':>6} {'dt (s)':>9} {'blind band':>11} {'guaranteed detects d_min <':>27}  verdict")
    for n in (40, 54, 80, 106, 150, 200, 260, 400, 800):
        dt = ch / (n - 1)
        for lab, v in (("cfg", v_cfg), ("real", v_real)):
            if lab != "real":
                continue
            blind = v * dt
            det = tau - blind
            verdict = ("NOTHING guaranteed (even full overlap hides)" if det <= 0 else
                       f"only deeper than {tau - det:.3f} from tau" if det < 0.5 * tau else
                       "OK")
            print(f"{n:>6} {dt:>9.4f} {blind:>11.4f} {max(det, 0.0):>27.4f}  {verdict}")

    print()
    for target, name in ((tau, "any violation of tau (d_min<tau, unreachable)"),
                (0.5 * tau, "d_min < tau/2 = 0.200 (half penetration)"),
                         (0.25 * tau, "d_min < tau/4 = 0.100"),
                         (0.02, "d_min < 0.020 (near-contact only)")):
        need_blind = tau - target
        if need_blind <= 0:
            print(f"  detect {name}: impossible with finite sampling")
            continue
        dt = need_blind / v_real
        n = int(np.ceil(ch / dt)) + 1
        print(f"  to detect {name:<45s} -> dt<={dt:.4f}s -> n_t >= {n}")


if __name__ == "__main__":
    main()
