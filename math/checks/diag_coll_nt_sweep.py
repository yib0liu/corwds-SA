"""How large must the collision time grid be? Empirical sweep on the opt5_new solution.

Two regimes:
  A) current barrier  clog(d^2, tau^2)     -> singular at d=0; the loss must RESOLVE a
     very narrow spike, so it needs the sampled d_min to be close to the true d_min.
  B) strict barrier   clog(d^2-tau^2, x0)  -> singular at d=tau; one node with d<tau is
     already 1e9, so the loss only needs to DETECT, not resolve.

  python checks/diag_coll_nt_sweep.py [--log_dir logs/opt5_new]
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


def clog(x, x0):
    x = np.asarray(x, dtype=float)
    out = np.where(x > x0, 0.0, -(x - x0) ** 2 / np.maximum(x, 1e-300) * np.log(np.maximum(x, 1e-300) / x0))
    return np.where(x <= 0.0, 1e9, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log_dir", type=str, default="logs/opt5_new")
    args = ap.parse_args()
    d = MATH / args.log_dir
    cc = json.loads((d / "cg_cd_opt.json").read_text())
    coll = json.loads((d / "collisions.json").read_text())
    tau = float(CONFIG["coll_tau"])
    T, ch, k = float(CONFIG["traj_duration"]), float(CONFIG["coll_horizon"]), int(CONFIG["k"])
    rep = CONFIG["reparam"]
    trajs = [
        make_trajectory(torch.tensor(cg, dtype=torch.float64),
                        torch.tensor(cd, dtype=torch.float64), T, k=k, reparam=rep)
        for cg, cd in zip(cc["cg"], cc["cd"])
    ]
    pairs = [(p["i"], p["j"]) for p in coll["pairs"]]
    deep = [(11, 63), (83, 84), (29, 56)]

    def dmins(n):
        t = torch.linspace(0.0, ch, n)
        P = torch.stack([tr.p(t) for tr in trajs]).detach().numpy()
        return {(i, j): float(np.linalg.norm(P[i] - P[j], axis=-1).min()) for i, j in pairs}

    truth = dmins(8000)
    print(f"tau={tau}reference grid n_t=8000\n")
    hdr = (f"{'n_t':>6} {'dt':>7} | {'detected':>8} | "
           + " ".join(f"{'d(%d,%d)':>11}" % p for p in deep)
           + " | " + " ".join(f"{'E/E_true':>9}" for _ in deep))
    print(hdr)
    for n in (40, 54, 78, 106, 150, 200, 300, 400, 600, 800, 1200, 2000):
        d = dmins(n)
        det = sum(1 for p in pairs if d[p] < tau)
        cols = " ".join(f"{d[p]:>11.4f}" for p in deep)
        rat = " ".join(
            f"{clog(d[p] ** 2, tau ** 2) / max(clog(truth[p] ** 2, tau ** 2), 1e-300):>9.2e}"
            for p in deep
        )
        print(f"{n:>6} {ch/(n-1):>7.4f} | {det:>4}/{len(pairs)} | {cols} | {rat}")

    print(f"\ntruth:  " + "  ".join(f"d({i},{j})={truth[(i,j)]:.4f}" for i, j in deep))
    print("\nA) current barrier needs E/E_true ~ O(1)  -> read the last 3 columns")
    print("B) strict barrier only needs 'detected' = 51/51 -> read the 'detected' column")


if __name__ == "__main__":
    main()
