"""How many collision time samples does the barrier need? Measured on a finished run.

d(t) is Lipschitz with constant 2*v_max, so a violation between two nodes is at most
v*dt deeper than the nearest node: a node sees d <= d_min + v*dt. The strict barrier only
has to DETECT (one node inside contact is already 1e9), so n_t is set by
  blind band = v*dt < contact - d_min_to_detect.

  python checks/diag_coll_nt.py [--run logs/opt5_feas3]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

MATH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MATH))

import traj_init  # noqa: E402
from trajectory import make_trajectory  # noqa: E402
from utils import CONFIG, pair_min_dists  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=str, default="logs/opt5_feas3")
    args = ap.parse_args()
    cc = json.loads((MATH / args.run / "cg_cd_opt.json").read_text())
    dur = float(CONFIG["traj_duration"])
    horizon = min(float(CONFIG.get("coll_horizon", dur)), dur)
    contact = 2.0 * float(CONFIG["coll_tau"])
    trajs = [
        make_trajectory(torch.tensor(cg, dtype=torch.float64),
                        torch.tensor(cd, dtype=torch.float64), dur,
                        k=int(CONFIG["k"]), reparam=str(CONFIG["reparam"]))
        for cg, cd in zip(cc["cg"], cc["cd"])
    ]
    t = torch.linspace(0.0, horizon, 4000)
    with torch.no_grad():
        P = torch.stack([tr.p(t) for tr in trajs])
        V = (P[:, 1:] - P[:, :-1]).norm(dim=-1) / float(t[1] - t[0])
        dm = pair_min_dists(P)
    v_cfg, v_real = float(CONFIG["v_max"]), float(V.max())
    n_now = traj_init.coll_n_t()          # derived, not the raw config floor

    print(f"{args.run}: agents={len(trajs)} contact={contact} coll_n_t={n_now}")
    print(f"|p'|: max={v_real:.4f} mean={float(V.mean()):.4f}  vs config v_max={v_cfg} "
          f"({v_real / v_cfg:.2f}x — the velocity box is a soft penalty)")
    print(f"true min pair d on a 4000-sample grid = {float(dm.min()):.4f}")
    print(f"\n{'n_t':>6} {'dt (s)':>9} {'blind v*dt':>11} {'detects d_min <':>17}  verdict")
    for n in (40, 80, 120, 200, 400, 800):
        dt = horizon / (n - 1)
        det = contact - v_real * dt
        verdict = ("nothing guaranteed" if det <= 0 else
                   f"only deeper than {contact - det:.3f}" if det < 0.5 * contact else "OK")
        print(f"{n:>6} {dt:>9.4f} {v_real * dt:>11.4f} {max(det, 0.0):>17.4f}  "
              f"{verdict}{'   <-- current' if n == n_now else ''}")
    print()
    for frac, name in ((1.0, "any violation (d_min < contact)"), (0.5, "d_min < contact/2"),
                       (0.25, "d_min < contact/4")):
        need = contact * (1.0 - frac) if frac < 1.0 else 0.0
        if contact - need <= 0:
            print(f"  detect {name}: impossible with finite sampling")
            continue
        dt = (contact - contact * frac) / v_real if frac < 1.0 else None
        if dt is None:
            print(f"  detect {name:<34s} -> impossible (needs dt -> 0)")
            continue
        print(f"  detect {name:<34s} -> dt<={dt:.4f}s -> n_t >= "
              f"{int(np.ceil(horizon / dt)) + 1}")


if __name__ == "__main__":
    main()
