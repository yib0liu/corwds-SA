"""Per-term gradient norms at the initial guess: which term owns ‖∇E(x₀)‖?

Useful whenever `E(x0)` looks fine but `‖∇E(x0)‖` does not. A large initial gradient is
usually one term sitting deep inside a barrier bowl: with `cd_box_x0 = 1e-4` a `c_d` clamped to
`1e-6` is 100x inside the barrier width, and clog's curvature there is ~1/u³.

    python checks/diag_grad_x0.py [--config tmp/cfg_x.yml]

Prints, per energy term, the value and the gradient norm over the free DOFs, plus the worst
`c_d` margins against the box faces.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grad_hess as gh  # noqa: E402
import optimizer5 as o5  # noqa: E402
from utils import CONFIG  # noqa: E402

NAMES = ("vel", "len", "tgt", "wall", "coll", "attr", "box", "mono")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default=None)
    args = ap.parse_args()
    if args.config is not None:
        import yaml

        CONFIG.update(yaml.safe_load(open(args.config)) or {})

    cgs, cds, p_stars, attr = o5.load_init_agents()
    print(f"k_sp={int(CONFIG['k'])}  k_tmp={int(CONFIG.get('k_tmp', CONFIG['k']))}  "
          f"n_cg={[int(c.numel()) for c in cgs]}  n_cd={[int(c.numel()) for c in cds]}")

    print(f"\n{'term':>6} {'E':>14} {'|grad|':>14}")
    for j, name in enumerate(NAMES):
        w = [0.0] * 8
        w[j] = 1.0
        pb = o5.Problem(cgs, cds, p_stars, attr, w, float(CONFIG["coll_horizon"]))
        x = pb.mask(pb._x_full)
        e = float(pb.value(x))
        g = float(np.linalg.norm(pb.gradient(x)))
        print(f"{name:>6} {e:>14.6e} {g:>14.6e}")

    pb = o5.Problem(cgs, cds, p_stars, attr, list(CONFIG["weights"]),
                    float(CONFIG["coll_horizon"]))
    x = pb.mask(pb._x_full)
    print(f"\n{'ALL':>6} {float(pb.value(x)):>14.6e} "
          f"{float(np.linalg.norm(pb.gradient(x))):>14.6e}")

    x0_cd = float(CONFIG.get("cd_box_x0", 1e-4))
    print(f"\nc_d margins vs the box barrier (cd_box_x0 = {x0_cd:g}):")
    print(f"   {'agent':>5} {'min c_d[1:]':>14} {'u = c_d/x0':>12} {'max c_d[1:]':>14} "
          f"{'1-c_d over x0':>14}")
    for i, cd in enumerate(cds):
        free = cd[1:]
        lo = float(free.min())
        hi = float(free.max())
        print(f"   {i:>5} {lo:>14.6e} {lo / x0_cd:>12.4g} {hi:>14.6e} "
              f"{(1.0 - hi) / x0_cd:>14.4g}")
    print("   u << 1 means the start sits deep inside the clog bowl (curvature ~ 1/u^3).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
