"""Where does the Hessian's negative curvature come from, and what does xdot_eps cost?

Two questions that need no solve, only a finished solution:

  A  `[Sparse*Newton] Search direction not a descent direction (Δx·g ≥ 0)` fires on ~47% of
     iterations in EVERY phase (solo / block / full alike, so it does not explain stage 3).
     Δx = −H⁻¹g can only fail to descend if H is indefinite. Which energy term owns that?
     In `solo` only one agent is free, so the solo Hessian IS that agent's diagonal block —
     the per-block eigenvalues below are exactly what the solo solver sees.

  B  `cd_mono_xdot_eps` gates energy AND gradient with the SAME hard `if (u < -eps)`, so it is
     a truncation, not a hysteresis: raising it buys no active-set stability and costs a jump
     of `w·eps²` in E and `2w‖J‖·eps` in ∇E. Measured against `tol_*` here.

  python checks/diag_curvature.py --run logs/100feasible_ccdbox
  python checks/diag_curvature.py --run logs/100feasible_ccdbox --beta-sweep 1,10,30,100,300
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

MATH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MATH))
os.chdir(MATH)

from utils import CONFIG, load_agents_init          # noqa: E402
import optimizer5 as O5                              # noqa: E402
import grad_hess as gh                               # noqa: E402
from trajectory import make_trajectory               # noqa: E402

TERMS = ["vel", "len", "tgt", "wall", "coll", "attr", "box", "mono"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="logs/100feasible_ccdbox")
    ap.add_argument("--beta-sweep", default="", help="e.g. 1,10,30,100,300 (empty = skip)")
    ap.add_argument("--eps-sweep", default="1e-12,1e-9,1e-6")
    args = ap.parse_args()
    run = Path(args.run)

    sol = json.loads((run / "cg_cd_opt.json").read_text())
    cgs = [torch.as_tensor(c, dtype=torch.float64) for c in sol["cg"]]
    cds = [torch.as_tensor(c, dtype=torch.float64) for c in sol["cd"]]
    payload = load_agents_init(CONFIG["agents_init_path"])
    p_stars = [torch.as_tensor(a["end"], dtype=torch.float64) for a in payload["agents"]]
    attr = list(payload.get("attraction_constraints", []))
    w_full = list(CONFIG["weights"])
    ch = float(CONFIG["coll_horizon"])
    na = len(cgs)

    base = O5.Problem(cgs, cds, p_stars, attr, w_full, ch, free_agents=None)
    x = base.mask(base._x_full)
    offs, mask = base._offs, base._mask
    owner = np.searchsorted(np.array(offs[1:]), np.where(mask)[0], side="right")
    trajs = base._traj_from_flat(base._x_full)
    t = base.t
    print(f"run = {run}   agents = {na}   free DOF = {x.size}")
    print(f"cfg = vel_beta={CONFIG['vel_beta']} v_min={CONFIG['v_min']} v_max={CONFIG['v_max']}"
          f" cd_mono_xdot_eps={CONFIG['cd_mono_xdot_eps']:g} tol_full={CONFIG['tol_full']:g}")

    def block_min_eig(weights):
        p = O5.Problem(cgs, cds, p_stars, attr, weights, ch, free_agents=None)
        H = sp.csr_matrix(p.hessian(x))
        out = np.full(na, np.nan)
        for ai in range(na):
            sel = np.where(owner == ai)[0]
            if sel.size:
                B = H[sel][:, sel].toarray()
                out[ai] = float(np.linalg.eigvalsh(0.5 * (B + B.T))[0])
        return out

    # ------------------------------------------------------------------ A
    print("\n" + "=" * 78)
    print("A. 对角块最小特征值 (solo 看到的就是这个)   λ_min < 0  =>  方向可能非下降")
    print("=" * 78)
    print(f"{'term':<8} {'负块数':>8} {'最负 λ_min':>15} {'所在 agent':>11}")
    res = {}
    for label, w in [("TOTAL", w_full)] + [
            (n, [w_full[i] if i == j else 0.0 for i in range(len(w_full))])
            for j, n in enumerate(TERMS)]:
        m = block_min_eig(w)
        res[label] = m
        print(f"{label:<8} {int((m < -1e-10).sum()):>8} {np.nanmin(m):>15.4e} "
              f"{int(np.nanargmin(m)):>11}")
    print("  TOTAL 的最负值若与某个 term 相同 => 那个 term 的负曲率没有被别的项抵消")

    mt = res["TOTAL"]
    print("\n  TOTAL 负曲率最强的 10 个 agent:")
    tt = torch.linspace(0.0, base.duration, 400, dtype=torch.float64)
    dt = float(tt[1] - tt[0])
    for ai in np.argsort(mt)[:10]:
        p = trajs[ai].p(tt).detach().numpy()
        spd = np.linalg.norm(np.diff(p, axis=0), axis=-1) / dt
        print(f"    agent {ai:>3}: λ_min={mt[ai]:>12.4e}  speed=[{spd.min():.4f}, {spd.max():.4f}]"
              f"  超 v_max 的比例={float((spd > base.v_max).mean()):.1%}")

    # ------------------------------------------------------------ A-sweep
    if args.beta_sweep:
        print("\n" + "-" * 78)
        print("A'. vel 的负曲率 vs vel_beta (只改 beta，其余不变)")
        print("-" * 78)
        vel_only = [w if i == 0 else 0.0 for i, w in enumerate(w_full)]
        keep = CONFIG["vel_beta"]
        print(f"{'vel_beta':>9} {'λ_min(vel)':>15} {'负块(vel)':>10} "
              f"{'λ_min(TOTAL)':>15} {'负块(TOTAL)':>12}")
        for b in [float(s) for s in args.beta_sweep.split(",")]:
            CONFIG["vel_beta"] = b
            mv, mo = block_min_eig(vel_only), block_min_eig(w_full)
            print(f"{b:>9.0f} {np.nanmin(mv):>15.4e} {int((mv < -1e-10).sum()):>10} "
                  f"{np.nanmin(mo):>15.4e} {int((mo < -1e-10).sum()):>12}")
        CONFIG["vel_beta"] = keep
        print("  beta 越大 => softplus 因子 exp(-beta*margin) 越小 => |ṗ|→0 处的 1/|ṗ| 发散被压住")

    # ------------------------------------------------------------------ B
    print("\n" + "=" * 78)
    print("B. cd_mono_xdot_eps 的硬截断跳变 (直接测，不推公式)")
    print("=" * 78)
    a = int(np.argmax([float(torch.linalg.norm(gh.grad_xdot_mono(tr, t))) for tr in trajs]))
    tr = trajs[a]
    _, u0, J = gh._xdot_mono_parts(tr, t)
    u0, J = u0.detach(), J.detach()
    q = int(torch.argmin(u0))
    step = J[q] / float(J[q] @ J[q])
    cd0 = tr.cd.detach().reshape(-1).clone()
    keep_eps = CONFIG["cd_mono_xdot_eps"]
    tol = float(CONFIG["tol_full"])
    print(f"  探针 = agent {a} 的最负节点 q={q}  (u[q]={float(u0[q]):.4e})")
    print(f"{'eps':>10} {'ΔE 跳变':>14} {'Δ‖∇‖ 跳变':>14} {'Δ‖∇‖ / tol':>13}  判定")

    def probe(uq, eps):
        CONFIG["cd_mono_xdot_eps"] = eps
        cd = cd0 + (uq - float(u0[q])) * step
        t2 = make_trajectory(tr.cg.detach(), cd, base.duration, k=base.k_sp,
                            k_tmp=base.k_tmp, reparam=base.reparam)
        return (float(gh.energy_xdot_mono(t2, t)),
                float(torch.linalg.norm(gh.grad_xdot_mono(t2, t))))

    for eps in [float(s) for s in args.eps_sweep.split(",")]:
        lo = probe(-1.001 * eps, eps)
        hi = probe(-0.999 * eps, eps)
        dE, dG = abs(lo[0] - hi[0]), abs(lo[1] - hi[1])
        r = dG / tol
        print(f"{eps:>10.0e} {dE:>14.4e} {dG:>14.4e} {r:>12.3g}x  "
              f"{'安全' if r < 0.1 else '!! 判据不可达'}")
    CONFIG["cd_mono_xdot_eps"] = keep_eps
    print("  开关共用同一个阈值 => 这是截断不是迟滞；调大它只增加不连续性，没有稳定性收益")
    print("  真正的迟滞需要开/关两个阈值，那要给 Problem 引入状态")


if __name__ == "__main__":
    main()
