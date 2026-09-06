"""Where does the stage-3 residual live, and which constraint owns it?

Run 3 (full unblocked Newton) never reaches `tol_full`: it burns `max_iter_full` and stops
around ‖∇E‖ ~ 1e-1. This script takes the *finished* solution a run wrote to
`cg_cd_opt.json` and attributes that residual, without re-solving anything.

  python checks/diag_stage3.py --run logs/100feasible_ccdbox

Sections
  1  per-term ‖∇term‖ via the C++ one-hot weight trick (same as loss_log.log_term_step)
  2  per-agent ‖∇f‖ + concentration curve
  3  active-set census: pair / wall / cd-box, how many sit inside the barrier band
  4  per-term breakdown for the worst agents, against a converged one as control
  5  mono (xdot) detail: u(t) map, and whether the active set flips under a tiny nudge

Nothing here is imported by the optimizers.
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
import optimizer5 as O5                              # noqa: E402
import grad_hess as gh                               # noqa: E402

OUT = Path("/apdcephfs_cq11/share_4502729/yiboliu/result")
TERMS = ["vel", "len", "tgt", "wall", "coll", "attr", "box", "mono"]


def load(run: Path):
    sol = json.loads((run / "cg_cd_opt.json").read_text())
    cgs = [torch.as_tensor(c, dtype=torch.float64) for c in sol["cg"]]
    cds = [torch.as_tensor(c, dtype=torch.float64) for c in sol["cd"]]
    payload = load_agents_init(CONFIG["agents_init_path"])
    p_stars = [torch.as_tensor(a["end"], dtype=torch.float64) for a in payload["agents"]]
    attr = list(payload.get("attraction_constraints", []))
    return cgs, cds, p_stars, attr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="logs/100feasible_ccdbox")
    ap.add_argument("--top", type=int, default=6, help="how many worst agents to detail")
    ap.add_argument("--save", default=None, help="npz tag under the result dir")
    args = ap.parse_args()
    run = Path(args.run)

    cgs, cds, p_stars, attr = load(run)
    w_full = list(CONFIG["weights"])
    ch = float(CONFIG["coll_horizon"])
    prob = O5.Problem(cgs, cds, p_stars, attr, w_full, ch, free_agents=None)
    x_full = prob._x_full.copy()
    x = prob.mask(x_full)
    offs, mask = prob._offs, prob._mask
    na = len(cgs)

    E = float(prob.value(x))
    g = np.asarray(prob.gradient(x)).reshape(-1)
    gn = float(np.linalg.norm(g))
    print(f"run   = {run}")
    print(f"cfg   = vel_beta={CONFIG['vel_beta']} cd_mono_xdot_eps={CONFIG['cd_mono_xdot_eps']:g}"
          f" coll_x0={CONFIG['coll_x0']} tol_full={CONFIG['tol_full']:g}")
    print(f"E     = {E:.6e}   ‖∇E‖ = {gn:.6e}   free DOF = {g.size}   agents = {na}")

    def full_grad(weights):
        p = O5.Problem(cgs, cds, p_stars, attr, weights, ch, free_agents=None)
        gf = np.zeros(mask.size)
        gf[mask] = np.asarray(p.gradient(x)).reshape(-1)
        return float(p.value(x)), gf

    # ---------------------------------------------------------------- 1
    print("\n=== 1. 各能量项的贡献 ===")
    print(f"{'term':<6} {'weighted value':>16} {'‖∇term‖':>14} {'/‖∇E‖':>9}")
    G = {}
    for i, name in enumerate(TERMS):
        w = [0.0] * len(w_full)
        w[i] = w_full[i]
        v, gf = full_grad(w)
        G[name] = gf
        n = float(np.linalg.norm(gf[mask]))
        print(f"{name:<6} {v:>16.6e} {n:>14.6e} {n / max(gn, 1e-300):>8.1f}x")
    print(f"{'TOTAL':<6} {E:>16.6e} {gn:>14.6e}")
    print("  比值 >1 = 该项梯度被别的项抵消掉了；已收敛的 agent 也会这样，属正常平衡")

    # ---------------------------------------------------------------- 2
    print("\n=== 2. 逐 agent ‖∇f‖ ===")
    gf_tot = np.zeros(mask.size)
    gf_tot[mask] = g
    G["TOTAL"] = gf_tot
    per = np.array([np.linalg.norm(gf_tot[offs[i]:offs[i + 1]]) for i in range(na)])
    order = np.argsort(-per)
    print(f"  中位 = {np.median(per):.4e}   最小 = {per.min():.4e}   "
          f"‖∇f‖>{CONFIG['tol_full']:g} 的 agent = {(per > float(CONFIG['tol_full'])).sum()}/{na}")
    for i in order[:args.top]:
        print(f"    agent {i:>3}: {per[i]:.6e}   ({100 * per[i] ** 2 / gn ** 2:5.1f}% of ‖∇E‖²)")
    cum = np.cumsum(per[order] ** 2) / gn ** 2
    print("  " + "  ".join(f"{f:.0%}->{int(np.searchsorted(cum, f)) + 1}个"
                           for f in (0.5, 0.8, 0.9, 0.99)))

    # ---------------------------------------------------------------- 3
    print("\n=== 3. 活动集普查 ===")
    trajs = prob._traj_from_flat(x_full)
    t_coll = prob.t_coll
    P = torch.stack([tr.p(t_coll) for tr in trajs]).detach().cpu().numpy()
    nt = P.shape[1]
    contact = 2.0 * float(prob.coll_tau)
    x0 = float(CONFIG["coll_x0"])
    iu = np.triu_indices(na, 1)
    gaps = np.stack([np.linalg.norm(P[iu[0], k] - P[iu[1], k], axis=-1) - contact
                     for k in range(nt)], axis=1)
    pmin = gaps.min(axis=1)
    print(f"  pair  {iu[0].size} 对 x {nt} 节点: dead(gap<=0)={int((gaps <= 0).sum())}  "
          f"in band(0,{x0}]={int(((gaps > 0) & (gaps <= x0)).sum())}  "
          f"min gap={pmin.min():.6e}")
    for eps in (1e-3, 1e-2):
        print(f"    min-gap 在带边缘 {x0}±{eps} 内的 pair = {int((np.abs(pmin - x0) <= eps).sum())}"
              f"   (barrier 在带边是 C² 收口，进出光滑)")
    S = np.concatenate([prob.sdf.distance(tr.p(t_coll)).detach().cpu().numpy()
                        for tr in trajs]) - float(prob.d_wall)
    print(f"  wall  {S.size} 节点: dead={int((S <= 0).sum())}  "
          f"in band(0,{prob.wall_x0}]={int(((S > 0) & (S <= prob.wall_x0)).sum())}  "
          f"min={S.min():.6e}")
    cd_all = np.concatenate([c.detach().cpu().numpy().reshape(-1)[1:] for c in cds])
    b0 = float(CONFIG["cd_box_x0"])
    print(f"  box   {cd_all.size} 个 c_d: 越界={int((cd_all <= 0).sum() + (cd_all >= 1).sum())}  "
          f"in band={int(((cd_all < b0) | (cd_all > 1 - b0)).sum())}  "
          f"range=[{cd_all.min():.3e}, {cd_all.max():.6f}]")

    # ---------------------------------------------------------------- 4
    top = list(order[:args.top])
    ctrl = int(order[-1])
    print(f"\n=== 4. 最差 {args.top} 个 agent 的逐项分解 (对照: agent {ctrl}, 已收敛) ===")
    print(f"{'agent':>6} {'TOTAL':>11} " + " ".join(f"{t:>10}" for t in TERMS))

    def anorm(name, a):
        return float(np.linalg.norm(G[name][offs[a]:offs[a + 1]]))

    for a in top + [ctrl]:
        tag = "  <- 对照" if a == ctrl else ""
        print(f"{a:>6} {anorm('TOTAL', a):>11.4e} "
              + " ".join(f"{anorm(t, a):>10.3e}" for t in TERMS) + tag)

    # ---------------------------------------------------------------- 5
    print("\n=== 5. mono (xdot) 细节 ===")
    t = prob.t
    eps = float(CONFIG["cd_mono_xdot_eps"])
    T = float(prob.duration)
    print(f"  u = T*xdot (常速时 u≡1), 活动条件 u < -{eps:g},  n_t={t.numel()}")
    print("  '.'=u>1e-3   'o'=|u|<=1e-3   'X'=u<-1e-3")
    print(f"{'agent':>6} {'min u':>11} {'活动':>5} {'E_mono':>11} {'‖∇mono‖':>11}  u(t)")
    allmin = np.empty(na)
    for a in range(na):
        _, u, _ = gh._xdot_mono_parts(trajs[a], t)
        allmin[a] = float(u.detach().min())
    for a in top + [ctrl]:
        _, u, _ = gh._xdot_mono_parts(trajs[a], t)
        u = u.detach()
        s = "".join("X" if v < -1e-3 else ("o" if abs(v) <= 1e-3 else ".") for v in u)
        print(f"{a:>6} {float(u.min()):>11.3e} {int((u < -eps).sum()):>5} "
              f"{float(gh.energy_xdot_mono(trajs[a], t)):>11.3e} "
              f"{float(torch.linalg.norm(gh.grad_xdot_mono(trajs[a], t))):>11.3e}  {s}")
    print(f"  全体: min u 中位={np.median(allmin):.3e}   "
          f"|min u|<1e-3 的 agent={int((np.abs(allmin) < 1e-3).sum())}/{na}")

    print("\n  活动集稳定性 (沿 mono 梯度方向平移 c_d, 看活动节点数)")
    deltas = [-1e-4, -1e-6, -1e-8, 0.0, 1e-8, 1e-6, 1e-4]
    print(f"{'agent':>6} " + " ".join(f"{d:>10.0e}" if d else f"{0:>10}" for d in deltas))
    rng = np.random.default_rng(0)
    for a in top:
        _, u0, J = gh._xdot_mono_parts(trajs[a], t)
        u0, J = u0.detach(), J.detach()
        d0 = gh.grad_xdot_mono(trajs[a], t).detach()
        if float(torch.linalg.norm(d0)) < 1e-30:
            d0 = torch.as_tensor(rng.standard_normal(d0.numel()))
        d0 = d0 / torch.linalg.norm(d0)
        print(f"{a:>6} " + " ".join(f"{int(((u0 + d * (J @ d0)) < -eps).sum()):>10}"
                                    for d in deltas))
    print("  数字随扰动跳变 => Newton 每步面对不同的分片二次函数 (relu(-u)² 在 u=0 只有 C¹)")

    if args.save:
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(OUT / f"diag_stage3_{args.save}.npz", per_agent=per, pair_min=pmin,
                 wall=S, cd=cd_all, grad=g, mono_min_u=allmin, E=E, gnorm=gn)
        print(f"\n-> {OUT}/diag_stage3_{args.save}.npz")


if __name__ == "__main__":
    main()
