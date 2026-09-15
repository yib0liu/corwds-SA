"""Where does the Hessian's negative curvature come from, what does xdot_eps cost, is the solver's
printed Newton decrement the quantity it claims to be, and which DOFs make the Hessian singular?

Four questions that need no solve, only a finished solution:

  A  `[Sparse*Newton] Search direction not a descent direction (Δx·g ≥ 0)` fires on ~47% of
     iterations in EVERY phase (solo / block / full alike, so it does not explain stage 3).
     Δx = −H⁻¹g can only fail to descend if H is indefinite. Which energy term owns that?
     In `solo` only one agent is free, so the solo Hessian IS that agent's diagonal block —
     the per-block eigenvalues below are exactly what the solo solver sees.

  B  `cd_mono_xdot_eps` gates energy AND gradient with the SAME hard `if (u < -eps)`, so it is
     a truncation, not a hysteresis: raising it buys no active-set stability and costs a jump
     of `w·eps²` in E and `2w‖J‖·eps` in ∇E. Measured against `tol_*` here.

  C  the log prints `1/2Δx^THΔx` beside `Δx⋅∇f(x)`, and for an exact Newton step the two are the
     same number up to sign (½pᵀHp ≡ −½gᵀp when H p = −g). In the logs they differ by up to 10
     decades. C rebuilds H, g and p at one point where they are guaranteed to be consistent, so
     the discrepancy can be attributed instead of guessed, and sweeps the regulariser to show how
     much of ‖p‖ comes from near-zero curvature directions.

  D  C leaves the singularity itself unexplained. A zero ROW of H means that DOF appears in no
     active term's second derivative — the energy does not constrain it — whereas a zero
     EIGENVALUE with all rows non-zero is a rank deficiency no single DOF owns. D counts both,
     names the offending DOFs (agent, c_g point/component or c_d point), measures the time window
     each one influences off the basis functions, and reports which energy term fails to reach it.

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
import scipy.sparse.linalg as spla
import torch

MATH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MATH))
os.chdir(MATH)

from utils import CONFIG, load_agents_init, load_config   # noqa: E402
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

    # The run's own config snapshot, not the live one: `--run` may well point at a variant whose
    # agent set, weights or barrier widths differ from whatever config.yml happens to hold now,
    # and every number below would then describe a problem that was never solved.
    CONFIG.update(load_config(run / "config.yml"))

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
    print(f"cfg = vel_beta={CONFIG['vel_beta']} v_max={CONFIG['v_max']}"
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

    # ------------------------------------------------------------------ C
    # The solver prints `1/2Δx^THΔx` next to `Δx⋅∇f(x)` and the two look like they should match
    # (for p solving H p = −g, ½pᵀHp ≡ −½gᵀp). They never do in the logs. Rather than guess which
    # H or which Δx each one uses, rebuild both here from the run's own exit point: this is the
    # only place where the Hessian, the gradient and the step are known to come from the same x.
    print("\n" + "=" * 78)
    print("C. Newton 方向与 decrement 的口径 (全部在 round-3 出口点重算)")
    print("=" * 78)
    g = np.asarray(base.gradient(x), dtype=np.float64)
    H = sp.csc_matrix(base.hessian(x))
    Hd = H.toarray()
    ev = np.linalg.eigvalsh(0.5 * (Hd + Hd.T))
    print(f"  ‖∇f‖={np.linalg.norm(g):.6e}   λ_min={ev[0]:.4e}   λ_max={ev[-1]:.4e}   "
          f"|λ_max/λ_min|={abs(ev[-1] / ev[0]):.3e}")
    print(f"  负特征值 {int((ev < -1e-10).sum())}/{ev.size}，|λ|<1e-8 的 {int((abs(ev) < 1e-8).sum())} 个")
    print(f"\n{'λ (reg)':>10} {'‖p‖':>12} {'‖Hp+g‖/‖g‖':>13} {'gᵀp':>14} "
          f"{'½pᵀHp':>14} {'-½gᵀp':>14} {'比值':>9}")
    ident = sp.identity(x.size, format="csc")
    for lam in dict.fromkeys([0.0, float(CONFIG["newton_reg_weight_min_full"]),
                              float(CONFIG["newton_reg_weight_min"]), 1.0]):
        p = spla.spsolve((H + lam * ident).tocsc(), -g)
        gp = float(g @ p)
        dec = 0.5 * float(p @ (H @ p))
        print(f"{lam:>10.0e} {np.linalg.norm(p):>12.4e} "
              f"{np.linalg.norm(H @ p + g) / np.linalg.norm(g):>13.2e} {gp:>14.4e} "
              f"{dec:>14.4e} {-0.5 * gp:>14.4e} {dec / (-0.5 * gp):>9.3g}")
    print("  λ=0 行的比值必须是 1 (代数恒等式)；日志里的 1/2Δx^THΔx 若与这一行的 ½pᵀHp 不同量级，")
    print("  它就不是本次迭代的 Newton decrement，据它设停止阈值没有意义。")
    print("  ‖p‖ 随 λ 的塌缩幅度 = 步长里有多少来自近零特征值方向。")

    # ------------------------------------------------------------------ D
    # §C says the round-3 Hessian is singular; D asks which DOFs own that. The two possible
    # answers need different fixes, and they are cleanly separable:
    #   a row of H that is entirely zero  <=>  that DOF appears in no active term's second
    #   derivative  =>  the energy does not determine it at all (an UNCOVERED DOF);
    #   rows all non-zero but a zero eigenvalue exists  =>  a genuine rank deficiency / gauge
    #   freedom, where no single DOF is to blame.
    # So: count zero ROWS and zero EIGENVALUES and compare. Then name the DOFs (agent, c_g point
    # and component vs c_d point), measure what time window each one influences, and ask which
    # energy term fails to reach it.
    print("\n" + "=" * 78)
    print("D. 近零谱归属：未覆盖的自由度，还是真秩亏？")
    print("=" * 78)
    fidx = np.where(mask)[0]
    local = fidx - np.array(offs)[owner]
    n_cg_of = np.array(base.n_cgs)[owner]
    is_cd = local >= n_cg_of
    cp = np.where(is_cd, local - n_cg_of, local // 2)
    print(f"  free DOF {x.size} = c_g {int((~is_cd).sum())} + c_d {int(is_cd.sum())}")
    print(f"\n{'τ':>8} {'零行数':>8} {'其中 c_g':>10} {'其中 c_d':>10} {'|λ|<τ 的特征值':>16} {'零行/近零谱':>12}")
    rown = np.linalg.norm(Hd, axis=1)
    for tau in (1e-10, 1e-8, 1e-6):
        z = rown < tau
        n_null = int((abs(ev) < tau).sum())
        print(f"{tau:>8.0e} {int(z.sum()):>8} {int((z & ~is_cd).sum()):>10} "
              f"{int((z & is_cd).sum()):>10} {n_null:>16} {int(z.sum()) / n_null:>11.0%}")
    print("  这一列越接近 100%，近零谱就越是「能量根本不约束的自由度」而非需要重新参数化的秩亏；")
    print("  差额那部分是被某项碰到但曲率极弱的自由度，不是某个自由度单独负责的规范自由度。")

    # Which term reaches which DOF. One term at a time (the same one-hot trick as §A): a DOF whose
    # row is zero in EVERY term is uncovered by construction, and a term whose c_d column of this
    # table is the full count contributes no curvature to the time spline at all.
    print(f"\n  逐项覆盖（该项 Hessian 的零行数，τ=1e-8；= 该项完全不约束的自由度数）")
    print(f"{'term':<8} {'零行 c_g':>10} {'/ 总 c_g':>9} {'零行 c_d':>10} {'/ 总 c_d':>9}")
    zero_all = np.ones(x.size, dtype=bool)
    for j, name in enumerate(TERMS):
        w1 = [w_full[i] if i == j else 0.0 for i in range(len(w_full))]
        rn = np.linalg.norm(sp.csr_matrix(
            O5.Problem(cgs, cds, p_stars, attr, w1, ch, free_agents=None).hessian(x)).toarray(), axis=1)
        z = rn < 1e-8
        zero_all &= z
        print(f"{name:<8} {int((z & ~is_cd).sum()):>10} {int((~is_cd).sum()):>9} "
              f"{int((z & is_cd).sum()):>10} {int(is_cd.sum()):>9}")
    print(f"  {'ALL':<6} {int((zero_all & ~is_cd).sum()):>10} {int((~is_cd).sum()):>9} "
          f"{int((zero_all & is_cd).sum()):>10} {int(is_cd.sum()):>9}   <- 所有项都不碰的自由度")

    # Freezing these DOFs is only sound if the energy does not want to move them either. A zero
    # Hessian row does NOT imply a zero gradient entry -- a term that is linear in a DOF has
    # exactly that signature -- so this is the gate any "just freeze them" fix has to pass.
    zr = np.where(rown < 1e-8)[0]
    gz = np.abs(g[zr])
    print(f"\n  零行自由度上的梯度：max|g_i|={gz.max():.3e}  中位={np.median(gz):.3e}  "
          f"‖g_zero‖/‖g‖={np.linalg.norm(g[zr]) / np.linalg.norm(g):.3e}")
    print("  这个比值必须接近 0，否则能量确实想动这些自由度，冻结就会改变解。")

    # What each uncovered DOF actually influences, measured off the basis functions rather than
    # derived from the knot vector: the column of ∂x/∂c_d (or of ∂γ/∂c_g, evaluated at s=x(t)) is
    # that control point's influence, so its non-zero t-range IS its support in seconds. If a DOF's
    # support lies past coll_horizon, no collision/attraction node can ever see it.
    tg = torch.linspace(0.0, base.duration, 601, dtype=torch.float64)
    print(f"\n  零行自由度的支撑区间（τ=1e-8，共 {zr.size} 个，coll_horizon={ch:g}s）")
    print(f"{'#':>4} {'agent':>6} {'kind':>5} {'cp':>4} {'支撑 t 区间 (s)':>18} {'与 [0,ch] 相交':>14}")
    n_past = 0
    for r in zr:
        a = int(owner[r])
        if is_cd[r]:
            col = trajs[a].temporal.basis_ders(tg / base.duration, 0)[0][:, int(cp[r])]
        else:
            col = trajs[a].spatial.basis_ders(trajs[a].x(tg), 0)[0][:, int(cp[r])]
        nz = torch.nonzero(col.abs() > 1e-12).reshape(-1)
        t0, t1 = float(tg[nz[0]]), float(tg[nz[-1]])
        hit = t0 <= ch
        n_past += not hit
        if r in zr[:12]:
            print(f"{r:>4} {a:>6} {'c_d' if is_cd[r] else 'c_g':>5} {int(cp[r]):>4} "
                  f"{f'[{t0:.2f}, {t1:.2f}]':>18} {'yes' if hit else 'NO':>14}")
    print(f"  ({min(zr.size, 12)} shown) 支撑完全落在 coll_horizon 之后的: {n_past}/{zr.size}")
    print("  c_g 有长度项做无条件兜底，c_d 没有任何无条件项 —— 上面两张表就是在检验这一点。")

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
