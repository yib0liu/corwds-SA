"""Collision barrier is the official IPC barrier b(d-2τ); the wall is still a clog barrier
(different shape: IPC diverges smoothly to +∞ at contact, clog has a 1e9 dead branch).

Three checks:
  1. shape: E_coll(ipc) vs E_wall(clog) side by side;
  2. derivatives: cpp analytic dh/dq, d2h/dq2 (q = d^2) vs central finite differences;
  3. cpp vs torch: energy_full / grad_full / hess_full agree on the real 100-agent problem.

  python checks/test_coll_barrier.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grad_hess as gh
import grad_hess_cpp as ghc
import optimizer5 as o5
from utils import CONFIG


def clog(x, x0):
    if x > x0:
        return 0.0
    if x <= 0.0:
        return 1e9
    return -(x - x0) ** 2 / x * np.log(x / x0)


def ipc(u, x0):
    """Official IPC barrier b(d) (matches grad_hess.ipc_barrier / cpp ipc_barrier_energy)."""
    if u >= x0:
        return 0.0
    t = (u if u > 0.0 else 1e-12) / x0
    return -(t - 1.0) ** 2 * np.log(t)


def main():
    tau = float(CONFIG["coll_tau"])
    x0 = float(CONFIG.get("coll_x0", CONFIG["wall_x0"]))
    dw = float(CONFIG["d_wall"])
    wx0 = float(CONFIG["wall_x0"])
    print(f"coll: ipc barrier b(d - {tau}, {x0})   support d > {tau + x0}   diverges d -> {tau}+")
    print(f"wall: clog(d_sdf - {dw}, {wx0})        support d_sdf > {dw + wx0}   dead d_sdf <= {dw}")
    print(f"\n{'d':>7} {'E_coll(ipc)':>12} {'E_wall(clog)':>16}")
    for d in (0.66, 0.64, 0.62, 0.61, 0.605, 0.602, 0.60, 0.55, 0.40, 0.30, 0.10, 0.002):
        print(f"{d:>7.3f} {ipc(d - tau, x0):>12.6g} {clog(d - dw, wx0):>16.6g}")

    # ---- 2. analytic derivatives in q = d^2 vs finite differences (torch path) ----
    print("\nderivatives w.r.t. q = d^2 (torch analytic vs central FD):")
    print(f"{'d':>7} {'h1':>13} {'h1_fd':>13} {'rel':>9} {'h2':>13} {'h2_fd':>13} {'rel':>9}")
    worst = 0.0
    for d in (0.655, 0.64, 0.625, 0.61, 0.605, 0.602):
        q = torch.tensor([d * d], dtype=torch.float64)
        h1 = float(gh.dh_coll_dd2(q, tau))
        h2 = float(gh.d2h_coll_dd2(q, tau))
        e = max(1e-11, abs(float(q)) * 1e-6)
        qp, qm = q + e, q - e
        h1_fd = float((gh.h_coll(qp, tau) - gh.h_coll(qm, tau)) / (2 * e))
        h2_fd = float((gh.dh_coll_dd2(qp, tau) - gh.dh_coll_dd2(qm, tau)) / (2 * e))
        r1 = abs(h1 - h1_fd) / max(abs(h1_fd), 1e-30)
        r2 = abs(h2 - h2_fd) / max(abs(h2_fd), 1e-30)
        worst = max(worst, r1, r2)
        print(f"{d:>7.4f} {h1:>13.6g} {h1_fd:>13.6g} {r1:>9.2e} "
              f"{h2:>13.6g} {h2_fd:>13.6g} {r2:>9.2e}")
    print(f"worst relative FD error: {worst:.2e}  {'OK' if worst < 1e-5 else 'FAIL'}")
    bad = 0 if worst < 1e-5 else 1

    # ---- 3. cpp vs torch on the real problem ----
    pb = o5.Problem(*o5.load_init_agents(), list(CONFIG["weights"]),
                    float(CONFIG["coll_horizon"]))
    n = len(pb.n_cgs)
    kw = pb._kw
    trajs = pb._traj_from_flat(pb._x_full)
    e_t = float(gh.energy_full(trajs, pb.p_stars, **kw))
    e_c = ghc.energy_full(trajs, pb.p_stars, **kw)
    g_t = gh.ana_grad_full(trajs, pb.p_stars, **kw).numpy()
    g_c = ghc.ana_grad_full(trajs, pb.p_stars, **kw).numpy()
    H_t = gh.ana_hess_full(trajs, pb.p_stars, **kw).numpy()
    H_c = ghc.ana_hess_full(trajs, pb.p_stars, **kw).numpy()
    print(f"\ncpp vs torch on the real init (100 agents):")
    e_rel = abs(e_t - e_c) / max(abs(e_t), 1e-30)
    print(f"  E    torch={e_t:.10e}  cpp={e_c:.10e}  rel={e_rel:.2e}")
    bad += 0 if e_rel <= 1e-12 else 1
    for name, a, b in (("grad", g_t, g_c), ("hess", H_t, H_c)):
        num = float(np.max(np.abs(a - b)))
        den = max(float(np.max(np.abs(a))), 1e-30)
        print(f"  {name} max|Δ|={num:.3e}  max|ref|={den:.3e}  rel={num / den:.2e}")
        bad += 0 if num / den <= 1e-12 else 1

    print(f"\n{'ALL OK' if bad == 0 else f'{bad} FAILED'}")
    assert bad == 0, f"{bad} barrier check(s) failed (FD mismatch or cpp-vs-torch drift)"


if __name__ == "__main__":
    main()
