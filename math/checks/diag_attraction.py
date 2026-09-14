"""Attraction term: is the analytic gradient/Hessian the derivative of the analytic ENERGY?

Autograd and the analytic path are two derivations of the same formula, so agreeing with each
other is not proof. This compares BOTH against central finite differences of
`gh.energy_attraction` alone -- an oracle that calls neither derivative implementation.

    python checks/diag_attraction.py [--nodes N] [--step 1e-5]

It also sweeps the FD step, because a single step can accidentally cancel (too large:
truncation; too small: round-off).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import grad_hess as gh  # noqa: E402
import optimizer5 as o5  # noqa: E402
from utils import CONFIG  # noqa: E402


def energy_of(z, n_cgs, n_cds, dur, k, reparam, t, sigma, beta):
    cgs, cds = gh.unpack_batch(z, n_cgs, n_cds)
    trajs = [gh.make_trajectory(a, b, dur, k=k, reparam=reparam) for a, b in zip(cgs, cds)]
    return gh.energy_attraction(trajs, t, sigma, beta, agent_indices=[0, 1])


def fd_grad(fn, z, h):
    g = torch.zeros_like(z)
    for i in range(z.numel()):
        zp, zm = z.clone(), z.clone()
        zp[i] += h
        zm[i] -= h
        g[i] = (fn(zp) - fn(zm)) / (2 * h)
    return g


def fd_hess(fn, z, h):
    n = z.numel()
    H = torch.zeros(n, n, dtype=z.dtype)
    for j in range(n):
        zp, zm = z.clone(), z.clone()
        zp[j] += h
        zm[j] -= h
        H[:, j] = (fd_grad(fn, zp, h) - fd_grad(fn, zm, h)) / (2 * h)
    return H


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nodes", type=int, default=10)
    ap.add_argument("--step", type=float, default=1e-5)
    args = ap.parse_args()

    cgs, cds, _, _ = o5.load_init_agents()
    k, dur = int(CONFIG["k"]), float(CONFIG["traj_duration"])
    reparam = CONFIG["reparam"]
    sigma, beta = float(CONFIG["attr_sigma"]), float(CONFIG["pair_beta"])
    t = torch.linspace(0.0, dur, args.nodes, dtype=torch.float64)

    traj_a = gh.make_trajectory(cgs[0], cds[0], dur, k=k, reparam=reparam)
    traj_b = gh.make_trajectory(cgs[1], cds[1], dur, k=k, reparam=reparam)
    n_cgs = [traj_a.cg.numel(), traj_b.cg.numel()]
    n_cds = [traj_a.cd.numel(), traj_b.cd.numel()]
    z = gh.pack_batch([cgs[0], cgs[1]], [cds[0], cds[1]]).detach().clone()
    fn = lambda zz: energy_of(zz, n_cgs, n_cds, dur, k, reparam, t, sigma, beta)

    g_ana = gh.ana_grad_attraction(traj_a, traj_b, t, sigma, beta)
    g_auto = gh.auto_grad_attraction(traj_a, traj_b, t, sigma, beta)
    H_ana = gh.ana_hess_attraction(traj_a, traj_b, t, sigma, beta)
    H_auto = gh.auto_hess_attraction(traj_a, traj_b, t, sigma, beta)

    print(f"agents 0/1: n_cg={n_cgs} n_cd={n_cds}  packed dim={z.numel()}  nodes={args.nodes}")
    print(f"pair distance over the grid: "
          f"{float((traj_a.p(t) - traj_b.p(t)).norm(dim=-1).min()):.3f} .. "
          f"{float((traj_a.p(t) - traj_b.p(t)).norm(dim=-1).max()):.3f} m  (sigma={sigma})")

    print("\ngradient vs FD oracle")
    print(f"   {'h':>10} {'|FD|':>14} {'rel ana':>11} {'rel auto':>11}")
    for h in (args.step * 10, args.step, args.step / 10):
        g_fd = fd_grad(fn, z, h)
        ra = float((g_ana - g_fd).norm()) / max(float(g_fd.norm()), 1e-30)
        ru = float((g_auto - g_fd).norm()) / max(float(g_fd.norm()), 1e-30)
        print(f"   {h:>10.1e} {float(g_fd.norm()):>14.6e} {ra:>11.3e} {ru:>11.3e}")

    print("\nHessian vs FD oracle")
    print(f"   {'h':>10} {'|FD|':>14} {'rel ana':>11} {'rel auto':>11}")
    H_fd = None
    for h in (args.step, args.step / 10):
        H_fd = fd_hess(fn, z, h)
        ra = float((H_ana - H_fd).abs().max()) / max(float(H_fd.abs().max()), 1e-30)
        ru = float((H_auto - H_fd).abs().max()) / max(float(H_fd.abs().max()), 1e-30)
        print(f"   {h:>10.1e} {float(H_fd.abs().max()):>14.6e} {ra:>11.3e} {ru:>11.3e}")

    d = (H_ana - H_auto).abs()
    idx = int(d.argmax())
    i, j = divmod(idx, d.shape[1])
    print(f"\nworst ana-vs-auto Hessian entry ({i},{j}): ana={float(H_ana[i, j]):.6g} "
          f"auto={float(H_auto[i, j]):.6g} fd={float(H_fd[i, j]):.6g}")
    print(f"   entry {i} is in {'c_g' if i < n_cgs[0] else 'c_d'} of agent "
          f"{0 if i < n_cgs[0] + n_cds[0] else 1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
