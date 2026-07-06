"""Verify analytical grad/Hessian vs PyTorch autograd.

Run:
  python3 math/verify_grad_hess.py
  python3 math/verify_grad_hess.py --viz-dir math/imgs/viz_verify
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import Tensor

from utils import CONFIG, max_abs_err, rel_err

from trajectory import SpatialCurve, TemporalReparam, Trajectory

import grad_hess as gh


def check_velocity(traj: Trajectory, t: Tensor, *, v_target: float = 0.0):
    print("  checking velocity...")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_velocity(traj, t, v_target=v_target)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_velocity(traj, t, v_target=v_target)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")


def check_length(traj: Trajectory, s: Tensor):
    print("  checking length...")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_length(traj, s)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_length(traj, s)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")


def check_target(traj: Trajectory, p_star: Tensor):
    print("  checking target...")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_target(traj, p_star)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_target(traj, p_star)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")


def check_wall(traj: Trajectory, s: Tensor, sdf, d_wall: float, x0: float):
    print("  checking wall...")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_wall(traj, s, sdf, d_wall, x0)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_wall(traj, s, sdf, d_wall, x0)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")


def check_collision(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, tau: float, beta: float):
    print("  checking collision...")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_collision(traj_a, traj_b, t, tau, beta)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_collision(traj_a, traj_b, t, tau, beta)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")


def check_attraction(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, sigma: float, beta: float):
    print("  checking attraction...")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_attraction(traj_a, traj_b, t, sigma, beta)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_attraction(traj_a, traj_b, t, sigma, beta)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify grad/Hessian vs autograd")
    parser.add_argument("--viz-dir", help="Write grad/Hess verify plots to this directory")
    args = parser.parse_args()

    k, duration = CONFIG["k"], CONFIG["traj_duration"]

    cg1 = torch.tensor(
        [
            [4.2, 3.0],
            [7.2, 16.8],
            [15.0, 13.2],
            [12.0, 25.2],
            [22.8, 21.0],
            [27.0, 6.0],
            [27.6, 25.8],
        ],
    )
    cg2 = torch.tensor(
        [
            [3.3, 24.6],
            [25.2, 18.0],
            [6.0, 9.0],
            [27.0, 5.4],
        ],
    )
    cd1 = torch.linspace(0.0, 1.0, cg1.shape[0] * 2)
    cd2 = torch.linspace(0.0, 1.0, cg2.shape[0] * 2)

    spatial1 = SpatialCurve(cg1, k=k, n=cg1.shape[0])
    # temporal = LinearTemporalReparam(duration)
    # temporal = ConstantTemporalReparam(duration)
    temporal1 = TemporalReparam(cd1, duration, k=k, n=cd1.shape[0])
    traj1 = Trajectory(spatial1, temporal1)

    spatial2 = SpatialCurve(cg2, k=k, n=cg2.shape[0])
    # temporal = LinearTemporalReparam(duration)
    # temporal = ConstantTemporalReparam(duration)
    temporal2 = TemporalReparam(cd2, duration, k=k, n=cd2.shape[0])
    traj2 = Trajectory(spatial2, temporal2)

    duration = traj1.duration
    t = torch.linspace(0.0, duration, CONFIG["viz_n_t"])
    s = torch.linspace(0.0, 1.0, CONFIG["viz_n_s"])
    t_coll = t
    t0, t1 = 0.4, duration * 0.76
    t_attr = torch.linspace(t0, t1, CONFIG["viz_n_t"])
    one = torch.tensor(1.0, dtype=cg1.dtype)
    p_star1 = traj1.spatial.gamma(one) + torch.tensor([0.40, 0.35], dtype=cg1.dtype)
    p_star2 = traj2.spatial.gamma(one) + torch.tensor([0.35, -0.45], dtype=cg2.dtype)

    wall_x = CONFIG["wall_x"]
    d_wall = CONFIG["d_wall"]
    wall_x0 = CONFIG["wall_x0"]
    coll_tau = CONFIG["coll_tau"]
    pair_beta = CONFIG["pair_beta"]
    attr_sigma = CONFIG["attr_sigma"]
    sdf = gh.HalfPlaneSDF(wall_x=wall_x)

    check_velocity(traj1, t, v_target=0.0)
    check_velocity(traj1, t, v_target=1.0)
    check_length(traj1, s)
    check_target(traj1, p_star1)
    check_collision(traj1, traj2, t_coll, tau=coll_tau, beta=pair_beta)
    check_wall(traj1, s, sdf, d_wall, wall_x0)
    check_attraction(traj1, traj2, t_attr, sigma=attr_sigma, beta=pair_beta)
    e_attr = gh.energy_attraction(
        [traj1, traj2], t_attr, attr_sigma, pair_beta, agent_indices=[0, 1],
    ).item()
    print(f"E_attr = {e_attr:.6e}   window [{t0}, {t1}], σ = {attr_sigma}")

    if args.viz_dir:
        run_spline_viz(
            Path(args.viz_dir),
            traj1,
            duration=duration,
            reparam=traj1.reparam,
            label="agent_0",
            n_t=t.numel(),
            n_s=s.numel(),
            n_plot=CONFIG["viz_n_plot"],
            decimals=CONFIG["viz_decimals"],
        )
        viz_single_agent(out_dir / "agent_0", traj1, t, s, p_star1, n_plot=n_plot, label="agent_0")
        viz_collision(out_dir, traj1, traj2, t_coll, n_plot=n_plot)
        viz_attraction(out_dir, traj1, traj2, t_attr, duration, n_plot=n_plot)

if __name__ == "__main__":
    main()
