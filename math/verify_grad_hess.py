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
from traj_viz import run_spline_viz
from verify_viz import viz_single_agent, viz_collision, viz_attraction

def check_velocity(traj: Trajectory, t: Tensor, *, v_target: float = 0.0) -> tuple[float, float]:
    print(f"\n  checking velocity (v_target={v_target})...")
    e = gh.energy_velocity(traj, t, v_target=v_target).item()
    print(f"  E_vel = {e:.{4}e}")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_velocity(traj, t, v_target=v_target)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_velocity(traj, t, v_target=v_target)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")
    return t1 - t0, t2 - t1


def check_length(traj: Trajectory, s: Tensor) -> tuple[float, float]:
    print("\n  checking length...")
    e = gh.energy_length(traj.spatial, s).item()
    print(f"  E_len = {e:.{4}e}")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_length(traj, s)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_length(traj, s)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")
    return t1 - t0, t2 - t1


def check_target(traj: Trajectory, p_star: Tensor) -> tuple[float, float]:
    print("\n  checking target...")
    e = gh.energy_target(traj.spatial, p_star).item()
    print(f"  E_tgt = {e:.{4}e}")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_target(traj, p_star)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_target(traj, p_star)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")
    return t1 - t0, t2 - t1


def check_wall(traj: Trajectory, s: Tensor, sdf, d_wall: float, x0: float) -> tuple[float, float]:
    print("\n  checking wall...")
    e = gh.energy_wall(traj.spatial, s, sdf, d_wall, x0).item()
    print(f"  E_wall = {e:.{4}e}")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_wall(traj, s, sdf, d_wall, x0)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_wall(traj, s, sdf, d_wall, x0)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")
    return t1 - t0, t2 - t1


def check_collision(
    traj_a: Trajectory, traj_b: Trajectory, t: Tensor, tau: float, beta: float,
) -> tuple[float, float]:
    print("\n  checking collision...")
    e = gh.energy_collision([traj_a, traj_b], t, tau, beta).item()
    print(f"  E_coll = {e:.{4}e}")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_collision(traj_a, traj_b, t, tau, beta)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_collision(traj_a, traj_b, t, tau, beta)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")
    return t1 - t0, t2 - t1


def check_attraction(
    traj_a: Trajectory, traj_b: Trajectory, t: Tensor, sigma: float, beta: float,
) -> tuple[float, float]:
    print("\n  checking attraction...")
    e = gh.energy_attraction([traj_a, traj_b], t, sigma, beta, agent_indices=[0, 1]).item()
    print(f"  E_attr = {e:.{4}e}   window [{t[0].item():.2f}, {t[-1].item():.2f}], σ = {sigma}")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_attraction(traj_a, traj_b, t, sigma, beta)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_attraction(traj_a, traj_b, t, sigma, beta)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")
    return t1 - t0, t2 - t1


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
    attr_t0 = CONFIG["attr_t0"]
    attr_t1 = duration * CONFIG["attr_t1_frac"]
    t_attr = torch.linspace(attr_t0, attr_t1, CONFIG["viz_n_t"])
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

    t_auto_total = 0.0
    t_ana_total = 0.0
    for t_auto, t_ana in (
        check_velocity(traj1, t, v_target=0.0),
        check_velocity(traj1, t, v_target=1.0),
        check_length(traj1, s),
        check_target(traj1, p_star1),
        check_collision(traj1, traj2, t_coll, tau=coll_tau, beta=pair_beta),
        check_wall(traj1, s, sdf, d_wall, wall_x0),
        check_attraction(traj1, traj2, t_attr, sigma=attr_sigma, beta=pair_beta),
    ):
        t_auto_total += t_auto
        t_ana_total += t_ana

    print(f"\nTotal autograd time:   {t_auto_total:.3f}s")
    print(f"Total analytical time: {t_ana_total:.3f}s")

    if args.viz_dir:
        out_dir = Path(args.viz_dir)
        n_plot = CONFIG["viz_n_plot"]
        run_spline_viz(
            out_dir,
            traj1,
            duration=duration,
            reparam=traj1.reparam,
            label="agent_0",
            n_t=t.numel(),
            n_s=s.numel(),
            n_plot=n_plot,
            decimals=CONFIG["viz_decimals"],
        )
        viz_single_agent(out_dir / "agent_0", traj1, t, s, p_star1, n_plot=n_plot, label="agent_0")
        viz_collision(out_dir, traj1, traj2, t_coll, n_plot=n_plot, tau=coll_tau, beta=pair_beta)
        viz_attraction(
            out_dir, traj1, traj2, t_attr, duration,
            n_plot=n_plot, sigma=attr_sigma, beta=pair_beta,
        )

if __name__ == "__main__":
    main()
