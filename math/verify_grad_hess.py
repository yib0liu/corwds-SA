"""Verify analytical grad/Hessian vs PyTorch autograd.

Run:
  python3 math/verify_grad_hess.py
  python3 math/verify_grad_hess.py --viz --viz-dir math/viz_verify --viz-n 40 --viz-ns 30 --viz-plot 120
  python3 math/verify_viz.py --viz-dir math/viz_verify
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


def _print_test(
    title: str,
    g_auto: Tensor,
    g_ana: Tensor,
    H_auto: Tensor,
    H_ana: Tensor,
    *,
    extra: str | None = None,
) -> None:
    print("=" * 60)
    print(title)
    print("=" * 60)
    if extra is not None:
        print(f"  {extra}")
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")


def check_velocity(traj: Trajectory, t: Tensor, *, v_target: float = 0.0):
    print("  checking velocity...")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_velocity(traj, t, v_target=v_target)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_velocity(traj, t, v_target=v_target)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    return g_auto, g_ana, H_auto, H_ana


def check_length(traj: Trajectory, s: Tensor):
    print("  checking length...")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_length(traj, s)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_length(traj, s)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    return g_auto, g_ana, H_auto, H_ana


def check_target(traj: Trajectory, p_star: Tensor):
    print("  checking target...")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_target(traj, p_star)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_target(traj, p_star)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    return g_auto, g_ana, H_auto, H_ana


def check_wall(traj: Trajectory, s: Tensor, sdf, d_wall: float, x0: float):
    print("  checking wall...")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_wall(traj, s, sdf, d_wall, x0)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_wall(traj, s, sdf, d_wall, x0)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    return g_auto, g_ana, H_auto, H_ana


def check_collision(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, tau: float, beta: float):
    print("  checking collision...")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_collision(traj_a, traj_b, t, tau, beta)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_collision(traj_a, traj_b, t, tau, beta)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    return g_auto, g_ana, H_auto, H_ana


def check_attraction(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, sigma: float, beta: float):
    print("  checking attraction...")
    t0 = time.perf_counter()
    g_auto, H_auto = gh.autograd_grad_hess_attraction(traj_a, traj_b, t, sigma, beta)
    t1 = time.perf_counter()
    print(f"  autograd time: {t1 - t0:.3f}s")
    g_ana, H_ana = gh.grad_hess_attraction(traj_a, traj_b, t, sigma, beta)
    t2 = time.perf_counter()
    print(f"  analytical time: {t2 - t1:.3f}s")
    return g_auto, g_ana, H_auto, H_ana


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify grad/Hessian vs autograd")
    parser.add_argument("--viz", action="store_true", help="Plot curves/samples; print w, grad, Hessian")
    parser.add_argument("--viz-dir", help="PNG output directory for --viz")
    parser.add_argument("--viz-n", type=int, help="Quadrature nodes for --viz")
    parser.add_argument("--viz-ns", type=int, help="Spatial quadrature nodes for E_len/E_wall")
    parser.add_argument("--viz-plot", type=int, help="Dense points for smooth curves in PNGs")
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

    t = torch.linspace(0.0, duration, 40)
    s = torch.linspace(0.0, 1.0, 30)
    one = torch.tensor(1.0, dtype=cg1.dtype)
    p_star = traj1.spatial.gamma(one) + torch.tensor([0.10, -0.10], dtype=cg1.dtype)

    if args.viz:
        missing = [n for n, v in (
            ("viz-dir", args.viz_dir), ("viz-n", args.viz_n),
            ("viz-ns", args.viz_ns), ("viz-plot", args.viz_plot),
        ) if v is None]
        if missing:
            parser.error(f"--viz requires: {', '.join('--' + m for m in missing)}")
        from verify_viz import run_viz

        run_viz(Path(args.viz_dir), traj1, traj2, n_t=args.viz_n, n_s=args.viz_ns, n_plot=args.viz_plot)
        return

    _print_test("traj1: E_vel (v_target=0)", *check_velocity(traj1, t, v_target=0.0))
    _print_test("traj1: E_vel (v_target=1)", *check_velocity(traj1, t, v_target=1.0))
    _print_test("traj1: E_len", *check_length(traj1, s))
    _print_test("traj1: E_tgt", *check_target(traj1, p_star))

    sdf = gh.HalfPlaneSDF(wall_x=0.15)
    d_wall, x0 = 0.04, 0.06
    _print_test("traj1: E_wall (half-plane SDF)", *check_wall(traj1, s, sdf, d_wall, x0))

    t_coll = torch.linspace(0.0, duration, 32)
    _print_test("traj1+traj2: E_coll", *check_collision(traj1, traj2, t_coll, tau=0.4, beta=25.0))

    t0, t1 = 0.4, duration * 0.76
    t_attr = torch.linspace(t0, t1, 28)
    sigma, beta = 0.55, 25.0
    e_attr = gh.energy_attraction([traj1, traj2], t_attr, sigma, beta, agent_indices=[0, 1]).item()
    _print_test(
        "traj1+traj2: E_attr",
        *check_attraction(traj1, traj2, t_attr, sigma, beta),
        extra=f"E_attr = {e_attr:.6e}   window [{t0}, {t1}], σ = {sigma}",
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
