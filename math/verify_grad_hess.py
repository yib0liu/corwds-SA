"""Verify analytical grad/Hessian vs PyTorch autograd.

Run:
  python3 math/verify_grad_hess.py
  python3 math/verify_grad_hess.py --viz --viz-dir math/viz_verify --viz-n 40 --viz-ns 30 --viz-plot 120 --reparam spline
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import Tensor

from utils import CONFIG

from trajectory import SpatialCurve, TemporalReparam, Trajectory
from traj_viz import run_spline_viz

import grad_hess as gh
import loss_viz as lv


def max_abs_err(a: Tensor, b: Tensor) -> float:
    return (a - b).abs().max().item()


def rel_err(a: Tensor, b: Tensor, eps: float = 1e-12) -> float:
    return (a - b).norm().item() / (a.norm().item() + b.norm().item() + eps)

def _print_test(title: str, g_auto: Tensor, g_ana: Tensor, H_auto: Tensor, H_ana: Tensor) -> None:
    print("=" * 60)
    print(title)
    print("=" * 60)
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")


def _print_pair_hess_blocks(na: int, H_auto: Tensor, H_ana: Tensor) -> None:
    print(f"  hess full max|Δ|: {max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")
    print(f"  hess 0-0 block max|Δ|: {max_abs_err(H_auto[:na, :na], H_ana[:na, :na]):.3e}")
    print(f"  hess 0-1 cross  max|Δ|: {max_abs_err(H_auto[:na, na:], H_ana[:na, na:]):.3e}")
    print(f"  hess 1-0 cross  max|Δ|: {max_abs_err(H_auto[na:, :na], H_ana[na:, :na]):.3e}")


def check_velocity(traj: Trajectory, t: Tensor, *, v_target: float = 0.0):
    g_auto, H_auto = gh.autograd_grad_hess_velocity(traj, t, v_target=v_target)
    g_ana, H_ana = gh.grad_hess_velocity(traj, t, v_target=v_target)
    return g_auto, g_ana, H_auto, H_ana


def check_length(traj: Trajectory, s: Tensor):
    g_auto, H_auto = gh.autograd_grad_hess_length(traj, s)
    n_cg, n_cd = traj.cg.numel(), traj.cd.numel()
    g_cg = gh.grad_length(traj.spatial, s)
    g_ana = torch.cat([g_cg.reshape(-1), g_cg.new_zeros(n_cd)])
    H_ana = gh.assemble_single_agent_hess(gh.hess_length(traj.spatial, s), n_cg=n_cg, n_cd=n_cd)
    return g_auto, g_ana, H_auto, H_ana


def check_target(traj: Trajectory, p_star: Tensor):
    g_auto, H_auto = gh.autograd_grad_hess_target(traj, p_star)
    n_cg, n_cd = traj.cg.numel(), traj.cd.numel()
    g_cg = gh.grad_target(traj.spatial, p_star)
    g_ana = torch.cat([g_cg.reshape(-1), g_cg.new_zeros(n_cd)])
    H_ana = gh.assemble_single_agent_hess(gh.hess_target(traj.spatial, p_star), n_cg=n_cg, n_cd=n_cd)
    return g_auto, g_ana, H_auto, H_ana


def check_wall(spatial: SpatialCurve, s: Tensor, sdf, d_wall: float, x0: float):
    g_auto, H_auto = gh.autograd_grad_hess_wall(spatial, s, sdf, d_wall, x0)
    g_ana = gh.grad_wall(spatial, s, sdf, d_wall, x0)
    H_ana = gh.hess_wall(spatial, s, sdf, d_wall, x0)
    return g_auto, g_ana, H_auto, H_ana


def check_collision(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, tau: float, beta: float):
    g_auto, H_auto = gh.autograd_grad_hess_collision(traj_a, traj_b, t, tau, beta)
    args = (tau, beta)
    g_ana = gh.assemble_two_agent_grad(traj_a, traj_b, t, grad_pair_fn=gh.grad_collision_pair, pair_args=args)
    H_ana = gh.assemble_two_agent_hess(
        traj_a, traj_b, t,
        hess_pair_fn=gh.hess_collision_pair,
        hess_cross_pair_fn=gh.hess_collision_cross_pair,
        pair_args=args,
    )
    return g_auto, g_ana, H_auto, H_ana


def check_attraction(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, sigma: float, beta: float):
    g_auto, H_auto = gh.autograd_grad_hess_attraction(traj_a, traj_b, t, sigma, beta)
    args = (sigma, beta)
    g_ana = gh.assemble_two_agent_grad(traj_a, traj_b, t, grad_pair_fn=gh.grad_attraction_pair, pair_args=args)
    H_ana = gh.assemble_two_agent_hess(
        traj_a, traj_b, t,
        hess_pair_fn=gh.hess_attraction_pair,
        hess_cross_pair_fn=gh.hess_attraction_cross_pair,
        pair_args=args,
    )
    return g_auto, g_ana, H_auto, H_ana


def run_profile(reps: int, traj: Trajectory, t: Tensor) -> None:
    for _ in range(2):
        gh.autograd_grad_hess_velocity(traj, t)
        gh.grad_velocity(traj, t)
        gh.hess_velocity(traj, t)

    t0 = time.perf_counter()
    for _ in range(reps):
        gh.autograd_grad_hess_velocity(traj, t)
    t_auto = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(reps):
        gh.grad_velocity(traj, t)
        gh.hess_velocity(traj, t)
    t_ana = time.perf_counter() - t0

    print("=" * 60)
    print(f"E_vel grad+Hess  x{reps} reps")
    print(f"  autograd:   {t_auto:.3f} s total  ({t_auto / reps * 1e3:.1f} ms/call)")
    print(f"  analytical: {t_ana:.3f} s total  ({t_ana / reps * 1e3:.1f} ms/call)")
    print(f"  analytical {t_auto / t_ana:.1f}x faster")


def _viz_single_agent(agent_dir: Path, traj: Trajectory, t: Tensor, s: Tensor, p_star: Tensor, *, n_plot: int, label: str) -> None:
    agent_dir.mkdir(parents=True, exist_ok=True)
    dec = CONFIG["viz_decimals"]
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=t.dtype)
    spatial = traj.spatial
    lv.print_section(f"VIZ ({label}): single-agent losses → {agent_dir.name}/")

    g_a, g_n, H_a, H_n = check_velocity(traj, t)
    density, contrib, e_vel = lv.velocity_density_contrib(traj, t)
    lv.print_grad_hess_check(f"E_vel ({label})", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total(f"E_vel ({label})", e_vel, dec)
    s_q = traj.x(t)
    lv.plot_spatial_energy(
        curve_dense=spatial.gamma(s_dense).detach().cpu().numpy(),
        curve_quad=traj.p(t).detach().cpu().numpy(),
        quad_axis=s_q.detach().cpu().numpy(),
        contrib=contrib.detach().cpu().numpy(), density=density.detach().cpu().numpy(),
        axis_name="s = x(t_i)", density_label=r"\|\dot p\|^2",
        title=f"E_vel ({label}) on γ(s) at s=x(t_i)", total_e=e_vel,
        out_dir=agent_dir, fname="vel_gamma_s",
    )
    lv.plot_velocity_energy(
        traj, t, contrib, density, e_vel,
        title=f"E_vel ({label}): p(t) by quadrature contribution",
        out_dir=agent_dir, fname="vel_trajectory", n_plot=n_plot,
    )

    g_a, g_n, H_a, H_n = check_length(traj, s)
    density, contrib, e_len = lv.length_density_contrib(spatial, s)
    lv.print_grad_hess_check(f"E_len ({label})", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total(f"E_len ({label})", e_len, dec)
    lv.plot_spatial_energy(
        curve_dense=spatial.gamma(s_dense).detach().cpu().numpy(),
        curve_quad=spatial.gamma(s).detach().cpu().numpy(),
        quad_axis=s.detach().cpu().numpy(),
        contrib=contrib.detach().cpu().numpy(), density=density.detach().cpu().numpy(),
        axis_name="s", density_label=r"\|\gamma_s\|^2",
        title=f"E_len ({label}): ∫ ||γ'(s)||² ds", total_e=e_len,
        out_dir=agent_dir, fname="len_spatial",
    )

    g_a, g_n, H_a, H_n = check_target(traj, p_star)
    e_tgt = gh.energy_target(spatial, p_star).item()
    lv.print_grad_hess_check(f"E_tgt ({label})", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total(f"E_tgt ({label})", e_tgt, dec)
    lv.plot_target_energy(
        spatial, p_star, title=f"E_tgt ({label}): ||γ(1)−p*||²",
        total_e=e_tgt, out_dir=agent_dir, fname="tgt_spatial", n_plot=n_plot,
    )

    sdf = gh.HalfPlaneSDF(wall_x=0.15)
    d_wall, x0 = 0.04, 0.06
    g_a, g_n, H_a, H_n = check_wall(spatial, s, sdf, d_wall, x0)
    density, contrib, e_wall = lv.wall_density_contrib(spatial, s, sdf, d_wall, x0)
    lv.print_grad_hess_check(f"E_wall ({label})", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total(f"E_wall ({label})", e_wall, dec)
    lv.plot_spatial_energy(
        curve_dense=spatial.gamma(s_dense).detach().cpu().numpy(),
        curve_quad=spatial.gamma(s).detach().cpu().numpy(),
        quad_axis=s.detach().cpu().numpy(),
        contrib=contrib.detach().cpu().numpy(), density=density.detach().cpu().numpy(),
        axis_name="s", density_label=r"\mathrm{clog}(\mathrm{SDF}-d_{\mathrm{wall}})",
        title=f"E_wall ({label}): wall penalty along γ(s)", total_e=e_wall,
        out_dir=agent_dir, wall_fn=sdf, s_quad=s, spatial=spatial, fname="wall_spatial",
    )


def run_viz(out_dir: Path, traj1: Trajectory, traj2: Trajectory, *, n_t: int, n_s: int, n_plot: int) -> None:
    out_dir = Path(out_dir)
    duration = traj1.duration
    dec = CONFIG["viz_decimals"]
    t = torch.linspace(0.0, duration, n_t)
    s = torch.linspace(0.0, 1.0, n_s)
    print(f"Viz → {out_dir.resolve()}  (n_t={n_t}, n_s={n_s}, n_plot={n_plot})")

    for i, traj in enumerate((traj1, traj2)):
        run_spline_viz(
            out_dir, traj, duration=duration, reparam=traj.reparam,
            label=f"agent_{i}", n_t=n_t, n_s=n_s, n_plot=n_plot, decimals=dec,
        )

    one = torch.tensor(1.0, dtype=traj1.cg.dtype)
    p_star1 = traj1.spatial.gamma(one) + torch.tensor([0.40, 0.35], dtype=traj1.cg.dtype)
    p_star2 = traj2.spatial.gamma(one) + torch.tensor([0.35, -0.45], dtype=traj2.cg.dtype)
    _viz_single_agent(out_dir / "agent_0", traj1, t, s, p_star1, n_plot=n_plot, label="agent_0")
    _viz_single_agent(out_dir / "agent_1", traj2, t, s, p_star2, n_plot=n_plot, label="agent_1")

    t_coll = torch.linspace(0.0, duration, n_t)
    g_a, g_n, H_a, H_n = check_collision(traj1, traj2, t_coll, tau=0.4, beta=25.0)
    density, contrib, e_coll = lv.collision_density_contrib(traj1, traj2, t_coll, 0.4, 25.0)
    lv.print_section("VIZ: E_coll (2 agents)")
    lv.print_grad_hess_check("E_coll", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total("E_coll", e_coll, dec)
    lv.plot_pair_energy(
        [traj1, traj2], t_coll, contrib, density,
        density_label=r"h_{\mathrm{coll}}(\|p_A-p_B\|^2)",
        title="E_coll: pairwise soft collision", total_e=e_coll,
        out_dir=out_dir, n_plot=n_plot, fname="coll_two_agent",
    )

    t0, t1 = 0.4, duration * 0.76
    t_attr = torch.linspace(t0, t1, n_t)
    g_a, g_n, H_a, H_n = check_attraction(traj1, traj2, t_attr, sigma=0.55, beta=25.0)
    density, contrib, e_attr = lv.attraction_density_contrib(traj1, traj2, t_attr, 0.55, 25.0)
    lv.print_section("VIZ: E_attr (2 agents)")
    lv.print_grad_hess_check("E_attr", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total("E_attr", e_attr, dec)
    lv.plot_pair_energy(
        [traj1, traj2], t_attr, contrib, density,
        density_label=r"h_{\mathrm{attr}}(\|p_A-p_B\|^2)",
        title=f"E_attr on [{t0:.2f},{t1:.2f}]", total_e=e_attr,
        out_dir=out_dir, n_plot=n_plot, t_plot_full=(0.0, duration), fname="attr_two_agent",
    )
    print("\nViz done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify grad/Hessian vs autograd")
    parser.add_argument("--viz", action="store_true", help="Plot curves/samples; print w, grad, Hessian")
    parser.add_argument("--viz-dir", help="PNG output directory for --viz")
    parser.add_argument("--viz-n", type=int, help="Quadrature nodes for --viz")
    parser.add_argument("--viz-ns", type=int, help="Spatial quadrature nodes for E_len/E_wall")
    parser.add_argument("--viz-plot", type=int, help="Dense points for smooth curves in PNGs")
    parser.add_argument("--profile", action="store_true", help="Time autograd vs analytical (E_vel)")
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

    if args.profile:
        run_profile(30, traj1, t)
        return
    if args.viz:
        missing = [n for n, v in (
            ("viz-dir", args.viz_dir), ("viz-n", args.viz_n),
            ("viz-ns", args.viz_ns), ("viz-plot", args.viz_plot),
        ) if v is None]
        if missing:
            parser.error(f"--viz requires: {', '.join('--' + m for m in missing)}")
        run_viz(Path(args.viz_dir), traj1, traj2, n_t=args.viz_n, n_s=args.viz_ns, n_plot=args.viz_plot)
        return

    _print_test("traj1: E_vel (v_target=0)", *check_velocity(traj1, t, v_target=0.0))
    _print_test("traj1: E_vel (v_target=1)", *check_velocity(traj1, t, v_target=1.0))
    _print_test("traj1: E_len", *check_length(traj1, s))
    _print_test("traj1: E_tgt", *check_target(traj1, p_star))

    print("=" * 60)
    print("traj1: E_wall (half-plane SDF)")
    print("=" * 60)
    sdf = gh.HalfPlaneSDF(wall_x=0.15)
    d_wall, x0 = 0.04, 0.06
    g_a, g_n, H_a, H_n = check_wall(traj1.spatial, s, sdf, d_wall, x0)
    print(f"  grad max|Δ|: {max_abs_err(g_a, g_n):.3e}   rel: {rel_err(g_a, g_n):.3e}")
    print(f"  hess max|Δ|: {max_abs_err(H_a, H_n):.3e}   rel: {rel_err(H_a, H_n):.3e}")

    na = traj1.cg.numel() + traj1.cd.numel()
    t_coll = torch.linspace(0.0, duration, 32)
    g_a, g_n, H_a, H_n = check_collision(traj1, traj2, t_coll, tau=0.4, beta=25.0)
    print("=" * 60)
    print("traj1+traj2: E_coll")
    print("=" * 60)
    print(f"  grad max|Δ|: {max_abs_err(g_a, g_n):.3e}")
    _print_pair_hess_blocks(na, H_a, H_n)

    t0, t1 = 0.4, duration * 0.76
    t_attr = torch.linspace(t0, t1, 28)
    sigma, beta = 0.55, 25.0
    g_a, g_n, H_a, H_n = check_attraction(traj1, traj2, t_attr, sigma, beta)
    e_attr = gh.energy_attraction([traj1, traj2], t_attr, sigma, beta, agent_indices=[0, 1]).item()
    print("=" * 60)
    print("traj1+traj2: E_attr")
    print("=" * 60)
    print(f"  E_attr = {e_attr:.6e}   window [{t0}, {t1}], σ = {sigma}")
    print(f"  grad max|Δ|: {max_abs_err(g_a, g_n):.3e}   rel: {rel_err(g_a, g_n):.3e}")
    _print_pair_hess_blocks(na, H_a, H_n)

    print("\nDone.")


if __name__ == "__main__":
    main()
