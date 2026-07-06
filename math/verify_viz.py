"""Grad/Hess verify visualization: energy quadrature + autograd vs analytical checks.

Distinct from:
  - traj_viz.py   — B-spline structure (knots, γ(s), reparam t→s)
  - opt_spline.py — optimized trajectory overlay + loss curves

Run via verify_grad_hess.py --viz, or standalone with the same CLI flags.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import Tensor

from utils import CONFIG

from trajectory import SpatialCurve, TemporalReparam, Trajectory
from traj_viz import run_spline_viz

import grad_hess as gh
import loss_viz as lv
import verify_grad_hess as vgh


def viz_single_agent(
    agent_dir: Path,
    traj: Trajectory,
    t: Tensor,
    s: Tensor,
    p_star: Tensor,
    *,
    n_plot: int,
    label: str,
) -> None:
    agent_dir.mkdir(parents=True, exist_ok=True)
    dec = CONFIG["viz_decimals"]
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=t.dtype)
    spatial = traj.spatial
    lv.print_section(f"VIZ ({label}): single-agent losses → {agent_dir.name}/")

    g_a, g_n, H_a, H_n = vgh.check_velocity(traj, t)
    density, contrib, e_vel = lv.velocity_density_contrib(traj, t)
    lv.print_grad_hess_check(f"E_vel ({label})", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total(f"E_vel ({label})", e_vel, dec)
    s_q = traj.x(t)
    lv.plot_spatial_energy(
        curve_dense=spatial.gamma(s_dense).detach().cpu().numpy(),
        curve_quad=traj.p(t).detach().cpu().numpy(),
        quad_axis=s_q.detach().cpu().numpy(),
        contrib=contrib.detach().cpu().numpy(),
        density=density.detach().cpu().numpy(),
        axis_name="s = x(t_i)",
        density_label=r"\|\dot p\|^2",
        title=f"E_vel ({label}) on γ(s) at s=x(t_i)",
        total_e=e_vel,
        out_dir=agent_dir,
        fname="vel_gamma_s",
    )
    lv.plot_velocity_energy(
        traj,
        t,
        contrib,
        density,
        e_vel,
        title=f"E_vel ({label}): p(t) by quadrature contribution",
        out_dir=agent_dir,
        fname="vel_trajectory",
        n_plot=n_plot,
    )

    g_a, g_n, H_a, H_n = vgh.check_length(traj, s)
    density, contrib, e_len = lv.length_density_contrib(spatial, s)
    lv.print_grad_hess_check(f"E_len ({label})", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total(f"E_len ({label})", e_len, dec)
    lv.plot_spatial_energy(
        curve_dense=spatial.gamma(s_dense).detach().cpu().numpy(),
        curve_quad=spatial.gamma(s).detach().cpu().numpy(),
        quad_axis=s.detach().cpu().numpy(),
        contrib=contrib.detach().cpu().numpy(),
        density=density.detach().cpu().numpy(),
        axis_name="s",
        density_label=r"\|\gamma_s\|^2",
        title=f"E_len ({label}): ∫ ||γ'(s)||² ds",
        total_e=e_len,
        out_dir=agent_dir,
        fname="len_spatial",
    )

    g_a, g_n, H_a, H_n = vgh.check_target(traj, p_star)
    e_tgt = gh.energy_target(spatial, p_star).item()
    lv.print_grad_hess_check(f"E_tgt ({label})", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total(f"E_tgt ({label})", e_tgt, dec)
    lv.plot_target_energy(
        spatial,
        p_star,
        title=f"E_tgt ({label}): ||γ(1)−p*||²",
        total_e=e_tgt,
        out_dir=agent_dir,
        fname="tgt_spatial",
        n_plot=n_plot,
    )

    sdf = gh.HalfPlaneSDF(wall_x=0.15)
    d_wall, x0 = 0.04, 0.06
    g_a, g_n, H_a, H_n = vgh.check_wall(traj, s, sdf, d_wall, x0)
    density, contrib, e_wall = lv.wall_density_contrib(spatial, s, sdf, d_wall, x0)
    lv.print_grad_hess_check(f"E_wall ({label})", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total(f"E_wall ({label})", e_wall, dec)
    lv.plot_spatial_energy(
        curve_dense=spatial.gamma(s_dense).detach().cpu().numpy(),
        curve_quad=spatial.gamma(s).detach().cpu().numpy(),
        quad_axis=s.detach().cpu().numpy(),
        contrib=contrib.detach().cpu().numpy(),
        density=density.detach().cpu().numpy(),
        axis_name="s",
        density_label=r"\mathrm{clog}(\mathrm{SDF}-d_{\mathrm{wall}})",
        title=f"E_wall ({label}): wall penalty along γ(s)",
        total_e=e_wall,
        out_dir=agent_dir,
        wall_fn=sdf,
        s_quad=s,
        spatial=spatial,
        fname="wall_spatial",
    )


def run_viz(
    out_dir: Path,
    traj1: Trajectory,
    traj2: Trajectory,
    *,
    n_t: int,
    n_s: int,
    n_plot: int,
) -> None:
    out_dir = Path(out_dir)
    duration = traj1.duration
    dec = CONFIG["viz_decimals"]
    t = torch.linspace(0.0, duration, n_t)
    s = torch.linspace(0.0, 1.0, n_s)
    print(f"Viz → {out_dir.resolve()}  (n_t={n_t}, n_s={n_s}, n_plot={n_plot})")

    for i, traj in enumerate((traj1, traj2)):
        run_spline_viz(
            out_dir,
            traj,
            duration=duration,
            reparam=traj.reparam,
            label=f"agent_{i}",
            n_t=n_t,
            n_s=n_s,
            n_plot=n_plot,
            decimals=dec,
        )

    one = torch.tensor(1.0, dtype=traj1.cg.dtype)
    p_star1 = traj1.spatial.gamma(one) + torch.tensor([0.40, 0.35], dtype=traj1.cg.dtype)
    p_star2 = traj2.spatial.gamma(one) + torch.tensor([0.35, -0.45], dtype=traj2.cg.dtype)
    viz_single_agent(out_dir / "agent_0", traj1, t, s, p_star1, n_plot=n_plot, label="agent_0")
    viz_single_agent(out_dir / "agent_1", traj2, t, s, p_star2, n_plot=n_plot, label="agent_1")

    t_coll = torch.linspace(0.0, duration, n_t)
    g_a, g_n, H_a, H_n = vgh.check_collision(traj1, traj2, t_coll, tau=0.4, beta=25.0)
    density, contrib, e_coll = lv.collision_density_contrib(traj1, traj2, t_coll, 0.4, 25.0)
    lv.print_section("VIZ: E_coll (2 agents)")
    lv.print_grad_hess_check("E_coll", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total("E_coll", e_coll, dec)
    lv.plot_pair_energy(
        [traj1, traj2],
        t_coll,
        contrib,
        density,
        density_label=r"h_{\mathrm{coll}}(\|p_A-p_B\|^2)",
        title="E_coll: pairwise soft collision",
        total_e=e_coll,
        out_dir=out_dir,
        n_plot=n_plot,
        fname="coll_two_agent",
    )

    t0, t1 = 0.4, duration * 0.76
    t_attr = torch.linspace(t0, t1, n_t)
    g_a, g_n, H_a, H_n = vgh.check_attraction(traj1, traj2, t_attr, sigma=0.55, beta=25.0)
    density, contrib, e_attr = lv.attraction_density_contrib(traj1, traj2, t_attr, 0.55, 25.0)
    lv.print_section("VIZ: E_attr (2 agents)")
    lv.print_grad_hess_check("E_attr", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total("E_attr", e_attr, dec)
    lv.plot_pair_energy(
        [traj1, traj2],
        t_attr,
        contrib,
        density,
        density_label=r"h_{\mathrm{attr}}(\|p_A-p_B\|^2)",
        title=f"E_attr on [{t0:.2f},{t1:.2f}]",
        total_e=e_attr,
        out_dir=out_dir,
        n_plot=n_plot,
        t_plot_full=(0.0, duration),
        fname="attr_two_agent",
    )
    print("\nViz done.")


def _demo_trajectories() -> tuple[Trajectory, Trajectory]:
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
    traj1 = Trajectory(SpatialCurve(cg1, k=k, n=cg1.shape[0]), TemporalReparam(cd1, duration, k=k, n=cd1.shape[0]))
    traj2 = Trajectory(SpatialCurve(cg2, k=k, n=cg2.shape[0]), TemporalReparam(cd2, duration, k=k, n=cd2.shape[0]))
    return traj1, traj2


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad/Hess verify visualization")
    parser.add_argument("--viz-dir", required=True, help="PNG output directory")
    parser.add_argument("--viz-n", type=int, default=CONFIG["viz_n_t"], help="Temporal quadrature nodes")
    parser.add_argument("--viz-ns", type=int, default=CONFIG["viz_n_s"], help="Spatial quadrature nodes")
    parser.add_argument("--viz-plot", type=int, default=CONFIG["viz_n_plot"], help="Dense curve samples")
    args = parser.parse_args()
    traj1, traj2 = _demo_trajectories()
    run_viz(Path(args.viz_dir), traj1, traj2, n_t=args.viz_n, n_s=args.viz_ns, n_plot=args.viz_plot)


if __name__ == "__main__":
    main()
