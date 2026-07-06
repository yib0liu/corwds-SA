"""Grad/Hess verify plotting helpers (used by verify_grad_hess.py --viz-dir).

Distinct from traj_viz.py (spline structure) and opt_spline.py (optimization curves).
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from utils import CONFIG

from trajectory import Trajectory
from traj_viz import run_spline_viz

import grad_hess as gh
import loss_viz as lv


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

    density, contrib, e_vel = lv.velocity_density_contrib(traj, t)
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

    density, contrib, e_len = lv.length_density_contrib(spatial, s)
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

    e_tgt = gh.energy_target(spatial, p_star).item()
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

    sdf = gh.HalfPlaneSDF(wall_x=CONFIG["wall_x"])
    d_wall = CONFIG["d_wall"]
    wall_x0 = CONFIG["wall_x0"]
    density, contrib, e_wall = lv.wall_density_contrib(spatial, s, sdf, d_wall, wall_x0)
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


def viz_collision(
    out_dir: Path,
    traj1: Trajectory,
    traj2: Trajectory,
    t: Tensor,
    *,
    n_plot: int,
    tau: float = 0.4,
    beta: float = 25.0,
) -> None:
    dec = CONFIG["viz_decimals"]
    density, contrib, e_coll = lv.collision_density_contrib(traj1, traj2, t, tau, beta)
    lv.print_section("VIZ: E_coll (2 agents)")
    lv.print_energy_total("E_coll", e_coll, dec)
    lv.plot_pair_energy(
        [traj1, traj2],
        t,
        contrib,
        density,
        density_label=r"h_{\mathrm{coll}}(\|p_A-p_B\|^2)",
        title="E_coll: pairwise soft collision",
        total_e=e_coll,
        out_dir=out_dir,
        n_plot=n_plot,
        fname="coll_two_agent",
    )


def viz_attraction(
    out_dir: Path,
    traj1: Trajectory,
    traj2: Trajectory,
    t: Tensor,
    duration: float,
    *,
    n_plot: int,
    sigma: float = 0.55,
    beta: float = 25.0,
) -> None:
    dec = CONFIG["viz_decimals"]
    density, contrib, e_attr = lv.attraction_density_contrib(traj1, traj2, t, sigma, beta)
    t0, t1 = t[0].item(), t[-1].item()
    lv.print_section("VIZ: E_attr (2 agents)")
    lv.print_energy_total("E_attr", e_attr, dec)
    lv.plot_pair_energy(
        [traj1, traj2],
        t,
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
