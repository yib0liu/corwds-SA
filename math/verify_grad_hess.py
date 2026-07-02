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

from bspline import n_spans2n_cp
from trajectory import SpatialCurve, Trajectory, make_trajectory, assert_init_traj_start_x, resample_polyline_cp
from traj_viz import run_spline_viz
import waypoint_spline_init as wsi

import grad_hess as gh
import loss_viz as lv


def max_abs_err(a: Tensor, b: Tensor) -> float:
    return (a - b).abs().max().item()


def rel_err(a: Tensor, b: Tensor, eps: float = 1e-12) -> float:
    return (a - b).norm().item() / (a.norm().item() + b.norm().item() + eps)


def print_grad_hess_err(g_auto: Tensor, g_ana: Tensor, H_auto: Tensor, H_ana: Tensor) -> None:
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")


def _print_test(title: str, g_auto: Tensor, g_ana: Tensor, H_auto: Tensor, H_ana: Tensor) -> None:
    print("=" * 60)
    print(title)
    print("=" * 60)
    print_grad_hess_err(g_auto, g_ana, H_auto, H_ana)


def _print_pair_hess_blocks(c: dict, H_auto: Tensor, H_ana: Tensor) -> None:
    na = c["na"]
    print(f"  hess full max|Δ|: {max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")
    print(f"  hess 0-0 block max|Δ|: {max_abs_err(H_auto[:na, :na], H_ana[:na, :na]):.3e}")
    print(f"  hess 0-1 cross  max|Δ|: {max_abs_err(H_auto[:na, na:], H_ana[:na, na:]):.3e}")
    print(f"  hess 1-0 cross  max|Δ|: {max_abs_err(H_auto[na:, :na], H_ana[na:, :na]):.3e}")


def _traj_from_flat(c: dict, flat: Tensor) -> Trajectory:
    cg, cd = gh.agent_from_flat(flat, c["n_temporal"])
    return make_trajectory(cg, cd, c["duration"], k=c["k"], reparam=c["reparam"])


def _trajs_from_flat(c: dict, flat: Tensor) -> list[Trajectory]:
    cgs, cds = gh.split_flat(flat, c["cgs"], c["cds"], c["reparam"])
    return trajs_from_cgs_cds(cgs, cds, c["duration"], k=c["k"], reparam=c["reparam"])


def check_velocity(c: dict, t: Tensor, *, v_target: float = 0.0):
    def energy_flat(z: Tensor) -> Tensor:
        return gh.energy_velocity(_traj_from_flat(c, z), t, v_target=v_target)

    g_auto, H_auto = gh.autograd_grad_hess(c["flat"], energy_flat)
    g_cg, g_cd = gh.grad_velocity(c["traj"], t, v_target=v_target)
    H_cg_cg, H_cd_cd, H_cg_cd, _ = gh.hess_velocity(c["traj"], t, v_target=v_target)
    g_ana = torch.cat([g_cg, g_cd])
    H_ana = gh.assemble_single_agent_hess(H_cg_cg, H_cd_cd, H_cg_cd, c["n_cg"], c["n_cd"])
    return g_auto, g_ana, H_auto, H_ana


def check_length(c: dict, s: Tensor):
    def energy_flat(z: Tensor) -> Tensor:
        cg, _ = gh.agent_from_flat(z, c["n_temporal"])
        return gh.energy_length(SpatialCurve(cg, k=c["k"], n=c["n_spatial"]), s)

    g_auto, H_auto = gh.autograd_grad_hess(c["flat"], energy_flat)
    g_cg = gh.grad_length(c["spatial"], s)
    H_cg_cg = gh.hess_length(c["spatial"], s)
    g_ana = torch.cat([g_cg, torch.zeros(c["n_cd"])])
    H_ana = gh.assemble_single_agent_hess(H_cg_cg, n_cg=c["n_cg"], n_cd=c["n_cd"])
    return g_auto, g_ana, H_auto, H_ana


def check_target(c: dict):
    def energy_flat(z: Tensor) -> Tensor:
        cg, _ = gh.agent_from_flat(z, c["n_temporal"])
        return gh.energy_target(SpatialCurve(cg, k=c["k"], n=c["n_spatial"]), c["p_star"])

    g_auto, H_auto = gh.autograd_grad_hess(c["flat"], energy_flat)
    g_cg = gh.grad_target(c["spatial"], c["p_star"])
    H_cg_cg = gh.hess_target(c["spatial"], c["p_star"])
    g_ana = torch.cat([g_cg, torch.zeros(c["n_cd"])])
    H_ana = gh.assemble_single_agent_hess(H_cg_cg, n_cg=c["n_cg"], n_cd=c["n_cd"])
    return g_auto, g_ana, H_auto, H_ana


def check_wall(spatial: SpatialCurve, s: Tensor, sdf, d_wall: float, x0: float):
    x_flat = spatial.cg.reshape(-1).detach()

    def energy_flat(z: Tensor) -> Tensor:
        cg = z.reshape(spatial.cg.shape[0], 2)
        return gh.energy_wall(SpatialCurve(cg, k=spatial.k, n=spatial.n), s, sdf, d_wall, x0)

    g_auto, H_auto = gh.autograd_grad_hess(x_flat, energy_flat)
    g_ana = gh.grad_wall(spatial, s, sdf, d_wall, x0)
    H_ana = gh.hess_wall(spatial, s, sdf, d_wall, x0)
    n_cg = spatial.cg.numel()
    return g_auto, g_ana, H_auto[:n_cg, :n_cg], H_ana


def check_collision(c: dict, t: Tensor, tau: float, beta: float):
    def energy_flat(z: Tensor) -> Tensor:
        return gh.energy_collision(_trajs_from_flat(c, z), t, tau, beta)

    g_auto, H_auto = gh.autograd_grad_hess(c["flat"], energy_flat)
    g_cg_a, g_cd_a = gh.grad_collision_pair(c["ta"], c["tb"], t, tau, beta)
    g_cg_b, g_cd_b = gh.grad_collision_pair(c["tb"], c["ta"], t, tau, beta)
    g_ana = torch.cat([g_cg_a, g_cd_a, g_cg_b, g_cd_b])
    H_ana = gh.assemble_two_agent_hess(
        c["ta"], c["tb"], t,
        hess_pair_fn=gh.hess_collision_pair,
        hess_cross_pair_fn=gh.hess_collision_cross_pair,
        pair_args=(tau, beta),
    )
    return g_auto, g_ana, H_auto, H_ana


def check_attraction(c: dict, t: Tensor, sigma: float, beta: float):
    def energy_flat(z: Tensor) -> Tensor:
        return gh.energy_attraction(_trajs_from_flat(c, z), t, sigma, beta, agent_indices=[0, 1])

    g_auto, H_auto = gh.autograd_grad_hess(c["flat"], energy_flat)
    g_cg_a, g_cd_a = gh.grad_attraction_pair(c["ta"], c["tb"], t, sigma, beta)
    g_cg_b, g_cd_b = gh.grad_attraction_pair(c["tb"], c["ta"], t, sigma, beta)
    g_ana = torch.cat([g_cg_a, g_cd_a, g_cg_b, g_cd_b])
    H_ana = gh.assemble_two_agent_hess(
        c["ta"], c["tb"], t,
        hess_pair_fn=gh.hess_attraction_pair,
        hess_cross_pair_fn=gh.hess_attraction_cross_pair,
        pair_args=(sigma, beta),
    )
    return g_auto, g_ana, H_auto, H_ana


# ---------------------------------------------------------------------------
# Numeric tests (one setup per scenario)
# ---------------------------------------------------------------------------


def run_single_agent_tests(c: dict) -> None:
    t, s = c["t"], c["s"]
    _print_test("Single agent: E_vel", *check_velocity(c, t, v_target=0.0))
    _print_test("Single agent: E_len  (c_g only)", *check_length(c, s))
    _print_test("Single agent: E_tgt  (c_g only, endpoint s=1)", *check_target(c))


def run_wall_test() -> None:
    print("=" * 60)
    print("Single agent: E_wall  (analytic SDF + clog, c_g only)")
    print("=" * 60)
    k, n_spatial = CONFIG["k"], _n_spatial_cp()
    s = torch.linspace(0.0, 1.0, 36)
    d_wall, x0 = 0.04, 0.06

    spatial_half = SpatialCurve(
        resample_polyline_cp(
            torch.tensor([[0.22, 0.35], [0.40, 0.50], [0.72, 0.58], [0.90, 0.62]]), n_spatial,
        ), k=k, n=n_spatial,
    )
    sdf_half = gh.HalfPlaneSDF(wall_x=0.15)
    g_a, g_n, H_a, H_n = check_wall(spatial_half, s, sdf_half, d_wall, x0)
    print("  [half-plane SDF (∂²d/∂γ² = 0)]")
    print(f"    grad (c_g only)  max|Δ|: {max_abs_err(g_a, g_n):.3e}   rel: {rel_err(g_a, g_n):.3e}")
    print(f"    hess (c_g block) max|Δ|: {max_abs_err(H_a, H_n):.3e}   rel: {rel_err(H_a, H_n):.3e}")
    print(f"    E_wall = {gh.energy_wall(spatial_half, s, sdf_half, d_wall, x0).item():.6e}")

    spatial_quad = SpatialCurve(
        resample_polyline_cp(
            torch.tensor([[0.58, 0.48], [0.62, 0.50], [0.66, 0.52], [0.70, 0.54]]), n_spatial,
        ), k=k, n=n_spatial,
    )
    sdf_quad = gh.QuadraticSDF(cx=0.6, cy=0.5, ax=0.5, by=0.4, c=0.08)
    d_wall_q, x0_q = 0.05, 0.08
    g_a, g_n, H_a, H_n = check_wall(spatial_quad, s, sdf_quad, d_wall_q, x0_q)
    print("  [quadratic SDF (nonzero ∂²d/∂γ²)]")
    print(f"    grad (c_g only)  max|Δ|: {max_abs_err(g_a, g_n):.3e}   rel: {rel_err(g_a, g_n):.3e}")
    print(f"    hess (c_g block) max|Δ|: {max_abs_err(H_a, H_n):.3e}   rel: {rel_err(H_a, H_n):.3e}")
    print(f"    E_wall = {gh.energy_wall(spatial_quad, s, sdf_quad, d_wall_q, x0_q).item():.6e}")


def run_two_agent_tests(c: dict) -> None:
    t_coll = torch.linspace(0.0, c["duration"], 32)
    g_a, g_n, H_a, H_n = check_collision(c, t_coll, tau=0.4, beta=25.0)
    print("=" * 60)
    print("Two agents: E_coll  (diag + cross-agent Hessian vs autograd)")
    print("=" * 60)
    print(f"  grad  max|Δ|: {max_abs_err(g_a, g_n):.3e}")
    _print_pair_hess_blocks(c, H_a, H_n)

    t0, t1 = 0.4, c["duration"] * 0.76
    t_attr = torch.linspace(t0, t1, 28)
    sigma, beta = 0.55, 25.0
    g_a, g_n, H_a, H_n = check_attraction(c, t_attr, sigma, beta)
    e_attr = gh.energy_attraction([c["ta"], c["tb"]], t_attr, sigma, beta, agent_indices=[0, 1]).item()
    print("=" * 60)
    print("Two agents: E_attr on [t0,t1]  (diag + cross-agent Hessian vs autograd)")
    print("=" * 60)
    print(f"  E_attr = {e_attr:.6e}   window [{t0}, {t1}], σ = {sigma}")
    print(f"  grad  max|Δ|: {max_abs_err(g_a, g_n):.3e}   rel: {rel_err(g_a, g_n):.3e}")
    _print_pair_hess_blocks(c, H_a, H_n)


def run_waypoint_tests(c: dict) -> None:
    print("=" * 60)
    print("Waypoint init, 2 agents (heterogeneous n_cp)")
    print("=" * 60)
    print(
        f"  agent 0: spatial n={c['cgs'][0].shape[0]}  DOF={c['na']}  |  "
        f"agent 1: spatial n={c['cgs'][1].shape[0]}  DOF={c['nb']}  |  total={c['na'] + c['nb']}"
    )
    run_two_agent_tests(c)


def run_profile(reps: int, c: dict) -> None:
    def energy_vel_flat(z: Tensor) -> Tensor:
        return gh.energy_velocity(_traj_from_flat(c, z), c["t"])

    for _ in range(2):
        gh.autograd_grad_hess(c["flat"], energy_vel_flat)
        gh.grad_velocity(c["traj"], c["t"])
        gh.hess_velocity(c["traj"], c["t"])

    t0 = time.perf_counter()
    for _ in range(reps):
        gh.autograd_grad_hess(c["flat"], energy_vel_flat)
    t_auto = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(reps):
        gh.grad_velocity(c["traj"], c["t"])
        gh.hess_velocity(c["traj"], c["t"])
    t_ana = time.perf_counter() - t0

    print("=" * 60)
    print(f"E_vel grad+Hess  x{reps} reps")
    print(f"  autograd:   {t_auto:.3f} s total  ({t_auto / reps * 1e3:.1f} ms/call)")
    print(f"  analytical: {t_ana:.3f} s total  ({t_ana / reps * 1e3:.1f} ms/call)")
    print(f"  analytical {t_auto / t_ana:.1f}x faster")


def run_all_tests() -> None:
    run_single_agent_tests(setup_single_agent())
    run_wall_test()
    run_two_agent_tests(setup_two_agent())
    run_waypoint_tests(setup_waypoint_two_agent())


# ---------------------------------------------------------------------------
# --viz: compute here, plot via loss_viz
# ---------------------------------------------------------------------------


def _p_star_from_traj(traj, offset: tuple[float, float]) -> Tensor:
    one = torch.tensor(1.0, dtype=traj.cg.dtype, device=traj.cg.device)
    return traj.spatial.gamma(one) + torch.tensor(offset, dtype=traj.cg.dtype, device=traj.cg.device)


def _single_agent_case_from(cg, cd, duration, k, reparam, n_t, n_s, p_star) -> dict:
    traj = make_trajectory(cg, cd, duration, k=k, reparam=reparam)
    return {
        "reparam": reparam, "k": k, "duration": duration,
        "n_spatial": cg.shape[0], "n_temporal": gh.n_cd_dof(cd, reparam),
        "cg": cg, "cd": cd, "traj": traj, "spatial": traj.spatial,
        "flat": gh.agent_flat(cg, cd).detach(),
        "n_cg": cg.numel(), "n_cd": cd.numel(),
        "t": torch.linspace(0.0, duration, n_t),
        "s": torch.linspace(0.0, 1.0, n_s),
        "p_star": p_star,
    }


def _viz_single_agent(agent_dir: Path, c: dict, *, n_plot: int, label: str) -> None:
    agent_dir.mkdir(parents=True, exist_ok=True)
    dec = CONFIG["viz_decimals"]
    t, s = c["t"], c["s"]
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=t.dtype)
    lv.print_section(f"VIZ ({label}): single-agent losses → {agent_dir.name}/")

    g_a, g_n, H_a, H_n = check_velocity(c, t)
    contrib, density, e_vel = gh.velocity_node_data(c["traj"], t)
    lv.print_grad_hess_check(f"E_vel ({label})", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total(f"E_vel ({label})", e_vel, dec)
    s_q = c["traj"].x(t)
    lv.plot_spatial_energy(
        curve_dense=c["spatial"].gamma(s_dense).detach().cpu().numpy(),
        curve_quad=c["traj"].p(t).detach().cpu().numpy(),
        quad_axis=s_q.detach().cpu().numpy(),
        contrib=contrib.detach().cpu().numpy(), density=density.detach().cpu().numpy(),
        axis_name="s = x(t_i)", density_label=r"\|\dot p\|^2",
        title=f"E_vel ({label}) on γ(s) at s=x(t_i)", total_e=e_vel,
        out_dir=agent_dir, fname="vel_gamma_s",
    )
    lv.plot_velocity_energy(
        c["traj"], t, contrib, density, e_vel,
        title=f"E_vel ({label}): p(t) by quadrature contribution",
        out_dir=agent_dir, fname="vel_trajectory", n_plot=n_plot,
    )

    g_a, g_n, H_a, H_n = check_length(c, s)
    contrib, density, e_len = gh.length_node_data(c["spatial"], s)
    lv.print_grad_hess_check(f"E_len ({label})", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total(f"E_len ({label})", e_len, dec)
    lv.plot_spatial_energy(
        curve_dense=c["spatial"].gamma(s_dense).detach().cpu().numpy(),
        curve_quad=c["spatial"].gamma(s).detach().cpu().numpy(),
        quad_axis=s.detach().cpu().numpy(),
        contrib=contrib.detach().cpu().numpy(), density=density.detach().cpu().numpy(),
        axis_name="s", density_label=r"\|\gamma_s\|^2",
        title=f"E_len ({label}): ∫ ||γ'(s)||² ds", total_e=e_len,
        out_dir=agent_dir, fname="len_spatial",
    )

    g_a, g_n, H_a, H_n = check_target(c)
    e_tgt = gh.energy_target(c["spatial"], c["p_star"]).item()
    lv.print_grad_hess_check(f"E_tgt ({label})", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total(f"E_tgt ({label})", e_tgt, dec)
    lv.plot_target_energy(
        c["spatial"], c["p_star"], title=f"E_tgt ({label}): ||γ(1)−p*||²",
        total_e=e_tgt, out_dir=agent_dir, fname="tgt_spatial", n_plot=n_plot,
    )

    sdf = gh.HalfPlaneSDF(wall_x=0.15)
    d_wall, x0 = 0.04, 0.06
    g_a, g_n, H_a, H_n = check_wall(c["spatial"], s, sdf, d_wall, x0)
    contrib, density, e_wall = gh.wall_node_data(c["spatial"], s, sdf, d_wall, x0)
    lv.print_grad_hess_check(f"E_wall ({label})", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total(f"E_wall ({label})", e_wall, dec)
    lv.plot_spatial_energy(
        curve_dense=c["spatial"].gamma(s_dense).detach().cpu().numpy(),
        curve_quad=c["spatial"].gamma(s).detach().cpu().numpy(),
        quad_axis=s.detach().cpu().numpy(),
        contrib=contrib.detach().cpu().numpy(), density=density.detach().cpu().numpy(),
        axis_name="s", density_label=r"\mathrm{clog}(\mathrm{SDF}-d_{\mathrm{wall}})",
        title=f"E_wall ({label}): wall penalty along γ(s)", total_e=e_wall,
        out_dir=agent_dir, wall_fn=sdf, s_quad=s, spatial=c["spatial"], fname="wall_spatial",
    )


def run_viz_all(out_dir: Path, *, reparam: str, n_t: int, n_s: int, n_plot: int) -> None:
    out_dir = Path(out_dir)
    single = setup_single_agent()
    two = setup_two_agent()
    dec = CONFIG["viz_decimals"]
    print(f"Viz → {out_dir.resolve()}  (n_t={n_t}, n_s={n_s}, n_plot={n_plot})")

    for i, traj in enumerate((two["ta"], two["tb"])):
        run_spline_viz(
            out_dir, traj, duration=two["duration"], reparam=reparam,
            label=f"agent_{i}", n_t=n_t, n_s=n_s, n_plot=n_plot, decimals=dec,
        )

    single_viz = {**single, "t": torch.linspace(0.0, single["duration"], n_t),
                  "s": torch.linspace(0.0, 1.0, n_s)}
    _viz_single_agent(out_dir / "agent_0", single_viz, n_plot=n_plot, label="agent_0")

    t = torch.linspace(0.0, single["duration"], n_t)
    labels = lv.param_labels(single["cg"].shape[0], gh.n_cd_dof(single["cd"], single["reparam"]))
    lv.print_section("VIZ: E_vel (params)")
    lv.print_array(f"c_g ({single['cg'].shape[0]}×2)", single["cg"].reshape(-1), lv.cg_labels(single["cg"].shape[0]), dec)
    lv.print_array("c_d", single["cd"], lv.cd_labels(gh.n_cd_dof(single["cd"], single["reparam"])), dec)
    lv.print_quadrature("t", t, dec, CONFIG["viz_print_quad_rows"])
    _, g_n, _, H_n = check_velocity(single_viz, t)
    lv.print_array("grad (analytical)", g_n, labels, dec)
    lv.print_matrix("Hessian (analytical)", H_n, labels, labels, dec)

    t_coll = torch.linspace(0.0, two["duration"], n_t)
    g_a, g_n, H_a, H_n = check_collision(two, t_coll, tau=0.4, beta=25.0)
    contrib, density, e_coll = gh.collision_node_data(two["ta"], two["tb"], t_coll, 0.4, 25.0)
    lv.print_section("VIZ: E_coll (2 agents)")
    lv.print_grad_hess_check("E_coll", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total("E_coll", e_coll, dec)
    lv.plot_pair_energy(
        [two["ta"], two["tb"]], t_coll, contrib, density,
        density_label=r"h_{\mathrm{coll}}(\|p_A-p_B\|^2)",
        title="E_coll: pairwise soft collision", total_e=e_coll,
        out_dir=out_dir, n_plot=n_plot, fname="coll_two_agent",
    )

    t0, t1 = 0.4, two["duration"] * 0.76
    t_attr = torch.linspace(t0, t1, n_t)
    g_a, g_n, H_a, H_n = check_attraction(two, t_attr, sigma=0.55, beta=25.0)
    contrib, density, e_attr = gh.attraction_node_data(two["ta"], two["tb"], t_attr, 0.55, 25.0)
    lv.print_section("VIZ: E_attr (2 agents)")
    lv.print_grad_hess_check("E_attr", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total("E_attr", e_attr, dec)
    lv.plot_pair_energy(
        [two["ta"], two["tb"]], t_attr, contrib, density,
        density_label=r"h_{\mathrm{attr}}(\|p_A-p_B\|^2)",
        title=f"E_attr on [{t0:.2f},{t1:.2f}]", total_e=e_attr,
        out_dir=out_dir, n_plot=n_plot, t_plot_full=(0.0, two["duration"]), fname="attr_two_agent",
    )
    print("\nViz done.")


def run_viz_waypoint_two_agent(out_dir: Path, *, reparam: str, n_t: int, n_s: int, n_plot: int) -> None:
    out_dir = Path(out_dir)
    wp = setup_waypoint_two_agent()
    dec = CONFIG["viz_decimals"]
    print(f"Viz (waypoint init) → {out_dir.resolve()}")

    for label, cg, cd, off in zip(
        ("agent_0", "agent_1"), wp["cgs"], wp["cds"], [(0.40, 0.35), (0.35, -0.45)],
    ):
        traj = make_trajectory(cg, cd, wp["duration"], k=wp["k"], reparam=reparam)
        run_spline_viz(
            out_dir, traj, duration=wp["duration"], reparam=reparam,
            label=label, n_t=n_t, n_s=n_s, n_plot=n_plot, decimals=dec,
        )
        c = _single_agent_case_from(
            cg, cd, wp["duration"], wp["k"], reparam, n_t, n_s, _p_star_from_traj(traj, off),
        )
        _viz_single_agent(out_dir / label, c, n_plot=n_plot, label=label)

    t_coll = torch.linspace(0.0, wp["duration"], n_t)
    g_a, g_n, H_a, H_n = check_collision(wp, t_coll, tau=0.35, beta=25.0)
    contrib, density, e_coll = gh.collision_node_data(wp["ta"], wp["tb"], t_coll, 0.35, 25.0)
    lv.print_section("VIZ (waypoint): E_coll")
    lv.print_grad_hess_check("E_coll (waypoint)", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total("E_coll (waypoint)", e_coll, dec)
    lv.plot_pair_energy(
        [wp["ta"], wp["tb"]], t_coll, contrib, density,
        density_label=r"h_{\mathrm{coll}}(\|p_A-p_B\|^2)",
        title="E_coll (waypoint init, heterogeneous n_cp)", total_e=e_coll,
        out_dir=out_dir, n_plot=n_plot, fname="coll_two_agent_waypoint",
    )

    t0, t1 = 0.4, wp["duration"] * 0.76
    t_attr = torch.linspace(t0, t1, n_t)
    g_a, g_n, H_a, H_n = check_attraction(wp, t_attr, sigma=0.55, beta=25.0)
    contrib, density, e_attr = gh.attraction_node_data(wp["ta"], wp["tb"], t_attr, 0.55, 25.0)
    lv.print_section("VIZ (waypoint): E_attr")
    lv.print_grad_hess_check("E_attr (waypoint)", g_a, g_n, H_a, H_n, dec)
    lv.print_energy_total("E_attr (waypoint)", e_attr, dec)
    lv.plot_pair_energy(
        [wp["ta"], wp["tb"]], t_attr, contrib, density,
        density_label=r"h_{\mathrm{attr}}(\|p_A-p_B\|^2)",
        title=f"E_attr waypoint init [{t0:.2f},{t1:.2f}]", total_e=e_attr,
        out_dir=out_dir, n_plot=n_plot, t_plot_full=(0.0, wp["duration"]), fname="attr_two_agent_waypoint",
    )
    print("\nViz (waypoint init) done.")

def trajs_from_cgs_cds(cgs, cds, duration, *, k: int, reparam: str):
    return [make_trajectory(cg, cd, duration, k=k, reparam=reparam) for cg, cd in zip(cgs, cds)]


def _n_spatial_cp() -> int:
    return n_spans2n_cp(CONFIG["n_spans_spatial"], CONFIG["k"])


def _n_temporal_cp() -> int:
    return n_spans2n_cp(CONFIG["n_spans_temporal"], CONFIG["k"])


def make_test_params(seed: int) -> tuple[Tensor, Tensor]:
    torch.manual_seed(seed)
    n_s, n_t = _n_spatial_cp(), _n_temporal_cp()
    key = torch.tensor([[0.0, 0.0], [0.35, 0.55], [0.55, 0.35], [0.75, 0.65], [1.0, 1.0]])
    cg = resample_polyline_cp(key, n_s) + 0.04 * torch.randn(n_s, 2)
    cd = torch.linspace(0.0, 1.0, n_t)
    cd[1:-1] = cd[1:-1] + 0.06 * torch.randn(n_t - 2)
    cd, _ = torch.sort(cd)
    cd[0], cd[-1] = 0.0, 1.0
    return cg, cd


def setup_single_agent(seed: int = 42) -> dict:
    reparam, k, duration = CONFIG["reparam"], CONFIG["k"], CONFIG["traj_duration"]
    n_spatial, n_temporal = _n_spatial_cp(), _n_temporal_cp()
    cg, cd = make_test_params(seed)
    traj = make_trajectory(cg, cd, duration, k=k, reparam=reparam)
    return {
        "reparam": reparam, "k": k, "duration": duration,
        "n_spatial": n_spatial, "n_temporal": n_temporal,
        "cg": cg, "cd": cd, "traj": traj, "spatial": traj.spatial,
        "flat": gh.agent_flat(cg, cd).detach(),
        "n_cg": cg.numel(), "n_cd": cd.numel(),
        "t": torch.linspace(0.0, duration, 40),
        "s": torch.linspace(0.0, 1.0, 30),
        "p_star": torch.tensor([1.02, 0.98]),
    }


def setup_two_agent() -> dict:
    reparam, k, duration = CONFIG["reparam"], CONFIG["k"], CONFIG["traj_duration"]
    cg0, cd0 = make_test_params(1)
    cg1, cd1 = make_test_params(2)
    cgs = [cg0, cg1 + torch.tensor([0.0, 1.5])]
    cds = [cd0, cd1]
    ta, tb = trajs_from_cgs_cds(cgs, cds, duration, k=k, reparam=reparam)
    return {
        "reparam": reparam, "k": k, "duration": duration,
        "n_temporal": _n_temporal_cp(), "cgs": cgs, "cds": cds,
        "flat": gh.pack_flat(cgs, cds).detach(),
        "na": gh.n_agent_dof(cgs[0], cds[0], reparam), "ta": ta, "tb": tb,
    }


def setup_waypoint_two_agent() -> dict:
    reparam, k, duration = CONFIG["reparam"], CONFIG["k"], CONFIG["traj_duration"]
    n_t = n_spans2n_cp(CONFIG["n_spans_temporal"], k)
    cd = torch.linspace(0.0, 1.0, n_t)
    cgs, cds = [], []
    for wp in (wsi.demo_astar_waypoints(), wsi.demo_waypoints_short()):
        cg, cd_i = wsi.traj_params_from_waypoints(
            wp, spans_per_segment=wsi.DEFAULT_SPANS_PER_SEGMENT, k=k, cd=cd.clone(),
        )
        assert_init_traj_start_x(
            cg, cd_i, duration, x_min=CONFIG["init_traj_start_x_min"], reparam=reparam, k=k,
        )
        cgs.append(cg)
        cds.append(cd_i)
    ta, tb = trajs_from_cgs_cds(cgs, cds, duration, k=k, reparam=reparam)
    return {
        "reparam": reparam, "k": k, "duration": duration,
        "cgs": cgs, "cds": cds, "flat": gh.pack_flat(cgs, cds).detach(),
        "na": gh.n_agent_dof(cgs[0], cds[0], reparam),
        "nb": gh.n_agent_dof(cgs[1], cds[1], reparam), "ta": ta, "tb": tb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify grad/Hessian vs autograd")
    parser.add_argument("--m", type=int)
    args = parser.parse_args()

    reparam, k, duration = CONFIG["reparam"], CONFIG["k"], CONFIG["traj_duration"]
    
    cg1 = torch.tensor(
        [
            [4.2, 3.0],
            [7.2, 16.8],
            [15.0, 13.2],
            [12.0, 25.2],
            [22.8, 21.0],
            [27.0, 6.0],
            [27.6, 25.8]
        ],
    )

    cg2 = torch.tensor(
        [
            [3.3, 24.6],
            [25.2, 18.0],
            [6.0, 9.0],
            [27.0, 5.4]
        ],
    )

    cd1 = torch.linspace(0.0, 1.0, cg1.shape[0] * 2)
    cd2 = torch.linspace(0.0, 1.0, cg2.shape[0] * 2)

    spatial1 = SpatialCurve(cg1, k=k, n=cg1.shape[0])
    # temporal = LinearTemporalReparam(duration)
    # temporal = ConstantTemporalReparam(duration)
    temporal1 = TemporalReparam(cd1, duration, k=k, n=cd1.shape[0])
    traj1 =Trajectory(spatial1, temporal1)

    spatial2 = SpatialCurve(cg2, k=k, n=cg2.shape[0])
    # temporal = LinearTemporalReparam(duration)
    # temporal = ConstantTemporalReparam(duration)
    temporal2 = TemporalReparam(cd2, duration, k=k, n=cd2.shape[0])
    traj2 =Trajectory(spatial2, temporal2)

    flat1 = gh.agent_flat(cg1, cd1).detach()
    flat2 = gh.agent_flat(cg2, cd2).detach()

    g_a, g_n, H_a, H_n = check_velocity(traj1, t)









    if args.profile:
        run_profile(30, setup_single_agent())
        return
    if args.viz:
        missing = [n for n, v in (
            ("viz-dir", args.viz_dir), ("viz-n", args.viz_n), ("viz-ns", args.viz_ns),
            ("viz-plot", args.viz_plot), ("reparam", args.reparam),
        ) if v is None]
        if missing:
            parser.error(f"--viz requires: {', '.join('--' + m for m in missing)}")
        kw = dict(reparam=args.reparam, n_t=args.viz_n, n_s=args.viz_ns, n_plot=args.viz_plot)
        if args.waypoint_init:
            run_viz_waypoint_two_agent(Path(args.viz_dir), **kw)
        else:
            run_viz_all(Path(args.viz_dir), **kw)
        return
    if args.waypoint_init:
        run_waypoint_tests(setup_waypoint_two_agent())
        print("\nDone (waypoint init only).")
        return
    run_all_tests()
    print("\nDone.")


if __name__ == "__main__":
    main()
