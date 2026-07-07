"""Verify analytical grad/Hessian vs PyTorch autograd (+ optional C++ binding).

Run:
  python verify_grad_hess.py
  python verify_grad_hess.py --viz-dir math/imgs/viz_verify

C++ binding (grad_hess_cpp) is imported here; each check_* compares
autograd vs Python analytical, then Python analytical vs C++ when built.
Build: cd cpp && bash build.sh  (or: conda activate crw && python setup.py build_ext --inplace)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import Tensor

from utils import CONFIG, max_abs_err, rel_err

from trajectory import SpatialCurve, TemporalReparam, Trajectory
from waypoint_spline_init import init_spatial_cg_from_waypoints

import grad_hess as gh
import viz

try:
    import grad_hess_cpp as ghc
except ImportError:
    ghc = None


def print_stat(g_auto: Tensor, g_ana: Tensor, H_auto: Tensor, H_ana: Tensor) -> None:
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  grad auto min/max: {g_auto.min().item():.3e} / {g_auto.max().item():.3e}")
    print(f"  grad ana  min/max: {g_ana.min().item():.3e} / {g_ana.max().item():.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")
    print(f"  hess auto min/max: {H_auto.min().item():.3e} / {H_auto.max().item():.3e}")
    print(f"  hess ana  min/max: {H_ana.min().item():.3e} / {H_ana.max().item():.3e}")


def print_cpp_stat(g_ana: Tensor, H_ana: Tensor, g_cpp: Tensor, H_cpp: Tensor) -> None:
    print(f"  cpp  grad max|Δ|={max_abs_err(g_ana, g_cpp):.3e}   rel: {rel_err(g_ana, g_cpp):.3e}")
    print(f"  cpp  hess max|Δ|={max_abs_err(H_ana, H_cpp):.3e}   rel: {rel_err(H_ana, H_cpp):.3e}")


def _check_cpp_pair(
    label: str,
    g_ana: Tensor,
    H_ana: Tensor,
    fn,
    *,
    n_a: int | None = None,
) -> None:
    if ghc is None or not ghc.available():
        print(f"  C++ skip ({label}): extension not built (cd math/cpp && bash build.sh)")
        return
    try:
        g_cpp, H_cpp = fn()
        if n_a is not None:
            g_ana = g_ana[:n_a]
            H_ana = H_ana[:n_a, :n_a]
        print(f"  C++ binding vs analytical ({label}):")
        print_cpp_stat(g_ana, H_ana, g_cpp, H_cpp)
    except Exception as exc:
        print(f"  C++ skip ({label}): {exc}")


def check_velocity(traj: Trajectory, t: Tensor, *, v_target: float = 0.0, check_cpp: bool = True) -> tuple[float, float]:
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
    print_stat(g_auto, g_ana, H_auto, H_ana)
    if check_cpp:
        _check_cpp_pair("velocity", g_ana, H_ana, lambda: ghc.grad_hess_velocity(traj, t, v_target=v_target))
    return t1 - t0, t2 - t1


def check_length(traj: Trajectory, s: Tensor, *, check_cpp: bool = True) -> tuple[float, float]:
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
    print_stat(g_auto, g_ana, H_auto, H_ana)
    if check_cpp:
        _check_cpp_pair("length", g_ana, H_ana, lambda: ghc.grad_hess_length(traj, s))
    return t1 - t0, t2 - t1


def check_target(traj: Trajectory, p_star: Tensor, *, check_cpp: bool = True) -> tuple[float, float]:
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
    print_stat(g_auto, g_ana, H_auto, H_ana)
    if check_cpp:
        _check_cpp_pair("target", g_ana, H_ana, lambda: ghc.grad_hess_target(traj, p_star))
    return t1 - t0, t2 - t1


def check_wall(
    traj: Trajectory, s: Tensor, sdf, d_wall: float, x0: float, *, check_cpp: bool = True
) -> tuple[float, float]:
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
    print_stat(g_auto, g_ana, H_auto, H_ana)
    if check_cpp:
        _check_cpp_pair(
            "wall", g_ana, H_ana, lambda: ghc.grad_hess_wall(traj, s, sdf, d_wall, x0)
        )
    return t1 - t0, t2 - t1


def check_collision(
    traj_a: Trajectory, traj_b: Trajectory, t: Tensor, tau: float, beta: float, *, check_cpp: bool = True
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
    print_stat(g_auto, g_ana, H_auto, H_ana)
    if check_cpp:
        n_a = traj_a.cg.numel() + traj_a.cd.numel()
        _check_cpp_pair(
            "collision (agent-a block)",
            g_ana,
            H_ana,
            lambda: ghc.grad_hess_collision_pair(traj_a, traj_b, t, tau, beta),
            n_a=n_a,
        )
    return t1 - t0, t2 - t1


def check_attraction(
    traj_a: Trajectory, traj_b: Trajectory, t: Tensor, sigma: float, beta: float, *, check_cpp: bool = True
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
    print_stat(g_auto, g_ana, H_auto, H_ana)
    if check_cpp:
        n_a = traj_a.cg.numel() + traj_a.cd.numel()
        _check_cpp_pair(
            "attraction (agent-a block)",
            g_ana,
            H_ana,
            lambda: ghc.grad_hess_attraction_pair(traj_a, traj_b, t, sigma, beta),
            n_a=n_a,
        )
    return t1 - t0, t2 - t1


def check_analytic_full_cpp(
    traj: Trajectory,
    traj_other: Trajectory,
    *,
    t: Tensor,
    s: Tensor,
    p_star: Tensor,
    sdf,
    d_wall: float,
    wall_x0: float,
    v_target: float,
    t_coll: Tensor,
    t_attr: Tensor,
    coll_tau: float,
    pair_beta: float,
    attr_sigma: float,
    weights: list[float],
) -> None:
    """Compare weighted analytic_grad_hess_full: Python vs C++ binding."""
    print("\n  checking analytic_grad_hess_full (Python vs C++)...")
    if ghc is None or not ghc.available():
        print("  C++ skip: extension not built (cd math/cpp && bash build.sh)")
        return
    kw = dict(
        t=t,
        s=s,
        p_star=p_star,
        sdf=sdf,
        d_wall=d_wall,
        wall_x0=wall_x0,
        v_target=v_target,
        traj_other=traj_other,
        t_coll=t_coll,
        t_attr=t_attr,
        coll_tau=coll_tau,
        pair_beta=pair_beta,
        attr_sigma=attr_sigma,
        weights=weights,
    )
    g_py, H_py = gh.analytic_grad_hess_full(traj, **kw)
    g_cpp, H_cpp = ghc.analytic_grad_hess_full(traj, **kw)
    print_cpp_stat(g_py, H_py, g_cpp, H_cpp)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify grad/Hessian vs autograd")
    parser.add_argument("--viz-dir", help="Write grad/Hess verify plots to this directory")
    args = parser.parse_args()

    k, duration = CONFIG["k"], CONFIG["traj_duration"]

    # cg1 = torch.tensor(
    #     [
    #         [4.2, 3.0],
    #         [7.2, 16.8],
    #         [15.0, 13.2],
    #         [12.0, 25.2],
    #         [22.8, 21.0],
    #         [27.0, 6.0],
    #         [27.6, 25.8],
    #     ],
    # )
    # cg2 = torch.tensor(
    #     [
    #         [3.3, 24.6],
    #         [25.2, 18.0],
    #         [6.0, 9.0],
    #         [27.0, 5.4],
    #     ],
    # )

    wp1 = torch.tensor(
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

    wp2 = torch.tensor(
        [
            [3.3, 24.6],
            [25.2, 18.0],
            [6.0, 9.0],
            [27.0, 5.4],
        ],
    )

    cg1 = init_spatial_cg_from_waypoints(wp1, spans_per_segment=4, k=k)
    cg2 = init_spatial_cg_from_waypoints(wp2, spans_per_segment=4, k=k)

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
        viz.viz_losses(
            Path(args.viz_dir), [traj1, traj2],
            losses=("vel", "len", "tgt", "wall", "coll", "attr"),
            t=t, s=s, t_coll=t_coll, t_attr=t_attr,
            p_stars=[p_star1, p_star2], sdf=sdf,
            d_wall=d_wall, wall_x0=wall_x0,
            coll_tau=coll_tau, pair_beta=pair_beta, attr_sigma=attr_sigma,
            duration=duration, agents=(0,), structure=traj1,
        )

if __name__ == "__main__":
    main()
