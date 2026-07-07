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
    """Same layout as print_stat, but analytical vs C++ binding."""
    print(f"  grad max|Δ|={max_abs_err(g_ana, g_cpp):.3e}   rel: {rel_err(g_ana, g_cpp):.3e}")
    print(f"  grad ana  min/max: {g_ana.min().item():.3e} / {g_ana.max().item():.3e}")
    print(f"  grad cpp  min/max: {g_cpp.min().item():.3e} / {g_cpp.max().item():.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_ana, H_cpp):.3e}   rel: {rel_err(H_ana, H_cpp):.3e}")
    print(f"  hess ana  min/max: {H_ana.min().item():.3e} / {H_ana.max().item():.3e}")
    print(f"  hess cpp  min/max: {H_cpp.min().item():.3e} / {H_cpp.max().item():.3e}")


def _verify_grad_hess(
    name: str,
    energy_line: str,
    auto_fn,
    ana_fn,
    cpp_fn=None,
    *,
    cpp_label: str | None = None,
    n_a: int | None = None,
    check_cpp: bool = True,
) -> tuple[float, float, float]:
    """Shared: autograd vs analytical (+ optional C++), with timings."""
    print(f"\n  checking {name}...")
    print(f"  {energy_line}")

    t0 = time.perf_counter()
    g_auto, H_auto = auto_fn()
    t1 = time.perf_counter()
    t_auto = t1 - t0

    g_ana, H_ana = ana_fn()
    t2 = time.perf_counter()
    t_ana = t2 - t1

    t_cpp = 0.0
    g_cpp = H_cpp = None
    label = cpp_label or name
    cpp_skip = None
    if check_cpp:
        if ghc is None or not ghc.available():
            cpp_skip = "extension not built (cd math/cpp && bash build.sh)"
        else:
            try:
                t3 = time.perf_counter()
                g_cpp, H_cpp = cpp_fn()
                t4 = time.perf_counter()
                t_cpp = t4 - t3
            except Exception as exc:
                cpp_skip = str(exc)

    print(f"  autograd time:   {t_auto:.3f}s")
    print(f"  analytical time: {t_ana:.3f}s")
    if cpp_skip:
        print(f"  cpp time:        —  ({cpp_skip})")
    else:
        print(f"  cpp time:        {t_cpp:.3f}s")

    print("  autograd vs analytical:")
    print_stat(g_auto, g_ana, H_auto, H_ana)

    if g_cpp is not None and H_cpp is not None:
        g_ref, H_ref = g_ana, H_ana
        if n_a is not None:
            g_ref, H_ref = g_ana[:n_a], H_ana[:n_a, :n_a]
        print(f"  analytical vs C++ ({label}):")
        print_cpp_stat(g_ref, H_ref, g_cpp, H_cpp)

    return t_auto, t_ana, t_cpp


def check_velocity(traj: Trajectory, t: Tensor, *, v_target: float = 0.0, check_cpp: bool = True) -> tuple[float, float, float]:
    e = gh.energy_velocity(traj, t, v_target=v_target).item()
    return _verify_grad_hess(
        f"velocity (v_target={v_target})",
        f"E_vel = {e:.{4}e}",
        lambda: gh.autograd_grad_hess_velocity(traj, t, v_target=v_target),
        lambda: gh.grad_hess_velocity(traj, t, v_target=v_target),
        lambda: ghc.grad_hess_velocity(traj, t, v_target=v_target),
        check_cpp=check_cpp,
    )


def check_length(traj: Trajectory, s: Tensor, *, check_cpp: bool = True) -> tuple[float, float, float]:
    e = gh.energy_length(traj.spatial, s).item()
    return _verify_grad_hess(
        "length",
        f"E_len = {e:.{4}e}",
        lambda: gh.autograd_grad_hess_length(traj, s),
        lambda: gh.grad_hess_length(traj, s),
        lambda: ghc.grad_hess_length(traj, s),
        check_cpp=check_cpp,
    )


def check_target(traj: Trajectory, p_star: Tensor, *, check_cpp: bool = True) -> tuple[float, float, float]:
    e = gh.energy_target(traj.spatial, p_star).item()
    return _verify_grad_hess(
        "target",
        f"E_tgt = {e:.{4}e}",
        lambda: gh.autograd_grad_hess_target(traj, p_star),
        lambda: gh.grad_hess_target(traj, p_star),
        lambda: ghc.grad_hess_target(traj, p_star),
        check_cpp=check_cpp,
    )


def check_wall(
    traj: Trajectory, s: Tensor, sdf, d_wall: float, x0: float, *, check_cpp: bool = True
) -> tuple[float, float, float]:
    e = gh.energy_wall(traj.spatial, s, sdf, d_wall, x0).item()
    return _verify_grad_hess(
        "wall",
        f"E_wall = {e:.{4}e}",
        lambda: gh.autograd_grad_hess_wall(traj, s, sdf, d_wall, x0),
        lambda: gh.grad_hess_wall(traj, s, sdf, d_wall, x0),
        lambda: ghc.grad_hess_wall(traj, s, sdf, d_wall, x0),
        check_cpp=check_cpp,
    )


def check_collision(
    traj_a: Trajectory, traj_b: Trajectory, t: Tensor, tau: float, beta: float, *, check_cpp: bool = True
) -> tuple[float, float, float]:
    e = gh.energy_collision([traj_a, traj_b], t, tau, beta).item()
    n_a = traj_a.cg.numel() + traj_a.cd.numel()
    return _verify_grad_hess(
        "collision",
        f"E_coll = {e:.{4}e}",
        lambda: gh.autograd_grad_hess_collision(traj_a, traj_b, t, tau, beta),
        lambda: gh.grad_hess_collision(traj_a, traj_b, t, tau, beta),
        lambda: ghc.grad_hess_collision_pair(traj_a, traj_b, t, tau, beta),
        cpp_label="collision (agent-a block)",
        n_a=n_a,
        check_cpp=check_cpp,
    )


def check_attraction(
    traj_a: Trajectory, traj_b: Trajectory, t: Tensor, sigma: float, beta: float, *, check_cpp: bool = True
) -> tuple[float, float, float]:
    e = gh.energy_attraction([traj_a, traj_b], t, sigma, beta, agent_indices=[0, 1]).item()
    n_a = traj_a.cg.numel() + traj_a.cd.numel()
    return _verify_grad_hess(
        "attraction",
        f"E_attr = {e:.{4}e}   window [{t[0].item():.2f}, {t[-1].item():.2f}], σ = {sigma}",
        lambda: gh.autograd_grad_hess_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: gh.grad_hess_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: ghc.grad_hess_attraction_pair(traj_a, traj_b, t, sigma, beta),
        cpp_label="attraction (agent-a block)",
        n_a=n_a,
        check_cpp=check_cpp,
    )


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
) -> tuple[float, float, float]:
    """Compare weighted analytic_grad_hess_full: Python vs C++ binding."""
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
    return _verify_grad_hess(
        "analytic_grad_hess_full",
        f"weights = {weights}",
        lambda: gh.autograd_grad_hess_full(traj, **kw),
        lambda: gh.analytic_grad_hess_full(traj, **kw),
        lambda: ghc.analytic_grad_hess_full(traj, **kw),
        cpp_label="full",
    )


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
    t_cpp_total = 0.0
    for t_auto, t_ana, t_cpp in (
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
        t_cpp_total += t_cpp

    print(f"\nTotal time — autograd: {t_auto_total:.3f}s  |  analytical: {t_ana_total:.3f}s  |  cpp: {t_cpp_total:.3f}s")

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
