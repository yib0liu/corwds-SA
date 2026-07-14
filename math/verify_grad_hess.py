"""Grad/Hess verification: auto vs ana vs C++.

Library: check_* per term.
"""

from __future__ import annotations

import time

import torch
from torch import Tensor

from utils import max_abs_err, rel_err, CONFIG
from trajectory import Trajectory, make_trajectory

import grad_hess as gh
import grad_hess_cpp as ghc


def print_stat(g_auto: Tensor, g_ana: Tensor, H_auto: Tensor, H_ana: Tensor) -> None:
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  grad auto min/max: {g_auto.min().item():.3e} / {g_auto.max().item():.3e}")
    print(f"  grad ana  min/max: {g_ana.min().item():.3e} / {g_ana.max().item():.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")
    print(f"  hess auto min/max: {H_auto.min().item():.3e} / {H_auto.max().item():.3e}")
    print(f"  hess ana  min/max: {H_ana.min().item():.3e} / {H_ana.max().item():.3e}")


def print_cpp_stat(g_ana: Tensor, H_ana: Tensor, g_cpp: Tensor, H_cpp: Tensor) -> None:
    print(f"  grad max|Δ|={max_abs_err(g_ana, g_cpp):.3e}   rel: {rel_err(g_ana, g_cpp):.3e}")
    print(f"  grad ana  min/max: {g_ana.min().item():.3e} / {g_ana.max().item():.3e}")
    print(f"  grad cpp  min/max: {g_cpp.min().item():.3e} / {g_cpp.max().item():.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_ana, H_cpp):.3e}   rel: {rel_err(H_ana, H_cpp):.3e}")
    print(f"  hess ana  min/max: {H_ana.min().item():.3e} / {H_ana.max().item():.3e}")
    print(f"  hess cpp  min/max: {H_cpp.min().item():.3e} / {H_cpp.max().item():.3e}")


def _verify_grad_hess(
    name: str,
    energy_line: str,
    auto_grad_fn,
    auto_hess_fn,
    ana_grad_fn,
    ana_hess_fn,
    cpp_fn,
) -> tuple[float, float, float]:
    print(f"\n  checking {name}...")
    print(f"  {energy_line}")

    t0 = time.perf_counter()
    g_auto = auto_grad_fn()
    H_auto = auto_hess_fn()
    t1 = time.perf_counter()
    t_auto = t1 - t0

    g_ana = ana_grad_fn()
    H_ana = ana_hess_fn()
    t2 = time.perf_counter()
    t_ana = t2 - t1

    g_cpp, H_cpp = cpp_fn()
    t_cpp = time.perf_counter() - t2

    print(f"  autograd time:   {t_auto:.3f}s")
    print(f"  analytical time: {t_ana:.3f}s")
    print(f"  cpp time:        {t_cpp:.3f}s")
    print("  autograd vs analytical:")
    print_stat(g_auto, g_ana, H_auto, H_ana)
    print(f"  analytical vs C++ ({name}):")
    print_cpp_stat(g_ana, H_ana, g_cpp, H_cpp)
    return t_auto, t_ana, t_cpp


def check_velocity(traj: Trajectory, t: Tensor, *, v_target: float = 0.0) -> tuple[float, float, float]:
    e = gh.energy_velocity(traj, t, v_target=v_target).item()
    return _verify_grad_hess(
        f"velocity (v_target={v_target})",
        f"E_vel = {e:.{4}e}",
        lambda: gh.auto_grad_velocity(traj, t, v_target=v_target),
        lambda: gh.auto_hess_velocity(traj, t, v_target=v_target),
        lambda: gh.ana_grad_velocity(traj, t, v_target=v_target),
        lambda: gh.ana_hess_velocity(traj, t, v_target=v_target),
        lambda: ghc.grad_hess_velocity(traj, t, v_target=v_target),
    )


def check_length(traj: Trajectory, s: Tensor) -> tuple[float, float, float]:
    e = gh.energy_length(traj.spatial).item()
    return _verify_grad_hess(
        "length",
        f"E_len = {e:.{4}e}",
        lambda: gh.auto_grad_length(traj, s),
        lambda: gh.auto_hess_length(traj, s),
        lambda: gh.ana_grad_length(traj, s),
        lambda: gh.ana_hess_length(traj, s),
        lambda: ghc.grad_hess_length(traj, s),
    )


def check_target(traj: Trajectory, p_star: Tensor) -> tuple[float, float, float]:
    e = gh.energy_target(traj.spatial, p_star).item()
    return _verify_grad_hess(
        "target",
        f"E_tgt = {e:.{4}e}",
        lambda: gh.auto_grad_target(traj, p_star),
        lambda: gh.auto_hess_target(traj, p_star),
        lambda: gh.ana_grad_target(traj, p_star),
        lambda: gh.ana_hess_target(traj, p_star),
        lambda: ghc.grad_hess_target(traj, p_star),
    )


def check_wall(
    traj: Trajectory,
    s: Tensor,
    sdf,
    d_wall: float,
    x0: float,
    *,
    use_cpp: bool = True,
) -> tuple[float, float, float]:
    e = gh.energy_wall(traj.spatial, s, sdf, d_wall, x0).item()
    if use_cpp:
        cpp_fn = lambda: ghc.grad_hess_wall(traj, s, sdf, d_wall, x0)
    else:
        cpp_fn = lambda: (gh.ana_grad_wall(traj, s, sdf, d_wall, x0), gh.ana_hess_wall(traj, s, sdf, d_wall, x0))
    return _verify_grad_hess(
        "wall",
        f"E_wall = {e:.{4}e}",
        lambda: gh.auto_grad_wall(traj, s, sdf, d_wall, x0),
        lambda: gh.auto_hess_wall(traj, s, sdf, d_wall, x0),
        lambda: gh.ana_grad_wall(traj, s, sdf, d_wall, x0),
        lambda: gh.ana_hess_wall(traj, s, sdf, d_wall, x0),
        cpp_fn,
    )


def check_collision(
    traj_a: Trajectory, traj_b: Trajectory, t: Tensor, tau: float, beta: float
) -> tuple[float, float, float]:
    e = gh.energy_collision([traj_a, traj_b], t, tau, beta).item()
    return _verify_grad_hess(
        "collision",
        f"E_coll = {e:.{4}e}",
        lambda: gh.auto_grad_collision(traj_a, traj_b, t, tau, beta),
        lambda: gh.auto_hess_collision(traj_a, traj_b, t, tau, beta),
        lambda: gh.ana_grad_collision(traj_a, traj_b, t, tau, beta),
        lambda: gh.ana_hess_collision(traj_a, traj_b, t, tau, beta),
        lambda: ghc.grad_hess_collision(traj_a, traj_b, t, tau, beta),
    )


def check_attraction(
    traj_a: Trajectory, traj_b: Trajectory, t: Tensor, sigma: float, beta: float
) -> tuple[float, float, float]:
    e = gh.energy_attraction([traj_a, traj_b], t, sigma, beta, agent_indices=[0, 1]).item()
    return _verify_grad_hess(
        "attraction",
        f"E_attr = {e:.{4}e}   window [{t[0].item():.2f}, {t[-1].item():.2f}], σ = {sigma}",
        lambda: gh.auto_grad_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: gh.auto_hess_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: gh.ana_grad_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: gh.ana_hess_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: ghc.grad_hess_attraction(traj_a, traj_b, t, sigma, beta),
    )


def check_cd_penalty(
    traj: Trajectory,
    *,
    box_weight: float | None = None,
    mono_weight: float | None = None,
) -> tuple[float, float, float]:
    """Verify reparam box+mono soft penalty (no C++ path yet). Uses a violated c_d."""
    bw = float(box_weight if box_weight is not None else CONFIG["reparam_box_weight"])
    mw = float(mono_weight if mono_weight is not None else CONFIG["reparam_mono_weight"])
    if bw == 0.0 and mw == 0.0:
        bw, mw = 1.0, 1.0
    cd = traj.cd.detach().clone()
    if cd.numel() >= 2:
        cd[1] = -0.4
        cd[-1] = 1.4
        if cd.numel() >= 3:
            cd[2] = cd[1] - 0.25
    traj_v = make_trajectory(traj.cg, cd, traj.duration, k=traj.spatial.k, reparam=traj.reparam)
    e = gh.energy_cd_penalty(traj_v.cd, box_weight=bw, mono_weight=mw).item()
    return _verify_grad_hess(
        f"cd_penalty (box={bw:g}, mono={mw:g})",
        f"E_cd = {e:.{4}e}",
        lambda: gh.auto_grad_cd_penalty(traj_v, box_weight=bw, mono_weight=mw),
        lambda: gh.auto_hess_cd_penalty(traj_v, box_weight=bw, mono_weight=mw),
        lambda: gh.ana_grad_cd_penalty(traj_v, box_weight=bw, mono_weight=mw),
        lambda: gh.ana_hess_cd_penalty(traj_v, box_weight=bw, mono_weight=mw),
        lambda: (
            gh.ana_grad_cd_penalty(traj_v, box_weight=bw, mono_weight=mw),
            gh.ana_hess_cd_penalty(traj_v, box_weight=bw, mono_weight=mw),
        ),
    )
