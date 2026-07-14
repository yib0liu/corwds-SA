"""Grad/Hess verification: auto vs ana vs C++.

Library: check_* per term.
"""

from __future__ import annotations

import time

import torch
from torch import Tensor

from utils import max_abs_err, rel_err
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
    cpp_grad_fn,
    cpp_hess_fn,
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

    print(f"  autograd time:   {t_auto:.3f}s")
    print(f"  analytical time: {t_ana:.3f}s")
    print("  autograd vs analytical:")
    print_stat(g_auto, g_ana, H_auto, H_ana)

    t_cpp = 0.0
    if cpp_grad_fn is not None and cpp_hess_fn is not None and ghc.available():
        g_cpp = cpp_grad_fn()
        H_cpp = cpp_hess_fn()
        t_cpp = time.perf_counter() - t2
        print(f"  cpp time:        {t_cpp:.3f}s")
        print(f"  analytical vs C++ ({name}):")
        print_cpp_stat(g_ana, H_ana, g_cpp, H_cpp)
    return t_auto, t_ana, t_cpp


def check_velocity(traj: Trajectory, t: Tensor, *, v_min: float, v_max: float, vel_beta: float) -> tuple[float, float, float]:
    e = gh.energy_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta).item()
    return _verify_grad_hess(
        f"velocity (box=[{v_min:g},{v_max:g}], β={vel_beta:g})",
        f"E_vel = {e:.{4}e}",
        lambda: gh.auto_grad_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta),
        lambda: gh.auto_hess_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta),
        lambda: gh.ana_grad_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta),
        lambda: gh.ana_hess_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta),
        lambda: ghc.grad_hess_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta)[0],
        lambda: ghc.grad_hess_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta)[1],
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
        lambda: ghc.grad_hess_length(traj, s)[0],
        lambda: ghc.grad_hess_length(traj, s)[1],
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
        lambda: ghc.grad_hess_target(traj, p_star)[0],
        lambda: ghc.grad_hess_target(traj, p_star)[1],
    )


def check_wall(traj: Trajectory, s: Tensor, sdf, d_wall: float, x0: float) -> tuple[float, float, float]:
    e = gh.energy_wall(traj.spatial, s, sdf, d_wall, x0).item()
    return _verify_grad_hess(
        "wall",
        f"E_wall = {e:.{4}e}",
        lambda: gh.auto_grad_wall(traj, s, sdf, d_wall, x0),
        lambda: gh.auto_hess_wall(traj, s, sdf, d_wall, x0),
        lambda: gh.ana_grad_wall(traj, s, sdf, d_wall, x0),
        lambda: gh.ana_hess_wall(traj, s, sdf, d_wall, x0),
        lambda: ghc.grad_hess_wall(traj, s, sdf, d_wall, x0)[0],
        lambda: ghc.grad_hess_wall(traj, s, sdf, d_wall, x0)[1],
    )


def check_collision(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, tau: float, beta: float) -> tuple[float, float, float]:
    e = gh.energy_collision([traj_a, traj_b], t, tau, beta).item()
    return _verify_grad_hess(
        "collision",
        f"E_coll = {e:.{4}e}",
        lambda: gh.auto_grad_collision(traj_a, traj_b, t, tau, beta),
        lambda: gh.auto_hess_collision(traj_a, traj_b, t, tau, beta),
        lambda: gh.ana_grad_collision(traj_a, traj_b, t, tau, beta),
        lambda: gh.ana_hess_collision(traj_a, traj_b, t, tau, beta),
        lambda: ghc.grad_hess_collision(traj_a, traj_b, t, tau, beta)[0],
        lambda: ghc.grad_hess_collision(traj_a, traj_b, t, tau, beta)[1],
    )


def check_attraction(traj_a: Trajectory, traj_b: Trajectory, t: Tensor, sigma: float, beta: float) -> tuple[float, float, float]:
    e = gh.energy_attraction([traj_a, traj_b], t, sigma, beta, agent_indices=[0, 1]).item()
    return _verify_grad_hess(
        "attraction",
        f"E_attr = {e:.{4}e}",
        lambda: gh.auto_grad_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: gh.auto_hess_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: gh.ana_grad_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: gh.ana_hess_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: ghc.grad_hess_attraction(traj_a, traj_b, t, sigma, beta)[0],
        lambda: ghc.grad_hess_attraction(traj_a, traj_b, t, sigma, beta)[1],
    )


def check_cd_penalty(traj: Trajectory) -> tuple[float, float, float]:
    """Verify reparam box+mono soft penalty. Uses a violated c_d."""
    cd = traj.cd.detach().clone()
    if cd.numel() >= 2:
        cd[1] = -0.4
        cd[-1] = 1.4
        if cd.numel() >= 3:
            cd[2] = cd[1] - 0.25
    traj_v = make_trajectory(traj.cg, cd, traj.duration, k=traj.spatial.k, reparam=traj.reparam)
    e = gh.energy_cd_penalty(traj_v.cd, box_weight=1.0, mono_weight=1.0).item()
    return _verify_grad_hess(
        "cd_penalty (box=1, mono=1)",
        f"E_cd = {e:.{4}e}",
        lambda: gh.auto_grad_cd_penalty(traj_v, box_weight=1.0, mono_weight=1.0),
        lambda: gh.auto_hess_cd_penalty(traj_v, box_weight=1.0, mono_weight=1.0),
        lambda: gh.ana_grad_cd_penalty(traj_v, box_weight=1.0, mono_weight=1.0),
        lambda: gh.ana_hess_cd_penalty(traj_v, box_weight=1.0, mono_weight=1.0),
        lambda: ghc.grad_hess_cd_penalty(traj_v, box_weight=1.0, mono_weight=1.0)[0],
        lambda: ghc.grad_hess_cd_penalty(traj_v, box_weight=1.0, mono_weight=1.0)[1],
    )
