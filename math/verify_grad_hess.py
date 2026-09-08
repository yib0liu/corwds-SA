"""Grad/Hess verification: auto vs ana per term; cpp checked via full objective."""

from __future__ import annotations

import time

from torch import Tensor

from utils import max_abs_err, rel_err

import grad_hess as gh
import grad_hess_cpp as ghc


def print_stat(g_auto: Tensor, g_ana: Tensor, H_auto: Tensor, H_ana: Tensor) -> None:
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  grad auto min/max: {g_auto.min().item():.3e} / {g_auto.max().item():.3e}")
    print(f"  grad ana  min/max: {g_ana.min().item():.3e} / {g_ana.max().item():.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")
    print(f"  hess auto min/max: {H_auto.min().item():.3e} / {H_auto.max().item():.3e}")
    print(f"  hess ana  min/max: {H_ana.min().item():.3e} / {H_ana.max().item():.3e}")


def _verify_grad_hess(name, energy_line, auto_grad_fn, auto_hess_fn, ana_grad_fn, ana_hess_fn):
    print(f"\n  checking {name}...")
    print(f"  {energy_line}")
    t0 = time.perf_counter()
    g_auto, H_auto = auto_grad_fn(), auto_hess_fn()
    t1 = time.perf_counter()
    g_ana, H_ana = ana_grad_fn(), ana_hess_fn()
    t2 = time.perf_counter()
    print(f"  autograd time:   {t1 - t0:.3f}s")
    print(f"  analytical time: {t2 - t1:.3f}s")
    print("  autograd vs analytical:")
    print_stat(g_auto, g_ana, H_auto, H_ana)
    return t1 - t0, t2 - t1, 0.0


def check_velocity(traj, t, *, v_min, v_max, vel_beta):
    e = gh.energy_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta).item()
    return _verify_grad_hess(
        f"velocity (box=[{v_min:g},{v_max:g}], β={vel_beta:g})", f"E_vel = {e:.4e}",
        lambda: gh.auto_grad_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta),
        lambda: gh.auto_hess_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta),
        lambda: gh.ana_grad_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta),
        lambda: gh.ana_hess_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta),
    )


def check_length(traj, s):
    e = gh.energy_length(traj.spatial).item()
    return _verify_grad_hess(
        "length", f"E_len = {e:.4e}",
        lambda: gh.auto_grad_length(traj, s), lambda: gh.auto_hess_length(traj, s),
        lambda: gh.ana_grad_length(traj, s), lambda: gh.ana_hess_length(traj, s),
    )


def check_target(traj, p_star):
    e = gh.energy_target(traj.spatial, p_star).item()
    return _verify_grad_hess(
        "target", f"E_tgt = {e:.4e}",
        lambda: gh.auto_grad_target(traj, p_star), lambda: gh.auto_hess_target(traj, p_star),
        lambda: gh.ana_grad_target(traj, p_star), lambda: gh.ana_hess_target(traj, p_star),
    )


def check_wall(traj, s, sdf, d_wall, x0):
    e = gh.energy_wall(traj.spatial, s, sdf, d_wall, x0).item()
    return _verify_grad_hess(
        "wall", f"E_wall = {e:.4e}",
        lambda: gh.auto_grad_wall(traj, s, sdf, d_wall, x0),
        lambda: gh.auto_hess_wall(traj, s, sdf, d_wall, x0),
        lambda: gh.ana_grad_wall(traj, s, sdf, d_wall, x0),
        lambda: gh.ana_hess_wall(traj, s, sdf, d_wall, x0),
    )


def check_collision(traj_a, traj_b, t, tau, beta):
    e = gh.energy_collision([traj_a, traj_b], t, tau, beta, coll_groups=[[0, 1]]).item()
    return _verify_grad_hess(
        "collision", f"E_coll = {e:.4e}",
        lambda: gh.auto_grad_collision(traj_a, traj_b, t, tau, beta),
        lambda: gh.auto_hess_collision(traj_a, traj_b, t, tau, beta),
        lambda: gh.ana_grad_collision(traj_a, traj_b, t, tau, beta),
        lambda: gh.ana_hess_collision(traj_a, traj_b, t, tau, beta),
    )


def check_attraction(traj_a, traj_b, t, sigma, beta):
    e = gh.energy_attraction([traj_a, traj_b], t, sigma, beta, agent_indices=[0, 1]).item()
    return _verify_grad_hess(
        "attraction", f"E_attr = {e:.4e}",
        lambda: gh.auto_grad_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: gh.auto_hess_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: gh.ana_grad_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: gh.ana_hess_attraction(traj_a, traj_b, t, sigma, beta),
    )


def check_cd_box(traj, box_x0: float, box_mode: str):
    """c_d box penalty (weights[6]) — the [0,1] bound on c_d[1:]. Separate from mono."""
    e = gh.energy_cd_penalty(traj.cd, box_weight=1.0, box_x0=box_x0, box_mode=box_mode).item()
    return _verify_grad_hess(
        f"cd_box ({box_mode}=1)", f"E_cd_box = {e:.4e}",
        lambda: gh.auto_grad_cd_penalty(traj, box_weight=1.0, box_x0=box_x0, box_mode=box_mode),
        lambda: gh.auto_hess_cd_penalty(traj, box_weight=1.0, box_x0=box_x0, box_mode=box_mode),
        lambda: gh.ana_grad_cd_penalty(traj, box_weight=1.0, box_x0=box_x0, box_mode=box_mode),
        lambda: gh.ana_hess_cd_penalty(traj, box_weight=1.0, box_x0=box_x0, box_mode=box_mode),
    )


def check_xdot_mono(traj, t: Tensor):
    """Monotonicity of the temporal reparam as relu(-ẋ)² (weights[7]). Checked SEPARATELY
    from the c_d box penalty. Needs an ACTIVE branch (decreasing c_d) to be non-zero."""
    e = gh.energy_xdot_mono(traj, t).item()
    return _verify_grad_hess(
        f"xdot_mono (E={e:.4e})", f"E_mono = {e:.4e}",
        lambda: gh.auto_grad_xdot_mono(traj, t),
        lambda: gh.auto_hess_xdot_mono(traj, t),
        lambda: gh.ana_grad_xdot_mono(traj, t),
        lambda: gh.ana_hess_xdot_mono(traj, t),
    )


def check_cpp_full(trajs, p_stars, **kw) -> None:
    """Compare Python ana full vs C++ full (optimizer path)."""
    if not ghc.available():
        print("\n  cpp full: skipped (extension not built)")
        return
    print("\n  checking cpp full (energy/grad/hess)...")
    e_py = float(gh.energy_full(trajs, p_stars, **kw))
    e_cpp = ghc.energy_full(trajs, p_stars, **kw)
    g_py, g_cpp = gh.ana_grad_full(trajs, p_stars, **kw), ghc.ana_grad_full(trajs, p_stars, **kw)
    H_py, H_cpp = gh.ana_hess_full(trajs, p_stars, **kw), ghc.ana_hess_full(trajs, p_stars, **kw)
    print(f"  ΔE={abs(e_py - e_cpp):.3e}  ΔG={max_abs_err(g_py, g_cpp):.3e}  ΔH={max_abs_err(H_py, H_cpp):.3e}")
