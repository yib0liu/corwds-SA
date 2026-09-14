"""Grad/Hess verification: auto vs ana per term; cpp checked via full objective.

Every check_* returns ``(t_auto, t_ana, t_cpp, ok)``; ``ok`` is a real pass/fail against
GRAD_REL_TOL / HESS_REL_TOL, not a printed suggestion. Entry point for CI:
``python checks/test_deriv_terms.py`` (it builds a Problem and exits non-zero on failure).
"""

from __future__ import annotations

import time

import torch
from torch import Tensor

from utils import max_abs_err, pin_mask, rel_err

import grad_hess as gh
import grad_hess_cpp as ghc


def free_of(n_cgs, n_cds, reparam) -> Tensor:
    """Boolean mask of the DOFs the SOLVER moves (everything but the pinned start).

    The comparison has to be made there: c_d[0] is pinned at 0, which puts s(0) on the
    boundary of the spline's parameter domain. Outside it the B-spline is extrapolated, so
    the energy has a kink in that single direction and a two-sided finite difference across
    it is meaningless -- while the solver never moves it anyway.
    """
    return torch.as_tensor(pin_mask(list(n_cgs), list(n_cds), reparam), dtype=torch.bool)

# Spec §8.3 starting thresholds. autograd-vs-analytical on the same formula is normally
# 1e-12 or better; these are the floor a term must clear to be called verified.
GRAD_REL_TOL = 1.0e-6
HESS_REL_TOL = 1.0e-4
# cpp vs torch is a different pair of implementations of the same formula, so it is held
# to the tighter bound these two have always met.
CPP_REL_TOL = 1.0e-12


def print_stat(g_auto: Tensor, g_ana: Tensor, H_auto: Tensor, H_ana: Tensor) -> None:
    print(f"  grad max|Δ|={max_abs_err(g_auto, g_ana):.3e}   rel: {rel_err(g_auto, g_ana):.3e}")
    print(f"  grad auto min/max: {g_auto.min().item():.3e} / {g_auto.max().item():.3e}")
    print(f"  grad ana  min/max: {g_ana.min().item():.3e} / {g_ana.max().item():.3e}")
    print(f"  hess max|Δ|={max_abs_err(H_auto, H_ana):.3e}   rel: {rel_err(H_auto, H_ana):.3e}")
    print(f"  hess auto min/max: {H_auto.min().item():.3e} / {H_auto.max().item():.3e}")
    print(f"  hess ana  min/max: {H_ana.min().item():.3e} / {H_ana.max().item():.3e}")


def _verify_grad_hess(name, energy_line, auto_grad_fn, auto_hess_fn, ana_grad_fn, ana_hess_fn,
                      free: Tensor | None = None):
    print(f"\n  checking {name}...")
    print(f"  {energy_line}")
    t0 = time.perf_counter()
    g_auto, H_auto = auto_grad_fn(), auto_hess_fn()
    t1 = time.perf_counter()
    g_ana, H_ana = ana_grad_fn(), ana_hess_fn()
    t2 = time.perf_counter()
    if free is not None:
        g_auto, g_ana = g_auto[free], g_ana[free]
        H_auto, H_ana = H_auto[free][:, free], H_ana[free][:, free]
        print(f"  compared on {int(free.sum())}/{free.numel()} DOFs (pinned start excluded)")
    print(f"  autograd time:   {t1 - t0:.3f}s")
    print(f"  analytical time: {t2 - t1:.3f}s")
    print("  autograd vs analytical:")
    print_stat(g_auto, g_ana, H_auto, H_ana)
    g_rel, h_rel = rel_err(g_auto, g_ana), rel_err(H_auto, H_ana)
    ok = g_rel <= GRAD_REL_TOL and h_rel <= HESS_REL_TOL
    print(f"  {'OK' if ok else 'FAIL'}  rel grad={g_rel:.3e} (tol {GRAD_REL_TOL:g})  "
          f"rel hess={h_rel:.3e} (tol {HESS_REL_TOL:g})")
    return t1 - t0, t2 - t1, 0.0, ok


def check_velocity(traj, t, *, v_min, v_max, vel_beta):
    e = gh.energy_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta).item()
    return _verify_grad_hess(
        f"velocity (box=[{v_min:g},{v_max:g}], β={vel_beta:g})", f"E_vel = {e:.4e}",
        lambda: gh.auto_grad_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta),
        lambda: gh.auto_hess_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta),
        lambda: gh.ana_grad_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta),
        lambda: gh.ana_hess_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta),
        free=free_of([traj.spatial.cg.numel()], [traj.temporal.cd.numel()], traj.reparam),
    )


def check_length(traj, s):
    e = gh.energy_length(traj.spatial).item()
    return _verify_grad_hess(
        "length", f"E_len = {e:.4e}",
        lambda: gh.auto_grad_length(traj, s), lambda: gh.auto_hess_length(traj, s),
        lambda: gh.ana_grad_length(traj, s), lambda: gh.ana_hess_length(traj, s),
        free=free_of([traj.spatial.cg.numel()], [traj.temporal.cd.numel()], traj.reparam),
    )


def check_target(traj, p_star):
    e = gh.energy_target(traj.spatial, p_star).item()
    return _verify_grad_hess(
        "target", f"E_tgt = {e:.4e}",
        lambda: gh.auto_grad_target(traj, p_star), lambda: gh.auto_hess_target(traj, p_star),
        lambda: gh.ana_grad_target(traj, p_star), lambda: gh.ana_hess_target(traj, p_star),
        free=free_of([traj.spatial.cg.numel()], [traj.temporal.cd.numel()], traj.reparam),
    )


def check_wall(traj, s, sdf, d_wall, x0):
    e = gh.energy_wall(traj.spatial, s, sdf, d_wall, x0).item()
    return _verify_grad_hess(
        "wall", f"E_wall = {e:.4e}",
        lambda: gh.auto_grad_wall(traj, s, sdf, d_wall, x0),
        lambda: gh.auto_hess_wall(traj, s, sdf, d_wall, x0),
        lambda: gh.ana_grad_wall(traj, s, sdf, d_wall, x0),
        lambda: gh.ana_hess_wall(traj, s, sdf, d_wall, x0),
        free=free_of([traj.spatial.cg.numel()], [traj.temporal.cd.numel()], traj.reparam),
    )


def check_collision(traj_a, traj_b, t, tau, beta):
    e = gh.energy_collision([traj_a, traj_b], t, tau, beta, coll_groups=[[0, 1]]).item()
    return _verify_grad_hess(
        "collision", f"E_coll = {e:.4e}",
        lambda: gh.auto_grad_collision(traj_a, traj_b, t, tau, beta),
        lambda: gh.auto_hess_collision(traj_a, traj_b, t, tau, beta),
        lambda: gh.ana_grad_collision(traj_a, traj_b, t, tau, beta),
        lambda: gh.ana_hess_collision(traj_a, traj_b, t, tau, beta),
        free=free_of([traj_a.spatial.cg.numel(), traj_b.spatial.cg.numel()],
                     [traj_a.temporal.cd.numel(), traj_b.temporal.cd.numel()], traj_a.reparam),
    )


def check_attraction(traj_a, traj_b, t, sigma, beta):
    e = gh.energy_attraction([traj_a, traj_b], t, sigma, beta, agent_indices=[0, 1]).item()
    return _verify_grad_hess(
        "attraction", f"E_attr = {e:.4e}",
        lambda: gh.auto_grad_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: gh.auto_hess_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: gh.ana_grad_attraction(traj_a, traj_b, t, sigma, beta),
        lambda: gh.ana_hess_attraction(traj_a, traj_b, t, sigma, beta),
        free=free_of([traj_a.spatial.cg.numel(), traj_b.spatial.cg.numel()],
                     [traj_a.temporal.cd.numel(), traj_b.temporal.cd.numel()], traj_a.reparam),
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
        free=free_of([traj.spatial.cg.numel()], [traj.temporal.cd.numel()], traj.reparam),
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
        free=free_of([traj.spatial.cg.numel()], [traj.temporal.cd.numel()], traj.reparam),
    )


def check_cpp_full(trajs, p_stars, **kw) -> bool:
    """Compare Python ana full vs C++ full (optimizer path). True = verified.

    A missing extension is reported as skipped and does NOT count as a pass; T01
    (checks/diag_effective_config.py) is what fails a `backend: cpp` run without one.
    """
    if not ghc.available():
        print("\n  cpp full: SKIPPED (extension not built) -- not a pass")
        return False
    print("\n  checking cpp full (energy/grad/hess)...")
    e_py = float(gh.energy_full(trajs, p_stars, **kw))
    e_cpp = ghc.energy_full(trajs, p_stars, **kw)
    g_py, g_cpp = gh.ana_grad_full(trajs, p_stars, **kw), ghc.ana_grad_full(trajs, p_stars, **kw)
    H_py, H_cpp = gh.ana_hess_full(trajs, p_stars, **kw), ghc.ana_hess_full(trajs, p_stars, **kw)
    rels = {
        "E": abs(e_py - e_cpp) / max(abs(e_py), 1e-30),
        "G": max_abs_err(g_py, g_cpp) / max(float(g_py.abs().max()), 1e-30),
        "H": max_abs_err(H_py, H_cpp) / max(float(H_py.abs().max()), 1e-30),
    }
    print(f"  ΔE={abs(e_py - e_cpp):.3e}  ΔG={max_abs_err(g_py, g_cpp):.3e}  "
          f"ΔH={max_abs_err(H_py, H_cpp):.3e}")
    ok = all(v <= CPP_REL_TOL for v in rels.values())
    print(f"  {'OK' if ok else 'FAIL'}  "
          + "  ".join(f"rel {k}={v:.3e}" for k, v in rels.items())
          + f"  (tol {CPP_REL_TOL:g})")
    return ok
