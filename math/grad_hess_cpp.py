"""Fast analytical grad/Hess (C++ via pybind11). Mirrors grad_hess.py ana paths."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_cpp_dir = Path(__file__).resolve().parent / "cpp"
if str(_cpp_dir) not in sys.path:
    sys.path.insert(0, str(_cpp_dir))

try:
    import trajopt_grad_hess as _cpp
except ImportError as e:
    _cpp = None
    _IMPORT_ERR = e
else:
    _IMPORT_ERR = None

from trajectory import Trajectory
from utils import CONFIG


def available() -> bool:
    return _cpp is not None


def _require_cpp() -> None:
    if _cpp is None:
        raise ImportError(
            "trajopt_grad_hess extension not built. Run: cd math/cpp && bash build.sh"
        ) from _IMPORT_ERR


def _flat_cg(traj: Trajectory) -> np.ndarray:
    return traj.cg.detach().cpu().numpy().reshape(-1).astype(np.float64)


def _flat_cd(traj: Trajectory) -> np.ndarray:
    return traj.cd.detach().cpu().numpy().reshape(-1).astype(np.float64)


def _sp_kn(traj: Trajectory) -> tuple[int, int]:
    return int(traj.spatial.k), int(traj.spatial.n)


def _tmp_kn(traj: Trajectory) -> tuple[int, int]:
    if traj.reparam != "spline":
        return int(traj.spatial.k), 0
    return int(traj.temporal.k), int(traj.temporal.n)


def _sdf_cpp_args(sdf) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    """GridSDF arrays for C++ (legacy per-cell planes API)."""
    if not hasattr(sdf, "planes"):
        raise NotImplementedError(
            "GridSDF now uses vertex bilinear interpolation; C++ still expects planes. "
            "Use backend: ana, or update math/cpp/grid_sdf to bilinear."
        )
    return (
        np.ascontiguousarray(sdf.planes, dtype=np.float64),
        np.ascontiguousarray(sdf.xs, dtype=np.float64),
        np.ascontiguousarray(sdf.ys, dtype=np.float64),
        float(sdf.world_size),
        int(CONFIG.get("wall_n_samples", 300)),
    )


def _to_torch(g_np, H_np, traj: Trajectory) -> tuple[torch.Tensor, torch.Tensor]:
    dtype, device = traj.cg.dtype, traj.cg.device
    return (
        torch.as_tensor(g_np, dtype=dtype, device=device),
        torch.as_tensor(H_np, dtype=dtype, device=device),
    )


def grad_hess_velocity(
    traj: Trajectory, t: torch.Tensor, *, v_target: float = 1.0, eps: float = 1e-12
) -> tuple[torch.Tensor, torch.Tensor]:
    _require_cpp()
    k_sp, n_sp = _sp_kn(traj)
    k_tmp, n_tmp = _tmp_kn(traj)
    g_np, H_np = _cpp.grad_hess_velocity(
        _flat_cg(traj),
        _flat_cd(traj),
        k_sp,
        n_sp,
        k_tmp,
        n_tmp,
        float(traj.duration),
        traj.reparam,
        t.detach().cpu().numpy().astype(np.float64),
        float(v_target),
        float(eps),
    )
    return _to_torch(g_np, H_np, traj)


def grad_hess_length(traj: Trajectory, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _require_cpp()
    k_sp, n_sp = _sp_kn(traj)
    n_cd = int(traj.cd.numel())
    g_np, H_np = _cpp.grad_hess_length(
        _flat_cg(traj), k_sp, n_sp, n_cd, s.detach().cpu().numpy().astype(np.float64)
    )
    return _to_torch(g_np, H_np, traj)


def grad_hess_target(traj: Trajectory, p_star: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _require_cpp()
    k_sp, n_sp = _sp_kn(traj)
    n_cd = int(traj.cd.numel())
    g_np, H_np = _cpp.grad_hess_target(
        _flat_cg(traj), k_sp, n_sp, n_cd, float(p_star[0].item()), float(p_star[1].item())
    )
    return _to_torch(g_np, H_np, traj)


def grad_hess_wall(
    traj: Trajectory, s: torch.Tensor, sdf, d_wall: float, wall_x0: float
) -> tuple[torch.Tensor, torch.Tensor]:
    _require_cpp()
    k_sp, n_sp = _sp_kn(traj)
    n_cd = int(traj.cd.numel())
    planes, xs, ys, world_size, wall_n_samples = _sdf_cpp_args(sdf)
    g_np, H_np = _cpp.grad_hess_wall(
        _flat_cg(traj),
        k_sp,
        n_sp,
        n_cd,
        planes,
        xs,
        ys,
        world_size,
        float(d_wall),
        float(wall_x0),
        wall_n_samples,
    )
    return _to_torch(g_np, H_np, traj)


def _agent_cpp_args(traj: Trajectory) -> tuple:
    k_sp, n_sp = _sp_kn(traj)
    k_tmp, n_tmp = _tmp_kn(traj)
    return (
        _flat_cg(traj),
        _flat_cd(traj),
        k_sp,
        n_sp,
        k_tmp,
        n_tmp,
        float(traj.duration),
        traj.reparam,
    )


def grad_hess_collision(
    traj_a: Trajectory, traj_b: Trajectory, t: torch.Tensor, tau: float, beta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    _require_cpp()
    args_a = _agent_cpp_args(traj_a)
    args_b = _agent_cpp_args(traj_b)
    g_np, H_np = _cpp.grad_hess_collision(
        *args_a,
        *args_b,
        t.detach().cpu().numpy().astype(np.float64),
        float(tau),
        float(beta),
    )
    n = traj_a.cg.numel() + traj_a.cd.numel() + traj_b.cg.numel() + traj_b.cd.numel()
    dtype, device = traj_a.cg.dtype, traj_a.cg.device
    return (
        torch.as_tensor(g_np, dtype=dtype, device=device),
        torch.as_tensor(H_np, dtype=dtype, device=device).reshape(n, n),
    )


def grad_hess_attraction(
    traj_a: Trajectory, traj_b: Trajectory, t: torch.Tensor, sigma: float, beta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    _require_cpp()
    args_a = _agent_cpp_args(traj_a)
    args_b = _agent_cpp_args(traj_b)
    g_np, H_np = _cpp.grad_hess_attraction(
        *args_a,
        *args_b,
        t.detach().cpu().numpy().astype(np.float64),
        float(sigma),
        float(beta),
    )
    n = traj_a.cg.numel() + traj_a.cd.numel() + traj_b.cg.numel() + traj_b.cd.numel()
    dtype, device = traj_a.cg.dtype, traj_a.cg.device
    return (
        torch.as_tensor(g_np, dtype=dtype, device=device),
        torch.as_tensor(H_np, dtype=dtype, device=device).reshape(n, n),
    )


def grad_hess_cd_penalty(
    traj: Trajectory, *, box_weight: float, mono_weight: float
) -> tuple[torch.Tensor, torch.Tensor]:
    _require_cpp()
    g_np, H_np = _cpp.grad_hess_cd_penalty(
        _flat_cd(traj),
        int(traj.cg.numel()),
        float(box_weight),
        float(mono_weight),
    )
    return _to_torch(g_np, H_np, traj)


def analytic_grad_hess_full(
    traj: Trajectory,
    *,
    t: torch.Tensor,
    s: torch.Tensor,
    p_star: torch.Tensor,
    sdf,
    d_wall: float,
    wall_x0: float,
    v_target: float = 1.0,
    eps: float = 1e-12,
    traj_other: Trajectory,
    t_coll: torch.Tensor,
    t_attr: torch.Tensor,
    coll_tau: float = 0.0,
    pair_beta: float = 0.0,
    attr_sigma: float = 0.0,
    weights: list[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    _require_cpp()
    k_sp, n_sp = _sp_kn(traj)
    k_tmp, n_tmp = _tmp_kn(traj)
    k_sp_o, n_sp_o = _sp_kn(traj_other)
    k_tmp_o, n_tmp_o = _tmp_kn(traj_other)
    planes, xs, ys, world_size, wall_n_samples = _sdf_cpp_args(sdf)
    g_np, H_np = _cpp.analytic_grad_hess_full(
        _flat_cg(traj),
        _flat_cd(traj),
        k_sp,
        n_sp,
        k_tmp,
        n_tmp,
        float(traj.duration),
        traj.reparam,
        t.detach().cpu().numpy().astype(np.float64),
        s.detach().cpu().numpy().astype(np.float64),
        float(p_star[0].item()),
        float(p_star[1].item()),
        planes,
        xs,
        ys,
        world_size,
        float(d_wall),
        float(wall_x0),
        wall_n_samples,
        float(v_target),
        _flat_cg(traj_other),
        _flat_cd(traj_other),
        k_sp_o,
        n_sp_o,
        k_tmp_o,
        n_tmp_o,
        float(traj_other.duration),
        traj_other.reparam,
        t_coll.detach().cpu().numpy().astype(np.float64),
        t_attr.detach().cpu().numpy().astype(np.float64),
        float(coll_tau),
        float(pair_beta),
        float(attr_sigma),
        np.asarray(weights, dtype=np.float64),
    )
    return _to_torch(g_np, H_np, traj)


def energy_full(
    traj: Trajectory,
    *,
    t: torch.Tensor,
    s: torch.Tensor,
    p_star: torch.Tensor,
    sdf,
    d_wall: float,
    wall_x0: float,
    v_target: float = 1.0,
    eps: float = 1e-12,
    traj_other: Trajectory,
    t_coll: torch.Tensor,
    t_attr: torch.Tensor,
    coll_tau: float = 0.0,
    pair_beta: float = 0.0,
    attr_sigma: float = 0.0,
    weights: list[float],
) -> float:
    _require_cpp()
    k_sp, n_sp = _sp_kn(traj)
    k_tmp, n_tmp = _tmp_kn(traj)
    k_sp_o, n_sp_o = _sp_kn(traj_other)
    k_tmp_o, n_tmp_o = _tmp_kn(traj_other)
    planes, xs, ys, world_size, wall_n_samples = _sdf_cpp_args(sdf)
    return float(
        _cpp.energy_full(
            _flat_cg(traj),
            _flat_cd(traj),
            k_sp,
            n_sp,
            k_tmp,
            n_tmp,
            float(traj.duration),
            traj.reparam,
            t.detach().cpu().numpy().astype(np.float64),
            s.detach().cpu().numpy().astype(np.float64),
            float(p_star[0].item()),
            float(p_star[1].item()),
            planes,
            xs,
            ys,
            world_size,
            float(d_wall),
            float(wall_x0),
            wall_n_samples,
            float(v_target),
            _flat_cg(traj_other),
            _flat_cd(traj_other),
            k_sp_o,
            n_sp_o,
            k_tmp_o,
            n_tmp_o,
            float(traj_other.duration),
            traj_other.reparam,
            t_coll.detach().cpu().numpy().astype(np.float64),
            t_attr.detach().cpu().numpy().astype(np.float64),
            float(coll_tau),
            float(pair_beta),
            float(attr_sigma),
            np.asarray(weights, dtype=np.float64),
            float(eps),
        )
    )
