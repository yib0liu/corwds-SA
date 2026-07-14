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

import grad_hess as gh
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


def _sdf_cpp_args(sdf) -> dict:
    """Args for C++ wall SDF: bilinear (.vertex) or bicubic (scipy FITPACK knots/coeffs)."""
    wall_n = int(CONFIG.get("wall_n_samples", 300))
    if hasattr(sdf, "vertex"):
        return {
            "vertex": np.ascontiguousarray(sdf.vertex, dtype=np.float64),
            "xs": np.ascontiguousarray(sdf.xs, dtype=np.float64),
            "ys": np.ascontiguousarray(sdf.ys, dtype=np.float64),
            "world_size": float(sdf.world_size),
            "wall_n_samples": wall_n,
            "sdf_mode": 0,
            "tx": np.zeros(0, dtype=np.float64),
            "ty": np.zeros(0, dtype=np.float64),
            "coeffs": np.zeros(0, dtype=np.float64),
            "kx": 3,
            "ky": 3,
        }
    if hasattr(sdf, "spl"):
        tx, ty = sdf.spl.get_knots()
        return {
            "vertex": np.zeros((1, 1), dtype=np.float64),  # unused in bicubic
            "xs": np.ascontiguousarray(sdf.xs, dtype=np.float64),
            "ys": np.ascontiguousarray(sdf.ys, dtype=np.float64),
            "world_size": float(sdf.world_size),
            "wall_n_samples": wall_n,
            "sdf_mode": 1,
            "tx": np.ascontiguousarray(tx, dtype=np.float64),
            "ty": np.ascontiguousarray(ty, dtype=np.float64),
            "coeffs": np.ascontiguousarray(sdf.spl.get_coeffs(), dtype=np.float64),
            "kx": 3,
            "ky": 3,
        }
    raise NotImplementedError(f"unsupported SDF type for C++: {type(sdf)!r}")


def _length_nodes(traj: Trajectory) -> np.ndarray:
    n = int(CONFIG.get("len_n_samples", 300))
    return np.linspace(0.0, 1.0, n, dtype=np.float64)


def _to_torch(g_np, H_np, traj: Trajectory) -> tuple[torch.Tensor, torch.Tensor]:
    dtype, device = traj.cg.dtype, traj.cg.device
    return (
        torch.as_tensor(g_np, dtype=dtype, device=device),
        torch.as_tensor(H_np, dtype=dtype, device=device),
    )


def grad_hess_velocity(
    traj: Trajectory,
    t: torch.Tensor,
    *,
    v_min: float,
    v_max: float,
    vel_beta: float,
    eps: float = 1e-12,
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
        float(v_min),
        float(v_max),
        float(vel_beta),
        float(eps),
    )
    return _to_torch(g_np, H_np, traj)


def grad_hess_length(traj: Trajectory, s: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    _require_cpp()
    k_sp, n_sp = _sp_kn(traj)
    n_cd = int(traj.cd.numel())
    del s  # ana ignores s; always use chord-length nodes (len_n_samples)
    s_np = _length_nodes(traj)
    g_np, H_np = _cpp.grad_hess_length(_flat_cg(traj), k_sp, n_sp, n_cd, s_np)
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
    a = _sdf_cpp_args(sdf)
    g_np, H_np = _cpp.grad_hess_wall(
        _flat_cg(traj),
        k_sp,
        n_sp,
        n_cd,
        a["vertex"],
        a["xs"],
        a["ys"],
        a["world_size"],
        float(d_wall),
        float(wall_x0),
        a["wall_n_samples"],
        a["sdf_mode"],
        a["tx"],
        a["ty"],
        a["coeffs"],
        a["kx"],
        a["ky"],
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


def energy_full_multi(
    trajs: list[Trajectory],
    p_stars: list[torch.Tensor],
    **kw,
) -> float:
    """Value: Python energy_full (same formulas as ana)."""
    return float(gh.energy_full(trajs, p_stars, **kw).item())


def ana_grad_full(
    trajs: list[Trajectory],
    p_stars: list[torch.Tensor],
    *,
    t: torch.Tensor,
    s: torch.Tensor,
    sdf,
    d_wall: float,
    wall_x0: float,
    v_min: float,
    v_max: float,
    vel_beta: float,
    eps: float = 1e-12,
    t_coll: torch.Tensor | None = None,
    attraction_constraints: list | None = None,
    attr_n_t: int | None = None,
    coll_tau: float = 0.0,
    pair_beta: float = 0.0,
    attr_sigma: float = 0.0,
    weights: list[float],
) -> torch.Tensor:
    """Assemble multi-agent grad from C++ per-term APIs (matches gh.ana_grad_full)."""
    _require_cpp()
    ns = gh.agent_block_sizes(trajs)
    g = torch.zeros(sum(ns), dtype=trajs[0].cg.dtype, device=trajs[0].cg.device)
    off = 0
    for traj, p_star, n in zip(trajs, p_stars, ns):
        gk = torch.zeros(n, dtype=g.dtype, device=g.device)
        if weights[0] > 0.0:
            gv, _ = grad_hess_velocity(
                traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta, eps=eps
            )
            gk = gk + weights[0] * gv
        if weights[1] > 0.0:
            gl, _ = grad_hess_length(traj, s)
            gk = gk + weights[1] * gl
        if weights[2] > 0.0:
            gt, _ = grad_hess_target(traj, p_star)
            gk = gk + weights[2] * gt
        if weights[3] > 0.0:
            gw, _ = grad_hess_wall(traj, s, sdf, d_wall, wall_x0)
            gk = gk + weights[3] * gw
        if weights[6] > 0.0 or weights[7] > 0.0:
            gp, _ = grad_hess_cd_penalty(traj, box_weight=weights[6], mono_weight=weights[7])
            gk = gk + gp
        g[off : off + n] = gk
        off += n
    if weights[4] > 0.0 and len(trajs) >= 2 and t_coll is not None:
        for i in range(len(trajs)):
            for j in range(i + 1, len(trajs)):
                pair, _ = grad_hess_collision(trajs[i], trajs[j], t_coll, coll_tau, pair_beta)
                gh.embed_pair_grad(g, pair, ns, i, j, weights[4])
    if weights[5] > 0.0 and attraction_constraints:
        n_t = int(attr_n_t if attr_n_t is not None else t.numel())
        for item in attraction_constraints:
            ids, t0, t1 = gh.parse_attraction_item(item)
            if len(ids) < 2:
                continue
            ta = torch.linspace(float(t0), float(t1), n_t, dtype=t.dtype, device=t.device)
            for ii in range(len(ids)):
                for jj in range(ii + 1, len(ids)):
                    i, j = ids[ii], ids[jj]
                    pair, _ = grad_hess_attraction(trajs[i], trajs[j], ta, attr_sigma, pair_beta)
                    gh.embed_pair_grad(g, pair, ns, i, j, weights[5])
    return g


def ana_hess_full(
    trajs: list[Trajectory],
    p_stars: list[torch.Tensor],
    *,
    t: torch.Tensor,
    s: torch.Tensor,
    sdf,
    d_wall: float,
    wall_x0: float,
    v_min: float,
    v_max: float,
    vel_beta: float,
    eps: float = 1e-12,
    t_coll: torch.Tensor | None = None,
    attraction_constraints: list | None = None,
    attr_n_t: int | None = None,
    coll_tau: float = 0.0,
    pair_beta: float = 0.0,
    attr_sigma: float = 0.0,
    weights: list[float],
) -> torch.Tensor:
    """Assemble multi-agent Hess from C++ per-term APIs (matches gh.ana_hess_full)."""
    _require_cpp()
    ns = gh.agent_block_sizes(trajs)
    n_tot = sum(ns)
    H = torch.zeros(n_tot, n_tot, dtype=trajs[0].cg.dtype, device=trajs[0].cg.device)
    off = 0
    for traj, p_star, n in zip(trajs, p_stars, ns):
        Hk = torch.zeros(n, n, dtype=H.dtype, device=H.device)
        if weights[0] > 0.0:
            _, Hv = grad_hess_velocity(
                traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta, eps=eps
            )
            Hk = Hk + weights[0] * Hv
        if weights[1] > 0.0:
            _, Hl = grad_hess_length(traj, s)
            Hk = Hk + weights[1] * Hl
        if weights[2] > 0.0:
            _, Ht = grad_hess_target(traj, p_star)
            Hk = Hk + weights[2] * Ht
        if weights[3] > 0.0:
            _, Hw = grad_hess_wall(traj, s, sdf, d_wall, wall_x0)
            Hk = Hk + weights[3] * Hw
        if weights[6] > 0.0 or weights[7] > 0.0:
            _, Hp = grad_hess_cd_penalty(traj, box_weight=weights[6], mono_weight=weights[7])
            Hk = Hk + Hp
        H[off : off + n, off : off + n] = Hk
        off += n
    if weights[4] > 0.0 and len(trajs) >= 2 and t_coll is not None:
        for i in range(len(trajs)):
            for j in range(i + 1, len(trajs)):
                _, pair = grad_hess_collision(trajs[i], trajs[j], t_coll, coll_tau, pair_beta)
                gh.embed_pair_hess(H, pair, ns, i, j, weights[4])
    if weights[5] > 0.0 and attraction_constraints:
        n_t = int(attr_n_t if attr_n_t is not None else t.numel())
        for item in attraction_constraints:
            ids, t0, t1 = gh.parse_attraction_item(item)
            if len(ids) < 2:
                continue
            ta = torch.linspace(float(t0), float(t1), n_t, dtype=t.dtype, device=t.device)
            for ii in range(len(ids)):
                for jj in range(ii + 1, len(ids)):
                    i, j = ids[ii], ids[jj]
                    _, pair = grad_hess_attraction(trajs[i], trajs[j], ta, attr_sigma, pair_beta)
                    gh.embed_pair_hess(H, pair, ns, i, j, weights[5])
    return H
