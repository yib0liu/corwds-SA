"""C++ backend: energy_full / ana_grad_full / ana_hess_full only (like optimizer uses)."""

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


def _require() -> None:
    if _cpp is None:
        raise ImportError(
            "trajopt_grad_hess not built. Run: cd math/cpp && bash build.sh"
        ) from _IMPORT_ERR


def _cg(tr: Trajectory) -> np.ndarray:
    return tr.cg.detach().cpu().numpy().reshape(-1).astype(np.float64)


def _cd(tr: Trajectory) -> np.ndarray:
    return tr.cd.detach().cpu().numpy().reshape(-1).astype(np.float64)


def _sdf_args(sdf) -> dict:
    wall_n = int(CONFIG.get("wall_n_samples", 300))
    empty = np.zeros(0, dtype=np.float64)
    if hasattr(sdf, "vertex"):
        return dict(
            vertex=np.ascontiguousarray(sdf.vertex, dtype=np.float64),
            xs=np.ascontiguousarray(sdf.xs, dtype=np.float64),
            ys=np.ascontiguousarray(sdf.ys, dtype=np.float64),
            world_size=float(sdf.world_size), wall_n_samples=wall_n, sdf_mode=0,
            tx=empty, ty=empty, coeffs=empty, kx=3, ky=3,
        )
    if hasattr(sdf, "spl"):
        tx, ty = sdf.spl.get_knots()
        return dict(
            vertex=np.zeros((1, 1), dtype=np.float64),
            xs=np.ascontiguousarray(sdf.xs, dtype=np.float64),
            ys=np.ascontiguousarray(sdf.ys, dtype=np.float64),
            world_size=float(sdf.world_size), wall_n_samples=wall_n, sdf_mode=1,
            tx=np.ascontiguousarray(tx, dtype=np.float64),
            ty=np.ascontiguousarray(ty, dtype=np.float64),
            coeffs=np.ascontiguousarray(sdf.spl.get_coeffs(), dtype=np.float64),
            kx=3, ky=3,
        )
    raise NotImplementedError(f"unsupported SDF for C++: {type(sdf)!r}")


def _call_full(fn, trajs, p_stars, kw):
    a = _sdf_args(kw["sdf"])
    tr0 = trajs[0]
    k_sp = int(tr0.spatial.k)
    k_tmp = int(tr0.temporal.k) if tr0.reparam == "spline" else k_sp
    pxy = np.concatenate([np.asarray(p.detach().cpu(), dtype=np.float64).reshape(-1)[:2] for p in p_stars])
    s_len = np.linspace(0.0, 1.0, int(CONFIG.get("len_n_samples", 300)), dtype=np.float64)
    attrs = []
    for item in kw.get("attraction_constraints") or []:
        ids, t0, t1 = gh.parse_attraction_item(item)
        attrs.append((list(ids), float(t0), float(t1), int(kw["attr_n_t"])))
    coll_groups = kw["coll_groups"]
    return fn(
        [_cg(tr) for tr in trajs], [_cd(tr) for tr in trajs],
        k_sp, k_tmp, float(tr0.duration), tr0.reparam, pxy,
        kw["t"].detach().cpu().numpy().astype(np.float64), s_len,
        a["vertex"], a["xs"], a["ys"], a["world_size"],
        float(kw["d_wall"]), float(kw["wall_x0"]), a["wall_n_samples"],
        float(kw["v_min"]), float(kw["v_max"]), float(kw["vel_beta"]), float(kw.get("eps", 1e-12)),
        kw["t_coll"].detach().cpu().numpy().astype(np.float64), attrs,
        float(kw.get("coll_tau", 0.0)), float(kw.get("pair_beta", 0.0)), float(kw.get("attr_sigma", 0.0)),
        [float(w) for w in kw["weights"]],
        str(kw["cd_box_mode"]).lower() == "clog",
        float(kw["cd_box_x0"]),
        coll_groups,
        str(CONFIG.get("coll_mode", "softplus")).lower() == "clog",
        a["sdf_mode"], a["tx"], a["ty"], a["coeffs"], a["kx"], a["ky"],
    )


def energy_full(trajs, p_stars, **kw) -> float:
    _require()
    return float(_call_full(_cpp.energy_full, trajs, p_stars, kw))


def ana_grad_full(trajs, p_stars, **kw) -> torch.Tensor:
    _require()
    g = _call_full(_cpp.grad_full, trajs, p_stars, kw)
    return torch.as_tensor(g, dtype=trajs[0].cg.dtype, device=trajs[0].cg.device)


def ana_hess_full(trajs, p_stars, **kw) -> torch.Tensor:
    _require()
    H = _call_full(_cpp.hess_full, trajs, p_stars, kw)
    return torch.as_tensor(H, dtype=trajs[0].cg.dtype, device=trajs[0].cg.device)


def _call_free(fn, trajs, p_stars, free_agents, kw):
    """Like _call_full but for grad_free / hess_free (extra free_agents kw)."""
    a = _sdf_args(kw["sdf"])
    tr0 = trajs[0]
    k_sp = int(tr0.spatial.k)
    k_tmp = int(tr0.temporal.k) if tr0.reparam == "spline" else k_sp
    pxy = np.concatenate([np.asarray(p.detach().cpu(), dtype=np.float64).reshape(-1)[:2] for p in p_stars])
    s_len = np.linspace(0.0, 1.0, int(CONFIG.get("len_n_samples", 300)), dtype=np.float64)
    attrs = []
    for item in kw.get("attraction_constraints") or []:
        ids, t0, t1 = gh.parse_attraction_item(item)
        attrs.append((list(ids), float(t0), float(t1), int(kw["attr_n_t"])))
    return fn(
        [_cg(tr) for tr in trajs], [_cd(tr) for tr in trajs],
        k_sp, k_tmp, float(tr0.duration), tr0.reparam, pxy,
        kw["t"].detach().cpu().numpy().astype(np.float64), s_len,
        a["vertex"], a["xs"], a["ys"], a["world_size"],
        float(kw["d_wall"]), float(kw["wall_x0"]), a["wall_n_samples"],
        float(kw["v_min"]), float(kw["v_max"]), float(kw["vel_beta"]), float(kw.get("eps", 1e-12)),
        kw["t_coll"].detach().cpu().numpy().astype(np.float64), attrs,
        float(kw.get("coll_tau", 0.0)), float(kw.get("pair_beta", 0.0)), float(kw.get("attr_sigma", 0.0)),
        [float(w) for w in kw["weights"]],
        str(kw["cd_box_mode"]).lower() == "clog",
        float(kw["cd_box_x0"]),
        kw["coll_groups"],
        str(CONFIG.get("coll_mode", "softplus")).lower() == "clog",
        a["sdf_mode"], a["tx"], a["ty"], a["coeffs"], a["kx"], a["ky"],
        [int(a) for a in free_agents],
    )


def energy_free(trajs, p_stars, free_agents, **kw) -> float:
    """Energy over free-relevant terms only (= energy_full up to frozen constants)."""
    _require()
    return float(_call_free(_cpp.energy_free, trajs, p_stars, free_agents, kw))


def ana_grad_free(trajs, p_stars, free_agents, **kw) -> torch.Tensor:
    """Gradient packed over free_agents only (frozen trajs still coll/attr partners)."""
    _require()
    g = _call_free(_cpp.grad_free, trajs, p_stars, free_agents, kw)
    return torch.as_tensor(g, dtype=trajs[0].cg.dtype, device=trajs[0].cg.device)


def ana_hess_free(trajs, p_stars, free_agents, **kw) -> torch.Tensor:
    """Dense Hessian over free_agents only (row-major n_free×n_free)."""
    _require()
    H = _call_free(_cpp.hess_free, trajs, p_stars, free_agents, kw)
    return torch.as_tensor(H, dtype=trajs[0].cg.dtype, device=trajs[0].cg.device)


def max_step_size_wall(trajs0, trajs1, sdf, *, dist_tol: float = 1e-5, num_checks: int = 5,
                       num_iters: int = 20) -> float:
    """CCD step limit along spatial cg interpolant (same logic as optimizer.max_step_size)."""
    _require()
    a = _sdf_args(sdf)
    k_sp = int(trajs0[0].spatial.k)
    return float(
        _cpp.max_step_size_wall(
            [_cg(tr) for tr in trajs0],
            [_cg(tr) for tr in trajs1],
            k_sp,
            a["vertex"], a["xs"], a["ys"], a["world_size"], a["wall_n_samples"],
            float(dist_tol), int(num_checks), int(num_iters),
            a["sdf_mode"], a["tx"], a["ty"], a["coeffs"], a["kx"], a["ky"],
        )
    )


energy_full_multi = energy_full  # back-compat
