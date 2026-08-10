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


def _sdf_handle(sdf):
    """Persistent C++ GridSDF for `sdf`, built once and cached on the object.

    Avoids re-copying the whole SDF grid / spline coeffs on every energy/grad/hess
    call. Falls back to per-call rebuild if the object rejects attributes.
    """
    h = getattr(sdf, "_cpp_sdf_handle", None)
    if h is not None:
        return h
    a = _sdf_args(sdf)
    h = _cpp.make_grid_sdf(
        a["vertex"], a["xs"], a["ys"], a["world_size"], a["sdf_mode"],
        a["tx"], a["ty"], a["coeffs"], a["kx"], a["ky"],
    )
    try:
        sdf._cpp_sdf_handle = h
    except AttributeError:
        pass
    return h


_EMPTY = np.zeros(0, dtype=np.float64)
_EMPTY_2D = np.zeros((1, 1), dtype=np.float64)
_S_LEN_CACHE: dict[int, np.ndarray] = {}


def _s_len() -> np.ndarray:
    """Cached linspace(0,1,len_n_samples) — identical on every call."""
    n = int(CONFIG.get("len_n_samples", 300))
    out = _S_LEN_CACHE.get(n)
    if out is None:
        out = np.linspace(0.0, 1.0, n, dtype=np.float64)
        _S_LEN_CACHE[n] = out
    return out


def _common_args(trajs, p_stars, kw):
    """Shared scalar/array args for *_full and *_free (no SDF payload copies)."""
    tr0 = trajs[0]
    k_sp = int(tr0.spatial.k)
    k_tmp = int(tr0.temporal.k) if tr0.reparam == "spline" else k_sp
    pxy = np.concatenate([np.asarray(p.detach().cpu(), dtype=np.float64).reshape(-1)[:2] for p in p_stars])
    attrs = []
    for item in kw.get("attraction_constraints") or []:
        ids, t0, t1 = gh.parse_attraction_item(item)
        attrs.append((list(ids), float(t0), float(t1), int(kw["attr_n_t"])))
    return dict(
        cgs=[_cg(tr) for tr in trajs], cds=[_cd(tr) for tr in trajs],
        k_sp=k_sp, k_tmp=k_tmp, duration=float(tr0.duration), reparam=tr0.reparam,
        p_stars_xy=pxy,
        t_nodes=np.asarray(kw["t"].detach().cpu(), dtype=np.float64),
        s_len=_s_len(),
        wall_n_samples=int(CONFIG.get("wall_n_samples", 300)),
        d_wall=float(kw["d_wall"]), wall_x0=float(kw["wall_x0"]),
        v_min=float(kw["v_min"]), v_max=float(kw["v_max"]), vel_beta=float(kw["vel_beta"]),
        eps=float(kw.get("eps", 1e-12)),
        t_coll=np.asarray(kw["t_coll"].detach().cpu(), dtype=np.float64),
        attrs=attrs,
        coll_tau=float(kw.get("coll_tau", 0.0)), pair_beta=float(kw.get("pair_beta", 0.0)),
        attr_sigma=float(kw.get("attr_sigma", 0.0)),
        weights=[float(w) for w in kw["weights"]],
        cd_box_clog=str(kw["cd_box_mode"]).lower() == "clog",
        cd_box_x0=float(kw["cd_box_x0"]),
        coll_groups=kw["coll_groups"],
        coll_clog=str(CONFIG.get("coll_mode", "softplus")).lower() == "clog",
        sdf_obj=_sdf_handle(kw["sdf"]),
    )


def _call_full(fn, trajs, p_stars, kw):
    a = _common_args(trajs, p_stars, kw)
    return fn(
        a["cgs"], a["cds"], a["k_sp"], a["k_tmp"], a["duration"], a["reparam"], a["p_stars_xy"],
        a["t_nodes"], a["s_len"],
        _EMPTY_2D, _EMPTY, _EMPTY, 0.0,
        a["d_wall"], a["wall_x0"], a["wall_n_samples"],
        a["v_min"], a["v_max"], a["vel_beta"], a["eps"],
        a["t_coll"], a["attrs"], a["coll_tau"], a["pair_beta"], a["attr_sigma"],
        a["weights"], a["cd_box_clog"], a["cd_box_x0"], a["coll_groups"], a["coll_clog"],
        0, _EMPTY, _EMPTY, _EMPTY, 3, 3,
        a["sdf_obj"],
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
    a = _common_args(trajs, p_stars, kw)
    return fn(
        a["cgs"], a["cds"], a["k_sp"], a["k_tmp"], a["duration"], a["reparam"], a["p_stars_xy"],
        a["t_nodes"], a["s_len"],
        _EMPTY_2D, _EMPTY, _EMPTY, 0.0,
        a["d_wall"], a["wall_x0"], a["wall_n_samples"],
        a["v_min"], a["v_max"], a["vel_beta"], a["eps"],
        a["t_coll"], a["attrs"], a["coll_tau"], a["pair_beta"], a["attr_sigma"],
        a["weights"], a["cd_box_clog"], a["cd_box_x0"], a["coll_groups"], a["coll_clog"],
        0, _EMPTY, _EMPTY, _EMPTY, 3, 3,
        a["sdf_obj"],
        [int(i) for i in free_agents],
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
    k_sp = int(trajs0[0].spatial.k)
    return float(
        _cpp.max_step_size_wall(
            [_cg(tr) for tr in trajs0],
            [_cg(tr) for tr in trajs1],
            k_sp,
            _EMPTY_2D, _EMPTY, _EMPTY, 0.0, int(CONFIG.get("wall_n_samples", 300)),
            float(dist_tol), int(num_checks), int(num_iters),
            0, _EMPTY, _EMPTY, _EMPTY, 3, 3,
            _sdf_handle(sdf),
        )
    )


energy_full_multi = energy_full  # back-compat
