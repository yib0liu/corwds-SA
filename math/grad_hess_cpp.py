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
_S_LEN = np.linspace(0.0, 1.0, int(CONFIG.get("len_n_samples", 300)), dtype=np.float64)


def _args(cgs, cds, p_stars_xy, k_sp, k_tmp, duration, reparam, kw) -> dict:
    """Shared scalar/array args for *_full and *_free, from raw flat arrays."""
    attrs = []
    for item in kw.get("attraction_constraints") or []:
        ids, t0, t1 = gh.parse_attraction_item(item)
        attrs.append((list(ids), float(t0), float(t1), int(kw["attr_n_t"])))
    return dict(
        cgs=list(cgs), cds=list(cds),
        k_sp=int(k_sp), k_tmp=int(k_tmp), duration=float(duration), reparam=str(reparam),
        p_stars_xy=p_stars_xy,
        t_nodes=np.asarray(kw["t"], dtype=np.float64),
        s_len=_S_LEN,
        wall_n_samples=int(CONFIG.get("wall_n_samples", 300)),
        d_wall=float(kw["d_wall"]), wall_x0=float(kw["wall_x0"]),
        v_min=float(kw["v_min"]), v_max=float(kw["v_max"]), vel_beta=float(kw["vel_beta"]),
        eps=float(kw.get("eps", 1e-12)),
        t_coll=np.asarray(kw["t_coll"], dtype=np.float64),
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


def p_stars_xy(p_stars) -> np.ndarray:
    """Flat [x0,y0,x1,y1,...] from a list of p_star tensors (cache this; it is static)."""
    return np.concatenate(
        [np.asarray(p.detach().cpu(), dtype=np.float64).reshape(-1)[:2] for p in p_stars]
    )


def _common_args(trajs, p_stars, kw):
    """Same args, but extracted from Trajectory objects (verify / non-hot paths)."""
    tr0 = trajs[0]
    k_sp = int(tr0.spatial.k)
    return _args(
        [_cg(tr) for tr in trajs], [_cd(tr) for tr in trajs], p_stars_xy(p_stars),
        k_sp, int(tr0.temporal.k) if tr0.reparam == "spline" else k_sp,
        float(tr0.duration), tr0.reparam, kw,
    )


def _invoke(fn, a, free_agents=None):
    """Positional call into the pybind entry points (legacy raw-SDF slots stay empty)."""
    args = [
        a["cgs"], a["cds"], a["k_sp"], a["k_tmp"], a["duration"], a["reparam"], a["p_stars_xy"],
        a["t_nodes"], a["s_len"],
        _EMPTY_2D, _EMPTY, _EMPTY, 0.0,
        a["d_wall"], a["wall_x0"], a["wall_n_samples"],
        a["v_min"], a["v_max"], a["vel_beta"], a["eps"],
        a["t_coll"], a["attrs"], a["coll_tau"], a["pair_beta"], a["attr_sigma"],
        a["weights"], a["cd_box_clog"], a["cd_box_x0"], a["coll_groups"], a["coll_clog"],
        0, _EMPTY, _EMPTY, _EMPTY, 3, 3,
        a["sdf_obj"],
    ]
    if free_agents is not None:
        args.append([int(i) for i in free_agents])
    return fn(*args)


def energy_full(trajs, p_stars, **kw) -> float:
    _require()
    return float(_invoke(_cpp.energy_full, _common_args(trajs, p_stars, kw)))


def ana_grad_full(trajs, p_stars, **kw) -> torch.Tensor:
    _require()
    g = _invoke(_cpp.grad_full, _common_args(trajs, p_stars, kw))
    return torch.as_tensor(g, dtype=trajs[0].cg.dtype, device=trajs[0].cg.device)


def ana_hess_full(trajs, p_stars, **kw) -> torch.Tensor:
    _require()
    H = _invoke(_cpp.hess_full, _common_args(trajs, p_stars, kw))
    return torch.as_tensor(H, dtype=trajs[0].cg.dtype, device=trajs[0].cg.device)


def energy_free(trajs, p_stars, free_agents, **kw) -> float:
    """Energy over free-relevant terms only (= energy_full up to frozen constants)."""
    _require()
    return float(_invoke(_cpp.energy_free, _common_args(trajs, p_stars, kw), free_agents))


def ana_grad_free(trajs, p_stars, free_agents, **kw) -> torch.Tensor:
    """Gradient packed over free_agents only (frozen trajs still coll/attr partners)."""
    _require()
    g = _invoke(_cpp.grad_free, _common_args(trajs, p_stars, kw), free_agents)
    return torch.as_tensor(g, dtype=trajs[0].cg.dtype, device=trajs[0].cg.device)


def ana_hess_free(trajs, p_stars, free_agents, **kw) -> torch.Tensor:
    """Dense Hessian over free_agents only (row-major n_free×n_free)."""
    _require()
    H = _invoke(_cpp.hess_free, _common_args(trajs, p_stars, kw), free_agents)
    return torch.as_tensor(H, dtype=trajs[0].cg.dtype, device=trajs[0].cg.device)


# Flat-array entry points: same C++ calls, but skip building/parsing Trajectory objects.
# `pxy` comes from p_stars_xy(); k_sp/k_tmp/duration/reparam are static per problem.

def energy_free_flat(cgs, cds, pxy, free_agents, *, k_sp, k_tmp, duration, reparam, **kw) -> float:
    _require()
    a = _args(cgs, cds, pxy, k_sp, k_tmp, duration, reparam, kw)
    return float(_invoke(_cpp.energy_free, a, free_agents))


def grad_free_flat(cgs, cds, pxy, free_agents, *, k_sp, k_tmp, duration, reparam, **kw) -> np.ndarray:
    _require()
    a = _args(cgs, cds, pxy, k_sp, k_tmp, duration, reparam, kw)
    return np.asarray(_invoke(_cpp.grad_free, a, free_agents), dtype=np.float64)


def hess_free_flat(cgs, cds, pxy, free_agents, *, k_sp, k_tmp, duration, reparam, **kw) -> np.ndarray:
    _require()
    a = _args(cgs, cds, pxy, k_sp, k_tmp, duration, reparam, kw)
    return np.asarray(_invoke(_cpp.hess_free, a, free_agents), dtype=np.float64)


def hess_free_coo_flat(cgs, cds, pxy, free_agents, *, k_sp, k_tmp, duration, reparam, **kw):
    """Hessian over free agents as COO triplets -> (rows, cols, vals, n_free).

    Duplicates are kept (the local blocks overlap); scipy sums them in coo->csc.
    Exact zeros are already dropped in C++, so nothing O(n_free²) is materialised.
    """
    _require()
    a = _args(cgs, cds, pxy, k_sp, k_tmp, duration, reparam, kw)
    rows, cols, vals, n = _invoke(_cpp.hess_free_coo, a, free_agents)
    return rows, cols, vals, int(n)


def max_step_size_wall(trajs0, trajs1, sdf, *, dist_tol: float = 1e-5, num_checks: int = 5,
                       num_iters: int = 20) -> float:
    """CCD step limit along spatial cg interpolant (same logic as optimizer.max_step_size)."""
    _require()
    return float(
        _cpp.max_step_size_wall(
            [_cg(tr) for tr in trajs0],
            [_cg(tr) for tr in trajs1],
            int(trajs0[0].spatial.k),
            _EMPTY_2D, _EMPTY, _EMPTY, 0.0, int(CONFIG.get("wall_n_samples", 300)),
            float(dist_tol), int(num_checks), int(num_iters),
            0, _EMPTY, _EMPTY, _EMPTY, 3, 3,
            _sdf_handle(sdf),
        )
    )


def max_step_size_ccd(cgs0, cds0, cgs1, cds1, sdf, *, k_sp: int, k_tmp: int, duration: float,
                      reparam: str, t_coll, free_agents, do_coll: bool, dist_tol: float = 1e-5,
                      num_checks: int = 5, num_iters: int = 20) -> float:
    """Wall + collision CCD in one C++ halving search; takes flat cg/cd arrays.

    Only `free_agents` move (wall on them, collision on pairs touching them); frozen
    p(t_coll) is evaluated once inside C++ and reused across the halving search.
    """
    _require()
    return float(
        _cpp.max_step_size_ccd(
            list(cgs0), list(cds0), list(cgs1), list(cds1),
            int(k_sp), int(k_tmp), float(duration), str(reparam),
            np.asarray(t_coll, dtype=np.float64),
            [int(a) for a in free_agents], bool(do_coll),
            int(CONFIG.get("wall_n_samples", 300)),
            float(dist_tol), int(num_checks), int(num_iters),
            _sdf_handle(sdf),
        )
    )
