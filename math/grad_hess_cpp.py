"""C++ backend for the energy / gradient / Hessian and the Newton CCD step limit.

Two entry styles for the same C++ functions:
  *_full / *_free      take Trajectory objects (verification and non-hot paths);
  *_free_flat          take the flat cg/cd arrays directly (the optimizer's hot path).
"""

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
    empty = np.zeros(0, dtype=np.float64)
    if hasattr(sdf, "vertex"):
        return dict(
            vertex=np.ascontiguousarray(sdf.vertex, dtype=np.float64),
            xs=np.ascontiguousarray(sdf.xs, dtype=np.float64),
            ys=np.ascontiguousarray(sdf.ys, dtype=np.float64),
            world_size=float(sdf.world_size), sdf_mode=0,
            tx=empty, ty=empty, coeffs=empty, kx=3, ky=3,
        )
    if hasattr(sdf, "spl"):
        tx, ty = sdf.spl.get_knots()
        return dict(
            vertex=np.zeros((1, 1), dtype=np.float64),
            xs=np.ascontiguousarray(sdf.xs, dtype=np.float64),
            ys=np.ascontiguousarray(sdf.ys, dtype=np.float64),
            world_size=float(sdf.world_size), sdf_mode=1,
            tx=np.ascontiguousarray(tx, dtype=np.float64),
            ty=np.ascontiguousarray(ty, dtype=np.float64),
            coeffs=np.ascontiguousarray(sdf.spl.get_coeffs(), dtype=np.float64),
            kx=3, ky=3,
        )
    raise NotImplementedError(f"unsupported SDF for C++: {type(sdf)!r}")


def _sdf_handle(sdf):
    """Persistent C++ GridSDF for `sdf`, built once and cached on the object.

    Every C++ entry point takes this handle, so the grid / spline coefficients are never
    re-copied per call. Falls back to a per-call rebuild if the object rejects attributes.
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


_S_LEN = np.linspace(0.0, 1.0, int(CONFIG.get("len_n_samples", 300)), dtype=np.float64)
_WALL_N = int(CONFIG.get("wall_n_samples", 300))


def rebuild_sample_cache() -> None:
    """Rebuild the module-level quadratures after CONFIG has changed.

    They are built at import time, so a `--config` override applied later would leave the
    energy integrating on the old node counts while `config.yml` (and the docs, and
    `diag_effective_config`) said otherwise -- config and objective would disagree. Call this
    right after any post-import CONFIG mutation.
    """
    global _S_LEN, _WALL_N
    _S_LEN = np.linspace(0.0, 1.0, int(CONFIG.get("len_n_samples", 300)), dtype=np.float64)
    _WALL_N = int(CONFIG.get("wall_n_samples", 300))


def _call(fn, cgs, cds, pxy, k_sp, k_tmp, duration, reparam, kw, free_agents=None,
          pos_cache=None):
    """Positional call into a pybind entry point; the arg order is fixed by ENTRY_ARGS."""
    _require()
    # B2/B1: candidate parameters travel as process-wide values, not positional arguments.
    _cpp.set_mono_delta(float(CONFIG.get("mono_delta", 0.0)))
    _cpp.set_vel_b1(str(CONFIG.get("vel_model", "box")).lower() == "squared",
                    float(CONFIG.get("vel_beta_v", 100.0)))
    attrs = [
        (list(ids), float(t0), float(t1), int(kw["attr_n_t"]))
        for ids, t0, t1 in (gh.parse_attraction_item(it) for it in kw.get("attraction_constraints") or [])
    ]
    args = [
        list(cgs), list(cds), int(k_sp), int(k_tmp), float(duration), str(reparam), pxy,
        np.asarray(kw["t"], dtype=np.float64), _S_LEN,
        float(kw["d_wall"]), float(kw["wall_x0"]), _WALL_N,
        float(kw["v_min"]), float(kw["v_max"]), float(kw["vel_beta"]), float(kw.get("eps", 1e-12)),
        np.asarray(kw["t_coll"], dtype=np.float64), attrs,
        float(kw.get("coll_tau", 0.0)), float(kw.get("pair_beta", 0.0)), float(kw.get("attr_sigma", 0.0)),
        [float(w) for w in kw["weights"]],
        str(kw["cd_box_mode"]).lower() == "clog", float(kw["cd_box_x0"]), kw["coll_groups"],
        float(CONFIG.get("coll_x0", kw["wall_x0"])),
        # xdot-mono active-set tolerance. Sourced from gh._mono_xdot_eps() so Python and C++
        # literally share one value (CONFIG cd_mono_xdot_eps). Monotonicity is always the ẋ-based
        # penalty (softplus / c2hinge forms were removed) -- no mode switch remains.
        gh._mono_xdot_eps(),
        _sdf_handle(kw["sdf"]),
    ]
    if free_agents is not None:
        args += [[int(i) for i in free_agents], pos_cache]
    return fn(*args)


def make_pos_cache(cgs, cds, *, k_sp, k_tmp, duration, reparam, t_coll):
    """Frozen-agent p(t_coll) for one Problem; the *_free calls only redo the free rows."""
    _require()
    return _cpp.make_pos_cache(
        list(cgs), list(cds), int(k_sp), int(k_tmp), float(duration), str(reparam),
        np.asarray(t_coll, dtype=np.float64),
    )


def p_stars_xy(p_stars) -> np.ndarray:
    """Flat [x0,y0,x1,y1,...] from a list of p_star tensors (cache it; it is static)."""
    return np.concatenate(
        [np.asarray(p.detach().cpu(), dtype=np.float64).reshape(-1)[:2] for p in p_stars]
    )


def _call_trajs(fn, trajs, p_stars, kw, free_agents=None):
    """Same call, with cg/cd/k/duration extracted from Trajectory objects."""
    tr0 = trajs[0]
    k_sp = int(tr0.spatial.k)
    return _call(
        fn, [_cg(tr) for tr in trajs], [_cd(tr) for tr in trajs], p_stars_xy(p_stars),
        k_sp, int(tr0.temporal.k) if tr0.reparam == "spline" else k_sp,
        float(tr0.duration), tr0.reparam, kw, free_agents,
    )


def _as_torch(v, trajs):
    return torch.as_tensor(v, dtype=trajs[0].cg.dtype, device=trajs[0].cg.device)


def energy_full(trajs, p_stars, **kw) -> float:
    return float(_call_trajs(_cpp.energy_full, trajs, p_stars, kw))


def ana_grad_full(trajs, p_stars, **kw) -> torch.Tensor:
    return _as_torch(_call_trajs(_cpp.grad_full, trajs, p_stars, kw), trajs)


def ana_hess_full(trajs, p_stars, **kw) -> torch.Tensor:
    return _as_torch(_call_trajs(_cpp.hess_full, trajs, p_stars, kw), trajs)


def energy_free(trajs, p_stars, free_agents, **kw) -> float:
    """Energy over free-relevant terms only (= energy_full up to frozen constants)."""
    return float(_call_trajs(_cpp.energy_free, trajs, p_stars, kw, free_agents))


def ana_grad_free(trajs, p_stars, free_agents, **kw) -> torch.Tensor:
    """Gradient packed over free_agents only (frozen trajs still coll/attr partners)."""
    return _as_torch(_call_trajs(_cpp.grad_free, trajs, p_stars, kw, free_agents), trajs)


def ana_hess_free(trajs, p_stars, free_agents, **kw) -> torch.Tensor:
    """Dense Hessian over free_agents only; the reference for the COO path below."""
    return _as_torch(_call_trajs(_cpp.hess_free, trajs, p_stars, kw, free_agents), trajs)


# Flat-array entry points: same C++ calls, but no Trajectory objects are built or parsed.
# `pxy` comes from p_stars_xy(); k_sp / k_tmp / duration / reparam are static per problem.

def energy_free_flat(cgs, cds, pxy, free_agents, *, k_sp, k_tmp, duration, reparam,
                     pos_cache=None, **kw) -> float:
    return float(_call(_cpp.energy_free, cgs, cds, pxy, k_sp, k_tmp, duration, reparam, kw,
                       free_agents, pos_cache))


def grad_free_flat(cgs, cds, pxy, free_agents, *, k_sp, k_tmp, duration, reparam,
                   pos_cache=None, **kw) -> np.ndarray:
    return _call(_cpp.grad_free, cgs, cds, pxy, k_sp, k_tmp, duration, reparam, kw,
                 free_agents, pos_cache)


def hess_free_flat(cgs, cds, pxy, free_agents, *, k_sp, k_tmp, duration, reparam,
                   pos_cache=None, **kw) -> np.ndarray:
    """Dense n_free×n_free; kept as the reference for checks/test_free_entrypoints.py."""
    return _call(_cpp.hess_free, cgs, cds, pxy, k_sp, k_tmp, duration, reparam, kw,
                 free_agents, pos_cache)


def hess_free_coo_flat(cgs, cds, pxy, free_agents, *, k_sp, k_tmp, duration, reparam,
                       pos_cache=None, **kw):
    """Hessian over free agents as COO triplets -> (rows, cols, vals, n_free).

    Duplicates are kept (the local blocks overlap); scipy sums them in coo->csc. Exact
    zeros are already dropped in C++, so nothing O(n_free²) is ever materialised.
    """
    rows, cols, vals, n = _call(
        _cpp.hess_free_coo, cgs, cds, pxy, k_sp, k_tmp, duration, reparam, kw, free_agents, pos_cache
    )
    return rows, cols, vals, int(n)


def max_step_size_wall(trajs0, trajs1, sdf, *, dist_tol: float = 1e-5, num_checks: int = 5,
                       num_iters: int = 20) -> float:
    """CCD step limit along the spatial cg interpolant (wall only; optimizer/optimizer4)."""
    _require()
    return float(
        _cpp.max_step_size_wall(
            [_cg(tr) for tr in trajs0], [_cg(tr) for tr in trajs1],
            int(trajs0[0].spatial.k), _WALL_N,
            float(dist_tol), int(num_checks), int(num_iters), _sdf_handle(sdf),
        )
    )


def max_step_size_ccd(cgs0, cds0, cgs1, cds1, sdf, *, k_sp: int, k_tmp: int, duration: float,
                      reparam: str, t_coll, free_agents, do_coll: bool, coll_tau: float = 0.0,
                      d_wall: float = 0.0, dist_tol: float = 1e-5,
                      num_checks: int = 5, num_iters: int = 20, prune: bool = True,
                      alpha0: float = 1.0, pos_cache=None) -> float:
    """Wall + collision CCD in one C++ halving search; takes flat cg/cd arrays.

    Only `free_agents` move (wall on them, collision on pairs touching them); frozen
    p(t_coll) is evaluated once inside C++ and reused across the halving search.

    The hit test is the barrier's own feasible boundary -- contact at d = 2*coll_tau for a
    pair and sdf = d_wall for the wall -- with a "no worse" waiver so that a pair already
    inside the dead zone only vetoes steps that shrink its gap. `dist_tol` is a small
    safety margin *above* contact (it must stay far below coll_x0 / wall_x0), not the
    contact distance itself. Passing coll_tau=d_wall=0 recovers the legacy behaviour,
    which is what the equivalence checks use as a baseline. `prune` toggles a conservative
    filter that cannot change the returned alpha.

    `alpha0` seeds the halving search; the caller uses it to fold in barriers this routine
    does not model (the clog box on c_d, whose feasible alpha set is a closed-form interval
    containing 0, so seeding is exact rather than an approximation).
    """
    _require()
    return float(
        _cpp.max_step_size_ccd(
            list(cgs0), list(cds0), list(cgs1), list(cds1),
            int(k_sp), int(k_tmp), float(duration), str(reparam),
            np.asarray(t_coll, dtype=np.float64),
            [int(a) for a in free_agents], bool(do_coll),
            float(coll_tau), float(d_wall), _WALL_N,
            float(dist_tol), int(num_checks), int(num_iters), bool(prune), float(alpha0),
            _sdf_handle(sdf), pos_cache,
        )
    )
