"""Newton step loss history: record per-term E / grad norms and plot curves."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import re

import numpy as np
import torch

import grad_hess as gh
from trajectory import make_trajectory
from utils import pack_batch, unpack_batch, unpack_batch_np
from viz import require_plt

if TYPE_CHECKING:
    from trajectory import Trajectory


LOSS_TERM_NAMES = ("vel", "len", "tgt", "wall", "coll", "attr")

# Per-loss-term decomposition for the value/grad/hessian change-plots. Each entry maps a
# display name to the C++ weight indices it owns (one-hot weights isolate that term). Order
# matches optimizer5 CONFIG["weights"] := [vel, len, tgt, wall, coll, attr, cd_box, cd_mono].
# cd_pen folds the two c_d penalties (box + mono) into one curve.
TERM_LOG_TERMS = (
    ("vel", (0,)),
    ("len", (1,)),
    ("tgt", (2,)),
    ("wall", (3,)),
    ("coll", (4,)),
    ("attr", (5,)),
    ("cd_pen", (6, 7)),
)


def new_term_history() -> dict[str, list[float]]:
    """Per-loss-term value / grad / Hessian, appended once per Newton step.

    For every term we record the full quantity plus its **c_g / c_d block split**:
      val_<t>            weighted energy contribution
      grad_<t>           full gradient norm over free DOFs
      grad_cg_<t>        gradient norm on the c_g block only
      grad_cd_<t>        gradient norm on the c_d block only
      hess_<t>           full Hessian Frobenius norm
      hess_cg_<t>        Hessian Frobenius norm, c_g x c_g block only
      hess_cd_<t>        Hessian Frobenius norm, c_d x c_d block only
    The three ``loss_terms_*.png`` figures plot these per-term (one line per loss term), with
    the c_g block on the left-bottom panel and the c_d block on the right-bottom panel.

    We also record the **TOTAL** objective (all weights) once per step — tot_e / tot_g /
    tot_g_cg / tot_g_cd / tot_h / tot_h_cg / tot_h_cd — drawn bold-black on every panel so the
    per-term curves can be compared against the full objective. This mirrors the
    ``loss_curves.png`` / ``loss_curves_all.png`` style (total bold, per-term coloured).
    """
    h: dict[str, list[float]] = {"step": []}
    for k in ("tot_e", "tot_g", "tot_g_cg", "tot_g_cd",
              "tot_h", "tot_h_cg", "tot_h_cd"):
        h[k] = []
    for name, _ in TERM_LOG_TERMS:
        h[f"val_{name}"] = []
        h[f"grad_{name}"] = []
        h[f"grad_cg_{name}"] = []
        h[f"grad_cd_{name}"] = []
        h[f"hess_{name}"] = []
        h[f"hess_cg_{name}"] = []
        h[f"hess_cd_{name}"] = []
    return h


def new_history() -> dict[str, list[float]]:
    return {
        "total": [], "grad_norm": [], "grad_norm_cg": [], "grad_norm_cd": [],
        "total_vel": [], "grad_norm_vel": [], "grad_norm_cg_vel": [], "grad_norm_cd_vel": [],
        "total_len": [], "grad_norm_len": [], "grad_norm_cg_len": [], "grad_norm_cd_len": [],
        "total_tgt": [], "grad_norm_tgt": [], "grad_norm_cg_tgt": [], "grad_norm_cd_tgt": [],
        "total_wall": [], "grad_norm_wall": [], "grad_norm_cg_wall": [], "grad_norm_cd_wall": [],
        "total_coll": [], "grad_norm_coll": [], "grad_norm_cg_coll": [], "grad_norm_cd_coll": [],
        "total_attr": [], "grad_norm_attr": [], "grad_norm_cg_attr": [], "grad_norm_cd_attr": [],
        "total_cd_pen": [], "grad_norm_cd_pen": [], "grad_norm_cg_cd_pen": [], "grad_norm_cd_cd_pen": [],
    }


PROFILE_NAMES = ("value", "gradient", "hessian", "max_step_size")


def new_profile() -> dict[str, list]:
    return {k: [0, 0.0] for k in PROFILE_NAMES}  # [calls, seconds]


def profile_tick(profile: dict[str, list], name: str, dt: float) -> None:
    profile[name][0] += 1
    profile[name][1] += dt


def print_profile(profile: dict[str, list], backend: str) -> None:
    print(f"\nProfile (backend={backend}):")
    total_t = total_n = 0
    for name in PROFILE_NAMES:
        n, t = profile[name]
        total_n += n
        total_t += t
        avg = t / n if n else 0.0
        print(f"  {name:10s}  calls={n:4d}  total={t:6.3f}s  avg={avg:.4f}s")
    print(f"  {'sum':10s}  calls={total_n:4d}  total={total_t:6.3f}s")


class LossLogProblem(Protocol):
    backend: str
    loss_history: dict[str, list[float]]
    weights: list[float]
    n_cgs: list[int]
    n_cds: list[int]
    _x_full: np.ndarray
    _mask: np.ndarray
    t: torch.Tensor
    s: torch.Tensor
    p_stars: list[torch.Tensor]
    sdf: gh.AnalyticSDF
    d_wall: float
    wall_x0: float
    cd_box_mode: str
    cd_box_x0: float
    v_min: float
    v_max: float
    vel_beta: float
    t_coll: torch.Tensor
    t_attr: torch.Tensor
    attraction_constraints: list
    attr_n_t: int
    coll_tau: float
    pair_beta: float
    attr_sigma: float

    def value(self, x) -> float: ...
    def gradient(self, x) -> np.ndarray: ...
    def unmask(self, x_free) -> np.ndarray: ...
    def _traj_from_flat(self, flat) -> list[Trajectory]: ...


def _agent_off(n_cgs: list[int], n_cds: list[int], i: int) -> int:
    return sum(n_cgs[:i] + n_cds[:i])


def _cg_cd_norms(g_full: np.ndarray, n_cgs: list[int], n_cds: list[int]) -> tuple[float, float]:
    cg_sq = cd_sq = 0.0
    for i, (n_cg, n_cd) in enumerate(zip(n_cgs, n_cds)):
        o = _agent_off(n_cgs, n_cds, i)
        cg_sq += float(np.dot(g_full[o : o + n_cg], g_full[o : o + n_cg]))
        cd_sq += float(np.dot(g_full[o + n_cg : o + n_cg + n_cd], g_full[o + n_cg : o + n_cg + n_cd]))
    return float(np.sqrt(cg_sq)), float(np.sqrt(cd_sq))


def _block_is_cg_full(problem: LossLogProblem) -> np.ndarray:
    """Boolean array over the FULL DOFs: True where the DOF belongs to a ``c_g`` control point.

    COO Hessian indices (hess_free_coo_flat) and the full gradient (ana_grad_full) are both
    expressed in this full-DOF ordering; the per-term history records the free-DOF subset via
    ``full_is_cg[problem._mask]``.
    """
    full_is_cg = np.zeros(problem._x_full.size, dtype=bool)
    for i, (n_cg, n_cd) in enumerate(zip(problem.n_cgs, problem.n_cds)):
        o = _agent_off(problem.n_cgs, problem.n_cds, i)
        full_is_cg[o : o + n_cg] = True
    return full_is_cg


def _term_grad(problem: LossLogProblem, autograd_fn, ana_fn, cpp_grad_fn=None) -> torch.Tensor:
    if problem.backend == "autograd":
        # auto_* rebuilds z.requires_grad; must run outside torch.no_grad()
        with torch.enable_grad():
            return autograd_fn()
    if problem.backend == "ana" or cpp_grad_fn is None:
        return ana_fn()
    return cpp_grad_fn()


def log_step(problem: LossLogProblem, x) -> None:
    """Cheap per-Newton-step total-energy / gradient logging.

    Only the aggregate (total energy + full gradient norm split into c_g / c_d blocks) is
    recorded here. The per-loss-term value / gradient / Hessian decomposition is produced
    separately by ``log_term_step`` (real C++ one-hot branch) and plotted as
    ``loss_terms_*.png`` — we deliberately do NOT duplicate it with the Python
    ``grad_hess.py`` branch.
    """
    h = problem.loss_history

    h["total"].append(float(problem.value(x)))

    g = problem.gradient(x)
    h["grad_norm"].append(float(np.linalg.norm(g)))
    g_full = np.zeros(problem._x_full.size)
    g_full[problem._mask] = g
    cg_n, cd_n = _cg_cd_norms(g_full, problem.n_cgs, problem.n_cds)
    h["grad_norm_cg"].append(cg_n)
    h["grad_norm_cd"].append(cd_n)


def plot_loss_curves(
    loss_history: dict[str, list[float]],
    save_path: Path,
    *,
    term: str = "total",
    log_y: bool = True,
) -> None:
    plt = require_plt()
    h = loss_history
    if term == "total":
        ekey, gkey, cgkey, cdkey = "total", "grad_norm", "grad_norm_cg", "grad_norm_cd"
    elif term == "cd_pen":
        ekey, gkey, cgkey, cdkey = (
            "total_cd_pen",
            "grad_norm_cd_pen",
            "grad_norm_cg_cd_pen",
            "grad_norm_cd_cd_pen",
        )
    else:
        ekey = f"total_{term}"
        gkey = f"grad_norm_{term}"
        cgkey = f"grad_norm_cg_{term}"
        cdkey = f"grad_norm_cd_{term}"
    if not h.get(ekey):
        print(f"  (no loss history for {save_path})")
        return

    fig = plt.figure(figsize=(16.0, 9.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1.0])

    ax_loss = fig.add_subplot(gs[0, :])
    ax_loss.plot(h[ekey], label=ekey, linewidth=1.8, color="C0")
    ax_loss.plot(h[gkey], label=gkey, color="k", linestyle="--", linewidth=0.9)
    ax_loss.set_ylabel("loss")
    ax_loss.set_title(f"E_{term} — Newton step history")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=9)
    if log_y:
        ax_loss.set_yscale("symlog", linthresh=1e-3)

    ax_cg = fig.add_subplot(gs[1, 0])
    ax_cg.plot(h[cgkey], color="C0", linewidth=1.6, label=r"$\|g_{c_g}\|$")
    ax_cg.set_title(r"grad $\|\cdot\|$ on $c_g$ block")
    ax_cg.set_xlabel("Newton step")
    ax_cg.set_ylabel(r"$\|g\|$")
    ax_cg.grid(True, alpha=0.3)
    if log_y:
        ax_cg.set_yscale("symlog", linthresh=1e-8)

    ax_cd = fig.add_subplot(gs[1, 1])
    ax_cd.plot(h[cdkey], color="C1", linewidth=1.6, label=r"$\|g_{c_d}\|$")
    ax_cd.set_title(r"grad $\|\cdot\|$ on $c_d$ block")
    ax_cd.set_xlabel("Newton step")
    ax_cd.set_ylabel(r"$\|g\|$")
    ax_cd.grid(True, alpha=0.3)
    if log_y:
        ax_cd.set_yscale("symlog", linthresh=1e-8)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {save_path.resolve()}")


def _active_loss_terms(loss_history: dict[str, list[float]], weights: list[float]) -> list[str]:
    """Ordered term names with non-empty history (weights > 0, plus cd_pen if logged)."""
    names: list[str] = ["total"]
    for i, name in enumerate(LOSS_TERM_NAMES):
        if weights[i] > 0.0 and loss_history.get(f"total_{name}"):
            names.append(name)
    if loss_history.get("total_cd_pen"):
        names.append("cd_pen")
    return names


def _term_keys(term: str) -> tuple[str, str, str, str]:
    if term == "total":
        return "total", "grad_norm", "grad_norm_cg", "grad_norm_cd"
    if term == "cd_pen":
        return (
            "total_cd_pen",
            "grad_norm_cd_pen",
            "grad_norm_cg_cd_pen",
            "grad_norm_cd_cd_pen",
        )
    return (
        f"total_{term}",
        f"grad_norm_{term}",
        f"grad_norm_cg_{term}",
        f"grad_norm_cd_{term}",
    )


def plot_loss_curves_overlay(
    loss_history: dict[str, list[float]],
    save_path: Path,
    weights: list[float],
    *,
    log_y: bool = True,
) -> None:
    """Same 3-panel layout as plot_loss_curves, all terms overlaid (shared y-scale)."""
    plt = require_plt()
    terms = _active_loss_terms(loss_history, weights)
    series = []
    for term in terms:
        ekey, gkey, cgkey, cdkey = _term_keys(term)
        if not loss_history.get(ekey):
            continue
        series.append((term, ekey, gkey, cgkey, cdkey))
    if not series:
        print(f"  (no loss history for {save_path})")
        return

    fig = plt.figure(figsize=(16.0, 9.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1.0])
    ax_loss = fig.add_subplot(gs[0, :])
    ax_cg = fig.add_subplot(gs[1, 0])
    ax_cd = fig.add_subplot(gs[1, 1])

    for i, (term, ekey, gkey, cgkey, cdkey) in enumerate(series):
        c = f"C{i % 10}"
        ax_loss.plot(loss_history[ekey], label=ekey, linewidth=1.8, color=c)
        ax_cg.plot(loss_history[cgkey], color=c, linewidth=1.0, label=term)
        ax_cd.plot(loss_history[cdkey], color=c, linewidth=1.0, label=term)

    ax_loss.set_ylabel("loss")
    ax_loss.set_title("E — all terms (shared scale)")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=8, ncol=2)
    if log_y:
        ax_loss.set_yscale("symlog", linthresh=1e-3)

    ax_cg.set_title(r"grad $\|\cdot\|$ on $c_g$ block")
    ax_cg.set_xlabel("Newton step")
    ax_cg.set_ylabel(r"$\|g\|$")
    ax_cg.grid(True, alpha=0.3)
    ax_cg.legend(fontsize=8, ncol=2)
    if log_y:
        ax_cg.set_yscale("symlog", linthresh=1e-8)

    ax_cd.set_title(r"grad $\|\cdot\|$ on $c_d$ block")
    ax_cd.set_xlabel("Newton step")
    ax_cd.set_ylabel(r"$\|g\|$")
    ax_cd.grid(True, alpha=0.3)
    ax_cd.legend(fontsize=8, ncol=2)
    if log_y:
        ax_cd.set_yscale("symlog", linthresh=1e-8)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {save_path.resolve()}")


def plot_loss_curve_set(
    out_dir: Path,
    loss_history: dict[str, list[float]],
    weights: list[float],
    *,
    log_y: bool = True,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_loss_curves(loss_history, out_dir / "loss_curves.png", term="total", log_y=log_y)
    for i, name in enumerate(LOSS_TERM_NAMES):
        if weights[i] > 0.0:
            plot_loss_curves(loss_history, out_dir / f"loss_curves_{name}.png", term=name, log_y=log_y)
    if loss_history.get("total_cd_pen"):
        plot_loss_curves(loss_history, out_dir / "loss_curves_cd_pen.png", term="cd_pen", log_y=log_y)
    plot_loss_curves_overlay(
        loss_history, out_dir / "loss_curves_all.png", weights, log_y=log_y,
    )


# --- per-loss-term value / gradient / hessian (real C++ branch, one-hot weights) ---

def _agent_quantities(g_full, rows, cols, vals, offs: list[int], n_cgs: list[int]):
    """Per-agent grad/Hessian norms by slicing the FULL-DOF grad vector and Hessian COO.

    Returns six lists (each length = n_agents) of scalar norms:
      g,  g_cg,  g_cd     gradient norm over all / c_g-only / c_d-only DOFs of the agent
      h,  h_cg,  h_cd     Hessian Frobenius norm over the diagonal block / c_g x c_g / c_d x c_d

    ``rows/cols/vals`` are the full-ordering Hessian COO triplets (same ordering as the full
    gradient); ``offs[i]..offs[i+1]`` is agent i's DOF range and ``n_cgs[i]`` its c_g count.
    """
    na = len(n_cgs)
    g, g_cg, g_cd = [], [], []
    h, h_cg, h_cd = [], [], []
    g_full = np.asarray(g_full, dtype=np.float64).reshape(-1)
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    vals = np.asarray(vals, dtype=np.float64)
    for i in range(na):
        a0, a1 = offs[i], offs[i + 1]
        n_cg = n_cgs[i]
        gi = g_full[a0:a1]
        g.append(float(np.linalg.norm(gi)))
        g_cg.append(float(np.linalg.norm(gi[:n_cg])))
        g_cd.append(float(np.linalg.norm(gi[n_cg:])))
        m = (rows >= a0) & (rows < a1) & (cols >= a0) & (cols < a1)
        rv = rows[m] - a0
        cv = cols[m] - a0
        vv = vals[m]
        h.append(float(np.sqrt(float(np.dot(vv, vv)))))
        cg_r = rv < n_cg
        cg_c = cv < n_cg
        h_cg.append(float(np.sqrt(float(np.dot(vv[cg_r & cg_c], vv[cg_r & cg_c])))))
        h_cd.append(float(np.sqrt(float(np.dot(vv[(~cg_r) & (~cg_c)], vv[(~cg_r) & (~cg_c)])))))
    return g, g_cg, g_cd, h, h_cg, h_cd


def log_term_step(problem: LossLogProblem, x) -> None:
    """Append each loss term's *weighted* value, full-gradient norm, and Hessian Frobenius norm.

    Uses the C++ backend directly: for each term we zero every weight except that term's own
    indices (keeping the real weight values), then call the real ``energy_full`` /
    ``grad_full`` / ``hess_free_coo``. This is the genuine C++ branch (no Python
    ``grad_hess.py`` substitute). The logged numbers are the term's contribution to the total
    objective: value = Σ w·E, grad = Σ w·∇E, hess = Σ w·H, so the three plots decompose
    E_total = Σ_term (value). Hessian magnitude is the Frobenius norm, computed from the COO
    triplets (sum of squares) so no dense n² matrix is ever materialised.

    Only runs when the problem backend is ``cpp``; the caller (Problem.post_step) invokes it
    only when ``log_steps`` is enabled, so the expensive per-step Hessian assembly costs
    nothing unless logging is turned on.
    """
    import grad_hess_cpp as ghc

    if not ghc.available():
        return
    trajs = problem._traj_from_flat(problem.unmask(x))
    base = problem._kw
    nw = len(problem.weights)
    mask = problem._mask
    h = problem.term_history
    meta = problem._meta
    fa = list(range(len(problem.n_cgs)))
    cgs, cds = unpack_batch_np(problem.unmask(x), problem.n_cgs, problem.n_cds)
    full_is_cg = _block_is_cg_full(problem)
    free_is_cg = full_is_cg[mask]

    # --- TOTAL objective (all weights), computed once per step ---
    # Bold-black reference series for every panel. One Hessian assembly with the real weights;
    # the per-term loop below reuses the same C++ one-hot trick for the individual terms.
    e_tot = float(ghc.energy_full(trajs, problem.p_stars, **base))
    g_tot = np.asarray(ghc.ana_grad_full(trajs, problem.p_stars, **base).detach().cpu()).reshape(-1)
    g_tot_free = g_tot[mask]
    g_tot_norm = float(np.linalg.norm(g_tot_free))
    g_tot_cg = float(np.linalg.norm(g_tot_free[free_is_cg]))
    g_tot_cd = float(np.linalg.norm(g_tot_free[~free_is_cg]))
    rows_t, cols_t, vals_t, _nt = ghc.hess_free_coo_flat(
        cgs, cds, problem._pxy, fa,
        k_sp=int(meta["k_sp"]), k_tmp=int(meta["k_tmp"]),
        duration=float(problem.duration), reparam=str(problem.reparam),
        pos_cache=None, **base,
    )
    is_r = full_is_cg[rows_t]
    is_c = full_is_cg[cols_t]
    h_tot_cg = vals_t[is_r & is_c]
    h_tot_cd = vals_t[(~is_r) & (~is_c)]
    h_tot = float(np.sqrt(float(np.dot(vals_t, vals_t))))
    h_tot_cg = float(np.sqrt(float(np.dot(h_tot_cg, h_tot_cg))))
    h_tot_cd = float(np.sqrt(float(np.dot(h_tot_cd, h_tot_cd))))
    h["tot_e"].append(e_tot)
    h["tot_g"].append(g_tot_norm)
    h["tot_g_cg"].append(g_tot_cg)
    h["tot_g_cd"].append(g_tot_cd)
    h["tot_h"].append(h_tot)
    h["tot_h_cg"].append(h_tot_cg)
    h["tot_h_cd"].append(h_tot_cd)

    # --- per-agent TOTAL breakdown (for the added loss_terms_agent*_*.png figures) ---
    # The total grad vector / full Hessian COO is sliced to each agent's DOF range. This is the
    # genuine per-agent total: agent i's share of ‖∇E‖ and of the diagonal Hessian block.
    _ag_g, _ag_gc, _ag_gd, _ag_h, _ag_hc, _ag_hd = _agent_quantities(
        g_tot, rows_t, cols_t, vals_t, problem._offs, problem.n_cgs)
    for _i in range(len(problem.n_cgs)):
        h.setdefault(f"ag{_i}_tot_g", []).append(_ag_g[_i])
        h.setdefault(f"ag{_i}_tot_g_cg", []).append(_ag_gc[_i])
        h.setdefault(f"ag{_i}_tot_g_cd", []).append(_ag_gd[_i])
        h.setdefault(f"ag{_i}_tot_h", []).append(_ag_h[_i])
        h.setdefault(f"ag{_i}_tot_h_cg", []).append(_ag_hc[_i])
        h.setdefault(f"ag{_i}_tot_h_cd", []).append(_ag_hd[_i])

    for name, idxs in TERM_LOG_TERMS:
        # Zero every weight except this term's own indices, but KEEP the real weight values.
        # `energy_full` computes Σ wᵢ·Eᵢ, so with this `w` we get the *weighted* contribution
        # of the term to the total objective: value = Σ w·E, grad = Σ w·∇E, hess = Σ w·H.
        # The three plots then decompose E_total = Σ_term (plotted value), regardless of the
        # configured weights (e.g. cd_pen correctly folds box+mono weighted contributions).
        w = [float(problem.weights[i]) if i in idxs else 0.0 for i in range(nw)]
        kw = dict(base)
        kw["weights"] = w
        e = ghc.energy_full(trajs, problem.p_stars, **kw)
        g = np.asarray(ghc.ana_grad_full(trajs, problem.p_stars, **kw).detach().cpu()).reshape(-1)
        g_free = g[mask]
        gnorm = float(np.linalg.norm(g_free))
        g_cg = float(np.linalg.norm(g_free[free_is_cg]))
        g_cd = float(np.linalg.norm(g_free[~free_is_cg]))
        rows, cols, vals, _n = ghc.hess_free_coo_flat(
            cgs, cds, problem._pxy, fa,
            k_sp=int(meta["k_sp"]), k_tmp=int(meta["k_tmp"]),
            duration=float(problem.duration), reparam=str(problem.reparam),
            pos_cache=None, **kw,
        )
        # rows/cols are in full-DOF ordering, so index with the full-space block mask.
        is_r_cg = full_is_cg[rows]
        is_c_cg = full_is_cg[cols]
        hcg = vals[is_r_cg & is_c_cg]
        hcd = vals[(~is_r_cg) & (~is_c_cg)]
        h_full = float(np.sqrt(float(np.dot(vals, vals))))
        h_cg = float(np.sqrt(float(np.dot(hcg, hcg))))
        h_cd = float(np.sqrt(float(np.dot(hcd, hcd))))
        h["val_" + name].append(float(e))
        h["grad_" + name].append(gnorm)
        h["grad_cg_" + name].append(g_cg)
        h["grad_cd_" + name].append(g_cd)
        h["hess_" + name].append(h_full)
        h["hess_cg_" + name].append(h_cg)
        h["hess_cd_" + name].append(h_cd)

        # --- per-agent breakdown for the added loss_terms_agent*_*.png figures ---
        # Unary terms (vel/len/tgt/wall/cd_pen) are genuinely partitioned per agent: the term's
        # full grad vector / Hessian COO is sliced to agent i's DOFs, giving agent i's own
        # contribution. Collision/attraction are cross-agent, so per the "对半分" request we split
        # the term's total grad/Hessian norm EVENLY across all agents (each gets 1/n_agents).
        if name in ("coll", "attr"):
            _na = len(problem.n_cgs)
            for _i in range(_na):
                h.setdefault(f"ag{_i}_g_{name}", []).append(gnorm / _na)
                h.setdefault(f"ag{_i}_gc_{name}", []).append(g_cg / _na)
                h.setdefault(f"ag{_i}_gd_{name}", []).append(g_cd / _na)
                h.setdefault(f"ag{_i}_h_{name}", []).append(h_full / _na)
                h.setdefault(f"ag{_i}_hc_{name}", []).append(h_cg / _na)
                h.setdefault(f"ag{_i}_hd_{name}", []).append(h_cd / _na)
        else:
            _ag_g, _ag_gc, _ag_gd, _ag_h, _ag_hc, _ag_hd = _agent_quantities(
                g, rows, cols, vals, problem._offs, problem.n_cgs)
            for _i in range(len(problem.n_cgs)):
                h.setdefault(f"ag{_i}_g_{name}", []).append(_ag_g[_i])
                h.setdefault(f"ag{_i}_gc_{name}", []).append(_ag_gc[_i])
                h.setdefault(f"ag{_i}_gd_{name}", []).append(_ag_gd[_i])
                h.setdefault(f"ag{_i}_h_{name}", []).append(_ag_h[_i])
                h.setdefault(f"ag{_i}_hc_{name}", []).append(_ag_hc[_i])
                h.setdefault(f"ag{_i}_hd_{name}", []).append(_ag_hd[_i])


def plot_term_summary(out_dir: Path, term_history: dict[str, list[float]] | None,
                      weights=None, *, log_y: bool = True) -> None:
    """Three figures (value / gradient / Hessian) in the SAME 3-panel layout as
    ``loss_curves.png`` / ``loss_curves_all.png``:

      * top panel (full width): the TOTAL objective (bold black) overlaid with every per-loss
        term (coloured) for that quantity,
      * bottom-LEFT panel: the quantity restricted to the ``c_g`` DOF block — total (black) +
        per term (coloured),
      * bottom-RIGHT panel: the quantity restricted to the ``c_d`` DOF block — total (black) +
        per term (coloured).

    The TOTAL series (tot_e / tot_g / tot_h and their c_g / c_d splits) are recorded once per
    step in ``log_term_step``; the per-term series (val_ / grad_ / hess_ and *cg / *cd splits)
    are the C++ one-hot decompositions. ``loss_terms_value.png`` is a SINGLE panel (just E:
    total + per term, NO gradient overlay, NO c_g/c_d block panels); ``loss_terms_gradient.png``
    and ``loss_terms_hessian.png`` keep the 3-panel c_g/c_d block layout.

      loss_terms_value.png     — single panel: E (total + per term)
      loss_terms_gradient.png  — top: ‖∇E‖ (total + per term), c_g/c_d panels: ‖∇E‖ block norm
      loss_terms_hessian.png   — top: ‖H‖_F (total + per term), c_g/c_d panels: ‖H‖_F block norm

    Steps accumulate across the solo -> block -> full stages.
    """
    if term_history is None:
        print("  (no term-level history)")
        return
    terms = [name for name, _ in TERM_LOG_TERMS if term_history.get("val_" + name)]
    if not terms:
        print("  (no term-level history to plot)")
        return
    if not term_history.get("tot_e"):
        print("  (no total-objective history)")
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # value: SINGLE panel — E (total + per term) only; no grad overlay, no c_g/c_d block panels
    _plot_term_block(
        out_dir / "loss_terms_value.png", term_history, terms,
        "val_", "grad_cg_", "grad_cd_",
        "tot_e", "tot_g_cg", "tot_g_cd",
        "loss", "E — total + per-term loss terms",
        r"grad $\|\cdot\|$ on $c_g$ block", r"$\|g\|$  (∇E)",
        r"grad $\|\cdot\|$ on $c_d$ block", r"$\|g\|$  (∇E)",
        log_y, top_dashed=None, single_panel=True,
    )
    # gradient: top = ‖∇E‖, cg/cd = ‖∇E‖ block
    _plot_term_block(
        out_dir / "loss_terms_gradient.png", term_history, terms,
        "grad_", "grad_cg_", "grad_cd_",
        "tot_g", "tot_g_cg", "tot_g_cd",
        r"$\|\nabla E\|$", r"$\|\nabla E\|$ — total + per-term",
        r"grad $\|\cdot\|$ on $c_g$ block", r"$\|g\|$  (∇E on $c_g$)",
        r"grad $\|\cdot\|$ on $c_d$ block", r"$\|g\|$  (∇E on $c_d$)",
        log_y,
    )
    # hessian: top = ‖H‖_F, cg/cd = ‖H‖_F block
    _plot_term_block(
        out_dir / "loss_terms_hessian.png", term_history, terms,
        "hess_", "hess_cg_", "hess_cd_",
        "tot_h", "tot_h_cg", "tot_h_cd",
        r"$\|H\|_F$", r"$\|H\|_F$ — total + per-term",
        r"$H$ $\|\cdot\|_F$ on $c_g$ block", r"$\|H\|_F$  (on $c_g$)",
        r"$H$ $\|\cdot\|_F$ on $c_d$ block", r"$\|H\|_F$  (on $c_d$)",
        log_y,
    )


def _ceil_max(vals: list[float]) -> float:
    m = max(vals) if vals else 0.0
    return max(m, 1e-12) * 1.05 + 1e-12


def _agent_panel_max(h: dict[str, list[float]], agents: list[int], terms: list[str],
                     kind: str) -> tuple[float, float, float]:
    """Global (max) y-extent per panel across ALL agents, so the per-agent figures share range."""
    if kind == "grad":
        tkey = lambda a: f"ag{a}_tot_g"; ckey = lambda a: f"ag{a}_tot_g_cg"; dkey = lambda a: f"ag{a}_tot_g_cd"
        tp = lambda a, t: f"ag{a}_g_{t}"; cp = lambda a, t: f"ag{a}_gc_{t}"; dp = lambda a, t: f"ag{a}_gd_{t}"
    else:
        tkey = lambda a: f"ag{a}_tot_h"; ckey = lambda a: f"ag{a}_tot_h_cg"; dkey = lambda a: f"ag{a}_tot_h_cd"
        tp = lambda a, t: f"ag{a}_h_{t}"; cp = lambda a, t: f"ag{a}_hc_{t}"; dp = lambda a, t: f"ag{a}_hd_{t}"
    tops, cgs, cds = [], [], []
    for a in agents:
        v = h.get(tkey(a))
        if v: tops.extend(v)
        v = h.get(ckey(a))
        if v: cgs.extend(v)
        v = h.get(dkey(a))
        if v: cds.extend(v)
        for t in terms:
            v = h.get(tp(a, t))
            if v: tops.extend(v)
            v = h.get(cp(a, t))
            if v: cgs.extend(v)
            v = h.get(dp(a, t))
            if v: cds.extend(v)
    return _ceil_max(tops), _ceil_max(cgs), _ceil_max(cds)


def _plot_agent_block(save_path: Path, h: dict[str, list[float]], ai: int, terms: list[str],
                      kind: str, ylims: tuple[float, float, float], log_y: bool) -> None:
    """One agent's 3-panel figure (top = total + per-term; c_g / c_d blocks), sharing ``ylims``
    with every other agent's figure so the y-axis is comparable across agents."""
    plt = require_plt()
    if kind == "grad":
        top_tot, cg_tot, cd_tot = f"ag{ai}_tot_g", f"ag{ai}_tot_g_cg", f"ag{ai}_tot_g_cd"
        top_pfx, cg_pfx, cd_pfx = f"ag{ai}_g_", f"ag{ai}_gc_", f"ag{ai}_gd_"
        top_yl = r"$\|\nabla E\|$"
        top_title = f"agent {ai} — grad $\\|\\nabla E\\|$ (total + per-term)"
        bl_title, bl_yl = r"grad $\|\cdot\|$ on $c_g$ block", r"$\|g\|$"
        br_title, br_yl = r"grad $\|\cdot\|$ on $c_d$ block", r"$\|g\|$"
        lin_th = 1e-8
    else:
        top_tot, cg_tot, cd_tot = f"ag{ai}_tot_h", f"ag{ai}_tot_h_cg", f"ag{ai}_tot_h_cd"
        top_pfx, cg_pfx, cd_pfx = f"ag{ai}_h_", f"ag{ai}_hc_", f"ag{ai}_hd_"
        top_yl = r"$\|H\|_F$"
        top_title = f"agent {ai} — Hess $\\|H\\|_F$ (total + per-term)"
        bl_title, bl_yl = r"$H$ $\|\cdot\|_F$ on $c_g$ block", r"$\|H\|_F$"
        br_title, br_yl = r"$H$ $\|\cdot\|_F$ on $c_d$ block", r"$\|H\|_F$"
        lin_th = 1e-8
    y_top, y_cg, y_cd = ylims

    fig = plt.figure(figsize=(16.0, 9.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1.0])
    ax_top = fig.add_subplot(gs[0, :])
    ax_cg = fig.add_subplot(gs[1, 0])
    ax_cd = fig.add_subplot(gs[1, 1])

    def style(ax, ymax, title, yl, linthresh):
        ax.set_ylim(0.0, ymax)
        ax.set_title(title)
        ax.set_xlabel("Newton step")
        ax.set_ylabel(yl)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
        if log_y:
            ax.set_yscale("symlog", linthresh=linthresh)

    if h.get(top_tot):
        ax_top.plot(h[top_tot], color="k", linewidth=1.8, label="total")
    if h.get(cg_tot):
        ax_cg.plot(h[cg_tot], color="k", linewidth=1.8, label="total")
    if h.get(cd_tot):
        ax_cd.plot(h[cd_tot], color="k", linewidth=1.8, label="total")

    for i, name in enumerate(terms):
        c = f"C{i % 10}"
        kt = top_pfx + name
        kc = cg_pfx + name
        kr = cd_pfx + name
        if h.get(kt):
            ax_top.plot(h[kt], label=name, color=c, linewidth=1.0)
        if h.get(kc):
            ax_cg.plot(h[kc], label=name, color=c, linewidth=1.0)
        if h.get(kr):
            ax_cd.plot(h[kr], label=name, color=c, linewidth=1.0)

    style(ax_top, y_top, top_title, top_yl, 1e-3)
    style(ax_cg, y_cg, bl_title, bl_yl, lin_th)
    style(ax_cd, y_cd, br_title, br_yl, lin_th)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {save_path.resolve()}")


def plot_term_agent_set(out_dir: Path, term_history: dict[str, list[float]] | None,
                        weights=None, *, log_y: bool = True) -> None:
    """One GRADIENT and one HESSIAN figure PER AGENT (added alongside loss_terms_*.png, NOT
    replacing them): ``loss_terms_agent{i}_gradient.png`` / ``loss_terms_agent{i}_hessian.png``.

    Each agent's figure mirrors the 3-panel layout (top = total + per-term; bottom c_g / c_d
    blocks). Every agent shares the SAME per-panel y-axis range (computed across all agents) so
    the figures are directly comparable. Collision/attraction are split evenly across agents
    (see ``log_term_step`` / the "对半分" instruction); all other terms use the genuine per-agent
    slice of the gradient / diagonal Hessian block.
    """
    if term_history is None:
        print("  (no term-level history for per-agent plots)")
        return
    h = term_history
    agents = sorted({int(re.match(r"ag(\d+)_", k).group(1))
                    for k in h if re.match(r"ag(\d+)_", k)})
    if not agents:
        print("  (no per-agent history to plot)")
        return
    terms = [name for name, _ in TERM_LOG_TERMS if h.get(f"ag{agents[0]}_g_{name}")]
    if not terms:
        print("  (no per-agent term history to plot)")
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    g_top, g_cg, g_cd = _agent_panel_max(h, agents, terms, "grad")
    h_top, h_cg, h_cd = _agent_panel_max(h, agents, terms, "hess")

    for i in agents:
        _plot_agent_block(out_dir / f"loss_terms_agent{i}_gradient.png", h, i, terms,
                          "grad", (g_top, g_cg, g_cd), log_y)
        _plot_agent_block(out_dir / f"loss_terms_agent{i}_hessian.png", h, i, terms,
                          "hess", (h_top, h_cg, h_cd), log_y)


def _plot_term_block(save_path: Path, h: dict[str, list[float]], terms: list[str],
                     top_pfx: str, cg_pfx: str, cd_pfx: str,
                     top_tot: str, cg_tot: str, cd_tot: str,
                     top_yl: str, top_title: str,
                     bl_title: str, bl_yl: str, br_title: str, br_yl: str,
                     log_y: bool, top_dashed: str | None = None,
                     single_panel: bool = False) -> None:
    """One figure in the ``loss_curves_all.png`` style: top = TOTAL (bold black) + per-term
    (coloured) for the quantity; bottom-left = quantity on the c_g block; bottom-right =
    quantity on the c_d block. The TOTAL is drawn first (bold black) so the coloured per-term
    curves overlay it, exactly mirroring ``plot_loss_curves_overlay``.

    When ``single_panel`` is True (used for the value figure), only the top panel is drawn — one
    clean plot of the quantity (total + per term) with NO gradient overlay and NO c_g/c_d bottom
    panels.
    """
    plt = require_plt()

    def draw_top(ax, with_dashed: bool) -> None:
        if h.get(top_tot):
            ax.plot(h[top_tot], color="k", linewidth=1.8, label="total")
        if with_dashed and top_dashed is not None and h.get(top_dashed):
            ax.plot(h[top_dashed], color="k", linestyle="--", linewidth=0.9,
                    label=f"{top_dashed} (dashed)")
        for i, name in enumerate(terms):
            c = f"C{i % 10}"
            kt = top_pfx + name
            if h.get(kt):
                ax.plot(h[kt], label=name, color=c, linewidth=1.0)
        ax.set_ylabel(top_yl)
        ax.set_title(top_title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
        if log_y:
            ax.set_yscale("symlog", linthresh=1e-3)

    if single_panel:
        fig, ax = plt.subplots(figsize=(16.0, 9.0))
        ax.set_xlabel("Newton step")
        draw_top(ax, with_dashed=False)
        fig.tight_layout()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {save_path.resolve()}")
        return

    fig = plt.figure(figsize=(16.0, 9.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1.0])
    ax_top = fig.add_subplot(gs[0, :])
    ax_cg = fig.add_subplot(gs[1, 0])
    ax_cd = fig.add_subplot(gs[1, 1])

    # TOTAL objective on the c_g / c_d block panels — bold black (beneath per-term colours)
    if h.get(cg_tot):
        ax_cg.plot(h[cg_tot], color="k", linewidth=1.8, label="total")
    if h.get(cd_tot):
        ax_cd.plot(h[cd_tot], color="k", linewidth=1.8, label="total")

    draw_top(ax_top, with_dashed=(top_dashed is not None))

    # per-loss-term coloured curves on the c_g / c_d block panels
    for i, name in enumerate(terms):
        c = f"C{i % 10}"
        kc = cg_pfx + name
        kr = cd_pfx + name
        if h.get(kc):
            ax_cg.plot(h[kc], label=name, color=c, linewidth=1.0)
        if h.get(kr):
            ax_cd.plot(h[kr], label=name, color=c, linewidth=1.0)

    ax_cg.set_title(bl_title)
    ax_cg.set_xlabel("Newton step")
    ax_cg.set_ylabel(bl_yl)
    ax_cg.grid(True, alpha=0.3)
    ax_cg.legend(fontsize=8, ncol=2)
    if log_y:
        ax_cg.set_yscale("symlog", linthresh=1e-8)

    ax_cd.set_title(br_title)
    ax_cd.set_xlabel("Newton step")
    ax_cd.set_ylabel(br_yl)
    ax_cd.grid(True, alpha=0.3)
    ax_cd.legend(fontsize=8, ncol=2)
    if log_y:
        ax_cd.set_yscale("symlog", linthresh=1e-8)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {save_path.resolve()}")
