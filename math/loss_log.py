"""Newton step loss history: record per-term E / grad norms and plot curves."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch

import grad_hess as gh
from trajectory import make_trajectory
from utils import pack_batch, unpack_batch
from viz import require_plt

if TYPE_CHECKING:
    from trajectory import Trajectory


LOSS_TERM_NAMES = ("vel", "len", "tgt", "wall", "coll", "attr")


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


def _term_grad(problem: LossLogProblem, autograd_fn, ana_fn, cpp_grad_fn=None) -> torch.Tensor:
    if problem.backend == "autograd":
        # auto_* rebuilds z.requires_grad; must run outside torch.no_grad()
        with torch.enable_grad():
            return autograd_fn()
    if problem.backend == "ana" or cpp_grad_fn is None:
        return ana_fn()
    return cpp_grad_fn()


def log_step(problem: LossLogProblem, x) -> None:
    trajs = problem._traj_from_flat(problem.unmask(x))
    w = problem.weights
    h = problem.loss_history
    ns = [ncg + ncd for ncg, ncd in zip(problem.n_cgs, problem.n_cds)]

    h["total"].append(float(problem.value(x)))

    g = problem.gradient(x)
    h["grad_norm"].append(float(np.linalg.norm(g)))
    g_full = np.zeros(problem._x_full.size)
    g_full[problem._mask] = g
    cg_n, cd_n = _cg_cd_norms(g_full, problem.n_cgs, problem.n_cds)
    h["grad_norm_cg"].append(cg_n)
    h["grad_norm_cd"].append(cd_n)

    with torch.no_grad():
        if w[0] > 0.0:
            e = 0.0
            gf = np.zeros(problem._x_full.size)
            for i, traj in enumerate(trajs):
                e += float(gh.energy_velocity(
                    traj, problem.t, v_min=problem.v_min, v_max=problem.v_max, vel_beta=problem.vel_beta
                ).item())
                gv = _term_grad(
                    problem,
                    lambda tr=traj: gh.auto_grad_velocity(
                        tr, problem.t, v_min=problem.v_min, v_max=problem.v_max, vel_beta=problem.vel_beta
                    ),
                    lambda tr=traj: gh.ana_grad_velocity(
                        tr, problem.t, v_min=problem.v_min, v_max=problem.v_max, vel_beta=problem.vel_beta
                    ),
                    None,
                )
                o = _agent_off(problem.n_cgs, problem.n_cds, i)
                na = problem.n_cgs[i] + problem.n_cds[i]
                gf[o : o + na] = (w[0] * gv).detach().cpu().numpy()
            h["total_vel"].append(w[0] * e)
            h["grad_norm_vel"].append(float(np.linalg.norm(gf[problem._mask])))
            cgn, cdn = _cg_cd_norms(gf, problem.n_cgs, problem.n_cds)
            h["grad_norm_cg_vel"].append(cgn)
            h["grad_norm_cd_vel"].append(cdn)
        if w[1] > 0.0:
            e = 0.0
            gf = np.zeros(problem._x_full.size)
            for i, traj in enumerate(trajs):
                e += float(gh.energy_length(traj.spatial).item())
                gl = _term_grad(
                    problem,
                    lambda tr=traj: gh.auto_grad_length(tr, problem.s),
                    lambda tr=traj: gh.ana_grad_length(tr, problem.s),
                    None,
                )
                o = _agent_off(problem.n_cgs, problem.n_cds, i)
                na = problem.n_cgs[i] + problem.n_cds[i]
                gf[o : o + na] = (w[1] * gl).detach().cpu().numpy()
            h["total_len"].append(w[1] * e)
            h["grad_norm_len"].append(float(np.linalg.norm(gf[problem._mask])))
            cgn, cdn = _cg_cd_norms(gf, problem.n_cgs, problem.n_cds)
            h["grad_norm_cg_len"].append(cgn)
            h["grad_norm_cd_len"].append(cdn)
        if w[2] > 0.0:
            e = 0.0
            gf = np.zeros(problem._x_full.size)
            for i, traj in enumerate(trajs):
                e += float(gh.energy_target(traj.spatial, problem.p_stars[i]).item())
                gt = _term_grad(
                    problem,
                    lambda tr=traj, ps=problem.p_stars[i]: gh.auto_grad_target(tr, ps),
                    lambda tr=traj, ps=problem.p_stars[i]: gh.ana_grad_target(tr, ps),
                    None,
                )
                o = _agent_off(problem.n_cgs, problem.n_cds, i)
                na = problem.n_cgs[i] + problem.n_cds[i]
                gf[o : o + na] = (w[2] * gt).detach().cpu().numpy()
            h["total_tgt"].append(w[2] * e)
            h["grad_norm_tgt"].append(float(np.linalg.norm(gf[problem._mask])))
            cgn, cdn = _cg_cd_norms(gf, problem.n_cgs, problem.n_cds)
            h["grad_norm_cg_tgt"].append(cgn)
            h["grad_norm_cd_tgt"].append(cdn)
        if w[3] > 0.0:
            e = 0.0
            gf = np.zeros(problem._x_full.size)
            for i, traj in enumerate(trajs):
                e += float(gh.energy_wall(
                    traj.spatial, problem.s, problem.sdf, problem.d_wall, problem.wall_x0
                ).item())
                gw = _term_grad(
                    problem,
                    lambda tr=traj: gh.auto_grad_wall(
                        tr, problem.s, problem.sdf, problem.d_wall, problem.wall_x0
                    ),
                    lambda tr=traj: gh.ana_grad_wall(
                        tr, problem.s, problem.sdf, problem.d_wall, problem.wall_x0
                    ),
                    None,
                )
                o = _agent_off(problem.n_cgs, problem.n_cds, i)
                na = problem.n_cgs[i] + problem.n_cds[i]
                gf[o : o + na] = (w[3] * gw).detach().cpu().numpy()
            h["total_wall"].append(w[3] * e)
            h["grad_norm_wall"].append(float(np.linalg.norm(gf[problem._mask])))
            cgn, cdn = _cg_cd_norms(gf, problem.n_cgs, problem.n_cds)
            h["grad_norm_cg_wall"].append(cgn)
            h["grad_norm_cd_wall"].append(cdn)
        if w[4] > 0.0 and len(trajs) >= 2:
            h["total_coll"].append(w[4] * float(gh.energy_collision(
                trajs, problem.t_coll, problem.coll_tau, problem.pair_beta,
                coll_groups=gh.all_agents_coll_groups(len(trajs)),
            ).item()))
            gf = np.zeros(problem._x_full.size)

            def _auto_coll_g():
                z = pack_batch([tr.cg for tr in trajs], [tr.cd for tr in trajs]).detach().clone().requires_grad_(True)
                n_cgs = [tr.cg.numel() for tr in trajs]
                n_cds = [tr.cd.numel() for tr in trajs]
                cgs, cds = unpack_batch(z, n_cgs, n_cds)
                trajs_z = [
                    make_trajectory(cg, cd, tr.duration, k=tr.spatial.k, reparam=tr.reparam)
                    for tr, cg, cd in zip(trajs, cgs, cds)
                ]
                e = gh.energy_collision(
                    trajs_z, problem.t_coll, problem.coll_tau, problem.pair_beta,
                    coll_groups=gh.all_agents_coll_groups(len(trajs_z)),
                )
                return torch.autograd.grad(e, z)[0].detach()

            def _ana_coll_g():
                g = torch.zeros(sum(ns), dtype=trajs[0].cg.dtype)
                for i in range(len(trajs)):
                    for j in range(i + 1, len(trajs)):
                        pair = gh.ana_grad_collision(
                            trajs[i], trajs[j], problem.t_coll, problem.coll_tau, problem.pair_beta
                        )
                        gh.embed_pair_grad(g, pair, ns, i, j, 1.0)
                return g

            gc = _term_grad(problem, _auto_coll_g, _ana_coll_g, None)
            gf[:] = (w[4] * gc).detach().cpu().numpy()
            h["grad_norm_coll"].append(float(np.linalg.norm(gf[problem._mask])))
            cgn, cdn = _cg_cd_norms(gf, problem.n_cgs, problem.n_cds)
            h["grad_norm_cg_coll"].append(cgn)
            h["grad_norm_cd_coll"].append(cdn)
        if w[5] > 0.0 and problem.attraction_constraints:
            e_attr = 0.0
            gf = np.zeros(problem._x_full.size)
            gt = torch.zeros(sum(ns), dtype=trajs[0].cg.dtype)
            for item in problem.attraction_constraints:
                ids, t0, t1 = gh.parse_attraction_item(item)
                if len(ids) < 2:
                    continue
                ta = torch.linspace(t0, t1, problem.attr_n_t, dtype=trajs[0].cg.dtype)
                e_attr += float(gh.energy_attraction(
                    trajs, ta, problem.attr_sigma, problem.pair_beta, agent_indices=ids
                ).item())
                for ii in range(len(ids)):
                    for jj in range(ii + 1, len(ids)):
                        i, j = ids[ii], ids[jj]
                        ga = _term_grad(
                            problem,
                            lambda i=i, j=j, ta=ta: gh.auto_grad_attraction(
                                trajs[i], trajs[j], ta, problem.attr_sigma, problem.pair_beta
                            ),
                            lambda i=i, j=j, ta=ta: gh.ana_grad_attraction(
                                trajs[i], trajs[j], ta, problem.attr_sigma, problem.pair_beta
                            ),
                            None,
                        )
                        gh.embed_pair_grad(gt, ga, ns, i, j, 1.0)
            h["total_attr"].append(w[5] * e_attr)
            gf[:] = (w[5] * gt).detach().cpu().numpy()
            h["grad_norm_attr"].append(float(np.linalg.norm(gf[problem._mask])))
            cgn, cdn = _cg_cd_norms(gf, problem.n_cgs, problem.n_cds)
            h["grad_norm_cg_attr"].append(cgn)
            h["grad_norm_cd_attr"].append(cdn)
        if w[6] > 0.0 or w[7] > 0.0:
            e = 0.0
            gf = np.zeros(problem._x_full.size)
            for i, traj in enumerate(trajs):
                e += float(gh.energy_cd_penalty(traj.cd, box_weight=w[6], mono_weight=w[7], box_x0=problem.cd_box_x0, box_mode=problem.cd_box_mode).item())
                gp = _term_grad(
                    problem,
                    lambda tr=traj: gh.auto_grad_cd_penalty(tr, box_weight=w[6], mono_weight=w[7], box_x0=problem.cd_box_x0, box_mode=problem.cd_box_mode),
                    lambda tr=traj: gh.ana_grad_cd_penalty(tr, box_weight=w[6], mono_weight=w[7], box_x0=problem.cd_box_x0, box_mode=problem.cd_box_mode),
                    None,
                )
                o = _agent_off(problem.n_cgs, problem.n_cds, i)
                na = problem.n_cgs[i] + problem.n_cds[i]
                gf[o : o + na] = gp.detach().cpu().numpy()
            h["total_cd_pen"].append(e)
            h["grad_norm_cd_pen"].append(float(np.linalg.norm(gf[problem._mask])))
            cgn, cdn = _cg_cd_norms(gf, problem.n_cgs, problem.n_cds)
            h["grad_norm_cg_cd_pen"].append(cgn)
            h["grad_norm_cd_cd_pen"].append(cdn)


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

    fig = plt.figure(figsize=(12.0, 6.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1.0])

    ax_loss = fig.add_subplot(gs[0, :])
    ax_loss.plot(h[ekey], label=ekey, linewidth=2.0, color="C0")
    ax_loss.plot(h[gkey], label=gkey, color="k", linestyle="--", linewidth=1.0)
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

    fig = plt.figure(figsize=(12.0, 6.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1.0])
    ax_loss = fig.add_subplot(gs[0, :])
    ax_cg = fig.add_subplot(gs[1, 0])
    ax_cd = fig.add_subplot(gs[1, 1])

    for i, (term, ekey, gkey, cgkey, cdkey) in enumerate(series):
        c = f"C{i % 10}"
        ax_loss.plot(loss_history[ekey], label=ekey, linewidth=2.0, color=c)
        ax_cg.plot(loss_history[cgkey], color=c, linewidth=1.6, label=term)
        ax_cd.plot(loss_history[cdkey], color=c, linewidth=1.6, label=term)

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
