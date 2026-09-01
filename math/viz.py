"""Matplotlib viz: loss quadrature plots + optional spline structure."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from bspline import Bspline
from utils import n_cp2n_spans
from trajectory import TemporalReparam, Trajectory
from utils import CONFIG

import grad_hess as gh

_SINGLE = frozenset({"vel", "len", "tgt", "wall"})
_PAIR = frozenset({"coll", "attr"})

def require_plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib required for viz  (pip install matplotlib)") from exc
    return plt


def save_fig(out_dir: Path, name: str, *, dpi: int = 140) -> None:
    plt = require_plt()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=dpi)
    plt.close()
    print(f"  saved {path}")


def _scatter_energy(ax, xy: np.ndarray, density: np.ndarray, *, size_base: float = 40.0, label: str = "quad nodes"):
    plt = require_plt()
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    c = np.asarray(density, dtype=float).reshape(-1)
    if c.size != xy.shape[0]:
        raise ValueError(f"scatter energy: density has {c.size} values but xy has {xy.shape[0]} points")
    c_pos = np.maximum(c, 0.0)
    sizes = size_base + size_base * 2.5 * (c_pos / max(c_pos.max(), 1e-30))
    return ax.scatter(
        xy[:, 0], xy[:, 1], s=sizes, c=c, cmap="hot",
        norm=plt.Normalize(vmin=0, vmax=max(c.max(), 1e-30)),
        edgecolors="k", linewidths=0.25, zorder=5, label=label,
    )


def _bar_panel(ax, axis_vals, values, *, axis_name: str, f_label: str, weighted: bool, total_e: float | None = None):
    x = np.asarray(axis_vals, dtype=float)
    y = np.asarray(values, dtype=float)
    bw = 0.85 * (x[-1] - x[0]) / (x.size - 1) if x.size > 1 else 0.05
    if weighted:
        ax.bar(x, y, width=bw, color="C3", alpha=0.75, edgecolor="k", linewidth=0.3)
        ax.set_ylabel(rf"$w_i \cdot {f_label}$")
        box = rf"$E = \sum_i w_i f_i = {total_e:.4g}$"
        cum_lbl = "cumulative E"
    else:
        ax.bar(x, y, width=bw, color="C3", alpha=0.75, edgecolor="k", linewidth=0.3)
        ax.set_ylabel(rf"${f_label}$")
        e_note = f"  ($E={total_e:.4g}$ with weights)" if total_e is not None else ""
        box = rf"$\sum_i f_i = {y.sum():.4g}${e_note}"
        cum_lbl = r"cumulative $\sum f_i$"
    ax.set_xlabel(axis_name)
    ax.grid(True, axis="y", alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(x, np.cumsum(y), "C0-o", ms=2.5, lw=1.5)
    ax2.set_ylabel(cum_lbl)
    ax.text(0.02, 0.98, box, transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))


def _setup_xy(ax, xy_max: float) -> None:
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def _plot_quad_energy(
    out_dir: Path, fname: str, title: str, *,
    curve_dense: np.ndarray, curve_quad: np.ndarray, quad_axis: np.ndarray,
    density: np.ndarray, contrib: np.ndarray, axis_name: str, f_label: str, total_e: float,
    wall_mesh: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> None:
    plt = require_plt()
    xy_max = CONFIG["traj_plot_xy_max"]
    density, contrib = np.asarray(density, float), np.asarray(contrib, float)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))
    ax = axes[0]
    ax.plot(curve_dense[:, 0], curve_dense[:, 1], "-", color="0.82", lw=2, zorder=1)
    sc = _scatter_energy(ax, curve_quad, density, label=rf"quad ({density.size} pts)")
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label=rf"$f_i={f_label}$")
    if wall_mesh is not None:
        gx, gy, d = wall_mesh
        ax.contour(gx, gy, d, levels=[0.0], colors="k", linestyles="--", linewidths=1.2)
        ax.contourf(gx, gy, d, levels=[0, 0.05, 0.1, 0.2], alpha=0.12, cmap="Reds")
    _setup_xy(ax, xy_max)
    ax.set_title(rf"color/size = $f_i$")
    ax.legend(fontsize=7, loc="best")
    _bar_panel(axes[1], quad_axis, density, axis_name=axis_name, f_label=f_label, weighted=False, total_e=total_e)
    axes[1].set_title("integrand $f_i$")
    _bar_panel(axes[2], quad_axis, contrib, axis_name=axis_name, f_label=f_label, weighted=True, total_e=total_e)
    axes[2].set_title("quadrature $w_i f_i$")
    fig.suptitle(f"{title}   ($E={total_e:.4g}$)", fontsize=10)
    save_fig(out_dir, fname)


def _plot_quad_pair(
    out_dir: Path, fname: str, title: str, *,
    paths_dense: list[np.ndarray], paths_quad: list[np.ndarray], paths_full: list[np.ndarray] | None,
    quad_axis: np.ndarray, density: np.ndarray, contrib: np.ndarray, f_label: str, total_e: float,
) -> None:
    plt = require_plt()
    xy_max = CONFIG["traj_plot_xy_max"]
    density, contrib = np.asarray(density, float), np.asarray(contrib, float)
    colors = ("C0", "C1")
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))
    ax, last_sc = axes[0], None
    for idx, (p_dense, p_q) in enumerate(zip(paths_dense, paths_quad)):
        if paths_full is not None:
            ax.plot(paths_full[idx][:, 0], paths_full[idx][:, 1], "--", color=colors[idx], lw=1.2, alpha=0.45)
        ax.plot(p_dense[:, 0], p_dense[:, 1], "-", color=colors[idx], lw=2.5, label=f"agent {idx}")
        last_sc = _scatter_energy(ax, p_q, density, size_base=22.0)
    if last_sc is not None:
        fig.colorbar(last_sc, ax=ax, fraction=0.046, pad=0.04, label=rf"$f_i$")
    _setup_xy(ax, xy_max)
    ax.legend(fontsize=8, loc="best")
    _bar_panel(axes[1], quad_axis, density, axis_name="t", f_label=f_label, weighted=False, total_e=total_e)
    _bar_panel(axes[2], quad_axis, contrib, axis_name="t", f_label=f_label, weighted=True, total_e=total_e)
    fig.suptitle(f"{title}   ($E={total_e:.4g}$)", fontsize=10)
    save_fig(out_dir, fname)


def _plot_target(out_dir: Path, fname: str, title: str, *, gamma_dense, g1, p_star, total_e: float) -> None:
    plt = require_plt()
    xy_max = CONFIG["traj_plot_xy_max"]
    g1, p = np.asarray(g1, float).reshape(2), np.asarray(p_star, float).reshape(2)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    ax = axes[0]
    ax.plot(gamma_dense[:, 0], gamma_dense[:, 1], "-", color="C0", lw=2, label=r"$\gamma(s)$")
    ax.scatter([g1[0]], [g1[1]], s=100, c="red", marker="s", zorder=5, label=r"$\gamma(1)$")
    ax.scatter([p[0]], [p[1]], s=120, c="C0", marker="*", zorder=6, label=r"$p^*$")
    ax.annotate("", xy=(p[0], p[1]), xytext=(g1[0], g1[1]), arrowprops=dict(arrowstyle="->", color="k", lw=2))
    _setup_xy(ax, xy_max)
    ax.legend(fontsize=8)
    axes[1].bar(["E_tgt"], [total_e], color="C3", edgecolor="k")
    axes[1].set_ylabel("energy")
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.suptitle(title, fontsize=10)
    save_fig(out_dir, fname)


# --- spline structure (grad/Hess verify only) ---

def _bspline_spans(bs: Bspline) -> list[tuple[float, float]]:
    k, n, U = bs.k, bs.n, bs.knots
    p = k - 1
    return [(float(U[p + i].item()), float(U[p + i + 1].item())) for i in range(n - k + 1)]


def _plot_basis_spans(bs: Bspline, ax, *, n_plot: int, title: str) -> None:
    u = torch.linspace(0.0, 1.0, n_plot, dtype=bs.knots.dtype, device=bs.knots.device)
    u_np = u.detach().cpu().numpy()
    B = bs.basis_ders(u, max_deriv=0)[0].detach().cpu().numpy()
    for si, (lo, hi) in enumerate(_bspline_spans(bs)):
        ax.axvspan(lo, hi, alpha=0.18, color=f"C{si}", zorder=0)
        if si > 0:
            ax.axvline(lo, color="k", lw=2.0, ls="--", alpha=0.85, zorder=1)
    for i in range(bs.n):
        ax.plot(u_np, B[:, i], "-", color=f"C{(i + 2) % 10}", lw=1.8, zorder=2)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel(r"parameter $u$")
    ax.grid(True, alpha=0.25)
    ax.set_title(title, fontsize=9)


def _plot_knot_vector(bs: Bspline, ax, *, title: str) -> None:
    U = bs.knots.detach().cpu().numpy()
    ax.stem(range(U.size), U, linefmt="C0-", markerfmt="C0o", basefmt=" ")
    for si, (lo, hi) in enumerate(_bspline_spans(bs)):
        ax.axhspan(lo, hi, alpha=0.08, color=f"C{si}", zorder=0)
    ax.set_xlim(-0.5, U.size - 0.5)
    ax.set_ylim(-0.08, 1.12)
    ax.set_title(title, fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)


def _viz_structure(agent_dir: Path, traj: Trajectory, *, t: Tensor, s: Tensor, n_plot: int) -> None:
    spatial, temporal = traj.spatial, traj.temporal
    dtype, device = t.dtype, t.device
    n_plot = max(n_plot, 200)
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=dtype, device=device)
    t_dense = torch.linspace(t[0], t[-1], n_plot, dtype=dtype, device=device)
    gamma_dense = spatial.gamma(s_dense).detach().cpu().numpy()
    gamma_quad = spatial.gamma(s).detach().cpu().numpy()
    p_quad = traj.p(t).detach().cpu().numpy()
    s_at_t = traj.x(t).detach().cpu().numpy()
    t_np, t_dn = t.detach().cpu().numpy(), t_dense.detach().cpu().numpy()
    xy_max = CONFIG["traj_plot_xy_max"]

    plt = require_plt()
    temporal_bs = temporal if isinstance(temporal, TemporalReparam) else None
    if temporal_bs is None:
        fig, axes = plt.subplots(2, 1, figsize=(7.0, 8.0), gridspec_kw={"height_ratios": [1.4, 1.0]})
        _plot_basis_spans(spatial, axes[0], n_plot=n_plot,
                          title=rf"Spatial $\gamma(s)$: {n_cp2n_spans(spatial.k, spatial.n)} spans")
        _plot_knot_vector(spatial, axes[1], title=f"Spatial knots ($n+k={spatial.n + spatial.k}$)")
    else:
        fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), gridspec_kw={"height_ratios": [1.4, 1.0]})
        _plot_basis_spans(spatial, axes[0, 0], n_plot=n_plot,
                          title=rf"Spatial: {n_cp2n_spans(spatial.k, spatial.n)} spans")
        _plot_basis_spans(temporal_bs, axes[0, 1], n_plot=n_plot,
                          title=rf"Temporal: {n_cp2n_spans(temporal_bs.k, temporal_bs.n)} spans")
        _plot_knot_vector(spatial, axes[1, 0], title=f"Spatial knots")
        _plot_knot_vector(temporal_bs, axes[1, 1], title=f"Temporal knots")
    save_fig(agent_dir, "bspline_basis_knots")

    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    cp = traj.cg.detach().cpu().numpy()
    ax.plot(cp[:, 0], cp[:, 1], "--", color="0.55", lw=1.2, label="control polygon")
    ax.scatter(cp[:, 0], cp[:, 1], s=70, c="0.45", marker="D", edgecolors="k", linewidths=0.4)
    ax.plot(gamma_dense[:, 0], gamma_dense[:, 1], "-", color="C0", lw=2.5, label=r"$\gamma(s)$")
    ax.scatter(gamma_quad[:, 0], gamma_quad[:, 1], s=45, c="C3", edgecolors="k", linewidths=0.3)
    _setup_xy(ax, xy_max)
    ax.legend(fontsize=8)
    fig.suptitle(f"Spatial γ(s) — k={spatial.k}, n={spatial.n}", fontsize=10)
    save_fig(agent_dir, "gamma_polynomial")

    reparam_cp = traj.cd.detach().cpu().numpy() if isinstance(temporal, TemporalReparam) else None
    t0, t1 = t_np[0], t_np[-1]
    cmap = plt.cm.viridis((t_np - t0) / max(t1 - t0, 1e-12))
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    ax = axes[0]
    ax.plot(t_dn, traj.x(t_dense).detach().cpu().numpy(), "-", color="C2", lw=2)
    if reparam_cp is not None:
        t_cp = np.linspace(t0, t1, reparam_cp.shape[0])
        ax.plot(t_cp, reparam_cp, "--", color="C3", lw=1.2, alpha=0.75)
        ax.scatter(t_cp, reparam_cp, s=45, c="C3", edgecolors="k", linewidths=0.3)
    for i in range(t_np.size):
        ax.scatter([t_np[i]], [s_at_t[i]], s=55, c=[cmap[i]], edgecolors="k", linewidths=0.3)
    ax.set_xlabel("time t")
    ax.set_ylabel(r"$x(t)$")
    ax.grid(True, alpha=0.3)
    axes[1].scatter(s_at_t, np.zeros_like(s_at_t), s=55, c=cmap, edgecolors="k", linewidths=0.3)
    axes[1].set_xlim(-0.05, 1.05)
    axes[1].set_yticks([])
    axes[1].set_xlabel(r"$s = x(t)$")
    axes[2].plot(gamma_dense[:, 0], gamma_dense[:, 1], "-", color="C0", lw=2)
    for i in range(t_np.size):
        axes[2].scatter([p_quad[i, 0]], [p_quad[i, 1]], s=55, c=[cmap[i]], edgecolors="k", linewidths=0.3)
    _setup_xy(axes[2], xy_max)
    fig.suptitle(r"$t \to x(t)=s \to p(t)=\gamma(x(t))$", fontsize=10)
    save_fig(agent_dir, "reparam_t_to_s")


def _wall_mesh(sdf: gh.AnalyticSDF, xy_max: float, dtype, device):
    gx = np.linspace(0.0, xy_max, 80)
    gy = np.linspace(0.0, xy_max, 80)
    gx_m, gy_m = np.meshgrid(gx, gy)
    pts = torch.tensor(np.stack([gx_m.ravel(), gy_m.ravel()], axis=1), dtype=dtype, device=device)
    return gx_m, gy_m, sdf.distance(pts).reshape(gx_m.shape).detach().cpu().numpy()


def _viz_agent_losses(
    agent_dir: Path, traj: Trajectory, *,
    t: Tensor, s: Tensor, p_star: Tensor, sdf: gh.AnalyticSDF | None,
    d_wall: float, wall_x0: float, losses: frozenset[str],
    v_min: float, v_max: float, vel_beta: float, n_plot: int, xy_max: float,
) -> None:
    agent_dir.mkdir(parents=True, exist_ok=True)
    spatial = traj.spatial
    dtype, device = t.dtype, t.device
    one = torch.tensor(1.0, dtype=dtype, device=device)
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=dtype, device=device)
    t_dense = torch.linspace(t[0], t[-1], n_plot, dtype=dtype, device=device)
    gamma_dense = spatial.gamma(s_dense).detach().cpu().numpy()
    p_dense = traj.p(t_dense).detach().cpu().numpy()
    p_quad = traj.p(t).detach().cpu().numpy()
    s_at_t = traj.x(t).detach().cpu().numpy()
    t_np = t.detach().cpu().numpy()

    if "vel" in losses:
        d, c, e = gh.quad_velocity(traj, t, v_min=v_min, v_max=v_max, vel_beta=vel_beta)
        d_np, c_np = d.detach().cpu().numpy(), c.detach().cpu().numpy()
        _plot_quad_energy(agent_dir, "vel_gamma_s", "E_vel on γ(s)",
            curve_dense=gamma_dense, curve_quad=p_quad, quad_axis=s_at_t,
            density=d_np, contrib=c_np, axis_name="s = x(t_i)", f_label=r"hinge(\|\dot p\|)", total_e=e)
        _plot_quad_energy(agent_dir, "vel_trajectory", "E_vel on p(t)",
            curve_dense=p_dense, curve_quad=p_quad, quad_axis=t_np,
            density=d_np, contrib=c_np, axis_name="t", f_label=r"hinge(\|\dot p\|)", total_e=e)
    if "len" in losses:
        s_len = gh._length_nodes(spatial)
        gamma_len = spatial.gamma(s_len).detach().cpu().numpy()
        s_len_np = s_len.detach().cpu().numpy()
        seg_xy = 0.5 * (gamma_len[1:] + gamma_len[:-1])
        seg_s = 0.5 * (s_len_np[1:] + s_len_np[:-1])
        d, c, e = gh.quad_length(spatial)
        d_np, c_np = d.detach().cpu().numpy(), c.detach().cpu().numpy()
        _plot_quad_energy(agent_dir, "len_spatial", "E_len",
            curve_dense=gamma_dense, curve_quad=seg_xy, quad_axis=seg_s,
            density=d_np, contrib=c_np, axis_name="s (segment mid)", f_label=r"\|\Delta\gamma\|^2", total_e=e)
    if "tgt" in losses:
        e = gh.energy_target(spatial, p_star).item()
        _plot_target(agent_dir, "tgt_spatial", "E_tgt",
            gamma_dense=gamma_dense, g1=spatial.gamma(one).detach().cpu().numpy(),
            p_star=p_star.detach().cpu().numpy(), total_e=e)
    if "wall" in losses and sdf is not None:
        s_wall = gh._wall_nodes(spatial)
        gamma_wall = spatial.gamma(s_wall).detach().cpu().numpy()
        s_wall_np = s_wall.detach().cpu().numpy()
        d, c, e = gh.quad_wall(spatial, s, sdf, d_wall, wall_x0)
        d_np, c_np = d.detach().cpu().numpy(), c.detach().cpu().numpy()
        _plot_quad_energy(agent_dir, "wall_spatial", "E_wall",
            curve_dense=gamma_dense, curve_quad=gamma_wall, quad_axis=s_wall_np,
            density=d_np, contrib=c_np, axis_name="s",
            f_label=r"\mathrm{clog}(\mathrm{SDF}-d_{\mathrm{wall}})", total_e=e,
            wall_mesh=_wall_mesh(sdf, xy_max, dtype, device))


def _viz_pair_losses(
    out_dir: Path, traj_a: Trajectory, traj_b: Trajectory, *,
    t_coll: Tensor, t_attr: Tensor, coll_tau: float, pair_beta: float, attr_sigma: float,
    duration: float, losses: frozenset[str], n_plot: int, dtype, device,
) -> None:
    if "coll" in losses:
        d, c, e = gh.quad_collision(traj_a, traj_b, t_coll, coll_tau, pair_beta)
        d_np, c_np = d.detach().cpu().numpy(), c.detach().cpu().numpy()
        t_win = torch.linspace(t_coll[0], t_coll[-1], n_plot, dtype=dtype, device=device)
        _plot_quad_pair(out_dir, "coll_two_agent", "E_coll",
            paths_dense=[traj_a.p(t_win).detach().cpu().numpy(), traj_b.p(t_win).detach().cpu().numpy()],
            paths_quad=[traj_a.p(t_coll).detach().cpu().numpy(), traj_b.p(t_coll).detach().cpu().numpy()],
            paths_full=None, quad_axis=t_coll.detach().cpu().numpy(),
            density=d_np, contrib=c_np, f_label=r"h_{\mathrm{coll}}", total_e=e)
    if "attr" in losses:
        d, c, e = gh.quad_attraction(traj_a, traj_b, t_attr, attr_sigma, pair_beta)
        d_np, c_np = d.detach().cpu().numpy(), c.detach().cpu().numpy()
        t_full = torch.linspace(0.0, duration, n_plot, dtype=dtype, device=device)
        t_win = torch.linspace(t_attr[0], t_attr[-1], n_plot, dtype=dtype, device=device)
        _plot_quad_pair(out_dir, "attr_two_agent", f"E_attr [{t_attr[0].item():.2f},{t_attr[-1].item():.2f}]",
            paths_dense=[traj_a.p(t_win).detach().cpu().numpy(), traj_b.p(t_win).detach().cpu().numpy()],
            paths_quad=[traj_a.p(t_attr).detach().cpu().numpy(), traj_b.p(t_attr).detach().cpu().numpy()],
            paths_full=[traj_a.p(t_full).detach().cpu().numpy(), traj_b.p(t_full).detach().cpu().numpy()],
            quad_axis=t_attr.detach().cpu().numpy(),
            density=d_np, contrib=c_np, f_label=r"h_{\mathrm{attr}}", total_e=e)


def viz_losses(
    out_dir: Path,
    trajs: list[Trajectory],
    *,
    losses: tuple[str, ...],
    t: Tensor,
    s: Tensor,
    t_coll: Tensor,
    t_attr: Tensor,
    p_stars: list[Tensor],
    sdf: gh.AnalyticSDF | None,
    d_wall: float,
    wall_x0: float,
    coll_tau: float,
    pair_beta: float,
    attr_sigma: float,
    duration: float,
    vel_min: float,
    vel_max: float,
    vel_beta: float,
    agents: tuple[int, ...] | None = None,
    structure: Trajectory | None = None,
    subdir: str = "",
    n_plot: int | None = None,
) -> None:
    """Quadrature loss plots. ``structure`` adds spline basis/γ/reparam under every agent_*/.

    Pass ``structure`` as the full traj list (one per agent) so EACH agent gets its own
    bspline_basis_knots / gamma_polynomial / reparam_t_to_s figures — not just agent_0.
    A single Trajectory is also accepted (legacy: only agent_0 gets the structure plots).
    """
    n_plot = CONFIG["viz_n_plot"] if n_plot is None else n_plot
    active = frozenset(losses)
    base = out_dir / subdir if subdir else out_dir
    agent_ids = agents if agents is not None else tuple(range(len(trajs)))
    single = active & _SINGLE

    if structure is not None:
        if isinstance(structure, (list, tuple)):
            for k in agent_ids:
                if k < len(structure):
                    _viz_structure(base / f"agent_{k}", structure[k], t=t, s=s, n_plot=n_plot)
        else:
            _viz_structure(base / "agent_0", structure, t=t, s=s, n_plot=n_plot)

    for k in agent_ids:
        if k < len(trajs) and single:
            _viz_agent_losses(
                base / f"agent_{k}", trajs[k], t=t, s=s, p_star=p_stars[k], sdf=sdf,
                d_wall=d_wall, wall_x0=wall_x0, losses=single, v_min=vel_min, v_max=vel_max, vel_beta=vel_beta,
                n_plot=n_plot, xy_max=CONFIG["traj_plot_xy_max"],
            )

    if len(trajs) >= 2 and active & _PAIR:
        _viz_pair_losses(
            base, trajs[0], trajs[1], t_coll=t_coll, t_attr=t_attr,
            coll_tau=coll_tau, pair_beta=pair_beta, attr_sigma=attr_sigma,
            duration=duration, losses=active, n_plot=n_plot, dtype=t.dtype, device=t.device,
        )


def _trajectory_xy(traj: Trajectory, n: int, *, s0: float = 0.0, s1: float = 1.0) -> np.ndarray:
    """Spatial curve γ(s) on [s0, s1] — overlay line only."""
    s0 = float(min(max(s0, 0.0), 1.0))
    s1 = float(min(max(s1, 0.0), 1.0))
    if s1 <= s0:
        s = torch.tensor([s0], dtype=traj.cg.dtype, device=traj.cg.device)
    else:
        s = torch.linspace(s0, s1, n, dtype=traj.cg.dtype, device=traj.cg.device)
    return traj.spatial.gamma(s).detach().cpu().numpy()


def _trajectory_xy_t(traj: Trajectory, n: int) -> np.ndarray:
    """Physical path p(t) at uniform t ∈ [0, T] — dot spacing reflects speed."""
    t = torch.linspace(0.0, traj.duration, n, dtype=traj.cg.dtype, device=traj.cg.device)
    return traj.p(t).detach().cpu().numpy()


def _s_at_T(traj: Trajectory) -> float:
    """Progress s = x(T) reached by time samples (clamped to [0, 1])."""
    tT = torch.tensor(traj.duration, dtype=traj.cg.dtype, device=traj.cg.device)
    return float(min(max(traj.x(tT).reshape(-1)[0].item(), 0.0), 1.0))


def _agent_colors(n: int) -> list[str]:
    base = ("C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9")
    return [base[i % len(base)] for i in range(n)]


def plot_waypoint_init(
    trajs: list[Trajectory],
    waypoints: list[Tensor],
    *,
    out_path: Path,
    p_stars: list[Tensor] | None = None,
    sdf: gh.AnalyticSDF | None = None,
    n_plot: int | None = None,
    n_time_marks: int = 20,
) -> None:
    """Init viz: A* waypoints (dashed) + B-spline γ(s) (solid) + c_g polygon + p(t) dots."""
    plt = require_plt()
    n_plot = CONFIG["viz_n_plot"] if n_plot is None else n_plot
    p_stars = p_stars or []
    colors = _agent_colors(len(trajs))
    curves = [_trajectory_xy(tr, n_plot) for tr in trajs]
    marks = [_trajectory_xy_t(tr, n_time_marks) for tr in trajs]

    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    xy_max = CONFIG["traj_plot_xy_max"]
    if sdf is not None:
        gx_m, gy_m, gz = _wall_mesh(sdf, xy_max, trajs[0].cg.dtype, trajs[0].cg.device)
        ax.contour(gx_m, gy_m, gz, levels=[0.0], colors="k", linewidths=1.2, alpha=0.5)
        ax.contourf(gx_m, gy_m, gz, levels=20, cmap="RdBu", alpha=0.25)
    for k, (xy, pts, tr) in enumerate(zip(curves, marks, trajs)):
        c = colors[k]
        # 1) A* polyline underneath
        if k < len(waypoints):
            wp = waypoints[k].detach().cpu().numpy().reshape(-1, 2)
            ax.plot(
                wp[:, 0], wp[:, 1], ls=(0, (4, 3)), color=c, lw=1.4, alpha=0.55,
                zorder=3, label=rf"agent {k} A* waypoints",
            )
            ax.scatter(
                wp[:, 0], wp[:, 1], s=36, facecolors="none", edgecolors=c,
                marker="D", linewidths=1.0, zorder=5, alpha=0.9,
            )
        # 2) control polygon c_g
        cg = tr.cg.detach().cpu().numpy().reshape(-1, 2)
        ax.plot(
            cg[:, 0], cg[:, 1], ":", color=c, lw=1.0, alpha=0.45,
            zorder=4, label=rf"agent {k} $c_g$ polygon",
        )
        ax.scatter(
            cg[:, 0], cg[:, 1], s=22, c=c, marker="x", linewidths=1.0,
            zorder=5, alpha=0.7,
        )
        # 3) B-spline γ(s) on top (black outline so it stays visible when ≈ polyline)
        ax.plot(xy[:, 0], xy[:, 1], "-", color="k", lw=4.0, alpha=0.35, zorder=6, solid_capstyle="round")
        ax.plot(
            xy[:, 0], xy[:, 1], "-", color=c, lw=2.6, alpha=1.0,
            zorder=7, solid_capstyle="round", label=rf"agent {k} spline $\gamma(s)$",
        )
        ax.scatter(
            pts[:, 0], pts[:, 1], s=14, c=c, marker="o",
            alpha=0.9, zorder=7, linewidths=0, edgecolors="none",
        )
        ax.scatter(
            [pts[0, 0]], [pts[0, 1]], s=90, c=c, marker="o",
            edgecolors="k", linewidths=0.35, zorder=8,
        )
        ax.scatter(
            [pts[-1, 0]], [pts[-1, 1]], s=90, c=c, marker="s",
            edgecolors="k", linewidths=0.35, zorder=8,
        )
        if k < len(p_stars):
            p = p_stars[k].detach().cpu().numpy()
            ax.scatter([p[0]], [p[1]], s=130, c=c, marker="*", zorder=9, label=rf"agent {k} $p^*$")
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(r"init: thick solid = B-spline $\gamma(s)$; dashed = A*; dotted = $c_g$; dots = $p(t)$")
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"  saved {out_path.resolve()}")


def _plot_attraction(ax, trajs: list[Trajectory], attraction_constraints, *,
                     coll_tau: float, n_marks: int = 4) -> bool:
    """Blue circles per attraction group, only inside its own [t0, t1].

    One circle per sampled time (alpha ramps t0 -> t1); radius encloses all members + coll_tau.
    """
    plt = require_plt()
    from matplotlib.patches import Circle

    drawn = False
    for gi, item in enumerate(attraction_constraints or []):
        ids, t0, t1 = gh.parse_attraction_item(item)
        ids = [i for i in ids if 0 <= i < len(trajs)]
        if len(ids) < 2:
            continue
        dt = trajs[ids[0]].cg.dtype
        ts = torch.linspace(float(t0), float(t1), int(n_marks), dtype=dt)
        t_dense = torch.linspace(float(t0), float(t1), 60, dtype=dt)
        for i in ids:                      # in-window path, over the thin line
            seg = trajs[i].p(t_dense).detach().cpu().numpy()
            ax.plot(seg[:, 0], seg[:, 1], "-", color="tab:blue", lw=1.7, alpha=0.75, zorder=8)
        for m, tm in enumerate(ts):
            P = torch.stack([trajs[i].p(tm.reshape(1)).reshape(-1) for i in ids])
            c = P.mean(dim=0)
            r = float((P - c).norm(dim=-1).max()) + float(coll_tau)
            c = c.detach().cpu().numpy()
            a = 0.35 + 0.55 * (m / max(len(ts) - 1, 1))
            ax.add_patch(Circle(
                (c[0], c[1]), r, fill=False, edgecolor="tab:blue", lw=1.5, alpha=a,
                ls="-" if m == len(ts) - 1 else (0, (3, 2)), zorder=9,
            ))
            if m == len(ts) - 1:
                ax.annotate(
                    f"{ids} [{t0:g},{t1:g}]", (c[0], c[1] + r), color="tab:blue",
                    fontsize=6.5, ha="center", va="bottom", zorder=10,
                )
        drawn = True
    return drawn


def plot_trajectory_overlay(
    trajs_before: list[Trajectory],
    trajs_after: list[Trajectory],
    *,
    out_path: Path,
    p_stars: list[Tensor] | None = None,
    sdf: gh.AnalyticSDF | None = None,
    n_plot: int | None = None,
    n_time_marks: int = 20,
    e_before: float | None = None,
    e_after: float | None = None,
    attraction_constraints=None,
    coll_tau: float | None = None,
) -> None:
    """Before (dashed) vs after: solid γ on walked [0,x(T)], faint γ on remainder."""
    plt = require_plt()
    from matplotlib.lines import Line2D

    n_plot = CONFIG["viz_n_plot"] if n_plot is None else n_plot
    p_stars = p_stars or []
    n_agents = len(trajs_before)
    colors = _agent_colors(n_agents)

    before = [_trajectory_xy(tr, n_plot) for tr in trajs_before]
    before_t = [_trajectory_xy_t(tr, n_time_marks) for tr in trajs_before]
    after_t = [_trajectory_xy_t(tr, n_time_marks) for tr in trajs_after]
    after_s_end = [_s_at_T(tr) for tr in trajs_after]

    # Fixed square map area; color-id legend sits in the right margin (does not shrink axes).
    fig = plt.figure(figsize=(11.4, 10.0))
    ax = fig.add_axes([0.07, 0.07, 0.80, 0.86])
    xy_max = CONFIG["traj_plot_xy_max"]
    if sdf is not None:
        gx_m, gy_m, gz = _wall_mesh(sdf, xy_max, trajs_before[0].cg.dtype, trajs_before[0].cg.device)
        ax.contour(gx_m, gy_m, gz, levels=[0.0], colors="k", linewidths=0.9, alpha=0.5)
        ax.contourf(gx_m, gy_m, gz, levels=20, cmap="RdBu", alpha=0.25)
    for k, xy0 in enumerate(before):
        c = colors[k]
        tr_after = trajs_after[k]
        s_end = after_s_end[k]
        n_walk = max(2, int(round(n_plot * max(s_end, 1e-6))))
        n_rest = max(2, n_plot - n_walk + 1)
        xy_walk = _trajectory_xy(tr_after, n_walk, s0=0.0, s1=s_end)
        ax.plot(xy0[:, 0], xy0[:, 1], "--", color=c, lw=0.7, alpha=0.4)
        ax.plot(xy_walk[:, 0], xy_walk[:, 1], "-", color=c, lw=0.95)
        if s_end < 1.0 - 1e-6:
            xy_rest = _trajectory_xy(tr_after, n_rest, s0=s_end, s1=1.0)
            ax.plot(xy_rest[:, 0], xy_rest[:, 1], "-", color=c, lw=0.7, alpha=0.4)
        for pts, alpha in ((before_t[k], 0.5), (after_t[k], 0.9)):
            ax.scatter(
                pts[:, 0], pts[:, 1], s=6, c=c, marker="o",
                alpha=alpha, zorder=4, linewidths=0, edgecolors="none",
            )
            ax.scatter(
                [pts[0, 0]], [pts[0, 1]], s=32, c=c, marker="o",
                edgecolors="k", linewidths=0.25, zorder=7, alpha=alpha,
            )
            ax.scatter(
                [pts[-1, 0]], [pts[-1, 1]], s=32, c=c, marker="s",
                edgecolors="k", linewidths=0.25, zorder=7, alpha=alpha,
            )
        if k < len(p_stars):
            p = p_stars[k].detach().cpu().numpy()
            ax.scatter([p[0]], [p[1]], s=55, c=c, marker="*", zorder=6)

    tau = CONFIG["coll_tau"] if coll_tau is None else coll_tau
    has_attr = _plot_attraction(ax, trajs_after, attraction_constraints, coll_tau=float(tau))

    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    e_txt = ""
    if e_before is not None and e_after is not None:
        e_txt = f"   ($E$: {e_before:.4g} → {e_after:.4g})"
    ax.set_title(
        rf"after: solid = walked $\gamma([0,x(T)])$, faint = rest; "
        rf"dots = $p(t)${e_txt}"
    )
    handles = [Line2D([0], [0], color=colors[k], lw=2.0, label=str(k)) for k in range(n_agents)]
    if has_attr:
        handles.append(Line2D([0], [0], color="tab:blue", lw=1.6, label="attr"))
    fig.legend(
        handles=handles,
        title="id",
        fontsize=9,
        title_fontsize=9,
        loc="center left",
        bbox_to_anchor=(0.885, 0.5),
        frameon=True,
        handlelength=1.1,
        labelspacing=0.3,
        borderaxespad=0.0,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    print(f"  saved {out_path.resolve()}")
