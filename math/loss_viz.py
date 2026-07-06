"""Loss energy visualization: plots and print helpers only.

Callers compute energies/grad/Hessian elsewhere; pass tensors here to plot.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from utils import CONFIG

from trajectory import SpatialCurve, Trajectory

import grad_hess as gh


def _max_abs_err(a: Tensor, b: Tensor) -> float:
    return (a - b).abs().max().item()


def _rel_err(a: Tensor, b: Tensor, eps: float = 1e-12) -> float:
    return (a - b).norm().item() / (a.norm().item() + b.norm().item() + eps)


def cg_labels(n_rows: int) -> list[str]:
    return [f"cg{k}{a}" for k in range(n_rows) for a in ("x", "y")]


def cd_labels(n: int) -> list[str]:
    return [f"cd{k}" for k in range(n)]


def param_labels(n_cg_rows: int, n_cd: int) -> list[str]:
    return cg_labels(n_cg_rows) + cd_labels(n_cd)


def print_section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def print_array(name: str, arr: Tensor, labels: list[str] | None = None, decimals: int = 4) -> None:
    a = arr.detach().cpu().reshape(-1).tolist()
    print(f"\n{name}  shape={tuple(arr.shape)}  sum={sum(a):.{decimals}f}")
    if labels is None:
        labels = [f"[{i}]" for i in range(len(a))]
    width = max(len(l) for l in labels) + 1
    for lab, val in zip(labels, a):
        print(f"  {lab:>{width}}  {val:.{decimals}f}")


def print_matrix(
    name: str,
    M: Tensor,
    row_labels: list[str] | None = None,
    col_labels: list[str] | None = None,
    decimals: int = 4,
) -> None:
    M = M.detach().cpu()
    n, m = M.shape
    row_labels = row_labels or [f"r{i}" for i in range(n)]
    col_labels = col_labels or [f"c{j}" for j in range(m)]
    print(f"\n{name}  shape=({n}, {m})")
    col_w = max(len(c) for c in col_labels) + 1
    header = " " * (max(len(r) for r in row_labels) + 1)
    print(header + "".join(f"{c:>{col_w + decimals + 3}}" for c in col_labels))
    for i in range(n):
        row = f"{row_labels[i]:>{len(header)-1}}"
        for j in range(m):
            row += f"{M[i, j].item():>{col_w + decimals + 3}.{decimals}f}"
        print(row)


def print_quadrature(axis_name: str, nodes: Tensor, decimals: int = 4, max_rows: int = 6) -> None:
    w = gh.quad_weights(nodes)
    n = nodes.numel()
    h = (nodes[-1] - nodes[0]).item() / max(n - 1, 1)
    print(f"\nQuadrature on {axis_name}: [{nodes[0].item():.{decimals}f}, {nodes[-1].item():.{decimals}f}]  N={n}")
    print(f"  h = {h:.{decimals}f}   sum(w) = {w.sum().item():.{decimals}f}  (= interval length)")
    print(f"  (grad/Hessian sum over all {n} nodes — autograd uses the same nodes)")
    if n <= max_rows:
        indices = range(n)
    else:
        half = max_rows // 2
        indices = list(range(half)) + list(range(n - (max_rows - half), n))
    for i in indices:
        print(f"  i={i:3d}  {axis_name}={nodes[i].item():.{decimals}f}  w={w[i].item():.{decimals}f}")
    if n > max_rows:
        print(f"  ... {n - max_rows} more nodes omitted from print (still used in E, grad, Hessian)")


def print_energy_total(name: str, total_e: float, decimals: int) -> None:
    print(f"\n{name} = {total_e:.{decimals}e}   (= sum of plotted quad contributions)")


def print_grad_hess_check(
    name: str, g_auto: Tensor, g_ana: Tensor, H_auto: Tensor, H_ana: Tensor, decimals: int
) -> None:
    d = decimals
    print(f"\n{name} autograd vs analytical:")
    print(f"  grad max|Δ| = {_max_abs_err(g_auto, g_ana):.{d}e}   rel = {_rel_err(g_auto, g_ana):.{d}e}")
    print(f"  hess max|Δ| = {_max_abs_err(H_auto, H_ana):.{d}e}   rel = {_rel_err(H_auto, H_ana):.{d}e}")


def velocity_density_contrib(
    traj: Trajectory, t: Tensor, *, v_target: float = 0.0, eps: float = 1e-12
) -> tuple[Tensor, Tensor, float]:
    density = (traj.p_dot(t).norm(dim=-1).clamp_min(eps) - v_target).square()
    contrib = gh.quad_weights(t) * density
    return density, contrib, contrib.sum().item()


def length_density_contrib(spatial: SpatialCurve, s: Tensor) -> tuple[Tensor, Tensor, float]:
    density = spatial.gamma_s(s).square().sum(dim=-1)
    contrib = gh.quad_weights(s) * density
    return density, contrib, contrib.sum().item()


def wall_density_contrib(
    spatial: SpatialCurve, s: Tensor, sdf: gh.AnalyticSDF, d_wall: float, x0: float
) -> tuple[Tensor, Tensor, float]:
    density = s.new_zeros(s.shape)
    for j in range(s.numel()):
        xi = sdf.distance(spatial.gamma(s[j])) - d_wall
        density[j] = gh.clog(xi, x0)
    contrib = gh.quad_weights(s) * density
    return density, contrib, contrib.sum().item()


def collision_density_contrib(
    ta: Trajectory, tb: Trajectory, t: Tensor, tau: float, beta: float
) -> tuple[Tensor, Tensor, float]:
    d2 = (ta.p(t) - tb.p(t)).square().sum(dim=-1)
    density = gh.h_coll(d2, tau, beta)
    contrib = gh.quad_weights(t) * density
    return density, contrib, contrib.sum().item()


def attraction_density_contrib(
    ta: Trajectory, tb: Trajectory, t: Tensor, sigma: float, beta: float
) -> tuple[Tensor, Tensor, float]:
    d2 = (ta.p(t) - tb.p(t)).square().sum(dim=-1)
    density = gh.h_attr(d2, sigma, beta)
    contrib = gh.quad_weights(t) * density
    return density, contrib, contrib.sum().item()


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib required for --viz  (pip install matplotlib)") from exc
    return plt


def _save_fig(out_dir: Path, name: str) -> None:
    plt = _require_matplotlib()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()
    print(f"  saved {path}")


def _scatter_energy(ax, xy: "np.ndarray", contrib: "np.ndarray", *, size_base: float = 40.0, label: str = "quad nodes"):
    import numpy as np

    plt = _require_matplotlib()
    c = np.asarray(contrib, dtype=float)
    c_pos = np.maximum(c, 0.0)
    sizes = size_base + size_base * 2.5 * (c_pos / max(c_pos.max(), 1e-30))
    return ax.scatter(
        xy[:, 0], xy[:, 1], s=sizes, c=c, cmap="hot",
        norm=plt.Normalize(vmin=0, vmax=max(c.max(), 1e-30)),
        edgecolors="k", linewidths=0.25, zorder=5, label=label,
    )


def _bar_integrand_panel(
    ax,
    axis_vals: "np.ndarray",
    values: "np.ndarray",
    *,
    axis_name: str,
    f_label: str,
    weighted: bool,
    total_e: float | None = None,
) -> None:
    import numpy as np

    x = np.asarray(axis_vals, dtype=float)
    y = np.asarray(values, dtype=float)
    if x.size > 1:
        bw = 0.85 * (x[-1] - x[0]) / (x.size - 1)
    else:
        bw = 0.05
    if weighted:
        ax.bar(x, y, width=bw, color="C3", alpha=0.75, edgecolor="k", linewidth=0.3, label=r"$w_i f_i$")
        ax.set_ylabel(rf"$w_i \cdot {f_label}$")
        cum_ylabel = "cumulative E"
        box = rf"$E = \sum_i w_i f_i = {total_e:.4g}$"
    else:
        ax.bar(x, y, width=bw, color="C3", alpha=0.75, edgecolor="k", linewidth=0.3, label=r"$f_i$")
        ax.set_ylabel(rf"${f_label}$")
        cum_ylabel = r"cumulative $\sum f_i$"
        e_note = f"  ($E={total_e:.4g}$ with weights)" if total_e is not None else ""
        box = rf"$\sum_i f_i = {y.sum():.4g}${e_note}"
    ax.set_xlabel(axis_name)
    ax.grid(True, axis="y", alpha=0.3)
    cum = np.cumsum(y)
    ax2 = ax.twinx()
    ax2.plot(x, cum, "C0-o", ms=2.5, lw=1.5, label=r"$\sum_{j\le i} w_j f_j$" if weighted else r"$\sum_{j\le i} f_j$")
    ax2.set_ylabel(cum_ylabel)
    ax2.tick_params(axis="y")
    ax.text(
        0.02, 0.98, box,
        transform=ax.transAxes, va="top", ha="left", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
    )


def plot_spatial_energy(
    *,
    curve_dense: "np.ndarray",
    curve_quad: "np.ndarray",
    quad_axis: "np.ndarray",
    contrib: "np.ndarray",
    density: "np.ndarray",
    axis_name: str,
    density_label: str,
    title: str,
    total_e: float,
    out_dir: Path,
    fname: str,
    extra_points: dict[str, Tensor] | None = None,
    wall_fn=None,
    s_quad: Tensor | None = None,
    spatial: SpatialCurve | None = None,
) -> None:
    import numpy as np

    plt = _require_matplotlib()
    xy_max = CONFIG["traj_plot_xy_max"]
    contrib_np = np.asarray(contrib, dtype=float)
    density_np = np.asarray(density, dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))

    ax = axes[0]
    ax.plot(curve_dense[:, 0], curve_dense[:, 1], "-", color="0.82", lw=2, zorder=1)
    sc = _scatter_energy(ax, curve_quad, density_np, label=rf"quad ({len(density_np)} pts)")
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label=rf"$f_i={density_label}$")
    if extra_points:
        for label, pt in extra_points.items():
            p = pt.detach().cpu().numpy().reshape(2)
            ax.scatter([p[0]], [p[1]], s=120, marker="*", c="C0", zorder=6, label=label)
    if wall_fn is not None and spatial is not None and s_quad is not None:
        hi = xy_max
        gx = np.linspace(0.0, hi, 80)
        gy = np.linspace(0.0, hi, 80)
        GX, GY = np.meshgrid(gx, gy)
        pts = torch.tensor(np.stack([GX.ravel(), GY.ravel()], axis=1), dtype=s_quad.dtype)
        D = wall_fn.distance(pts).reshape(GX.shape).detach().cpu().numpy()
        ax.contour(GX, GY, D, levels=[0.0], colors="k", linestyles="--", linewidths=1.2)
        ax.contourf(GX, GY, D, levels=[0, 0.05, 0.1, 0.2], alpha=0.12, cmap="Reds")
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(rf"color/size = $f_i$  ($f_i={density_label}$)")
    ax.legend(fontsize=7, loc="best")

    _bar_integrand_panel(
        axes[1], quad_axis, density_np,
        axis_name=axis_name, f_label=density_label, weighted=False, total_e=total_e,
    )
    axes[1].set_title("integrand $f_i$ (before $w_i$)")

    _bar_integrand_panel(
        axes[2], quad_axis, contrib_np,
        axis_name=axis_name, f_label=density_label, weighted=True, total_e=total_e,
    )
    axes[2].set_title("quadrature $w_i f_i$")

    e_txt = rf"$\sum f_i={density_np.sum():.4g}$,  $E={total_e:.4g}$"
    fig.suptitle(title + f"   ({e_txt})", fontsize=10)
    _save_fig(out_dir, fname)


def plot_velocity_energy(
    traj: Trajectory,
    t_quad: Tensor,
    contrib: Tensor,
    density: Tensor,
    total_e: float,
    *,
    title: str,
    out_dir: Path,
    fname: str,
    n_plot: int = 120,
) -> None:
    import numpy as np

    plt = _require_matplotlib()
    xy_max = CONFIG["traj_plot_xy_max"]
    contrib_np = contrib.detach().cpu().numpy()
    density_np = density.detach().cpu().numpy()
    t_np = t_quad.detach().cpu().numpy()
    t0, t1 = t_np[0], t_np[-1]
    t_dense = torch.linspace(t0, t1, n_plot, dtype=t_quad.dtype, device=t_quad.device)
    p_dense = traj.p(t_dense).detach().cpu().numpy()
    p_q = traj.p(t_quad).detach().cpu().numpy()
    f_label = r"\|\dot p\|^2"

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))

    ax = axes[0]
    ax.plot(p_dense[:, 0], p_dense[:, 1], "-", color="0.82", lw=2)
    sc = _scatter_energy(ax, p_q, density_np, label=rf"$p(t_i)$ quad ({len(t_np)})")
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label=rf"$f_i={f_label}$")
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(rf"$p(t)$; color/size = $f_i$")
    ax.legend(fontsize=7)

    _bar_integrand_panel(
        axes[1], t_np, density_np,
        axis_name="t", f_label=f_label, weighted=False, total_e=total_e,
    )
    axes[1].set_title("integrand $f_i$ (before $w_i$)")

    _bar_integrand_panel(
        axes[2], t_np, contrib_np,
        axis_name="t", f_label=f_label, weighted=True, total_e=total_e,
    )
    axes[2].set_title("quadrature $w_i f_i$")

    e_txt = rf"$\sum f_i={density_np.sum():.4g}$,  $E_{{\mathrm{{vel}}}}={total_e:.4g}$"
    fig.suptitle(title + f"   ({e_txt})", fontsize=10)
    _save_fig(out_dir, fname)


def plot_pair_energy(
    trajs: list[Trajectory],
    t_quad: Tensor,
    contrib: Tensor,
    density: Tensor,
    *,
    density_label: str,
    title: str,
    total_e: float,
    out_dir: Path,
    fname: str,
    n_plot: int = 120,
    t_plot_full: tuple[float, float] | None = None,
) -> None:
    import numpy as np

    plt = _require_matplotlib()
    xy_max = CONFIG["traj_plot_xy_max"]
    contrib_np = contrib.detach().cpu().numpy()
    density_np = density.detach().cpu().numpy()
    t_np = t_quad.detach().cpu().numpy()
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))
    ax = axes[0]
    colors = ("C0", "C1")
    last_sc = None
    for idx, traj in enumerate(trajs):
        if t_plot_full is not None:
            t_all = torch.linspace(t_plot_full[0], t_plot_full[1], n_plot, dtype=t_quad.dtype, device=t_quad.device)
            p_all = traj.p(t_all).detach().cpu().numpy()
            ax.plot(p_all[:, 0], p_all[:, 1], "--", color=colors[idx], lw=1.2, alpha=0.45)
        t_dense = torch.linspace(t_quad[0], t_quad[-1], n_plot, dtype=t_quad.dtype, device=t_quad.device)
        p_dense = traj.p(t_dense).detach().cpu().numpy()
        p_q = traj.p(t_quad).detach().cpu().numpy()
        lbl = rf"agent {idx}" + (r" (E window)" if t_plot_full else r" $\gamma^{(" + str(idx) + r")}(s(t))$")
        ax.plot(p_dense[:, 0], p_dense[:, 1], "-", color=colors[idx], lw=2.5, label=lbl)
        last_sc = _scatter_energy(ax, p_q, density_np, size_base=22.0, label=rf"agent {idx} quad")
    if last_sc is not None:
        fig.colorbar(last_sc, ax=ax, fraction=0.046, pad=0.04, label=rf"$f_i$")
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if t_plot_full is not None:
        ax.set_title(r"2D trajectories: dashed=full $[0,T]$, solid=window; color/size=$f_i$")
    else:
        ax.set_title(r"2D trajectories; color/size = $f_i$")
    ax.legend(fontsize=8, loc="best")

    _bar_integrand_panel(
        axes[1], t_np, density_np,
        axis_name="t", f_label=density_label, weighted=False, total_e=total_e,
    )
    axes[1].set_title("integrand $f_i$ (before $w_i$)")

    _bar_integrand_panel(
        axes[2], t_np, contrib_np,
        axis_name="t", f_label=density_label, weighted=True, total_e=total_e,
    )
    axes[2].set_title("quadrature $w_i f_i$")

    e_txt = rf"$\sum f_i={density_np.sum():.4g}$,  $E={total_e:.4g}$"
    fig.suptitle(title + f"   ({e_txt})", fontsize=10)
    _save_fig(out_dir, fname)


def plot_target_energy(
    spatial: SpatialCurve,
    p_star: Tensor,
    *,
    title: str,
    total_e: float,
    out_dir: Path,
    fname: str,
    n_plot: int = 120,
) -> None:
    plt = _require_matplotlib()
    xy_max = CONFIG["traj_plot_xy_max"]
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=spatial.cg.dtype, device=spatial.cg.device)
    gamma = spatial.gamma(s_dense).detach().cpu().numpy()
    g1 = spatial.gamma(torch.tensor(1.0, dtype=spatial.cg.dtype, device=spatial.cg.device)).detach().cpu().numpy()
    p = p_star.detach().cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    ax = axes[0]
    ax.plot(gamma[:, 0], gamma[:, 1], "-", color="C0", lw=2, label=r"$\gamma(s)$")
    ax.scatter([g1[0]], [g1[1]], s=100, c="red", marker="s", zorder=5, label=r"$\gamma(1)$")
    ax.scatter([p[0]], [p[1]], s=120, c="C0", marker="*", zorder=6, label=r"$p^*$")
    ax.annotate("", xy=(p[0], p[1]), xytext=(g1[0], g1[1]),
                arrowprops=dict(arrowstyle="->", color="k", lw=2))
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(rf"$E_{{\mathrm{{tgt}}}}=\|\gamma(1)-p^*\|^2={total_e:.4g}$  (no quadrature)")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.bar(["E_tgt"], [total_e], color="C3", edgecolor="k")
    ax.set_ylabel("energy")
    ax.set_title("scalar target energy (single endpoint)")
    ax.grid(True, axis="y", alpha=0.3)
    delta = g1 - p
    ax.text(0, total_e, rf"$\Delta=({delta[0]:+.3g},{delta[1]:+.3g})$", ha="center", va="bottom", fontsize=9)

    fig.suptitle(title, fontsize=10)
    _save_fig(out_dir, fname)
