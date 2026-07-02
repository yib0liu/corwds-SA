"""Spline trajectory structure visualization (knots/basis, γ(s), reparam chain)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from bspline import Bspline, n_cp2n_spans, n_spans2n_cp
from trajectory import SpatialCurve, TemporalReparam, Trajectory
from utils import CONFIG


def _viz_print_section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def _viz_print_array(name: str, arr: Tensor, labels: list[str] | None = None, decimals: int = 4) -> None:
    a = arr.detach().cpu().reshape(-1).tolist()
    print(f"\n{name}  shape={tuple(arr.shape)}  sum={sum(a):.{decimals}f}")
    if labels is None:
        labels = [f"[{i}]" for i in range(len(a))]
    width = max(len(l) for l in labels) + 1
    for lab, val in zip(labels, a):
        print(f"  {lab:>{width}}  {val:.{decimals}f}")


def _viz_require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib required for spline viz  (pip install matplotlib)") from exc
    return plt


def _viz_save_fig(out_dir: Path, name: str) -> None:
    plt = _viz_require_matplotlib()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()
    print(f"  saved {path}")


def _span_intervals(U: Tensor, k: int, n: int) -> list[tuple[float, float]]:
    p = k - 1
    return [(float(U[p + i].item()), float(U[p + i + 1].item())) for i in range(n - k + 1)]


def _bspline_spans(bs: Bspline) -> list[tuple[float, float]]:
    return _span_intervals(bs.knots, bs.k, bs.n)


def _print_bspline(bs: Bspline, name: str, *, decimals: int = 6) -> None:
    k, n, U = bs.k, bs.n, bs.knots
    spans = _bspline_spans(bs)
    print(f"\n{name}")
    print(f"  k={k}  degree={k-1}  n={n} CP  n_spans={n_cp2n_spans(k, n)}")
    print(f"  rule: open clamped uniform on [0,1];  inner knots in (0,1): max(0, n-k)={max(0, n - k)}")
    print(f"  param domain [U[{k-1}], U[{n}]] = [{U[k - 1].item():.{decimals}f}, {U[n].item():.{decimals}f}]")
    for si, (lo, hi) in enumerate(spans):
        print(f"  span {si}: u in [{lo:.{decimals}f}, {hi:.{decimals}f}]  (degree-{k-1} piece)")
    labels = [f"U[{i}]" for i in range(U.numel())]
    _viz_print_array(f"  knot vector (length n+k={U.numel()})", U, labels, decimals)
    u_test = torch.tensor([0.0, 0.5, 1.0])
    B = bs.basis_ders(u_test, max_deriv=0)[0]
    for ui, row in zip(u_test, B):
        print(f"  partition of unity at u={ui.item():.{decimals}f}: sum N_i = {row.sum().item():.{decimals}f}")


def _plot_bspline_basis_spans(bs: Bspline, ax, *, n_plot: int = 300, title: str = "") -> None:
    k, n = bs.k, bs.n
    spans = _bspline_spans(bs)
    u = torch.linspace(0.0, 1.0, n_plot)
    B = bs.basis_ders(u, max_deriv=0)[0].detach().cpu().numpy()
    u_np = u.detach().cpu().numpy()

    for si, (lo, hi) in enumerate(spans):
        ax.axvspan(lo, hi, alpha=0.18, color=f"C{si}", zorder=0, label=rf"span {si}: $[{lo:g},{hi:g}]$")
        if si > 0:
            ax.axvline(lo, color="k", lw=2.0, ls="--", alpha=0.85, zorder=1)
            ax.text(lo, 1.02, rf"break@{lo:g}", fontsize=8, ha="center", va="bottom", color="k")

    for i in range(n):
        ax.plot(u_np, B[:, i], "-", color=f"C{(i + 2) % 10}", lw=1.8, zorder=2, label=rf"$N_{{{i},{k}}}$")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel(r"parameter $u$")
    ax.set_ylabel(r"basis value")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.set_title(title or rf"$k={k}$, $n={n}$, {n_cp2n_spans(k, n)} spans (shaded = polynomial pieces)", fontsize=9)


def _plot_knot_vector_all(bs: Bspline, ax, *, title: str = "") -> None:
    k, n, U = bs.k, bs.n, bs.knots
    j = list(range(U.numel()))
    kv = U.detach().cpu().numpy()

    ax.stem(j, kv, linefmt="C0-", markerfmt="C0o", basefmt=" ", label="U[j]")
    for jj, v in enumerate(kv):
        ax.annotate(f"{v:g}", (jj, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7)

    for si, (lo, hi) in enumerate(_bspline_spans(bs)):
        ax.axhspan(lo, hi, alpha=0.08, color=f"C{si}", zorder=0)

    ax.set_xlim(-0.5, U.numel() - 0.5)
    ax.set_ylim(-0.08, 1.12)
    ax.set_xticks(j)
    ax.set_xlabel(r"knot index $j$  (vector length $n+k$)")
    ax.set_ylabel(r"$U[j]$")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_title(
        title
        or rf"all {U.numel()} knots (clamped: $U[0..{k-1}]={kv[0]:g}$, $U[{n}..{U.numel()-1}]={kv[-1]:g}$)",
        fontsize=9,
    )


def viz_bspline_basis_knots(
    out_dir: Path,
    *,
    spatial_bs: Bspline,
    temporal_bs: Bspline,
    decimals: int,
    n_plot: int,
) -> None:
    n_plot = max(n_plot, 200)
    _viz_print_section("VIZ: B-spline knots & basis functions (spatial + temporal)")
    _print_bspline(spatial_bs, "Spatial γ(s)", decimals=decimals)
    _print_bspline(temporal_bs, "Temporal x(t)  (internal u=t/T)", decimals=decimals)

    plt = _viz_require_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), gridspec_kw={"height_ratios": [1.4, 1.0]})
    sk, sn = spatial_bs.k, spatial_bs.n
    tk, tn = temporal_bs.k, temporal_bs.n
    _plot_bspline_basis_spans(
        spatial_bs, axes[0, 0], n_plot=n_plot,
        title=rf"Spatial $\gamma(s)$: {n_cp2n_spans(sk, sn)} spans",
    )
    _plot_bspline_basis_spans(
        temporal_bs, axes[0, 1], n_plot=n_plot,
        title=rf"Temporal $x(t)$: {n_cp2n_spans(tk, tn)} spans",
    )
    _plot_knot_vector_all(
        spatial_bs, axes[1, 0],
        title=rf"Spatial knots ($n+k={sn + sk}$ entries)",
    )
    _plot_knot_vector_all(
        temporal_bs, axes[1, 1],
        title=rf"Temporal knots ($n+k={tn + tk}$ entries)",
    )
    fig.suptitle(
        r"Top: basis on $u$ with shaded polynomial spans;  bottom: full knot vector $U[j]$"
        + "\n"
        + r"(clamped repeats at $0$ and $1$ collapse on the top plot; see bottom for all indices)",
        fontsize=10,
    )
    _viz_save_fig(out_dir, "bspline_basis_knots")


def _gamma_formula_text(spatial: SpatialCurve) -> str:
    k, n = spatial.k, spatial.n
    return (
        rf"$\gamma(s)=\sum_{{i=0}}^{{{n-1}}} N_{{i,{k}}}(s)\,P_i$  "
        rf"(order $k={k}$, degree ${k - 1}$, $n={n}$ CP)"
        + "\n"
        + r"$s\in[0,1]\;\mapsto\;\gamma(s)\in\mathbb{R}^2$  (open clamped B-spline)"
    )


def _plot_spatial_polynomial(
    spatial: SpatialCurve,
    *,
    out_dir: Path,
    fname: str = "gamma_polynomial",
    n_plot: int = 200,
    s_quad: Tensor | None = None,
    title: str = "Spatial B-spline γ(s)",
    spatial_cp: Tensor | None = None,
) -> None:
    plt = _viz_require_matplotlib()
    dtype, device = spatial.cg.dtype, spatial.cg.device
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=dtype, device=device)
    gamma = spatial.gamma(s_dense).detach().cpu().numpy()

    if s_quad is None:
        s_quad = torch.linspace(0.0, 1.0, 8, dtype=dtype, device=device)
    gamma_q = spatial.gamma(s_quad).detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    if spatial_cp is not None:
        cp = spatial_cp.detach().cpu().numpy()
        ax.plot(cp[:, 0], cp[:, 1], "--", color="0.55", lw=1.2, zorder=2, label="B-spline control polygon")
        ax.scatter(cp[:, 0], cp[:, 1], s=70, c="0.45", marker="D", zorder=3, edgecolors="k", linewidths=0.4, label=f"{cp.shape[0]} control pts")
    ax.plot(gamma[:, 0], gamma[:, 1], "-", color="C0", lw=2.5, label=r"$\gamma(s)$, $s\in[0,1]$")
    ax.scatter(gamma_q[:, 0], gamma_q[:, 1], s=45, c="C3", zorder=5, edgecolors="k", linewidths=0.3, label="sample s")
    ax.scatter([gamma[0, 0]], [gamma[0, 1]], s=100, c="green", marker="o", zorder=6, label=r"$s=0$")
    ax.scatter([gamma[-1, 0]], [gamma[-1, 1]], s=100, c="red", marker="s", zorder=6, label=r"$s=1$")
    mid = n_plot // 3
    ax.annotate(
        "", xy=(gamma[mid + 5, 0], gamma[mid + 5, 1]),
        xytext=(gamma[mid, 0], gamma[mid, 1]),
        arrowprops=dict(arrowstyle="->", color="C0", lw=2),
    )
    ax.text(gamma[mid + 2, 0], gamma[mid + 2, 1], r"$s\uparrow$", fontsize=10, color="C0")
    xy_max = CONFIG["traj_plot_xy_max"]
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("plane x")
    ax.set_ylabel("plane y")
    ax.set_title(r"$\gamma(s)$ in the plane  ($p(t)=\gamma(x(t))$ later)")
    ax.legend(fontsize=8, loc="best")
    fig.suptitle(title + "\n" + _gamma_formula_text(spatial), fontsize=10)
    _viz_save_fig(out_dir, fname)


def _plot_reparam_t_to_s(
    traj: Trajectory,
    t_quad: Tensor,
    *,
    out_dir: Path,
    fname: str = "reparam_t_to_s",
    n_plot: int = 120,
    reparam_cp: Tensor | None = None,
    n_temporal_cp: int | None = None,
) -> None:
    import numpy as np

    plt = _viz_require_matplotlib()
    t0, t1 = t_quad[0].item(), t_quad[-1].item()
    t_dense = torch.linspace(t0, t1, n_plot, dtype=t_quad.dtype, device=t_quad.device)
    t_q = t_quad.detach().cpu().numpy()
    x_q = traj.x(t_quad).detach().cpu().numpy()
    p_q = traj.p(t_quad).detach().cpu().numpy()
    x_dense = traj.x(t_dense).detach().cpu().numpy()
    t_dense_np = t_dense.cpu().numpy()
    t_norm = (t_q - t0) / max(t1 - t0, 1e-12)
    n_q = t_quad.numel()
    cmap = plt.cm.viridis(t_norm)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    ax = axes[0]
    ax.plot(t_dense_np, x_dense, "-", color="C2", lw=2, label=r"$x(t)$ spline")
    if reparam_cp is not None:
        cp = reparam_cp.detach().cpu().numpy()
        t_cp = np.linspace(t0, t1, cp.shape[0])
        ax.plot(t_cp, cp, "--", color="C3", lw=1.2, alpha=0.75, label=f"{cp.shape[0]}-pt B-spline CP polyline")
        ax.scatter(t_cp, cp, s=45, c="C3", edgecolors="k", linewidths=0.3, zorder=3)
    for i in range(n_q):
        ax.scatter([t_q[i]], [x_q[i]], s=55, c=[cmap[i]], edgecolors="k", linewidths=0.3, zorder=4)
    for ti in t_q:
        ax.axvline(ti, color="0.9", lw=0.35, zorder=0)
    ax.set_xlabel("time  t")
    ax.set_ylabel(r"$x(t)$  (= parameter $s$)")
    ax.set_title(
        rf"① $c_d$:  $t \mapsto x(t)$  "
        + (rf"({n_temporal_cp}-pt spline)" if reparam_cp is not None else r"(linear $t/T$)")
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.axhline(0, color="k", lw=1)
    ax.plot([0, 1], [0, 0], "k-", lw=2)
    ax.scatter(x_q, np.zeros_like(x_q), s=55, c=cmap, edgecolors="k", linewidths=0.3, zorder=4)
    ax.scatter([0], [0], s=80, c="green", marker="o", zorder=5, label=r"$s=0$")
    ax.scatter([1], [0], s=80, c="red", marker="s", zorder=5, label=r"$s=1$")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.15, 0.15)
    ax.set_yticks([])
    ax.set_xlabel(r"parameter  $s = x(t)$")
    ax.set_title(r"② same numbers as $s$ on $[0,1]$")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[2]
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=t_quad.dtype, device=t_quad.device)
    gamma_dense = traj.spatial.gamma(s_dense).detach().cpu().numpy()
    ax.plot(
        gamma_dense[:, 0], gamma_dense[:, 1], "-", color="C0", lw=2,
        label=r"$\gamma(s)$ uniform $s\in[0,1]$",
    )
    for i in range(n_q):
        ax.scatter([p_q[i, 0]], [p_q[i, 1]], s=55, c=[cmap[i]], edgecolors="k", linewidths=0.3, zorder=4,
                   label=r"$p(t_i)=\gamma(x(t_i))$" if i == 0 else None)
    xy_max = CONFIG["traj_plot_xy_max"]
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("plane x")
    ax.set_ylabel("plane y")
    ax.set_title(r"③ $\gamma(s)$ + $p(t)=\gamma(x(t))$ at uniform $t_i$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(
        r"Reparameterization:  $t \to x(t)=s \to p(t)=\gamma(x(t))=\gamma(s)$  ($c_d$ then $c_g$)"
        + "\n(same color = same $t_i$; dots on $\gamma(s)$; non-uniform spacing = effect of $x(t)$)",
        fontsize=10,
    )
    _viz_save_fig(out_dir, fname)


def _cg_labels(n_rows: int) -> list[str]:
    return [f"cg{k}{a}" for k in range(n_rows) for a in ("x", "y")]


def _cd_labels(n: int) -> list[str]:
    return [f"cd{k}" for k in range(n)]


def run_spline_viz(
    out_dir: Path,
    traj: Trajectory,
    *,
    duration: float,
    reparam: str,
    label: str | None,
    n_t: int,
    n_s: int,
    n_plot: int,
    decimals: int,
) -> None:
    """Knots/basis, γ(s) curve, and t→x(t)→γ(s) chain (trajectory structure only).

    If ``label`` is set (e.g. ``agent_A``), PNGs go under ``out_dir/label/``.
    """
    save_dir = Path(out_dir) / label if label else Path(out_dir)
    spatial = traj.spatial
    temporal = traj.temporal
    t = torch.linspace(0.0, duration, n_t)
    s = torch.linspace(0.0, 1.0, n_s)

    if label:
        _viz_print_section(
            f"VIZ: spline structure [{label}]  "
            f"spatial n={traj.cg.shape[0]}  temporal n={traj.cd.numel()}"
        )

    if reparam == "spline":
        assert isinstance(temporal, TemporalReparam)
        temporal_bs: Bspline = temporal
    else:
        temporal_bs = Bspline(spatial.k, n_spans2n_cp(CONFIG["n_spans_temporal"], spatial.k))

    viz_bspline_basis_knots(
        save_dir, spatial_bs=spatial, temporal_bs=temporal_bs,
        decimals=decimals, n_plot=n_plot,
    )

    _viz_print_section("VIZ: spatial B-spline γ(s)  (2D curve, drawn FIRST)")
    k, n = spatial.k, spatial.n
    labels = _cg_labels(traj.cg.shape[0])
    print(f"\nγ(s): open clamped B-spline (k={k}, n={n}, degree={k - 1}).")
    if reparam == "linear":
        reparam_note = "x(t)=t/T"
    else:
        assert isinstance(temporal, TemporalReparam)
        reparam_note = f"B-spline x(t) (k={temporal.k}, n={temporal.n})"
    print(f"All --viz plots share this c_g; temporal reparam: {reparam_note}.")
    print("Basis:  γ(s) = Σ_i N_{i,k}(s) P_i,  each P_i ∈ R².")
    cp_labels = [f"P{i}{a}" for i in range(n) for a in ("x", "y")]
    _viz_print_array(f"spatial B-spline CP P0…P{n-1}", traj.cg.reshape(-1), cp_labels, decimals)
    _viz_print_array("c_g (control points)", traj.cg.reshape(-1), labels, decimals)
    g0 = spatial.gamma(torch.tensor(0.0))
    g1 = spatial.gamma(torch.tensor(1.0))
    _viz_print_array("γ(0)", g0, ["x(0)", "y(0)"], decimals)
    _viz_print_array("γ(1)", g1, ["x(1)", "y(1)"], decimals)
    _plot_spatial_polynomial(
        spatial, out_dir=save_dir, fname="gamma_polynomial", n_plot=n_plot,
        s_quad=s, spatial_cp=traj.cg, title=f"Spatial γ(s) — B-spline k={k}, n={n}",
    )

    _viz_print_section("VIZ: reparameterization  t → x(t)=s → γ(s)=p(t)")
    reparam_cp = None
    if reparam == "linear":
        print("\nChain:  p(t) = γ(x(t)),  x(t) = t/T (linear reparam),  γ(s) from c_g.")
    else:
        reparam_cp = traj.cd
        assert isinstance(temporal, TemporalReparam)
        print(
            f"\nChain:  p(t) = γ(x(t)),  x(t) is open clamped B-spline "
            f"(k={temporal.k}, n={temporal.n}),  γ(s) from c_g."
        )
        _viz_print_array(
            f"x(t) B-spline CP ({traj.cd.numel()} pts)",
            reparam_cp, [f"u{k}" for k in range(reparam_cp.numel())], decimals,
        )
    print("At quadrature time t_i, use s_i = x(t_i) as argument to γ.")
    _viz_print_array("c_d (temporal CP)", traj.cd, _cd_labels(traj.cd.numel()), decimals)
    _plot_reparam_t_to_s(
        traj, t, out_dir=save_dir, fname="reparam_t_to_s",
        n_plot=n_plot, reparam_cp=reparam_cp, n_temporal_cp=traj.cd.numel(),
    )
