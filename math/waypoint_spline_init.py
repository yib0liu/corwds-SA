"""Initialize spatial B-spline c_g from A*-style polyline waypoints.

Span count scales with the polyline: n_spans = (#segments) × spans_per_segment.
Default 4 spans per A* segment → enough local DOF to hug a zig-zag while staying C²+.

Run from repo root:
  python math/waypoint_spline_init.py
  python math/waypoint_spline_init.py --spans-per-segment 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import Tensor

_MATH_DIR = Path(__file__).resolve().parent
if str(_MATH_DIR) not in sys.path:
    sys.path.insert(0, str(_MATH_DIR))

from bspline import (  # noqa: E402
    DEFAULT_K,
    n_spans2n_cp,
    n_spans,
)
from utils import load_config  # noqa: E402

_CONFIG = load_config(_MATH_DIR / "config.yml")
from spline_trajectory import SpatialCurve, TrajParams, resample_polyline_cp  # noqa: E402

DEFAULT_SPANS_PER_SEGMENT = 4


def n_spans_for_waypoints(num_waypoints: int, spans_per_segment: int) -> int:
    """Total B-spline spans on [0,1] for a polyline with ``num_waypoints`` vertices."""
    if spans_per_segment < 1:
        raise ValueError(f"spans_per_segment must be >= 1, got {spans_per_segment}")
    n_seg = max(int(num_waypoints) - 1, 1)
    return n_seg * spans_per_segment


def spatial_kn_for_waypoints(
    waypoints: Tensor,
    *,
    spans_per_segment: int,
    k: int,
) -> tuple[int, int]:
    """Build spatial (k, n): n_cp = n_spans + k - 1."""
    n_sp = n_spans_for_waypoints(int(waypoints.shape[0]), spans_per_segment)
    n_cp = n_spans2n_cp(n_sp, k)
    return (k, n_cp)


def chord_length_params(waypoints: Tensor) -> tuple[Tensor, Tensor]:
    wp = waypoints.reshape(-1, waypoints.shape[-1]).to(dtype=torch.float64)
    if wp.shape[0] <= 1:
        s = torch.zeros(wp.shape[0], dtype=wp.dtype, device=wp.device)
        return s, torch.zeros(1, dtype=wp.dtype, device=wp.device)
    seg = wp[1:] - wp[:-1]
    lens = seg.norm(dim=-1)
    cum = torch.cat([torch.zeros(1, dtype=wp.dtype, device=wp.device), lens.cumsum(0)])
    total = cum[-1].item()
    if total < 1e-15:
        s = torch.zeros(wp.shape[0], dtype=wp.dtype, device=wp.device)
        return s, cum
    return cum / total, cum


def resample_polyline(waypoints: Tensor, s_query: Tensor) -> Tensor:
    wp = waypoints.reshape(-1, waypoints.shape[-1]).to(dtype=torch.float64)
    s_query = s_query.reshape(-1).to(dtype=wp.dtype, device=wp.device)
    if wp.shape[0] <= 1:
        return wp[0:1].expand(s_query.numel(), -1).clone()
    _, cum = chord_length_params(wp)
    total = cum[-1].item()
    targets = s_query * total
    seg = wp[1:] - wp[:-1]
    lens = seg.norm(dim=-1)
    out = torch.zeros(s_query.numel(), wp.shape[-1], dtype=wp.dtype, device=wp.device)
    j = 0
    for qi, t in enumerate(targets):
        while j + 1 < cum.numel() - 1 and float(cum[j + 1].item()) < float(t.item()):
            j += 1
        seg_len = float(lens[j].item())
        if seg_len < 1e-15:
            out[qi] = wp[j]
        else:
            alpha = (float(t.item()) - float(cum[j].item())) / seg_len
            out[qi] = wp[j] + alpha * seg[j]
    return out


def init_spatial_cg_from_waypoints(
    waypoints: Tensor,
    *,
    spans_per_segment: int,
    k: int,
    kn: tuple[int, int] | None = None,
) -> tuple[Tensor, tuple[int, int]]:
    """Init c_g on polyline (chord) + snap interior waypoints to nearest CP.

    Returns (cg, (k, n)).  kn is derived from waypoints unless passed explicitly.
    """
    wp = waypoints.reshape(-1, waypoints.shape[-1]).to(dtype=torch.float64)
    kn = kn or spatial_kn_for_waypoints(wp, spans_per_segment=spans_per_segment, k=k)
    _, n = kn
    cg = resample_polyline_cp(wp, n)
    cg[0] = wp[0]
    cg[-1] = wp[-1]

    s_wp, _ = chord_length_params(wp)
    s_cp = torch.linspace(0.0, 1.0, n, dtype=wp.dtype, device=wp.device)
    for wj, sj in zip(wp[1:-1], s_wp[1:-1]):
        i = int((s_cp - sj).abs().argmin().item())
        i = max(1, min(n - 2, i))
        cg[i] = wj
    return cg, kn


def gamma_at_waypoints(cg: Tensor, waypoints: Tensor, *, k: int, n: int) -> Tensor:
    spatial = SpatialCurve(cg, k=k, n=n)
    s_wp, _ = chord_length_params(waypoints)
    return spatial.gamma(s_wp)


def linear_temporal_cd(n: int, device: torch.device | None = None) -> Tensor:
    device = device or torch.device("cpu")
    return torch.linspace(0.0, 1.0, n, dtype=torch.float64, device=device)


def traj_params_from_waypoints(
    waypoints: Tensor,
    *,
    device: torch.device | None = None,
    spans_per_segment: int,
    k: int,
    cd: Tensor | None = None,
    n_temporal_cp: int | None = None,
) -> tuple[TrajParams, tuple[int, int]]:
    device = device or torch.device("cpu")
    cg, kn = init_spatial_cg_from_waypoints(
        waypoints.to(device=device), spans_per_segment=spans_per_segment, k=k
    )
    if cd is None:
        if n_temporal_cp is None:
            raise ValueError("traj_params_from_waypoints requires cd or n_temporal_cp")
        cd = linear_temporal_cd(n=n_temporal_cp, device=device)
    return TrajParams(cg=cg, cd=cd), kn


def demo_astar_waypoints(device: torch.device | None = None) -> Tensor:
    device = device or torch.device("cpu")
    return torch.tensor(
        [
            [0.7, 0.5],
            [1.2, 2.8],
            [2.5, 2.2],
            [2.0, 4.2],
            [3.8, 3.5],
            [4.5, 1.0],
            [4.6, 4.3],
        ],
        dtype=torch.float64,
        device=device,
    )


def demo_waypoints_agent_b(device: torch.device | None = None) -> Tensor:
    """Shorter second-agent polyline → fewer spatial CP than demo_astar_waypoints."""
    device = device or torch.device("cpu")
    return torch.tensor(
        [
            [0.55, 4.10],
            [4.20, 3.00],
            [1.00, 1.50],
            [4.50, 0.90],
        ],
        dtype=torch.float64,
        device=device,
    )


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib required  (pip install matplotlib)") from exc
    return plt


def plot_waypoint_spline_init(
    waypoints: Tensor,
    cg: Tensor,
    kn: tuple[int, int],
    *,
    out_path: Path,
    n_plot: int = 200,
    spans_per_segment: int,
    title: str | None = None,
) -> None:
    plt = _require_matplotlib()
    device = cg.device
    dtype = cg.dtype
    wp = waypoints.detach().cpu().numpy()
    k, n = kn
    spatial = SpatialCurve(cg, k=k, n=n)
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=dtype, device=device)
    gamma = spatial.gamma(s_dense).detach().cpu().numpy()
    cp = cg.detach().cpu().numpy()
    s_wp, _ = chord_length_params(waypoints)
    g_wp = spatial.gamma(s_wp).detach().cpu().numpy()
    n_seg = max(int(waypoints.shape[0]) - 1, 1)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.plot(wp[:, 0], wp[:, 1], "--", color="0.45", lw=2.0, zorder=2, label="A* polyline")
    ax.scatter(wp[:, 0], wp[:, 1], s=90, c="C3", marker="D", edgecolors="k", linewidths=0.5, zorder=5, label="waypoints")
    ax.scatter(
        g_wp[:, 0], g_wp[:, 1], s=70, facecolors="none", edgecolors="C0", linewidths=2.0, zorder=6,
        label=r"$\gamma(s_j)$",
    )
    for j, (x, y) in enumerate(wp):
        d = float(((g_wp[j] - wp[j]) ** 2).sum() ** 0.5)
        ax.annotate(f"$W_{j}$", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=7, color="C3")
        if d > 0.05:
            ax.plot([x, g_wp[j, 0]], [y, g_wp[j, 1]], "-", color="C1", lw=1.0, alpha=0.7, zorder=4)
    ax.plot(gamma[:, 0], gamma[:, 1], "-", color="C0", lw=2.5, zorder=4, label=r"$\gamma(s)$")
    ax.plot(cp[:, 0], cp[:, 1], ":", color="0.55", lw=1.5, zorder=3, label="control polygon")
    ax.scatter(cp[:, 0], cp[:, 1], s=40, c="0.5", marker="o", edgecolors="k", linewidths=0.35, zorder=3)
    xy_max = float(_CONFIG["traj_plot_xy_max"])
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(fontsize=8, loc="best")
    ax.set_title(
        title
        or (
            rf"{n_seg} seg × {spans_per_segment} spans/seg → "
            rf"$k={k}$, $n={n}$, {n_cp2n_spans(k, n)} spans"
        ),
        fontsize=9,
    )
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close()
    print(f"  saved {out_path}")


def _print_init_summary(
    waypoints: Tensor,
    cg: Tensor,
    kn: tuple[int, int],
    *,
    spans_per_segment: int,
) -> None:
    _, cum = chord_length_params(waypoints)
    k, n = kn
    g_wp = gamma_at_waypoints(cg, waypoints, k=k, n=n)
    err = (g_wp - waypoints).norm(dim=-1)
    n_seg = max(int(waypoints.shape[0]) - 1, 1)
    print(f"waypoints: {waypoints.shape[0]}   A* segments: {n_seg}   chord length: {cum[-1].item():.4f}")
    print(
        f"  spans_per_segment={spans_per_segment}  →  n_spans={n_cp2n_spans(k, n)}  "
        f"n_cp={n}  k={k}  (DOF c_g = {n * 2})"
    )
    print("  |γ(s_j)-W_j| at chord-length s_j:")
    for j, ej in enumerate(err):
        print(f"    W_{j}: {ej.item():.4f}")
    print(f"  max gap = {err.max().item():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Waypoint → B-spline c_g init + plot")
    parser.add_argument("--out-dir", default="math/viz_waypoint")
    parser.add_argument("--n-plot", type=int, default=200)
    parser.add_argument(
        "--spans-per-segment",
        type=int,
        default=DEFAULT_SPANS_PER_SEGMENT,
        help="B-spline spans per A* polyline segment (default 4)",
    )
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    waypoints = demo_astar_waypoints()
    cg, kn = init_spatial_cg_from_waypoints(
        waypoints, spans_per_segment=args.spans_per_segment, k=DEFAULT_K
    )

    print("Spatial c_g init: n_spans from waypoints + chord polyline + snap CP to waypoints")
    _print_init_summary(waypoints, cg, kn, spans_per_segment=args.spans_per_segment)

    plot_waypoint_spline_init(
        waypoints,
        cg,
        kn,
        out_path=Path(args.out_dir) / "waypoint_spline_init.png",
        n_plot=args.n_plot,
        spans_per_segment=args.spans_per_segment,
    )


if __name__ == "__main__":
    main()
