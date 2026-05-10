"""
Composable multi-agent trajectory visualization (numeric inputs only).

Lower-level helpers take arrays / dicts and a matplotlib Axes; they never read JSON.
All figure styling lives in module-level constants below — adjust there only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import torch
import sys
import matplotlib.animation as animation

_TRAJOPT_DIR = Path(__file__).resolve().parent.parent / "trajopt"
if str(_TRAJOPT_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAJOPT_DIR))

from sdf_utils import sdf_interpolation_numpy

# =============================================================================
# Plot style — tweak here; not exposed as function arguments
# =============================================================================

WORLD_SIZE = 30.0
DENSE_RES = 100
FIGSIZE = (12, 10)
SAVE_DPI = 120

SDF_PC_MESH_ALPHA = 0.45
SDF_COLORBAR_SHRINK = 0.72
SDF_VERTEX_SCATTER_S = 8
SDF_VERTEX_SCATTER_ALPHA = 0.35
SDF_CONTOUR_LINEWIDTH = 1.2

ANCHOR_STAR_S = 180
ANCHOR_TEXT_DX = 0.3
ANCHOR_TEXT_DY = 0.3
ANCHOR_FONT_SIZE = 8
ANCHOR_ZORDER = 12

WAYPOINT_LINESTYLE = "--"
WAYPOINT_LINEWIDTH = 1.2
WAYPOINT_ALPHA = 0.42

AGENT_START_MARKER = "^"
AGENT_END_MARKER = "s"
AGENT_TERMINAL_S = 60.0
AGENT_TERMINAL_EDGECOLOR = "k"
AGENT_TERMINAL_LINEWIDTH = 0.6
AGENT_TERMINAL_ZORDER = 11

TRAJ_INIT_ALPHA = 0.38
TRAJ_INIT_LINEWIDTH = 2.0
TRAJ_OPT_ALPHA = 1.0
TRAJ_OPT_LINEWIDTH = 2.2

CURVE_FPS = 60.0
TRAJ_SAMPLE_INTERVAL_S = 0.5
OPT_TRAJ_SAMPLE_S = 30.0
OPT_TRAJ_SAMPLE_ALPHA = 0.9
OPT_TRAJ_SAMPLE_ZORDER = 4.0

CTRL_INIT_MARKER = "o"
CTRL_INIT_S = 22.0
CTRL_INIT_ALPHA = 0.75
CTRL_INIT_ZORDER = 7.0
CTRL_INIT_HOLLOW = True

CTRL_OPT_MARKER = "o"
CTRL_OPT_S = 16.0
CTRL_OPT_ALPHA = 0.92
CTRL_OPT_ZORDER = 8.0
CTRL_OPT_HOLLOW = False
CTRL_EDGE_LINEWIDTH = 0.65

LEGEND_LOC = "upper right"
LEGEND_FONTSIZE = 8


# ---------------------------------------------------------------------------
# Layer draw functions — numeric data + ax only
# ---------------------------------------------------------------------------


def draw_sdf_background(ax, sdf: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """SDF heatmap (dense grid), vertex scatter, zero contour."""
    xd = np.linspace(0, WORLD_SIZE, DENSE_RES)
    yd = np.linspace(0, WORLD_SIZE, DENSE_RES)
    Xd, Yd = np.meshgrid(xd, yd)
    Zd = sdf_interpolation_numpy(
        sdf, np.stack([Xd.ravel(), Yd.ravel()], axis=1), WORLD_SIZE,
    ).reshape(DENSE_RES, DENSE_RES)
    H_v, W_v = sdf.shape
    x_v = np.linspace(0, WORLD_SIZE, W_v)
    y_v = np.linspace(0, WORLD_SIZE, H_v)
    Xv, Yv = np.meshgrid(x_v, y_v)
    vmin, vmax = float(Zd.min()), float(Zd.max())
    im = ax.pcolormesh(
        Xd, Yd, Zd, cmap="RdBu", vmin=vmin, vmax=vmax,
        alpha=SDF_PC_MESH_ALPHA, shading="auto",
    )
    ax.figure.colorbar(im, ax=ax, label="SDF", shrink=SDF_COLORBAR_SHRINK)
    ax.scatter(
        Xv.ravel(), Yv.ravel(), c=sdf.ravel(), cmap="RdBu",
        vmin=vmin, vmax=vmax, s=SDF_VERTEX_SCATTER_S, alpha=SDF_VERTEX_SCATTER_ALPHA,
        edgecolors="none",
    )
    ax.contour(Xd, Yd, Zd, levels=[0], colors="black", linewidths=SDF_CONTOUR_LINEWIDTH)
    ax.set_aspect("equal")
    return vmin, vmax, Xd, Yd, Zd


def draw_anchors(ax, anchors: Mapping[str, Sequence[float]]) -> None:
    """`anchors`: name -> [x, y] (or any length-2 sequence)."""
    for name, p in anchors.items():
        xy = np.asarray(p, dtype=np.float64).ravel()
        ax.scatter(
            xy[0], xy[1], marker="*", s=ANCHOR_STAR_S,
            edgecolor="black", facecolor="gold", zorder=ANCHOR_ZORDER,
        )
        ax.text(
            xy[0] + ANCHOR_TEXT_DX, xy[1] + ANCHOR_TEXT_DY, str(name),
            fontsize=ANCHOR_FONT_SIZE, zorder=ANCHOR_ZORDER,
        )


def draw_waypoints(ax, waypoints_list: Sequence[np.ndarray], colors: np.ndarray) -> None:
    for i, wp in enumerate(waypoints_list):
        w = np.asarray(wp, dtype=np.float64)
        c = colors[i % len(colors)]
        ax.plot(
            w[:, 0], w[:, 1], linestyle=WAYPOINT_LINESTYLE,
            color=c, linewidth=WAYPOINT_LINEWIDTH, alpha=WAYPOINT_ALPHA,
        )


def draw_agent_terminals(ax, waypoints_list: Sequence[np.ndarray], colors: np.ndarray) -> None:
    """Start / goal from each agent's planner polyline (first / last waypoint)."""
    for i, wp in enumerate(waypoints_list):
        w = np.asarray(wp, dtype=np.float64)
        if w.shape[0] < 1:
            continue
        c = colors[i % len(colors)]
        s0, s1 = w[0], w[-1]
        ax.scatter(
            s0[0], s0[1], marker=AGENT_START_MARKER, s=AGENT_TERMINAL_S, color=c,
            edgecolors=AGENT_TERMINAL_EDGECOLOR, linewidths=AGENT_TERMINAL_LINEWIDTH,
            zorder=AGENT_TERMINAL_ZORDER,
        )
        ax.scatter(
            s1[0], s1[1], marker=AGENT_END_MARKER, s=AGENT_TERMINAL_S, color=c,
            edgecolors=AGENT_TERMINAL_EDGECOLOR, linewidths=AGENT_TERMINAL_LINEWIDTH,
            zorder=AGENT_TERMINAL_ZORDER,
        )


def draw_traj_polylines(
    ax,
    pos_tn: np.ndarray,
    colors: np.ndarray,
    layer: Literal["init", "opt"],
) -> None:
    """pos_tn: (T, N, 2)."""
    if layer == "init":
        alpha, lw = TRAJ_INIT_ALPHA, TRAJ_INIT_LINEWIDTH
    else:
        alpha, lw = TRAJ_OPT_ALPHA, TRAJ_OPT_LINEWIDTH
    _, n, _ = pos_tn.shape
    for a in range(n):
        c = colors[a % len(colors)]
        ax.plot(
            pos_tn[:, a, 0], pos_tn[:, a, 1], "-",
            color=c, alpha=alpha, linewidth=lw,
        )


# def draw_traj_samples_same_color(
#     ax,
#     pos_tn: np.ndarray,
#     colors: np.ndarray,
#     stride: int,
# ) -> None:
#     step = 1# max(1, int(stride))
#     mi = slice(0, None, step)
#     pos_tn = np.asarray(pos_tn, dtype=np.float64)
#     _, n, _ = pos_tn.shape
#     for a in range(n):
#         c = colors[a % len(colors)]
#         pm = pos_tn[mi, a, :]
#         ax.scatter(
#             pm[:, 0], pm[:, 1], s=OPT_TRAJ_SAMPLE_S, color="r", alpha=OPT_TRAJ_SAMPLE_ALPHA,
#             edgecolors="none", linewidths=0, zorder=OPT_TRAJ_SAMPLE_ZORDER,
#         )


def xy_bezier_control_points_per_agent(multi: Any, param_flat: np.ndarray) -> list[np.ndarray]:
    """Stack unpacked XY Bezier control points per agent as (n_seg*4, 2) in numpy."""
    p = np.asarray(param_flat, dtype=np.float64).ravel()
    out: list[np.ndarray] = []
    for i, prob in enumerate(multi.probs):
        s, e = multi.slices[i]
        p_slice = torch.from_numpy(p[s:e]).to(multi.device, dtype=torch.float64)
        xy_flat, _ = prob._split_param(p_slice)
        c = prob.unpacker.unpack(xy_flat)
        pts = c.detach().cpu().numpy().reshape(-1, 2)
        out.append(pts)
    return out


def xy_compact_controls_per_agent_poly(problem: Any, param_flat: np.ndarray) -> list[np.ndarray]:
    """Compact C1 poly-Bezier XY controls per curve (``test2.Test``), each ``(K, 2)`` numpy."""
    xt = torch.as_tensor(np.asarray(param_flat, dtype=np.float64).ravel())
    return [c.detach().cpu().numpy() for c in problem.control_curves_from_x(xt)]


def draw_xy_control_points(
    ax,
    cp_per_agent: Sequence[np.ndarray],
    colors: np.ndarray,
    layer: Literal["init", "opt"],
) -> None:
    if layer == "init":
        marker, s, alpha, hollow, z = (
            CTRL_INIT_MARKER, CTRL_INIT_S, CTRL_INIT_ALPHA, CTRL_INIT_HOLLOW, CTRL_INIT_ZORDER,
        )
    else:
        marker, s, alpha, hollow, z = (
            CTRL_OPT_MARKER, CTRL_OPT_S, CTRL_OPT_ALPHA, CTRL_OPT_HOLLOW, CTRL_OPT_ZORDER,
        )
    for a, pts in enumerate(cp_per_agent):
        c = colors[a % len(colors)]
        pts = np.asarray(pts, dtype=np.float64)
        fc = "none" if hollow else c
        ax.scatter(
            pts[:, 0], pts[:, 1],
            s=s, marker=marker, facecolors=fc, edgecolors=c,
            linewidths=CTRL_EDGE_LINEWIDTH, alpha=alpha, zorder=z,
        )


def add_traj_legend(ax) -> None:
    leg = [
        mlines.Line2D([0], [0], linestyle="--", color="0.35", alpha=0.8, label="waypoints"),
        mlines.Line2D(
            [0], [0], marker=AGENT_START_MARKER, linestyle="None", color="0.35",
            markerfacecolor="0.35", markeredgecolor="k", markersize=8, label="start",
        ),
        mlines.Line2D(
            [0], [0], marker=AGENT_END_MARKER, linestyle="None", color="0.35",
            markerfacecolor="0.35", markeredgecolor="k", markersize=8, label="goal",
        ),
        mlines.Line2D([0], [0], color="0.35", alpha=0.45, linewidth=2, label="initial traj"),
        mlines.Line2D([0], [0], color="0.2", linewidth=2.2, label="optimized traj"),
        mlines.Line2D(
            [0], [0], marker="o", linestyle="None", color="0.35", markerfacecolor="none",
            markersize=7, label="XY ctrl (init)",
        ),
        mlines.Line2D(
            [0], [0], marker="o", linestyle="None", color="0.2", markerfacecolor="0.2",
            markersize=6, label="XY ctrl (opt)",
        ),
        mlines.Line2D(
            [0], [0], marker=".", linestyle="None", color="0.2", markersize=8,
            label="samples (opt traj)",
        ),
    ]
    ax.legend(handles=leg, loc=LEGEND_LOC, fontsize=LEGEND_FONTSIZE)


# ---------------------------------------------------------------------------
# High-level compose
# ---------------------------------------------------------------------------


def viz_one_step(
    *,
    multi: Any | None = None,
    problem: Any | None = None,
    param_init: np.ndarray,
    param_opt: np.ndarray,
    waypoints_list: Sequence[np.ndarray],
    sdf: np.ndarray,
    anchors: Mapping[str, Sequence[float]],
    opt_time: float,
    title: str = "",
    save_path: str | Path | None = None,
    show: bool = False,
):
    """SDF + anchors + waypoints + init/opt trajectories, opt-only samples, XY control points.

    Pass exactly one of ``multi`` (legacy stacked params) or ``problem`` (``test2.Test`` +
    flattened ``x`` from ``test2.optimize``).
    """
    if (multi is None) == (problem is None):
        raise ValueError("viz_one_step: pass exactly one of multi= or problem=")

    n_agents = len(waypoints_list)
    colors = plt.cm.tab10(np.linspace(0, 1, max(n_agents, 3)))

    fig, ax = plt.subplots(figsize=FIGSIZE)
    draw_sdf_background(ax, sdf)
    draw_anchors(ax, anchors)
    draw_waypoints(ax, waypoints_list, colors)
    draw_agent_terminals(ax, waypoints_list, colors)

    p0 = np.asarray(param_init, dtype=np.float64).ravel()
    p1 = np.asarray(param_opt, dtype=np.float64).ravel()

    if problem is not None:
        # Deferred import: ``world/test2.py`` depends on polysolve; viz stays usable without it
        # until this branch runs.
        import test2 as _test2

        def _eval_pos(p: np.ndarray, t0: float, t1: float, fps: float) -> torch.Tensor:
            return _test2.eval_pos(problem, p, t0, t1, fps)

        def _eval_pos_geo(p: np.ndarray, t0: float, t1: float, fps: float) -> torch.Tensor:
            return _test2.eval_pos_geo(problem, p, t0, t1, fps)

        _cp = lambda p: xy_compact_controls_per_agent_poly(problem, p)
    else:
        _eval_pos = lambda p, t0, t1, fps: multi.eval_pos(p, t0, t1, fps)
        _eval_pos_geo = lambda p, t0, t1, fps: multi.eval_pos_geo(p, t0, t1, fps)
        _cp = lambda p: xy_bezier_control_points_per_agent(multi, p)

    with torch.no_grad():
        pos_i2 = _eval_pos(p0, 0.0, opt_time, 1).cpu().numpy()
        pos_c2 = _eval_pos(p1, 0.0, opt_time, 1).cpu().numpy()
        pos_c3 = _eval_pos(p1, 0.0, opt_time, CURVE_FPS).cpu().numpy()

        pos_i = _eval_pos_geo(p0, 0.0, 1.0, CURVE_FPS).cpu().numpy()
        pos_c = _eval_pos_geo(p1, 0.0, 1.0, CURVE_FPS).cpu().numpy()
    # draw_traj_polylines(ax, pos_i, colors, "init")
    # draw_traj_polylines(ax, pos_c, colors, "opt")

    # dt = 1.0 / float(CURVE_FPS)
    # stride = max(1, int(round(TRAJ_SAMPLE_INTERVAL_S / dt)))
    # draw_traj_samples_same_color(ax, pos_c2, colors, stride)
    # ax.plot(pos_i2[:,0],pos_i2[:,1],'s')
    for i in range(pos_c2.shape[1]):
        ax.scatter(pos_c2[:,i,0],pos_c2[:,i,1],c=colors[i],marker='*') # opt time opt pt
        ax.scatter(pos_i2[:,i,0],pos_i2[:,i,1],c=colors[i],marker='*',alpha=0.3)# opt time init pt
        ax.plot(pos_c[:,i,0],pos_c[:,i,1],c=colors[i],alpha=0.3) # geo opt
        ax.plot(pos_c3[:,i,0],pos_c3[:,i,1],c=colors[i]) # opt time opt curve
        ax.plot(pos_i[:,i,0],pos_i[:,i,1],c=colors[i],alpha=0.3) # geo init

    cp0 = _cp(p0)
    cp1 = _cp(p1)
    # draw_xy_control_points(ax, cp0, colors, "init")
    # draw_xy_control_points(ax, cp1, colors, "opt")

    add_traj_legend(ax)
    ax.set_title(title)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=SAVE_DPI, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

def anim(traj,opt,ts,dialog,attract, sdf, anchors,savefp,cfg):
    # traj: t,n,2
    # opt: it [t, n, 2]
    # export_dialog = []  # [[elapsed, [[1,"xxx"],[2,"xxx"],[1,"xxx"]...]]], [elapsed,[[3,"xxx"],[4,"xxx"],[3,"xxx"]],...]]]
    # export_attract.append([group, [elapsed+start_t, elapsed+end_t]])

    n_agents = opt[0].shape[1]
    colors = plt.cm.tab10(np.linspace(0, 1, max(n_agents, 3)))

    fig, ax = plt.subplots(figsize=(15,15))
    draw_sdf_background(ax, sdf)
    draw_anchors(ax, anchors)

    past = []
    future = []
    cur = []
    text = []
    circle = []
    time_text = ax.text(0.02, 0.96, '', transform=ax.transAxes, 
                        fontsize=14, fontweight='bold', color='black', zorder=20)
    for i in range(n_agents):
        lp, = ax.plot([], [], color=colors[i], lw=3, label=str(i))
        lf, = ax.plot([], [], color=colors[i], linestyle= '--', lw=3, alpha=0.6)
        pt, = ax.plot([], [], marker='o', color=colors[i], markersize=10, 
                  markeredgecolor='black', markeredgewidth=1.5, zorder=5)
        txt = ax.annotate(
            '', 
            xy=(0, 0), xytext=(12, 12), textcoords='offset points',
            fontsize=10, fontweight='bold', zorder=10,
            bbox=dict(boxstyle="round,pad=0.4", fc="lightyellow", ec=colors[i], alpha=0.9)
        )
        circ, = ax.plot([], [], marker='o', color='red', fillstyle='none', 
                    markersize=25, markeredgewidth=2, alpha=0.8, zorder=4)
        past.append(lp)
        future.append(lf)
        cur.append(pt)
        text.append(txt)
        circle.append(circ)

    ax.legend(title="agent id", loc="upper right", fontsize=9, framealpha=0.9)

    dia = {i: [] for i in range(n_agents)}
    # print(dia)
    for d in dialog:
        # print(d)
        st = d[0] 
        # print(st)
        sents = d[1]
        # print(sents)
        for sent in sents:
            a=sent[0]
            # print(a)
            c=sent[1]
            # print(c)
            sec = len(c.split(" "))*cfg.per_word
            # print(sec)
            dia[a].append((int(st*cfg.vis_fps),int((st+sec)*cfg.vis_fps),c))
            st += sec
    # print(dia)

    cir = {i: [] for i in range(n_agents)}
    # print(cir)
    for d in attract:
        # print(d)
        g = d[0] 
        # print(g)
        st,et = d[1]
        # print(st,et)
        for a in g:
            # print(a)
            cir[a].append((int(st*cfg.vis_fps),int((et)*cfg.vis_fps)))

    # print(cir)

    def update(frame):
        current_time = frame / cfg.vis_fps
        total_time = cfg.sim_time
        time_text.set_text(f"Frame: {frame} | Time: {current_time:.2f}s / {total_time:.2f}s")

        fs = [int(t*cfg.vis_fps) for t in ts]
        tmp=0
        for i in  range(len(fs)-1):
            if frame >= fs[i] and frame < fs[i+1]:
                tmp=i
                break
        for a in range(n_agents):
            past[a].set_data(traj[:frame,a,0],traj[:frame,a,1])
            future[a].set_data(opt[tmp][:,a,0], opt[tmp][:,a,1])
            cur[a].set_data(traj[frame,a,0],traj[frame,a,1])
            for di in dia[a]:
                if di[0] <= frame and di[1] >= frame:
                    # text[a].set_visible(True)
                    text[a].set_text(di[2])
                    text[a].xy = (traj[frame,a,0],traj[frame,a,1])
                    # text[a].set_position((traj[frame,a,0],traj[frame,a,1]))
                    break
                else:
                    text[a].set_text("")
                    # text[a].set_visible(False)
            for ci in cir[a]:
                if ci[0] <= frame and ci[1] >= frame:
                    circle[a].set_data(traj[frame,a,0],traj[frame,a,1])
                    break
                else:
                    circle[a].set_data([], [])    
        return past + future + cur + text + circle
    

    ani = animation.FuncAnimation(fig, update, frames=int(traj.shape[0]), blit=True, interval=int(1/cfg.vis_fps*1000))
    ani.save(savefp, writer='ffmpeg', fps=10)
    if cfg.showplt:
        plt.show()
    plt.close(fig)