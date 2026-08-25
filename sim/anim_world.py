"""Continuous world-style animation driven by spline-evaluated positions.

Layout follows world/viz.py anim(): past solid line, future (current plan) dashed,
current dot, dialog bubbles, attract rings, time stamp. On top of that, the
optimizer5-style elements from math/anim_traj.py: a body circle of radius coll_tau
per agent and a red ring when two bodies actually collide (d < 2*coll_tau).
Background walls come from the math GridSDF via viz._wall_mesh.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

CURRENT_DIR = Path(__file__).resolve().parent
MATH_DIR = CURRENT_DIR.parent / "math"
for p in (str(CURRENT_DIR), str(MATH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from viz import _wall_mesh, require_plt  # noqa: E402  (math/viz.py)


def _colliding_mask(frame_xy: np.ndarray, contact: float) -> np.ndarray:
    """(n, 2) -> bool per agent: within contact distance of someone else."""
    n = frame_xy.shape[0]
    if n < 2:
        return np.zeros(n, dtype=bool)
    d = np.linalg.norm(frame_xy[:, None, :] - frame_xy[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    return (d < contact).any(axis=1)


def anim_world(
    traj: np.ndarray,          # (t, n, 2) global vis_fps frames
    opt: list[np.ndarray],     # per-iter plan, each (t, n, 2)
    ts: list[float],           # elapsed at the start of each iter
    dialog: list,              # [[global_t, [[id, "text"], ...]], ...]
    attract: list,             # [[group, [global_t0, global_t1]], ...]
    sdf,                       # math GridSDF (background walls)
    anchors: dict,             # {"name": [x, y]}
    save_fp: Path,
    *,
    vis_fps: int,
    sim_time: float,
    per_word: float,
    coll_tau: float,
    show: bool = False,
) -> None:
    plt = require_plt()
    from matplotlib import animation
    from matplotlib.patches import Circle

    n_frames, n_agents, _ = traj.shape
    colors = plt.cm.tab10(np.linspace(0, 1, max(n_agents, 3)))
    contact = 2.0 * float(coll_tau)
    world_size = float(sdf.world_size)

    fig, ax = plt.subplots(figsize=(10, 10))
    gx, gy, gz = _wall_mesh(sdf, world_size, torch.float64, torch.device("cpu"))
    ax.contour(gx, gy, gz, levels=[0.0], colors="k", linewidths=1.0, alpha=0.6)
    ax.contourf(gx, gy, gz, levels=20, cmap="RdBu", alpha=0.2)
    for name, xy in anchors.items():
        ax.scatter([xy[0]], [xy[1]], s=90, c="k", marker="*", zorder=3)
        ax.annotate(name, xy=(xy[0], xy[1]), xytext=(4, 4), textcoords="offset points",
                    fontsize=9, color="k", zorder=3)
    ax.set_xlim(0.0, world_size)
    ax.set_ylim(0.0, world_size)
    ax.set_aspect("equal", adjustable="box")

    time_text = ax.text(0.02, 0.97, "", transform=ax.transAxes,
                        fontsize=13, fontweight="bold", color="black", zorder=20)

    past, future, cur, bubbles, bodies, coll_rings, attr_rings = [], [], [], [], [], [], []
    for i in range(n_agents):
        lp, = ax.plot([], [], color=colors[i], lw=2.2, label=str(i), zorder=5)
        lf, = ax.plot([], [], color=colors[i], ls="--", lw=1.6, alpha=0.55, zorder=4)
        pt, = ax.plot([], [], marker="o", color=colors[i], markersize=7,
                      markeredgecolor="black", markeredgewidth=1.0, zorder=7)
        txt = ax.annotate(
            "", xy=(0, 0), xytext=(12, 12), textcoords="offset points",
            fontsize=9, fontweight="bold", zorder=10,
            bbox=dict(boxstyle="round,pad=0.4", fc="lightyellow", ec=colors[i], alpha=0.9),
        )
        body = Circle((0, 0), radius=coll_tau, fill=False, ec=colors[i],
                      lw=1.4, alpha=0.9, zorder=6)
        cring = Circle((0, 0), radius=contact, fill=False, ec="red",
                       lw=2.0, alpha=0.9, zorder=8, visible=False)
        aring = Circle((0, 0), radius=contact + 0.35, fill=False, ec="tab:blue",
                       lw=1.6, ls="--", alpha=0.8, zorder=8, visible=False)
        ax.add_patch(body)
        ax.add_patch(cring)
        ax.add_patch(aring)
        past.append(lp)
        future.append(lf)
        cur.append(pt)
        bubbles.append(txt)
        bodies.append(body)
        coll_rings.append(cring)
        attr_rings.append(aring)
    ax.legend(title="agent id", loc="upper right", fontsize=8, framealpha=0.9)

    # dialog windows per agent: (frame0, frame1, text)
    dia: dict[int, list] = {i: [] for i in range(n_agents)}
    for gt, sents in dialog:
        st = float(gt)
        for a, text in sents:
            sec = len(str(text).split()) * per_word
            if 0 <= int(a) < n_agents:
                dia[int(a)].append((int(st * vis_fps), int((st + sec) * vis_fps), str(text)))
            st += sec

    # attract windows per agent: (frame0, frame1)
    att: dict[int, list] = {i: [] for i in range(n_agents)}
    for g, (t0, t1) in attract:
        for a in g:
            if 0 <= int(a) < n_agents:
                att[int(a)].append((int(float(t0) * vis_fps), int(float(t1) * vis_fps)))

    iter_frames = [int(round(float(t) * vis_fps)) for t in ts]

    def update(frame: int):
        t_now = frame / vis_fps
        time_text.set_text(f"frame {frame} | t = {t_now:.2f}s / {sim_time:.1f}s")

        # which plan is active at this frame
        it = 0
        for i in range(len(iter_frames) - 1):
            if iter_frames[i] <= frame < iter_frames[i + 1]:
                it = i
                break
        else:
            it = max(0, len(iter_frames) - 1)

        f = min(frame, n_frames - 1)
        frame_xy = traj[f]
        hit = _colliding_mask(frame_xy, contact)
        for a in range(n_agents):
            x, y = frame_xy[a]
            past[a].set_data(traj[: f + 1, a, 0], traj[: f + 1, a, 1])
            future[a].set_data(opt[it][:, a, 0], opt[it][:, a, 1])
            cur[a].set_data([x], [y])
            bodies[a].center = (x, y)
            coll_rings[a].center = (x, y)
            coll_rings[a].set_visible(bool(hit[a]))

            text_now = ""
            for f0, f1, text in dia[a]:
                if f0 <= frame <= f1:
                    text_now = text
                    bubbles[a].xy = (x, y)
                    break
            bubbles[a].set_text(text_now)

            attr_on = any(f0 <= frame <= f1 for f0, f1 in att[a])
            attr_rings[a].center = (x, y)
            attr_rings[a].set_visible(attr_on)

        return past + future + cur + bubbles + bodies + coll_rings + attr_rings + [time_text]

    ani = animation.FuncAnimation(
        fig, update, frames=n_frames, blit=False, interval=int(1000 / vis_fps)
    )
    save_fp = Path(save_fp)
    try:
        ani.save(str(save_fp), writer="ffmpeg", fps=vis_fps)
    except Exception as ex:
        gif_fp = save_fp.with_suffix(".gif")
        print(f"[anim] ffmpeg failed ({ex!r}); falling back to {gif_fp.name}")
        ani.save(str(gif_fp), writer="pillow", fps=vis_fps)
        save_fp = gif_fp
    print(f"[anim] saved {save_fp}")
    if show:
        plt.show()
    plt.close(fig)
