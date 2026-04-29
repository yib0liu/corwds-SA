import os
import sys
import json
import copy
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation

CURRENT_DIR = Path(__file__).resolve().parent
PARENT_DIR = CURRENT_DIR.parent
TRAJOPT_DIR = PARENT_DIR / "trajopt"

for p in [str(CURRENT_DIR), str(TRAJOPT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from dialog import DialogScript, active_line_at, add_dialog_social_event, parse_dialog
import utils
from sdf_utils import build_vertex_sdf, sdf_interpolation_numpy
from config import TrajOptConfig

plt.switch_backend("Agg") # 替代 matplotlib.use("Agg")
DEVICE = "cpu"
PLAN_DIR = os.environ.get("WORLD_PLAN_DIR")

def render_global_animation(sdf, iter_records, n_agents, radii,
                            anchors=None, save_path=None,
                            world_size=30.0, dense_res=100, fps=10, show=False):
    """
    iter_records : list of dicts, each:
        't0_global'              : float
        't_window'               : float
        't_full'                 : (T_full,)
        'pos_full'               : list[N] of (T_full, 2)
        't_lived'                : (T_lived,)
        'pos_lived'              : list[N] of (T_lived, 2)
        'incoming_dialog_script' : DialogScript | None  # spoken at iter start
        'plan_xy'                : list[N] of (M, 2)        # full geometric plan start->goal
    """
    if not iter_records:
        return None, None

    N = int(n_agents)
    colors = plt.cm.tab10(np.linspace(0, 1, max(N, 3)))

    windows = np.array([rec['t_window'] for rec in iter_records], dtype=np.float64)
    iter_ends = np.cumsum(windows)
    iter_starts = np.concatenate([[0.0], iter_ends[:-1]])
    total_window = float(iter_ends[-1])

    n_frames = max(2, int(round(total_window * fps)) + 1)
    frame_times = np.linspace(0.0, total_window, n_frames)
    frame_iter_idx = np.clip(
        np.searchsorted(iter_ends, frame_times, side='right'),
        0, len(iter_records) - 1,
    )
    frame_t_local = frame_times - iter_starts[frame_iter_idx]

    disk_pos = np.zeros((n_frames, N, 2), dtype=np.float64)
    for fi in range(n_frames):
        idx = int(frame_iter_idx[fi])
        rec = iter_records[idx]
        for k in range(N):
            disk_pos[fi, k, 0] = np.interp(frame_t_local[fi], rec['t_full'], rec['pos_full'][k][:, 0])
            disk_pos[fi, k, 1] = np.interp(frame_t_local[fi], rec['t_full'], rec['pos_full'][k][:, 1])

    fig, ax = plt.subplots(figsize=(10, 10))

    xd = np.linspace(0, world_size, dense_res)
    yd = np.linspace(0, world_size, dense_res)
    Xd, Yd = np.meshgrid(xd, yd)
    Zd = sdf_interpolation_numpy(
        sdf, np.stack([Xd.ravel(), Yd.ravel()], axis=1), world_size,
    ).reshape(dense_res, dense_res)
    im = ax.pcolormesh(Xd, Yd, Zd, cmap="RdBu", alpha=0.5, shading="auto")
    ax.contour(Xd, Yd, Zd, levels=[0], colors="black", linewidths=1.5)
    fig.colorbar(im, ax=ax, label="SDF", shrink=0.8)
    ax.set_aspect("equal")
    ax.set_xlim(0, world_size)
    ax.set_ylim(0, world_size)

    if anchors:
        for a in anchors:
            ax.scatter(a["p"][0], a["p"][1], marker="*", s=120,
                       edgecolor="black", facecolor="gold", zorder=12)
            ax.text(a["p"][0] + 0.3, a["p"][1] + 0.3, a["name"],
                    fontsize=8, alpha=0.85, zorder=12)

    history_lines = []
    plan_lines = []
    for k in range(N):
        hl, = ax.plot([], [], "-", color=colors[k], linewidth=1.8, alpha=0.95,
                      label=f"Agent {k} history")
        pl, = ax.plot([], [], "--", color=colors[k], linewidth=1.6, alpha=0.55,
                      label=f"Agent {k} plan" if k == 0 else None)
        history_lines.append(hl)
        plan_lines.append(pl)

    disks = []
    for k in range(N):
        disk = mpatches.Circle(
            (float(disk_pos[0, k, 0]), float(disk_pos[0, k, 1])),
            float(radii[k]), color=colors[k], alpha=0.7, zorder=10,
        )
        ax.add_patch(disk)
        disks.append(disk)

    dialog_offset = [float(r) + 0.4 for r in radii]   # text sits above disk
    dialog_texts = [
        ax.text(0.0, 0.0, "", fontsize=8, color="black", zorder=12,
                ha="center", va="bottom", visible=False,
                bbox=dict(boxstyle="round,pad=0.25",
                          fc="white", ec=colors[k], alpha=0.85))
        for k in range(N)
    ]

    time_text = ax.text(0.02, 0.98, "", transform=ax.transAxes,
                        fontsize=11, verticalalignment="top",
                        bbox=dict(boxstyle="round,pad=0.5", fc="wheat", alpha=0.7))

    cur_iter = [-1]

    def update(frame):
        idx = int(frame_iter_idx[frame])
        if idx != cur_iter[0]:
            cur_iter[0] = idx
            rec = iter_records[idx]
            for k in range(N):
                # plan = rec['pos_full'][k]
                plan = rec.get('plan_xy', rec['pos_full'])[k]
                plan_lines[k].set_data(plan[:, 0], plan[:, 1])

        rec = iter_records[idx]
        script = rec.get("incoming_dialog_script")
        line = active_line_at(script, float(frame_t_local[frame]))

        for k in range(N):
            history_lines[k].set_data(disk_pos[:frame + 1, k, 0],
                                      disk_pos[:frame + 1, k, 1])
            cx, cy = float(disk_pos[frame, k, 0]), float(disk_pos[frame, k, 1])
            disks[k].center = (cx, cy)
            if line is not None and line.speaker == k:
                dialog_texts[k].set_text(line.text)
                dialog_texts[k].set_position((cx, cy + dialog_offset[k]))
                dialog_texts[k].set_visible(True)
            else:
                dialog_texts[k].set_visible(False)

        time_text.set_text(
            f"frame {frame}/{n_frames - 1}\n"
            f"t = {frame_times[frame]:.2f}s\n"
            f"iter {idx}"
        )
        return list(disks) + history_lines + plan_lines + dialog_texts + [time_text]

    interval_ms = max(1, int(round(1000.0 / float(fps))))
    ani = FuncAnimation(
        fig, update, frames=n_frames, interval=interval_ms,
        blit=False, repeat=False,
    )
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()

    if save_path is not None:
        utils.save_matplotlib_animation(ani, save_path,
                                         fps=float(fps), dpi=100)
        print(f"[viz] saved animation -> {save_path} (fps={fps})")
    if show:
        plt.show()
    plt.close(fig)
    return fig, ani
