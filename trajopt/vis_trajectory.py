"""Standalone visualizer for a saved trajectory CSV.

Reads a long-format CSV (columns: frame, time_s, agent_id, x, y) produced
by `utils.export_trajectory_csv` and renders the same SDF background +
per-agent path overlay + animated disks that `opt_multi.plot_multi_agent`
shows at the end of optimization -- but with NO dependency on the
optimizer / problem objects. Everything we need is reconstructed from
the CSV plus `agents.json` (for the map path and per-agent radii).

Optional `social.json` (same format as in `opt_multi.py`): during each
event's time window, agents in that event get a red outline ring that
follows the disk and stays on for the full interval.

Usage (from the `trajopt` folder):
    python vis_trajectory.py \
        --csv ./files/trajectory.csv \
        --agents ./files/agents.json \
        --social ./files/social.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation

from sdf_utils import build_vertex_sdf, sdf_interpolation_numpy
from utils import readfile, build_social_highlight_mask, save_matplotlib_animation


def load_trajectory_csv(csv_path):
    """Load a CSV and reshape into (N_agents, T_frames, 2) XY positions
    plus a (T_frames,) time axis. Agent order = sorted `agent_id`.
    """
    df = pd.read_csv(csv_path)
    required = {'frame', 'time_s', 'agent_id', 'x', 'y'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"csv missing columns: {missing}")

    agent_ids = sorted(df['agent_id'].unique().tolist())
    T = int(df['frame'].max()) + 1

    positions = np.zeros((len(agent_ids), T, 2), dtype=np.float64)
    for ai, aid in enumerate(agent_ids):
        sub = df[df['agent_id'] == aid].sort_values('frame')
        if len(sub) != T:
            raise ValueError(
                f"agent {aid} has {len(sub)} rows, expected {T}"
            )
        positions[ai, :, 0] = sub['x'].to_numpy()
        positions[ai, :, 1] = sub['y'].to_numpy()

    times = (
        df[df['agent_id'] == agent_ids[0]]
        .sort_values('frame')['time_s']
        .to_numpy()
    )
    return agent_ids, times, positions


def plot_trajectory(csv_path, agents_json_path,
                    world_size=30.0, dense_res=100, anim_interval=100,
                    show=True, save_path=None, social_json_path=None):
    """Render the saved trajectory: SDF background + per-agent path +
    animated radii disks. Styling mirrors `plot_multi_agent`.
    """
    agent_ids, times, positions = load_trajectory_csv(csv_path)
    N, T, _ = positions.shape
    colors = plt.cm.tab10(np.linspace(0, 1, max(N, 3)))

    with open(agents_json_path, 'r') as f:
        payload = json.load(f)
    map_file = payload['map_file']
    radii_all = payload['radii']
    radii = [float(radii_all[int(aid)]) for aid in agent_ids]

    gridnp, gridnp_binary = readfile(map_file)
    sdf = build_vertex_sdf(gridnp_binary)

    plt.figure(figsize=(12, 10))

    xd = np.linspace(0, world_size, dense_res)
    yd = np.linspace(0, world_size, dense_res)
    Xd, Yd = np.meshgrid(xd, yd)
    Zd = sdf_interpolation_numpy(
        sdf, np.stack([Xd.ravel(), Yd.ravel()], axis=1), world_size,
    ).reshape(dense_res, dense_res)

    H_v, W_v = sdf.shape
    x_v = np.linspace(0, world_size, W_v)
    y_v = np.linspace(0, world_size, H_v)
    Xv, Yv = np.meshgrid(x_v, y_v)

    vmin, vmax = float(Zd.min()), float(Zd.max())
    im = plt.pcolormesh(Xd, Yd, Zd, cmap='RdBu',
                        vmin=vmin, vmax=vmax, alpha=0.5, shading='auto')
    plt.colorbar(im, label='SDF Value')
    plt.scatter(Xv, Yv, c=sdf, cmap='RdBu',
                vmin=vmin, vmax=vmax, s=10, edgecolors='k', linewidths=0.1)
    plt.contour(Xd, Yd, Zd, levels=[0], colors='black', linewidths=1.5)
    plt.gca().set_aspect('equal')

    for ai, aid in enumerate(agent_ids):
        col = colors[ai]
        xs = positions[ai, :, 0]
        ys = positions[ai, :, 1]
        plt.plot(xs, ys, '-', color=col, linewidth=2, label=f'Agent {aid}')
        plt.scatter(xs[0], ys[0], marker='o', s=40, color=col,
                    edgecolors='k', linewidths=0.6)
        plt.scatter(xs[-1], ys[-1], marker='s', s=40, color=col,
                    edgecolors='k', linewidths=0.6)

    ax = plt.gca()
    disks = []
    for ai, r in enumerate(radii):
        c = mpatches.Circle(positions[ai, 0], r, color=colors[ai],
                            alpha=0.6, zorder=10)
        ax.add_patch(c)
        disks.append(c)

    social_rings = None
    social_mask = None
    if social_json_path and os.path.isfile(social_json_path):
        with open(social_json_path, 'r') as f:
            sp = json.load(f)
        evs = sp.get('events', [])
        social_mask = build_social_highlight_mask(evs, agent_ids, times)
        if np.any(social_mask):
            social_rings = []
            for ai, r in enumerate(radii):
                # Ring slightly outside the body disk; on for full meeting interval
                ring_r = r + 0.18
                ring = mpatches.Circle(
                    positions[ai, 0], ring_r,
                    fill=False, edgecolor='red', linewidth=2.4, zorder=11,
                )
                ring.set_visible(bool(social_mask[ai, 0]))
                ax.add_patch(ring)
                social_rings.append(ring)
        else:
            social_mask = None

    # Effective interval from the data itself, so playback matches reality
    # if the CSV's frame rate differs from the default `anim_interval`.
    if T > 1 and float(times[-1]) > 0:
        data_interval_ms = max(
            1, int(round(1000.0 * float(times[-1]) / (T - 1)))
        )
    else:
        data_interval_ms = anim_interval

    def update(frame):
        for ai, d in enumerate(disks):
            d.center = (positions[ai, frame, 0], positions[ai, frame, 1])
        if social_rings is not None and social_mask is not None:
            for ai, ring in enumerate(social_rings):
                ring.center = (positions[ai, frame, 0], positions[ai, frame, 1])
                ring.set_visible(bool(social_mask[ai, frame]))
        return disks

    ani = FuncAnimation(
        plt.gcf(), update,
        frames=T,
        interval=data_interval_ms, blit=False, repeat=True,
    )

    plt.title(f"Trajectory replay ({T} frames, {float(times[-1]):.2f}s)")
    plt.legend(loc='upper right', fontsize=8)
    plt.tight_layout()

    if save_path is not None:
        save_fps = 1000.0 / max(1, int(data_interval_ms))
        save_matplotlib_animation(ani, save_path, fps=save_fps, dpi=100)
        print(f"Saved animation to {save_path}")

    if show:
        plt.show()
    return plt.gcf(), ani


def _build_argparser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', default='./files/trajectory.csv',
                   help='Path to the long-format trajectory CSV.')
    p.add_argument('--agents', default='./files/agents.json',
                   help='Path to the agents JSON (used for map + radii).')
    p.add_argument('--world-size', type=float, default=30.0)
    p.add_argument('--dense-res', type=int, default=100)
    p.add_argument('--anim-interval', type=int, default=100,
                   help='Fallback animation frame interval (ms).')
    p.add_argument('--save', default=None,
                   help='Optional output .mp4 (ffmpeg) or .gif (pillow).')
    p.add_argument('--no-show', action='store_true')
    p.add_argument('--social', default='./files/social.json',
                   help='Optional social events JSON; omit highlight with --no-social.')
    p.add_argument('--no-social', action='store_true',
                   help='Disable red social window rings even if a file exists.')
    return p


if __name__ == '__main__':
    args = _build_argparser().parse_args()
    social_path = None if args.no_social else args.social
    plot_trajectory(
        csv_path=args.csv,
        agents_json_path=args.agents,
        world_size=args.world_size,
        dense_res=args.dense_res,
        anim_interval=args.anim_interval,
        show=not args.no_show,
        save_path=args.save,
        social_json_path=social_path,
    )
