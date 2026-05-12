import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

CURRENT_DIR = Path(__file__).resolve().parent
TRAJOPT_DIR = CURRENT_DIR.parent / "trajopt"
for p in [str(CURRENT_DIR), str(TRAJOPT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from sdf_utils import build_vertex_sdf, sdf_interpolation_numpy
from utils import readfile
from world_config import WorldConfig


def plot_world(config_path, world_size=30.0, dense_res=100, save_path=None, show=True):
    cfg = WorldConfig.from_json(config_path)

    gridnp, gridnp_binary = readfile(cfg.map_path)
    sdf = build_vertex_sdf(gridnp_binary)

    with open(cfg.agents_path) as f:
        agents = json.load(f)
    with open(cfg.anchors_path) as f:
        anchors = json.load(f)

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
    ax = plt.gca()
    ax.set_aspect('equal')

    for name, p in anchors.items():
        plt.scatter(p[0], p[1], marker='*', s=180,
                    edgecolor='black', facecolor='gold', zorder=12)
        plt.text(p[0] + 0.3, p[1] + 0.3, name, fontsize=8, zorder=12)

    N = len(agents)
    colors = plt.cm.tab10(np.linspace(0, 1, max(N, 3)))
    r = float(cfg.agent_r)
    for i, a in enumerate(agents):
        s = a["start"]
        # `end` is optional in agents.json — fall back to the anchor that
        # `goal` names (matches the resolution in world/run_t2.py).
        e = a.get("end")
        if e is None and a.get("goal") in anchors:
            e = anchors[a["goal"]]
        if e is None:
            e = s  # no goal/end; just draw a degenerate point
        col = colors[i]
        plt.plot([s[0], e[0]], [s[1], e[1]], '--', color=col, linewidth=1.0, alpha=0.5)
        plt.scatter(s[0], s[1], marker='o', s=60, color=col,
                    edgecolors='k', linewidths=0.6, label=f'Agent {i}')
        plt.scatter(e[0], e[1], marker='s', s=60, color=col,
                    edgecolors='k', linewidths=0.6)
        ax.add_patch(mpatches.Circle(s, r, color=col, alpha=0.4, zorder=9))
        plt.text(s[0] + 0.3, s[1] + 0.3, f'{i}', fontsize=9, color=col, zorder=12)

    plt.title(f"World static: {Path(cfg.map_path).name}  ({N} agents)")
    plt.legend(loc='upper right', fontsize=8)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=120)
        print(f"Saved -> {save_path}")
    if show:
        plt.show()
    return plt.gcf()


def _build_argparser():
    p = argparse.ArgumentParser(description="Static plot of map SDF + agent starts/ends.")
    p.add_argument('--config', '-c',
                   default=str(CURRENT_DIR / "files" / "club" / "world_config.json"))
    p.add_argument('--world-size', type=float, default=30.0)
    p.add_argument('--dense-res', type=int, default=100)
    p.add_argument('--save', default=None)
    p.add_argument('--no-show', action='store_true')
    return p


if __name__ == '__main__':
    args = _build_argparser().parse_args()
    plot_world(
        config_path=args.config,
        world_size=args.world_size,
        dense_res=args.dense_res,
        save_path=args.save,
        show=not args.no_show,
    )
