"""Animate optimized trajectories from cg_cd_opt.json.

Coloring matches bp_groups.png: same BP group → saturated color; ungrouped → light gray.
Red rings mark agents currently in collision (same-time d < 2*coll_tau, the barrier's
contact distance: one body half-width each).

  python anim_traj.py --cg_cd logs/sp/cg_cd_opt.json --out logs/sp/traj_anim.gif
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle

import grad_hess as gh
import grid_sdf as gsdf
from trajectory import make_trajectory
from utils import CONFIG, load_agents_init
from viz import _wall_mesh


def load_trajs(cg_cd_path: Path):
    payload = json.loads(cg_cd_path.read_text())
    k = int(CONFIG["k"])
    duration = float(CONFIG["traj_duration"])
    reparam = str(CONFIG["reparam"])
    trajs = []
    for cg_list, cd_list in zip(payload["cg"], payload["cd"]):
        cg = torch.as_tensor(cg_list, dtype=torch.float64)
        cd = torch.as_tensor(cd_list, dtype=torch.float64)
        trajs.append(make_trajectory(cg, cd, duration, k=k, reparam=reparam))
    return trajs


def _vivid(rgb, sat=1.35, val=0.85):
    """Push tab color toward more saturated / darker for grouped agents."""
    r, g, b = to_rgb(rgb)
    mx = max(r, g, b) + 1e-12
    # scale toward max channel (saturation), then darken
    r, g, b = [min(1.0, c + (mx - c) * (sat - 1.0)) for c in (r, g, b)]
    r, g, b = [c * val for c in (r, g, b)]
    return (r, g, b, 1.0)


def bp_colors(n: int, groups: list[list[int]]) -> tuple[list, np.ndarray]:
    """Grouped: vivid tab10; ungrouped: light gray. Also return gid (-1 if none)."""
    cmap = plt.get_cmap("tab10")
    gid = np.full(n, -1, dtype=int)
    for gi, g in enumerate(groups):
        for a in g:
            if 0 <= int(a) < n:
                gid[int(a)] = gi
    gray = (0.78, 0.78, 0.78, 1.0)
    colors = [
        _vivid(cmap(gid[i] % 10)) if gid[i] >= 0 else gray
        for i in range(n)
    ]
    return colors, gid


def colliding_mask(pts: np.ndarray, contact: float) -> np.ndarray:
    n, F, _ = pts.shape
    hit = np.zeros((n, F), dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(pts[i] - pts[j], axis=-1)
            coll = d < contact
            hit[i] |= coll
            hit[j] |= coll
    return hit


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cg_cd", type=Path, default=Path("logs/sp/cg_cd_opt.json"))
    ap.add_argument("--summary", type=Path, default=Path("logs/sp/solo_once_summary.json"))
    ap.add_argument("--out", type=Path, default=Path("logs/sp/traj_anim.mp4"))
    ap.add_argument("--n_frames", type=int, default=120)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--trail", type=int, default=70, help="trail length in frames (0=off)")
    ap.add_argument("--attr_json", type=Path, default=None,
                    help="agents json with attraction_constraints; blue circles enclose each "
                         "group, drawn only while t is inside that group's [t0, t1]")
    ap.add_argument(
        "--t_end", type=float, default=None,
        help="collision-window end (s); red rings show only for t ≤ t_end. "
             "default = coll_horizon from config. The animation itself always spans the "
             "full traj_duration so the whole geometry stays drawn.",
    )
    args = ap.parse_args()

    trajs = load_trajs(args.cg_cd)
    n = len(trajs)
    summary = json.loads(args.summary.read_text())
    # optimizer5 writes "blocks"; older runs wrote "bp_groups".
    raw = summary.get("bp_groups", summary.get("blocks", []))
    groups = [list(map(int, g)) for g in raw]
    attr = []
    if args.attr_json is not None:
        for item in load_agents_init(args.attr_json).get("attraction_constraints", []) or []:
            ids, t0, t1 = gh.parse_attraction_item(item)
            attr.append(([i for i in ids if 0 <= i < n], float(t0), float(t1)))
    colors, gid = bp_colors(n, groups)

    t_coll_end = float(args.t_end) if args.t_end is not None else float(CONFIG["coll_horizon"])
    t_anim_end = float(CONFIG["traj_duration"])  # full geometry drawn as faint background
    contact = 2.0 * float(CONFIG["coll_tau"])
    xy_max = float(CONFIG["traj_plot_xy_max"])
    # Animate only the collision window [0, t_coll_end]; the full 30s trajectory is the
    # static faint background drawn below (t_path spans t_anim_end).
    t = torch.linspace(0.0, t_coll_end, args.n_frames, dtype=torch.float64)
    pts = torch.stack([tr.p(t) for tr in trajs], dim=0).detach().cpu().numpy()
    hit = colliding_mask(pts, contact)
    ring_r = 0.5 * contact   # drawn body radius = coll_tau

    sdf = gsdf.load_sdf(CONFIG["map_path"])
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    gx, gy, gz = _wall_mesh(sdf, xy_max, trajs[0].cg.dtype, trajs[0].cg.device)
    ax.contour(gx, gy, gz, levels=[0.0], colors="k", linewidths=0.9, alpha=0.55)
    ax.contourf(gx, gy, gz, levels=20, cmap="RdBu", alpha=0.18)

    t_path = torch.linspace(0.0, t_anim_end, int(CONFIG["viz_n_plot"]), dtype=torch.float64)
    for i, tr in enumerate(trajs):
        xy = tr.p(t_path).detach().cpu().numpy()
        if gid[i] >= 0:
            ax.plot(xy[:, 0], xy[:, 1], "-", color=colors[i], lw=1.0, alpha=0.55)
        else:
            ax.plot(xy[:, 0], xy[:, 1], "-", color=colors[i], lw=0.5, alpha=0.2)

    scat = ax.scatter(
        pts[:, 0, 0], pts[:, 0, 1],
        c=colors, s=36, zorder=5, edgecolors="k", linewidths=0.25,
    )
    trails = []
    for i in range(n):
        if gid[i] >= 0:
            line, = ax.plot([], [], "-", color=colors[i], lw=2.0, alpha=0.95)
        else:
            line, = ax.plot([], [], "-", color=colors[i], lw=1.0, alpha=0.45)
        trails.append(line)
    rings = [
        Circle(
            (float(pts[i, 0, 0]), float(pts[i, 0, 1])), ring_r,
            fill=False, ec="red", lw=2.0, alpha=0.0, zorder=6,
        )
        for i in range(n)
    ]
    for ring in rings:
        ax.add_patch(ring)
    attr_rings = [
        Circle((0.0, 0.0), 0.1, fill=False, ec="tab:blue", lw=1.8, alpha=0.0, zorder=7)
        for _ in attr
    ]
    for c in attr_rings:
        ax.add_patch(c)
    title = ax.set_title("")
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    def update(fi: int):
        scat.set_offsets(pts[:, fi, :])
        if args.trail > 0:
            i0 = max(0, fi - args.trail)
            for i, line in enumerate(trails):
                line.set_data(pts[i, i0 : fi + 1, 0], pts[i, i0 : fi + 1, 1])
        n_hit = 0
        in_window = float(t[fi]) <= t_coll_end
        for i, ring in enumerate(rings):
            ring.center = (float(pts[i, fi, 0]), float(pts[i, fi, 1]))
            on = bool(hit[i, fi]) and in_window
            ring.set_alpha(0.95 if on else 0.0)
            n_hit += int(on)
        n_attr_on = 0
        for c, (ids, t0, t1) in zip(attr_rings, attr):
            if t0 <= float(t[fi]) <= t1 and len(ids) >= 2:
                P = pts[ids, fi, :]
                ctr = P.mean(axis=0)
                c.center = (float(ctr[0]), float(ctr[1]))
                c.set_radius(float(np.linalg.norm(P - ctr, axis=-1).max()) + 0.5 * contact)
                c.set_alpha(0.9)
                n_attr_on += 1
            else:
                c.set_alpha(0.0)
        title.set_text(
            f"t = {float(t[fi]):.2f} / {t_coll_end:.0f}s   agents={n}   "
            f"colliding={n_hit}   attr active={n_attr_on}/{len(attr)}  "
            f"(red d < {contact:g}; full traj={t_anim_end:.0f}s shown)"
        )
        return (scat, title, *trails, *rings, *attr_rings)

    anim = FuncAnimation(fig, update, frames=args.n_frames, interval=1000 / args.fps, blit=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix.lower() == ".gif":
        writer = PillowWriter(fps=args.fps)
    else:
        writer = FFMpegWriter(fps=args.fps, codec="libx264", bitrate=4000)
    anim.save(args.out, writer=writer)
    plt.close(fig)
    print(
        f"saved {args.out.resolve()}  "
        f"(groups={len(groups)}, attraction={len(attr)}, anim window={t_coll_end:.0f}s, "
        f"full traj={t_anim_end:.0f}s as bg, trail={args.trail}, red ring r={ring_r:g})"
    )


if __name__ == "__main__":
    main()
