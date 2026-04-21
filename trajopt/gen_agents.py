"""
Generate random (start, end) pairs for multi-agent stress tests.

Picks integer cell coordinates that are:
  * not inside walls (after binary dilation by `--inflate` cells);
  * inside a single connected free region (so A* has a feasible path);
  * separated by at least `--min-dist` cells from their partner endpoint;
  * all pairwise start-or-end coordinates separated by `--min-sep` cells
    (so agents don't spawn/end on top of each other).

Writes a JSON file consumable by `opt_multi.py`.

Example:
    python gen_agents.py --map ./files/museum2_map1.txt \
        --n 15 --seed 0 --radius 0.5 --inflate 1 \
        --out ./files/agents15.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import deque

import numpy as np
import matplotlib.pyplot as plt

from utils import readfile, inflate


def _flood_component(free_mask: np.ndarray, seed_rc: tuple[int, int]) -> np.ndarray:
    """BFS 4-connectivity from `seed_rc` (row, col); returns a boolean mask
    of all cells reachable from the seed through free cells."""
    rows, cols = free_mask.shape
    comp = np.zeros_like(free_mask, dtype=bool)
    r0, c0 = seed_rc
    if not (0 <= r0 < rows and 0 <= c0 < cols and free_mask[r0, c0]):
        return comp
    q = deque([(r0, c0)])
    comp[r0, c0] = True
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < rows and 0 <= cc < cols \
                    and free_mask[rr, cc] and not comp[rr, cc]:
                comp[rr, cc] = True
                q.append((rr, cc))
    return comp


def _nearest_free_cell(free_mask: np.ndarray,
                       seed_rc: tuple[int, int]) -> tuple[int, int]:
    """BFS outward from `seed_rc` (allowed to start inside a wall) and
    return the nearest cell where `free_mask` is True."""
    rows, cols = free_mask.shape
    visited = np.zeros_like(free_mask, dtype=bool)
    q = deque([seed_rc])
    visited[seed_rc[0], seed_rc[1]] = True
    while q:
        r, c = q.popleft()
        if 0 <= r < rows and 0 <= c < cols and free_mask[r, c]:
            return (r, c)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < rows and 0 <= cc < cols and not visited[rr, cc]:
                visited[rr, cc] = True
                q.append((rr, cc))
    raise RuntimeError("No free cell found on the map.")


def _center_connected_component(free_mask: np.ndarray,
                                center_xy: tuple[float, float] | None = None
                                ) -> np.ndarray:
    """Connected free region that contains the map center (or the nearest
    free cell to the given center). Ignores other disconnected rooms."""
    rows, cols = free_mask.shape
    if center_xy is None:
        cy, cx = rows // 2, cols // 2
    else:
        cx = int(max(0, min(cols - 1, round(center_xy[0]))))
        cy = int(max(0, min(rows - 1, round(center_xy[1]))))
    seed = _nearest_free_cell(free_mask, (cy, cx))
    return _flood_component(free_mask, seed)


def generate(map_file: str, n_agents: int, radius: float, inflate_cells: int,
             min_dist: float, min_sep: float, seed: int,
             center_xy: tuple[float, float] | None = None,
             max_attempts: int = 10000):
    gridnp, gridnp_binary = readfile(map_file)
    inflated = inflate(gridnp_binary, radius=inflate_cells)
    free_mask = inflated == 0  # (rows, cols), True = legal cell

    reachable = _center_connected_component(free_mask, center_xy=center_xy)
    rows, cols = reachable.shape
    ys, xs = np.where(reachable)  # y = row, x = col
    candidates = list(zip(xs.tolist(), ys.tolist()))  # (x, y)
    if len(candidates) < 2 * n_agents:
        raise RuntimeError(
            f"Only {len(candidates)} reachable cells; need >= {2 * n_agents}"
        )

    rng = random.Random(seed)
    chosen: list[tuple[float, float]] = []

    def far_enough(pt, others, d):
        for o in others:
            if (pt[0] - o[0]) ** 2 + (pt[1] - o[1]) ** 2 < d * d:
                return False
        return True

    starts, ends = [], []
    attempts = 0
    while len(starts) < n_agents and attempts < max_attempts:
        attempts += 1
        s = rng.choice(candidates)
        if not far_enough(s, chosen, min_sep):
            continue
        e = rng.choice(candidates)
        if s == e:
            continue
        if (s[0] - e[0]) ** 2 + (s[1] - e[1]) ** 2 < min_dist * min_dist:
            continue
        if not far_enough(e, chosen + [s], min_sep):
            continue
        starts.append(s)
        ends.append(e)
        chosen.extend([s, e])

    if len(starts) < n_agents:
        raise RuntimeError(
            f"Could only place {len(starts)}/{n_agents} agents after "
            f"{attempts} attempts; relax --min-dist / --min-sep or lower --n."
        )

    # Shared default speed profile (`k` in Trajectory): 15 frames of 1.0.
    # Kept per-agent so each entry can be edited independently later.
    default_status_seq = [1.0] * 15

    payload = {
        "map_file": map_file,
        "inflate_cells": inflate_cells,
        "n_agents": n_agents,
        "frame_dt": 1.0,
        "radii": [float(radius)] * n_agents,
        "agents": [
            {"start": [float(s[0]), float(s[1])],
             "end":   [float(e[0]), float(e[1])],
             "status_seq": list(default_status_seq)}
            for s, e in zip(starts, ends)
        ],
    }
    return payload, gridnp, inflated


def _plot_layout(payload, gridnp, inflated, out_png: str | None):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(inflated, cmap='Greys', origin='upper',
              extent=[0, gridnp.shape[1], gridnp.shape[0], 0], alpha=0.4)
    ax.imshow(gridnp == 1, cmap='Greys', origin='upper',
              extent=[0, gridnp.shape[1], gridnp.shape[0], 0], alpha=0.9)
    colors = plt.cm.tab20(np.linspace(0, 1, len(payload["agents"])))
    for i, a in enumerate(payload["agents"]):
        sx, sy = a["start"]
        ex, ey = a["end"]
        ax.plot([sx, ex], [sy, ey], '-', color=colors[i], alpha=0.6)
        ax.scatter(sx, sy, marker='o', s=60, color=colors[i],
                   edgecolors='k', linewidths=0.6)
        ax.scatter(ex, ey, marker='*', s=90, color=colors[i],
                   edgecolors='k', linewidths=0.6)
        ax.text(sx + 0.2, sy + 0.2, f"S{i}", fontsize=7)
        ax.text(ex + 0.2, ey + 0.2, f"E{i}", fontsize=7)
    ax.set_aspect('equal')
    ax.set_title(f"{payload['n_agents']} agents on {payload['map_file']} "
                 f"(inflate={payload['inflate_cells']})")
    ax.set_xlim(0, gridnp.shape[1])
    ax.set_ylim(gridnp.shape[0], 0)
    plt.tight_layout()
    if out_png:
        plt.savefig(out_png, dpi=120)
        print(f"preview -> {out_png}")
    plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="./files/museum2_map1.txt")
    ap.add_argument("--n", type=int, default=15,
                    help="number of agents (10-20 recommended)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--radius", type=float, default=0.5,
                    help="disk radius for every agent")
    ap.add_argument("--inflate", type=int, default=1,
                    help="wall dilation (in cells) used to decide legality")
    ap.add_argument("--min-dist", type=float, default=6.0,
                    help="minimum start-end distance for each agent")
    ap.add_argument("--min-sep", type=float, default=1.5,
                    help="minimum separation between any two chosen points")
    ap.add_argument("--out", default="./files/agents.json")
    ap.add_argument("--preview", action="store_true",
                    help="also render + save a PNG preview next to --out")
    ap.add_argument("--center", nargs=2, type=float, default=None,
                    metavar=("X", "Y"),
                    help="world coord of a point that must lie in the "
                         "reachable region (default: map geometric center)")
    args = ap.parse_args()

    payload, gridnp, inflated = generate(
        map_file=args.map, n_agents=args.n, radius=args.radius,
        inflate_cells=args.inflate, min_dist=args.min_dist,
        min_sep=args.min_sep, seed=args.seed,
        center_xy=tuple(args.center) if args.center is not None else None,
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {args.out}  ({payload['n_agents']} agents)")

    if args.preview:
        png = os.path.splitext(args.out)[0] + ".png"
        _plot_layout(payload, gridnp, inflated, png)


if __name__ == "__main__":
    main()
