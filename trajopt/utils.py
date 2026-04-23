"""
Common helpers shared by the single- and multi-agent Bezier optimization
demos. This module is deliberately free of any `polysolve.Problem`
definition so it can be imported without picking up demo-specific state.

Contents:
    * map I/O and coordinate conversion (`readfile`, `_xy_to_cell`)
    * A* wrappers (`inflate`, `build_astar_grid`, `plan_path`,
      `simplify_grid_waypoints`, `path2np`)
    * Bezier-parameter initialization from waypoints (`init_param`)
    * Smooth wall-barrier penalty (`clog`) and its plotting helper
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy.ndimage import binary_dilation
import pandas as pd

from a_star import *


def _xy_to_cell(xy, rows, cols):
    """Convert a float world coordinate (x, y) to (col, row) grid indices
    by rounding to the nearest cell and clamping to the grid bounds."""
    col = int(max(0, min(cols - 1, round(float(xy[0])))))
    row = int(max(0, min(rows - 1, round(float(xy[1])))))
    return col, row


def readfile(fp, rows=30, cols=30):
    """Load a grid map. The file format uses 1 for walls and anything else
    for free cells (legacy 2 / 3 values in the file are treated as free --
    start and end are per-agent parameters passed to the planner, not a
    property of the map).

    Returns:
        grid_raw:    the raw numeric grid as read from the file (preserves
                     any 2 / 3 values, purely for plotting / debugging).
        grid_binary: walls-only mask (1 = wall, 0 = free) suitable for SDF
                     construction and A* planning.
    """
    data = []
    with open(fp, 'r') as f:
        lines = [line for line in f.read().splitlines() if line.strip()]
        for i in range(min(rows, len(lines))):
            line_data = list(map(float, lines[i].split()))
            data.append(line_data[:cols])
    grid_raw = np.array(data)
    grid_binary = np.where(grid_raw == 1, 1.0, 0.0)
    return grid_raw, grid_binary


def inflate(gridnp, radius=1):
    """Binary-dilate walls by `radius` cells. Non-wall cells stay 0 -- we
    no longer carry start/end markers through inflation, since endpoints
    are supplied directly to the planner per agent."""
    wall_mask = (gridnp == 1).astype(float)
    structure = np.ones((1 + 2 * radius, 1 + 2 * radius))
    inflated_walls = binary_dilation(wall_mask, structure=structure)
    res_grid = np.zeros_like(gridnp)
    res_grid[inflated_walls == 1] = 1.0
    return res_grid


def build_astar_grid(gridnp, start_xy, end_xy):
    """Build an A* node grid from a numpy map with explicit endpoints.

    Cells with value == 1 become walls; all others are road. The start and
    end cells corresponding to the given float world coordinates (rounded
    to the nearest cell) are always forced to be road, so a start or end
    that lands in an inflated cell is still traversable.
    """
    rows, cols = gridnp.shape
    grid = []
    for i in range(rows):
        row_nodes = []
        for j in range(cols):
            if gridnp[i, j] == 1:
                node = Node(j, i, w=10000, type="wall")
            else:
                node = Node(j, i, w=1, type="road")
            row_nodes.append(node)
        grid.append(row_nodes)

    sc, sr = _xy_to_cell(start_xy, rows, cols)
    start_node = Node(sc, sr, w=1, type="road")
    grid[sr][sc] = start_node

    ec, er = _xy_to_cell(end_xy, rows, cols)
    end_node = Node(ec, er, w=1, type="road")
    grid[er][ec] = end_node

    return grid, start_node, end_node


def path2np(path):
    positions = []
    for p in path:
        positions.append(np.array([p.x, p.y]))
    positions = np.array(positions)
    return positions


def simplify_grid_waypoints(waypoints: np.ndarray) -> np.ndarray:
    if waypoints.shape[0] <= 2:
        return waypoints

    keep = [0]
    prev_dir = np.sign(waypoints[1] - waypoints[0])

    for i in range(1, waypoints.shape[0] - 1):
        cur_dir = np.sign(waypoints[i + 1] - waypoints[i])
        if not np.array_equal(cur_dir, prev_dir):
            keep.append(i)
            prev_dir = cur_dir

    keep.append(waypoints.shape[0] - 1)
    return waypoints[keep]


def plan_path(gridnp, start_xy, end_xy):
    """Run inflate + A* + waypoint simplification for a single agent.

    `start_xy` / `end_xy` are float world coordinates (one per agent);
    the map itself carries no endpoint information.
    """
    grid, start, end = build_astar_grid(inflate(gridnp), start_xy, end_xy)
    path = path2np(a_star(grid, start, end))
    return simplify_grid_waypoints(path)


def init_param(waypoints):
    """
    waypoints (np.ndarray): (N_waypoints, 2)
    """
    N = len(waypoints)
    param_pos = []

    P0 = waypoints[0]
    P3 = waypoints[1]
    P1 = P0 + (P3 - P0) * 0.2  # free
    P2 = P3 - (P3 - P0) * 0.2  # free

    param_pos.append(P1)
    param_pos.append(P2)
    param_pos.append(P3)

    for i in range(1, N - 1):
        P0 = waypoints[i]
        P3 = waypoints[i + 1]
        P2 = P3 - (P3 - P0) * 0.2

        param_pos.append(P2)
        param_pos.append(P3)
    return np.array(param_pos[:-1])


def clog(x, x0=0.05):
    """Smoothed log barrier used as the wall-distance penalty. Returns
    `1e9` for infeasible inputs (`x <= 0`), a decaying bowl on `(0, x0]`,
    and exactly 0 for `x > x0`."""
    safe_x = torch.where(x > 0, x, torch.ones_like(x) * x0)
    raw_val = -(x - x0) ** 2 / safe_x * torch.log(safe_x / x0)
    res = torch.where((x > 0) & (x <= x0), raw_val, torch.full_like(x, 1e9))
    res = torch.where((x > x0), torch.zeros_like(x), res)
    return res


def export_trajectory_csv(multi, param_flat_np, nsec, per_sec_samples,
                          csv_path, device='cpu'):

    n_frames = int((nsec + 1) * per_sec_samples)
    t_eval = torch.linspace(0.0, float(nsec), n_frames, device=device)
    t_np = t_eval.cpu().numpy()

    rows = []
    with torch.no_grad():
        for i, prob in enumerate(multi.probs):
            s, e = multi.slices[i]
            p_use = torch.from_numpy(
                np.asarray(param_flat_np[s:e], dtype=np.float32)
            ).to(device)
            xy_flat, u_flat = prob._split_param(p_use)
            c = prob.unpacker.unpack(xy_flat)
            prob.traj.set_u_param(u_flat)
            pts = prob.traj.evaluate_batch(c, t_eval).reshape(-1, 2).cpu().numpy()
            for f_idx in range(n_frames):
                rows.append((
                    f_idx,
                    float(t_np[f_idx]),
                    i,
                    float(pts[f_idx, 0]),
                    float(pts[f_idx, 1]),
                ))

    df = pd.DataFrame(rows, columns=['frame', 'time_s', 'agent_id', 'x', 'y'])
    df.to_csv(csv_path, index=False)
    return df


def plot_clog():
    fig_barrier, ax_barrier = plt.subplots(figsize=(8, 6))
    x_vals = torch.linspace(-1, 1, 300)
    penalty_vals = torch.tensor([clog(xi).item() for xi in x_vals])

    ax_barrier.plot(x_vals.numpy(), penalty_vals.numpy())
    ax_barrier.axvline(0, color='gray', linestyle='--', label='x = 0')
    ax_barrier.set_title('clog(x)')
    ax_barrier.set_xlabel('x')
    ax_barrier.grid(True)
    ax_barrier.legend()
    plt.tight_layout()
    plt.show()
