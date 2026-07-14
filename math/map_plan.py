"""Grid map I/O + A* waypoint planning — same algorithm as trajopt (8-connected + inflate)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

# Load trajopt/a_star.py by path (do NOT put trajopt on sys.path — shadows math/).
_ASTAR_PATH = Path(__file__).resolve().parent.parent / "trajopt" / "a_star.py"
_spec = importlib.util.spec_from_file_location("trajopt_a_star", _ASTAR_PATH)
_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_mod)
Node = _mod.Node
a_star = _mod.a_star


def load_occupancy(map_path: Path) -> np.ndarray:
    """Load square occupancy grid: 1 = wall, 0 = free. Shape (rows, cols)."""
    lines = [ln for ln in Path(map_path).read_text().splitlines() if ln.strip()]
    data = [list(map(int, ln.split())) for ln in lines]
    occ = np.asarray(data, dtype=np.float64)
    if occ.ndim != 2 or occ.shape[0] != occ.shape[1]:
        raise ValueError(f"map must be square 2D, got {occ.shape}")
    return occ


def inflate(gridnp: np.ndarray, radius: int = 1) -> np.ndarray:
    """Binary-dilate walls by ``radius`` cells (identical to trajopt.utils.inflate)."""
    wall_mask = (gridnp == 1).astype(float)
    structure = np.ones((1 + 2 * radius, 1 + 2 * radius))
    inflated_walls = binary_dilation(wall_mask, structure=structure)
    res_grid = np.zeros_like(gridnp)
    res_grid[inflated_walls == 1] = 1.0
    return res_grid


def _xy_to_cell(xy, rows: int, cols: int) -> tuple[int, int]:
    col = int(max(0, min(cols - 1, round(float(xy[0])))))
    row = int(max(0, min(rows - 1, round(float(xy[1])))))
    return col, row


def free_cells(occ: np.ndarray) -> np.ndarray:
    """(N, 2) int array of (col, row) free cells (interior)."""
    rows, cols = occ.shape
    rr, cc = np.where(occ == 0)
    mask = (rr > 0) & (rr < rows - 1) & (cc > 0) & (cc < cols - 1)
    return np.stack([cc[mask], rr[mask]], axis=1)


def path2np(path) -> np.ndarray | None:
    if path is None:
        return None
    return np.asarray([[p.x, p.y] for p in path], dtype=np.float64)


def build_astar_grid(gridnp, start_xy, end_xy):
    """Build Node grid; force start/end cells to road (trajopt.utils.build_astar_grid)."""
    rows, cols = gridnp.shape
    grid = []
    for i in range(rows):
        row_nodes = []
        for j in range(cols):
            if gridnp[i, j] == 1:
                row_nodes.append(Node(j, i, w=10000, type="wall"))
            else:
                row_nodes.append(Node(j, i, w=1, type="road"))
        grid.append(row_nodes)

    sc, sr = _xy_to_cell(start_xy, rows, cols)
    start_node = Node(sc, sr, w=1, type="road")
    grid[sr][sc] = start_node

    ec, er = _xy_to_cell(end_xy, rows, cols)
    if (er, ec) == (sr, sc):
        end_node = start_node
    else:
        end_node = Node(ec, er, w=1, type="road")
        grid[er][ec] = end_node
    return grid, start_node, end_node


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


def resample_waypoints_max_segment_length(waypoints: np.ndarray, max_segment_length: float) -> np.ndarray:
    w = np.asarray(waypoints, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 2:
        raise ValueError("waypoints must have shape (N, 2)")
    if w.shape[0] <= 1 or max_segment_length <= 0:
        return w.copy()
    out = [w[0].copy()]
    max_len = float(max_segment_length)
    for i in range(w.shape[0] - 1):
        a, b = w[i], w[i + 1]
        d = float(np.linalg.norm(b - a))
        if d < 1e-12:
            continue
        if d <= max_len:
            out.append(b.copy())
            continue
        n_sub = max(2, int(np.ceil(d / max_len)))
        for k in range(1, n_sub):
            out.append(a + (k / n_sub) * (b - a))
        out.append(b.copy())
    return np.stack(out, axis=0)


def polyline_length(waypoints: np.ndarray) -> float:
    w = np.asarray(waypoints, dtype=np.float64).reshape(-1, 2)
    if w.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(w[1:] - w[:-1], axis=1).sum())


def plan_path(occ: np.ndarray, start_xy, end_xy, *, wp_seg: float = 5.0, inflate_r: int = 1) -> np.ndarray:
    """inflate → trajopt a_star → simplify → resample (same pipeline as trajopt.utils.plan_path)."""
    grid, start, end = build_astar_grid(inflate(occ, inflate_r), start_xy, end_xy)
    path = path2np(a_star(grid, start, end))
    if path is None:
        grid, start, end = build_astar_grid(occ, start_xy, end_xy)
        path = path2np(a_star(grid, start, end))
    if path is None:
        raise RuntimeError(f"A* found no path from {tuple(start_xy)} to {tuple(end_xy)}")
    if path.shape[0] < 2:
        path = np.vstack([path, path[-1:]])
    path = simplify_grid_waypoints(path)
    path = resample_waypoints_max_segment_length(path, wp_seg)
    path = path.astype(np.float64, copy=True)
    path[0] = np.asarray(start_xy, dtype=np.float64).reshape(2)
    path[-1] = np.asarray(end_xy, dtype=np.float64).reshape(2)
    return path


def sample_start_end(
    occ: np.ndarray,
    rng: np.random.Generator,
    *,
    min_sep: float = 12.0,
    max_tries: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Random free start/end (prefer inflate-cleared cells); Euclidean sep ≥ min_sep."""
    safe = free_cells(inflate(occ, 1))
    pool = safe if len(safe) >= 4 else free_cells(occ)
    if len(pool) < 2:
        raise RuntimeError("map has fewer than 2 free cells")
    for _ in range(max_tries):
        i, j = rng.choice(len(pool), size=2, replace=False)
        # Match trajopt path coords: integer cell (col, row) as world (x, y)
        s = np.array([float(pool[i, 0]), float(pool[i, 1])], dtype=np.float64)
        e = np.array([float(pool[j, 0]), float(pool[j, 1])], dtype=np.float64)
        if float(np.linalg.norm(s - e)) >= min_sep:
            return s, e
    i, j = rng.choice(len(pool), size=2, replace=False)
    return (
        np.array([float(pool[i, 0]), float(pool[i, 1])], dtype=np.float64),
        np.array([float(pool[j, 0]), float(pool[j, 1])], dtype=np.float64),
    )
