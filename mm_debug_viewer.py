from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.interpolate import CubicSpline

from motionmatching_py import MotionMatcher
from motionmatching_py.math3d import normalize, quat_rotate


def _build_edges(matcher: MotionMatcher) -> List[Tuple[int, int]]:
    edges: List[Tuple[int, int]] = [(0, 1)]
    for joint in matcher.animation.joints[1:]:
        edges.append((joint.parent_index + 1, joint.index + 1))
    return edges


def _quat_to_yaw(q: np.ndarray) -> float:
    fwd = quat_rotate(q, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    return float(np.arctan2(fwd[0], fwd[2]))


def _rotate_y(v2: np.ndarray, yaw: float) -> np.ndarray:
    c = np.cos(yaw)
    s = np.sin(yaw)
    return np.array([c * v2[0] + s * v2[1], 0.0, -s * v2[0] + c * v2[1]], dtype=np.float64)


def _rotate_y_dirs(d2: np.ndarray, yaw: float) -> np.ndarray:
    c = np.cos(yaw)
    s = np.sin(yaw)
    out = np.empty((len(d2), 3), dtype=np.float64)
    out[:, 0] = c * d2[:, 0] + s * d2[:, 1]
    out[:, 1] = 0.0
    out[:, 2] = -s * d2[:, 0] + c * d2[:, 1]
    return normalize(out)


def _make_query(mode: str, scale: float = 1.0):
    if mode == "forward":
        ctrl = np.array([[0.0, 0.0], [0.0, 0.18], [0.0, 0.42], [0.0, 0.62]], dtype=np.float64)
        tt = np.array([0.0, 0.3, 0.7, 1.0], dtype=np.float64)
    elif mode == "left":
        ctrl = np.array([[0.0, 0.0], [-0.08, 0.15], [-0.20, 0.38], [-0.35, 0.58]], dtype=np.float64)
        tt = np.array([0.0, 0.28, 0.68, 1.0], dtype=np.float64)
    elif mode == "right":
        ctrl = np.array([[0.0, 0.0], [0.08, 0.15], [0.20, 0.38], [0.35, 0.58]], dtype=np.float64)
        tt = np.array([0.0, 0.28, 0.68, 1.0], dtype=np.float64)
    elif mode == "arc":
        ctrl = np.array([[0.0, 0.0], [0.10, 0.10], [0.28, 0.32], [0.45, 0.55]], dtype=np.float64)
        tt = np.array([0.0, 0.22, 0.62, 1.0], dtype=np.float64)
    elif mode == "s":
        ctrl = np.array([[0.0, 0.0], [0.18, 0.12], [-0.08, 0.34], [0.25, 0.58]], dtype=np.float64)
        tt = np.array([0.0, 0.18, 0.58, 1.0], dtype=np.float64)
    else:
        raise ValueError(f"unknown mode: {mode}")

    ctrl = ctrl * scale
    sx = CubicSpline(tt, ctrl[:, 0], bc_type="natural")
    sz = CubicSpline(tt, ctrl[:, 1], bc_type="natural")
    sample_t = np.array([0.35, 0.65, 1.0], dtype=np.float64)
    pos = np.column_stack([sx(sample_t), sz(sample_t)])
    vel = np.column_stack([sx(sample_t, 1), sz(sample_t, 1)])
    direction = normalize(np.column_stack([vel[:, 0], np.zeros(len(vel)), vel[:, 1]]))[:, [0, 2]]
    dense_t = np.linspace(0.0, 1.0, 100)
    dense = np.column_stack([sx(dense_t), sz(dense_t)])
    return pos, direction, ctrl, dense


def _apply_variant(pos2: np.ndarray, dir2: np.ndarray, dense2: np.ndarray, variant: str):
    def tx(a: np.ndarray) -> np.ndarray:
        b = np.array(a, copy=True)
        if variant == "normal":
            return b
        if variant == "flipx":
            b[..., 0] *= -1.0
            return b
        if variant == "flipz":
            b[..., 1] *= -1.0
            return b
        if variant == "swapxz":
            return b[..., [1, 0]]
        if variant == "swap_flipx":
            b = b[..., [1, 0]]
            b[..., 0] *= -1.0
            return b
        if variant == "swap_flipz":
            b = b[..., [1, 0]]
            b[..., 1] *= -1.0
            return b
        raise ValueError(f"unknown variant: {variant}")

    pos_v = tx(pos2)
    dense_v = tx(dense2)
    dir_v = tx(dir2)
    dir_v = dir_v / np.maximum(np.linalg.norm(dir_v, axis=1, keepdims=True), 1e-12)
    return pos_v, dir_v, dense_v


def _main_prediction_frames(matcher: MotionMatcher) -> List[int]:
    feats = [f for f in matcher.config.trajectory_features if f.feature_type == 0 and f.is_main_position_feature]
    if feats:
        return list(feats[0].frames_prediction)
    return list(matcher.config.trajectory_features[0].frames_prediction)


def _matched_future_world(matcher: MotionMatcher, frame_index: int) -> np.ndarray:
    pred = _main_prediction_frames(matcher)
    pts = []
    for dt in pred:
        fidx = min(frame_index + dt, matcher.all_world_positions.shape[0] - 1)
        pts.append(matcher.all_world_positions[fidx, 0])
    return np.asarray(pts, dtype=np.float64)


def _query_world(result, local_query_pos: np.ndarray, local_query_dir: np.ndarray, dense_local: np.ndarray):
    yaw = _quat_to_yaw(result.root_rotation)
    root = result.root_position
    q_pts = np.stack([root + _rotate_y(p, yaw) for p in local_query_pos], axis=0)
    q_dense = np.stack([root + _rotate_y(p, yaw) for p in dense_local], axis=0)
    q_dirs = _rotate_y_dirs(local_query_dir, yaw)
    return q_pts, q_dirs, q_dense


def _search_debug(matcher: MotionMatcher, query: np.ndarray, trajectory_only: bool = False):
    mask = matcher.valid.copy()
    feat = matcher.features[mask]
    diffs = feat - query[None, :]

    traj_diffs = diffs[:, :matcher.pose_feature_offset]
    pose_diffs = diffs[:, matcher.pose_feature_offset:]
    traj_costs = np.sum(traj_diffs * traj_diffs, axis=1)
    pose_costs = np.sum(pose_diffs * pose_diffs, axis=1)
    total_costs = traj_costs if trajectory_only else (traj_costs + pose_costs)

    rel = int(np.argmin(total_costs))
    frame_index = int(np.flatnonzero(mask)[rel])
    result = matcher.get_pose_result(frame_index, float(total_costs[rel]))
    return result, float(total_costs[rel]), float(traj_costs[rel]), float(pose_costs[rel])


def _summarize_query_vs_match(matcher: MotionMatcher, result, query_pos2: np.ndarray, query_dir2: np.ndarray) -> Dict[str, np.ndarray]:
    matched = _matched_future_world(matcher, result.frame_index)
    root = result.root_position
    yaw = _quat_to_yaw(result.root_rotation)
    query_world, query_dirs, _ = _query_world(result, query_pos2, query_dir2, query_pos2)

    rel = matched[:, [0, 2]] - root[[0, 2]][None, :]
    c = np.cos(-yaw)
    s = np.sin(-yaw)
    matched_local = np.empty_like(rel)
    matched_local[:, 0] = c * rel[:, 0] + s * rel[:, 1]
    matched_local[:, 1] = -s * rel[:, 0] + c * rel[:, 1]

    return {
        "query_local": query_pos2,
        "query_dir_local": query_dir2,
        "query_world": query_world,
        "query_dir_world": query_dirs,
        "matched_world": matched,
        "matched_local": matched_local,
    }


def render_debug(
    matcher: MotionMatcher,
    result,
    query_pos2: np.ndarray,
    query_dir2: np.ndarray,
    dense2: np.ndarray,
    out_path: Path,
    azim: float = -65.0,
    elev: float = 20.0,
    traj_cost: float | None = None,
    pose_cost: float | None = None,
    variant: str = "normal",
    trajectory_only: bool = False,
):
    import matplotlib.pyplot as plt

    edges = _build_edges(matcher)
    pts = result.world_positions
    root = result.root_position
    matched = _matched_future_world(matcher, result.frame_index)
    query_world, query_dirs, dense_world = _query_world(result, query_pos2, query_dir2, dense2)

    cloud = np.concatenate([pts, matched, query_world, dense_world, root[None, :]], axis=0)
    xyz_min = cloud.min(axis=0)
    xyz_max = cloud.max(axis=0)
    center = 0.5 * (xyz_min + xyz_max)
    radius = max(0.65 * np.max(xyz_max - xyz_min), 1.2)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    plane_half = max(radius * 1.1, 2.0)
    gx = np.array([
        [center[0] - plane_half, center[0] + plane_half],
        [center[0] - plane_half, center[0] + plane_half],
    ])
    gz = np.array([
        [center[2] - plane_half, center[2] - plane_half],
        [center[2] + plane_half, center[2] + plane_half],
    ])
    gy = np.zeros_like(gx)
    ax.plot_surface(gx, gz, gy, alpha=0.10, shade=False)

    for i, j in edges:
        seg = pts[[i, j]]
        ax.plot(seg[:, 0], seg[:, 2], seg[:, 1], lw=2)

    ax.plot(dense_world[:, 0], dense_world[:, 2], dense_world[:, 1], linestyle="--", lw=2.0, color="tab:blue", label="query spline")
    ax.scatter(query_world[:, 0], query_world[:, 2], query_world[:, 1], s=45, color="tab:blue", label="query samples")
    ax.plot(matched[:, 0], matched[:, 2], matched[:, 1], linestyle="-.", lw=2.0, color="tab:orange", label="matched future")
    ax.scatter(matched[:, 0], matched[:, 2], matched[:, 1], s=45, color="tab:orange")
    ax.scatter([root[0]], [root[2]], [root[1]], s=60, color="tab:red", label="matched root")

    arrow_scale = 0.22
    ax.quiver(
        query_world[:, 0], query_world[:, 2], query_world[:, 1],
        query_dirs[:, 0], query_dirs[:, 2], query_dirs[:, 1],
        length=arrow_scale, normalize=True, color="tab:blue", linewidths=1.6,
    )

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[2] - radius, center[2] + radius)
    ax.set_zlim(-0.02, max(2.0, xyz_max[1] + 0.2))
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_zlabel("Y")
    try:
        ax.set_box_aspect((1, 1, 0.8))
    except Exception:
        pass
    ax.view_init(elev=elev, azim=azim)

    title = f"Motion matching debug — frame {result.frame_index}, total {result.cost:.3f}"
    if traj_cost is not None and pose_cost is not None:
        mode_txt = "traj-only" if trajectory_only else "full"
        title += f"\nvariant {variant}, mode {mode_txt}, traj {traj_cost:.3f}, pose {pose_cost:.3f}"
    ax.set_title(title)
    ax.legend(loc="upper right")

    out_path = Path(out_path)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Debug a single motion-matching query against the sample database.")
    parser.add_argument("repo_root", type=Path, help="Path to the MotionMatching-main repo root")
    parser.add_argument("--output", type=Path, default=Path("mm_debug.png"))
    parser.add_argument("--mode", choices=["forward", "left", "right", "arc", "s"], default="s")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--current-frame", type=int, default=800, help="Reference frame used to keep the current pose features")
    parser.add_argument("--azim", type=float, default=-65.0)
    parser.add_argument("--elev", type=float, default=20.0)
    parser.add_argument("--trajectory-only", action="store_true", help="Ignore pose features and match only on trajectory features")
    parser.add_argument("--variant", choices=["normal", "flipx", "flipz", "swapxz", "swap_flipx", "swap_flipz"], default="normal")
    parser.add_argument("--try-all-variants", action="store_true", help="Evaluate all coordinate variants and pick the best one")
    args = parser.parse_args()

    matcher = MotionMatcher.from_unity_repo(args.repo_root)
    query_pos2, query_dir2, _, dense2 = _make_query(args.mode, scale=args.scale)

    variants = [args.variant]
    if args.try_all_variants:
        variants = ["normal", "flipx", "flipz", "swapxz", "swap_flipx", "swap_flipz"]

    best = None
    diagnostics = []
    for variant in variants:
        pos_v, dir_v, dense_v = _apply_variant(query_pos2, query_dir2, dense2, variant)
        query = matcher.make_query(pos_v, dir_v, current_frame=args.current_frame)
        result, total_cost, traj_cost, pose_cost = _search_debug(matcher, query, trajectory_only=args.trajectory_only)
        diagnostics.append((variant, result.frame_index, total_cost, traj_cost, pose_cost))
        if best is None or total_cost < best[0]:
            best = (total_cost, variant, result, traj_cost, pose_cost, pos_v, dir_v, dense_v)

    assert best is not None
    total_cost, variant, result, traj_cost, pose_cost, pos_v, dir_v, dense_v = best
    result.cost = total_cost
    render_debug(
        matcher,
        result,
        pos_v,
        dir_v,
        dense_v,
        args.output,
        azim=args.azim,
        elev=args.elev,
        traj_cost=traj_cost,
        pose_cost=pose_cost,
        variant=variant,
        trajectory_only=args.trajectory_only,
    )

    summary = _summarize_query_vs_match(matcher, result, pos_v, dir_v)

    print(f"Saved debug render to {args.output}")
    print("--- variant results ---")
    for v, fi, tc, trc, pc in diagnostics:
        print(f"{v:>10s}: frame {fi:5d}  total {tc:9.3f}  traj {trc:9.3f}  pose {pc:9.3f}")
    print("--- selected ---")
    print(f"Variant:      {variant}")
    print(f"Matched frame:{result.frame_index:6d}")
    print(f"Total cost:   {total_cost:.6f}")
    print(f"Traj cost:    {traj_cost:.6f}")
    print(f"Pose cost:    {pose_cost:.6f}")
    print("Query local positions:")
    print(np.array2string(summary["query_local"], precision=4, suppress_small=True))
    print("Matched local future positions:")
    print(np.array2string(summary["matched_local"], precision=4, suppress_small=True))


if __name__ == "__main__":
    main()
