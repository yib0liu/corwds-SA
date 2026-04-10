from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.interpolate import CubicSpline

from motionmatching_py import MotionMatcher
from motionmatching_py.math3d import normalize, quat_rotate


@dataclass
class DebugMatch:
    frame_index: int
    total_cost: float
    traj_cost: float
    pose_cost: float
    query_pos2: np.ndarray
    query_dir2: np.ndarray
    dense2: np.ndarray
    viz_traj_scale: float


def _get_raw_future_positions(matcher, frame_idx):
    for attr in (
        "raw_future_positions_local",
        "raw_main_future_positions",
        "database_future_positions",
    ):
        if hasattr(matcher, attr):
            data = getattr(matcher, attr)
            arr = np.asarray(data[frame_idx], dtype=np.float64)
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.shape == (2, 3):
                arr = arr.T
            if arr.shape == (3, 3):
                arr = arr[:, [0, 2]]
            if arr.ndim == 1 and arr.size == 6:
                arr = arr.reshape(3, 2)
            if arr.shape != (3, 2):
                raise ValueError(
                    f"Unexpected raw future trajectory shape {arr.shape} from attribute {attr}"
                )
            return arr

    raise AttributeError(
        "MotionMatcher has no raw future trajectory buffer. "
        "Expected one of: raw_future_positions_local, "
        "raw_main_future_positions, database_future_positions."
    )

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


def _make_query(mode: str, frame_time: float, scale: float = 1.0):
    if mode == "forward":
        ctrl = np.array([[0.0, 0.0], [0.0, 0.18], [0.0, 0.42], [0.0, 0.60]], dtype=np.float64)
        tt = np.array([0.0, 0.25, 0.65, 1.0], dtype=np.float64)
    elif mode == "left":
        ctrl = np.array([[0.0, 0.0], [-0.08, 0.10], [-0.22, 0.28], [-0.35, 0.50]], dtype=np.float64)
        tt = np.array([0.0, 0.25, 0.65, 1.0], dtype=np.float64)
    elif mode == "right":
        ctrl = np.array([[0.0, 0.0], [0.08, 0.10], [0.22, 0.28], [0.35, 0.50]], dtype=np.float64)
        tt = np.array([0.0, 0.25, 0.65, 1.0], dtype=np.float64)
    elif mode == "arc":
        ctrl = np.array([[0.0, 0.0], [0.12, 0.10], [0.25, 0.25], [0.38, 0.40]], dtype=np.float64)
        tt = np.array([0.0, 0.25, 0.65, 1.0], dtype=np.float64)
    elif mode == "s":
        ctrl = np.array([[0.0, 0.0], [0.12, 0.10], [-0.08, 0.28], [0.20, 0.45]], dtype=np.float64)
        tt = np.array([0.0, 0.25, 0.65, 1.0], dtype=np.float64)
    else:
        raise ValueError(f"unknown mode: {mode}")

    ctrl = ctrl * scale
    total_time = 60.0 * float(frame_time)
    knot_t = tt * total_time
    sx = CubicSpline(knot_t, ctrl[:, 0], bc_type="natural")
    sz = CubicSpline(knot_t, ctrl[:, 1], bc_type="natural")
    sample_t = np.array([20.0, 40.0, 60.0], dtype=np.float64) * float(frame_time)
    pos = np.column_stack([sx(sample_t), sz(sample_t)])
    vel = np.column_stack([sx(sample_t, 1), sz(sample_t, 1)])
    direction = normalize(np.column_stack([vel[:, 0], np.zeros(len(vel)), vel[:, 1]]))[:, [0, 2]]
    dense_t = np.linspace(0.0, total_time, 100)
    dense = np.column_stack([sx(dense_t), sz(dense_t)])
    return pos, direction, ctrl, dense


def _feature_weights(matcher: MotionMatcher, pose_weight: float, trajectory_only: bool) -> np.ndarray:
    weights = np.ones(matcher.feature_size, dtype=np.float64)
    if trajectory_only:
        weights[matcher.pose_feature_offset:] = 0.0
    else:
        weights[matcher.pose_feature_offset:] = pose_weight
    return weights


def _cost_breakdown(matcher: MotionMatcher, frame_index: int, query: np.ndarray, weights: np.ndarray) -> Tuple[float, float, float]:
    diff = matcher.features[frame_index] - query
    traj = diff[:matcher.pose_feature_offset]
    pose = diff[matcher.pose_feature_offset:]
    traj_w = weights[:matcher.pose_feature_offset]
    pose_w = weights[matcher.pose_feature_offset:]
    traj_cost = float(np.sum(traj_w * traj * traj))
    pose_cost = float(np.sum(pose_w * pose * pose))
    return traj_cost + pose_cost, traj_cost, pose_cost


def _topk_matches(matcher: MotionMatcher, query_pos2: np.ndarray, query_dir2: np.ndarray, current_frame: int,
                  pose_weight: float, trajectory_only: bool, k: int):
    weights = _feature_weights(matcher, pose_weight=pose_weight, trajectory_only=trajectory_only)
    query = matcher.make_query(query_pos2, query_dir2, current_frame)
    valid_indices = np.flatnonzero(matcher.valid)
    diffs = matcher.features[valid_indices] - query[None, :]
    costs = np.sum(weights[None, :] * diffs * diffs, axis=1)
    order = np.argsort(costs)[:k]
    out = []
    for rel in order:
        fi = int(valid_indices[int(rel)])
        total, traj_cost, pose_cost = _cost_breakdown(matcher, fi, query, weights)
        mpos = _get_raw_future_positions(matcher, fi)
        out.append((fi, total, traj_cost, pose_cost, mpos))
    return out


def _query_world(root_rotation: np.ndarray, root_position: np.ndarray, local_query_pos: np.ndarray, local_query_dir: np.ndarray, dense_local: np.ndarray):
    yaw = _quat_to_yaw(root_rotation)
    q_pts = np.stack([root_position + _rotate_y(p, yaw) for p in local_query_pos], axis=0)
    q_dense = np.stack([root_position + _rotate_y(p, yaw) for p in dense_local], axis=0)
    q_dirs = _rotate_y_dirs(local_query_dir, yaw)
    return q_pts, q_dirs, q_dense


def _matched_future_world(render_matcher: MotionMatcher, frame_index: int, local_future_render: np.ndarray) -> np.ndarray:
    result = render_matcher.get_pose_result(frame_index)
    yaw = _quat_to_yaw(result.root_rotation)
    root = result.root_position
    return np.stack([root + _rotate_y(p, yaw) for p in local_future_render], axis=0)


def render_debug(render_matcher: MotionMatcher, debug: DebugMatch, matched_feature_pos: np.ndarray, out_path: Path, feature_to_render: float, azim: float = -65.0, elev: float = 20.0):
    import matplotlib.pyplot as plt

    edges = _build_edges(render_matcher)
    render_result = render_matcher.get_pose_result(debug.frame_index, debug.total_cost)
    pts = render_result.world_positions
    root = render_result.root_position

    query_render = debug.query_pos2
    dense_render = debug.dense2
    matched_render = matched_feature_pos * feature_to_render
    query_render = query_render * debug.viz_traj_scale
    dense_render = dense_render * debug.viz_traj_scale
    matched_render = matched_render * debug.viz_traj_scale

    query_world, query_dirs, dense_world = _query_world(render_result.root_rotation, root, query_render, debug.query_dir2, dense_render)
    matched_world = _matched_future_world(render_matcher, debug.frame_index, matched_render)

    cloud = np.concatenate([pts, matched_world, query_world, dense_world, root[None, :]], axis=0)
    xyz_min = cloud.min(axis=0)
    xyz_max = cloud.max(axis=0)

    x_min = float(xyz_min[0])
    x_max = float(xyz_max[0])
    z_min = float(xyz_min[2])
    z_max = float(xyz_max[2])
    y_min = min(-0.02, float(xyz_min[1]) - 0.05)
    y_max = max(2.0, float(xyz_max[1]) + 0.2)

    x_pad = max(0.1, 0.15 * (x_max - x_min + 1e-9))
    z_pad = max(0.1, 0.15 * (z_max - z_min + 1e-9))

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    plane_half = max(x_pad * 2.0, 2.0)
    gx = np.array([[x_min - x_pad, x_max + x_pad], [x_min - x_pad, x_max + x_pad]])
    gz = np.array([[z_min - z_pad, z_min - z_pad], [z_max + z_pad, z_max + z_pad]])
    gy = np.zeros_like(gx)
    ax.plot_surface(gx, gz, gy, alpha=0.10, shade=False)

    for i, j in edges:
        seg = pts[[i, j]]
        ax.plot(seg[:, 0], seg[:, 2], seg[:, 1], lw=2)

    ax.plot(dense_world[:, 0], dense_world[:, 2], dense_world[:, 1], linestyle="--", lw=2.0, color="tab:blue", label="query spline")
    ax.scatter(query_world[:, 0], query_world[:, 2], query_world[:, 1], s=45, color="tab:blue", label="query samples")
    ax.plot(matched_world[:, 0], matched_world[:, 2], matched_world[:, 1], linestyle="-.", lw=2.0, color="tab:orange", label="matched future")
    ax.scatter(matched_world[:, 0], matched_world[:, 2], matched_world[:, 1], s=45, color="tab:orange")
    ax.scatter([root[0]], [root[2]], [root[1]], s=60, color="tab:red", label="matched root")

    arrow_scale = 0.22
    ax.quiver(query_world[:, 0], query_world[:, 2], query_world[:, 1], query_dirs[:, 0], query_dirs[:, 2], query_dirs[:, 1], length=arrow_scale, normalize=True, color="tab:blue", linewidths=1.6)

    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(z_min - z_pad, z_max + z_pad)
    ax.set_zlim(y_min, y_max)
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_zlabel("Y")
    try:
        ax.set_box_aspect((1, 1, 0.8))
    except Exception:
        pass
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(f"Motion matching debug — frame {debug.frame_index}, total {debug.total_cost:.3f}, traj {debug.traj_cost:.3f}, pose {debug.pose_cost:.3f}")
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Debug a single motion-matching query against the sample database.")
    parser.add_argument("repo_root", type=Path, help="Path to the MotionMatching-main repo root")
    parser.add_argument("--output", type=Path, default=Path("mm_debug.png"))
    parser.add_argument("--mode", choices=["forward", "left", "right", "arc", "s"], default="forward")
    parser.add_argument("--scale", type=float, default=0.6)
    parser.add_argument("--current-frame", type=int, default=800)
    parser.add_argument("--azim", type=float, default=-65.0)
    parser.add_argument("--elev", type=float, default=20.0)
    parser.add_argument("--trajectory-only", action="store_true")
    parser.add_argument("--pose-weight", type=float, default=1e-4)
    parser.add_argument("--bvh-scale", type=float, default=0.01)
    parser.add_argument("--feature-bvh-scale", type=float, default=1.0)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--viz-traj-scale", type=float, default=1.0)
    args = parser.parse_args()

    render_matcher = MotionMatcher.from_unity_repo(args.repo_root, bvh_scale=args.bvh_scale)
    feature_matcher = MotionMatcher.from_unity_repo(args.repo_root, bvh_scale=args.feature_bvh_scale)

    query_render_pos2, query_dir2, _, dense_render2 = _make_query(args.mode, feature_matcher.animation.frame_time, scale=args.scale)
    render_to_feature = args.feature_bvh_scale / args.bvh_scale
    query_feature_pos2 = query_render_pos2 * render_to_feature
    topk = _topk_matches(feature_matcher, query_feature_pos2, query_dir2, args.current_frame, args.pose_weight, args.trajectory_only, args.topk)
    frame_index, total_cost, traj_cost, pose_cost, matched_feature_pos = topk[0]
    debug = DebugMatch(
        frame_index=frame_index,
        total_cost=total_cost,
        traj_cost=traj_cost,
        pose_cost=pose_cost,
        query_pos2=query_render_pos2,
        query_dir2=query_dir2,
        dense2=dense_render2,
        viz_traj_scale=args.viz_traj_scale,
    )

    feature_to_render = args.bvh_scale / args.feature_bvh_scale
    render_debug(render_matcher, debug, matched_feature_pos, args.output, feature_to_render, azim=args.azim, elev=args.elev)

    valid_indices = np.flatnonzero(feature_matcher.valid)
    valid = np.stack([_get_raw_future_positions(feature_matcher, fi) for fi in valid_indices], axis=0)
    mins = valid.min(axis=0)
    maxs = valid.max(axis=0)
    means = valid.mean(axis=0)
    stds = valid.std(axis=0)

    print(f"Render BVH scale:  {args.bvh_scale}")
    print(f"Feature BVH scale: {args.feature_bvh_scale}")
    print(f"Query→render scale:{feature_to_render}")
    print(f"Viz traj scale:     {args.viz_traj_scale}")
    print(f"Render→feature scale:{render_to_feature}")
    print(f"Matched frame:   {frame_index}")
    print(f"Total cost:    {total_cost:.6f}")
    print(f"Traj cost:     {traj_cost:.6f}")
    print(f"Pose cost:     {pose_cost:.6f}")
    print("Query feature positions:")
    print(np.array2string(query_feature_pos2, precision=4, suppress_small=False))
    print("Matched feature positions:")
    print(np.array2string(matched_feature_pos, precision=4, suppress_small=False))
    print("Query render positions:")
    print(np.array2string(query_render_pos2, precision=4, suppress_small=False))
    print("Matched render positions:")
    print(np.array2string(matched_feature_pos * feature_to_render, precision=4, suppress_small=False))
    print("Dataset trajectory stats (feature-space local positions at 20/40/60f):")
    print("  min:")
    print(np.array2string(mins, precision=4, suppress_small=False))
    print("  max:")
    print(np.array2string(maxs, precision=4, suppress_small=False))
    print("  mean:")
    print(np.array2string(means, precision=4, suppress_small=False))
    print("  std:")
    print(np.array2string(stds, precision=4, suppress_small=False))
    print(f"--- top {len(topk)} matches ---")
    for i, (fi, tc, trc, pc, mpos) in enumerate(topk, start=1):
        print(f"#{i}: frame {fi:5d} total {tc:.6f} traj {trc:.6f} pose {pc:.6f}")
        print(np.array2string(mpos, precision=4, suppress_small=False))
    print(f"Saved debug render to {args.output}")


if __name__ == '__main__':
    main()
