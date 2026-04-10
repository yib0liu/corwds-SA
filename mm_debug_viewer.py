from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.interpolate import CubicSpline

from motionmatching_py import MotionMatcher
from motionmatching_py.math3d import normalize, quat_rotate


@dataclass
class DebugMatch:
    variant: str
    frame_index: int
    total_cost: float
    traj_cost: float
    pose_cost: float
    result: object
    query_pos2: np.ndarray
    query_dir2: np.ndarray
    dense2: np.ndarray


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
        ctrl = np.array([[0.0, 0.0], [0.0, 0.20], [0.0, 0.38], [0.0, 0.60]], dtype=np.float64)
        tt = np.array([0.0, 0.28, 0.66, 1.0], dtype=np.float64)
    elif mode == "left":
        ctrl = np.array([[0.0, 0.0], [-0.05, 0.16], [-0.18, 0.36], [-0.36, 0.56]], dtype=np.float64)
        tt = np.array([0.0, 0.28, 0.66, 1.0], dtype=np.float64)
    elif mode == "right":
        ctrl = np.array([[0.0, 0.0], [0.05, 0.16], [0.18, 0.36], [0.36, 0.56]], dtype=np.float64)
        tt = np.array([0.0, 0.28, 0.66, 1.0], dtype=np.float64)
    elif mode == "arc":
        ctrl = np.array([[0.0, 0.0], [0.08, 0.14], [0.24, 0.34], [0.46, 0.55]], dtype=np.float64)
        tt = np.array([0.0, 0.24, 0.62, 1.0], dtype=np.float64)
    elif mode == "s":
        ctrl = np.array([[0.0, 0.0], [0.12, 0.12], [-0.06, 0.30], [0.26, 0.56]], dtype=np.float64)
        tt = np.array([0.0, 0.22, 0.62, 1.0], dtype=np.float64)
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


def _apply_variant(points: np.ndarray, dirs: np.ndarray, variant: str) -> Tuple[np.ndarray, np.ndarray]:
    def xform(arr: np.ndarray) -> np.ndarray:
        out = np.asarray(arr, dtype=np.float64).copy()
        if variant == "normal":
            return out
        if variant == "flipx":
            out[:, 0] *= -1.0
        elif variant == "flipz":
            out[:, 1] *= -1.0
        elif variant == "swapxz":
            out = out[:, [1, 0]]
        elif variant == "swap_flipx":
            out = out[:, [1, 0]]
            out[:, 0] *= -1.0
        elif variant == "swap_flipz":
            out = out[:, [1, 0]]
            out[:, 1] *= -1.0
        else:
            raise ValueError(f"Unknown variant: {variant}")
        return out

    return xform(points), normalize(np.column_stack([xform(dirs)[:, 0], np.zeros(len(dirs)), xform(dirs)[:, 1]]))[:, [0, 2]]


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


def _matched_future_local(matcher: MotionMatcher, frame_index: int) -> np.ndarray:
    pred = _main_prediction_frames(matcher)
    root = matcher.all_world_positions[frame_index, 0]
    yaw = _quat_to_yaw(matcher.all_world_rotations[frame_index, 0])
    c = np.cos(yaw)
    s = np.sin(yaw)
    pts = []
    for dt in pred:
        fidx = min(frame_index + dt, matcher.all_world_positions.shape[0] - 1)
        d = matcher.all_world_positions[fidx, 0] - root
        local = np.array([c * d[0] - s * d[2], s * d[0] + c * d[2]], dtype=np.float64)
        pts.append(local)
    return np.asarray(pts, dtype=np.float64)


def _query_world(result, local_query_pos: np.ndarray, local_query_dir: np.ndarray, dense_local: np.ndarray):
    yaw = _quat_to_yaw(result.root_rotation)
    root = result.root_position
    q_pts = np.stack([root + _rotate_y(p, yaw) for p in local_query_pos], axis=0)
    q_dense = np.stack([root + _rotate_y(p, yaw) for p in dense_local], axis=0)
    q_dirs = _rotate_y_dirs(local_query_dir, yaw)
    return q_pts, q_dirs, q_dense


def _find_best_match(
    matcher: MotionMatcher,
    query_pos2: np.ndarray,
    query_dir2: np.ndarray,
    current_frame: int,
    pose_weight: float,
    trajectory_only: bool,
    allowed_tags: List[str] | None,
) -> DebugMatch:
    weights = _feature_weights(matcher, pose_weight=pose_weight, trajectory_only=trajectory_only)
    query = matcher.make_query(query_pos2, query_dir2, current_frame)

    mask = matcher.valid.copy()
    if allowed_tags:
        tag_mask = np.zeros_like(mask, dtype=bool)
        for tag in allowed_tags:
            for start, end in matcher.tags.get(tag, []):
                tag_mask[start:end + 1] = True
        mask &= tag_mask
    valid_indices = np.flatnonzero(mask)
    if valid_indices.size == 0:
        raise ValueError("No valid frames match the supplied constraints")

    diffs = matcher.features[valid_indices] - query[None, :]
    costs = np.sum(weights[None, :] * diffs * diffs, axis=1)
    rel = int(np.argmin(costs))
    frame_index = int(valid_indices[rel])
    total, traj_cost, pose_cost = _cost_breakdown(matcher, frame_index, query, weights)
    result = matcher.get_pose_result(frame_index, total)
    return DebugMatch(
        variant="normal",
        frame_index=frame_index,
        total_cost=total,
        traj_cost=traj_cost,
        pose_cost=pose_cost,
        result=result,
        query_pos2=query_pos2,
        query_dir2=query_dir2,
        dense2=np.empty((0, 2), dtype=np.float64),
    )


def render_debug(matcher: MotionMatcher, debug: DebugMatch, dense2: np.ndarray, out_path: Path, azim: float = -65.0, elev: float = 20.0):
    import matplotlib.pyplot as plt

    edges = _build_edges(matcher)
    result = debug.result
    pts = result.world_positions
    root = result.root_position
    matched = _matched_future_world(matcher, result.frame_index)
    query_world, query_dirs, dense_world = _query_world(result, debug.query_pos2, debug.query_dir2, dense2)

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
    ax.set_title(f"Motion matching debug — frame {result.frame_index}, total {debug.total_cost:.3f}, traj {debug.traj_cost:.3f}, pose {debug.pose_cost:.3f}")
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
    parser.add_argument("--scale", type=float, default=0.6)
    parser.add_argument("--current-frame", type=int, default=800, help="Reference frame used to keep the current pose features")
    parser.add_argument("--pose-weight", type=float, default=1e-4, help="Scalar applied to pose features relative to trajectory features")
    parser.add_argument("--trajectory-only", action="store_true", help="Ignore pose features entirely")
    parser.add_argument("--variant", choices=["normal", "flipx", "flipz", "swapxz", "swap_flipx", "swap_flipz"], default="normal")
    parser.add_argument("--try-all-variants", action="store_true")
    parser.add_argument("--azim", type=float, default=-65.0)
    parser.add_argument("--elev", type=float, default=20.0)
    args = parser.parse_args()

    matcher = MotionMatcher.from_unity_repo(args.repo_root)
    base_pos2, base_dir2, _, dense2 = _make_query(args.mode, scale=args.scale)

    variants = [args.variant] if not args.try_all_variants else ["normal", "flipx", "flipz", "swapxz", "swap_flipx", "swap_flipz"]
    results: Dict[str, DebugMatch] = {}
    for variant in variants:
        pos2, dir2 = _apply_variant(base_pos2, base_dir2, variant)
        debug = _find_best_match(
            matcher,
            query_pos2=pos2,
            query_dir2=dir2,
            current_frame=args.current_frame,
            pose_weight=args.pose_weight,
            trajectory_only=args.trajectory_only,
            allowed_tags=None,
        )
        debug.variant = variant
        debug.dense2 = _apply_variant(dense2, base_dir2[: min(len(base_dir2), len(dense2))], variant)[0] if False else dense2
        results[variant] = debug

    if args.try_all_variants:
        print("--- variant results ---")
        for variant in variants:
            debug = results[variant]
            print(f"{variant:>10}: frame {debug.frame_index:5d}  total {debug.total_cost:9.3f}  traj {debug.traj_cost:9.3f}  pose {debug.pose_cost:9.3f}")

    selected = min(results.values(), key=lambda d: d.total_cost)

    pos2, dir2 = _apply_variant(base_pos2, base_dir2, selected.variant)
    dense_variant, _ = _apply_variant(dense2, np.tile(np.array([[0.0, 1.0]]), (len(dense2), 1)), selected.variant)
    selected.query_pos2 = pos2
    selected.query_dir2 = dir2
    selected.dense2 = dense_variant

    render_debug(matcher, selected, dense_variant, args.output, azim=args.azim, elev=args.elev)

    matched_local = _matched_future_local(matcher, selected.frame_index)
    print("--- selected ---")
    print(f"Variant:      {selected.variant}")
    print(f"Matched frame: {selected.frame_index:5d}")
    print(f"Total cost:   {selected.total_cost:.6f}")
    print(f"Traj cost:    {selected.traj_cost:.6f}")
    print(f"Pose cost:    {selected.pose_cost:.6f}")
    print("Query local positions:")
    print(np.array2string(pos2, precision=4, suppress_small=False))
    print("Matched local future positions:")
    print(np.array2string(matched_local, precision=4, suppress_small=False))
    print(f"Saved debug render to {args.output}")


if __name__ == "__main__":
    main()
