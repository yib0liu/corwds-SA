from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from animate_sticks import (
    VisualFrame,
    compose_pose_world,
    local_xz_to_world,
    progress_bar,
    remap_animation_root,
    render_matplotlib,
    skeleton_edges,
)
from motionmatching_py.core import MotionMatchingController
from motionmatching_py.math3d import quat_inverse, quat_rotate


DEFAULT_TRAJ_CSV = Path(__file__).resolve().parents[1] / "trajopt" / "files" / "trajectory.csv"


def parse_horizons(text: str) -> np.ndarray:
    vals = [float(x.strip()) for x in str(text).split(",") if x.strip()]
    if not vals:
        raise ValueError("at least one horizon is required")
    out = np.asarray(vals, dtype=np.float64)
    if np.any(out < 0.0):
        raise ValueError(f"horizons must be non-negative, got {vals}")
    return out


def load_agent_trajectory_csv(csv_path: Path, agent_id: int) -> tuple[np.ndarray, np.ndarray]:
    times = []
    points_xz = []
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        required = {"frame", "time_s", "agent_id", "x", "y"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"{csv_path} must contain columns {sorted(required)}")
        for row in reader:
            if int(row["agent_id"]) != int(agent_id):
                continue
            times.append(float(row["time_s"]))
            # trajopt CSV stores ground-plane (x, y); MM expects Unity ground-plane (x, z)
            points_xz.append([float(row["x"]), float(row["y"])])
    if not times:
        raise ValueError(f"agent_id={agent_id} not found in {csv_path}")
    t = np.asarray(times, dtype=np.float64)
    p = np.asarray(points_xz, dtype=np.float64)
    order = np.argsort(t)
    return t[order], p[order]


def resample_ground_trajectory(
    times: np.ndarray,
    points_xz: np.ndarray,
    fps: float,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    fps = float(fps)
    if fps <= 0.0:
        raise ValueError(f"fps must be > 0, got {fps}")
    duration = float(times[-1] - times[0])
    n_frames = max(2, int(round(duration * fps)) + 1)
    sample_times = np.linspace(float(times[0]), float(times[-1]), n_frames, dtype=np.float64)
    x = np.interp(sample_times, times, points_xz[:, 0])
    z = np.interp(sample_times, times, points_xz[:, 1])
    sampled = np.column_stack([x, z]).astype(np.float64)
    sampled -= sampled[0]
    sampled *= float(scale)
    return sample_times, sampled


def _normalize_rows(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    out = np.divide(v, np.maximum(n, 1e-12))
    if len(out) > 0 and np.all(n <= 1e-12):
        out[:] = np.array([0.0, 1.0], dtype=np.float64)
    return out


def future_query_from_world_traj(
    sample_times: np.ndarray,
    sampled_xz: np.ndarray,
    step_idx: int,
    root_position: np.ndarray,
    root_rotation: np.ndarray,
    horizons_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    t_now = float(sample_times[int(step_idx)])
    t_future = np.clip(t_now + horizons_s, float(sample_times[0]), float(sample_times[-1]))
    future_x = np.interp(t_future, sample_times, sampled_xz[:, 0])
    future_z = np.interp(t_future, sample_times, sampled_xz[:, 1])
    future_world = np.column_stack([future_x, np.zeros_like(future_x), future_z]).astype(np.float64)

    rel_world = future_world - np.asarray(root_position, dtype=np.float64)[None, :]
    inv_root = quat_inverse(np.asarray(root_rotation, dtype=np.float64))
    rel_local = np.stack([quat_rotate(inv_root, p) for p in rel_world], axis=0)
    query_positions = rel_local[:, [0, 2]]

    if len(query_positions) >= 2:
        query_directions = np.gradient(query_positions, axis=0)
    else:
        query_directions = np.array([[0.0, 1.0]], dtype=np.float64)
    query_directions = _normalize_rows(query_directions)
    return query_positions, query_directions


def build_visual_sequence_from_csv(
    repo_root: Path,
    csv_path: Path,
    agent_id: int,
    fps: float,
    horizons_s: np.ndarray,
    trajectory_scale: float,
    bvh_scale: float,
    requery_every: int,
    pose_weight: float,
    continuity_ratio: float,
    ignore_surrounding_frames: int,
    blend_frames: int,
    show_progress: bool,
    use_cache: bool,
    cache_dir: Path | None,
) -> tuple[list[VisualFrame], list[tuple[int, int]]]:
    if show_progress:
        print("loading motion matching database...", flush=True)
    controller = MotionMatchingController.from_unity_repo(
        repo_root,
        bvh_scale=bvh_scale,
        requery_every=requery_every,
        pose_weight=pose_weight,
        output_fps=fps,
        advance_best_frame=True,
        continuity_ratio=continuity_ratio,
        ignore_surrounding_frames=ignore_surrounding_frames,
        use_cache=use_cache,
        cache_dir=cache_dir,
        verbose=show_progress,
    )
    controller.reset(0)
    matcher = controller.matcher
    if matcher.trajectory_position_count != len(horizons_s):
        raise ValueError(
            f"matcher expects {matcher.trajectory_position_count} position samples, "
            f"but horizons has {len(horizons_s)} entries: {horizons_s.tolist()}"
        )
    if matcher.trajectory_direction_count not in (0, len(horizons_s)):
        raise ValueError(
            f"matcher expects {matcher.trajectory_direction_count} direction samples, "
            f"but horizons has {len(horizons_s)} entries"
        )

    csv_times, csv_points_xz = load_agent_trajectory_csv(csv_path, agent_id)
    sample_times, sampled_xz = resample_ground_trajectory(
        csv_times, csv_points_xz, fps=fps, scale=trajectory_scale
    )

    edges = skeleton_edges(matcher)
    identity_rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    origin_anim_position = np.zeros(3, dtype=np.float64)
    origin_anim_rotation = identity_rot.copy()
    origin_world_position = np.zeros(3, dtype=np.float64)
    origin_world_rotation = identity_rot.copy()
    previous_root_position = np.zeros(3, dtype=np.float64)
    previous_root_rotation = identity_rot.copy()
    previous_playback: int | None = None
    previous_world_positions: np.ndarray | None = None
    blend_start_step = -1
    blend_start_root: np.ndarray | None = None
    blend_start_world: np.ndarray | None = None

    visual_frames: list[VisualFrame] = []
    with progress_bar(len(sample_times), "matching", show_progress) as progress:
        for step_idx in range(len(sample_times)):
            query_positions, query_directions = future_query_from_world_traj(
                sample_times,
                sampled_xz,
                step_idx,
                previous_root_position,
                previous_root_rotation,
                horizons_s,
            )
            out = controller.step(query_positions, query_directions)
            pose = out.result

            if out.requery or step_idx == 0:
                origin_frame = max(0, out.matched_frame - controller.db_frame_step)
                origin_pose = matcher.get_pose_result(origin_frame)
                origin_anim_position = origin_pose.root_position.copy()
                origin_anim_rotation = origin_pose.root_rotation.copy()
                origin_world_position = previous_root_position.copy()
                origin_world_rotation = previous_root_rotation.copy()
                if previous_world_positions is not None and blend_frames > 0:
                    blend_start_step = step_idx
                    blend_start_root = previous_root_position.copy()
                    blend_start_world = previous_world_positions.copy()

            root_position, root_rotation = remap_animation_root(
                pose.root_position,
                pose.root_rotation,
                origin_anim_position,
                origin_anim_rotation,
                origin_world_position,
                origin_world_rotation,
            )
            world_positions = compose_pose_world(
                matcher,
                pose.joint_local_positions,
                pose.joint_local_rotations,
                root_position,
                root_rotation,
            )

            query_world = local_xz_to_world(root_position, root_rotation, query_positions)
            matched_future = matcher.raw_main_future_positions[out.playback_frame][:, [0, 2]]
            matched_world = local_xz_to_world(root_position, root_rotation, matched_future)

            if blend_start_world is not None and blend_start_root is not None:
                blend_age = step_idx - blend_start_step
                if blend_age < blend_frames:
                    alpha = float(blend_age + 1) / float(blend_frames + 1)
                    root_position = (1.0 - alpha) * blend_start_root + alpha * root_position
                    world_positions = (1.0 - alpha) * blend_start_world + alpha * world_positions
                    query_world = local_xz_to_world(root_position, root_rotation, query_positions)
                    matched_world = local_xz_to_world(root_position, root_rotation, matched_future)
                else:
                    blend_start_world = None
                    blend_start_root = None

            visual_frames.append(
                VisualFrame(
                    world_positions=world_positions,
                    root_position=root_position,
                    query_future_world=query_world,
                    matched_future_world=matched_world,
                    playback_frame=out.playback_frame,
                    matched_frame=out.matched_frame,
                    requery=out.requery,
                    search_cost=out.search_cost,
                    dplay=0 if previous_playback is None else out.playback_frame - previous_playback,
                )
            )
            previous_root_position = root_position
            previous_root_rotation = root_rotation
            previous_world_positions = world_positions.copy()
            previous_playback = out.playback_frame
            progress.update()

    return visual_frames, edges


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Drive motion matching from trajopt trajectory.csv agent positions."
    )
    parser.add_argument("repo_root", type=Path, help="Path to MotionMatching-main")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_TRAJ_CSV,
        help="Trajectory CSV from trajopt (default: trajopt/files/trajectory.csv)",
    )
    parser.add_argument("--agent-id", type=int, default=0, help="Which agent_id to read from the CSV")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("mm_traj_agent0.mp4"),
        help="Output path. Use .mp4 for video or .gif for GIF.",
    )
    parser.add_argument("--fps", type=float, default=30.0, help="Resample the input trajectory and render at this fps")
    parser.add_argument(
        "--horizons",
        type=str,
        default="0.333333,0.666667,1.0",
        help="Comma-separated future horizon times in seconds",
    )
    parser.add_argument(
        "--trajectory-scale",
        type=float,
        default=1.0,
        help="Multiply the CSV trajectory deltas by this factor before querying MM",
    )
    parser.add_argument("--bvh-scale", type=float, default=0.01, help="Use 1.0 for raw BVH units")
    parser.add_argument("--requery-every", type=int, default=10)
    parser.add_argument("--pose-weight", type=float, default=1.0)
    parser.add_argument("--continuity-ratio", type=float, default=1.15)
    parser.add_argument("--ignore-surrounding-frames", type=int, default=20)
    parser.add_argument("--blend-frames", type=int, default=4, help="Visual-only pose blend after re-query")
    parser.add_argument("--follow-camera", action="store_true")
    parser.add_argument("--no-progress", action="store_true", help="Disable progress output")
    parser.add_argument("--no-cache", action="store_true", help="Disable the matcher database cache")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory for matcher cache files")
    args = parser.parse_args()

    frames, edges = build_visual_sequence_from_csv(
        repo_root=args.repo_root,
        csv_path=args.csv,
        agent_id=args.agent_id,
        fps=args.fps,
        horizons_s=parse_horizons(args.horizons),
        trajectory_scale=args.trajectory_scale,
        bvh_scale=args.bvh_scale,
        requery_every=args.requery_every,
        pose_weight=args.pose_weight,
        continuity_ratio=args.continuity_ratio,
        ignore_surrounding_frames=args.ignore_surrounding_frames,
        blend_frames=args.blend_frames,
        show_progress=not args.no_progress,
        use_cache=not args.no_cache,
        cache_dir=args.cache_dir,
    )
    render_matplotlib(
        frames,
        edges,
        args.output,
        fps=args.fps,
        follow_camera=args.follow_camera,
        show_progress=not args.no_progress,
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
