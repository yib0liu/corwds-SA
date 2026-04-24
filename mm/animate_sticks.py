from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from motionmatching_py.core import MotionMatcher, MotionMatchingController
from motionmatching_py.math3d import quat_inverse, quat_mul, quat_rotate


@dataclass
class VisualFrame:
    world_positions: np.ndarray
    root_position: np.ndarray
    query_future_world: np.ndarray
    matched_future_world: np.ndarray
    playback_frame: int
    matched_frame: int
    requery: bool
    search_cost: float
    dplay: int


class _NullProgress:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def update(self, n: int = 1) -> None:
        pass

    def close(self) -> None:
        pass


class _TextProgress(_NullProgress):
    def __init__(self, total: int, label: str):
        self.total = max(1, int(total))
        self.label = label
        self.current = 0
        self.next_report = 0
        self.report_step = max(1, self.total // 20)
        print(f"{self.label}: 0/{self.total}", flush=True)

    def update(self, n: int = 1) -> None:
        self.current = min(self.total, self.current + int(n))
        if self.current >= self.next_report or self.current == self.total:
            print(f"{self.label}: {self.current}/{self.total}", flush=True)
            self.next_report = self.current + self.report_step


def progress_bar(total: int, label: str, enabled: bool):
    if not enabled:
        return _NullProgress()
    try:
        from tqdm import tqdm
        return tqdm(total=int(total), desc=label, unit="frame")
    except Exception:
        return _TextProgress(total, label)


def make_query(t: float, mode: str, scale: float) -> tuple[np.ndarray, np.ndarray]:
    horizons = np.array([1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)
    t = float(t)
    scale = float(scale)

    if mode == "idle":
        positions = np.zeros((3, 2), dtype=np.float64)
        directions = np.tile(np.array([0.0, 1.0], dtype=np.float64), (3, 1))
        return positions, directions

    cruise_speed = 64.0 * scale
    ramp_time = 1.5
    if t < ramp_time:
        accel = cruise_speed / ramp_time
        v_now = accel * t
        forward = v_now * horizons + 0.5 * accel * horizons * horizons
        forward_vel = v_now + accel * horizons
    else:
        forward = cruise_speed * horizons
        forward_vel = np.full_like(horizons, cruise_speed)

    turn_sign = {"forward": 0.0, "left": -1.0, "right": 1.0, "s": np.sin(2.0 * np.pi * 0.28 * t)}[mode]
    turn_amount = 0.45 * turn_sign
    sway = 1.5 * scale * np.sin(2.0 * np.pi * 0.5 * (t + horizons))
    lateral = turn_amount * forward * forward / max(cruise_speed, 1e-8) + sway

    positions = np.column_stack([lateral, forward]).astype(np.float64)
    lateral_vel = 2.0 * turn_amount * forward * forward_vel / max(cruise_speed, 1e-8)
    lateral_vel += 1.5 * scale * 2.0 * np.pi * 0.5 * np.cos(2.0 * np.pi * 0.5 * (t + horizons))
    directions = np.column_stack([lateral_vel, forward_vel]).astype(np.float64)
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    return positions, directions


def skeleton_edges(matcher: MotionMatcher) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    for joint in matcher.animation.joints:
        if joint.index == 0:
            continue
        edges.append((joint.parent_index + 1, joint.index + 1))
    return edges


def compose_pose_world(
    matcher: MotionMatcher,
    local_positions: np.ndarray,
    local_rotations: np.ndarray,
    root_position: np.ndarray,
    root_rotation: np.ndarray,
) -> np.ndarray:
    local_positions = np.asarray(local_positions, dtype=np.float64).copy()
    local_rotations = np.asarray(local_rotations, dtype=np.float64).copy()
    local_positions[0] = root_position
    local_rotations[0] = root_rotation

    world_positions = np.zeros_like(local_positions)
    world_rotations = np.zeros_like(local_rotations)
    world_positions[0] = local_positions[0]
    world_rotations[0] = local_rotations[0]
    for idx in range(1, len(local_positions)):
        parent = 0 if idx == 1 else matcher.animation.joints[idx - 1].parent_index + 1
        world_positions[idx] = world_positions[parent] + quat_rotate(world_rotations[parent], local_positions[idx])
        world_rotations[idx] = quat_mul(world_rotations[parent], local_rotations[idx])
    return world_positions


def local_xz_to_world(root_position: np.ndarray, root_rotation: np.ndarray, points_xz: np.ndarray) -> np.ndarray:
    points_xz = np.asarray(points_xz, dtype=np.float64)
    points_3d = np.column_stack([points_xz[:, 0], np.zeros(len(points_xz)), points_xz[:, 1]])
    return root_position[None, :] + quat_rotate(root_rotation, points_3d)


def remap_animation_root(
    anim_root_position: np.ndarray,
    anim_root_rotation: np.ndarray,
    origin_anim_position: np.ndarray,
    origin_anim_rotation: np.ndarray,
    origin_world_position: np.ndarray,
    origin_world_rotation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    inv_origin = quat_inverse(origin_anim_rotation)
    local_position = quat_rotate(inv_origin, anim_root_position - origin_anim_position)
    local_rotation = quat_mul(inv_origin, anim_root_rotation)
    world_position = origin_world_position + quat_rotate(origin_world_rotation, local_position)
    world_rotation = quat_mul(origin_world_rotation, local_rotation)
    return world_position, world_rotation


def build_visual_sequence(
    repo_root: Path,
    frames: int,
    fps: float,
    mode: str,
    scale: float,
    bvh_scale: float,
    requery_every: int,
    pose_weight: float,
    continuity_ratio: float,
    ignore_surrounding_frames: int,
    blend_frames: int,
    show_progress: bool,
    use_cache: bool,
    cache_dir: Path | None,
) -> tuple[MotionMatcher, list[VisualFrame], list[tuple[int, int]]]:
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
    query_scale = scale * bvh_scale

    with progress_bar(int(frames), "matching", show_progress) as progress:
        for step_idx in range(int(frames)):
            query_positions, query_directions = make_query(step_idx / fps, mode=mode, scale=query_scale)
            print(query_positions)
            print("--------------")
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

    return matcher, visual_frames, edges


def _all_points(frames: Iterable[VisualFrame]) -> np.ndarray:
    chunks = []
    for frame in frames:
        chunks.append(frame.world_positions)
        chunks.append(frame.root_position[None, :])
        chunks.append(frame.query_future_world)
        chunks.append(frame.matched_future_world)
    return np.vstack(chunks)


def render_matplotlib(
    frames: list[VisualFrame],
    edges: list[tuple[int, int]],
    output: Path,
    fps: float,
    follow_camera: bool,
    show_progress: bool,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/motionmatching_py_mpl")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/motionmatching_py_cache")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    pts = _all_points(frames)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = 0.5 * (mins + maxs)
    global_radius = max(float(np.max(maxs - mins)) * 0.55, 1.0)
    frame_radius = 1.0
    for frame in frames:
        frame_points = np.vstack([
            frame.world_positions,
            frame.root_position[None, :],
            frame.query_future_world,
            frame.matched_future_world,
        ])
        frame_radius = max(frame_radius, float(np.max(frame_points.max(axis=0) - frame_points.min(axis=0))) * 0.8)
    height = max(float(maxs[1] - mins[1]) * 1.2, 2.0 * frame_radius * 0.55)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    skeleton = Line3DCollection([np.zeros((2, 3), dtype=np.float64)], linewidths=2.5, colors="#111111")
    ax.add_collection3d(skeleton)

    query_line, = ax.plot([], [], [], color="#d95f02", lw=2.0, marker="o", label="query future")
    match_line, = ax.plot([], [], [], color="#1b9e77", lw=2.0, marker="o", label="matched future")
    root_trace, = ax.plot([], [], [], color="#4d4d4d", lw=1.7, label="display root")
    text = ax.text2D(0.02, 0.96, "", transform=ax.transAxes)
    ax.legend(loc="upper right")
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_zlabel("Y")

    roots = np.stack([frame.root_position for frame in frames])

    def display_points(points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        return np.column_stack([points[:, 0], points[:, 2], points[:, 1]])

    def set_axes(frame_index: int) -> None:
        if follow_camera:
            c = roots[frame_index]
            radius = frame_radius
        else:
            c = center
            radius = global_radius
        ax.set_xlim(c[0] - radius, c[0] + radius)
        ax.set_ylim(c[2] - radius, c[2] + radius)
        ax.set_zlim(max(0.0, mins[1] - 0.05 * height), maxs[1] + 0.1 * height)
        try:
            ax.set_box_aspect((1, 1, 0.75))
        except Exception:
            pass
        ax.view_init(elev=20, azim=-58)

    def line_xyz(line, points: np.ndarray) -> None:
        line.set_data(points[:, 0], points[:, 2])
        line.set_3d_properties(points[:, 1])

    def update(frame_index: int):
        frame = frames[frame_index]
        segments = [display_points(frame.world_positions[[i, j]]) for i, j in edges]
        skeleton.set_segments(segments)
        line_xyz(query_line, np.vstack([frame.root_position[None, :], frame.query_future_world]))
        line_xyz(match_line, np.vstack([frame.root_position[None, :], frame.matched_future_world]))
        line_xyz(root_trace, roots[: frame_index + 1])
        set_axes(frame_index)
        text.set_text(
            f"step {frame_index:03d}  playback {frame.playback_frame}  "
            f"matched {frame.matched_frame}  dplay {frame.dplay:+d}\n"
            f"requery {frame.requery}  cost {frame.search_cost:.4f}"
        )
        return skeleton, query_line, match_line, root_trace, text

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000.0 / fps, blit=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output_suffix = output.suffix.lower()
    if output_suffix == ".gif":
        writer = PillowWriter(fps=int(round(fps)))
    elif output_suffix in {".mp4", ".m4v", ".mov"}:
        if not FFMpegWriter.isAvailable():
            raise RuntimeError("MP4 output requires ffmpeg. Install ffmpeg or use --output something.gif.")
        writer = FFMpegWriter(
            fps=int(round(fps)),
            codec="libx264",
            extra_args=[
                "-pix_fmt", "yuv420p",
                "-preset", "veryfast",
                "-crf", "23",
                "-movflags", "+faststart",
            ],
        )
    else:
        raise ValueError(
            f"Unsupported output extension '{output.suffix}'. Use .mp4, .m4v, .mov, or .gif."
        )
    with progress_bar(len(frames), f"saving {output.name}", show_progress) as progress:
        saved = 0

        def on_progress(current_frame: int, total_frames: int) -> None:
            nonlocal saved
            now = min(int(current_frame) + 1, int(total_frames))
            if now > saved:
                progress.update(now - saved)
                saved = now

        try:
            anim.save(output, writer=writer, progress_callback=on_progress)
        except TypeError:
            anim.save(output, writer=writer)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize the Python motion matching result as a stick figure.")
    parser.add_argument("repo_root", type=Path, help="Path to MotionMatching-main")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("mm_sticks.mp4"),
        help="Output path. Use .mp4 for fast/small output, or .gif if you need a GIF.",
    )
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--mode", choices=["forward", "left", "right", "s", "idle"], default="forward")
    parser.add_argument("--scale", type=float, default=1.0, help="Multiplier for query speed/size")
    parser.add_argument("--bvh-scale", type=float, default=0.01, help="Use 1.0 for raw BVH units")
    parser.add_argument("--requery-every", type=int, default=10)
    parser.add_argument("--pose-weight", type=float, default=1.0)
    parser.add_argument("--continuity-ratio", type=float, default=1.15)
    parser.add_argument("--ignore-surrounding-frames", type=int, default=20)
    parser.add_argument("--blend-frames", type=int, default=4, help="Visual-only pose blend after re-query; use 0 for raw switches")
    parser.add_argument("--follow-camera", action="store_true")
    parser.add_argument("--no-progress", action="store_true", help="Disable progress output")
    parser.add_argument("--no-cache", action="store_true", help="Disable the matcher database cache")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory for matcher cache files")
    args = parser.parse_args()

    _, frames, edges = build_visual_sequence(
        repo_root=args.repo_root,
        frames=args.frames,
        fps=args.fps,
        mode=args.mode,
        scale=args.scale,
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
