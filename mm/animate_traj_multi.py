from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from animate_sticks import (
    VisualFrame,
    local_xz_to_world,
    progress_bar,
    skeleton_edges,
)
from export_blender_motion import (
    build_motion_json_dict,
    compose_pose_world,
    quat_nlerp,
    remap_animation_root,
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


def load_trajectory_t_n_2_csv(
    csv_path: Path,
    fps: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Load wide trajectory CSV with shape conceptually ``(T, N, 2)``.

    Expected columns: ``frame``, ``x0``, ``y0``, ``x1``, ``y1``, ... (any
    contiguous integer suffixes). Rows are sorted by ``frame``. Times are
    ``frame / fps`` (seconds).

    Returns:
        times: (T,) seconds
        positions: (T, N, 2) with agents ordered by increasing index k in xk/yk.
    """
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{csv_path}: empty or missing header")
        fields = set(reader.fieldnames)
        if "frame" not in fields:
            raise ValueError(f"{csv_path}: wide multi-agent CSV must include a 'frame' column")
        agent_ids: list[int] = []
        for name in reader.fieldnames:
            if name.startswith("x") and len(name) > 1 and name[1:].isdigit():
                k = int(name[1:])
                if f"y{k}" in fields:
                    agent_ids.append(k)
        agent_ids = sorted(set(agent_ids))
        if not agent_ids:
            raise ValueError(
                f"{csv_path}: need paired columns x0,y0,x1,y1,... for multi-agent wide CSV"
            )
        rows = list(reader)
    if not rows:
        raise ValueError(f"{csv_path}: no data rows")

    t_rows = len(rows)
    n_ag = len(agent_ids)
    frames = np.zeros(t_rows, dtype=np.int64)
    pos = np.zeros((t_rows, n_ag, 2), dtype=np.float64)
    for ti, row in enumerate(rows):
        frames[ti] = int(row["frame"])
        for j, k in enumerate(agent_ids):
            pos[ti, j, 0] = float(row[f"x{k}"])
            pos[ti, j, 1] = float(row[f"y{k}"])
    order = np.argsort(frames, kind="stable")
    frames = frames[order]
    pos = pos[order, :, :]
    times = frames.astype(np.float64) / float(fps)
    return times, pos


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


def infer_trajectory_fps(times: np.ndarray) -> float:
    times = np.asarray(times, dtype=np.float64)
    if len(times) < 2:
        return 10.0
    dt = np.diff(times)
    dt = dt[dt > 1e-9]
    if len(dt) == 0:
        return 10.0
    return float(1.0 / np.median(dt))


def prepare_ground_trajectory(
    times: np.ndarray,
    points_xz: np.ndarray,
    scale: float,
    shift_to_origin: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    points_xz = np.asarray(points_xz, dtype=np.float64).copy()
    if shift_to_origin:
        points_xz -= points_xz[0]
    points_xz *= float(scale)
    return np.asarray(times, dtype=np.float64).copy(), points_xz


def translate_visual_frame(frame: VisualFrame, delta_xyz: np.ndarray) -> VisualFrame:
    d = np.asarray(delta_xyz, dtype=np.float64).reshape(3)
    return replace(
        frame,
        world_positions=np.asarray(frame.world_positions, dtype=np.float64) + d,
        root_position=np.asarray(frame.root_position, dtype=np.float64) + d,
        query_future_world=np.asarray(frame.query_future_world, dtype=np.float64) + d,
        matched_future_world=np.asarray(frame.matched_future_world, dtype=np.float64) + d,
    )


def translate_motion_json_world(motion: dict, delta_xyz: np.ndarray) -> dict:
    """Offset root and per-bone world positions (Unity y-up). Locals / rotations unchanged."""
    d3 = np.asarray(delta_xyz, dtype=np.float64).reshape(3)
    out = dict(motion)
    rp = np.asarray(motion["root_positions"], dtype=np.float64) + d3
    out["root_positions"] = rp.tolist()
    bwp = np.asarray(motion["bone_world_positions"], dtype=np.float64) + d3.reshape(1, 1, 3)
    out["bone_world_positions"] = bwp.tolist()
    return out


def _normalize_rows(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    out = np.divide(v, np.maximum(n, 1e-12))
    if len(out) > 0 and np.all(n <= 1e-12):
        out[:] = np.array([0.0, 1.0], dtype=np.float64)
    return out


def plot_trajectory_2d(
    raw_points_xz: np.ndarray,
    prepared_xz: np.ndarray,
    *,
    agent_id: int,
    csv_path: Path,
    fps: float,
    scale: float,
    output: Path | None,
    show: bool,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8))
    raw_points_xz = np.asarray(raw_points_xz, dtype=np.float64)
    prepared_xz = np.asarray(prepared_xz, dtype=np.float64)

    ax.plot(
        raw_points_xz[:, 0],
        raw_points_xz[:, 1],
        color="#1f77b4",
        linewidth=2.0,
        alpha=0.9,
        label="raw csv",
    )
    ax.plot(
        prepared_xz[:, 0],
        prepared_xz[:, 1],
        color="#d62728",
        linewidth=1.5,
        alpha=0.9,
        label=f"mm input fps={fps:g}, scale={scale:g}",
    )
    ax.scatter(raw_points_xz[0, 0], raw_points_xz[0, 1], color="green", s=55, label="raw start", zorder=3)
    ax.scatter(raw_points_xz[-1, 0], raw_points_xz[-1, 1], color="black", s=55, label="raw end", zorder=3)
    ax.scatter(prepared_xz[0, 0], prepared_xz[0, 1], color="limegreen", s=35, marker="x", zorder=3)
    ax.scatter(prepared_xz[-1, 0], prepared_xz[-1, 1], color="red", s=35, marker="x", zorder=3)
    all_pts = np.vstack([raw_points_xz, prepared_xz])
    center = 0.5 * (all_pts.min(axis=0) + all_pts.max(axis=0))
    radius = 0.55 * float(np.max(all_pts.max(axis=0) - all_pts.min(axis=0)))
    radius = max(radius, 1e-6)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Agent {agent_id} trajectory from {csv_path.name}")
    ax.legend(loc="best")
    fig.tight_layout()

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150)
        print(f"Saved 2D trajectory plot to {output}")
    if show:
        plt.show()
    plt.close(fig)


def future_query_from_world_traj(
    sample_times: np.ndarray,
    prepared_xz: np.ndarray,
    step_idx: int,
    root_position: np.ndarray,
    root_rotation: np.ndarray,
    horizons_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    t_now = float(sample_times[int(step_idx)])
    t_future = np.clip(t_now + horizons_s, float(sample_times[0]), float(sample_times[-1]))
    future_x = np.interp(t_future, sample_times, prepared_xz[:, 0])
    future_z = np.interp(t_future, sample_times, prepared_xz[:, 1])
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


def run_motion_matching_for_prepared_trajectory(
    controller: MotionMatchingController,
    matcher,
    sample_times: np.ndarray,
    prepared_xz: np.ndarray,
    horizons_s: np.ndarray,
    blend_frames: int,
    bvh_scale: float,
    fps: float,
    show_progress: bool,
    progress_label: str,
) -> tuple[list[VisualFrame], dict]:
    """Run MM for one agent given prepared ground-plane polyline (T, 2)."""
    identity_rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    origin_anim_position = np.zeros(3, dtype=np.float64)
    origin_anim_rotation = identity_rot.copy()
    origin_world_position = np.zeros(3, dtype=np.float64)
    origin_world_rotation = identity_rot.copy()
    previous_root_position = np.zeros(3, dtype=np.float64)
    previous_root_rotation = identity_rot.copy()
    previous_bone_local_positions: np.ndarray | None = None
    previous_bone_local_rotations: np.ndarray | None = None
    previous_playback: int | None = None
    blend_start_step = -1
    blend_start_root: np.ndarray | None = None
    blend_start_root_rotation: np.ndarray | None = None
    blend_start_bone_local_positions: np.ndarray | None = None
    blend_start_bone_local_rotations: np.ndarray | None = None

    visual_frames: list[VisualFrame] = []
    root_positions: list[np.ndarray] = []
    root_rotations: list[np.ndarray] = []
    bone_local_positions: list[np.ndarray] = []
    bone_local_rotations: list[np.ndarray] = []
    bone_world_positions: list[np.ndarray] = []
    bone_world_rotations: list[np.ndarray] = []
    playback_frames: list[int] = []
    matched_frames: list[int] = []
    requery_flags: list[bool] = []
    search_costs: list[float] = []
    sample_times = np.asarray(sample_times, dtype=np.float64)
    prepared_xz = np.asarray(prepared_xz, dtype=np.float64)

    with progress_bar(len(sample_times), progress_label, show_progress) as progress:
        for step_idx in range(len(sample_times)):
            query_positions, query_directions = future_query_from_world_traj(
                sample_times,
                prepared_xz,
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
                if previous_bone_local_positions is not None and blend_frames > 0:
                    blend_start_step = step_idx
                    blend_start_root = previous_root_position.copy()
                    blend_start_root_rotation = previous_root_rotation.copy()
                    blend_start_bone_local_positions = previous_bone_local_positions.copy()
                    blend_start_bone_local_rotations = previous_bone_local_rotations.copy()

            root_position, root_rotation = remap_animation_root(
                pose.root_position,
                pose.root_rotation,
                origin_anim_position,
                origin_anim_rotation,
                origin_world_position,
                origin_world_rotation,
            )
            bone_positions = pose.joint_local_positions[1:].copy()
            bone_rotations = pose.joint_local_rotations[1:].copy()

            query_world = local_xz_to_world(root_position, root_rotation, query_positions)
            matched_future = matcher.raw_main_future_positions[out.playback_frame][:, [0, 2]]
            matched_world = local_xz_to_world(root_position, root_rotation, matched_future)

            if (
                blend_start_root is not None
                and blend_start_root_rotation is not None
                and blend_start_bone_local_positions is not None
                and blend_start_bone_local_rotations is not None
            ):
                blend_age = step_idx - blend_start_step
                if blend_age < blend_frames:
                    alpha = float(blend_age + 1) / float(blend_frames + 1)
                    root_position = (1.0 - alpha) * blend_start_root + alpha * root_position
                    root_rotation = quat_nlerp(blend_start_root_rotation, root_rotation, alpha)
                    bone_positions = (1.0 - alpha) * blend_start_bone_local_positions + alpha * bone_positions
                    bone_rotations = quat_nlerp(blend_start_bone_local_rotations, bone_rotations, alpha)
                    query_world = local_xz_to_world(root_position, root_rotation, query_positions)
                    matched_world = local_xz_to_world(root_position, root_rotation, matched_future)
                else:
                    blend_start_root = None
                    blend_start_root_rotation = None
                    blend_start_bone_local_positions = None
                    blend_start_bone_local_rotations = None

            local_positions = pose.joint_local_positions.copy()
            local_rotations = pose.joint_local_rotations.copy()
            local_positions[1:] = bone_positions
            local_rotations[1:] = bone_rotations
            world_positions, world_rotations = compose_pose_world(
                matcher,
                local_positions,
                local_rotations,
                root_position,
                root_rotation,
            )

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
            root_positions.append(root_position.copy())
            root_rotations.append(root_rotation.copy())
            bone_local_positions.append(bone_positions.copy())
            bone_local_rotations.append(bone_rotations.copy())
            bone_world_positions.append(world_positions[1:].copy())
            bone_world_rotations.append(world_rotations[1:].copy())
            playback_frames.append(int(out.playback_frame))
            matched_frames.append(int(out.matched_frame))
            requery_flags.append(bool(out.requery))
            search_costs.append(float(out.search_cost))
            previous_root_position = root_position
            previous_root_rotation = root_rotation
            previous_bone_local_positions = bone_positions.copy()
            previous_bone_local_rotations = bone_rotations.copy()
            previous_playback = out.playback_frame
            progress.update()

    motion_json_dict = build_motion_json_dict(
        matcher,
        fps=fps,
        frame_count=len(sample_times),
        mode="trajopt_csv",
        bvh_scale=bvh_scale,
        blend_frames=blend_frames,
        root_positions=root_positions,
        root_rotations=root_rotations,
        bone_local_positions=bone_local_positions,
        bone_local_rotations=bone_local_rotations,
        bone_world_positions=bone_world_positions,
        bone_world_rotations=bone_world_rotations,
        playback_frames=playback_frames,
        matched_frames=matched_frames,
        requery_flags=requery_flags,
        search_costs=search_costs,
    )
    return visual_frames, motion_json_dict


def build_visual_sequence_from_csv(
    repo_root: Path,
    csv_path: Path,
    agent_id: int,
    fps: float,
    horizons_s: np.ndarray,
    trajectory_scale: float,
    shift_to_origin: bool,
    bvh_scale: float,
    requery_every: int,
    pose_weight: float,
    continuity_ratio: float,
    ignore_surrounding_frames: int,
    blend_frames: int,
    show_progress: bool,
    use_cache: bool,
    cache_dir: Path | None,
) -> tuple[list[VisualFrame], list[tuple[int, int]], np.ndarray, np.ndarray, dict]:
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
    sample_times, prepared_xz = prepare_ground_trajectory(
        csv_times, csv_points_xz, scale=trajectory_scale, shift_to_origin=shift_to_origin
    )

    edges = skeleton_edges(matcher)
    visual_frames, motion_json_dict = run_motion_matching_for_prepared_trajectory(
        controller,
        matcher,
        sample_times,
        prepared_xz,
        horizons_s,
        blend_frames,
        bvh_scale,
        fps,
        show_progress,
        "matching",
    )
    if shift_to_origin:
        p0 = np.asarray(csv_points_xz[0], dtype=np.float64) * float(trajectory_scale)
        d = np.array([float(p0[0]), 0.0, float(p0[1])], dtype=np.float64)
        prepared_xz = np.asarray(prepared_xz, dtype=np.float64) + p0
        visual_frames = [translate_visual_frame(f, d) for f in visual_frames]
        motion_json_dict = translate_motion_json_world(motion_json_dict, d)
    return visual_frames, edges, csv_points_xz, prepared_xz, motion_json_dict


def build_visual_sequences_multi_csv(
    repo_root: Path,
    csv_path: Path,
    input_fps: float,
    horizons_s: np.ndarray,
    trajectory_scale: float,
    shift_to_origin: bool,
    bvh_scale: float,
    requery_every: int,
    pose_weight: float,
    continuity_ratio: float,
    ignore_surrounding_frames: int,
    blend_frames: int,
    show_progress: bool,
    use_cache: bool,
    cache_dir: Path | None,
) -> tuple[list[list[VisualFrame]], list[tuple[int, int]], np.ndarray, np.ndarray, list[dict]]:
    """Load wide ``(T, N, 2)`` CSV and run MM once per agent (shared DB)."""
    if show_progress:
        print("loading motion matching database...", flush=True)
    controller = MotionMatchingController.from_unity_repo(
        repo_root,
        bvh_scale=bvh_scale,
        requery_every=requery_every,
        pose_weight=pose_weight,
        output_fps=input_fps,
        advance_best_frame=True,
        continuity_ratio=continuity_ratio,
        ignore_surrounding_frames=ignore_surrounding_frames,
        use_cache=use_cache,
        cache_dir=cache_dir,
        verbose=show_progress,
    )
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

    times, pos_tn2 = load_trajectory_t_n_2_csv(csv_path, fps=input_fps)
    t_steps, n_agents, _ = pos_tn2.shape
    edges = skeleton_edges(matcher)

    raw_all = pos_tn2.copy()
    prepared_all = np.zeros_like(raw_all, dtype=np.float64)
    frames_per_agent: list[list[VisualFrame]] = []
    motion_jsons: list[dict] = []

    for k in range(n_agents):
        if show_progress:
            print(f"motion matching agent {k}/{n_agents}...", flush=True)
        controller.reset(0)
        sample_times, prepared_xz = prepare_ground_trajectory(
            times,
            pos_tn2[:, k, :],
            scale=trajectory_scale,
            shift_to_origin=shift_to_origin,
        )
        prepared_all[:, k, :] = prepared_xz
        frames, motion = run_motion_matching_for_prepared_trajectory(
            controller,
            matcher,
            sample_times,
            prepared_xz,
            horizons_s,
            blend_frames,
            bvh_scale,
            input_fps,
            show_progress,
            f"matching agent {k}",
        )
        if shift_to_origin:
            p0 = np.asarray(raw_all[0, k, :], dtype=np.float64) * float(trajectory_scale)
            d = np.array([float(p0[0]), 0.0, float(p0[1])], dtype=np.float64)
            prepared_all[:, k, :] = np.asarray(prepared_all[:, k, :], dtype=np.float64) + p0
            frames = [translate_visual_frame(f, d) for f in frames]
            motion = translate_motion_json_world(motion, d)
        frames_per_agent.append(frames)
        motion_jsons.append(motion)

    if len(frames_per_agent[0]) != t_steps:
        raise RuntimeError("internal: frame count mismatch vs CSV")
    return frames_per_agent, edges, raw_all, prepared_all, motion_jsons

def set_axes_equal(ax):
   """
   Make axes of 3D plot have equal scale so that spheres appear as spheres,
   cubes as cubes, etc.
   Input
     ax: a matplotlib axis, e.g., as output from plt.gca().
   """
   x_limits = ax.get_xlim3d()
   y_limits = ax.get_ylim3d()
   z_limits = ax.get_zlim3d()
   x_range = abs(x_limits[1] - x_limits[0])
   x_middle = np.mean(x_limits)
   y_range = abs(y_limits[1] - y_limits[0])
   y_middle = np.mean(y_limits)
   z_range = abs(z_limits[1] - z_limits[0])
   z_middle = np.mean(z_limits)
   # The plot bounding box is a sphere in the sense of the infinity
   # norm, hence I call half the max range the plot radius.
   plot_radius = 0.5*max([x_range, y_range, z_range])
   ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
   ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
   ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])

def render_matplotlib_with_trajectory(
    frames: list[VisualFrame],
    edges: list[tuple[int, int]],
    output: Path,
    fps: float,
    follow_camera: bool,
    top_camera: bool,
    show_progress: bool,
    raw_points_xz: np.ndarray,
    prepared_xz: np.ndarray,
    *,
    trajectory_scale: float = 1.0,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/motionmatching_py_mpl")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/motionmatching_py_cache")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    def all_points(frames_: list[VisualFrame]) -> np.ndarray:
        chunks = []
        for frame in frames_:
            chunks.append(frame.world_positions)
            chunks.append(frame.root_position[None, :])
            chunks.append(frame.query_future_world)
            chunks.append(frame.matched_future_world)
        return np.vstack(chunks)

    ts = float(trajectory_scale)
    raw_points_xz = np.asarray(raw_points_xz, dtype=np.float64) * ts
    prepared_xz = np.asarray(prepared_xz, dtype=np.float64)
    raw_ground = np.column_stack([raw_points_xz[:, 0], np.zeros(len(raw_points_xz)), raw_points_xz[:, 1]])
    prepared_ground = np.column_stack([prepared_xz[:, 0], np.zeros(len(prepared_xz)), prepared_xz[:, 1]])

    pts = np.vstack([all_points(frames), prepared_ground, raw_ground])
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
        frame_radius = max(
            frame_radius,
            float(np.max(frame_points.max(axis=0) - frame_points.min(axis=0))) * 0.8,
        )
    fig = plt.figure(figsize=(9, 7))
    ax3d = fig.add_subplot(111, projection="3d")

    skeleton = Line3DCollection([np.zeros((2, 3), dtype=np.float64)], linewidths=2.5, colors="#111111")
    ax3d.add_collection3d(skeleton)
    raw_traj_line, = ax3d.plot(raw_ground[:, 0], raw_ground[:, 2], raw_ground[:, 1], color="#1f77b4", lw=2.0, alpha=0.75, label="raw csv traj")
    mm_input_line, = ax3d.plot(prepared_ground[:, 0], prepared_ground[:, 2], prepared_ground[:, 1], color="#d62728", lw=1.6, alpha=0.85, label="mm input traj")
    query_line, = ax3d.plot([], [], [], color="#d95f02", lw=2.0, marker="o", label="query future")
    match_line, = ax3d.plot([], [], [], color="#1b9e77", lw=2.0, marker="o", label="matched future")
    root_trace, = ax3d.plot([], [], [], color="#4d4d4d", lw=1.7, label="display root")
    text = ax3d.text2D(0.02, 0.96, "", transform=ax3d.transAxes)
    ax3d.legend(loc="upper right")
    ax3d.set_xlabel("X")
    ax3d.set_ylabel("Z")
    ax3d.set_zlabel("Y")

    def display_points(points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        return np.column_stack([points[:, 0], points[:, 2], points[:, 1]])

    roots = np.stack([frame.root_position for frame in frames])
    roots_display = display_points(roots)

    def set_axes(frame_index: int) -> None:
        if follow_camera:
            c = roots_display[frame_index]
            radius = frame_radius
        else:
            c = np.array([center[0], center[2], center[1]], dtype=np.float64)
            radius = global_radius
        # Note: matplotlib's z-axis here is the world Y (up) axis.
        ax3d.set_xlim3d(c[0] - radius, c[0] + radius)
        ax3d.set_ylim3d(c[1] - radius, c[1] + radius)
        y_max = min(2.0 * radius, 3.0)
        ax3d.set_zlim3d(0.0, y_max)
        try:
            ax3d.set_box_aspect((2.0 * radius, 2.0 * radius, y_max))
        except Exception:
            pass
        if top_camera:
            ax3d.view_init(elev=90, azim=-90)
        else:
            ax3d.view_init(elev=20, azim=-58)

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
        return (
            skeleton, raw_traj_line, mm_input_line, query_line, match_line, root_trace, text,
        )

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000.0 / fps, blit=False)
    ax3d.set_autoscale_on(False)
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


def render_matplotlib_multi_agent(
    frames_per_agent: list[list[VisualFrame]],
    edges: list[tuple[int, int]],
    output: Path,
    fps: float,
    follow_camera: bool,
    top_camera: bool,
    show_progress: bool,
    raw_tn2: np.ndarray,
    prepared_tn2: np.ndarray,
    *,
    trajectory_scale: float = 1.0,
    show_prepared_ground: bool = True,
    show_raw_csv_ground: bool = False,
    show_mm_future_debug: bool = False,
) -> None:
    """Render ``N`` skeletons + ground trajectories into one video (``fps`` e.g. 60).

    Ground polylines are *planning targets* fed to MM, not the character root track.
    The growing **root trace** follows ``frame.root_position`` (actual MM playback).
    By default only the **prepared** path is drawn (faint); raw CSV is off; MM
    query/match polylines are off — enable with ``show_mm_future_debug``.
    """
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/motionmatching_py_mpl")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/motionmatching_py_cache")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    n_ag = len(frames_per_agent)
    if n_ag == 0:
        raise ValueError("frames_per_agent is empty")
    n_frames = len(frames_per_agent[0])
    for k, fr in enumerate(frames_per_agent):
        if len(fr) != n_frames:
            raise ValueError(f"agent {k} has {len(fr)} frames, expected {n_frames}")

    raw_tn2 = np.asarray(raw_tn2, dtype=np.float64)
    prepared_tn2 = np.asarray(prepared_tn2, dtype=np.float64)
    ts = float(trajectory_scale)

    def display_points(points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        return np.column_stack([points[:, 0], points[:, 2], points[:, 1]])

    def all_points_multi(fr_lists: list[list[VisualFrame]]) -> np.ndarray:
        chunks = []
        for frl in fr_lists:
            for frame in frl:
                chunks.append(frame.world_positions)
                chunks.append(frame.root_position[None, :])
                chunks.append(frame.query_future_world)
                chunks.append(frame.matched_future_world)
        for k in range(n_ag):
            if show_prepared_ground:
                g = np.column_stack(
                    [
                        prepared_tn2[:, k, 0],
                        np.zeros(prepared_tn2.shape[0]),
                        prepared_tn2[:, k, 1],
                    ]
                )
                chunks.append(g)
            if show_raw_csv_ground:
                g2 = np.column_stack(
                    [
                        raw_tn2[:, k, 0] * ts,
                        np.zeros(raw_tn2.shape[0]),
                        raw_tn2[:, k, 1] * ts,
                    ]
                )
                chunks.append(g2)
        return np.vstack(chunks)

    pts = all_points_multi(frames_per_agent)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = 0.5 * (mins + maxs)
    global_radius = max(float(np.max(maxs - mins)) * 0.55, 1.0)
    frame_radius = 1.0
    for frl in frames_per_agent:
        for frame in frl:
            frame_points = np.vstack(
                [
                    frame.world_positions,
                    frame.root_position[None, :],
                    frame.query_future_world,
                    frame.matched_future_world,
                ]
            )
            frame_radius = max(
                frame_radius,
                float(np.max(frame_points.max(axis=0) - frame_points.min(axis=0))) * 0.8,
            )

    fig = plt.figure(figsize=(11, 8))
    ax3d = fig.add_subplot(111, projection="3d")

    skeleton_cols: list[Line3DCollection] = []
    raw_lines: list = []
    mm_lines: list = []
    query_lines: list = []
    match_lines: list = []
    root_traces: list = []
    # World (x, y, z) per agent for line_xyz; display_points(root) is (x, z, y) for mpl segments only.
    roots_world_list: list[np.ndarray] = []
    roots_display_list: list[np.ndarray] = []

    for k in range(n_ag):
        color = plt.cm.tab10(k % 10)
        sk = Line3DCollection(
            [np.zeros((2, 3), dtype=np.float64)],
            linewidths=2.2,
            colors=[color],
        )
        ax3d.add_collection3d(sk)
        skeleton_cols.append(sk)
        rg = np.column_stack(
            [
                raw_tn2[:, k, 0] * ts,
                np.zeros(raw_tn2.shape[0]),
                raw_tn2[:, k, 1] * ts,
            ]
        )
        pg = np.column_stack(
            [prepared_tn2[:, k, 0], np.zeros(prepared_tn2.shape[0]), prepared_tn2[:, k, 1]]
        )
        if show_raw_csv_ground:
            rl, = ax3d.plot(
                rg[:, 0], rg[:, 2], rg[:, 1],
                color=color, lw=1.5, alpha=0.45, linestyle="--",
            )
            raw_lines.append(rl)
        else:
            raw_lines.append(None)
        if show_prepared_ground:
            ml, = ax3d.plot(
                pg[:, 0], pg[:, 2], pg[:, 1],
                color=color, lw=1.2, alpha=0.38, linestyle="-",
            )
            mm_lines.append(ml)
        else:
            mm_lines.append(None)
        if show_mm_future_debug:
            ql, = ax3d.plot([], [], [], color=color, lw=1.5, marker="o", alpha=0.85)
            mtl, = ax3d.plot([], [], [], color=color, lw=1.5, marker="s", alpha=0.7)
            query_lines.append(ql)
            match_lines.append(mtl)
        else:
            query_lines.append(None)
            match_lines.append(None)
        # Root track: actual MM pelvis path (matches the skeleton base).
        rtl, = ax3d.plot([], [], [], color=color, lw=2.2, alpha=0.95)
        root_traces.append(rtl)
        roots = np.stack([fr.root_position for fr in frames_per_agent[k]])
        roots_world_list.append(roots)
        roots_display_list.append(display_points(roots))

    fig.suptitle(
        "Faint line = MM input path (target); thick trace = root from playback (MM output). "
        "They need not coincide — MM fits clips to the query, not exact path tracking.",
        fontsize=9, y=0.02,
    )
    text = ax3d.text2D(0.02, 0.96, "", transform=ax3d.transAxes, fontsize=8)
    ax3d.set_xlabel("X")
    ax3d.set_ylabel("Z")
    ax3d.set_zlabel("Y")

    def line_xyz(line, points: np.ndarray) -> None:
        line.set_data(points[:, 0], points[:, 2])
        line.set_3d_properties(points[:, 1])

    def set_axes(frame_index: int) -> None:
        if follow_camera:
            c = np.zeros(3, dtype=np.float64)
            for k in range(n_ag):
                c += roots_display_list[k][frame_index]
            c /= float(n_ag)
            radius = frame_radius
        else:
            c = np.array([center[0], center[2], center[1]], dtype=np.float64)
            radius = global_radius
        ax3d.set_xlim3d(c[0] - radius, c[0] + radius)
        ax3d.set_ylim3d(c[1] - radius, c[1] + radius)
        y_max = min(2.0 * radius, 3.0)
        ax3d.set_zlim3d(0.0, y_max)
        try:
            ax3d.set_box_aspect((2.0 * radius, 2.0 * radius, y_max))
        except Exception:
            pass
        if top_camera:
            ax3d.view_init(elev=90, azim=-90)
        else:
            ax3d.view_init(elev=20, azim=-58)

    def update(frame_index: int) -> tuple:
        artists = []
        for k in range(n_ag):
            frame = frames_per_agent[k][frame_index]
            segs = [display_points(frame.world_positions[[i, j]]) for i, j in edges]
            skeleton_cols[k].set_segments(segs)
            artists.append(skeleton_cols[k])
            if query_lines[k] is not None:
                line_xyz(
                    query_lines[k],
                    np.vstack([frame.root_position[None, :], frame.query_future_world]),
                )
                artists.append(query_lines[k])
            if match_lines[k] is not None:
                line_xyz(
                    match_lines[k],
                    np.vstack([frame.root_position[None, :], frame.matched_future_world]),
                )
                artists.append(match_lines[k])
            line_xyz(root_traces[k], roots_world_list[k][: frame_index + 1])
            artists.append(root_traces[k])
        for rl in raw_lines:
            if rl is not None:
                artists.append(rl)
        for ml in mm_lines:
            if ml is not None:
                artists.append(ml)
        set_axes(frame_index)
        parts = [f"a{k} pb{frames_per_agent[k][frame_index].playback_frame}" for k in range(n_ag)]
        text.set_text(f"frame {frame_index:04d} / {n_frames - 1}  " + "  ".join(parts))
        artists.append(text)
        return tuple(artists)

    anim = FuncAnimation(
        fig, update, frames=n_frames, interval=1000.0 / fps, blit=False
    )
    ax3d.set_autoscale_on(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output_suffix = output.suffix.lower()
    if output_suffix == ".gif":
        writer = PillowWriter(fps=int(round(fps)))
    elif output_suffix in {".mp4", ".m4v", ".mov"}:
        if not FFMpegWriter.isAvailable():
            raise RuntimeError(
                "MP4 output requires ffmpeg. Install ffmpeg or use --output something.gif."
            )
        writer = FFMpegWriter(
            fps=int(round(fps)),
            codec="libx264",
            extra_args=[
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-movflags",
                "+faststart",
            ],
        )
    else:
        raise ValueError(
            f"Unsupported output extension '{output.suffix}'. Use .mp4, .m4v, .mov, or .gif."
        )
    with progress_bar(n_frames, f"saving {output.name}", show_progress) as progress:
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
    parser = argparse.ArgumentParser(
        description="Drive motion matching from trajopt trajectory.csv agent positions."
    )
    parser.add_argument("repo_root", type=Path, nargs="?", default=None, help="Path to MotionMatching-main")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_TRAJ_CSV,
        help="Trajectory CSV from trajopt (default: trajopt/files/trajectory.csv)",
    )
    parser.add_argument("--agent-id", type=int, default=0, help="Which agent_id to read from the CSV")
    parser.add_argument(
        "--multi",
        action="store_true",
        help=(
            "Wide CSV: columns frame, x0, y0, x1, y1, ... (T frames × N agents). "
            "Times are frame / --input-fps (default 60). Renders all agents in one video."
        ),
    )
    parser.add_argument(
        "--input-fps",
        type=float,
        default=60.0,
        help="For --multi: time axis is frame / input-fps (default 60). Also used as MM output fps.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("mm_traj_agent0.mp4"),
        help="Output path. Use .mp4 for video or .gif for GIF.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=60,
        help="Single-agent mode: controller/output fps (default 60). Ignored when --multi (use --input-fps).",
    )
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
    parser.add_argument("--top-camera", action="store_true", help="Use a top-down render camera")
    parser.add_argument("--plot-2d", action="store_true", help="Plot the CSV agent trajectory in 2D before MM")
    parser.add_argument("--plot-only", action="store_true", help="Only plot the 2D trajectory; do not run MM")
    parser.add_argument("--plot-output", type=Path, default=None, help="Optional output image path for the 2D plot")
    parser.add_argument("--motion-json-out", type=Path, default=None, help="Optional motion JSON output path")
    parser.add_argument("--pretty-motion-json", action="store_true", help="Write indented motion JSON")
    parser.add_argument("--skip-render", action="store_true", help="Only export motion JSON, skip mp4/gif render")
    parser.add_argument(
        "--shift-to-origin",
        dest="shift_to_origin",
        action="store_true",
        default=True,
        help="Shift the MM input trajectory so its first point is at the origin (default: on)",
    )
    parser.add_argument(
        "--no-shift-to-origin",
        dest="shift_to_origin",
        action="store_false",
        help="Keep the MM input trajectory in absolute coordinates",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable progress output")
    parser.add_argument("--no-cache", action="store_true", help="Disable the matcher database cache")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory for matcher cache files")
    parser.add_argument(
        "--multi-show-raw-csv",
        action="store_true",
        help="With --multi: also draw raw CSV ground path (dashed); default is prepared path only.",
    )
    parser.add_argument(
        "--multi-hide-ground",
        action="store_true",
        help="With --multi: hide static ground reference; only skeleton + root trace.",
    )
    parser.add_argument(
        "--multi-debug-mm",
        action="store_true",
        help="With --multi: draw MM query/matched future polylines (debug; not the character path).",
    )
    args = parser.parse_args()

    if args.multi:
        if args.plot_2d or args.plot_only:
            print("[animate_traj_multi] --plot-2d / --plot-only not supported with --multi; skipping plot.")
        if args.plot_only:
            return
        if args.repo_root is None:
            raise ValueError("repo_root is required for --multi")

        mm_fps = float(args.input_fps)
        frames_list, edges, raw_all, prepared_all, motion_jsons = build_visual_sequences_multi_csv(
            repo_root=args.repo_root,
            csv_path=args.csv,
            input_fps=mm_fps,
            horizons_s=parse_horizons(args.horizons),
            trajectory_scale=args.trajectory_scale,
            shift_to_origin=args.shift_to_origin,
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
        if args.motion_json_out is not None:
            args.motion_json_out.parent.mkdir(parents=True, exist_ok=True)
            stem = args.motion_json_out.stem
            suf = args.motion_json_out.suffix
            parent = args.motion_json_out.parent
            for k, mj in enumerate(motion_jsons):
                path_k = parent / f"{stem}_agent{k}{suf}"
                with path_k.open("w", encoding="utf-8") as f:
                    if args.pretty_motion_json:
                        json.dump(mj, f, indent=2)
                    else:
                        json.dump(mj, f, separators=(",", ":"))
                print(f"Saved {path_k}")
        if not args.skip_render:
            render_matplotlib_multi_agent(
                frames_list,
                edges,
                args.output,
                fps=mm_fps,
                follow_camera=args.follow_camera,
                top_camera=args.top_camera,
                show_progress=not args.no_progress,
                raw_tn2=raw_all,
                prepared_tn2=prepared_all,
                trajectory_scale=args.trajectory_scale,
                show_prepared_ground=not args.multi_hide_ground,
                show_raw_csv_ground=args.multi_show_raw_csv,
                show_mm_future_debug=args.multi_debug_mm,
            )
            print(f"Saved {args.output}")
        return

    csv_times, csv_points_xz = load_agent_trajectory_csv(args.csv, args.agent_id)
    fps = float(args.fps) if args.fps is not None else infer_trajectory_fps(csv_times)
    _, prepared_xz = prepare_ground_trajectory(
        csv_times,
        csv_points_xz,
        scale=args.trajectory_scale,
        shift_to_origin=args.shift_to_origin,
    )

    if args.plot_2d or args.plot_only:
        plot_trajectory_2d(
            csv_points_xz,
            prepared_xz,
            agent_id=args.agent_id,
            csv_path=args.csv,
            fps=fps,
            scale=args.trajectory_scale,
            output=args.plot_output,
            show=args.plot_output is None or not args.plot_only,
        )
    if args.plot_only:
        return
    if args.repo_root is None:
        raise ValueError("repo_root is required unless --plot-only is used")

    frames, edges, raw_points_xz, prepared_xz, motion_json_dict = build_visual_sequence_from_csv(
        repo_root=args.repo_root,
        csv_path=args.csv,
        agent_id=args.agent_id,
        fps=fps,
        horizons_s=parse_horizons(args.horizons),
        trajectory_scale=args.trajectory_scale,
        shift_to_origin=args.shift_to_origin,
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
    if args.motion_json_out is not None:
        args.motion_json_out.parent.mkdir(parents=True, exist_ok=True)
        with args.motion_json_out.open("w", encoding="utf-8") as f:
            if args.pretty_motion_json:
                json.dump(motion_json_dict, f, indent=2)
            else:
                json.dump(motion_json_dict, f, separators=(",", ":"))
        print(f"Saved {args.motion_json_out}")
    if not args.skip_render:
        render_matplotlib_with_trajectory(
            frames,
            edges,
            args.output,
            fps=fps,
            follow_camera=args.follow_camera,
            top_camera=args.top_camera,
            show_progress=not args.no_progress,
            raw_points_xz=raw_points_xz,
            prepared_xz=prepared_xz,
            trajectory_scale=args.trajectory_scale,
        )
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
