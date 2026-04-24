from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from animate_sticks import (
    VisualFrame,
    local_xz_to_world,
    progress_bar,
    remap_animation_root,
    skeleton_edges,
)
from animate_csv_trajectory import (
    future_query_from_world_traj,
    infer_trajectory_fps,
    load_agent_trajectory_csv,
    parse_horizons,
    prepare_ground_trajectory,
)
from animate_scene import load_map, load_all_trajectories
from motionmatching_py.core import MotionMatchingController
from motionmatching_py.math3d import quat_mul, quat_rotate


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO_ROOT / "trajopt" / "files" / "trajectory.csv"
DEFAULT_MAP = REPO_ROOT / "trajopt" / "files" / "museum2_map1.txt"
MM_DIR = Path(__file__).resolve().parent
DEFAULT_MM_REPO = MM_DIR / "MotionMatching-main"
DEFAULT_OUTPUT = MM_DIR / "scene_3d.mp4"
DEFAULT_BVH_DIR = MM_DIR / "bvh_out"


def _fix_quaternion_continuity(quats: np.ndarray) -> np.ndarray:
    out = np.asarray(quats, dtype=np.float64).copy()
    if out.ndim == 2:
        for i in range(1, out.shape[0]):
            if float(np.dot(out[i - 1], out[i])) < 0.0:
                out[i] *= -1.0
        return out
    if out.ndim == 3:
        for b in range(out.shape[1]):
            out[:, b] = _fix_quaternion_continuity(out[:, b])
        return out
    raise ValueError(f"bad quaternion shape {out.shape}")


def _quat_nlerp(start: np.ndarray, end: np.ndarray, alpha: float) -> np.ndarray:
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    dots = np.sum(start * end, axis=-1, keepdims=True)
    end = np.where(dots < 0.0, -end, end)
    out = (1.0 - float(alpha)) * start + float(alpha) * end
    n = np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)
    return out / n


def _compose_world(matcher, local_positions, local_rotations, root_position, root_rotation):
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
        world_positions[idx] = world_positions[parent] + quat_rotate(
            world_rotations[parent], local_positions[idx]
        )
        world_rotations[idx] = quat_mul(world_rotations[parent], local_rotations[idx])
    return world_positions, world_rotations


def rollout_agent(
    controller: MotionMatchingController,
    csv_path: Path,
    agent_id: int,
    fps: float,
    horizons_s: np.ndarray,
    trajectory_scale: float,
    world_offset: np.ndarray,
    blend_frames: int,
    bvh_scale: float,
    show_progress: bool,
) -> tuple[list[VisualFrame], dict]:
    """Run MM for one agent (shifted-to-origin CSV), then apply world_offset.

    Returns (visual_frames, motion_dict). The motion_dict matches the schema
    used by json_to_bvh.py so we can write a BVH directly.
    """
    matcher = controller.matcher
    csv_times, csv_points_xz = load_agent_trajectory_csv(csv_path, agent_id)
    sample_times, prepared_xz = prepare_ground_trajectory(
        csv_times, csv_points_xz, scale=trajectory_scale, shift_to_origin=True
    )

    controller.reset(0)

    identity_rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    origin_anim_position = np.zeros(3, dtype=np.float64)
    origin_anim_rotation = identity_rot.copy()
    origin_world_position = np.zeros(3, dtype=np.float64)
    origin_world_rotation = identity_rot.copy()
    prev_root_p = np.zeros(3, dtype=np.float64)
    prev_root_r = identity_rot.copy()
    prev_bone_lp: np.ndarray | None = None
    prev_bone_lr: np.ndarray | None = None
    prev_world_p: np.ndarray | None = None
    prev_playback: int | None = None
    blend_start_step = -1
    blend_root_p: np.ndarray | None = None
    blend_root_r: np.ndarray | None = None
    blend_bone_lp: np.ndarray | None = None
    blend_bone_lr: np.ndarray | None = None

    visual_frames: list[VisualFrame] = []
    root_positions: list[np.ndarray] = []
    root_rotations: list[np.ndarray] = []
    bone_local_positions: list[np.ndarray] = []
    bone_local_rotations: list[np.ndarray] = []
    bone_world_positions: list[np.ndarray] = []
    bone_world_rotations: list[np.ndarray] = []

    n = len(sample_times)
    with progress_bar(n, f"matching agent {agent_id}", show_progress) as progress:
        for step in range(n):
            qp, qd = future_query_from_world_traj(
                sample_times, prepared_xz, step, prev_root_p, prev_root_r, horizons_s
            )
            out = controller.step(qp, qd)
            pose = out.result

            if out.requery or step == 0:
                origin_frame = max(0, out.matched_frame - controller.db_frame_step)
                origin_pose = matcher.get_pose_result(origin_frame)
                origin_anim_position = origin_pose.root_position.copy()
                origin_anim_rotation = origin_pose.root_rotation.copy()
                origin_world_position = prev_root_p.copy()
                origin_world_rotation = prev_root_r.copy()
                if prev_bone_lp is not None and blend_frames > 0:
                    blend_start_step = step
                    blend_root_p = prev_root_p.copy()
                    blend_root_r = prev_root_r.copy()
                    blend_bone_lp = prev_bone_lp.copy()
                    blend_bone_lr = prev_bone_lr.copy()

            root_p, root_r = remap_animation_root(
                pose.root_position,
                pose.root_rotation,
                origin_anim_position,
                origin_anim_rotation,
                origin_world_position,
                origin_world_rotation,
            )
            bone_lp = pose.joint_local_positions[1:].copy()
            bone_lr = pose.joint_local_rotations[1:].copy()

            if blend_root_p is not None:
                age = step - blend_start_step
                if age < blend_frames:
                    alpha = float(age + 1) / float(blend_frames + 1)
                    root_p = (1.0 - alpha) * blend_root_p + alpha * root_p
                    root_r = _quat_nlerp(blend_root_r, root_r, alpha)
                    bone_lp = (1.0 - alpha) * blend_bone_lp + alpha * bone_lp
                    bone_lr = _quat_nlerp(blend_bone_lr, bone_lr, alpha)
                else:
                    blend_root_p = None
                    blend_root_r = None
                    blend_bone_lp = None
                    blend_bone_lr = None

            local_p = pose.joint_local_positions.copy()
            local_r = pose.joint_local_rotations.copy()
            local_p[1:] = bone_lp
            local_r[1:] = bone_lr
            world_p, world_r = _compose_world(matcher, local_p, local_r, root_p, root_r)

            qw = local_xz_to_world(root_p, root_r, qp) + world_offset
            raw_future = matcher.raw_main_future_positions[out.playback_frame][:, [0, 2]]
            mw = local_xz_to_world(root_p, root_r, raw_future) + world_offset

            world_p_offset = world_p + world_offset
            root_p_offset = root_p + world_offset

            visual_frames.append(
                VisualFrame(
                    world_positions=world_p_offset,
                    root_position=root_p_offset,
                    query_future_world=qw,
                    matched_future_world=mw,
                    playback_frame=int(out.playback_frame),
                    matched_frame=int(out.matched_frame),
                    requery=bool(out.requery),
                    search_cost=float(out.search_cost),
                    dplay=0 if prev_playback is None else int(out.playback_frame - prev_playback),
                )
            )
            root_positions.append(root_p_offset.copy())
            root_rotations.append(root_r.copy())
            bone_local_positions.append(bone_lp.copy())
            bone_local_rotations.append(bone_lr.copy())
            bone_world_positions.append(world_p_offset[1:].copy())
            bone_world_rotations.append(world_r[1:].copy())

            prev_root_p = root_p
            prev_root_r = root_r
            prev_bone_lp = bone_lp
            prev_bone_lr = bone_lr
            prev_world_p = world_p
            prev_playback = int(out.playback_frame)
            progress.update()

    root_rotations_arr = _fix_quaternion_continuity(np.asarray(root_rotations, dtype=np.float64))
    bone_local_rot_arr = _fix_quaternion_continuity(np.asarray(bone_local_rotations, dtype=np.float64))
    bone_world_rot_arr = _fix_quaternion_continuity(np.asarray(bone_world_rotations, dtype=np.float64))

    motion_dict = {
        "format": "motionmatching_py.blender_motion",
        "version": 1,
        "fps": float(fps),
        "frame_count": int(len(visual_frames)),
        "bvh_scale": float(bvh_scale),
        "bone_names": [joint.name for joint in matcher.animation.joints],
        "parent_indices": [
            -1 if joint.index == 0 else int(joint.parent_index)
            for joint in matcher.animation.joints
        ],
        "rest_offsets": [joint.local_offset.tolist() for joint in matcher.animation.joints],
        "root_positions": np.asarray(root_positions, dtype=np.float64).tolist(),
        "root_rotations_xyzw": root_rotations_arr.tolist(),
        "bone_local_positions": np.asarray(bone_local_positions, dtype=np.float64).tolist(),
        "bone_local_rotations_xyzw": bone_local_rot_arr.tolist(),
        "bone_world_positions": np.asarray(bone_world_positions, dtype=np.float64).tolist(),
        "bone_world_rotations_xyzw": bone_world_rot_arr.tolist(),
    }
    return visual_frames, motion_dict


def write_bvh(motion_dict: dict, output_path: Path) -> None:
    from json_to_bvh import build_hierarchy, pos_to_bvh, quat_to_euler_yxz

    bone_names = motion_dict["bone_names"]
    parent_indices = motion_dict["parent_indices"]
    rest_offsets = motion_dict["rest_offsets"]
    fps = motion_dict["fps"]
    frame_count = motion_dict["frame_count"]
    scale = 1.0 / motion_dict["bvh_scale"]
    # scale = 1.0

    bone_world_pos = motion_dict["bone_world_positions"]
    bone_local_rot = motion_dict["bone_local_rotations_xyzw"]
    bone_world_rot = motion_dict["bone_world_rotations_xyzw"]

    hierarchy_lines, root_idx = build_hierarchy(bone_names, parent_indices, rest_offsets, scale)

    motion_lines = ["MOTION", f"Frames: {frame_count}", f"Frame Time: {1.0/fps:.6f}"]
    for fi in range(frame_count):
        ch: list[float] = []
        wp = bone_world_pos[fi][root_idx]
        px, py, pz = pos_to_bvh(wp, scale)
        ch.extend([px, py, pz])
        for bi in range(len(bone_names)):
            quat = bone_world_rot[fi][bi] if bi == root_idx else bone_local_rot[fi][bi]
            ey, ex, ez = quat_to_euler_yxz(quat)
            ch.extend([ey, ex, ez])
        motion_lines.append(" ".join(f"{v:.6f}" for v in ch) + " ")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        f.write("\n".join(hierarchy_lines + motion_lines))


def _wall_box_polys(grid: np.ndarray, world_size: float, wall_height: float):
    """Build Poly3DCollection faces for every wall cell. Vertices are in
    matplotlib axes order: (world_x, world_z, world_y).
    """
    H, W = grid.shape
    cw = world_size / W
    ch = world_size / H
    polys: list[list[list[float]]] = []
    face_colors: list[str] = []
    for r in range(H):
        for c in range(W):
            if grid[r, c] != 1.0:
                continue
            x0, x1 = c * cw, (c + 1) * cw
            z0, z1 = r * ch, (r + 1) * ch
            yt = float(wall_height)
            top = [[x0, z0, yt], [x1, z0, yt], [x1, z1, yt], [x0, z1, yt]]
            side_a = [[x0, z0, 0.0], [x1, z0, 0.0], [x1, z0, yt], [x0, z0, yt]]
            side_b = [[x1, z0, 0.0], [x1, z1, 0.0], [x1, z1, yt], [x1, z0, yt]]
            side_c = [[x1, z1, 0.0], [x0, z1, 0.0], [x0, z1, yt], [x1, z1, yt]]
            side_d = [[x0, z1, 0.0], [x0, z0, 0.0], [x0, z0, yt], [x0, z1, yt]]
            polys.extend([top, side_a, side_b, side_c, side_d])
            face_colors.extend(["#9a9a9a", "#bfbfbf", "#b0b0b0", "#bfbfbf", "#b0b0b0"])
    return polys, face_colors


def render_3d(
    grid: np.ndarray,
    agents: list[tuple[int, list[VisualFrame]]],
    edges: list[tuple[int, int]],
    output: Path,
    fps: float,
    world_size: float,
    wall_height: float,
    show_progress: bool,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mm_scene_3d_mpl")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/mm_scene_3d_cache")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    T = len(agents[0][1])
    # Distinct palettes keep body and trajectory readable when many agents overlap.
    agent_colors = [
        "#d62828",  # red
        "#1d3557",  # navy
        "#2a9d8f",  # teal
        "#f4a261",  # orange
        "#6a4c93",  # violet
        "#0b6e4f",  # green
        "#ef476f",  # pink-red
        "#118ab2",  # blue
    ]
    traj_colors = [
        "#e63946",  # strong red
        "#0077b6",  # strong blue
        "#0f766e",  # strong teal
        "#ca6702",  # strong orange
        "#7b2cbf",  # strong violet
        "#2d6a4f",  # strong green
        "#c9184a",  # strong magenta
        "#005f73",  # deep cyan
    ]

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")

    floor_verts = [[
        [0.0, 0.0, 0.0],
        [world_size, 0.0, 0.0],
        [world_size, world_size, 0.0],
        [0.0, world_size, 0.0],
    ]]
    floor = Poly3DCollection(floor_verts, facecolors=["#f2f2f2"], edgecolors="#cccccc", linewidths=0.5, alpha=0.9)
    # ax.add_collection3d(floor)

    wall_polys, wall_colors = _wall_box_polys(grid, world_size, wall_height)
    if wall_polys:
        walls = Poly3DCollection(
            wall_polys,
            facecolors=wall_colors,
            edgecolors="#333333",
            linewidths=0.25,
            alpha=0.9,
        )
        ax.add_collection3d(walls)

    skeletons: list = []
    path_lines: list = []
    root_traces: list = []
    roots_per_agent: list[np.ndarray] = []

    for ai, (aid, frames) in enumerate(agents):
        agent_color = agent_colors[ai % len(agent_colors)]
        traj_color = traj_colors[ai % len(traj_colors)]
        sk = Line3DCollection(
            [np.zeros((2, 3), dtype=np.float64)], linewidths=2.8, colors=[agent_color]
        )
        ax.add_collection3d(sk)
        skeletons.append(sk)

        roots = np.stack([f.root_position for f in frames])
        roots_per_agent.append(roots)
        pl, = ax.plot(
            roots[:, 0], roots[:, 2], np.zeros(len(roots)),
            color=traj_color, lw=2.6, linestyle="--", label=f"traj {aid}",
        )
        path_lines.append(pl)
        rt, = ax.plot([], [], [], color=agent_color, alpha=1.0)
        root_traces.append(rt)

    ax.set_xlim(0.0, world_size)
    ax.set_ylim(0.0, world_size)
    max_body = 0.0
    for _, frames in agents:
        for f in frames:
            max_body = max(max_body, float(np.max(f.world_positions[:, 1])))
    z_top = max(float(wall_height) * 1.1, max_body * 1.1, 2.0)
    ax.set_zlim(0.0, z_top)
    ax.set_xlabel("X (world)")
    ax.set_ylabel("Z (world)")
    ax.set_zlabel("Y (up)")
    try:
        ax.set_box_aspect((1, 1, z_top / world_size))
    except Exception:
        pass
    ax.view_init(elev=35, azim=-60)
    ax.legend(loc="upper right", fontsize=8)

    time_text = ax.text2D(0.02, 0.97, "", transform=ax.transAxes,
                          bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))
    ax.set_title(f"Scene + {len(agents)} stick agents")

    def display(points: np.ndarray) -> np.ndarray:
        # world (x, y_up, z_forward) -> mpl (x, z, y)
        points = np.asarray(points, dtype=np.float64)
        return np.column_stack([points[:, 0], points[:, 2], points[:, 1]])

    def line_xyz(line, pts: np.ndarray) -> None:
        line.set_data(pts[:, 0], pts[:, 2])
        line.set_3d_properties(pts[:, 1])

    def update(fi: int):
        artists = []
        for ai, (_, frames) in enumerate(agents):
            f = frames[fi]
            segs = [display(f.world_positions[[i, j]]) for i, j in edges]
            skeletons[ai].set_segments(segs)
            artists.append(skeletons[ai])
            line_xyz(root_traces[ai], roots_per_agent[ai][: fi + 1])
            artists.append(root_traces[ai])
        time_text.set_text(f"frame {fi:03d}  t={fi / fps:.2f}s")
        artists.append(time_text)
        return tuple(artists)

    interval_ms = 1000.0 / float(fps)
    anim = FuncAnimation(fig, update, frames=T, interval=interval_ms, blit=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    suf = output.suffix.lower()
    if suf in {".mp4", ".m4v", ".mov"}:
        if not FFMpegWriter.isAvailable():
            raise RuntimeError("mp4 output requires ffmpeg on PATH")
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
    elif suf == ".gif":
        writer = PillowWriter(fps=int(round(fps)))
    else:
        raise ValueError(f"unsupported output extension '{output.suffix}'")

    with progress_bar(T, f"saving {output.name}", show_progress) as progress:
        saved = 0

        def on_progress(cur: int, total: int) -> None:
            nonlocal saved
            now = min(int(cur) + 1, int(total))
            if now > saved:
                progress.update(now - saved)
                saved = now

        try:
            anim.save(output, writer=writer, progress_callback=on_progress)
        except TypeError:
            anim.save(output, writer=writer)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Export BVH per agent and render a combined 3D scene + stick-figure mp4."
    )
    p.add_argument("repo_root", type=Path, nargs="?", default=DEFAULT_MM_REPO,
                   help=f"Path to MotionMatching-main (default: {DEFAULT_MM_REPO})")
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    p.add_argument("--map", dest="map_path", type=Path, default=DEFAULT_MAP)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help="Output .mp4 path for the combined 3D animation")
    p.add_argument("--bvh-dir", type=Path, default=DEFAULT_BVH_DIR,
                   help="Directory to write per-agent .bvh files")
    p.add_argument("--agents", type=str, default=None,
                   help="Comma-separated agent ids to export (default: all found in CSV)")
    p.add_argument("--world-size", type=float, default=30.0)
    p.add_argument("--wall-height", type=float, default=1.8)
    p.add_argument("--fps", type=float, default=None,
                   help="Default: infer from csv timestamps")
    p.add_argument("--horizons", type=str, default="0.333333,0.666667,1.0")
    p.add_argument("--trajectory-scale", type=float, default=1.0)
    p.add_argument("--bvh-scale", type=float, default=0.01)
    p.add_argument("--requery-every", type=int, default=10)
    p.add_argument("--pose-weight", type=float, default=1.0)
    p.add_argument("--continuity-ratio", type=float, default=1.15)
    p.add_argument("--ignore-surrounding-frames", type=int, default=20)
    p.add_argument("--blend-frames", type=int, default=4)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--no-progress", action="store_true")
    p.add_argument("--skip-bvh", action="store_true", help="Only render mp4, skip BVH export")
    p.add_argument("--skip-render", action="store_true", help="Only export BVH, skip mp4 render")
    args = p.parse_args()

    grid = load_map(args.map_path)
    agent_ids_all, _, positions = load_all_trajectories(args.csv)
    if args.agents is not None:
        wanted = [int(x) for x in args.agents.split(",") if x.strip()]
        missing = [a for a in wanted if a not in agent_ids_all]
        if missing:
            raise ValueError(f"agent ids not in CSV: {missing}")
        agent_ids = wanted
    else:
        agent_ids = agent_ids_all

    csv_times_probe, _ = load_agent_trajectory_csv(args.csv, agent_ids[0])
    fps = float(args.fps) if args.fps is not None else infer_trajectory_fps(csv_times_probe)
    horizons_s = parse_horizons(args.horizons)

    show = not args.no_progress
    if show:
        print(f"loading motion matching controller from {args.repo_root} ...", flush=True)
    controller = MotionMatchingController.from_unity_repo(
        args.repo_root,
        bvh_scale=args.bvh_scale,
        requery_every=args.requery_every,
        pose_weight=args.pose_weight,
        output_fps=fps,
        advance_best_frame=True,
        continuity_ratio=args.continuity_ratio,
        ignore_surrounding_frames=args.ignore_surrounding_frames,
        use_cache=not args.no_cache,
        cache_dir=args.cache_dir,
        verbose=show,
    )

    id_to_index = {aid: i for i, aid in enumerate(agent_ids_all)}

    all_agent_frames: list[tuple[int, list[VisualFrame]]] = []
    edges: list[tuple[int, int]] | None = None
    for aid in agent_ids:
        start_xy = positions[id_to_index[aid], 0]  # world (x, y_csv) start
        world_offset = np.array([float(start_xy[0]), 0.0, float(start_xy[1])], dtype=np.float64)

        frames, motion_dict = rollout_agent(
            controller=controller,
            csv_path=args.csv,
            agent_id=aid,
            fps=fps,
            horizons_s=horizons_s,
            trajectory_scale=args.trajectory_scale,
            world_offset=world_offset,
            blend_frames=args.blend_frames,
            bvh_scale=args.bvh_scale,
            show_progress=show,
        )
        all_agent_frames.append((aid, frames))
        if edges is None:
            edges = skeleton_edges(controller.matcher)

        if not args.skip_bvh:
            bvh_path = args.bvh_dir / f"agent{aid}.bvh"
            write_bvh(motion_dict, bvh_path)
            if show:
                print(f"  wrote {bvh_path}  ({motion_dict['frame_count']} frames @ {fps:g} fps)", flush=True)

    if args.skip_render:
        return

    assert edges is not None
    render_3d(
        grid=grid,
        agents=all_agent_frames,
        edges=edges,
        output=args.output,
        fps=fps,
        world_size=args.world_size,
        wall_height=args.wall_height,
        show_progress=show,
    )
    if show:
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
