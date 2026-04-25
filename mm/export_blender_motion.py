from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from motionmatching_py import load_controller
from motionmatching_py.core import MotionMatcher
from motionmatching_py.math3d import quat_inverse, quat_mul, quat_rotate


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


def compose_pose_world(
    matcher: MotionMatcher,
    local_positions: np.ndarray,
    local_rotations: np.ndarray,
    root_position: np.ndarray,
    root_rotation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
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
    return world_positions, world_rotations


def _fix_quaternion_continuity(quats: np.ndarray) -> np.ndarray:
    out = np.asarray(quats, dtype=np.float64).copy()
    if out.ndim == 2:
        for frame_idx in range(1, out.shape[0]):
            if float(np.dot(out[frame_idx - 1], out[frame_idx])) < 0.0:
                out[frame_idx] *= -1.0
        return out
    if out.ndim == 3:
        for bone_idx in range(out.shape[1]):
            out[:, bone_idx] = _fix_quaternion_continuity(out[:, bone_idx])
        return out
    raise ValueError(f"Expected quaternion array with 2 or 3 dimensions, got {out.shape}")


def quat_nlerp(start: np.ndarray, end: np.ndarray, alpha: float) -> np.ndarray:
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    dots = np.sum(start * end, axis=-1, keepdims=True)
    end = np.where(dots < 0.0, -end, end)
    out = (1.0 - float(alpha)) * start + float(alpha) * end
    norms = np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)
    return out / norms


def build_motion_json_dict(
    matcher: MotionMatcher,
    *,
    fps: float,
    frame_count: int,
    mode: str,
    bvh_scale: float,
    blend_frames: int,
    root_positions: list[np.ndarray] | np.ndarray,
    root_rotations: list[np.ndarray] | np.ndarray,
    bone_local_positions: list[np.ndarray] | np.ndarray,
    bone_local_rotations: list[np.ndarray] | np.ndarray,
    bone_world_positions: list[np.ndarray] | np.ndarray,
    bone_world_rotations: list[np.ndarray] | np.ndarray,
    playback_frames: list[int],
    matched_frames: list[int],
    requery_flags: list[bool],
    search_costs: list[float],
) -> dict:
    root_rotations_arr = _fix_quaternion_continuity(np.asarray(root_rotations, dtype=np.float64))
    bone_local_rotations_arr = _fix_quaternion_continuity(np.asarray(bone_local_rotations, dtype=np.float64))
    bone_world_rotations_arr = _fix_quaternion_continuity(np.asarray(bone_world_rotations, dtype=np.float64))
    return {
        "format": "motionmatching_py.blender_motion",
        "version": 1,
        "fps": float(fps),
        "frame_count": int(frame_count),
        "mode": mode,
        "bvh_scale": float(bvh_scale),
        "blend_frames": int(blend_frames),
        "coordinate_system": "unity_y_up_z_forward",
        "quaternion_order": "xyzw",
        "root_transform_note": (
            "root_positions/root_rotations are the continuous simulation-root transform. "
            "bone arrays omit the simulation bone and start at the BVH root bone."
        ),
        "bone_names": [joint.name for joint in matcher.animation.joints],
        "parent_indices": [-1 if joint.index == 0 else int(joint.parent_index) for joint in matcher.animation.joints],
        "rest_offsets": [joint.local_offset.tolist() for joint in matcher.animation.joints],
        "root_positions": np.asarray(root_positions, dtype=np.float64).tolist(),
        "root_rotations_xyzw": root_rotations_arr.tolist(),
        "bone_local_positions": np.asarray(bone_local_positions, dtype=np.float64).tolist(),
        "bone_local_rotations_xyzw": bone_local_rotations_arr.tolist(),
        "bone_world_positions": np.asarray(bone_world_positions, dtype=np.float64).tolist(),
        "bone_world_rotations_xyzw": bone_world_rotations_arr.tolist(),
        "playback_frames": [int(v) for v in playback_frames],
        "matched_frames": [int(v) for v in matched_frames],
        "requery_flags": [bool(v) for v in requery_flags],
        "search_costs": [float(v) for v in search_costs],
    }


def build_motion_export(args: argparse.Namespace) -> dict:
    if int(args.frames) <= 0:
        raise ValueError("--frames must be greater than zero")
    if int(args.blend_frames) < 0:
        raise ValueError("--blend-frames must be zero or greater")

    if not args.no_progress:
        print("loading motion matching database...", flush=True)
    controller = load_controller(
        args.repo_root,
        bvh_scale=args.bvh_scale,
        requery_every=args.requery_every,
        pose_weight=args.pose_weight,
        output_fps=args.fps,
        advance_best_frame=True,
        continuity_ratio=args.continuity_ratio,
        ignore_surrounding_frames=args.ignore_surrounding_frames,
        use_cache=not args.no_cache,
        cache_dir=args.cache_dir,
        verbose=not args.no_progress and not args.no_cache,
    )
    controller.reset(0)
    matcher = controller.matcher

    identity_rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    origin_anim_position = np.zeros(3, dtype=np.float64)
    origin_anim_rotation = identity_rot.copy()
    origin_world_position = np.zeros(3, dtype=np.float64)
    origin_world_rotation = identity_rot.copy()
    previous_root_position = np.zeros(3, dtype=np.float64)
    previous_root_rotation = identity_rot.copy()
    previous_bone_local_positions: np.ndarray | None = None
    previous_bone_local_rotations: np.ndarray | None = None
    blend_start_step = -1
    blend_start_root_position: np.ndarray | None = None
    blend_start_root_rotation: np.ndarray | None = None
    blend_start_bone_local_positions: np.ndarray | None = None
    blend_start_bone_local_rotations: np.ndarray | None = None

    root_positions = []
    root_rotations = []
    bone_local_positions = []
    bone_local_rotations = []
    bone_world_positions = []
    bone_world_rotations = []
    playback_frames = []
    matched_frames = []
    requery_flags = []
    search_costs = []

    query_scale = args.scale * args.bvh_scale
    for step_idx in range(int(args.frames)):
        if not args.no_progress and step_idx % max(1, int(args.frames) // 20) == 0:
            print(f"exporting {step_idx}/{args.frames}", flush=True)

        query_positions, query_directions = make_query(step_idx / args.fps, mode=args.mode, scale=query_scale)
        out = controller.step(query_positions, query_directions)
        pose = out.result

        if out.requery or step_idx == 0:
            origin_frame = max(0, out.matched_frame - controller.db_frame_step)
            origin_pose = matcher.get_pose_result(origin_frame)
            origin_anim_position = origin_pose.root_position.copy()
            origin_anim_rotation = origin_pose.root_rotation.copy()
            origin_world_position = previous_root_position.copy()
            origin_world_rotation = previous_root_rotation.copy()
            if previous_bone_local_positions is not None and args.blend_frames > 0:
                blend_start_step = step_idx
                blend_start_root_position = previous_root_position.copy()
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

        if (
            blend_start_root_position is not None
            and blend_start_root_rotation is not None
            and blend_start_bone_local_positions is not None
            and blend_start_bone_local_rotations is not None
        ):
            blend_age = step_idx - blend_start_step
            if blend_age < args.blend_frames:
                alpha = float(blend_age + 1) / float(args.blend_frames + 1)
                root_position = (1.0 - alpha) * blend_start_root_position + alpha * root_position
                root_rotation = quat_nlerp(blend_start_root_rotation, root_rotation, alpha)
                bone_positions = (1.0 - alpha) * blend_start_bone_local_positions + alpha * bone_positions
                bone_rotations = quat_nlerp(blend_start_bone_local_rotations, bone_rotations, alpha)
            else:
                blend_start_root_position = None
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

        root_positions.append(root_position)
        root_rotations.append(root_rotation)
        bone_local_positions.append(bone_positions)
        bone_local_rotations.append(bone_rotations)
        bone_world_positions.append(world_positions[1:])
        bone_world_rotations.append(world_rotations[1:])
        playback_frames.append(int(out.playback_frame))
        matched_frames.append(int(out.matched_frame))
        requery_flags.append(bool(out.requery))
        search_costs.append(float(out.search_cost))

        previous_root_position = root_position
        previous_root_rotation = root_rotation
        previous_bone_local_positions = bone_positions
        previous_bone_local_rotations = bone_rotations

    if not args.no_progress:
        print(f"exporting {args.frames}/{args.frames}", flush=True)

    return build_motion_json_dict(
        matcher,
        fps=args.fps,
        frame_count=int(args.frames),
        mode=args.mode,
        bvh_scale=args.bvh_scale,
        blend_frames=args.blend_frames,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a motion-matched rollout for Blender.")
    parser.add_argument("repo_root", type=Path, help="Path to MotionMatching-main")
    parser.add_argument("--output", type=Path, default=Path("mm_blender_motion.motion.json"))
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--mode", choices=["forward", "left", "right", "s", "idle"], default="s")
    parser.add_argument("--scale", type=float, default=1.0, help="Multiplier for query speed/size")
    parser.add_argument("--bvh-scale", type=float, default=0.01, help="Use 1.0 for raw BVH units")
    parser.add_argument("--requery-every", type=int, default=10)
    parser.add_argument("--pose-weight", type=float, default=1.0)
    parser.add_argument("--continuity-ratio", type=float, default=1.15)
    parser.add_argument("--ignore-surrounding-frames", type=int, default=20)
    parser.add_argument("--blend-frames", type=int, default=4, help="Pose blend after re-query; use 0 for raw switches")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--no-cache", action="store_true", help="Disable the matcher database cache")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Directory for matcher cache files")
    parser.add_argument("--pretty", action="store_true", help="Write indented JSON")
    args = parser.parse_args()

    data = build_motion_export(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        if args.pretty:
            json.dump(data, f, indent=2)
        else:
            json.dump(data, f, separators=(",", ":"))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
