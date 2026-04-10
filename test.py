from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from motionmatching_py.core import MotionMatchingController


def make_forward_query(dt, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Generate a simple time-dependent local forward query.

    These are future displacements in the character-local frame, not world positions.
    We ramp from standstill into a cruising speed so the query changes over time
    instead of asking for the exact same canned forward walk every step.
    """
    t = float(dt)

    # Approximate 20/40/60-frame future samples.
    horizons = np.array([1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)

    # Ramp into a steady forward speed.
    t_ramp = 1.5
    cruise_speed = 64.0 * float(scale)
    accel = cruise_speed / t_ramp

    if t < t_ramp:
        v_now = accel * t
        positions_z = v_now * horizons + 0.5 * accel * horizons * horizons
    else:
        positions_z = cruise_speed * horizons

    # Tiny lateral sway so the query evolves over time without changing motion class.
    sway_amp = 1.5 * float(scale)
    positions_x = sway_amp * np.sin(2.0 * np.pi * 0.5 * (t + horizons))

    positions = np.column_stack([positions_x, positions_z]).astype(np.float64)

    # Use local trajectory tangents as directions.
    vel_x = sway_amp * 2.0 * np.pi * 0.5 * np.cos(2.0 * np.pi * 0.5 * (t + horizons))
    if t < t_ramp:
        vel_z = np.full_like(horizons, v_now + accel * horizons)
    else:
        vel_z = np.full_like(horizons, cruise_speed)

    directions = np.column_stack([vel_x, vel_z]).astype(np.float64)
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    return positions, directions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_root", type=Path)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--bvh-scale", type=float, default=1.0)
    parser.add_argument("--requery-every", type=int, default=10)
    parser.add_argument("--pose-weight", type=float, default=1.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--continuity-ratio", type=float, default=1.15)
    parser.add_argument("--ignore-surrounding-frames", type=int, default=20)
    args = parser.parse_args()

    controller = MotionMatchingController.from_unity_repo(
        args.repo_root,
        bvh_scale=args.bvh_scale,
        requery_every=args.requery_every,
        pose_weight=args.pose_weight,
        output_fps=args.fps,
        advance_best_frame=True,
        continuity_ratio=args.continuity_ratio,
        ignore_surrounding_frames=args.ignore_surrounding_frames,
    )
    controller.reset(0)

    prev_playback = None

    for step_idx in range(args.steps):
        query_positions, query_directions = make_forward_query(step_idx / args.fps, scale=args.scale)
        out = controller.step(query_positions, query_directions)
        pose = out.result
        root = pose.root_position
        delta = 0 if prev_playback is None else (out.playback_frame - prev_playback)
        print(
            f"step={step_idx:02d} "
            f"requery={out.requery} "
            f"matched={out.matched_frame:5d} "
            f"playback={out.playback_frame:5d} "
            f"dplay={delta:3d} "
            f"cost={out.search_cost:9.6f} "
            f"anim_root=({root[0]:8.4f}, {root[1]:8.4f}, {root[2]:8.4f})"
        )
        prev_playback = out.playback_frame


if __name__ == "__main__":
    main()
