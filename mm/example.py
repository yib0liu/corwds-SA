from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from motionmatching_py import load_controller


def make_forward_query(speed: float) -> tuple[np.ndarray, np.ndarray]:
    """Three future samples in Unity ground-plane coordinates: [local_x, local_z]."""
    horizons = np.array([1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)
    positions = np.column_stack([
        np.zeros_like(horizons),
        float(speed) * horizons,
    ])
    directions = np.tile(np.array([0.0, 1.0], dtype=np.float64), (len(horizons), 1))
    return positions, directions


def main() -> None:
    parser = argparse.ArgumentParser(description="Small integration example for motionmatching_py.")
    parser.add_argument("repo_root", type=Path, help="Path to MotionMatching-main")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--bvh-scale", type=float, default=0.01)
    parser.add_argument(
        "--speed",
        type=float,
        default=0.65,
        help="Forward distance per second in the same units as the scaled BVH.",
    )
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    controller = load_controller(
        args.repo_root,
        bvh_scale=args.bvh_scale,
        output_fps=args.fps,
        use_cache=not args.no_cache,
        verbose=not args.no_cache,
    )
    controller.reset(0)

    for step_idx in range(args.steps):
        trajectory_positions, trajectory_directions = make_forward_query(args.speed)
        out = controller.step(trajectory_positions, trajectory_directions)
        pose = out.result
        root = pose.root_position
        print(
            f"step={step_idx:02d} playback={out.playback_frame:05d} "
            f"requery={out.requery!s:<5} cost={out.search_cost:8.4f} "
            f"root=({root[0]: .3f}, {root[1]: .3f}, {root[2]: .3f})"
        )


if __name__ == "__main__":
    main()
