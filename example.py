from pathlib import Path
import sys
import numpy as np

from motionmatching_py import MotionMatcher

if len(sys.argv) != 2:
    print("Usage: python example.py /path/to/MotionMatching-main")
    raise SystemExit(1)

repo_root = Path(sys.argv[1])
matcher = MotionMatcher.from_unity_repo(repo_root)

trajectory_positions = np.array([
    [0.0, 0.25],
    [0.0, 0.50],
    [0.0, 0.75],
], dtype=np.float64)
trajectory_directions = np.array([
    [0.0, 1.0],
    [0.0, 1.0],
    [0.0, 1.0],
], dtype=np.float64)

result = matcher.step(trajectory_positions, trajectory_directions)
print("frame:", result.frame_index)
print("cost:", result.cost)
print("root_position:", result.root_position)
print("world_positions shape:", result.world_positions.shape)
print("joint_local_rotations:", result.joint_local_rotations)
