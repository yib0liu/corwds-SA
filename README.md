# motionmatching_py

Small Python port of the core runtime ideas from the Unity repo at `JLPM22/MotionMatching`.

What it does:
- parses the sample BVH animation (`jl_motionMatching_hd.txt`)
- parses the sample Unity `JLData.asset`
- extracts a simulation-bone-based pose database
- extracts and normalizes trajectory + pose features
- runs a simple nearest-neighbor motion-matching query in NumPy
- returns the matched pose, root transform, and global joint positions

What it does **not** do yet:
- Unity serialization / database binaries
- custom feature extractors
- inertialization, foot locking, KD-tree / BVH acceleration
- full parity with the Unity package

## Quick use

```python
from motionmatching_py import MotionMatcher

matcher = MotionMatcher.from_unity_repo('/path/to/MotionMatching-main')

# 3 future samples, because the sample MMData uses 20, 40, 60 frames.
traj_positions = [
    [0.0, 0.4],
    [0.0, 0.8],
    [0.0, 1.2],
]
traj_directions = [
    [0.0, 1.0],
    [0.0, 1.0],
    [0.0, 1.0],
]

result = matcher.step(traj_positions, traj_directions)
print(result.frame_index)
print(result.root_position)
print(result.world_positions.shape)
```
