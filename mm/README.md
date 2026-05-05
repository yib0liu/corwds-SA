# motionmatching_py

Small Python port of the core runtime ideas from the Unity repo at `JLPM22/MotionMatching`.

It currently:
- parses the sample BVH animation, `jl_motionMatching_hd.txt`
- parses the sample Unity `JLData.asset` and animation tags
- builds a simulation-bone-based pose database
- extracts and normalizes trajectory + pose features
- runs a NumPy nearest-neighbor motion-matching query
- returns matched root transforms, local joint transforms, and world joint transforms

It does not yet implement Unity database binaries, custom feature extractors, inertialization, foot locking, KD-tree acceleration, or full parity with the Unity package.

## Quick integration

Use `MotionMatchingController` when you want a stateful rollout. It handles periodic re-querying and advances through the matched animation between searches.

```python
import numpy as np
from motionmatching_py import load_controller

controller = load_controller(
    "MotionMatching-main",
    bvh_scale=0.01,
    output_fps=30.0,
    use_cache=True,
)
controller.reset(0)

# Future trajectory samples in Unity ground-plane coordinates: [local_x, local_z].
trajectory_positions = np.array([
    [0.0, 0.20],
    [0.0, 0.45],
    [0.0, 0.65],
], dtype=np.float64)
trajectory_directions = np.array([
    [0.0, 1.0],
    [0.0, 1.0],
    [0.0, 1.0],
], dtype=np.float64)

out = controller.step(trajectory_positions, trajectory_directions)
pose = out.result

print(out.playback_frame, out.requery, out.search_cost)
print(pose.root_position)
print(pose.root_rotation)
print(pose.joint_local_positions.shape)
print(pose.joint_local_rotations.shape)
print(pose.world_positions.shape)
```

Run the included example:

```bash
python example.py MotionMatching-main --steps 12 --bvh-scale 0.01
```

## Units And Axes

The code uses Unity axes internally:
- `x` is character right
- `y` is up
- `z` is forward

For trajectory queries, pass either:
- `[K, 2]` arrays for ground-plane `[x, z]` samples
- `[K, 3]` arrays for full `[x, y, z]` samples

The query distances must use the same units as the loaded BVH. With `bvh_scale=0.01`, the BVH is scaled down by 100x, so a forward query of `0.65` means `0.65` scaled output units. With `bvh_scale=1.0`, use the raw BVH units instead.

The sample Unity config currently uses three future trajectory samples. You can inspect this after loading:

```python
matcher = controller.matcher
print(matcher.trajectory_position_count)
print(matcher.trajectory_direction_count)
```

## Stateless Search

Use `MotionMatcher` directly when you want independent queries for evaluation or research sweeps. `search(...)` preserves the matcher's current frame; `step(...)` mutates it.

```python
import numpy as np
from motionmatching_py import load_matcher

matcher = load_matcher("MotionMatching-main", bvh_scale=0.01, use_cache=True)

result = matcher.search(
    trajectory_positions=np.array([[0.0, 0.20], [0.0, 0.45], [0.0, 0.65]]),
    trajectory_directions=np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]),
    current_frame=0,
)
print(result.frame_index, result.cost)
```

For batches, pass `[B, K, 2]` or `[B, K, 3]` arrays:

```python
results = matcher.search_many(batch_positions, batch_directions, current_frames=0)
```

This batch helper loops in Python for now. It is meant as a clean API for experiments, not as a fully optimized search backend.

## Caching

`load_controller(...)` and `load_matcher(...)` use the matcher cache by default. The cache is stored under `.cache/motionmatching_py/` unless you pass `cache_dir=...`. It is invalidated when the Unity assets, BVH file, `bvh_scale`, or relevant Python source files change.

Direct calls to `MotionMatcher.from_unity_repo(...)` and `MotionMatchingController.from_unity_repo(...)` keep `use_cache=False` by default, so library callers can choose their own cache policy explicitly.

## Visualization

Use the stick visualizer to sanity-check a rollout:

```bash
python animate_sticks.py MotionMatching-main --frames 300 --mode s --bvh-scale 0.01 --follow-camera
```

It writes `mm_sticks.mp4` by default. Use `--output something.gif` only if you specifically need a GIF; GIF output is much slower and larger.

## Blender Export

Export a motion-matched rollout to a JSON file Blender can read:

```bash
python export_blender_motion.py MotionMatching-main --output mm_blender_motion.motion.json --frames 300 --mode s --bvh-scale 0.01
```

## New Visualization (Blender)
Convert the exported motion JSON to BVH:

```bash
python json_to_bvh.py --input mm_blender_motion.motion.json --output out.bvh
```

Then retarget in Blender with the Rokoko add-on:

1. Install and enable the Rokoko Retargeting add-on.
2. Import `out.bvh` into Blender.
3. Open the Rokoko retargeting panel and set the BVH armature as source.
4. Set your Mixamo character armature (.fbx) as target.
5. Run retargeting and preview the animation.





## Old Visualization (ignored)
The exporter uses `--blend-frames 4` by default, matching the stick visualizer. Use `--blend-frames 0` for raw switches or `--blend-frames 5` if you want a slightly longer transition.

Then apply it inside Blender to one armature whose pose bones match the BVH/Unity skeleton names:

```bash
blender your_scene.blend --python blender_apply_motion.py -- mm_blender_motion.motion.json --armature Armature
```

Or, from Blender's Python console/Text Editor, select the armature and run:

```python
import sys
sys.path.append("/Users/teseo/Downloads/motionmatching_py")
import blender_apply_motion
blender_apply_motion.apply_selected_motion("/path/to/mm_blender_motion.motion.json")
```

For the bundled `Joe.fbx` character, use the Mixamo/Joe bone-name map:

```python
import importlib
import blender_apply_motion
importlib.reload(blender_apply_motion)

blender_apply_motion.apply_selected_motion(
    "/path/to/mm_blender_motion.motion.json",
    bone_map_preset="mixamo",
    no_root_bone_rotation=True,
)
```

For a crowd, place/load the armatures in Blender and bind each character to one motion file:

```bash
blender crowd.blend --python blender_apply_motion.py -- \
  --bone-map mixamo \
  --no-root-bone-rotation \
  --bind Character_001=agent_001.motion.json \
  --bind Character_002=agent_002.motion.json \
  --bind Character_003=agent_003.motion.json
```

`blender_apply_motion.py` uses `--root-mode relative` by default, so frame 0 stays on each character's current Blender placement and the exported root-motion delta plays from there. Use `--root-mode absolute` if the exported JSON already contains final scene coordinates from your Python crowd simulation.

The exporter writes Unity-axis data and quaternions in `[x, y, z, w]` order. `blender_apply_motion.py` converts Unity `Y`-up, `Z`-forward data into Blender `Z`-up coordinates by default. Use `--axis-mode raw` if your armature is already set up in the exported Unity coordinate system.

The exported animation treats the internal simulation bone as the armature object transform. The visible pose-bone animation starts at the BVH root bone, usually `Hips`. This works best when the Blender armature comes from the same skeleton/rest pose. For a different character rig, use the exported `bone_world_positions` and `bone_world_rotations_xyzw` fields as retargeting source data rather than expecting direct bone-name application to be perfect.

# MM with trajectory input
```
python animate_traj.py MotionMatching-main   --csv ../trajopt/files/trajectory.csv   --agent-id 0   --output mm_traj_agent0.mp4 --fps 60  --top-camera
```

2D plot trajectory:
```
python animate_csv_trajectory.py   --plot-only   --csv ../trajopt/files/trajectory.csv   --agent-id 0
```

multi agents:
```
python animate_traj_multi.py MotionMatching-main \
  --multi \
  --csv ../world/logs/run_20260505_005708/trajectory.csv \
  --input-fps 60 \
  --output files/mm_all_agents.mp4
```