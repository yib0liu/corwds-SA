from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import bpy
    from mathutils import Matrix, Quaternion, Vector
except ImportError:
    bpy = None
    Matrix = None
    Quaternion = None
    Vector = None


_MIXAMO_BONE_MAP = {
    "Hips": "Hips",
    "Chest": "Spine",
    "Chest2": "Spine1",
    "Chest3": "Spine2",
    "Neck": "Neck",
    "Head": "Head",
    "RightCollar": "RightShoulder",
    "RightShoulder": "RightArm",
    "RightElbow": "RightForeArm",
    "RightWrist": "RightHand",
    "LeftCollar": "LeftShoulder",
    "LeftShoulder": "LeftArm",
    "LeftElbow": "LeftForeArm",
    "LeftWrist": "LeftHand",
    "RightHip": "RightUpLeg",
    "RightKnee": "RightLeg",
    "RightAnkle": "RightFoot",
    "RightToe": "RightToeBase",
    "LeftHip": "LeftUpLeg",
    "LeftKnee": "LeftLeg",
    "LeftAnkle": "LeftFoot",
    "LeftToe": "LeftToeBase",
}


def _blender_argv() -> list[str]:
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1:]
    return []


def _unity_to_blender_matrix() -> Matrix:
    return Matrix((
        (1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        (0.0, 1.0, 0.0),
    ))


def _convert_vec(value: list[float], axis_mode: str, scale: float) -> Vector:
    vec = Vector((float(value[0]), float(value[1]), float(value[2])))
    if axis_mode == "unity-to-blender":
        vec = _unity_to_blender_matrix() @ vec
    return vec * float(scale)


def _convert_quat_xyzw(value: list[float], axis_mode: str) -> Quaternion:
    quat = Quaternion((float(value[3]), float(value[0]), float(value[1]), float(value[2])))
    quat.normalize()
    if axis_mode == "raw":
        return quat
    matrix = _unity_to_blender_matrix()
    converted = matrix @ quat.to_matrix() @ matrix.transposed()
    out = converted.to_quaternion()
    out.normalize()
    return out


def _root_motion_matrix(position: list[float], rotation_xyzw: list[float], axis_mode: str, scale: float) -> Matrix:
    location = _convert_vec(position, axis_mode, scale)
    rotation = _convert_quat_xyzw(rotation_xyzw, axis_mode)
    return Matrix.Translation(location) @ rotation.to_matrix().to_4x4()


def _name_variants(name: str) -> set[str]:
    variants = {name}
    variants.add(name.split(":")[-1])
    variants.add(name.split("/")[-1])
    variants.add(name.replace("mixamorig:", ""))
    variants.add(name.replace("mixamorig_", ""))
    return {variant.lower() for variant in variants}


def _find_bone_by_name_or_variant(exact: dict[str, object], variant_map: dict[str, list[object]], name: str):
    bone = exact.get(name)
    if bone is not None:
        return bone
    for variant in _name_variants(name):
        matches = variant_map.get(variant, [])
        if len(matches) == 1:
            return matches[0]
    return None


def _find_armature(name: str | None):
    if name:
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise ValueError(f"No Blender object named {name!r}")
        if obj.type != "ARMATURE":
            raise ValueError(f"Object {name!r} is {obj.type}, not ARMATURE")
        return obj

    active = bpy.context.view_layer.objects.active
    if active is not None and active.type == "ARMATURE":
        return active

    selected = [obj for obj in bpy.context.selected_objects if obj.type == "ARMATURE"]
    if len(selected) == 1:
        return selected[0]

    armatures = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    if len(armatures) == 1:
        return armatures[0]

    raise ValueError("Select one armature or pass --armature ARMATURE_OBJECT_NAME")


def _detect_bone_map_preset(armature, requested: str) -> str:
    if requested != "auto":
        return requested
    variants = set()
    for bone in armature.pose.bones:
        variants.update(_name_variants(bone.name))
    has_mixamo_spine = {"spine", "spine1", "spine2"}.issubset(variants)
    has_mixamo_limbs = {"leftarm", "leftupleg", "rightarm", "rightupleg"}.issubset(variants)
    has_bvh_chest_chain = {"chest", "chest2", "chest3", "chest4"}.issubset(variants)
    if has_mixamo_spine and has_mixamo_limbs and not has_bvh_chest_chain:
        return "mixamo"
    return "direct"


def _build_bone_map(
    armature,
    source_names: list[str],
    name_prefix: str,
    bone_map_preset: str,
) -> tuple[dict[str, object], list[str], str]:
    preset = _detect_bone_map_preset(armature, bone_map_preset)
    exact = {bone.name: bone for bone in armature.pose.bones}
    variant_map: dict[str, list[object]] = {}
    for bone in armature.pose.bones:
        for variant in _name_variants(bone.name):
            variant_map.setdefault(variant, []).append(bone)

    bone_map = {}
    missing = []
    for source_name in source_names:
        target_name = _MIXAMO_BONE_MAP.get(source_name) if preset in {"mixamo", "joe"} else None
        candidates = []
        if target_name:
            candidates.append(f"{name_prefix}{target_name}" if name_prefix else target_name)
        candidates.append(f"{name_prefix}{source_name}" if name_prefix else source_name)

        bone = None
        for candidate in candidates:
            bone = _find_bone_by_name_or_variant(exact, variant_map, candidate)
            if bone is not None:
                break

        if bone is None:
            if target_name:
                bone = _find_bone_by_name_or_variant(exact, variant_map, target_name)
            if bone is None:
                bone = _find_bone_by_name_or_variant(exact, variant_map, source_name)
        if bone is None:
            missing.append(source_name)
        else:
            bone_map[source_name] = bone
    return bone_map, missing, preset


def _load_motion_data(motion_file: str | Path) -> dict:
    with Path(motion_file).open("r", encoding="utf-8") as f:
        data = json.load(f)

    if data.get("format") != "motionmatching_py.blender_motion":
        raise ValueError(f"Unexpected motion format: {data.get('format')!r}")
    return data


def apply_motion_file(
    motion_file: str | Path,
    armature_name: str | None = None,
    *,
    action_name: str | None = None,
    start_frame: int = 1,
    scale: float = 1.0,
    axis_mode: str = "unity-to-blender",
    name_prefix: str = "",
    bone_map_preset: str = "auto",
    bone_map: str | None = None,
    root_mode: str = "relative",
    no_root_bone_location: bool = False,
    no_root_bone_rotation: bool = False,
) -> None:
    """Apply one exported motion file to one Blender armature.

    `root_mode="relative"` preserves the armature object's current scene
    placement and plays the exported root motion from there. `absolute` uses
    the exported root position/rotation as scene coordinates.
    """
    if bone_map is not None:
        bone_map_preset = bone_map
    data = _load_motion_data(motion_file)
    armature = _find_armature(armature_name)
    _apply_motion_data(
        data,
        armature,
        motion_label=Path(motion_file).stem,
        action_name=action_name,
        start_frame=start_frame,
        scale=scale,
        axis_mode=axis_mode,
        name_prefix=name_prefix,
        bone_map_preset=bone_map_preset,
        root_mode=root_mode,
        no_root_bone_location=no_root_bone_location,
        no_root_bone_rotation=no_root_bone_rotation,
    )


def apply_selected_motion(motion_file: str | Path, **kwargs) -> None:
    """Apply one motion file to the active or single selected Blender armature."""
    apply_motion_file(motion_file, None, **kwargs)


def _apply_motion_data(
    data: dict,
    armature,
    *,
    motion_label: str,
    action_name: str | None,
    start_frame: int,
    scale: float,
    axis_mode: str,
    name_prefix: str,
    bone_map_preset: str,
    root_mode: str,
    no_root_bone_location: bool,
    no_root_bone_rotation: bool,
) -> None:
    if root_mode not in {"relative", "absolute"}:
        raise ValueError(f"Unsupported root_mode {root_mode!r}")
    if bone_map_preset not in {"auto", "direct", "mixamo", "joe"}:
        raise ValueError(f"Unsupported bone_map_preset {bone_map_preset!r}")

    bone_names = list(data["bone_names"])
    bone_map, missing, resolved_preset = _build_bone_map(armature, bone_names, name_prefix, bone_map_preset)

    if missing:
        preview = ", ".join(missing[:10])
        more = "" if len(missing) <= 10 else f", ... +{len(missing) - 10} more"
        print(f"Warning: {len(missing)} exported bones were not found on the armature: {preview}{more}")

    bpy.context.view_layer.objects.active = armature
    armature.select_set(True)
    armature.rotation_mode = "QUATERNION"
    armature.animation_data_create()
    action_name = action_name or f"{armature.name}_{motion_label}_action"
    armature.animation_data.action = bpy.data.actions.new(action_name)
    base_matrix = armature.matrix_world.copy()

    scene = bpy.context.scene
    frame_count = int(data["frame_count"])
    fps = int(round(float(data["fps"])))
    scene.render.fps = fps
    scene.frame_start = min(scene.frame_start, int(start_frame))
    scene.frame_end = max(scene.frame_end, int(start_frame) + frame_count - 1)

    root_positions = data["root_positions"]
    root_rotations = data["root_rotations_xyzw"]
    local_positions = data["bone_local_positions"]
    local_rotations = data["bone_local_rotations_xyzw"]
    initial_root_inverse = _root_motion_matrix(root_positions[0], root_rotations[0], axis_mode, scale).inverted()

    for bone in bone_map.values():
        bone.rotation_mode = "QUATERNION"

    for frame_idx in range(frame_count):
        frame_number = int(start_frame) + frame_idx
        scene.frame_set(frame_number)

        root_matrix = _root_motion_matrix(root_positions[frame_idx], root_rotations[frame_idx], axis_mode, scale)
        if root_mode == "relative":
            armature.matrix_world = base_matrix @ (initial_root_inverse @ root_matrix)
        else:
            armature.location = root_matrix.to_translation()
            armature.rotation_quaternion = root_matrix.to_quaternion()
        armature.keyframe_insert(data_path="location", frame=frame_number)
        armature.keyframe_insert(data_path="rotation_quaternion", frame=frame_number)

        frame_positions = local_positions[frame_idx]
        frame_rotations = local_rotations[frame_idx]
        for bone_idx, source_name in enumerate(bone_names):
            bone = bone_map.get(source_name)
            if bone is None:
                continue
            if bone_idx != 0 or not no_root_bone_rotation:
                bone.rotation_quaternion = _convert_quat_xyzw(frame_rotations[bone_idx], axis_mode)
                bone.keyframe_insert(data_path="rotation_quaternion", frame=frame_number)
            if bone_idx == 0 and not no_root_bone_location:
                bone.location = _convert_vec(frame_positions[bone_idx], axis_mode, scale)
                bone.keyframe_insert(data_path="location", frame=frame_number)

    scene.frame_set(int(start_frame))
    print(
        f"Applied {frame_count} frames to {armature.name!r}; "
        f"matched {len(bone_map)}/{len(bone_names)} exported bones with {resolved_preset!r} bone map."
    )


def _parse_bindings(args: argparse.Namespace) -> list[tuple[str | None, Path]]:
    bindings: list[tuple[str | None, Path]] = []
    for spec in args.bind:
        if "=" not in spec:
            raise ValueError(f"Expected --bind ARMATURE=motion.json, got {spec!r}")
        armature_name, motion_file = spec.split("=", 1)
        armature_name = armature_name.strip()
        motion_file = motion_file.strip()
        if not armature_name or not motion_file:
            raise ValueError(f"Expected --bind ARMATURE=motion.json, got {spec!r}")
        bindings.append((armature_name, Path(motion_file)))

    if args.motion_file is not None:
        bindings.append((args.armature, Path(args.motion_file)))

    if not bindings:
        raise ValueError("Pass a motion file, or one or more --bind ARMATURE=motion.json pairs")
    return bindings


def _apply_motion(args: argparse.Namespace) -> None:
    bindings = _parse_bindings(args)
    if len(bindings) > 1 and args.armature:
        raise ValueError("--armature is only valid with the positional single-motion form")

    for armature_name, motion_file in bindings:
        apply_motion_file(
            motion_file,
            armature_name,
            action_name=args.action_name if len(bindings) == 1 else None,
            start_frame=args.start_frame,
            scale=args.scale,
            axis_mode=args.axis_mode,
            name_prefix=args.name_prefix,
            bone_map_preset=args.bone_map,
            root_mode=args.root_mode,
            no_root_bone_location=args.no_root_bone_location,
            no_root_bone_rotation=args.no_root_bone_rotation,
        )

    if args.output_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(args.output_blend)))
        print(f"Saved {args.output_blend}")


def main() -> None:
    if bpy is None:
        raise SystemExit("This script must be run inside Blender with --python.")

    parser = argparse.ArgumentParser(description="Apply motionmatching_py JSON exports to Blender armatures.")
    parser.add_argument("motion_file", nargs="?", type=Path)
    parser.add_argument("--armature", default=None, help="Armature object name. Defaults to the active/selected armature.")
    parser.add_argument(
        "--bind",
        action="append",
        default=[],
        metavar="ARMATURE=MOTION_JSON",
        help="Apply a motion JSON to a named armature. Repeat for crowds.",
    )
    parser.add_argument("--action-name", default=None)
    parser.add_argument("--start-frame", type=int, default=1)
    parser.add_argument("--scale", type=float, default=1.0, help="Extra Blender-side scale multiplier for positions")
    parser.add_argument("--axis-mode", choices=["unity-to-blender", "raw"], default="unity-to-blender")
    parser.add_argument(
        "--bone-map",
        choices=["auto", "direct", "mixamo", "joe"],
        default="auto",
        help="Bone-name retargeting preset. auto detects the Joe/Mixamo FBX rig.",
    )
    parser.add_argument(
        "--root-mode",
        choices=["relative", "absolute"],
        default="relative",
        help="relative keeps each armature's current placement; absolute uses exported scene coordinates",
    )
    parser.add_argument("--name-prefix", default="", help="Prefix to add when matching exported bone names")
    parser.add_argument("--no-root-bone-location", action="store_true", help="Do not key the exported Hips/root bone location")
    parser.add_argument("--no-root-bone-rotation", action="store_true", help="Do not key the exported Hips/root bone rotation")
    parser.add_argument("--output-blend", type=Path, default=None, help="Optional .blend path to save after applying")
    args = parser.parse_args(_blender_argv())
    _apply_motion(args)


if __name__ == "__main__":
    main()
