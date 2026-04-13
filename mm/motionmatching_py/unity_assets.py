from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List


UNITY_BONE_NAMES: Dict[int, str] = {
    0: 'Hips', 1: 'LeftUpperLeg', 2: 'RightUpperLeg', 3: 'LeftLowerLeg', 4: 'RightLowerLeg',
    5: 'LeftFoot', 6: 'RightFoot', 7: 'Spine', 8: 'Chest', 9: 'Neck', 10: 'Head',
    11: 'LeftShoulder', 12: 'RightShoulder', 13: 'LeftUpperArm', 14: 'RightUpperArm',
    15: 'LeftLowerArm', 16: 'RightLowerArm', 17: 'LeftHand', 18: 'RightHand',
    19: 'LeftToes', 20: 'RightToes', 54: 'UpperChest', 55: 'LastBone',
}


@dataclass
class TrajectoryFeatureConfig:
    name: str
    feature_type: int
    frames_prediction: List[int]
    simulation_bone: bool
    bone_enum: int
    zero_x: bool
    zero_y: bool
    zero_z: bool
    is_main_position_feature: bool


@dataclass
class PoseFeatureConfig:
    name: str
    feature_type: int
    bone_enum: int


@dataclass
class MMConfig:
    hips_forward_local_vector: List[float]
    hips_up_local_vector: List[float]
    contact_velocity_threshold: float
    skeleton_to_mecanim: Dict[str, int]
    trajectory_features: List[TrajectoryFeatureConfig]
    pose_features: List[PoseFeatureConfig]

    @property
    def bone_enum_to_joint_name(self) -> Dict[int, str]:
        out: Dict[int, str] = {}
        for joint_name, bone_enum in self.skeleton_to_mecanim.items():
            out[bone_enum] = joint_name
        return out


def decode_unity_int_blob(blob: str) -> List[int]:
    blob = blob.strip()
    if not blob:
        return []
    if len(blob) % 8 != 0:
        raise ValueError(f'Unexpected int blob length: {blob!r}')
    out = []
    for i in range(0, len(blob), 8):
        out.append(int.from_bytes(bytes.fromhex(blob[i:i + 8]), 'little', signed=False))
    return out


def parse_mmdata_asset(path: str | Path) -> MMConfig:
    text = Path(path).read_text(encoding='utf-8', errors='ignore')
    lines = text.splitlines()

    def parse_vector(start_idx: int) -> tuple[List[float], int]:
        x = float(lines[start_idx].split(':', 1)[1].strip())
        y = float(lines[start_idx + 1].split(':', 1)[1].strip())
        z = float(lines[start_idx + 2].split(':', 1)[1].strip())
        return [x, y, z], start_idx + 3

    skeleton_to_mecanim: Dict[str, int] = {}
    trajectory_features: List[TrajectoryFeatureConfig] = []
    pose_features: List[PoseFeatureConfig] = []

    i = 0
    hips_fwd = [0.0, 0.0, 1.0]
    hips_up = [0.0, 1.0, 0.0]
    contact_velocity_threshold = 0.15
    while i < len(lines):
        s = lines[i].rstrip()
        if s.strip().startswith('HipsForwardLocalVector:'):
            hips_fwd, i = parse_vector(i + 1)
            continue
        if s.strip().startswith('HipsUpLocalVector:'):
            hips_up, i = parse_vector(i + 1)
            continue
        if s.strip().startswith('ContactVelocityThreshold:'):
            contact_velocity_threshold = float(s.split(':', 1)[1].strip())
        if s.strip() == 'SkeletonToMecanim:':
            i += 1
            while i < len(lines) and lines[i].startswith('  - Name:'):
                name = lines[i].split(':', 1)[1].strip()
                bone = int(lines[i + 1].split(':', 1)[1].strip())
                skeleton_to_mecanim[name] = bone
                i += 2
            continue
        if s.strip() == 'TrajectoryFeatures:':
            i += 1
            while i < len(lines) and lines[i].startswith('  - Name:'):
                name = lines[i].split(':', 1)[1].strip()
                feature_type = int(lines[i + 1].split(':', 1)[1].strip())
                frames_blob = lines[i + 2].split(':', 1)[1].strip()
                sim_bone = bool(int(lines[i + 3].split(':', 1)[1].strip()))
                bone_enum = int(lines[i + 4].split(':', 1)[1].strip())
                zero_x = bool(int(lines[i + 5].split(':', 1)[1].strip()))
                zero_y = bool(int(lines[i + 6].split(':', 1)[1].strip()))
                zero_z = bool(int(lines[i + 7].split(':', 1)[1].strip()))
                is_main = bool(int(lines[i + 9].split(':', 1)[1].strip()))
                trajectory_features.append(TrajectoryFeatureConfig(
                    name=name,
                    feature_type=feature_type,
                    frames_prediction=decode_unity_int_blob(frames_blob),
                    simulation_bone=sim_bone,
                    bone_enum=bone_enum,
                    zero_x=zero_x,
                    zero_y=zero_y,
                    zero_z=zero_z,
                    is_main_position_feature=is_main,
                ))
                i += 10
            continue
        if s.strip() == 'PoseFeatures:':
            i += 1
            while i < len(lines) and lines[i].startswith('  - Name:'):
                name = lines[i].split(':', 1)[1].strip()
                feature_type = int(lines[i + 1].split(':', 1)[1].strip())
                bone_enum = int(lines[i + 2].split(':', 1)[1].strip())
                pose_features.append(PoseFeatureConfig(name=name, feature_type=feature_type, bone_enum=bone_enum))
                i += 3
            continue
        i += 1

    return MMConfig(
        hips_forward_local_vector=hips_fwd,
        hips_up_local_vector=hips_up,
        contact_velocity_threshold=contact_velocity_threshold,
        skeleton_to_mecanim=skeleton_to_mecanim,
        trajectory_features=trajectory_features,
        pose_features=pose_features,
    )


def parse_animation_tags_asset(path: str | Path) -> Dict[str, List[tuple[int, int]]]:
    text = Path(path).read_text(encoding='utf-8', errors='ignore')
    lines = text.splitlines()
    tags: Dict[str, List[tuple[int, int]]] = {}
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith('- Name:'):
            name = s.split(':', 1)[1].strip()
            start_blob = lines[i + 1].split(':', 1)[1].strip()
            end_blob = lines[i + 2].split(':', 1)[1].strip()
            starts = decode_unity_int_blob(start_blob)
            ends = decode_unity_int_blob(end_blob)
            tags[name] = list(zip(starts, ends))
            i += 3
            continue
        i += 1
    return tags
