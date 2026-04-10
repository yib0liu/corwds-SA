from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np


@dataclass
class Joint:
    name: str
    index: int
    parent_index: int
    local_offset: np.ndarray
    rotation_order: str


@dataclass
class BVHAnimation:
    joints: List[Joint]
    frame_time: float
    root_motion: np.ndarray      # [F, 3]
    local_rotations: np.ndarray  # [F, J, 4] as xyzw


_AXIS_ORDERS = {
    ('Xposition', 'Yposition', 'Zposition'): 'XYZ',
    ('Xposition', 'Zposition', 'Yposition'): 'XZY',
    ('Yposition', 'Xposition', 'Zposition'): 'YXZ',
    ('Yposition', 'Zposition', 'Xposition'): 'YZX',
    ('Zposition', 'Xposition', 'Yposition'): 'ZXY',
    ('Zposition', 'Yposition', 'Xposition'): 'ZYX',
    ('Xrotation', 'Yrotation', 'Zrotation'): 'XYZ',
    ('Xrotation', 'Zrotation', 'Yrotation'): 'XZY',
    ('Yrotation', 'Xrotation', 'Zrotation'): 'YXZ',
    ('Yrotation', 'Zrotation', 'Xrotation'): 'YZX',
    ('Zrotation', 'Xrotation', 'Yrotation'): 'ZXY',
    ('Zrotation', 'Yrotation', 'Xrotation'): 'ZYX',
}


def _read_joint(lines: List[str], i: int, joints: List[Joint], parent_index: int) -> tuple[int, str | None]:
    line = lines[i]
    if line.startswith('ROOT '):
        name = line.split()[1]
    elif line.startswith('JOINT '):
        name = line.split()[1]
    else:
        raise ValueError(f'Expected ROOT/JOINT at line {i}: {line!r}')
    i += 1
    if lines[i] != '{':
        raise ValueError(f'Expected {{ after joint {name!r}')
    i += 1

    _, x, y, z = lines[i].split()
    offset = np.array([float(x), float(y), -float(z)], dtype=np.float64)
    i += 1

    parts = lines[i].split()
    count = int(parts[1])
    chans = tuple(parts[2:])
    pos_order = None
    if not joints:
        pos_order = _AXIS_ORDERS[chans[:3]]
        rot_order = _AXIS_ORDERS[chans[3:6]]
    else:
        rot_order = _AXIS_ORDERS[chans[3:6] if count == 6 else chans[:3]]
    i += 1

    joint_index = len(joints)
    if joint_index == 0:
        offset = np.zeros(3, dtype=np.float64)
        parent_for_joint = 0
    else:
        parent_for_joint = parent_index
    joints.append(Joint(name=name, index=joint_index, parent_index=parent_for_joint, local_offset=offset, rotation_order=rot_order))

    while i < len(lines):
        line = lines[i]
        if line.startswith('JOINT '):
            i, _ = _read_joint(lines, i, joints, joint_index)
        elif line == 'End Site':
            i += 4  # End Site, {, OFFSET ..., }
        elif line == '}':
            return i + 1, pos_order
        else:
            raise ValueError(f'Unexpected BVH line inside hierarchy: {line!r}')
    raise ValueError('Unterminated BVH hierarchy')


def _perm_for_order(order: str) -> list[int]:
    return {
        'XYZ': [0, 1, 2], 'XZY': [0, 2, 1], 'YXZ': [1, 0, 2],
        'YZX': [2, 0, 1], 'ZXY': [1, 2, 0], 'ZYX': [2, 1, 0],
    }[order]


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64)


def _angle_axis_deg(angle_deg: float, axis: np.ndarray) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    half = 0.5 * angle
    s = np.sin(half)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(half)], dtype=np.float64)


def _bvh_to_unity_rotation(v1: float, v2: float, v3: float, order: str) -> np.ndarray:
    # Match the Unity importer exactly.
    x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if order == 'XYZ':
        q1 = _angle_axis_deg(-v1, x)
        q2 = _angle_axis_deg(-v2, y)
        q3 = _angle_axis_deg(v3, z)
    elif order == 'XZY':
        q1 = _angle_axis_deg(-v1, x)
        q2 = _angle_axis_deg(v2, z)
        q3 = _angle_axis_deg(-v3, y)
    elif order == 'YXZ':
        q1 = _angle_axis_deg(-v1, y)
        q2 = _angle_axis_deg(-v2, x)
        q3 = _angle_axis_deg(v3, z)
    elif order == 'YZX':
        q1 = _angle_axis_deg(-v1, y)
        q2 = _angle_axis_deg(v2, z)
        q3 = _angle_axis_deg(-v3, x)
    elif order == 'ZXY':
        q1 = _angle_axis_deg(v1, z)
        q2 = _angle_axis_deg(-v2, x)
        q3 = _angle_axis_deg(-v3, y)
    elif order == 'ZYX':
        q1 = _angle_axis_deg(v1, z)
        q2 = _angle_axis_deg(-v2, y)
        q3 = _angle_axis_deg(-v3, x)
    else:
        raise ValueError(f'Unsupported BVH rotation order: {order}')
    return _quat_mul(_quat_mul(q1, q2), q3)


def load_bvh(path: str | Path, scale: float = 1.0) -> BVHAnimation:
    raw_lines = Path(path).read_text(encoding='utf-8', errors='ignore').splitlines()
    lines = [ln.strip() for ln in raw_lines if ln.strip()]
    if lines[0] != 'HIERARCHY':
        raise ValueError('BVH HIERARCHY not found')

    joints: List[Joint] = []
    i, pos_order = _read_joint(lines, 1, joints, 0)
    if lines[i] != 'MOTION':
        raise ValueError('Expected MOTION section')
    i += 1
    n_frames = int(lines[i].split(':', 1)[1].strip()); i += 1
    frame_time = float(lines[i].split(':', 1)[1].strip()); i += 1

    motion = np.loadtxt(lines[i:], dtype=np.float64)
    if motion.ndim == 1:
        motion = motion[None, :]
    expected_cols = 3 + 3 * len(joints)
    if motion.shape != (n_frames, expected_cols):
        raise ValueError(f'Unexpected motion matrix shape {motion.shape}, expected {(n_frames, expected_cols)}')

    perm = _perm_for_order(pos_order)
    root_motion = motion[:, :3][:, perm].copy()
    root_motion[:, 2] *= -1.0
    root_motion *= scale

    if scale != 1.0:
        joints = [
            Joint(
                name=j.name,
                index=j.index,
                parent_index=j.parent_index,
                local_offset=j.local_offset * scale,
                rotation_order=j.rotation_order,
            )
            for j in joints
        ]

    local_rotations = np.zeros((n_frames, len(joints), 4), dtype=np.float64)
    for j, joint in enumerate(joints):
        cols = motion[:, 3 + 3 * j: 3 + 3 * (j + 1)].copy()
        for f in range(n_frames):
            local_rotations[f, j, :] = _bvh_to_unity_rotation(cols[f, 0], cols[f, 1], cols[f, 2], joint.rotation_order)

    return BVHAnimation(joints=joints, frame_time=frame_time, root_motion=root_motion, local_rotations=local_rotations)
