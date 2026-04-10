from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
from scipy.spatial.transform import Rotation as R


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

    local_rotations = np.zeros((n_frames, len(joints), 4), dtype=np.float64)
    for j, joint in enumerate(joints):
        cols = motion[:, 3 + 3 * j: 3 + 3 * (j + 1)].copy()
        cols[:, 2] *= -1.0
        # SciPy uses lower-case axis sequences for extrinsic Euler angles.
        local_rotations[:, j, :] = R.from_euler(joint.rotation_order.lower(), cols, degrees=True).as_quat()

    return BVHAnimation(joints=joints, frame_time=frame_time, root_motion=root_motion, local_rotations=local_rotations)
