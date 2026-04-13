from __future__ import annotations

import numpy as np


def normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n = np.maximum(n, eps)
    return v / n


def quat_normalize(q: np.ndarray) -> np.ndarray:
    return normalize(q)


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    out = np.array(q, dtype=np.float64, copy=True)
    out[..., :3] *= -1.0
    return out


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = np.moveaxis(np.asarray(q1), -1, 0)
    x2, y2, z2, w2 = np.moveaxis(np.asarray(q2), -1, 0)
    return np.stack([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], axis=-1)


def quat_inverse(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q)
    conj = quat_conjugate(q)
    denom = np.sum(q * q, axis=-1, keepdims=True)
    return conj / denom


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = quat_normalize(np.asarray(q))
    v_as_q = np.concatenate([np.asarray(v), np.zeros((*np.asarray(v).shape[:-1], 1))], axis=-1)
    return quat_mul(quat_mul(q, v_as_q), quat_inverse(q))[..., :3]


def quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = normalize(np.asarray(axis, dtype=np.float64))
    s = np.sin(angle_rad / 2.0)
    c = np.cos(angle_rad / 2.0)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, c], dtype=np.float64)


def quat_from_euler_xyz(xyz_rad: np.ndarray) -> np.ndarray:
    x, y, z = xyz_rad
    cx, cy, cz = np.cos([x / 2.0, y / 2.0, z / 2.0])
    sx, sy, sz = np.sin([x / 2.0, y / 2.0, z / 2.0])
    return np.array([
        sx * cy * cz + cx * sy * sz,
        cx * sy * cz - sx * cy * sz,
        cx * cy * sz + sx * sy * cz,
        cx * cy * cz - sx * sy * sz,
    ], dtype=np.float64)


def quat_from_euler_order(deg_xyz: np.ndarray, order: str) -> np.ndarray:
    # Compose extrinsic axis rotations in the given order, matching the Unity importer logic closely enough
    vals = np.radians(np.asarray(deg_xyz, dtype=np.float64))
    axis_quats = {
        'X': quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), vals[0]),
        'Y': quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), vals[1]),
        'Z': quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), vals[2]),
    }
    q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    for ch in order:
        if ch == 'X':
            qi = axis_quats['X']
        elif ch == 'Y':
            qi = axis_quats['Y']
        elif ch == 'Z':
            qi = axis_quats['Z']
        else:
            raise ValueError(f'Unsupported axis {ch!r}')
        q = quat_mul(q, qi)
    return quat_normalize(q)


def quat_from_forward_up(forward: np.ndarray, up: np.ndarray | None = None) -> np.ndarray:
    forward = normalize(np.asarray(forward, dtype=np.float64))
    if up is None:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        up = normalize(np.asarray(up, dtype=np.float64))

    right = np.cross(up, forward)
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = normalize(right)
    true_up = normalize(np.cross(forward, right))

    m = np.stack([right, true_up, forward], axis=1)
    trace = np.trace(m)
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return quat_normalize(np.array([x, y, z, w], dtype=np.float64))


def world_to_character_local(world_pos: np.ndarray, character_origin: np.ndarray, character_forward: np.ndarray) -> np.ndarray:
    inv = quat_inverse(quat_from_forward_up(character_forward))
    return quat_rotate(inv, np.asarray(world_pos) - np.asarray(character_origin))


def world_dir_to_character_local(world_dir: np.ndarray, character_forward: np.ndarray) -> np.ndarray:
    inv = quat_inverse(quat_from_forward_up(character_forward))
    return quat_rotate(inv, np.asarray(world_dir))
