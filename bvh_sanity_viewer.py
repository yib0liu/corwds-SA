from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np

from motionmatching_py import bvh
from motionmatching_py.bvh import BVHAnimation, load_bvh


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64)


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    vq = np.array([v[0], v[1], v[2], 0.0], dtype=np.float64)
    return _quat_mul(_quat_mul(q, vq), _quat_conj(q))[:3]


def _fk_world(animation: BVHAnimation) -> np.ndarray:
    n_frames = animation.root_motion.shape[0]
    n_joints = len(animation.joints)
    world_pos = np.zeros((n_frames, n_joints, 3), dtype=np.float64)
    world_rot = np.zeros((n_frames, n_joints, 4), dtype=np.float64)
    for f in range(n_frames):
        for j, joint in enumerate(animation.joints):
            if joint.index == 0:
                world_pos[f, j] = animation.root_motion[f]
                world_rot[f, j] = animation.local_rotations[f, j]
            else:
                p = joint.parent_index
                world_pos[f, j] = world_pos[f, p] + _quat_rotate(world_rot[f, p], joint.local_offset)
                world_rot[f, j] = _quat_mul(world_rot[f, p], animation.local_rotations[f, j])
    return world_pos


def _build_edges(animation: BVHAnimation) -> List[Tuple[int, int]]:
    return [(j.parent_index, j.index) for j in animation.joints[1:]]


def _default_bvh_from_repo(repo_root: Path) -> Path:
    return repo_root / 'com.jlpm.motionmatching' / 'Samples~' / 'Examples' / 'Animations' / 'BVH' / 'jl_motionMatching_hd.txt'


def render(animation: BVHAnimation, out_path: Path, fps: int = 30, max_frames: int | None = None):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

    world = _fk_world(animation)
    if max_frames is not None:
        world = world[800:max_frames]

    edges = _build_edges(animation)
    roots = world[:, 0]
    xyz_min = world.reshape(-1, 3).min(axis=0)
    xyz_max = world.reshape(-1, 3).max(axis=0)
    center = 0.5 * (xyz_min + xyz_max)
    radius = max(0.6 * np.max(xyz_max - xyz_min), 1.25)

    fig = plt.figure(figsize=(7.5, 7.5))
    ax = fig.add_subplot(111, projection='3d')

    lines = []
    for _ in edges:
        ln, = ax.plot([], [], [], lw=2)
        lines.append(ln)
    root_trace, = ax.plot([], [], [], lw=1.5)

    plane_half = max(radius * 1.2, 2.0)
    gx = np.array([
        [center[0] - plane_half, center[0] + plane_half],
        [center[0] - plane_half, center[0] + plane_half],
    ])
    gz = np.array([
        [center[2] - plane_half, center[2] - plane_half],
        [center[2] + plane_half, center[2] + plane_half],
    ])
    gy = np.zeros_like(gx)
    ax.plot_surface(gx, gz, gy, alpha=0.12, shade=False)

    def _set_axes():
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[2] - radius, center[2] + radius)
        ax.set_zlim(-0.02, max(2.0, xyz_max[1] + 0.2))
        ax.set_xlabel('X')
        ax.set_ylabel('Z')
        ax.set_zlabel('Y')
        try:
            ax.set_box_aspect((1, 1, 0.8))
        except Exception:
            pass
        ax.view_init(elev=20, azim=-65)

    def init():
        _set_axes()
        return lines + [root_trace]

    def update(frame_id: int):
        p = world[frame_id]
        for ln, (i, j) in zip(lines, edges):
            seg = p[[i, j]]
            ln.set_data(seg[:, 0], seg[:, 2])
            ln.set_3d_properties(seg[:, 1])
        trace = roots[:frame_id + 1]
        root_trace.set_data(trace[:, 0], trace[:, 2])
        root_trace.set_3d_properties(trace[:, 1])
        ax.set_title(f'Raw BVH skeleton — frame {frame_id}')
        _set_axes()
        return lines + [root_trace]

    ani = FuncAnimation(fig, update, frames=len(world), init_func=init, interval=1000 / fps, blit=False)
    if out_path.suffix.lower() == '.gif':
        ani.save(out_path, writer=PillowWriter(fps=fps))
    else:
        ani.save(out_path, writer=FFMpegWriter(fps=fps))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Render the raw BVH skeleton only, with no motion matching.')
    parser.add_argument('path', type=Path, help='Either the repo root or the BVH text file itself')
    parser.add_argument('--output', type=Path, default=Path('bvh_sanity.gif'))
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--frames', type=int, default=180)
    parser.add_argument('--scale', type=float, default=0.01)
    args = parser.parse_args()

    path = args.path
    if path.is_dir():
        bvh_path = _default_bvh_from_repo(path)
    else:
        bvh_path = path
    bvh = load_bvh(bvh_path, scale=args.scale)

    print(bvh.root_motion.shape)
    print(bvh.root_motion[0])
    print(bvh.root_motion[500])
    print(bvh.root_motion[1000])
    # print(type(bvh))
    # print(dir(bvh))
    # print("nframes:", bvh.root_motion.shape[0])

    # for f in [0, 1, 2, 10, 100, 500, 1000]:
    #     print(f, bvh.root_motion[f])

    # print("frame 0   ", bvh.root_motion[0])
    # print("frame 500 ", bvh.root_motion[500])
    # print("frame 1000", bvh.root_motion[1000])

    # for f in [0, 1, 2, 10]:
    #     print(f, bvh.local_rotations[f, 5])  # any joint inde

    render(bvh, args.output, fps=args.fps, max_frames=args.frames)
    print(f'Saved raw BVH render to {args.output}')


if __name__ == '__main__':
    main()
