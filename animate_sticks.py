from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np

from motionmatching_py import MotionMatcher


def _build_edges(matcher: MotionMatcher) -> List[Tuple[int, int]]:
    """Return skeleton edges in the indices of SearchResult.world_positions.

    world_positions includes an extra simulation/root bone at index 0, while
    matcher.animation.joints starts at the BVH hips. The BVH joints are shifted by +1.
    """
    edges: List[Tuple[int, int]] = []
    # connect simulation bone to BVH root (hips)
    edges.append((0, 1))
    for joint in matcher.animation.joints[1:]:
        edges.append((joint.parent_index + 1, joint.index + 1))
    return edges


def _make_query(mode: str, scale: float = 1.0):
    if mode == "forward":
        pos = np.array([[0.0, 0.25], [0.0, 0.50], [0.0, 0.75]], dtype=np.float64) * scale
        direction = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    elif mode == "right":
        pos = np.array([[0.05, 0.20], [0.15, 0.40], [0.30, 0.60]], dtype=np.float64) * scale
        direction = np.array([[0.25, 0.97], [0.45, 0.89], [0.65, 0.76]], dtype=np.float64)
    elif mode == "left":
        pos = np.array([[-0.05, 0.20], [-0.15, 0.40], [-0.30, 0.60]], dtype=np.float64) * scale
        direction = np.array([[-0.25, 0.97], [-0.45, 0.89], [-0.65, 0.76]], dtype=np.float64)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return pos, direction


def generate_sequence(repo_root: str | Path, n_frames: int = 180, mode: str = "forward", scale: float = 1.0):
    matcher = MotionMatcher.from_unity_repo(repo_root)
    traj_pos, traj_dir = _make_query(mode, scale=scale)

    start = matcher.step(traj_pos, traj_dir)
    start_idx = start.frame_index
    end_idx = min(start_idx + n_frames, len(matcher.poses))
    seq = [matcher.get_pose_result(i) for i in range(start_idx, end_idx)]
    edges = _build_edges(matcher)
    return matcher, seq, edges, traj_pos, traj_dir


def render_with_matplotlib(seq, edges, out_path: str | Path, fps: int = 30):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

    out_path = Path(out_path)
    pts = np.stack([s.world_positions for s in seq], axis=0)
    roots = pts[:, 0, :]

    xyz_min = pts.reshape(-1, 3).min(axis=0)
    xyz_max = pts.reshape(-1, 3).max(axis=0)
    center = 0.5 * (xyz_min + xyz_max)
    radius = 0.55 * np.max(xyz_max - xyz_min)
    radius = max(radius, 1.0)

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111, projection="3d")

    lines = []
    for _ in edges:
        ln, = ax.plot([], [], [], lw=2)
        lines.append(ln)
    root_trace, = ax.plot([], [], [], lw=1.5)

    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_zlabel("Y")
    ax.set_title("Motion matching skeleton")

    def _set_axes():
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[2] - radius, center[2] + radius)
        ax.set_zlim(0.0, max(2.0, xyz_max[1] + 0.2))
        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass
        ax.view_init(elev=18, azim=-65)

    def init():
        _set_axes()
        return lines + [root_trace]

    def update(frame_id: int):
        p = pts[frame_id]
        for ln, (i, j) in zip(lines, edges):
            seg = p[[i, j]]
            ln.set_data(seg[:, 0], seg[:, 2])
            ln.set_3d_properties(seg[:, 1])
        trace = roots[: frame_id + 1]
        root_trace.set_data(trace[:, 0], trace[:, 2])
        root_trace.set_3d_properties(trace[:, 1])
        ax.set_title(f"Motion matching skeleton — frame {frame_id}")
        _set_axes()
        return lines + [root_trace]

    ani = FuncAnimation(fig, update, frames=len(seq), init_func=init, interval=1000 / fps, blit=False)

    suffix = out_path.suffix.lower()
    if suffix == ".gif":
        ani.save(out_path, writer=PillowWriter(fps=fps))
    else:
        ani.save(out_path, writer=FFMpegWriter(fps=fps))
    plt.close(fig)


def render_with_pyvista(seq, edges, out_path: str | Path, fps: int = 30):
    import pyvista as pv

    out_path = Path(out_path)
    pts = np.stack([s.world_positions for s in seq], axis=0)
    roots = pts[:, 0, :]
    n_points = pts.shape[1]

    line_cells = []
    for i, j in edges:
        line_cells.extend([2, i, j])
    line_cells = np.asarray(line_cells, dtype=np.int64)

    plotter = pv.Plotter(off_screen=True, window_size=(900, 900))
    poly = pv.PolyData(pts[0])
    poly.lines = line_cells
    actor = plotter.add_mesh(poly, line_width=4, render_lines_as_tubes=True)

    trace = pv.PolyData(roots[:1])
    trace.lines = np.array([1, 0], dtype=np.int64)
    trace_actor = plotter.add_mesh(trace, line_width=3)

    plotter.camera_position = "xz"
    plotter.camera.azimuth = -35
    plotter.camera.elevation = 20
    plotter.show_axes()
    plotter.open_gif(str(out_path), fps=fps)

    for f in range(len(seq)):
        poly.points = pts[f]
        if f >= 1:
            line = [len(roots[: f + 1])]
            line.extend(range(f + 1))
            trace = pv.PolyData(roots[: f + 1])
            trace.lines = np.asarray(line, dtype=np.int64)
            # remove and re-add is simplest and robust
            plotter.remove_actor(trace_actor)
            trace_actor = plotter.add_mesh(trace, line_width=3)
        plotter.write_frame()

    plotter.close()


def main():
    parser = argparse.ArgumentParser(description="Render a simple stick-figure motion matching animation.")
    parser.add_argument("repo_root", type=Path, help="Path to the MotionMatching-main repo root")
    parser.add_argument("--output", type=Path, default=Path("skeleton.gif"), help="Output .gif or .mp4 path")
    parser.add_argument("--frames", type=int, default=180, help="Number of consecutive frames to render")
    parser.add_argument("--fps", type=int, default=30, help="Output FPS")
    parser.add_argument("--mode", choices=["forward", "left", "right"], default="forward")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale the future trajectory magnitude")
    parser.add_argument("--backend", choices=["auto", "pyvista", "matplotlib"], default="auto")
    args = parser.parse_args()

    _, seq, edges, _, _ = generate_sequence(args.repo_root, n_frames=args.frames, mode=args.mode, scale=args.scale)

    backend = args.backend
    if backend == "auto":
        try:
            import pyvista  # noqa: F401
            backend = "pyvista"
        except Exception:
            backend = "matplotlib"

    if backend == "pyvista":
        render_with_pyvista(seq, edges, args.output, fps=args.fps)
    else:
        render_with_matplotlib(seq, edges, args.output, fps=args.fps)

    print(f"Saved animation to {args.output}")


if __name__ == "__main__":
    main()
