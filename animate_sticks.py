from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.interpolate import CubicSpline

from motionmatching_py import MotionMatcher


def _build_edges(matcher: MotionMatcher) -> List[Tuple[int, int]]:
    """Return skeleton edges in the indices of SearchResult.world_positions.

    world_positions includes an extra simulation/root bone at index 0, while
    matcher.animation.joints starts at the BVH hips. The BVH joints are shifted by +1.
    """
    edges: List[Tuple[int, int]] = []
    edges.append((0, 1))
    for joint in matcher.animation.joints[1:]:
        edges.append((joint.parent_index + 1, joint.index + 1))
    return edges


def _control_points(mode: str, scale: float = 1.0) -> np.ndarray:
    if mode == "forward":
        ctrl = np.array([
            [0.0, 0.0],
            [0.0, 0.18],
            [0.0, 0.42],
            [0.0, 0.72],
            [0.0, 1.05],
        ], dtype=np.float64)
    elif mode == "right":
        ctrl = np.array([
            [0.0, 0.0],
            [0.03, 0.16],
            [0.12, 0.36],
            [0.28, 0.63],
            [0.52, 0.96],
        ], dtype=np.float64)
    elif mode == "left":
        ctrl = np.array([
            [0.0, 0.0],
            [-0.03, 0.16],
            [-0.12, 0.36],
            [-0.28, 0.63],
            [-0.52, 0.96],
        ], dtype=np.float64)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return ctrl * scale


def _make_query(mode: str, scale: float = 1.0, n_samples: int = 3):
    """Sample future positions and tangents from a spline trajectory.

    Returns 2D XZ-plane future positions and normalized future tangents.
    These are relative to the character/root at the current frame.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")

    ctrl = _control_points(mode, scale=scale)
    t_ctrl = np.linspace(0.0, 1.0, len(ctrl))
    spline_x = CubicSpline(t_ctrl, ctrl[:, 0], bc_type="clamped")
    spline_z = CubicSpline(t_ctrl, ctrl[:, 1], bc_type="clamped")

    # Future samples only, skipping t=0 because that is the current root location.
    t_samples = np.linspace(0.25, 0.75, n_samples)
    pos = np.column_stack([spline_x(t_samples), spline_z(t_samples)]).astype(np.float64)
    vel = np.column_stack([spline_x(t_samples, 1), spline_z(t_samples, 1)]).astype(np.float64)

    norms = np.linalg.norm(vel, axis=1, keepdims=True)
    direction = vel / np.maximum(norms, 1e-12)
    return pos, direction, ctrl


def generate_sequence(repo_root: str | Path, n_frames: int = 180, mode: str = "forward", scale: float = 1.0,
                      n_query_samples: int = 3):
    matcher = MotionMatcher.from_unity_repo(repo_root)
    traj_pos, traj_dir, ctrl = _make_query(mode, scale=scale, n_samples=n_query_samples)

    start = matcher.step(traj_pos, traj_dir)
    start_idx = start.frame_index
    end_idx = min(start_idx + n_frames, len(matcher.poses))
    seq = [matcher.get_pose_result(i) for i in range(start_idx, end_idx)]
    edges = _build_edges(matcher)
    return matcher, seq, edges, traj_pos, traj_dir, ctrl


def render_with_matplotlib(seq, edges, out_path: str | Path, fps: int = 30,
                           query_positions: np.ndarray | None = None,
                           query_directions: np.ndarray | None = None,
                           query_control_points: np.ndarray | None = None):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

    out_path = Path(out_path)
    pts = np.stack([s.world_positions for s in seq], axis=0)
    roots = pts[:, 0, :]

    xyz_min = pts.reshape(-1, 3).min(axis=0)
    xyz_max = pts.reshape(-1, 3).max(axis=0)
    center = 0.5 * (xyz_min + xyz_max)
    radius = 0.55 * np.max(xyz_max - xyz_min)
    radius = max(radius, 1.5)

    fig = plt.figure(figsize=(7.5, 7.5))
    ax = fig.add_subplot(111, projection="3d")

    lines = []
    for _ in edges:
        ln, = ax.plot([], [], [], lw=2)
        lines.append(ln)
    root_trace, = ax.plot([], [], [], lw=1.75)

    # Ground plane centered around the motion.
    plane_half = max(radius * 1.25, 2.0)
    gx = np.array([
        [center[0] - plane_half, center[0] + plane_half],
        [center[0] - plane_half, center[0] + plane_half],
    ])
    gz = np.array([
        [center[2] - plane_half, center[2] - plane_half],
        [center[2] + plane_half, center[2] + plane_half],
    ])
    gy = np.zeros_like(gx)
    ax.plot_surface(gx, gz, gy, alpha=0.18, shade=False)

    query_trace = None
    query_quiver = None
    if query_positions is not None and len(query_positions) > 0:
        q3 = np.column_stack([query_positions[:, 0], np.zeros(len(query_positions)), query_positions[:, 1]])
        query_trace, = ax.plot(q3[:, 0], q3[:, 2], q3[:, 1], linestyle="--", lw=1.5)
        if query_control_points is not None and len(query_control_points) > 0:
            c3 = np.column_stack([query_control_points[:, 0], np.zeros(len(query_control_points)), query_control_points[:, 1]])
            ax.scatter(c3[:, 0], c3[:, 2], c3[:, 1], s=24, marker="o")
        if query_directions is not None:
            d3 = np.column_stack([query_directions[:, 0], np.zeros(len(query_directions)), query_directions[:, 1]])
            query_quiver = ax.quiver(
                q3[:, 0], q3[:, 2], q3[:, 1],
                d3[:, 0], d3[:, 2], d3[:, 1],
                length=0.18, normalize=True,
            )

    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_zlabel("Y")
    ax.set_title("Motion matching skeleton")

    def _set_axes():
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[2] - radius, center[2] + radius)
        ax.set_zlim(-0.02, max(2.0, xyz_max[1] + 0.2))
        try:
            ax.set_box_aspect((1, 1, 0.7))
        except Exception:
            pass
        ax.view_init(elev=20, azim=-65)

    def init():
        _set_axes()
        artists = lines + [root_trace]
        if query_trace is not None:
            artists.append(query_trace)
        return artists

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
        artists = lines + [root_trace]
        if query_trace is not None:
            artists.append(query_trace)
        return artists

    ani = FuncAnimation(fig, update, frames=len(seq), init_func=init, interval=1000 / fps, blit=False)

    suffix = out_path.suffix.lower()
    if suffix == ".gif":
        ani.save(out_path, writer=PillowWriter(fps=fps))
    else:
        ani.save(out_path, writer=FFMpegWriter(fps=fps))
    plt.close(fig)


def render_with_pyvista(seq, edges, out_path: str | Path, fps: int = 30,
                        query_positions: np.ndarray | None = None,
                        query_directions: np.ndarray | None = None,
                        query_control_points: np.ndarray | None = None):
    import pyvista as pv

    out_path = Path(out_path)
    pts = np.stack([s.world_positions for s in seq], axis=0)
    roots = pts[:, 0, :]

    line_cells = []
    for i, j in edges:
        line_cells.extend([2, i, j])
    line_cells = np.asarray(line_cells, dtype=np.int64)

    xyz_min = pts.reshape(-1, 3).min(axis=0)
    xyz_max = pts.reshape(-1, 3).max(axis=0)
    center = 0.5 * (xyz_min + xyz_max)
    radius = max(0.55 * np.max(xyz_max - xyz_min), 1.5)

    plotter = pv.Plotter(off_screen=True, window_size=(900, 900))

    poly = pv.PolyData(pts[0])
    poly.lines = line_cells
    plotter.add_mesh(poly, line_width=4, render_lines_as_tubes=True)

    plane = pv.Plane(center=(center[0], 0.0, center[2]), direction=(0.0, 1.0, 0.0),
                     i_size=2.5 * radius, j_size=2.5 * radius)
    plotter.add_mesh(plane, opacity=0.2)

    trace = pv.PolyData(roots[:1])
    trace_actor = None
    if len(roots) > 0:
        trace.lines = np.array([1, 0], dtype=np.int64)
        trace_actor = plotter.add_mesh(trace, line_width=3)

    if query_positions is not None and len(query_positions) > 0:
        q3 = np.column_stack([query_positions[:, 0], np.zeros(len(query_positions)), query_positions[:, 1]])
        qpoly = pv.PolyData(q3)
        qpoly.lines = np.asarray([len(q3), *range(len(q3))], dtype=np.int64)
        plotter.add_mesh(qpoly, line_width=2, style="wireframe")
        if query_control_points is not None and len(query_control_points) > 0:
            c3 = np.column_stack([query_control_points[:, 0], np.zeros(len(query_control_points)), query_control_points[:, 1]])
            cpoly = pv.PolyData(c3)
            plotter.add_mesh(cpoly, point_size=10, render_points_as_spheres=True)
        if query_directions is not None:
            d3 = np.column_stack([query_directions[:, 0], np.zeros(len(query_directions)), query_directions[:, 1]])
            arrows = pv.Arrow()
            for p, d in zip(q3, d3):
                arrow = arrows.copy()
                arrow = arrow.rotate_y(np.degrees(np.arctan2(d[0], d[2])), point=(0, 0, 0), inplace=False)
                arrow = arrow.scale(0.15, inplace=False)
                arrow = arrow.translate(p, inplace=False)
                plotter.add_mesh(arrow)

    plotter.camera_position = [
        (center[0] + 1.8 * radius, 1.4 * radius, center[2] + 1.8 * radius),
        (center[0], 0.75, center[2]),
        (0.0, 1.0, 0.0),
    ]
    plotter.show_axes()
    plotter.open_gif(str(out_path), fps=fps)

    for f in range(len(seq)):
        poly.points = pts[f]
        if f >= 1:
            line = [len(roots[: f + 1])]
            line.extend(range(f + 1))
            trace = pv.PolyData(roots[: f + 1])
            trace.lines = np.asarray(line, dtype=np.int64)
            if trace_actor is not None:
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
    parser.add_argument("--query-samples", type=int, default=3, help="Number of future spline samples for the motion-matching query")
    parser.add_argument("--backend", choices=["auto", "pyvista", "matplotlib"], default="auto")
    args = parser.parse_args()

    _, seq, edges, query_pos, query_dir, query_ctrl = generate_sequence(
        args.repo_root,
        n_frames=args.frames,
        mode=args.mode,
        scale=args.scale,
        n_query_samples=args.query_samples,
    )

    backend = args.backend
    if backend == "auto":
        try:
            import pyvista  # noqa: F401
            backend = "pyvista"
        except Exception:
            backend = "matplotlib"

    if backend == "pyvista":
        render_with_pyvista(
            seq, edges, args.output, fps=args.fps,
            query_positions=query_pos, query_directions=query_dir, query_control_points=query_ctrl,
        )
    else:
        render_with_matplotlib(
            seq, edges, args.output, fps=args.fps,
            query_positions=query_pos, query_directions=query_dir, query_control_points=query_ctrl,
        )

    print(f"Saved animation to {args.output}")


if __name__ == "__main__":
    main()
