from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.interpolate import CubicSpline

from motionmatching_py import MotionMatcher
from motionmatching_py.math3d import quat_rotate, quat_mul, quat_from_axis_angle


def _build_edges(matcher: MotionMatcher) -> List[Tuple[int, int]]:
    """Return skeleton edges in the indices of SearchResult.world_positions.

    world_positions includes an extra simulation root at index 0. The BVH skeleton
    starts at index 1 (Hips), so we offset all BVH joint indices by +1.
    """
    edges: List[Tuple[int, int]] = []
    for joint in matcher.animation.joints:
        child = joint.index + 1
        parent = 0 if joint.index == 0 else joint.parent_index + 1
        if joint.index == 0:
            continue  # hide simulation-root -> hips helper bone
        edges.append((parent, child))
    return edges


def _control_points(mode: str, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Return XZ control points and nonuniform spline times.

    The times are intentionally nonuniform so motion along the spline has visibly
    different speeds. The control points are also deliberately curvy so the viewer
    shows heading changes more clearly.
    """
    if mode == "forward":
        ctrl = np.array([
            [0.00, 0.00],
            [0.08, 0.15],
            [-0.12, 0.38],
            [0.16, 0.66],
            [0.05, 0.98],
            [0.32, 1.35],
        ], dtype=np.float64)
        t_ctrl = np.array([0.00, 0.14, 0.40, 0.62, 0.84, 1.00], dtype=np.float64)
    elif mode == "right":
        ctrl = np.array([
            [0.00, 0.00],
            [0.03, 0.10],
            [0.16, 0.26],
            [0.40, 0.45],
            [0.72, 0.63],
            [1.05, 0.70],
        ], dtype=np.float64)
        t_ctrl = np.array([0.00, 0.20, 0.42, 0.65, 0.84, 1.00], dtype=np.float64)
    elif mode == "left":
        ctrl = np.array([
            [0.00, 0.00],
            [-0.03, 0.10],
            [-0.16, 0.26],
            [-0.40, 0.45],
            [-0.72, 0.63],
            [-1.05, 0.70],
        ], dtype=np.float64)
        t_ctrl = np.array([0.00, 0.20, 0.42, 0.65, 0.84, 1.00], dtype=np.float64)
    elif mode == "arc":
        ctrl = np.array([
            [0.00, 0.00],
            [0.05, 0.12],
            [0.25, 0.28],
            [0.58, 0.46],
            [0.92, 0.70],
            [1.15, 1.02],
        ], dtype=np.float64)
        t_ctrl = np.array([0.00, 0.10, 0.32, 0.58, 0.82, 1.00], dtype=np.float64)
    elif mode == "s":
        ctrl = np.array([
            [0.00, 0.00],
            [0.24, 0.14],
            [-0.28, 0.34],
            [0.34, 0.58],
            [-0.16, 0.92],
            [0.18, 1.24],
        ], dtype=np.float64)
        t_ctrl = np.array([0.00, 0.12, 0.30, 0.58, 0.84, 1.00], dtype=np.float64)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return ctrl * scale, t_ctrl


def _build_spline(mode: str, scale: float = 1.0):
    ctrl, t_ctrl = _control_points(mode, scale=scale)
    spline_x = CubicSpline(t_ctrl, ctrl[:, 0], bc_type="clamped")
    spline_z = CubicSpline(t_ctrl, ctrl[:, 1], bc_type="clamped")
    return spline_x, spline_z, ctrl, t_ctrl


def _sample_spline(spline_x, spline_z, t_samples: np.ndarray):
    pos = np.column_stack([spline_x(t_samples), spline_z(t_samples)]).astype(np.float64)
    vel = np.column_stack([spline_x(t_samples, 1), spline_z(t_samples, 1)]).astype(np.float64)
    norms = np.linalg.norm(vel, axis=1, keepdims=True)
    direction = vel / np.maximum(norms, 1e-12)
    speed = norms[:, 0]
    return pos, direction, speed


def _make_query(mode: str, scale: float = 1.0, n_samples: int = 3, t0: float = 0.0,
                future_offsets: np.ndarray | None = None):
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")

    spline_x, spline_z, ctrl, t_ctrl = _build_spline(mode, scale=scale)
    if future_offsets is None:
        future_offsets = np.array([0.08, 0.22, 0.45], dtype=np.float64)[:n_samples]
        if len(future_offsets) != n_samples:
            future_offsets = np.linspace(0.08, 0.45, n_samples)
    future_offsets = np.asarray(future_offsets, dtype=np.float64)
    t_now = np.clip(float(t0), 0.0, 1.0)
    t_samples = np.clip(t_now + future_offsets, 0.0, 1.0)

    curr_pos, curr_dir, curr_speed = _sample_spline(spline_x, spline_z, np.array([t_now], dtype=np.float64))
    pos_world, dir_world, speed_world = _sample_spline(spline_x, spline_z, t_samples)
    pos = pos_world - curr_pos[0][None, :]
    return pos, dir_world, ctrl, curr_pos[0], curr_dir[0], curr_speed[0], spline_x, spline_z, t_ctrl, speed_world


def _yaw_from_dir_xz(direction_xz: np.ndarray) -> float:
    return float(np.arctan2(direction_xz[0], direction_xz[1]))


def _rotate_y(points: np.ndarray, yaw: float) -> np.ndarray:
    c = np.cos(yaw)
    s = np.sin(yaw)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return points @ rot.T


def _pose_forward_xz(result, matcher: MotionMatcher) -> np.ndarray:
    hips_fwd_local = np.asarray(matcher.config.hips_forward_local_vector, dtype=np.float64)
    # index 1 is the BVH hips, because index 0 is the simulation root.
    hips_rot_world = result.world_rotations[1]
    fwd = quat_rotate(hips_rot_world, hips_fwd_local)
    fwd[1] = 0.0
    nrm = np.linalg.norm(fwd[[0, 2]])
    if nrm < 1e-12:
        return np.array([0.0, -1.0], dtype=np.float64)
    return np.array([fwd[0], fwd[2]], dtype=np.float64) / nrm



def _compose_world_pose(result, matcher: MotionMatcher, target_xz: np.ndarray, target_dir_xz: np.ndarray):
    """Compose the full world-space pose from local transforms using a world SimulationBone.

    Unity does not retarget the whole already-composed world skeleton onto the trajectory.
    Instead it drives the SimulationBone/root in world space and then applies the local
    skeleton pose under it. Doing the same here keeps the foot motion from collapsing.
    """
    local_pos = np.asarray(result.joint_local_positions, dtype=np.float64).copy()
    local_rot = np.asarray(result.joint_local_rotations, dtype=np.float64).copy()

    target_dir = np.asarray(target_dir_xz, dtype=np.float64)
    nrm = np.linalg.norm(target_dir)
    if nrm < 1e-12:
        target_dir = np.array([0.0, 1.0], dtype=np.float64)
    else:
        target_dir = target_dir / nrm

    yaw = _yaw_from_dir_xz(target_dir)
    sim_world_rot = quat_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float64), yaw)
    sim_world_pos = np.array([target_xz[0], 0.0, target_xz[1]], dtype=np.float64)

    local_pos[0] = sim_world_pos
    local_rot[0] = sim_world_rot

    n_total = local_pos.shape[0]
    world_pos = np.zeros_like(local_pos)
    world_rot = np.zeros_like(local_rot)
    world_pos[0] = local_pos[0]
    world_rot[0] = local_rot[0]

    for j in range(1, n_total):
        if j == 1:
            parent = 0
        else:
            parent = matcher.animation.joints[j - 1].parent_index + 1
        world_pos[j] = world_pos[parent] + quat_rotate(world_rot[parent], local_pos[j])
        world_rot[j] = quat_mul(world_rot[parent], local_rot[j])

    return world_pos, world_rot


def generate_sequence(
    repo_root: str | Path,
    n_frames: int = 180,
    mode: str = "forward",
    scale: float = 1.0,
    n_query_samples: int = 3,
    bvh_scale: float = 0.01,
    feature_bvh_scale: float = 1.0,
    requery_every: int = 10,
    output_fps: int = 30,
    blend_frames: int = 6,
):
    render_matcher = MotionMatcher.from_unity_repo(repo_root, bvh_scale=bvh_scale)
    feature_matcher = MotionMatcher.from_unity_repo(repo_root, bvh_scale=feature_bvh_scale)
    edges = _build_edges(render_matcher)

    render_to_feature = feature_bvh_scale / bvh_scale

    # Advance through the BVH at the requested output FPS instead of one BVH frame
    # per rendered frame. Otherwise high-FPS mocap looks almost frozen.
    db_frame_time = float(render_matcher.animation.frame_time)
    db_frame_step = max(1, int(round((1.0 / float(output_fps)) / db_frame_time)))

    future_offsets = np.array([0.08, 0.22, 0.45], dtype=np.float64)[:n_query_samples]
    if len(future_offsets) != n_query_samples:
        future_offsets = np.linspace(0.08, 0.45, n_query_samples)
    t_values = np.linspace(0.0, 1.0, n_frames)

    seq = []
    query_pos_all = []
    query_dir_all = []
    target_path = []
    target_speed = []

    last_match_frame = None
    last_match_start_i = 0
    prev_world_pos = None

    n_db_frames = len(render_matcher.poses)
    n_total_joints = len(render_matcher.animation.joints) + 1
    for i, ti in enumerate(t_values):
        query_render_pos, query_dir, ctrl, curr_pos, curr_dir, curr_speed, _, _, _, speed_world = _make_query(
            mode, scale=scale, n_samples=n_query_samples, t0=float(ti), future_offsets=future_offsets
        )
        query_feature_pos = query_render_pos * render_to_feature

        did_requery = False
        if last_match_frame is None or i == 0 or (requery_every > 0 and i % requery_every == 0):
            feature_result = feature_matcher.step(query_feature_pos, query_dir)
            last_match_frame = min(int(feature_result.frame_index) + 1, n_db_frames - 1)
            last_match_start_i = i
            did_requery = True

        frame_index = min(last_match_frame + db_frame_step * (i - last_match_start_i), n_db_frames - 1)
        result = render_matcher.get_pose_result(frame_index)
        world_pos, world_rot = _compose_world_pose(result, render_matcher, curr_pos, curr_dir)

        # Hard clip switches are the main source of visible jitter in this lightweight viewer.
        # Blend world positions for a few frames after each re-query so the stick figure transitions
        # between clips instead of popping abruptly.
        frames_since_requery = i - last_match_start_i
        if prev_world_pos is not None and blend_frames > 0 and frames_since_requery < blend_frames:
            alpha = 1.0 - float(frames_since_requery + 1) / float(blend_frames + 1)
            world_pos = alpha * prev_world_pos + (1.0 - alpha) * world_pos

        prev_world_pos = world_pos.copy()
        result.world_positions = world_pos
        result.world_rotations = world_rot
        result.root_position = world_pos[0].copy()
        result.root_rotation = world_rot[0].copy()
        seq.append(result)

        query_pos_all.append(np.vstack([curr_pos[None, :], query_render_pos + curr_pos[None, :]]))
        query_dir_all.append(np.vstack([curr_dir[None, :], query_dir]))
        target_path.append(curr_pos)
        target_speed.append(curr_speed)

    return (
        render_matcher,
        seq,
        edges,
        np.asarray(query_pos_all),
        np.asarray(query_dir_all),
        ctrl,
        np.asarray(target_path),
        np.asarray(target_speed),
    )


def render_with_matplotlib(seq, edges, out_path: str | Path, fps: int = 30,
                           query_positions: np.ndarray | None = None,
                           query_directions: np.ndarray | None = None,
                           query_control_points: np.ndarray | None = None,
                           target_path: np.ndarray | None = None,
                           target_speed: np.ndarray | None = None,
                           viz_traj_scale: float = 1.0,
                           follow_camera: bool = False):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

    out_path = Path(out_path)
    pts = np.stack([s.world_positions for s in seq], axis=0)
    roots = pts[:, 1, :]

    if target_path is not None:
        target_path = np.asarray(target_path, dtype=np.float64) * float(viz_traj_scale)
    if query_positions is not None:
        query_positions = np.asarray(query_positions, dtype=np.float64) * float(viz_traj_scale)
    if query_control_points is not None:
        query_control_points = np.asarray(query_control_points, dtype=np.float64) * float(viz_traj_scale)

    all_pts = pts.reshape(-1, 3)
    if target_path is not None and len(target_path) > 0:
        target3 = np.column_stack([target_path[:, 0], np.zeros(len(target_path)), target_path[:, 1]])
        all_pts = np.vstack([all_pts, target3])
    if query_positions is not None and len(query_positions) > 0:
        q_all = np.concatenate(query_positions, axis=0)
        q3 = np.column_stack([q_all[:, 0], np.zeros(len(q_all)), q_all[:, 1]])
        all_pts = np.vstack([all_pts, q3])
    xyz_min = all_pts.min(axis=0)
    xyz_max = all_pts.max(axis=0)
    center = 0.5 * (xyz_min + xyz_max)
    radius = 0.55 * np.max(xyz_max - xyz_min)
    radius = max(radius, 1.0)

    fig = plt.figure(figsize=(7.5, 7.5))
    ax = fig.add_subplot(111, projection="3d")

    lines = []
    for _ in edges:
        ln, = ax.plot([], [], [], lw=2)
        lines.append(ln)
    root_trace, = ax.plot([], [], [], lw=2.2)
    target_trace, = ax.plot([], [], [], linestyle=":", lw=2.0)
    active_query_trace, = ax.plot([], [], [], linestyle="--", lw=1.8)
    speed_scatter = ax.scatter([], [], [], s=24)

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

    if query_control_points is not None and len(query_control_points) > 0:
        c3 = np.column_stack([query_control_points[:, 0], np.zeros(len(query_control_points)), query_control_points[:, 1]])
        ax.scatter(c3[:, 0], c3[:, 2], c3[:, 1], s=24, marker="o")

    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_zlabel("Y")
    ax.set_title("Motion matching skeleton")

    def _set_axes(follow_frame: int | None = None):
        if follow_camera and follow_frame is not None:
            cx, cz = roots[follow_frame, 0], roots[follow_frame, 2]
        else:
            cx, cz = center[0], center[2]
        ax.set_xlim(cx - 0.85 * radius, cx + 0.85 * radius)
        ax.set_ylim(cz - 0.85 * radius, cz + 0.85 * radius)
        ax.set_zlim(-0.02, max(2.2, xyz_max[1] + 0.2))
        try:
            ax.set_box_aspect((1, 1, 0.8))
        except Exception:
            pass
        ax.view_init(elev=22, azim=-62)

    def init():
        _set_axes(0)
        if target_path is not None and len(target_path) > 0:
            tp = target_path
            tp3 = np.column_stack([tp[:, 0], np.zeros(len(tp)), tp[:, 1]])
            target_trace.set_data(tp3[:, 0], tp3[:, 2])
            target_trace.set_3d_properties(tp3[:, 1])
        if query_positions is not None and len(query_positions) > 0:
            q0 = query_positions[0]
            q03 = np.column_stack([q0[:, 0], np.zeros(len(q0)), q0[:, 1]])
            active_query_trace.set_data(q03[:, 0], q03[:, 2])
            active_query_trace.set_3d_properties(q03[:, 1])
        if target_path is not None and len(target_path) > 0 and target_speed is not None:
            tp3 = np.column_stack([target_path[:, 0], np.zeros(len(target_path)), target_path[:, 1]])
            speed_scatter._offsets3d = (tp3[:, 0], tp3[:, 2], tp3[:, 1])
        return lines + [root_trace, target_trace, active_query_trace, speed_scatter]

    def update(frame_id: int):
        p = pts[frame_id]
        for ln, (i, j) in zip(lines, edges):
            seg = p[[i, j]]
            ln.set_data(seg[:, 0], seg[:, 2])
            ln.set_3d_properties(seg[:, 1])
        trace = roots[: frame_id + 1]
        root_trace.set_data(trace[:, 0], trace[:, 2])
        root_trace.set_3d_properties(trace[:, 1])
        if target_path is not None and len(target_path) > 0:
            tp = target_path
            tp3 = np.column_stack([tp[:, 0], np.zeros(len(tp)), tp[:, 1]])
            target_trace.set_data(tp3[:, 0], tp3[:, 2])
            target_trace.set_3d_properties(tp3[:, 1])
        if query_positions is not None and len(query_positions) > frame_id:
            q = query_positions[frame_id]
            q3 = np.column_stack([q[:, 0], np.zeros(len(q)), q[:, 1]])
            active_query_trace.set_data(q3[:, 0], q3[:, 2])
            active_query_trace.set_3d_properties(q3[:, 1])
        _set_axes(frame_id)
        ax.set_title(f"Motion matching skeleton — frame {frame_id}")
        return lines + [root_trace, target_trace, active_query_trace, speed_scatter]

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
                        query_control_points: np.ndarray | None = None,
                        target_path: np.ndarray | None = None,
                        target_speed: np.ndarray | None = None,
                        viz_traj_scale: float = 1.0,
                        follow_camera: bool = False):
    import pyvista as pv

    out_path = Path(out_path)
    pts = np.stack([s.world_positions for s in seq], axis=0)
    roots = pts[:, 1, :]

    if target_path is not None:
        target_path = np.asarray(target_path, dtype=np.float64) * float(viz_traj_scale)
    if query_positions is not None:
        query_positions = np.asarray(query_positions, dtype=np.float64) * float(viz_traj_scale)
    if query_control_points is not None:
        query_control_points = np.asarray(query_control_points, dtype=np.float64) * float(viz_traj_scale)

    line_cells = []
    for i, j in edges:
        line_cells.extend([2, i, j])
    line_cells = np.asarray(line_cells, dtype=np.int64)

    xyz_min = pts.reshape(-1, 3).min(axis=0)
    xyz_max = pts.reshape(-1, 3).max(axis=0)
    center = 0.5 * (xyz_min + xyz_max)
    radius = max(0.6 * np.max(xyz_max - xyz_min), 1.75)

    plotter = pv.Plotter(off_screen=True, window_size=(900, 900))

    poly = pv.PolyData(pts[0])
    poly.lines = line_cells
    skeleton_actor = plotter.add_mesh(poly, line_width=4, render_lines_as_tubes=True)

    plane = pv.Plane(center=(center[0], 0.0, center[2]), direction=(0.0, 1.0, 0.0),
                     i_size=2.5 * radius, j_size=2.5 * radius)
    plotter.add_mesh(plane, opacity=0.2)

    trace_actor = None
    target_actor = None
    active_query_actor = None
    speed_actor = None

    if query_control_points is not None and len(query_control_points) > 0:
        c3 = np.column_stack([query_control_points[:, 0], np.zeros(len(query_control_points)), query_control_points[:, 1]])
        cpoly = pv.PolyData(c3)
        plotter.add_mesh(cpoly, point_size=10, render_points_as_spheres=True)

    if target_path is not None and len(target_path) > 0:
        tp3 = np.column_stack([target_path[:, 0], np.zeros(len(target_path)), target_path[:, 1]])
        tpoly = pv.PolyData(tp3)
        tpoly.lines = np.asarray([len(tp3), *range(len(tp3))], dtype=np.int64)
        target_actor = plotter.add_mesh(tpoly, line_width=2)
        speed_actor = plotter.add_mesh(pv.PolyData(tp3), point_size=8, render_points_as_spheres=True)

    if follow_camera:
        plotter.camera_position = [
            (center[0] + 1.8 * radius, 1.4 * radius, center[2] + 1.8 * radius),
            (center[0], 0.75, center[2]),
            (0.0, 1.0, 0.0),
        ]
    else:
        plotter.camera_position = [
            (center[0] + 2.2 * radius, 1.6 * radius, center[2] + 2.2 * radius),
            (center[0], 0.75, center[2]),
            (0.0, 1.0, 0.0),
        ]
    plotter.show_axes()
    plotter.open_gif(str(out_path), fps=fps)

    for f in range(len(seq)):
        poly.points = pts[f]
        plotter.remove_actor(skeleton_actor)
        skeleton_actor = plotter.add_mesh(poly, line_width=4, render_lines_as_tubes=True)
        if f >= 1:
            line = [len(roots[: f + 1])]
            line.extend(range(f + 1))
            trace = pv.PolyData(roots[: f + 1])
            trace.lines = np.asarray(line, dtype=np.int64)
            if trace_actor is not None:
                plotter.remove_actor(trace_actor)
            trace_actor = plotter.add_mesh(trace, line_width=3)
        if query_positions is not None and len(query_positions) > f:
            q = query_positions[f]
            q3 = np.column_stack([q[:, 0], np.zeros(len(q)), q[:, 1]])
            qpoly = pv.PolyData(q3)
            qpoly.lines = np.asarray([len(q3), *range(len(q3))], dtype=np.int64)
            if active_query_actor is not None:
                plotter.remove_actor(active_query_actor)
            active_query_actor = plotter.add_mesh(qpoly, line_width=2)
        if follow_camera:
            cx, cz = roots[f, 0], roots[f, 2]
            plotter.camera_position = [
                (cx + 1.8 * radius, 1.4 * radius, cz + 1.8 * radius),
                (cx, 0.75, cz),
                (0.0, 1.0, 0.0),
            ]
        plotter.write_frame()

    plotter.close()


def main():
    parser = argparse.ArgumentParser(description="Render a simple stick-figure motion matching animation.")
    parser.add_argument("repo_root", type=Path, help="Path to the MotionMatching-main repo root")
    parser.add_argument("--output", type=Path, default=Path("skeleton.gif"), help="Output .gif or .mp4 path")
    parser.add_argument("--frames", type=int, default=180, help="Number of consecutive frames to render")
    parser.add_argument("--fps", type=int, default=30, help="Output FPS")
    parser.add_argument("--mode", choices=["forward", "left", "right", "arc", "s"], default="s")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale the future trajectory magnitude")
    parser.add_argument("--query-samples", type=int, default=3, help="Number of future spline samples for the motion-matching query")
    parser.add_argument("--backend", choices=["auto", "pyvista", "matplotlib"], default="auto")
    parser.add_argument("--bvh-scale", type=float, default=0.01, help="BVH scale used for rendered skeleton poses")
    parser.add_argument("--feature-bvh-scale", type=float, default=1.0, help="BVH scale used for motion-matching feature extraction")
    parser.add_argument("--requery-every", type=int, default=10, help="Re-run motion matching every N frames; use 0 to only match once")
    parser.add_argument("--blend-frames", type=int, default=6, help="Number of frames to blend after each re-query to reduce jitter")
    parser.add_argument("--viz-traj-scale", type=float, default=1.0, help="Visualization-only multiplier for drawing trajectories")
    parser.add_argument("--follow-camera", action="store_true", help="Keep the camera centered on the character during animation")
    args = parser.parse_args()

    _, seq, edges, query_pos, query_dir, query_ctrl, target_path, target_speed = generate_sequence(
        args.repo_root,
        n_frames=args.frames,
        mode=args.mode,
        scale=args.scale,
        n_query_samples=args.query_samples,
        bvh_scale=args.bvh_scale,
        feature_bvh_scale=args.feature_bvh_scale,
        requery_every=args.requery_every,
        output_fps=args.fps,
        blend_frames=args.blend_frames,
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
            target_path=target_path, target_speed=target_speed,
            viz_traj_scale=args.viz_traj_scale,
            follow_camera=args.follow_camera,
        )
    else:
        render_with_matplotlib(
            seq, edges, args.output, fps=args.fps,
            query_positions=query_pos, query_directions=query_dir, query_control_points=query_ctrl,
            target_path=target_path, target_speed=target_speed,
            viz_traj_scale=args.viz_traj_scale,
            follow_camera=args.follow_camera,
        )

    print(f"Saved animation to {args.output}")


if __name__ == "__main__":
    main()
