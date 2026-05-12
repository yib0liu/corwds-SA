"""
Common helpers shared by the single- and multi-agent Bezier optimization
demos. This module is deliberately free of any `polysolve.Problem`
definition so it can be imported without picking up demo-specific state.

Contents:
	* map I/O and coordinate conversion (`readfile`, `_xy_to_cell`)
	* A* wrappers (`inflate`, `build_astar_grid`, `plan_path`,
	  `simplify_grid_waypoints`, `resample_waypoints_max_segment_length`, `path2np`)
	* Smooth wall-barrier penalty (`clog`) and its plotting helper
	* Social event time windows for visualization (`build_social_highlight_mask`)
	* Matplotlib animation export (`save_matplotlib_animation`, mp4 + gif)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy.ndimage import binary_dilation
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
from sdf_utils import sdf_interpolation_numpy, sdf_interpolation_torch
from a_star import *


def _xy_to_cell(xy, rows, cols):
	"""Convert a float world coordinate (x, y) to (col, row) grid indices
	by rounding to the nearest cell and clamping to the grid bounds."""
	col = int(max(0, min(cols - 1, round(float(xy[0])))))
	row = int(max(0, min(rows - 1, round(float(xy[1])))))
	return col, row


def readfile(fp, rows=30, cols=30):
	"""Load a grid map. The file format uses 1 for walls and anything else
	for free cells (legacy 2 / 3 values in the file are treated as free --
	start and end are per-agent parameters passed to the planner, not a
	property of the map).

	Returns:
		grid_raw:    the raw numeric grid as read from the file (preserves
					 any 2 / 3 values, purely for plotting / debugging).
		grid_binary: walls-only mask (1 = wall, 0 = free) suitable for SDF
					 construction and A* planning.
	"""
	data = []
	with open(fp, 'r') as f:
		lines = [line for line in f.read().splitlines() if line.strip()]
		for i in range(min(rows, len(lines))):
			line_data = list(map(float, lines[i].split()))
			data.append(line_data[:cols])
	grid_raw = np.array(data)
	grid_binary = np.where(grid_raw == 1, 1.0, 0.0)
	return grid_raw, grid_binary


def inflate(gridnp, radius=1):
	"""Binary-dilate walls by `radius` cells. Non-wall cells stay 0 -- we
	no longer carry start/end markers through inflation, since endpoints
	are supplied directly to the planner per agent."""
	wall_mask = (gridnp == 1).astype(float)
	structure = np.ones((1 + 2 * radius, 1 + 2 * radius))
	inflated_walls = binary_dilation(wall_mask, structure=structure)
	res_grid = np.zeros_like(gridnp)
	res_grid[inflated_walls == 1] = 1.0
	return res_grid


def build_astar_grid(gridnp, start_xy, end_xy):
	"""Build an A* node grid from a numpy map with explicit endpoints.

	Cells with value == 1 become walls; all others are road. The start and
	end cells corresponding to the given float world coordinates (rounded
	to the nearest cell) are always forced to be road, so a start or end
	that lands in an inflated cell is still traversable.
	"""
	rows, cols = gridnp.shape
	grid = []
	for i in range(rows):
		row_nodes = []
		for j in range(cols):
			if gridnp[i, j] == 1:
				node = Node(j, i, w=10000, type="wall")
			else:
				node = Node(j, i, w=1, type="road")
			row_nodes.append(node)
		grid.append(row_nodes)

	sc, sr = _xy_to_cell(start_xy, rows, cols)
	start_node = Node(sc, sr, w=1, type="road")
	grid[sr][sc] = start_node

	ec, er = _xy_to_cell(end_xy, rows, cols)
	if (er, ec) == (sr, sc):
		# Start and end snap to the same cell -- share the node. If we
		# instead created two distinct Nodes at the same (x, y) the A*
		# `came_from` dict (keyed by "x y") would self-cycle and the
		# `reconstruct_path` loop would never terminate.
		end_node = start_node
	else:
		end_node = Node(ec, er, w=1, type="road")
		grid[er][ec] = end_node

	return grid, start_node, end_node


def path2np(path):
	if path is None:
		return None
	positions = []
	for p in path:
		positions.append(np.array([p.x, p.y]))
	positions = np.array(positions)
	return positions


def simplify_grid_waypoints(waypoints: np.ndarray) -> np.ndarray:
	if waypoints.shape[0] <= 2:
		return waypoints

	keep = [0]
	prev_dir = np.sign(waypoints[1] - waypoints[0])

	for i in range(1, waypoints.shape[0] - 1):
		cur_dir = np.sign(waypoints[i + 1] - waypoints[i])
		if not np.array_equal(cur_dir, prev_dir):
			keep.append(i)
			prev_dir = cur_dir

	keep.append(waypoints.shape[0] - 1)
	return waypoints[keep]


def resample_waypoints_max_segment_length(
	waypoints: np.ndarray,
	max_segment_length: float,
) -> np.ndarray:
	"""Subdivide consecutive polyline edges so each hop length ≤ ``max_segment_length``.

	Uses linear interpolation along each segment; start/end vertices are kept.
	Typical use after :func:`simplify_grid_waypoints` so long axis-aligned runs
	still yield multiple Bezier segments instead of one huge chord.

	Args:
		waypoints: (N, 2) float path.
		max_segment_length: Maximum allowed Euclidean distance between adjacent
			output points. Must be > 0 (otherwise ``waypoints`` is returned
			unchanged as a copy).

	Returns:
		(M, 2) with M ≥ N.
	"""
	w = np.asarray(waypoints, dtype=np.float64)
	if w.ndim != 2 or w.shape[1] != 2:
		raise ValueError("waypoints must have shape (N, 2)")
	if w.shape[0] <= 1:
		return w.copy()
	if max_segment_length <= 0:
		return w.copy()

	out = [w[0].copy()]
	max_len = float(max_segment_length)

	for i in range(w.shape[0] - 1):
		a, b = w[i], w[i + 1]
		d = float(np.linalg.norm(b - a))
		if d < 1e-12:
			continue
		if d <= max_len:
			out.append(b.copy())
			continue
		n_sub = max(2, int(np.ceil(d / max_len)))
		for k in range(1, n_sub):
			t = k / n_sub
			out.append(a + t * (b - a))
		out.append(b.copy())

	return np.stack(out, axis=0)


def plan_path(gridnp, start_xy, end_xy, wp_seg=5):
	"""Run inflate + A* + waypoint simplification for a single agent.

	`start_xy` / `end_xy` are float world coordinates (one per agent);
	the map itself carries no endpoint information.

	If A* fails on the inflated grid (start trapped in a one-cell island,
	etc.), retries on the raw-walls grid before giving up.
	"""
	grid, start, end = build_astar_grid(inflate(gridnp), start_xy, end_xy)
	path = path2np(a_star(grid, start, end))
	if path is None:
		grid, start, end = build_astar_grid(gridnp, start_xy, end_xy)
		path = path2np(a_star(grid, start, end))
	if path is None:
		raise RuntimeError(
			f"A* found no path from {tuple(start_xy)} to {tuple(end_xy)}"
		)
	if path.shape[0] < 2:
		# Start cell == end cell -- duplicate the single waypoint so callers
		# that expect at least one segment (Bezier nseg >= 1) still work.
		path = np.vstack([path, path[-1:]])
	simplified_waypoints = simplify_grid_waypoints(path)
	return resample_waypoints_max_segment_length(simplified_waypoints, wp_seg)

def clog(x, x0=0.05):
	"""Smoothed log barrier used as the wall-distance penalty. Returns a
	linearly growing penalty with non-zero gradient for infeasible inputs
	(`x <= 0`) so the optimizer is actively pushed out of the wall, a
	decaying bowl on `(0, x0]`, and exactly 0 for `x > x0`."""
	safe_x = torch.where(x > 0, x, torch.ones_like(x) * x0)
	raw_val = -(x - x0) ** 2 / safe_x * torch.log(safe_x / x0)
	# Carry a non-zero gradient when x <= 0 (gradient = -1e6, pushes x up,
	# i.e. away from the wall). The constant 1e9 keeps the value clearly
	# "infeasible" relative to the smooth bowl region.
	inside = 1e9 - x * 1e6
	res = torch.where((x > 0) & (x <= x0), raw_val, inside)
	res = torch.where((x > x0), torch.zeros_like(x), res)
	return res

def plot_clog():
	fig_barrier, ax_barrier = plt.subplots(figsize=(8, 6))
	x_vals = torch.linspace(-1, 1, 300)
	penalty_vals = torch.tensor([clog(xi).item() for xi in x_vals])

	ax_barrier.plot(x_vals.numpy(), penalty_vals.numpy())
	ax_barrier.axvline(0, color='gray', linestyle='--', label='x = 0')
	ax_barrier.set_title('clog(x)')
	ax_barrier.set_xlabel('x')
	ax_barrier.grid(True)
	ax_barrier.legend()
	plt.tight_layout()
	plt.show()


def export_trajectory_csv(multi, param_flat_np, nsec, per_sec_samples,
						  csv_path, device='cpu'):

	n_frames = int((nsec + 1) * per_sec_samples)
	t_eval = torch.linspace(0.0, float(nsec), n_frames, device=device,dtype=torch.float64)
	t_np = t_eval.cpu().numpy()

	rows = []
	with torch.no_grad():
		for i, prob in enumerate(multi.probs):
			s, e = multi.slices[i]
			p_use = torch.from_numpy(
				np.asarray(param_flat_np[s:e], dtype=np.float64)
			).to(device)
			xy_flat, u_flat = prob._split_param(p_use)
			c = prob.unpacker.unpack(xy_flat)
			prob.traj.set_u_param(u_flat)
			pts = prob.traj.evaluate_batch(c, t_eval).reshape(-1, 2).cpu().numpy()
			for f_idx in range(n_frames):
				rows.append((
					f_idx,
					float(t_np[f_idx]),
					i,
					float(pts[f_idx, 0]),
					float(pts[f_idx, 1]),
				))

	df = pd.DataFrame(rows, columns=['frame', 'time_s', 'agent_id', 'x', 'y'])
	df.to_csv(csv_path, index=False)
	return df


def _social_frame_mask_for_event(ev, times):
	"""Return (T,) bool: frame k is inside this event's meeting time.

	* t_range: inclusive physical-time window [t0, t1], matched to ``times[k]``.
	* t: single instant; any frame with time within half the median step of ``t``,
	  or the single nearest frame if none falls inside.
	"""
	times = np.asarray(times, dtype=np.float64)
	T = times.shape[0]
	if T == 0:
		return np.zeros(0, dtype=bool)
	if 't' in ev and 't_range' in ev:
		raise ValueError("social event has both 't' and 't_range'")
	if 't_range' in ev:
		t0, t1 = float(ev['t_range'][0]), float(ev['t_range'][1])
		if t1 < t0:
			t0, t1 = t1, t0
		return (times >= t0) & (times <= t1)
	if 't' in ev:
		t_center = float(ev['t'])
		if T == 1:
			return np.abs(times - t_center) < 1e-9
		dts = np.diff(np.sort(times))
		dts = dts[dts > 0]
		half = 0.5 * float(np.median(dts)) if dts.size else 0.1
		half = max(half, 1e-6)
		m = np.abs(times - t_center) <= half
		if not np.any(m):
			j = int(np.argmin(np.abs(times - t_center)))
			out = np.zeros(T, dtype=bool)
			out[j] = True
			return out
		return m
	raise KeyError("social event needs 't' or 't_range'")


def build_social_highlight_mask(events, agent_ids, times):
	"""Per-agent, per-frame bool: social time window (agent index order)."""
	N = len(agent_ids)
	T = len(times)
	mask = np.zeros((N, T), dtype=bool)
	if not events:
		return mask
	aid_to_i = {int(aid): i for i, aid in enumerate(agent_ids)}
	for ev in events:
		frame_ok = _social_frame_mask_for_event(ev, times)
		for aid in ev.get('agents', []):
			ai = aid_to_i.get(int(aid))
			if ai is None:
				continue
			mask[ai, :] |= frame_ok
	return mask


def save_matplotlib_animation(ani, path, fps=None, dpi=100):
	"""Write a :class:`matplotlib.animation.FuncAnimation` to disk.

	Extension chooses the writer: ``.mp4`` → ffmpeg (needs ffmpeg in ``PATH``),
	``.gif`` → pillow.

	*fps* defaults to 25 (mp4) or 10 (gif) if omitted. Playback in the
	video matches real-time for ``plot_multi`` when *fps* is set to
	``1000.0 / anim_interval_ms`` (or the CSV data rate for ``vis_trajectory``).
	"""
	ext = os.path.splitext(str(path))[1].lower()
	if ext == '.mp4':
		if fps is None:
			fps = 25.0
		ani.save(path, writer='ffmpeg', fps=float(fps), dpi=dpi)
	elif ext == '.gif':
		if fps is None:
			fps = 10.0
		# PillowWriter accepts fps
		try:
			ani.save(path, writer='pillow', fps=float(fps), dpi=dpi)
		except TypeError:
			ani.save(path, writer='pillow', dpi=dpi)
	else:
		raise ValueError(
			f"save_matplotlib_animation: unsupported path {path!r} "
			f"(use .mp4 or .gif, got {ext!r})"
		)

def plot_multi_agent(multi, waypoints_list, sdf, radii,
					 param_init_flat_np, x_opt=None,
					 world_size=30.0, dense_res=100, show=True, nsec=15, anim_interval=100,
					 social_events=None, position_events=None,
					 anim_save_path=None, anim_save_fps=None):
	probs = multi.probs
	device = multi.device
	N = len(probs)
	colors = plt.cm.tab10(np.linspace(0, 1, max(N, 3)))

	# --- Precompute per-agent curves (segment-shaped, like single) ---
	t_seg = torch.linspace(0, 1, 50, device=device).view(-1, 1)
	init_segs, opt_segs = [], ([] if x_opt is not None else None)
	c_inits, c_opts = [], ([] if x_opt is not None else None)
	with torch.no_grad():
		for i, prob in enumerate(probs):
			s, e = multi.slices[i]
			p_init = torch.from_numpy(
				np.asarray(param_init_flat_np[s:e], dtype=np.float64)
			).to(device)
			xy_init, _ = prob._split_param(p_init)
			c_init = prob.unpacker.unpack(xy_init)
			init_segs.append(prob.traj.bezier.evaluate(c_init, t_seg).cpu().numpy())
			c_inits.append(c_init)
			if x_opt is not None:
				p_opt = torch.from_numpy(
					np.asarray(x_opt[s:e], dtype=np.float64)
				).to(device)
				xy_opt, _ = prob._split_param(p_opt)
				c_opt = prob.unpacker.unpack(xy_opt)
				opt_segs.append(prob.traj.bezier.evaluate(c_opt, t_seg).cpu().numpy())
				c_opts.append(c_opt)

	plt.figure(figsize=(12, 10))

	# --- SDF background (same recipe as plot_single_agent) ---
	xd = np.linspace(0, world_size, dense_res)
	yd = np.linspace(0, world_size, dense_res)
	Xd, Yd = np.meshgrid(xd, yd)
	Zd = sdf_interpolation_numpy(
		sdf, np.stack([Xd.ravel(), Yd.ravel()], axis=1), world_size,
	).reshape(dense_res, dense_res)

	H_v, W_v = sdf.shape
	x_v = np.linspace(0, world_size, W_v)
	y_v = np.linspace(0, world_size, H_v)
	Xv, Yv = np.meshgrid(x_v, y_v)

	vmin, vmax = Zd.min(), Zd.max()
	if opt_segs is not None:
		all_opt = np.concatenate([s.reshape(-1, 2) for s in opt_segs], axis=0)
		opt_sdf = sdf_interpolation_numpy(sdf, all_opt, world_size)
		vmin = min(vmin, float(opt_sdf.min()))
		vmax = max(vmax, float(opt_sdf.max()))

	im = plt.pcolormesh(Xd, Yd, Zd, cmap='RdBu',
						vmin=vmin, vmax=vmax, alpha=0.5, shading='auto')
	plt.colorbar(im, label='SDF Value (Dynamic Sync)')
	plt.scatter(Xv, Yv, c=sdf, cmap='RdBu',
				vmin=vmin, vmax=vmax, s=10, edgecolors='k', linewidths=0.1)
	plt.contour(Xd, Yd, Zd, levels=[0], colors='black', linewidths=1.5)
	plt.gca().set_aspect('equal')

	# --- Per-agent overlay ---
	for i, (prob, wps) in enumerate(zip(probs, waypoints_list)):
		col = colors[i]
		nseg_i = init_segs[i].shape[0]

		# plt.plot(wps[:, 0], wps[:, 1], 'x--', color=col, markersize=3,
		#          alpha=0.4, label=f'Agent {i} waypoints')
		# Bezier curves drawn per segment, matching single-agent style.
		for s_idx in range(nseg_i):
			plt.plot(init_segs[i][s_idx, :, 0], init_segs[i][s_idx, :, 1],
					 '--', color=col, alpha=0.5,
					 label=f'Agent {i} init' if s_idx == 0 else "")
			if opt_segs is not None:
				plt.plot(opt_segs[i][s_idx, :, 0], opt_segs[i][s_idx, :, 1],
						 '-', color=col, linewidth=2,
						 label=f'Agent {i} optimized' if s_idx == 0 else "")
		# Start (square) / end (star) markers from the waypoints.
		plt.scatter(wps[0, 0], wps[0, 1], marker='o', s=30, color=col,
					edgecolors='k', linewidths=0.5)
		plt.scatter(wps[-1, 0], wps[-1, 1], marker='o', s=30, color=col,
					edgecolors='k', linewidths=0.5)

		c_init_ = c_inits[i].reshape(-1, 2).cpu().numpy()
		plt.scatter(c_init_[:, 0], c_init_[:, 1], s=20, color=col,
					marker='x', linewidths=1,
					label=f'Agent {i} init ctrl')
		if c_opts is not None:
			c_opt_ = c_opts[i].reshape(-1, 2).cpu().numpy()
			plt.scatter(c_opt_[:, 0], c_opt_[:, 1], s=20, color=col,linewidths=1,
						marker='o', label=f'Agent {i} opt ctrl')

	# --- Disk animation (multi-only feature) ---
	with torch.no_grad():
		n_anim_frames = max(2, int(round(nsec * 1000.0 / anim_interval)) + 1)
		t_anim = torch.linspace(0, nsec, n_anim_frames, device=device)

		agent_pos = []
		for i, prob in enumerate(probs):
			s, e = multi.slices[i]
			src = x_opt if x_opt is not None else param_init_flat_np
			p_use = torch.from_numpy(
				np.asarray(src[s:e], dtype=np.float64)
			).to(device)
			xy_use, u_use = prob._split_param(p_use)
			c_use = prob.unpacker.unpack(xy_use)
			prob.traj.set_u_param(u_use)
			pts = prob.traj.evaluate_batch(c_use, t_anim).reshape(-1, 2).cpu().numpy()
			agent_pos.append(pts)

	ax = plt.gca()
	disks = []
	for i, r in enumerate(radii):
		c = mpatches.Circle(agent_pos[i][0], r, color=colors[i],
							alpha=0.6, zorder=10)
		ax.add_patch(c)
		disks.append(c)

	# plot social acttract
	times_np = t_anim.cpu().numpy()
	agent_ids = list(range(N))
	social_mask = None
	social_rings = None
	if social_events is not None and len(social_events) > 0:
		social_mask = build_social_highlight_mask(social_events, agent_ids, times_np)
		if np.any(social_mask):
			social_rings = []
			for i, r in enumerate(radii):
				ring = mpatches.Circle(
					agent_pos[i][0], r + 0.18,
					fill=False, edgecolor='red', linewidth=2.4, zorder=11,
				)
				ring.set_visible(bool(social_mask[i, 0]))
				ax.add_patch(ring)
				social_rings.append(ring)
		else:
			social_mask = None

	# plot position-anchor events: hollow circle at the fixed point in
	# the agent's color, sized like the agent disk, visible only inside
	# the event's time window.
	position_circles: list = []        # [(circle, mask_bool_T)]
	if position_events is not None and len(position_events) > 0:
		for ev in position_events:
			agent_idx = int(ev['agent'])
			if agent_idx < 0 or agent_idx >= N:
				continue
			p_xy = ev['p']
			r_a = float(radii[agent_idx])
			# reuse the same time-window helper as social events
			mask = _social_frame_mask_for_event(ev, times_np)
			if not np.any(mask):
				continue
			circle = mpatches.Circle(
				(float(p_xy[0]), float(p_xy[1])), r_a,
				fill=False, edgecolor=colors[agent_idx],
				linewidth=2.0, linestyle='--', zorder=9,
			)
			circle.set_visible(bool(mask[0]))
			ax.add_patch(circle)
			position_circles.append((circle, mask))

	# Add text for current frame and time
	time_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, fontsize=12,
						verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.7))

	def update(frame):
		for i, d in enumerate(disks):
			d.center = (agent_pos[i][frame, 0], agent_pos[i][frame, 1])
		if social_rings is not None and social_mask is not None:
			for i, ring in enumerate(social_rings):
				ring.center = (agent_pos[i][frame, 0], agent_pos[i][frame, 1])
				ring.set_visible(bool(social_mask[i, frame]))
		for circle, mask in position_circles:
			circle.set_visible(bool(mask[frame]))
		time_text.set_text(f"Frame: {frame}/{n_anim_frames-1}\nTime: {t_anim[frame]:.2f}s")
		return disks + [time_text]

	ani = FuncAnimation(
		plt.gcf(), update, 
		frames=n_anim_frames,
		interval=anim_interval, blit=False, repeat=False,
	)

	plt.legend(loc='upper right', fontsize=8)
	plt.tight_layout()
	if anim_save_path is not None:
		fps = anim_save_fps
		if fps is None:
			fps = 1000.0 / max(1, int(anim_interval))
		save_matplotlib_animation(ani, anim_save_path, fps=fps, dpi=100)
		print(f"Saved multi-agent animation to {anim_save_path} (fps={fps:.2f})")
	if show:
		plt.show()
	return plt.gcf(), ani

def plot_loss_curves(multi, show=True, log_y=True, vis_grad=True, save_path=None, grad_save_path=None):
	"""Plot per-iteration loss history collected during optimization.

	Row 0       : multi-agent totals (`total`, `single`, `mutual`, …).
	Rows 1..N   : one subplot per agent (`total`, `hull`, `len`, `slope`, `target`).
	Row N+1     : mean of each per-agent component (aligned to shortest series length).

	When ``vis_grad`` and ``grad_save_path`` are set: saves per-agent sub-loss grad figure
	to ``grad_save_path``, and multi-term (single / mutual / attract) xy-vs-u grad figure
	to the same path with ``_multi`` inserted before the extension (e.g. ``*_grad_multi.png``).
	"""
	N = len(multi.probs)
	n_rows = 2 #+ N  # multi + N agents + mean row
	fig_h = max(8.0, 2.2 * n_rows)
	fig, axes = plt.subplots(n_rows, 1, figsize=(10, fig_h), sharex=True)

	if n_rows == 1:
		axes = [axes]

	ax = axes[0]
	h = multi.loss_history
	if h['total']:
		ax.plot(h['total'],  label='multi.total',  linewidth=2)
		ax.plot(h['single'], label='multi.single_sum', linestyle='--')
		ax.plot(h['mutual'], label='multi.mutual', linestyle=':')
		if h.get('attract'):
			ax.plot(h['attract'], label='multi.attract', linestyle=':')
		ax.plot(h['grad_norm'], label='multi.grad_norm', linestyle='-.')
	ax.set_title('Multi-agent losses')
	ax.set_ylabel('loss')
	if log_y:
		ax.set_yscale('symlog', linthresh=1e-3)
	ax.grid(True, alpha=0.3)
	ax.legend()

	# Per-component colors (solid lines for per-agent rows).
	per_specs = [
		('total', 'C0', 2.0),
		('hull', 'C1', 1.35),
		('len', 'C2', 1.35),
		('slope', 'C3', 1.35),
		('target', 'C4', 1.35),
	]
	# Mean row: same colors + distinct linestyles for black-and-white readability.
	mean_specs = [
		('total', 'C0', 2.0, '-'),
		('hull', 'C1', 1.35, '--'),
		('len', 'C2', 1.35, ':'),
		('slope', 'C3', 1.35, '-.'),
		('target', 'C4', 1.35, (0, (3, 2, 1, 2))),
	]

	# for i, prob in enumerate(multi.probs):
	# 	ax = axes[1 + i]
	# 	ph = getattr(prob, 'loss_history', None) or {}
	# 	plotted = False
	# 	for key, color, lw in per_specs:
	# 		arr = ph.get(key) if isinstance(ph, dict) else None
	# 		if not arr:
	# 			continue
	# 		ax.plot(arr, linestyle='-', color=color, linewidth=lw, label=key, alpha=0.95)
	# 		plotted = True
	# 	if plotted:
	# 		ax.set_title(f'Agent {i}')
	# 	else:
	# 		ax.set_title(f'Agent {i} (no loss history)')
	# 	ax.set_ylabel('loss')
	# 	if log_y:
	# 		ax.set_yscale('symlog', linthresh=1e-3)
	# 	ax.grid(True, alpha=0.3)
	# 	ax.legend(fontsize=7, ncol=3)

	ax_mean = axes[-1]
	for key, color, lw, ls in mean_specs:
		stacks = []
		for prob in multi.probs:
			ph = getattr(prob, 'loss_history', None) or {}
			arr = ph.get(key) if isinstance(ph, dict) else None
			if arr and len(arr) > 0:
				stacks.append(np.asarray(arr, dtype=np.float64))
		if not stacks:
			continue
		L = min(len(s) for s in stacks)
		mat = np.stack([s[:L] for s in stacks], axis=0)
		mean_curve = np.mean(mat, axis=0)
		ax_mean.plot(
			mean_curve,
			linestyle=ls,
			color=color,
			linewidth=lw,
			label=f'mean.{key}',
			alpha=0.95,
		)
	fig_grad = None
	fig_multi_grad = None
	if vis_grad:
		# Separate figure: per-sub-loss grad norms, mean over agents.
		def _mean_over_agents_key(key):
			stacks = []
			for prob in multi.probs:
				ph = getattr(prob, 'loss_history', None) or {}
				arr = ph.get(key) if isinstance(ph, dict) else None
				if arr and len(arr) > 0:
					stacks.append(np.asarray(arr, dtype=np.float64))
			if not stacks:
				return None
			L = min(len(s) for s in stacks)
			mat = np.stack([s[:L] for s in stacks], axis=0)
			return np.mean(mat, axis=0)

		grad_specs = [
			('hull', 'g_hull_xy', 'g_hull_u'),
			('len', 'g_len_xy', 'g_len_u'),
			('slope', 'g_slope_xy', 'g_slope_u'),
			('target', 'g_target_xy', 'g_target_u'),
		]
		fig_grad, grad_axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
		grad_axes = grad_axes.reshape(-1)
		for axg, (name, kxy, ku) in zip(grad_axes, grad_specs):
			gxy_mean = _mean_over_agents_key(kxy)
			gu_mean = _mean_over_agents_key(ku)
			if gxy_mean is not None:
				axg.plot(gxy_mean, color='C0', linestyle='-', linewidth=1.6, label='mean.grad_xy')
			if gu_mean is not None:
				axg.plot(gu_mean, color='C1', linestyle='--', linewidth=1.6, label='mean.grad_u')
			axg.set_title(f'Grad norm split: {name}')
			axg.set_ylabel('||grad||')
			if log_y:
				axg.set_yscale('symlog', linthresh=1e-6)
			axg.grid(True, alpha=0.3)
			axg.legend(fontsize=8)
		for axg in grad_axes[-2:]:
			axg.set_xlabel('iteration (forward call)')
		fig_grad.tight_layout()

		# Separate figure: multi-objective terms (single / mutual / attract),
		# gradient norm w.r.t. stacked xy vs u across all agents.
		multi_specs = [
			('multi.single (avg)', 'g_multi_single_xy', 'g_multi_single_u'),
			('multi.mutual', 'g_multi_mutual_xy', 'g_multi_mutual_u'),
			('multi.attract', 'g_multi_attract_xy', 'g_multi_attract_u'),
		]
		has_multi_grad = any(h.get(kx) for _, kx, _ in multi_specs)
		if has_multi_grad:
			fig_multi_grad, mx_axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
			for axm, (title, kx, ku) in zip(mx_axes, multi_specs):
				sx, su = h.get(kx) or [], h.get(ku) or []
				if sx:
					axm.plot(sx, color='C0', linestyle='-', linewidth=1.6, label='||grad|| xy')
				if su:
					axm.plot(su, color='C1', linestyle='--', linewidth=1.6, label='||grad|| u')
				axm.set_title(title)
				axm.set_ylabel('||grad||')
				if log_y:
					axm.set_yscale('symlog', linthresh=1e-6)
				axm.grid(True, alpha=0.3)
				axm.legend(fontsize=8)
			mx_axes[-1].set_xlabel('iteration (forward call)')
			fig_multi_grad.suptitle('Multi-agent loss terms: grad norm (xy vs u)', y=1.01, fontsize=11)
			fig_multi_grad.tight_layout()
	ax_mean.set_title('Mean per-agent losses')
	ax_mean.set_xlabel('iteration (forward call)')
	ax_mean.set_ylabel('loss')
	if log_y:
		ax_mean.set_yscale('symlog', linthresh=1e-3)
	ax_mean.grid(True, alpha=0.3)
	ax_mean.legend(fontsize=7, ncol=3)

	plt.tight_layout()
	if save_path is not None:
		fig.savefig(save_path, dpi=60)
	if show:
		plt.show()
	if fig_grad is not None and grad_save_path is not None:
		fig_grad.savefig(grad_save_path, dpi=60)
	if fig_multi_grad is not None and grad_save_path is not None:
		root, ext = os.path.splitext(grad_save_path)
		fig_multi_grad.savefig(f'{root}_multi{ext}', dpi=60)
	# Keep API backward-compatible (still returns main fig) while exposing grad fig.
	fig.grad_fig = fig_grad
	fig.multi_grad_fig = fig_multi_grad
	return fig
