import numpy as np
import torch

from bezier_curve import BezierCubic
from bezier_unpacker import BezierUnpacker2DFixEnd, BezierUnpacker2DFreeEnd

from trajectory import Trajectory2
from fixedtraj import FixedProblem
from utils import plan_path

torch.set_default_dtype(torch.float64)
torch.set_default_device("cpu")

from opt_single import BezierTrajectoryProblem
from opt_multi import MultiAgentBezierTrajectoryProblem

def prepare_single(gridnp, sdf, cfg, start, end, status_seq,
							  p_second=None, device='cpu'):
	# assume more than 1 wpt
	waypoints = plan_path(gridnp, start, end, cfg.wp_seg)
	waypoints = waypoints.astype(np.float64, copy=True)
	waypoints[0] = np.asarray(start, dtype=np.float64)  # exact start
	waypoints[-1] = np.asarray(end, dtype=np.float64)  # exact end

	nseg = len(waypoints) - 1
	if nseg == 1:
		waypoints.append(waypoints[0])  # end
		p_second = waypoints[0]

	if p_second is not None:
		p_second = np.asarray(p_second, dtype=np.float64).reshape(2)
	else:
		p_second = waypoints[0] + 0.2 * (waypoints[1] - waypoints[0])

	if cfg.bezier_free_end:
		unpacker = BezierUnpacker2DFreeEnd(
			nseg, p_start=waypoints[0], p_second=p_second, device=device,
		)
	else:
		unpacker = BezierUnpacker2DFixEnd(
			nseg,
			p_start=waypoints[0],
			p_second=p_second,
			p_end=waypoints[-1],
			device=device,
		)

	xy_param = unpacker.init_param(waypoints)
	n_xy_vars = int(xy_param.shape[0])

	bezier = BezierCubic(device=device, lut_samples=cfg.bezier_lut_samples)
	status_seq = torch.as_tensor(status_seq, dtype=torch.float64, device=device)
	traj = Trajectory2(bezier, k=status_seq, cfg=cfg, device=device)

	u_param = traj.init_u_param().detach().cpu().numpy().astype(xy_param.dtype)

	param_flat = np.concatenate(
		[xy_param.reshape(-1), u_param.reshape(-1)],
	).astype(xy_param.dtype)

	problem = BezierTrajectoryProblem(
		unpacker, traj, sdf, n_xy_vars=n_xy_vars, cfg=cfg, target=end,
	)
	return problem, param_flat, waypoints


def prepare_multi(gridnp, sdf, cfg, opt_time, starts, ends, p_second=None, attract=None, fixed=[]):
	all_params = []
	problems_list  = []
	waypoints_list = []

	n = len(starts)
	for i in range(n):
		if fixed[i]:
			prob = FixedProblem(starts[i])
			problems_list.append(prob)
			waypoints_list.append([[starts[i], ends[i]]])
		else:
			status_seq = torch.ones(int(round(opt_time/cfg.u_seg)), dtype=torch.float64)
			p_second_i = None if p_second is None else p_second[i]
			prob, p, wps = prepare_single(
				gridnp, sdf, cfg, start=starts[i], end=ends[i],
				status_seq=status_seq, p_second=p_second_i
				)
			all_params.append(p)
			problems_list.append(prob)
			waypoints_list.append(wps)

	param_init_flat_np = np.concatenate([p.flatten() for p in all_params]).astype(np.float64)
	multi = MultiAgentBezierTrajectoryProblem(
		problems=problems_list,
		cfg=cfg,
		opt_time=opt_time,
		attract=attract
	)

	return multi, param_init_flat_np, waypoints_list

def unpack(multi,i,param):
	prob = multi.probs[i]
	s, e = multi.slices[i]
	# ``param`` is numpy from polysolve; _split_param needs torch + .view()
	p_flat = torch.as_tensor(
		np.asarray(param[s:e], dtype=np.float64),
		dtype=torch.float64
	).reshape(-1)
	xy_flat, u_flat = prob._split_param(p_flat)
	c = prob.unpacker.unpack(xy_flat)
	prob.traj.set_u_param(u_flat)
	return c

#tools
def get_seg_idx(t, param, multi, i):
	"""Map physical time ``t`` (s) on agent ``i``'s curve to XY segment index."""
	prob = multi.probs[i]
	dev = prob.device
	t = torch.tensor([float(t)], dtype=torch.float64, device=dev)

	c=unpack(multi,i,param)

	with torch.no_grad():
		prob.traj.bezier.build_LUT_hp(c)
	s=prob.traj.reparameterize(t)
	frac = prob.traj.bezier.s2frac(s)
	
	frac = torch.clamp(frac, 0.0, 1.0)

	assert(prob.traj.bezier.accum is not None)
	indices = torch.searchsorted(prob.traj.bezier.accum, frac, side='right') - 1
	indices = torch.clamp(indices, 0, len(prob.traj.bezier.accum) - 2)
	
	s0, s1 = prob.traj.bezier.accum[indices], prob.traj.bezier.accum[indices + 1]
	t0, t1 = prob.traj.bezier.t_table[indices], prob.traj.bezier.t_table[indices + 1]
	global_t = t0 + (frac - s0) / (s1 - s0 + 1e-8) * (t1 - t0)

	seg_indices = torch.floor(global_t).long()
	seg_indices = torch.clamp(seg_indices, 0, prob.traj.bezier.control_points.shape[0] - 1)

	return seg_indices[0]


def _u_flat_warm_start_from_old(old_traj, t_cut, n_frames_new, tcfg, new_u_unpacker, device):
	"""Build new u flat params by sampling old u(phys_t) on [t_cut, t_cut + n*dt], re-anchoring
	u(0)=0, and fitting the 1D Bezier control points (same construction as ``init_param``).

	Note: arc-length values came from the *previous* XY curve; after XY splice they are only a
	time-parameter warm start, not an exact match to the new geometry.
	"""
	dt = float(tcfg.frame_dt)
	n = int(n_frames_new)
	T_old = float(old_traj.n_frames) * dt
	times = []
	for i in range(n + 1):
		tt = float(t_cut) + i * dt
		if tt >= T_old:
			tt = max(T_old - 1e-10, float(t_cut))
		times.append(tt)
	phys_t = torch.as_tensor(times, device=device, dtype=torch.float64)
	s_vals = old_traj.reparameterize(phys_t).reshape(-1)
	s_shifted = (s_vals - s_vals[0]).clone()
	for j in range(1, s_shifted.shape[0]):
		if s_shifted[j] < s_shifted[j - 1] + 1e-12:
			s_shifted[j] = s_shifted[j - 1] + 1e-12

	if float(s_shifted[-1].item()) < 1e-9:
		return None

	desired = torch.zeros(n * 4, device=device, dtype=torch.float64)
	for i in range(n):
		u0, u1 = s_shifted[i], s_shifted[i + 1]
		desired[i * 4 + 0] = u0
		desired[i * 4 + 1] = u0 + (u1 - u0) / 3.0
		desired[i * 4 + 2] = u0 + 2.0 * (u1 - u0) / 3.0
		desired[i * 4 + 3] = u1
	B = new_u_unpacker.B.squeeze(-1)
	rhs = (desired - B).unsqueeze(-1)
	sol = torch.linalg.lstsq(new_u_unpacker.M, rhs).solution.squeeze(-1)
	return sol.detach().cpu().numpy().astype(np.float64)


def warm_start_one(multi,i, t, param_old, starts, p_seconds, targets, opt_time, tcfg, sdf):
	idx = get_seg_idx(t, param_old, multi, i)
	prob = multi.probs[i]
	dev = prob.device
	c = prob.traj.bezier.control_points  # (nseg, 4, 2) — set in get_seg_idx via build_LUT_hp

	p0 = torch.as_tensor(starts[i], dtype=torch.float64, device=dev).reshape(2)
	p1 = torch.as_tensor(
		np.asarray(p_seconds[i]), dtype=torch.float64, device=dev,
	).reshape(2)

	n_frames = int(round(opt_time/tcfg.u_seg))
	status_seq = torch.ones(n_frames, dtype=torch.float64, device=dev)
	# After get_seg_idx, ``prob.traj`` still holds old u from ``param_old`` (via unpack).
	old_traj = prob.traj

	c_remain = c[idx + 1 :]
	if c_remain.shape[0] == 0:
		# On the last XY segment: there is no segment ``idx+1`` to splice.
		# One cubic from p0 to this segment's endpoint (same as _p2_chord init).
		p3 = c[idx, 3]
		p2 = c[idx, 2]
		# alpha = 0.2
		# p2 = p3 - (p3 - p0) * alpha
		c_new = torch.stack([p0, p1, p2, p3], dim=0).unsqueeze(0)
	else:
		p3 = c[idx, 3]
		p2 = c[idx, 2]
		# p3 = c_remain[0, 0]
		# p2 = 2 * c_remain[0, 0] - c_remain[0, 1]  # C1 join: p2'=2p0-p1
		c_first = torch.stack([p0, p1, p2, p3], dim=0)
		c_new = torch.cat([c_first.unsqueeze(0), c_remain], dim=0)

	if tcfg.bezier_free_end:
		unpacker = BezierUnpacker2DFreeEnd(
			c_new.shape[0], p_start=c_new[0, 0], p_second=c_new[0, 1], device=dev,
		)
	else:
		unpacker = BezierUnpacker2DFixEnd(
			c_new.shape[0],
			p_start=c_new[0, 0],
			p_second=c_new[0, 1],
			p_end=c_new[-1, 3],
			device=dev,
		)

	# Match unpacker free rows: FreeEnd = (P2,P3) per seg; FixEnd = (P2,P3) for
	# segs 0..n-2 then last P2 only (P3 is in B).
	xy_list = []
	nseg = int(c_new.shape[0])
	if tcfg.bezier_free_end:
		for seg in range(nseg):
			xy_list.append(c_new[seg, 2].detach().cpu().numpy())
			xy_list.append(c_new[seg, 3].detach().cpu().numpy())
	else:
		for seg in range(nseg - 1):
			xy_list.append(c_new[seg, 2].detach().cpu().numpy())
			xy_list.append(c_new[seg, 3].detach().cpu().numpy())
		xy_list.append(c_new[-1, 2].detach().cpu().numpy())

	xy_param = np.asarray(xy_list, dtype=np.float64)
	n_xy_vars = int(xy_param.shape[0])

	bezier = BezierCubic(device=dev, lut_samples=tcfg.bezier_lut_samples)
	traj = Trajectory2(bezier, k=status_seq, cfg=tcfg, device=dev)
	u_param = _u_flat_warm_start_from_old(
		old_traj, float(t), n_frames, tcfg, traj.u_unpacker, dev,
	)
	if u_param is None:
		u_param = traj.init_u_param().detach().cpu().numpy().astype(np.float64)

	param_flat = np.concatenate([xy_param.reshape(-1), u_param.reshape(-1)]).astype(np.float64)
	problem = BezierTrajectoryProblem(
		unpacker, traj, sdf, n_xy_vars=n_xy_vars, cfg=tcfg, target=targets[i],
	)
	return problem, param_flat

def warm_start(multi, gridnp, t, param_old, starts, p_seconds, ends, opt_time, tcfg, attract, sdf, fixed, goal, goal_prev):
	all_params = []
	problems_list = []
	for i, prob in enumerate(multi.probs):
		if fixed[i]:
			print(f"[debug][init] agent {i} fixed")
			problems_list.append(FixedProblem(starts[i]))
			all_params.append(np.array([], dtype=np.float64))
		elif goal[i] == goal_prev[i]:
			print(f"[debug][init] agent {i} warm start")
			problem, param_flat = warm_start_one(
				multi, i, t, param_old, starts, p_seconds, ends, opt_time, tcfg, sdf
			)
			all_params.append(param_flat)
			problems_list.append(problem)
		else:
			print(f"[debug][init] agent {i} wp")
			status_seq = torch.ones(int(round(opt_time/tcfg.u_seg)), dtype=torch.float64)
			p_second_i = p_seconds[i]
			problem, param_flat, wps = prepare_single(
				gridnp, sdf, tcfg, start=starts[i], end=ends[i],
				status_seq=status_seq, p_second=p_second_i,
			)
			all_params.append(param_flat)
			problems_list.append(problem)

	param_init_flat_np = np.concatenate([p.flatten() for p in all_params]).astype(np.float64)
	multi = MultiAgentBezierTrajectoryProblem(
		problems=problems_list,
		cfg=tcfg,
		opt_time=opt_time,
		attract=attract,
	)

	return multi, param_init_flat_np