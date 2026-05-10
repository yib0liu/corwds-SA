import numpy as np
import torch
import torch.nn.functional as F
import polysolve
import scipy
DEVICE = "cpu"
torch.set_default_dtype(torch.float64)
torch.set_default_device("cpu")

def d_triu(pos_tn):
	N = pos_tn.shape[1]
	tri_mask = torch.triu(torch.ones(N, N, dtype=torch.bool), diagonal=1)
	diff = pos_tn.unsqueeze(2) - pos_tn.unsqueeze(1)   # (T, N, N, 2)
	d = torch.norm(diff, dim=-1)
	m = tri_mask.unsqueeze(0).to(dtype=d.dtype)
	d_triu = d * m
	return d_triu

def dist_close(pos_tn, thres):
	# pt shape: t, n, 2
	# return shape: t_pruned, n_pruned

	# broadphase pruning, no grad!
	# with torch.no_grad():
	N = pos_tn.shape[1]
	tri_mask = torch.triu(torch.ones(N, N, dtype=torch.bool), diagonal=1)
	diff = pos_tn.unsqueeze(2) - pos_tn.unsqueeze(1)   # (T, N, N, 2)
	d = torch.norm(diff, dim=-1)               # (T, N, N)
	close = (d < thres) & tri_mask.unsqueeze(0)
	t_idx, i_idx, j_idx = torch.where(close)
	
	return t_idx, i_idx, j_idx

class MultiAgentBezierTrajectoryProblem(polysolve.Problem):
	def __init__(self, problems, cfg, opt_time, attract=None, static_positions=None):
		super().__init__()
		self.probs = list(problems)
		self.cfg = cfg
		self.device = torch.device(DEVICE)

		# Optional fixed "NPC" disks: world indices are [0 .. n_opt-1] optimized,
		# then [n_opt .. n_opt+n_stat-1] static. Used only for mutual collision /
		# attraction pairwise distances (appended along the agent axis).
		self.n_opt = len(self.probs)
		if static_positions is not None:
			sp = np.asarray(static_positions, dtype=np.float64).reshape(-1, 2)
			self.n_stat = int(sp.shape[0])
			self.static_xy = torch.as_tensor(sp, device=self.device, dtype=torch.float64)
		else:
			self.n_stat = 0
			self.static_xy = None

		self.slices, offset = [], 0
		for p in self.probs:
			n = p.n_vars
			self.slices.append((offset, offset + n))
			offset += n
		self.total_vars = offset

		self.agent_r = float(cfg.agent_r)
		self.d_mutual = float(cfg.d_mutual)
		self.d_attract = float(cfg.d_attract)
		self.smooth_hinge_beta = float(cfg.smooth_hinge_beta)

		self.opt_time = opt_time
		
		self.attract = attract  # [([agent1,agent2,agent3], [t0,t1])]

		weights = cfg.weights
		self.w_collision = weights[0]
		# self.w_length = weights[1]
		# self.w_accel = weights[2]
		# self.w_slope = weights[3]
		self.w_attract = weights[4]

		self.loss_history = {
			'total': [], 'single': [], 'mutual': [],
			'attract': [], 'position': [], 'grad_norm': [],
			# Per multi-objective term: ||grad|| w.r.t. stacked xy vs u blocks.
			'g_multi_single_xy': [], 'g_multi_single_u': [],
			'g_multi_mutual_xy': [], 'g_multi_mutual_u': [],
			'g_multi_attract_xy': [], 'g_multi_attract_u': [],
		}

	# ---------- polysolve API ----------

	def value(self, x_np):
		param = torch.from_numpy(x_np).to(self.device, dtype=torch.float64).requires_grad_(False)
		loss = self._compute_loss(param)
		return float(loss.item())

	def gradient(self, x_np):
		param = torch.from_numpy(x_np).to(self.device, dtype=torch.float64).requires_grad_(True)
		loss = self._compute_loss(param)
		loss.backward()
		return param.grad.cpu().numpy().flatten().astype(np.float64)

	# def is_step_valid(self, x0_np, x1_np):
	#     for i, prob in enumerate(self.probs):
	#         s, e = self.slices[i]
	#         if not prob.is_step_valid(x0_np[s:e], x1_np[s:e]):
	#             return False
	#     return True

	def max_step_size(self, x0_np, x1_np):
		alpha = 1.0
		for i, prob in enumerate(self.probs):
			if prob.fixed:
				continue
			s, e = self.slices[i]
			alpha_i = prob.max_step_size(x0_np[s:e], x1_np[s:e])
			alpha = min(alpha, float(alpha_i))
		return alpha

	def post_step(self, iter_num, solver_info, x, grad):
		# Per-subloss g_* in each prob._compute_loss(..., poststep=True) uses
		# torch.autograd.grad; slices p_flat = param[s:e] inherit requires_grad
		# from param. Must match single-agent post_step when vis_grad is on.
		if getattr(self.cfg, "vis_grad", False):
			param = torch.from_numpy(x).to(self.device, dtype=torch.float64).requires_grad_(True)
		else:
			param = torch.from_numpy(x).to(self.device, dtype=torch.float64).requires_grad_(False)
		self._compute_loss(param, True)
		self.loss_history["grad_norm"].append(np.linalg.norm(grad))

	# ---------- custom API ----------

	def eval_pos(self, param, t0, t1, fps):
		if isinstance(param, np.ndarray):
			param = torch.from_numpy(param).to(self.device, dtype=torch.float64)
		positions = []
		t_eval = torch.linspace(t0, t1, int((t1-t0) * fps + 1))

		for i, prob in enumerate(self.probs):
			s, e = self.slices[i]
			p_flat = param[s:e]
			xy_flat, u_flat = prob._split_param(p_flat)
			c = prob.unpacker.unpack(xy_flat)
			prob.traj.set_u_param(u_flat)
			pos = prob.traj.evaluate_batch(c, t_eval).reshape(-1, 2)
			positions.append(pos)
		positions_tn = torch.stack(positions, dim=1)  # (T, N, 2)
		return positions_tn

	def eval_pos_geo(self, param, t0, t1, fps):
		if isinstance(param, np.ndarray):
			param = torch.from_numpy(param).to(self.device, dtype=torch.float64)
		positions = []
		t_eval = torch.linspace(t0, t1, int((t1-t0) * fps + 1))

		for i, prob in enumerate(self.probs):
			s, e = self.slices[i]
			p_flat = param[s:e]
			xy_flat, u_flat = prob._split_param(p_flat)
			c = prob.unpacker.unpack(xy_flat)
			prob.traj.set_u_param(u_flat)
			pos = prob.traj.evaluate_batch_geo(c, t_eval).reshape(-1, 2)
			positions.append(pos)
		positions_tn = torch.stack(positions, dim=1)  # (T, N, 2)
		return positions_tn

	def eval_vel2(self, param, t0, t1, fps):
		if isinstance(param, np.ndarray):
			param = torch.from_numpy(param).to(self.device, dtype=torch.float64)
		positions = []
		t_eval = torch.linspace(t0, t1, int((t1-t0) * fps + 1))

		for i, prob in enumerate(self.probs):
			s, e = self.slices[i]
			p_flat = param[s:e]
			xy_flat, u_flat = prob._split_param(p_flat)
			c = prob.unpacker.unpack(xy_flat)
			prob.traj.set_u_param(u_flat)
			pos = prob.traj.evaluate_deriv(c, t_eval).reshape(-1, 2)
			positions.append(pos)
		positions_tn = torch.stack(positions, dim=1)  # (T, N, 2)
		return positions_tn

	def split_curve(self, param, t):
		if isinstance(param, np.ndarray):
			param = torch.from_numpy(param).to(self.device, dtype=torch.float64)
		cps = []
		for i, prob in enumerate(self.probs):
			s, e = self.slices[i]
			p_flat = param[s:e]
			xy_flat, u_flat = prob._split_param(p_flat)
			c = prob.unpacker.unpack(xy_flat)
			prob.traj.set_u_param(u_flat)
			cp = prob.traj.split(c, t)
			cps.append(cp)
		return cps # list of list
	# ---------- internals ----------

	def _append_static_positions(self, positions_tn):
		"""positions_tn: (T, n_opt, 2) -> (T, n_opt + n_stat, 2) if static NPCs exist."""
		if self.n_stat == 0:
			return positions_tn
		t = positions_tn.shape[0]
		stat = self.static_xy.unsqueeze(0).expand(t, -1, -1)
		return torch.cat([positions_tn, stat], dim=1)

	def _attract_positions(self, param, t0, t1, fps, agent_ids):
		"""World-indexed agents: ids < n_opt from trajectories; else static NPC slot."""
		moving = self.eval_pos(param, t0, t1, fps)
		t_steps = moving.shape[0]
		cols = []
		for aid in agent_ids:
			aid = int(aid)
			if aid < self.n_opt:
				cols.append(moving[:, aid, :])
			else:
				si = aid - self.n_opt
				cols.append(self.static_xy[si].unsqueeze(0).expand(t_steps, -1))
		return torch.stack(cols, dim=1)

	def _xy_u_grad_norms_from_full_grad(self, g):
		"""L2 norms of gradient subvectors: all agents' xy blocks vs all u blocks."""
		if g is None:
			return 0.0, 0.0
		xy_parts, u_parts = [], []
		for i, prob in enumerate(self.probs):
			s, e = self.slices[i]
			if e <= s:
				continue
			split = 2 * int(prob.n_xy_vars)
			gi = g[s:e]
			xy_parts.append(gi[:split].reshape(-1))
			u_parts.append(gi[split:].reshape(-1))
		if not xy_parts:
			return 0.0, 0.0
		n_xy = torch.norm(torch.cat(xy_parts))
		n_u = torch.norm(torch.cat(u_parts))
		return float(n_xy.item()), float(n_u.item())

	def _multi_term_grad_xy_u(self, loss_term, param, retain_graph):
		if loss_term is None or not getattr(loss_term, 'requires_grad', False):
			return 0.0, 0.0
		g = torch.autograd.grad(
			loss_term, param, retain_graph=retain_graph, allow_unused=True,
		)[0]
		return self._xy_u_grad_norms_from_full_grad(g)

	def _compute_loss(self, param, poststep=False):
		single_total = 0.0

		positions = []
		t_eval = torch.linspace(0, self.opt_time, int(self.opt_time * self.cfg.loss_fps + 1))

		for i, prob in enumerate(self.probs):
			s, e = self.slices[i]
			p_flat = param[s:e]

			single_loss = prob._compute_loss(p_flat, poststep=poststep)
			single_total = single_total + single_loss

			xy_flat, u_flat = prob._split_param(p_flat)
			c = prob.unpacker.unpack(xy_flat)
			prob.traj.set_u_param(u_flat)
			pos = prob.traj.evaluate_batch(c, t_eval).reshape(-1, 2)
			positions.append(pos)

		single_avg = single_total / len(self.probs)
		
		positions_tn = torch.stack(positions, dim=1)  # (T, n_opt, 2)
		# Fixed agents contribute Python 0.0 from _compute_loss; if every agent is
		# fixed, single_avg stays a float and .item() / autograd hooks break in post_step.
		if not torch.is_tensor(single_avg):
			single_avg = torch.zeros(
				(), device=positions_tn.device, dtype=positions_tn.dtype,
			)
		positions_all = self._append_static_positions(positions_tn)
		# mutual collision
		mutual_loss = self._collision_loss(positions_all) * self.w_collision

		# attraction
		attract_loss = positions_tn.sum() * 0.0
		for ev in self.attract:
			agents = ev[0]
			t_range = ev[1]
			pos_tn = self._attract_positions(
				param, float(t_range[0]), float(t_range[1]),
				self.cfg.loss_fps, agents,
			)
			attract_loss += self._attraction_loss(pos_tn)
		attract_loss = attract_loss * self.w_attract

		total = single_avg + mutual_loss + attract_loss

		if not poststep:
			if not getattr(self, "_printed_f0", False):
				print(f"[debug f0] single_avg={float(single_avg):.4e}  "
					  f"mutual={float(mutual_loss):.4e}  "
					  f"attract={float(attract_loss):.4e}  "
					  f"total={float(total):.4e}")
				self._printed_f0 = True
			return total

		self.loss_history['total'].append(float(total.item()))
		self.loss_history['single'].append(float(single_avg.item()))
		self.loss_history['mutual'].append(float(mutual_loss.item()))
		self.loss_history['attract'].append(float(attract_loss.item()))

		if getattr(self.cfg, 'vis_grad', False):
			if param.requires_grad:
				g_s_xy, g_s_u = self._multi_term_grad_xy_u(
					single_avg, param, retain_graph=True,
				)
				g_m_xy, g_m_u = self._multi_term_grad_xy_u(
					mutual_loss, param, retain_graph=True,
				)
				g_a_xy, g_a_u = self._multi_term_grad_xy_u(
					attract_loss, param, retain_graph=False,
				)
				self.loss_history['g_multi_single_xy'].append(g_s_xy)
				self.loss_history['g_multi_single_u'].append(g_s_u)
				self.loss_history['g_multi_mutual_xy'].append(g_m_xy)
				self.loss_history['g_multi_mutual_u'].append(g_m_u)
				self.loss_history['g_multi_attract_xy'].append(g_a_xy)
				self.loss_history['g_multi_attract_u'].append(g_a_u)
			else:
				for k in (
					'g_multi_single_xy', 'g_multi_single_u',
					'g_multi_mutual_xy', 'g_multi_mutual_u',
					'g_multi_attract_xy', 'g_multi_attract_u',
				):
					self.loss_history[k].append(0.0)

		return total

	def hessian(self, x):
		xt = torch.as_tensor(x, dtype=torch.float64).clone().detach()

		def eval_from_flat(flat_x):
			return self.probs[0]._compute_loss(flat_x)

		hess = torch.autograd.functional.hessian(eval_from_flat, xt)
		return scipy.sparse.csc_matrix(hess.detach().cpu().numpy())

	def _collision_loss(self, pos_tn):
		# pt shape: t,n,2  
		zero = pos_tn.sum() * 0.0
		if pos_tn.shape[1] < 2:
			return zero

		thres = self.d_mutual + 2 * self.agent_r
		with torch.no_grad():
			t_idx, i_idx, j_idx = dist_close(pos_tn, thres*2)

		p_i = pos_tn[t_idx, i_idx]
		p_j = pos_tn[t_idx, j_idx]
		d_pruned = torch.sum((p_i - p_j)**2, dim=-1) + 1e-8  # (T_pruned, N_pruned)
		# d_pruned = torch.norm(p_i - p_j, dim=-1) + 1e-8  # (T_pruned, N_pruned)

		if d_pruned.numel() == 0:
			return pos_tn.sum() * 0.0  # graph-connected zero. TODO: why sum?

		thres = self.d_mutual + 2 * self.agent_r
		b = self.smooth_hinge_beta
		deficit = F.softplus(b * (thres**2 - d_pruned)) / b
		return zero + (deficit).sum() # / float(pos_tn.shape[0])  # TODO: correct?

	def _attraction_loss(self, pos_tn):
		zero = pos_tn.sum() * 0.0
		d = d_triu(pos_tn)
		thres = self.d_attract + 2 * self.agent_r
		b = self.smooth_hinge_beta
		excess = F.softplus(b * (d**2 - thres**2)) / b
		return zero + (excess).sum() / pos_tn.shape[0]
		  # TODO: mean vs sum/shape0?

def optimize_multi(multi, param_init_flat_np,cfg):
	param_opt = None
	try:
		param_opt, _ = polysolve.minimize(
			multi, param_init_flat_np,
			{
				"solver": "Newton",
				# "solver": "L-BFGS",
				"max_iterations": cfg.max_iter,
				# "newton_decrement_tol": 1e-4,
				"grad_norm_tol": 1e-4,
				# "advanced": {
				#     "gradient_fd_eps": 1e-2,
				# },
				"allow_out_of_iterations": True,
				# "advanced":
				# {"f_delta_tol":1e-5}
			},
			{},
			log_level=polysolve.LogLevel.debug,
		)
	except (Exception, KeyboardInterrupt) as e:
		import traceback
		opt_error = e
		print("\n[optimization aborted]", type(e).__name__, ":", e)
		traceback.print_exc()
		print(f"collected {len(multi.loss_history['total'])} forward "
				f"evaluations before the abort -- still plotting.")

	if param_opt is None:
		print("[optimize_multi] fallback to initial params")
		param_opt = param_init_flat_np

	return param_opt


if __name__ == "__main__":
	pass