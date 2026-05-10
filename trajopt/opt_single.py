import numpy as np
import torch
import polysolve
import scipy.sparse
from sdf_utils import sdf_interpolation_torch
from utils import clog

torch.set_default_dtype(torch.float64)
torch.set_default_device("cpu")

class BezierTrajectoryProblem(polysolve.Problem):
	"""Per-agent problem. Its flat parameter vector concatenates the XY
	control-point variables (2D) with the u(t) control-point variables
	(1D, one cubic Bezier segment per frame).

		flat param layout = [ xy_flat (2 * n_xy_vars scalars),
							  u_flat  (n_u_vars scalars) ]
	"""

	def __init__(self, unpacker, trajectory, sdf, n_xy_vars, cfg, target):
		"""Args:
			unpacker: `BezierUnpacker2DFixEnd` for the XY curve.
			trajectory: `Trajectory2` driving the u(t) reparam.
			sdf: vertex SDF tensor / array of the map.
			n_xy_vars: number of XY free-variable rows.
			cfg: `TrajOptConfig` -- reads `d_wall`, `v_max`, `a_max`,
				`weights`, `bezier_eval_samples`, `wall_barrier_x0`,
				`max_step_num_checks`, `max_step_num_iters`.
		"""
		super().__init__()
		self.fixed = False
		
		self.cfg = cfg
		self.unpacker = unpacker
		self.traj = trajectory
		self.device = torch.device(trajectory.device)
		self.sdf = torch.as_tensor(sdf, device=self.device, dtype=torch.float64)

		# Cached for hot-path access (avoid attribute walks per loss call).
		self.d0 = float(cfg.d_wall)
		self.a0 = float(cfg.a_max)
		self.n_samples = int(cfg.bezier_eval_samples)
		self.wall_barrier_x0 = float(cfg.wall_barrier_x0)
		self.target = torch.as_tensor(target, device=self.device, dtype=torch.float64).view(2)
		self.max_step_num_checks = int(cfg.max_step_num_checks)
		self.max_step_num_iters = int(cfg.max_step_num_iters)

		self.n_xy_vars = int(n_xy_vars)                  # rows of xy param (2D)
		self.n_u_vars = int(trajectory.n_u_vars)         # scalars of u param
		self.n_vars = 2 * self.n_xy_vars + self.n_u_vars

		weights = cfg.weights
		self.w_len = weights[1]
		self.w_acc = weights[2]
		self.w_slope = weights[3] if len(weights) > 3 else 1.0
		self.w_target = weights[5]

		self._len = None

		self.loss_history = {
			'total': [], 'hull': [], 'vel': [], 'accel': [], 'len': [],
			'slope': [], 'target': [],
			# Per-loss grad norms split by parameter block.
			'g_hull_xy': [], 'g_hull_u': [],
			'g_len_xy': [], 'g_len_u': [],
			'g_slope_xy': [], 'g_slope_u': [],
			'g_target_xy': [], 'g_target_u': [],
		}

	def _split_param(self, param_flat_1d):
		"""Returns (xy_flat (N_xy, 2), u_flat (N_u,))."""
		split = 2 * self.n_xy_vars
		xy_flat = param_flat_1d[:split].view(-1, 2)
		u_flat = param_flat_1d[split:]
		return xy_flat, u_flat

	def _compute_loss(self, param, poststep=False):
		xy_flat, u_flat = self._split_param(param)
		c = self.unpacker.unpack(xy_flat)
		self.traj.set_u_param(u_flat)

		t0 = torch.linspace(0, 1, self.n_samples, device=self.device).view(-1, 1)
		x0 = self.traj.bezier.evaluate(c, t0).reshape(-1, 2)
		# acc = self.traj.bezier.second_derivative(c, t0).reshape(-1, 2)

		d = sdf_interpolation_torch(self.sdf, x0)
		loss1 = clog(d - self.d0, x0=self.wall_barrier_x0).mean()           # wall distance
		with torch.no_grad():
			if not self._len:
				self._len = torch.norm(x0[-1] - x0[0])**2

		displacement = self._len
		
		# loss4 = torch.norm(torch.relu((torch.norm(x0[1:] - x0[:-1], dim=1).sum() - displacement) / (displacement + 1e-8))) * self.w_len      # length
	
		loss4 = torch.sum((x0[1:, :] - x0[:-1, :])**2, dim=1).sum() / (displacement + 1e-8) * self.w_len      # length
		# loss4 = torch.norm(x0[1:] - x0[:-1], dim=1).pow(2).sum() / (displacement + 1e-8) * self.w_len      # length
		loss5 = self.traj.slope_range_loss() * self.w_slope            # u slope hinge
		# loss6 = torch.sum((x0[-1] - self.target)**2).sum()  *  self.w_target
		loss6 = torch.sum((c[-1,-1,:] - self.target)**2).sum()  *  self.w_target

		total_loss = loss1 + loss4 + loss6 + loss5 #loss1 + loss4 + loss5 + loss6

		if not poststep:
			return total_loss

		self.loss_history['total'].append(total_loss.item())
		self.loss_history['hull'].append(loss1.item())
		self.loss_history['len'].append(loss4.item())
		self.loss_history['slope'].append(loss5.item())
		self.loss_history['target'].append(loss6.item())
		if self.cfg.vis_grad:
			if param.requires_grad:
				split = 2 * self.n_xy_vars

				def _append_grad_norm(loss_term, key_xy, key_u, retain_graph=True):
					g = torch.autograd.grad(
						loss_term, param, retain_graph=retain_graph, allow_unused=True
					)[0]
					if g is None:
						self.loss_history[key_xy].append(0.0)
						self.loss_history[key_u].append(0.0)
						return
					g_xy = g[:split]
					g_u = g[split:]
					self.loss_history[key_xy].append(float(torch.norm(g_xy).item()))
					self.loss_history[key_u].append(float(torch.norm(g_u).item()))

				_append_grad_norm(loss1, 'g_hull_xy', 'g_hull_u', retain_graph=True)
				_append_grad_norm(loss4, 'g_len_xy', 'g_len_u', retain_graph=True)
				_append_grad_norm(loss5, 'g_slope_xy', 'g_slope_u', retain_graph=True)
				_append_grad_norm(loss6, 'g_target_xy', 'g_target_u', retain_graph=True)
			else:
				# Keep history lengths aligned even if called without grad tracking.
				for k in (
					'g_hull_xy', 'g_hull_u', 'g_len_xy', 'g_len_u',
					'g_slope_xy', 'g_slope_u', 'g_target_xy', 'g_target_u',
				):
					self.loss_history[k].append(0.0)

		return total_loss

	def post_step(self, iter_num, solver_info, x, grad):
		if self.cfg.vis_grad:
			param = torch.from_numpy(x).to(self.device, dtype=torch.float64).requires_grad_(True)
		else:
			param = torch.from_numpy(x).to(self.device, dtype=torch.float64).requires_grad_(False)
		self._compute_loss(param, True)

	def value(self, x_np):
		param = torch.from_numpy(x_np).to(self.device, dtype=torch.float64).requires_grad_(False)
		loss = self._compute_loss(param)
		return float(loss.item())

	def gradient(self, x):
		xt = torch.as_tensor(x, dtype=torch.float64).clone().detach()
		xt.requires_grad_(True)
		value = self._eval(xt)
		(grad,) = torch.autograd.grad(value, xt)
		return grad.detach().cpu().numpy()


	def hessian(self, x):
		xt = torch.as_tensor(x, dtype=torch.float64).clone().detach()

		def eval_from_flat(flat_x):
			return self._eval(flat_x)

		hess = torch.autograd.functional.hessian(eval_from_flat, xt)
		return scipy.sparse.csc_matrix(hess.detach().cpu().numpy())
		
	def max_step_size(self, x0, x1):
		p0 = torch.from_numpy(x0).to(self.device, dtype=torch.float64)
		p1 = torch.from_numpy(x1).to(self.device, dtype=torch.float64)

		t0 = torch.linspace(0, 1, self.n_samples, device=self.device).view(-1, 1)
		xy0, _ = self._split_param(p0)
		c = self.unpacker.unpack(xy0)
		x0_curve = self.traj.bezier.evaluate(c, t0).reshape(-1, 2)

		num_checks = self.max_step_num_checks
		num_iters = self.max_step_num_iters
		alpha = 1

		with torch.no_grad():
			for _ in range(num_iters):
				end = alpha * p1 + (1 - alpha) * p0
				xy_e, _ = self._split_param(end)
				c = self.unpacker.unpack(xy_e)
				x = self.traj.bezier.evaluate(c, t0).reshape(-1, 2)

				found = False
				for t in range(1, num_checks + 1):
					xt = t / num_checks * x0_curve + (1 - t / num_checks) * x
					d = sdf_interpolation_torch(self.sdf, xt)
					if torch.any(d <= 1e-5):
					# if torch.any(d <= self.d0 + 1e-5):
						found = True
						alpha /= 2
						break

				if not found:
					return alpha
		# Do not return exact zero: polysolve's CCD line search stalls if every
		# blend still clips the SDF gate (common when the start iterate is deep
		# in penalty but clog still provides gradients). A tiny step keeps the
		# linesearch alive; clog remains the actual wall penalty.
		return max(float(alpha), 1e-10)


# def plot_single_agent(problem, waypoints, sdf, param_init_np,
#                       x_opt=None, world_size=30.0, dense_res=100, show=True):
#     """Render initial trajectory + SDF background for a single agent.

#     If `x_opt` (flat optimized param vector) is provided, also overlay the
#     optimized trajectory, optimized control points, and the LUT sample
#     scatter. Pass `x_opt=None` to plot only the initial state for debugging.
#     """
#     unpacker = problem.unpacker
#     bezier = problem.traj.bezier
#     traj = problem.traj
#     nseg = len(waypoints) - 1

#     with torch.no_grad():
#         init_flat = torch.from_numpy(
#             np.asarray(param_init_np, dtype=np.float64)
#         ).to(problem.device)
#         xy_init, _ = problem._split_param(init_flat)
#         c_init = unpacker.unpack(xy_init)
#         t = torch.linspace(0, 1, 50, device=problem.device).view(-1, 1)
#         path_init = bezier.evaluate(c_init, t).cpu().numpy()  # (nseg, 50, 2)

#         c_opt = None
#         path_opt = None
#         opt_sdf = None
#         if x_opt is not None:
#             opt_flat = torch.from_numpy(
#                 np.asarray(x_opt, dtype=np.float64)
#             ).to(problem.device)
#             xy_opt, u_opt = problem._split_param(opt_flat)
#             c_opt = unpacker.unpack(xy_opt)
#             traj.set_u_param(u_opt)
#             path_opt = bezier.evaluate(c_opt, t).cpu().numpy()
#             opt_sdf = sdf_interpolation_numpy(sdf, path_opt.reshape(-1, 2), world_size)

#     plt.figure(figsize=(12, 10))

#     xd = np.linspace(0, world_size, dense_res)
#     yd = np.linspace(0, world_size, dense_res)
#     Xd, Yd = np.meshgrid(xd, yd)
#     Zd = sdf_interpolation_numpy(
#         sdf, np.stack([Xd.ravel(), Yd.ravel()], axis=1), world_size,
#     ).reshape(dense_res, dense_res)

#     H_v, W_v = sdf.shape
#     x_v = np.linspace(0, world_size, W_v)
#     y_v = np.linspace(0, world_size, H_v)
#     Xv, Yv = np.meshgrid(x_v, y_v)

#     if opt_sdf is not None:
#         vmin = min(Zd.min(), opt_sdf.min())
#         vmax = max(Zd.max(), opt_sdf.max())
#     else:
#         vmin, vmax = Zd.min(), Zd.max()

#     im = plt.pcolormesh(Xd, Yd, Zd, cmap='RdBu',
#                         vmin=vmin, vmax=vmax, alpha=0.5, shading='auto')
#     plt.colorbar(im, label='SDF Value (Dynamic Sync)')
#     plt.scatter(Xv, Yv, c=sdf, cmap='RdBu',
#                 vmin=vmin, vmax=vmax, s=10, edgecolors='k', linewidths=0.1)
#     plt.contour(Xd, Yd, Zd, levels=[0], colors='black', linewidths=1.5)
#     plt.gca().set_aspect('equal')

#     plt.plot(waypoints[:, 0], waypoints[:, 1], 'o--', color='g',
#              markersize=1, label='waypoints')
#     for i in range(nseg):
#         plt.plot(path_init[i, :, 0], path_init[i, :, 1], 'r--', alpha=0.5,
#                  label='Initial trajectory' if i == 0 else "")
#         if path_opt is not None:
#             plt.plot(path_opt[i, :, 0], path_opt[i, :, 1], 'b--', linewidth=2,
#                      label='Optimized trajectory' if i == 0 else "")

#     c_init_ = c_init.reshape(-1, 2).cpu().numpy()
#     plt.scatter(c_init_[:, 0], c_init_[:, 1], s=20, c='r', marker='o',
#                 label="Initial control points")
#     if c_opt is not None:
#         c_opt_ = c_opt.reshape(-1, 2).cpu().numpy()
#         plt.scatter(c_opt_[:, 0], c_opt_[:, 1], s=20, c='b', marker='x',
#                     label="Optimized control points")

#         tttt = torch.linspace(0, 15, 15, device=problem.device)
#         xxx = traj.evaluate_batch(c_opt, tttt).reshape(-1, 2).cpu().numpy()
#         plt.scatter(xxx[:, 0], xxx[:, 1], s=30, c='g', marker='o')

#     plt.legend()
#     plt.tight_layout()
#     if show:
#         plt.show()


# if __name__ == "__main__":
#     DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print("Using device:", DEVICE)

#     # Set to False to skip optimization and inspect only the initial state
#     # (A* waypoints + BezierUnpacker2DFixEnd.init_param) -- useful for debugging
#     # start/end placement or initial feasibility.
#     RUN_OPTIMIZE = True
#     PLOT_WORLD_SIZE = 30.0
#     PLOT_DENSE_RES = 100

#     # Per-agent inputs (rounded to nearest grid cell inside the planner).
#     start_xy = (2.0, 13.0)
#     end_xy = (24.0, 17.0)
#     status_seq = torch.tensor([1.0] * 15, dtype=torch.float64, device=DEVICE)

#     # Single source of truth for every algorithmic hyperparameter.
#     # Loaded from JSON; override individual fields by mutating `cfg` here.
#     CONFIG_JSON = './files/trajopt_config.json'
#     cfg = TrajOptConfig.from_json(CONFIG_JSON)
#     cfg.weights = [1.0, 0.001, 1.0, 1.0, 0.0]   # single-agent ignores idx 0 / 4

#     gridnp, gridnp_binary = readfile('./files/museum2_map1.txt')
#     sdf = build_vertex_sdf(gridnp_binary)
#     print("SDF shape:", sdf.shape)

#     problem, param, waypoints = make_single_agent_problem(
#         gridnp, sdf, cfg, start_xy, end_xy, status_seq,
#         device=DEVICE,
#     )
#     param_init_np = param.copy()
#     print("Waypoints:", waypoints.shape, " total vars:", param_init_np.size)

#     x_opt = None
#     if RUN_OPTIMIZE:
#         print("Starting polysolve optimization...")
#         x_opt, _ = polysolve.minimize(
#             problem,
#             param_init_np.flatten(),
#             {
#                 "solver": "L-BFGS",
#                 "max_iterations": 200,
#                 "grad_norm_tol": 1e-4,
#                 "advanced": {
#                     "gradient_fd_eps": 1e-2,
#                 },
#                 "allow_out_of_iterations": True,
#             },
#             {},
#             log_level=polysolve.LogLevel.debug,
#         )
#         print("x_opt shape:", np.asarray(x_opt).shape)
#     else:
#         print("RUN_OPTIMIZE=False -- plotting initial trajectory only.")

#     plot_single_agent(
#         problem, waypoints, sdf, param_init_np, x_opt=x_opt,
#         world_size=PLOT_WORLD_SIZE, dense_res=PLOT_DENSE_RES,
#     )
