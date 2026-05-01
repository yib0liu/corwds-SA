import torch
import torch.nn.functional as F
import math

from bezier_curve import BezierUnpacker


def _lookup_slope_range(status_value, slope_ranges_by_status, tol=1e-6):
	for key, rng in slope_ranges_by_status.items():
		if abs(float(status_value) - float(key)) < tol:
			return rng
	raise KeyError(
		f"status value {status_value!r} not in slope_ranges_by_status; "
		f"known keys: {list(slope_ranges_by_status.keys())}"
	)


class Trajectory():
	def __init__(self, bezier, k, dt):
		self.bezier = bezier

		self.k = k  # (n frames), slope at each frame
		self.dt = dt  # physical time of one frame,  e.g., 0.033s for 30fps
		
		self.u = torch.zeros_like(k)  # accum dist mapping
		for i in range(1, len(k)):
			self.u[i] = self.u[i-1] + self.k[i-1] * self.dt

	def reparameterize(self, phys_t):
		"""
		t_vec: (N_query,) tensor of time samples, physics time
		"""
		n = torch.floor(phys_t / self.dt).long()
		n = torch.clamp(n, 0, len(self.k) - 1)
		s = self.u[n] + self.k[n] * (phys_t - n * self.dt)

		return s
	
	def evaluate_batch(self, c,t):
		"""
		phys_t_vec: (N_query,) tensor of time samples, physics time
		"""
		with torch.no_grad():
			self.bezier.build_LUT_hp(c)
		s=self.reparameterize(t)
		frac = self.bezier.s2frac(s)
		res = self.bezier.evaluate_hp(frac)

		return res

class Trajectory2():
	"""Same public interface as `Trajectory`, but u(t) -- the physical-time
	to arc-length mapping -- is itself a 1D C1-piecewise-cubic Bezier with
	one segment per frame (not a deterministic integral of `k`).

	Layout:
	  * u(0) = 0 is fixed.
	  * u(T_total) is a FREE variable (total distance is unknown a priori).
	  * `k` is kept only as a *soft* per-frame speed-range target via
	    `cfg.slope_ranges_by_status`; see `slope_range_loss`.
	"""

	def __init__(self, bezier, k, cfg, device='cpu'):
		"""Args:
			bezier: shared XY `BezierCubic` instance.
			k:      (n_frames,) status sequence (per-frame walk/idle).
			cfg:    `TrajOptConfig` -- reads `frame_dt`,
				`slope_loss_samples_per_frame`, `slope_loss_softplus_beta`,
				and `slope_ranges_by_status`.
			device: torch device for buffers.
		"""
		self.bezier = bezier                      # shared XY cubic
		self.k = k                                # (n_frames,) status seq
		self.cfg = cfg
		self.dt = float(cfg.frame_dt)
		self.n_frames = int(k.shape[0])
		self.T_total = self.n_frames * self.dt
		self.device = device
		self.slope_ranges_by_status = {
			float(key): (float(rng[0]), float(rng[1]))
			for key, rng in cfg.slope_ranges_by_status.items()
		}

		# 1D C1-cubic bezier for u(t). One segment per frame; P0 = 0 fixed,
		# P3 of the last segment is a free variable (free_end=True).
		self.u_unpacker = BezierUnpacker(
			n_segments=self.n_frames, p_start=0.0,
			dim=1, free_end=True, device=device,
		)
		self.n_u_vars = self.u_unpacker.n_vars
		# Current unpacked (n_frames, 4) control points. Must be (re)set via
		# `set_u_param(u_flat)` every forward pass so autograd sees the live
		# param tensor. Mirrors how `BezierCubic.build_LUT_hp` stashes the
		# XY control points.
		self.u_control_points = None

		# Per-frame slope bounds from the status sequence.
		k_min_list, k_max_list = [], []
		for ki in k.tolist():
			lo, hi = _lookup_slope_range(ki, self.slope_ranges_by_status)
			k_min_list.append(lo)
			k_max_list.append(hi)
		self.k_min = torch.tensor(k_min_list, dtype=torch.float64, device=device)
		self.k_max = torch.tensor(k_max_list, dtype=torch.float64, device=device)

	# ---------- stateful param entry ----------

	def set_u_param(self, u_flat):
		"""Unpack the flat u-param slice and stash the resulting
		(n_frames, 4) control points on self."""
		self.u_control_points = self.u_unpacker.unpack(u_flat)

	def _current_u_cps(self):
		if self.u_control_points is None:
			raise RuntimeError(
				"Trajectory2.u_control_points is unset; "
				"call `traj.set_u_param(u_flat)` before evaluating."
			)
		return self.u_control_points

	# ---------- u(t) evaluation ----------

	def _tau_and_seg(self, phys_t):
		"""Map physical time to (segment index, intra-segment tau in [0,1])."""
		seg = torch.floor(phys_t / self.dt).long()
		seg = torch.clamp(seg, 0, self.n_frames - 1)
		tau = (phys_t - seg.float() * self.dt) / self.dt
		tau = torch.clamp(tau, 0.0, 1.0)
		return seg, tau

	def reparameterize(self, phys_t):
		"""Evaluate u(phys_t). Returns (M,) in arc-length units on the XY curve."""
		u_cps = self._current_u_cps()
		seg, tau = self._tau_and_seg(phys_t)
		tau_col = tau.view(-1, 1)
		basis = self.bezier.basis_matrix(tau_col)            # (M, 4)
		cps = u_cps[seg]                                     # (M, 4)
		return (basis * cps).sum(dim=-1)

	def slope(self, phys_t):
		"""du/dt at physical times. The Bezier basis is w.r.t. tau =
		(t - seg*dt) / dt, so dtau/dt = 1/dt; divide the tau-derivative by dt."""
		u_cps = self._current_u_cps()
		seg, tau = self._tau_and_seg(phys_t)
		tau_col = tau.view(-1, 1)
		dbasis = self.bezier.basis_matrix_deriv(tau_col)     # (M, 4) in tau
		cps = u_cps[seg]
		return (dbasis * cps).sum(dim=-1) / self.dt

	# ---------- speed (soft) constraint ----------

	def slope_range_loss(self, samples_per_frame=None, softplus_beta=None):
		"""Smooth hinge penalizing du/dt outside [k_min[i], k_max[i]] per frame.
		Replaces hard ``relu`` with ``softplus(βx)/β``, which is C^1 (in fact
		C^∞) and converges to ``max(0, x)`` as β → +∞.

		``viol_lo = softplus(β(k_min - du/dt))/β``, ``viol_hi`` analogously;
		``loss = mean(viol_lo**2 + viol_hi**2)``.

		The caller multiplies by its own weight.
		"""
		samples_per_frame = int(self.cfg.slope_loss_samples_per_frame) if samples_per_frame is None else int(samples_per_frame)
		softplus_beta = float(self.cfg.slope_loss_softplus_beta) if softplus_beta is None else float(softplus_beta)
		u_cps = self._current_u_cps()
		taus = torch.linspace(
			0.0, 1.0 - 1.0 / samples_per_frame, samples_per_frame,
			device=u_cps.device,
		)
		ts = [i * self.dt + taus * self.dt for i in range(self.n_frames)]
		phys_t = torch.cat(ts, dim=0)

		du_dt = self.slope(phys_t)
		k_min_rep = self.k_min.repeat_interleave(samples_per_frame)
		k_max_rep = self.k_max.repeat_interleave(samples_per_frame)

		# viol_lo = torch.clamp(k_min_rep - du_dt, min=0.0)
		# viol_hi = torch.clamp(du_dt - k_max_rep, min=0.0)

		b = float(softplus_beta)
		# Scaled softplus: converges to relu; derivative = sigmoid(βx), never discontinuous
		viol_lo = F.softplus(b * (k_min_rep - du_dt)) / b
		viol_hi = F.softplus(b * (du_dt - k_max_rep)) / b
		return (viol_lo ** 2 + viol_hi ** 2).mean()

	# ---------- convenience init ----------

	def init_u_param(self):
		"""Least-squares best u-param vector that approximates the naive
		`u = cumsum(k) * dt` piecewise-linear schedule under a C1 cubic.

		For constant `k` (e.g. all-walking) the fit is exact. When `k`
		switches statuses, C1 continuity forbids slope jumps so lstsq
		finds the smoothest C1 cubic that best fits the piecewise-linear
		target control-point stack.

		Returns a (n_u_vars,) float tensor on `self.device`.
		"""
		u_target = torch.zeros(self.n_frames + 1, device=self.device)
		for i in range(self.n_frames):
			u_target[i + 1] = u_target[i] + float(self.k[i]) * self.dt   # walking k=1 and dt=1 guarantees by walking speed is 1 by default

		desired = torch.zeros(self.n_frames * 4, device=self.device)
		for i in range(self.n_frames):
			u0, u1 = u_target[i], u_target[i + 1]
			desired[i * 4 + 0] = u0
			desired[i * 4 + 1] = u0 + (u1 - u0) / 3.0
			desired[i * 4 + 2] = u0 + 2.0 * (u1 - u0) / 3.0
			desired[i * 4 + 3] = u1

		M = self.u_unpacker.M                         # (n_frames*4, n_u_vars)
		B = self.u_unpacker.B.squeeze(-1)             # (n_frames*4,)
		rhs = (desired - B).unsqueeze(-1)
		result = torch.linalg.lstsq(M, rhs)
		return result.solution.squeeze(-1)

	# ---------- combined eval: physical time -> XY ----------

	def evaluate_batch(self, c, t):
		"""XY position at physical times. Requires `set_u_param` to have
		been called so `self.u_control_points` is current.

		c : (n_xy_seg, 4, 2)  -- XY bezier control points.
		t : (M,) tensor       -- physical-time samples.
		"""
		with torch.no_grad():
			self.bezier.build_LUT_hp(c)
		s = self.reparameterize(t)
		frac = self.bezier.s2frac(s)
		return self.bezier.evaluate_hp(frac)

	def evaluate_deriv(self, c, t):
		"""XY position at physical times. Requires `set_u_param` to have
		been called so `self.u_control_points` is current.

		c : (n_xy_seg, 4, 2)  -- XY bezier control points.
		t : (M,) tensor       -- physical-time samples.
		"""
		with torch.no_grad():
			self.bezier.build_LUT_hp(c)
		s = self.reparameterize(t)
		frac = self.bezier.s2frac(s)
		return self.bezier.evaluate_hp_deriv(frac)
