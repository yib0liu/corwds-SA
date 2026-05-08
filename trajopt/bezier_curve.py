import torch

class BezierCubic():
	def __init__(self, device="cpu", lut_samples=100):
		self.device = device
		self.lut_samples = int(lut_samples)
		self.control_points = None
		self.accum = None
		self.t_table = None
		self.total_length = None

	def basis_matrix(self, t):
		b0 = (1 - t)**3
		b1 = 3 * ((1 - t)**2) * t
		b2 = 3 * (1 - t) * (t**2)
		b3 = t**3
		return torch.cat([b0, b1, b2, b3], dim=1)  # (n_samples, 4)
	

	def evaluate(self, control_points, t):
		"""
		control_points: (n_segments, 4, 2)
		Returns: (n_segments, n_samples, 2)
		"""
		basis_matrix = self.basis_matrix(t)
		# (n_samples, 4) @ (n_segments, 4, 2) -> (n_segments, n_samples, 2)
		return basis_matrix @ control_points
		
	def basis_matrix_deriv(self, t):
		d0 = -3 * (1 - t)**2
		d1 = -6*(1-t)*t + 3*(1-t)**2
		d2 = -3*t**2+6*(1-t)*t
		d3 = 3*t**2
		# d0 = -3 * (1 - t)**2
		# d1 = 3 * (1 - t) * (1 - 3 * t)
		# d2 = 3 * t * (2 - 3 * t)
		# d3 = 3 * t**2
		return torch.cat([d0, d1, d2, d3], dim=1)  # (n_samples, 4)

	def derivative(self, control_points, t):
		"""
		control_points: (n_segments, 4, 2)
		Returns: (n_segments, n_samples, 2)  -- dp/dt
		"""
		basis_matrix = self.basis_matrix_deriv(t)
		return basis_matrix @ control_points

	def basis_matrix_second_deriv(self, t):
		dd0 = 6 * (1 - t)
		dd1 = 6 * (3 * t - 2)
		dd2 = 6 * (1 - 3 * t)
		dd3 = 6 * t
		return torch.cat([dd0, dd1, dd2, dd3], dim=1)  # (n_samples, 4)

	def second_derivative(self, control_points, t):
		"""
		control_points: (n_segments, 4, 2)
		Returns: (n_segments, n_samples, 2)  -- d^2 p / dt^2
		"""
		basis_matrix = self.basis_matrix_second_deriv(t)
		return basis_matrix @ control_points
	
	def build_LUT_hp(self,control_points):
		self.control_points=control_points
		t_samples = torch.linspace(0, 1, self.lut_samples, device=self.device).view(-1, 1)
		bezier_samples = self.evaluate(control_points, t_samples)  # (nseg, lut_samples, 2)
		
		# (nseg * lut_samples, 2)
		all_samples = bezier_samples.reshape(-1, 2)
		inner_diffs = torch.norm(all_samples[1:] - all_samples[:-1], dim=-1)
		# (nseg * 100,)
		self.accum = torch.cat([torch.zeros(1, device=self.device), torch.cumsum(inner_diffs, dim=0)])
		
		self.total_length = self.accum[-1].item()
		self.accum /= self.total_length
		self.t_table = torch.linspace(0, control_points.shape[0], self.accum.shape[0], device=self.device)

	def s2frac(self, s):
		assert(self.total_length is not None)
		frac = s / self.total_length
		return frac

	def evaluate_hp_deriv(self,frac):
		frac = torch.clamp(frac, 0.0, 1.0)

		assert(self.accum is not None)
		indices = torch.searchsorted(self.accum, frac, side='right') - 1
		indices = torch.clamp(indices, 0, len(self.accum) - 2)
		
		s0, s1 = self.accum[indices], self.accum[indices + 1]
		t0, t1 = self.t_table[indices], self.t_table[indices + 1]
		global_t = t0 + (frac - s0) / (s1 - s0 + 1e-8) * (t1 - t0)

		seg_indices = torch.floor(global_t).long()
		seg_indices = torch.clamp(seg_indices, 0, self.control_points.shape[0] - 1)
		local_t = (global_t - seg_indices.to(dtype=torch.float64)).view(-1, 1)

		basis = self.basis_matrix_deriv(local_t)  # (N, 4)
		selected_cp = self.control_points[seg_indices]  # (N, 4, 2)
		res = torch.matmul(basis.unsqueeze(1), selected_cp).squeeze(1)
		return res

	def evaluate_hp(self,frac):
		frac = torch.clamp(frac, 0.0, 1.0)

		assert(self.accum is not None)
		indices = torch.searchsorted(self.accum, frac, side='right') - 1
		indices = torch.clamp(indices, 0, len(self.accum) - 2)
		
		s0, s1 = self.accum[indices], self.accum[indices + 1]
		t0, t1 = self.t_table[indices], self.t_table[indices + 1]
		global_t = t0 + (frac - s0) / (s1 - s0 + 1e-8) * (t1 - t0)

		seg_indices = torch.floor(global_t).long()
		seg_indices = torch.clamp(seg_indices, 0, self.control_points.shape[0] - 1)
		local_t = (global_t - seg_indices.to(dtype=torch.float64)).view(-1, 1)

		basis = self.basis_matrix(local_t)  # (N, 4)
		selected_cp = self.control_points[seg_indices]  # (N, 4, 2)
		res = torch.matmul(basis.unsqueeze(1), selected_cp).squeeze(1)
		return res

	def split(self,frac):
		frac = torch.clamp(frac, 0.0, 1.0)
		assert(self.accum is not None)
		indices = torch.searchsorted(self.accum, frac, side='right') - 1
		indices = torch.clamp(indices, 0, len(self.accum) - 2)
		
		s0, s1 = self.accum[indices], self.accum[indices + 1]
		t0, t1 = self.t_table[indices], self.t_table[indices + 1]
		global_t = t0 + (frac - s0) / (s1 - s0 + 1e-8) * (t1 - t0)

		seg_indices = torch.floor(global_t).long()
		seg_indices = torch.clamp(seg_indices, 0, self.control_points.shape[0] - 1)
		local_t = (global_t - seg_indices.to(dtype=torch.float64)).view(-1, 1)

		seg_idx=seg_indices[0]
		t_eval = local_t[0]
		cp = self.control_points[seg_idx] # 4,2
		P0=cp[0]
		P1=cp[1]
		P2=cp[2]
		P3=cp[3]
		t = t_eval.item()

		A = (1 - t) * P0 + t * P1
		B = (1 - t) * P1 + t * P2
		C = (1 - t) * P2 + t * P3
		D = (1 - t) * A + t * B
		E = (1 - t) * B + t * C
		Q = (1 - t) * D + t * E
		# left = [P0, A, D, Q]
		right = [Q, E, C, P3]
		return right