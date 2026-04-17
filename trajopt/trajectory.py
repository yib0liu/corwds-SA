import torch
import math

class Trajectory():
	def __init__(self, bezier, k, dt):
		self.bezier = bezier
		self.k = k  # (n frames), slope at each frame
		self.dt = dt  # physical time of one frame,  e.g., 0.033s for 30fps
		
		self.u = torch.zeros_like(k)  # accum dist mapping
		for i in range(1, len(k)):
			self.u[i] = self.u[i-1] + self.k[i-1] * self.dt

	def evaluate(self, control_points, t):
		# t: (n_samples), dt bewteen each samples
		total_t = len(self.k) * self.dt
		assert(t<total_t)
		n = math.floor(t/self.dt)
		s = self.u[n] + self.k[n] * (t - n*self.dt)  # abslute dist, query curve

        # batch evaluate at a absolute dist s
		bezier_samples = self.bezier.evaluate(control_points).reshape(-1,2)  # (n_segments, n_samples, 2) -> (n_segments*n_samples, 2)
		accum = torch.zeros_like(len(bezier_samples))  # accum dist mapping
		for i in range(1, len(bezier_samples)):
			accum[i] = accum[i-1] + torch.norm(bezier_samples[i] - bezier_samples[i-1])
		
		for i in range(1, len(accum)):
			if accum[i] > s:
				break
		interp = bezier_samples[i-1] + (s - accum[i-1]) / (accum[i] - accum[i-1] + 1e-6) * (bezier_samples[i] - bezier_samples[i-1])
		return interp

	def evaluate_batch(self, control_points, t_vec):
		"""
		t_vec: (N_query,) tensor of time samples, physics time
		Returns: (N_query, 2) tensor of interpolated positions
		"""
		# 1. 将 t 映射到 物理距离 s
		n = torch.floor(t_vec / self.dt).long()
		n = torch.clamp(n, 0, len(self.k) - 1)
		s_vec = self.u[n] + self.k[n] * (t_vec - n * self.dt)

		# 2. 计算贝塞尔曲线的弧长查找表 (LUT)
		t = torch.linspace(0, 1, 100, device="cpu").view(-1,1)
		bezier_samples = self.bezier.evaluate(control_points, t)  # nesg, 100, 2

		# arc length (nseg, nsamples-1)
		inner_diffs = torch.norm(bezier_samples[:, 1:, :] - bezier_samples[:, :-1, :], dim=-1)
		# 求和得到每一段的物理长度: (nseg,)
		segment_lengths = inner_diffs.sum(dim=1)
		# 构造累积距离表 (nseg + 1,)
		accum = torch.cat([torch.zeros(1, device=t_vec.device), 
						torch.cumsum(segment_lengths, dim=0)])

		# 3. 查找 s_vec 落在哪个 segment
		indices = torch.searchsorted(accum, s_vec, side='right') - 1
		indices = torch.clamp(indices, 0, len(segment_lengths) - 1)

		# 4. 计算该 segment 内的局部进度 (local_s)
		# 这一步将全局物理距离 s 转化为该段贝塞尔曲线所需的 t (0~1)
		d0 = accum[indices]
		seg_len = segment_lengths[indices]
		# local_t 是 0 到 1 之间的值，对应贝塞尔曲线的参数
		local_t = (s_vec - d0) / (seg_len + 1e-6)
		local_t = torch.clamp(local_t, 0.0, 1.0)  #.view(-1,1)

		# 计算插值系数 (N_query, 1)
		# res = self.bezier.evaluate(selected_cp, local_t)

		# 构造基函数矩阵 (N_query, 4)
		t = local_t # (N_query, 1)
		b0 = (1 - t)**3
		b1 = 3 * ((1 - t)**2) * t
		b2 = 3 * (1 - t) * (t**2)
		b3 = t**3
		basis = torch.cat([b0, b1, b2, b3], dim=1) # (N_query, 4)

		# 5. 【修正】使用对应的控制点计算位置
		# 提取每个查询点对应的 4 个控制点: (N_query, 4, 2)
		selected_cp = control_points[indices].squeeze(dim=1)
		
		res = torch.einsum('ni,nij->nj', basis, selected_cp)		
		return res
	