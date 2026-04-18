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
	