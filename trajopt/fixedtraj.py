import numpy as np
import torch

class FixedProblem():
    def __init__(self, pt):
        self.fixed=True

        self.unpacker=FixedUnpacker()
        self.traj=FixedTrajectory(pt)
        self.n_vars=0

    def _split_param(self, param_flat_1d):
        return [],[]

    def _compute_loss(self, param, poststep=False):
        return 0.0

class FixedUnpacker:
	"""A dummy unpacker for TrajectoryPt that returns zero variables."""
	def __init__(self, device="cpu"):
		self.n_vars = 0
		self.device = device

	def unpack(self, param):
		return torch.zeros(0, dtype=torch.float64, device=self.device)

	def init_param(self, waypoints):
		return np.array([], dtype=np.float64)

class FixedTrajectory():
	def __init__(self , pt):
		self.pt = torch.as_tensor(pt, dtype=torch.float64).reshape(2)
		self.bezier = FakeBezier()

	def set_u_param(self, u_flat):
		pass

	def evaluate_batch_geo(self, c, t):
		T = int(t.shape[0])
		# repeat() does not accept -1 (unlike expand); need explicit dim sizes.
		return self.pt.unsqueeze(0).expand(T, 2).contiguous()

	def evaluate_batch(self, c, t):
		T = int(t.shape[0])
		return self.pt.unsqueeze(0).expand(T, 2).contiguous()

	def evaluate_deriv(self, c, t):
		T = int(t.shape[0])
		return torch.zeros(
			(T, 2), dtype=self.pt.dtype, device=self.pt.device,
		)

	def init_u_param(self):
		return torch.zeros(0, dtype=torch.float64)

	def reparameterize(self, t):
		return t


class FakeBezier():
	def __init__(self) -> None:
		pass

	def build_LUT_hp(self, c):
		pass

	def s2frac(self, s):
		return 1.0

	def frac2s(self, frac):
		return frac
	