import numpy as np
import torch
import sys
from pathlib import Path
from bezier_curve import BezierCubic
from bezier_unpacker import BezierUnpacker2DFreeEnd

from trajectory import Trajectory2
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)
torch.set_default_device("cpu")

CURRENT_DIR = Path(__file__).resolve().parent
PARENT_DIR = CURRENT_DIR.parent
TRAJOPT_DIR = PARENT_DIR / "world"

for p in [str(CURRENT_DIR), str(TRAJOPT_DIR)]:
	if p not in sys.path:
		sys.path.insert(0, p)

from world_config import WorldConfig

device = "cpu"


def vel_fd(traj, c, phys_t, eps=0.02):
	"""dp/dt_phys from position samples (post-processing)."""
	phys_t = torch.as_tensor(phys_t, device=traj.device, dtype=torch.float64).reshape(-1)
	eps = float(eps)
	T_end = float(traj.T_total)
	t_m = torch.clamp(phys_t - eps, 0.0, T_end)
	t_p = torch.clamp(phys_t + eps, 0.0, T_end)
	p_m = traj.evaluate_batch(c, t_m)
	p_p = traj.evaluate_batch(c, t_p)
	denom = (t_p - t_m).clamp_min(1e-12)
	return (p_p - p_m) / denom.unsqueeze(-1)


np.random.seed(0)
waypoints = np.stack([np.random.rand(2) * 40.0 for _ in range(6)], axis=0)
nseg = len(waypoints) - 1

p_second = waypoints[0] + 0.2 * (waypoints[1] - waypoints[0])

unpacker = BezierUnpacker2DFreeEnd(
	nseg, p_start=waypoints[0], p_second=p_second, device=device,
)

xy_param = unpacker.init_param(waypoints)
bezier = BezierCubic(device=device, lut_samples=100)
status_seq = torch.ones(10, dtype=torch.float64, device=device)
cfg = WorldConfig.from_json(
	str(PARENT_DIR / "world/files/club/world_config.json"),
)
tcfg = cfg.trajopt
traj = Trajectory2(bezier, k=status_seq, cfg=tcfg, device=device)

u_np = traj.init_u_param().detach().cpu().numpy().astype(np.float64)
c = unpacker.unpack(torch.tensor(xy_param, device=device))

# ----- optional: slope loss backward on u -----
u_train = torch.tensor(u_np, device=device, requires_grad=True)
traj.set_u_param(u_train)
loss = traj.slope_range_loss(samples_per_frame=1)
print("slope_range_loss", float(loss.item()))
loss.backward()
print("u grad norm", float(torch.norm(u_train.grad).item()))

# ----- visualize tangents: evaluate_deriv vs finite-diff physical velocity -----
u_vis = u_train.detach().clone()
traj.set_u_param(u_vis)

t_dense = torch.linspace(0.0, traj.T_total, 400, device=device)
pos_dense = traj.evaluate_batch(c, t_dense).detach().cpu().numpy()

n_arrows = 24
t_vis = torch.linspace(0.0, traj.T_total, n_arrows, device=device)
pos = traj.evaluate_batch(c, t_vis).detach().cpu().numpy()
v_deriv = traj.evaluate_deriv(c, t_vis).detach().cpu().numpy()
v_fd = vel_fd(traj, c, t_vis, eps=0.02).detach().cpu().numpy()

fig, ax = plt.subplots(1, 1, figsize=(8, 8))
ax.plot(pos_dense[:, 0], pos_dense[:, 1], color="0.7", lw=1.5, label="trajectory (evaluate_batch)")
ax.scatter(waypoints[:, 0], waypoints[:, 1], c="k", s=25, zorder=5, label="waypoints")

scale = 3.0
ax.quiver(
	pos[:, 0], pos[:, 1], v_deriv[:, 0], v_deriv[:, 1],
	angles="xy", scale_units="xy", scale=scale, color="C0", width=0.004,
	label="evaluate_deriv (∂p/∂local_t on LUT segment — not dp/dt_phys)",
)
ax.quiver(
	pos[:, 0], pos[:, 1], v_fd[:, 0], v_fd[:, 1],
	angles="xy", scale_units="xy", scale=scale, color="C3", width=0.004,
	label="finite diff dp/dt_phys (vel_fd in script)",
)

ax.set_aspect("equal", adjustable="box")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper left", fontsize=8)
ax.set_title(
	"Tangent comparison: blue = legacy evaluate_deriv; red = finite-diff physical velocity\n"
	"(same quiver scale; directions should match only if chain rule were correct)"
)
plt.tight_layout()
plt.show()
