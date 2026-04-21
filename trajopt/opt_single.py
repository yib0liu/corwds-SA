"""
Single-agent Bezier trajectory optimization.

Defines:
    * `BezierTrajectoryProblem` -- `polysolve.Problem` that penalizes wall
      proximity (via `clog`) and curve length along a cubic Bezier spline.
    * `make_single_agent_problem` -- thin wiring around the existing
      pipeline (plan_path -> init_param -> BezierUnpacker -> Trajectory)
      that returns a ready-to-optimize problem for one agent.

The `__main__` block runs a demo and plots the initial vs. optimized
trajectory on the museum map.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import polysolve

from bezier import BezierCubic, BezierUnpacker
from trajectory import Trajectory
from sdf_utils import build_vertex_sdf, sdf_interpolation_numpy, sdf_interpolation_torch

from utils import readfile, plan_path, init_param, clog


class BezierTrajectoryProblem(polysolve.Problem):
    def __init__(self, param_init, unpacker, trajectory, sdf, d0, v0, a0, weights,
                 n_samples=100):
        super().__init__()
        self.param = torch.tensor(param_init, device='cpu',
                                  dtype=torch.float32, requires_grad=True)
        self.unpacker = unpacker
        self.traj = trajectory
        self.sdf = torch.tensor(sdf, device='cpu', dtype=torch.float32)
        self.d0, self.v0, self.a0 = d0, v0, a0
        self.loss_history = {'total': [], 'hull': [], 'vel': [], 'accel': [], 'len': []}
        self.n_samples = n_samples

        self.w_len = weights[1]
        self.w_acc = weights[2]

    def _compute_loss(self, param_np):
        self.param.data = torch.from_numpy(param_np).to('cpu').float().view(-1, 2)
        if self.param.grad is not None:
            self.param.grad.zero_()

        c = self.unpacker.unpack(self.param)
        # t = torch.linspace(0, 15, 150, device='cpu')  # 15 sec, 150 samples
        # x = self.traj.evaluate_batch(c, t).reshape(-1, 2)
        t0 = torch.linspace(0, 1, self.n_samples, device='cpu').view(-1, 1)
        x0 = self.traj.bezier.evaluate(c, t0).reshape(-1, 2)
        acc = self.traj.bezier.second_derivative(c, t0).reshape(-1, 2)

        d = sdf_interpolation_torch(self.sdf, x0)
        loss1 = clog(d - self.d0).mean()  # wall distance penalty
        loss3 = acc.pow(2).sum(dim=-1).mean()
        loss4 = torch.norm(x0[1:] - x0[:-1], dim=1).sum()  # length penalty

        total_loss = loss1 + loss4 * self.w_len + loss3 * self.w_acc
        self.loss_history['total'].append(total_loss.item())
        self.loss_history['hull'].append(loss1.item())
        self.loss_history['len'].append(loss4.item())

        return total_loss

    def value(self, x_np):
        loss = self._compute_loss(x_np)
        return float(loss.item())

    def gradient(self, x_np):
        loss = self._compute_loss(x_np)
        loss.backward()
        return self.param.grad.cpu().numpy().flatten().astype(np.float64)

    def is_step_valid(self, x0, x1):
            p0 = torch.from_numpy(x0).float().view(-1, 2)
            p1 = torch.from_numpy(x1).float().view(-1, 2)
            
            num_checks = 5 
            with torch.no_grad():
                for i in range(1, num_checks + 1):
                    alpha = i / num_checks
                    p_mid = (1 - alpha) * p0 + alpha * p1
                    
                    c = self.unpacker.unpack(p_mid)
                    t0 = torch.linspace(0, 1, self.n_samples, device='cpu').view(-1, 1)
                    x0 = self.traj.bezier.evaluate(c, t0).reshape(-1, 2)

                    d = sdf_interpolation_torch(self.sdf, x0)
                    if torch.any(d <= self.d0 + 1e-5):
                        print(f"Step rejected: Minimum distance {d.min().item():.4f} <= d0")
                        return False 
            return True
        
    def max_step_size(self,x0,x1):
        p0 = torch.from_numpy(x0).float().view(-1, 2)
        p1 = torch.from_numpy(x1).float().view(-1, 2)
        
        num_checks = 5 
        last_alpha = 0
        with torch.no_grad():
            for i in range(1, num_checks + 1):
                alpha = i / num_checks
                p_mid = (1 - alpha) * p0 + alpha * p1
                
                c = self.unpacker.unpack(p_mid)
                t0 = torch.linspace(0, 1, self.n_samples, device='cpu').view(-1, 1)
                x0 = self.traj.bezier.evaluate(c, t0).reshape(-1, 2)

                d = sdf_interpolation_torch(self.sdf, x0)
                if torch.any(d <= self.d0 + 1e-5):
                    return last_alpha
                else:
                    last_alpha = alpha
            return 1.0


def make_single_agent_problem(gridnp, sdf, start_xy, end_xy,status_seq,
                              d0=1.0, v0=10.0, a0=10.0, weights=[1.0, 1.0, 1.0], n_samples=50,
                               frame_dt=1.0, device='cpu'):
    """Build a fully configured `BezierTrajectoryProblem` for one agent.

    Thin wrapper over the existing pipeline (`plan_path` -> `init_param` ->
    `BezierUnpacker` -> `Trajectory` -> `BezierTrajectoryProblem`). Start
    and end are per-agent float world coordinates; the map is shared.

    Returns (problem, waypoints).
    """
    waypoints = plan_path(gridnp, start_xy, end_xy)
    nseg = len(waypoints) - 1
    param = init_param(waypoints)
    unpacker = BezierUnpacker(nseg, waypoints[0], waypoints[-1], device=device)
    bezier = BezierCubic(device=device)
    traj = Trajectory(bezier, k=status_seq, dt=frame_dt)
    problem = BezierTrajectoryProblem(
        param, unpacker, traj, sdf,
        d0=d0, v0=v0, a0=a0, weights=weights, n_samples=n_samples,
    )
    return problem, waypoints


def plot_single_agent(problem, waypoints, sdf, param_init_np,
                      x_opt=None, world_size=30.0, dense_res=100, show=True):
    """Render initial trajectory + SDF background for a single agent.

    If `x_opt` (flat optimized param vector) is provided, also overlay the
    optimized trajectory, optimized control points, and the LUT sample
    scatter. Pass `x_opt=None` to plot only the initial state for debugging.
    """
    unpacker = problem.unpacker
    bezier = problem.traj.bezier
    traj = problem.traj
    nseg = len(waypoints) - 1

    with torch.no_grad():
        c_init = unpacker.unpack(torch.tensor(param_init_np, dtype=torch.float32))
        t = torch.linspace(0, 1, 50).view(-1, 1)
        path_init = bezier.evaluate(c_init, t).cpu().numpy()  # (nseg, 50, 2)

        c_opt = None
        path_opt = None
        opt_sdf = None
        if x_opt is not None:
            c_opt = unpacker.unpack(torch.from_numpy(x_opt).float().view(-1, 2))
            path_opt = bezier.evaluate(c_opt, t).cpu().numpy()
            opt_sdf = sdf_interpolation_numpy(sdf, path_opt.reshape(-1, 2), world_size)

    plt.figure(figsize=(12, 10))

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

    if opt_sdf is not None:
        vmin = min(Zd.min(), opt_sdf.min())
        vmax = max(Zd.max(), opt_sdf.max())
    else:
        vmin, vmax = Zd.min(), Zd.max()

    im = plt.pcolormesh(Xd, Yd, Zd, cmap='RdBu',
                        vmin=vmin, vmax=vmax, alpha=0.5, shading='auto')
    plt.colorbar(im, label='SDF Value (Dynamic Sync)')
    plt.scatter(Xv, Yv, c=sdf, cmap='RdBu',
                vmin=vmin, vmax=vmax, s=10, edgecolors='k', linewidths=0.1)
    plt.contour(Xd, Yd, Zd, levels=[0], colors='black', linewidths=1.5)
    plt.gca().set_aspect('equal')

    plt.plot(waypoints[:, 0], waypoints[:, 1], 'o--', color='g',
             markersize=1, label='waypoints')
    for i in range(nseg):
        plt.plot(path_init[i, :, 0], path_init[i, :, 1], 'r--', alpha=0.5,
                 label='Initial trajectory' if i == 0 else "")
        if path_opt is not None:
            plt.plot(path_opt[i, :, 0], path_opt[i, :, 1], 'b--', linewidth=2,
                     label='Optimized trajectory' if i == 0 else "")

    c_init_ = c_init.reshape(-1, 2)
    plt.scatter(c_init_[:, 0], c_init_[:, 1], s=20, c='r', marker='o',
                label="Initial control points")
    if c_opt is not None:
        c_opt_ = c_opt.reshape(-1, 2)
        plt.scatter(c_opt_[:, 0], c_opt_[:, 1], s=20, c='b', marker='x',
                    label="Optimized control points")

        tttt = torch.linspace(0, 15, 15)
        bezier.build_LUT_hp(c_opt)
        xxx = traj.evaluate_batch(c_opt, tttt).reshape(-1, 2)
        plt.scatter(xxx[:, 0], xxx[:, 1], s=30, c='g', marker='o')

    plt.legend()
    plt.tight_layout()
    if show:
        plt.show()


if __name__ == "__main__":
    # Set to False to skip optimization and inspect only the initial state
    # (A* waypoints + init_param Bezier handles) -- useful for debugging
    # start/end placement or `init_param` feasibility.
    RUN_OPTIMIZE = True

    # Start / end in world coordinates (floats) -- per-agent, not baked
    # into the map. They are rounded to the nearest grid cell inside the
    # planner.
    start_xy = (2.0, 13.0)
    end_xy = (24.0, 17.0)

    gridnp, gridnp_binary = readfile('./files/museum2_map1.txt')
    sdf = build_vertex_sdf(gridnp_binary)
    print("SDF shape:", sdf.shape)

    status_seq = torch.tensor([1.0] * 15, dtype=torch.float32)

    problem, waypoints = make_single_agent_problem(
        gridnp, sdf, start_xy, end_xy,status_seq,
        d0=1.0, v0=10.0, a0=10.0, n_samples=50,
    )
    param_init_np = problem.param.detach().cpu().numpy().copy()
    print("Waypoints:", waypoints.shape, " total vars:", param_init_np.size)

    x_opt = None
    if RUN_OPTIMIZE:
        print("Starting polysolve optimization...")
        x_opt, _ = polysolve.minimize(
            problem,
            param_init_np.flatten(),
            {
                "solver": "L-BFGS",
                "max_iterations": 200,
                "grad_norm": 1e-4,
                "advanced": {
                    "gradient_fd_eps": 1e-2,
                },
            },
            {},
            log_level=polysolve.LogLevel.debug,
        )
        print("x_opt shape:", np.asarray(x_opt).shape)
    else:
        print("RUN_OPTIMIZE=False -- plotting initial trajectory only.")

    plot_single_agent(problem, waypoints, sdf, param_init_np, x_opt=x_opt)
