"""
Single-agent Bezier trajectory optimization.

Defines:
    * `BezierTrajectoryProblem` -- `polysolve.Problem` that penalizes wall
      proximity (via `clog`) and curve length along a cubic Bezier spline.
    * `make_single_agent_problem` -- thin wiring around the existing
      pipeline (plan_path -> BezierUnpacker2DFixEnd.init_param -> Trajectory)
      that returns a ready-to-optimize problem for one agent.

The `__main__` block runs a demo and plots the initial vs. optimized
trajectory on the museum map.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import polysolve

from bezier_curve import BezierCubic
from bezier_unpacker import BezierUnpacker2DFixEnd, BezierUnpacker2DFreeEnd
from config import TrajOptConfig
from trajectory import Trajectory2
from sdf_utils import build_vertex_sdf, sdf_interpolation_numpy, sdf_interpolation_torch
from fixedtraj import FixedProblem
from utils import readfile, plan_path, clog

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

        self.loss_history = {
            'total': [], 'hull': [], 'vel': [], 'accel': [], 'len': [],
            'slope': [], 'target': [],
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
        # loss3 = acc.pow(2).sum(dim=-1).mean() * self.w_acc                  # accel smoothness
        loss4 = torch.norm(x0[1:] - x0[:-1], dim=1).sum() * self.w_len      # length
        loss5 = self.traj.slope_range_loss() * self.w_slope            # u slope hinge
        loss6 = torch.norm(x0[-1] - self.target).sum() *  self.w_target

        total_loss = loss1 + loss4 + loss5 + loss6

        if not poststep:
            return total_loss

        self.loss_history['total'].append(total_loss.item())
        self.loss_history['hull'].append(loss1.item())
        self.loss_history['len'].append(loss4.item())
        self.loss_history['slope'].append(loss5.item())
        self.loss_history['target'].append(loss6.item())

        return total_loss

    def post_step(self, iter_num, solver_info, x, grad):
        param = torch.from_numpy(x).to(self.device, dtype=torch.float64).requires_grad_(False)
        self._compute_loss(param, True)

    def value(self, x_np):
        param = torch.from_numpy(x_np).to(self.device, dtype=torch.float64).requires_grad_(False)
        loss = self._compute_loss(param)
        return float(loss.item())

    def gradient(self, x_np):
        param = torch.from_numpy(x_np).to(self.device, dtype=torch.float64).requires_grad_(True)
        loss = self._compute_loss(param)
        loss.backward()
        return param.grad.cpu().numpy().flatten().astype(np.float64)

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


def make_single_agent_problem(gridnp, sdf, cfg, start, end, status_seq,
                              p_second=None, device='cpu'):
    waypoints = plan_path(gridnp, start, end, cfg.wp_seg)
    waypoints = waypoints.astype(np.float64, copy=True)
    waypoints[0] = np.asarray(start, dtype=np.float64)  # exact start
    waypoints[-1] = np.asarray(end, dtype=np.float64)  # exact end

    nseg = len(waypoints) - 1

    if nseg == 0:
        problem = FixedProblem(start)
        return problem, np.array([]), waypoints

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
        init_flat = torch.from_numpy(
            np.asarray(param_init_np, dtype=np.float64)
        ).to(problem.device)
        xy_init, _ = problem._split_param(init_flat)
        c_init = unpacker.unpack(xy_init)
        t = torch.linspace(0, 1, 50, device=problem.device).view(-1, 1)
        path_init = bezier.evaluate(c_init, t).cpu().numpy()  # (nseg, 50, 2)

        c_opt = None
        path_opt = None
        opt_sdf = None
        if x_opt is not None:
            opt_flat = torch.from_numpy(
                np.asarray(x_opt, dtype=np.float64)
            ).to(problem.device)
            xy_opt, u_opt = problem._split_param(opt_flat)
            c_opt = unpacker.unpack(xy_opt)
            traj.set_u_param(u_opt)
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

    c_init_ = c_init.reshape(-1, 2).cpu().numpy()
    plt.scatter(c_init_[:, 0], c_init_[:, 1], s=20, c='r', marker='o',
                label="Initial control points")
    if c_opt is not None:
        c_opt_ = c_opt.reshape(-1, 2).cpu().numpy()
        plt.scatter(c_opt_[:, 0], c_opt_[:, 1], s=20, c='b', marker='x',
                    label="Optimized control points")

        tttt = torch.linspace(0, 15, 15, device=problem.device)
        xxx = traj.evaluate_batch(c_opt, tttt).reshape(-1, 2).cpu().numpy()
        plt.scatter(xxx[:, 0], xxx[:, 1], s=30, c='g', marker='o')

    plt.legend()
    plt.tight_layout()
    if show:
        plt.show()


if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", DEVICE)

    # Set to False to skip optimization and inspect only the initial state
    # (A* waypoints + BezierUnpacker2DFixEnd.init_param) -- useful for debugging
    # start/end placement or initial feasibility.
    RUN_OPTIMIZE = True
    PLOT_WORLD_SIZE = 30.0
    PLOT_DENSE_RES = 100

    # Per-agent inputs (rounded to nearest grid cell inside the planner).
    start_xy = (2.0, 13.0)
    end_xy = (24.0, 17.0)
    status_seq = torch.tensor([1.0] * 15, dtype=torch.float64, device=DEVICE)

    # Single source of truth for every algorithmic hyperparameter.
    # Loaded from JSON; override individual fields by mutating `cfg` here.
    CONFIG_JSON = './files/trajopt_config.json'
    cfg = TrajOptConfig.from_json(CONFIG_JSON)
    cfg.weights = [1.0, 0.001, 1.0, 1.0, 0.0]   # single-agent ignores idx 0 / 4

    gridnp, gridnp_binary = readfile('./files/museum2_map1.txt')
    sdf = build_vertex_sdf(gridnp_binary)
    print("SDF shape:", sdf.shape)

    problem, param, waypoints = make_single_agent_problem(
        gridnp, sdf, cfg, start_xy, end_xy, status_seq,
        device=DEVICE,
    )
    param_init_np = param.copy()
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
                "grad_norm_tol": 1e-4,
                "advanced": {
                    "gradient_fd_eps": 1e-2,
                },
                "allow_out_of_iterations": True,
            },
            {},
            log_level=polysolve.LogLevel.debug,
        )
        print("x_opt shape:", np.asarray(x_opt).shape)
    else:
        print("RUN_OPTIMIZE=False -- plotting initial trajectory only.")

    plot_single_agent(
        problem, waypoints, sdf, param_init_np, x_opt=x_opt,
        world_size=PLOT_WORLD_SIZE, dense_res=PLOT_DENSE_RES,
    )
