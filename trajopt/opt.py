import numpy as np
import matplotlib.pyplot as plt
from a_star import *
import torch
from scipy.ndimage import distance_transform_edt
import polysolve
from bezier import BezierCubic, BezierUnpacker
from sdf_utils import *
from scipy.ndimage import binary_dilation
from trajectory import Trajectory
from matplotlib.animation import FuncAnimation
import time

def readfile(fp, rows=30, cols=30):
    data = []
    with open(fp, 'r') as f:
        lines = [line for line in f.read().splitlines() if line.strip()]
        for i in range(min(rows, len(lines))):
            line_data = list(map(float, lines[i].split()))
            data.append(line_data[:cols])
    grid_raw = np.array(data)
    grid_binary = np.where((grid_raw == 2) | (grid_raw == 3), 0.0, grid_raw)
    return grid_raw, grid_binary

def inflate(gridnp, radius=1):
    wall_mask = (gridnp == 1).astype(float)
    # 2. 构造膨胀结构元素 (方形膨胀)
    # radius=1 对应 3x3 矩阵, radius=2 对应 5x5
    structure = np.ones((1 + 2*radius, 1 + 2*radius))
    inflated_walls = binary_dilation(wall_mask, structure=structure)
    res_grid = np.zeros_like(gridnp) 
    res_grid[inflated_walls == 1] = 1.0
    res_grid[gridnp == 2] = 2.0
    res_grid[gridnp == 3] = 3.0
    return res_grid

def build_astar_grid(gridnp):
    rows, cols = gridnp.shape
    grid = []
    start_node = None
    end_node = None

    for i in range(rows):
        row_nodes = []
        for j in range(cols):
            value = gridnp[i, j]
            if value == 1:
                node = Node(j, i, w=10000, type="wall")
            elif value == 2:
                node = Node(j, i, w=1, type="road")
                start_node = node
            elif value == 3:
                node = Node(j, i, w=1, type="road")
                end_node = node
            else:
                node = Node(j, i, w=1, type="road")
            row_nodes.append(node)
        grid.append(row_nodes)
    
    return grid, start_node, end_node

def path2np(path):
    positions=[]
    for p in path:
        positions.append(np.array([p.x,p.y]))
    positions = np.array(positions)
    return positions

def simplify_grid_waypoints(waypoints: np.ndarray) -> np.ndarray:
    if waypoints.shape[0] <= 2:
        return waypoints

    keep = [0]
    prev_dir = np.sign(waypoints[1] - waypoints[0])

    for i in range(1, waypoints.shape[0] - 1):
        cur_dir = np.sign(waypoints[i + 1] - waypoints[i])
        if not np.array_equal(cur_dir, prev_dir):
            keep.append(i)
            prev_dir = cur_dir

    keep.append(waypoints.shape[0] - 1)
    return waypoints[keep]

def init_param(waypoints):
    """
    waypoints (np.ndarray): (N_waypoints, 2)) 
    """
    N = len(waypoints)
    param_pos=[]

    P0=waypoints[0]
    P3=waypoints[1]
    P1 = P0 + (P3 - P0) * 0.2  # free
    P2 = P3 - (P3 - P0) * 0.2  # free

    # param_pos.append(P0)
    param_pos.append(P1)
    param_pos.append(P2)
    param_pos.append(P3)

    for i in range(1,N-1):
        P0 = waypoints[i]
        P3 = waypoints[i + 1]
        # P1 = 2*P3 - P2_prev  # c1
        P2 = P3 - (P3 - P0) * 0.2

        param_pos.append(P2)
        param_pos.append(P3)
    return np.array(param_pos[:-1])

def clog(x, x0=0.5):
    safe_x = torch.where(x > 0, x, torch.ones_like(x) * x0)
    raw_val = -(x - x0)**2 / safe_x * torch.log(safe_x / x0)
    res = torch.where((x > 0) & (x <= x0), raw_val, torch.full_like(x, 1e9))  # inf
    res = torch.where((x > x0), torch.zeros_like(x), res)
    return res

def plot_clog():
    fig_barrier, ax_barrier = plt.subplots(figsize=(8, 6))
    x_vals = torch.linspace(-1, 1, 300) # Range of x values to plot
    
    penalty_vals = torch.tensor([clog(xi).item() for xi in x_vals])
    
    ax_barrier.plot(x_vals.numpy(), penalty_vals.numpy())
    ax_barrier.axvline(0, color='gray', linestyle='--', label='x = 0')
    ax_barrier.set_title('clog(x)')
    ax_barrier.set_xlabel('x')
    # ax_barrier.set_yscale('log') # Use log scale for y-axis to better visualize exponential growth
    ax_barrier.grid(True)
    ax_barrier.legend()
    plt.tight_layout()
    plt.show()

class BezierTrajectoryProblem(polysolve.Problem):
    def __init__(self, param_init, unpacker, trajectory, sdf, d0, v0, a0,n_samples=100):
        super().__init__()
        self.param = torch.tensor(param_init, device='cpu', dtype=torch.float32, requires_grad=True)
        self.unpacker = unpacker
        self.traj = trajectory
        self.sdf = torch.tensor(sdf, device='cpu', dtype=torch.float32)
        self.d0, self.v0, self.a0 = d0, v0, a0
        self.loss_history = {'total': [], 'hull': [], 'vel': [], 'accel': [], 'len': []}
        self.n_samples = n_samples

    def _compute_loss(self, param_np):
        self.param.data = torch.from_numpy(param_np).to('cpu').float().view(-1, 2)
        if self.param.grad is not None:
            self.param.grad.zero_()

        c = self.unpacker.unpack(self.param)
        t = torch.linspace(0,15,150, device='cpu') # 15 sec, 150 samples
        x = self.traj.evaluate_batch(c, t).reshape(-1, 2)  # all_samples * 2
        t0 = torch.linspace(0, 1, self.n_samples, device="cpu").view(-1,1)
        x0 = self.traj.bezier.evaluate(c,t0).reshape(-1, 2)  # (n_segments, n_samples, 2) -> all_samples * 2
        
        # deriv1 = self.traj.bezier.derivative(c,t).reshape(-1, 2)
        # deriv2 = self.traj.bezier.second_derivative(c,t).reshape(-1, 2)

        d = sdf_interpolation_torch(self.sdf, x)
        loss1 = clog(d - self.d0).mean()
        # loss2 = torch.norm(self.v0-deriv1, dim=1).mean() * 0.001
        # loss3 = torch.norm(self.a0-deriv2, dim=1).mean() * 0.001
        loss4 = torch.norm(x0[1:]-x0[:-1],dim=1).sum() * 0.001
        
        total_loss = loss1 + loss4
        self.loss_history['total'].append(total_loss.item())
        self.loss_history['hull'].append(loss1.item())
        # self.loss_history['vel'].append(loss2.item())
        # self.loss_history['accel'].append(loss3.item())
        self.loss_history['len'].append(loss4.item())

        return total_loss

    def value(self, x_np):
        loss = self._compute_loss(x_np)
        return float(loss.item())

    def gradient(self, x_np):
        loss = self._compute_loss(x_np)
        loss.backward()
        return self.param.grad.cpu().numpy().flatten().astype(np.float64)

    # def is_step_valid(self, x0, x1):
    #     p0 = torch.from_numpy(x0).float().view(-1, 2)
    #     p1 = torch.from_numpy(x1).float().view(-1, 2)
        
    #     num_checks = 5 
    #     with torch.no_grad():
    #         for i in range(1, num_checks + 1):
    #             alpha = i / num_checks
    #             p_mid = (1 - alpha) * p0 + alpha * p1
                
    #             c = self.unpacker.unpack(p_mid)
    #             t = torch.linspace(0,15,150, device='cpu') # 15 sec, 150 samples
    #             x = self.traj.evaluate_batch(c, t).reshape(-1, 2)  # all_samples * 2      
    #             # t = torch.linspace(0, 1, 100, device="cpu").view(-1,1)
    #             # x = self.traj.bezier.evaluate(c,t).reshape(-1, 2)  # (n_segments, n_samples, 2) -> all_samples * 2

    #             d = sdf_interpolation_torch(self.sdf, x)
    #             if torch.any(d <= self.d0 + 1e-5):
    #                 print(f"Step rejected: Minimum distance {d.min().item():.4f} <= d0")
    #                 return False 
    #     return True
    
    # def max_step_size(self,x0,x1):
    #     p0 = torch.from_numpy(x0).float().view(-1, 2)
    #     p1 = torch.from_numpy(x1).float().view(-1, 2)
        
    #     num_checks = 5 
    #     last_alpha = 0
    #     with torch.no_grad():
    #         for i in range(1, num_checks + 1):
    #             alpha = i / num_checks
    #             p_mid = (1 - alpha) * p0 + alpha * p1
                
    #             c = self.unpacker.unpack(p_mid)
    #             t = torch.linspace(0,15,150, device='cpu') # 15 sec, 150 samples
    #             x = self.traj.evaluate_batch(c, t).reshape(-1, 2)  # all_samples * 2     
    #             # t = torch.linspace(0, 1, 100, device="cpu").view(-1,1)
    #             # x = self.traj.bezier.evaluate(c,t).reshape(-1, 2)  # (n_segments, n_samples, 2) -> all_samples * 2

    #             d = sdf_interpolation_torch(self.sdf, x)
    #             if torch.any(d <= self.d0 + 1e-5):
    #                 return last_alpha
    #             else:
    #                 last_alpha = alpha
    #         return 1.0

if __name__ == "__main__":
    gridnp, gridnp_binary=readfile('./files/museum2_map1.txt')
 
    sdf = build_vertex_sdf(gridnp_binary)
    print("SDF shape: ", sdf.shape)  # 61, 61
    # visualize_sdf_vertex(sdf, gridnp)
    grid, start, end=build_astar_grid(inflate(gridnp))
    path=path2np(a_star(grid,start,end))
    waypoints=simplify_grid_waypoints(path)
    print("Waypoints: ", waypoints.shape)

    nseg = len(waypoints) - 1
    param = init_param(waypoints)
    print("param shape: ",param.shape)
    unpacker = BezierUnpacker(nseg, waypoints[0], waypoints[-1], device='cpu')
    c_init = unpacker.unpack(torch.tensor(param, device='cpu', dtype=torch.float32))
    bezier = BezierCubic()

    status_seq = torch.tensor(np.array([1.0]*5 + [1.0]*5 + [1.0]*5),dtype=torch.float32)  # 15 frames: 5 accel, 5 constant, 5 decel
    frame_dt=1
    traj = Trajectory(bezier, k=status_seq, dt=frame_dt)

    problem = BezierTrajectoryProblem(
        param, unpacker, traj, sdf, 
        d0=1, v0=10.0, a0=10.0, n_samples=50
    )
    print("Starting polysolve optimization...")
    x,result = polysolve.minimize(
        problem,
        param.flatten(),
        {
            "solver": "L-BFGS", # No Hessian
            "max_iterations": 200,
            "grad_norm": 1e-4,
            "advanced":{
                "gradient_fd_eps": 1e-2,
                # "apply_gradient_fd": "FullFiniteDiff"
            }
        },
        {
        },
        log_level=polysolve.LogLevel.debug
    )
    x=x.reshape(-1, 2)  # (N_vars, 2)
    print("x shape:", x.shape)

    ################
    # plot
    with torch.no_grad():
        c_init = unpacker.unpack(torch.tensor(param, device='cpu', dtype=torch.float32))
        print("c_init shape:", c_init.shape)  # (nseg, 4, 2)
        t = torch.linspace(0, 1, 50, device="cpu").view(-1, 1)
        path_init = bezier.evaluate(c_init, t).cpu().numpy() # (nseg, nsamples, 2)

        p_opt_tensor = torch.from_numpy(x).float()
        c_opt = unpacker.unpack(p_opt_tensor)
        print("c_opt shape:", c_opt.shape)  # (nseg, 4, 2)
        path_opt = bezier.evaluate(c_opt,t).cpu().numpy()   # (nseg, nsamples, 2)
        print("path_opt shape:", path_opt.shape)  # (nseg, nsamples, 2)
        opt_sdf = sdf_interpolation_numpy(sdf, path_opt.reshape(-1,2), 30)
        # opt_sdf = clog(torch.tensor(opt_sdf.flatten()) - 0.1)

    plt.figure(figsize=(12, 10))

    # plot sdf
    world_size = 30.0
    dense_res = 100
    x_dense = np.linspace(0, world_size, dense_res)
    y_dense = np.linspace(0, world_size, dense_res)
    X_dense, Y_dense = np.meshgrid(x_dense, y_dense)
    
    xy_dense = np.stack([X_dense.ravel(), Y_dense.ravel()], axis=1)
    Z_dense = sdf_interpolation_numpy(sdf, xy_dense, world_size)
    Z_dense = Z_dense.reshape(dense_res, dense_res)

    H_v, W_v = sdf.shape
    x_v = np.linspace(0, world_size, W_v)
    y_v = np.linspace(0, world_size, H_v)
    X_v, Y_v = np.meshgrid(x_v, y_v)

    dynamic_vmin = min(Z_dense.min(), opt_sdf.min())
    dynamic_vmax = max(Z_dense.max(), opt_sdf.max())

    im = plt.pcolormesh(X_dense, Y_dense, Z_dense, cmap='RdBu', 
                        vmin=dynamic_vmin, vmax=dynamic_vmax, alpha=0.5, shading='auto')
    plt.colorbar(im, label='SDF Value (Dynamic Sync)')
    plt.scatter(X_v, Y_v, c=sdf, cmap='RdBu', 
                vmin=dynamic_vmin, vmax=dynamic_vmax, s=10, edgecolors='k', linewidths=0.1)
    plt.contour(X_dense, Y_dense, Z_dense, levels=[0], colors='black', linewidths=1.5)
    plt.gca().set_aspect('equal')

    # plot opt trajcetory sample points sdf
    path_np = path_opt.reshape(-1, 2)
    # plt.scatter(path_np[:, 0], path_np[:, 1], c=opt_sdf, cmap='RdBu', 
    #             vmin=dynamic_vmin, vmax=dynamic_vmax, s=30, edgecolors='none', zorder=5)

    # plot waypoints and trajectories
    plt.plot(waypoints[:,0],waypoints[:,1], 'o--', color='g', markersize=1, label='waypoints')
    for i in range(nseg):
        plt.plot(path_init[i, :, 0], path_init[i, :, 1], 'r--', alpha=0.5, label='Initial trajectory' if i==0 else "")
        plt.plot(path_opt[i, :, 0], path_opt[i, :, 1], 'b--', linewidth=2, label='Optimized trajectory' if i==0 else "")

    # plot control points
    c_init_ = c_init.reshape(-1, 2)
    c_opt_ = c_opt.reshape(-1, 2)
    plt.scatter(c_init_[:, 0], c_init_[:, 1], s=20, c="r", marker='o', label="Initial control points")
    plt.scatter(c_opt_[:, 0], c_opt_[:, 1], s=20, c="b", marker='x', label="Optimized control points")

    # tttt = torch.linspace(0,15,15, device='cpu').view(-1,1) # 15 sec, 150 samples
    tttt = torch.linspace(0, 0.5, 10, device="cpu")
    print(tttt.shape)
    bezier.build_LUT_hp(c_opt)
    # xxx = bezier.evaluate_hp(tttt)
    xxx = traj.evaluate_batch(c_opt, tttt).reshape(-1, 2)  # all_samples * 2
    plt.scatter(xxx[:, 0], xxx[:, 1], s=30, c="g", marker='o')
    # traj.bezier.build_LUT_hp(c_init)
    # xxx = traj.bezier.evaluate_hp(tttt)
    # # xxx = traj.evaluate_batch(c_init,tttt).reshape(-1, 2)  # (n_segments, n_samples, 2) -> all_samples * 
    # plt.scatter(xxx[:, 0], xxx[:, 1], s=30, c="g", marker='o', label="Optimized control points")

    # animation
    # with torch.no_grad():
    #     t =torch.linspace(0, 15, 15, device='cpu')  # 15秒，15个采样点
    #     anim_pts = traj.evaluate_batch(c_opt, t).reshape(-1, 2).cpu().numpy()

    # dot, = plt.plot([], [], 'ro', markersize=12, zorder=10, label='Agent')

    # def update(frame):
    #     dot.set_data([anim_pts[frame, 0]], [anim_pts[frame, 1]])
    #     return dot,

    # ani = FuncAnimation(plt.gcf(), update, frames=len(anim_pts), interval=frame_dt*1000, blit=True, repeat=False)


    plt.legend()
    plt.tight_layout()
    plt.show()

    # # plot loss
    # plt.figure(figsize=(10, 5))
    # h = problem.loss_history 
    # plt.plot(h['total'], label='Total Loss', color='black', linewidth=2)
    # plt.plot(h['hull'], label='Collision Barrier Energy', alpha=0.7)
    # plt.plot(h['vel'], label='Velocity Barrier Energy', alpha=0.7)
    # plt.plot(h['accel'], label='Acceleration Barrier Energy', alpha=0.7)
    # plt.plot(h['len'], label='Length', alpha=0.7)

    # plt.yscale('log')
    # plt.xlabel('Function Evaluations')
    # plt.ylabel('Loss Value')
    # plt.title('Convergence History')
    # plt.grid(True, which="both", ls="-", alpha=0.5)
    # plt.legend()
    # plt.tight_layout()
    # plt.show()
