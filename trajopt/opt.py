import numpy as np
import matplotlib.pyplot as plt
from a_star import *
import torch
from scipy.ndimage import distance_transform_edt
import polysolve
from bezier import BezierCubic, BezierUnpacker

def readfile(fp, rows=30, cols=30):
    grid = []
    start = None
    end = None

    file = open(fp, 'r')
    lines = file.read().split('\n')
    file.close()

    for i in range(rows):
        row = list(map(float, lines[i].split()))
        row_nodes = []
        for j in range(len(row)):
            value = row[j]
            if value == 1:
                node = Node(j, i, w=10000,type="wall")  # these values for a*
            elif value == 2:  # start
                node = Node( j, i, w=1,type="road")
                start = node
            elif value == 3:  # end
                node = Node( j, i, w=1,type="road")
                end = node
            else:  # should be 1-10. set to 1
                node = Node( j, i, w=1,type="road")
                
            row_nodes.append(node)
        grid.append(row_nodes)
    return grid, start, end

def grid2np(grid, rows=30, cols=30):
    gridnp = np.zeros((rows, cols), dtype=float)
    for i in range(rows):
        for j in range(cols):
            if grid[i][j].type=="wall":
                gridnp[i,j]=1
            elif grid[i][j].type=="road":
                gridnp[i,j]=0
    return gridnp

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

# sdf tools

def build_sdf_from_map(occ_map, resolution=1.0):
    # occ_map: 0=free, 1=wall
    d_out = distance_transform_edt(occ_map == 0)
    d_in  = distance_transform_edt(occ_map == 1)
    sdf = (d_out - d_in) * resolution
    return torch.tensor(sdf, dtype=torch.float32)

def bilinear_sdf(sdf, xy):
    # sdf: (H,W) tensor, xy: (N,2) tensor
    # return: (N,) tensor of interpolated sdf values at the given xy coordinates
    H, W = sdf.shape
    x = torch.clamp(xy[:, 0], 0, W-1)
    y = torch.clamp(xy[:, 1], 0, H-1)
    x0 = torch.floor(x).long(); y0 = torch.floor(y).long()
    x1 = torch.clamp(x0+1, 0, W-1); y1 = torch.clamp(y0+1, 0, H-1)
    Ia = sdf[y0, x0]; Ib = sdf[y1, x0]; Ic = sdf[y0, x1]; Id = sdf[y1, x1]
    tx = x - x0.float(); ty = y - y0.float()
    return (1-tx)*(1-ty)*Ia + (1-tx)*ty*Ib + tx*(1-ty)*Ic + tx*ty*Id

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

    param_pos.append(P0)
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
    return np.array(param_pos)

def clog(x, x0=0.5):
    safe_x = torch.where(x > 0, x, torch.ones_like(x) * x0)
    raw_val = -(x - x0)**2 / safe_x * torch.log(safe_x / x0)
    res = torch.where((x > 0) & (x <= x0), raw_val, torch.zeros_like(x))
    return res.mean()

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
    def __init__(self, param_init, unpacker, bezier, sdf, d0, v0, a0):
        super().__init__()
        self.param = torch.tensor(param_init, device='cuda', dtype=torch.float32, requires_grad=True)
        self.unpacker = unpacker
        self.bezier = bezier
        self.sdf = sdf
        self.d0, self.v0, self.a0 = d0, v0, a0
        self.loss_history = {'total': [], 'hull': [], 'vel': [], 'accel': []}

    def _compute_loss(self, x_np):
        self.param.data = torch.from_numpy(x_np).to('cuda').float().view(-1, 2)
        if self.param.grad is not None:
            self.param.grad.zero_()

        c = self.unpacker.unpack(self.param)
        x = self.bezier.evaluate(c)
        vel = self.bezier.derivative(c)
        acc = self.bezier.second_derivative(c)
        
        d = bilinear_sdf(self.sdf, x.reshape(-1, 2))
        loss1 = clog(torch.norm(d, dim=1) - self.d0)
        loss2 = clog(self.v0 - torch.norm(vel.reshape(-1, 2), dim=1))
        loss3 = clog(self.a0 - torch.norm(acc.reshape(-1, 2), dim=1))
        
        total_loss = loss1 + loss2 + loss3

        self.loss_history['total'].append(total_loss.item())
        self.loss_history['hull'].append(loss1.item())
        self.loss_history['vel'].append(loss2.item())
        self.loss_history['accel'].append(loss3.item())

        return total_loss

    def value(self, x_np):
        loss = self._compute_loss(x_np)
        return float(loss.item())

    def gradient(self, x_np):
        loss = self._compute_loss(x_np)
        loss.backward()
        return self.param.grad.cpu().numpy().flatten().astype(np.float64)

if __name__ == "__main__":
    grid, start, end=readfile('./files/museum2_map1.txt')
    path=path2np(a_star(grid,start,end))
    waypoints=simplify_grid_waypoints(path)
    gridnp=grid2np(grid)
    sdf=build_sdf_from_map(gridnp)

    nseg = len(waypoints) - 1
    param = init_param(waypoints)
    param = torch.tensor(param, device='cuda', dtype=torch.float32, requires_grad=True)
    bezier = BezierCubic(device='cuda')
    unpacker = BezierUnpacker(nseg, device='cuda')
    problem = BezierTrajectoryProblem(
        param, unpacker, bezier, sdf.to('cuda'), 
        d0=1.0, v0=1.0, a0=1.0
    )

    print("Starting polysolve optimization...")
    result = polysolve.minimize(
        problem,
        param.flatten(), # 初始值必须是展平的 numpy array
        {
            "solver": "L-BFGS", # 推荐先用 L-BFGS，因为它不需要显式的 Hessian
            "max_iterations": 200,
            "line_search": {"method": "Backtracking"},
        },
        {} # 线性求解器配置（对于 L-BFGS 可以为空）
    )
    param_opt = result["x"].reshape(-1, 2)

    with torch.no_grad():
        p_opt_tensor = torch.from_numpy(result['x']).to('cuda').float()
        c_init = unpacker.unpack(torch.tensor(param, device='cuda', dtype=torch.float32))
        c_opt = unpacker.unpack(p_opt_tensor)
        
        path_init = bezier.evaluate(c_init).cpu().numpy() # (nseg, nsamples, 2)
        path_opt = bezier.evaluate(c_opt).cpu().numpy()   # (nseg, nsamples, 2)

    plt.figure(figsize=(8, 8))
    plt.imshow(gridnp, cmap='gray_r', origin='lower')
    plt.imshow(sdf.cpu().numpy(), cmap='RdBu', origin='lower', alpha=0.3)

    for i in range(nseg):
        plt.plot(path_init[i, :, 0], path_init[i, :, 1], 'r--', alpha=0.5, label='Initial' if i==0 else "")
        plt.plot(path_opt[i, :, 0], path_opt[i, :, 1], 'b-', linewidth=2, label='Optimized' if i==0 else "")

    # 绘制控制点对比
    # param 包含了 [P0, P1, P2_0, P3_0, ...]
    p_init_np = param.reshape(-1, 2)
    p_opt_np = result['x'].reshape(-1, 2)
    plt.scatter(p_init_np[:, 0], p_init_np[:, 1], s=20, c="r", marker='x', label="Init Params")
    plt.scatter(p_opt_np[:, 0], p_opt_np[:, 1], s=20, c="b", marker='o', label="Opt Params")

    plt.legend()
    plt.title("Path Optimization (SIGGRAPH Asia Crowds Project)")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 5))
    h = problem.loss_history 
    plt.plot(h['total'], label='Total Loss', color='black', linewidth=2)
    plt.plot(h['hull'], label='SDF Barrier (Collision)', alpha=0.7)
    plt.plot(h['vel'], label='Velocity Constraint', alpha=0.7)
    plt.plot(h['accel'], label='Acceleration Smoothing', alpha=0.7)

    plt.yscale('log')
    plt.xlabel('Function Evaluations')
    plt.ylabel('Loss Value')
    plt.title('Convergence History')
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # plt.figure(figsize=(5,5))
    # plt.imshow(gridnp, cmap='gray_r', origin='lower')
    # plt.imshow(sdf, cmap='RdBu', origin='lower', alpha=0.4)
    # plt.plot(waypoints[:,0],waypoints[:,1], 'o--', color='g', markersize=1, label='waypoints')
    # for i in range(len(params)):
    #     c0 = bezier_cubic(torch.tensor(params[i])).detach().numpy()
    #     c1 = bezier_cubic(torch.tensor(beziers_opt[i])).detach().numpy()
    #     plt.plot(c0[:,0], c0[:,1], 'r--')
    #     plt.plot(c1[:,0], c1[:,1], 'b-')
    # plt.scatter(W_all_init [:,0],W_all_init [:,1],s=5,c="r",label="init")
    # plt.scatter(param_opt [:,0],param_opt [:,1],s=5,c="b",label="opt")
    # plt.legend()
    # plt.tight_layout(); plt.show()

    # # Plotting loss history
    # plt.figure(figsize=(10, 6))
    # plt.plot(loss_hist['total'], label='Total Loss')
    # plt.plot(loss_hist['hull'], label='Hull Barrier Loss')
    # plt.plot(loss_hist['vel'], label='Velocity Barrier Loss')
    # plt.plot(loss_hist['accel'], label='Acceleration Barrier Loss')
    # plt.title('Loss History during Optimization')
    # plt.xlabel('Iteration')
    # plt.ylabel('Loss Value')
    # plt.yscale('log') # Losses often decrease exponentially, so log scale can be helpful
    # plt.legend()
    # plt.grid(True)
    # plt.tight_layout()
    # plt.show()