import numpy as np
import matplotlib.pyplot as plt
from a_star import *
from matplotlib.animation import FuncAnimation
import re
from queue import Queue
import time
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
import os # New import for path manipulation
from torch.utils.tensorboard import SummaryWriter # New import for TensorBoard logging
from datetime import datetime # New import for timestamping log directories
import polysolve

# io tools 

rows = 30
cols = 30

def readfile(fp):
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

def grid2np(grid):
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

# bezier curves

def bezier_cubic(ctrl, n=64):
    # ctrl: (4,2) tensor
    P0, P1, P2, P3 = ctrl
    t = torch.linspace(0, 1, n, device=ctrl.device).view(-1, 1)
    c = ((1-t)**3)*P0 + 3*((1-t)**2)*t*P1 + 3*(1-t)*(t**2)*P2 + (t**3)*P3
    return c  # (n,2)

def bezier_cubic_derivative(ctrl, n=64):
    """
    Calculates the velocity vectors (first derivative) of a cubic Bézier curve.
    Args:
        ctrl (torch.Tensor): A tensor of shape (4, 2) representing the four control points [P0, P1, P2, P3].
        n (int, optional): The number of sampling points along the curve. Defaults to 64.
    Returns:
        torch.Tensor: A tensor of shape (n, 2) representing the velocity vector at each sampled point.
    """
    P0, P1, P2, P3 = ctrl
    t = torch.linspace(0, 1, n, device=ctrl.device).view(-1, 1)
    vel = -3*(1-t)**2 * P0 + 3*(1-t)*(1-3*t) * P1 + 3*t*(2-3*t) * P2 + 3*t**2 * P3
    return vel # (n,2)

def bezier_cubic_second_derivative(ctrl, n=64):
    P0, P1, P2, P3 = ctrl
    t = torch.linspace(0, 1, n, device=ctrl.device).view(-1, 1)
    # C''(t) = 6(1-t) P0 + (18t - 12) P1 + (6 - 18t) P2 + 6t P3
    accel = 6*(1-t) * P0 + (18*t - 12) * P1 + (6 - 18*t) * P2 + 6*t * P3
    # Alternatively: 6 * ((1-t)*P0 + (3*t-2)*P1 + (1-3*t)*P2 + t*P3)
    return accel # (n,2)

# bezier initialization and global control point management

def init_beziers_from_waypoints(waypoints, tension=0.5, enforce_c1=True):
    """
    waypoints (np.ndarray): (N_waypoints, 2)) 
    Returns: np.ndarray:  (N_segments, 4, 2) where N_segments = N_waypoints - 1
    """
    N = len(waypoints)
    beziers = []

    # Preliminary estimation of control points for each segment
    for i in range(N - 1):
        P0 = waypoints[i]
        P3 = waypoints[i + 1]

        if i == 0:
            v_prev = P3 - P0
        else:
            v_prev = P3 - waypoints[i - 1]

        if i == N - 2:
            v_next = P3 - P0
        else:
            v_next = waypoints[i + 2] - P0

        P1 = P0 + tension / 3 * v_prev
        P2 = P3 - tension / 3 * v_next
        beziers.append([P0, P1, P2, P3])

    beziers = np.array(beziers)

    # --- Ensure Adjacent Segment C1 is Continuous ---
    if enforce_c1 and len(beziers) > 1:
        for i in range(len(beziers) - 1):
            # The second control point in the previous section
            P2_prev = beziers[i, 2]
            P3_prev = beziers[i, 3]
            # Perform a reverse mirroring operation on the first control point of the next segment.
            beziers[i + 1, 1] = P3_prev + (P3_prev - P2_prev)

    return beziers

def build_W_all_from_beziers(beziers_np):
    """
    Builds a single, global array of control points (W_all) from a list of
    individual Bézier segments. This global array implicitly encodes C0 and C1
    continuity by removing redundant control points (i.e., segment endpoints that
    are shared).

    Args:
        beziers_np (np.ndarray): An array of Bézier control points, typically
                                 generated by `init_beziers_from_waypoints`.
                                 Shape (N_segments, 4, 2), where each row is [P0, P1, P2, P3].

    Returns:
        np.ndarray: A flattened array of unique control points representing the
                    entire multi-segment Bézier curve. Shape (3 * N_segments + 1, 2).
                    This array is suitable for global optimization.

    """
    n_segments = beziers_np.shape[0]
    W_all = [beziers_np[0, 0], beziers_np[0, 1], beziers_np[0, 2], beziers_np[0, 3]]
    warnings = []

    for i in range(1, n_segments):
        prev = beziers_np[i - 1]
        curr = beziers_np[i]

        # --- C0  ---
        if not np.allclose(prev[3], curr[0], atol=1e-6):
            warnings.append(f"[!] seg {i-1} and {i} C0 failed")

        # --- C1  ---
        expected = prev[3] + (prev[3] - prev[2])
        if not np.allclose(curr[1], expected, atol=1e-6):
            warnings.append(f"[!] seg {i-1}->{i} C1 failed")

        # --- Add new control points (remove duplicate endpoints) ---
        W_all.extend([curr[1], curr[2], curr[3]])

    W_all_init = np.stack(W_all, axis=0)

    print(f"✔️ total {n_segments} seg, total ctrl pts {W_all_init.shape[0]} (should be 3*N+1)")
    if warnings:
        print("\n".join(warnings))
    else:
        print("✅ C0 and C1 passed")

    return W_all_init

def split_W_all_into_beziers(W_all, n_segments: int):
    """
    Split the global control point table (3*N + 1, 2) into segment-specific control points (N, 4, 2)
    """
    if isinstance(W_all, torch.Tensor):
        W_all = W_all.detach().cpu().numpy()

    beziers = []
    for i in range(n_segments):
        seg = W_all[i*3 : i*3 + 4].copy()  # [Pi, Pi+1, Pi+2, Pi+3]
        beziers.append(seg)

    return np.stack(beziers, axis=0)  # shape = (N, 4, 2)

def build_A_matrices(n_segments):
    """
    Generate the A_i transformation matrix for each segment such that w_i = A_i @ W
    W length = 3*n_segments + 1
    """
    n_ctrl_total = 3 * n_segments + 1
    A_list = []

    for i in range(n_segments):
        A = torch.zeros((4, n_ctrl_total))
        if i == 0:
            # seg 1 : [Q0,Q1,Q2,Q3]
            A[0,0] = 1
            A[1,1] = 1
            A[2,2] = 1
            A[3,3] = 1
        else:
            j = 3 * i
            # w_i = [Qj, 2Qj - Q(j-1), Q(j+1), Q(j+2)]
            A[0, j]     = 1
            A[1, j]     = 2
            A[1, j-1]   = -1
            A[2, j+1]   = 1
            A[3, j+2]   = 1
        A_list.append(A)
    return A_list

# losses

def clog(x, x0=0.5):
    safe_x = torch.where(x > 0, x, torch.ones_like(x) * x0)
    raw_val = -(x - x0)**2 / safe_x * torch.log(safe_x / x0)
    res = torch.where((x > 0) & (x <= x0), raw_val, torch.zeros_like(x))
    return res.mean()

def collision_barrier_energy(W, sdf, d0):
    pos_samples = bezier_cubic(W)
    d = bilinear_sdf(sdf, pos_samples)
    if torch.any(d<d0):
        # linesearch
        print("collision energy infeasible d:{}, clog:{}".format(d,  clog(d-d0)))
    return clog(d-d0)

def vel_barrier_energy(W, max_vel):
    vel_samples = bezier_cubic_derivative(W)  # (n_samples, 2)
    vel_norms = torch.norm(vel_samples, dim=1)
    return clog(max_vel-vel_norms)

def accel_barrier_energy(W, max_acc):
    acc_samples = bezier_cubic_second_derivative(W) # (n_samples, 2)
    acc_norms = torch.norm(acc_samples, dim=1)
    return clog(max_acc - acc_norms)

def total_energy(W, sdf, d0, w_v, w_a, max_vel, max_accel):
    hull_loss = collision_barrier_energy(W, sdf, d0=d0)
    vel_loss = w_v * vel_barrier_energy(W, max_vel=max_vel)
    accel_loss = w_a * accel_barrier_energy(W, max_acc=max_accel)
    loss = hull_loss + vel_loss + accel_loss
    return loss, hull_loss, vel_loss, accel_loss

# ------------------- Optimization -------------------
def optimize_multisegment(W_all_init, A,sdf,
                          n_segments, lr, iters, d0,
                          w_v, w_a, max_vel, max_accel):
    """
    Global multi-segment Bézier optimization, preserving C1 continuity.
    W_all_init: shape = (3*n_segments+1, 2)
    Control points [Pi, Pi+1, Pi+2, Pi+3] per segment share endpoints, with C1 continuity ensured by mirror constraints.
    """
    W_all = torch.nn.Parameter(W_all_init.clone())
    opt = torch.optim.Adam([W_all], lr=lr)

    start_point = W_all_init[0].clone()
    end_point = W_all_init[-1].clone()

    total_losses = []
    hull_losses = []
    vel_losses = []
    accel_losses = []

    # # Initialize TensorBoard writer with a timestamped log directory
    # log_dir = os.path.join('runs', datetime.now().strftime('%Y%m%d-%H%M%S'))
    # writer = SummaryWriter(log_dir)

    for it in range(iters):
        opt.zero_grad()

        loss = 0.0
        current_hull_loss = 0.0
        current_vel_loss = 0.0
        current_accel_loss = 0.0
        for i in range(n_segments):
            seg = A[i].double() @ W_all
            seg_total_loss, seg_hull_loss, seg_vel_loss, seg_accel_loss = \
                total_energy(seg, sdf, d0, w_v, w_a, max_vel, max_accel)
            loss += seg_total_loss
            current_hull_loss += seg_hull_loss
            current_vel_loss += seg_vel_loss
            current_accel_loss += seg_accel_loss
        loss.backward()
        opt.step()

        with torch.no_grad():
            W_all[0] = start_point
            W_all[-1] = end_point
            
        # Store losses
        total_losses.append(loss.item())
        hull_losses.append(current_hull_loss.item())
        vel_losses.append(current_vel_loss.item())
        accel_losses.append(current_accel_loss.item())

        # # Log losses to TensorBoard
        # writer.add_scalar('Loss/Total', loss.item(), it)
        # writer.add_scalar('Loss/Hull_Barrier', current_hull_loss.item(), it)
        # writer.add_scalar('Loss/Velocity_Barrier', current_vel_loss.item(), it)
        # writer.add_scalar('Loss/Acceleration_Barrier', current_accel_loss.item(), it)

        if it % 20 == 0:
            print(f"Iter {it:03d} | Total Loss={loss.item():.4f} | Hull={current_hull_loss.item():.4f} | Vel={current_vel_loss.item():.4f} | Accel={current_accel_loss.item():.4f}")

    # writer.close() # Close the SummaryWriter
    return W_all.detach(), {'total': total_losses, 'hull': hull_losses, 'vel': vel_losses, 'accel': accel_losses}

if __name__ == "__main__":

    # fig_barrier, ax_barrier = plt.subplots(figsize=(8, 6))
    # x_vals = torch.linspace(-1, 1, 300) # Range of x values to plot
    
    # penalty_vals = torch.tensor([clog(xi).item() for xi in x_vals])
    
    # ax_barrier.plot(x_vals.numpy(), penalty_vals.numpy())
    # ax_barrier.axvline(0, color='gray', linestyle='--', label='x = 0')
    # ax_barrier.set_title('clog(x)')
    # ax_barrier.set_xlabel('x')
    # # ax_barrier.set_yscale('log') # Use log scale for y-axis to better visualize exponential growth
    # ax_barrier.grid(True)
    # ax_barrier.legend()
    # plt.tight_layout()
    # plt.show()

    # init with grid and path
    grid, start, end=readfile('./museum2_map1.txt')
    path=path2np(a_star(grid,start,end))
    waypoints=simplify_grid_waypoints(path)
    gridnp=grid2np(grid)
    
    ##
    sdf=build_sdf_from_map(gridnp)
    beziers_np = init_beziers_from_waypoints(waypoints, tension=0.6)
    nseg=len(beziers_np)
    W_all_init = build_W_all_from_beziers(beziers_np)
    A=build_A_matrices(nseg)
    
    W_opt, loss_hist = optimize_multisegment(torch.tensor(W_all_init),A,sdf,nseg,
                          lr=0.01, iters=200, d0=1,
                          w_v=1, w_a=1, max_vel=1.0, max_accel=1.0)
    beziers_opt = split_W_all_into_beziers(W_opt, nseg)

    ##
    plt.figure(figsize=(5,5))
    plt.imshow(gridnp, cmap='gray_r', origin='lower')
    plt.imshow(sdf, cmap='RdBu', origin='lower', alpha=0.4)
    plt.plot(waypoints[:,0],waypoints[:,1], 'o--', color='g', markersize=1, label='waypoints')
    for i in range(len(beziers_np)):
        c0 = bezier_cubic(torch.tensor(beziers_np[i])).detach().numpy()
        c1 = bezier_cubic(torch.tensor(beziers_opt[i])).detach().numpy()
        plt.plot(c0[:,0], c0[:,1], 'r--')
        plt.plot(c1[:,0], c1[:,1], 'b-')
    plt.scatter(W_all_init [:,0],W_all_init [:,1],s=5,c="r",label="init")
    plt.scatter(W_opt [:,0],W_opt [:,1],s=5,c="b",label="opt")
    plt.legend()
    plt.tight_layout(); plt.show()

    # Plotting loss history
    plt.figure(figsize=(10, 6))
    plt.plot(loss_hist['total'], label='Total Loss')
    plt.plot(loss_hist['hull'], label='Hull Barrier Loss')
    plt.plot(loss_hist['vel'], label='Velocity Barrier Loss')
    plt.plot(loss_hist['accel'], label='Acceleration Barrier Loss')
    plt.title('Loss History during Optimization')
    plt.xlabel('Iteration')
    plt.ylabel('Loss Value')
    plt.yscale('log') # Losses often decrease exponentially, so log scale can be helpful
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()