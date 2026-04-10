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

def init_beziers_from_waypoints(waypoints, tension=0.5, enforce_c1=True):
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


# =========================
# 0) SDF from 0/1 map
# =========================
def build_sdf_from_map(occ_map, resolution=1.0):
    # occ_map: 0=free, 1=wall
    d_out = distance_transform_edt(occ_map == 0)
    d_in  = distance_transform_edt(occ_map == 1)
    sdf = (d_out - d_in) * resolution
    return torch.tensor(sdf, dtype=torch.float32)

# =========================
# 1) Cubic Bézier
# =========================
def bezier_cubic(ctrl, n=64):
    # ctrl: (4,2) tensor
    P0, P1, P2, P3 = ctrl
    t = torch.linspace(0, 1, n, device=ctrl.device).view(-1, 1)
    c = ((1-t)**3)*P0 + 3*((1-t)**2)*t*P1 + 3*(1-t)*(t**2)*P2 + (t**3)*P3
    return c  # (n,2)

# def split_cubic(ctrl):
#     # De Casteljau subdivision (midpoint split)
#     P0, P1, P2, P3 = ctrl
#     Q0 = 0.5*(P0 + P1)
#     Q1 = 0.5*(P1 + P2)
#     Q2 = 0.5*(P2 + P3)
#     R0 = 0.5*(Q0 + Q1)
#     R1 = 0.5*(Q1 + Q2)
#     S  = 0.5*(R0 + R1)
#     left  = torch.stack([P0, Q0, R0, S], dim=0)
#     right = torch.stack([S,  R1, Q2, P3], dim=0)
#     return left, right

# =========================
# 2) Bilinear SDF sampling
# =========================
def bilinear_sdf(sdf, xy):
    H, W = sdf.shape
    x = torch.clamp(xy[:, 0], 0, W-1)
    y = torch.clamp(xy[:, 1], 0, H-1)
    x0 = torch.floor(x).long(); y0 = torch.floor(y).long()
    x1 = torch.clamp(x0+1, 0, W-1); y1 = torch.clamp(y0+1, 0, H-1)
    Ia = sdf[y0, x0]; Ib = sdf[y1, x0]; Ic = sdf[y0, x1]; Id = sdf[y1, x1]
    tx = x - x0.float(); ty = y - y0.float()
    return (1-tx)*(1-ty)*Ia + (1-tx)*ty*Ib + tx*(1-ty)*Ic + tx*ty*Id

# =========================
# 3) NeedSub / Sub / TrajSub
# =========================
# def hull_diameter(ctrl):
#     # ctrl: (4,2)
#     diffs = ctrl[None, :, :] - ctrl[:, None, :]
#     dists = torch.linalg.norm(diffs, dim=-1)
#     return torch.max(dists)

# @torch.no_grad()
# def need_sub(ctrl, sdf, d0, x0, eps):
#     # Trigger: Minimum SDF(hull-vertices) < d0+x0 and diameter > eps
#     svals = bilinear_sdf(sdf, ctrl)
#     cond_near = torch.min(svals) < (d0 + x0)
#     cond_size = hull_diameter(ctrl) > eps
#     return bool(cond_near and cond_size)

# def sub_recursive(ctrl, sdf, d0, x0, eps, max_depth=8):
#     # Return the leaf segment list (subdividing until no longer needed or reaching the depth)
#     stack = [(ctrl, 0)]
#     leaves = []
#     while stack:
#         seg, depth = stack.pop()
#         if depth < max_depth and need_sub(seg, sdf, d0, x0, eps):
#             L, R = split_cubic(seg)
#             stack.append((R, depth+1))
#             stack.append((L, depth+1))
#         else:
#             leaves.append(seg)
#     return leaves  # list of (4,2) tensors (not requiring grad)

# ------------------- Loss: only control-point SDF -------------------
def hull_barrier_energy(ctrl, sdf, d0=1.0, alpha=6.0):
    d = bilinear_sdf(sdf, ctrl)
    penalty = torch.exp(-alpha * (d - d0))
    return penalty.mean()

# def total_energy(W, sdf, d0=1.0, x0=1.0, eps=1.2,
#                  alpha=6.0, max_depth=8, smooth_w=0.0):
#     with torch.no_grad():
#         leaves = sub_recursive(W.detach(), sdf, d0, x0, eps, max_depth)
#     loss = sum(hull_barrier_energy(seg, sdf, d0, alpha) for seg in leaves)
#     loss = loss / max(len(leaves), 1)
#     if smooth_w > 0:
#         second_diff = W[0] - 3*W[1] + 3*W[2] - W[3]
#         loss += smooth_w * torch.sum(second_diff**2)
#     return loss

def d1_loss(W):
    vel_diff = W[1:] - W[:-1]
    return torch.sum(vel_diff**2)

def d2_loss(W):
    second_diff = W[0] - 3*W[1] + 3*W[2] - W[3]
    return torch.sum(second_diff**2)

def total_energy(W, sdf, d0=1.0, alpha=6.0, w_v=1e-4, w_a=1e-4):
    loss = hull_barrier_energy(W, sdf, d0=d0, alpha=alpha) + w_v * d1_loss(W) + w_a * d2_loss(W)
    return loss

# ------------------- Optimization -------------------
def optimize_multisegment(W_all_init, A,sdf,
                          n_segments,
                          d0=1.0, x0=1.0, eps=1.2,
                          alpha=1.0, max_depth=8,
                          lr=0.05, iters=200, w_v=0.02, w_a=0.02,
                          fixed_endpoints=True):
    """
    Global multi-segment Bézier optimization, preserving C1 continuity.
    W_all_init: shape = (3*n_segments+1, 2)
    Control points [Pi, Pi+1, Pi+2, Pi+3] per segment share endpoints, with C1 continuity ensured by mirror constraints.
    """
    W_all = torch.nn.Parameter(W_all_init.clone())
    opt = torch.optim.Adam([W_all], lr=lr)

    start_point = W_all_init[0].clone()
    end_point = W_all_init[-1].clone()

    for it in range(iters):
        opt.zero_grad()

        loss = 0.0
        for i in range(n_segments):
            seg = A[i].double() @ W_all
            loss = loss + total_energy(seg, sdf, d0, alpha, w_v, w_a)
        loss.backward()
        opt.step()

        if fixed_endpoints:
            with torch.no_grad():
                W_all[0] = start_point
                W_all[-1] = end_point

        if it % 20 == 0:
            print(f"Iter {it:03d} | loss={loss.item():.4f}")

    return W_all.detach()



if __name__ == "__main__":
    time.sleep(3)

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
    W_opt=optimize_multisegment(torch.tensor(W_all_init),A,sdf,nseg)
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
