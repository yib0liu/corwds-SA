import numpy as np
import matplotlib.pyplot as plt
import torch

def build_vertex_sdf(occ_map, world_size=30.0):
    H, W = occ_map.shape  # (30, 30)
    scale = 2
    H_v, W_v = H * scale + 1, W * scale + 1
    # Use numpy array instead of torch.tensor
    sdf = np.zeros((H_v, W_v), dtype=np.float64)

    walls = []
    rows, cols = np.where(occ_map == 1)
    for r, c in zip(rows, cols):
        walls.append((c, c + 1, r, r + 1)) # (xmin, xmax, ymin, ymax)
    
    if not walls:
        return np.ones((H_v, W_v), dtype=np.float64) * world_size

    for i in range(H_v):
        for j in range(W_v):
            vx = j * 0.5  
            vy = i * 0.5  
            
            in_wall = False
            min_dist_to_road = 1e9
            min_dist_to_wall = 1e9

            for (xmin, xmax, ymin, ymax) in walls:
                dx = max(xmin - vx, 0, vx - xmax)
                dy = max(ymin - vy, 0, vy - ymax)
                d_wall = np.sqrt(dx**2 + dy**2)
                min_dist_to_wall = min(min_dist_to_wall, d_wall)

                # If the point is inside the wall (including boundaries)
                if vx >= xmin and vx <= xmax and vy >= ymin and vy <= ymax:
                    in_wall = True
                    # Calculate the shortest distance to the four edges of this wall (i.e., distance to road)
                    d_to_edge = min(vx - xmin, xmax - vx, vy - ymin, ymax - vy)
                    # We need the shortest distance to *all possible roads*, simplified here as distance to current wall boundary
                    min_dist_to_road = min(min_dist_to_road, d_to_edge)

            if in_wall:
                # Inside the wall is negative. For a 1-width wall center, vx=c+0.5, xmin=c, xmax=c+1, distance is 0.5, result is -0.5
                sdf[i, j] = -1.0   # wrong disable
            else:
                # Outside the wall is positive. Simply the distance to the nearest wall
                sdf[i, j] = min_dist_to_wall + 1
    
    for i in range(2 * H + 1):
        for j in range(2 * W + 1):            
            r_start = max(0, (i - 1) // 2)
            r_end   = min(H - 1, i // 2)
            c_start = max(0, (j - 1) // 2)
            c_end   = min(W - 1, j // 2)
            
            neighbors = occ_map[r_start:r_end+1, c_start:c_end+1]
            
            num_walls = np.sum(neighbors == 1)
            num_roads = np.sum(neighbors == 0)
            total = neighbors.size
            
            if num_walls == total:
                sdf[i, j] = -1.0 
            # elif num_roads == total:
            #     sdf[i, j] = 1.0
            elif num_walls > 0 and num_roads > 0:
                sdf[i, j] = 0.0

    return sdf

def visualize_sdf_vertex(sdf, gridnp, world_size=30.0):
    sdf_np = sdf
    H_v, W_v = sdf_np.shape # (61, 61)
    
    x_vec = np.linspace(0, world_size, W_v)
    y_vec = np.linspace(0, world_size, H_v)
    
    X, Y = np.meshgrid(x_vec, y_vec)

    plt.figure(figsize=(10, 9))
    
    scatter = plt.scatter(X, Y, 
                          c=sdf_np, 
                          cmap='RdBu', 
                          s=20, 
                        #   vmin=-1.0, 
                        #   vmax=1.0,
                          edgecolors='none',
                          alpha=1.0)
    
    plt.colorbar(scatter)

    plt.imshow(gridnp, cmap='gray_r', origin='lower',alpha=0.5, extent=(0, world_size, 0, world_size))

    plt.gca().set_aspect('equal')
    
    plt.xticks(np.arange(0, world_size + 1, 5))
    plt.yticks(np.arange(0, world_size + 1, 5))
    
    plt.title(f"SDF")
    plt.grid(True, linestyle=':', alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def sdf_interpolation_torch(sdf, xy, world_size=30.0):
    # sdf may be numpy or torch; xy is torch tensor
    H_v, W_v = sdf.shape
    xy = xy.view(-1, 2)
    
    # Map to index space
    ix = (xy[:, 0] / world_size) * (W_v - 1)
    iy = (xy[:, 1] / world_size) * (H_v - 1)
    
    ix = torch.clamp(ix, 0, W_v - 1.001)
    iy = torch.clamp(iy, 0, H_v - 1.001)
    
    ix0 = torch.floor(ix).long()
    iy0 = torch.floor(iy).long()
    ix1 = ix0 + 1
    iy1 = iy0 + 1
    
    # Keep the SDF on the same device as the query points.
    if torch.is_tensor(sdf):
        sdf_t = sdf.to(device=xy.device, dtype=xy.dtype)
    else:
        sdf_t = torch.as_tensor(sdf, device=xy.device, dtype=xy.dtype)
    
    v00 = sdf_t[iy0, ix0]
    v10 = sdf_t[iy1, ix0]
    v01 = sdf_t[iy0, ix1]
    v11 = sdf_t[iy1, ix1]
    
    tx = ix - ix0
    ty = iy - iy0
    
    res = (1 - tx) * (1 - ty) * v00 + \
          (1 - tx) * ty * v10 + \
          tx * (1 - ty) * v01 + \
          tx * ty * v11
    return res

def sdf_interpolation_numpy(sdf, xy, world_size=30.0):
    """
    Pure NumPy implementation of bilinear interpolation for vertex-based SDF.
    sdf: numpy array (H_v, W_v)
    xy: numpy array (N, 2) or (..., 2)
    """
    H_v, W_v = sdf.shape
    # Ensure xy is a numpy array and reshape to (N, 2)
    xy = np.asarray(xy).reshape(-1, 2)
    
    # 1. Map physical coordinates [0, 30] to index space [0, 60]
    ix = (xy[:, 0] / world_size) * (W_v - 1)
    iy = (xy[:, 1] / world_size) * (H_v - 1)
    
    # 2. Clamp indices to stay within bounds [0, W_v - 1]
    ix = np.clip(ix, 0, W_v - 1.001)
    iy = np.clip(iy, 0, H_v - 1.001)
    
    # 3. Get integer parts (top-left vertex)
    ix0 = np.floor(ix).astype(int)
    iy0 = np.floor(iy).astype(int)
    
    # 4. Get bottom-right vertex
    ix1 = ix0 + 1
    iy1 = iy0 + 1
    
    # 5. Sample values from the 4 neighboring vertices
    # Note: numpy uses [row, col] which is [y, x]
    v00 = sdf[iy0, ix0]
    v10 = sdf[iy1, ix0]
    v01 = sdf[iy0, ix1]
    v11 = sdf[iy1, ix1]
    
    # 6. Calculate local interpolation weights
    tx = ix - ix0
    ty = iy - iy0
    
    # 7. Bilinear interpolation formula
    res = (1 - tx) * (1 - ty) * v00 + \
          (1 - tx) * ty * v10 + \
          tx * (1 - ty) * v01 + \
          tx * ty * v11
          
    return res

def visualize_sdf(sdf_vertex, world_size=30.0, dense_res=300):
    x_dense = np.linspace(0, world_size, dense_res)
    y_dense = np.linspace(0, world_size, dense_res)
    X_dense, Y_dense = np.meshgrid(x_dense, y_dense)
    
    xy_dense = np.stack([X_dense.ravel(), Y_dense.ravel()], axis=1)
    Z_dense = sdf_interpolation_numpy(sdf_vertex, xy_dense, world_size)
    Z_dense = Z_dense.reshape(dense_res, dense_res)

    H_v, W_v = sdf_vertex.shape
    x_v = np.linspace(0, world_size, W_v)
    y_v = np.linspace(0, world_size, H_v)
    X_v, Y_v = np.meshgrid(x_v, y_v)

    plt.figure(figsize=(12, 10))

    im = plt.pcolormesh(X_dense, Y_dense, Z_dense, cmap='RdBu',  alpha=0.5)
    plt.colorbar(im, label='SDF Value')
    plt.contour(X_dense, Y_dense, Z_dense, levels=[0], colors='black', linewidths=1.5)
    plt.scatter(X_v, Y_v, c=sdf_vertex, cmap='RdBu', s=10, edgecolors='k', linewidths=0.1)

    plt.gca().set_aspect('equal')
    plt.show()