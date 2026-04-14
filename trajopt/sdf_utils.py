import numpy as np
import matplotlib.pyplot as plt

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

def visualize_vertex_values(sdf, gridnp, world_size=30.0):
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