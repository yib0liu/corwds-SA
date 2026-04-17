import torch

# bezier curves
class BezierCubic:
    def __init__(self):
        pass

    def evaluate(self, control_points, t):
        """
        control_points: (n_segments, 4, 2)
        Returns: (n_segments, n_samples, 2)
        """
        b0 = (1 - t)**3
        b1 = 3 * ((1 - t)**2) * t
        b2 = 3 * (1 - t) * (t**2)
        b3 = t**3
        basis_matrix = torch.cat([b0, b1, b2, b3], dim=1)
        # (n_samples, 4) @ (n_segments, 4, 2) -> (n_segments, n_samples, 2)
        return basis_matrix @ control_points

    # def evaluate(self, control_points, t):
    #     """
    #     支持两种模式：
    #     1. 基础模式: (n_segments, 4, 2) 和 (n_samples,) -> 返回 (n_segments, n_samples, 2)
    #     2. 批量模式: (N_query, 4, 2) 和 (N_query,) -> 返回 (N_query, 2)
    #     """
    #     if t.ndim == 1:
    #         t = t.unsqueeze(1) # 变为 (N, 1)
            
    #     b0 = (1 - t)**3
    #     b1 = 3 * ((1 - t)**2) * t
    #     b2 = 3 * (1 - t) * (t**2)
    #     b3 = t**3
        
    #     # basis_matrix 形状为 (N, 4)
    #     basis_matrix = torch.cat([b0, b1, b2, b3], dim=1)
        
    #     if basis_matrix.shape[0] == control_points.shape[0]:
    #         # 批量对齐模式: (N, 1, 4) @ (N, 4, 2) -> (N, 1, 2)
    #         res = torch.matmul(basis_matrix.unsqueeze(1), control_points)
    #         return res.squeeze(1)
    #     else:
    #         # 基础广播模式: (1, n_samples, 4) @ (n_segments, 4, 2) -> (n_segments, n_samples, 2)
    #         return basis_matrix.unsqueeze(0) @ control_points
        
    def derivative(self, control_points, t):
        """ (n_segments, n_samples, 2) """
        d0 = -3 * (1 - t)**2
        d1 = 3 * (1 - t)**2 - 6 * t * (1 - t)  # 简化自 3(1-t)^2 - 6t(1-t)
        d2 = 6 * t * (1 - t) - 3 * t**2
        d3 = 3 * t**2
        basis_deriv_matrix = torch.cat([d0, d1, d2, d3], dim=1) 
        return basis_deriv_matrix @ control_points

    def second_derivative(self, control_points,t):
        """ (n_segments, n_samples, 2) """
        dd0 = 6 * (1 - t)
        dd1 = -6 * (1 - t) - 6 * (1 - t) + 6 * t  # 即 6*(3*t - 2)
        dd2 = 6 * (1 - t) - 6 * t - 6 * t        # 即 6*(1 - 3*t)
        dd3 = 6 * t
        basis_second_deriv_matrix = torch.cat([dd0, dd1, dd2, dd3], dim=1)
        return basis_second_deriv_matrix @ control_points

class BezierUnpacker:
    def __init__(self, n_segments, p_start, p_end, device='cpu'):
            """
            p_start, p_end: 形状为 (2,) 的 Tensor 或 ndarray
            """
            self.n_segments = n_segments
            self.device = device
            self.p_start = torch.as_tensor(p_start, device=device, dtype=torch.float32)
            self.p_end = torch.as_tensor(p_end, device=device, dtype=torch.float32)
            self.M, self.B = self._build_C1_matrix(n_segments, self.p_start, self.p_end, device)

    def _build_C1_matrix(self, n_segments, p_start, p_end, device):
        n_vars = n_segments * 2
        n_targets = n_segments * 4
        M = torch.zeros((n_targets, n_vars), device=device)
        B = torch.zeros((n_targets, 2), device=device) 

        # --- Segment 0 ---
        B[0] = p_start              # P0_0 固定
        M[1, 0] = 1.0               # P1_0 为 Param[0]
        M[2, 1] = 1.0               # P2_0 为 Param[1]
        M[3, 2] = 1.0               # P3_0 为 Param[2]

        # --- Segments 1 to n-2  ---
        for i in range(1, n_segments - 1):
            idx = i * 4
            p_prev_p2_col = (i-1) * 2 + 1 # 前一段 P2 的列索引
            p_prev_p3_col = (i-1) * 2 + 2 # 前一段 P3 的列索引
            
            M[idx + 0, p_prev_p3_col] = 1.0             # P0_curr = P3_prev
            M[idx + 1, p_prev_p3_col] = 2.0             # P1_curr = 2*P3_prev
            M[idx + 1, p_prev_p2_col] = -1.0            #           - P2_prev
            M[idx + 2, i * 2 + 1] = 1.0                 # P2_curr
            M[idx + 3, i * 2 + 2] = 1.0                 # P3_curr

        # --- Segment n-1  ---
        last_idx = (n_segments - 1) * 4
        prev_p2_col = (n_segments - 2) * 2 + 1
        prev_p3_col = (n_segments - 2) * 2 + 2
        
        M[last_idx + 0, prev_p3_col] = 1.0
        M[last_idx + 1, prev_p3_col] = 2.0
        M[last_idx + 1, prev_p2_col] = -1.0
        M[last_idx + 2, n_vars - 1] = 1.0               # P2
        B[last_idx + 3] = p_end                         # P3_last 

        return M, B

    def unpack(self, param):
        """
        Linearly maps the flattened parameter vector to a structured control point tensor.
        param: (N_vars, 2) tensor containing the unique optimization variables.
        Returns: (n_segments, 4, 2) tensor of Bezier control points.
        """
        p = param.view(-1, 2)
        
        # self.M: (n_segments*4, N_vars) -> 负责变量的系数映射
        # self.B: (n_segments*4, 2)      -> 负责固定起点/终点的偏置
        control_points = torch.mm(self.M, p) + self.B        

        # Reshape to (Segments, PointsPerSegment, Dimensions)
        return control_points.view(self.n_segments, 4, 2)
    

class BezierCompact:
    def __init__(self, n_segments, n_samples=64, device='cpu'):
        self.n_segments = n_segments
        self.n_samples = n_samples
        self.device = device
        
        # 1. 拿到之前的两个基础矩阵
        # B: (n_samples, 4)
        # M: (n_segments * 4, n_vars)
        temp_bezier = BezierCubic(n_samples, device)
        temp_unpacker = BezierUnpacker(n_segments, device)
        
        B = temp_bezier.basis_matrix
        dB = temp_bezier._get_deriv_basis_matrix(n_samples, device)
        ddB = temp_bezier._get_second_deriv_basis_matrix(n_samples, device)
        M = temp_unpacker.M

        # 2. 构造分块对角矩阵 B_block: (n_segments * n_samples, n_segments * 4)
        # 这一步将每一段的采样逻辑平铺开
        self.G = self._compose(B, M)
        self.G_vel = self._compose(dB, M)
        self.G_acc = self._compose(ddB, M)

    def _compose(self, B, M):
        # 构造分块对角基矩阵
        # B 是 (ns, 4)，我们需要把它复制 n_segments 次，放在对角线上
        # 结果维度应该是 (n_segments * n_samples, n_segments * 4)
        B_block = torch.block_diag(*([B] * self.n_segments))
        
        # 终极合成：G = B_block @ M
        # 维度：(n_segments * n_samples, n_vars)
        return B_block @ M

    def get_all(self, param):
        """
        param: (n_vars, 2)
        """
        p = param.view(-1, 2)
        x = self.G @ p          # (N_total_samples, 2)
        vel = self.G_vel @ p    # (N_total_samples, 2)
        acc = self.G_acc @ p    # (N_total_samples, 2)
        return x, vel, acc