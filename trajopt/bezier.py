import torch

class BezierCubic():
    def __init__(self, device="cpu"):
        self.device = device
        self.control_points = None
        self.accum = None
        self.t_table = None
        self.total_length = None

    def basis_matrix(self, t):
        b0 = (1 - t)**3
        b1 = 3 * ((1 - t)**2) * t
        b2 = 3 * (1 - t) * (t**2)
        b3 = t**3
        return torch.cat([b0, b1, b2, b3], dim=1)  # (n_samples, 4)
    

    def evaluate(self, control_points, t):
        """
        control_points: (n_segments, 4, 2)
        Returns: (n_segments, n_samples, 2)
        """
        basis_matrix = self.basis_matrix(t)
        # (n_samples, 4) @ (n_segments, 4, 2) -> (n_segments, n_samples, 2)
        return basis_matrix @ control_points
        
    def basis_matrix_deriv(self, t):
        d0 = -3 * (1 - t)**2
        d1 = 3 * (1 - t) * (1 - 3 * t)
        d2 = 3 * t * (2 - 3 * t)
        d3 = 3 * t**2
        return torch.cat([d0, d1, d2, d3], dim=1)  # (n_samples, 4)

    def derivative(self, control_points, t):
        """
        control_points: (n_segments, 4, 2)
        Returns: (n_segments, n_samples, 2)  -- dp/dt
        """
        basis_matrix = self.basis_matrix_deriv(t)
        return basis_matrix @ control_points

    def basis_matrix_second_deriv(self, t):
        dd0 = 6 * (1 - t)
        dd1 = 6 * (3 * t - 2)
        dd2 = 6 * (1 - 3 * t)
        dd3 = 6 * t
        return torch.cat([dd0, dd1, dd2, dd3], dim=1)  # (n_samples, 4)

    def second_derivative(self, control_points, t):
        """
        control_points: (n_segments, 4, 2)
        Returns: (n_segments, n_samples, 2)  -- d^2 p / dt^2
        """
        basis_matrix = self.basis_matrix_second_deriv(t)
        return basis_matrix @ control_points
    
    def build_LUT_hp(self,control_points):
        self.control_points=control_points
        t_samples = torch.linspace(0, 1, 100, device=self.device).view(-1, 1)
        bezier_samples = self.evaluate(control_points, t_samples)  # (nseg, 100, 2)
        
        # (nseg * 100, 2)
        all_samples = bezier_samples.reshape(-1, 2)
        inner_diffs = torch.norm(all_samples[1:] - all_samples[:-1], dim=-1)
        # (nseg * 100,)
        self.accum = torch.cat([torch.zeros(1, device=self.device), torch.cumsum(inner_diffs, dim=0)])
        
        self.total_length = self.accum[-1].item()
        self.accum /= self.total_length
        self.t_table = torch.linspace(0, control_points.shape[0], self.accum.shape[0], device=self.device)

    def s2frac(self, s):
        assert(self.total_length is not None)
        frac = s / self.total_length
        return frac

    def evaluate_hp(self,frac):
        frac = torch.clamp(frac, 0.0, 1.0)

        assert(self.accum is not None)
        indices = torch.searchsorted(self.accum, frac, side='right') - 1
        indices = torch.clamp(indices, 0, len(self.accum) - 2)
        
        s0, s1 = self.accum[indices], self.accum[indices + 1]
        t0, t1 = self.t_table[indices], self.t_table[indices + 1]
        global_t = t0 + (frac - s0) / (s1 - s0 + 1e-8) * (t1 - t0)

        seg_indices = torch.floor(global_t).long()
        seg_indices = torch.clamp(seg_indices, 0, self.control_points.shape[0] - 1)
        local_t = (global_t - seg_indices.float()).view(-1, 1)

        basis = self.basis_matrix(local_t)  # (N, 4)
        selected_cp = self.control_points[seg_indices]  # (N, 4, 2)
        res = torch.matmul(basis.unsqueeze(1), selected_cp).squeeze(1)
        return res
        
    # def build_LUT_lp(self):
    #     # control_points: (n_segments, 4, 2)
    #     t = torch.linspace(0, 1, 100, device="cpu").view(-1,1)
    #     bezier_samples = self.bezier.evaluate(self.control_points, t)  # nesg, 100, 2
    #     inner_diffs = torch.norm(bezier_samples[:, 1:, :] - bezier_samples[:, :-1, :], dim=-1)
	# 	# (nseg,)
    #     segment_lengths = inner_diffs.sum(dim=1)
	# 	# (nseg + 1,)
    #     self.accum = torch.cat([torch.zeros(1, device=self.device), torch.cumsum(segment_lengths, dim=0)])
    #     total_len = self.accum[-1].item()
    #     self.accum /= total_len  # normalize to [0,1]

    # def evaluate_lp(self,frac):
    #     # t: 0-1 on the whole curve
    #     assert(self.accum is not None)
    #     # print(frac, frac.shape)
    #     indices = torch.searchsorted(self.accum, frac, side='right') - 1   # indices: (1,)
    #     # print(indices.shape)
    #     local_t = (frac - self.accum[indices]) / (self.accum[indices + 1] - self.accum[indices] + 1e-6)
    #     local_t=local_t.view(-1,1)  # (1,1)
    #     # print(local_t,local_t.shape)
    #     basis = self.bezier.basis_matrix(local_t)  # (1,4)
    #     # print(basis.shape)
    #     selected_cp = self.control_points[indices]  # (1,4,2)
    #     # print(selected_cp.shape)
    #     res = torch.matmul(basis.unsqueeze(1), selected_cp).squeeze(1)
    #     # print(res.shape)  # (1,2)
    #     return res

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

        # --- Single-segment special case (straight-line waypoint pair) ---
        # Only P1 and P2 are free; P0 = p_start, P3 = p_end are fixed.
        if n_segments == 1:
            B[0] = p_start
            M[1, 0] = 1.0           # P1 = Param[0]
            M[2, 1] = 1.0           # P2 = Param[1]
            B[3] = p_end
            return M, B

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