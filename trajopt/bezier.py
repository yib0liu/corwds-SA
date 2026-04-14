import torch

# bezier curves
class BezierCubic:
    def __init__(self,  n_samples=64, device='cpu'):
        self.n_samples = n_samples
        self.device = device
        self.basis_matrix = self._get_basis_matrix(n_samples, device)
        self.basis_deriv_matrix = self._get_deriv_basis_matrix(n_samples, device)
        self.basis_second_deriv_matrix = self._get_second_deriv_basis_matrix(n_samples, device)

    def _get_basis_matrix(self, n, device):
        t = torch.linspace(0, 1, n, device=device).view(-1, 1)
        b0 = (1 - t)**3
        b1 = 3 * ((1 - t)**2) * t
        b2 = 3 * (1 - t) * (t**2)
        b3 = t**3
        # (n, 4)
        return torch.cat([b0, b1, b2, b3], dim=1)

    def _get_deriv_basis_matrix(self, n, device):
        t = torch.linspace(0, 1, n, device=device).view(-1, 1)
        # 对 Bernstein 多项式求导的结果
        d0 = -3 * (1 - t)**2
        d1 = 3 * (1 - t)**2 - 6 * t * (1 - t)  # 简化自 3(1-t)^2 - 6t(1-t)
        d2 = 6 * t * (1 - t) - 3 * t**2
        d3 = 3 * t**2
        return torch.cat([d0, d1, d2, d3], dim=1)  # (n, 4)

    def _get_second_deriv_basis_matrix(self, n, device):
        t = torch.linspace(0, 1, n, device=device).view(-1, 1)
        dd0 = 6 * (1 - t)
        dd1 = -6 * (1 - t) - 6 * (1 - t) + 6 * t  # 即 6*(3*t - 2)
        dd2 = 6 * (1 - t) - 6 * t - 6 * t        # 即 6*(1 - 3*t)
        dd3 = 6 * t
        return torch.cat([dd0, dd1, dd2, dd3], dim=1)  # (n, 4)

    def evaluate(self, control_points):
        """
        control_points: (n_segments, 4, 2)
        Returns: (n_segments, n_samples, 2)
        """
        # (n_samples, 4) @ (n_segments, 4, 2) -> (n_segments, n_samples, 2)
        return self.basis_matrix @ control_points

    def derivative(self, control_points):
        """ (n_segments, n_samples, 2) """
        return self.basis_deriv_matrix @ control_points

    def second_derivative(self, control_points):
        """ (n_segments, n_samples, 2) """
        return self.basis_second_deriv_matrix @ control_points

class BezierUnpacker:
    def __init__(self, n_segments, device='cpu'):
        self.n_segments = n_segments
        self.device = device
        # Precompute the constant transformation matrix M
        self.M = self._build_transformation_matrix(n_segments, device)

    def _build_transformation_matrix(self, n_segments, device):
        """
        Constructs a large sparse-like matrix M such that:
        ControlPoints (N_seg*4, 2) = M (N_seg*4, N_vars) @ Param (N_vars, 2)
        
        Param layout: [P0, P1, P2_0, P3_0, P2_1, P3_1, ..., P2_n, P3_n]
        Total variables (points): 2 + 2 * n_segments
        """
        n_vars = n_segments * 2 + 2
        n_targets = n_segments * 4
        M = torch.zeros((n_targets, n_vars), device=device)

        M[0, 0] = 1.0  # P0_0
        M[1, 1] = 1.0  # P1_0
        M[2, 2] = 1.0  # P2_0
        M[3, 3] = 1.0  # P3_0

        for i in range(1, n_segments):
            target_row = i * 4
            # Index of P2 and P3 for the current segment in the flattened param
            current_p2_idx = i * 2 + 2 
            current_p3_idx = i * 2 + 3
            
            # P0_curr = P3_prev (Anchor point sharing)
            M[target_row + 0, current_p2_idx - 1] = 1.0
            
            # P1_curr = 2 * P3_prev - P2_prev (Linear C1 constraint)
            # Reflection of P2_prev across P3_prev
            M[target_row + 1, current_p2_idx - 1] = 2.0  # Coefficient for P3_prev
            M[target_row + 1, current_p2_idx - 2] = -1.0 # Coefficient for P2_prev
            
            # P2_curr = Optimized coordinate from param
            M[target_row + 2, current_p2_idx] = 1.0
            
            # P3_curr = Optimized coordinate from param
            M[target_row + 3, current_p3_idx] = 1.0
            
        return M

    def unpack(self, param):
        """
        Linearly maps the flattened parameter vector to a structured control point tensor.
        param: (N_vars, 2) tensor containing the unique optimization variables.
        Returns: (n_segments, 4, 2) tensor of Bezier control points.
        """
        # Ensure param is treated as a point list (N_vars, 2)
        p = param.view(-1, 2)
        
        # Matrix multiplication handles all indexing and C1 mirroring simultaneously
        # (N_targets, N_vars) @ (N_vars, 2) -> (N_targets, 2)
        control_points = self.M @ p
        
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