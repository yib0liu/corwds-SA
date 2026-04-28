import torch

class BezierCubic():
    def __init__(self, device="cpu", lut_samples=100):
        self.device = device
        self.lut_samples = int(lut_samples)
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
        t_samples = torch.linspace(0, 1, self.lut_samples, device=self.device).view(-1, 1)
        bezier_samples = self.evaluate(control_points, t_samples)  # (nseg, lut_samples, 2)
        
        # (nseg * lut_samples, 2)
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
        local_t = (global_t - seg_indices.to(dtype=torch.float64)).view(-1, 1)

        basis = self.basis_matrix(local_t)  # (N, 4)
        selected_cp = self.control_points[seg_indices]  # (N, 4, 2)
        res = torch.matmul(basis.unsqueeze(1), selected_cp).squeeze(1)
        return res

class BezierUnpacker:
    """Linear (M, B) mapping from a free-variable vector to the full
    (n_segments, 4, dim) stack of C1-continuous cubic control points.

    Supports:
      * dim = 2 (XY curve)  or  dim = 1 (scalar curve, e.g. u(t)).
      * free_end = False  -> P3 of the last segment is clamped to `p_end`.
      * free_end = True   -> P3 of the last segment is a FREE variable
                             (one extra scalar per dimension). Used for
                             u(t) where the total arc length is not known
                             ahead of time.
      * p_second != None  -> P1 of segment 0 is clamped to `p_second`,
                             which fixes the start TANGENT direction (and
                             magnitude). Useful for stitching an iter to
                             the previous one with geometric C1 continuity.
                             Reduces the free-variable count by 1.

    P0 of segment 0 is always fixed at `p_start`.
    """

    def __init__(self, n_segments, p_start, p_second=None, p_end=None, *,
                 dim=2, free_end=False, device='cpu'):
        assert dim in (1, 2), "dim must be 1 or 2"
        assert n_segments >= 1
        if not free_end:
            assert p_end is not None, "p_end required when free_end=False"
        if p_second is not None and free_end:
            raise NotImplementedError(
                "BezierUnpacker: p_second + free_end is not supported"
            )

        self.n_segments = n_segments
        self.dim = int(dim)
        self.free_end = bool(free_end)
        self.device = device

        self.p_start = torch.as_tensor(
            p_start, device=device, dtype=torch.float64,
        ).view(self.dim)
        self.p_end = None if free_end else torch.as_tensor(
            p_end, device=device, dtype=torch.float64,
        ).view(self.dim)
        self.p_second = None if p_second is None else torch.as_tensor(
            p_second, device=device, dtype=torch.float64,
        ).view(self.dim)

        if free_end:
            self.M, self.B = self._build_C1_matrix(
                n_segments, self.p_start, device,
            )
        elif self.p_second is not None:
            self.M, self.B = self._build_C1_matrix_fixend_tangent(
                n_segments, self.p_start, self.p_second, self.p_end, device,
            )
        else:
            self.M, self.B = self._build_C1_matrix_fixend(
                n_segments, self.p_start, self.p_end, device,
            )

        # number of free scalar variables this unpacker consumes per dim
        # (matches the M / B layout that was actually built above).
        self.n_vars = int(self.M.shape[1])

    def _build_C1_matrix(self, n_segments, p_start, device):
        # Free-variable count:
        #   fixed end -> last segment contributes P2 only (1 new var).
        #   free  end -> last segment contributes P2 and P3    (2 new vars).
        n_vars = n_segments * 2 + 1
        n_targets = n_segments * 4
        M = torch.zeros((n_targets, n_vars), device=device, dtype=torch.float64)
        B = torch.zeros((n_targets, self.dim), device=device, dtype=torch.float64)

        # --- Single-segment special case ---
        if n_segments == 1:
            B[0] = p_start
            M[1, 0] = 1.0           # P1 = Param[0]
            M[2, 1] = 1.0           # P2 = Param[1]
            M[3, 2] = 1.0       # P3 = Param[2]
            return M, B

        # --- Segment 0 (P0 fixed, P1/P2/P3 free) ---
        B[0] = p_start
        M[1, 0] = 1.0               # P1_0 = Param[0]
        M[2, 1] = 1.0               # P2_0 = Param[1]
        M[3, 2] = 1.0               # P3_0 = Param[2]

        # --- Interior segments 1 .. n-2 ---
        for i in range(1, n_segments - 1):
            idx = i * 4
            prev_p2_col = (i - 1) * 2 + 1
            prev_p3_col = (i - 1) * 2 + 2

            M[idx + 0, prev_p3_col] = 1.0           # P0_i = P3_{i-1}
            M[idx + 1, prev_p3_col] = 2.0           # P1_i = 2*P3_{i-1} - P2_{i-1}
            M[idx + 1, prev_p2_col] = -1.0
            M[idx + 2, i * 2 + 1] = 1.0             # P2_i
            M[idx + 3, i * 2 + 2] = 1.0             # P3_i

        # --- Last segment n-1 ---
        last_idx = (n_segments - 1) * 4
        prev_p2_col = (n_segments - 2) * 2 + 1
        prev_p3_col = (n_segments - 2) * 2 + 2

        M[last_idx + 0, prev_p3_col] = 1.0
        M[last_idx + 1, prev_p3_col] = 2.0
        M[last_idx + 1, prev_p2_col] = -1.0
        # P2_last is ALWAYS a new free var; its column is the last-but-one
        # when free_end=True, or the last one when fixed.
        p2_col = (n_vars - 2)
        M[last_idx + 2, p2_col] = 1.0
        M[last_idx + 3, n_vars - 1] = 1.0       # P3_last = free var
        # P3_last fixed

        return M, B

    def _build_C1_matrix_fixend_tangent(self, n_segments, p_start, p_second,
                                        p_end, device):
        """Like `_build_C1_matrix_fixend` but with P1 of segment 0 also
        clamped to ``p_second`` (i.e. start position AND start tangent are
        fixed). Free-variable count is 2 * n_segments - 1.

        Var layout:
            seg 0:  P2_0 = Param[0], P3_0 = Param[1]            (2 vars)
            seg i (1 .. n-2): P2_i = Param[2i], P3_i = Param[2i+1]
            seg n-1 (last):   P2_{n-1} = Param[2(n-1)] = Param[n_vars - 1]
                              P3_{n-1} = p_end (B-fixed)
        """
        n_vars = n_segments * 2 - 1
        n_targets = n_segments * 4
        M = torch.zeros((n_targets, n_vars), device=device, dtype=torch.float64)
        B = torch.zeros((n_targets, self.dim), device=device, dtype=torch.float64)

        # --- Single-segment special case (P0=B, P1=B, P2=Param[0], P3=B) ---
        if n_segments == 1:
            B[0] = p_start
            B[1] = p_second
            M[2, 0] = 1.0
            B[3] = p_end
            return M, B

        # --- Segment 0: P0=B, P1=B, P2/P3 free ---
        B[0] = p_start
        B[1] = p_second
        M[2, 0] = 1.0   # P2_0 = Param[0]
        M[3, 1] = 1.0   # P3_0 = Param[1]

        # --- Interior segments 1 .. n-2 (C1 propagation) ---
        for i in range(1, n_segments - 1):
            idx = i * 4
            prev_p2_col = (i - 1) * 2        # seg 0: 0; seg 1: 2; ...
            prev_p3_col = (i - 1) * 2 + 1    # seg 0: 1; seg 1: 3; ...

            M[idx + 0, prev_p3_col] = 1.0           # P0_i = P3_{i-1}
            M[idx + 1, prev_p3_col] = 2.0           # P1_i = 2*P3_{i-1} - P2_{i-1}
            M[idx + 1, prev_p2_col] = -1.0
            M[idx + 2, i * 2] = 1.0                 # P2_i
            M[idx + 3, i * 2 + 1] = 1.0             # P3_i

        # --- Last segment n-1: P2 free, P3 fixed = p_end ---
        last_idx = (n_segments - 1) * 4
        prev_p2_col = (n_segments - 2) * 2
        prev_p3_col = (n_segments - 2) * 2 + 1

        M[last_idx + 0, prev_p3_col] = 1.0
        M[last_idx + 1, prev_p3_col] = 2.0
        M[last_idx + 1, prev_p2_col] = -1.0
        M[last_idx + 2, n_vars - 1] = 1.0           # P2_last = last free var
        B[last_idx + 3] = p_end                     # P3_last fixed

        return M, B

    def _build_C1_matrix_fixend(self, n_segments, p_start, p_end, device):
        # Free-variable count:
        #   fixed end -> last segment contributes P2 only (1 new var).
        #   free  end -> last segment contributes P2 and P3    (2 new vars).
        n_vars = n_segments * 2
        n_targets = n_segments * 4
        M = torch.zeros((n_targets, n_vars), device=device, dtype=torch.float64)
        B = torch.zeros((n_targets, self.dim), device=device, dtype=torch.float64)

        # --- Single-segment special case ---
        if n_segments == 1:
            B[0] = p_start
            M[1, 0] = 1.0           # P1 = Param[0]
            M[2, 1] = 1.0           # P2 = Param[1]
            B[3] = p_end
            return M, B

        # --- Segment 0 (P0 fixed, P1/P2/P3 free) ---
        B[0] = p_start
        M[1, 0] = 1.0               # P1_0 = Param[0]
        M[2, 1] = 1.0               # P2_0 = Param[1]
        M[3, 2] = 1.0               # P3_0 = Param[2]

        # --- Interior segments 1 .. n-2 ---
        for i in range(1, n_segments - 1):
            idx = i * 4
            prev_p2_col = (i - 1) * 2 + 1
            prev_p3_col = (i - 1) * 2 + 2

            M[idx + 0, prev_p3_col] = 1.0           # P0_i = P3_{i-1}
            M[idx + 1, prev_p3_col] = 2.0           # P1_i = 2*P3_{i-1} - P2_{i-1}
            M[idx + 1, prev_p2_col] = -1.0
            M[idx + 2, i * 2 + 1] = 1.0             # P2_i
            M[idx + 3, i * 2 + 2] = 1.0             # P3_i

        # --- Last segment n-1 ---
        last_idx = (n_segments - 1) * 4
        prev_p2_col = (n_segments - 2) * 2 + 1
        prev_p3_col = (n_segments - 2) * 2 + 2

        M[last_idx + 0, prev_p3_col] = 1.0
        M[last_idx + 1, prev_p3_col] = 2.0
        M[last_idx + 1, prev_p2_col] = -1.0
        # P2_last is ALWAYS a new free var; its column is the last-but-one
        # when free_end=True, or the last one when fixed.
        p2_col = n_vars - 1
        M[last_idx + 2, p2_col] = 1.0
        B[last_idx + 3] = p_end                 # P3_last fixed

        return M, B

    def unpack(self, param):
        """Linearly map the flat param vector to the control-point stack.

        param : (n_vars,) or (n_vars, dim) tensor.
        Returns
            dim == 2 : (n_segments, 4, 2)
            dim == 1 : (n_segments, 4)
        """
        p = param.reshape(-1, self.dim).to(dtype=self.M.dtype, device=self.M.device)
        control_points = self.M @ p + self.B            # (n_targets, dim)

        if self.dim == 1:
            return control_points.view(self.n_segments, 4)
        return control_points.view(self.n_segments, 4, self.dim)
    

# class BezierCompact:
#     def __init__(self, n_segments, n_samples=64, device='cpu'):
#         self.n_segments = n_segments
#         self.n_samples = n_samples
#         self.device = device
        
#         # 1. 拿到之前的两个基础矩阵
#         # B: (n_samples, 4)
#         # M: (n_segments * 4, n_vars)
#         temp_bezier = BezierCubic(n_samples, device)
#         temp_unpacker = BezierUnpacker(n_segments, device)
        
#         B = temp_bezier.basis_matrix
#         dB = temp_bezier._get_deriv_basis_matrix(n_samples, device)
#         ddB = temp_bezier._get_second_deriv_basis_matrix(n_samples, device)
#         M = temp_unpacker.M

#         # 2. 构造分块对角矩阵 B_block: (n_segments * n_samples, n_segments * 4)
#         # 这一步将每一段的采样逻辑平铺开
#         self.G = self._compose(B, M)
#         self.G_vel = self._compose(dB, M)
#         self.G_acc = self._compose(ddB, M)

#     def _compose(self, B, M):
#         # 构造分块对角基矩阵
#         # B 是 (ns, 4)，我们需要把它复制 n_segments 次，放在对角线上
#         # 结果维度应该是 (n_segments * n_samples, n_segments * 4)
#         B_block = torch.block_diag(*([B] * self.n_segments))
        
#         # 终极合成：G = B_block @ M
#         # 维度：(n_segments * n_samples, n_vars)
#         return B_block @ M

#     def get_all(self, param):
#         """
#         param: (n_vars, 2)
#         """
#         p = param.view(-1, 2)
#         x = self.G @ p          # (N_total_samples, 2)
#         vel = self.G_vel @ p    # (N_total_samples, 2)
#         acc = self.G_acc @ p    # (N_total_samples, 2)
#         return x, vel, acc