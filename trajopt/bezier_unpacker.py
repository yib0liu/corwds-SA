import numpy as np
import torch


def _p2_seg0(P0, P3, tdir0, alpha=0.2):
    P0, P3, tdir0 = map(np.asarray, (P0, P3, tdir0))
    sl = float(np.linalg.norm(P3 - P0))
    tn = float(np.linalg.norm(tdir0))
    if tn > 1e-12 and sl > 1e-12:
        return P3 - (tdir0 / tn) * (alpha * sl)
    return P3 - (P3 - P0) * alpha


def _p2_chord(P0, P3, alpha=0.2):
    P0, P3 = map(np.asarray, (P0, P3))
    return P3 - (P3 - P0) * alpha


class BezierUnpacker2DFreeEnd:
    """2D, P0/P1 fixed per seg (seg0 from args); last P3 free. n_vars = 2n."""

    dim = 2

    def __init__(self, n_segments, p_start, p_second, device="cpu"):
        self.n_segments = int(n_segments)
        self.device = device
        self.p_start = torch.as_tensor(p_start, device=device, dtype=torch.float64).view(2)
        self.p_second = torch.as_tensor(p_second, device=device, dtype=torch.float64).view(2)
        self.build_c1()
        self.n_vars = int(self.M.shape[1])

    def build_c1(self):
        n, p0, p1, d = self.n_segments, self.p_start, self.p_second, self.device
        nv = 2 * n
        G = torch.zeros((n * 4, nv), device=d, dtype=torch.float64)
        B = torch.zeros((n * 4, 2), device=d, dtype=torch.float64)
        if n == 1:
            B[0], B[1] = p0, p1
            G[2, 0], G[3, 1] = 1.0, 1.0
            self.M, self.B = G, B
            return
        B[0], B[1] = p0, p1
        G[2, 0], G[3, 1] = 1.0, 1.0
        for i in range(1, n - 1):
            j = i * 4
            a, b = (i - 1) * 2, (i - 1) * 2 + 1
            G[j, b] = 1.0
            G[j + 1, b] = 2.0
            G[j + 1, a] = -1.0
            G[j + 2, i * 2] = 1.0
            G[j + 3, i * 2 + 1] = 1.0
        j = (n - 1) * 4
        a, b = (n - 2) * 2, (n - 2) * 2 + 1
        G[j, b] = 1.0
        G[j + 1, b] = 2.0
        G[j + 1, a] = -1.0
        G[j + 2, nv - 2] = 1.0
        G[j + 3, nv - 1] = 1.0
        self.M, self.B = G, B

    def unpack(self, param):
        p = param.reshape(-1, 2).to(dtype=self.M.dtype, device=self.M.device)
        return (self.M @ p + self.B).view(self.n_segments, 4, 2)

    def init_param(self, waypoints):
        w = np.asarray(waypoints, dtype=np.float64)
        if w.shape[0] - 1 != self.n_segments:
            raise ValueError("init_param: n_waypoints mismatch")
        alpha = 0.2
        t0 = self.p_second.detach().cpu().numpy() - w[0]
        rows = []
        for k in range(self.n_segments):
            P0, P3 = w[k].copy(), w[k + 1].copy()
            P2 = _p2_seg0(P0, P3, t0, alpha) if k == 0 else _p2_chord(P0, P3, alpha)
            rows.extend([P2, P3])
        out = np.stack(rows, axis=0)
        if out.shape[0] != self.n_vars:
            raise RuntimeError(f"init_param rows {out.shape[0]} != n_vars {self.n_vars}")
        return out


class BezierUnpacker2DFixEnd:
    """2D, P0/P1 fixed per seg; last P3 = p_end fixed. n_vars = 2n - 1."""

    dim = 2

    def __init__(self, n_segments, p_start, p_second, p_end, device="cpu"):
        self.n_segments = int(n_segments)
        self.device = device
        self.p_start = torch.as_tensor(p_start, device=device, dtype=torch.float64).view(2)
        self.p_second = torch.as_tensor(p_second, device=device, dtype=torch.float64).view(2)
        self.p_end = torch.as_tensor(p_end, device=device, dtype=torch.float64).view(2)
        self.build_c1()
        self.n_vars = int(self.M.shape[1])

    def build_c1(self):
        n = self.n_segments
        p0, p1, pend = self.p_start, self.p_second, self.p_end
        d, nv = self.device, 2 * n - 1
        G = torch.zeros((n * 4, nv), device=d, dtype=torch.float64)
        B = torch.zeros((n * 4, 2), device=d, dtype=torch.float64)
        if n == 1:
            B[0], B[1] = p0, p1
            G[2, 0] = 1.0
            B[3] = pend
            self.M, self.B = G, B
            return
        B[0], B[1] = p0, p1
        G[2, 0], G[3, 1] = 1.0, 1.0
        for i in range(1, n - 1):
            j = i * 4
            a, b = (i - 1) * 2, (i - 1) * 2 + 1
            G[j, b] = 1.0
            G[j + 1, b] = 2.0
            G[j + 1, a] = -1.0
            G[j + 2, i * 2] = 1.0
            G[j + 3, i * 2 + 1] = 1.0
        j = (n - 1) * 4
        a, b = (n - 2) * 2, (n - 2) * 2 + 1
        G[j, b] = 1.0
        G[j + 1, b] = 2.0
        G[j + 1, a] = -1.0
        G[j + 2, nv - 1] = 1.0
        B[j + 3] = pend
        self.M, self.B = G, B

    def unpack(self, param):
        p = param.reshape(-1, 2).to(dtype=self.M.dtype, device=self.M.device)
        return (self.M @ p + self.B).view(self.n_segments, 4, 2)

    def init_param(self, waypoints):
        w = np.asarray(waypoints, dtype=np.float64)
        if w.shape[0] - 1 != self.n_segments:
            raise ValueError("init_param: n_waypoints mismatch")
        alpha = 0.2
        t0 = self.p_second.detach().cpu().numpy() - w[0]
        rows = []
        n = self.n_segments
        for k in range(n - 1):
            P0, P3 = w[k].copy(), w[k + 1].copy()
            P2 = _p2_seg0(P0, P3, t0, alpha) if k == 0 else _p2_chord(P0, P3, alpha)
            rows.extend([P2, P3])
        rows.append(_p2_chord(w[-2], w[-1], alpha))
        out = np.stack(rows, axis=0)
        if out.shape[0] != self.n_vars:
            raise RuntimeError(f"init_param rows {out.shape[0]} != n_vars {self.n_vars}")
        return out


class BezierUnpacker1DU:
    """1D u(t): seg0 P0 fixed, P1 free; i>0 P0/P1 from C1; last P3 free. n_vars = 2n + 1."""

    dim = 1

    def __init__(self, n_segments, p_start=0.0, device="cpu"):
        self.n_segments = int(n_segments)
        self.device = device
        self.p_start = torch.as_tensor(p_start, device=device, dtype=torch.float64).view(1)
        self.build_c1()
        self.n_vars = int(self.M.shape[1])

    def build_c1(self):
        n = self.n_segments
        p0 = self.p_start
        d = self.device
        nv = n * 2 + 1
        T = n * 4
        M = torch.zeros((T, nv), device=d, dtype=torch.float64)
        B = torch.zeros((T, 1), device=d, dtype=torch.float64)
        if n == 1:
            B[0, 0] = p0
            M[1, 0] = 1.0
            M[2, 1] = 1.0
            M[3, 2] = 1.0
            self.M, self.B = M, B
            return
        B[0, 0] = p0
        M[1, 0] = 1.0
        M[2, 1] = 1.0
        M[3, 2] = 1.0
        for i in range(1, n - 1):
            idx = i * 4
            a, b = (i - 1) * 2 + 1, (i - 1) * 2 + 2
            M[idx + 0, b] = 1.0
            M[idx + 1, b] = 2.0
            M[idx + 1, a] = -1.0
            M[idx + 2, i * 2 + 1] = 1.0
            M[idx + 3, i * 2 + 2] = 1.0
        last_idx = (n - 1) * 4
        a, b = (n - 2) * 2 + 1, (n - 2) * 2 + 2
        M[last_idx + 0, b] = 1.0
        M[last_idx + 1, b] = 2.0
        M[last_idx + 1, a] = -1.0
        M[last_idx + 2, nv - 2] = 1.0
        M[last_idx + 3, nv - 1] = 1.0
        self.M, self.B = M, B

    def unpack(self, param):
        p = param.reshape(-1, 1).to(dtype=self.M.dtype, device=self.M.device)
        return (self.M @ p + self.B).view(self.n_segments, 4)

    def init_param(self, k, dt):
        k = torch.as_tensor(k, device=self.device, dtype=torch.float64).flatten()
        n = self.n_segments
        dt = float(dt)
        u = torch.zeros(n + 1, device=self.device, dtype=torch.float64)
        for i in range(n):
            u[i + 1] = u[i] + float(k[i]) * dt
        desired = torch.zeros(n * 4, device=self.device, dtype=torch.float64)
        for i in range(n):
            u0, u1 = u[i], u[i + 1]
            desired[i * 4 + 0] = u0
            desired[i * 4 + 1] = u0 + (u1 - u0) / 3.0
            desired[i * 4 + 2] = u0 + 2.0 * (u1 - u0) / 3.0
            desired[i * 4 + 3] = u1
        B = self.B.squeeze(-1)
        rhs = (desired - B).unsqueeze(-1)
        return torch.linalg.lstsq(self.M, rhs).solution.squeeze(-1)
