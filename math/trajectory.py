"""B-spline trajectory: p(t) = γ(x(t)) with open clamped spatial/temporal splines."""

from __future__ import annotations

import torch
from torch import Tensor

from bspline import Bspline, _bk



class SpatialCurve(Bspline):
    """γ(s) = Σ_i N_{i,k}(s) P_i  (open clamped B-spline, linear in control points)."""

    def __init__(self, cg: Tensor, *, k: int, n: int):
        super().__init__(k, n)
        self.cg = cg.reshape(-1, 2)
        if self.cg.shape[0] != n:
            raise ValueError(f"expected {n} spatial CP, got {self.cg.shape[0]}")

    def gamma(self, s: Tensor) -> Tensor:
        N0 = self.basis_ders(s, 0)[0]
        return torch.einsum("...i,ix->...x", N0, self.cg)

    def gamma_s(self, s: Tensor) -> Tensor:
        N1 = self.basis_ders(s, 1)[1]
        return torch.einsum("...i,ix->...x", N1, self.cg)

    def gamma_ss(self, s: Tensor) -> Tensor:
        N2 = self.basis_ders(s, 2)[2]
        return torch.einsum("...i,ix->...x", N2, self.cg)

    def gamma_sss(self, s: Tensor) -> Tensor:
        N3 = self.basis_ders(s, 3)[3]
        return torch.einsum("...i,ix->...x", N3, self.cg)

    def dgamma_dcg(self, s: Tensor) -> Tensor:
        N0 = self.basis_ders(s, 0)[0]
        n = self.cg.numel()
        J = self.cg.new_zeros(2, n)
        for i in range(self.n):
            for d in range(2):
                J[d, i * 2 + d] = _bk(N0, i)
        return J

    def dgamma_s_dcg(self, s: Tensor) -> Tensor:
        N1 = self.basis_ders(s, 1)[1]
        n = self.cg.numel()
        J = self.cg.new_zeros(2, n)
        for i in range(self.n):
            for d in range(2):
                J[d, i * 2 + d] = _bk(N1, i)
        return J

    def dgamma_ss_dcg(self, s: Tensor) -> Tensor:
        N2 = self.basis_ders(s, 2)[2]
        n = self.cg.numel()
        J = self.cg.new_zeros(2, n)
        for i in range(self.n):
            for d in range(2):
                J[d, i * 2 + d] = _bk(N2, i)
        return J


class LinearTemporalReparam:
    """Fixed linear reparam: x(t) = t/T, ẋ = 1/T (no c_d DOF)."""

    def __init__(self, duration: float):
        self.duration = duration
        self.cd = torch.zeros(0)

    def x(self, t: Tensor) -> Tensor:
        return t / self.duration

    def x_dot(self, t: Tensor) -> Tensor:
        return torch.ones_like(t) / self.duration

    def dx_dcd(self, t: Tensor) -> Tensor:
        return self.cd

    def dx_dot_dcd(self, t: Tensor) -> Tensor:
        return self.cd

    def d2x_dcd2(self, t: Tensor) -> Tensor:
        return self.cd.new_zeros(0, 0)

    def d2x_dot2_dcd(self, t: Tensor) -> Tensor:
        return self.cd

    def d2x_dot2_dcd2(self, t: Tensor) -> Tensor:
        return self.cd.new_zeros(0, 0)


class ConstantTemporalReparam:
    """Fixed reparam: x(t) = 0, ẋ = 0 (no c_d DOF)."""

    def __init__(self, duration: float):
        self.duration = duration
        self.cd = torch.zeros(0)

    def x(self, t: Tensor) -> Tensor:
        return torch.zeros_like(t)

    def x_dot(self, t: Tensor) -> Tensor:
        return torch.zeros_like(t)

    def dx_dcd(self, t: Tensor) -> Tensor:
        return self.cd

    def dx_dot_dcd(self, t: Tensor) -> Tensor:
        return self.cd

    def d2x_dcd2(self, t: Tensor) -> Tensor:
        return self.cd.new_zeros(0, 0)

    def d2x_dot2_dcd(self, t: Tensor) -> Tensor:
        return self.cd

    def d2x_dot2_dcd2(self, t: Tensor) -> Tensor:
        return self.cd.new_zeros(0, 0)


class TemporalReparam(Bspline):
    """x(t) = Σ_j N_{j,k}(t/T) u_j  (open clamped B-spline)."""

    def __init__(self, cd: Tensor, duration: float, *, k: int, n: int):
        super().__init__(k, n)
        self.cd = cd.reshape(-1)
        self.duration = duration
        if self.cd.numel() != n:
            raise ValueError(f"expected {n} temporal CP, got {self.cd.numel()}")

    def x(self, t: Tensor) -> Tensor:
        N0 = self.basis_ders(t / self.duration, 0)[0]
        return torch.einsum("...i,i->...", N0, self.cd)

    def x_dot(self, t: Tensor) -> Tensor:
        N1 = self.basis_ders(t / self.duration, 1)[1]
        return torch.einsum("...i,i->...", N1, self.cd) / self.duration

    def dx_dcd(self, t: Tensor) -> Tensor:
        N0 = self.basis_ders(t / self.duration, 0)[0]
        return N0.reshape(-1)

    def dx_dot_dcd(self, t: Tensor) -> Tensor:
        N1 = self.basis_ders(t / self.duration, 1)[1]
        return N1.reshape(-1) / self.duration

    def d2x_dcd2(self, t: Tensor) -> Tensor:
        n = self.cd.numel()
        return self.cd.new_zeros(n, n)

    def d2x_dot2_dcd(self, t: Tensor) -> Tensor:
        return 2.0 * self.x_dot(t) * self.dx_dot_dcd(t)

    def d2x_dot2_dcd2(self, t: Tensor) -> Tensor:
        dxd = self.dx_dot_dcd(t)
        return 2.0 * torch.outer(dxd, dxd)


TemporalReparamLike = LinearTemporalReparam | ConstantTemporalReparam | TemporalReparam


class Trajectory:
    """p(t) = γ(x(t)); composed from a spatial curve and a temporal reparam."""

    def __init__(self, spatial: SpatialCurve, temporal: TemporalReparamLike):
        self.spatial = spatial
        self.temporal = temporal

    @property
    def duration(self) -> float:
        return self.temporal.duration

    @property
    def cg(self) -> Tensor:
        return self.spatial.cg

    @property
    def cd(self) -> Tensor:
        return self.temporal.cd

    @property
    def reparam(self) -> str:
        if isinstance(self.temporal, LinearTemporalReparam):
            return "linear"
        if isinstance(self.temporal, ConstantTemporalReparam):
            return "constant"
        return "spline"

    def x(self, t: Tensor) -> Tensor:
        return self.temporal.x(t)

    def p(self, t: Tensor) -> Tensor:
        return self.spatial.gamma(self.x(t))

    def p_dot(self, t: Tensor) -> Tensor:
        gs = self.spatial.gamma_s(self.x(t))
        return gs * self.temporal.x_dot(t).unsqueeze(-1)

    def dp_dcg(self, t: Tensor) -> Tensor:
        return self.spatial.dgamma_dcg(self.x(t))

    def dp_dcd(self, t: Tensor) -> Tensor:
        gs = self.spatial.gamma_s(self.x(t))
        return torch.einsum("d,c->dc", gs, self.temporal.dx_dcd(t))


def make_trajectory(
    cg: Tensor,
    cd: Tensor,
    duration: float,
    *,
    k: int,
    reparam: str,
) -> Trajectory:
    spatial = SpatialCurve(cg, k=k, n=cg.shape[0])
    if reparam == "linear":
        temporal: TemporalReparamLike = LinearTemporalReparam(duration)
    elif reparam == "constant":
        temporal = ConstantTemporalReparam(duration)
    else:
        temporal = TemporalReparam(cd, duration, k=k, n=cd.numel())
    return Trajectory(spatial, temporal)


def rebuild_trajectory(traj: Trajectory, cg: Tensor, cd: Tensor) -> Trajectory:
    """Same B-spline structure (k, n), new control points."""
    k, n = traj.spatial.k, traj.spatial.n
    if isinstance(traj.temporal, TemporalReparam):
        temporal: TemporalReparamLike = TemporalReparam(
            cd, traj.duration, k=traj.temporal.k, n=traj.temporal.n
        )
    else:
        temporal = traj.temporal
    return Trajectory(SpatialCurve(cg, k=k, n=n), temporal)


def resample_polyline_cp(waypoints: Tensor, n: int) -> Tensor:
    """Place n control points along a polyline (uniform in cumulative chord length)."""
    wp = waypoints.reshape(-1, waypoints.shape[-1])
    if n <= 1:
        return wp[:1].clone()
    if wp.shape[0] == 1:
        return wp.repeat(n, 1)
    seg = wp[1:] - wp[:-1]
    lens = seg.norm(dim=-1)
    cum = torch.cat([torch.zeros(1, dtype=wp.dtype, device=wp.device), lens.cumsum(0)])
    total = cum[-1].item()
    if total < 1e-15:
        return wp[0:1].repeat(n, 1)
    targets = torch.linspace(0.0, total, n, dtype=wp.dtype, device=wp.device)
    out = torch.zeros(n, wp.shape[-1], dtype=wp.dtype, device=wp.device)
    j = 0
    for i, t in enumerate(targets):
        while j + 1 < cum.numel() - 1 and float(cum[j + 1].item()) < float(t.item()):
            j += 1
        seg_len = float(lens[j].item())
        if seg_len < 1e-15:
            out[i] = wp[j]
        else:
            alpha = (float(t.item()) - float(cum[j].item())) / seg_len
            out[i] = wp[j] + alpha * seg[j]
    return out


def assert_init_traj_start_x(
    cg: Tensor,
    cd: Tensor,
    duration: float,
    *,
    x_min: float,
    reparam: str,
    k: int,
) -> None:
    """Require initial trajectory position ``p(0)`` outside the wall (``p(0).x > x_min``)."""
    traj = make_trajectory(cg, cd, duration, k=k, reparam=reparam)
    t0 = torch.tensor(0.0)
    p0_x = float(traj.p(t0)[0].item())
    if p0_x <= x_min:
        raise ValueError(f"init trajectory start p(0).x={p0_x:.4g} must be > {x_min}")
