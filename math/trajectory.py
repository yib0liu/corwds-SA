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
        """Single-s reference implementation (loop); use dgamma_dcg_batch for hot paths."""
        N0 = self.basis_ders(s, 0)[0]
        n = self.cg.numel()
        J = self.cg.new_zeros(2, n)
        for i in range(self.n):
            for d in range(2):
                J[d, i * 2 + d] = _bk(N0, i)
        return J

    def dgamma_dcg_batch(self, s: Tensor) -> Tensor:
        """∂γ/∂c_g at each s; shape (m, 2, n) with n = cg.numel()."""
        N0 = self.basis_ders(s, 0)[0]
        n = self.cg.numel()
        J = self.cg.new_zeros(N0.shape[0], 2, n)
        J[:, 0, 0::2] = N0
        J[:, 1, 1::2] = N0
        return J

    def dgamma_s_dcg(self, s: Tensor) -> Tensor:
        """Single-s reference implementation (loop); use dgamma_s_dcg_batch for hot paths."""
        N1 = self.basis_ders(s, 1)[1]
        n = self.cg.numel()
        J = self.cg.new_zeros(2, n)
        for i in range(self.n):
            for d in range(2):
                J[d, i * 2 + d] = _bk(N1, i)
        return J

    def dgamma_s_dcg_batch(self, s: Tensor) -> Tensor:
        """∂γ_s/∂c_g at each s; shape (m, 2, n)."""
        N1 = self.basis_ders(s, 1)[1]
        n = self.cg.numel()
        J = self.cg.new_zeros(N1.shape[0], 2, n)
        J[:, 0, 0::2] = N1
        J[:, 1, 1::2] = N1
        return J

    def dgamma_ss_dcg(self, s: Tensor) -> Tensor:
        N2 = self.basis_ders(s, 2)[2]
        n = self.cg.numel()
        J = self.cg.new_zeros(2, n)
        for i in range(self.n):
            for d in range(2):
                J[d, i * 2 + d] = _bk(N2, i)
        return J


# class LinearTemporalReparam:
#     """Fixed linear reparam: x(t) = t/T, ẋ = 1/T (no c_d DOF)."""

#     def __init__(self, duration: float):
#         self.duration = duration
#         self.cd = torch.zeros(0)

#     def x(self, t: Tensor) -> Tensor:
#         return t / self.duration

#     def x_dot(self, t: Tensor) -> Tensor:
#         return torch.ones_like(t) / self.duration

#     def dx_dcd(self, t: Tensor) -> Tensor:
#         return self.cd

#     def dx_dot_dcd(self, t: Tensor) -> Tensor:
#         return self.cd

#     def d2x_dcd2(self, t: Tensor) -> Tensor:
#         return self.cd.new_zeros(0, 0)

#     def d2x_dot2_dcd(self, t: Tensor) -> Tensor:
#         return self.cd

#     def d2x_dot2_dcd2(self, t: Tensor) -> Tensor:
#         return self.cd.new_zeros(0, 0)


# class ConstantTemporalReparam:
#     """Fixed reparam: x(t) = 0, ẋ = 0 (no c_d DOF)."""

#     def __init__(self, duration: float):
#         self.duration = duration
#         self.cd = torch.zeros(0)

#     def x(self, t: Tensor) -> Tensor:
#         return torch.zeros_like(t)

#     def x_dot(self, t: Tensor) -> Tensor:
#         return torch.zeros_like(t)

#     def dx_dcd(self, t: Tensor) -> Tensor:
#         return self.cd

#     def dx_dot_dcd(self, t: Tensor) -> Tensor:
#         return self.cd

#     def d2x_dcd2(self, t: Tensor) -> Tensor:
#         return self.cd.new_zeros(0, 0)

#     def d2x_dot2_dcd(self, t: Tensor) -> Tensor:
#         return self.cd

#     def d2x_dot2_dcd2(self, t: Tensor) -> Tensor:
#         return self.cd.new_zeros(0, 0)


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


TemporalReparamLike = TemporalReparam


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
        # Temporal reparam is always a spline (linear/constant options removed).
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
    k_tmp: int | None = None,
    reparam: str = "spline",
) -> Trajectory:
    """`k` is the SPATIAL order; `k_tmp` is the TEMPORAL one and defaults to `k`.

    They are separate quantities (B3 wants k_g=5 with k_d=3) and the C++ backend already takes
    `k_sp` and `k_tmp` separately -- Python was collapsing them, which is why raising the
    spatial order would silently have raised the temporal one too.
    """
    spatial = SpatialCurve(cg, k=k, n=cg.shape[0])
    if reparam != "spline":
        raise ValueError(f"only 'spline' temporal reparam is supported, got {reparam!r}")
    temporal = TemporalReparam(cd, duration, k=int(k if k_tmp is None else k_tmp), n=cd.numel())
    return Trajectory(spatial, temporal)