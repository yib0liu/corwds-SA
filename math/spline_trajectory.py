"""B-spline trajectory: p(t) = γ(x(t)) with open clamped spatial/temporal splines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from utils import load_config

_CONFIG = load_config(Path(__file__).resolve().parent / "config.yml")

from bspline import (
    _bk,
    bspline_basis_ders_batch,
    make_open_uniform_knots,
    n_spans2n_cp,
    n_spans as bspline_n_spans,
)

DEFAULT_TRAJ_DURATION = 2.5
INIT_TRAJ_START_X_MIN = 0.4


@dataclass(frozen=True)
class AgentSplineSpec:
    """Per-agent B-spline geometry: spatial γ(s) and temporal x(t) as (k, n) tuples."""

    spatial_kn: tuple[int, int]
    temporal_kn: tuple[int, int]
    reparam: str = "spline"

    @classmethod
    def uniform(
        cls,
        *,
        k: int,
        n_spatial_spans: int,
        n_temporal_spans: int,
        reparam: str = "spline",
    ) -> AgentSplineSpec:
        return cls(
            spatial_kn=(k, n_spans2n_cp(n_spatial_spans, k)),
            temporal_kn=(k, n_spans2n_cp(n_temporal_spans, k)),
            reparam=reparam,
        )

    @property
    def k(self) -> int:
        return self.spatial_kn[0]

    @property
    def n_cg(self) -> int:
        return self.spatial_kn[1] * 2

    @property
    def n_cd(self) -> int:
        return 0 if self.reparam in ("linear", "constant") else self.temporal_kn[1]

    @property
    def n_agent(self) -> int:
        return self.n_cg + self.n_cd


# Back-compat alias
SplineLayout = AgentSplineSpec


def agent_offsets(agent_sizes: list[int]) -> list[int]:
    """Start index of each agent block in concatenated flat [A, B, …]."""
    offsets = [0]
    for s in agent_sizes[:-1]:
        offsets.append(offsets[-1] + s)
    return offsets


def split_flat(flat: Tensor, specs: list[AgentSplineSpec]) -> list[TrajParams]:
    flat = flat.reshape(-1)
    params: list[TrajParams] = []
    off = 0
    for spec in specs:
        n = spec.n_agent
        params.append(TrajParams.from_flat(flat[off : off + n], n_cd=spec.n_cd))
        off += n
    if off != flat.numel():
        raise ValueError(f"flat length {flat.numel()} != sum of agent blocks {off}")
    return params


def pack_flats(params: list[TrajParams]) -> Tensor:
    return torch.cat([p.flat() for p in params])


def make_trajectory(params: TrajParams, duration: float, spec: AgentSplineSpec) -> Trajectory:
    return Trajectory(
        params,
        duration,
        spatial_kn=spec.spatial_kn,
        temporal_kn=spec.temporal_kn,
        reparam=spec.reparam,
    )


def fixed_start_indices(specs: list[AgentSplineSpec]) -> list[int]:
    """Flat indices pinned when fixing p(0): c_g[0] (and c_d[0] if spline reparam)."""
    idx: list[int] = []
    for off, spec in zip(agent_offsets([s.n_agent for s in specs]), specs):
        idx.extend([off + 0, off + 1])
        if spec.reparam == "spline":
            idx.append(off + spec.n_cg)
    return idx


@dataclass
class TrajParams:
    cg: Tensor  # (n_g, 2) spatial B-spline control points
    cd: Tensor  # (n_d,) temporal B-spline control values

    @property
    def n_cg(self) -> int:
        return self.cg.numel()

    @property
    def n_cd(self) -> int:
        return self.cd.numel()

    @property
    def n_cg_rows(self) -> int:
        return self.cg.shape[0]

    def flat(self) -> Tensor:
        return torch.cat([self.cg.reshape(-1), self.cd.reshape(-1)])

    @staticmethod
    def from_flat(flat: Tensor, n_cd: int) -> TrajParams:
        flat = flat.reshape(-1)
        if n_cd == 0:
            n_cg = flat.numel()
            if n_cg <= 0 or n_cg % 2 != 0:
                raise ValueError(f"flat length {flat.numel()} incompatible with linear reparam (n_cd=0)")
            return TrajParams(cg=flat.reshape(n_cg // 2, 2), cd=flat.new_zeros(0))
        n_cg = flat.numel() - n_cd
        if n_cg <= 0 or n_cg % 2 != 0:
            raise ValueError(f"flat length {flat.numel()} incompatible with n_cd={n_cd}")
        return TrajParams(cg=flat[:n_cg].reshape(n_cg // 2, 2), cd=flat[n_cg:])


class SpatialCurve:
    """γ(s) = Σ_i N_{i,k}(s) P_i  (open clamped B-spline, linear in control points)."""

    def __init__(self, cg: Tensor, *, k: int, n: int):
        self.cg = cg.reshape(-1, 2)
        self.k = k
        self.n_cp = n
        if self.cg.shape[0] != n:
            raise ValueError(f"expected {n} spatial CP, got {self.cg.shape[0]}")
        self.knots = make_open_uniform_knots(n, k, dtype=self.cg.dtype, device=self.cg.device)
        self.degree = k - 1
        self.n_basis = n
        self.n_spans = bspline_n_spans(k, n)

    def _ders(self, u: Tensor, max_deriv: int = 3) -> Tensor:
        return bspline_basis_ders_batch(u, self.knots, self.k, self.n_cp, max_deriv)

    def gamma(self, s: Tensor) -> Tensor:
        N0 = self._ders(s, 0)[0]
        return torch.einsum("...i,ix->...x", N0, self.cg)

    def gamma_s(self, s: Tensor) -> Tensor:
        N1 = self._ders(s, 1)[1]
        return torch.einsum("...i,ix->...x", N1, self.cg)

    def gamma_ss(self, s: Tensor) -> Tensor:
        N2 = self._ders(s, 2)[2]
        return torch.einsum("...i,ix->...x", N2, self.cg)

    def gamma_sss(self, s: Tensor) -> Tensor:
        N3 = self._ders(s, 3)[3]
        return torch.einsum("...i,ix->...x", N3, self.cg)

    def dgamma_dcg(self, s: Tensor) -> Tensor:
        N0 = self._ders(s, 0)[0]
        n = self.cg.numel()
        J = torch.zeros(2, n, dtype=self.cg.dtype, device=self.cg.device)
        for i in range(self.n_basis):
            for d in range(2):
                J[d, i * 2 + d] = _bk(N0, i)
        return J

    def dgamma_s_dcg(self, s: Tensor) -> Tensor:
        N1 = self._ders(s, 1)[1]
        n = self.cg.numel()
        J = torch.zeros(2, n, dtype=self.cg.dtype, device=self.cg.device)
        for i in range(self.n_basis):
            for d in range(2):
                J[d, i * 2 + d] = _bk(N1, i)
        return J

    def dgamma_ss_dcg(self, s: Tensor) -> Tensor:
        N2 = self._ders(s, 2)[2]
        n = self.cg.numel()
        J = torch.zeros(2, n, dtype=self.cg.dtype, device=self.cg.device)
        for i in range(self.n_basis):
            for d in range(2):
                J[d, i * 2 + d] = _bk(N2, i)
        return J


class LinearTemporalReparam:
    """Fixed linear reparam: x(t) = t/T, ẋ = 1/T (no c_d DOF)."""

    def __init__(self, duration: float, *, dtype: torch.dtype, device: torch.device):
        self.duration = duration
        self.cd = torch.zeros(0, dtype=dtype, device=device)

    def x(self, t: Tensor) -> Tensor:
        return t / self.duration

    def x_dot(self, t: Tensor) -> Tensor:
        return torch.ones_like(t) / self.duration

    def dx_dcd(self, t: Tensor) -> Tensor:
        return self.cd

    def dx_dot_dcd(self, t: Tensor) -> Tensor:
        return self.cd

    def d2x_dcd2(self, t: Tensor) -> Tensor:
        return torch.zeros(0, 0, dtype=self.cd.dtype, device=self.cd.device)

    def d2x_dot2_dcd(self, t: Tensor) -> Tensor:
        return self.cd

    def d2x_dot2_dcd2(self, t: Tensor) -> Tensor:
        return torch.zeros(0, 0, dtype=self.cd.dtype, device=self.cd.device)


class ConstantTemporalReparam:
    """Fixed reparam: x(t) = 0, ẋ = 0 (no c_d DOF)."""

    def __init__(self, duration: float, *, dtype: torch.dtype, device: torch.device):
        self.duration = duration
        self.cd = torch.zeros(0, dtype=dtype, device=device)

    def x(self, t: Tensor) -> Tensor:
        return torch.zeros_like(t)

    def x_dot(self, t: Tensor) -> Tensor:
        return torch.zeros_like(t)

    def dx_dcd(self, t: Tensor) -> Tensor:
        return self.cd

    def dx_dot_dcd(self, t: Tensor) -> Tensor:
        return self.cd

    def d2x_dcd2(self, t: Tensor) -> Tensor:
        return torch.zeros(0, 0, dtype=self.cd.dtype, device=self.cd.device)

    def d2x_dot2_dcd(self, t: Tensor) -> Tensor:
        return self.cd

    def d2x_dot2_dcd2(self, t: Tensor) -> Tensor:
        return torch.zeros(0, 0, dtype=self.cd.dtype, device=self.cd.device)


class TemporalReparam:
    """x(t) = Σ_j N_{j,k}(t/T) u_j  (open clamped B-spline)."""

    def __init__(self, cd: Tensor, duration: float, *, k: int, n: int):
        self.cd = cd.reshape(-1)
        self.k = k
        self.n_cp = n
        if self.cd.numel() != n:
            raise ValueError(f"expected {n} temporal CP, got {self.cd.numel()}")
        self.knots = make_open_uniform_knots(n, k, dtype=self.cd.dtype, device=self.cd.device)
        self.degree = k-1
        self.duration = duration
        self.n_spans = bspline_n_spans(k, n)

    def _ders(self, u: Tensor, max_deriv: int = 3) -> Tensor:
        return bspline_basis_ders_batch(u, self.knots, self.k, self.n_cp, max_deriv)

    def x(self, t: Tensor) -> Tensor:
        N0 = self._ders(t / self.duration, 0)[0]
        return torch.einsum("...i,i->...", N0, self.cd)

    def x_dot(self, t: Tensor) -> Tensor:
        N1 = self._ders(t / self.duration, 1)[1]
        return torch.einsum("...i,i->...", N1, self.cd) / self.duration

    def dx_dcd(self, t: Tensor) -> Tensor:
        N0 = self._ders(t / self.duration, 0)[0]
        return N0.reshape(-1)

    def dx_dot_dcd(self, t: Tensor) -> Tensor:
        N1 = self._ders(t / self.duration, 1)[1]
        return N1.reshape(-1) / self.duration

    def d2x_dcd2(self, t: Tensor) -> Tensor:
        n = self.cd.numel()
        return torch.zeros(n, n, dtype=self.cd.dtype, device=self.cd.device)

    def d2x_dot2_dcd(self, t: Tensor) -> Tensor:
        return 2.0 * self.x_dot(t) * self.dx_dot_dcd(t)

    def d2x_dot2_dcd2(self, t: Tensor) -> Tensor:
        dxd = self.dx_dot_dcd(t)
        return 2.0 * torch.outer(dxd, dxd)


class Trajectory:
    def __init__(
        self,
        params: TrajParams,
        duration: float,
        *,
        spatial_kn: tuple[int, int],
        temporal_kn: tuple[int, int] | None = None,
        reparam: str = "spline",
    ):
        self.params = params
        self.cg = params.cg
        self.cd = params.cd
        self.duration = duration
        self.reparam = reparam
        self.spatial_kn = spatial_kn
        self.temporal_kn = temporal_kn
        k_s, n_s = spatial_kn
        self.spatial = SpatialCurve(params.cg, k=k_s, n=n_s)
        if reparam == "linear":
            self.temporal = LinearTemporalReparam(
                duration, dtype=params.cg.dtype, device=params.cg.device
            )
        elif reparam == "constant":
            self.temporal = ConstantTemporalReparam(
                duration, dtype=params.cg.dtype, device=params.cg.device
            )
        else:
            if temporal_kn is None:
                raise ValueError("temporal_kn required for spline reparam")
            k_t, n_t = temporal_kn
            self.temporal = TemporalReparam(params.cd, duration, k=k_t, n=n_t)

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


def resample_polyline_cp(waypoints: Tensor, n: int) -> Tensor:
    """Place n control points along a polyline (uniform in cumulative chord length)."""
    wp = waypoints.reshape(-1, waypoints.shape[-1]).to(dtype=torch.float64)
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
    params: TrajParams,
    duration: float = DEFAULT_TRAJ_DURATION,
    *,
    x_min: float = INIT_TRAJ_START_X_MIN,
    spatial_kn: tuple[int, int],
    temporal_kn: tuple[int, int],
    reparam: str = "spline",
) -> None:
    """Require initial trajectory position ``p(0)`` outside the wall (``p(0).x > x_min``)."""
    t0 = torch.tensor(0.0, dtype=params.cg.dtype, device=params.cg.device)
    traj = Trajectory(
        params,
        duration,
        spatial_kn=spatial_kn,
        temporal_kn=temporal_kn,
        reparam=reparam,
    )
    p0_x = float(traj.p(t0)[0].item())
    if p0_x <= x_min:
        raise ValueError(f"init trajectory start p(0).x={p0_x:.4g} must be > {x_min}")


# ---------------------------------------------------------------------------
# Structure visualization (knots/basis, γ(s), reparam chain)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplineVizConfig:
    n_t: int = 40
    n_s: int = 30
    n_plot: int = 120
    duration: float = 2.5
    decimals: int = 4
    reparam: str = "spline"


def _viz_print_section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def _viz_print_array(name: str, arr: Tensor, labels: list[str] | None = None, decimals: int = 4) -> None:
    a = arr.detach().cpu().reshape(-1).tolist()
    print(f"\n{name}  shape={tuple(arr.shape)}  sum={sum(a):.{decimals}f}")
    if labels is None:
        labels = [f"[{i}]" for i in range(len(a))]
    width = max(len(l) for l in labels) + 1
    for lab, val in zip(labels, a):
        print(f"  {lab:>{width}}  {val:.{decimals}f}")


def _viz_require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib required for spline viz  (pip install matplotlib)") from exc
    return plt


def _viz_save_fig(out_dir: Path, name: str) -> None:
    plt = _viz_require_matplotlib()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()
    print(f"  saved {path}")


def _span_intervals(U: Tensor, k: int, n: int) -> list[tuple[float, float]]:
    p = k - 1
    return [(float(U[p + i].item()), float(U[p + i + 1].item())) for i in range(n - k + 1)]


def _print_bspline_knots(kn: tuple[int, int], name: str, *, decimals: int = 6) -> None:
    device = torch.device("cpu")
    k, n = kn
    U = make_open_uniform_knots(n, k, dtype=torch.float64, device=device)
    spans = _span_intervals(U, k, n)
    print(f"\n{name}")
    print(f"  k={k}  degree={k-1}  n={n} CP  n_spans={bspline_n_spans(k, n)}")
    print(f"  rule: open clamped uniform on [0,1];  inner knots in (0,1): max(0, n-k)={max(0, n - k)}")
    print(f"  param domain [U[{k-1}], U[{n}]] = [{U[k - 1].item():.{decimals}f}, {U[n].item():.{decimals}f}]")
    for si, (lo, hi) in enumerate(spans):
        print(f"  span {si}: u in [{lo:.{decimals}f}, {hi:.{decimals}f}]  (degree-{k-1} piece)")
    labels = [f"U[{i}]" for i in range(U.numel())]
    _viz_print_array(f"  knot vector (length n+k={U.numel()})", U, labels, decimals)
    u_test = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64, device=device)
    B = bspline_basis_ders_batch(u_test, U, k, n, max_deriv=0)[0]
    for ui, row in zip(u_test, B):
        print(f"  partition of unity at u={ui.item():.{decimals}f}: sum N_i = {row.sum().item():.{decimals}f}")


def _plot_bspline_basis_spans(kn: tuple[int, int], ax, *, n_plot: int = 300, title: str = "") -> None:
    dtype = torch.float64
    device = torch.device("cpu")
    k, n = kn
    U = make_open_uniform_knots(n, k, dtype=dtype, device=device)
    spans = _span_intervals(U, k, n)
    u = torch.linspace(0.0, 1.0, n_plot, dtype=dtype, device=device)
    B = bspline_basis_ders_batch(u, U, k, n, max_deriv=0)[0].detach().cpu().numpy()
    u_np = u.detach().cpu().numpy()

    for si, (lo, hi) in enumerate(spans):
        ax.axvspan(lo, hi, alpha=0.18, color=f"C{si}", zorder=0, label=rf"span {si}: $[{lo:g},{hi:g}]$")
        if si > 0:
            ax.axvline(lo, color="k", lw=2.0, ls="--", alpha=0.85, zorder=1)
            ax.text(lo, 1.02, rf"break@{lo:g}", fontsize=8, ha="center", va="bottom", color="k")

    for i in range(n):
        ax.plot(u_np, B[:, i], "-", color=f"C{(i + 2) % 10}", lw=1.8, zorder=2, label=rf"$N_{{{i},{k}}}$")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel(r"parameter $u$")
    ax.set_ylabel(r"basis value")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.set_title(title or rf"$k={k}$, $n={n}$, {bspline_n_spans(k, n)} spans (shaded = polynomial pieces)", fontsize=9)


def _plot_knot_vector_all(kn: tuple[int, int], ax, *, title: str = "") -> None:
    device = torch.device("cpu")
    k, n = kn
    U = make_open_uniform_knots(n, k, dtype=torch.float64, device=device)
    j = list(range(U.numel()))
    kv = U.detach().cpu().numpy()

    ax.stem(j, kv, linefmt="C0-", markerfmt="C0o", basefmt=" ", label="U[j]")
    for jj, v in enumerate(kv):
        ax.annotate(f"{v:g}", (jj, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7)

    for si, (lo, hi) in enumerate(_span_intervals(U, k, n)):
        ax.axhspan(lo, hi, alpha=0.08, color=f"C{si}", zorder=0)

    ax.set_xlim(-0.5, U.numel() - 0.5)
    ax.set_ylim(-0.08, 1.12)
    ax.set_xticks(j)
    ax.set_xlabel(r"knot index $j$  (vector length $n+k$)")
    ax.set_ylabel(r"$U[j]$")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_title(
        title
        or rf"all {U.numel()} knots (clamped: $U[0..{k-1}]={kv[0]:g}$, $U[{n}..{U.numel()-1}]={kv[-1]:g}$)",
        fontsize=9,
    )


def viz_bspline_basis_knots(
    out_dir: Path,
    cfg: SplineVizConfig,
    *,
    spatial_kn: tuple[int, int] | None = None,
    temporal_kn: tuple[int, int] | None = None,
) -> None:
    spatial = spatial_kn
    temporal = temporal_kn
    _viz_print_section("VIZ: B-spline knots & basis functions (spatial + temporal)")
    _print_bspline_knots(spatial, "Spatial γ(s)", decimals=cfg.decimals)
    _print_bspline_knots(temporal, "Temporal x(t)  (internal u=t/T)", decimals=cfg.decimals)

    plt = _viz_require_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), gridspec_kw={"height_ratios": [1.4, 1.0]})
    n_plot = max(cfg.n_plot, 200)
    sk, sn = spatial
    tk, tn = temporal
    _plot_bspline_basis_spans(
        spatial, axes[0, 0], n_plot=n_plot,
        title=rf"Spatial $\gamma(s)$: {bspline_n_spans(sk, sn)} spans",
    )
    _plot_bspline_basis_spans(
        temporal, axes[0, 1], n_plot=n_plot,
        title=rf"Temporal $x(t)$: {bspline_n_spans(tk, tn)} spans",
    )
    _plot_knot_vector_all(
        spatial, axes[1, 0],
        title=rf"Spatial knots ($n+k={sn + sk}$ entries)",
    )
    _plot_knot_vector_all(
        temporal, axes[1, 1],
        title=rf"Temporal knots ($n+k={tn + tk}$ entries)",
    )
    fig.suptitle(
        r"Top: basis on $u$ with shaded polynomial spans;  bottom: full knot vector $U[j]$"
        + "\n"
        + r"(clamped repeats at $0$ and $1$ collapse on the top plot; see bottom for all indices)",
        fontsize=10,
    )
    _viz_save_fig(out_dir, "bspline_basis_knots")


def _gamma_formula_text(spatial: SpatialCurve) -> str:
    k, n = spatial.k, spatial.n_cp
    p = spatial.degree
    return (
        rf"$\gamma(s)=\sum_{{i=0}}^{{{n-1}}} N_{{i,{k}}}(s)\,P_i$  "
        rf"(order $k={k}$, degree ${p}$, $n={n}$ CP)"
        + "\n"
        + r"$s\in[0,1]\;\mapsto\;\gamma(s)\in\mathbb{R}^2$  (open clamped B-spline)"
    )


def _plot_spatial_polynomial(
    spatial: SpatialCurve,
    *,
    out_dir: Path,
    fname: str = "gamma_polynomial",
    n_plot: int = 200,
    s_quad: Tensor | None = None,
    title: str = "Spatial B-spline γ(s)",
    spatial_cp: Tensor | None = None,
) -> None:
    plt = _viz_require_matplotlib()
    dtype, device = spatial.cg.dtype, spatial.cg.device
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=dtype, device=device)
    gamma = spatial.gamma(s_dense).detach().cpu().numpy()

    if s_quad is None:
        s_quad = torch.linspace(0.0, 1.0, 8, dtype=dtype, device=device)
    gamma_q = spatial.gamma(s_quad).detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    if spatial_cp is not None:
        cp = spatial_cp.detach().cpu().numpy()
        ax.plot(cp[:, 0], cp[:, 1], "--", color="0.55", lw=1.2, zorder=2, label="B-spline control polygon")
        ax.scatter(cp[:, 0], cp[:, 1], s=70, c="0.45", marker="D", zorder=3, edgecolors="k", linewidths=0.4, label=f"{cp.shape[0]} control pts")
    ax.plot(gamma[:, 0], gamma[:, 1], "-", color="C0", lw=2.5, label=r"$\gamma(s)$, $s\in[0,1]$")
    ax.scatter(gamma_q[:, 0], gamma_q[:, 1], s=45, c="C3", zorder=5, edgecolors="k", linewidths=0.3, label="sample s")
    ax.scatter([gamma[0, 0]], [gamma[0, 1]], s=100, c="green", marker="o", zorder=6, label=r"$s=0$")
    ax.scatter([gamma[-1, 0]], [gamma[-1, 1]], s=100, c="red", marker="s", zorder=6, label=r"$s=1$")
    mid = n_plot // 3
    ax.annotate(
        "", xy=(gamma[mid + 5, 0], gamma[mid + 5, 1]),
        xytext=(gamma[mid, 0], gamma[mid, 1]),
        arrowprops=dict(arrowstyle="->", color="C0", lw=2),
    )
    ax.text(gamma[mid + 2, 0], gamma[mid + 2, 1], r"$s\uparrow$", fontsize=10, color="C0")
    xy_max = float(_CONFIG["traj_plot_xy_max"])
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("plane x")
    ax.set_ylabel("plane y")
    ax.set_title(r"$\gamma(s)$ in the plane  ($p(t)=\gamma(x(t))$ later)")
    ax.legend(fontsize=8, loc="best")
    fig.suptitle(title + "\n" + _gamma_formula_text(spatial), fontsize=10)
    _viz_save_fig(out_dir, fname)


def _plot_reparam_t_to_s(
    traj: Trajectory,
    t_quad: Tensor,
    *,
    out_dir: Path,
    fname: str = "reparam_t_to_s",
    n_plot: int = 120,
    reparam_cp: Tensor | None = None,
    n_temporal_cp: int | None = None,
) -> None:
    import numpy as np

    plt = _viz_require_matplotlib()
    t0, t1 = t_quad[0].item(), t_quad[-1].item()
    t_dense = torch.linspace(t0, t1, n_plot, dtype=t_quad.dtype, device=t_quad.device)
    t_q = t_quad.detach().cpu().numpy()
    x_q = traj.x(t_quad).detach().cpu().numpy()
    p_q = traj.p(t_quad).detach().cpu().numpy()
    x_dense = traj.x(t_dense).detach().cpu().numpy()
    t_dense_np = t_dense.cpu().numpy()
    t_norm = (t_q - t0) / max(t1 - t0, 1e-12)
    n_q = t_quad.numel()
    cmap = plt.cm.viridis(t_norm)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    ax = axes[0]
    ax.plot(t_dense_np, x_dense, "-", color="C2", lw=2, label=r"$x(t)$ spline")
    if reparam_cp is not None:
        cp = reparam_cp.detach().cpu().numpy()
        t_cp = np.linspace(t0, t1, cp.shape[0])
        ax.plot(t_cp, cp, "--", color="C3", lw=1.2, alpha=0.75, label=f"{cp.shape[0]}-pt B-spline CP polyline")
        ax.scatter(t_cp, cp, s=45, c="C3", edgecolors="k", linewidths=0.3, zorder=3)
    for i in range(n_q):
        ax.scatter([t_q[i]], [x_q[i]], s=55, c=[cmap[i]], edgecolors="k", linewidths=0.3, zorder=4)
    for ti in t_q:
        ax.axvline(ti, color="0.9", lw=0.35, zorder=0)
    ax.set_xlabel("time  t")
    ax.set_ylabel(r"$x(t)$  (= parameter $s$)")
    ax.set_title(
        rf"① $c_d$:  $t \mapsto x(t)$  "
        + (rf"({n_temporal_cp}-pt spline)" if reparam_cp is not None else r"(linear $t/T$)")
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.axhline(0, color="k", lw=1)
    ax.plot([0, 1], [0, 0], "k-", lw=2)
    ax.scatter(x_q, np.zeros_like(x_q), s=55, c=cmap, edgecolors="k", linewidths=0.3, zorder=4)
    ax.scatter([0], [0], s=80, c="green", marker="o", zorder=5, label=r"$s=0$")
    ax.scatter([1], [0], s=80, c="red", marker="s", zorder=5, label=r"$s=1$")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.15, 0.15)
    ax.set_yticks([])
    ax.set_xlabel(r"parameter  $s = x(t)$")
    ax.set_title(r"② same numbers as $s$ on $[0,1]$")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[2]
    s_dense = torch.linspace(0.0, 1.0, n_plot, dtype=t_quad.dtype, device=t_quad.device)
    gamma_dense = traj.spatial.gamma(s_dense).detach().cpu().numpy()
    ax.plot(
        gamma_dense[:, 0], gamma_dense[:, 1], "-", color="C0", lw=2,
        label=r"$\gamma(s)$ uniform $s\in[0,1]$",
    )
    for i in range(n_q):
        ax.scatter([p_q[i, 0]], [p_q[i, 1]], s=55, c=[cmap[i]], edgecolors="k", linewidths=0.3, zorder=4,
                   label=r"$p(t_i)=\gamma(x(t_i))$" if i == 0 else None)
    xy_max = float(_CONFIG["traj_plot_xy_max"])
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("plane x")
    ax.set_ylabel("plane y")
    ax.set_title(r"③ $\gamma(s)$ + $p(t)=\gamma(x(t))$ at uniform $t_i$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(
        r"Reparameterization:  $t \to x(t)=s \to p(t)=\gamma(x(t))=\gamma(s)$  ($c_d$ then $c_g$)"
        + "\n(same color = same $t_i$; dots on $\gamma(s)$; non-uniform spacing = effect of $x(t)$)",
        fontsize=10,
    )
    _viz_save_fig(out_dir, fname)


def _cg_labels(n_rows: int) -> list[str]:
    return [f"cg{k}{a}" for k in range(n_rows) for a in ("x", "y")]


def _cd_labels(n: int) -> list[str]:
    return [f"cd{k}" for k in range(n)]


def viz_gamma_polynomial(out_dir: Path, traj: Trajectory, cfg: SplineVizConfig) -> None:
    _viz_print_section("VIZ: spatial B-spline γ(s)  (2D curve, drawn FIRST)")
    spatial = traj.spatial
    s = torch.linspace(0.0, 1.0, cfg.n_s, dtype=torch.float64, device=traj.cg.device)
    labels = _cg_labels(traj.cg.shape[0])
    k, n = spatial.k, spatial.n_cp

    print(f"\nγ(s): open clamped B-spline (k={k}, n={n}, degree={spatial.degree}).")
    reparam_note = "x(t)=t/T" if cfg.reparam == "linear" else f"B-spline x(t) (k={k}, n={traj.cd.numel()})"
    print(f"All --viz plots share this c_g; temporal reparam: {reparam_note}.")
    print("Basis:  γ(s) = Σ_i N_{i,k}(s) P_i,  each P_i ∈ R².")
    cp_labels = [f"P{i}{a}" for i in range(n) for a in ("x", "y")]
    _viz_print_array(f"spatial B-spline CP P0…P{n-1}", traj.cg.reshape(-1), cp_labels, cfg.decimals)
    _viz_print_array("c_g (control points)", traj.cg.reshape(-1), labels, cfg.decimals)
    g0 = spatial.gamma(torch.tensor(0.0, dtype=torch.float64, device=traj.cg.device))
    g1 = spatial.gamma(torch.tensor(1.0, dtype=torch.float64, device=traj.cg.device))
    _viz_print_array("γ(0)", g0, ["x(0)", "y(0)"], cfg.decimals)
    _viz_print_array("γ(1)", g1, ["x(1)", "y(1)"], cfg.decimals)

    _plot_spatial_polynomial(
        spatial,
        out_dir=out_dir,
        fname="gamma_polynomial",
        n_plot=cfg.n_plot,
        s_quad=s,
        spatial_cp=traj.cg,
        title=f"Spatial γ(s) — B-spline k={k}, n={n}",
    )


def viz_reparam_map(out_dir: Path, traj: Trajectory, cfg: SplineVizConfig) -> None:
    _viz_print_section("VIZ: reparameterization  t → x(t)=s → γ(s)=p(t)")
    t = torch.linspace(0.0, cfg.duration, cfg.n_t, dtype=torch.float64, device=traj.cg.device)
    reparam_cp = None
    if cfg.reparam == "linear":
        print("\nChain:  p(t) = γ(x(t)),  x(t) = t/T (linear reparam),  γ(s) from c_g.")
    else:
        reparam_cp = traj.cd
        print(
            f"\nChain:  p(t) = γ(x(t)),  x(t) is open clamped B-spline "
            f"(k={traj.temporal.k}, n={traj.cd.numel()}),  γ(s) from c_g."
        )
        _viz_print_array(
            f"x(t) B-spline CP ({traj.cd.numel()} pts)",
            reparam_cp,
            [f"u{k}" for k in range(reparam_cp.numel())],
            cfg.decimals,
        )
    print("At quadrature time t_i, use s_i = x(t_i) as argument to γ.")
    _viz_print_array("c_d (temporal CP)", traj.cd, _cd_labels(traj.cd.numel()), cfg.decimals)
    _plot_reparam_t_to_s(
        traj, t, out_dir=out_dir, fname="reparam_t_to_s",
        n_plot=cfg.n_plot, reparam_cp=reparam_cp, n_temporal_cp=traj.cd.numel(),
    )


def run_spline_viz(
    out_dir: Path,
    traj: Trajectory,
    cfg: SplineVizConfig,
    *,
    label: str | None = None,
) -> None:
    """Knots/basis, γ(s) curve, and t→x(t)→γ(s) chain (trajectory structure only).

    If ``label`` is set (e.g. ``agent_A``), PNGs go under ``out_dir/label/``.
    """
    save_dir = Path(out_dir) / label if label else Path(out_dir)
    if label:
        _viz_print_section(
            f"VIZ: spline structure [{label}]  "
            f"spatial n={traj.cg.shape[0]}  temporal n={traj.cd.numel()}"
        )
    viz_bspline_basis_knots(
        save_dir, cfg,
        spatial_kn=traj.spatial_kn,
        temporal_kn=traj.temporal_kn,
    )
    viz_gamma_polynomial(save_dir, traj, cfg)
    viz_reparam_map(save_dir, traj, cfg)
