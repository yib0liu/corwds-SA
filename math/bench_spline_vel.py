"""Bench E_vel grad/Hess: build trajectory here, measure via verify_grad_hess.

Modules:
  bspline, spline_trajectory, waypoint_spline_init  — geometry / init
  verify_grad_hess                                   — energies, grad, Hess, autograd check

Run (matches opt_spline waypoint + spline reparam):
  cd math
  python bench_spline_vel.py --init waypoints --temporal-reparam spline --k 2 --n-temporal-spans 1
  python bench_spline_vel.py --init waypoints --temporal-reparam spline --k 2 --n-temporal-spans 5 --viz-dir bench_viz

Note: bench calls verify_grad_hess for grad/Hess only, not verify --viz.
      Use --viz-dir to call spline_trajectory.run_spline_viz directly.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

_MATH_DIR = Path(__file__).resolve().parent
if str(_MATH_DIR) not in sys.path:
    sys.path.insert(0, str(_MATH_DIR))

from bspline import BSplineSpec, DEFAULT_K, n_cp_from_spans  # noqa: E402
import verify_grad_hess as vh  # noqa: E402
from spline_trajectory import (  # noqa: E402
    AgentSplineSpec,
    DEFAULT_TRAJ_DURATION,
    SplineVizConfig,
    TrajParams,
    Trajectory,
    assert_init_traj_start_x,
    make_trajectory,
    resample_polyline_cp,
    run_spline_viz,
)
import waypoint_spline_init as wsi  # noqa: E402


@dataclass
class BenchConfig:
    duration: float = DEFAULT_TRAJ_DURATION
    n_t: int = 40
    k: int = DEFAULT_K
    n_spatial_spans: int = 20
    n_temporal_spans: int = 1
    temporal_reparam: str = "spline"
    init: str = "waypoints"
    spans_per_segment: int = wsi.DEFAULT_SPANS_PER_SEGMENT
    agent_index: int = 0


def _temporal_spec(cfg: BenchConfig) -> BSplineSpec:
    return BSplineSpec(k=cfg.k, n=n_cp_from_spans(cfg.n_temporal_spans, cfg.k))


def _make_temporal_cd(cfg: BenchConfig, device: torch.device) -> Tensor:
    if cfg.temporal_reparam == "linear":
        return torch.zeros(0, dtype=torch.float64, device=device)
    n = n_cp_from_spans(cfg.n_temporal_spans, cfg.k)
    g = torch.Generator(device=device)
    g.manual_seed(456)
    cp = torch.linspace(0.0, 1.0, n, dtype=torch.float64, device=device)
    if n > 2:
        cp[1:-1] = cp[1:-1] + 0.10 * torch.randn(n - 2, generator=g, dtype=torch.float64, device=device)
        cp, _ = torch.sort(cp)
    cp[0], cp[-1] = 0.0, 1.0
    return cp


def _viz_spatial_key(device: torch.device) -> Tensor:
    rows = [[0.70, 0.50], [1.50, 3.80], [3.20, 1.20], [2.00, 4.50], [4.60, 4.30]]
    return torch.tensor(rows, dtype=torch.float64, device=device)


def build_trajectory_setup(cfg: BenchConfig) -> tuple[TrajParams, AgentSplineSpec]:
    """Build one agent's TrajParams + AgentSplineSpec (same logic as opt_spline init)."""
    device = torch.device("cpu")
    temporal_spec = _temporal_spec(cfg)
    cd = _make_temporal_cd(cfg, device)

    if cfg.init == "waypoints":
        p, spatial_spec = wsi.traj_params_from_waypoints(
            wsi.demo_astar_waypoints(device),
            device=device,
            spans_per_segment=cfg.spans_per_segment,
            cd=cd.clone(),
        )
        spec = AgentSplineSpec(
            spatial_spec=spatial_spec,
            temporal_spec=temporal_spec,
            reparam=cfg.temporal_reparam,
        )
    else:
        spec = AgentSplineSpec.uniform(
            k=cfg.k,
            n_spatial_spans=cfg.n_spatial_spans,
            n_temporal_spans=cfg.n_temporal_spans,
            reparam=cfg.temporal_reparam,
        )
        p = TrajParams(
            cg=resample_polyline_cp(_viz_spatial_key(device), spec.spatial_spec.n),
            cd=cd.clone(),
        )

    assert_init_traj_start_x(
        p,
        cfg.duration,
        spatial_spec=spec.spatial_spec,
        temporal_spec=temporal_spec,
        reparam=cfg.temporal_reparam,
    )
    return p, spec


def make_traj(params: TrajParams, spec: AgentSplineSpec, duration: float) -> Trajectory:
    return make_trajectory(params, duration, spec)


def verify_e_vel(
    params: TrajParams,
    spec: AgentSplineSpec,
    cfg: BenchConfig,
) -> None:
    """Compare analytical vs autograd grad/Hess (verify_grad_hess measurement API)."""
    t = torch.linspace(0.0, cfg.duration, cfg.n_t, dtype=torch.float64)
    flat = params.flat().detach()
    traj = make_traj(params, spec, cfg.duration)
    n_cg, n_cd = spec.n_cg, spec.n_cd

    def energy_vel_flat(flat_tensor: Tensor) -> Tensor:
        p = TrajParams.from_flat(flat_tensor, n_cd=n_cd)
        return vh.energy_velocity(make_traj(p, spec, cfg.duration), t)

    g_auto, H_auto = vh.autograd_grad_hess(flat, energy_vel_flat)
    g_cg, g_cd = vh.grad_velocity(traj, t)
    H_cg_cg, H_cd_cd, H_cg_cd, _ = vh.hess_velocity(traj, t)
    g_ana = torch.cat([g_cg, g_cd])
    H_ana = vh._assemble_single_agent_hess(H_cg_cg, H_cd_cd, H_cg_cd, n_cg, n_cd)

    print("=" * 60)
    print("E_vel grad/Hess verify (verify_grad_hess vs autograd)")
    print("=" * 60)
    tr = (
        "linear"
        if cfg.temporal_reparam == "linear"
        else f"spline ({spec.temporal_spec.n_spans} spans, n_cd={n_cd})"
    )
    print(
        f"  init={cfg.init}  k={cfg.k}  "
        f"spatial n_cg={spec.n_cg} ({spec.spatial_spec.n_spans} spans)  "
        f"temporal {tr}  DOF={spec.n_agent}"
    )
    print(f"  grad max|Δ|={vh.max_abs_err(g_auto, g_ana):.3e}   rel: {vh.rel_err(g_auto, g_ana):.3e}")
    print(f"  hess max|Δ|={vh.max_abs_err(H_auto, H_ana):.3e}   rel: {vh.rel_err(H_auto, H_ana):.3e}")


def profile_e_vel(
    params: TrajParams,
    spec: AgentSplineSpec,
    cfg: BenchConfig,
    *,
    reps: int = 30,
    cprofile: bool = False,
    label: str = "",
) -> tuple[float, float]:
    """Time autograd vs analytical grad+Hess; return (t_auto, t_ana) seconds."""
    t = torch.linspace(0.0, cfg.duration, cfg.n_t, dtype=torch.float64)
    flat = params.flat().detach()
    traj = make_traj(params, spec, cfg.duration)
    n_cd = spec.n_cd

    def energy_vel_flat(flat_tensor: Tensor) -> Tensor:
        p = TrajParams.from_flat(flat_tensor, n_cd=n_cd)
        return vh.energy_velocity(make_traj(p, spec, cfg.duration), t)

    for _ in range(2):
        vh.autograd_grad_hess(flat, energy_vel_flat)
        vh.grad_velocity(traj, t)
        vh.hess_velocity(traj, t)

    t0 = time.perf_counter()
    for _ in range(reps):
        vh.autograd_grad_hess(flat, energy_vel_flat)
    t_auto = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(reps):
        vh.grad_velocity(traj, t)
        vh.hess_velocity(traj, t)
    t_ana = time.perf_counter() - t0

    print("=" * 60)
    print(f"E_vel profile  [{label}]  x{reps} reps  (n_t={cfg.n_t})")
    print(f"  autograd:   {t_auto:.3f} s total  ({t_auto / reps * 1e3:.1f} ms/call)")
    print(f"  analytical: {t_ana:.3f} s total  ({t_ana / reps * 1e3:.1f} ms/call)")
    if t_ana > 0:
        print(f"  analytical {t_auto / t_ana:.1f}x faster")

    if cprofile:
        print("\n--- cProfile (1 analytical grad+hess call) ---")
        prof = cProfile.Profile()
        prof.enable()
        vh.grad_velocity(traj, t)
        vh.hess_velocity(traj, t)
        prof.disable()
        stream = io.StringIO()
        pstats.Stats(prof, stream=stream).sort_stats("cumulative").print_stats(25)
        print(stream.getvalue())

    return t_auto, t_ana


def _cfg_from_args(args: argparse.Namespace) -> BenchConfig:
    return BenchConfig(
        duration=args.duration,
        n_t=args.n_t,
        k=args.k,
        n_spatial_spans=args.n_spatial_spans,
        n_temporal_spans=args.n_temporal_spans,
        temporal_reparam=args.temporal_reparam,
        init=args.init,
        spans_per_segment=args.spans_per_segment,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bench E_vel: build trajectory (spline_trajectory), measure (verify_grad_hess)",
    )
    parser.add_argument("--duration", type=float, default=DEFAULT_TRAJ_DURATION)
    parser.add_argument("--n-t", type=int, default=40, help="Temporal quadrature nodes")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--n-spatial-spans", type=int, default=20, help="Uniform init only")
    parser.add_argument("--n-temporal-spans", type=int, default=1)
    parser.add_argument(
        "--temporal-reparam",
        choices=("linear", "spline"),
        default="spline",
    )
    parser.add_argument("--init", choices=("uniform", "waypoints"), default="waypoints")
    parser.add_argument("--spans-per-segment", type=int, default=wsi.DEFAULT_SPANS_PER_SEGMENT)
    parser.add_argument("--reps", type=int, default=30, help="Timing repetitions")
    parser.add_argument("--cprofile", action="store_true", help="Print cProfile for one analytical call")
    parser.add_argument(
        "--compare-linear",
        action="store_true",
        help="Also profile linear reparam (same spatial init)",
    )
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--viz-dir", default=None, help="If set, write spline structure PNGs via run_spline_viz")
    parser.add_argument("--viz-plot", type=int, default=120)
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    cfg = _cfg_from_args(args)

    params, spec = build_trajectory_setup(cfg)
    label = f"{cfg.init} reparam={cfg.temporal_reparam} k={cfg.k} n_temp_spans={cfg.n_temporal_spans}"

    if not args.skip_verify:
        verify_e_vel(params, spec, cfg)
    profile_e_vel(params, spec, cfg, reps=args.reps, cprofile=args.cprofile, label=label)

    if args.viz_dir:
        out = Path(args.viz_dir)
        traj = make_traj(params, spec, cfg.duration)
        viz_cfg = SplineVizConfig(
            n_t=cfg.n_t,
            duration=cfg.duration,
            n_plot=args.viz_plot,
            reparam=cfg.temporal_reparam,
        )
        run_spline_viz(out, traj, viz_cfg, label="agent_0")
        print(f"Viz → {out.resolve()}/agent_0/")

    if args.compare_linear and cfg.temporal_reparam != "linear":
        cfg_lin = BenchConfig(
            duration=cfg.duration,
            n_t=cfg.n_t,
            k=cfg.k,
            n_spatial_spans=cfg.n_spatial_spans,
            n_temporal_spans=cfg.n_temporal_spans,
            temporal_reparam="linear",
            init=cfg.init,
            spans_per_segment=cfg.spans_per_segment,
        )
        params_lin, spec_lin = build_trajectory_setup(cfg_lin)
        profile_e_vel(
            params_lin,
            spec_lin,
            cfg_lin,
            reps=args.reps,
            cprofile=False,
            label=f"{cfg_lin.init} reparam=linear k={cfg_lin.k}",
        )


if __name__ == "__main__":
    main()
