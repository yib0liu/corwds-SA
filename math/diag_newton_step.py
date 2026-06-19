"""One Newton-step diagnostic: x(t) range, c_d values, Hessian eigenvalues.

Run from repo root:
  python math/diag_newton_step.py --init waypoints
  python math/diag_newton_step.py --init waypoints --agents 2 --losses vel coll
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

_MATH_DIR = Path(__file__).resolve().parent
if str(_MATH_DIR) not in sys.path:
    sys.path.insert(0, str(_MATH_DIR))

from opt_spline import (  # noqa: E402
    ENERGY_OBJECTIVES,
    FixedStartSplineProblem,
    OptConfig,
    SplineTrajProblem,
    _build_problem_setup,
)
from spline_trajectory import fixed_start_indices  # noqa: E402


def _parse_cfg(args: argparse.Namespace) -> tuple[OptConfig, int]:
    losses = tuple(args.losses) if args.losses is not None else ("vel",)
    if args.weights is not None and len(args.weights) != len(losses):
        raise SystemExit(f"--weights length {len(args.weights)} != --losses length {len(losses)}")
    weights = tuple(float(w) for w in args.weights) if args.weights is not None else tuple(1.0 for _ in losses)
    num_agents = max(args.agents, 2 if {"coll", "attr"} & set(losses) else 1)
    cfg = OptConfig(
        duration=args.duration,
        losses=losses,
        weights=weights,
        num_agents=num_agents,
        fix_start=not args.no_fix_start,
        use_autograd=args.autograd,
        k=args.k,
        n_spatial_spans=args.n_spatial_spans,
        n_temporal_spans=args.n_temporal_spans,
        spans_per_segment=args.spans_per_segment,
        init_x_min=args.init_x_min,
        init=args.init,
        temporal_reparam=args.temporal_reparam,
        vel_target=args.vel_target,
        wall_sdf=args.wall_sdf,
        map_path=args.map_path,
        world_size=args.world_size,
    )
    return cfg, num_agents


def _hessian_eigs(problem: SplineTrajProblem, x: np.ndarray, *, fix_start: bool) -> np.ndarray:
    if fix_start:
        base = FixedStartSplineProblem(problem, x)
        x_free = x[base._free_idx]
        H = base.hessian(x_free)
    else:
        H = problem.hessian(x)
    if hasattr(H, "toarray"):
        H = H.toarray()
    return np.linalg.eigvalsh(np.asarray(H, dtype=np.float64))


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose one Newton step at x0")
    parser.add_argument("--agents", type=int, default=1, choices=(1, 2))
    parser.add_argument("--duration", type=float, default=2.5)
    parser.add_argument("--losses", nargs="+", choices=ENERGY_OBJECTIVES, default=("vel",))
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    parser.add_argument("--no-fix-start", action="store_true")
    parser.add_argument("--autograd", action="store_true")
    parser.add_argument("--init", choices=("uniform", "waypoints"), default="waypoints")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--n-spatial-spans", type=int, default=4)
    parser.add_argument("--n-temporal-spans", type=int, default=None)
    parser.add_argument("--spans-per-segment", type=int, default=4)
    parser.add_argument("--init-x-min", type=float, default=0.4)
    parser.add_argument("--vel-target", type=float, default=1.0)
    parser.add_argument("--temporal-reparam", choices=("linear", "spline"), default="spline")
    parser.add_argument("--wall-sdf", choices=("halfplane", "grid"), default="halfplane")
    parser.add_argument("--map", dest="map_path", default=None)
    parser.add_argument("--world-size", type=float, default=30.0)
    parser.add_argument("--n-dense", type=int, default=200, help="Samples for x(t) min/max")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float64)
    cfg, num_agents = _parse_cfg(args)
    x0, p_stars, agent_specs, sdf = _build_problem_setup(cfg, num_agents=num_agents)
    problem = SplineTrajProblem(cfg, p_stars, agent_specs, sdf=sdf)

    xt = torch.as_tensor(x0, dtype=torch.float64)
    trajs = problem._trajs(xt)
    t_dense = torch.linspace(0.0, cfg.duration, args.n_dense, dtype=torch.float64)

    print("=" * 72)
    print(f"diag_newton_step  agents={num_agents}  init={cfg.init}  losses={cfg.losses}")
    print("=" * 72)
    print(f"E(x0) = {problem.value(x0):.6e}")
    g = problem.gradient(x0)
    print(f"||grad|| = {np.linalg.norm(g):.6e}")

    params = problem._split(xt)
    for k, (traj, p, spec) in enumerate(zip(trajs, params, agent_specs)):
        x_vals = traj.x(t_dense).detach().cpu().numpy()
        print(f"\nagent {k}: spatial {spec.spatial_spec.n_spans} spans, temporal {spec.temporal_spec.n_spans} spans")
        print(f"  x(t): min={x_vals.min():.6f}  max={x_vals.max():.6f}")
        if spec.n_cd:
            cd = p.cd.detach().cpu().numpy()
            print(f"  c_d ({cd.size}): {np.array2string(cd, precision=4, floatmode='fixed')}")

    eigvals = _hessian_eigs(problem, x0, fix_start=cfg.fix_start)
    print(f"\nHessian eigenvalues (n={eigvals.size}):")
    print(f"  min = {eigvals.min():.6e}")
    print(f"  max = {eigvals.max():.6e}")
    n_show = min(8, eigvals.size)
    print(f"  smallest {n_show}: {np.array2string(eigvals[:n_show], precision=4)}")
    print(f"  largest  {n_show}: {np.array2string(eigvals[-n_show:], precision=4)}")

    if cfg.fix_start:
        fixed = np.asarray(fixed_start_indices(agent_specs), dtype=int)
        print(f"\nfixed DOF indices ({fixed.size}): {fixed.tolist()}")


if __name__ == "__main__":
    main()
