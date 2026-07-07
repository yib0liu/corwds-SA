"""Compare C++ analytical grad/Hess vs Python analytical."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import grad_hess as gh
import grad_hess_cpp as ghc
from trajectory import make_trajectory
from utils import CONFIG, max_abs_err, n_spans2n_cp, rel_err


def _make_problem():
    k = CONFIG["k"]
    duration = CONFIG["traj_duration"]
    reparam = CONFIG["reparam"]
    cg1 = torch.tensor(
        [[4.2, 3.0], [7.2, 16.8], [15.0, 13.2], [12.0, 25.2], [22.8, 21.0], [27.0, 6.0], [27.6, 25.8]],
        dtype=torch.float64,
    )
    cg2 = torch.tensor(
        [[3.3, 24.6], [25.2, 18.0], [6.0, 9.0], [27.0, 5.4]],
        dtype=torch.float64,
    )
    n_cd = n_spans2n_cp(CONFIG["n_spans_temporal"], k) if reparam == "spline" else 0
    cd1 = torch.linspace(0.0, 1.0, n_cd, dtype=torch.float64) if n_cd else torch.zeros(0)
    cd2 = torch.linspace(0.0, 1.0, n_cd, dtype=torch.float64) if n_cd else torch.zeros(0)
    traj1 = make_trajectory(cg1, cd1, duration, k=k, reparam=reparam)
    traj2 = make_trajectory(cg2, cd2, duration, k=k, reparam=reparam)
    t = torch.linspace(0.0, duration, CONFIG["viz_n_t"], dtype=torch.float64)
    s = torch.linspace(0.0, 1.0, CONFIG["viz_n_s"], dtype=torch.float64)
    t_attr = torch.linspace(CONFIG["attr_t0"], duration * CONFIG["attr_t1_frac"], CONFIG["viz_n_t"], dtype=torch.float64)
    p_star = traj1.spatial.gamma(torch.tensor(1.0)) + torch.tensor([0.40, 0.35])
    kwargs = dict(
        t=t,
        s=s,
        p_star=p_star,
        sdf=gh.HalfPlaneSDF(wall_x=CONFIG["wall_x"]),
        d_wall=CONFIG["d_wall"],
        wall_x0=CONFIG["wall_x0"],
        v_target=CONFIG["v_target"],
        traj_other=traj2,
        t_coll=t,
        t_attr=t_attr,
        coll_tau=CONFIG["coll_tau"],
        pair_beta=CONFIG["pair_beta"],
        attr_sigma=CONFIG["attr_sigma"],
        weights=CONFIG["weights"],
    )
    return traj1, kwargs


def main() -> None:
    if not ghc.available():
        print("C++ extension not built — run: cd math/cpp && bash build.sh")
        return
    traj, kw = _make_problem()
    print(f"reparam={traj.reparam}, DOF={traj.cg.numel() + traj.cd.numel()}")

    t0 = time.perf_counter()
    g_py, H_py = gh.analytic_grad_hess_full(traj, **kw)
    t1 = time.perf_counter()
    g_cpp, H_cpp = ghc.analytic_grad_hess_full(traj, **kw)
    t2 = time.perf_counter()

    print(f"Python analytical: {(t1 - t0) * 1e3:.1f} ms")
    print(f"C++ analytical:    {(t2 - t1) * 1e3:.1f} ms")
    print(f"grad max|Δ|={max_abs_err(g_py, g_cpp):.3e}  rel={rel_err(g_py, g_cpp):.3e}")
    print(f"hess max|Δ|={max_abs_err(H_py, H_cpp):.3e}  rel={rel_err(H_py, H_cpp):.3e}")


if __name__ == "__main__":
    main()
