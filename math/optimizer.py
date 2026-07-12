from pathlib import Path
import shutil

import argparse
import time
import numpy as np
import polysolve
import scipy.sparse
import torch

from trajectory import Trajectory, make_trajectory

import grad_hess as gh
try:
    import grad_hess_cpp as ghc
except ImportError:
    ghc = None
import loss_log
import viz
import grid_sdf as gsdf
from utils import CONFIG, n_spans2n_cp, pack, unpack
from verify_grad_hess import (
    check_attraction,
    check_collision,
    check_length,
    check_target,
    check_velocity,
    check_wall,
)

from waypoint_spline_init import init_spatial_cg_from_waypoints


class Problem(polysolve.Problem):
    def __init__(self) -> None:
        super().__init__()
        k = CONFIG["k"]
        self.k = k
        self.duration = CONFIG["traj_duration"]
        self.reparam = CONFIG["reparam"]
        self.v_target = CONFIG["v_target"]
        self.map_path = CONFIG["map_path"]

        # waypoints
        # cg1 = torch.tensor(
        #     [
        #         [4.2, 3.0],
        #         [7.2, 16.8],
        #         [15.0, 13.2],
        #         [12.0, 25.2],
        #         [22.8, 21.0],
        #         [27.0, 6.0],
        #         [27.6, 25.8],
        #     ],
        # )
        # cg2 = torch.tensor(
        #     [
        #         [3.3, 24.6],
        #         [25.2, 18.0],
        #         [6.0, 9.0],
        #         [27.0, 5.4],
        #     ],
        # )

        wp1 = torch.tensor(
            [
                [4.2, 3.0],
                [7.2, 16.8],
                [15.0, 13.2],
                [12.0, 25.2],
                [22.8, 21.0],
                [27.0, 6.0],
                [27.6, 25.8],
            ],
        )

        wp2 = torch.tensor(
            [
                [3.3, 24.6],
                [25.2, 18.0],
                [6.0, 9.0],
                [27.0, 5.4],
            ],
        )

        cg1 = init_spatial_cg_from_waypoints(wp1, spans_per_segment=4, k=k)
        cg2 = init_spatial_cg_from_waypoints(wp2, spans_per_segment=4, k=k)

        self.cg1 = cg1
        self.cg2 = cg2

        self.n_cg1 = cg1.numel()
        self.n_cg2 = cg2.numel()

        n_cd = n_spans2n_cp(CONFIG["n_spans_temporal"], k)
        if self.reparam == "spline":
            cd1 = torch.linspace(0.0, 1.0, n_cd)
            cd2 = torch.linspace(0.0, 1.0, n_cd)
        else:
            cd1 = torch.zeros(0)
            cd2 = torch.zeros(0)

        self.cd1 = cd1
        self.cd2 = cd2
        self.n_cd1 = cd1.numel()
        self.n_cd2 = cd2.numel()

        self.traj1 = make_trajectory(cg1, cd1, self.duration, k=k, reparam=self.reparam)
        self.traj2 = make_trajectory(cg2, cd2, self.duration, k=k, reparam=self.reparam)

        self.t = torch.linspace(0.0, self.duration, CONFIG["viz_n_t"])
        self.s = torch.linspace(0.0, 1.0, CONFIG["viz_n_s"])
        self.t_coll = self.t
        self.t_attr = torch.linspace(
            CONFIG["attr_t0"], self.duration * CONFIG["attr_t1_frac"], CONFIG["viz_n_t"]
        )
        one = torch.tensor(1.0, dtype=cg1.dtype)
        self.p_star1 = torch.tensor([25.0, 10.0], dtype=cg1.dtype)
        self.p_star2 = torch.tensor([25.0, 20.0], dtype=cg2.dtype)

        self.d_wall = CONFIG["d_wall"]
        self.wall_x0 = CONFIG["wall_x0"]
        self.sdf = gsdf.load_sdf(CONFIG["map_path"])
        self.world_size = self.sdf.world_size
        self.coll_tau = CONFIG["coll_tau"]
        self.pair_beta = CONFIG["pair_beta"]
        self.attr_sigma = CONFIG["attr_sigma"]
        # backend: "autograd" | "ana" | "cpp"
        if "backend" in CONFIG:
            self.backend = str(CONFIG["backend"]).lower()
        elif CONFIG.get("autograd", False):
            self.backend = "autograd"
        else:
            self.backend = "ana"
        if self.backend == "cpp" and (ghc is None or not ghc.available()):
            raise ImportError("backend=cpp but trajopt_grad_hess not built (cd math/cpp && python setup.py build_ext --inplace)")
        self.weights = CONFIG["weights"]
        self.log_steps = CONFIG.get("log_steps", True)

        self._x_full = pack(cg1, cd1).detach().cpu().numpy()
        self._mask = np.ones(self._x_full.size, dtype=bool)
        self._mask[0:2] = False  # c_g[0]: p(0)=γ(0)
        if self.reparam == "spline" and self.n_cd1 > 0:
            self._mask[self.n_cg1] = False  # c_d[0]: x(0)=0

        self.loss_history = loss_log.new_history()
        self.profile = loss_log.new_profile()

        t_auto_total = 0.0
        t_ana_total = 0.0
        t_cpp_total = 0.0
        for t_auto, t_ana, t_cpp in (
            # check_velocity(self.traj1, self.t, v_target=0.0),
            # check_velocity(self.traj1, self.t, v_target=1.0),
            # check_length(self.traj1, self.s),
            # check_target(self.traj1, self.p_star1),
            # check_collision(self.traj1, self.traj2, self.t_coll, self.coll_tau, self.pair_beta),
            # check_wall(self.traj1, self.s, self.sdf, self.d_wall, self.wall_x0, use_cpp=False),
            # check_attraction(self.traj1, self.traj2, self.t_attr, self.attr_sigma, self.pair_beta),
        ):
            t_auto_total += t_auto
            t_ana_total += t_ana
            t_cpp_total += t_cpp
        print(f"\nTotal time — autograd: {t_auto_total:.3f}s  |  analytical: {t_ana_total:.3f}s  |  cpp: {t_cpp_total:.3f}s")

    def post_step(self, iter_num, solver_info, x, grad) -> None:
        if self.log_steps:
            loss_log.log_step(self, x)

    def mask(self, x_full) -> np.ndarray:
        """Full [c_g, c_d] → free optimization variables."""
        return np.asarray(x_full, dtype=np.float64).reshape(-1)[self._mask].copy()

    def unmask(self, x_free) -> np.ndarray:
        """Free variables → full [c_g, c_d] (pinned slots from template)."""
        x = self._x_full.copy()
        x[self._mask] = np.asarray(x_free, dtype=np.float64).reshape(-1)
        return x

    def _traj_from_flat(self, flat) -> Trajectory:
        cg, cd = unpack(torch.as_tensor(flat, dtype=self.cg1.dtype), self.n_cg1, self.n_cd1)
        return make_trajectory(cg, cd, self.duration, k=self.k, reparam=self.reparam)

    def _energy_kwargs(self) -> dict:
        return {
            "t": self.t,
            "s": self.s,
            "p_star": self.p_star1,
            "sdf": self.sdf,
            "d_wall": self.d_wall,
            "wall_x0": self.wall_x0,
            "v_target": self.v_target,
            "traj_other": self.traj2,
            "t_coll": self.t_coll,
            "t_attr": self.t_attr,
            "coll_tau": self.coll_tau,
            "pair_beta": self.pair_beta,
            "attr_sigma": self.attr_sigma,
            "weights": self.weights,
        }

    def max_step_size(self, x0, x1):
        p0 = np.asarray(x0, dtype=np.float64).reshape(-1)
        p1 = np.asarray(x1, dtype=np.float64).reshape(-1)
        n = int(CONFIG.get("wall_n_samples", 300))
        s = torch.linspace(0.0, 1.0, n, dtype=self.cg1.dtype)

        s0 = self._traj_from_flat(self.unmask(p0)).spatial.gamma(s)
        num_checks = 5
        num_iters = 20
        alpha = 1.0

        with torch.no_grad():
            for _ in range(num_iters):
                mid = alpha * p1 + (1.0 - alpha) * p0
                pts = self._traj_from_flat(self.unmask(mid)).spatial.gamma(s)
                hit = False
                for t in range(1, num_checks + 1):
                    w = t / num_checks
                    xt = w * s0 + (1.0 - w) * pts
                    if torch.any(self.sdf.distance(xt) <= 1e-5):
                        hit = True
                        alpha /= 2
                        break
                if not hit:
                    return alpha
        return max(float(alpha), 1e-10)

    def value(self, x) -> float:
        t0 = time.perf_counter()
        kw = self._energy_kwargs()
        traj = self._traj_from_flat(self.unmask(x))
        if self.backend == "autograd":
            with torch.no_grad():
                out = gh.energy_full(traj, **kw).item()
        elif self.backend == "ana":
            out = gh.energy_full(traj, **kw).item()
        elif self.backend == "cpp":
            out = ghc.energy_full(traj, **kw)
        loss_log.profile_tick(self.profile, "value", time.perf_counter() - t0)
        return out

    def gradient(self, x) -> np.ndarray:
        t0 = time.perf_counter()
        kw = self._energy_kwargs()
        traj = self._traj_from_flat(self.unmask(x))
        if self.backend == "autograd":
            g = gh.auto_grad_full(traj, **kw)
        elif self.backend == "ana":
            g = gh.ana_grad_full(traj, **kw)
        elif self.backend == "cpp":
            g, _ = ghc.analytic_grad_hess_full(traj, **kw)
        out = g.detach().cpu().numpy()[self._mask]
        loss_log.profile_tick(self.profile, "gradient", time.perf_counter() - t0)
        return out

    def hessian(self, x):
        t0 = time.perf_counter()
        kw = self._energy_kwargs()
        traj = self._traj_from_flat(self.unmask(x))
        if self.backend == "autograd":
            H = gh.auto_hess_full(traj, **kw)
        elif self.backend == "ana":
            H = gh.ana_hess_full(traj, **kw)
        elif self.backend == "cpp":
            _, H = ghc.analytic_grad_hess_full(traj, **kw)
        H = H.detach().cpu().numpy()
        out = scipy.sparse.csc_matrix(H[np.ix_(self._mask, self._mask)])
        loss_log.profile_tick(self.profile, "hessian", time.perf_counter() - t0)
        return out


def _parse_weights(s: str) -> list[float]:
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 6:
        raise argparse.ArgumentTypeError("expected 6 comma-separated weights (vel,len,tgt,wall,coll,attr)")
    return [float(p) for p in parts]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="log/ana_opt/viz_verify_opt")
    parser.add_argument(
        "--weights",
        type=_parse_weights,
        default=None,
        help='override CONFIG weights, e.g. "0,1,100,0,0,0"',
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.weights is not None:
        CONFIG["weights"] = args.weights

    problem = Problem()
    print(
        f"reparam={problem.reparam}, backend={problem.backend}, "
        f"map={problem.map_path}, world_size={problem.world_size}, "
        f"log_steps={problem.log_steps}, DOF(full)={problem._x_full.size}, free={problem._mask.sum()}"
    )

    x0 = problem.mask(problem._x_full)
    e_before = problem.value(x0)
    print(f"free DOF={x0.size}, E(x0)={e_before:.6e}")

    viz.viz_losses(
        out_dir,
        [problem.traj1, problem.traj2],
        losses=("vel", "len", "tgt", "wall", "coll", "attr"),
        t=problem.t, s=problem.s, t_coll=problem.t_coll, t_attr=problem.t_attr,
        p_stars=[problem.p_star1, problem.p_star2], sdf=problem.sdf,
        d_wall=problem.d_wall, wall_x0=problem.wall_x0,
        coll_tau=problem.coll_tau, pair_beta=problem.pair_beta, attr_sigma=problem.attr_sigma,
        duration=problem.duration, vel_target=problem.v_target,
        agents=(0,), structure=problem.traj1, subdir="before",
    )

    if problem.log_steps:
        loss_log.log_step(problem, x0)
    shutil.copy(Path(__file__).resolve().parent / "config.yml", out_dir / "config.yml")

    problem.profile = loss_log.new_profile()
    t_opt0 = time.perf_counter()
    x_opt, result = polysolve.minimize(
        problem,
        x0,
        {
            "solver": "Newton",
            "max_iterations": 100,
            "allow_out_of_iterations": True,
            "grad_norm_tol": 1e-6   # ??
        },
        {"solver": "Eigen::AccelerateLDLT"},
        log_level=polysolve.LogLevel.debug,
    )
    print(result)
    print(f"\nOptimize wall time: {time.perf_counter() - t_opt0:.3f}s")
    loss_log.print_profile(problem.profile, problem.backend)

    e_after = problem.value(x_opt)
    print(f"E(x_opt)={e_after:.6e}")
    traj1_after = problem._traj_from_flat(problem.unmask(x_opt))

    viz.plot_trajectory_overlay(
        [problem.traj1, problem.traj2],
        [traj1_after, problem.traj2],
        out_path=out_dir / "trajectories_overlay.png",
        p_stars=[problem.p_star1, problem.p_star2],
        sdf=problem.sdf,
        e_before=e_before,
        e_after=e_after,
    )
    if problem.log_steps:
        loss_log.plot_loss_curve_set(out_dir, problem.loss_history, problem.weights)

    viz.viz_losses(
        out_dir,
        [traj1_after, problem.traj2],
        losses=("vel", "len", "tgt", "wall", "coll", "attr"),
        t=problem.t, s=problem.s, t_coll=problem.t_coll, t_attr=problem.t_attr,
        p_stars=[problem.p_star1, problem.p_star2], sdf=problem.sdf,
        d_wall=problem.d_wall, wall_x0=problem.wall_x0,
        coll_tau=problem.coll_tau, pair_beta=problem.pair_beta, attr_sigma=problem.attr_sigma,
        duration=problem.duration, vel_target=problem.v_target,
        agents=(0,), structure=traj1_after, subdir="after",
    )


if __name__ == "__main__":
    main()
