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
from utils import CONFIG, n_spans2n_cp, pack_batch, unpack
from verify_grad_hess import (
    check_attraction,
    check_cd_penalty,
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
        self.v_min = CONFIG["v_min"]
        self.v_max = CONFIG["v_max"]
        self.vel_beta = CONFIG["vel_beta"]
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
                [15.2, 18.0],
                [6.0, 3.0],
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

        self.cgs = [cg1, cg2]
        self.cds = [cd1, cd2]
        self.n_cgs = [self.n_cg1, self.n_cg2]
        self.n_cds = [self.n_cd1, self.n_cd2]
        self.trajs = [self.traj1, self.traj2]

        self.t = torch.linspace(0.0, self.duration, CONFIG["viz_n_t"])
        self.s = torch.linspace(0.0, 1.0, CONFIG["viz_n_s"])
        self.t_coll = self.t
        self.t_attr = torch.linspace(
            CONFIG["attr_t0"], self.duration * CONFIG["attr_t1_frac"], CONFIG["viz_n_t"]
        )
        self.p_star1 = torch.tensor([25.0, 10.0], dtype=cg1.dtype)
        self.p_star2 = torch.tensor([25.0, 20.0], dtype=cg2.dtype)
        self.p_stars = [self.p_star1, self.p_star2]

        self.d_wall = CONFIG["d_wall"]
        self.wall_x0 = CONFIG["wall_x0"]
        self.sdf = gsdf.load_sdf(CONFIG["map_path"])
        self.world_size = self.sdf.world_size
        self.coll_tau = CONFIG["coll_tau"]
        self.pair_beta = CONFIG["pair_beta"]
        self.attr_sigma = CONFIG["attr_sigma"]
        self.backend = str(CONFIG["backend"]).lower()
        if self.backend == "auto":
            self.backend = "autograd"
        self.weights = CONFIG["weights"]
        self.log_steps = CONFIG.get("log_steps", True)

        self._x_full = pack_batch(self.cgs, self.cds).detach().cpu().numpy()
        self._mask = np.ones(self._x_full.size, dtype=bool)
        off = 0
        for n_cg, n_cd in zip(self.n_cgs, self.n_cds):
            self._mask[off : off + 2] = False  # c_g[0]: p(0)=γ(0)
            if self.reparam == "spline" and n_cd > 0:
                self._mask[off + n_cg] = False  # c_d[0]: x(0)=0
            off += n_cg + n_cd

        self.loss_history = loss_log.new_history()
        self.profile = loss_log.new_profile()

        t_auto_total = 0.0
        t_ana_total = 0.0
        t_cpp_total = 0.0
        for t_auto, t_ana, t_cpp in (
            check_velocity(self.traj1, self.t, v_min=self.v_min, v_max=self.v_max, vel_beta=self.vel_beta),
            check_length(self.traj1, self.s),
            check_target(self.traj1, self.p_star1),
            check_collision(self.traj1, self.traj2, self.t_coll, self.coll_tau, self.pair_beta),
            check_wall(self.traj1, self.s, self.sdf, self.d_wall, self.wall_x0),
            check_attraction(self.traj1, self.traj2, self.t_attr, self.attr_sigma, self.pair_beta),
            check_cd_penalty(self.traj1),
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

    def _traj_from_flat(self, flat) -> list[Trajectory]:
        flat = np.asarray(flat, dtype=np.float64).reshape(-1)
        trajs = []
        for i in range(len(self.n_cgs)):
            # offset = sum of (n_cg+n_cd) over agents before i
            off0 = sum(self.n_cgs[:i] + self.n_cds[:i])
            off1 = sum(self.n_cgs[: i + 1] + self.n_cds[: i + 1])
            flat_i = flat[off0:off1]
            cg, cd = unpack(
                torch.as_tensor(flat_i, dtype=self.cgs[i].dtype),
                self.n_cgs[i],
                self.n_cds[i],
            )
            trajs.append(make_trajectory(cg, cd, self.duration, k=self.k, reparam=self.reparam))
        return trajs

    def _energy_kwargs(self) -> dict:
        return {
            "t": self.t,
            "s": self.s,
            "sdf": self.sdf,
            "d_wall": self.d_wall,
            "wall_x0": self.wall_x0,
            "v_min": self.v_min,
            "v_max": self.v_max,
            "vel_beta": self.vel_beta,
            "traj_other": self.traj2,  # coll/attr still use old 1+partner path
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
        trajs0 = self._traj_from_flat(self.unmask(p0))
        num_checks = 5
        num_iters = 20
        alpha = 1.0

        with torch.no_grad():
            for _ in range(num_iters):
                mid = alpha * p1 + (1.0 - alpha) * p0
                trajs_m = self._traj_from_flat(self.unmask(mid))
                hit = False
                for tr0, trm in zip(trajs0, trajs_m):
                    s = gh._wall_nodes(tr0.spatial)
                    s0 = tr0.spatial.gamma(s)
                    pts = trm.spatial.gamma(s)
                    for t in range(1, num_checks + 1):
                        w = t / num_checks
                        xt = w * s0 + (1.0 - w) * pts
                        if torch.any(self.sdf.distance(xt) <= 1e-5):
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    alpha /= 2
                else:
                    return alpha
        return max(float(alpha), 1e-10)

    def value(self, x) -> float:
        t0 = time.perf_counter()
        kw = self._energy_kwargs()
        trajs = self._traj_from_flat(self.unmask(x))
        if self.backend == "autograd":
            with torch.no_grad():
                out = gh.energy_full(trajs, self.p_stars, **kw).item()
        elif self.backend == "ana":
            out = gh.energy_full(trajs, self.p_stars, **kw).item()
        elif self.backend == "cpp":
            raise NotImplementedError("cpp backend not wired for joint multi-agent yet")
        loss_log.profile_tick(self.profile, "value", time.perf_counter() - t0)
        return out

    def gradient(self, x) -> np.ndarray:
        t0 = time.perf_counter()
        kw = self._energy_kwargs()
        trajs = self._traj_from_flat(self.unmask(x))
        if self.backend == "autograd":
            g = gh.auto_grad_full(trajs, self.p_stars, **kw)
        elif self.backend == "ana":
            g = gh.ana_grad_full(trajs, self.p_stars, **kw)
        elif self.backend == "cpp":
            raise NotImplementedError("cpp backend not wired for joint multi-agent yet")
        out = g.detach().cpu().numpy()[self._mask]
        loss_log.profile_tick(self.profile, "gradient", time.perf_counter() - t0)
        return out

    def hessian(self, x):
        t0 = time.perf_counter()
        kw = self._energy_kwargs()
        trajs = self._traj_from_flat(self.unmask(x))
        if self.backend == "autograd":
            H = gh.auto_hess_full(trajs, self.p_stars, **kw)
        elif self.backend == "ana":
            H = gh.ana_hess_full(trajs, self.p_stars, **kw)
        elif self.backend == "cpp":
            raise NotImplementedError("cpp backend not wired for joint multi-agent yet")
        H = H.detach().cpu().numpy()
        out = scipy.sparse.csc_matrix(H[np.ix_(self._mask, self._mask)])
        loss_log.profile_tick(self.profile, "hessian", time.perf_counter() - t0)
        return out


def _parse_weights(s: str) -> list[float]:
    return [float(p.strip()) for p in s.split(",")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="log/ana_opt/viz_verify_opt")
    parser.add_argument(
        "--weights",
        type=_parse_weights,
        default=None,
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

    agents = tuple(range(len(problem.trajs)))
    viz.viz_losses(
        out_dir,
        problem.trajs,
        losses=("vel", "len", "tgt", "wall", "coll", "attr"),
        t=problem.t, s=problem.s, t_coll=problem.t_coll, t_attr=problem.t_attr,
        p_stars=problem.p_stars, sdf=problem.sdf,
        d_wall=problem.d_wall, wall_x0=problem.wall_x0,
        coll_tau=problem.coll_tau, pair_beta=problem.pair_beta, attr_sigma=problem.attr_sigma,
        duration=problem.duration, vel_min=problem.v_min, vel_max=problem.v_max, vel_beta=problem.vel_beta,
        agents=agents, structure=problem.trajs[0], subdir="before",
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
            "max_iterations": 30,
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
    trajs_after = problem._traj_from_flat(problem.unmask(x_opt))

    viz.plot_trajectory_overlay(
        problem.trajs,
        trajs_after,
        out_path=out_dir / "trajectories_overlay.png",
        p_stars=problem.p_stars,
        sdf=problem.sdf,
        e_before=e_before,
        e_after=e_after,
    )
    if problem.log_steps:
        loss_log.plot_loss_curve_set(out_dir, problem.loss_history, problem.weights)

    viz.viz_losses(
        out_dir,
        trajs_after,
        losses=("vel", "len", "tgt", "wall", "coll", "attr"),
        t=problem.t, s=problem.s, t_coll=problem.t_coll, t_attr=problem.t_attr,
        p_stars=problem.p_stars, sdf=problem.sdf,
        d_wall=problem.d_wall, wall_x0=problem.wall_x0,
        coll_tau=problem.coll_tau, pair_beta=problem.pair_beta, attr_sigma=problem.attr_sigma,
        duration=problem.duration, vel_min=problem.v_min, vel_max=problem.v_max, vel_beta=problem.vel_beta,
        agents=agents, structure=trajs_after[0], subdir="after",
    )

    


if __name__ == "__main__":
    main()
