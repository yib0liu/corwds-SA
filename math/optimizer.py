import argparse
from pathlib import Path

import numpy as np
import polysolve
import scipy.sparse
import torch

from trajectory import SpatialCurve, TemporalReparam, Trajectory
from waypoint_spline_init import init_spatial_cg_from_waypoints

import grad_hess as gh
import viz
from utils import CONFIG, n_spans2n_cp, pack, unpack
from verify_grad_hess import check_velocity, check_length, check_target, check_collision, check_wall, check_attraction


class Problem(polysolve.Problem):
    def __init__(self) -> None:
        super().__init__()
        k = CONFIG["k"]
        duration = CONFIG["traj_duration"]
        self.k = k
        self.duration = duration
        self.v_target = CONFIG["v_target"]

        cg1 = torch.tensor(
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
        cg2 = torch.tensor(
            [
                [3.3, 24.6],
                [25.2, 18.0],
                [6.0, 9.0],
                [27.0, 5.4],
            ],
        )

        # wp1 = torch.tensor(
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

        # wp2 = torch.tensor(
        #     [
        #         [3.3, 24.6],
        #         [25.2, 18.0],
        #         [6.0, 9.0],
        #         [27.0, 5.4],
        #     ],
        # )

        # cg1 = init_spatial_cg_from_waypoints(wp1, spans_per_segment=4, k=k)
        # cg2 = init_spatial_cg_from_waypoints(wp2, spans_per_segment=4, k=k)

        self.cg1 = cg1
        self.cg2 = cg2

        self.n_cg1 = cg1.numel()
        self.n_cg2 = cg2.numel()

        n_cd = n_spans2n_cp(CONFIG["n_spans_temporal"], k)
        cd1 = torch.linspace(0.0, 1.0, n_cd)
        cd2 = torch.linspace(0.0, 1.0, n_cd)

        self.cd1 = cd1
        self.cd2 = cd2

        self.n_cd1 = cd1.numel()
        self.n_cd2 = cd2.numel()

        spatial1 = SpatialCurve(cg1, k=k, n=cg1.shape[0])
        # temporal = LinearTemporalReparam(duration)
        # temporal = ConstantTemporalReparam(duration)
        temporal1 = TemporalReparam(cd1, duration, k=k, n=cd1.shape[0])
        traj1 = Trajectory(spatial1, temporal1)

        spatial2 = SpatialCurve(cg2, k=k, n=cg2.shape[0])
        # temporal = LinearTemporalReparam(duration)
        # temporal = ConstantTemporalReparam(duration)
        temporal2 = TemporalReparam(cd2, duration, k=k, n=cd2.shape[0])
        traj2 = Trajectory(spatial2, temporal2)
        self.traj1 = traj1
        self.traj2 = traj2

        self.t = torch.linspace(0.0, self.duration, CONFIG["viz_n_t"])
        self.s = torch.linspace(0.0, 1.0, CONFIG["viz_n_s"])
        self.t_coll = self.t
        self.t_attr = torch.linspace(
            CONFIG["attr_t0"], self.duration * CONFIG["attr_t1_frac"], CONFIG["viz_n_t"]
        )
        one = torch.tensor(1.0, dtype=cg1.dtype)
        self.p_star1 = traj1.spatial.gamma(one) + torch.tensor([0.40, 0.35], dtype=cg1.dtype)
        self.p_star2 = traj2.spatial.gamma(one) + torch.tensor([0.35, -0.45], dtype=cg2.dtype)

        self.wall_x = CONFIG["wall_x"]
        self.d_wall = CONFIG["d_wall"]
        self.wall_x0 = CONFIG["wall_x0"]
        self.coll_tau = CONFIG["coll_tau"]
        self.pair_beta = CONFIG["pair_beta"]
        self.attr_sigma = CONFIG["attr_sigma"]
        self.sdf = gh.HalfPlaneSDF(wall_x=self.wall_x)
        self.autograd = CONFIG["autograd"]
        self.weights = CONFIG["weights"]

        # 只优化 traj1；flat = [c_g 展平, c_d]，traj2 固定作 traj_other
        self._x_full = pack(cg1, cd1).detach().cpu().numpy()
        self._mask = np.ones(self._x_full.size, dtype=bool)
        self._mask[0:2] = False         # c_g[0] 的 (x, y)
        self._mask[self.n_cg1] = False  # c_d[0]，flat 里 cd 从 n_cg1 开始

        t_auto_total = 0.0
        t_ana_total = 0.0
        for t_auto, t_ana in (
            # check_velocity(traj1, self.t, v_target=0.0),
            # check_velocity(traj1, self.t, v_target=1.0),
            # check_length(traj1, self.s),
            # check_target(traj1, self.p_star1),
            # check_collision(traj1, traj2, self.t_coll, tau=self.coll_tau, beta=self.pair_beta),
            # check_wall(traj1, self.s, self.sdf, self.d_wall, self.wall_x0),
            # check_attraction(traj1, traj2, self.t_attr, sigma=self.attr_sigma, beta=self.pair_beta),
        ):
            t_auto_total += t_auto
            t_ana_total += t_ana

        print(f"\nTotal autograd time:   {t_auto_total:.3f}s")
        print(f"Total analytical time: {t_ana_total:.3f}s")

    def mask(self, x_full) -> np.ndarray:
        """Full [c_g, c_d] → free optimization variables."""
        return np.asarray(x_full, dtype=np.float64).reshape(-1)[self._mask].copy()

    def unmask(self, x_free) -> np.ndarray:
        """Free variables → full [c_g, c_d] (pinned slots from template)."""
        x = self._x_full.copy()
        x[self._mask] = np.asarray(x_free, dtype=np.float64).reshape(-1)
        return x

    def plot(self, traj1: Trajectory, viz_dir: str) -> None:
        pass
        viz.viz_losses(
            Path(viz_dir), [traj1, self.traj2],
            losses=("vel", "len", "tgt", "wall", "coll", "attr"),
            t=self.t, s=self.s, t_coll=self.t_coll, t_attr=self.t_attr,
            p_stars=[self.p_star1, self.p_star2], sdf=self.sdf,
            d_wall=self.d_wall, wall_x0=self.wall_x0,
            coll_tau=self.coll_tau, pair_beta=self.pair_beta, attr_sigma=self.attr_sigma,
            duration=self.duration, agents=(0,), structure=traj1,
        )

    def _traj_from_flat(self, flat) -> Trajectory:
        cg, cd = unpack(torch.as_tensor(flat, dtype=self.cg1.dtype), self.n_cg1, self.n_cd1)
        spatial = SpatialCurve(cg, k=self.k, n=cg.shape[0])
        temporal = TemporalReparam(cd, self.duration, k=self.k, n=cd.shape[0])
        return Trajectory(spatial, temporal)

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

    def value(self, x) -> float:
        with torch.no_grad():
            traj = self._traj_from_flat(self.unmask(x))
            return float(gh.energy_full(traj, **self._energy_kwargs()).item())

    def gradient(self, x) -> np.ndarray:
        traj = self._traj_from_flat(self.unmask(x))
        if self.autograd:
            g, _ = gh.autograd_grad_hess_full(traj, **self._energy_kwargs())
        else:
            g, _ = gh.analytic_grad_hess_full(traj, **self._energy_kwargs())
        return g.detach().cpu().numpy()[self._mask]

    def hessian(self, x):
        traj = self._traj_from_flat(self.unmask(x))
        if self.autograd:
            _, H = gh.autograd_grad_hess_full(traj, **self._energy_kwargs())
        else:
            _, H = gh.analytic_grad_hess_full(traj, **self._energy_kwargs())
        H = H.detach().cpu().numpy()
        return scipy.sparse.csc_matrix(H[np.ix_(self._mask, self._mask)])


def main() -> None:
    problem = Problem()
    problem.plot(problem.traj1, "imgs/viz_verify")

    x0 = problem.mask(problem._x_full)
    print(f"free DOF={x0.size}, E(x0)={problem.value(x0):.6e}")

    x_opt, result = polysolve.minimize(
        problem,
        x0,
        {
            "solver": "Newton",
            "max_iterations": 100,
            "allow_out_of_iterations": True,
        },
        {"solver": "Eigen::AccelerateLDLT"},
        log_level=polysolve.LogLevel.debug,
    )
    print(f"E(x_opt)={problem.value(x_opt):.6e}")
    x_opt = problem.unmask(x_opt)
    cg, cd = unpack(torch.as_tensor(x_opt, dtype=problem.cg1.dtype), problem.n_cg1, problem.n_cd1)
    traj1 = Trajectory(SpatialCurve(cg, k=problem.k, n=cg.shape[0]), TemporalReparam(cd, problem.duration, k=problem.k, n=cd.shape[0]))
    problem.plot(traj1, "imgs/viz_verify_opt")
    print(result)


if __name__ == "__main__":
    main()
