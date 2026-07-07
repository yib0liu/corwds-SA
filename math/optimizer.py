from pathlib import Path

import numpy as np
import polysolve
import scipy.sparse
import torch

from trajectory import Trajectory, make_trajectory

import grad_hess as gh
import viz
from utils import CONFIG, n_spans2n_cp, pack, unpack
from verify_grad_hess import check_velocity, check_length, check_target, check_collision, check_wall, check_attraction


_LOSS_TERM_NAMES = ("vel", "len", "tgt", "wall", "coll", "attr")


def _init_loss_history() -> dict[str, list[float]]:
    h: dict[str, list[float]] = {
        "total": [], "grad_norm": [], "grad_norm_cg": [], "grad_norm_cd": [],
    }
    for name in _LOSS_TERM_NAMES:
        h[f"total_{name}"] = []
        h[f"grad_norm_{name}"] = []
        h[f"grad_norm_cg_{name}"] = []
        h[f"grad_norm_cd_{name}"] = []
    return h




class Problem(polysolve.Problem):
    def __init__(self) -> None:
        super().__init__()
        k = CONFIG["k"]
        self.k = k
        self.duration = CONFIG["traj_duration"]
        self.reparam = CONFIG["reparam"]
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
        traj1, traj2 = self.traj1, self.traj2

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

        self._x_full = pack(cg1, cd1).detach().cpu().numpy()
        self._mask = np.ones(self._x_full.size, dtype=bool)
        self._mask[0:2] = False  # c_g[0]: p(0)=γ(0)
        if self.reparam == "spline" and self.n_cd1 > 0:
            self._mask[self.n_cg1] = False  # c_d[0]: x(0)=0

        self.loss_history = _init_loss_history()

        t_auto_total = 0.0
        t_ana_total = 0.0
        for t_auto, t_ana in (
            # check_velocity(traj1, self.t, v_target=0.0),
            # check_velocity(traj1, self.t, v_target=1.0),
            check_length(traj1, self.s),
            # check_target(traj1, self.p_star1),
            # check_collision(traj1, traj2, self.t_coll, tau=self.coll_tau, beta=self.pair_beta),
            # check_wall(traj1, self.s, self.sdf, self.d_wall, self.wall_x0),
            # check_attraction(traj1, traj2, self.t_attr, sigma=self.attr_sigma, beta=self.pair_beta),
        ):
            t_auto_total += t_auto
            t_ana_total += t_ana

        print(f"\nTotal autograd time:   {t_auto_total:.3f}s")
        print(f"Total analytical time: {t_ana_total:.3f}s")

    def post_step(self, iter_num, solver_info, x, grad) -> None:
        self._log_step(x)

    def _log_step(self, x) -> None:
        traj = self._traj_from_flat(self.unmask(x))
        w = self.weights
        h = self.loss_history
        n = self.n_cg1 + self.n_cd1

        h["total"].append(float(self.value(x)))
        g = self.gradient(x)
        h["grad_norm"].append(float(np.linalg.norm(g)))
        g_full = np.zeros(self._x_full.size)
        g_full[self._mask] = g
        h["grad_norm_cg"].append(float(np.linalg.norm(g_full[: self.n_cg1])))
        h["grad_norm_cd"].append(float(np.linalg.norm(g_full[self.n_cg1 :])))

        with torch.no_grad():
            if w[0] > 0.0:
                h["total_vel"].append(w[0] * float(gh.energy_velocity(traj, self.t, v_target=self.v_target).item()))
                gv, _ = gh.grad_hess_velocity(traj, self.t, v_target=self.v_target)
                gf = (w[0] * gv).detach().cpu().numpy()
                h["grad_norm_vel"].append(float(np.linalg.norm(gf[self._mask])))
                h["grad_norm_cg_vel"].append(float(np.linalg.norm(gf[: self.n_cg1])))
                h["grad_norm_cd_vel"].append(float(np.linalg.norm(gf[self.n_cg1 :])))
            if w[1] > 0.0:
                h["total_len"].append(w[1] * float(gh.energy_length(traj.spatial, self.s).item()))
                gl, _ = gh.grad_hess_length(traj, self.s)
                gf = (w[1] * gl).detach().cpu().numpy()
                h["grad_norm_len"].append(float(np.linalg.norm(gf[self._mask])))
                h["grad_norm_cg_len"].append(float(np.linalg.norm(gf[: self.n_cg1])))
                h["grad_norm_cd_len"].append(float(np.linalg.norm(gf[self.n_cg1 :])))
            if w[2] > 0.0:
                h["total_tgt"].append(w[2] * float(gh.energy_target(traj.spatial, self.p_star1).item()))
                gt, _ = gh.grad_hess_target(traj, self.p_star1)
                gf = (w[2] * gt).detach().cpu().numpy()
                h["grad_norm_tgt"].append(float(np.linalg.norm(gf[self._mask])))
                h["grad_norm_cg_tgt"].append(float(np.linalg.norm(gf[: self.n_cg1])))
                h["grad_norm_cd_tgt"].append(float(np.linalg.norm(gf[self.n_cg1 :])))
            if w[3] > 0.0:
                h["total_wall"].append(w[3] * float(gh.energy_wall(traj.spatial, self.s, self.sdf, self.d_wall, self.wall_x0).item()))
                gw, _ = gh.grad_hess_wall(traj, self.s, self.sdf, self.d_wall, self.wall_x0)
                gf = (w[3] * gw).detach().cpu().numpy()
                h["grad_norm_wall"].append(float(np.linalg.norm(gf[self._mask])))
                h["grad_norm_cg_wall"].append(float(np.linalg.norm(gf[: self.n_cg1])))
                h["grad_norm_cd_wall"].append(float(np.linalg.norm(gf[self.n_cg1 :])))
            if w[4] > 0.0:
                h["total_coll"].append(w[4] * float(gh.energy_collision([traj, self.traj2], self.t_coll, self.coll_tau, self.pair_beta).item()))
                gc, _ = gh.grad_hess_collision(traj, self.traj2, self.t_coll, self.coll_tau, self.pair_beta)
                gf = (w[4] * gc[:n]).detach().cpu().numpy()
                h["grad_norm_coll"].append(float(np.linalg.norm(gf[self._mask])))
                h["grad_norm_cg_coll"].append(float(np.linalg.norm(gf[: self.n_cg1])))
                h["grad_norm_cd_coll"].append(float(np.linalg.norm(gf[self.n_cg1 :])))
            if w[5] > 0.0:
                h["total_attr"].append(w[5] * float(gh.energy_attraction([traj, self.traj2], self.t_attr, self.attr_sigma, self.pair_beta, agent_indices=[0, 1]).item()))
                ga, _ = gh.grad_hess_attraction(traj, self.traj2, self.t_attr, self.attr_sigma, self.pair_beta)
                gf = (w[5] * ga[:n]).detach().cpu().numpy()
                h["grad_norm_attr"].append(float(np.linalg.norm(gf[self._mask])))
                h["grad_norm_cg_attr"].append(float(np.linalg.norm(gf[: self.n_cg1])))
                h["grad_norm_cd_attr"].append(float(np.linalg.norm(gf[self.n_cg1 :])))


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
    print(f"reparam={problem.reparam}, DOF(full)={problem._x_full.size}, free={problem._mask.sum()}")

    x0 = problem.mask(problem._x_full)
    e_before = problem.value(x0)
    print(f"free DOF={x0.size}, E(x0)={e_before:.6e}")

    viz.viz_losses(
        Path("log/ana_opt/viz_verify"), [problem.traj1, problem.traj2],
        losses=("vel", "len", "tgt", "wall", "coll", "attr"),
        t=problem.t, s=problem.s, t_coll=problem.t_coll, t_attr=problem.t_attr,
        p_stars=[problem.p_star1, problem.p_star2], sdf=problem.sdf,
        d_wall=problem.d_wall, wall_x0=problem.wall_x0,
        coll_tau=problem.coll_tau, pair_beta=problem.pair_beta, attr_sigma=problem.attr_sigma,
        duration=problem.duration, vel_target=problem.v_target,
        agents=(0,), structure=problem.traj1,
    )

    problem._log_step(x0)

    x_opt, result = polysolve.minimize(
        problem,
        x0,
        {
            "solver": "Newton",
            "max_iterations": 10,
            "allow_out_of_iterations": True,
        },
        {"solver": "Eigen::AccelerateLDLT"},
        log_level=polysolve.LogLevel.debug,
    )
    print(result)

    e_after = problem.value(x_opt)
    print(f"E(x_opt)={e_after:.6e}")
    traj1_after = problem._traj_from_flat(problem.unmask(x_opt))

    out_dir = Path("log/ana_opt/viz_verify_opt")
    viz.plot_trajectory_overlay(
        [problem.traj1, problem.traj2],
        [traj1_after, problem.traj2],
        out_path=out_dir / "trajectories_overlay.png",
        p_stars=[problem.p_star1, problem.p_star2],
        wall_x=problem.wall_x,
        e_before=e_before,
        e_after=e_after,
    )
    viz.plot_loss_curve_set(out_dir, problem.loss_history, problem.weights)

    viz.viz_losses(
        out_dir, [traj1_after, problem.traj2],
        losses=("vel", "len", "tgt", "wall", "coll", "attr"),
        t=problem.t, s=problem.s, t_coll=problem.t_coll, t_attr=problem.t_attr,
        p_stars=[problem.p_star1, problem.p_star2], sdf=problem.sdf,
        d_wall=problem.d_wall, wall_x0=problem.wall_x0,
        coll_tau=problem.coll_tau, pair_beta=problem.pair_beta, attr_sigma=problem.attr_sigma,
        duration=problem.duration, vel_target=problem.v_target,
        agents=(0,), structure=traj1_after,
    )


if __name__ == "__main__":
    main()
