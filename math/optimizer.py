from pathlib import Path
import json
import shutil

import argparse
import time
import numpy as np
import polysolve
import scipy.sparse
import torch

from trajectory import Trajectory, make_trajectory

import grad_hess as gh
import grad_hess_cpp as ghc
import loss_log
import viz
import grid_sdf as gsdf
from utils import CONFIG, load_agents_init, n_spans2n_cp, pack_batch, tee_stdio, unpack
from verify_grad_hess import (
    check_attraction,
    check_cd_penalty,
    check_collision,
    check_cpp_full,
    check_length,
    check_target,
    check_velocity,
    check_wall,
)

from waypoint_spline_init import init_spatial_cg_from_waypoints

_MATH_DIR = Path(__file__).resolve().parent


class Problem(polysolve.Problem):
    def __init__(self) -> None:
        super().__init__()
        k = CONFIG["k"]
        self.k = k
        self.duration = float(CONFIG["traj_duration"])
        ch = float(CONFIG.get("coll_horizon", self.duration))
        self.coll_horizon = min(ch, self.duration)
        self.reparam = CONFIG["reparam"]
        self.v_min = CONFIG["v_min"]
        self.v_max = CONFIG["v_max"]
        self.vel_beta = CONFIG["vel_beta"]
        self.map_path = CONFIG["map_path"]

        # Warm start from autograd x_opt (logs/map) so init E_wall > 0 for auto↔ana check.
        # Previous waypoint init:
        # wp1 = [[4.2,3],[7.2,16.8],[15,13.2],[12,25.2],[22.8,21],[27,6],[27.6,25.8]]
        # wp2 = [[3.3,24.6],[15.2,18],[6,3],[27,5.4]]
        # cg1 = init_spatial_cg_from_waypoints(wp1, spans_per_segment=4, k=k)
        # cg2 = init_spatial_cg_from_waypoints(wp2, spans_per_segment=4, k=k)
        # n_cd = n_spans2n_cp(CONFIG["n_spans_temporal"], k)
        # cd1 = linspace(0,1,n_cd)
        # cd2 = linspace(0,1,n_cd)

        # cg1 = torch.tensor(
        #     [
        #         [4.2, 3.0],
        #         [4.515783392666077, 4.011937129097517],
        #         [5.384601243783831, 5.777970711106666],
        #         [6.282966622759794, 7.745674312304077],
        #         [7.261699135582873, 9.567737905966274],
        #         [9.116339316027952, 10.804116413075947],
        #         [11.746115680430377, 11.073817774431932],
        #         [13.619444433845048, 11.677845602984773],
        #         [14.603225171867846, 13.415357077479943],
        #         [15.369122103399098, 15.5998219474928],
        #         [16.291629975161573, 17.42281655965725],
        #         [17.293137096619603, 18.59942720317866],
        #         [18.932580510004705, 19.40256332148812],
        #         [20.54264806988688, 20.578274094255143],
        #         [21.70806607826603, 19.563076268309132],
        #         [22.063715793266926, 17.594439604351052],
        #         [22.58142106267699, 14.615339322599356],
        #         [22.82907488673266, 13.641966061088205],
        #         [23.39468264849251, 10.654237396321351],
        #         [23.675721633083523, 9.806114380993623],
        #         [23.995994678263926, 8.684140325485586],
        #         [24.272680043987346, 8.945567121884103],
        #         [24.610017434818015, 9.986518672608716],
        #         [24.934859716532724, 11.041125430226142],
        #         [25.1160677439821, 9.771704671912449],
        #         [25.200365898098806, 11.442234803703588],
        #     ],
        # )
        # cg2 = torch.tensor(
        #     [
        #         [3.3, 24.6],
        #         [4.7013712458905745, 23.633819207260718],
        #         [6.7525079204772425, 21.482955706975865],
        #         [9.648458903822117, 18.95938622208415],
        #         [10.78392316584934, 17.087472126459787],
        #         [12.046004978189682, 15.031303054689197],
        #         [13.254400065237322, 12.99448998847526],
        #         [14.481824984790846, 10.954705644762715],
        #         [15.731079472870837, 8.980903375680588],
        #         [17.61043437062968, 7.304784597427431],
        #         [19.150148906319885, 5.5048094739718305],
        #         [21.296717952585006, 3.77693928183003],
        #         [23.501897775536637, 13.66463881252595],
        #         [25.183944386378084, 18.365903031032634],
        #     ],
        # )
        # cd1 = torch.tensor([0.0, 0.35953646271240436, 0.5176893348824776, 0.9811834647436918])
        # cd2 = torch.tensor([0.0, 0.4148208169168574, 0.6317273657018623, 0.885186969757242])
        # self.cgs = [cg1, cg2]
        # self.cds = [cd1, cd2]
        # self.n_cgs = [cg1.numel(), cg2.numel()]
        # self.n_cds = [cd1.numel(), cd2.numel()]
        # self.p_stars = [torch.tensor([25.0, 10.0]), torch.tensor([25.0, 20.0])]
        # self.trajs = [
        #     make_trajectory(cg1, cd1, self.duration, k=k, reparam=self.reparam),
        #     make_trajectory(cg2, cd2, self.duration, k=k, reparam=self.reparam),
        # ]

        # Load agents from CONFIG["agents_init_path"]; spans always from CONFIG
        init_path = CONFIG["agents_init_path"]
        payload = load_agents_init(init_path)
        spans = int(CONFIG["n_spans_spatial"])
        spans_t = int(CONFIG["n_spans_temporal"])
        if "spans_per_segment" in payload and int(payload["spans_per_segment"]) != spans:
            print(
                f"note: agents JSON spans_per_segment={payload['spans_per_segment']} "
                f"ignored; using config n_spans_spatial={spans}"
            )
        if "n_spans_temporal" in payload and int(payload["n_spans_temporal"]) != spans_t:
            print(
                f"note: agents JSON n_spans_temporal={payload['n_spans_temporal']} "
                f"ignored; using config n_spans_temporal={spans_t}"
            )
        self.cgs, self.cds, self.p_stars = [], [], []
        for ag in payload["agents"]:
            wp = torch.as_tensor(ag["waypoints"], dtype=torch.float64)
            # Both counts are spans PER A* waypoint segment (same convention).
            n_seg = max(int(wp.shape[0]) - 1, 1)
            cg = init_spatial_cg_from_waypoints(wp, spans_per_segment=spans, k=k)
            if self.reparam == "spline":
                # epsilon larger than cd_box_x0
                cd = torch.linspace(0.0, 1.0 - 1e-3, n_spans2n_cp(n_seg * spans_t, k))
            else:
                cd = torch.zeros(0)
            self.cgs.append(cg)
            self.cds.append(cd)
            self.p_stars.append(torch.as_tensor(ag.get("p_star", ag["end"]), dtype=cg.dtype))
        self.n_cgs = [cg.numel() for cg in self.cgs]
        self.n_cds = [cd.numel() for cd in self.cds]
        self.trajs = [
            make_trajectory(cg, cd, self.duration, k=k, reparam=self.reparam)
            for cg, cd in zip(self.cgs, self.cds)
        ]
        if not self.trajs:
            raise ValueError(f"no agents in {init_path}")
        print(
            f"loaded {len(self.trajs)} agents from {init_path}  "
            f"(n_spans_spatial={spans}, n_spans_temporal={CONFIG['n_spans_temporal']}, "
            f"DOF/agent≈{self.n_cgs[0]+self.n_cds[0]})"
        )

        n_t = int(CONFIG["viz_n_t"])
        self.t = torch.linspace(0.0, self.duration, n_t)  # velocity / viz: full curve
        self.s = torch.linspace(0.0, 1.0, CONFIG["viz_n_s"])
        # Same sample count on shorter window → denser collision quadrature in-horizon.
        self.t_coll = torch.linspace(0.0, self.coll_horizon, n_t)
        self.t_attr = self.t  # attr energy uses each constraint's own [t0,t1]
        self.attraction_constraints = payload.get("attraction_constraints", [])
        self.attr_n_t = n_t

        self.d_wall = CONFIG["d_wall"]
        self.wall_x0 = CONFIG["wall_x0"]
        self.cd_box_mode = str(CONFIG["cd_box_mode"]).lower()
        self.cd_box_x0 = float(CONFIG["cd_box_x0"])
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

        if bool(CONFIG.get("verify_grad_hess", True)):
            t_auto_total = 0.0
            t_ana_total = 0.0
            t_cpp_total = 0.0
            tr0 = self.trajs[0]
            # Synthetic cd near (0,1) bounds + local mono violation for barrier/mono check.
            cd_chk = tr0.cd.detach().clone()
            if cd_chk.numel() >= 2:
                x0b = self.cd_box_x0
                cd_chk[1] = 0.5 * x0b
                cd_chk[-1] = 1.0 - 0.5 * x0b
                if cd_chk.numel() >= 3:
                    cd_chk[2] = max(min(float(cd_chk[1]) - 0.1, 0.2), 0.5 * x0b)
            tr0_cd = make_trajectory(tr0.cg, cd_chk, tr0.duration, k=tr0.spatial.k, reparam=self.reparam)
            checks = [
                check_velocity(tr0, self.t, v_min=self.v_min, v_max=self.v_max, vel_beta=self.vel_beta),
                check_length(tr0, self.s),
                check_target(tr0, self.p_stars[0]),
                check_wall(tr0, self.s, self.sdf, self.d_wall, self.wall_x0),
                check_cd_penalty(tr0_cd, self.cd_box_x0, box_mode=self.cd_box_mode),
            ]
            if len(self.trajs) >= 2:
                tr1 = self.trajs[1]
                checks.append(check_collision(tr0, tr1, self.t_coll, self.coll_tau, self.pair_beta))
                checks.append(check_attraction(tr0, tr1, self.t_attr, self.attr_sigma, self.pair_beta))
            for t_auto, t_ana, t_cpp in checks:
                t_auto_total += t_auto
                t_ana_total += t_ana
                t_cpp_total += t_cpp
            check_cpp_full(self.trajs, self.p_stars, **self._energy_kwargs())
            print(f"\nTotal time — autograd: {t_auto_total:.3f}s  |  analytical: {t_ana_total:.3f}s  |  cpp: {t_cpp_total:.3f}s")
        else:
            print("verify_grad_hess: skipped (CONFIG verify_grad_hess=false)")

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
            "t_coll": self.t_coll,
            "attraction_constraints": self.attraction_constraints,
            "attr_n_t": self.attr_n_t,
            "coll_tau": self.coll_tau,
            "pair_beta": self.pair_beta,
            "attr_sigma": self.attr_sigma,
            "weights": self.weights,
            "cd_box_mode": self.cd_box_mode,
            "cd_box_x0": self.cd_box_x0,
            "coll_groups": gh.all_agents_coll_groups(len(self.trajs)),
        }

    def max_step_size(self, x0, x1):
        t0 = time.perf_counter()
        p0 = np.asarray(x0, dtype=np.float64).reshape(-1)
        p1 = np.asarray(x1, dtype=np.float64).reshape(-1)
        trajs0 = self._traj_from_flat(self.unmask(p0))
        trajs1 = self._traj_from_flat(self.unmask(p1))
        num_checks = 5
        num_iters = 20

        if self.backend == "cpp" and ghc.available():
            # Linear interp of full cg ≡ free-var interp + unmask (pinned slots equal on both ends).
            alpha = ghc.max_step_size_wall(
                trajs0, trajs1, self.sdf, dist_tol=1e-5, num_checks=num_checks, num_iters=num_iters
            )
            loss_log.profile_tick(self.profile, "max_step_size", time.perf_counter() - t0)
            return float(alpha)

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
                    loss_log.profile_tick(self.profile, "max_step_size", time.perf_counter() - t0)
                    return alpha
        loss_log.profile_tick(self.profile, "max_step_size", time.perf_counter() - t0)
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
            out = ghc.energy_full(trajs, self.p_stars, **kw)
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
            g = ghc.ana_grad_full(trajs, self.p_stars, **kw)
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
            H = ghc.ana_hess_full(trajs, self.p_stars, **kw)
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

    with tee_stdio(out_dir / "run.log") as log_path:
        print(f"logging stdout/stderr → {log_path.resolve()}")
        if args.weights is not None:
            CONFIG["weights"] = args.weights

        problem = Problem()
        print(
            f"reparam={problem.reparam}, backend={problem.backend}, "
            f"map={problem.map_path}, world_size={problem.world_size}, "
            f"traj_duration={problem.duration}, coll_horizon={problem.coll_horizon}, "
            f"t_coll=[{float(problem.t_coll[0]):.3g},{float(problem.t_coll[-1]):.3g}] "
            f"n={problem.t_coll.numel()}, "
            f"log_steps={problem.log_steps}, DOF(full)={problem._x_full.size}, "
            f"free={problem._mask.sum()}, n_agents={len(problem.trajs)}"
        )

        x0 = problem.mask(problem._x_full)
        e_before = problem.value(x0)
        print(f"free DOF={x0.size}, E(x0)={e_before:.6e}")

        viz_ba = bool(CONFIG.get("viz_before_after", False))
        agents_viz = tuple(range(min(10, len(problem.trajs))))
        if viz_ba:
            viz.viz_losses(
                out_dir,
                problem.trajs,
                losses=("vel", "len", "tgt", "wall", "coll", "attr"),
                t=problem.t, s=problem.s, t_coll=problem.t_coll, t_attr=problem.t_attr,
                p_stars=problem.p_stars, sdf=problem.sdf,
                d_wall=problem.d_wall, wall_x0=problem.wall_x0,
                coll_tau=problem.coll_tau, pair_beta=problem.pair_beta, attr_sigma=problem.attr_sigma,
                duration=problem.duration, vel_min=problem.v_min, vel_max=problem.v_max, vel_beta=problem.vel_beta,
                agents=agents_viz, structure=problem.trajs[0], subdir="before",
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
                "max_iterations": int(CONFIG["max_iterations"]),
                "allow_out_of_iterations": True,
                "grad_norm_tol": float(CONFIG["grad_norm_tol"]),
            },
            {"solver": "Eigen::AccelerateLDLT"},
            log_level=polysolve.LogLevel.trace,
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

        if viz_ba:
            viz.viz_losses(
                out_dir,
                trajs_after,
                losses=("vel", "len", "tgt", "wall", "coll", "attr"),
                t=problem.t, s=problem.s, t_coll=problem.t_coll, t_attr=problem.t_attr,
                p_stars=problem.p_stars, sdf=problem.sdf,
                d_wall=problem.d_wall, wall_x0=problem.wall_x0,
                coll_tau=problem.coll_tau, pair_beta=problem.pair_beta, attr_sigma=problem.attr_sigma,
                duration=problem.duration, vel_min=problem.v_min, vel_max=problem.v_max, vel_beta=problem.vel_beta,
                agents=agents_viz, structure=trajs_after[0], subdir="after",
            )

        cgs_opt = [tr.cg.detach().cpu().tolist() for tr in trajs_after]
        cds_opt = [tr.cd.detach().cpu().tolist() for tr in trajs_after]
        opt_path = out_dir / "cg_cd_opt.json"
        opt_path.write_text(json.dumps({"cg": cgs_opt, "cd": cds_opt}, indent=2) + "\n")
        print(f"wrote {opt_path.resolve()}")


if __name__ == "__main__":
    main()
