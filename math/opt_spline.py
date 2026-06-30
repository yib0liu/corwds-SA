"""Optimize spline-reparameterized trajectories with polysolve (Newton).

Uses energies / grad / Hessian from verify_grad_hess.py (Option 1: γ(s) + x^{c_d}(t)).
Decision variable per agent: flat [c_g, c_d].  Two agents: concat(flat_A, flat_B).

Run from repo root:
  python math/opt_spline.py --agents 2
  python math/opt_spline.py --losses vel coll --weights 1.0 2.0
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import polysolve
import scipy.sparse
import torch

_MATH_DIR = Path(__file__).resolve().parent
if str(_MATH_DIR) not in sys.path:
    sys.path.insert(0, str(_MATH_DIR))

import verify_grad_hess as vh  # noqa: E402
from bspline import n_spans2n_cp, n_spans  # noqa: E402
from utils import load_config  # noqa: E402

_CONFIG = load_config(_MATH_DIR / "config.yml")
from spline_trajectory import (  # noqa: E402
    AgentSplineSpec,
    SpatialCurve,
    TrajParams,
    Trajectory,
    agent_offsets,
    assert_init_traj_start_x,
    fixed_start_indices,
    make_trajectory,
    pack_flats,
    resample_polyline_cp,
    split_flat,
)
import waypoint_spline_init as wsi  # noqa: E402
import grid_sdf as gsdf  # noqa: E402

ENERGY_OBJECTIVES = ("vel", "len", "tgt", "wall", "coll", "attr")


@dataclass
class OptConfig:
    k: int
    n_spatial_spans: int
    spans_per_segment: int
    init_x_min: float
    n_temporal_spans: int | None = None  # None: waypoints → match spatial.n_spans; uniform → 4
    duration: float = 2.5
    n_t: int = 40
    n_s: int = 30
    losses: tuple[str, ...] = ENERGY_OBJECTIVES
    weights: tuple[float, ...] = tuple(1.0 for _ in ENERGY_OBJECTIVES)
    tau: float = 0.35
    beta: float = 25.0
    sigma: float = 0.55
    attr_t0: float = 0.3
    attr_t1_frac: float = 0.85
    wall_x: float = 0.15
    d_wall: float = 0.04
    wall_x0: float = 0.06
    wall_sdf: str = "halfplane"  # "halfplane" | "grid"
    map_path: str | None = None
    world_size: float = 30.0
    num_agents: int = 2
    max_outer: int = 5
    newton_iters_early: int = 5
    newton_iters_final: int = 100
    fix_start: bool = True
    use_autograd: bool = False
    init: str = "uniform"  # "uniform" | "waypoints"
    temporal_reparam: str = "spline"  # "linear": x(t)=t/T; "constant": x(t)=0; "spline": B-spline
    vel_target: float = 1.0


# Per agent flat [c_g, c_d]: fix c_g[0] (γ(0)=p(0) when x(0)=0) and c_d[0] (x(0)=0).


class FixedStartSplineProblem(polysolve.Problem):
    """Optimize only free DOF; hold p(0) fixed via c_g[0] and c_d[0]."""

    def __init__(self, base: SplineTrajProblem, x_template: np.ndarray) -> None:
        super().__init__()
        self.base = base
        self.x_template = np.asarray(x_template, dtype=np.float64).reshape(-1).copy()
        n = self.x_template.size
        fixed = np.asarray(fixed_start_indices(base.agent_specs), dtype=int)
        free_mask = np.ones(n, dtype=bool)
        free_mask[fixed] = False
        self._fixed_idx = fixed
        self._free_idx = np.nonzero(free_mask)[0]
        self.objective_name = base.objective_name
        self.loss_history = base.loss_history

    def embed(self, x_free) -> np.ndarray:
        x = self.x_template.copy()
        x[self._free_idx] = np.asarray(x_free, dtype=np.float64).reshape(-1)
        return x

    def reset_loss_history(self) -> None:
        self.base.reset_loss_history()

    def post_step(self, iter_num, solver_info, x, grad) -> None:
        x_full = self.embed(x)
        g_full = np.zeros_like(self.x_template)
        g_full[self._free_idx] = np.asarray(grad, dtype=np.float64).reshape(-1)
        self.base.post_step(iter_num, solver_info, x_full, g_full)

    def value(self, x) -> float:
        return self.base.value(self.embed(x))

    def gradient(self, x) -> np.ndarray:
        g = self.base.gradient(self.embed(x))
        return g[self._free_idx]

    def hessian(self, x):
        H = self.base.hessian(self.embed(x))
        if scipy.sparse.issparse(H):
            H = H.toarray()
        sub = H[np.ix_(self._free_idx, self._free_idx)]
        return scipy.sparse.csc_matrix(sub)


def trajectory_start_xy(problem: SplineTrajProblem, x: np.ndarray) -> list[np.ndarray]:
    """Physical start p(0) per agent."""
    t0 = torch.tensor(0.0, dtype=torch.float64)
    return [traj.p(t0).detach().cpu().numpy() for traj in problem._trajs(torch.as_tensor(x, dtype=torch.float64))]



def _empty_loss_history() -> dict[str, list[float]]:
    return {
        "total": [],
        "grad_norm": [],
        "grad_norm_cg": [],
        "grad_norm_cd": [],
    }



class SplineTrajProblem(polysolve.Problem):
    """polysolve problem: sum of E_vel, E_len, E_tgt, E_wall (+ E_coll, E_attr if 2 agents)."""

    def __init__(
        self,
        cfg: OptConfig,
        p_stars: list[torch.Tensor],
        agent_specs: list[AgentSplineSpec],
        *,
        sdf: vh.AnalyticSDF | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.p_stars = p_stars
        self.agent_specs = agent_specs
        self.sdf = sdf
        self.device = torch.device("cpu")
        self.t = torch.linspace(0.0, cfg.duration, cfg.n_t, dtype=torch.float64, device=self.device)
        self.s = torch.linspace(0.0, 1.0, cfg.n_s, dtype=torch.float64, device=self.device)
        t1 = cfg.duration * cfg.attr_t1_frac
        self.t_attr = torch.linspace(cfg.attr_t0, t1, cfg.n_t, dtype=torch.float64, device=self.device)
        assert cfg.num_agents == len(agent_specs)
        if {"coll", "attr"} & set(cfg.losses):
            assert cfg.num_agents == 2, "coll/attr require exactly 2 agents"
        self.agent_sizes = [s.n_agent for s in agent_specs]
        self.offsets = agent_offsets(self.agent_sizes)
        self.n_dof = sum(self.agent_sizes)
        self.objective_name = "+".join(cfg.losses)
        self.loss_history = _empty_loss_history()

    def _w(self, name: str) -> float:
        if name not in self.cfg.losses:
            return 0.0
        return self.cfg.weights[self.cfg.losses.index(name)]

    def reset_loss_history(self) -> None:
        self.loss_history = _empty_loss_history()

    def post_step(self, iter_num, solver_info, x, grad) -> None:
        """Hook for polysolve Newton steps (mirrors test2.Test.post_step)."""
        self.loss_history["total"].append(float(self.value(x)))
        g = np.asarray(grad, dtype=np.float64).reshape(-1)
        self.loss_history["grad_norm"].append(float(np.linalg.norm(g)))
        cg_sq = cd_sq = 0.0
        for k, spec in enumerate(self.agent_specs):
            off = self.offsets[k]
            n_cg, n_cd = spec.n_cg, spec.n_cd
            cg_sq += float(np.dot(g[off : off + n_cg], g[off : off + n_cg]))
            cd_sq += float(np.dot(g[off + n_cg : off + n_cg + n_cd], g[off + n_cg : off + n_cg + n_cd]))
        self.loss_history["grad_norm_cg"].append(float(np.sqrt(cg_sq)))
        self.loss_history["grad_norm_cd"].append(float(np.sqrt(cd_sq)))

    def _split(self, x: torch.Tensor) -> list[TrajParams]:
        return split_flat(x, self.agent_specs)

    def _trajs(self, x: torch.Tensor) -> list[Trajectory]:
        return [
            make_trajectory(p, self.cfg.duration, spec)
            for p, spec in zip(self._split(x), self.agent_specs)
        ]

    def _single_agent_energy(
        self, traj: Trajectory, spatial: SpatialCurve, p_star: torch.Tensor
    ) -> torch.Tensor:
        e = traj.spatial.cg.new_zeros(())
        if (w := self._w("vel")):
            e = e + w * vh.energy_velocity(traj, self.t, v_target=self.cfg.vel_target)
        if (w := self._w("len")):
            e = e + w * vh.energy_length(spatial, self.s)
        if (w := self._w("tgt")):
            e = e + w * vh.energy_target(spatial, p_star)
        if (w := self._w("wall")) and self.sdf is not None:
            e = e + w * vh.energy_wall(
                spatial, self.s, self.sdf, self.cfg.d_wall, self.cfg.wall_x0
            )
        return e

    def _eval(self, x: torch.Tensor) -> torch.Tensor:
        trajs = self._trajs(x)
        energy = x.new_zeros(())
        for k, traj in enumerate(trajs):
            energy = energy + self._single_agent_energy(traj, traj.spatial, self.p_stars[k])
        if self.cfg.num_agents >= 2 and (w := self._w("coll")):
            energy = energy + w * vh.energy_collision(
                trajs, self.t, self.cfg.tau, self.cfg.beta
            )
        if self.cfg.num_agents >= 2 and (w := self._w("attr")):
            energy = energy + w * vh.energy_attraction(
                trajs, self.t_attr, self.cfg.sigma, self.cfg.beta, agent_indices=[0, 1]
            )
        return energy

    def _single_agent_grad_hess(
        self,
        traj: Trajectory,
        spatial: SpatialCurve,
        p_star: torch.Tensor,
        spec: AgentSplineSpec,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        losses = self.cfg.losses
        n_cg, n_cd = spec.n_cg, spec.n_cd
        g_cg = torch.zeros(n_cg, dtype=torch.float64)
        g_cd = torch.zeros(n_cd, dtype=torch.float64)
        H = torch.zeros(n_cg + n_cd, n_cg + n_cd, dtype=torch.float64)

        if (w := self._w("vel")):
            gv_cg, gv_cd = vh.grad_velocity(traj, self.t, v_target=self.cfg.vel_target)
            Hv_cg_cg, Hv_cd_cd, Hv_cg_cd, Hv_cd_cg = vh.hess_velocity(
                traj, self.t, v_target=self.cfg.vel_target
            )
            g_cg = g_cg + w * gv_cg
            g_cd = g_cd + w * gv_cd
            H += w * vh._assemble_single_agent_hess(
                Hv_cg_cg, Hv_cd_cd, Hv_cg_cd, n_cg, n_cd
            )

        if (w := self._w("len")):
            gl = vh.grad_length(spatial, self.s)
            Hl = vh.hess_length(spatial, self.s)
            g_cg = g_cg + w * gl
            H[:n_cg, :n_cg] += w * Hl

        if (w := self._w("tgt")):
            gt = vh.grad_target(spatial, p_star)
            Ht = vh.hess_target(spatial, p_star)
            g_cg = g_cg + w * gt
            H[:n_cg, :n_cg] += w * Ht

        if (w := self._w("wall")) and self.sdf is not None:
            gw = vh.grad_wall(spatial, self.s, self.sdf, self.cfg.d_wall, self.cfg.wall_x0)
            Hw = vh.hess_wall(spatial, self.s, self.sdf, self.cfg.d_wall, self.cfg.wall_x0)
            g_cg = g_cg + w * gw
            H[:n_cg, :n_cg] += w * Hw

        return torch.cat([g_cg, g_cd]), H

    def _pair_grad_hess(
        self,
        trajs: list[Trajectory],
        *,
        pair: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Grad/Hess for collision or attraction (2 agents only, variable block sizes)."""
        w = self._w(pair)
        n = self.n_dof
        if w == 0.0:
            return torch.zeros(n, dtype=torch.float64), torch.zeros(n, n, dtype=torch.float64)

        ta, tb = trajs[0], trajs[1]

        if pair == "coll":
            t = self.t
            args = (self.cfg.tau, self.cfg.beta)
            grad_fn = vh.grad_collision_pair
            hess_fn = vh.hess_collision_pair
            cross_fn = vh.hess_collision_cross_pair
        else:
            t = self.t_attr
            args = (self.cfg.sigma, self.cfg.beta)
            grad_fn = vh.grad_attraction_pair
            hess_fn = vh.hess_attraction_pair
            cross_fn = vh.hess_attraction_cross_pair

        g_pair = vh.assemble_two_agent_grad(ta, tb, t, grad_pair_fn=grad_fn, pair_args=args)
        H_pair = vh.assemble_two_agent_hess(
            ta,
            tb,
            t,
            hess_pair_fn=hess_fn,
            hess_cross_pair_fn=cross_fn,
            pair_args=args,
        )
        return w * g_pair, w * H_pair

    def _grad_hess(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trajs = self._trajs(x)
        n = self.n_dof
        g = torch.zeros(n, dtype=torch.float64)
        H = torch.zeros(n, n, dtype=torch.float64)

        for k, (traj, spec) in enumerate(zip(trajs, self.agent_specs)):
            gk, Hk = self._single_agent_grad_hess(traj, traj.spatial, self.p_stars[k], spec)
            off = self.offsets[k]
            na = self.agent_sizes[k]
            g[off : off + na] = gk
            H[off : off + na, off : off + na] = Hk

        if self.cfg.num_agents >= 2:
            if self._w("coll"):
                gc, Hc = self._pair_grad_hess(trajs, pair="coll")
                g = g + gc
                H = H + Hc
            if self._w("attr"):
                ga, Ha = self._pair_grad_hess(trajs, pair="attr")
                g = g + ga
                H = H + Ha

        return g, H

    def value(self, x) -> float:
        xt = torch.as_tensor(x, dtype=torch.float64)
        with torch.no_grad():
            return float(self._eval(xt).item())

    def gradient(self, x) -> np.ndarray:
        xt = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
        if self.cfg.use_autograd:
            z = xt.clone().requires_grad_(True)
            (g,) = torch.autograd.grad(self._eval(z), z)
            return g.detach().cpu().numpy()
        g, _ = self._grad_hess(xt)
        return g.detach().cpu().numpy()

    def hessian(self, x):
        xt = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
        if self.cfg.use_autograd:
            z = xt.clone().requires_grad_(True)
            H = torch.autograd.functional.hessian(lambda zz: self._eval(zz), z)
            return scipy.sparse.csc_matrix(H.detach().cpu().numpy())
        _, H = self._grad_hess(xt)
        return scipy.sparse.csc_matrix(H.detach().cpu().numpy())


def _temporal_kn(cfg: OptConfig, n_temporal_spans: int) -> tuple[int, int]:
    return (cfg.k, n_spans2n_cp(n_temporal_spans, cfg.k))


def _uniform_n_temporal_spans(cfg: OptConfig) -> int:
    if cfg.n_temporal_spans is not None:
        return cfg.n_temporal_spans
    return 4


def _default_agent_spec(cfg: OptConfig) -> AgentSplineSpec:
    return AgentSplineSpec.uniform(
        k=cfg.k,
        n_spatial_spans=cfg.n_spatial_spans,
        n_temporal_spans=_uniform_n_temporal_spans(cfg),
        reparam=cfg.temporal_reparam,
    )


def _empty_cd(device: torch.device) -> torch.Tensor:
    return torch.zeros(0, dtype=torch.float64, device=device)


def _make_temporal_cd(cfg: OptConfig, device: torch.device, *, n_temporal_spans: int) -> torch.Tensor:
    if cfg.temporal_reparam != "spline":
        return _empty_cd(device)
    # TODO: enforce monotone c_d in [0,1] (e.g. cumsum or box) so x(t) stays in-domain;
    #       without this, spline temporal reparam can leave [0,1] and break γ(s) sampling.
    n = n_spans2n_cp(n_temporal_spans, cfg.k)
    cp = torch.linspace(0.0, 1.0, n, dtype=torch.float64, device=device)
    return cp


def _viz_spatial_key(agent_b: bool, device: torch.device) -> torch.Tensor:
    if agent_b:
        rows = [[0.55, 4.10], [4.20, 3.00], [1.00, 1.50], [3.80, 0.60], [4.50, 0.90]]
    else:
        rows = [[0.70, 0.50], [1.50, 3.80], [3.20, 1.20], [2.00, 4.50], [4.60, 4.30]]
    return torch.tensor(rows, dtype=torch.float64, device=device)


def _targets_from_init(
    params_list: list[TrajParams],
    agent_specs: list[AgentSplineSpec],
    offsets: list[tuple[float, float]],
) -> list[torch.Tensor]:
    device = torch.device("cpu")
    one = torch.tensor(1.0, dtype=torch.float64, device=device)
    out = []
    for params, spec, off in zip(params_list, agent_specs, offsets):
        k_s, n_s = spec.spatial_kn
        g1 = SpatialCurve(params.cg, k=k_s, n=n_s).gamma(one)
        out.append(g1 + torch.tensor(off, dtype=torch.float64, device=device))
    return out


def make_initial_params(
    num_agents: int,
    cfg: OptConfig,
    *,
    device: torch.device | None = None,
    waypoint_lists: list[torch.Tensor] | None = None,
) -> tuple[list[TrajParams], list[AgentSplineSpec]]:
    device = device or torch.device("cpu")

    if cfg.init == "waypoints":
        if waypoint_lists is not None:
            wp_lists = waypoint_lists[:num_agents]
        else:
            wp_lists = [wsi.demo_astar_waypoints(device)]
            if num_agents >= 2:
                wp_lists.append(wsi.demo_waypoints_agent_b(device))
            if num_agents > len(wp_lists):
                raise ValueError(
                    f"need waypoint_lists for {num_agents} agents (only {len(wp_lists)} demo polylines)"
                )
            wp_lists = wp_lists[:num_agents]
        params: list[TrajParams] = []
        specs: list[AgentSplineSpec] = []
        for wp in wp_lists:
            cg, spatial_kn = wsi.init_spatial_cg_from_waypoints(
                wp,
                spans_per_segment=cfg.spans_per_segment,
                k=cfg.k,
            )
            n_temp = (
                cfg.n_temporal_spans
                if cfg.n_temporal_spans is not None
                else n_cp2n_spans(*spatial_kn)
            )
            temporal_kn = _temporal_kn(cfg, n_temp)
            cd = _make_temporal_cd(cfg, device, n_temporal_spans=n_temp)
            p = TrajParams(cg=cg, cd=cd)
            agent_spec = AgentSplineSpec(
                spatial_kn=spatial_kn,
                temporal_kn=temporal_kn,
                reparam=cfg.temporal_reparam,
            )
            assert_init_traj_start_x(
                p,
                cfg.duration,
                spatial_kn=spatial_kn,
                temporal_kn=temporal_kn,
                reparam=cfg.temporal_reparam,
                x_min=cfg.init_x_min,
            )
            params.append(p)
            specs.append(agent_spec)
        return params, specs

    n_temp = _uniform_n_temporal_spans(cfg)
    temporal_kn = _temporal_kn(cfg, n_temp)
    cd = _make_temporal_cd(cfg, device, n_temporal_spans=n_temp)
    uniform = _default_agent_spec(cfg)
    _, n_s = uniform.spatial_kn
    pa = TrajParams(
        cg=resample_polyline_cp(_viz_spatial_key(False, device), n_s),
        cd=cd.clone(),
    )
    assert_init_traj_start_x(
        pa,
        cfg.duration,
        spatial_kn=uniform.spatial_kn,
        temporal_kn=temporal_kn,
        reparam=cfg.temporal_reparam,
        x_min=cfg.init_x_min,
    )
    if num_agents == 1:
        return [pa], [uniform]
    pb = TrajParams(
        cg=resample_polyline_cp(_viz_spatial_key(True, device), n_s),
        cd=cd.clone(),
    )
    assert_init_traj_start_x(
        pb,
        cfg.duration,
        spatial_kn=uniform.spatial_kn,
        temporal_kn=temporal_kn,
        reparam=cfg.temporal_reparam,
        x_min=cfg.init_x_min,
    )
    return [pa, pb], [uniform, uniform]


def energy_breakdown(problem: SplineTrajProblem, x: np.ndarray) -> dict[str, float]:
    xt = torch.as_tensor(x, dtype=torch.float64)
    trajs = problem._trajs(xt)
    out: dict[str, float] = {}

    if (w := problem._w("vel")):
        out["vel"] = w * sum(
            vh.energy_velocity(traj, problem.t, v_target=problem.cfg.vel_target).item()
            for traj in trajs
        )
    if (w := problem._w("len")):
        out["len"] = w * sum(vh.energy_length(traj.spatial, problem.s).item() for traj in trajs)
    if (w := problem._w("tgt")):
        out["tgt"] = w * sum(
            vh.energy_target(traj.spatial, problem.p_stars[k]).item()
            for k, traj in enumerate(trajs)
        )
    if (w := problem._w("wall")) and problem.sdf is not None:
        out["wall"] = w * sum(
            vh.energy_wall(
                traj.spatial, problem.s, problem.sdf, problem.cfg.d_wall, problem.cfg.wall_x0
            ).item()
            for traj in trajs
        )
    if problem.cfg.num_agents >= 2 and (w := problem._w("coll")):
        out["coll"] = w * vh.energy_collision(trajs, problem.t, problem.cfg.tau, problem.cfg.beta).item()
    if problem.cfg.num_agents >= 2 and (w := problem._w("attr")):
        out["attr"] = w * vh.energy_attraction(
            trajs, problem.t_attr, problem.cfg.sigma, problem.cfg.beta, agent_indices=[0, 1]
        ).item()
    out["total"] = problem.value(x)
    return out


def opt_spline(
    cfg: OptConfig,
    x0: np.ndarray,
    problem: SplineTrajProblem,
) -> tuple[np.ndarray, dict | None, float]:
    problem.reset_loss_history()
    x0 = np.asarray(x0, dtype=np.float64).reshape(-1).copy()
    if cfg.fix_start:
        opt_problem: polysolve.Problem = FixedStartSplineProblem(problem, x0)
        x = x0[opt_problem._free_idx].copy()
        n_fix = len(opt_problem._fixed_idx)
        print(f"fix p(0): {n_fix} DOF pinned; free DOF={x.size}")
        for k, p0 in enumerate(trajectory_start_xy(problem, x0)):
            print(f"  agent {k} p(0) = ({p0[0]:.4f}, {p0[1]:.4f})")
    else:
        opt_problem = problem
        x = x0.copy()
    result = None
    t0 = perf_counter()
    for it in range(cfg.max_outer):
        x_before = np.copy(x)
        try:
            x, result = polysolve.minimize(
                opt_problem,
                x,
                {
                    "solver": "Newton",
                    "max_iterations": cfg.newton_iters_early if it < cfg.max_outer - 1 else cfg.newton_iters_final,
                    "allow_out_of_iterations": True,
                },
                {"solver": "Eigen::AccelerateLDLT"},
                log_level=polysolve.LogLevel.debug,
            )
        except RuntimeError as e:
            msg = str(e).lower()
            if "nan" in msg or "inf" in msg:
                print(f"[opt_spline] polysolve stopped ({e!r}); keeping pre-step x (outer {it}).")
                x = x_before
                break
            raise
        print(f"[outer {it}] {result}")
    elapsed = perf_counter() - t0
    if cfg.fix_start:
        assert isinstance(opt_problem, FixedStartSplineProblem)
        x = opt_problem.embed(x)
    print(f"Optimization took {elapsed:.2f}s")
    return x, result, elapsed


def _trajectory_polylines(
    problem: SplineTrajProblem,
    x: np.ndarray,
    *,
    n_plot: int,
) -> list[np.ndarray]:
    trajs = problem._trajs(torch.as_tensor(x, dtype=torch.float64))
    t = torch.linspace(0.0, problem.cfg.duration, n_plot, dtype=torch.float64)
    return [traj.p(t).detach().cpu().numpy() for traj in trajs]


def _trajectory_time_samples(
    problem: SplineTrajProblem,
    x: np.ndarray,
    *,
    n_samples: int,
) -> list[np.ndarray]:
    trajs = problem._trajs(torch.as_tensor(x, dtype=torch.float64))
    t = torch.linspace(0.0, problem.cfg.duration, n_samples, dtype=torch.float64)
    return [traj.p(t).detach().cpu().numpy() for traj in trajs]


def plot_trajectory_overlay(
    problem: SplineTrajProblem,
    x_before: np.ndarray,
    x_after: np.ndarray,
    *,
    out_path: Path,
    n_plot: int = 200,
    n_time_marks: int = 20,
    e_before: float | None = None,
    e_after: float | None = None,
) -> None:
    """Before (dashed) vs after (solid) on one panel; start ○ end □; uniform-t dots."""
    import matplotlib.pyplot as plt

    before = _trajectory_polylines(problem, x_before, n_plot=n_plot)
    after = _trajectory_polylines(problem, x_after, n_plot=n_plot)
    before_t = _trajectory_time_samples(problem, x_before, n_samples=n_time_marks)
    after_t = _trajectory_time_samples(problem, x_after, n_samples=n_time_marks)
    colors = ("C0", "C1", "C2", "C3")

    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    for k, (xy0, xy1) in enumerate(zip(before, after)):
        c = colors[k % len(colors)]
        ax.plot(xy0[:, 0], xy0[:, 1], "--", color=c, lw=2.0, alpha=0.75, label=rf"agent {k} before")
        ax.plot(xy1[:, 0], xy1[:, 1], "-", color=c, lw=2.5, label=rf"agent {k} after")
        for pts, alpha in ((before_t[k], 0.75), (after_t[k], 1.0)):
            ax.scatter(
                pts[:, 0], pts[:, 1], s=16, c=c, marker="o",
                alpha=alpha, zorder=4, linewidths=0, edgecolors="none",
            )
        for xy, alpha in ((xy0, 0.75), (xy1, 1.0)):
            ax.scatter(
                [xy[0, 0]], [xy[0, 1]], s=90, c=c, marker="o",
                edgecolors="k", linewidths=0.35, zorder=7, alpha=alpha,
            )
            ax.scatter(
                [xy[-1, 0]], [xy[-1, 1]], s=90, c=c, marker="s",
                edgecolors="k", linewidths=0.35, zorder=7, alpha=alpha,
            )
        p = problem.p_stars[k].detach().cpu().numpy()
        ax.scatter([p[0]], [p[1]], s=120, c=c, marker="*", zorder=6, label=rf"agent {k} $p^*$")
    if problem.sdf is not None and hasattr(problem.sdf, "wall_x"):
        wx = float(problem.sdf.wall_x)
        hi = float(_CONFIG["traj_plot_xy_max"])
        ax.plot([wx, wx], [0.0, hi], "k--", lw=1.2, alpha=0.6, label="wall")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    e_txt = ""
    if e_before is not None and e_after is not None:
        e_txt = f"   ($E$: {e_before:.4g} → {e_after:.4g})"
    ax.set_title(rf"before (dashed) vs after (solid){e_txt}")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    xy_max = float(_CONFIG["traj_plot_xy_max"])
    ax.set_xlim(0.0, xy_max)
    ax.set_ylim(0.0, xy_max)
    ax.set_aspect("equal", adjustable="box")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"  saved {out_path.resolve()}")


def plot_loss_curves(
    problem: SplineTrajProblem,
    *,
    save_path: Path,
    objective: str = "",
    log_y: bool = True,
) -> None:
    """Plot ``loss_history`` from ``post_step`` (layout inspired by test2.plot_loss_curves)."""
    import matplotlib.pyplot as plt

    h = problem.loss_history
    if not h["total"]:
        print(f"  (no loss history for {save_path})")
        return

    title_obj = objective or problem.objective_name
    fig = plt.figure(figsize=(12.0, 6.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1.0])

    ax_loss = fig.add_subplot(gs[0, :])
    ax_loss.plot(h["total"], label="total", linewidth=2.0, color="C0")
    ax_loss.plot(h["grad_norm"], label="grad_norm", color="k", linestyle="--", linewidth=1.0)
    ax_loss.set_ylabel("loss")
    ax_loss.set_title(f"E_{title_obj} — Newton step history")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=9)
    if log_y:
        ax_loss.set_yscale("symlog", linthresh=1e-3)

    ax_cg = fig.add_subplot(gs[1, 0])
    ax_cg.plot(h["grad_norm_cg"], color="C0", linewidth=1.6, label=r"$\|g_{c_g}\|$")
    ax_cg.set_title(r"grad $\|\cdot\|$ on $c_g$ block")
    ax_cg.set_xlabel("Newton step")
    ax_cg.set_ylabel(r"$\|g\|$")
    ax_cg.grid(True, alpha=0.3)
    if log_y:
        ax_cg.set_yscale("symlog", linthresh=1e-8)

    ax_cd = fig.add_subplot(gs[1, 1])
    ax_cd.plot(h["grad_norm_cd"], color="C1", linewidth=1.6, label=r"$\|g_{c_d}\|$")
    ax_cd.set_title(r"grad $\|\cdot\|$ on $c_d$ block")
    ax_cd.set_xlabel("Newton step")
    ax_cd.set_ylabel(r"$\|g\|$")
    ax_cd.grid(True, alpha=0.3)
    if log_y:
        ax_cd.set_yscale("symlog", linthresh=1e-8)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {save_path.resolve()}")


def _build_problem_setup(
    cfg: OptConfig,
    *,
    num_agents: int,
    waypoint_lists: list[torch.Tensor] | None = None,
    p_stars: list[torch.Tensor] | None = None,
) -> tuple[np.ndarray, list[torch.Tensor], list[AgentSplineSpec], vh.AnalyticSDF | None]:
    init, agent_specs = make_initial_params(
        num_agents, cfg, waypoint_lists=waypoint_lists
    )
    x0 = pack_flats(init).detach().cpu().numpy()
    if p_stars is None:
        offsets = [(0.40, 0.35), (0.35, -0.45)]
        while len(offsets) < num_agents:
            offsets.append((0.0, 0.0))
        p_stars = _targets_from_init(init, agent_specs, offsets[:num_agents])
    use_wall = "wall" in cfg.losses
    if not use_wall:
        return x0, p_stars, agent_specs, None
    if cfg.wall_sdf == "grid":
        if not cfg.map_path:
            raise ValueError("--map is required when --wall-sdf grid and losses include wall")
        occ = gsdf.load_occ_map(cfg.map_path)
        sdf: vh.AnalyticSDF = gsdf.build_grid_sdf(occ, world_size=cfg.world_size)
    else:
        sdf = vh.HalfPlaneSDF(wall_x=cfg.wall_x)
    return x0, p_stars, agent_specs, sdf


def optimize_spline(
    cfg: OptConfig,
    *,
    num_agents: int,
    waypoint_lists: list[torch.Tensor] | None = None,
    p_stars: list[torch.Tensor] | None = None,
) -> tuple[np.ndarray, SplineTrajProblem, dict]:
    """Build problem from cfg, run Newton optimization, return x_opt and diagnostics."""
    cfg = replace(cfg, num_agents=num_agents)
    x0, p_stars_built, agent_specs, sdf = _build_problem_setup(
        cfg,
        num_agents=num_agents,
        waypoint_lists=waypoint_lists,
        p_stars=p_stars,
    )
    problem = SplineTrajProblem(cfg, p_stars_built, agent_specs, sdf=sdf)
    x_opt, result, elapsed = opt_spline(cfg, x0, problem)
    return x_opt, problem, {
        "result": result,
        "elapsed": elapsed,
        "x0": x0,
        "agent_specs": agent_specs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Spline reparam trajectory optimization (polysolve Newton)")
    parser.add_argument("--agents", type=int, default=2, choices=(1, 2))
    parser.add_argument("--duration", type=float, default=2.5)
    parser.add_argument(
        "--losses",
        nargs="+",
        choices=ENERGY_OBJECTIVES,
        default=None,
        metavar="LOSS",
        help=f"Energy terms (default: all). Choices: {', '.join(ENERGY_OBJECTIVES)}",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        metavar="W",
        help="Weight per loss, same order/length as --losses (default: 1.0 each)",
    )
    parser.add_argument("--out-dir", default="opt_spline_by_energy", help="PNG output root directory")
    parser.add_argument("--n-plot", type=int, default=200, help="Dense samples for trajectory plots")
    parser.add_argument("--max-outer", type=int, default=5)
    parser.add_argument("--newton-iters", type=int, default=100, help="Newton iters on final outer step")
    parser.add_argument(
        "--no-fix-start",
        action="store_true",
        help="Allow c_g[0] and c_d[0] to move (p(0) not pinned)",
    )
    parser.add_argument("--autograd", action="store_true", help="Use autograd grad/Hess (default: analytical)")
    parser.add_argument(
        "--init",
        choices=("uniform", "waypoints"),
        default="uniform",
        help="uniform: demo polylines; waypoints: A* per agent",
    )
    parser.add_argument("--k", type=int, default=2, help="B-spline order")
    parser.add_argument("--n-spatial-spans", type=int, default=4, help="Uniform init: spatial spans")
    parser.add_argument(
        "--n-temporal-spans",
        type=int,
        default=None,
        help="Temporal spans (c_d size); waypoints default: match spatial spans per agent",
    )
    parser.add_argument(
        "--spans-per-segment",
        type=int,
        default=4,
        help="Waypoint init: spans per A* segment",
    )
    parser.add_argument("--init-x-min", type=float, default=0.4, help="Require init p(0).x > this")
    parser.add_argument("--vel-target", type=float, default=1.0, help="E_vel target ||p_dot||")
    parser.add_argument(
        "--wall-sdf",
        choices=("halfplane", "grid"),
        default="halfplane",
        help="Wall SDF: halfplane (demo) or grid (C² map SDF, requires --map)",
    )
    parser.add_argument("--map", dest="map_path", default=None, help="Occupancy map.txt for --wall-sdf grid")
    parser.add_argument("--world-size", type=float, default=30.0, help="Map extent for grid SDF")
    parser.add_argument(
        "--temporal-reparam",
        choices=("linear", "constant", "spline"),
        default="spline",
        help="Temporal reparam: linear x(t)=t/T, constant x(t)=0, or B-spline x(t) (optimize c_d)",
    )
    args = parser.parse_args()

    losses = tuple(args.losses) if args.losses is not None else ENERGY_OBJECTIVES
    if args.weights is not None and len(args.weights) != len(losses):
        parser.error(f"--weights length {len(args.weights)} != --losses length {len(losses)}")
    weights = tuple(float(w) for w in args.weights) if args.weights is not None else tuple(1.0 for _ in losses)
    num_agents = max(args.agents, 2 if {"coll", "attr"} & set(losses) else 1)

    torch.set_default_dtype(torch.float64)
    cfg = OptConfig(
        duration=args.duration,
        losses=losses,
        weights=weights,
        num_agents=num_agents,
        max_outer=args.max_outer,
        newton_iters_final=args.newton_iters,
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

    if set(losses) == set(ENERGY_OBJECTIVES):
        out_dir = Path(args.out_dir) / "combined"
    elif len(losses) == 1:
        out_dir = Path(args.out_dir) / f"E_{losses[0]}"
    else:
        out_dir = Path(args.out_dir) / f"E_{'+'.join(losses)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    w_desc = ", ".join(f"{n}={w:g}" for n, w in zip(losses, weights))
    x0, p_stars, agent_specs, sdf = _build_problem_setup(cfg, num_agents=num_agents)
    problem = SplineTrajProblem(cfg, p_stars, agent_specs, sdf=sdf)

    label = "+".join(losses)
    sp_desc = ", ".join(
        f"A{k} n_cg={s.n_cg} ({n_cp2n_spans(*s.spatial_kn)} spans)"
        for k, s in enumerate(agent_specs)
    )
    s0 = agent_specs[0]
    if cfg.temporal_reparam == "linear":
        tr_desc = "linear x(t)=t/T"
    elif cfg.temporal_reparam == "constant":
        tr_desc = "constant x(t)=0"
    elif len(agent_specs) == 1:
        tr_desc = f"{n_cp2n_spans(*s0.temporal_kn)} spans, n_cd={s0.n_cd}"
    else:
        tr_desc = ", ".join(
            f"A{k} {n_cp2n_spans(*s.temporal_kn)} spans n_cd={s.n_cd}"
            for k, s in enumerate(agent_specs)
        )
    print(
        f"\n{'=' * 72}\nOptimize E_{label}  "
        f"(agents={num_agents}, init={cfg.init}, losses={losses}, weights=[{w_desc}], "
        f"k={cfg.k}, spatial [{sp_desc}], temporal {tr_desc}, DOF={x0.size}, "
        f"grad={'autograd' if cfg.use_autograd else 'analytical'})\n{'=' * 72}"
    )
    e_before = problem.value(x0)
    print(f"E before = {e_before:.6e}")
    breakdown = energy_breakdown(problem, x0)
    if len(breakdown) > 2:
        print(f"  breakdown: {breakdown}")
    x_opt, result, elapsed = opt_spline(cfg, x0, problem)
    e_after = problem.value(x_opt)
    print(f"E after  = {e_after:.6e}")
    breakdown = energy_breakdown(problem, x_opt)
    if len(breakdown) > 2:
        print(f"  breakdown: {breakdown}")
    if result is not None:
        print(f"  solver: iters={result.get('iterations')} gradNorm={result.get('gradNorm')}")

    plot_trajectory_overlay(
        problem, x0, x_opt,
        out_path=out_dir / "trajectories_overlay.png",
        n_plot=args.n_plot,
        e_before=e_before,
        e_after=e_after,
    )
    plot_loss_curves(problem, save_path=out_dir / "loss_curves.png", objective=label)


if __name__ == "__main__":
    main()
