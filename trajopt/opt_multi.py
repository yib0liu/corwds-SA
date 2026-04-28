from itertools import combinations
from turtle import end_fill

import numpy as np
import torch
import torch.nn.functional as F
import polysolve
import json
import time
from sdf_utils import build_vertex_sdf
from config import TrajOptConfig
import utils
from opt_single import make_single_agent_problem

torch.set_default_dtype(torch.float64)

def expand_social_events(events, t_samples_per_range=5):
    """IO-boundary parser: turn a list of high-level "social events" into
    a single packed `(attract_i, attract_j, attract_t)` tuple of three
    parallel 1D tensors that the Problem can consume without knowing
    anything about JSON / keys / ranges / groupings.

    Each event is a dict with:
        "agents":  list[int]   -- 2 or more agent indices that should be
                                  physically close at the specified time(s);
                                  groups are expanded to all C(n,2) pairs.
        timing (exactly one of):
            "t":        float              -- a single physical time (seconds)
            "t_range":  [float, float]     -- inclusive start/end in seconds;
                                              sampled at `t_samples_per_range`
                                              evenly-spaced points

    Returns a 3-tuple `(attract_i, attract_j, attract_t)`:
        attract_i (LongTensor, shape (K,)): first agent index of each sample
        attract_j (LongTensor, shape (K,)): second agent index (order does
                                            not matter for distance hinge)
        attract_t (FloatTensor, shape (K,)): physical time of each sample
        K = sum over events of (n_times * n_pairs_in_group).
    """
    i_list, j_list, t_list = [], [], []
    for ev in events:
        agents = [int(a) for a in ev['agents']]
        if len(agents) < 2:
            raise ValueError(f"social event needs >=2 agents, got {agents}")

        if 't' in ev and 't_range' in ev:
            raise ValueError(f"event has both 't' and 't_range': {ev}")
        if 't' in ev:
            times = [float(ev['t'])]
        elif 't_range' in ev:
            t0, t1 = ev['t_range']
            times = list(np.linspace(float(t0), float(t1),
                                     int(t_samples_per_range)))
        else:
            raise KeyError(f"social event needs 't' or 't_range': {ev}")

        for t in times:
            for a, b in combinations(agents, 2):
                i_list.append(a)
                j_list.append(b)
                t_list.append(t)

    return (
        torch.tensor(i_list, dtype=torch.long),
        torch.tensor(j_list, dtype=torch.long),
        torch.tensor(t_list, dtype=torch.float64),
    )


def expand_position_events(events, t_samples_per_range=5):
    """IO-boundary parser for "position-anchor" events.

    Same idea as `expand_social_events`, but each event constrains a
    single agent to be near a FIXED 2D point (instead of near another
    agent). Use this for "agent X must be at painting Y at time t".

    Each event dict must contain:
        "agent":   int           -- single agent index.
        "p":       [float, float]-- target point in world coords.
        timing (exactly one of):
            "t":       float
            "t_range": [float, float]   -- sampled at `t_samples_per_range`.

    Returns a 3-tuple `(pos_agent, pos_xy, pos_t)`:
        pos_agent (LongTensor, shape (K,))      : agent index per sample
        pos_xy    (FloatTensor, shape (K, 2))   : fixed target xy per sample
        pos_t     (FloatTensor, shape (K,))     : physical time per sample
    """
    a_list: list[int] = []
    p_list: list[tuple[float, float]] = []
    t_list: list[float] = []
    for ev in events:
        if 'agent' not in ev:
            raise KeyError(f"position event needs 'agent': {ev}")
        if 'p' not in ev:
            raise KeyError(f"position event needs 'p' (xy point): {ev}")
        agent = int(ev['agent'])
        p_raw = ev['p']
        if not (isinstance(p_raw, (list, tuple)) and len(p_raw) >= 2):
            raise ValueError(f"position event 'p' must be [x, y]: {ev}")
        p_xy = (float(p_raw[0]), float(p_raw[1]))

        if 't' in ev and 't_range' in ev:
            raise ValueError(f"event has both 't' and 't_range': {ev}")
        if 't' in ev:
            times = [float(ev['t'])]
        elif 't_range' in ev:
            t0, t1 = ev['t_range']
            times = list(np.linspace(float(t0), float(t1),
                                     int(t_samples_per_range)))
        else:
            raise KeyError(f"position event needs 't' or 't_range': {ev}")

        for t in times:
            a_list.append(agent)
            p_list.append(p_xy)
            t_list.append(t)

    return (
        torch.tensor(a_list, dtype=torch.long),
        torch.tensor(p_list, dtype=torch.float64).reshape(-1, 2),
        torch.tensor(t_list, dtype=torch.float64),
    )


class MultiAgentBezierTrajectoryProblem(polysolve.Problem):
    def __init__(self, problems, radii, t_eval, cfg,
                 attract=None, position=None, device='cpu'):
        """Args:
            problems: list[BezierTrajectoryProblem] -- one per agent.
            radii:    list[float] -- per-agent matching disk radii.
            t_eval:   shared physical times at which disk overlap is checked.
            cfg:      `TrajOptConfig` -- reads `d_mutual` (margin),
                `d_attract`, `d_position`, `smooth_hinge_beta`, `weights`.
            attract:  optional 3-tuple `(attract_i, attract_j, attract_t)`
                of parallel 1D tensors, length K. At physical time
                `attract_t[k]` agents `attract_i[k]` and `attract_j[k]`
                must be close. Pre-expanded by `expand_social_events`.
            position: optional 3-tuple `(pos_agent, pos_xy, pos_t)`. At
                physical time `pos_t[m]` agent `pos_agent[m]` must be
                near the FIXED point `pos_xy[m]` (a 2D world coord).
                Pre-expanded by `expand_position_events`.
            device:   torch device.
        """
        super().__init__()
        assert len(problems) == len(radii) and len(problems) >= 1
        self.probs = list(problems)
        self.cfg = cfg
        self.device = torch.device(device)
        self.margin = float(cfg.d_mutual)
        weights = cfg.weights
        self.w_collision = weights[0]
        self.w_attract = weights[4] if len(weights) > 4 else 0.0
        self.w_position = weights[5] if len(weights) > 5 else 0.0
        self.t_eval = t_eval.to(self.device)

        # Flat-vector layout over the concatenated per-agent params.
        self.slices, offset = [], 0
        for p in self.probs:
            n = p.n_vars
            self.slices.append((offset, offset + n))
            offset += n
        self.total_vars = offset

        # Constant pairwise-radius matrix and upper-triangular mask.
        N = len(self.probs)
        r = torch.tensor(list(radii), device=self.device, dtype=torch.float64)
        self._radii = r
        self._r_sum = r.unsqueeze(0) + r.unsqueeze(1)
        self._tri_mask = torch.triu(
            torch.ones(N, N, dtype=torch.bool, device=self.device), diagonal=1
        )

        # Social attraction pairs+times (pre-expanded, key-free).
        if attract is None:
            attract = (
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.float64),
            )
        attract_i, attract_j, attract_t = attract
        assert attract_i.shape == attract_j.shape == attract_t.shape, \
            "attract tuple's three tensors must have the same shape"
        self.attract_i = attract_i.to(device=self.device, dtype=torch.long)
        self.attract_j = attract_j.to(device=self.device, dtype=torch.long)
        self.attract_t = attract_t.to(device=self.device, dtype=torch.float64)
        self.d_attract = float(cfg.d_attract)
        self.smooth_hinge_beta = float(cfg.smooth_hinge_beta)

        # Position-anchor attraction (pre-expanded, key-free).
        if position is None:
            position = (
                torch.empty(0, dtype=torch.long),
                torch.empty((0, 2), dtype=torch.float64),
                torch.empty(0, dtype=torch.float64),
            )
        pos_agent, pos_xy, pos_t = position
        assert pos_agent.shape[0] == pos_xy.shape[0] == pos_t.shape[0], \
            "position tuple's three tensors must agree on length K"
        if pos_xy.numel() > 0 and pos_xy.shape[-1] != 2:
            raise ValueError("position pos_xy must have last dim == 2")
        self.pos_agent = pos_agent.to(device=self.device, dtype=torch.long)
        self.pos_xy = pos_xy.to(device=self.device, dtype=torch.float64).reshape(-1, 2)
        self.pos_t = pos_t.to(device=self.device, dtype=torch.float64)
        self.d_position = float(cfg.d_position)

        self.loss_history = {'total': [], 'single': [], 'mutual': [],
                             'attract': [], 'position': [], 'grad_norm': []}

    # ---------- polysolve API ----------

    def value(self, x_np):
        param = torch.from_numpy(x_np).to(self.device, dtype=torch.float64).requires_grad_(False)
        loss = self._compute_loss(param)
        return float(loss.item())

    def gradient(self, x_np):
        param = torch.from_numpy(x_np).to(self.device, dtype=torch.float64).requires_grad_(True)
        loss = self._compute_loss(param)
        loss.backward()
        return param.grad.cpu().numpy().flatten().astype(np.float64)

    # def is_step_valid(self, x0_np, x1_np):
    #     for i, prob in enumerate(self.probs):
    #         s, e = self.slices[i]
    #         if not prob.is_step_valid(x0_np[s:e], x1_np[s:e]):
    #             return False
    #     return True

    def max_step_size(self, x0_np, x1_np):
        alpha = 1.0
        for i, prob in enumerate(self.probs):
            s, e = self.slices[i]
            alpha_i = prob.max_step_size(x0_np[s:e], x1_np[s:e])
            alpha = min(alpha, float(alpha_i))
        return alpha

    # ---------- internals ----------

    def _compute_loss(self, param, poststep=False):
        """Sum of per-agent BezierTrajectoryProblem losses plus the multi-
        agent terms: mutual disk-collision, social attraction, and
        position-anchor attraction. Each agent's wall/length cost is
        computed by its own `_compute_loss`; we only add the pairwise /
        anchor terms here."""
        single_total = torch.zeros((), device=self.device)
        positions = []
        attract_positions = []
        position_positions = []
        have_attract = self.attract_t.numel() > 0 and self.w_attract != 0.0
        have_position = self.pos_t.numel() > 0 and self.w_position != 0.0

        for i, prob in enumerate(self.probs):
            s, e = self.slices[i]
            p_flat = param[s:e]                             # 1D per-agent slice
            single_loss = prob._compute_loss(p_flat, poststep=poststep)
            single_total = single_total + single_loss

            # `prob._compute_loss` has already called `set_u_param` and
            # unpacked its XY, so here we just reuse the flat split to get
            # positions for the mutual-collision term.
            xy_flat, u_flat = prob._split_param(p_flat)
            c = prob.unpacker.unpack(xy_flat)
            prob.traj.set_u_param(u_flat)
            x_t = prob.traj.evaluate_batch(c, self.t_eval).reshape(-1, 2)
            positions.append(x_t)

            if have_attract:
                x_att = prob.traj.evaluate_batch(
                    c, self.attract_t).reshape(-1, 2)
                attract_positions.append(x_att)

            if have_position:
                x_pos = prob.traj.evaluate_batch(
                    c, self.pos_t).reshape(-1, 2)
                position_positions.append(x_pos)

        positions_tn = torch.stack(positions, dim=1)  # (T, N, 2)
        mutual = self._mutual_collision(positions_tn) * self.w_collision

        if have_attract:
            att_pos_nk = torch.stack(attract_positions, dim=0)  # (N, K, 2)
            attract = self._social_attraction(att_pos_nk) * self.w_attract
        else:
            attract = positions_tn.sum() * 0.0                  # graph-connected zero

        if have_position:
            pos_pos_nm = torch.stack(position_positions, dim=0)  # (N, M, 2)
            position = self._position_attraction(pos_pos_nm) * self.w_position
        else:
            position = positions_tn.sum() * 0.0                 # graph-connected zero

        total = single_total / len(self.probs) + mutual + attract + position

        if not poststep:
            return total

        self.loss_history['total'].append(float(total.item()))
        self.loss_history['single'].append(float(single_total.item()))
        self.loss_history['mutual'].append(float(mutual.item()))
        self.loss_history['attract'].append(float(attract.item()))
        self.loss_history['position'].append(float(position.item()))

        it = len(self.loss_history['total'])
        parts = [f"[iter {it:04d}]"]
        parts.append(f"total={float(total.item()):.6f}")
        parts.append(f"single_sum={float(single_total.item()):.6f}")
        parts.append(f"mutual={float(mutual.item()):.6f}"
                     f" (w={self.w_collision})")
        parts.append(f"attract={float(attract.item()):.6f}"
                     f" (w={self.w_attract})")
        parts.append(f"position={float(position.item()):.6f}"
                     f" (w={self.w_position})")
        for i, prob in enumerate(self.probs):
            hist = prob.loss_history
            hull = hist['hull'][-1] if hist['hull'] else float('nan')
            length = hist['len'][-1] if hist['len'] else float('nan')
            slope = hist['slope'][-1] if hist['slope'] else float('nan')
            a_tot = hist['total'][-1] if hist['total'] else float('nan')
            parts.append(
                f"A{i}[hull={hull:.4f} len={length:.4f} "
                f"slope={slope:.4f} tot={a_tot:.4f}]"
            )
        # print(" ".join(parts))

        return total

    def post_step(self, iter_num, solver_info, x, grad):
        param = torch.from_numpy(x).to(self.device, dtype=torch.float64).requires_grad_(False)
        self._compute_loss(param,True)
        self.loss_history["grad_norm"].append(np.linalg.norm(grad))

    def _mutual_collision(self, positions_tn):
        """Smooth pairwise disk-collision cost with per-frame broadphase
        pruning. Returns a scalar tensor connected to `positions_tn`."""
        T, N, _ = positions_tn.shape
        # Always-connected zero so callers never see a detached scalar.
        zero = positions_tn.sum() * 0.0
        if N < 2:
            return zero

        with torch.no_grad():
            diff = positions_tn.unsqueeze(2) - positions_tn.unsqueeze(1)   # (T, N, N, 2)
            d = torch.norm(diff, dim=-1)                                   # (T, N, N)
            gap = d - self._r_sum.unsqueeze(0)
            close = (gap < self.margin) & self._tri_mask.unsqueeze(0)
            frame_idx, i_idx, j_idx = torch.where(close)

        if frame_idx.numel() == 0:
            return zero

        p_i = positions_tn[frame_idx, i_idx]
        p_j = positions_tn[frame_idx, j_idx]
        d_pairs = torch.norm(p_i - p_j, dim=-1) + 1e-8
        r_pairs = self._radii[i_idx] + self._radii[j_idx]
        gap_pairs = d_pairs - r_pairs

        b = self.smooth_hinge_beta
        deficit = F.softplus(b * (self.margin - gap_pairs)) / b
        # deficit = torch.clamp(self.margin - gap_pairs, min=0.0)
        return zero + (deficit ** 2).sum() / float(T)

    def _social_attraction(self, attract_pos_nk):
        """Squared-hinge attraction loss between pre-specified agent pairs
        at pre-specified physical times. No semantic knowledge of "events"
        or "groups" here -- the upstream `expand_social_events` already
        flattened those into the parallel 1D tensors
        (attract_i, attract_j, attract_t).

        attract_pos_nk : (N, K, 2)  -- agent `n`'s XY at time attract_t[k]

        For each sample k, let d_k = || p_{i_k, k} - p_{j_k, k} ||. We want
        d_k <= d_attract, so the hinge is

            L = mean_k [ max(0, d_k - d_attract) ** 2 ]

        Distances below `d_attract` contribute zero gradient (collision is
        handled by the separate mutual-collision hinge above).
        """
        K = self.attract_t.shape[0]
        zero = attract_pos_nk.sum() * 0.0
        if K == 0:
            return zero

        idx = torch.arange(K, device=attract_pos_nk.device)
        p_i = attract_pos_nk[self.attract_i, idx]          # (K, 2)
        p_j = attract_pos_nk[self.attract_j, idx]          # (K, 2)
        d = torch.norm(p_i - p_j, dim=-1) + 1e-8
        
        b = self.smooth_hinge_beta
        excess = F.softplus(b * (d - self.d_attract)) / b
        # excess = torch.clamp(d - self.d_attract, min=0.0)
        return zero + (excess ** 2).mean()

    def _position_attraction(self, position_pos_nm):
        """Squared-hinge attraction between an agent and a FIXED 2D point.

        Symmetric counterpart to `_social_attraction`. The upstream
        `expand_position_events` already flattened the JSON events into
        the parallel 1D tensors (pos_agent, pos_xy, pos_t).

        position_pos_nm : (N, M, 2)  -- agent `n`'s XY at time pos_t[m]

        For each sample m, let d_m = || p_{a_m, m} - pos_xy[m] ||. We want
        d_m <= d_position, so the hinge is

            L = mean_m [ max(0, d_m - d_position) ** 2 ]
        """
        M = self.pos_t.shape[0]
        zero = position_pos_nm.sum() * 0.0
        if M == 0:
            return zero

        idx = torch.arange(M, device=position_pos_nm.device)
        p_a = position_pos_nm[self.pos_agent, idx]   # (M, 2)
        d = torch.norm(p_a - self.pos_xy, dim=-1) + 1e-8

        b = self.smooth_hinge_beta
        excess = F.softplus(b * (d - self.d_position)) / b
        return zero + (excess ** 2).mean()


def optimize_multi(gridnp, sdf, payload, social_payload=None,
                   position_payload=None, p_seconds=None,
                   cfg=None, DEVICE="cpu"):
    """Run a joint multi-agent Bezier trajectory optimization.

    `p_seconds` (optional): list of length `len(payload['agents'])`. If
    given, `p_seconds[i]` is either None or a length-2 world point that
    clamps P1 of agent i's first Bezier segment, fixing the start
    tangent direction (geometric C1 continuity with a previous segment).
    """
    if cfg==None:
        cfg = TrajOptConfig(
            # weights: [mutual_collision, length, acceleration, u_slope,
            #          social_attract, position_attract]
            weights=[100.0, 0.9, 0.0, 10.0, 1.0, 1.0],
        )

    all_params = []

    problems_list, waypoints_list, radii_list = [], [], []
    n_agents = len(payload['agents'])
    if p_seconds is not None and len(p_seconds) != n_agents:
        raise ValueError(
            f"p_seconds has length {len(p_seconds)} but payload has "
            f"{n_agents} agents"
        )
    for i, a in enumerate(payload['agents']):
        s = tuple(a['start'])
        e = tuple(a['end'])
        status_seq = torch.tensor(a['status_seq'], dtype=torch.float64, device=DEVICE)
        p_second_i = None if p_seconds is None else p_seconds[i]
        prob, p, wps = make_single_agent_problem(
            gridnp, sdf, start_xy=s, end_xy=e,
            status_seq=status_seq, cfg=cfg, device=DEVICE,
            p_second=p_second_i,
        )
        all_params.append(p)
        problems_list.append(prob)
        waypoints_list.append(wps)
        radii_list.append(float(payload['radii'][i]))


    # --- IO boundary: parse social events JSON into a packed numeric tuple ---
    social_events = None
    if social_payload is not None:
        social_events = social_payload.get('events', [])
        attract = expand_social_events(
            social_events,
            t_samples_per_range=cfg.t_samples_per_range,
        )
    else:
        attract = None

    # --- IO boundary: parse position-anchor events JSON ---
    position_events = None
    position = None
    if position_payload is not None:
        position_events = position_payload.get('events', [])
        position = expand_position_events(
            position_events,
            t_samples_per_range=cfg.t_samples_per_range,
        )

    nsec = len(status_seq) * cfg.frame_dt
    t_eval = torch.linspace(
        0, nsec, int(nsec * cfg.per_sec_samples + 1), device=DEVICE,
    )

    multi = MultiAgentBezierTrajectoryProblem(
        problems=problems_list,
        radii=radii_list,
        t_eval=t_eval,
        cfg=cfg,
        attract=attract,
        position=position,
        device=DEVICE,
    )

    param_init_flat_np = np.concatenate([p.flatten() for p in all_params]).astype(np.float64)

    x_opt = None
    try:
        x_opt, _ = polysolve.minimize(
            multi, param_init_flat_np,
            {
                "solver": "L-BFGS",
                "max_iterations": 10,
                # "newton_decrement_tol": 1e-4,
                "grad_norm_tol": 1e-4,
                # "advanced": {
                #     "gradient_fd_eps": 1e-2,
                # },
                "allow_out_of_iterations": True,
                "advanced":
                {"f_delta_tol":1e-5}
            },
            {},
            log_level=polysolve.LogLevel.debug,
        )
    except (Exception, KeyboardInterrupt) as e:
        import traceback
        opt_error = e
        print("\n[optimization aborted]", type(e).__name__, ":", e)
        traceback.print_exc()
        print(f"collected {len(multi.loss_history['total'])} forward "
                f"evaluations before the abort -- still plotting.")
    
    return x_opt, multi


if __name__ == "__main__":
    RUN_OPTIMIZE = True
    AGENTS_JSON = './files/agents.json'      # set to None for the 2-agent demo
    SOCIAL_JSON = './files/social.json'      # set to None to disable social attract
    POSITION_JSON = './files/position.json'  # set to None to disable position anchor
    EXPORT = False
    ANIM_SAVE_MP4 = './files/multi_agent_pos.mp4'
    DEVICE = "cpu" # torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Single source of truth for every algorithmic hyperparameter.
    # Override any field by passing it explicitly here.
    cfg = TrajOptConfig(
        # weights: [mutual_collision, length, acceleration, u_slope,
        #          social_attract, position_attract]
        weights=[100.0, 0.9, 0.0, 10.0, 1.0, 1.0],
    )

    ####
    gridnp, gridnp_binary = utils.readfile('./files/museum2_map1.txt')
    sdf = build_vertex_sdf(gridnp_binary)

    all_params = []
    json_path = AGENTS_JSON
    with open(json_path, 'r') as f:
        payload = json.load(f)

    problems_list, waypoints_list, radii_list = [], [], []
    for i, a in enumerate(payload['agents']):
        s = tuple(a['start'])
        e = tuple(a['end'])
        status_seq = torch.tensor(a['status_seq'], dtype=torch.float64, device=DEVICE)
        prob, p, wps = make_single_agent_problem(
            gridnp, sdf, start_xy=s, end_xy=e,
            status_seq=status_seq, cfg=cfg, device=DEVICE,
        )
        all_params.append(p)
        problems_list.append(prob)
        waypoints_list.append(wps)
        radii_list.append(float(payload['radii'][i]))
    print(f"Loaded {len(problems_list)} agents from {json_path}")

    nsec = len(status_seq) * cfg.frame_dt
    print("nsec:", nsec)
    t_eval = torch.linspace(
        0, nsec, int(nsec * cfg.per_sec_samples + 1), device=DEVICE,
    )

    # --- IO boundary: parse social events JSON into a packed numeric tuple ---
    social_events = None
    if SOCIAL_JSON is not None:
        with open(SOCIAL_JSON, 'r') as f:
            social_payload = json.load(f)
        social_events = social_payload.get('events', [])
        attract = expand_social_events(
            social_events,
            t_samples_per_range=cfg.t_samples_per_range,
        )
        print(f"Loaded {len(social_events)} social events "
              f"-> {attract[0].numel()} pair-time samples.")
    else:
        attract = None

    # --- IO boundary: parse position-anchor events JSON ---
    position_events = None
    position = None
    if POSITION_JSON is not None:
        try:
            with open(POSITION_JSON, 'r') as f:
                position_payload = json.load(f)
            position_events = position_payload.get('events', [])
            position = expand_position_events(
                position_events,
                t_samples_per_range=cfg.t_samples_per_range,
            )
            print(f"Loaded {len(position_events)} position events "
                  f"-> {position[0].numel()} agent-time samples.")
        except FileNotFoundError:
            print(f"{POSITION_JSON} not found -- skipping position attraction.")

    multi = MultiAgentBezierTrajectoryProblem(
        problems=problems_list,
        radii=radii_list,
        t_eval=t_eval,
        cfg=cfg,
        attract=attract,
        position=position,
        device=DEVICE,
    )

    print("Total vars:", multi.total_vars)

    param_init_flat_np = np.concatenate([p.flatten() for p in all_params]).astype(np.float64)

    start_time = time.time()

    x_opt = None
    opt_error = None
    if RUN_OPTIMIZE:
        try:
            x_opt, _ = polysolve.minimize(
                multi, param_init_flat_np,
                {
                    "solver": "L-BFGS",
                    "max_iterations": 300,
                    # "newton_decrement_tol": 1e-4,
                    "grad_norm_tol": 1e-4,
                    # "advanced": {
                    #     "gradient_fd_eps": 1e-2,
                    # },
                    "allow_out_of_iterations": True,
                    "advanced":
                    {"f_delta_tol":1e-5}
                },
                {},
                log_level=polysolve.LogLevel.debug,
            )
        except (Exception, KeyboardInterrupt) as e:
            import traceback
            opt_error = e
            print("\n[optimization aborted]", type(e).__name__, ":", e)
            traceback.print_exc()
            print(f"collected {len(multi.loss_history['total'])} forward "
                  f"evaluations before the abort -- still plotting.")
    else:
        print("RUN_OPTIMIZE=False -- plotting initial trajectories only.")

    end_time = time.time()
    print(end_time - start_time, "seconds")

    if EXPORT:
        export_src = x_opt if x_opt is not None else param_init_flat_np
        utils.export_trajectory_csv(
            multi, export_src, nsec=nsec,
            per_sec_samples=cfg.export_fps,
            csv_path='./files/trajectory.csv',
            device=DEVICE,
        )
        print("Exported trajectory to ./files/trajectory.csv")

    utils.plot_loss_curves(multi, show=False)
    utils.plot_multi_agent(
        multi, waypoints_list, sdf, radii_list,
        param_init_flat_np, x_opt=x_opt, nsec=nsec,
        anim_interval=cfg.anim_interval_ms,
        social_events=social_events,
        position_events=position_events,
        anim_save_path=ANIM_SAVE_MP4,
    )

    if opt_error is not None:
        raise opt_error
