import numpy as np
import torch
import torch.nn.functional as F
import polysolve
from opt_single import make_single_agent_problem

DEVICE = "cpu"
torch.set_default_dtype(torch.float64)
torch.set_default_device("cpu")

def d_triu(pos_tn):
    N = pos_tn.shape[1]
    tri_mask = torch.triu(torch.ones(N, N, dtype=torch.bool), diagonal=1)
    diff = pos_tn.unsqueeze(2) - pos_tn.unsqueeze(1)   # (T, N, N, 2)
    d = torch.norm(diff, dim=-1)
    m = tri_mask.unsqueeze(0).to(dtype=d.dtype)
    d_triu = d * m
    return d_triu

def dist_close(pos_tn, thres):
    # pt shape: t, n, 2
    # return shape: t_pruned, n_pruned

    # broadphase pruning, no grad!
    # with torch.no_grad():
    N = pos_tn.shape[1]
    tri_mask = torch.triu(torch.ones(N, N, dtype=torch.bool), diagonal=1)
    diff = pos_tn.unsqueeze(2) - pos_tn.unsqueeze(1)   # (T, N, N, 2)
    d = torch.norm(diff, dim=-1)               # (T, N, N)
    close = (d < thres) & tri_mask.unsqueeze(0)
    t_idx, i_idx, j_idx = torch.where(close)
    
    return t_idx, i_idx, j_idx

class MultiAgentBezierTrajectoryProblem(polysolve.Problem):
    def __init__(self, problems, cfg, opt_time, attract=None):
        super().__init__()
        self.probs = list(problems)
        self.cfg = cfg
        self.device = torch.device(DEVICE)

        self.slices, offset = [], 0
        for p in self.probs:
            n = p.n_vars
            self.slices.append((offset, offset + n))
            offset += n
        self.total_vars = offset

        self.agent_r = float(cfg.agent_r)
        self.d_mutual = float(cfg.d_mutual)
        self.d_attract = float(cfg.d_attract)
        self.smooth_hinge_beta = float(cfg.smooth_hinge_beta)

        self.opt_time = opt_time
        
        self.attract = attract  # [([agent1,agent2,agent3], [t0,t1])]

        weights = cfg.weights
        self.w_collision = weights[0]
        # self.w_length = weights[1]
        # self.w_accel = weights[2]
        # self.w_slope = weights[3]
        self.w_attract = weights[4]
        self.w_position = weights[5]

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

    def post_step(self, iter_num, solver_info, x, grad):
        param = torch.from_numpy(x).to(self.device, dtype=torch.float64).requires_grad_(False)
        self._compute_loss(param,True)
        self.loss_history["grad_norm"].append(np.linalg.norm(grad))

    def eval_pos(self, param, t0, t1, fps):
        if isinstance(param, np.ndarray):
            param = torch.from_numpy(param).to(self.device, dtype=torch.float64)
        positions = []
        t_eval = torch.linspace(t0, t1, int((t1-t0) * fps + 1))

        for i, prob in enumerate(self.probs):
            s, e = self.slices[i]
            p_flat = param[s:e]
            xy_flat, u_flat = prob._split_param(p_flat)
            c = prob.unpacker.unpack(xy_flat)
            prob.traj.set_u_param(u_flat)
            pos = prob.traj.evaluate_batch(c, t_eval).reshape(-1, 2)
            positions.append(pos)
        positions_tn = torch.stack(positions, dim=1)  # (T, N, 2)
        return positions_tn


    def eval_vel(self, param, t0, t1, fps):
        if isinstance(param, np.ndarray):
            param = torch.from_numpy(param).to(self.device, dtype=torch.float64)
        positions = []
        t_eval = torch.linspace(t0, t1, int((t1-t0) * fps + 1))

        for i, prob in enumerate(self.probs):
            s, e = self.slices[i]
            p_flat = param[s:e]
            xy_flat, u_flat = prob._split_param(p_flat)
            c = prob.unpacker.unpack(xy_flat)
            prob.traj.set_u_param(u_flat)
            pos = prob.traj.evaluate_deriv(c, t_eval).reshape(-1, 2)
            positions.append(pos)
        positions_tn = torch.stack(positions, dim=1)  # (T, N, 2)
        return positions_tn

    # ---------- internals ----------
    
    def _compute_loss(self, param, poststep=False):
        single_total = 0.0

        positions = []
        t_eval = torch.linspace(0, self.opt_time, int(self.opt_time * self.cfg.loss_fps + 1))

        for i, prob in enumerate(self.probs):
            s, e = self.slices[i]
            p_flat = param[s:e]

            single_loss = prob._compute_loss(p_flat, poststep=poststep)
            single_total = single_total + single_loss

            xy_flat, u_flat = prob._split_param(p_flat)
            c = prob.unpacker.unpack(xy_flat)
            prob.traj.set_u_param(u_flat)
            pos = prob.traj.evaluate_batch(c, t_eval).reshape(-1, 2)
            positions.append(pos)

        single_avg = single_total / len(self.probs)
        
        positions_tn = torch.stack(positions, dim=1)  # (T, N, 2)

        # mutual collision
        mutual_loss = self._collision_loss(positions_tn) * self.w_collision

        # attraction
        attract_loss = positions_tn.sum() * 0.0
        for ev in self.attract:
            agents = ev[0]
            t_range = ev[1]
            full = self.eval_pos(param, float(t_range[0]), float(t_range[1]),
                                 self.cfg.loss_fps)
            pos_tn = full[:, agents, :]
            attract_loss += self._attraction_loss(pos_tn)
        attract_loss = attract_loss * self.w_attract

        total = single_avg + mutual_loss + attract_loss

        if not poststep:
            if not getattr(self, "_printed_f0", False):
                print(f"[debug f0] single_avg={float(single_avg):.4e}  "
                      f"mutual={float(mutual_loss):.4e}  "
                      f"attract={float(attract_loss):.4e}  "
                      f"total={float(total):.4e}")
                self._printed_f0 = True
            return total

        self.loss_history['total'].append(float(total.item()))
        self.loss_history['single'].append(float(single_avg.item()))
        self.loss_history['mutual'].append(float(mutual_loss.item()))
        self.loss_history['attract'].append(float(attract_loss.item()))
        # self.loss_history['position'].append(float(position_loss.item()))

        return total

    def _collision_loss(self, pos_tn):
        # pt shape: t,n,2  
        zero = pos_tn.sum() * 0.0
        if pos_tn.shape[1] < 2:
            return zero

        thres = self.d_mutual + 2 * self.agent_r
        with torch.no_grad():
            t_idx, i_idx, j_idx = dist_close(pos_tn, thres)

        p_i = pos_tn[t_idx, i_idx]
        p_j = pos_tn[t_idx, j_idx]
        d_pruned = torch.norm(p_i - p_j, dim=-1) + 1e-8  # (T_pruned, N_pruned)

        if d_pruned.numel() == 0:
            return pos_tn.sum() * 0.0  # graph-connected zero. TODO: why sum?

        thres = self.d_mutual + 2 * self.agent_r
        b = self.smooth_hinge_beta
        deficit = F.softplus(b * (thres - d_pruned)) / b
        return zero + (deficit ** 2).sum() / float(pos_tn.shape[0])  # TODO: correct?

    def _attraction_loss(self, pos_tn):
        zero = pos_tn.sum() * 0.0
        d = d_triu(pos_tn)
        thres = self.d_attract + 2 * self.agent_r
        b = self.smooth_hinge_beta
        excess = F.softplus(b * (d - thres)) / b
        return zero + (excess ** 2).mean()  # TODO: mean vs sum/shape0?


def optimize_multi(gridnp, sdf, cfg, opt_time, starts, ends, p1=None, attract=None):
    # attract: [([1,2,3],[t0,t1])]
    # opt time should be integer, in seconcds
    all_params = []
    problems_list  = []

    n = len(starts)
    # from sdf_utils import sdf_interpolation_numpy
    # pts = np.asarray(list(starts) + list(ends), dtype=np.float64).reshape(-1, 2)
    # sdf_vals = sdf_interpolation_numpy(sdf, pts)
    # for i in range(n):
    #     ds, de = float(sdf_vals[i]), float(sdf_vals[n + i])
    #     ms = "  IN-WALL" if ds <= 0 else (" tight" if ds < cfg.d_wall else "")
    #     me = "  IN-WALL" if de <= 0 else (" tight" if de < cfg.d_wall else "")
    #     print(f"[feas] agent{i} start={starts[i]} sdf={ds:+.3f}{ms}  end={ends[i]} sdf={de:+.3f}{me}")
    for i in range(n):
        status_seq = torch.ones(int(round(opt_time)), dtype=torch.float64)
        p1_i = None if p1 is None else p1[i]
        prob, p, wps = make_single_agent_problem(
            gridnp, sdf, cfg, start=starts[i], end=ends[i],
            status_seq=status_seq, p_second=p1_i
            )
        all_params.append(p)
        problems_list.append(prob)

    param_init_flat_np = np.concatenate([p.flatten() for p in all_params]).astype(np.float64)
    multi = MultiAgentBezierTrajectoryProblem(
        problems=problems_list,
        cfg=cfg,
        opt_time=opt_time,
        attract=attract
    )

    param_opt = None
    try:
        param_opt, _ = polysolve.minimize(
            multi, param_init_flat_np,
            {
                "solver": "L-BFGS",
                "max_iterations": cfg.max_iter,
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

    if param_opt is None:
        print("[optimize_multi] fallback to initial params")
        param_opt = param_init_flat_np

    return param_opt, multi


if __name__ == "__main__":
    pass
    # RUN_OPTIMIZE = True
    # AGENTS_JSON = './files/agents.json'      # set to None for the 2-agent demo
    # SOCIAL_JSON = './files/social.json'      # set to None to disable social attract
    # POSITION_JSON = './files/position.json'  # set to None to disable position anchor
    # EXPORT = False
    # ANIM_SAVE_MP4 = './files/multi_agent_pos.mp4'
    # DEVICE = "cpu" # torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # # Single source of truth for every algorithmic hyperparameter.
    # # Loaded from JSON; override individual fields by mutating `cfg` here.
    # CONFIG_JSON = './files/trajopt_config.json'
    # cfg = TrajOptConfig.from_json(CONFIG_JSON)
    # # weights: [mutual_collision, length, acceleration, u_slope,
    # #          social_attract, position_attract]
    # cfg.weights = [100.0, 0.9, 0.0, 10.0, 1.0, 1.0]

    # ####
    # gridnp, gridnp_binary = utils.readfile('./files/museum2_map1.txt')
    # sdf = build_vertex_sdf(gridnp_binary)

    # all_params = []
    # json_path = AGENTS_JSON
    # with open(json_path, 'r') as f:
    #     payload = json.load(f)

    # problems_list, waypoints_list, radii_list = [], [], []
    # for i, a in enumerate(payload['agents']):
    #     s = tuple(a['start'])
    #     e = tuple(a['end'])
    #     status_seq = torch.tensor(a['status_seq'], dtype=torch.float64, device=DEVICE)
    #     prob, p, wps = make_single_agent_problem(
    #         gridnp, sdf, start=s, end=e,
    #         status_seq=status_seq, cfg=cfg, device=DEVICE,
    #     )
    #     all_params.append(p)
    #     problems_list.append(prob)
    #     waypoints_list.append(wps)
    #     radii_list.append(float(payload['radii'][i]))
    # print(f"Loaded {len(problems_list)} agents from {json_path}")

    # nsec = len(status_seq) * cfg.frame_dt
    # print("nsec:", nsec)
    # t_eval = torch.linspace(
    #     0, nsec, int(nsec * cfg.per_sec_samples + 1), device=DEVICE,
    # )

    # # --- IO boundary: parse social events JSON into a packed numeric tuple ---
    # social_events = None
    # if SOCIAL_JSON is not None:
    #     with open(SOCIAL_JSON, 'r') as f:
    #         social_payload = json.load(f)
    #     social_events = social_payload.get('events', [])
    #     attract = expand_social_events(
    #         social_events,
    #         t_samples_per_range=cfg.t_samples_per_range,
    #     )
    #     print(f"Loaded {len(social_events)} social events "
    #           f"-> {attract[0].numel()} pair-time samples.")
    # else:
    #     attract = None

    # # --- IO boundary: parse position-anchor events JSON ---
    # position_events = None
    # position = None
    # if POSITION_JSON is not None:
    #     try:
    #         with open(POSITION_JSON, 'r') as f:
    #             position_payload = json.load(f)
    #         position_events = position_payload.get('events', [])
    #         position = expand_position_events(
    #             position_events,
    #             t_samples_per_range=cfg.t_samples_per_range,
    #         )
    #         print(f"Loaded {len(position_events)} position events "
    #               f"-> {position[0].numel()} agent-time samples.")
    #     except FileNotFoundError:
    #         print(f"{POSITION_JSON} not found -- skipping position attraction.")

    # multi = MultiAgentBezierTrajectoryProblem(
    #     problems=problems_list,
    #     radii=radii_list,
    #     t_eval=t_eval,
    #     cfg=cfg,
    #     attract=attract,
    #     position=position,
    #     device=DEVICE,
    # )

    # print("Total vars:", multi.total_vars)

    # param_init_flat_np = np.concatenate([p.flatten() for p in all_params]).astype(np.float64)

    # start_time = time.time()

    # x_opt = None
    # opt_error = None
    # if RUN_OPTIMIZE:
    #     try:
    #         x_opt, _ = polysolve.minimize(
    #             multi, param_init_flat_np,
    #             {
    #                 "solver": "L-BFGS",
    #                 "max_iterations": 300,
    #                 # "newton_decrement_tol": 1e-4,
    #                 "grad_norm_tol": 1e-4,
    #                 # "advanced": {
    #                 #     "gradient_fd_eps": 1e-2,
    #                 # },
    #                 "allow_out_of_iterations": True,
    #                 "advanced":
    #                 {"f_delta_tol":1e-5}
    #             },
    #             {},
    #             log_level=polysolve.LogLevel.debug,
    #         )
    #     except (Exception, KeyboardInterrupt) as e:
    #         import traceback
    #         opt_error = e
    #         print("\n[optimization aborted]", type(e).__name__, ":", e)
    #         traceback.print_exc()
    #         print(f"collected {len(multi.loss_history['total'])} forward "
    #               f"evaluations before the abort -- still plotting.")
    # else:
    #     print("RUN_OPTIMIZE=False -- plotting initial trajectories only.")

    # end_time = time.time()
    # print(end_time - start_time, "seconds")

    # if EXPORT:
    #     export_src = x_opt if x_opt is not None else param_init_flat_np
    #     utils.export_trajectory_csv(
    #         multi, export_src, nsec=nsec,
    #         per_sec_samples=cfg.export_fps,
    #         csv_path='./files/trajectory.csv',
    #         device=DEVICE,
    #     )
    #     print("Exported trajectory to ./files/trajectory.csv")

    # utils.plot_loss_curves(multi, show=False)
    # utils.plot_multi_agent(
    #     multi, waypoints_list, sdf, radii_list,
    #     param_init_flat_np, x_opt=x_opt, nsec=nsec,
    #     anim_interval=cfg.anim_interval_ms,
    #     social_events=social_events,
    #     position_events=position_events,
    #     anim_save_path=ANIM_SAVE_MP4,
    # )

    # if opt_error is not None:
    #     raise opt_error
