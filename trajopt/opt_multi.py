from itertools import combinations
from turtle import end_fill

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
import torch
import torch.nn.functional as F
import polysolve
import json
import time
from sdf_utils import build_vertex_sdf, sdf_interpolation_numpy

from utils import (
    readfile,
    clog,
    export_trajectory_csv,
    build_social_highlight_mask,
    save_matplotlib_animation,
)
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


class MultiAgentBezierTrajectoryProblem(polysolve.Problem):
    def __init__(self, problems, radii, t_eval, margin=0.5, weights=[0,0,0],
                 attract=None, d_attract=1.5, device='cpu'):
        """
        problems:  list[BezierTrajectoryProblem]  -- one per agent
        radii:     list[float]                    -- matching disk radii
        margin:    activation distance for the collision hinge
        t_eval:    shared physical times at which disk overlap is checked
        weights:   [mutual_collision, length, acceleration, u-slope, attract]

        Social attraction -- pure-numeric interface (no JSON / keys here):
            attract: optional 3-tuple (attract_i, attract_j, attract_t) of
                     parallel 1D tensors, all length K. At physical time
                     attract_t[k] the agents attract_i[k] and attract_j[k]
                     must be close. Already pre-expanded from any group /
                     time-range events upstream by `expand_social_events`.
            d_attract: target upper bound on pair distance (hinge threshold).
        """
        super().__init__()
        assert len(problems) == len(radii) and len(problems) >= 1
        self.probs = list(problems)
        self.device = torch.device(device)
        self.margin = float(margin)
        self.w_collision = weights[0]
        self.w_attract = weights[4] if len(weights) > 4 else 0.0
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
        self.d_attract = float(d_attract)

        self.loss_history = {'total': [], 'single': [], 'mutual': [],
                             'attract': [], 'grad_norm': []}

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
        """Sum of per-agent BezierTrajectoryProblem losses plus the two
        pairwise multi-agent terms: mutual disk-collision and social
        attraction. Each agent's wall/length cost is computed by its own
        `_compute_loss`; we only add the pairwise terms here."""
        single_total = torch.zeros((), device=self.device)
        positions = []
        attract_positions = []
        have_attract = self.attract_t.numel() > 0 and self.w_attract != 0.0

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

        positions_tn = torch.stack(positions, dim=1)  # (T, N, 2)
        mutual = self._mutual_collision(positions_tn) * self.w_collision

        if have_attract:
            att_pos_nk = torch.stack(attract_positions, dim=0)  # (N, K, 2)
            attract = self._social_attraction(att_pos_nk) * self.w_attract
        else:
            attract = positions_tn.sum() * 0.0                  # graph-connected zero

        total = single_total / len(self.probs) + mutual + attract

        if not poststep:
            return total

        self.loss_history['total'].append(float(total.item()))
        self.loss_history['single'].append(float(single_total.item()))
        self.loss_history['mutual'].append(float(mutual.item()))
        self.loss_history['attract'].append(float(attract.item()))

        it = len(self.loss_history['total'])
        parts = [f"[iter {it:04d}]"]
        parts.append(f"total={float(total.item()):.6f}")
        parts.append(f"single_sum={float(single_total.item()):.6f}")
        parts.append(f"mutual={float(mutual.item()):.6f}"
                     f" (w={self.w_collision})")
        parts.append(f"attract={float(attract.item()):.6f}"
                     f" (w={self.w_attract})")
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

        b=32.0
        deficit = F.softplus(b * (self.margin - gap_pairs)) / b
        # deficit = torch.clamp(self.margin - gap_pairs, min=0.0)
        # return zero + clog(gap_pairs, x0=self.margin).sum() / float(T)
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
        
        b=32.0
        excess = F.softplus(b * (d - self.d_attract)) / b
        # excess = torch.clamp(d - self.d_attract, min=0.0)
        return zero + (excess ** 2).mean()


def plot_multi_agent(multi, waypoints_list, sdf, radii,
                     param_init_flat_np, x_opt=None,
                     world_size=30.0, dense_res=100, show=True, nsec=15, anim_interval=100,
                     social_events=None, anim_save_path=None, anim_save_fps=None):
    probs = multi.probs
    device = multi.device
    N = len(probs)
    colors = plt.cm.tab10(np.linspace(0, 1, max(N, 3)))

    # --- Precompute per-agent curves (segment-shaped, like single) ---
    t_seg = torch.linspace(0, 1, 50, device=device).view(-1, 1)
    init_segs, opt_segs = [], ([] if x_opt is not None else None)
    c_inits, c_opts = [], ([] if x_opt is not None else None)
    with torch.no_grad():
        for i, prob in enumerate(probs):
            s, e = multi.slices[i]
            p_init = torch.from_numpy(
                np.asarray(param_init_flat_np[s:e], dtype=np.float64)
            ).to(device)
            xy_init, _ = prob._split_param(p_init)
            c_init = prob.unpacker.unpack(xy_init)
            init_segs.append(prob.traj.bezier.evaluate(c_init, t_seg).cpu().numpy())
            c_inits.append(c_init)
            if x_opt is not None:
                p_opt = torch.from_numpy(
                    np.asarray(x_opt[s:e], dtype=np.float64)
                ).to(device)
                xy_opt, _ = prob._split_param(p_opt)
                c_opt = prob.unpacker.unpack(xy_opt)
                opt_segs.append(prob.traj.bezier.evaluate(c_opt, t_seg).cpu().numpy())
                c_opts.append(c_opt)

    plt.figure(figsize=(12, 10))

    # --- SDF background (same recipe as plot_single_agent) ---
    xd = np.linspace(0, world_size, dense_res)
    yd = np.linspace(0, world_size, dense_res)
    Xd, Yd = np.meshgrid(xd, yd)
    Zd = sdf_interpolation_numpy(
        sdf, np.stack([Xd.ravel(), Yd.ravel()], axis=1), world_size,
    ).reshape(dense_res, dense_res)

    H_v, W_v = sdf.shape
    x_v = np.linspace(0, world_size, W_v)
    y_v = np.linspace(0, world_size, H_v)
    Xv, Yv = np.meshgrid(x_v, y_v)

    vmin, vmax = Zd.min(), Zd.max()
    if opt_segs is not None:
        all_opt = np.concatenate([s.reshape(-1, 2) for s in opt_segs], axis=0)
        opt_sdf = sdf_interpolation_numpy(sdf, all_opt, world_size)
        vmin = min(vmin, float(opt_sdf.min()))
        vmax = max(vmax, float(opt_sdf.max()))

    im = plt.pcolormesh(Xd, Yd, Zd, cmap='RdBu',
                        vmin=vmin, vmax=vmax, alpha=0.5, shading='auto')
    plt.colorbar(im, label='SDF Value (Dynamic Sync)')
    plt.scatter(Xv, Yv, c=sdf, cmap='RdBu',
                vmin=vmin, vmax=vmax, s=10, edgecolors='k', linewidths=0.1)
    plt.contour(Xd, Yd, Zd, levels=[0], colors='black', linewidths=1.5)
    plt.gca().set_aspect('equal')

    # --- Per-agent overlay ---
    for i, (prob, wps) in enumerate(zip(probs, waypoints_list)):
        col = colors[i]
        nseg_i = init_segs[i].shape[0]

        # plt.plot(wps[:, 0], wps[:, 1], 'x--', color=col, markersize=3,
        #          alpha=0.4, label=f'Agent {i} waypoints')
        # Bezier curves drawn per segment, matching single-agent style.
        for s_idx in range(nseg_i):
            plt.plot(init_segs[i][s_idx, :, 0], init_segs[i][s_idx, :, 1],
                     '--', color=col, alpha=0.5,
                     label=f'Agent {i} init' if s_idx == 0 else "")
            if opt_segs is not None:
                plt.plot(opt_segs[i][s_idx, :, 0], opt_segs[i][s_idx, :, 1],
                         '-', color=col, linewidth=2,
                         label=f'Agent {i} optimized' if s_idx == 0 else "")
        # Start (square) / end (star) markers from the waypoints.
        plt.scatter(wps[0, 0], wps[0, 1], marker='o', s=30, color=col,
                    edgecolors='k', linewidths=0.5)
        plt.scatter(wps[-1, 0], wps[-1, 1], marker='o', s=30, color=col,
                    edgecolors='k', linewidths=0.5)

        c_init_ = c_inits[i].reshape(-1, 2).cpu().numpy()
        plt.scatter(c_init_[:, 0], c_init_[:, 1], s=20, color=col,
                    marker='x', linewidths=1,
                    label=f'Agent {i} init ctrl')
        if c_opts is not None:
            c_opt_ = c_opts[i].reshape(-1, 2).cpu().numpy()
            plt.scatter(c_opt_[:, 0], c_opt_[:, 1], s=20, color=col,linewidths=1,
                        marker='o', label=f'Agent {i} opt ctrl')

    # --- Disk animation (multi-only feature) ---
    with torch.no_grad():
        n_anim_frames = max(2, int(round(nsec * 1000.0 / anim_interval)) + 1)
        t_anim = torch.linspace(0, nsec, n_anim_frames, device=device)

        agent_pos = []
        for i, prob in enumerate(probs):
            s, e = multi.slices[i]
            src = x_opt if x_opt is not None else param_init_flat_np
            p_use = torch.from_numpy(
                np.asarray(src[s:e], dtype=np.float64)
            ).to(device)
            xy_use, u_use = prob._split_param(p_use)
            c_use = prob.unpacker.unpack(xy_use)
            prob.traj.set_u_param(u_use)
            pts = prob.traj.evaluate_batch(c_use, t_anim).reshape(-1, 2).cpu().numpy()
            agent_pos.append(pts)

    ax = plt.gca()
    disks = []
    for i, r in enumerate(radii):
        c = mpatches.Circle(agent_pos[i][0], r, color=colors[i],
                            alpha=0.6, zorder=10)
        ax.add_patch(c)
        disks.append(c)

    # plot social acttract
    times_np = t_anim.cpu().numpy()
    agent_ids = list(range(N))
    social_mask = None
    social_rings = None
    if social_events is not None and len(social_events) > 0:
        social_mask = build_social_highlight_mask(social_events, agent_ids, times_np)
        if np.any(social_mask):
            social_rings = []
            for i, r in enumerate(radii):
                ring = mpatches.Circle(
                    agent_pos[i][0], r + 0.18,
                    fill=False, edgecolor='red', linewidth=2.4, zorder=11,
                )
                ring.set_visible(bool(social_mask[i, 0]))
                ax.add_patch(ring)
                social_rings.append(ring)
        else:
            social_mask = None

    # Add text for current frame and time
    time_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, fontsize=12,
                        verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.7))

    def update(frame):
        for i, d in enumerate(disks):
            d.center = (agent_pos[i][frame, 0], agent_pos[i][frame, 1])
        if social_rings is not None and social_mask is not None:
            for i, ring in enumerate(social_rings):
                ring.center = (agent_pos[i][frame, 0], agent_pos[i][frame, 1])
                ring.set_visible(bool(social_mask[i, frame]))
        time_text.set_text(f"Frame: {frame}/{n_anim_frames-1}\nTime: {t_anim[frame]:.2f}s")
        return disks + [time_text]

    ani = FuncAnimation(
        plt.gcf(), update, 
        frames=n_anim_frames,
        interval=anim_interval, blit=False, repeat=False,
    )

    plt.legend(loc='upper right', fontsize=8)
    plt.tight_layout()
    if anim_save_path is not None:
        fps = anim_save_fps
        if fps is None:
            fps = 1000.0 / max(1, int(anim_interval))
        save_matplotlib_animation(ani, anim_save_path, fps=fps, dpi=100)
        print(f"Saved multi-agent animation to {anim_save_path} (fps={fps:.2f})")
    if show:
        plt.show()
    return plt.gcf(), ani


def plot_loss_curves(multi, show=True, log_y=True):
    """Plot per-iteration loss history collected during optimization.

    Top row  : multi-agent totals (`total`, `single_sum`, `mutual`).
    Bottom   : per-agent components (`hull`, `len`, `total`).
    """
    N = len(multi.probs)
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=False)

    ax = axes[0]
    h = multi.loss_history
    if h['total']:
        ax.plot(h['total'],  label='multi.total',  linewidth=2)
        ax.plot(h['single'], label='multi.single_sum', linestyle='--')
        ax.plot(h['mutual'], label='multi.mutual', linestyle=':')
        if h.get('attract'):
            ax.plot(h['attract'], label='multi.attract', linestyle=':')
        ax.plot(h['grad_norm'], label='multi.grad_norm', linestyle='-.')
    ax.set_title('Multi-agent losses')
    ax.set_xlabel('iteration (forward call)')
    ax.set_ylabel('loss')
    if log_y:
        ax.set_yscale('symlog', linthresh=1e-3)
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    colors = plt.cm.tab10(np.linspace(0, 1, max(N, 3)))
    for i, prob in enumerate(multi.probs):
        ph = prob.loss_history
        col = colors[i]
        if ph['total']:
            ax.plot(ph['total'], color=col, linewidth=2,
                    label=f'A{i}.total')
            ax.plot(ph['hull'],  color=col, linestyle='--', alpha=0.8,
                    label=f'A{i}.hull')
            ax.plot(ph['len'],   color=col, linestyle=':',  alpha=0.8,
                    label=f'A{i}.len')
            if ph.get('slope'):
                ax.plot(ph['slope'], color=col, linestyle='-.', alpha=0.8,
                        label=f'A{i}.slope')
    ax.set_title('Per-agent losses')
    ax.set_xlabel('iteration (forward call)')
    ax.set_ylabel('loss')
    if log_y:
        ax.set_yscale('symlog', linthresh=1e-3)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=max(1, N))

    plt.tight_layout()
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    RUN_OPTIMIZE = True
    AGENTS_JSON = './files/agents.json'  # set to None for the 2-agent demo
    SOCIAL_JSON = './files/social.json'  # set to None to disable attraction
    EXPORT = True
    ANIM_SAVE_MP4 = './files/multi_agent.mp4'
    DEVICE = "cpu" # torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", DEVICE)

    frame_dt = 1.0
    bezier_fixed_samples = 50
    per_sec_samples = 10

    anim_interval = 100

    # mutual collision, length, acceleration, u-slope (hinge), social attract
    weights = [100.0, 1, 0.0, 10.0, 1.0]
    d0 = 1.0
    a0 = 2.0
    d_attract = 1.5                   # target upper-bound pair distance (m)
    t_samples_per_range = 5

    ####
    gridnp, gridnp_binary = readfile('./files/museum2_map1.txt')
    sdf = build_vertex_sdf(gridnp_binary)

    all_params = []
    if AGENTS_JSON is not None:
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
                status_seq=status_seq,
                d0=d0, weights=weights, n_samples=bezier_fixed_samples,
                frame_dt=frame_dt,
                device=DEVICE,
            )
            all_params.append(p)
            problems_list.append(prob)
            waypoints_list.append(wps)
            radii_list.append(float(payload['radii'][i]))
        print(f"Loaded {len(problems_list)} agents from {json_path}")

    else:
        status_seq = torch.tensor([1.0] * 15, dtype=torch.float64, device=DEVICE)
        p0, param0, wps0 = make_single_agent_problem(
            gridnp, sdf, start_xy=(2, 13), end_xy=(24, 17),
            status_seq=status_seq, d0=d0, a0=a0, weights=weights, n_samples=bezier_fixed_samples, frame_dt=frame_dt,
            device=DEVICE)
        
        p1, param1, wps1 = make_single_agent_problem(
            gridnp, sdf, start_xy=(20, 17), end_xy=(15, 13),
            status_seq=status_seq, d0=d0, a0=a0, weights=weights,n_samples=bezier_fixed_samples, frame_dt=frame_dt,
            device=DEVICE)
        problems_list = [p0, p1]
        all_params = [param0, param1]
        waypoints_list = [wps0, wps1]
        radii_list = [0.5, 0.5]

    nsec = len(status_seq) * frame_dt
    print("nsec:", nsec)
    t_eval = torch.linspace(0, nsec, int(nsec*per_sec_samples+1), device=DEVICE)

    # --- IO boundary: parse social events JSON into a packed numeric tuple ---
    social_events = None
    if SOCIAL_JSON is not None:
        with open(SOCIAL_JSON, 'r') as f:
            social_payload = json.load(f)
        social_events = social_payload.get('events', [])
        attract = expand_social_events(
            social_events,
            t_samples_per_range=t_samples_per_range,
        )
        print(f"Loaded {len(social_events)} social events "
              f"-> {attract[0].numel()} pair-time samples.")
    else:
        attract = None

    multi = MultiAgentBezierTrajectoryProblem(
        problems=problems_list,
        radii=radii_list,
        t_eval=t_eval,
        margin=0.5,
        weights=weights,
        attract=attract,
        d_attract=d_attract,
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
        export_trajectory_csv(
            multi, export_src, nsec=nsec,
            per_sec_samples=per_sec_samples,
            csv_path='./files/trajectory.csv',
            device=DEVICE,
        )
        print("Exported trajectory to ./files/trajectory.csv")

    plot_loss_curves(multi, show=False)
    plot_multi_agent(
        multi, waypoints_list, sdf, radii_list,
        param_init_flat_np, x_opt=x_opt, nsec=nsec, anim_interval=anim_interval,
        social_events=social_events,
        anim_save_path=ANIM_SAVE_MP4,
    )

    if opt_error is not None:
        raise opt_error
