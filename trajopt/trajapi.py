import torch
import numpy as np

def sample_traj(multi, x_flat, t_end, fps):
    """
    Returns
        times    : (T,) float64
        pos_tn2  : (T, N, 2) float64        # world coords
    """
    T = max(2, int(round(float(t_end) * fps)) + 1)
    t_eval = torch.linspace(0.0, float(t_end), T,
                            device=multi.device, dtype=torch.float64)
    x_t = torch.from_numpy(np.asarray(x_flat, dtype=np.float64)).to(multi.device)
    per_agent = []
    with torch.no_grad():
        for i, prob in enumerate(multi.probs):
            s, e = multi.slices[i]
            xy_flat, u_flat = prob._split_param(x_t[s:e])
            c = prob.unpacker.unpack(xy_flat)
            prob.traj.set_u_param(u_flat)
            per_agent.append(
                prob.traj.evaluate_batch(c, t_eval).reshape(-1, 2).cpu().numpy()
            )

    pos_tn2 = np.stack(per_agent, axis=1)  # (T, N, 2)
    N = pos_tn2.shape[1]  # list[N] of (T, 2) 
    pos = [pos_tn2[:, k, :] for k in range(N)]

    return t_eval.cpu().numpy(), pos  

def sample_full_traj(multi, x_flat, n_points=200):
    """
    Sample the FULL XY Bezier from start to goal, parameterized by uniform
    arc length (frac in [0, 1]). Bypasses u(t) entirely -- this is the
    geometric plan the optimizer converged on, regardless of how far along
    it the agent actually gets within `nsec`.
    Returns
        plan_xy  : (M, N, 2) float64        # M = n_points
    """
    M = max(2, int(n_points))
    frac = torch.linspace(0.0, 1.0, M,
                          device=multi.device, dtype=torch.float64)
    x_t = torch.from_numpy(np.asarray(x_flat, dtype=np.float64)).to(multi.device)
    per_agent = []
    with torch.no_grad():
        for i, prob in enumerate(multi.probs):
            s, e = multi.slices[i]
            xy_flat, _ = prob._split_param(x_t[s:e])
            c = prob.unpacker.unpack(xy_flat)
            prob.traj.bezier.build_LUT_hp(c)
            pts = prob.traj.bezier.evaluate_hp(frac).reshape(-1, 2).cpu().numpy()
            per_agent.append(pts)
    return np.stack(per_agent, axis=1)   # (M, N, 2)


def eval_pos_vel_at_t(multi, x_flat, t_query, eps=1e-3):
    """
    Returns
        pos : (N, 2)   # b_k(t_query)         exact
        vel : (N, 2)   # m/s, forward diff at t_query
    """
    eps_t = float(eps)
    t_eval = torch.tensor([float(t_query), float(t_query) + eps_t],
                          dtype=torch.float64, device=multi.device)
    x_t = torch.from_numpy(np.asarray(x_flat, dtype=np.float64)).to(multi.device)
    pos_out, vel_out = [], []
    with torch.no_grad():
        for i, prob in enumerate(multi.probs):
            s, e = multi.slices[i]
            p = x_t[s:e]
            xy_flat, u_flat = prob._split_param(p)
            c = prob.unpacker.unpack(xy_flat)
            prob.traj.set_u_param(u_flat)
            pts = prob.traj.evaluate_batch(c, t_eval).reshape(-1, 2).cpu().numpy()
            pos_out.append(pts[0])
            vel_out.append((pts[1] - pts[0]) / eps_t)
    return np.array(pos_out), np.array(vel_out)

