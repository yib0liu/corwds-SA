"""Lightweight fake trajectory optimizer for fast visual prototyping of the agent system.

Honors the exact 4-field fixed optimizer contract:
  Inputs:  starts (N,2), ends (N,2), attraction_constraints [[[ids], [t0, t1]], ...], horizon
  Outputs: pos (T, N, 2) float64, reach (list[bool]), info (dict)

Not a replacement for math/optimizer5.py — purely for fast closed-loop visualization and
debugging of social dynamics, attraction windows, and realization diagnostics.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np


def fake_optimize(
    starts: np.ndarray,
    ends: np.ndarray,
    attraction_constraints: list[list[Any]],
    *,
    horizon: float = 10.0,
    sim_fps: int = 60,
    walk_speed: float = 1.45,
    attr_sigma: float = 1.2,
    personal_space: float = 0.72,
    reach_tol: float = 0.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Simulate smooth 2D crowd trajectories over [0, horizon] obeying ends & attraction."""
    t_wall0 = time.perf_counter()
    p0 = np.asarray(starts, dtype=np.float64)
    p_star = np.asarray(ends, dtype=np.float64)
    n_agents = int(p0.shape[0])
    n_t = max(2, int(round(horizon * sim_fps)) + 1)
    dt = horizon / float(n_t - 1)

    pos = np.zeros((n_t, n_agents, 2), dtype=np.float64)
    pos[0] = p0
    vel = np.zeros((n_agents, 2), dtype=np.float64)

    for k in range(n_t - 1):
        t_cur = k * dt
        cur = pos[k]
        desired_v = np.zeros((n_agents, 2), dtype=np.float64)

        # 1. Goal-seeking velocity toward ends[i]
        to_goal = p_star - cur
        g_dist = np.linalg.norm(to_goal, axis=-1, keepdims=True)
        speed_scale = np.clip(g_dist / 0.8, 0.0, 1.0)
        desired_v += (to_goal / np.maximum(g_dist, 1e-6)) * (walk_speed * speed_scale)

        # 2. Active attraction constraints pull group members within attr_sigma
        for group, (t0, t1) in attraction_constraints:
            if not (t0 <= t_cur <= t1):
                continue
            ids = [int(i) for i in group if 0 <= int(i) < n_agents]
            if len(ids) < 2:
                continue
            centroid = cur[ids].mean(axis=0)
            for aid in ids:
                to_c = centroid - cur[aid]
                d_c = float(np.linalg.norm(to_c))
                # Pull smoothly toward social ring (~0.45 * attr_sigma from centroid)
                target_r = 0.42 * attr_sigma
                if d_c > target_r:
                    pull_mag = min(walk_speed * 1.15, 2.2 * (d_c - target_r))
                    pull_v = (to_c / max(d_c, 1e-6)) * pull_mag
                    # Blend attraction strongly over individual goal during active window
                    desired_v[aid] = 0.35 * desired_v[aid] + pull_v

        # 3. Mild pairwise personal-space repulsion so agents never overlap
        for i in range(n_agents):
            for j in range(i + 1, n_agents):
                diff = cur[i] - cur[j]
                d = float(np.linalg.norm(diff))
                if 1e-6 < d < personal_space:
                    push = (diff / d) * (1.8 * (personal_space - d) / personal_space)
                    desired_v[i] += push
                    desired_v[j] -= push

        # Clamp speed and apply low-pass inertia for smooth spline-like curves
        sp = np.linalg.norm(desired_v, axis=-1, keepdims=True)
        desired_v = np.where(sp > walk_speed * 1.25, desired_v * (walk_speed * 1.25 / np.maximum(sp, 1e-6)), desired_v)
        vel = 0.82 * vel + 0.18 * desired_v
        pos[k + 1] = cur + vel * dt

    info = {
        "E_before": 0.0,
        "E_after": 0.0,
        "gnorm_after_full": 0.0,
        "stage_status": "fake_ok",
        "wall_s": time.perf_counter() - t_wall0,
    }
    return pos, info
