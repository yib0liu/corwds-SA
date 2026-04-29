"""
Single source of truth for trajopt hyperparameters.

The intent is that callers build one `TrajOptConfig` in their `__main__`
and pass it down through the whole optimization stack:

    opt_single / opt_multi __main__
        -> make_single_agent_problem(cfg=...)
              -> Trajectory2(cfg=...)
              -> BezierTrajectoryProblem(cfg=...)
        -> MultiAgentBezierTrajectoryProblem(cfg=...)

Per-agent inputs (start_xy, end_xy, status_seq, radius) stay as direct
function arguments and are NOT part of this config.
"""

from dataclasses import dataclass, field


@dataclass
class TrajOptConfig:
    # ---------- time / sampling ----------
    frame_dt: float = 1.0                  # only for states seq
    bezier_eval_samples: int = 50          # loss-eval sample count along [0, 1] of the XY curve
    bezier_lut_samples: int = 100          # arc-length LUT resolution per segment
    slope_loss_samples_per_frame: int = 5  # u(t) slope-hinge samples per frame
    per_sec_samples: int = 10              # mutual-collision check rate (samples / second)
    t_samples_per_range: int = 5           # samples per social `t_range` event

    # ---------- loss / constraint thresholds ----------
    d_wall: float = 1.0           # min agent-to-wall distance (used by wall barrier)
    wall_barrier_x0: float = 0.05 # `clog` smoothing width
    a_max: float = 2.0            # currently unused in losses; reserved
    d_mutual: float = 0.5         # mutual disk-collision activation margin
    d_attract: float = 1.5        # social attraction target upper bound
    d_position: float = 0.3       # agent-to-fixed-point attraction target upper bound

    # ---------- smoothing betas (softplus(b * x) / b ≈ relu(x)) ----------
    slope_loss_softplus_beta: float = 32.0
    smooth_hinge_beta: float = 32.0

    # ---------- per-status slope ranges for the u(t) curve ----------
    # key   = status value in the per-frame `k` sequence
    # value = (du/dt_min, du/dt_max) in world-units per second
    slope_ranges_by_status: dict = field(default_factory=lambda: {
        1.0: (0.1, 2.0),   # walk
        0.0: (0.01, 0.1),  # stop / idle
    })

    # ---------- loss weights ----------
    # [mutual_collision, length, acceleration, u_slope,
    #  social_attract, position_attract]
    # opt_single ignores indices 0 (mutual), 4 (social), 5 (position).
    # If a 6th weight is omitted, position attraction is disabled.
    weights: list = field(default_factory=lambda: [100.0, 1.0, 0.0, 10.0, 1.0, 0.0])

    # ---------- step validity / line search ----------
    max_step_num_checks: int = 5
    max_step_num_iters: int = 20

    # ---------- visualization / export ----------
    anim_interval_ms: int = 100
    export_fps: int = 60
