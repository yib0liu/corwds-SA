"""
Single source of truth for trajopt hyperparameters.

The intent is that callers build one `TrajOptConfig` in their `__main__`
(typically via `TrajOptConfig.from_json(<path>)`) and pass it down through
the whole optimization stack:

    opt_single / opt_multi __main__
        -> make_single_agent_problem(cfg=...)
              -> Trajectory2(cfg=...)
              -> BezierTrajectoryProblem(cfg=...)
        -> MultiAgentBezierTrajectoryProblem(cfg=...)

Per-agent inputs (start_xy, end_xy, status_seq, radius) stay as direct
function arguments and are NOT part of this config.

JSON loading
------------
A JSON file may either contain a flat object whose keys match the dataclass
fields, or wrap them under a top-level "trajopt" key (so the same file can
also be a section of a higher-level config such as `WorldConfig`). Unknown
keys are ignored. `slope_ranges_by_status` keys come back from JSON as
strings; they are coerced to floats automatically.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, Union


@dataclass
class TrajOptConfig:
    # waypoints
    wp_seg: float = 5.0  # max leng between two waypoitns

    # ---------- time / sampling ----------
    frame_dt: float = 1.0                  # only for states seq
    bezier_eval_samples: int = 200          # loss-eval sample count along [0, 1] of the XY curve
    bezier_lut_samples: int = 100          # arc-length LUT resolution per segment
    bezier_free_end: bool = True            # if False, last XY Bezier control point pinned to path end
    slope_loss_samples_per_frame: int = 5  # u(t) slope-hinge samples per frame
    loss_fps: int = 10                     # mutual-collision, attraction, repulsion
    t_samples_per_range: int = 5           # samples per social `t_range` event
    u_seg: int = 5

    # ---------- loss / constraint thresholds ----------
    d_wall: float = 1.0           # min agent-to-wall distance (used by wall barrier)
    wall_barrier_x0: float = 0.05 # `clog` smoothing width
    wall_weight: float = 1.0      # SDF wall barrier scale (``world/test2.Test``); 0 disables
    a_max: float = 2.0            # currently unused in losses; reserved
    d_mutual: float = 0.5         # mutual disk-collision activation margin
    d_attract: float = 1.5        # social attraction target upper bound
    d_position: float = 0.3       # agent-to-fixed-point attraction target upper bound
    agent_r: float = 0.5         # agent radius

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
    # [mutual_collision, length, acceleration, u_slope,social_attract, soft target]
    weights: list = field(default_factory=lambda: [100.0, 1.0, 0.0, 10.0, 1.0, 0.0])

    # ---------- solver / step validity / line search ----------
    max_iter: int = 100
    max_step_num_checks: int = 5
    max_step_num_iters: int = 20

    # ---------- visualization / export ----------
    anim_interval_ms: int = 100
    export_fps: int = 60

    vis_grad: bool = True
    showplt: bool = True


    # ------------------------------------------------------------------
    # JSON / dict (de)serialization helpers
    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrajOptConfig":
        """
        Build a `TrajOptConfig` from a flat dict. Unknown keys are silently
        dropped; missing keys keep their dataclass defaults.

        `slope_ranges_by_status` is normalized so that JSON's string keys
        become floats and the (lo, hi) tuples are real Python tuples.
        """
        if not isinstance(data, Mapping):
            raise TypeError(
                f"TrajOptConfig.from_dict expected a mapping, got {type(data).__name__}"
            )

        valid = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for k, v in data.items():
            if k not in valid:
                continue
            if k == "slope_ranges_by_status" and isinstance(v, Mapping):
                kwargs[k] = {
                    float(key): tuple(float(x) for x in val)
                    for key, val in v.items()
                }
            elif k == "weights" and v is not None:
                kwargs[k] = [float(x) for x in v]
            else:
                kwargs[k] = v
        return cls(**kwargs)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "TrajOptConfig":
        """
        Load from a JSON file. The file may either be a flat object or
        wrap the trajopt fields under a top-level "trajopt" key (so a
        single world-level config file can carry both run-loop and
        trajopt settings).
        """
        with open(path, "r") as f:
            payload = json.load(f)
        if isinstance(payload, dict) and "trajopt" in payload and isinstance(payload["trajopt"], dict):
            payload = payload["trajopt"]
        return cls.from_dict(payload)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable dict representation."""
        d = asdict(self)
        d["slope_ranges_by_status"] = {
            str(k): list(v) for k, v in self.slope_ranges_by_status.items()
        }
        d["weights"] = list(self.weights)
        return d

    def to_json(self, path: Union[str, Path], indent: int = 2) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=indent)
