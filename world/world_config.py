"""
WorldConfig -- top-level config for the simulation runner in `world/run.py`.

Nests a `TrajOptConfig` (from the `trajopt` package) under `cfg.trajopt`,
plus run-loop / IO knobs the world layer needs (paths, simulation time,
log directory, ...).

JSON layout (see `world/files/club/world_config.json` for an example):

    {
      "sim_time": 20.0,
      "next_horizon": 30.0,
      ...
      "agents_path": "agents.json",
      "anchors_path": "anchors.json",
      ...
      "trajopt": {
          "weights": [100.0, 0.9, 0.0, 10.0, 1.0, 1.0],
          ...
      }
    }

Relative paths in the JSON are resolved against the JSON file's directory.
Unknown keys are ignored.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping, Optional, Union


_THIS_DIR = Path(__file__).resolve().parent
_TRAJOPT_DIR = _THIS_DIR.parent / "trajopt"
if str(_TRAJOPT_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAJOPT_DIR))

from config import TrajOptConfig  # noqa: E402  (sys.path tweak above)


_PATH_FIELDS = (
    "map_path",
    "anchors_path",
    "agents_path",
    "env_path",
    "log_root",
)


@dataclass
class WorldConfig:
    # ---------------- run loop ----------------
    sim_time: float = 20.0          # total simulated wall time (s)
    opt_ahead: float = 15.0      # planning horizon `nsec` per iter (s)

    sim_fps: int = 60  # detect meet
    vis_fps: int = 10

    # internal sim param
    social_thres: float = 0.6
    p1_scale: float = 1.0           # P1 distance from P0 along velocity (m)
    agent_r: float = 0.5       # shared radius applied to every agent
    window: float = 5
    t_thres: float = 0.1


    # ---------------- IO / paths ----------------
    # Relative paths are resolved against the world_config.json directory.
    map_path: str = ""
    anchors_path: str = ""
    agents_path: str = ""
    env_path: Optional[str] = None

    log_root: str = ""              # base directory for run logs

    # llm
    per_word: float = 0.3  # speech speed, sec per word

    enable_llm: bool = True

    # ---------------- nested ----------------
    trajopt: TrajOptConfig = field(default_factory=TrajOptConfig)

    # -------------------------------------------------------------
    # Loading
    # -------------------------------------------------------------
    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        base_dir: Optional[Path] = None,
    ) -> "WorldConfig":
        """
        Build a WorldConfig from a flat dict. Unknown keys are dropped.
        If `base_dir` is given, relative path-fields are resolved against it.
        """
        if not isinstance(data, Mapping):
            raise TypeError(
                f"WorldConfig.from_dict expected a mapping, got {type(data).__name__}"
            )

        valid = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for k, v in data.items():
            if k not in valid:
                continue
            if k == "trajopt" and isinstance(v, Mapping):
                kwargs[k] = TrajOptConfig.from_dict(v)
            else:
                kwargs[k] = v

        wc = cls(**kwargs)
        if base_dir is not None:
            wc._resolve_paths(Path(base_dir))
        return wc

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "WorldConfig":
        path = Path(path).resolve()
        with open(path, "r") as f:
            payload = json.load(f)
        return cls.from_dict(payload, base_dir=path.parent)

    def _resolve_paths(self, base_dir: Path) -> None:
        for name in _PATH_FIELDS:
            val = getattr(self, name)
            if not val:
                continue
            p = Path(val)
            if not p.is_absolute():
                p = (base_dir / p).resolve()
            setattr(self, name, str(p))

    # -------------------------------------------------------------
    # Saving (handy for snapshotting the effective config per run)
    # -------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if f.name == "trajopt":
                out[f.name] = val.to_dict()
            else:
                out[f.name] = val
        return out

    def to_json(self, path: Union[str, Path], indent: int = 2) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=indent)
