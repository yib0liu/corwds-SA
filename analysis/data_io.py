"""Loaders for ``world/run_t2.py`` (and ``run.py``) simulation logs.

The runner writes ``<log_dir>/trajectory.csv`` in *wide* layout:

    frame, x0, y0, x1, y1, x2, y2, ...

(one column-pair per agent, simulated at ``cfg.sim_fps``, default 60Hz.)
The analysis scripts in this folder were written against the legacy
LAMB ``pos.csv`` which is *long* (``frame, id, x, y``). These helpers
hide that difference so the scripts can accept either format.
"""
from __future__ import annotations

import json
import os
import re

import pandas as pd


def _wide_to_long(df: pd.DataFrame) -> pd.DataFrame:
    """Convert ``frame, x0, y0, x1, y1, ...`` -> ``frame, id, x, y``."""
    cols = list(df.columns)
    assert cols[0] == "frame", f"expected 'frame' as first col, got {cols!r}"
    pat = re.compile(r"^([xy])(\d+)$")
    pairs: dict[int, dict[str, str]] = {}
    for c in cols[1:]:
        m = pat.match(c)
        if not m:
            continue
        axis, idx = m.group(1), int(m.group(2))
        pairs.setdefault(idx, {})[axis] = c
    parts = []
    for i in sorted(pairs):
        xy = pairs[i]
        if "x" not in xy or "y" not in xy:
            continue
        sub = df[["frame", xy["x"], xy["y"]]].copy()
        sub.columns = ["frame", "x", "y"]
        sub.insert(1, "id", i)
        parts.append(sub)
    if not parts:
        raise ValueError(f"no x*/y* column pairs found in {cols!r}")
    return pd.concat(parts, ignore_index=True)


def load_trajectory(csv_path: str) -> pd.DataFrame:
    """Return a DataFrame with columns ``frame, id, x, y``.

    Accepts either the world runner's wide ``trajectory.csv`` (``frame,
    x0, y0, x1, y1, ...``) or the legacy Unity long-format ``pos.csv``.
    """
    df = pd.read_csv(csv_path)
    lower = {c.lower(): c for c in df.columns}
    if {"frame", "id", "x", "y"}.issubset(lower):
        out = df.rename(columns={lower[k]: k for k in ("frame", "id", "x", "y")})
        return out[["frame", "id", "x", "y"]].copy()
    return _wide_to_long(df)


def find_trajectory_csv(log_dir: str) -> str:
    """Pick ``trajectory.csv`` (world runner) over ``pos.csv`` (legacy)."""
    for name in ("trajectory.csv", "pos.csv"):
        p = os.path.join(log_dir, name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(
        f"no trajectory.csv or pos.csv in {log_dir}",
    )


def load_world_log(log_dir: str) -> tuple[pd.DataFrame, dict]:
    """Load trajectory + optional ``world_config.json`` snapshot."""
    df = load_trajectory(find_trajectory_csv(log_dir))
    cfg_path = os.path.join(log_dir, "world_config.json")
    cfg: dict = {}
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path) as f:
                cfg = json.load(f)
        except (json.JSONDecodeError, OSError):
            cfg = {}
    return df, cfg
