"""Per-agent kinematic quality metrics.

Computed from ``<log_dir>/trajectory.csv`` (long-format via
``data_io.load_trajectory``):

  * **Mean Jerk** — :math:`\\langle \\lVert d^3 x/dt^3 \\rVert \\rangle`.
    Lower = smoother motion. Finite differences:
    :math:`j_t = (x_{t+1} - 3x_t + 3x_{t-1} - x_{t-2}) / dt^3`.
  * **Path Curvature** — planar curvature
    :math:`\\kappa = |x' y'' - y' x''| / (x'^2 + y'^2)^{3/2}` averaged
    over time and agents. Stationary frames
    (:math:`\\lVert v \\rVert < ``stationary_speed``) are masked out so
    standing-still doesn't inflate :math:`\\kappa`.
  * **Metabolic Energy** — Weidmann-style per-agent integral
    :math:`E = \\int (e_s + e_w \\lVert v \\rVert^2) dt`, units
    J/kg, reported as a per-agent average. The constants
    :math:`(e_s, e_w) = (2.23, 1.26)` are the commonly cited Whittle /
    Weidmann pedestrian values and are easy to swap.

The whole module reuses :func:`data_io.load_trajectory` so it accepts
the wide ``trajectory.csv`` written by ``world/run_t2.py`` (and the
legacy long ``pos.csv``).
"""
from __future__ import annotations

import json
import os
from typing import Sequence

import numpy as np
import pandas as pd

from data_io import find_trajectory_csv, load_trajectory

# Metabolic energy coefficients (Weidmann / Whittle, J/kg).
E_S = 2.23   # basal / standing rate
E_W = 1.26   # quadratic-in-speed coefficient

# Frames slower than this (m/s) are excluded from curvature averaging,
# otherwise small numerical jitter while idle blows up kappa = |...| / v^3.
STATIONARY_SPEED = 0.05  # m/s


def to_tnxy(df: pd.DataFrame) -> tuple[np.ndarray, list[int], list[int]]:
    """Long-format ``(frame, id, x, y)`` -> ``((T, N, 2), ids, frames)``.

    Missing (frame, id) pairs are filled with NaN; downstream code uses
    ``np.nanmean`` so the metric is robust to gaps.
    """
    px = df.pivot(index="frame", columns="id", values="x").sort_index()
    py = df.pivot(index="frame", columns="id", values="y").sort_index()
    px = px.reindex(columns=sorted(px.columns))
    py = py.reindex(columns=sorted(py.columns))
    arr = np.stack([px.values, py.values], axis=-1)  # (T, N, 2)
    return arr, list(px.columns), list(px.index)


def kinematics_metrics(
    traj: np.ndarray, fps: float, *, stationary_speed: float = STATIONARY_SPEED,
) -> dict:
    """Compute kinematic metrics from ``traj`` shaped ``(T, N, 2)``.

    Returns a dict with ``mean_jerk``, ``mean_curvature``,
    ``metabolic_energy_per_agent``, ``mean_speed``.
    """
    dt = 1.0 / float(fps)

    v = np.diff(traj, axis=0) / dt      # (T-1, N, 2)
    a = np.diff(v, axis=0) / dt         # (T-2, N, 2)
    j = np.diff(a, axis=0) / dt         # (T-3, N, 2)
    speed = np.linalg.norm(v, axis=-1)        # (T-1, N)
    jerk_mag = np.linalg.norm(j, axis=-1)     # (T-3, N)

    # central differences for curvature
    xc = traj
    x_dot = (xc[2:] - xc[:-2]) / (2 * dt)
    x_ddot = (xc[2:] - 2 * xc[1:-1] + xc[:-2]) / (dt ** 2)
    cross = x_dot[..., 0] * x_ddot[..., 1] - x_dot[..., 1] * x_ddot[..., 0]
    speed_c = np.linalg.norm(x_dot, axis=-1)            # (T-2, N)
    denom = np.maximum(speed_c ** 3, 1e-9)
    curvature = np.abs(cross) / denom
    curvature = np.where(speed_c < stationary_speed, np.nan, curvature)

    # Per-agent metabolic energy integral (J/kg), then average across agents.
    power = E_S + E_W * (speed ** 2)                    # (T-1, N) W/kg
    energy_per_agent = np.nansum(power, axis=0) * dt    # (N,) J/kg

    return {
        "mean_jerk": float(np.nanmean(jerk_mag)),
        "mean_curvature": float(np.nanmean(curvature)),
        "metabolic_energy_per_agent": float(np.nanmean(energy_per_agent)),
        "mean_speed": float(np.nanmean(speed)),
    }


def _fps_from_world_config(log_dir: str, default: float = 60.0) -> float:
    """Read ``sim_fps`` from ``<log_dir>/world_config.json`` if present."""
    p = os.path.join(log_dir, "world_config.json")
    if not os.path.isfile(p):
        return float(default)
    try:
        with open(p) as f:
            cfg = json.load(f)
    except (OSError, json.JSONDecodeError):
        return float(default)
    return float(cfg.get("sim_fps", default))


def _as_groups(
    scenarios: Sequence[str] | dict[str, Sequence[str]],
) -> dict[str, list[str]]:
    if isinstance(scenarios, dict):
        return {k: list(v) for k, v in scenarios.items()}
    return {"Ours": list(scenarios)}


def run(
    scenarios: Sequence[str] | dict[str, Sequence[str]],
    *,
    out_dir: str = "imgs",
    fps: float | None = None,
    show: bool = False,
) -> dict:
    """Per-scenario + averaged Mean Jerk / Curvature / Metabolic Energy.

    Args:
        scenarios: list of world/run_t2.py log dirs, or
            ``dict[condition_label, list[dir]]`` for grouped tables / JSON.
        out_dir: where to write the JSON summary.
        fps: override sim_fps (otherwise read from each log's
            ``world_config.json``; defaults to 60 if unavailable).
        show: unused, present for API symmetry with the other ``run`` fns.

    Returns:
        Flat list: ``{"per_scenario", "average", ...scalar means}``.
        Dict input: ``{"by_condition": {label: {...}}, "per_scenario": all}``.
    """
    os.makedirs(out_dir, exist_ok=True)
    groups = _as_groups(scenarios)
    multi = len(groups) > 1
    per_scenario: list[dict] = []
    rows: list[dict] = []
    by_condition: dict[str, dict] = {}

    for condition, dirs in groups.items():
        cond_metrics: list[dict] = []
        for d in dirs:
            try:
                csv = find_trajectory_csv(d)
            except FileNotFoundError as ex:
                print(f"[kinematics] [skip] {ex}")
                continue
            df = load_trajectory(csv)
            traj, ids, frames = to_tnxy(df)
            scen_fps = float(fps) if fps is not None else _fps_from_world_config(d)
            m = kinematics_metrics(traj, scen_fps)
            m["Scenario"] = os.path.basename(os.path.normpath(d))
            m["Condition"] = condition
            m["fps"] = scen_fps
            m["n_agents"] = traj.shape[1]
            m["n_frames"] = traj.shape[0]
            per_scenario.append(m)
            cond_metrics.append(m)

        if not cond_metrics:
            continue

        row_base = {
            "Mean Jerk (m/s^3) ↓": lambda x: f"{x['mean_jerk']:.3f}",
            "Path Curvature (1/m) ↓": lambda x: f"{x['mean_curvature']:.4f}",
            "Metabolic Energy (J/kg) ↓": lambda x: f"{x['metabolic_energy_per_agent']:.2f}",
            "Mean Speed (m/s)": lambda x: f"{x['mean_speed']:.3f}",
        }
        for m in cond_metrics:
            r = {"Scenario": m["Scenario"], **{k: fn(m) for k, fn in row_base.items()}}
            if multi:
                r = {"Condition": condition, **r}
            rows.append(r)

        cavg = {
            "mean_jerk": float(np.mean([x["mean_jerk"] for x in cond_metrics])),
            "mean_curvature": float(
                np.mean([x["mean_curvature"] for x in cond_metrics])
            ),
            "metabolic_energy_per_agent": float(
                np.mean([x["metabolic_energy_per_agent"] for x in cond_metrics])
            ),
            "mean_speed": float(np.mean([x["mean_speed"] for x in cond_metrics])),
        }
        by_condition[condition] = {
            "per_scenario": cond_metrics,
            "average": cavg,
        }
        if multi:
            rows.append({
                "Condition": condition,
                "Scenario": f"== AVG over {len(cond_metrics)} scenarios ==",
                "Mean Jerk (m/s^3) ↓": f"{cavg['mean_jerk']:.3f}",
                "Path Curvature (1/m) ↓": f"{cavg['mean_curvature']:.4f}",
                "Metabolic Energy (J/kg) ↓": f"{cavg['metabolic_energy_per_agent']:.2f}",
                "Mean Speed (m/s)": f"{cavg['mean_speed']:.3f}",
            })

    if not per_scenario:
        print("[kinematics] no scenarios with usable trajectory.csv")
        return {}

    if not multi:
        avg = by_condition["Ours"]["average"]
        rows.append({
            "Scenario": f"== AVG over {len(per_scenario)} scenarios ==",
            "Mean Jerk (m/s^3) ↓": f"{avg['mean_jerk']:.3f}",
            "Path Curvature (1/m) ↓": f"{avg['mean_curvature']:.4f}",
            "Metabolic Energy (J/kg) ↓": f"{avg['metabolic_energy_per_agent']:.2f}",
            "Mean Speed (m/s)": f"{avg['mean_speed']:.3f}",
        })

    print(pd.DataFrame(rows).to_string(index=False))

    out = os.path.join(out_dir, "kinematics_summary.json")
    if multi:
        payload = {"by_condition": by_condition, "per_scenario": per_scenario}
    else:
        avg = by_condition["Ours"]["average"]
        for m in per_scenario:
            m.pop("Condition", None)
        payload = {"per_scenario": per_scenario, "average": avg}
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[kinematics] wrote {out}")

    if multi:
        return {"per_scenario": per_scenario, "by_condition": by_condition}
    avg = by_condition["Ours"]["average"]
    return {"per_scenario": per_scenario, **avg}


if __name__ == "__main__":
    LOG_ROOT = "/home/liuyibo/myrepo/crowds-llm/crowds-SA/world/logs"
    SCENARIOS = [
        f"{LOG_ROOT}/run_t2_20260512_224428",
        f"{LOG_ROOT}/run_t2_20260512_182243",
    ]
    run(SCENARIOS)
