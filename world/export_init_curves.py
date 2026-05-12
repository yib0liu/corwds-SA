"""Export PRE-opt curve samples (geometric + time) from a ``run_t2_*`` log.

The run already saves the POST-opt samples as ``geo_{i}.csv`` (geometric,
``sim_fps * 20`` total samples over u in [0,1]) and ``opt_{i}.csv`` (time,
``vis_fps`` over the remaining sim window). This script reproduces the
same two CSVs but starting from the PRE-opt control points stored in
``opt_params_{label}.json``'s ``pre`` block — i.e. the actual input to
``t2.opt_one`` for that iter (warm-start tail OR fresh waypoint seed,
depending on the goal-change branch in ``run_t2.py``).

Naming (so we don't overwrite the existing post-opt files):

  opt_params_init.json   ->  geo_pre_init.csv,  opt_pre_init.csv
  opt_params_{N}.json    ->  geo_pre_{N}.csv,   opt_pre_{N}.csv

Column format matches ``run_t2.py``: ``frame, x0, y0, x1, y1, ...``.

Run config defaults come from ``world_config.json`` in the log dir (which
``run_t2.py`` snapshots there). They can be overridden from the CLI.

Usage:

    python world/export_init_curves.py LOG_DIR --iter 0
    python world/export_init_curves.py LOG_DIR --iter init
    python world/export_init_curves.py LOG_DIR --all
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


# ---------------------------------------------------------------------------
# Compact-C1 poly-Bezier math (inlined from ``test2.py`` so this script
# doesn't drag in ``polysolve``). Kept identical to the routines used by
# ``run_t2.py`` so the resulting samples line up with ``geo_*.csv`` /
# ``opt_*.csv`` byte-for-byte modulo float ordering.
# ---------------------------------------------------------------------------


def _poly_bezier_segments(control_points: torch.Tensor) -> torch.Tensor:
    n = control_points.shape[0]
    assert n >= 4 and (n - 4) % 2 == 0, "expected 4 + 2*k control points"
    segments = [control_points[:4]]
    previous = control_points[:4]
    for i in range(4, n, 2):
        p0 = previous[3]
        p1 = p0 + (p0 - previous[2])
        p2 = control_points[i]
        p3 = control_points[i + 1]
        previous = torch.stack((p0, p1, p2, p3), dim=0)
        segments.append(previous)
    return torch.stack(segments, dim=0)


def _evaluate_poly_bezier_at(
    control_points: torch.Tensor, t: torch.Tensor,
) -> torch.Tensor:
    segments = _poly_bezier_segments(control_points)
    num_segments = segments.shape[0]
    t = torch.as_tensor(t, dtype=control_points.dtype, device=control_points.device)
    output_shape = t.shape
    u = torch.clamp(t.reshape(-1), 0.0, 1.0)
    scaled = u * num_segments
    segment_ids = torch.clamp(scaled.floor().to(torch.long), max=num_segments - 1)
    local_t = scaled - segment_ids.to(control_points.dtype)
    local_t = torch.where(u == 1, torch.ones_like(local_t), local_t)
    selected = segments[segment_ids]
    p0, p1, p2, p3 = selected.unbind(dim=1)
    one_minus_t = (1.0 - local_t).unsqueeze(1)
    local_t = local_t.unsqueeze(1)
    points = (
        one_minus_t.pow(3) * p0
        + 3.0 * one_minus_t.pow(2) * local_t * p1
        + 3.0 * one_minus_t * local_t.pow(2) * p2
        + local_t.pow(3) * p3
    )
    return points.reshape(*output_shape, 2)


def _evaluate_poly_bezier_1d_at(
    control_values: torch.Tensor, t: torch.Tensor,
) -> torch.Tensor:
    control_values = control_values.reshape(-1)
    segments = _poly_bezier_segments(control_values)
    num_segments = segments.shape[0]
    t = torch.as_tensor(t, dtype=control_values.dtype, device=control_values.device)
    output_shape = t.shape
    u = torch.clamp(t.reshape(-1), 0.0, 1.0)
    scaled = u * num_segments
    segment_ids = torch.clamp(scaled.floor().to(torch.long), max=num_segments - 1)
    local_t = scaled - segment_ids.to(control_values.dtype)
    local_t = torch.where(u == 1, torch.ones_like(local_t), local_t)
    selected = segments[segment_ids]
    p0, p1, p2, p3 = selected.unbind(dim=1)
    one_minus_t = 1.0 - local_t
    return (
        one_minus_t.pow(3) * p0
        + 3.0 * one_minus_t.pow(2) * local_t * p1
        + 3.0 * one_minus_t * local_t.pow(2) * p2
        + local_t.pow(3) * p3
    ).reshape(output_shape)


def _arclength_table(control_points: torch.Tensor, n: int = 1000) -> torch.Tensor:
    u = torch.linspace(0.0, 1.0, n, dtype=control_points.dtype,
                       device=control_points.device)
    pts = _evaluate_poly_bezier_at(control_points, u)
    edges = torch.linalg.norm(pts[1:] - pts[:-1], dim=1)
    return torch.cat((edges.new_zeros(1), edges.cumsum(dim=0)), dim=0)


def _evaluate_table(
    x_table: torch.Tensor, y_table: torch.Tensor, x: torch.Tensor,
) -> torch.Tensor:
    output_shape = x.shape
    x = torch.clamp(x.reshape(-1), x_table[0], x_table[-1])
    upper = torch.searchsorted(x_table, x, right=False)
    upper = torch.clamp(upper, min=1, max=x_table.numel() - 1)
    lower = upper - 1
    x0 = x_table[lower]
    x1 = x_table[upper]
    y0 = y_table[lower]
    y1 = y_table[upper]
    denom = torch.where(x1 > x0, x1 - x0, torch.ones_like(x1))
    alpha = torch.where(x1 > x0, (x - x0) / denom, torch.zeros_like(x))
    return (y0 + alpha * (y1 - y0)).reshape(output_shape)


def _arclength_to_u(lengths: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
    u = torch.linspace(0.0, 1.0, lengths.numel(),
                       dtype=lengths.dtype, device=lengths.device)
    return _evaluate_table(lengths, u, distance)


def _evaluate_at_time(
    control_points: torch.Tensor,
    distance_control: torch.Tensor,
    time: torch.Tensor,
    duration: float,
    arc_length_num_samples: int = 1000,
) -> torch.Tensor:
    lengths = _arclength_table(control_points, arc_length_num_samples)
    distance = _evaluate_poly_bezier_1d_at(distance_control, time / duration)
    u = _arclength_to_u(lengths, distance)
    return _evaluate_poly_bezier_at(control_points, u)


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def _unpack_curves(blob: dict) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Rebuild per-agent ``(xy_control_points, distance_control_values)``."""
    xy = torch.as_tensor(blob["controls"], dtype=torch.float64)
    xy_strides = list(blob["full_control_strides"])
    dc = torch.as_tensor(blob["distance_controls"], dtype=torch.float64)
    dc_strides = list(blob["distance_control_strides"])
    curves = [xy[xy_strides[i]:xy_strides[i + 1]].clone()
              for i in range(len(xy_strides) - 1)]
    distance_controls = [dc[dc_strides[i]:dc_strides[i + 1]].clone()
                         for i in range(len(dc_strides) - 1)]
    return curves, distance_controls


def _eval_geo(curves: list[torch.Tensor], num_samples: int) -> np.ndarray:
    """Geometric samples u in [0,1] -> (num_samples, n_agents, 2)."""
    u = torch.linspace(0.0, 1.0, int(num_samples), dtype=torch.float64)
    cols = [_evaluate_poly_bezier_at(cp, u).detach() for cp in curves]
    return torch.stack(cols, dim=1).cpu().numpy()


def _eval_pos(
    curves: list[torch.Tensor],
    distance_controls: list[torch.Tensor],
    duration: float,
    t0: float,
    t1: float,
    fps: float,
) -> np.ndarray:
    """Time samples in [t0, t1] at ``fps`` -> (T, n_agents, 2). Mirrors
    ``_eval_pos`` in ``run_t2.py``."""
    n_steps = max(int((float(t1) - float(t0)) * float(fps)) + 1, 2)
    times = torch.linspace(float(t0), float(t1), n_steps, dtype=torch.float64)
    cols = [_evaluate_at_time(cp, dc, times, duration).detach()
            for cp, dc in zip(curves, distance_controls)]
    return torch.stack(cols, dim=1).cpu().numpy()


def _samples_to_df(samples: np.ndarray) -> pd.DataFrame:
    """Match the column layout of ``geo_*.csv`` / ``opt_*.csv``."""
    t_steps, n_ag, _ = samples.shape
    data: dict[str, np.ndarray] = {"frame": np.arange(t_steps, dtype=np.int64)}
    for a in range(n_ag):
        data[f"x{a}"] = samples[:, a, 0]
        data[f"y{a}"] = samples[:, a, 1]
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


# defaults from world/world_config.py
DEFAULT_SIM_TIME = 20.0
DEFAULT_SIM_FPS = 60
DEFAULT_VIS_FPS = 10
DEFAULT_DURATION = 15.0


def _load_cfg(log_dir: Path, args: argparse.Namespace) -> dict:
    """CLI overrides win; otherwise read from log_dir/world_config.json;
    otherwise fall back to ``world_config.py`` defaults."""
    cfg = {
        "sim_time": DEFAULT_SIM_TIME,
        "sim_fps": DEFAULT_SIM_FPS,
        "vis_fps": DEFAULT_VIS_FPS,
        "duration": DEFAULT_DURATION,
    }
    wc_path = log_dir / "world_config.json"
    if wc_path.exists():
        try:
            wc = json.loads(wc_path.read_text())
        except json.JSONDecodeError as exc:
            print(f"[warn] could not parse {wc_path}: {exc}", file=sys.stderr)
        else:
            cfg["sim_time"] = float(wc.get("sim_time", cfg["sim_time"]))
            cfg["sim_fps"] = int(wc.get("sim_fps", cfg["sim_fps"]))
            cfg["vis_fps"] = int(wc.get("vis_fps", cfg["vis_fps"]))
            cfg["duration"] = float(wc.get("opt_ahead", cfg["duration"]))
    if args.sim_time is not None:
        cfg["sim_time"] = float(args.sim_time)
    if args.sim_fps is not None:
        cfg["sim_fps"] = int(args.sim_fps)
    if args.vis_fps is not None:
        cfg["vis_fps"] = int(args.vis_fps)
    if args.duration is not None:
        cfg["duration"] = float(args.duration)
    return cfg


def _elapsed_at_opt_call(log_dir: Path, label: str) -> float:
    """``run_t2.py`` saves ``elapsed`` *after* the iter's time-step advance,
    but the pre-opt control points were the input to ``t2.opt_one`` at the
    *start* of that iter. So we want the previous record's elapsed:

      label=init -> 0
      label=0    -> opt_params_init.elapsed  (== 0)
      label=N>=1 -> opt_params_{N-1}.elapsed
    """
    if label == "init":
        return 0.0
    try:
        k = int(label)
    except ValueError:
        return 0.0
    if k == 0:
        prev = log_dir / "opt_params_init.json"
    else:
        prev = log_dir / f"opt_params_{k - 1}.json"
    if not prev.exists():
        return 0.0
    return float(json.loads(prev.read_text()).get("elapsed", 0.0))


def export_one(log_dir: Path, label: str, cfg: dict) -> tuple[Path, Path]:
    """Write ``geo_pre_{label}.csv`` and ``opt_pre_{label}.csv``."""
    src = log_dir / f"opt_params_{label}.json"
    data = json.loads(src.read_text())
    pre_curves, pre_dc = _unpack_curves(data["pre"])

    # elapsed at the moment t2.opt_one was *called* (not the elapsed saved
    # in this iter's json, which has already been advanced by time_step).
    elapsed = _elapsed_at_opt_call(log_dir, label)

    # geometric: same fps/sample count as post-opt geo_{i}.csv
    num_geo_samples = int(cfg["sim_fps"] * 20)
    geo_samples = _eval_geo(pre_curves, num_geo_samples)

    # time: same window/fps as post-opt opt_{i}.csv (0 -> sim_time-elapsed,
    # vis_fps, duration=cfg.opt_ahead)
    t1 = max(cfg["sim_time"] - elapsed, 0.0)
    opt_samples = _eval_pos(
        pre_curves, pre_dc,
        cfg["duration"], 0.0, t1, float(cfg["vis_fps"]),
    )

    geo_path = log_dir / f"geo_pre_{label}.csv"
    opt_path = log_dir / f"opt_pre_{label}.csv"
    _samples_to_df(geo_samples).to_csv(geo_path, index=False)
    _samples_to_df(opt_samples).to_csv(opt_path, index=False)
    print(
        f"  [{label}] elapsed_at_opt_call={elapsed:.4f}s  "
        f"t1={t1:.4f}s  geo_rows={geo_samples.shape[0]}  "
        f"opt_rows={opt_samples.shape[0]}"
    )
    return geo_path, opt_path


def _enumerate_labels(log_dir: Path) -> list[str]:
    labels: list[str] = []
    if (log_dir / "opt_params_init.json").exists():
        labels.append("init")
    numeric = sorted(
        int(p.stem.split("_")[-1])
        for p in log_dir.glob("opt_params_*.json")
        if p.stem.split("_")[-1].isdigit()
    )
    labels.extend(str(n) for n in numeric)
    return labels


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log_dir", type=Path, help="run_t2_* log directory")
    ap.add_argument("--iter", default=None,
                    help="iter label (e.g. '0', '3', 'init'); omitted => --all")
    ap.add_argument("--all", action="store_true",
                    help="export every opt_params_*.json")
    ap.add_argument("--sim-time", type=float, default=None,
                    help="override sim_time (s); else read from world_config.json")
    ap.add_argument("--sim-fps", type=int, default=60,
                    help="override sim_fps; else read from world_config.json")
    ap.add_argument("--vis-fps", type=int, default=10,
                    help="override vis_fps; else read from world_config.json")
    ap.add_argument("--duration", type=float, default=15,
                    help="override opt_ahead (s); else read from world_config.json")
    args = ap.parse_args()

    if not args.log_dir.is_dir():
        ap.error(f"not a directory: {args.log_dir}")

    cfg = _load_cfg(args.log_dir, args)
    print(
        f"[cfg] sim_time={cfg['sim_time']} sim_fps={cfg['sim_fps']} "
        f"vis_fps={cfg['vis_fps']} duration={cfg['duration']}"
    )

    if args.all or args.iter is None:
        labels = _enumerate_labels(args.log_dir)
        if not labels:
            ap.error(f"no opt_params_*.json in {args.log_dir}")
    else:
        labels = [args.iter]

    for label in labels:
        geo_path, opt_path = export_one(args.log_dir, label, cfg)
        print(f"wrote {geo_path}")
        print(f"wrote {opt_path}")


if __name__ == "__main__":
    main()
