"""
Replay a finished run log: executed ``trajectory.csv`` + optional ``opt_{i}.csv`` plans.

* **Time**: Each CSV row's ``frame`` column gives the sample index; physical time is
  ``t = frame / sim_fps`` (same 60 Hz convention as ``run.py`` / opt export).
* **Playback**: ``FuncAnimation(..., interval=1000/sim_fps)`` ms targets wall-clock real
  time (matplotlib may lag slightly under load).
* **Opt overlay**: With ``elapsed.json`` + ``opt_0.csv, opt_1.csv, ...``, during
  ``t ∈ [elapsed[i], elapsed[i+1])`` (last segment until traj end) draws the **full**
  predicted polylines from ``opt_i.csv`` as dashed static lines (per-agent colors).
* **Dialog / attract**: same as before (bubbles, crimson rings).

Reuses ``viz.draw_sdf_background`` / ``draw_anchors`` (``viz_one_step`` map layer).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
from pathlib import Path
from typing import Any, Sequence

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation

CURRENT_DIR = Path(__file__).resolve().parent
TRAJOPT_DIR = CURRENT_DIR.parent / "trajopt"
for p in (str(CURRENT_DIR), str(TRAJOPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from sdf_utils import build_vertex_sdf
from utils import readfile

import viz
from world_config import WorldConfig


def load_trajectory_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return ``positions`` (T, N, 2) and ``frame`` column (length T)."""
    df = pd.read_csv(csv_path)
    if "frame" not in df.columns:
        raise ValueError("trajectory.csv missing 'frame' column")
    xcols = sorted([c for c in df.columns if c.startswith("x")], key=lambda s: int(s[1:]))
    ycols = sorted([c for c in df.columns if c.startswith("y")], key=lambda s: int(s[1:]))
    if len(xcols) != len(ycols):
        raise ValueError("mismatch x*/y* columns")
    N = len(xcols)
    T = len(df)
    pos = np.zeros((T, N, 2), dtype=np.float64)
    for a in range(N):
        pos[:, a, 0] = df[f"x{a}"].to_numpy()
        pos[:, a, 1] = df[f"y{a}"].to_numpy()
    frames = df["frame"].to_numpy(dtype=np.int64)
    return pos, frames


def load_opt_csv(csv_path: Path) -> np.ndarray:
    """Same wide format as trajectory.csv; return (T, N, 2)."""
    df = pd.read_csv(csv_path)
    xcols = sorted([c for c in df.columns if c.startswith("x")], key=lambda s: int(s[1:]))
    ycols = sorted([c for c in df.columns if c.startswith("y")], key=lambda s: int(s[1:]))
    if len(xcols) != len(ycols):
        raise ValueError(f"{csv_path}: mismatch x*/y*")
    N = len(xcols)
    T = len(df)
    pos = np.zeros((T, N, 2), dtype=np.float64)
    for a in range(N):
        pos[:, a, 0] = df[f"x{a}"].to_numpy()
        pos[:, a, 1] = df[f"y{a}"].to_numpy()
    return pos


def discover_opt_trajectories(log_dir: Path) -> tuple[list[np.ndarray], list[float] | None]:
    """Load per-iter ``opt_{i}.csv`` and optional ``elapsed.json`` (global start time per iter).

    Falls back to a single ``opt.csv`` (one segment, no elapsed).
    """
    elapsed_path = log_dir / "elapsed.json"
    export_t: list[float] | None = None
    if elapsed_path.is_file():
        with open(elapsed_path, "r") as f:
            raw = json.load(f)
        export_t = [float(x) for x in raw]

    numbered = [
        p
        for p in log_dir.glob("opt_*.csv")
        if re.match(r"opt_\d+\.csv$", p.name, re.I)
    ]
    pat = sorted(numbered, key=lambda p: int(p.stem.split("_")[-1]))
    if pat:
        arrays = [load_opt_csv(p) for p in pat]
        return arrays, export_t

    legacy = log_dir / "opt.csv"
    if legacy.is_file():
        return [load_opt_csv(legacy)], export_t

    return [], None


def segment_index_for_time(
    t: float, export_t: list[float], t_traj_end: float
) -> int:
    """Which planning segment ``i`` global time *t* falls into (half-open [t0, t1))."""
    n = len(export_t)
    if n == 0:
        return 0
    for i in range(n):
        t0 = export_t[i]
        t1 = export_t[i + 1] if i + 1 < n else t_traj_end + 1e-9
        if t0 <= t < t1:
            return i
    return n - 1


def _flatten_agent_group(g: Any) -> list[int]:
    """Export may store ``[id,...]`` or nested lists; collect ints."""
    out: list[int] = []

    def rec(x: Any) -> None:
        if isinstance(x, int):
            out.append(int(x))
        elif isinstance(x, float) and x == int(x):
            out.append(int(x))
        elif isinstance(x, (list, tuple)):
            for y in x:
                rec(y)

    rec(g)
    return sorted(set(out))


def parse_export_dialog_to_utterances(
    export_dialog: Sequence[Any],
    per_word: float,
) -> list[tuple[float, float, int, str]]:
    """Each export entry ``[t_block_start, dialog_turns]``; turns are ``[agent_id, text]``.

    Returns list of ``(t0, t1, agent_id, text)`` in global seconds (non-overlapping sequence).
    """
    pw = float(per_word)
    utter: list[tuple[float, float, int, str]] = []
    for entry in export_dialog:
        if entry is None or len(entry) < 2:
            continue
        t0_block = float(entry[0])
        turns = entry[1]
        if not isinstance(turns, list):
            continue
        acc = t0_block
        for turn in turns:
            if turn is None or len(turn) < 2:
                continue
            aid = int(turn[0])
            text = str(turn[1])
            n_words = max(1, len(text.split()))
            dur = n_words * pw
            utter.append((acc, acc + dur, aid, text))
            acc += dur
    return utter


def parse_export_attract(
    export_attract: Sequence[Any],
) -> list[tuple[list[int], float, float]]:
    """Entries ``[group, [t0, t1]]`` with global times."""
    intervals: list[tuple[list[int], float, float]] = []
    for e in export_attract:
        if e is None or len(e) < 2:
            continue
        g, tr = e[0], e[1]
        if not isinstance(tr, (list, tuple)) or len(tr) < 2:
            continue
        agents = _flatten_agent_group(g)
        if len(agents) < 1:
            continue
        intervals.append((agents, float(tr[0]), float(tr[1])))
    return intervals


def _active_utterances(
    utter: list[tuple[float, float, int, str]], t: float
) -> list[tuple[float, float, int, str]]:
    return [u for u in utter if u[0] <= t < u[1]]


def _active_attract(
    intervals: list[tuple[list[int], float, float]], t: float
) -> list[tuple[list[int], float, float]]:
    return [iv for iv in intervals if iv[1] <= t < iv[2]]


def animate_run_export(
    *,
    log_dir: str | Path,
    config_path: str | Path | None = None,
    sim_fps: float | None = None,
    per_word: float | None = None,
    agent_r: float | None = None,
    show: bool = True,
    save_path: str | Path | None = None,
    show_opt_overlay: bool = True,
) -> None:
    """Replay ``trajectory.csv`` at *sim_fps* (one frame row = 1/sim_fps s).

    Optional: per-iter full plans from ``opt_{i}.csv`` + ``elapsed.json``: during
    global time ``[elapsed[i], elapsed[i+1])`` (last: until traj end), draw all
    agents' polylines from ``opt_i.csv`` as static dashed curves.

    HUD shows sample index, frame id from CSV, physical time, active segment.
    Animation interval is ``1000/sim_fps`` ms for real-time wall clock (subject to backend load).
    """
    log_dir = Path(log_dir).resolve()
    csv_path = log_dir / "trajectory.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"missing {csv_path}")

    wc_path = Path(config_path) if config_path else log_dir / "world_config.json"
    if not wc_path.is_file():
        raise FileNotFoundError(f"missing world config: {wc_path}")
    cfg = WorldConfig.from_json(wc_path)

    fps = float(sim_fps if sim_fps is not None else cfg.sim_fps)
    pw = float(per_word if per_word is not None else cfg.per_word)
    rad = float(agent_r if agent_r is not None else cfg.agent_r)

    pos, frame_col = load_trajectory_csv(csv_path)
    T, N, _ = pos.shape
    if T < 1:
        raise ValueError("empty trajectory")

    opt_arrays, export_t_raw = discover_opt_trajectories(log_dir)
    export_t: list[float] = []
    opt_use: list[np.ndarray] = []
    if show_opt_overlay and opt_arrays:
        if export_t_raw is None or len(export_t_raw) == 0:
            if len(opt_arrays) == 1:
                export_t = [0.0]
            else:
                span = float(frame_col[-1]) / fps
                export_t = [i * span / len(opt_arrays) for i in range(len(opt_arrays))]
        else:
            export_t = [float(x) for x in export_t_raw]
        n_seg = min(len(opt_arrays), len(export_t))
        if len(opt_arrays) != len(export_t):
            print(
                f"[vis_export] warn: |opt_*.csv|={len(opt_arrays)} "
                f"|elapsed|={len(export_t)} -> using first {n_seg} pairs"
            )
        opt_use = opt_arrays[:n_seg]
        export_t = export_t[:n_seg]

    dialog_path = log_dir / "dialog.json"
    if not dialog_path.is_file():
        raise FileNotFoundError(f"missing {dialog_path}")
    with open(dialog_path, "r") as f:
        export_dialog = json.load(f)

    att_name = log_dir / "attarct.json"
    if not att_name.is_file():
        alt = log_dir / "attract.json"
        att_name = alt if alt.is_file() else att_name
    export_attract: list = []
    if att_name.is_file():
        with open(att_name, "r") as f:
            export_attract = json.load(f)

    utter = parse_export_dialog_to_utterances(export_dialog, pw)
    att_iv = parse_export_attract(export_attract)

    gridnp, gridnp_binary = readfile(cfg.map_path)
    sdf = build_vertex_sdf(gridnp_binary)
    with open(cfg.anchors_path, "r") as f:
        anchors = json.load(f)

    colors = plt.cm.tab10(np.linspace(0, 1, max(N, 3)))
    fig, ax = plt.subplots(figsize=viz.FIGSIZE)
    viz.draw_sdf_background(ax, sdf)
    viz.draw_anchors(ax, anchors)

    for a in range(N):
        c = colors[a % len(colors)]
        ax.plot(pos[:, a, 0], pos[:, a, 1], "-", color=c, alpha=0.35, linewidth=1.5)

    disks: list[mpatches.Circle] = []
    for a in range(N):
        c = colors[a % len(colors)]
        circ = mpatches.Circle(
            (float(pos[0, a, 0]), float(pos[0, a, 1])),
            rad,
            color=c,
            alpha=0.65,
            zorder=15,
        )
        ax.add_patch(circ)
        disks.append(circ)

    ax.set_aspect("equal")
    interval_ms = 1000.0 / max(fps, 1e-6)

    hud = fig.text(
        0.02,
        0.98,
        "",
        transform=fig.transFigure,
        va="top",
        ha="left",
        fontsize=10,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.4", alpha=0.9),
        zorder=100,
    )

    bubble_artists: list[Any] = []
    ring_artists: list[Any] = []
    opt_line_artists: list[Any] = []

    def update(frame: int) -> list[Any]:
        fr = int(np.clip(frame, 0, T - 1))
        t_phys = float(frame_col[fr]) / fps
        seg_i = (
            segment_index_for_time(t_phys, export_t, float(frame_col[-1]) / fps)
            if opt_use and export_t
            else -1
        )

        for ln in opt_line_artists:
            try:
                ln.remove()
            except Exception:
                pass
        opt_line_artists.clear()
        if opt_use and export_t and 0 <= seg_i < len(opt_use):
            O = opt_use[seg_i]
            n_o = min(N, O.shape[1])
            for a in range(n_o):
                c = colors[a % len(colors)]
                (ln,) = ax.plot(
                    O[:, a, 0],
                    O[:, a, 1],
                    "--",
                    color=c,
                    alpha=0.65,
                    linewidth=1.35,
                    zorder=6,
                    label="_nolegend_",
                )
                opt_line_artists.append(ln)

        for a, d in enumerate(disks):
            d.center = (float(pos[fr, a, 0]), float(pos[fr, a, 1]))

        for art in bubble_artists:
            try:
                art.remove()
            except Exception:
                pass
        bubble_artists.clear()
        for art in ring_artists:
            try:
                art.remove()
            except Exception:
                pass
        ring_artists.clear()

        row_off = 0
        for _, _, aid, text in _active_utterances(utter, t_phys):
            if aid < 0 or aid >= N:
                continue
            x, y = float(pos[fr, aid, 0]), float(pos[fr, aid, 1])
            short = textwrap.fill(text, 22) if len(text) > 44 else text
            ann = ax.annotate(
                short,
                xy=(x, y),
                xytext=(0, 42 + row_off),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                bbox=dict(boxstyle="round,pad=0.35", fc="wheat", ec="0.35", alpha=0.92),
                arrowprops=dict(arrowstyle="-", color="0.35", lw=0.8),
                zorder=30,
            )
            bubble_artists.append(ann)
            row_off += 58

        for agents, _, _ in _active_attract(att_iv, t_phys):
            for aid in agents:
                if aid < 0 or aid >= N:
                    continue
                x, y = float(pos[fr, aid, 0]), float(pos[fr, aid, 1])
                ring = mpatches.Circle(
                    (x, y),
                    rad + 0.35,
                    fill=False,
                    edgecolor="crimson",
                    linestyle="--",
                    linewidth=2.0,
                    zorder=14,
                )
                ax.add_patch(ring)
                ring_artists.append(ring)

        seg_str = f"{seg_i}" if seg_i >= 0 else "—"
        hud.set_text(
            f"row {fr + 1}/{T}  |  frame {int(frame_col[fr])}  |  t = {t_phys:.4f} s\n"
            f"fps = {fps:g} (playback interval {interval_ms:.3f} ms)  |  opt_seg = {seg_str}"
        )

        return disks + bubble_artists + ring_artists + opt_line_artists

    fig.suptitle("export replay — executed path + opt plans per segment", fontsize=11, y=0.995)
    ani = FuncAnimation(
        fig,
        update,
        frames=T,
        interval=interval_ms,
        blit=False,
        repeat=True,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])

    if save_path is not None:
        import utils as trajopt_utils

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        trajopt_utils.save_matplotlib_animation(ani, str(save_path), fps=fps, dpi=viz.SAVE_DPI)
        print(f"[vis_export] saved animation -> {save_path}")

    if show:
        plt.show()
    plt.close(fig)


def _argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Animate trajectory.csv + dialog.json + attarct.json from a run log.")
    p.add_argument("--log-dir", required=True, type=str, help="Path to run_* folder with exports")
    p.add_argument("--config", "-c", default=None, help="Override world_config.json path")
    p.add_argument("--fps", type=float, default=None, help="Override sim fps (default from config)")
    p.add_argument("--per-word", type=float, default=None, help="Override seconds per word")
    p.add_argument("--agent-r", type=float, default=None, help="Disk radius (m)")
    p.add_argument("--save", default=None, help="Output .mp4 or .gif")
    p.add_argument("--no-show", action="store_true")
    p.add_argument(
        "--no-opt-overlay",
        action="store_true",
        help="Do not draw per-iter opt_*.csv full trajectories",
    )
    return p


if __name__ == "__main__":
    args = _argparser().parse_args()
    animate_run_export(
        log_dir=args.log_dir,
        config_path=args.config,
        sim_fps=args.fps,
        per_word=args.per_word,
        agent_r=args.agent_r,
        show=not args.no_show,
        save_path=args.save,
        show_opt_overlay=not args.no_opt_overlay,
    )
