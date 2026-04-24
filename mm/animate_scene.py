from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO_ROOT / "trajopt" / "files" / "trajectory.csv"
DEFAULT_MAP = REPO_ROOT / "trajopt" / "files" / "museum2_map1.txt"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "scene_trajectory.mp4"


def load_map(map_path: Path) -> np.ndarray:
    rows = []
    with map_path.open("r") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append([float(v) for v in s.split()])
    width = max(len(r) for r in rows)
    for r in rows:
        if len(r) < width:
            r.extend([0.0] * (width - len(r)))
    return np.asarray(rows, dtype=np.float64)


def load_all_trajectories(csv_path: Path) -> tuple[list[int], np.ndarray, np.ndarray]:
    by_agent: dict[int, list[tuple[int, float, float, float]]] = {}
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        required = {"frame", "time_s", "agent_id", "x", "y"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"{csv_path} must contain columns {sorted(required)}")
        for row in reader:
            aid = int(row["agent_id"])
            by_agent.setdefault(aid, []).append(
                (int(row["frame"]), float(row["time_s"]), float(row["x"]), float(row["y"]))
            )

    agent_ids = sorted(by_agent.keys())
    if not agent_ids:
        raise ValueError(f"no agents found in {csv_path}")

    frame_counts = {aid: len(by_agent[aid]) for aid in agent_ids}
    T = max(frame_counts.values())
    if len(set(frame_counts.values())) != 1:
        raise ValueError(f"agents have unequal frame counts: {frame_counts}")

    positions = np.zeros((len(agent_ids), T, 2), dtype=np.float64)
    times = np.zeros(T, dtype=np.float64)
    for ai, aid in enumerate(agent_ids):
        rows = sorted(by_agent[aid], key=lambda r: r[0])
        for t, (_, time_s, x, y) in enumerate(rows):
            positions[ai, t, 0] = x
            positions[ai, t, 1] = y
            if ai == 0:
                times[t] = time_s
    return agent_ids, times, positions


def infer_fps(times: np.ndarray) -> float:
    if len(times) < 2:
        return 10.0
    dt = np.diff(times)
    dt = dt[dt > 1e-9]
    if len(dt) == 0:
        return 10.0
    return float(1.0 / np.median(dt))


def animate(
    map_path: Path,
    csv_path: Path,
    output: Path,
    radius: float,
    fps: float | None,
    world_size: float,
    show: bool,
) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    from matplotlib.colors import ListedColormap, BoundaryNorm

    grid = load_map(map_path)
    agent_ids, times, positions = load_all_trajectories(csv_path)
    N, T, _ = positions.shape

    if fps is None:
        fps = infer_fps(times)

    extent = (0.0, float(world_size), 0.0, float(world_size))

    fig, ax = plt.subplots(figsize=(10, 10))
    cmap = ListedColormap(["#f7f7f7", "#333333", "#8dd3c7", "#fdb462"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    ax.imshow(
        grid,
        cmap=cmap,
        norm=norm,
        origin="lower",
        extent=extent,
        interpolation="nearest",
        alpha=0.85,
        zorder=0,
    )
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.arange(0, int(extent[1]) + 1, 2))
    ax.set_yticks(np.arange(0, int(extent[3]) + 1, 2))
    ax.grid(True, alpha=0.2, zorder=1)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    colors = plt.cm.tab10(np.linspace(0, 1, max(N, 3)))

    for ai, aid in enumerate(agent_ids):
        xs = positions[ai, :, 0]
        ys = positions[ai, :, 1]
        ax.plot(xs, ys, "-", color=colors[ai], linewidth=1.6, alpha=0.7,
                label=f"agent {aid}", zorder=2)
        ax.scatter(xs[0], ys[0], marker="o", s=50, color=colors[ai],
                   edgecolors="k", linewidths=0.6, zorder=3)
        ax.scatter(xs[-1], ys[-1], marker="s", s=50, color=colors[ai],
                   edgecolors="k", linewidths=0.6, zorder=3)

    disks = []
    for ai in range(N):
        d = mpatches.Circle(
            (positions[ai, 0, 0], positions[ai, 0, 1]),
            radius,
            color=colors[ai],
            alpha=0.75,
            zorder=5,
        )
        ax.add_patch(d)
        disks.append(d)

    time_text = ax.text(0.02, 0.98, "", transform=ax.transAxes,
                        va="top", ha="left",
                        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none"))
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"Scene + trajectories ({N} agents, {T} frames, {times[-1]:.2f}s)")

    def update(frame_index: int):
        for ai, d in enumerate(disks):
            d.center = (positions[ai, frame_index, 0], positions[ai, frame_index, 1])
        time_text.set_text(f"frame {frame_index:03d}  t={times[frame_index]:.2f}s")
        return (*disks, time_text)

    interval_ms = 1000.0 / float(fps)
    anim = FuncAnimation(fig, update, frames=T, interval=interval_ms, blit=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    suffix = output.suffix.lower()
    if suffix in {".mp4", ".m4v", ".mov"}:
        if not FFMpegWriter.isAvailable():
            raise RuntimeError("mp4 output requires ffmpeg on PATH")
        writer = FFMpegWriter(
            fps=int(round(fps)),
            codec="libx264",
            extra_args=[
                "-pix_fmt", "yuv420p",
                "-preset", "veryfast",
                "-crf", "23",
                "-movflags", "+faststart",
            ],
        )
    elif suffix == ".gif":
        writer = PillowWriter(fps=int(round(fps)))
    else:
        raise ValueError(f"unsupported output extension '{output.suffix}'")

    anim.save(output, writer=writer)
    print(f"Saved animation to {output}  ({T} frames @ {fps:g} fps)")

    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Animate scene map + all agents trajectories, save to .mp4")
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                   help=f"Trajectory CSV (default: {DEFAULT_CSV})")
    p.add_argument("--map", dest="map_path", type=Path, default=DEFAULT_MAP,
                   help=f"Map .txt file (default: {DEFAULT_MAP})")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help=f"Output .mp4 path (default: {DEFAULT_OUTPUT})")
    p.add_argument("--radius", type=float, default=0.5, help="Agent disk radius in world units")
    p.add_argument("--fps", type=float, default=None,
                   help="Override animation fps (default: infer from csv timestamps)")
    p.add_argument("--world-size", type=float, default=30.0,
                   help="World size in the map's units (used for axes extent)")
    p.add_argument("--show", action="store_true", help="Show the figure after saving")
    args = p.parse_args()

    animate(
        map_path=args.map_path,
        csv_path=args.csv,
        output=args.output,
        radius=args.radius,
        fps=args.fps,
        world_size=args.world_size,
        show=args.show,
    )


if __name__ == "__main__":
    main()
