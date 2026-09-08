"""Per-run smoothed energy/gradnorm plots, one file per experiment, with stage-1/2/3 lines.

Each `run.log` is parsed into per-iteration (energy f, ‖∇f‖); the series is smoothed with a
centered moving average on a **log** scale (handles the line-search spikes), and the round
boundaries (r1 solo → r2 joint/blk → r3 full) are drawn as vertical auxiliary lines.

  python checks/viz_three_runs_smooth.py

Outputs (one per run):
  <OUT>/conv_A.png  conv_B.png  conv_C.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MATH_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MATH_DIR))
from checks.analyze_three_runs import parse_log  # reuse the parser

OUT = Path("/apdcephfs_cq11/share_4502729/yiboliu/result")
OUT.mkdir(parents=True, exist_ok=True)

RUNS = [
    ("A", MATH_DIR / "logs" / "ckpt_cur_attr0", "A attr0 (killed @r3)"),
    ("B", MATH_DIR / "logs" / "ckpt_cur_attr0mono0", "B attr0mono0 box=1"),
    ("C", MATH_DIR / "ckpt_cur_attr0mono0box0", "C attr0mono0 box=0"),
    ("D", MATH_DIR / "ckpt_cur_attr0mono0box0reg0", "D reg0 (20agt/273DOF)"),
]

STAGE_LABEL = {1: "r1 solo", 2: "r2 blk", 3: "r3 full"}


def rolling_mean_log(y, w):
    """Centered moving average on log10 scale (robust to LS spikes). w = window (odd-ish)."""
    y = np.asarray(y, dtype=float)
    w = max(3, int(w))
    half = w // 2
    logy = np.log10(np.clip(y, 1e-300, None))
    # uniform filter, 'same'
    ker = np.ones(w) / w
    sm = np.convolve(logy, ker, mode="same")
    # fix the two half-windows at the ends (convolve 'same' already tapers there, but
    # redo edges with available support for cleanliness)
    for i in range(half):
        sm[i] = logy[: i + half + 1].mean()
        sm[-(i + 1)] = logy[-(i + half + 1):].mean()
    return 10.0 ** sm


def run_series(rec):
    ci, E, g, stage = [], [], [], []
    for s in rec["subs"]:
        if not s["Es"]:
            continue
        n = len(s["Es"])
        ci.extend(range(len(ci), len(ci) + n))
        E.extend(s["Es"])
        g.extend(s["gs"])
        stage.extend([s["round"]] * n)
    return np.array(ci), np.array(E), np.array(g), np.array(stage)


def stage_bounds(stage):
    """Indices where the round number increments (cumulative iteration)."""
    bounds = []
    for i in range(1, len(stage)):
        if stage[i] != stage[i - 1]:
            bounds.append((i, int(stage[i - 1]), int(stage[i])))
    return bounds


def main():
    for key, d, label in RUNS:
        rec = parse_log(d / "run.log")
        ci, E, g, stage = run_series(rec)
        if not len(ci):
            print(f"[skip] {key}: no data")
            continue
        w = max(21, int(len(ci) * 0.012))
        Esm = rolling_mean_log(E, w)
        gsm = rolling_mean_log(g, w)
        bounds = stage_bounds(stage)

        fig, (ax_e, ax_g) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
        ax_e.plot(ci, E, color="0.8", lw=0.4, label="raw")
        ax_e.plot(ci, Esm, color="tab:red", lw=1.4, label=f"smoothed (w={w})")
        ax_g.plot(ci, g, color="0.8", lw=0.4, label="raw")
        ax_g.plot(ci, gsm, color="tab:blue", lw=1.4, label=f"smoothed (w={w})")

        for (b, r0, r1) in bounds:
            ax_e.axvline(b, color="k", ls="--", lw=1.0, alpha=0.6)
            ax_g.axvline(b, color="k", ls="--", lw=1.0, alpha=0.6)
            ax_g.text(b, ax_g.get_ylim()[1], f"  {STAGE_LABEL[r1]}",
                      rotation=90, va="top", ha="left", fontsize=7, color="k")

        ax_e.set_yscale("log"); ax_g.set_yscale("log")
        ax_e.set_ylabel("energy f"); ax_g.set_ylabel(r"$\|\nabla f\|$")
        ax_g.set_xlabel("Newton iteration")
        ax_e.set_title(f"{label} — energy vs iteration (smoothed)")
        ax_g.set_title(f"{label} — gradient norm vs iteration (smoothed)")
        ax_e.grid(True, alpha=0.3); ax_g.grid(True, alpha=0.3)
        ax_e.legend(fontsize=8); ax_g.legend(fontsize=8)

        fig.tight_layout()
        png = OUT / f"conv_{key}.png"
        fig.savefig(png, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"{key}: n={len(ci)} w={w} bounds={[(b,r1) for b,_,r1 in bounds]} -> {png}")


if __name__ == "__main__":
    main()
