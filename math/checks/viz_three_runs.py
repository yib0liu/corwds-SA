"""Overlay energy & gradnorm vs Newton iteration for three solver runs.

Each `run.log` records per-iteration `f` (energy) and `‖∇f‖` (gradnorm) from polysolve's
SparseNewton lines. We parse those, assign a cumulative iteration counter per run (each
solve phase — solo / block / full — restarts `iters=0`, so the raw `N` is NOT a global axis),
and plot E and ‖∇E‖ (log y) overlaid for the three runs, with round boundaries marked.

  python checks/viz_three_runs.py

Outputs `<out_dir>/three_runs_conv.png` (2-panel: energy / gradnorm).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MATH_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MATH_DIR))

# (label, run.log path, display color)
RUNS = [
    ("A attr0  (killed @r3)", MATH_DIR / "logs" / "ckpt_cur_attr0" / "run.log", "tab:red"),
    ("B attr0mono0 box1", MATH_DIR / "logs" / "ckpt_cur_attr0mono0" / "run.log", "tab:blue"),
    ("C attr0mono0box0", MATH_DIR / "ckpt_cur_attr0mono0box0" / "run.log", "tab:green"),
]

OUT_DIR = Path("/apdcephfs_cq11/share_4502729/yiboliu/result")
OUT_PNG = OUT_DIR / "three_runs_conv.png"

# Energy `f=` only appears on the `pre LS iter=N` line; the post-LS `iters=N` summary line
# carries `Δf=` (not `f=`). Both lines carry `‖∇f‖`, so we key on `pre LS` to get E + ‖∇f‖.
_ITER_RE = re.compile(
    r"\[SparseNewton\]\[RobustArmijo\]\s+pre LS iter=(\d+)\s+f=([\d.eE+-]+)\s*‖∇f‖=([\d.eE+-]+)"
)
_ROUND_RE = re.compile(r"--- round (\d):")


def parse_log(path: Path):
    """Return (iters, E, gnorm, round_starts) where iters is cumulative 0..N-1.

    round_starts: list of (global_iter_index, round_no) at each `--- round N:` marker.
    """
    iters, E, gnorm = [], [], []
    round_starts = []
    cur_round = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = _ROUND_RE.search(line)
            if m:
                cur_round = int(m.group(1))
                round_starts.append((len(iters), cur_round))
                continue
            m = _ITER_RE.search(line)
            if m:
                iters.append(len(iters))
                E.append(float(m.group(2)))
                gnorm.append(float(m.group(3)))
    return iters, E, gnorm, round_starts


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax_e, ax_g) = plt.subplots(2, 1, figsize=(13, 9), sharex=True)

    for label, path, color in RUNS:
        if not path.exists():
            print(f"[skip] {label}: {path} not found")
            continue
        iters, E, gnorm, round_starts = parse_log(path)
        if not iters:
            print(f"[skip] {label}: no iteration lines parsed")
            continue
        ax_e.plot(iters, E, color=color, lw=0.9, label=f"{label} (n={len(iters)})")
        ax_g.plot(iters, gnorm, color=color, lw=0.9, label=label)
        # Mark round boundaries with a dashed vertical line (skip the first, it's x=0).
        for gi, rno in round_starts[1:]:
            ax_e.axvline(gi, color=color, ls=":", lw=0.6, alpha=0.5)
            ax_g.axvline(gi, color=color, ls=":", lw=0.6, alpha=0.5)
        print(f"{label}: {len(iters)} iters | E {E[0]:.4g} -> {E[-1]:.4g} | "
              f"‖∇‖ {gnorm[0]:.4g} -> {gnorm[-1]:.4g}")

    ax_e.set_yscale("log")
    ax_g.set_yscale("log")
    ax_e.set_ylabel("energy  f")
    ax_g.set_ylabel(r"$\|\nabla f\|$")
    ax_g.set_xlabel("cumulative Newton iteration (solo→block→full)")
    ax_e.set_title("energy vs iteration")
    ax_g.set_title("gradient norm vs iteration")
    ax_e.grid(True, alpha=0.3)
    ax_g.grid(True, alpha=0.3)
    ax_e.legend(fontsize=8, loc="upper right")
    ax_g.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=130, bbox_inches="tight")
    print(f"\nsaved {OUT_PNG.resolve()}")


if __name__ == "__main__":
    main()
