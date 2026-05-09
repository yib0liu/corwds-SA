"""Post-run helpers: snapshot world inputs and drive motion matching.

Kept out of `run.py` so the simulation loop stays focused on simulation only.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_REPO_DIR = _THIS_DIR.parent


def run_motion_matching(log_dir: str, input_fps: float) -> None:
	"""Drive ``mm/animate_traj_multi.py`` on the just-exported trajectory.csv.

	Equivalent shell::

	    cd mm && python animate_traj_multi.py MotionMatching-main \\
	        --multi --csv <log_dir>/trajectory.csv --input-fps <fps> \\
	        --output <log_dir>/mm.mp4
	"""
	mm_dir = _REPO_DIR / "mm"
	script = mm_dir / "animate_traj_multi.py"
	repo_root = "MotionMatching-main"
	csv_path = Path(log_dir) / "trajectory.csv"
	out_path = Path(log_dir) / "mm.mp4"

	if not script.is_file():
		print(f"[post_run] warn: skip mm: script not found at {script}")
		return
	if not csv_path.is_file():
		print(f"[post_run] warn: skip mm: missing {csv_path}")
		return

	cmd = [
		sys.executable, str(script), repo_root,
		"--multi",
		"--csv", str(csv_path),
		"--input-fps", str(float(input_fps)),
		"--output", str(out_path),
	]
	print(f"[post_run] mm -> {' '.join(cmd)} (cwd={mm_dir})")
	subprocess.run(cmd, cwd=str(mm_dir), check=True)
