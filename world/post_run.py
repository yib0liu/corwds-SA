"""Post-run helpers: snapshot world inputs and drive motion matching.

Kept out of `run.py` so the simulation loop stays focused on simulation only.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from world_config import WorldConfig


_THIS_DIR = Path(__file__).resolve().parent
_REPO_DIR = _THIS_DIR.parent


def snapshot_run_meta(log_dir: str, cfg: WorldConfig) -> None:
	"""Copy resolved world inputs into ``<log_dir>/meta`` for reproducibility.

	Copies (when present): agents.json, anchors.json, env.txt, and the map
	file (preserving its original filename, e.g. ``map.txt``). Missing files
	emit a warning and are skipped; copy errors are warned but never raise.
	"""
	meta = Path(log_dir) / "meta"
	meta.mkdir(parents=True, exist_ok=True)
	items: List[Tuple[Optional[str], str]] = [
		(cfg.agents_path, "agents.json"),
		(cfg.anchors_path, "anchors.json"),
		(cfg.env_path, "env.txt"),
	]
	if cfg.map_path:
		items.append((cfg.map_path, Path(cfg.map_path).name))
	for src, dst_name in items:
		if not src or not dst_name:
			continue
		src_p = Path(src)
		if not src_p.is_file():
			print(f"[post_run] warn: meta skip missing file: {src_p}")
			continue
		try:
			shutil.copy2(src_p, meta / dst_name)
		except OSError as ex:
			print(f"[post_run] warn: meta copy failed {src_p} -> {meta / dst_name}: {ex!r}")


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
