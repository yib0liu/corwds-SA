"""Launch all 12 benchmark optimizer5 runs IN PARALLEL, one per data version.

Base config = config.yml (the user's REAL config: log_steps/log_per_agent OFF, viz ON). Only
`agents_init_path` is overridden per run, so the sole variable across runs is the agent set (scale
x shared-goal scenario). Each run lands in logs/bench_<stem> with its own run.log. Threads are
capped (OMP/MKL=32) so 12 parallel runs stay within the box's ~384 cores instead of 12x
oversubscribing.

Usage (from math/, inside the crw env):
  python checks/run_bench.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

MATH = Path(__file__).resolve().parent.parent
os.chdir(MATH)

BASE = "config.yml"
OLD_PATH_LINE = "agents_init_path: agents/a100_map2_feas_attr.json"
STEMS = [
    "a10_map2_feas_b0", "a10_map2_feas_share1", "a10_map2_feas_share2",
    "a20_map2_feas_attr", "a20_map2_feas_share1", "a20_map2_feas_share2",
    "a50_map2_feas_attr", "a50_map2_feas_share1", "a50_map2_feas_share2",
    "a100_map2_feas_attr", "a100_map2_feas_share1", "a100_map2_feas_share2",
]
THREADS = 32

base_txt = Path(BASE).read_text()
assert OLD_PATH_LINE in base_txt, f"anchor line not found in {BASE}"


def main() -> None:
    env = dict(os.environ)
    env.update({
        "OMP_NUM_THREADS": str(THREADS),
        "OPENBLAS_NUM_THREADS": str(THREADS),
        "MKL_NUM_THREADS": str(THREADS),
        "NUMEXPR_NUM_THREADS": str(THREADS),
        "OMP_NUM_THREADS": str(THREADS),
    })
    procs = []
    for stem in STEMS:
        cfg = MATH / f"checks/.bench_cfg_{stem}.yml"
        cfg.write_text(base_txt.replace(OLD_PATH_LINE, f"agents_init_path: agents/{stem}.json"))
        out = MATH / "logs" / f"bench_{stem}"
        out.mkdir(parents=True, exist_ok=True)
        p = subprocess.Popen(
            [sys.executable, "optimizer5.py", "--out_dir", str(out), "--config", str(cfg)],
            stdout=open(str(out / "stdout.log"), "w"), stderr=subprocess.STDOUT, env=env,
        )
        procs.append((stem, p))
        print(f"launched {stem} pid={p.pid}", flush=True)
    print(f"--- {len(procs)} runs launched, waiting ---", flush=True)
    for stem, p in procs:
        rc = p.wait()
        print(f"done {stem} rc={rc}", flush=True)


if __name__ == "__main__":
    main()
